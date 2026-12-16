"""Render 50 s of measured and simulated proximity graphs in the 40 cm arena."""
import argparse
from pathlib import Path
import subprocess

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from rtj.reports.closed_video import (CENTRES, CONTACT, DIAMETER, FPS, H, PER_STEP,
                                      PLAYBACK, SECONDS, STEP, STEPS, W, font)

MODELS = ("observed", "wall2", "wall3")
INK, GREY, RULE = "#182f42", "#4d6476", "#d4dde2"
HIGHLIGHT, NORMAL = "#007866", "#61788d"
PALE, MIST = "#d5eee8", "#ecf0f4"
I, J = np.triu_indices(40, 1)


def graph(p):
    """Use one largest component, breaking a size tie by the first label."""
    delta = p[I] - p[J]
    near = np.sum(delta**2, axis=1) < CONTACT**2
    i, j = I[near], J[near]
    links = csr_matrix((np.ones(len(i), dtype=bool), (i, j)), shape=(40, 40))
    _, labels = connected_components(links, directed=False)
    return i, j, labels == np.argmax(np.bincount(labels))


def panel(data, key):
    p, a = data[key + "_pos"], data[key + "_angle"]
    if (p.shape != (STEPS + 1, 40, 2) or a.shape != p.shape[:2]
            or not np.isfinite(p).all() or not np.isfinite(a).all()):
        raise ValueError(f"Expected {SECONDS} s of measurements for {key}")
    speed = np.linalg.norm(np.diff(p, axis=0), axis=-1).mean(axis=1) / STEP
    fraction = np.array([graph(q)[2].mean() for q in p[1:]])
    steps = np.arange(1, STEPS + 1)
    return p, a, speed.cumsum() / steps, fraction.cumsum() / steps


def layout():
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (W, H), "white")
    g = ImageDraw.Draw(image)
    g.text((65, 79), "Связность роя из 40 роботов", INK, font=font(48, True), anchor="ls")
    g.text((1550, 76), f"Арена 40 см    ·    Прогон 1    ·    Видео {PLAYBACK}×",
           GREY, font=font(28), anchor="rs")
    g.line((66, 116, W - 66, 116), RULE, width=4)
    titles = (("Эксперимент", "Координаты из записи"),
              ("Модель по парам", "2 → 40  ·  с поправкой у стенки"),
              ("Модель по тройкам", "3 → 40  ·  с поправкой у стенки"))
    for x, (title, subtitle) in zip(CENTRES, titles):
        g.text((x, 180), title, INK, font=font(36, True), anchor="ms")
        g.text((x, 221), subtitle, GREY, font=font(27), anchor="ms")
        g.text((x - 265, 836), "Средняя скорость", GREY, font=font(27), anchor="ls")
        g.text((x - 265, 887), "В крупнейшей компоненте", GREY, font=font(27), anchor="ls")
        g.line((x - 265, 916, x + 265, 916), RULE, width=7)

    note = font(25)
    for x, colour, text in [(70, HIGHLIGHT, "Крупнейшая компонента"),
                            (525, NORMAL, "Остальные роботы")]:
        g.line((x + 9, 976, x + 48, 976), colour, width=5)
        for cx in (x + 9, x + 48):
            g.ellipse((cx - 9, 967, cx + 9, 985), colour)
        g.text((x + 74, 984), text, INK, font=note, anchor="ls")
    g.text((W - 66, 984), "Ребро соединяет центры на расстоянии менее 5,357 см.",
           GREY, font=note, anchor="rs")
    g.text((70, 1040), "Скорость и доля роботов в крупнейшей компоненте усреднены с начала прогона.",
           GREY, font=note, anchor="ls")
    g.text((W - 66, 1040), "Шаг 0,2 с    ·    PWM 20", GREY, font=note, anchor="rs")
    return image


def arena(pos, angle):
    """Draw the graph over the robot footprints. Orientations use a white radial mark."""
    from PIL import Image, ImageDraw

    picture = Image.new("RGB", (1120, 1120), "white")
    g = ImageDraw.Draw(picture)
    left, right, largest = graph(pos)
    scale = 27  # 1080 pixels for the 40 cm arena
    radius = scale * DIAMETER / 2
    centres = 560 + pos * [scale, -scale]
    tips = centres + 21 * np.column_stack((np.cos(angle), -np.sin(angle)))
    for (x, y), active in zip(centres, largest):
        g.ellipse((x - radius, y - radius, x + radius, y + radius),
                  fill=PALE if active else MIST, outline="white", width=3)
    g.ellipse((20, 20, 1100, 1100), outline="#8495a2", width=4)
    for i, j in zip(left, right):
        g.line((*centres[i], *centres[j]), HIGHLIGHT if largest[i] else NORMAL,
               width=11 if largest[i] else 7)
    for (x, y), (u, v), active in zip(centres, tips, largest):
        g.ellipse((x - 30, y - 30, x + 30, y + 30),
                  HIGHLIGHT if active else NORMAL, outline="white", width=3)
        g.line((x, y, u, v), "white", width=5)
        g.ellipse((x - 4, y - 4, x + 4, y + 4), "white")
    return picture.resize((560, 560), Image.Resampling.LANCZOS)


def load(source):
    with np.load(source, allow_pickle=False) as data:
        panels = [panel(data, f"d40_w0_{name}") for name in MODELS]
        for p, a, _, _ in panels[1:]:
            if not np.allclose(p[0], panels[0][0][0]) or not np.allclose(a[0], panels[0][1][0]):
                raise ValueError("Both runs must start from the recorded state")
        return panels


def frame(panels, background, tick, number, clock):
    from PIL import ImageDraw

    k, offset = divmod(tick, PER_STEP)
    f, j = offset / PER_STEP, min(k + 1, STEPS)
    page = background.copy()
    g = ImageDraw.Draw(page)
    time = f"{(k + f)*STEP:.1f} / {SECONDS} с".replace(".", ",")
    g.text((W - 66, 79), time, INK, font=clock, anchor="rs")
    g.line((66, 116, 66 + (W - 132) * (k + f) / STEPS, 116), HIGHLIGHT, width=4)
    for x, (p, a, speed, fraction) in zip(CENTRES, panels):
        # Interpolation is for display only. Statistics use the completed 0.2 s steps.
        pos = (1 - f) * p[k] + f * p[j]
        angle = (1 - f) * a[k] + f * a[j]
        page.paste(arena(pos, angle), (x - 280, 233))
        v = f"{speed[k-1]:.2f} см/с".replace(".", ",") if k else "–"
        share = f"{fraction[k-1]*100:.1f} %".replace(".", ",") if k else "–"
        g.text((x + 265, 836), v, INK, font=number, anchor="rs")
        g.text((x + 265, 887), share, HIGHLIGHT, font=number, anchor="rs")
        if k:
            g.line((x - 265, 916, x - 265 + 530*fraction[k-1], 916), HIGHLIGHT, width=7)
    return page


def render(source, destination):
    panels, background, number, clock = load(source), layout(), font(32, True), font(38, True)
    destination.parent.mkdir(exist_ok=True, parents=True)
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-threads", "4", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(destination)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as video:
        for tick in range(STEPS * PER_STEP + 1):
            pixels = frame(panels, background, tick, number, clock).tobytes()
            video.stdin.write(pixels)
        for _ in range(2 * FPS - 1):
            video.stdin.write(pixels)
        video.stdin.close()
        if video.wait():
            raise RuntimeError("FFmpeg could not finalise the video")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/wall/traces.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/wall/RTJ_wall.mp4"))
    args = parser.parse_args()
    render(args.input, args.out)
