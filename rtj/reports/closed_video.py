"""Compare measured motion with pairwise rules fitted on two and three robots."""
import argparse
from itertools import chain
from pathlib import Path
import subprocess

import numpy as np

from rtj.reports.closed_view import CONTACT, DIAMETER, STEP

W, H = 1920, 1080
SECONDS, FPS, PLAYBACK = 50, 30, 2
STEPS = round(SECONDS / STEP)
PER_STEP = round(FPS * STEP / PLAYBACK)
CENTRES = (348, 960, 1572)
INK, GREY, RULE = "#20262b", "#545e65", "#d9dfe2"
BLUE, ORANGE = "#245494", "#bf542c"


def panel(data, n, key):
    """Cumulative means start at the first completed step."""
    p = data[f"n{n}_{key}_pos"][:STEPS + 1]
    a = data[f"n{n}_{key}_angle"][:STEPS + 1]
    if (p.shape != (STEPS + 1, n, 2) or a.shape != p.shape[:2]
            or not np.isfinite(p).all() or not np.isfinite(a).all()):
        raise ValueError(f"Expected {SECONDS} s of positions and headings for {key}")
    speed = np.linalg.norm(np.diff(p, axis=0), axis=-1).mean(axis=1) / STEP
    distance = np.linalg.norm(p[1:, :, None] - p[1:, None, :], axis=-1)
    i = np.arange(n)
    distance[:, i, i] = np.inf
    nearby = (distance < CONTACT).any(axis=-1).mean(axis=1)
    count = np.arange(1, STEPS + 1)
    return p, a, speed.cumsum() / count, nearby.cumsum() / count


def font(size, bold=False):
    from PIL import ImageFont

    try:
        face = "IBMPlexSans_700Bold.ttf" if bold else "IBMPlexSans_400Regular.ttf"
        return ImageFont.truetype(face, size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def layout(n):
    from PIL import Image, ImageDraw

    page = Image.new("RGB", (W, H), "white")
    g = ImageDraw.Draw(page)
    g.text((72, 81), f"Motion of {n} robots", INK, font=font(51, True), anchor="ls")
    g.text((960, 78), f"40 cm arena      PWM 20      {STEP:g} s steps",
           GREY, font=font(28), anchor="ms")
    g.text((1550, 78), f"{PLAYBACK}× playback", GREY, font=font(28), anchor="rs")
    g.line((72, 122, W - 72, 122), RULE, width=4)

    fit = "Pairwise rule fitted to three recordings"
    titles = (("Experiment", "Measured positions and headings"),
              ("Fit on 2 robots", fit), ("Fit on 3 robots", fit))
    for x, (title, subtitle) in zip(CENTRES, titles):
        g.text((x, 185), title, INK, font=font(37, True), anchor="ms")
        g.text((x, 225), subtitle, GREY, font=font(26), anchor="ms")
        g.text((x - 246, 855), "Mean speed", GREY, font=font(29), anchor="ls")
        g.text((x - 246, 905), "With a neighbour", GREY, font=font(29), anchor="ls")

    g.line((72, 948, W - 72, 948), RULE, width=2)
    note = font(25)
    g.text((72, 1018), "Initial rotation", GREY, font=note, anchor="ls")
    for x, colour, text in [(292, BLUE, "Counterclockwise"), (586, ORANGE, "Clockwise")]:
        g.ellipse((x - 11, 998, x + 11, 1020), colour)
        g.text((x + 23, 1018), text, INK, font=note, anchor="ls")
    g.text((W - 72, 998), "Averages include all robots and all completed steps.",
           GREY, font=note, anchor="rs")
    g.text((W - 72, 1035), f"Two robots count as neighbours if their centres are less than {CONTACT:.3f} cm apart.",
           GREY, font=note, anchor="rs")
    return page


def arena(pos, angle, colours):
    """Supersample the 40 cm arena and project coordinates with the y-axis pointing up."""
    from PIL import Image, ImageDraw

    picture = Image.new("RGB", (1120, 1120), "white")
    g = ImageDraw.Draw(picture)
    scale = 27  # 1080 pixels for 40 cm
    radius = scale * DIAMETER / 2
    g.ellipse((20, 20, 1100, 1100), outline="#69747b", width=4)
    centres = 560 + pos * [scale, -scale]
    tips = centres + .76 * radius * np.column_stack((np.cos(angle), -np.sin(angle)))
    for (x, y), (u, v), colour in zip(centres, tips, colours):
        g.ellipse((x - radius, y - radius, x + radius, y + radius), colour, "white", 3)
        g.line((x, y, u, v), "white", width=6)
        g.ellipse((x - 6, y - 6, x + 6, y + 6), "white")
    return picture.resize((560, 560), Image.Resampling.LANCZOS)


def frames(source, n):
    from PIL import ImageDraw

    with np.load(source, allow_pickle=False) as data:
        if ("train_n" not in data or "reference_n" not in data
                or (data["train_n"].item(), data["reference_n"].item()) != (2, 3)):
            raise ValueError("Expected the two-robot fit followed by the three-robot fit")
        spin = data[f"n{n}_spin"]
        if spin.shape != (n,) or not np.isfinite(spin).all():
            raise ValueError(f"Expected {n} initial spin rates")
        colours = [BLUE if s > 0 else ORANGE if s < 0 else GREY for s in spin]
        panels = [panel(data, n, key) for key in ("observed", "local", "reference_local")]
        observed_pos, observed_angle, _, _ = panels[0]
        for p, a, _, _ in panels[1:]:
            if not np.allclose(p[0], observed_pos[0]) or not np.allclose(a[0], observed_angle[0]):
                raise ValueError("Both simulations must use the recorded initial state")
    background = layout(n)
    number, clock = font(32, True), font(38, True)
    for tick in range(STEPS * PER_STEP + 1):
        k, offset = divmod(tick, PER_STEP)
        f, j = offset / PER_STEP, min(k + 1, STEPS)
        page = background.copy()
        g = ImageDraw.Draw(page)
        g.text((W - 72, 80), f"{(k + f) * STEP:.1f} / {SECONDS} s", INK, font=clock, anchor="rs")
        g.line((72, 122, 72 + (W - 144) * (k + f) / STEPS, 122), INK, width=4)
        for x, (p, a, speed, nearby) in zip(CENTRES, panels):
            # Only the display interpolates between samples. Angles are unwrapped in the archive.
            pos = (1 - f) * p[k] + f * p[j]
            angle = (1 - f) * a[k] + f * a[j]
            page.paste(arena(pos, angle, colours), (x - 280, 247))
            g.text((x + 246, 855), f"{speed[k - 1]:.2f} cm/s" if k else "–",
                   INK, font=number, anchor="rs")
            g.text((x + 246, 905), f"{nearby[k - 1]:.1%}" if k else "–",
                   INK, font=number, anchor="rs")
        yield page


def render(source, destination, n=40):
    movie = frames(source, n)
    first = next(movie)  # Verify the archive and requested model before opening the output.
    destination.parent.mkdir(exist_ok=True, parents=True)
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-threads", "4", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(destination)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as video:
        for page in chain((first,), movie):
            pixels = page.tobytes()
            video.stdin.write(pixels)
        for _ in range(2 * FPS - 1):
            video.stdin.write(pixels)
        video.stdin.close()
        if video.wait():
            raise RuntimeError("FFmpeg could not finalise the video")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/transfer/traces.npz"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--robots", type=int, default=40)
    args = parser.parse_args()
    destination = args.out or args.input.with_name(f"RTJ_N{args.robots}.mp4")
    render(args.input, destination, args.robots)
