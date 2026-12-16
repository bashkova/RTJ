"""Render a 50-second comparison from the saved tracks. Requires Pillow and FFmpeg."""
import argparse
from pathlib import Path
import subprocess

import numpy as np

from rtj.reports.closed_view import CONTACT, DIAMETER, STEP

W, H = 1600, 900
TICKS = 250
PLOTS = [("observed", "Recording", "Measured tracks"),
         ("local", "Local rule", "Deterministic simulation"),
         ("noisy", "Local rule + residuals", "Independent draws, seed 42")]
INK, GREY, LIGHT = "#122e44", "#4b6476", "#d9e3ea"
TEAL, ORANGE = "#087d77", "#bd552b"


def panel(data, n, key):
    p = data[f"n{n}_{key}_pos"][:TICKS+1]
    a = data[f"n{n}_{key}_angle"][:TICKS+1]
    v = np.linalg.norm(np.diff(p, axis=0), axis=-1).mean(axis=1)/STEP
    r = np.linalg.norm(p[1:, :, None] - p[1:, None, :], axis=-1)
    i = np.arange(n)
    r[:, i, i] = np.inf
    contacts = (r < CONTACT).any(axis=-1).mean(axis=1)
    return p, a, np.cumsum(v), np.cumsum(contacts)


def render(source, destination, n=40):
    from PIL import Image, ImageDraw, ImageFont

    def font(px, bold=False):
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", px)

    with np.load(source, allow_pickle=False) as data:
        colours = [TEAL if s > 0 else ORANGE if s < 0 else GREY for s in data[f"n{n}_spin"]]
        panels = [panel(data, n, k) for k, _, _ in PLOTS]
    background = Image.new("RGB", (W, H), "#f6f9fb")
    draw = ImageDraw.Draw(background)
    draw.text((50, 30), f"Swarm dynamics at N = {n}", INK, font=font(40, True))
    draw.text((52, 90), "0.20 s steps    /    40 cm arena    /    PWM 20    /    2× playback",
              GREY, font=font(21))
    draw.text((1545, 85), "SIMULATION TIME", GREY, font=font(17), anchor="ra")
    draw.line((50, 137, W-50, 137), LIGHT, width=5)
    xs = [282, 800, 1318]
    for x, (_, name, desc) in zip(xs, PLOTS):
        draw.text((x, 165), name, INK, font=font(27, True), anchor="ma")
        draw.text((x, 206), desc, GREY, font=font(19), anchor="ma")
        draw.text((x-180, 708), "Mean speed", GREY, font=font(19), anchor="la")
        draw.text((x-180, 749), "Contact fraction", GREY, font=font(19), anchor="la")
    draw.line((50, 806, W-50, 806), LIGHT, width=2)
    draw.text((50, 840), "Initial spin", GREY, font=font(19))
    for x, colour, text in [(177, TEAL, "Counterclockwise"), (410, ORANGE, "Clockwise")]:
        draw.ellipse((x, 842, x+18, 860), fill=colour)
        draw.text((x+28, 839), text, INK, font=font(19))
    draw.text((1545, 840), "Statistics average all robots and completed steps since launch.",
              GREY, font=font(19), anchor="ra")
    number, clock = font(22, True), font(36, True)
    destination.parent.mkdir(exist_ok=True, parents=True)
    command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", "20", "-i", "-", "-an", "-c:v", "libx264",
               "-threads", "4", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(destination)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as video:
        for tick in range(TICKS*2 + 1):
            k, f = tick // 2, (tick % 2) / 2
            frame = background.copy()
            pen = ImageDraw.Draw(frame)
            pen.text((1545, 32), f"{(k+f)*STEP:04.1f} s", INK, font=clock, anchor="ra")
            pen.line((50, 137, 50+(W-100)*(k+f)/TICKS, 137), TEAL, width=5)
            for x, (p, a, v, contacts) in zip(xs, panels):
                # Interpolation only smooths the animation. All scores use the actual 5 Hz data.
                j = min(k+1, TICKS)
                pos, angle = (1-f)*p[k]+f*p[j], (1-f)*a[k]+f*a[j]
                arena = Image.new("RGB", (900, 900), "#f6f9fb")
                g = ImageDraw.Draw(arena)
                g.ellipse((14, 14, 886, 886), "white", "#879aa4", 4)
                for radius in (109, 218, 327):
                    g.ellipse((450-radius, 450-radius, 450+radius, 450+radius), outline=LIGHT, width=2)
                r = 436 * DIAMETER / 40
                for (u, w), theta, colour in zip(pos, angle, colours):
                    cx, cy = 450 + u*21.8, 450 - w*21.8
                    g.ellipse((cx-r, cy-r, cx+r, cy+r), colour, "white", 3)
                    g.line((cx, cy, cx+.79*r*np.cos(theta), cy-.79*r*np.sin(theta)), "white", 6)
                    g.ellipse((cx-6, cy-6, cx+6, cy+6), "white")
                frame.paste(arena.resize((450, 450), Image.Resampling.LANCZOS), (x-225, 238))
                pen.text((x+180, 705), f"{v[k-1]/k:.2f} cm/s" if k else "–", INK, font=number, anchor="ra")
                pen.text((x+180, 746), f"{contacts[k-1]/k:.1%}" if k else "–", INK, font=number, anchor="ra")
            pixels = frame.tobytes()
            for _ in range(32 if k == TICKS else 1):
                video.stdin.write(pixels)
        video.stdin.close()
        if video.wait():
            raise RuntimeError("FFmpeg could not finalise the video")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/closed/traces.npz"))
    parser.add_argument("--out", type=Path, default=Path("runs/closed/RTJ_N40.mp4"))
    parser.add_argument("--robots", type=int, default=40)
    args = parser.parse_args()
    render(args.input, args.out, args.robots)
