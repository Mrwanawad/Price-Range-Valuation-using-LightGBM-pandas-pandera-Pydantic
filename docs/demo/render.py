"""Render docs/demo.gif from the real output of scripts/demo.py.

python docs/demo/render.py   (needs Pillow, ffmpeg and uv on PATH; Windows fonts)

Each beat types a command, runs it for real, and draws the captured output on a terminal window.
"""

import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / "docs" / "demo" / "build"
OUT = ROOT / "docs" / "demo.gif"
FONTS = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
LOCAL_FONTS = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts"

BEATS = [
    ("contract", "Messy prices caught at the door"),
    ("plan", "Installments compared in present value"),
    ("inflation", "Inflation taken out of the target"),
    ("band", "Fair band and market flag"),
    ("splits", "Where it works, where it fails"),
]

W, H = 1200, 400
PAPER, INK, MUTED = (244, 240, 232), (31, 35, 40), (110, 104, 96)
TERM, RED, GREEN, BRASS = (252, 251, 248), (158, 45, 38), (46, 104, 58), (150, 112, 52)
FPS = 12


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for d in (FONTS, LOCAL_FONTS):
        if (d / name).exists():
            return ImageFont.truetype(str(d / name), size)
    raise FileNotFoundError(name)


MONO, MONO_B = font("consola.ttf", 17), font("consolab.ttf", 17)
LABEL, NUM = font("timesbd.ttf", 24), font("GFSDidot-Regular.ttf", 34)
TITLE = font("timesbd.ttf", 15)


def run_step(step: str) -> list[str]:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "VIRTUAL_ENV": ""}
    out = subprocess.run(
        ["uv", "run", "python", "scripts/demo.py", step],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout
    return out.rstrip("\n").splitlines()


def line_color(text: str):
    if any(k in text for k in ("REJECTED", " miss", "worse than guessing")):
        return RED
    if text.rstrip().endswith((" ok", "accepted")):
        return GREEN
    return INK


def frame(n: int, caption: str, cmd: str, lines: list[str]) -> Image.Image:
    im = Image.new("RGB", (W, H), PAPER)
    d = ImageDraw.Draw(im)
    x0, y0, x1, y1 = 40, 28, W - 40, H - 92
    d.rounded_rectangle((x0 + 3, y0 + 5, x1 + 3, y1 + 5), 10, fill=(225, 219, 208))
    d.rounded_rectangle((x0, y0, x1, y1), 10, fill=TERM, outline=(214, 207, 195))
    d.rounded_rectangle((x0, y0, x1, y0 + 34), 10, fill=(234, 229, 220))
    d.rectangle((x0, y0 + 24, x1, y0 + 34), fill=(234, 229, 220))
    for i, c in enumerate([(196, 98, 84), (204, 164, 82), (112, 150, 96)]):
        d.ellipse((x0 + 16 + i * 20, y0 + 11, x0 + 28 + i * 20, y0 + 23), fill=c)
    d.text(((x0 + x1) / 2, y0 + 17), "price-range-valuation", font=TITLE, fill=MUTED, anchor="mm")
    y = y0 + 52
    d.text((x0 + 22, y), "$", font=MONO_B, fill=BRASS)
    d.text((x0 + 42, y), cmd, font=MONO_B, fill=INK)
    for ln in lines:
        y += 27
        d.text((x0 + 22, y), ln, font=MONO_B if ln[:1].isdigit() else MONO, fill=line_color(ln))
    d.text((x0 + 4, H - 46), f"{n:02d}", font=NUM, fill=BRASS, anchor="lm")
    d.text((x0 + 62, H - 44), caption, font=LABEL, fill=INK, anchor="lm")
    return im


def main() -> None:
    shutil.rmtree(BUILD, ignore_errors=True)
    (BUILD / "f").mkdir(parents=True)
    shots: list[tuple[Image.Image, float]] = []
    for n, (step, caption) in enumerate(BEATS, 1):
        cmd = f"uv run python scripts/demo.py {step}"
        lines = run_step(step)
        shots.append((frame(n, caption, "", []), 0.5))
        for k in range(4, len(cmd) + 1, 4):
            shots.append((frame(n, caption, cmd[:k], []), 1 / FPS))
        shots.append((frame(n, caption, cmd, []), 0.35))
        for k in range(1, len(lines) + 1):
            shots.append((frame(n, caption, cmd, lines[:k]), 0.12))
        shots.append((frame(n, caption, cmd, lines), 2.6 + 0.15 * len(lines)))
    concat = []
    for i, (im, dur) in enumerate(shots):
        p = BUILD / "f" / f"{i:04d}.png"
        im.save(p)
        concat += [f"file '{p.as_posix()}'", f"duration {dur:.3f}"]
    concat.append(f"file '{p.as_posix()}'")
    (BUILD / "list.txt").write_text("\n".join(concat) + "\n", encoding="utf-8")
    src = ["-f", "concat", "-safe", "0", "-i", str(BUILD / "list.txt")]
    vf = f"fps={FPS}"
    pal = BUILD / "palette.png"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", *src, "-vf", f"{vf},palettegen=max_colors=64", str(pal)],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            *src,
            "-i",
            str(pal),
            "-lavfi",
            f"{vf}[x];[x][1:v]paletteuse=dither=none",
            str(OUT),
        ],
        check=True,
    )
    print(f"{OUT} {OUT.stat().st_size / 1e6:.2f} MB, {sum(d for _, d in shots):.1f} s")


if __name__ == "__main__":
    main()
