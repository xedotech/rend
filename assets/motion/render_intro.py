#!/usr/bin/env python3
"""Render Rend's original 60-second research-film introduction.

Requires Pillow, NumPy and ffmpeg. The imagery is procedural; no product
screens, benchmarks, third-party footage or copied brand assets are used.
"""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


WIDTH, HEIGHT, FPS, SECONDS = 1280, 720, 24, 60
FRAMES = FPS * SECONDS
INK = (229, 235, 243)
MUTED = (117, 131, 148)
BLUE = (65, 169, 255)
MINT = (103, 231, 219)
FONT = "/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf"
BOLD = "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf"
if not Path(FONT).exists():
    FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
if not Path(BOLD).exists():
    BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONTS = {size: ImageFont.truetype(BOLD, size) for size in (30, 45, 60, 68, 84, 106)}
SMALL = ImageFont.truetype(FONT, 19)
BODY = ImageFont.truetype(FONT, 27)


def smooth(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def fade(local: float, duration: float = 10.0) -> float:
    return smooth(local / 1.2) * smooth((duration - local) / 1.1)


def color(rgb: tuple[int, int, int], alpha: float) -> tuple[int, int, int]:
    return tuple(int(x * max(0, min(1, alpha))) for x in rgb)


def background() -> Image.Image:
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    d = np.sqrt(((xx - WIDTH * .72) / WIDTH) ** 2 + ((yy - HEIGHT * .42) / HEIGHT) ** 2)
    light = np.clip(1 - d * 1.5, 0, 1)
    arr = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    arr[..., 0] = 5 + (light * 4).astype(np.uint8)
    arr[..., 1] = 9 + (light * 10).astype(np.uint8)
    arr[..., 2] = 16 + (light * 18).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


BASE = background()
RNG = np.random.default_rng(29)
DUST = [(int(x), int(y), float(p)) for x, y, p in zip(
    RNG.integers(0, WIDTH, 105), RNG.integers(0, HEIGHT, 105), RNG.random(105)
)]


def typography(draw: ImageDraw.ImageDraw, x: int, y: int, line: str,
               size: int = 60, opacity: float = 1.0, accent: bool = False) -> None:
    draw.text((x, y), line, font=FONTS[size], fill=color(MINT if accent else INK, opacity))


def chrome(draw: ImageDraw.ImageDraw, seconds: float, scene: int) -> None:
    draw.text((58, 45), "R E N D  /  R E S E A R C H   F I L M", font=SMALL, fill=(112, 133, 150))
    draw.text((WIDTH - 165, 45), f"0{scene + 1} / 06", font=SMALL, fill=(112, 133, 150))
    draw.line((58, HEIGHT - 52, WIDTH - 58, HEIGHT - 52), fill=(37, 54, 67), width=1)
    draw.line((58, HEIGHT - 52, 58 + int((WIDTH - 116) * seconds / SECONDS), HEIGHT - 52),
              fill=BLUE, width=2)
    draw.text((58, HEIGHT - 39), f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d} / 01:00",
              font=SMALL, fill=(95, 116, 135))


def project(points: np.ndarray, angle: float, tilt: float, cx: int, cy: int,
            zoom: float = 610) -> tuple[np.ndarray, np.ndarray]:
    ca, sa = math.cos(angle), math.sin(angle)
    ct, st = math.cos(tilt), math.sin(tilt)
    x = points[:, 0] * ca - points[:, 2] * sa
    z = points[:, 0] * sa + points[:, 2] * ca
    y = points[:, 1] * ct - z * st
    z2 = points[:, 1] * st + z * ct
    depth = np.clip(z2 + 6, 2, None)
    return np.column_stack((cx + zoom * x / depth, cy + zoom * y / depth)), depth


U, V = np.meshgrid(np.linspace(0, 2 * np.pi, 65), np.linspace(0, 2 * np.pi, 17))
TORUS = np.column_stack((((2 + .53 * np.cos(V)) * np.cos(U)).ravel(),
                         (.53 * np.sin(V)).ravel(),
                         ((2 + .53 * np.cos(V)) * np.sin(U)).ravel()))


def torus(draw: ImageDraw.ImageDraw, seconds: float, x: int, y: int,
          scale: float = 1.0, brightness: float = 1.0) -> None:
    pts, depth = project(TORUS * scale, seconds * .23, .36 + .18 * math.sin(seconds * .15), x, y)
    pts = pts.reshape(17, 65, 2)
    dep = depth.reshape(17, 65)
    for i in range(17):
        for j in range(64):
            d = float(dep[i, j])
            a = brightness * (1.0 - .45 * min(1.0, max(0, (d - 3) / 5)))
            c = color(MINT if i % 4 == 0 else BLUE, a * .68)
            draw.line((*pts[i, j], *pts[i, j + 1]), fill=c, width=2 if i % 4 == 0 else 1)
    for j in range(0, 65, 4):
        for i in range(16):
            draw.line((*pts[i, j], *pts[i + 1, j]), fill=color(BLUE, brightness * .28), width=1)
    for i in range(0, 17, 4):
        for j in range(0, 65, 8):
            px, py = pts[i, j]
            r = max(1.5, 4.4 / dep[i, j] * 5)
            draw.ellipse((px-r, py-r, px+r, py+r), fill=color(INK, brightness * .8))


def lattice(draw: ImageDraw.ImageDraw, seconds: float) -> None:
    origin = np.array([1.0, .25, 0.0])
    for layer in range(11):
        z = (layer - 5) * .32
        corners = np.array([[-1.7, -.95, z], [1.7, -.95, z],
                            [1.7, .95, z], [-1.7, .95, z]]) + origin
        pts, dep = project(corners, seconds * .055, .22, 805, 365, 670)
        a = .18 + .5 * (1 - abs(layer - ((seconds - 10) * .8 % 11)) / 11)
        for k in range(4):
            draw.line((*pts[k], *pts[(k + 1) % 4]), fill=color(MINT if layer == 5 else BLUE, a), width=2)
        for j in range(7):
            xx = -1.4 + j * .47
            point, _ = project(np.array([[xx, .8, z]]) + origin, seconds * .055, .22, 805, 365, 670)
            px, py = point[0]
            draw.ellipse((px-2, py-2, px+2, py+2), fill=color(INK, a))


def rails(draw: ImageDraw.ImageDraw, seconds: float) -> None:
    for rail in range(6):
        points = []
        for j in range(92):
            phase = j / 91
            px = 410 + phase * 780
            py = 135 + rail * 76 + 40 * math.sin(phase * 5 + rail * .42 + seconds * .27)
            points.append((px, py))
        draw.line(points, fill=(22 + rail * 3, 74 + rail * 5, 100 + rail * 6), width=2)
        for packet in range(3):
            p = ((seconds - 20) * (.09 + rail * .006) + packet / 3 + rail * .13) % 1
            px = 410 + p * 780
            py = 135 + rail * 76 + 40 * math.sin(p * 5 + rail * .42 + seconds * .27)
            radius = 4 + 5 * (1 - abs(p - .5))
            draw.ellipse((px-radius*2, py-radius*2, px+radius*2, py+radius*2),
                         fill=(15, 61, 75))
            draw.ellipse((px-radius, py-radius, px+radius, py+radius), fill=MINT)


def topology(draw: ImageDraw.ImageDraw, seconds: float) -> None:
    labels = ["PC", "WORKSTATION", "MAC", "RACK", "DATA CENTER"]
    positions = [(650, 232), (789, 159), (1058, 262), (733, 406), (1027, 510)]
    edges = [(0, 1), (1, 2), (0, 3), (3, 4), (1, 4), (2, 4)]
    for a, b in edges:
        x1, y1 = positions[a]
        x2, y2 = positions[b]
        draw.line((x1, y1, x2, y2), fill=(32, 84, 107), width=2)
        p = ((seconds - 30) * .22 + a * .16) % 1
        x, y = x1 + (x2-x1)*p, y1 + (y2-y1)*p
        draw.ellipse((x-4, y-4, x+4, y+4), fill=MINT)
    for i, (x, y) in enumerate(positions):
        r = 16 + 3 * math.sin(seconds * 2.2 + i)
        draw.ellipse((x-r*1.6, y-r*1.6, x+r*1.6, y+r*1.6), outline=(34, 83, 105), width=2)
        draw.ellipse((x-r, y-r, x+r, y+r), fill=(18, 61, 78), outline=MINT if i == 0 else BLUE, width=2)
        draw.text((x+26, y-10), labels[i], font=SMALL, fill=INK)


def instrument(draw: ImageDraw.ImageDraw, seconds: float) -> None:
    labels = ["DECLARED LIMIT", "RESIDENT PEAK", "USEFUL WORK", "LATENCY COST"]
    for i, label in enumerate(labels):
        y = 160 + i * 102
        draw.text((650, y), label, font=SMALL, fill=INK)
        draw.rounded_rectangle((650, y + 35, 1140, y + 47), radius=6, fill=(25, 46, 59))
        w = 120 + int(230 * (.5 + .5 * math.sin((seconds - 40) * .5 + i * 1.5)))
        draw.rounded_rectangle((650, y + 35, 650 + w, y + 47), radius=6, fill=BLUE if i < 2 else MINT)
        draw.text((1150, y+22), "—", font=BODY, fill=MUTED)
    draw.text((650, 595), "Illustrative motion · No benchmark values", font=SMALL, fill=MUTED)


def scene_text(draw: ImageDraw.ImageDraw, scene: int, local: float) -> None:
    alpha = fade(local)
    if scene == 0:
        typography(draw, 76, 268, "REND", 106, alpha)
        draw.text((81, 396), "KEEP THE MACHINE.", font=BODY, fill=color(MUTED, alpha))
        draw.text((81, 430), "SCALE THE SOFTWARE.", font=BODY, fill=color(MUTED, alpha))
    elif scene == 1:
        typography(draw, 76, 265, "CAPACITY", 68, alpha)
        typography(draw, 76, 343, "WITH CONTROL.", 45, alpha, True)
        draw.text((80, 421), "Place the right work in the right memory.", font=BODY, fill=color(MUTED, alpha))
    elif scene == 2:
        typography(draw, 76, 296, "WHAT STAYS.", 60, alpha)
        typography(draw, 76, 370, "WHAT MOVES.", 45, alpha, True)
        draw.text((80, 445), "Weights  /  experts  /  conversation state", font=BODY, fill=color(MUTED, alpha))
    elif scene == 3:
        typography(draw, 76, 294, "ONE IDEA.", 68, alpha)
        typography(draw, 76, 372, "MANY SCALES.", 45, alpha, True)
        draw.text((80, 455), "Personal systems to operator-managed fleets.", font=BODY, fill=color(MUTED, alpha))
    elif scene == 4:
        typography(draw, 76, 292, "PROVE IT.", 68, alpha)
        draw.text((80, 391), "Every task. Every limit.", font=BODY, fill=color(MUTED, alpha))
        draw.text((80, 430), "Include the cost.", font=BODY, fill=color(MUTED, alpha))
    else:
        typography(draw, 76, 268, "REND", 106, alpha)
        typography(draw, 82, 390, "KEEP THE MACHINE.", 45, alpha)
        typography(draw, 82, 445, "SCALE THE SOFTWARE.", 45, alpha, True)
        draw.text((84, 548), "A platform in development · Results require measurement", font=SMALL,
                  fill=color(MUTED, alpha))


def render_frame(index: int) -> Image.Image:
    seconds = index / FPS
    scene = min(5, int(seconds // 10))
    local = seconds - scene * 10
    im = BASE.copy()
    draw = ImageDraw.Draw(im)
    for x, y, p in DUST:
        v = 22 + int(36 * p * (.5 + .5 * math.sin(seconds * .7 + p * 12)))
        draw.point((x, y), fill=(v//2, v, v+8))
    if scene in (0, 5):
        torus(draw, seconds, 884, 358, .82 if scene == 0 else .94, .8)
    elif scene == 1:
        lattice(draw, seconds)
    elif scene == 2:
        rails(draw, seconds)
    elif scene == 3:
        topology(draw, seconds)
    else:
        instrument(draw, seconds)
    # Local black veil keeps typography legible without making geometry static.
    veil = Image.new("RGBA", (680, HEIGHT), (4, 9, 16, 145))
    im.paste(veil, (0, 0), veil)
    draw = ImageDraw.Draw(im)
    scene_text(draw, scene, local)
    chrome(draw, seconds, scene)
    return im


def write_sound(path: Path) -> None:
    sample_rate = 48000
    n = sample_rate * SECONDS
    t = np.arange(n, dtype=np.float32) / sample_rate
    signal = np.zeros(n, np.float32)
    # Low, original ambient bed with soft harmonics; no speech or sampled music.
    for hz, amp in ((55.0, .12), (82.41, .08), (110.0, .04), (164.81, .025)):
        signal += amp * np.sin(2 * np.pi * hz * t + .15 * np.sin(t * .27))
    signal *= .75 + .18 * np.sin(t * .33)
    for beat in (0, 10, 20, 30, 40, 50):
        start = int(beat * sample_rate)
        length = min(n - start, int(sample_rate * 1.8))
        tt = np.arange(length, dtype=np.float32) / sample_rate
        signal[start:start+length] += .09 * np.sin(2*np.pi*(196*tt + 24*tt*tt)) * np.exp(-tt*2.8)
    envelope = np.minimum(1, t / 2) * np.minimum(1, (SECONDS - t) / 2)
    pcm = (np.clip(signal * envelope, -.95, .95) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("rend-intro-60s.mp4"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        sound = Path(tmp) / "sound.wav"
        write_sound(sound)
        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                   "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
                   "-i", "pipe:0", "-i", str(sound), "-c:v", "libx264", "-preset", "fast",
                   "-crf", "24", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                   "-t", str(SECONDS), "-movflags", "+faststart", str(out)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
            assert proc.stdin is not None
            for frame in range(FRAMES):
                try:
                    proc.stdin.write(render_frame(frame).tobytes())
                except BrokenPipeError as exc:
                    raise RuntimeError("ffmpeg stopped before rendering completed") from exc
                if frame % (FPS * 5) == 0:
                    print(f"Rendered {frame // FPS:02d}/{SECONDS}s", flush=True)
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("ffmpeg failed")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
