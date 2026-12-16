"""Board and piece textures shared by Blender and Metal."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ASSETS = Path(__file__).resolve().parent / "assets"
GRAINS = ["fine_grained_wood", "kitchen_wood", "lacquered_cherry_wood", "plywood"]
TWO = [
    "",
    "歩兵",
    "香車",
    "桂馬",
    "銀将",
    "金将",
    "角行",
    "飛車",
    "玉将",
    "と",
    "金",
    "金",
    "金",
    "龍馬",
    "龍王",
]


def grain(rng, source, color, size):
    gray = Image.open(ASSETS / (source + ".jpg")).convert("L")
    if rng.random() < 0.5:
        gray = gray.transpose(Image.Transpose.ROTATE_90)
    gray = ImageOps.autocontrast(gray, cutoff=1).resize((size, size))
    contrast = rng.uniform(0.09, 0.24)
    lut = [min(255, round(c + (i - 128) * contrast)) for c in color for i in range(256)]
    return gray.point(lut, "RGB")


def tokin(im, color, bold):
    # A continuous brush path with a thin return stroke and a broad final sweep.
    mask = Image.new("L", (768, 768))
    draw = ImageDraw.Draw(mask)
    start = (80, 48, 3)
    for c1, c2, end in [
        ((120, 47, 18), (141, 94, 10), (119, 122, 6)),
        ((101, 150, 5), (83, 116, 4), (154, 91, 11)),
        ((218, 65, 17), (166, 113, 6), (117, 143, 8)),
        ((41, 189, 13), (97, 222, 22), (197, 190, 5)),
    ]:
        for t in np.linspace(0, 1, 160):
            v = 1 - t
            x, y, r = [
                v**3 * a + 3 * v * v * t * b + 3 * v * t * t * c + t**3 * d
                for a, b, c, d in zip(start, c1, c2, end)
            ]
            r += bold * 0.35
            draw.ellipse(
                tuple(round(3 * i) for i in (x - r, y - r, x + r, y + r)), fill=255
            )
        start = end
    im.paste(color, (0, 0, 256, 256), mask.resize(im.size, Image.Resampling.LANCZOS))


def ink(im, font, chars, color, bold):
    for i, ch in enumerate(chars):
        mask = Image.new("L", (420, 420))
        ImageDraw.Draw(mask).text(
            (210, 210), ch, 255, font=font, anchor="mm", stroke_width=bold
        )
        mask = mask.crop(mask.getbbox())
        if len(chars) == 1:
            rect = (46, 55, 210, 224)
        elif i == 0:
            rect = (61, 39, 195, 137)
        else:
            rect = (48, 143, 208, 237)
        x, y, r, b = rect
        im.paste(color, rect, mask.resize((r - x, b - y), Image.Resampling.LANCZOS))
