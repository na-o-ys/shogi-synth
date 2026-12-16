"""Independent, seedable surface finishes. Colors are sRGB before lighting."""

import random
from functools import lru_cache

import numpy as np
from PIL import Image, ImageColor, ImageOps

from ..textures import ASSETS, GRAINS

ROLES = ("board", "pieces", "stand", "background")

# Pick a family before a tint, so that rare materials remain well represented.
WOOD = ("#ffdf9d", "#ead1a6", "#da985d", "#fff1ce", "#49281a", "#321c16")
PALE = ("#fffefa", "#f4f4f3", "#f9edcd", "#fff5dc")
DARK = ("#15171b", "#353941", "#143331", "#172947", "#401a2b")
COLOR = ("#a1dec2", "#84bff6", "#f7bc8d", "#ffc5d4", "#d6c0fa", "#f6da71")
PAINT = PALE + DARK + COLOR + ("#b2b5bc", "#137055", "#295291")
INK = ("#000000", "#341c11", "#102243", "#fffdf2", "#ffffff")
ACCENT = ("#b0151d", "#971d06", "#812500", "#ff6451", "#ff9928", "#ffeb47", "#5cfaff")


def luminance(rgb):
    def linear(c):
        v = c / 255
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    return sum(linear(c) * k for c, k in zip(rgb, (0.2126, 0.7152, 0.0722)))


def contrast(a, b):
    x, y = sorted((luminance(a), luminance(b)))
    return (y + 0.05) / (x + 0.05)


def tint(rgb, delta):
    return tuple(max(0, min(255, c + delta)) for c in rgb)


def sample(seed, role, promoted_color="red"):
    rng = random.Random(f"appearance:{role}:{seed}")
    choices = {
        "board": ("wood", "paper", "vinyl", "noise", "fabric", "stone"),
        "pieces": ("wood", "wood", "plastic", "plastic", "noise"),
        "stand": ("wood", "wood", "vinyl", "stone"),
        "background": ("wood", "fabric", "stone", "noise"),
    }
    kind = rng.choice(choices[role])
    palette = WOOD if kind == "wood" else PAINT
    base = ImageColor.getrgb(rng.choice(palette))
    rgb = tuple(max(0, min(255, c + rng.randint(-7, 7))) for c in base)
    strength = rng.randint(9, 27) if kind in ("wood", "stone") else rng.randint(3, 14)
    gloss = (
        rng.uniform(0.7, 1.0)
        if kind in ("plastic", "vinyl")
        else (rng.uniform(0.12, 0.8) if kind == "wood" else rng.uniform(0.02, 0.32))
    )

    def readable(colors):
        # Bound the entire grain, including its darkest and lightest texels.
        ends = [tint(rgb, d) for d in (-strength, strength)]
        return [
            c
            for c in colors
            if min(contrast(end, ImageColor.getrgb(c)) for end in ends) >= 4.5
        ]

    while not (inks := readable(INK)):
        strength -= 1
    ink = rng.choice(inks)
    surface = {
        "material": kind,
        "color": "#{:02x}{:02x}{:02x}".format(*rgb),
        "strength": strength,
        "texture": rng.randrange(8),
        "gloss": round(gloss, 3),
        "ink": ink,
    }
    if role == "pieces":
        if promoted_color == "black" and "#000000" in inks:
            surface["ink"] = ink = "#000000"
        accents = readable(ACCENT)
        surface["promoted"] = (
            rng.choice(accents)
            if promoted_color != "black" and accents and rng.random() < 0.8
            else ink
        )
    return surface


@lru_cache(maxsize=24)
def _grain(kind, variant):
    """Reusable neutral tiles. Color and grain amplitude are applied separately."""
    rng = np.random.default_rng(variant)
    size = 768

    def noise(n):
        values = rng.normal(128, 38, (n, n)).clip(0, 255).astype(np.uint8)
        return Image.fromarray(values).resize((size, size), Image.Resampling.BICUBIC)

    if kind in ("wood", "fabric"):
        source = (
            GRAINS[variant % len(GRAINS)] if kind == "wood" else "fabric_pattern_05"
        )
        with Image.open(ASSETS / (source + ".jpg")) as im:
            tile = ImageOps.autocontrast(im.convert("L"), cutoff=2).resize((size, size))
        return tile.transpose(Image.Transpose.ROTATE_90) if variant >= 4 else tile
    if kind == "stone":
        clouds = Image.blend(noise(10), noise(54), 0.4)
        return ImageOps.autocontrast(Image.blend(clouds, noise(380), 0.32), cutoff=1)
    if kind == "paper":
        return ImageOps.autocontrast(
            Image.blend(noise(90), noise(size), 0.72), cutoff=1
        )
    return noise(size)


def texture(surface, size):
    gray = _grain(surface["material"], surface["texture"]).resize(size)
    rgb = ImageColor.getrgb(surface["color"])
    strength = surface["strength"]
    lut = [
        tint(rgb, round((i / 127.5 - 1) * strength))[ch]
        for ch in range(3)
        for i in range(256)
    ]
    return gray.point(lut, "RGB")
