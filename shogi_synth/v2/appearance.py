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
        "background": ("wood", "fabric", "stone", "noise", "geometric"),
    }
    kind = rng.choice(choices[role])
    palette = WOOD if kind == "wood" else PAINT
    base = ImageColor.getrgb(rng.choice(palette))
    rgb = tuple(max(0, min(255, c + rng.randint(-7, 7))) for c in base)
    strength = (
        rng.randint(14, 34)
        if kind == "geometric"
        else (rng.randint(9, 27) if kind in ("wood", "stone") else rng.randint(3, 14))
    )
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
    if kind == "geometric":
        # 8 procedural geometric tabletop/cloth/tile/tatami-border patterns (LRU-cached, 0 ms/frame)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        mode = int(variant) % 8
        if mode == 0:
            # Checkerboard / ichimatsu cloth
            cell = 48.0
            pat = (((np.floor(xx / cell) + np.floor(yy / cell)) % 2) * 210.0 + 22.0)
        elif mode == 1:
            # Square tiles with grout lines
            cell = 64.0
            grout = ((xx % cell) < 4.0) | ((yy % cell) < 4.0)
            pat = np.where(grout, 30.0, 215.0)
        elif mode == 2:
            # Fine stripes
            period = 32.0
            pat = np.where((xx % period) < (period * 0.45), 220.0, 45.0)
        elif mode == 3:
            # Diamond / tatami-border lattice
            u = (xx + yy) / 48.0
            v = (xx - yy) / 48.0
            edge = (np.abs(u - np.round(u)) < 0.08) | (np.abs(v - np.round(v)) < 0.08)
            fill = ((np.floor(u) + np.floor(v)) % 2) * 100.0 + 95.0
            pat = np.where(edge, 25.0, fill)
        elif mode == 4:
            # Polka dots tablecloth
            cell = 48.0
            dx = (xx % cell) - cell * 0.5
            dy = (yy % cell) - cell * 0.5
            pat = np.where((dx * dx + dy * dy) < (cell * 0.24) ** 2, 35.0, 225.0)
        elif mode == 5:
            # Tartan / gingham plaid
            c = 64.0
            sx = ((xx % c) < 22.0).astype(np.float32) + ((xx % c) < 6.0).astype(np.float32) * 0.5
            sy = ((yy % c) < 22.0).astype(np.float32) + ((yy % c) < 6.0).astype(np.float32) * 0.5
            pat = 230.0 - (sx + sy) * 65.0
        elif mode == 6:
            # Herringbone weave
            c = 32.0
            band = (np.floor(xx / c) % 2) * 2.0 - 1.0
            phase = ((yy + band * (xx % c)) % c) / c
            pat = np.where(phase < 0.5, 215.0, 65.0)
        else:
            # 45-deg cross-hatch grid
            u = (xx + yy) % 44.0
            v = (xx - yy) % 44.0
            pat = np.where((u < 5.0) | (v < 5.0), 30.0, 220.0)
        # Mild micro-grain so surfaces look tactile rather than synthetic flat vectors
        pat = np.clip(pat + rng.normal(0.0, 7.0, (size, size)), 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(pat, mode="L")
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
