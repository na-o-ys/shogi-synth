"""Opt-in Metal table scenes. Existing CLI presets never enable this module."""

import math
import random

from PIL import Image, ImageDraw

from . import appearance


def configure(a):
    if a.renderer != "metal" or a.board != "wood" or a.mount != "table":
        raise ValueError("Indoor lighting requires a Metal table with a wooden board")
    rng = random.Random(f"room:{a.seed}")
    # Off-axis window, sometimes behind the board to allow grazing specular light.
    az = math.radians(a.azimuth) + rng.choice((-1, 1)) * rng.uniform(0.4, math.pi)
    radius = rng.uniform(3, 12)
    wood = rng.random() < 0.6
    bg = appearance.sample(a.seed, "background")
    bg.update(
        material="wood" if wood else "fabric",
        color=rng.choice(
            ("#6b4029", "#91614a", "#55301c", "#b88356")
            if wood
            else ("#b6a375", "#c4b98b", "#91825f", "#999573")
        ),
        strength=rng.randint(22, 56),
        gloss=rng.uniform(0.12, 0.6) if wood else 0.05,
    )
    if not hasattr(a, "appearance"):
        a.appearance = {}
    a.appearance["background"] = bg
    a.indoor = {
        "window": (radius * math.sin(az), -radius * math.cos(az), rng.uniform(6, 15)),
        "depth": rng.uniform(0.19, 0.4)
        if getattr(a, "fold_deg", 0)
        else rng.choice((0.18, 0.25, 0.47, 0.72, 1.1, 1.65, 2.4)),
        "wall": rng.choice(("#e4d5bb", "#cfba95", "#aaa686", "#f1ddb7")),
        "distance": rng.uniform(15, 30),
    }


def mat_tile(image):
    # Border a woven mat along its long edge. Repetition happens in world space.
    tile = image.copy()
    pen = ImageDraw.Draw(tile)
    for x in (0, tile.width // 2):
        pen.rectangle((x, 0, x + 13, tile.height), "#464837")
        for dx in (2, 10):
            pen.line((x + dx, 0, x + dx, tile.height), "#827657", 2)
    return tile


def add_walls(mesh, a, z):
    # Only the two walls beyond the board. Backdrop meshes are excluded from
    # camera fitting and never intercept the ray from camera to a piece.
    angle = math.radians(a.azimuth)
    distance = a.indoor["distance"]
    for axis, direction in enumerate((math.sin(angle), -math.cos(angle))):
        side = -math.copysign(1.0, direction)
        for height, inset, color in ((24, 0, a.indoor["wall"]), (1.2, 0.12, "#794732")):
            pos = [0.0, 0.0]
            pos[axis] = side * (distance - inset)
            size = [180.0, 180.0]
            size[axis] = 0.2
            tex = mesh.memo(
                ("wall", color), lambda color=color: Image.new("RGB", (8, 8), color)
            )
            mesh.box("Backdrop wall", *pos, z, *size, height, (tex, False), 0)
