"""Load the binary ink masks and relative piece sizes for each set."""

import json
from functools import lru_cache
from pathlib import Path

import shogi
from PIL import Image

ROOT = Path(__file__).resolve().parent / "assets" / "pieces"
SETS = json.loads((ROOT / "sizes.json").read_text())
# Row-major order in each 5 by 3 mask sheet.
ORDER = (
    "K",
    "k",
    "R",
    "B",
    "G",
    "S",
    "N",
    "L",
    "P",
    "+R",
    "+B",
    "+S",
    "+N",
    "+L",
    "+P",
)


def key_for(piece):
    if piece.piece_type == shogi.KING:
        return "K" if piece.color == shogi.WHITE else "k"
    return piece.symbol().upper()


@lru_cache(maxsize=9)
def load_set(name):
    with Image.open(ROOT / f"{name}.png") as sheet:
        if sheet.mode != "1" or sheet.size != (1280, 768):
            raise ValueError(f"Invalid mask sheet: {name}")
        faces = {}
        for i, symbol in enumerate(ORDER):
            x, y = i % 5 * 256, i // 5 * 256
            faces[symbol] = sheet.crop((x, y, x + 256, y + 256)).convert("L")
        return faces


def dimensions(name, piece):
    """Use the same dimensions for both sides of a physical piece."""
    return tuple(SETS[name][key_for(piece).lstrip("+")])


TTF = {p.stem.removesuffix("-Regular"): p for p in sorted(ROOT.parent.glob("*.ttf"))}
FONTS = (*SETS, *TTF)
