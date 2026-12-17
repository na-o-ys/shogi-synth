"""Textures in board coordinates. One grid cell measures 1 x 1.10."""

from pathlib import Path

import shogi
from PIL import Image, ImageDraw, ImageFont

from ..piece_sets import SETS, TTF, key_for, load_set
from ..positions import DY, X, Y
from ..textures import GRAINS, TWO, grain, ink, tokin
from .appearance import texture

THEMES = {
    "amber": ("#efba70", "#ffdf9a", "#49280e"),
    "mint": ("#a5d4be", "#fffbea", "#134634"),
    "ice": ("#bfd6e6", "#f8fcff", "#20324a"),
}
EXTRA = Path.home() / ".local/share/shogi-synth/fonts"


def resolve_font_path(font_name, font_file=None) -> Path | None:
    if font_file:
        path = Path(font_file)
    elif font_name in SETS:
        return None
    elif font_name in TTF:
        path = TTF[font_name]
    else:
        path = next(
            (
                p
                for p in sorted(EXTRA.glob(font_name + ".*"))
                if p.suffix in (".ttf", ".otf", ".ttc")
            ),
            None,
        )
        if path is None and font_name in ("gothic", "rounded"):
            path = next(
                Path("/System/Library/Fonts").glob(
                    "*角* W6.ttc" if font_name == "gothic" else "*丸* W4.ttc"
                ),
                None,
            )
    if not path or not path.is_file():
        raise ValueError(
            f"{font_name} unavailable: install in {EXTRA} or supply --font-file"
        )
    return path


def typeface(a):
    path = resolve_font_path(a.font, a.font_file)
    return ImageFont.truetype(path, 320) if path else None


def glyph(font, c):
    missing = bytes(font.getmask("\uffff"))
    alt = {
        "歩": "步",
        "将": "將",
        "銀": "银",
        "飛": "飞",
        "馬": "马",
        "龍": "龙",
        "車": "车",
    }
    for ch in dict.fromkeys((c, alt.get(c, c))):
        mask = font.getmask(ch)
        if mask.getbbox() and bytes(mask) != missing:
            return ch
    if c == "と":
        return None
    raise ValueError(f"Missing glyph {c} in {font.getname()}")


def piece(a, p, font, wood):
    _, fill, edge = THEMES[a.theme]
    k = p.piece_type
    color = (180, 25, 24) if k > 8 and a.promoted_color == "red" else (24, 16, 11)
    surface = getattr(a, "appearance", {}).get("pieces")
    if surface:
        edge = surface["ink"]
        color = surface["promoted"] if k > 8 else edge
    im = (
        wood.copy()
        if surface or a.piece in ("wood", "thin")
        else Image.new("RGB", (256, 256), fill if a.piece == "icon" else "#fff4d4")
    )
    if a.piece in ("icon", "magnet"):
        ImageDraw.Draw(im).line(
            [(5, 251), (251, 251), (220, 49), (128, 6), (36, 49), (5, 251)],
            edge,
            width=10 if a.piece == "icon" else 5,
            joint="curve",
        )
    if not font or k in (10, 11, 12):
        name = a.font if not font else "一字駒"
        im.paste(color, (0, 0, 256, 256), load_set(name)[key_for(p)])
        text = f"{name}/{key_for(p)}"
    else:
        text = (TWO if a.double else shogi.PIECE_JAPANESE_SYMBOLS)[k]
        if p.color:
            text = text.replace("玉", "王")
        text = "".join(glyph(font, c) or "" for c in text)
        if text:
            ink(im, font, text, color, 2)
        else:
            tokin(im, color, 2)
            text = "と (brush)"
    return im, text


def panel(w, h, color):
    return Image.new("RGB", (round(160 * w), round(160 * h)), color)


def write(im, x, y, text, size, color, flip=False):
    f = ImageFont.truetype(TTF["ShipporiMincho"], round(size * 160))
    if flip:
        im = im.transpose(Image.Transpose.ROTATE_180)
    ImageDraw.Draw(im).text(
        (im.width / 2 + x * 160, im.height / 2 - y * 160),
        text,
        color,
        font=f,
        anchor="mm",
        stroke_width=1,
    )
    return im.transpose(Image.Transpose.ROTATE_180) if flip else im


def board_texture(a, w, h, rng):
    color, _, ink = THEMES[a.theme]
    im = panel(w, h, color)
    surface = getattr(a, "appearance", {}).get("board")
    if surface:
        im = texture(surface, im.size)
        ink = surface["ink"]
    elif a.board == "paper":
        im = panel(w, h, "#faf7eb" if a.theme == "amber" else color)
    elif a.board == "wood":
        im = grain(rng, rng.choice(GRAINS), (226, 167, 91), 1600).resize(im.size)
    elif a.board == "sheet":
        im = panel(w, h, "#f6d994" if a.theme == "amber" else color)
    d = ImageDraw.Draw(im)

    def pt(x, y):
        return (im.width / 2 + x * 160, im.height / 2 - y * 160)

    for i in range(10):
        x, y = i - X, Y - i * DY
        width = 6 if i in (0, 9) else 3
        d.line([pt(x, Y), pt(x, -Y)], ink, width)
        d.line([pt(-X, y), pt(X, y)], ink, width)
        if i < 9 and a.coordinates:
            write(im, x + 0.5, Y + 0.19, str(9 - i), 0.26, ink)
            write(im, X + 0.19, y - DY / 2, "一二三四五六七八九"[i], 0.24, ink)
    for x in (-1.5, 1.5):
        for y in (-1.65, 1.65):
            d.circle(pt(x, y), 10, ink)
    return im


def tag(a, n):
    im = Image.new("RGB", (256, 256), "#bf2529" if a.tag == "red" else "#122335")
    s = ("×" if a.tag == "times" else "") + str(n)
    f = ImageFont.truetype(TTF["ShipporiMincho"], 185)
    mask = Image.new("L", (800, 400))
    ImageDraw.Draw(mask).text((40, 20), s, 255, font=f, stroke_width=6)
    im.paste("white", (36, 38, 220, 218), mask.crop(mask.getbbox()).resize((184, 180)))
    return im
