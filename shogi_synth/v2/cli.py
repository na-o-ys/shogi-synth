"""Paired Cycles and Metal scene generator for domain experiments."""

import argparse
import multiprocessing
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from ..piece_sets import FONTS
from .hands import AXES
from .positions import boards

PRESETS = {
    "physical": ("wood", "wood", "stands", "individual", "perspective", 53, 12, "錦旗"),
    "display": (
        "sheet",
        "magnet",
        "sides",
        "individual",
        "perspective",
        83,
        -3,
        "YujiSyuku",
    ),
    "app": ("screen", "icon", "bars", "badge", "ortho", 90, 0, "gothic"),
    "tagged": ("wood", "wood", "stands", "badge", "perspective", 53, 12, "錦旗"),
}
OPTIONS = {
    "board": ("wood", "sheet", "screen"),
    "piece": ("wood", "thin", "magnet", "icon"),
    "hands": ("stands", "sides", "bars"),
    "counts": ("individual", "badge", "stack"),
    "projection": ("ortho", "perspective"),
    "elevation": float,
    "azimuth": float,
    "font": (*FONTS, "gothic", "rounded", "cursive", "seal"),
}


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--renderer",
        choices=("cycles", "fast", "metal"),
        default="fast",
        help="Blender fast (default), denoised cycles, or macOS metal",
    )
    p.add_argument(
        "--jobs", type=int, default=1, help="Worker processes, e.g. 4 for fast"
    )
    p.add_argument(
        "--passes", action="store_true", help="Save object IDs and camera depth (metal)"
    )
    p.add_argument("directory", type=Path, nargs="?")
    p.add_argument(
        "--sfen-only",
        action="store_true",
        help="Print one SFEN per line without Blender",
    )
    p.add_argument(
        "--position",
        choices=("legacy", "suisho"),
        help="Move sampler (default: legacy)",
    )
    p.add_argument(
        "--position-seed", type=int, help="Pin the position across all scene seeds"
    )
    p.add_argument("--preset", choices=(*PRESETS, "random"), default="physical")
    for key, spec in OPTIONS.items():
        p.add_argument(
            "--" + key,
            **({"choices": spec} if isinstance(spec, tuple) else {"type": spec}),
        )
    for key, choices in AXES.items():
        p.add_argument("--" + key.replace("_", "-"), choices=choices)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--sfen")
    group.add_argument("--plies", type=int)
    p.add_argument("--font-file", type=Path)
    p.add_argument(
        "--double",
        action="store_true",
        help="Two-character lettering for scalable fonts",
    )
    p.add_argument("--tag", choices=("red", "black", "times"), default="red")
    p.add_argument("--tag-corner", choices=("top", "bottom"), default="top")
    p.add_argument("--tag-one", action="store_true")
    p.add_argument("--promoted-color", choices=("red", "black"), default="red")
    p.add_argument("--mount", choices=("table", "wall"))
    p.add_argument("--bar-material", choices=("ui", "wood"), default="ui")
    p.add_argument("--theme", choices=("amber", "mint", "ice"), default="amber")
    p.add_argument("--coordinates", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--randomize-photo",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Metal: vary reflections and sensor noise per seed (on for preset random)",
    )
    for name, default, low, high in [
        ("reflection", None, 0.0, 8),
        ("sensor-noise", None, 0.0, 24),
        ("seed", 0, 0, 999999999),
        ("count", 1, 1, 1000000),
        ("width", None, 128, 8192),
        ("height", None, 128, 8192),
        ("samples", 5, 1, 4096),
        ("columns", 2, 1, 4),
        ("margin", 0.25, 0.0, 3),
        ("thickness", None, 0.002, 1),
        ("slope", None, 0.0, 25),
        ("scale", 0.96, 0.5, 1.1),
        ("jitter", None, 0, 0.3),
        ("rotation", None, 0.0, 45),
        ("hand-jitter", 0.0, 0.0, 0.35),
        ("hand-rotation", 0.0, 0.0, 180),
        ("tag-size", 0.39, 0.22, 0.58),
        ("lens", 55.0, 20.0, 150),
        ("padding", 0.045, 0.005, 0.35),
    ]:

        def bounded(value, lo=low, hi=high):
            number = (int if isinstance(lo, int) and isinstance(hi, int) else float)(
                value
            )
            if not lo <= number <= hi:
                raise argparse.ArgumentTypeError(f"expected {lo}..{hi}")
            return number

        p.add_argument("--" + name, type=bounded, default=default, metavar="N")
    args = p.parse_args(argv)
    if not 1 <= args.jobs <= 64:
        p.error("--jobs must be 1..64")
    if args.passes and args.renderer != "metal":
        p.error("--passes needs --renderer metal")
    if args.renderer != "metal" and (
        args.randomize_photo
        or args.reflection is not None
        or args.sensor_noise is not None
    ):
        p.error("photo controls require --renderer metal")
    if args.sfen_only != (args.directory is None):
        p.error("supply an output directory or --sfen-only, exclusively")
    if args.sfen is not None and (args.position or args.position_seed is not None):
        p.error("--sfen cannot be combined with --position or --position-seed")
    args.position = "sfen" if args.sfen is not None else args.position or "legacy"
    if args.azimuth is not None and not -360 <= args.azimuth <= 360:
        p.error("azimuth must be -360..360")
    if args.elevation is not None and not 3 <= args.elevation <= 90:
        p.error("elevation must be 3..90")
    if args.plies is not None and args.plies < 0:
        p.error("plies must be positive or zero")
    return args


def resolve(args, seed):
    a = argparse.Namespace(**vars(args))
    r = random.Random(f"scene:{seed}")
    a.seed = seed
    if a.renderer == "metal":
        if a.randomize_photo is None:
            a.randomize_photo = a.preset == "random"
        # Independent streams keep paired renders aligned when overriding one axis.
        if a.reflection is None:
            a.reflection = (
                random.Random(f"reflection:{seed}").uniform(0.5, 3.5)
                if a.randomize_photo
                else 1.0
            )
        if a.sensor_noise is None:
            a.sensor_noise = (
                random.Random(f"sensor:{seed}").uniform(0.5, 6.0)
                if a.randomize_photo
                else 0.0
            )
    if a.mount is None:
        a.mount = (
            random.Random(f"mount:{seed}").choice(("table", "wall"))
            if a.preset == "random"
            else "table"
        )
    if a.position_seed is None:
        a.position_seed = seed
    if a.position == "suisho" and a.plies is None:
        a.plies = random.Random(f"plies:{a.position_seed}").randint(20, 120)
    base = a.preset
    if a.preset == "random":
        base = r.choice(list(PRESETS))
        for key in ("piece", "hands", "counts", "board"):
            value = r.choice(OPTIONS[key])
            if getattr(a, key) is None:
                setattr(a, key, value)
        settings = {
            "font": r.choice(FONTS),
            "elevation": r.uniform(14, 90),
            "azimuth": r.uniform(-180, 180),
        }
        for key, value in settings.items():
            if getattr(a, key) is None:
                setattr(a, key, value)
    for key, value in zip(OPTIONS, PRESETS[base], strict=True):
        if getattr(a, key) is None:
            setattr(a, key, value)
    hand_rng = random.Random(f"hand-style:{seed}")
    for key, choices in AXES.items():
        choice = hand_rng.choice(choices) if a.preset == "random" else choices[0]
        if getattr(a, key) is None:
            setattr(a, key, choice)
    if a.font_file:
        a.font = "custom"
    if a.coordinates is None:
        a.coordinates = a.board != "wood"
    if a.rotation is None:
        a.rotation = 2 if a.piece in ("wood", "thin") else 0
    if a.jitter is None:
        a.jitter = 0.035 if a.piece in ("wood", "thin") else 0
    portrait = a.hands == "bars"
    a.width = a.width or (800 if portrait else 1120)
    a.height = a.height or (1200 if portrait else 800)
    return a


def main(argv=None):
    args = parse(argv)
    settings = (
        resolve(args, seed) for seed in range(args.seed, args.seed + args.count)
    )
    pairs = boards(settings, args.position)
    if args.sfen_only:
        for _, board in pairs:
            print(board.sfen())
        return
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.jobs == 1:
        for pair in pairs:
            print(render_one(pair))
        return
    # Never fork a process after Blender or Metal has initialized.
    with ProcessPoolExecutor(
        args.jobs, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        while chunk := list(islice(pairs, args.jobs * 8)):
            for base in pool.map(render_one, chunk):
                print(base)


def render_one(pair):
    from .validate import check

    a, board = pair
    if a.renderer == "metal":
        from .metal import render
    else:
        from .scene import render
    base = a.directory / f"{a.seed:09d}"
    suffixes = [".jpg", ".json"]
    if a.passes:
        suffixes.insert(0, ".npz")
    if any(base.with_suffix(s).exists() for s in suffixes):
        raise FileExistsError(base)
    with tempfile.TemporaryDirectory(dir=a.directory) as d:
        tmp = Path(d)
        render(a, board, tmp)
        check(tmp / "frame.json")
        for suffix in suffixes:
            (tmp / ("frame" + suffix)).rename(base.with_suffix(suffix))
    return base
