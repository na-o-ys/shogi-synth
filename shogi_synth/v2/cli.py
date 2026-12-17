"""Paired Cycles and Metal scene generator for domain experiments."""

import argparse
import json
import math
import multiprocessing
import random
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

from ..piece_sets import FONTS
from .appearance import ROLES, sample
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
RANDOM_BOARDS = ("wood", "sheet", "screen")
RANDOM_HANDS = ("stands", "sides", "bars")
STYLE_CHOICES = {
    "tag": ("red", "black", "times"),
    "tag_corner": ("top", "bottom"),
    "promoted_color": ("red", "black"),
    "bar_material": ("ui", "wood"),
    "theme": ("amber", "mint", "ice"),
}
OPTIONS = {
    "board": (*RANDOM_BOARDS, "paper"),
    "piece": ("wood", "thin", "magnet", "icon"),
    "hands": (*RANDOM_HANDS, "floor"),
    "counts": ("individual", "badge", "stack"),
    "projection": ("ortho", "perspective"),
    "elevation": float,
    "azimuth": float,
    "font": (*FONTS, "gothic", "rounded", "cursive", "seal"),
}


def _props_count(value):
    if not re.fullmatch(r"\d+(?:\.\.\d+)?", value):
        raise argparse.ArgumentTypeError("expected N or MIN..MAX")
    values = list(map(int, value.split("..")))
    if not 0 <= values[0] <= values[-1] <= 128:
        raise argparse.ArgumentTypeError("expected 0 <= MIN <= MAX <= 128")
    return values[0], values[-1]


def build_parser():
    p = argparse.ArgumentParser(
        description=__doc__,
        usage="%(prog)s (DIRECTORY | --sfen-only | --dry-run) [options]",
        epilog="Example: %(prog)s out/wood --preset physical --renderer metal --count 8",
    )
    output = p.add_argument_group("Output and rendering")
    output.add_argument(
        "directory", type=Path, nargs="?", help="New JPEG/JSON pairs by seed"
    )
    mode = output.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved settings as JSON lines without generating positions or images",
    )
    mode.add_argument(
        "--sfen-only",
        action="store_true",
        help="Print one SFEN per line without rendering",
    )
    output.add_argument(
        "--renderer",
        choices=("cycles", "fast", "metal"),
        default="fast",
        help="Blender fast (default), denoised cycles, or macOS metal",
    )
    output.add_argument(
        "--jobs", type=int, default=1, help="Worker processes (default 1)"
    )
    output.add_argument(
        "--passes", action="store_true", help="Save labels and depth in NPZ (Metal)"
    )
    position = p.add_argument_group("Position")
    position.add_argument(
        "--position", choices=("legacy", "suisho"), help="Move sampler (default legacy)"
    )
    position.add_argument(
        "--position-seed", type=int, help="Pin the position across scene seeds"
    )
    group = position.add_mutually_exclusive_group()
    group.add_argument("--sfen", help="Use an explicit position")
    group.add_argument("--plies", type=int, help="Maximum number of moves")
    scene = p.add_argument_group(
        "Scene",
        "Explicit values override the preset. Use physical for the original wood scene.",
    )
    scene.add_argument(
        "--preset",
        choices=("random", "full", *PRESETS),
        default="random",
        help="random (default), full (all available scene axes), or a fixed scene",
    )
    hands = p.add_argument_group("Hands and count tags")
    camera = p.add_argument_group("Camera")
    photo = p.add_argument_group("Metal photography")
    for target, keys in (
        (scene, ("board", "piece", "font")),
        (hands, ("hands", "counts")),
        (camera, ("projection",)),
    ):
        for key in keys:
            target.add_argument("--" + key, choices=OPTIONS[key])
    camera.add_argument("--elevation", type=float, help="Degrees (3..90)")
    camera.add_argument("--azimuth", type=float, help="Degrees (-360..360)")
    for key, choices in AXES.items():
        hands.add_argument("--" + key.replace("_", "-"), choices=choices)
    for part in ("appearance", *ROLES):
        scene.add_argument(
            "--randomize-" + part,
            action=argparse.BooleanOptionalAction,
            help="Metal: vary colors, textures and gloss (" + part + ")",
        )
    scene.add_argument("--paper-fold", choices=("none", "center", "cross", "random"))
    scene.add_argument("--fold-deg", type=float, default=argparse.SUPPRESS,
                       help="Metal wood board, central ridge angle per leaf (0..8 degrees)")
    scene.add_argument("--font-file", type=Path)
    scene.add_argument(
        "--double",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Two-character lettering for scalable fonts",
    )
    hands.add_argument("--tag", choices=STYLE_CHOICES["tag"], default="red")
    hands.add_argument(
        "--tag-corner", choices=STYLE_CHOICES["tag_corner"], default="top"
    )
    hands.add_argument(
        "--tag-one", action=argparse.BooleanOptionalAction, default=False
    )
    scene.add_argument(
        "--promoted-color", choices=STYLE_CHOICES["promoted_color"], default="red"
    )
    scene.add_argument("--mount", choices=("table", "wall"))
    scene.add_argument(
        "--props-dir",
        help="Metal perspective table scenes: packed mesh manifest directory",
    )
    scene.add_argument(
        "--props-count",
        type=_props_count,
        metavar="N|MIN..MAX",
        default=(5, 12),
        help="Tabletop props with --props-dir (default 5..12, 0 disables)",
    )
    hands.add_argument(
        "--bar-material", choices=STYLE_CHOICES["bar_material"], default="ui"
    )
    scene.add_argument("--theme", choices=STYLE_CHOICES["theme"], default="amber")
    scene.add_argument(
        "--coordinates", action=argparse.BooleanOptionalAction, default=None
    )
    photo.add_argument(
        "--randomize-photo",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Metal: vary reflections, noise and perspective optics (on for preset random)",
    )
    photo.add_argument(
        "--dof",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Thin-lens depth of field (Metal perspective only)",
    )
    photo.add_argument(
        "--focus-square", help="Focus on the board surface at a USI square, e.g. 5e"
    )
    for target, name, default, low, high, label in [
        (photo, "sensor-mm", None, 1.0, 60, "Active sensor long edge (mm)"),
        (photo, "focal-mm", None, 0.1, 250, "Physical focal length (mm)"),
        (photo, "f-stop", None, 0.7, 64, "Aperture f-number"),
        (photo, "focus-mm", None, 1.0, 1e6, "Axial focus distance (mm)"),
        (photo, "board-width-mm", None, 50.0, 5000, "Full board width (mm)"),
        (photo, "reflection", None, 0.0, 8, "Reflection multiplier"),
        (photo, "sensor-noise", None, 0.0, 24, "Noise level"),
        (output, "seed", 0, 0, 999999999, "First scene seed"),
        (output, "count", 1, 1, 1000000, "Number of scenes"),
        (output, "width", None, 128, 8192, "Width (px)"),
        (output, "height", None, 128, 8192, "Height (px)"),
        (output, "samples", 5, 1, 4096, "Blender samples"),
        (hands, "columns", 2, 1, 4, "Hand columns"),
        (hands, "margin", 0.25, 0.0, 3, "Gap in square widths"),
        (
            scene,
            "paper-wave",
            None,
            0.0,
            2.5,
            "Paper wave and crease amplitude multiplier",
        ),
        (scene, "paper-curl", None, 0.0, 2.5, "Paper edge curl multiplier"),
        (scene, "thickness", None, 0.002, 1, "Rear thickness in square widths"),
        (scene, "slope", None, 0.0, 25, "Piece slope (degrees)"),
        (scene, "scale", 0.96, 0.5, 1.1, "Piece scale"),
        (scene, "jitter", None, 0, 0.3, "Position jitter in squares"),
        (scene, "rotation", None, 0.0, 45, "Rotation std. dev. (degrees)"),
        (hands, "hand-jitter", 0.0, 0.0, 0.35, "Jitter relative to spacing"),
        (hands, "hand-rotation", 0.0, 0.0, 180, "Rotation std. dev. (degrees)"),
        (
            hands,
            "hand-spacing",
            None,
            0.70,
            1.50,
            "Piece spacing in squares (keeps full scale)",
        ),
        (hands, "tag-size", 0.39, 0.22, 0.58, "Relative tag size"),
        (camera, "lens", None, 20.0, 150, "36 mm equivalent focal length (mm)"),
        (camera, "padding", 0.045, 0.005, 0.35, "Frame padding fraction"),
    ]:

        def bounded(value, lo=low, hi=high):
            number = (int if isinstance(lo, int) and isinstance(hi, int) else float)(
                value
            )
            if not lo <= number <= hi:
                raise argparse.ArgumentTypeError(f"expected {lo}..{hi}")
            return number

        detail = f"{low}..{high}"
        if default is not None:
            detail += f", default {default}"
        target.add_argument(
            "--" + name,
            type=bounded,
            default=default,
            metavar="N",
            help=f"{label} ({detail})",
        )
    return p


def parse(argv=None):
    p = build_parser()
    # Preserve explicit values even when they equal a legacy default.
    fixed = (
        *STYLE_CHOICES,
        "double",
        "tag_one",
        "columns",
        "margin",
        "scale",
        "hand_jitter",
        "hand_rotation",
        "tag_size",
        "padding",
    )
    defaults = {key: p.get_default(key) for key in fixed}
    p.set_defaults(**dict.fromkeys(fixed))
    args = p.parse_args(argv)
    full = args.preset == "full"
    if not full:
        for key, value in defaults.items():
            if getattr(args, key) is None:
                setattr(args, key, value)
    elif args.font_file and args.font:
        p.error("choose --font or --font-file")
    if (
        full
        and args.thickness is not None
        and args.slope is not None
        and args.thickness <= _drop(args.scale or 0.5, args.slope)
    ):
        p.error("slope too steep for thickness and scale")
    if args.props_dir and args.renderer != "metal":
        p.error("--props-dir requires --renderer metal")
    if args.focus_square is not None and not re.fullmatch(
        "[1-9][a-i]", args.focus_square
    ):
        p.error("--focus-square expects 1a..9i")
    if args.focus_square and args.focus_mm is not None:
        p.error("choose --focus-square or --focus-mm")
    if args.focal_mm is not None and args.lens is not None:
        p.error("choose --lens (36 mm format) or --focal-mm (physical)")
    optics = any(
        v is not None
        for v in (
            args.sensor_mm,
            args.focal_mm,
            args.f_stop,
            args.focus_mm,
            args.focus_square,
            args.board_width_mm,
        )
    )
    if args.dof is None and optics:
        args.dof = True
    if (optics or args.dof) and args.renderer != "metal":
        p.error("optics require --renderer metal")
    if (optics or args.dof or args.lens is not None) and (
        args.projection == "ortho" or (args.preset == "app" and args.projection is None)
    ):
        p.error("lens and optics require --projection perspective")
    # Do not silently discard a requested focal length on random orthographic frames.
    if (
        args.preset in ("random", "full")
        and args.projection is None
        and (optics or args.lens is not None or (full and args.dof))
    ):
        args.projection = "perspective"
    if (
        args.focal_mm is not None
        and not 20 <= 36 * args.focal_mm / (args.sensor_mm or 7.2) <= 150
    ):
        p.error("physical lens and sensor must give --lens in 20..150 mm")
    if args.lens is None and not full:
        args.lens = 55.0
    if not 1 <= args.jobs <= 64:
        p.error("--jobs must be 1..64")
    if hasattr(args, "fold_deg"):
        if not 0 <= args.fold_deg <= 8 or args.renderer != "metal" or args.board not in (None, "wood"):
            p.error("--fold-deg requires Metal, wood and an angle in 0..8")
        args.board = "wood"
    if args.hands == "floor" and args.mount == "wall":
        p.error("--hands floor requires --mount table")
    if any(x is not None for x in (args.paper_fold, args.paper_wave, args.paper_curl)):
        if full and args.board is None:
            args.board = "paper"
        if args.board != "paper":
            p.error("paper controls require --board paper")
    if args.renderer != "metal" and (
        args.board == "paper"
        or args.randomize_appearance
        or any(getattr(args, "randomize_" + role) for role in ROLES)
    ):
        p.error("paper and appearance controls require --renderer metal")
    if args.passes and args.renderer != "metal":
        p.error("--passes needs --renderer metal")
    if args.renderer != "metal" and (
        args.randomize_photo
        or args.reflection is not None
        or args.sensor_noise is not None
    ):
        p.error("photo controls require --renderer metal")
    if (args.sfen_only or args.dry_run) != (args.directory is None):
        p.error("choose an output directory, --sfen-only or --dry-run")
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


def _drop(scale, slope):
    # Upper bound on the height lost from rear to tip, including hand pieces.
    return 1.06 * scale * math.tan(math.radians(slope))


def _full(a):
    import shogi

    from .art import resolve_font_path

    def stream(key):
        return random.Random(f"full:{key}:{a.seed}")

    def choose(key, choices=(False, True)):
        if getattr(a, key) is None:
            setattr(a, key, stream(key).choice(choices))

    def vary(key, low, high):
        if getattr(a, key) is None:
            setattr(a, key, stream(key).uniform(low, high))

    metal = a.renderer == "metal"
    choose("board", [b for b in OPTIONS["board"] if metal or b != "paper"])
    choose("hands", [h for h in OPTIONS["hands"] if a.mount != "wall" or h != "floor"])
    choose("mount", ("table",) if a.hands == "floor" else ("table", "wall"))
    for key in ("piece", "counts", "projection"):
        choose(key, OPTIONS[key])
    for key, choices in (AXES | STYLE_CHOICES).items():
        choose(key, choices)
    if a.font is None and not a.font_file:
        fonts = []
        for name in OPTIONS["font"]:
            try:
                resolve_font_path(name)
            except ValueError:
                continue
            fonts.append(name)
        choose("font", fonts)
    for key in ("double", "coordinates", "tag_one"):
        choose(key)
    choose("columns", range(1, 5))
    vary("elevation", 14, 90)
    vary("azimuth", -180, 180)
    vary("margin", 0.05, 0.8)
    vary("padding", 0.025, 0.13)
    vary("tag_size", 0.25, 0.55)
    vary("jitter", 0, 0.12)
    vary("rotation", 0, 10)
    vary("hand_jitter", 0, 0.25)
    vary("hand_rotation", 0, 45)
    vary("hand_spacing", 0.75, 1.35)

    # Condition the remaining dimensions on any user-pinned dimensions.
    limit = 1.04
    if a.thickness is not None and a.slope:
        limit = min(limit, 0.5 + 0.99 * (a.thickness / _drop(1, a.slope) - 0.5))
    vary("scale", 0.75 if limit > 0.75 else 0.5, limit)
    low, high = {
        "wood": (0.18, 0.36),
        "thin": (0.005, 0.04),
        "magnet": (0.04, 0.12),
        "icon": (0.003, 0.02),
    }[a.piece]
    low = max(low, _drop(a.scale, a.slope or 0) + 0.001)
    vary("thickness", low, max(low + 0.01, high))
    max_slope = math.degrees(math.atan(a.thickness / (1.06 * a.scale)))
    vary("slope", 0, min(15, 0.9 * max_slope))

    if a.board == "paper":
        vary("paper_wave", 0, 1.6)
        vary("paper_curl", 0, 1.6)
    if metal:
        if a.randomize_appearance is None:
            for role in ROLES:
                choose("randomize_" + role)
        choose("randomize_photo")
    if a.projection == "perspective":
        if a.focal_mm is None:
            if a.randomize_photo is False and metal:
                a.lens = a.lens or 55.0
            else:
                vary("lens", 28, 110)
        if metal and a.randomize_photo:
            choose("dof")
            vary("board_width_mm", 200, 500)
            if a.focus_mm is None:
                choose("focus_square", shogi.SQUARE_NAMES)


def resolve(args, seed):
    a = argparse.Namespace(**vars(args))
    r = random.Random(f"scene:{seed}")
    a.seed = seed
    if a.preset == "full":
        _full(a)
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
            if a.preset == "random" and a.hands != "floor"
            else "table"
        )
    if a.position_seed is None:
        a.position_seed = seed
    if a.position == "suisho" and a.plies is None:
        a.plies = random.Random(f"plies:{a.position_seed}").randint(20, 120)
    base = a.preset
    if a.preset == "random":
        base = r.choice(list(PRESETS))
        # Paper and floor are opt-in. Draw even overridden axes to preserve v2 seeds.
        for key, choices in (
            ("piece", OPTIONS["piece"]),
            ("hands", RANDOM_HANDS),
            ("counts", OPTIONS["counts"]),
            ("board", RANDOM_BOARDS),
        ):
            value = r.choice(choices)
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
    if base != "full":
        for key, value in zip(OPTIONS, PRESETS[base], strict=True):
            if getattr(a, key) is None:
                setattr(a, key, value)
    if a.renderer == "metal":
        # Random ortho scenes stay orthographic even when toggling blur.
        if a.projection == "ortho":
            a.dof = False
        elif a.dof is None:
            a.dof = a.randomize_photo
        if a.projection == "perspective":
            # Keep the existing framing independent of sensor size, unless
            # the caller explicitly specifies a physical focal length.
            if a.sensor_mm is None:
                # A manual physical focal length needs a stable reference sensor.
                a.sensor_mm = (
                    random.Random(f"sensor-size:{seed}").uniform(6.0, 9.6)
                    if a.randomize_photo and a.focal_mm is None
                    else 7.2
                )
            if a.focal_mm is None:
                a.focal_mm = a.lens * a.sensor_mm / 36.0
            else:
                a.lens = 36.0 * a.focal_mm / a.sensor_mm
            if a.f_stop is None:
                a.f_stop = (
                    random.Random(f"aperture:{seed}").uniform(1.6, 2.4)
                    if a.randomize_photo
                    else 1.8
                )
            if a.board_width_mm is None:
                a.board_width_mm = 330.0
            if a.focus_square is None and a.focus_mm is None:
                a.focus_square = (
                    random.Random(f"focus:{seed}").choice(
                        [f"{i}{j}" for i in "456" for j in "def"]
                    )
                    if a.randomize_photo
                    else "5e"
                )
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
    if a.board == "paper":
        if a.paper_wave is None:
            a.paper_wave = 1.0
        if a.paper_curl is None:
            a.paper_curl = a.paper_wave
        if a.paper_fold in (None, "random"):
            a.paper_fold = random.Random(f"fold:{seed}").choice(
                ("none", "center", "cross")
            )
    else:
        del a.paper_wave, a.paper_curl, a.paper_fold
    surfaces = {}
    for role in ROLES:
        enabled = vars(a).pop("randomize_" + role)
        if enabled is None:
            enabled = a.randomize_appearance
        if enabled:
            surfaces[role] = sample(seed, role, a.promoted_color)
    del a.randomize_appearance
    if surfaces:
        a.appearance = surfaces
    if a.props_dir and a.mount == "table" and a.projection == "perspective":
        a.props_count = random.Random(f"props-count:{seed}").randint(*a.props_count)
    else:
        a.props_count = 0
    if not a.props_count:
        del a.props_count, a.props_dir
    portrait = a.hands == "bars"
    a.width = a.width or (800 if portrait else 1120)
    a.height = a.height or (1200 if portrait else 800)
    return a


def main(argv=None):
    args = parse(argv)
    settings = (
        resolve(args, seed) for seed in range(args.seed, args.seed + args.count)
    )
    if args.dry_run:
        for a in settings:
            print(json.dumps(vars(a), ensure_ascii=False, default=str))
        return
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
