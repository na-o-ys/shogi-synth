import argparse
from pathlib import Path

from .piece_sets import FONTS, SETS, TTF


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="shogi-synth", description="将棋盤の画像と教師データを生成します。"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fonts", help="利用できる書体を表示")
    check = commands.add_parser("validate", help="画像と教師データの整合性を検査")
    check.add_argument("directory", type=Path)
    gen = commands.add_parser(
        "generate",
        help="JPEG と JSON を生成",
        description="撮影条件と書体は指定しない限りランダムです。",
    )
    gen.add_argument("directory", type=Path, help="出力先")
    for cmd in (gen, check):
        cmd.add_argument(
            "--full",
            action="store_true",
            help="持ち駒も含めて全駒を画角に収める"
            if cmd == gen
            else "持ち駒を含めた全駒が画面内か検査",
        )
    gen.add_argument(
        "-n", "--count", type=int, help="枚数（既定は1枚、SFENファイルの場合は局面数）"
    )
    gen.add_argument("--seed", type=int, default=0, help="開始シード（既定は0）")
    gen.add_argument(
        "--samples", type=int, default=12, help="Cycles のサンプル数（既定は12）"
    )
    gen.add_argument(
        "--size", default="1280x960", metavar="WxH", help="画像サイズ（既定は1280x960）"
    )
    position = gen.add_argument_group("局面").add_mutually_exclusive_group()
    position.add_argument("--plies", type=int, help="初期局面からの手数（0で初期局面）")
    position.add_argument("--sfen", help="指定した局面を使う")
    position.add_argument("--sfen-file", type=Path, help="1行1局面のファイルを順に使う")
    style = gen.add_argument_group("盤と駒")
    fonts = style.add_mutually_exclusive_group()
    fonts.add_argument(
        "--font",
        action="append",
        choices=FONTS,
        metavar="NAME",
        help="書体名。繰り返すと指定した候補から等確率で選択",
    )
    fonts.add_argument(
        "--font-source", choices=["photo", "ttf"], help="写真またはTTFに限定"
    )
    style.add_argument(
        "--tokin",
        choices=["original", "cursive"],
        help="「と」に元の字形または手描きの崩し字を使う",
    )
    style.add_argument(
        "--promoted-color", choices=["black", "red"], help="成駒の文字色"
    )
    style.add_argument(
        "--board", choices=["flat", "folding"], help="平盤または二つ折り盤"
    )
    style.add_argument(
        "--stands",
        choices=["none", "ordered", "messy", "dense", "present"],
        help="駒台なし、整列、乱雑、密集、駒台ありで配置を抽選",
    )
    style.add_argument(
        "--stand-style",
        choices=["block", "legged", "pedestal", "varied"],
        default="block",
        help="駒台の形状（既定は板状、四本足、一本足、抽選）",
    )
    gen.add_argument(
        "--lens-k",
        type=float,
        help="レンズ歪み（-0.12〜0.30、負は糸巻き型、正は樽型、0で無効）",
    )
    gen.add_argument(
        "--low-angle",
        action="store_true",
        help="仰角14〜22度、全方位、26mm相当の室内撮影",
    )
    gen.add_argument("--elevation", type=float, help="低位置撮影の仰角を固定（14〜22度）")
    gen.add_argument("--azimuth", type=float, help="低位置撮影の方位を固定（先手側0度、右90度）")
    args = parser.parse_args(argv)
    if args.command != "generate":
        return args
    if args.elevation is not None or args.azimuth is not None:
        args.low_angle = True
    if args.elevation is not None and not 14 <= args.elevation <= 22:
        gen.error("--elevation は14〜22度で指定してください")
    if args.azimuth is not None and not 0 <= args.azimuth < 360:
        gen.error("--azimuth は0以上360未満の角度で指定してください")
    if args.font:
        args.fonts = tuple(dict.fromkeys(args.font))
    elif args.font_source:
        args.fonts = tuple(SETS if args.font_source == "photo" else TTF)
    else:
        args.fonts = FONTS
    try:
        args.width, args.height = map(int, args.size.lower().split("x"))
    except ValueError:
        gen.error("--size は 1280x960 の形式で指定してください")
    if min(args.width, args.height, args.samples) < 1 or (
        args.count is not None and args.count < 1
    ):
        gen.error("画像サイズ・サンプル数・枚数には正の整数を指定してください")
    if min(args.seed, args.plies or 0) < 0:
        gen.error("シード・手数には0以上を指定してください")
    if args.lens_k is not None and not -0.12 <= args.lens_k <= 0.3:
        gen.error("--lens-k は -0.12〜0.30 で指定してください")
    args.positions = [args.sfen]
    if args.sfen_file:
        try:
            args.positions = [
                s.strip() for s in args.sfen_file.read_text().splitlines() if s.strip()
            ]
        except OSError as exc:
            gen.error(str(exc))
        if not args.positions:
            gen.error("SFENファイルに局面がありません")
    if args.count is None:
        args.count = len(args.positions)
    return args


def main():
    args = parse_args()
    if args.command == "fonts":
        for name in FONTS:
            print(name, "photo" if name in SETS else "ttf", sep="\t")
    elif args.command == "validate":
        from .validate import validate

        validate(args)
    else:
        from .generate import generate

        generate(args)
