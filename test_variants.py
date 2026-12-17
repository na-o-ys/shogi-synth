import json
import math
import random
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import shogi
from PIL import Image

from shogi_synth.cli import parse_args
from shogi_synth.optics import Lens
from shogi_synth.piece_sets import SETS, dimensions, key_for, load_set
from shogi_synth.positions import hand_slots


class FixedScene(unittest.TestCase):
    def test_legacy_args_and_hand_rng(self):
        from shogi_synth import generate

        states = []
        for hand in ("-", "2Ps"):
            with TemporaryDirectory() as tmp:
                generate.bpy.ops.wm.read_factory_settings(use_empty=True)
                args = parse_args(["generate", tmp, "--stands", "ordered"])
                args.fixed_scene = True
                del args.stand_style  # Older callers supply only the layout.
                board = shogi.Board(f"4k4/9/9/9/9/9/9/9/4K4 b {hand} 1")
                rng = random.Random(42)
                _, labels, style = generate.build(rng, board, Path(tmp), args, 42)
                self.assertEqual(style["stand_style"], "block")
                self.assertEqual(len(labels), 2 if hand == "-" else 5)
                states.append((style, [tuple(obj.location) for obj, _ in labels[:2]]))
        self.assertEqual(states[0], states[1])


class PromotedPieces(unittest.TestCase):
    def test_piece_geometry_and_ttf_gold_faces(self):
        from shogi_synth import generate

        board = shogi.Board("4k4/9/1+S1+N1+L3/9/4G4/9/1+s1+n1+l3/9/4K4 b - 1")
        for seed, double, red in [(0, True, False), (2, False, True)]:
            with self.subTest(seed=seed), TemporaryDirectory() as tmp:
                generate.bpy.ops.wm.read_factory_settings(use_empty=True)
                args = parse_args(["generate", tmp, "--font", "YujiBoku"])
                _, labels, style = generate.build(
                    random.Random(seed), board, Path(tmp), args, seed
                )
                self.assertEqual((style["two_char"], style["red"]), (double, red))
                masks = load_set(style["gold_set"])
                color = (170, 32, 14) if red else (21, 13, 9)
                seen = []
                for i, (obj, label) in enumerate(labels):
                    vertices = obj.data.vertices
                    rear, tip = vertices[5].co, vertices[8].co
                    width = vertices[6].co.x - rear.x
                    self.assertAlmostEqual(rear.z / width, 0.335, places=6)
                    slope = math.atan2(rear.z - tip.z, tip.y - rear.y)
                    self.assertAlmostEqual(math.degrees(slope), 10, places=5)
                    self.assertGreater(tip.z, 0)
                    symbol = label["symbol"]
                    if symbol == "G":
                        self.assertEqual(label["text"], "金将" if double else "金")
                    if not symbol.startswith("+"):
                        continue
                    seen.append(symbol)
                    self.assertEqual(label["text"], "金")
                    mask = np.asarray(masks[symbol.upper()]) == 255
                    with Image.open(Path(tmp) / f"p{i}.png") as face:
                        np.testing.assert_array_equal(
                            np.all(np.asarray(face) == color, axis=2), mask
                        )
                self.assertCountEqual(seen, ["+S", "+N", "+L", "+s", "+n", "+l"])


class CommandLine(unittest.TestCase):
    def test_font_pool(self):
        def pool(*options):
            return parse_args(["generate", "out", *options]).fonts

        photo = pool("--font-source", "photo")
        ttf = pool("--font-source", "ttf")
        self.assertEqual((len(photo), len(ttf)), (9, 4))
        self.assertEqual(len(set(pool())), 13)
        self.assertCountEqual(pool(), photo + ttf)
        self.assertEqual(pool("--tokin", "cursive"), pool())
        self.assertEqual(
            pool("--font", "水無瀬", "--font", "YujiMai", "--font", "水無瀬"),
            ("水無瀬", "YujiMai"),
        )

    def test_photo_with_custom_tokin(self):
        with TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    "shogi-synth",
                    "generate",
                    tmp,
                    "--font",
                    "錦旗",
                    "--tokin",
                    "cursive",
                    "--sfen",
                    "4k4/9/9/9/4+P4/9/9/9/4K4 b - 1",
                    "--samples",
                    "1",
                    "--size",
                    "320x240",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            data = json.loads((Path(tmp) / "000000000.json").read_text())
            self.assertEqual(data["style"]["font"], "錦旗")
            self.assertTrue(data["style"]["cursive"])
            self.assertIn("+P", [piece["symbol"] for piece in data["pieces"]])

    def test_low_angle(self):
        from shogi_synth.validate import check

        self.assertFalse(parse_args(["generate", "out"]).low_angle)
        self.assertTrue(parse_args(["generate", "out", "--low-angle"]).low_angle)
        with TemporaryDirectory() as tmp:
            subprocess.run(
                [
                    "shogi-synth", "generate", tmp, "--full",
                    "--azimuth", "270", "--elevation", "14",
                    "--samples", "1", "--size", "320x240",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            path = Path(tmp) / "000000000.json"
            self.assertEqual(check(path, True), 40)
            data = json.loads(path.read_text())
            self.assertAlmostEqual(data["azimuth_deg"], 270)
            self.assertAlmostEqual(data["elevation_deg"], 14)
            self.assertAlmostEqual(data["tilt_deg"], 76)
            self.assertEqual(data["lens_mm"], 26)
            self.assertEqual(data["lens_k"], 0)

    def test_sfen_count(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "positions.txt"
            path.write_text((shogi.Board().sfen() + "\n\n") * 2)
            args = ["generate", "out", "--sfen-file", str(path)]
            self.assertEqual(parse_args(args).count, 2)
            self.assertEqual(parse_args([*args, "-n", "5"]).count, 5)


class Variants(unittest.TestCase):
    def test_photographed_pieces(self):
        self.assertEqual(len(SETS), 9)
        for name in SETS:
            faces = load_set(name)
            self.assertEqual(len(faces), 15)
            for mask in faces.values():
                self.assertEqual(set(np.unique(mask)), {0, 255})
            self.assertEqual(len({mask.tobytes() for mask in faces.values()}), 15)
            for owner in (shogi.BLACK, shogi.WHITE):
                for kind in range(1, 15):
                    piece = shogi.Piece(kind, owner)
                    mask = faces[key_for(piece)]
                    coverage = np.mean(np.asarray(mask) > 128)
                    self.assertTrue(0.01 < coverage < 0.45, (name, piece, coverage))
                    width, height = dimensions(name, piece)
                    self.assertTrue(0.55 < width <= 0.9 and 0.7 < height < 1.05)
                    if kind > 8:
                        front = shogi.Piece.from_symbol(piece.symbol()[1:])
                        self.assertEqual(dimensions(name, front), (width, height))

    def test_warp_matches_labels(self):
        for w, h in [(320, 241), (241, 320)]:
            for k in (-0.12, 0, 0.3):
                lens = Lens(w, h, k)
                for x, y in [(34, 36), (w - 52, h - 65), (w // 2, h // 2)]:
                    src = np.zeros((h, w, 3), dtype=np.uint8)
                    src[y - 2 : y + 3, x - 2 : x + 3] = 255
                    im = np.asarray(lens.warp(Image.fromarray(src)))[:, :, 0]
                    rows, cols = np.indices(im.shape)
                    u, v = lens.project(x + 0.5, y + 0.5)
                    self.assertAlmostEqual(
                        u, np.average(cols + 0.5, weights=im), delta=0.16
                    )
                    self.assertAlmostEqual(
                        v, np.average(rows + 0.5, weights=im), delta=0.16
                    )

    def test_disordered_hands(self):
        for n in [0, 1, 6, 12, 38]:
            for side in [1, -1]:
                cx, cy, size, pts = hand_slots(
                    random.Random(n), n, True, side, 9.7, True
                )
                self.assertEqual(n, len(pts))
                self.assertGreater(abs(cx) - size / 2, 9.7 / 2)
                for i, (x, y, _) in enumerate(pts):
                    self.assertLessEqual(max(abs(x - cx), abs(y - cy)), size / 2 - 0.64)
                    for u, v, _ in pts[:i]:
                        self.assertGreater(math.hypot(x - u, y - v), 1.25)


class DenseHands(unittest.TestCase):
    def test_packing(self):
        from itertools import product

        from shogi_synth.positions import dense_hand_slots, rear_height

        poly = [(-0.4, -0.45), (0.4, -0.45), (0.3, 0.3), (0, 0.45), (-0.3, 0.3)]
        for pattern, n, side in product(("rows", "fan", "overlap"), range(39), (1, -1)):
            with self.subTest(pattern=pattern, n=n, side=side):
                cx, cy, size, points = dense_hand_slots(
                    random.Random(n), [poly] * n, side, 9.7, pattern
                )
                self.assertEqual(len(points), n)
                self.assertGreater(side * cx - size / 2, 9.7 / 2)
                distances = []
                for i, (x, y, angle, dz) in enumerate(points):
                    for u, v in poly:
                        dx = side * (u * math.cos(angle) - v * math.sin(angle))
                        dy = side * (u * math.sin(angle) + v * math.cos(angle))
                        self.assertLess(abs(x + dx - cx), size / 2)
                        self.assertLess(abs(y + dy - cy), size / 2)
                    if i:
                        d = math.dist((x, y), points[i - 1][:2])
                        distances.append(d)
                        if dz:
                            self.assertTrue(0.54 <= round(d, 6) <= 0.72)
                            self.assertGreater(dz, rear_height(poly))
                            self.assertEqual(points[i - 1][3], 0)
                if n > 1:
                    self.assertLess(min(distances), 1)
                    self.assertEqual(any(p[3] for p in points), pattern == "overlap")

    def test_render_stands(self):
        from shogi_synth.validate import check

        for seed, style, pattern in [
            (0, "pedestal", "overlap"),
            (1, "varied", "fan"),
            (2, "legged", "rows"),
        ]:
            with self.subTest(style=style), TemporaryDirectory() as tmp:
                hand = "2R2B4G4S4N4L18P" if seed == 1 else "RB2G2S2N2L9Prb2g2s2n2l9p"
                subprocess.run(
                    [
                        "shogi-synth", "generate", tmp, "--full", "--seed", str(seed),
                        "--stands", "dense", "--stand-style", style,
                        "--sfen", f"4k4/9/9/9/9/9/9/9/4K4 b {hand} 1",
                        "--samples", "1", "--size", "320x240", "--elevation", "14",
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                path = Path(tmp) / f"{seed:09d}.json"
                self.assertEqual(check(path, True), 40)
                actual = json.loads(path.read_text())["style"]
                self.assertEqual(actual["stand_layout"], "dense")
                self.assertEqual(actual["dense_pattern"], pattern)
                if style == "varied":
                    self.assertIn(actual["stand_style"], ("block", "legged", "pedestal"))
                else:
                    self.assertEqual(actual["stand_style"], style)
