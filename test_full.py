"""The full preset must exercise every scene option advertised by the CLI."""

import argparse
import math
import sys
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import shogi

from shogi_synth.v2 import appearance, art, cli, hands, online, validate

FULL = [".", "--preset", "full", "--renderer", "metal"]
# Output, position, external assets, and alternative physical optics inputs.
EXCLUDED = {
    "help",
    "directory",
    "dry_run",
    "sfen_only",
    "renderer",
    "jobs",
    "passes",
    "position",
    "position_seed",
    "sfen",
    "plies",
    "preset",
    "seed",
    "count",
    "width",
    "height",
    "samples",
    "props_dir",
    "props_count",
    "font_file",
    "fold_deg",  # opt-in geometry, keeps seeded full scenes unchanged
    "focal_mm",
    "focus_mm",
}


class FullPreset(unittest.TestCase):
    def test_indoor_opt_in(self):
        from shogi_synth.v2 import indoor, scene

        def settings():
            return argparse.Namespace(
                renderer="metal", mount="table", board="wood", fold_deg=1,
                seed=354, azimuth=90,
            )

        a, b = settings(), settings()
        self.assertEqual(scene.window_position(a), (-6, 5, 13))
        indoor.configure(a)
        indoor.configure(b)
        self.assertEqual(a, b)
        self.assertEqual(scene.window_position(a), a.indoor["window"])
        self.assertLessEqual(a.indoor["depth"], 0.4)
        self.assertIn(a.appearance["background"]["material"], ("wood", "fabric"))
        a.mount = "wall"
        with self.assertRaises(ValueError):
            indoor.configure(a)

    def test_contract(self):
        actions = {
            a.dest: a for a in cli.build_parser()._actions if a.dest not in EXCLUDED
        }
        self.assertLessEqual(cli.OPTIONS.keys() | hands.AXES.keys(), actions.keys())
        for key, values in {**cli.OPTIONS, **hands.AXES}.items():
            if values is not float:
                self.assertEqual(actions[key].choices, values)
        args = cli.parse(FULL)
        # Simulate all optional fonts being installed even on Linux.
        with patch.object(art, "resolve_font_path", return_value=None):
            rows = [cli.resolve(args, seed) for seed in range(500)]
        roles = appearance.ROLES
        combinations = {
            tuple(role in getattr(a, "appearance", {}) for role in roles) for a in rows
        }
        self.assertEqual(combinations, set(product((False, True), repeat=len(roles))))
        for key in ("appearance", *roles):
            actions.pop("randomize_" + key)  # consumed into appearance above
        for key, action in actions.items():
            with self.subTest(axis=key):
                values = {getattr(a, key, None) for a in rows} - {None}
                if action.choices:
                    expected = set(action.choices)
                    if key == "paper_fold":
                        expected.remove(
                            "random"
                        )  # directive resolves to a concrete fold
                    self.assertEqual(values, expected)
                elif isinstance(action, argparse.BooleanOptionalAction):
                    self.assertEqual(values, {False, True})
                elif key == "columns":
                    self.assertEqual(values, {1, 2, 3, 4})
                else:
                    self.assertGreater(len(values), 1)
        for a in rows:
            self.assertGreater(
                a.thickness, 1.06 * a.scale * math.tan(math.radians(a.slope))
            )
            self.assertFalse(a.mount == "wall" and a.hands == "floor")
            for key in ("paper_fold", "paper_wave", "paper_curl"):
                self.assertEqual(hasattr(a, key), a.board == "paper")
            if a.projection == "ortho":
                self.assertFalse(a.dof)
                for key in (
                    "lens",
                    "sensor_mm",
                    "focal_mm",
                    "f_stop",
                    "focus_square",
                    "board_width_mm",
                ):
                    self.assertIsNone(getattr(a, key))

    def test_all_focus_squares(self):
        args = cli.parse([*FULL, "--randomize-photo", "--dof", "--font", "錦旗"])
        self.assertEqual(
            {cli.resolve(args, i).focus_square for i in range(1000)},
            set(shogi.SQUARE_NAMES),
        )

    def test_overrides(self):
        fixed = {
            "board": "wood",
            "counts": "individual",
            "elevation": 53,
            "scale": 0.96,
            "tag": "red",
            "margin": 0.25,
            "double": False,
            "tag_one": False,
            "randomize_appearance": True,
            "randomize_board": False,
            "hands": "floor",
            "lens": 55,
            "focus_mm": 600,
        }
        for seed in range(10):
            a = online.make_settings(seed, preset="full", overrides=fixed)
            for key, value in fixed.items():
                if not key.startswith("randomize_"):
                    self.assertEqual(getattr(a, key), value)
            self.assertEqual(set(a.appearance), set(appearance.ROLES) - {"board"})
            self.assertEqual(
                (a.mount, a.projection, a.focus_square), ("table", "perspective", None)
            )
        a = online.make_settings(
            0,
            preset="full",
            overrides={"font_file": "custom.ttf", "paper_wave": 0, "focal_mm": 5},
        )
        self.assertEqual(
            (a.font, a.font_file, a.board, a.paper_wave, a.lens),
            ("custom", Path("custom.ttf"), "paper", 0, 25),
        )

    def test_constraints(self):
        for flags in (
            ["--thickness", ".002"],
            ["--slope", "25"],
            ["--thickness", ".25", "--slope", "25"],
        ):
            args = cli.parse([*FULL, "--mount", "wall", *flags])
            for i in range(20):
                a = cli.resolve(args, i)
                self.assertNotEqual(a.hands, "floor")
                self.assertGreater(
                    a.thickness, 1.06 * a.scale * math.tan(math.radians(a.slope))
                )
        for renderer in ("fast", "cycles"):
            args = cli.parse([*FULL, "--renderer", renderer])
            for i in range(32):
                a = cli.resolve(args, i)
                self.assertNotEqual(a.board, "paper")
                self.assertFalse(hasattr(a, "appearance"))
                self.assertFalse(a.randomize_photo or a.dof)

    def test_missing_fonts(self):
        args = cli.parse(FULL)

        def unavailable(name):
            if name != "錦旗":
                raise ValueError(name)

        with patch.object(art, "resolve_font_path", side_effect=unavailable):
            self.assertEqual(cli.resolve(args, 0).font, "錦旗")

    @unittest.skipUnless(sys.platform == "darwin", "Metal backend")
    def test_metal(self):
        with TemporaryDirectory() as directory:
            cli.main(
                [
                    directory,
                    *FULL[1:],
                    "--count",
                    "8",
                    "--width",
                    "320",
                    "--height",
                    "256",
                ]
            )
            for seed in range(8):
                validate.check(Path(directory) / f"{seed:09d}.json")


class FoldingBoard(unittest.TestCase):
    def test_opt_in_metal(self):
        from shogi_synth.v2.paper import FoldingWood
        from shogi_synth.positions import X, Y

        fold = FoldingWood(2 * X + .36, 2 * Y + .36, 5)
        self.assertEqual(fold.intersection_z.shape, (10, 10))
        self.assertGreater(fold.height(0, 0), fold.height(0, Y))
        self.assertEqual(fold.height(0, Y), fold.height(0, -Y))
        flat = online.make_settings(22, preset="physical")
        self.assertFalse(hasattr(flat, "fold_deg"))
        for degree in (1.5, 6):
            a = online.make_settings(22, preset="physical", overrides={"fold_deg": degree, "elevation": 12})
            self.assertEqual(a.board, "wood")
            if sys.platform == "darwin":
                frame = online.render_settings(a, shogi.Board())
                self.assertEqual(frame.metadata["folding"]["fold_deg"], degree)
                validate.check_data(frame.metadata)
