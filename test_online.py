"""Exercise the online path with the same tests in the bpy and training venvs."""

import gc
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np
import shogi
from PIL import Image

from shogi_synth.v2 import cli, metal, positions
from shogi_synth.v2.art import resolve_font_path
from shogi_synth.v2.online import (
    OnlineMetalRenderer,
    build_cli_argv,
    make_settings,
    render_batch,
    render_settings,
    synth_provenance,
)
from shogi_synth.v2.validate import check_data

SFEN = "4k4/9/2+s6/9/4+P4/9/9/9/4K4 b R3P2b4p 1"
SIZE = {"width": 384, "height": 256}


def run_cli(*args):
    return subprocess.check_output(
        [sys.executable, "-m", "shogi_synth.v2", *args], text=True
    ).splitlines()


class Settings(unittest.TestCase):
    def test_cli_defaults_and_overrides(self):
        a = make_settings(17)
        expected = cli.resolve(
            cli.parse(
                [".", "--renderer", "metal", "--position", "suisho", "--seed", "17"]
            ),
            17,
        )
        self.assertEqual(vars(a), {**vars(expected), "directory": None})
        font = resolve_font_path("YujiMai")
        opts = {
            "font_file": font,
            "sfen": SFEN,
            "coordinates": False,
            "double": True,
            "passes": False,
            "tag_one": True,
            "dof": True,
            "focus_square": "3c",
            "hand_layout": "fan",
        }
        opts["randomize-photo"] = False
        a = make_settings(12, preset="tagged", overrides=opts)
        self.assertEqual((a.font, a.font_file, a.position), ("custom", font, "sfen"))
        self.assertTrue(a.tag_one and a.double and a.dof)
        self.assertFalse(a.coordinates or a.randomize_photo or a.passes)
        self.assertEqual((a.focus_square, a.hand_layout), ("3c", "fan"))
        self.assertIsNone(resolve_font_path("錦旗"))
        with self.assertRaises(ValueError):
            resolve_font_path("missing", "missing.ttf")
        for overrides in (
            {"width": 44},
            {"sfen": SFEN, "position-seed": 3},
            {"dof": True, "projection": "ortho"},
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                make_settings(1, overrides=overrides)

    def test_mixed_positions(self):
        a = make_settings(2, overrides={"position_seed": 4, "plies": 1})
        b = make_settings(3, overrides={"sfen": SFEN})
        c = make_settings(4, position="legacy", overrides={"plies": 0})
        with patch.object(positions, "suisho_batch", return_value=[SFEN]) as batch:
            pairs = positions.boards_batch([a, b, c, a])
            batch.assert_called_once_with([(4, 1)])
        self.assertEqual([s for s, _ in pairs], [a, b, c, a])
        self.assertEqual(
            [board.sfen() for _, board in pairs],
            [SFEN, SFEN, shogi.Board().sfen(), SFEN],
        )
        self.assertIsNot(pairs[0][1], pairs[-1][1])


class Suisho(unittest.TestCase):
    def test_duplicates_chunks_and_cleanup(self):
        requests = [(i, 2) for i in range(260)] + [(0, 2), (2, 2), (4, 3)]
        expected = positions.suisho_batch(requests)
        with positions.SuishoSession() as session:
            self.assertEqual(session.generate_batch([]), [])
            self.assertIsNone(session._process)
            with self.assertRaises(ValueError):
                session.generate_batch(requests, chunk_size=0)
            self.assertEqual(session.generate_batch(requests, chunk_size=512), expected)
            proc = session._process
            self.assertEqual(
                session.generate_batch(requests[:5], chunk_size=2),
                run_cli(
                    "--sfen-only",
                    "--position",
                    "suisho",
                    "--plies",
                    "2",
                    "--count",
                    "5",
                ),
            )
            with ThreadPoolExecutor(2) as pool:
                results = list(
                    pool.map(session.generate_batch, [requests[:3], requests[4:7]])
                )
            self.assertEqual(results, [expected[:3], expected[4:7]])
            self.assertIs(session._process, proc)
        session.close()
        self.assertEqual(proc.returncode, 0)
        with self.assertRaises(ProcessLookupError):
            os.kill(proc.pid, 0)

    def test_gc_and_worker_errors(self):
        session = positions.SuishoSession()
        session.generate_batch([(0, 0)])
        proc, ref = session._process, weakref.ref(session)
        del session
        gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(proc.returncode, 0)
        for reply in ("", "print('', flush=True)"):
            script = (
                "import sys; input(); print('test failure', file=sys.stderr); " + reply
            )
            command = ([sys.executable, "-c", script], Path.cwd(), os.environ)
            with (
                patch.object(positions, "_worker_command", return_value=command),
                positions.SuishoSession() as session,
            ):
                with self.assertRaisesRegex(RuntimeError, "test failure"):
                    session.generate_batch([(1, 1)])
                self.assertIsNone(session._process)


@unittest.skipUnless(sys.platform == "darwin", "Metal backend")
class Online(unittest.TestCase):
    def test_no_frame_writes_and_lazy_session(self):
        a = make_settings(1, preset="app", overrides={**SIZE, "sfen": SFEN})
        b = make_settings(2, preset="app", overrides={**SIZE, "plies": 1})
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(tempfile, "tempdir", tmp),
            patch.object(tempfile, "TemporaryDirectory", side_effect=AssertionError),
            patch.object(Path, "write_text", side_effect=AssertionError),
            patch.object(Image.Image, "save", side_effect=AssertionError),
            patch.object(np, "savez", side_effect=AssertionError),
            OnlineMetalRenderer() as renderer,
        ):
            frame = metal.render_memory(
                a, shogi.Board(SFEN), return_passes=True, validate=True
            )
            explicit = renderer.render_one(b, board=shogi.Board(SFEN))
            self.assertIsNone(renderer.session._process)
            np.testing.assert_array_equal(
                explicit.rgb, render_batch([b], boards=[shogi.Board(SFEN)])[0].rgb
            )
            first, second = renderer.render_batch([a, b])
            proc = renderer.session._process
            self.assertIsNotNone(proc)
            np.testing.assert_array_equal(first.rgb, frame.rgb)
            np.testing.assert_array_equal(second.rgb, renderer.render_one(b).rgb)
            self.assertIs(renderer.session._process, proc)
            self.assertIsNone(first.passes)
            self.assertTrue(first.targets["visibility_computed"])
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual(proc.returncode, 0)

    def test_cli_and_previous_rgbx_encoder(self):
        options = {
            "preset": "tagged",
            "overrides": {
                **SIZE,
                "sfen": SFEN,
                "dof": True,
                "passes": True,
                "font": "YujiMai",
                "tag_one": True,
            },
        }
        a = make_settings(8, **options)
        frame = metal.render_memory(
            a, shogi.Board(SFEN), compute_visibility=True, return_passes=True
        )
        with tempfile.TemporaryDirectory() as tmp:
            [name] = run_cli(tmp, *build_cli_argv(8, **options))
            base = Path(name)
            self.assertEqual(
                frame.metadata, json.loads(base.with_suffix(".json").read_text())
            )
            with np.load(base.with_suffix(".npz")) as saved:
                self.assertEqual(set(saved.files), set(frame.passes))
                for key, values in frame.passes.items():
                    np.testing.assert_array_equal(values, saved[key])
            jpeg = base.with_suffix(".jpg").read_bytes()
            rgbx = np.pad(frame.rgb, ((0, 0), (0, 0), (0, 1)), constant_values=255)
            for image in (
                Image.fromarray(frame.rgb, "RGB"),
                Image.frombuffer(
                    "RGBX", (a.width, a.height), rgbx, "raw", "RGBX", 0, 1
                ),
            ):
                buf = io.BytesIO()
                image.save(buf, format="JPEG", quality=96, subsampling=0)
                self.assertEqual(buf.getvalue(), jpeg)
        with self.assertRaisesRegex(ValueError, "test: image dimensions"):
            check_data(frame.metadata, image_size=[1, 1], label="test")

    def test_legacy_visibility_rounding(self):
        # Pre-refactor random seed 0, square 7a, from the NumPy 1.26 CLI.
        polygon = [
            [766.5098, 491.6509],
            [731.1548, 511.4965],
            [754.464, 541.2121],
            [771.6531, 540.9586],
            [780.6267, 526.5265],
        ]
        self.assertEqual(
            metal._visibility([0, 1439], 1, polygon), (1439, 0.9997446424339386)
        )

    def test_styles_and_visibility(self):
        board = shogi.Board(SFEN)
        for preset, opts in [
            ("physical", {}),
            ("physical", {"elevation": 12}),
            ("display", {"mount": "wall"}),
            ("app", {}),
            ("tagged", {"tag_one": True}),
            ("random", {}),
            ("app", {"counts": "stack"}),
            ("physical", {"dof": True}),
        ]:
            with self.subTest(preset=preset, opts=opts):
                a = make_settings(
                    7, preset=preset, overrides={**SIZE, "sfen": SFEN, **opts}
                )
                before = vars(a).copy()
                frame = render_settings(a, board, return_passes=True)
                bare = render_settings(a, board, compute_visibility=False)
                summary = render_settings(a, board)
                self.assertEqual(vars(a), before)
                self.assertTrue(frame.rgb.flags.c_contiguous)
                self.assertEqual(frame.rgb.shape, (a.height, a.width, 3))
                self.assertEqual(frame.rgb.dtype, np.uint8)
                np.testing.assert_array_equal(frame.rgb, bare.rgb)
                np.testing.assert_array_equal(frame.rgb, summary.rgb)
                self.assertEqual(frame.metadata, summary.metadata)
                self.assertIsNone(summary.passes)
                self.assertIsNone(bare.passes)
                self.assertNotIn("objects", bare.metadata)
                self.assertFalse(bare.targets["visibility_computed"])
                self.assertTrue(
                    np.isnan(bare.targets["board_visible_top_fraction"]).all()
                )
                self.assertTrue((bare.targets["board_visible_top_pixels"] == -1).all())
                np.testing.assert_array_equal(
                    bare.targets["hand_counts"], bare.targets["hand_visible_counts"]
                )
                self.assertEqual("coc_px" in frame.passes, a.dof)
                if a.dof:
                    self.assertEqual(frame.passes["coc_px"].dtype, np.float32)
                self.check_targets(frame, board)
                if a.counts == "stack" and preset == "app":
                    self.assertEqual(
                        frame.targets["hand_visible_counts"].tolist(),
                        [[1, 0, 0, 0, 0, 0, 1], [0, 1, 0, 0, 0, 0, 1]],
                    )
                    self.assertFalse(frame.targets["hand_side_visible"].any())
                if a.tag_one:
                    self.assertEqual(
                        sum(p["has_tag"] for p in frame.targets["pieces"]), 4
                    )

    def check_targets(self, frame, board):
        t, passes = frame.targets, frame.passes
        self.assertEqual(t["sfen"], board.sfen())
        self.assertTrue(t["visibility_computed"])
        self.assertEqual(t["hand_order"], tuple("RBGSNLP"))
        self.assertEqual(
            t["hand_counts"].tolist(), [[1, 0, 0, 0, 0, 0, 3], [0, 2, 0, 0, 0, 0, 4]]
        )
        self.assertTrue(t["hand_side_inside_frame"].all())
        for key, shape, dtype in (
            ("intersections", (10, 10, 2), np.float32),
            ("grid", (4, 2), np.float32),
            ("board_quad", (4, 2), np.float32),
            ("board_owner", (81,), np.int8),
            ("board_piece_type", (81,), np.int8),
            ("board_top_polys", (81, 5, 2), np.float32),
            ("board_top_centers", (81, 2), np.float32),
            ("board_inside_frame", (81,), bool),
            ("board_visible_top_pixels", (81,), np.int32),
            ("board_visible_top_fraction", (81,), np.float32),
            ("hand_counts", (2, 7), np.int32),
            ("hand_visible_counts", (2, 7), np.int32),
            ("hand_side_inside_frame", (2,), bool),
            ("hand_side_visible", (2,), bool),
        ):
            self.assertEqual((t[key].shape, t[key].dtype), (shape, dtype))
        for i in range(81):
            p = board.piece_at(i)
            self.assertEqual(t["board_symbols"][i], p.symbol() if p else ".")
            self.assertEqual(t["board_owner"][i], p.color if p else -1)
            self.assertEqual(t["board_piece_type"][i], p.piece_type if p else 0)
            if not p:
                self.assertTrue(np.isnan(t["board_top_polys"][i]).all())
                self.assertTrue(np.isnan(t["board_top_centers"][i]).all())
                self.assertEqual(t["board_visible_top_pixels"][i], -1)
        for key, dtype in (
            ("object_id", np.int16),
            ("top", bool),
            ("depth", np.float32),
        ):
            self.assertEqual(passes[key].dtype, dtype)
            self.assertEqual(passes[key].shape, frame.rgb.shape[:2])
        ids = passes["object_id"][passes["top"]]
        counts = np.zeros((2, 7), np.int32)
        for p, row in zip(t["pieces"], frame.metadata["pieces"], strict=True):
            self.assertNotIn("visible_tag_pixels", row)
            n = np.count_nonzero(ids == row["object_id"])
            self.assertEqual(p["visible_top_pixels"], n)
            self.assertEqual(p["has_tag"], "tag" in row)
            if p["has_tag"]:
                self.assertEqual(p["tag"].shape, (4, 2))
                self.assertEqual(
                    p["visible_tag_pixels"], np.count_nonzero(ids == row["tag_id"])
                )
                self.assertTrue(0 <= p["visible_tag_fraction"] <= 1)
            if p["square"]:
                i = shogi.SQUARE_NAMES.index(p["square"])
                self.assertEqual(t["board_visible_top_pixels"][i], n)
                np.testing.assert_array_equal(
                    p["top"].mean(axis=0), t["board_top_centers"][i]
                )
            elif p["inside_frame"] and n:
                counts[p["owner_id"], t["hand_order"].index(p["symbol"].upper())] += p[
                    "count"
                ]
        np.testing.assert_array_equal(t["hand_visible_counts"], counts)
        np.testing.assert_array_equal(
            t["hand_side_visible"], np.all(counts == t["hand_counts"], axis=1)
        )

    def test_threaded_draw_and_pass_defaults(self):
        settings = [
            make_settings(
                i,
                preset="app",
                overrides={"width": 256 + i, "height": 320, "passes": True},
            )
            for i in range(3)
        ]

        def draw(a):
            return metal.render_memory(a, shogi.Board(), compute_visibility=False)

        with ThreadPoolExecutor(3) as pool:
            frames = list(pool.map(draw, settings * 2))
        for first, second in zip(frames[:3], frames[3:], strict=True):
            np.testing.assert_array_equal(first.rgb, second.rgb)
            self.assertIsNotNone(first.passes)
            self.assertTrue(first.targets["visibility_computed"])
            self.assertTrue(first.targets["hand_side_visible"].all())

    def test_provenance(self):
        file = resolve_font_path("YujiMai")
        p = synth_provenance(font_names=("gothic", "rounded"), font_files=[file])
        json.dumps(p)
        self.assertRegex(p["git_sha"], r"^[0-9a-f]{40}$")
        self.assertEqual(p["git_dirty"], bool(p["git_dirty_files"]))
        self.assertIn("shogi_synth/v2/online.py", p["source_sha256"])
        self.assertIn("shogi_synth/v2/raster.metal", p["source_sha256"])
        self.assertIn("shogi_synth/assets/pieces/sizes.json", p["asset_sha256"])
        for path, digest in p["asset_sha256"].items():
            self.assertEqual(
                hashlib.sha256((Path(p["git_root"]) / path).read_bytes()).hexdigest(),
                digest,
            )
        self.assertEqual(
            p["suisho"]["weights"]["sha256"],
            "768068f0d534a0603a5d38bcd143de6bbca820d5f1c95a14d40863e5b7892d76",
        )
        for name in ("gothic", "rounded", str(file)):
            self.assertRegex(p["fonts"][name]["sha256"], r"^[0-9a-f]{64}$")
        self.assertTrue(p["metal"]["device_name"])
        self.assertGreater(p["metal"]["recommended_max_working_set_bytes"], 0)
        self.assertIn("clang", p["clang_version"])


if __name__ == "__main__":
    unittest.main()
