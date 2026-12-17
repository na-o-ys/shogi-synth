"""Surface colors, rigid supports, camera labels and the actual Metal depth pass."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import shogi
from PIL import ImageColor

from shogi_synth.positions import DY, X, Y
from shogi_synth.v2 import appearance, cli, metal
from shogi_synth.v2.online import make_settings, render_settings
from shogi_synth.v2.paper import MARGIN_STEPS, SUBDIVISIONS
from shogi_synth.v2.scene import build
from shogi_synth.v2.validate import check, check_data


def residuals(grid):
    # Solve the four corner correspondences with h33 fixed to one.
    rows, target = [], []
    for x, y in [(0, 0), (9, 0), (9, 9), (0, 9)]:
        u, v = grid[y, x]
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        target += [u, v]
    H = np.r_[np.linalg.solve(rows, target), 1].reshape(3, 3)
    y, x = np.indices((10, 10))
    p = np.stack((x, y, np.ones_like(x)), axis=-1) @ H.T
    return np.linalg.norm(grid - p[:, :, :2] / p[:, :, 2:], axis=-1)


class FloorHands(unittest.TestCase):
    sfen = "4k4/9/9/9/9/9/9/9/4K4 b R3P2b4p 1"

    def test_floor_is_opt_in(self):
        flags = ["--dry-run", "--preset", "random", "--width", "640", "--height", "480"]
        random = cli.parse(flags)
        floor = cli.parse([*flags, "--hands", "floor"])
        self.assertEqual(cli.RANDOM_HANDS, ("stands", "sides", "bars"))
        for seed in range(64):
            original = cli.resolve(random, seed)
            self.assertIn(original.hands, cli.RANDOM_HANDS)
            self.assertEqual(
                vars(cli.resolve(floor, seed)),
                {**vars(original), "hands": "floor", "mount": "table"},
            )

    def test_floor_contact_clearance_and_framing(self):
        for kind in ("wood", "paper", "sheet", "screen"):
            for mode in ("individual", "badge", "stack"):
                with self.subTest(board=kind, counts=mode):
                    a = make_settings(
                        13,
                        preset="physical",
                        overrides={
                            "board": kind,
                            "hands": "floor",
                            "counts": mode,
                            "margin": 0,
                            "hand_layout": "messy",
                            "hand_order": "shuffle",
                            "hand_jitter": 0.35,
                            "hand_rotation": 90,
                            "scale": 1.1,
                            "gote_orientation": "random",
                            "tag_one": True,
                            "tag_size": 0.58,
                            "elevation": 19,
                            "azimuth": 29,
                        },
                    )
                    geo = metal.Geometry()
                    labels, w, *_ = build(a, shogi.Board(self.sfen), backend=geo)
                    grid, table = geo.objects[0], geo.objects[-1]
                    self.assertEqual((grid.name, table.name), ("Grid", "Backdrop"))
                    self.assertFalse(table.flat)
                    self.assertEqual(
                        len(geo.objects),
                        2
                        + len(labels)
                        + sum(badge is not None for _, _, badge in labels),
                    )
                    floor_z = table.location[2] + table.dimensions[2]
                    self.assertAlmostEqual(floor_z, grid.location[2])
                    _, project = metal.camera(a, geo.objects)
                    hands = [item for item in labels if item[0]["square"] is None]
                    self.assertEqual(sum(row["count"] for row, *_ in hands), 10)
                    for row, obj, badge in hands:
                        sign = 1 if row["owner"] == "b" else -1
                        expected = floor_z + 0.001 + row.get("layer", 0) * row["rear"]
                        self.assertAlmostEqual(obj.location[2], expected)
                        for part in (obj, badge) if badge else (obj,):
                            for point in part.bounds():
                                self.assertGreaterEqual(sign * point[0], w / 2 - 1e-9)
                                x, y = project(point)
                                self.assertTrue(0 <= x < a.width and 0 <= y < a.height)

    @unittest.skipUnless(sys.platform == "darwin", "Metal backend")
    def test_floor_metal_passes(self):
        for kind in ("wood", "paper"):
            for mode in ("individual", "badge", "stack"):
                with self.subTest(board=kind, counts=mode):
                    a = make_settings(
                        408,
                        preset="physical",
                        overrides={
                            "board": kind,
                            "hands": "floor",
                            "counts": mode,
                            "sfen": self.sfen,
                            "hand_layout": "messy",
                            "hand_rotation": 5,
                            "hand_jitter": 0.025,
                            "width": 480,
                            "height": 320,
                            "passes": True,
                        },
                    )
                    frame = render_settings(a, shogi.Board(a.sfen), return_passes=True)
                    self.assertEqual(check_data(frame.metadata), 12)
                    for row in frame.metadata["pieces"]:
                        if row["square"] is not None:
                            continue
                        mask = frame.passes["object_id"] == row["object_id"]
                        self.assertEqual(
                            (mask & frame.passes["top"]).sum(),
                            row["visible_top_pixels"],
                        )
                        self.assertTrue((frame.passes["depth"][mask] > 0).all())
                        if mode != "stack" or row["layer"] == 0:
                            self.assertTrue(mask.any())


class Appearance(unittest.TestCase):
    def test_independent_streams_and_contrast(self):
        for role in ("board", "pieces"):
            colors = set()
            for seed in range(256):
                style = appearance.sample(seed, role)
                self.assertEqual(style, appearance.sample(seed, role))
                colors.add(style["color"])
                for delta in (-style["strength"], style["strength"]):
                    bg = appearance.tint(ImageColor.getrgb(style["color"]), delta)
                    for key in ("ink", "promoted") if role == "pieces" else ("ink",):
                        self.assertGreaterEqual(
                            appearance.contrast(bg, ImageColor.getrgb(style[key])), 4.5
                        )
            self.assertGreater(len(colors), 160)

        def resolve(**opts):
            return make_settings(408, preset="physical", overrides=opts)

        all_styles = resolve(randomize_appearance=True).appearance
        self.assertEqual(
            resolve(randomize_board=True).appearance, {"board": all_styles["board"]}
        )
        self.assertEqual(
            resolve(randomize_appearance=True, randomize_board=False).appearance,
            {k: v for k, v in all_styles.items() if k != "board"},
        )
        self.assertEqual(vars(resolve(randomize_appearance=False)), vars(resolve()))

    @unittest.skipUnless(sys.platform == "darwin", "Metal backend")
    def test_cli_thin_paper_and_passes(self):
        with TemporaryDirectory() as d:
            cli.main(
                [
                    d,
                    "--preset",
                    "display",
                    "--renderer",
                    "metal",
                    "--board",
                    "paper",
                    "--piece",
                    "thin",
                    "--paper-curl",
                    "2",
                    "--paper-fold",
                    "center",
                    "--randomize-appearance",
                    "--no-randomize-stand",
                    "--passes",
                    "--width",
                    "480",
                    "--height",
                    "360",
                    "--plies",
                    "0",
                    "--dof",
                ]
            )
            path = Path(d) / "000000000.json"
            self.assertEqual(check(path), 40)
            data = json.loads(path.read_text())
            self.assertNotIn("stand", data["style"]["appearance"])
            self.assertEqual(len(data["paper"]["folds"]), 1)
            with np.load(path.with_suffix(".npz")) as aux:
                self.assertIn("coc_px", aux)
                for row in data["pieces"]:
                    self.assertGreater(row["visible_top_fraction"], 0.95)

    def test_mesh_projection_and_contacts(self):
        for wave in (0, 1.65):
            a = make_settings(
                13,
                preset="physical",
                overrides={
                    "board": "paper",
                    "paper_wave": wave,
                    "paper_fold": "cross",
                    "elevation": 26,
                    "width": 960,
                    "height": 540,
                    "jitter": 0.025,
                },
            )
            board = shogi.Board()
            geo = metal.Geometry()
            labels, *_ = build(a, board, backend=geo)
            paper = geo.objects[0].paper
            _, project = metal.camera(a, geo.objects)
            xyz = paper.vertices()[
                MARGIN_STEPS:-MARGIN_STEPS:SUBDIVISIONS,
                MARGIN_STEPS:-MARGIN_STEPS:SUBDIVISIONS,
                :3,
            ][::-1]
            self.assertEqual(xyz.shape, (10, 10, 3))
            for j, row in enumerate(xyz):
                for i, (x, y, z) in enumerate(row):
                    np.testing.assert_allclose(
                        [x, y, z],
                        [i - X, Y - j * DY, paper.height(i - X, Y - j * DY)],
                        atol=1e-6,
                    )
            grid = np.array([[project(p) for p in row] for row in xyz])
            err = residuals(grid)
            if wave:
                self.assertGreater(np.median(err), 2)
                self.assertGreater(err.max(), 8)
            else:
                self.assertLess(err.max(), 0.001)
            for _, obj, _ in labels:
                for x, y, z in obj.world([(u, v, 0) for u, v, _ in obj.vertices]):
                    self.assertAlmostEqual(z - paper.height(x, y), 0.0005, places=6)
                x, y, z = obj.location
                dx = (paper.height(x + 0.01, y) - paper.height(x - 0.01, y)) / 0.02
                dy = (paper.height(x, y + 0.01) - paper.height(x, y - 0.01)) / 0.02
                n = np.array([-dx, -dy, 1])
                np.testing.assert_allclose(
                    obj.tilt[:, 2], n / np.linalg.norm(n), atol=1e-7
                )

    @unittest.skipUnless(sys.platform == "darwin", "Metal backend")
    def test_projection_depth_and_seed(self):
        opts = {
            "board": "paper",
            "paper_wave": 1.5,
            "paper_fold": "cross",
            "elevation": 38,
            "width": 720,
            "height": 480,
            "randomize_appearance": True,
            "passes": True,
            "sfen": "4k4/9/1+p7/9/4+P4/9/9/9/4K4 b R3P2b4p 1",
        }
        for projection in ("perspective", "ortho"):
            a = make_settings(
                408, preset="tagged", overrides={**opts, "projection": projection}
            )
            board = shogi.Board(a.sfen)
            f = render_settings(a, board, return_passes=True)
            self.assertEqual(check_data(f.metadata), 14)
            rerender = render_settings(a, board, return_passes=True)
            self.assertEqual(f.metadata, rerender.metadata)
            np.testing.assert_array_equal(f.rgb, rerender.rgb)
            geo = metal.Geometry()
            labels, *_ = build(a, board, backend=geo)
            paper = geo.objects[0].paper
            u, project = metal.camera(a, geo.objects)
            # Reconstruct world points from pixel centres and GPU axial depth.
            mask = (f.passes["object_id"] == geo.objects[0].object_id) & f.passes["top"]
            iy, ix = np.where(mask)
            self.assertGreater(len(iy), 10000)
            for y, x in zip(iy[::301], ix[::301]):
                depth = float(f.passes["depth"][y, x])
                scale = depth if projection == "perspective" else 1.0
                coord = np.array(
                    [
                        ((x + 0.5) * 2 / a.width - 1) / u[3] * scale,
                        (1 - (y + 0.5) * 2 / a.height) / u[7] * scale,
                        u[11] - depth,
                    ]
                )
                px, py, pz = coord @ u.reshape(4, 4)[:3, :3]
                self.assertAlmostEqual(pz, paper.height(px, py), delta=0.0001)
            expected = [
                [
                    project((i - X, Y - j * DY, paper.height(i - X, Y - j * DY)))
                    for i in range(10)
                ]
                for j in range(10)
            ]
            self.assertEqual(f.metadata["intersections"], expected)
            self.assertGreater(np.median(residuals(np.array(expected))), 1)
            for row, (_, obj, _) in zip(f.metadata["pieces"], labels, strict=True):
                self.assertEqual(
                    row["top"], [project(p) for p in obj.world(obj.vertices)]
                )
                visible = (f.passes["object_id"] == obj.object_id) & f.passes["top"]
                self.assertEqual(visible.sum(), row["visible_top_pixels"])
            f.metadata["intersections"][3][4][0] += 1
            with self.assertRaisesRegex(ValueError, "paper projection"):
                check_data(f.metadata)
