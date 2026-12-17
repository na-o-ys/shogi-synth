"""Test the packed mesh path without requiring an external asset download."""

import json
import math
import sys
import unittest
import weakref
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import shogi
from PIL import Image

from shogi_synth.v2 import cli, metal
from shogi_synth.v2.online import build_cli_argv, make_settings, render_settings
from shogi_synth.v2.props import catalog
from shogi_synth.v2.validate import check, check_data

SFEN = "4k4/9/2+s6/9/4+P4/9/9/9/4K4 b R3P2b4p 1"


class Props(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        # A low pyramid with non-axis-aligned faces and a two-colour UV map.
        corners = np.array(
            [[-0.5, -0.4, 0], [0.5, -0.4, 0], [0.5, 0.4, 0], [-0.5, 0.4, 0]]
        )
        verts = []
        for i, p in enumerate(corners):
            q = corners[(i + 1) % 4]
            tip = np.array([0, 0, 0.5])
            n = np.cross(q - p, tip - p)
            n /= np.linalg.norm(n)
            for v, uv in zip((p, q, tip), ((0, 1), (1, 1), (0.5, 0)), strict=True):
                verts.append([*v, *n, *uv])
        np.asarray(verts, dtype="<f4").tofile(cls.root / "test.bin")
        image = Image.new("RGB", (64, 64), "red")
        image.paste("blue", (0, 32, 64, 64))
        image.save(cls.root / "test.jpg")
        asset = {
            "name": "pyramid",
            "mesh": "test.bin",
            "texture": "test.jpg",
            "n_verts": 12,
            "n_tris": 4,
            "extent": [1, 0.8, 0.5],
        }
        (cls.root / "manifest.json").write_text(json.dumps({"objects": [asset]}))

    def test_settings_and_random_streams(self):
        for seed in range(64):
            a = make_settings(seed)
            self.assertFalse(hasattr(a, "props_dir") or hasattr(a, "props_count"))
            for opts in (
                {"props_count": 12},
                {"props_dir": self.root, "props_count": 0},
            ):
                self.assertEqual(a, make_settings(seed, overrides=opts))
            b = make_settings(
                seed, overrides={"props_dir": self.root, "props_count": (5, 10)}
            )
            if a.mount == "table" and a.projection == "perspective":
                self.assertTrue(5 <= b.props_count <= 10)
                del b.props_dir, b.props_count
            self.assertEqual(a, b)

    def test_contact_clearance_framing(self):
        board = shogi.Board(SFEN)
        edges = set()
        for board_kind in ("wood", "paper", "sheet", "screen"):
            for i, hands in enumerate(("stands", "sides", "bars", "floor")):
                with self.subTest(board=board_kind, hands=hands):
                    opts = {
                        "board": board_kind,
                        "hands": hands,
                        "hand_layout": "messy",
                        "hand_rotation": 30,
                        "hand_jitter": 0.17,
                        "tag_one": True,
                        "elevation": 18 + i * 20,
                        "azimuth": 83 * i,
                        "props_dir": self.root,
                        "props_count": 12,
                    }
                    a = make_settings(44 + i, preset="tagged", overrides=opts)
                    geo = metal.Geometry()
                    metal.build(a, board, backend=geo)
                    plain = metal.Geometry()
                    metal.build(without_props(a), board, backend=plain)
                    np.testing.assert_array_equal(
                        metal.camera(a, geo.objects)[0],
                        metal.camera(a, plain.objects)[0],
                    )
                    table = plain.objects[-1]
                    self.assertEqual(table.name, "Backdrop")
                    table = geo.objects[len(plain.objects) - 1]
                    self.assertEqual(len(geo.props), 12)
                    for k, prop in enumerate(geo.props):
                        x, y, z = prop.location
                        self.assertAlmostEqual(
                            z, table.location[2] + table.dimensions[2]
                        )
                        self.assertTrue(1.2 <= prop.scale <= 4.8)
                        for j, coord in enumerate((x, y)):
                            if abs(coord) >= geo.protected[j] + prop.radius:
                                edges.add((j, coord > 0))
                        self.assertTrue(
                            any(
                                abs(v) >= b + prop.radius
                                for v, b in zip((x, y), geo.protected, strict=True)
                            )
                        )
                        for other in geo.props[:k]:
                            self.assertGreater(
                                math.dist(other.location, prop.location),
                                prop.radius + other.radius,
                            )
                    for obj in plain.objects[:-1]:
                        for x, y, _ in obj.bounds():
                            self.assertLess(abs(x), geo.protected[0])
                            self.assertLess(abs(y), geo.protected[1])
        self.assertEqual(len(edges), 4)

    @unittest.skipUnless(sys.platform == "darwin", "Metal backend")
    def test_paper_mesh_depth_shadows_and_cli(self):
        opts = {
            "sfen": SFEN,
            "board": "paper",
            "hands": "floor",
            "passes": True,
            "dof": True,
            "width": 512,
            "height": 384,
            "padding": 0.16,
            "props_dir": self.root,
            "props_count": 10,
        }
        a = make_settings(23, preset="physical", overrides=opts)
        board = shogi.Board(SFEN)
        frame = render_settings(a, board, return_passes=True)
        bare = render_settings(without_props(a), board, return_passes=True)
        self.assertEqual(frame.metadata["pieces"], bare.metadata["pieces"])
        self.assertEqual(
            frame.metadata["intersections"], bare.metadata["intersections"]
        )
        ids = frame.passes["object_id"]
        mask = np.isin(ids, [p["object_id"] for p in frame.metadata["props"]])
        self.assertGreater(mask.sum(), 1000)
        self.assertFalse(frame.passes["top"][mask].any())
        self.assertTrue(np.isfinite(frame.passes["depth"]).all())
        self.assertTrue((frame.passes["depth"][mask] > 0).all())
        self.assertTrue((frame.passes["coc_px"][mask] > 0).any())
        self.assertTrue((frame.rgb[mask, 0] > 120).any())
        self.assertTrue((frame.rgb[mask, 2] > 120).any())
        # The shared shadow/height maps darken the table beyond mesh silhouettes.
        table = int(
            next(k for k, v in frame.metadata["objects"].items() if v == "Backdrop")
        )
        delta = bare.rgb.astype(float).mean(axis=-1) - frame.rgb.mean(axis=-1)
        self.assertGreater(np.count_nonzero((ids == table) & (delta > 10)), 100)
        with TemporaryDirectory() as out:
            cli.main([out, *build_cli_argv(23, preset="physical", overrides=opts)])
            path = Path(out) / "000000023.json"
            self.assertEqual(check(path), 14)
            self.assertEqual(json.loads(path.read_text()), frame.metadata)
            with np.load(path.with_suffix(".npz")) as saved:
                for key, value in frame.passes.items():
                    np.testing.assert_array_equal(saved[key], value)
        frame.metadata["props"][0]["location"][:2] = [0, 0]
        with self.assertRaisesRegex(ValueError, "prop on board"):
            check_data(frame.metadata)

    @unittest.skipUnless(sys.platform == "darwin", "Metal backend")
    def test_cache_and_bad_mesh(self):
        asset = catalog(str(self.root))[0]
        cached = metal._upload_asset(asset)
        self.assertIs(cached, metal._upload_asset(asset))
        ref = weakref.ref(cached)
        del cached
        limit = metal._upload_asset.cache_info().maxsize
        self.assertGreaterEqual(limit, 128)
        for i in range(limit):
            metal._upload_asset(replace(asset, name=str(i)))
        self.assertIsNone(ref())
        self.assertEqual(metal._upload_asset.cache_info().currsize, limit)
        with self.assertRaisesRegex(ValueError, "vertex buffer"):
            metal._upload_asset(replace(asset, n_verts=15))


def without_props(a):
    return type(a)(
        **{k: v for k, v in vars(a).items() if k not in ("props_dir", "props_count")}
    )
