import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from shogi_synth.v2.cli import main, parse, resolve
from shogi_synth.v2.validate import check


class PairedScenes(unittest.TestCase):
    def test_default_preset(self):
        for renderer in ("metal", "fast"):
            opts = [".", "--renderer", renderer]
            default = parse(opts)
            explicit = parse([*opts, "--preset=random"])
            for seed in range(32):
                self.assertEqual(resolve(default, seed), resolve(explicit, seed))
        wood = resolve(parse([".", "--renderer", "metal", "--preset", "physical"]), 3)
        self.assertEqual(
            (wood.board, wood.piece, wood.hands, wood.elevation),
            ("wood", "wood", "stands", 53),
        )
        self.assertFalse(wood.randomize_photo or wood.dof)

    def test_dry_run(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch

        stream = io.StringIO()
        with redirect_stdout(stream), patch("shogi_synth.v2.cli.boards") as sampler:
            main(
                [
                    "--dry-run",
                    "--renderer",
                    "metal",
                    "--seed",
                    "18",
                    "--count",
                    "3",
                    "--position",
                    "suisho",
                    "--mount",
                    "wall",
                ]
            )
            sampler.assert_not_called()
        rows = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([r["seed"] for r in rows], [18, 19, 20])
        self.assertTrue(
            all(r["mount"] == "wall" and r["randomize_photo"] for r in rows)
        )

    def test_random_lens(self):
        for opts in (["--lens", "25"], ["--focal-mm", "5", "--sensor-mm", "7.2"]):
            args = parse([".", "--renderer", "metal", *opts])
            for seed in range(32):
                a = resolve(args, seed)
                self.assertEqual(a.projection, "perspective")
                self.assertAlmostEqual(a.lens, 25)

    def test_overrides(self):
        a = resolve(
            parse(
                [
                    ".",
                    "--preset",
                    "app",
                    "--hands",
                    "sides",
                    "--piece",
                    "thin",
                    "--margin",
                    "0.15",
                    "--columns",
                    "3",
                ]
            ),
            5,
        )
        self.assertEqual(
            (a.hands, a.piece, a.counts, a.margin, a.columns),
            ("sides", "thin", "badge", 0.15, 3),
        )
        args = parse([".", "--preset", "random", "--font", "YujiMai"])
        self.assertEqual(resolve(args, 5), resolve(args, 5))
        self.assertEqual(resolve(args, 51).font, "YujiMai")

    def test_frames(self):
        sfen = "4k4/9/9/9/9/9/9/9/4K4 b RBG2N18Prb3g4s2n4l 1"
        with TemporaryDirectory() as d:

            def frame(name, *args):
                out = Path(d) / name
                main(
                    [
                        str(out),
                        "--preset",
                        name,
                        "--sfen",
                        sfen,
                        "--samples",
                        "1",
                        "--width",
                        "320",
                        "--height",
                        "256",
                        "--font",
                        "YujiMai",
                        *args,
                    ]
                )
                path = out / "000000000.json"
                self.assertEqual(check(path), 40)
                return json.loads(path.read_text())

            a = frame("physical", "--elevation", "18")
            b = frame("tagged", "--elevation", "18")
            self.assertEqual(a["grid"], b["grid"])
            self.assertEqual(len(a["pieces"]), 40)
            self.assertEqual(max(r["count"] for r in b["pieces"]), 18)
            c = frame("display", "--piece", "thin", "--columns", "1")
            self.assertTrue(all(r["rear"] == r["tip"] == 0.009 for r in c["pieces"]))
            e = frame("app", "--tag-one", "--tag", "times")
            self.assertTrue(
                all(("tag" in r) == (r["square"] is None) for r in e["pieces"])
            )
            path = Path(d) / "app/000000000.json"
            e["pieces"][-1]["count"] += 1
            path.write_text(json.dumps(e))
            with self.assertRaises(ValueError):
                check(path)


class HandLayouts(unittest.TestCase):
    def test_cross_product(self):
        from collections import Counter
        from itertools import product

        from shogi_synth.v2.hands import AXES, layout

        hand = Counter({7: 1, 5: 2, 3: 2, 1: 18})
        args = resolve(parse(["."]), 6)
        for (
            args.hands,
            args.counts,
            args.hand_layout,
            args.hand_order,
            args.gote_orientation,
        ) in product(
            ("stands", "sides", "bars", "floor"),
            ("individual", "badge", "stack"),
            AXES["hand_layout"],
            AXES["hand_order"],
            AXES["gote_orientation"],
        ):
            sizes = {
                "stands": (5.9, 5.9),
                "floor": (5.9, 5.9),
                "sides": (1.46, 9.38),
                "bars": (9.38, 3.27),
            }
            w, h = sizes[args.hands]
            slots = layout(args, hand, 1, w, h)
            self.assertEqual(slots, layout(args, hand, 1, w, h))
            actual = Counter()
            for point in slots:
                actual[point.kind] += point.count
                self.assertLess(abs(point.x), w / 2)
                self.assertLess(abs(point.y), h / 2)
                if args.hand_order == "fixed":
                    self.assertEqual(point.index, 7 - point.kind)
                if args.counts == "individual":
                    self.assertEqual(point.count, 1)
            self.assertEqual(actual, hand)

    def test_orientation_and_stack(self):
        with TemporaryDirectory() as d:
            sfen = "4k4/9/9/9/9/9/9/9/4K4 b 2P3p 1"

            def render(name, *args):
                out = Path(d) / name
                main(
                    [
                        str(out),
                        "--preset",
                        "app",
                        "--font",
                        "YujiMai",
                        "--sfen",
                        sfen,
                        "--width",
                        "256",
                        "--height",
                        "360",
                        "--samples",
                        "1",
                        *args,
                    ]
                )
                data = json.loads((out / "000000000.json").read_text())
                return [
                    r
                    for r in data["pieces"]
                    if r["owner"] == "w" and r["square"] is None
                ]

            r = render("mixed", "--tag-orientation", "upright")[0]
            self.assertEqual(
                (r["angle_deg"], r["tag_angle_deg"], r["count"]), (180, 0, 3)
            )
            r = render("both", "--gote-orientation", "upright")[0]
            self.assertEqual((r["angle_deg"], r["tag_angle_deg"]), (0, 0))
            stack = render("stack", "--counts", "stack", "--piece", "wood")
            self.assertEqual([p["layer"] for p in stack], [0, 1, 2])
            self.assertTrue(all(p["count"] == 1 and "tag" not in p for p in stack))


class PositionSampling(unittest.TestCase):
    def test_mount_independent(self):
        a = parse([".", "--preset", "random"])
        self.assertEqual({resolve(a, i).mount for i in range(32)}, {"table", "wall"})
        for mount in ("wall", "table"):
            fixed = parse([".", "--preset", "random", "--mount", mount])
            for i in range(10):
                self.assertEqual(
                    vars(resolve(fixed, i)), {**vars(resolve(a, i)), "mount": mount}
                )
        self.assertEqual(
            resolve(parse([".", "--preset", "physical"]), 1).mount, "table"
        )

    def test_sfen_only(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch

        buf = io.StringIO()
        with redirect_stdout(buf):
            main(["--sfen-only", "--plies", "0"])
        initial = buf.getvalue().strip()
        self.assertTrue(initial.endswith(" b - 1"))
        buf = io.StringIO()
        with (
            patch(
                "shogi_synth.v2.positions.suisho_batch", return_value=[initial]
            ) as sample,
            redirect_stdout(buf),
        ):
            main(
                [
                    "--sfen-only",
                    "--position",
                    "suisho",
                    "--position-seed",
                    "12",
                    "--count",
                    "3",
                    "--plies",
                    "0",
                ]
            )
        sample.assert_called_once_with([(12, 0)])
        self.assertEqual(buf.getvalue().splitlines(), [initial] * 3)

    def test_random_plies(self):
        a = parse([".", "--position", "suisho", "--position-seed", "25"])
        self.assertEqual(resolve(a, 5).plies, resolve(a, 11).plies)
        self.assertTrue(20 <= resolve(a, 11).plies <= 120)


class Renderers(unittest.TestCase):
    def test_options(self):
        self.assertEqual(parse(["."]).renderer, "fast")
        for bad in (
            ["--passes"],
            ["--jobs", "0"],
            ["--dry-run"],
            ["--projection", "ortho", "--lens", "25"],
            ["--renderer", "metal", "--focal-mm", "100"],
        ):
            with self.assertRaises(SystemExit):
                parse([".", *bad])

    @unittest.skipUnless(sys.platform == "darwin", "Metal backend")
    def test_geometry_and_masks(self):
        with TemporaryDirectory() as d:

            def frame(mode, *args):
                folder = Path(d) / mode
                main(
                    [
                        str(folder),
                        "--renderer",
                        mode,
                        "--width",
                        "480",
                        "--height",
                        "360",
                        "--font",
                        "YujiMai",
                        "--sfen",
                        "4k4/9/9/9/9/9/9/9/4K4 b RBG2N18Prb3g4s2n4l 1",
                        *args,
                    ]
                )
                return json.loads((folder / "000000000.json").read_text())

            params = [
                "--preset",
                "display",
                "--mount",
                "wall",
                "--elevation",
                "22",
                "--azimuth",
                "46",
                "--counts",
                "badge",
            ]
            a = frame("fast", *params, "--samples", "1")
            b = frame("metal", *params, "--passes")
            np.testing.assert_allclose(
                a["intersections"], b["intersections"], atol=0.01
            )
            with np.load(Path(d) / "metal/000000000.npz") as data:
                ids, top, depth = data["object_id"], data["top"], data["depth"]
                self.assertEqual(ids.shape, (360, 480))
                self.assertTrue(np.all(depth[ids != 0] > 0))
                for x, y in zip(a["pieces"], b["pieces"], strict=True):
                    np.testing.assert_allclose(x["top"], y["top"], atol=0.01)
                    if "tag" in x:
                        np.testing.assert_allclose(x["tag"], y["tag"], atol=0.01)
                        self.assertEqual(b["objects"][str(y["tag_id"])], "Count")
                    self.assertEqual(
                        y["visible_top_pixels"], np.sum((ids == y["object_id"]) & top)
                    )

    @unittest.skipUnless(sys.platform == "darwin", "Metal backend")
    def test_ortho_stack(self):
        with TemporaryDirectory() as d:
            main(
                [
                    d,
                    "--renderer",
                    "metal",
                    "--passes",
                    "--preset",
                    "app",
                    "--counts",
                    "stack",
                    "--font",
                    "YujiMai",
                    "--sfen",
                    "4k4/9/9/9/9/9/9/9/4K4 b 2P 1",
                ]
            )
            rows = json.loads((Path(d) / "000000000.json").read_text())["pieces"]
            pawns = [r for r in rows if r["symbol"] == "P"]
            self.assertEqual(pawns[0]["visible_top_pixels"], 0)
            self.assertGreater(pawns[1]["visible_top_fraction"], 0.98)

    @unittest.skipUnless(sys.platform == "darwin", "Metal backend")
    def test_coverage_preserves_discrete_labels(self):
        from PIL import Image

        from shogi_synth.v2.metal import Geometry, camera, draw

        a = resolve(
            parse(
                [
                    ".",
                    "--preset",
                    "app",
                    "--renderer",
                    "metal",
                    "--passes",
                    "--width",
                    "257",
                    "--height",
                    "193",
                ]
            ),
            0,
        )
        geo = Geometry()
        for size, level, color in [(8, 0, "black"), (4, 1, "white")]:
            geo.box(
                color,
                0,
                0,
                level,
                size,
                size,
                0.1,
                (Image.new("RGB", (8, 8), color), True),
                0,
            )
        geo.objects[-1].rotation_euler.z = 0.27
        uniforms, _ = camera(a, geo.objects)
        rgba, aux = draw(a, geo.objects, uniforms)
        # The diagonal white edge produces partial coverage over black,
        # while IDs and depth at pixel centres stay on one of the two planes.
        crop = np.s_[30:163, 62:195]
        colors = rgba[crop][:, :, 0]
        self.assertGreater(np.count_nonzero((colors > 0) & (colors < 255)), 100)
        ids, depths = aux[crop].transpose(2, 0, 1)
        np.testing.assert_array_equal(np.unique(ids), [1, 2])
        np.testing.assert_allclose(depths, np.where(ids == 1, 39.9, 38.9), atol=0.0001)
        a.passes = False
        np.testing.assert_array_equal(rgba, draw(a, geo.objects, uniforms)[0])

    def test_photo_options(self):
        def settings(*opts, seed=33):
            return resolve(parse([".", "--renderer", "metal", *opts]), seed)

        clean = settings("--preset", "physical")
        self.assertEqual((clean.reflection, clean.sensor_noise), (1, 0))
        a = settings("--preset", "random")
        self.assertTrue(a.randomize_photo)
        self.assertEqual(a, settings("--preset", "random"))
        b = settings("--randomize-photo", "--reflection", "0")
        self.assertEqual((b.reflection, b.sensor_noise), (0, a.sensor_noise))
        c = settings("--preset", "random", "--no-randomize-photo")
        self.assertEqual((c.reflection, c.sensor_noise), (1, 0))
        for field in (
            "board",
            "font",
            "mount",
            "azimuth",
            "elevation",
            "position_seed",
        ):
            self.assertEqual(getattr(a, field), getattr(c, field))
        self.assertNotEqual(
            a.sensor_noise, settings("--randomize-photo", seed=34).sensor_noise
        )

    @unittest.skipUnless(sys.platform == "darwin", "Metal backend")
    def test_photo_signal_and_labels(self):
        from PIL import Image

        from shogi_synth.v2.metal import Geometry, camera, draw

        a = resolve(
            parse(
                [
                    ".",
                    "--renderer",
                    "metal",
                    "--passes",
                    "--preset",
                    "physical",
                    "--projection",
                    "ortho",
                    "--width",
                    "257",
                    "--height",
                    "193",
                    "--azimuth",
                    "50",
                    "--elevation",
                    "60",
                ]
            ),
            33,
        )
        geo = Geometry()
        geo.box(
            "surface", 0, 0, 0, 8, 8, 0.1, (Image.new("RGB", (8, 8), "gray"), False), 0
        )
        uniforms, _ = camera(a, geo.objects)
        base, labels = draw(a, geo.objects, uniforms)
        a.reflection = 3.0
        bright, aux = draw(a, geo.objects, uniforms)
        np.testing.assert_array_equal(labels, aux)
        self.assertGreater(bright[:, :, :3].mean(), base[:, :, :3].mean() + 1)
        a.reflection = 1.0
        a.sensor_noise = 5.0
        noisy, aux = draw(a, geo.objects, uniforms)
        np.testing.assert_array_equal(labels, aux)
        np.testing.assert_array_equal(noisy, draw(a, geo.objects, uniforms)[0])
        diff = noisy[:, :, :3].astype(float) - base[:, :, :3]
        self.assertLess(abs(diff.mean()), 0.2)
        self.assertTrue(3 < diff.std() < 7)
        a.seed += 1
        self.assertFalse(np.array_equal(noisy, draw(a, geo.objects, uniforms)[0]))


class ThinLens(unittest.TestCase):
    def test_physical_units(self):
        from shogi_synth.v2.metal import lens_parameters

        opts = [
            ".",
            "--renderer",
            "metal",
            "--preset",
            "physical",
            "--sensor-mm",
            "7.2",
            "--focal-mm",
            "5",
            "--focus-mm",
            "450",
        ]
        a = resolve(parse(opts), 0)
        self.assertAlmostEqual(a.lens, 25)
        self.assertTrue(a.dof)
        params = lens_parameters(a, np.ones(16), 9.36)
        scale = params["coc_scale_px"]
        for z, diameter in [(300, 2.43), (450, 0), (600, 1.21)]:
            self.assertAlmostEqual(scale * abs(1 - 450 / z), diameter, places=2)
        a.f_stop *= 2
        self.assertAlmostEqual(
            lens_parameters(a, np.ones(16), 9.36)["coc_scale_px"], scale / 2
        )
        a.focus_mm = 5
        with self.assertRaises(ValueError):
            lens_parameters(a, np.ones(16), 9.36)

    def test_random_optics_do_not_move_camera(self):
        args = [".", "--renderer", "metal", "--preset", "random"]
        for seed in range(20):
            a = resolve(parse(args), seed)
            b = resolve(parse([*args, "--no-dof"]), seed)
            self.assertEqual(a.dof, a.projection == "perspective")
            self.assertFalse(b.dof)
            a.dof = False
            self.assertEqual(a, b)

    @unittest.skipUnless(sys.platform == "darwin", "Metal backend")
    def test_defocus_and_passes(self):
        from PIL import Image

        with TemporaryDirectory() as d:

            def run(mode, *extra):
                folder = Path(d) / mode
                main(
                    [
                        str(folder),
                        "--renderer",
                        "metal",
                        "--preset",
                        "physical",
                        "--elevation",
                        "17",
                        "--azimuth",
                        "0",
                        "--width",
                        "640",
                        "--height",
                        "480",
                        "--focal-mm",
                        "5",
                        "--focus-square",
                        "5i",
                        *extra,
                    ]
                )
                return folder / "000000000"

            off = run("off", "--no-dof", "--passes")
            on = run("on", "--dof", "--passes")
            plain = run("plain", "--dof")
            self.assertEqual(
                on.with_suffix(".jpg").read_bytes(),
                plain.with_suffix(".jpg").read_bytes(),
            )
            self.assertFalse(
                np.array_equal(
                    np.array(Image.open(off.with_suffix(".jpg"))),
                    np.array(Image.open(on.with_suffix(".jpg"))),
                )
            )
            p = json.loads(on.with_suffix(".json").read_text())["optics"]
            self.assertLess(p["focus_mm"], p["center_mm"])
            with (
                np.load(on.with_suffix(".npz")) as x,
                np.load(off.with_suffix(".npz")) as y,
            ):
                for k in y.files:
                    np.testing.assert_array_equal(x[k], y[k])
                z = x["depth"]
                mask = z > 0
                expected = p["coc_scale_px"] * abs(1 - p["focus_depth"] / z[mask])
                np.testing.assert_allclose(x["coc_px"][mask], expected, atol=1e-5)
