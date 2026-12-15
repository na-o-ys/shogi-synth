import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from shogi_synth.v2.cli import main, parse, resolve
from shogi_synth.v2.validate import check


class PairedScenes(unittest.TestCase):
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
