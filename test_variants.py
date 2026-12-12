import math
import random
import unittest

import numpy as np
from PIL import Image

from optics import Lens
from positions import hand_slots


class Variants(unittest.TestCase):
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
