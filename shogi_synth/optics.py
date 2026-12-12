"""Radial lens model. Pixel coordinates refer to continuous image edges."""

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Lens:
    width: int
    height: int
    k: float

    @property
    def radius2(self):
        return (self.width**2 + self.height**2) / 4

    def project(self, x, y):
        # Invert the same cubic used by warp. Normalizing the barrel case
        # prevents empty corners, so the camera must frame in distorted space.
        cx, cy = self.width / 2, self.height / 2
        dx, dy = x - cx, y - cy
        q = self.k * (dx * dx + dy * dy) / self.radius2
        zoom = 1 + max(self.k, 0)
        # Continue off-frame pincushion coordinates linearly past the corner.
        if self.k < 0 and q < self.k * (1 + self.k) ** 2:
            s = 1 / (1 + self.k)
            return [round(cx + dx * s, 3), round(cy + dy * s, 3)]
        s = zoom
        if q:
            for _ in range(6):
                s -= (s + q * s**3 - zoom) / max(0.2, 1 + 3 * q * s * s)
                s = max(0.1, min(2, s))
        return [round(cx + dx * s, 3), round(cy + dy * s, 3)]

    def warp(self, im):
        if not self.k:
            return im
        src = np.asarray(im)
        result = np.empty_like(src)
        cx, cy = self.width / 2, self.height / 2
        x = np.arange(self.width, dtype=np.float32) + 0.5 - cx
        for start in range(0, self.height, 128):
            stop = min(self.height, start + 128)
            y = np.arange(start, stop, dtype=np.float32)[:, None] + 0.5 - cy
            s = (1 + self.k * (x * x + y * y) / self.radius2) / (1 + max(self.k, 0))
            u = (x * s + cx - 0.5).clip(0, self.width - 1)
            v = (y * s + cy - 0.5).clip(0, self.height - 1)
            i, j = u.astype(np.int32), v.astype(np.int32)
            ii, jj = (
                np.minimum(i + 1, self.width - 1),
                np.minimum(j + 1, self.height - 1),
            )
            a, b = (u - i)[..., None], (v - j)[..., None]
            result[start:stop] = np.rint(
                (1 - b) * ((1 - a) * src[j, i] + a * src[j, ii])
                + b * ((1 - a) * src[jj, i] + a * src[jj, ii])
            )
        return Image.fromarray(result)
