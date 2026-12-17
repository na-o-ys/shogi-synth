"""Deformable sheet in board units. The sampled mesh is the source of truth."""

import math
import random

import numpy as np

from ..positions import DY, X, Y

SUBDIVISIONS = 32
MARGIN_STEPS = 10
THICKNESS = 0.018


def _axis(half, extent):
    # Put every intersection and the physical edges on actual mesh vertices.
    rim = np.linspace(half, extent / 2, MARGIN_STEPS + 1)[1:]
    return np.r_[-rim[::-1], np.linspace(-half, half, 9 * SUBDIVISIONS + 1), rim]


class Paper:
    def __init__(self, a, w, h):
        self.x = _axis(X, w)
        self.y = _axis(Y, h)
        x, y = np.meshgrid(self.x, self.y)
        rng = random.Random(f"paper:{a.seed}")
        self.params = {"waves": [], "curls": [], "folds": []}
        z = np.zeros_like(x)
        angle = rng.uniform(0, math.tau)
        for length, amplitude in ((8.2, 0.123), (5.1, 0.073), (3.4, 0.026)):
            angle += rng.uniform(0.8, 1.9)
            k = math.tau / (length * rng.uniform(0.88, 1.12))
            kx, ky = k * math.cos(angle), k * math.sin(angle)
            phase = rng.uniform(0, math.tau)
            amp = a.paper_wave * amplitude
            self.params["waves"].append(
                {"kx": kx, "ky": ky, "phase": phase, "amplitude": amp}
            )
            z += amp * np.sin(kx * x + ky * y + phase)
        for axis, q, extent in (("x", x, w), ("y", y, h)):
            for sign in (-1, 1):
                amp = a.paper_curl * rng.uniform(0.065, 0.22)
                width = rng.uniform(0.62, 1.0)
                self.params["curls"].append(
                    {"axis": axis, "sign": sign, "width": width, "amplitude": amp}
                )
                z += amp * np.maximum(0, 1 - (extent / 2 - sign * q) / width) ** 2
            if a.paper_fold == "cross" or (axis == "x" and a.paper_fold == "center"):
                amp = rng.choice((-1, 1)) * 0.067 * a.paper_wave
                self.params["folds"].append({"axis": axis, "amplitude": amp})
                z += amp * np.exp(-np.abs(q) / 0.24)
        # Soften troughs against a flat table instead of suspending the
        # entire sheet on a single deep minimum. Leave lifted edges free.
        if a.paper_wave:
            floor = -0.072 * a.paper_wave
            softness = 0.024 * a.paper_wave
            z = floor + softness * np.logaddexp(0, (z - floor) / softness)
        self.z = z
        self._unloaded = z.copy()
        self._pinned = np.zeros_like(z, bool)

    @property
    def intersection_z(self):
        m = MARGIN_STEPS
        return self.z[m:-m:SUBDIVISIONS, m:-m:SUBDIVISIONS][::-1]

    def height(self, x, y):
        values = self.z
        # Same two triangles as the Metal vertex shader (SW to NE diagonal).
        i = int(np.clip(self.x.searchsorted(x) - 1, 0, len(self.x) - 2))
        j = int(np.clip(self.y.searchsorted(y) - 1, 0, len(self.y) - 2))
        u = (x - self.x[i]) / (self.x[i + 1] - self.x[i])
        v = (y - self.y[j]) / (self.y[j + 1] - self.y[j])
        return float(
            (1 - max(u, v)) * values[j, i]
            + min(u, v) * values[j + 1, i + 1]
            + max(u - v, 0) * values[j, i + 1]
            + max(v - u, 0) * values[j + 1, i]
        )

    def seat(self, obj):
        """The weight of a rigid piece presses the sheet to its tangent plane."""
        x, y, _ = obj.location
        # Fit a local plane over the contact area, so a narrow crease cannot
        # tip the entire piece to the slope on just one side of its ridge.
        radius = 0.52 * obj.dimensions[0]
        cols = slice(*self.x.searchsorted([x - radius, x + radius]))
        rows = slice(*self.y.searchsorted([y - radius, y + radius]))
        u, v = np.meshgrid(self.x[cols] - x, self.y[rows] - y)
        disk = u * u + v * v <= radius * radius
        A = np.column_stack((np.ones(disk.sum()), u[disk], v[disk]))
        z, dx, dy = np.linalg.lstsq(A, self._unloaded[rows, cols][disk], rcond=None)[0]
        normal = np.array([-dx, -dy, 1.0])
        normal /= np.linalg.norm(normal)
        # Shortest rotation from +Z to the local normal, after piece yaw.
        a, b, c = normal
        t = 1 / (1 + c)
        obj.tilt = np.array(
            [
                [1 - a * a * t, -a * b * t, a],
                [-a * b * t, 1 - b * b * t, b],
                [-a, -b, c],
            ]
        )
        obj.location = (x, y, z + 0.0005)
        poly = np.array(obj.world([(i, j, 0) for i, j, _ in obj.vertices]))[:, :2]
        # A triangle-wide collar keeps even the outermost edges in contact.
        # Two pieces meeting at the same vertex must both clear it.
        lo, hi = poly.min(axis=0) - 0.05, poly.max(axis=0) + 0.05
        cols = slice(*self.x.searchsorted([lo[0], hi[0]]))
        rows = slice(*self.y.searchsorted([lo[1], hi[1]]))
        xx, yy = np.meshgrid(self.x[cols], self.y[rows])
        distance = np.full_like(xx, -np.inf)
        for (px, py), (u, v) in zip(poly, np.roll(poly, -1, axis=0) - poly):
            distance = np.maximum(
                distance, ((xx - px) * v - (yy - py) * u) / math.hypot(u, v)
            )
        inside = distance <= math.hypot(1, DY) / SUBDIVISIONS
        plane = z + dx * (xx - x) + dy * (yy - y)
        patch = self.z[rows, cols]
        pinned = self._pinned[rows, cols]
        patch[inside] = np.where(pinned, np.minimum(patch, plane), plane)[inside]
        pinned |= inside

    def settle(self):
        # Diffuse the deflection (not the original waves) away from each
        # contact. Pinned triangle vertices stay exactly on the supporting plane.
        delta = self.z - self._unloaded
        free = ~self._pinned[1:-1, 1:-1]
        for _ in range(36):
            smooth = (
                delta[1:-1, :-2] + delta[1:-1, 2:] + delta[:-2, 1:-1] + delta[2:, 1:-1]
            ) * 0.25
            np.copyto(delta[1:-1, 1:-1], smooth, where=free)
        self.z = self._unloaded + delta

    def vertices(self):
        dy, dx = np.gradient(self.z, self.y, self.x)
        x, y = np.meshgrid(self.x, self.y)
        return np.stack((x, y, self.z, -dx, -dy), axis=-1).astype(np.float32)


class FoldingWood(Paper):
    """Two rigid leaves raised at the middle rank, sharing the Metal height mesh."""

    def __init__(self, w, h, degrees):
        # Include the ridge and every grid line in a small square mesh.
        self.x = np.r_[-w / 2, np.linspace(-X, X, 19), w / 2]
        self.y = np.r_[-h / 2, np.linspace(-Y, Y, 19), h / 2]
        self.angle = math.radians(degrees)
        self.params = {"fold_deg": degrees}
        profile = (h / 2 - abs(self.y)) * math.tan(self.angle)
        self.z = np.broadcast_to(profile[:, None], (len(self.y), len(self.x)))

    @property
    def intersection_z(self):
        return self.z[1:-1:2, 1:-1:2][::-1]

    def seat(self, obj):
        x, y, _ = obj.location
        # A piece straddling the hinge rests level on the ridge.
        if abs(y) < DY / 2:
            obj.location = (x, y, self.height(x, 0) + 0.001)
            return
        angle = -math.copysign(self.angle, y)
        c, s = math.cos(angle), math.sin(angle)
        obj.tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        obj.location = (x, y, self.height(x, y) + 0.001)
