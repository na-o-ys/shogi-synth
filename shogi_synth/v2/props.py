"""Packed tabletop meshes. Distances are in board squares, yaw is in radians."""

import json
import math
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Asset:
    name: str
    mesh: Path
    texture: Path
    n_verts: int
    extent: tuple[float, float, float]


@lru_cache(maxsize=8)
def catalog(directory):
    root = Path(directory)
    rows = json.loads((root / "manifest.json").read_text())["objects"]
    if not rows:
        raise ValueError("Empty props manifest")
    assets = []
    for row in rows:
        n = row["n_verts"]
        extent = tuple(row["extent"])
        if (
            type(n) is not int
            or n <= 0
            or n != 3 * row["n_tris"]
            or len(extent) != 3
            or not all(math.isfinite(x) and x > 0 for x in extent)
            or abs(max(extent[:2]) - 1) > 0.0001
        ):
            raise ValueError(f"Invalid props manifest entry: {row['name']}")
        assets.append(
            Asset(row["name"], root / row["mesh"], root / row["texture"], n, extent)
        )
    return assets


@dataclass
class Prop:
    asset: Asset
    object_id: int
    location: tuple[float, float, float]
    yaw: float
    scale: float
    radius: float
    gloss: float
    paper = None

    @property
    def name(self):
        return "Prop." + self.asset.name

    def instance(self):
        # Negative surface.w selects the packed triangle buffer.
        return (
            *self.location,
            self.yaw,
            self.scale,
            0,
            0,
            0,
            0,
            0,
            self.object_id,
            1,
            0,
            0,
            self.gloss,
            -1,
        )

    def metadata(self):
        return {
            "name": self.asset.name,
            "object_id": self.object_id,
            "location": list(self.location),
            "yaw": self.yaw,
            "scale": self.scale,
            "radius": self.radius,
            "gloss": self.gloss,
        }


def scatter(a, first_id, bounds, table_z, uniforms):
    """Sample all four edges, preferring partially visible to offscreen props."""
    rng = random.Random(f"props:{a.seed}")
    assets = catalog(a.props_dir)
    right, up, axis = uniforms.reshape(4, 4)[:3].tolist()
    eye = [v * axis[3] for v in axis[:3]]
    placed = []
    sides = []
    pool = []
    for _ in range(a.props_count):
        if not pool:
            pool = rng.sample(assets, len(assets))
        asset = pool.pop()
        ex, ey, ez = asset.extent
        # Cap the height of slender lamps and bottles. Manifest extents
        # are rounded to four decimals, so round the bounding disk out.
        scale = rng.uniform(1.2, max(1.2, min(4.8, 4.6 / ez)))
        radius = scale * (math.hypot(ex, ey) / 2 + 0.0001)
        height = scale * (ez + 0.0001)
        if not sides:
            sides = [(0, 1), (0, -1), (1, 1), (1, -1)]
            rng.shuffle(sides)
        preferred = sides.pop()
        for attempt in range(96):
            k, sign = (
                preferred if attempt < 5 else (rng.randrange(2), rng.choice((-1, 1)))
            )
            # Keep the whole cylinder outside the viewing rays to the protected
            # rectangle. At low angles tall foreground objects need more room.
            edge = bounds[k]
            clearance = max(0, sign * eye[k] - edge) * height / (eye[2] - table_z)
            # In crowded scenes gradually expand the search, never the
            # permitted overlap. The table is 180 units wide.
            gap = rng.uniform(0, 1.4) + max(0, attempt - 32) ** 2 * 0.012
            normal = sign * (edge + radius + clearance + gap)
            span = bounds[1 - k] + radius + max(0, gap - 1.4)
            along = rng.uniform(-span, span)
            x, y = (normal, along) if k == 0 else (along, normal)
            if max(abs(x), abs(y)) + radius > 90:
                continue
            if any(
                math.hypot(x - p.location[0], y - p.location[1])
                < radius + p.radius + 0.05
                for p in placed
            ):
                continue
            z = table_z + height * 0.5
            d = axis[3] - axis[0] * x - axis[1] * y - axis[2] * z
            if d <= radius + height / 2 + 0.1:
                continue
            if attempt < 20 and any(
                abs(v[0] * x + v[1] * y + v[2] * z) > d / v[3] + radius * 0.4
                for v in (right, up)
            ):
                continue
            placed.append(
                Prop(
                    asset,
                    first_id + len(placed),
                    (x, y, table_z),
                    rng.random() * math.tau,
                    scale,
                    radius,
                    rng.uniform(0.08, 0.65),
                )
            )
            break
    return placed
