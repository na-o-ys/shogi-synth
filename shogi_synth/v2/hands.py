"""Hand slots in the player's coordinate system, independent of piece ownership."""

import math
import random
from dataclasses import dataclass

KINDS = (7, 6, 5, 4, 3, 2, 1)
AXES = {
    "hand_layout": ("auto", "line", "columns", "grid", "fan", "messy"),
    "hand_order": ("kind", "shuffle", "fixed"),
    "gote_orientation": ("rotated", "upright", "random"),
    "tag_orientation": ("piece", "upright"),
}


@dataclass(frozen=True)
class Slot:
    kind: int
    count: int
    x: float
    y: float
    angle: float
    scale: float
    index: int


def groups(hand, mode, order, rng):
    # Empty kinds still reserve a position in seven-slot mode.
    if order == "fixed":
        return [(k, hand[k]) for k in KINDS]
    items = [
        (k, n)
        for k in KINDS
        if hand[k]
        for n in ([1] * hand[k] if mode == "individual" else [hand[k]])
    ]
    if order == "shuffle":
        rng.shuffle(items)
    return items


def grid_shape(n, w, h):
    cols = max(range(1, n + 1), key=lambda c: min(w / c, h / math.ceil(n / c)))
    return cols, math.ceil(n / cols)


def centers(a, n, w, h, rng):
    """Yield x,y, angular offset and available pitch inside a centered rectangle."""
    vertical = a.hands == "sides"
    layout = a.hand_layout
    if layout == "auto":
        if vertical:
            cols = a.columns
            pitch = w / cols
            return [
                (
                    (i % cols - (cols - 1) / 2) * pitch,
                    -h / 2 + (i // cols + 0.5) * pitch,
                    0,
                    pitch,
                )
                for i in range(n)
            ]
        if a.hands == "bars":
            pitch = 1.09
            cols = int(w / pitch)
            return [
                (
                    w / 2 - (i % cols + 0.5) * pitch,
                    h / 2 - (i // cols + 0.5) * pitch,
                    0,
                    pitch,
                )
                for i in range(n)
            ]
        cols = round(w / 1.18)
        return [
            (
                (i % cols - (cols - 1) / 2) * 1.18,
                (i // cols - (cols - 1) / 2) * 1.18,
                0,
                1.18,
            )
            for i in range(n)
        ]
    if layout == "columns":
        cols = a.columns
    elif layout == "line":
        cols = 1 if vertical else n
    else:
        cols, _ = grid_shape(n, w, h)
    rows = math.ceil(n / cols)
    pitch = min(w / cols, h / rows)
    if layout == "messy":
        # Bounded rejection. Reduce separation for a dense hand, never drop pieces.
        for factor in (0.94, 0.83, 0.72, 0.61):
            d = pitch * factor
            points = []
            for _ in range(100 * n):
                x = rng.uniform(-0.5, 0.5) * (w - d)
                y = rng.uniform(-0.5, 0.5) * (h - d)
                if all(math.hypot(x - u, y - v) >= d for u, v in points):
                    points.append((x, y))
                    if len(points) == n:
                        points.sort(key=lambda p: p[1] if vertical else -p[0])
                        return [(x, y, rng.uniform(-0.5, 0.5), d) for x, y in points]
    spacing = getattr(a, "hand_spacing", None)
    if spacing is not None:
        # Orthogonal density mode: preserve full physical piece scale and pack at explicit cell spacing.
        dx = float(spacing)
        dy = dx * 1.14
        if layout == "fan":
            # Full-scale concentric fanned cluster: pivot at the near side, outer (far) arcs have larger radius
            # and hold more pieces than inner (near) arcs, matching real fanned hand placement.
            max_outer = max(3, min(6, int(max(3.0, (w - 0.2) / max(dx, 0.72))) + 1))
            n_arcs = math.ceil(n / max_outer)
            # Split counts so inner (near) arcs are narrower and outer (far) arcs are wider (e.g. 8 -> [3, 5])
            arc_counts = []
            rem = n
            for k in range(n_arcs):
                slots_left = n_arcs - k
                # Inner arcs get slightly fewer pieces than outer arcs
                c = rem // slots_left if k < n_arcs - 1 else rem
                if n_arcs >= 2 and k == 0 and rem >= 5:
                    c = max(1, min(c, max_outer - 2, rem - max_outer))
                arc_counts.append(c)
                rem -= c
            # Choose base inner radius from the widest (outermost) arc so chord spacing ~= dx
            widest = max(arc_counts)
            step_ang = rng.uniform(0.16, 0.26)
            outer_half = min(0.68, step_ang * max(widest - 1, 1) * 0.5)
            d_ang_outer = (2.0 * outer_half) / max(widest - 1, 1) if widest > 1 else step_ang
            rad_outer = max(1.8, min(dx / max(0.18, 2.0 * math.sin(d_ang_outer * 0.5)), 5.2))
            rad_inner = max(1.1, rad_outer - (n_arcs - 1) * dy)
            pts = []
            for arc_i, m in enumerate(arc_counts):
                rad = rad_inner + arc_i * dy
                if m == 1:
                    pts.append((0.0, rad, rng.uniform(-0.08, 0.08), dx))
                    continue
                d_ang = 2.0 * math.asin(min(0.45, dx / (2.0 * rad)))
                half_span = min(0.72, d_ang * (m - 1) * 0.5)
                d_ang = (2.0 * half_span) / (m - 1)
                for j in range(m):
                    ang = -half_span + j * d_ang
                    x = rad * math.sin(ang)
                    y = rad * math.cos(ang)
                    pts.append((x, y, -ang + rng.uniform(-0.04, 0.04), dx))
            # Center & shift cluster naturally inside stand area
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            lo_ox = -w * 0.5 + 0.42 - min_x
            hi_ox = w * 0.5 - 0.42 - max_x
            lo_oy = -h * 0.5 + 0.48 - min_y
            hi_oy = h * 0.5 - 0.48 - max_y
            ox = rng.uniform(lo_ox, hi_ox) if lo_ox <= hi_ox else -0.5 * (min_x + max_x)
            oy = rng.uniform(lo_oy, hi_oy) if lo_oy <= hi_oy else -0.5 * (min_y + max_y)
            return [(x + ox, y + oy, ang, d) for x, y, ang, d in pts]
        if layout == "messy":
            # Full-scale dense messy cluster: keep pieces touching/close at spacing `dx`
            for factor in (1.0, 0.92, 0.84, 0.76):
                d = dx * factor
                points = []
                # Pack within a tight sub-box sized to the cluster so pieces actually crowd together
                box_w = min(w - 0.8, max(d * 1.4, math.sqrt(n) * d * 1.45))
                box_h = min(h - 0.9, max(d * 1.4, math.sqrt(n) * d * 1.45))
                ox = rng.uniform(-0.5, 0.5) * max(0.0, (w - 0.85) - box_w)
                oy = rng.uniform(-0.5, 0.5) * max(0.0, (h - 0.95) - box_h)
                for _ in range(120 * n):
                    x = ox + rng.uniform(-0.5, 0.5) * box_w
                    y = oy + rng.uniform(-0.5, 0.5) * box_h
                    if all(math.hypot(x - u, y - v) >= d for u, v in points):
                        points.append((x, y))
                        if len(points) == n:
                            points.sort(key=lambda p: p[1] if vertical else -p[0])
                            return [(x, y, rng.uniform(-0.45, 0.45), dx) for x, y in points]
        # Grid / auto / line / columns with explicit cell spacing
        if layout == "line":
            cols_n = 1 if vertical else n
        elif layout == "columns":
            cols_n = a.columns
        else:
            max_cols = max(1, min(n, int(max(1.0, (w - 0.25) / dx)) + 1))
            rows_n = math.ceil(n / max_cols)
            cols_n = math.ceil(n / rows_n)
        rows_n = math.ceil(n / cols_n)
        span_x = (cols_n - 1) * dx
        span_y = (rows_n - 1) * dy
        slack_x = max(0.0, (w - 0.85 - span_x) * 0.5)
        slack_y = max(0.0, (h - 0.95 - span_y) * 0.5)
        ox = rng.uniform(-slack_x, slack_x)
        oy = rng.uniform(-slack_y, slack_y)
        return [
            (
                ox + ((i % cols_n) - (min(cols_n, n - (i // cols_n) * cols_n) - 1) * 0.5) * dx,
                oy + ((i // cols_n) - (rows_n - 1) * 0.5) * dy,
                rng.uniform(-0.08, 0.08),
                dx,
            )
            for i in range(n)
        ]
    if layout == "fan":
        long, short = (h, w) if vertical else (w, h)
        spread = min(0.61, 2.5 * short / long) if n > 1 else 0
        d = min(short * 0.72, long / n * 0.94)
        radius = (long - d) / 2 / math.sin(spread) if spread else 0
        arc = []
        for i in range(n):
            angle = spread * (2 * i / max(n - 1, 1) - 1)
            x = -radius * math.sin(angle)
            y = radius * (math.cos(angle) - (1 + math.cos(spread)) / 2)
            arc.append((y, -x, angle, d) if vertical else (x, y, angle, d))
        return arc
    return [
        (
            ((i % cols) - (cols - 1) / 2) * w / cols * (-1 if a.hands == "bars" else 1),
            (i // cols - (rows - 1) / 2) * h / rows,
            0,
            pitch,
        )
        for i in range(n)
    ]


def layout(a, hand, side, w, h):
    def stream(name):
        return random.Random(f"hands:{a.seed}:{side}:{name}")

    items = groups(hand, a.counts, a.hand_order, stream("order"))
    if not items:
        return []
    rotation, noise, facing = stream("rotation"), stream("position"), stream("facing")
    sign = 1 - 2 * side
    slots = []
    for i, ((k, count), (x, y, angle, d)) in enumerate(
        zip(items, centers(a, len(items), w, h, stream("layout")), strict=True)
    ):
        if not count:
            continue
        # Within a fixed slot, preserve every individual copy in a small subgrid.
        copies = count if a.counts == "individual" else 1
        cols, rows = grid_shape(copies, 1, 1)
        step = d / max(cols, rows)
        for j in range(copies):
            dx = (
                j % cols - (cols - 1) / 2 + noise.uniform(-a.hand_jitter, a.hand_jitter)
            ) * step
            dy = (
                j // cols
                - (rows - 1) / 2
                + noise.uniform(-a.hand_jitter, a.hand_jitter)
            ) * step
            yaw = angle + math.radians(rotation.gauss(0, a.hand_rotation))
            if side:
                if a.gote_orientation == "rotated":
                    yaw += math.pi
                elif a.gote_orientation == "random":
                    yaw += facing.uniform(-math.pi, math.pi)
            if getattr(a, "hand_spacing", None) is not None:
                # Preserve full physical piece scale when explicit spacing is requested
                scale = 1.0 if a.hands in ("stands", "floor") else min(1.0, step * 0.95)
            else:
                scale = min(1, step * (0.72 if a.hand_layout == "messy" else 0.84))
                if a.hand_layout == "auto" and copies == 1:
                    scale = {"stands": 1, "floor": 1, "sides": d * 0.83, "bars": 0.91}[
                        a.hands
                    ]
            slots.append(
                Slot(
                    k,
                    count if copies == 1 else 1,
                    sign * (x + dx),
                    sign * (y + dy),
                    yaw,
                    scale,
                    i,
                )
            )
    return slots
