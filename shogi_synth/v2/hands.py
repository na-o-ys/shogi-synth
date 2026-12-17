"""Hand slots in the player's coordinate system, independent of piece ownership."""

import math
import random
from dataclasses import dataclass

from ..positions import WIDTHS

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


def centers(a, n, w, h, rng, kinds=None):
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
            # Exact per-piece-kind pentagonal-edge nesting fan:
            # Each piece k has exact width b_k = WIDTHS[k]*scale and length l_k (matching scene.py & raster.metal),
            # mid-height half-width hw_k = 0.4207*b_k, and side-edge angle alpha_k = atan((0.13*b_k)/(0.82*l_k)).
            # Walking neighbor-to-neighbor by chord=(hw_i+hw_j)*gap_mult at midpoint angle makes ALL piece kinds
            # (from wide Rook/Bishop down to narrow Pawn!) nest flush edge-to-edge with zero gap or overlap!
            gap_mult = max(0.96, dx / 0.80)
            p_scale = float(getattr(a, "scale", 0.96))
            ks = list(kinds) if kinds is not None else [1] * n
            bs = [WIDTHS[k] * p_scale for k in ks]
            ls = [0.96 * p_scale + 0.55 * (b - 0.88 * p_scale) for b in bs]
            hws = [0.4207 * b for b in bs]
            alphas = [math.atan2(0.13 * b, 0.82 * l) for b, l in zip(bs, ls, strict=True)]
            avg_w = (sum(hws) * 2.0 / max(1, n)) * gap_mult
            max_outer = max(3, min(6, int(max(3.0, (w - 0.10) / max(avg_w, 0.55))) + 1))
            n_arcs = math.ceil(n / max_outer)
            arc_counts = []
            rem = n
            for k in range(n_arcs):
                slots_left = n_arcs - k
                c = rem // slots_left if k < n_arcs - 1 else rem
                if n_arcs >= 2 and k == 0 and rem >= 5:
                    c = max(1, min(c, max_outer - 2, rem - max_outer))
                arc_counts.append(c)
                rem -= c
            pts = []
            row_step = max(0.92, (sum(ls) / max(1, n)) * 1.06)
            cursor = 0
            for arc_i, m in enumerate(arc_counts):
                row_idx = list(range(cursor, cursor + m))
                cursor += m
                y_shift = -arc_i * row_step
                if m == 1:
                    pts.append((0.0, y_shift, rng.uniform(-0.04, 0.04), dx))
                    continue
                # Cumulative tangent walk along exact per-pair side-edge angles
                angles = [0.0]
                for t in range(m - 1):
                    i0, i1 = row_idx[t], row_idx[t + 1]
                    angles.append(angles[-1] + (alphas[i0] + alphas[i1]))
                mid_ang = 0.5 * (angles[0] + angles[-1])
                angles = [ang - mid_ang for ang in angles]
                xs_r, ys_r = [0.0], [0.0]
                for t in range(m - 1):
                    i0, i1 = row_idx[t], row_idx[t + 1]
                    step_d = (hws[i0] + hws[i1]) * gap_mult
                    # Exact midpoint tangent between piece i0 (oriented at angles[t]) and i1 (angles[t+1])
                    a_mid = 0.5 * (angles[t] + angles[t + 1])
                    xs_r.append(xs_r[-1] + step_d * math.cos(a_mid))
                    ys_r.append(ys_r[-1] + step_d * math.sin(a_mid))
                cx_r = 0.5 * (min(xs_r) + max(xs_r))
                cy_r = 0.5 * (min(ys_r) + max(ys_r))
                for t in range(m):
                    pts.append((xs_r[t] - cx_r, ys_r[t] - cy_r + y_shift, angles[t] + rng.uniform(-0.012, 0.012), dx))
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
        zip(
            items,
            centers(a, len(items), w, h, stream("layout"), kinds=[k for k, _ in items]),
            strict=True,
        )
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
