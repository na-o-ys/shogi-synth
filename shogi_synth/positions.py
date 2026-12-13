import math

import shogi

DX, DY = 1, 1.10
X, Y = 4.5 * DX, 4.5 * DY
WIDTHS = [0, 0.72, 0.755, 0.78, 0.825, 0.84, 0.87, 0.88, 0.90]


def position(rng, sfen=None, plies=None):
    if sfen:
        return shogi.Board(sfen.removeprefix("sfen "))
    board = shogi.Board()
    if plies is None:
        plies = rng.choice(
            [
                0,
                rng.randint(1, 35),
                rng.randint(36, 100),
                rng.randint(65, 155),
                rng.randint(110, 210),
            ]
        )
    for _ in range(plies):
        moves = list(board.legal_moves)
        if not moves or board.is_fourfold_repetition():
            break
        weights = []
        for m in moves:
            target = board.piece_type_at(m.to_square)
            if m.drop_piece_type:
                weight = 0.16
            else:
                piece = board.piece_type_at(m.from_square)
                weight = 2 if piece == shogi.PAWN else 0.5 if piece == shogi.KING else 1
                if target:
                    weight *= 4 if target == shogi.PAWN else 8
                if m.promotion:
                    weight *= 6
            weights.append(weight)
        board.push(rng.choices(moves, weights)[0])
    return board


def hand_slots(rng, count, stand, side, board_width, messy=False):
    # A shuffled grid also leaves room for a full hand in composed positions.
    cols = max(3, math.ceil(math.sqrt(count)))
    pitch = 1.09
    length = cols * pitch + 0.22
    cx = side * (board_width / 2 + length / 2 + rng.uniform(0.15, 0.58))
    cy = -side * (Y - length / 2 + rng.uniform(-0.6, 0.5))
    if not stand:
        # Grow a loose cluster, keeping circumscribed circles disjoint.
        points = []
        radius = 1.24
        for _ in range(count):
            while True:
                x = side * (board_width / 2 + rng.uniform(0.78, 0.78 + radius))
                y = -side * (Y - 0.94 + rng.uniform(-radius, radius))
                if all(math.hypot(x - u, y - v) > 1.23 for u, v, _ in points):
                    points.append((x, y, rng.uniform(-math.pi, math.pi)))
                    break
                radius += 0.018
        return cx, cy, length, points
    if messy:
        # Use continuous positions, expanding the stand if a dense hand won't fit.
        points = []
        for _ in range(count):
            while True:
                limit = length / 2 - 0.64
                for _ in range(100):
                    x, y = rng.uniform(-limit, limit), rng.uniform(-limit, limit)
                    if all(math.hypot(x - u, y - v) > 1.25 for u, v, _ in points):
                        points.append((x, y, rng.uniform(-math.pi, math.pi)))
                        break
                else:
                    length += 0.22
                    cx += side * 0.11
                    cy += side * 0.11
                    continue
                break
        return cx, cy, length, [(cx + x, cy + y, a) for x, y, a in points]
    slots = [(i, j) for i in range(cols) for j in range(cols)]
    rng.shuffle(slots)
    points = []
    for i, j in slots[:count]:
        jitter = 0.035
        x = cx + pitch * (i - (cols - 1) / 2) + rng.uniform(-jitter, jitter)
        y = cy + pitch * (j - (cols - 1) / 2) + rng.uniform(-jitter, jitter)
        a = rng.uniform(-0.11, 0.11)
        points.append((x, y, a))
    return cx, cy, length, points


def rear_height(outline):
    return 0.335 * (outline[1][0] - outline[0][0])


def _dense_row(rng, pieces, pattern):
    n = len(pieces)
    if pattern == "fan":
        step = min(0.24, rng.uniform(0.62, 0.9) / max(1, n - 1))
        angles = [(i - (n - 1) / 2) * step for i in range(n)]
    else:
        angles = [rng.uniform(-0.12, 0.12) for _ in pieces]
        if pattern == "rows":
            angles.sort()  # Let adjacent shoulders nest without crossing rear corners.

    raised = range(0)
    if pattern == "overlap" and n > 1:
        # One upper piece per group of 3–4, never a stack of three.
        start = rng.randint(1, min(2, n - 1))
        raised = range(start, n, rng.randint(3, 4))
        for i in raised:
            angles[i] = angles[i - 1]

    def extent(i, sign, tangent):
        a = angles[i] - tangent
        return max(sign * (u * math.cos(a) - v * math.sin(a)) for u, v in pieces[i])

    x = y = 0
    line = [(x, y, angles[0], 0)]
    for i in range(1, n):
        # Project both pentagons onto their common tangent to find edge contact.
        tangent = (angles[i - 1] + angles[i]) / 2 if pattern == "fan" else 0
        pitch = extent(i - 1, 1, tangent) + extent(i, -1, tangent)
        dz = 0
        if i in raised:
            pitch = max(0.54, min(0.72, pitch * rng.uniform(0.76, 0.84)))
            dz = rear_height(pieces[i - 1]) + 0.002
        else:
            minimum = 0.66 if pattern == "fan" else 0.62
            pitch = max(minimum, pitch + rng.uniform(0.002, 0.015))
        x += math.cos(tangent) * pitch
        y += math.sin(tangent) * pitch
        if pattern == "overlap" and i not in raised:
            y = rng.uniform(-0.06, 0.06)
        line.append((x, y, angles[i], dz))
    return [(px - x / 2, py, a, dz) for px, py, a, dz in line]


def dense_hand_slots(rng, outlines, side, board_width, pattern):
    """Pack actual pentagons in the owner's frame, then turn the whole hand."""
    count = len(outlines)
    rows = min(2 if pattern == "fan" else 3, math.ceil(count / rng.randint(4, 6)))
    cols = math.ceil(count / max(1, rows))
    points = []
    top = offset = 0
    for row in range(rows):
        pieces = outlines[row * cols : (row + 1) * cols]
        line = _dense_row(rng, pieces, pattern)
        ys = [
            v * math.cos(a) + u * math.sin(a) + y
            for poly, (_, y, a, _) in zip(pieces, line)
            for u, v in poly
        ]
        clearance = top - min(ys) + 0.008
        offset = max(clearance, offset + rng.uniform(0.90, 1.08)) if row else -min(ys)
        points.extend((x, y + offset, a, dz) for x, y, a, dz in line)
        top = offset + max(ys)

    radius = max((max(abs(x), abs(y - top / 2)) for x, y, _, _ in points), default=0)
    length = max(3.49, 2 * (radius + 0.70))
    cx = side * (board_width / 2 + length / 2 + rng.uniform(0.15, 0.58))
    # Keep the far edge clear of the opponent's cup even for composed positions.
    cy = -side * (max(Y, length - 1.5) - length / 2 + rng.uniform(-0.3, 0.3))
    return cx, cy, length, [
        (cx + side * x, cy + side * (y - top / 2), a, dz) for x, y, a, dz in points
    ]
