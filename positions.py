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
