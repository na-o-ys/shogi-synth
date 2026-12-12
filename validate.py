"""Check consistency of a generated dataset without loading Blender."""

import argparse
import json
from collections import Counter
from pathlib import Path

import shogi
from PIL import Image


def check(path, full):
    data = json.loads(path.read_text())
    with Image.open(path.with_suffix(".jpg")) as image:
        image.load()
        assert image.size == (data["width"], data["height"])
    board = shogi.Board(data["sfen"])
    expected = Counter()
    for sq, name in enumerate(shogi.SQUARE_NAMES):
        piece = board.piece_at(sq)
        if piece:
            expected[name, piece.symbol(), "bw"[piece.color]] += 1
    for player, hand in enumerate(board.pieces_in_hand):
        for kind in hand.elements():
            expected[None, shogi.Piece(kind, player).symbol(), "bw"[player]] += 1
    pieces = data["pieces"]
    assert expected == Counter((p["square"], p["symbol"], p["owner"]) for p in pieces)
    grid = data["intersections"]
    assert len(grid) == 10 and all(len(row) == 10 for row in grid)
    assert data["grid"] == [grid[0][0], grid[0][-1], grid[-1][-1], grid[-1][0]]

    def inside(pt):
        x, y = pt
        return 0 <= x < data["width"] and 0 <= y < data["height"]

    assert all(map(inside, data["board"]))
    folded = data["style"].get("fold_deg", 0) > 0
    for field, count in [("board_seam", 2), ("grid_seam", 10)]:
        seam = data.get(field, [])
        assert len(seam) == (2 if folded else 0)
        assert all(len(edge) == count and all(map(inside, edge)) for edge in seam)
    for piece in pieces:
        assert len(piece["top"]) == 5
        assert piece["inside_frame"] == all(map(inside, piece["top"]))
        if full:
            assert piece["inside_frame"]
    return len(pieces)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    files = sorted(args.directory.glob("*.json"))
    assert files and {p.stem for p in files} == {
        p.stem for p in args.directory.glob("*.jpg")
    }
    total = 0
    for path in files:
        try:
            total += check(path, args.full)
        except AssertionError as exc:
            raise ValueError(f"Invalid data: {path}") from exc
    print(f"OK: {len(files)} images, {total} pieces")


if __name__ == "__main__":
    main()
