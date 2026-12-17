"""Check rendered proxies and the logical hand counts separately."""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shogi
from PIL import Image


def check(path):
    with Image.open(path.with_suffix(".jpg")) as im:
        im.load()
        return check_data(
            json.loads(path.read_text()), image_size=im.size, label=str(path)
        )


def check_data(data, *, image_size=None, label="frame") -> int:
    def require(ok, reason):
        if not ok:
            raise ValueError(f"{label}: {reason}")

    require(data["version"] == 2, "not v2")
    if image_size is not None:
        require(
            tuple(image_size) == (data["width"], data["height"]), "image dimensions"
        )

    def inside(point):
        x, y = point
        return 0 <= x < data["width"] and 0 <= y < data["height"]

    grid = data["intersections"]
    require(
        len(grid) == 10 and all(len(r) == 10 and all(map(inside, r)) for r in grid),
        "intersections",
    )
    require(
        data["grid"] == [grid[0][0], grid[0][-1], grid[-1][-1], grid[-1][0]],
        "grid order",
    )
    if data["style"].get("board") == "paper" or data["style"].get("fold_deg"):
        from ..positions import DY, X, Y

        surface = data.get("folding" if data["style"].get("fold_deg") else "paper", {})
        z = np.asarray(surface.get("intersection_z"), dtype=float)
        matrix = np.asarray(surface.get("projection_matrix"), dtype=float)
        require(z.shape == (10, 10) and matrix.shape == (3, 4), "paper geometry")
        j, i = np.indices(z.shape)
        xyz1 = np.stack((i - X, Y - j * DY, z, np.ones_like(z)), axis=-1)
        q = xyz1 @ matrix.T
        require(
            (q[..., 2] > 0).all()
            and np.allclose(q[..., :2] / q[..., 2:], grid, rtol=0, atol=0.00006),
            "paper projection",
        )
    board = shogi.Board(data["sfen"])
    expected = Counter()
    for i, sq in enumerate(shogi.SQUARE_NAMES):
        p = board.piece_at(i)
        if p:
            expected[sq, p.symbol(), "bw"[p.color]] += 1
    for side, hand in enumerate(board.pieces_in_hand):
        for k, n in hand.items():
            expected[None, shogi.Piece(k, side).symbol(), "bw"[side]] += n
    actual = Counter()
    tagged = data["style"]["counts"] == "badge"
    stack_tops = {}
    for row in data["pieces"]:
        key = (row["square"], row["symbol"], row["owner"])
        n = row["count"]
        grouped = tagged and key[0] is None
        require(
            type(n) is int and n > 0 and (actual[key] == 0 if grouped else n == 1),
            "multiplicity",
        )
        require(
            ("tag" in row) == (grouped and (n > 1 or data["style"]["tag_one"])),
            "missing or unexpected tag",
        )
        if key[0] is None and "hand_layout" in data["style"]:
            require(0 <= row["angle_deg"] < 360, "hand orientation")
            if "tag" in row:
                expected_angle = (
                    row["angle_deg"]
                    if data["style"]["tag_orientation"] == "piece"
                    else 0
                )
                require(row["tag_angle_deg"] == expected_angle, "tag orientation")
            if data["style"]["counts"] == "stack":
                require(row["layer"] == actual[key], "stack layer")
                if key in stack_tops:
                    require(row["base_z"] == stack_tops[key], "stack height")
                stack_tops[key] = row["base_z"] + row["rear"]
        for field, length in (("top", 5), ("tag", 4)):
            if field in row:
                require(
                    len(row[field]) == length and all(map(inside, row[field])), field
                )
        actual[key] += n
    require(actual == expected, "pieces disagree with SFEN")
    if "props" in data:
        w, h = data["protected_half_extent"]
        ids = set()
        disks = []
        require(0 < len(data["props"]) <= data["style"]["props_count"], "prop count")
        for prop in data["props"]:
            oid = prop["object_id"]
            require(type(oid) is int and oid > 0 and oid not in ids, "prop ID")
            ids.add(oid)
            if "objects" in data:
                require(
                    data["objects"].get(str(oid)) == "Prop." + prop["name"], "prop name"
                )
            x, y, z = prop["location"]
            radius = prop["radius"]
            require(
                all(map(math.isfinite, (x, y, z, radius, prop["scale"], prop["yaw"])))
                and radius > 0
                and prop["scale"] > 0
                and z == data["table_z"],
                "prop transform",
            )
            require(
                abs(x) >= w + radius or abs(y) >= h + radius, "prop on board or hands"
            )
            require(
                all(math.hypot(x - u, y - v) >= radius + r for u, v, r in disks),
                "overlapping props",
            )
            disks.append((x, y, radius))
    return sum(actual.values())


if __name__ == "__main__":
    paths = list(Path(sys.argv[1]).rglob("*.json"))
    if not paths:
        raise SystemExit("No labels")
    print(f"{len(paths)} frames, {sum(map(check, paths))} logical pieces")
