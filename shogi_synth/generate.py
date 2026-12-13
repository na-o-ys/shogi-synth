import json
import math
import os
import random
import tempfile
from pathlib import Path

import bpy
import numpy as np
import shogi
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .optics import Lens
from .piece_sets import SETS, TTF, dimensions, key_for, load_set
from .positions import (
    DX,
    DY,
    WIDTHS,
    X,
    Y,
    dense_hand_slots,
    hand_slots,
    position,
    rear_height,
)

ASSETS = Path(__file__).resolve().parent / "assets"
GRAINS = ["fine_grained_wood", "kitchen_wood", "lacquered_cherry_wood", "plywood"]
TWO = [
    "",
    "歩兵",
    "香車",
    "桂馬",
    "銀将",
    "金将",
    "角行",
    "飛車",
    "玉将",
    "と",
    "金",
    "金",
    "金",
    "龍馬",
    "龍王",
]


def material(path, rough=0.47):
    mat = bpy.data.materials.new(path.stem)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    shader = nodes.get("Principled BSDF")
    shader.inputs["Roughness"].default_value = rough
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(path), check_existing=True)
    mat.node_tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])
    return mat


def prism(name, xy, heights, mat, bevel, repeat=1, offset=(0, 0)):
    n = len(xy)
    vertices = [(x, y, 0) for x, y in xy] + [
        (x, y, z) for (x, y), z in zip(xy, heights)
    ]
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, j + n, i + n))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    uv = mesh.uv_layers.new()
    w, h = -2 * xy[0][0], -2 * xy[0][1]
    for face in mesh.polygons:
        for index in face.loop_indices:
            v = mesh.loops[index].vertex_index
            x, y, z = vertices[v]
            if face.index < 2:
                u, t = x / w + 0.5, y / h + 0.5
            else:
                u, t = 0.5 + 0.8 * (x / w + y / h) / 2, 0.01 + 0.05 * z / max(heights)
            uv.data[index].uv = (u * repeat + offset[0], t * repeat + offset[1])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(mat)
    if bevel:
        mod = obj.modifiers.new("Rounded edges", "BEVEL")
        mod.width, mod.segments = bevel, 3
        obj.modifiers.new("Normals", "WEIGHTED_NORMAL")
    return obj


def box(name, x, y, z, w, h, d, mat, bevel=0.035, **kwargs):
    poly = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    obj = prism(name, poly, [d] * 4, mat, bevel, **kwargs)
    obj.location = (x, y, z)
    return obj


def grain(rng, source, color, size):
    gray = Image.open(ASSETS / (source + ".jpg")).convert("L")
    if rng.random() < 0.5:
        gray = gray.transpose(Image.Transpose.ROTATE_90)
    gray = ImageOps.autocontrast(gray, cutoff=1).resize((size, size))
    contrast = rng.uniform(0.09, 0.24)
    lut = [min(255, round(c + (i - 128) * contrast)) for c in color for i in range(256)]
    return gray.point(lut, "RGB")


def tokin(im, color, bold):
    # A continuous brush path with a thin return stroke and a broad final sweep.
    mask = Image.new("L", (768, 768))
    draw = ImageDraw.Draw(mask)
    start = (80, 48, 3)
    for c1, c2, end in [
        ((120, 47, 18), (141, 94, 10), (119, 122, 6)),
        ((101, 150, 5), (83, 116, 4), (154, 91, 11)),
        ((218, 65, 17), (166, 113, 6), (117, 143, 8)),
        ((41, 189, 13), (97, 222, 22), (197, 190, 5)),
    ]:
        for t in np.linspace(0, 1, 160):
            v = 1 - t
            x, y, r = [
                v**3 * a + 3 * v * v * t * b + 3 * v * t * t * c + t**3 * d
                for a, b, c, d in zip(start, c1, c2, end)
            ]
            r += bold * 0.35
            draw.ellipse(
                tuple(round(3 * i) for i in (x - r, y - r, x + r, y + r)), fill=255
            )
        start = end
    im.paste(color, (0, 0, 256, 256), mask.resize(im.size, Image.Resampling.LANCZOS))


def ink(im, font, chars, color, bold):
    for i, ch in enumerate(chars):
        mask = Image.new("L", (420, 420))
        ImageDraw.Draw(mask).text(
            (210, 210), ch, 255, font=font, anchor="mm", stroke_width=bold
        )
        mask = mask.crop(mask.getbbox())
        if len(chars) == 1:
            rect = (46, 55, 210, 224)
        elif i == 0:
            rect = (61, 39, 195, 137)
        else:
            rect = (48, 143, 208, 237)
        x, y, r, b = rect
        im.paste(color, rect, mask.resize((r - x, b - y), Image.Resampling.LANCZOS))


def teacup(rng, x, y):
    # Turn a ceramic profile around its vertical axis, with a recessed tea surface.
    r = rng.uniform(1.22, 1.66)
    h = rng.uniform(2.6, 3.8)
    profile = [
        (0.01, 0),
        (0.57, 0),
        (0.59, 0.08),
        (0.75, 0.13),
        (0.91, 0.31),
        (0.98, 0.68),
        (1, 0.99),
        (0.98, 1),
        (0.92, 1),
        (0.9, 0.98),
        (0.88, 0.75),
        (0.84, 0.56),
        (0.01, 0.56),
    ]
    n = 64
    verts = [
        (r * a * math.cos(i * math.tau / n), r * a * math.sin(i * math.tau / n), b * h)
        for a, b in profile
        for i in range(n)
    ]
    faces = [
        (j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i)
        for j in range(len(profile) - 1)
        for i in range(n)
    ]
    mesh = bpy.data.meshes.new("Tea")
    mesh.from_pydata(verts, [], faces)
    cup = bpy.data.objects.new("Tea", mesh)
    bpy.context.collection.objects.link(cup)
    cup.location = (x, y, 0)
    glaze = rng.choice(
        [(0.7, 0.66, 0.58), (0.04, 0.09, 0.13), (0.16, 0.25, 0.18), (0.08, 0.04, 0.02)]
    )
    for rgb in [glaze, (0.085, 0.05, 0.008)]:
        mat = bpy.data.materials.new("Ceramic")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = (*rgb, 1)
        bsdf.inputs["Roughness"].default_value = 0.19
        mesh.materials.append(mat)
    for poly in mesh.polygons:
        if poly.index >= len(faces) - n:
            poly.material_index = 1
        else:
            poly.use_smooth = True


def komadai(cx, cy, length, height, style, mat, slab, leg):
    if style == "block":
        box("Komadai", cx, cy, 0, length, length, height, mat)
        return
    gap = height - slab
    box("Komadai", cx, cy, gap, length, length, slab, mat)
    if style == "pedestal":
        base = min(0.2, gap * 0.3)
        box("Foot", cx, cy, 0, length * 0.72, length * 0.72, base, mat)
        box("Post", cx, cy, base, length * 0.25, length * 0.25, gap - base, mat)
        return
    inset = length * 0.39
    span = 2 * inset - leg
    rail = min(0.13, gap * 0.22)
    for sign in (-1, 1):
        x, y = cx + sign * inset, cy + sign * inset
        for end in (-1, 1):
            box("Leg", x, cy + end * inset, 0, leg, leg, gap, mat, 0.02)
        box("Rail", cx, y, gap * 0.32, span, 0.12, rail, mat, 0.012)
        box("Rail", x, cy, gap * 0.32, 0.12, span, rail, mat, 0.012)


def make_stands(slots, style, thick, plain, tmp, seed):
    # Share one finish and construction without consuming the scene RNG.
    rng = random.Random(f"stand:{seed}")
    varied = style == "varied"
    if varied:
        style = rng.choice(["block", "legged", "pedestal"])
    finish = plain
    if (varied or style != "block") and rng.random() < 0.8:
        color = rng.choice([(92, 53, 32), (116, 49, 31), (57, 37, 28)])
        path = tmp / "stand.png"
        grain(rng, rng.choice(GRAINS), color, 1024).save(path)
        finish = material(path, rng.uniform(0.22, 0.44))
    height = max(0.12 if style == "block" else 0.65, thick * 0.87)
    slab, leg = rng.uniform(0.24, 0.36), rng.uniform(0.22, 0.32)
    for cx, cy, length, _ in slots:
        komadai(cx, cy, length, height, style, finish, slab, leg)
    return style, height


def build(rng, board, tmp, args, seed):
    stands = args.stands
    if stands is None and args.stand_style != "block":
        stands = "present"
    folded = args.board == "folding" or (args.board is None and rng.random() < 0.28)
    floor = rng.choice(sorted(ASSETS.glob("*.jpg")))
    ground = box(
        "Surface",
        0,
        0,
        -0.2,
        120,
        120,
        0.2,
        material(floor, 0.64),
        0,
        repeat=rng.uniform(2, 5),
        offset=(rng.random(), rng.random()),
    )
    ground.rotation_euler.z = rng.uniform(-1.6, 1.6)
    margin = rng.uniform(0.16, 0.43)
    w, h = 2 * (X + margin), 2 * (Y + margin)
    thick = rng.choice([0.065, 0.22, 0.47, 0.72, 1.1, 1.65, 2.4])
    fold = 0
    if folded:
        thick = rng.uniform(0.19, 0.4)
        fold = math.radians(rng.uniform(1.5, 6))
    source = rng.choice(GRAINS)
    base = rng.choice(
        [
            (223, 168, 98),
            (239, 199, 131),
            (210, 146, 77),
            (232, 183, 96),
            (191, 122, 63),
            (229, 201, 156),
        ]
    )
    if not folded and thick < 0.3 and rng.random() < 0.55:
        source = "mat"
        base = rng.choice(
            [(204, 179, 117), (220, 209, 171), (185, 187, 138), (241, 187, 106)]
        )
        wood = Image.new("RGB", (2048, 2048), base)
    else:
        wood = grain(rng, source, base, 2048)
    wood.save(tmp / "plain.png")
    plain = material(tmp / "plain.png")
    draw = ImageDraw.Draw(wood)
    line = rng.randint(3, 6)
    black = rng.choice([(28, 16, 8), (49, 26, 10), (18, 16, 13)])

    def pixel(x, y):
        return round((0.5 + x / w) * 2048), round((0.5 - y / h) * 2048)

    for i in range(10):
        x, y = i * DX - X, i * DY - Y
        draw.line([pixel(x, Y), pixel(x, -Y)], black, line)
        draw.line([pixel(X, y), pixel(-X, y)], black, line)
    for x in (-1.5, 1.5):
        for y in (-1.65, 1.65):
            u, v = pixel(x, y)
            draw.ellipse((u - 11, v - 11, u + 11, v + 11), black)
    # Both halves pivot about their inner bottom edges. At the ridge the
    # upper edges separate slightly. Each half uses its own half of the UV map.
    roughness = rng.uniform(0.31, 0.65)
    for side in [-1, 1] if folded else [0]:
        path = tmp / f"grid{side}.png"
        if folded:
            top = 0 if side > 0 else 1024
            wood.crop((0, top, 2048, top + 1024)).save(path)
        else:
            wood.save(path)
        slab = box(
            "Board",
            0,
            side * h / 4 * math.cos(fold),
            h / 4 * math.sin(fold),
            w,
            h / 2 if folded else h,
            thick,
            material(path, roughness),
            min(0.035, thick * 0.25),
        )
        slab.rotation_euler.x = -side * fold
        slab.data.materials.append(plain)
        for poly in slab.data.polygons:
            if poly.index != 1:
                poly.material_index = 1
    stand = rng.choice([True, False]) if stands is None else stands != "none"
    messy = stand and (
        stands == "messy" or (stands in (None, "present") and rng.random() < 0.52)
    )
    placements = []
    for sq in shogi.SQUARES:
        p = board.piece_at(sq)
        if p:
            placements.append(
                (
                    p,
                    shogi.SQUARE_NAMES[sq],
                    (sq % 9 - 4) * DX + rng.uniform(-0.03, 0.03),
                    (4 - sq // 9) * DY + rng.uniform(-0.042, 0.042),
                    thick,
                    rng.gauss(0, 0.039),
                )
            )
    hands = [sorted(hand.elements()) for hand in board.pieces_in_hand]
    slots = []
    pattern = None
    if stands == "dense":
        layout = "dense"
        dense_rng = random.Random(f"dense:{seed}")
        pattern = dense_rng.choice(["rows", "fan", "overlap"])
    else:
        layout = ("messy" if messy else "ordered") if stand else None
        # Legacy layouts draw their positions before the font and scale.
        for side, pieces in zip((1, -1), hands):
            slots.append(hand_slots(rng, len(pieces), stand, side, w, messy))
    name = rng.choice(args.fonts)
    if name in TTF:
        # Keep the scene RNG unchanged and use one matching set for all three faces.
        gold_set = random.Random(f"gold:{seed}").choice(tuple(SETS))
        font = ImageFont.truetype(TTF[name], 320)
        double, red = rng.choice([True, False]), rng.random() < 0.63
        bold = rng.randint(0, 6)
    else:
        gold_set = name
        bold = 3  # Brush weight when overriding a photographed tokin.
        double = name != "一字駒"
        red = False
    masks = load_set(gold_set)
    cursive = args.tokin == "cursive" or (
        args.tokin is None
        and name in TTF
        and name.startswith("Yuji")
        and rng.random() < 0.35
    )
    if args.promoted_color:
        red = args.promoted_color == "red"
    size = rng.uniform(0.89, 1.025)
    rng.random()  # Preserve seeded scenes after removing the random thickness draw.
    shoulder = rng.uniform(0.285, 0.35)
    taper = rng.uniform(0.34, 0.395)
    tint = rng.choice(
        [
            (251, 220, 154),
            (238, 202, 130),
            (225, 167, 88),
            (255, 238, 198),
            (208, 146, 80),
        ]
    )
    plastic = rng.random() < 0.17
    stock = (
        Image.new("RGB", (1536, 1536), (249, 232, 182))
        if plastic
        else grain(rng, rng.choice(GRAINS), tint, 1536)
    )

    def outline(p):
        k = p.piece_type
        if name in SETS:
            width, length = dimensions(name, p)
            b, l = width * size, length * size
        else:
            b = WIDTHS[k if k <= 8 else (k - 8 if k < 13 else k - 7)] * size
            l = 0.96 * size + 0.55 * (b - 0.88 * size)
        return [
            (-b / 2, -l / 2),
            (b / 2, -l / 2),
            (b * taper, l * shoulder),
            (0, l / 2),
            (-b * taper, l * shoulder),
        ]

    if pattern:
        for player, pieces in enumerate(hands):
            shapes = [outline(shogi.Piece(k, player)) for k in pieces]
            slots.append(dense_hand_slots(dense_rng, shapes, 1 - 2 * player, w, pattern))

    style, height = None, 0
    if stand:
        style, height = make_stands(slots, args.stand_style, thick, plain, tmp, seed)
    for player, (_, _, _, points) in enumerate(slots):
        pieces = hands[player]
        for kind, point in zip(pieces, points):
            x, y, a = point[:3]
            dz = point[3] if pattern else 0
            placements.append((shogi.Piece(kind, player), None, x, y, height + dz, a))

    labels = []
    for i, (p, sq, x, y, z, a) in enumerate(placements):
        k = p.piece_type
        gold = k in (shogi.PROM_LANCE, shogi.PROM_KNIGHT, shogi.PROM_SILVER)
        chars = "金" if gold else (TWO if double else shogi.PIECE_JAPANESE_SYMBOLS)[k]
        if k == 8 and p.color == 1:
            chars = chars.replace("玉", "王")
        color = (170, 32, 14) if k > 8 and red else (21, 13, 9)
        u, v = rng.randrange(1280), rng.randrange(1280)
        face = stock.crop((u, v, u + 256, v + 256))
        if cursive and k == shogi.PROM_PAWN:
            tokin(face, color, bold)
        elif gold or name in SETS:
            face.paste(color, (0, 0, 256, 256), masks[key_for(p)])
        else:
            ink(face, font, chars, color, bold)
        path = tmp / f"p{i}.png"
        face.save(path)
        xy = outline(p)
        # Rear thickness scales with the piece width. The underside lies flat.
        rear = rear_height(xy)
        heights = [rear - (y - xy[0][1]) * math.tan(math.radians(10)) for _, y in xy]
        obj = prism(
            chars, xy, heights, material(path, 0.24 if plastic else 0.41), 0.013
        )
        obj.location = (x, y, z)
        obj.rotation_euler.z = a + math.pi * p.color
        if folded and sq:
            # Pieces on the centre rank bridge the seam on both edges.
            side = 0 if sq[1] == "e" else (1 if y > 0 else -1)
            if side:
                obj.location = surface(x, y, h, thick, fold, side)
                obj.rotation_euler.rotate(Matrix.Rotation(-side * fold, 3, "X"))
            else:
                obj.location.z = thick * math.cos(fold) + h / 2 * math.sin(fold)
        labels.append(
            (
                obj,
                {
                    "square": sq,
                    "owner": "bw"[p.color],
                    "symbol": p.symbol(),
                    "text": chars,
                },
            )
        )
    if rng.random() < 0.45:
        side = rng.choice([-1, 1])
        teacup(
            rng, -side * (w / 2 + rng.uniform(1.8, 3.6)), -side * rng.uniform(3.6, 6.3)
        )
    return (
        thick,
        labels,
        {
            "surface": floor.stem,
            "wood": source,
            "board_rgb": base,
            "board_size": [w, h, thick],
            "stands": stand,
            "fold_deg": math.degrees(fold),
            "stand_layout": layout,
            "dense_pattern": pattern,
            "stand_style": style,
            "cursive": cursive,
            "plastic": plastic,
            "font": name,
            "gold_set": gold_set,
            "font_source": "ttf" if name in TTF else "photo",
            "two_char": double,
            "red": red,
            "piece_scale": size,
        },
    )


def surface(x, y, h, z, fold, side):
    return (
        x,
        y * math.cos(fold) + side * z * math.sin(fold),
        z * math.cos(fold) + (h / 2 - abs(y)) * math.sin(fold),
    )


def room(cam, seed):
    """Enclose the floor after framing so walls never affect the camera fit."""
    rng = random.Random(f"room:{seed}")
    radius = max(rng.uniform(26, 39), cam.location.length + 4)
    ground = bpy.data.objects["Surface"]
    scale = max(1, radius / 41)
    ground.scale.x = ground.scale.y = scale
    plaster = bpy.data.materials.new("Plaster")
    plaster.use_nodes = True
    shader = plaster.node_tree.nodes.get("Principled BSDF")
    tint = rng.choice([(0.80, 0.72, 0.58), (0.55, 0.62, 0.56), (0.74, 0.75, 0.73)])
    shader.inputs["Base Color"].default_value = (*tint, 1)
    wood = material(ASSETS / rng.choice(["rosewood_veneer_02.jpg", "plywood.jpg"]))
    height = 4 * radius
    for side in range(4):
        def panel(x, y, width, depth, high, mat):
            obj = box("Room", x, y, 0, width, depth, high, mat, 0)
            obj.rotation_euler.z = side * math.pi / 2
            obj.location.rotate(obj.rotation_euler)

        panel(0, radius + 0.5, 2 * radius + 2, 1, height, plaster)
        panel(0, radius - 0.15, 2 * radius, 0.3, 1.8, wood)
        for x in (-radius + 0.5, 0, radius - 0.5):
            panel(x, radius - 0.24, 1, 0.48, height, wood)


def camera(scene, rng, z, style, labels, full, lens, low=None):
    data = bpy.data.cameras.new("Phone")
    cam = bpy.data.objects.new("Phone", data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    data.clip_end = 300
    if low:
        data.lens = 26
        aspect = max(lens.width, lens.height) / min(lens.width, lens.height)
        data.sensor_width = math.hypot(36, 24) / math.hypot(1, 1 / aspect)
        elevation = rng.uniform(14, 22)
        bearing = rng.uniform(0, 360)
        tilt = math.radians(90 - (elevation if low.elevation is None else low.elevation))
        az = math.radians(bearing if low.azimuth is None else low.azimuth)
    else:
        data.lens = rng.uniform(25, 54)
        tilt = math.radians(rng.uniform(3, 52))
        az = rng.uniform(-0.65, 0.65) + rng.choice(
            [0, 0, math.pi, rng.uniform(-math.pi, math.pi)]
        )
    direction = Vector(
        (math.sin(tilt) * math.sin(az), -math.sin(tilt) * math.cos(az), math.cos(tilt))
    )
    target = Vector((rng.uniform(-0.72, 0.72), rng.uniform(-0.72, 0.72), z))
    cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    roll = 0.03 if low else 0.18
    cam.rotation_euler.rotate_axis("Z", rng.uniform(-roll, roll))

    def project(point):
        p = world_to_camera_view(scene, cam, Vector(point))
        return lens.project(p.x * lens.width, (1 - p.y) * lens.height)

    w, h, _ = style["board_size"]
    fold = math.radians(style["fold_deg"])

    def on_board(x, y, side=None):
        if side is None:
            side = 1 if y > 0 else -1
        return project(surface(x, y, h, z, fold, side))

    def corners(x, y):
        return [on_board(a, b) for a, b in [(-x, y), (x, y), (x, -y), (-x, -y)]]

    def seam(x):
        return [[on_board(a, 0, side) for a in (-x, x)] for side in (1, -1)]

    fill = rng.uniform(0.54, 0.99)
    extra = []
    if full:
        fill = rng.uniform(0.8, 0.97)
        bpy.context.view_layer.update()
        for obj in scene.objects:
            if (
                obj.type == "MESH"
                and obj.name != "Surface"
                and not obj.name.startswith("Tea")
            ):
                extra.extend(obj.matrix_world @ Vector(v) for v in obj.bound_box)
    distance = 24
    for _ in range(9):
        cam.location = target + direction * distance
        bpy.context.view_layer.update()
        extent = max(
            abs(v / s - 0.5) * 2
            for point in corners(w / 2, h / 2)
            + [pt for edge in seam(w / 2) for pt in edge]
            + [project(v) for v in extra]
            for v, s in zip(
                point, (scene.render.resolution_x, scene.render.resolution_y)
            )
        )
        distance *= (extent / fill) ** 0.72
    pieces = []
    for obj, label in labels:
        label["top"] = [
            project(obj.matrix_world @ v.co) for v in list(obj.data.vertices)[5:]
        ]
        label["inside_frame"] = all(
            0 <= x < scene.render.resolution_x and 0 <= y < scene.render.resolution_y
            for x, y in label["top"]
        )
        pieces.append(label)
    return {
        "lens_k": lens.k,
        "board_seam": seam(w / 2) if fold else [],
        "grid_seam": [
            [on_board(i * DX - X, 0, side) for i in range(10)] for side in (1, -1)
        ]
        if fold
        else [],
        "board": corners(w / 2, h / 2),
        "grid": corners(X, Y),
        "pieces": pieces,
        "tilt_deg": math.degrees(tilt),
        "elevation_deg": 90 - math.degrees(tilt),
        "azimuth_deg": math.degrees(az) % 360,
        "lens_mm": data.lens,
        "intersections": [
            [on_board((i - 4.5) * DX, (4.5 - j) * DY) for i in range(10)]
            for j in range(10)
        ],
    }


def render(args, seed, tmp, sfen):
    rng = random.Random(seed)
    board = position(rng, sfen, args.plies)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.seed = seed % 1000000
    scene.cycles.max_bounces = 4
    scene.cycles.use_denoising = True
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.filepath = str(tmp / "frame.png")
    z, labels, style = build(rng, board, tmp, args, seed)
    k = args.lens_k
    if k is None and args.low_angle:
        k = 0
    if k is None:
        k = rng.choice(
            [
                0,
                rng.uniform(-0.09, -0.01),
                rng.uniform(0.01, 0.09),
                rng.uniform(0.04, 0.17),
            ]
        )
    lens = Lens(args.width, args.height, k)
    if args.low_angle:
        meta = camera(scene, rng, z, style, labels, args.full, lens, args)
        room(scene.camera, seed)
    else:
        meta = camera(scene, rng, z, style, labels, args.full, lens)
    scene.world = bpy.data.worlds.new("Ambient")
    scene.world.color = (rng.uniform(0.14, 0.52),) * 3
    light = bpy.data.lights.new("Window", "AREA")
    light.energy = rng.uniform(1800, 4700)
    light.size = rng.uniform(3, 13)
    light.color = rng.choice(
        [(1, 0.79, 0.56), (1, 0.91, 0.78), (0.85, 0.92, 1), (1, 1, 1)]
    )
    lamp = bpy.data.objects.new("Window", light)
    scene.collection.objects.link(lamp)
    lamp.location = (rng.uniform(-11, 11), rng.uniform(-10, 10), rng.uniform(10, 19))
    lamp.rotation_euler = (
        (Vector((0, 0, z)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
    )
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = rng.uniform(-1.1, 0.45)
    bpy.ops.render.render(write_still=True)
    im = Image.open(tmp / "frame.png").convert("RGB")
    im = lens.warp(im)
    sigma = rng.uniform(0, 0.62)
    noise = rng.uniform(0.4, 3.4)
    quality = rng.randint(81, 98)
    pixels = np.asarray(im.filter(ImageFilter.GaussianBlur(sigma)), dtype=np.float32)
    pixels += np.random.default_rng(seed).normal(0, noise, pixels.shape)
    Image.fromarray(pixels.clip(0, 255).astype("uint8")).save(
        tmp / "frame.jpg", quality=quality
    )
    meta.update(
        seed=seed,
        sfen=board.sfen(),
        style=style,
        width=args.width,
        height=args.height,
        exposure=scene.view_settings.exposure,
        blur=sigma,
        noise=noise,
        jpeg_quality=quality,
    )
    (tmp / "frame.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )


def generate(args):
    args.directory.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        seed = args.seed + i
        dest = args.directory / f"{seed:09d}"
        if any(dest.with_suffix(ext).exists() for ext in [".jpg", ".json"]):
            raise FileExistsError(dest)
        with tempfile.TemporaryDirectory(dir=args.directory.resolve()) as d:
            tmp = Path(d)
            render(args, seed, tmp, args.positions[i % len(args.positions)])
            for ext in [".jpg", ".json"]:
                os.replace(tmp / ("frame" + ext), dest.with_suffix(ext))
        print(dest, flush=True)
