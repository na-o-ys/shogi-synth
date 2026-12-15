import json
import math
import random

import bpy
import shogi
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from PIL import Image

from .. import generate as g
from ..positions import DY, WIDTHS, X, Y
from . import art


def hand_items(hand, mode):
    return [
        (k, n)
        for k in (7, 6, 5, 4, 3, 2, 1)
        if hand[k]
        for n in ([hand[k]] if mode == "badge" else [1] * hand[k])
    ]


def build(a, board, tmp):
    font = art.typeface(a)
    rng = random.Random(f"texture:{a.seed}")

    def material(im, flat=False):
        path = tmp / f"texture{len(bpy.data.materials)}.png"
        im.save(path)
        m = g.material(path)
        if flat:
            tree = m.node_tree
            shader = tree.nodes.new("ShaderNodeEmission")
            tex = next(n for n in tree.nodes if n.type == "TEX_IMAGE")
            tree.links.new(tex.outputs[0], shader.inputs[0])
            tree.links.new(
                shader.outputs[0], tree.nodes.get("Material Output").inputs[0]
            )
        return m

    screen = a.board == "screen"

    def block(name, x, y, top, w, h, d, im, flat=screen):
        return g.box(
            name, x, y, top - d, w, h, d, material(im, flat), min(0.035, d * 0.2)
        )

    pad = 0.39 if a.coordinates else 0.18
    w, h = 2 * (X + pad), 2 * (Y + pad)
    depth = {"wood": 0.86, "sheet": 0.095, "screen": 0.02}[a.board]
    base = art.board_texture(a, w, h, rng)
    block("Grid", 0, 0, 0, w, h, depth, base)
    wooden = g.grain(rng, "fine_grained_wood", (244, 199, 123), 768)
    labels = []

    def place(p, square, x, y, z, angle, n=1, scale=1):
        kind = shogi.Piece.from_symbol(p.symbol().lstrip("+")).piece_type
        scale *= a.scale
        b = WIDTHS[kind] * scale
        l = 0.96 * scale + 0.55 * (b - 0.88 * scale)
        xy = [
            (-b / 2, -l / 2),
            (b / 2, -l / 2),
            (0.37 * b, 0.32 * l),
            (0, l / 2),
            (-0.37 * b, 0.32 * l),
        ]
        rear = (
            a.thickness
            or {"wood": 0.335 * b, "magnet": 0.075, "thin": 0.009, "icon": 0.005}[
                a.piece
            ]
        )
        slope = (
            a.slope
            if a.slope is not None
            else (10 if a.piece == "wood" and a.thickness is None else 0)
        )
        heights = [rear - (v + l / 2) * math.tan(math.radians(slope)) for _, v in xy]
        if min(heights) <= 0:
            raise ValueError("slope too steep for thickness")
        u, v = rng.randrange(510), rng.randrange(510)
        im, text = art.piece(a, p, font, wooden.crop((u, v, u + 256, v + 256)))
        obj = g.prism(
            p.symbol(),
            xy,
            heights,
            material(im, a.piece == "icon"),
            min(0.014, min(heights) * 0.22),
        )
        obj.location = (x, y, z)
        obj.rotation_euler.z = angle + p.color * math.pi
        row = {
            "square": square,
            "owner": "bw"[p.color],
            "symbol": p.symbol(),
            "text": text,
            "count": n,
            "rear": rear,
            "tip": heights[3],
        }
        badge = None
        if square is None and a.counts == "badge" and (n > 1 or a.tag_one):
            size = a.tag_size * scale
            bw = size * (1 + 0.44 * ((n >= 10) + (a.tag == "times")))
            sign = 1 - 2 * p.color
            bx = x + sign * (b * 0.52 - 0.5 * (bw - size))
            by = y + sign * l * 0.35 * (1 if a.tag_corner == "top" else -1)
            badge = block(
                "Count", bx, by, z + rear + 0.03, bw, size, 0.028, art.tag(a, n), True
            )
            badge.rotation_euler.z = p.color * math.pi
        labels.append((row, obj, badge))

    noise = random.Random(f"placements:{a.seed}")
    for i, name in enumerate(shogi.SQUARE_NAMES):
        p = board.piece_at(i)
        if p:
            x = i % 9 - 4 + noise.uniform(-a.jitter, a.jitter)
            y = (4 - i // 9 + noise.uniform(-a.jitter, a.jitter)) * DY
            place(p, name, x, y, 0.001, math.radians(noise.gauss(0, a.rotation)))
    hands = [hand_items(hand, a.counts) for hand in board.pieces_in_hand]
    # Reserve identical space in individual/tagged pairs, even with 18 pawns.
    max_n = max(sum(hand.values()) for hand in board.pieces_in_hand)
    dark = "#172a37"
    rim = "#593c28" if a.board == "wood" else dark
    label_font = font.getname() if font else a.font
    outer_w, outer_h = w, h
    for side, items in enumerate(hands):
        sign = 1 - 2 * side
        if a.hands == "stands":
            cols = max(3, math.ceil(math.sqrt(max_n)))
            pitch = 1.18
            size = cols * pitch + 0.22
            cx, cy = sign * (w / 2 + a.margin + size / 2), -sign * (h - size) / 2
            block("Stand", cx, cy, -0.1, size, size, depth + 0.05, wooden, False)
            for i, (kind, n) in enumerate(items):
                x = cx + sign * ((i % cols) - (cols - 1) / 2) * pitch
                y = cy + sign * ((i // cols) - (cols - 1) / 2) * pitch
                place(shogi.Piece(kind, side), None, x, y, -0.099, 0, n)
        elif a.hands == "sides":
            cols = a.columns
            pitch = min(1.07, (h - 1.3) / max(1, math.ceil(max_n / cols)))
            sw = cols * pitch + 0.18 + a.margin
            outer_w = w + 2 * sw
            cx = sign * (w + sw) / 2
            im = art.panel(sw, h, "#f4deb2" if not screen else "#c6d5de")
            im = art.write(
                im,
                0,
                h / 2 - 0.55,
                ("先 手", "後 手")[side],
                min(0.39, sw / 3),
                dark,
                side,
            )
            block("Reserve", cx, 0, 0, sw, h, depth, im)
            for i, (kind, n) in enumerate(items):
                x = sign * (w / 2 + a.margin + (i % cols + 0.5) * pitch)
                y = sign * (-h / 2 + 0.18 + (i // cols + 0.5) * pitch)
                place(shogi.Piece(kind, side), None, x, y, 0.001, 0, n, pitch * 0.83)
        else:
            pitch = 1.09
            cols = int((w - 0.32) / pitch)
            rows = max(1, math.ceil(max(map(len, hands)) / cols))
            bh = pitch * rows + 0.86 + a.margin
            outer_h = h + 2 * bh
            im = art.panel(w, bh, dark)
            im = art.write(
                im,
                -w / 2 + 1.5,
                -bh / 2 + 0.4,
                ("▲ 先手", "△ 後手")[side],
                0.42,
                "#ccf3df",
                side,
            )
            im = art.write(
                im,
                w / 2 - 1.48,
                -bh / 2 + 0.4,
                ("04:37", "05:00")[side],
                0.48,
                "white",
                side,
            )
            block("Hand bar", 0, -sign * (h + bh) / 2, 0, w, bh, depth, im)
            for i, (kind, n) in enumerate(items):
                x = sign * (w / 2 - 0.2 - (i % cols + 0.5) * pitch)
                y = -sign * (h / 2 + a.margin + (i // cols + 0.5) * pitch)
                place(shogi.Piece(kind, side), None, x, y, 0.001, 0, n, 0.91)
    if a.board != "wood":
        block(
            "Frame",
            0,
            0,
            -depth,
            outer_w + 0.34,
            outer_h + 0.34,
            0.14,
            art.panel(1, 1, rim),
        )
    if screen:
        back = art.panel(1, 1, "#0d1823")
    elif a.board == "wood":
        back = Image.open(g.ASSETS / "wood_table_001.jpg")
    else:
        back = Image.open(g.ASSETS / "fabric_pattern_05.jpg")
    g.box(
        "Backdrop",
        0,
        0,
        -depth - 0.31,
        180,
        180,
        0.08,
        material(back, screen),
        0,
        repeat=7,
    )
    return labels, w, h, label_font


def camera(scene, a):
    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = "ORTHO" if a.projection == "ortho" else "PERSP"
    cam.data.lens = a.lens
    cam.rotation_euler = (math.radians(90 - a.elevation), 0, math.radians(a.azimuth))
    bpy.context.view_layer.update()
    direction = cam.rotation_euler.to_matrix() @ Vector((0, 0, 1))
    bounds = [
        obj.matrix_world @ Vector(v)
        for obj in scene.objects
        if obj.type == "MESH" and obj.name != "Backdrop"
        for v in obj.bound_box
    ]

    def project(p):
        v = world_to_camera_view(scene, cam, Vector(p))
        return [round(v.x * a.width, 4), round((1 - v.y) * a.height, 4)]

    lo, hi = 0, 10000
    cam.data.clip_end = hi + 100
    for _ in range(25):
        size = (lo + hi) / 2
        cam.data.ortho_scale = size
        cam.location = direction * (40 if a.projection == "ortho" else size)
        bpy.context.view_layer.update()
        if all(
            a.padding * a.width < x < (1 - a.padding) * a.width
            and a.padding * a.height < y < (1 - a.padding) * a.height
            for x, y in map(project, bounds)
        ):
            hi = size
        else:
            lo = size
    cam.data.ortho_scale = hi
    cam.location = direction * (40 if a.projection == "ortho" else hi)
    bpy.context.view_layer.update()
    return project


def render(a, board, tmp):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = a.samples
    scene.cycles.seed = a.seed % 1000000
    scene.cycles.max_bounces = 3
    scene.cycles.use_denoising = True
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = a.width, a.height
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 96
    scene.render.filepath = str(tmp / "frame.jpg")
    labels, w, h, font = build(a, board, tmp)
    project = camera(scene, a)
    grid = [[project((i - X, Y - j * DY, 0)) for i in range(10)] for j in range(10)]

    def top(obj):
        vs = obj.data.vertices
        return [project(obj.matrix_world @ v.co) for v in list(vs)[len(vs) // 2 :]]

    pieces = []
    for row, obj, badge in labels:
        row["top"] = top(obj)
        row["inside_frame"] = all(
            0 <= x < a.width and 0 <= y < a.height for x, y in row["top"]
        )
        if badge:
            row["tag"] = top(badge)
        pieces.append(row)
    style = {
        k: v for k, v in vars(a).items() if k not in ("directory", "sfen", "font_file")
    }
    style["typeface"] = font
    data = {
        "version": 2,
        "elevation_deg": a.elevation,
        "tilt_deg": 90 - a.elevation,
        "azimuth_deg": a.azimuth % 360,
        "lens_k": 0,
        "lens_mm": a.lens if a.projection == "perspective" else None,
        "sfen": board.sfen(),
        "seed": a.seed,
        "width": a.width,
        "height": a.height,
        "style": style,
        "pieces": pieces,
        "intersections": grid,
        "grid": [grid[0][0], grid[0][-1], grid[-1][-1], grid[-1][0]],
        "board": [
            project((x * w / 2, y * h / 2, 0))
            for x, y in [(-1, 1), (1, 1), (1, -1), (-1, -1)]
        ],
    }
    scene.world = bpy.data.worlds.new("Ambient")
    scene.world.color = (0.43,) * 3
    light = bpy.data.lights.new("Window", "AREA")
    light.energy = 1250
    light.size = 7
    lamp = bpy.data.objects.new("Window", light)
    scene.collection.objects.link(lamp)
    lamp.location = (-6, 5, 13)
    lamp.rotation_euler = (-lamp.location).to_track_quat("-Z", "Y").to_euler()
    scene.view_settings.view_transform = "Standard"
    bpy.ops.render.render(write_still=True)
    (tmp / "frame.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )
