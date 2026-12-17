import json
import math
import os
import random

import shogi
from PIL import Image

from ..piece_sets import key_for
from ..positions import DY, WIDTHS, X, Y
from ..textures import ASSETS, grain
from . import appearance, art
from . import hands as reserve
from .paper import THICKNESS, FoldingWood, Paper


def window_position(a):
    if getattr(a, "indoor", None):
        return a.indoor["window"]
    return (-6, 10, 12) if a.mount == "wall" else (-6, 5, 13)


def build(a, board, tmp=None, backend=None):
    if backend is None:
        import bpy

        from .. import generate as mesh
    else:
        mesh = backend

    def memo(key, create):
        return backend.memo(key, create) if backend else create()

    font = memo(("font", a.font, a.font_file), lambda: art.typeface(a))
    rng = random.Random(f"texture:{a.seed}")

    def material(im, flat=False):
        if backend:
            return im, flat
        suffix = "bmp" if a.renderer == "fast" else "png"
        path = tmp / f"texture{len(bpy.data.materials)}.{suffix}"
        im.save(path)
        m = mesh.material(path)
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
    floor = a.hands == "floor"
    surfaces = getattr(a, "appearance", {})
    board_style = surfaces.get("board")
    piece_style = surfaces.get("pieces")
    stand_style = surfaces.get("stand")
    background = surfaces.get("background")

    def finish(obj, style):
        if style:
            obj.gloss = style["gloss"]

    def surface_image(role, size):
        return memo(
            (role, a.seed, size), lambda: appearance.texture(surfaces[role], size)
        )

    def hand_panel(width, height, color):
        if stand_style:
            return appearance.texture(
                stand_style, (round(160 * width), round(160 * height))
            )
        return art.panel(width, height, color)

    def block(name, x, y, top, w, h, d, im, flat=screen, style=None):
        obj = mesh.box(
            name, x, y, top - d, w, h, d, material(im, flat), min(0.035, d * 0.2)
        )
        finish(obj, style)
        return obj

    pad = 0.39 if a.coordinates else 0.18
    w, h = 2 * (X + pad), 2 * (Y + pad)
    paper = Paper(a, w, h) if a.board == "paper" else None
    depth = (
        THICKNESS if paper else {"wood": 0.86, "sheet": 0.095, "screen": 0.02}[a.board]
    )
    indoor = getattr(a, "indoor", None)
    if indoor:
        depth = indoor["depth"]
    variant = a.seed % 8
    board_key = variant if a.board == "wood" else 0
    if board_style:
        board_key = ("random", a.seed)
    base = memo(
        ("board", a.board, a.theme, a.coordinates, board_key),
        lambda: art.board_texture(a, w, h, random.Random(variant) if backend else rng),
    )
    if getattr(a, "fold_deg", 0):
        from PIL import ImageDraw

        paper = FoldingWood(w, h, a.fold_deg)
        base = base.copy()  # never mark the cached flat board
        mid = base.height // 2
        draw = ImageDraw.Draw(base)
        draw.line((0, mid, base.width, mid), "#603f24", max(1, base.height // 400))
        draw.line((0, mid + 3, base.width, mid + 3), "#ffdda5")
    grid = block("Grid", 0, 0, 0, w, h, depth, base, style=board_style)
    if paper:
        grid.paper = paper
        if not board_style and a.board == "paper":
            grid.gloss = 0.18
    wooden = memo(
        "wood",
        lambda: grain(
            random.Random(0) if backend else rng,
            "fine_grained_wood",
            (244, 199, 123),
            768,
        ),
    )

    def stand_block(name, x, y, w, h):
        stand = surface_image("stand", (768, 768)) if stand_style else wooden
        block(name, x, y, stand_z, w, h, stand_depth, stand, False, stand_style)

    stock = surface_image("pieces", (768, 768)) if piece_style else wooden
    labels = []

    def place(p, square, x, y, z, angle, n=1, scale=1, slot=None, layer=0):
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
        key = (
            "piece",
            a.piece,
            a.theme,
            a.font,
            a.font_file,
            a.double,
            a.promoted_color,
            key_for(p),
        )

        if piece_style:
            key += (a.seed,)

        def paint():
            if backend:
                tile = random.Random(str(key))
                i, j = tile.randrange(510), tile.randrange(510)
            else:
                i, j = u, v
            return art.piece(a, p, font, stock.crop((i, j, i + 256, j + 256)))

        im, text = memo(key, paint)
        obj = mesh.prism(
            p.symbol(),
            xy,
            heights,
            material(im, a.piece == "icon"),
            min(0.014, min(heights) * 0.22),
        )
        obj.location = (x, y, z)
        obj.rotation_euler.z = angle
        finish(obj, piece_style)
        if paper and square is not None:
            paper.seat(obj)
        row = {
            "square": square,
            "owner": "bw"[p.color],
            "symbol": p.symbol(),
            "text": text,
            "count": n,
            "rear": rear,
            "tip": heights[3],
        }
        if square is None:
            row.update(slot=slot, angle_deg=math.degrees(angle) % 360)
            if a.counts == "stack":
                row.update(layer=layer, base_z=z)
        badge = None
        if square is None and a.counts == "badge" and (n > 1 or a.tag_one):
            size = a.tag_size * scale
            bw = size * (1 + 0.44 * ((n >= 10) + (a.tag == "times")))
            dx = b * 0.52 - 0.5 * (bw - size)
            dy = l * 0.35 * (1 if a.tag_corner == "top" else -1)
            bx = x + dx * math.cos(angle) - dy * math.sin(angle)
            by = y + dx * math.sin(angle) + dy * math.cos(angle)
            badge = block(
                "Count",
                bx,
                by,
                z + rear + 0.03,
                bw,
                size,
                0.028,
                memo(("tag", a.tag, n), lambda: art.tag(a, n)),
                True,
            )
            badge.rotation_euler.z = angle if a.tag_orientation == "piece" else 0
            row["tag_angle_deg"] = (
                row["angle_deg"] if a.tag_orientation == "piece" else 0
            )
        if floor and square is None:
            # Jitter and rotation can move a piece or its tag past the board edge.
            sign = 1 - 2 * p.color
            reach = (b * abs(math.cos(angle)) + l * abs(math.sin(angle))) / 2
            if badge:
                yaw = badge.rotation_euler.z
                half = (bw * abs(math.cos(yaw)) + size * abs(math.sin(yaw))) / 2
                reach = max(reach, half - sign * (bx - x))
            shift = w / 2 + a.margin + reach - sign * x
            if shift > 0:
                obj.location = (x + sign * shift, y, z)
                if badge:
                    badge.location = (bx + sign * shift, by, badge.location[2])
        labels.append((row, obj, badge))
        return rear

    noise = random.Random(f"placements:{a.seed}")
    for i, name in enumerate(shogi.SQUARE_NAMES):
        p = board.piece_at(i)
        if p:
            x = i % 9 - 4 + noise.uniform(-a.jitter, a.jitter)
            y = (4 - i // 9 + noise.uniform(-a.jitter, a.jitter)) * DY
            place(
                p,
                name,
                x,
                y,
                0.001,
                p.color * math.pi + math.radians(noise.gauss(0, a.rotation)),
            )
    if a.board == "paper":
        paper.settle()
        depth = -float(paper.z.min()) + THICKNESS
        grid.location = (0, 0, -depth)
    hands = board.pieces_in_hand
    # Reserve identical space in individual/tagged pairs, even with 18 pawns.
    max_n = max(sum(hand.values()) for hand in board.pieces_in_hand)
    if a.hand_order == "fixed":
        max_n = 7
    dark = "#172a37"
    rim = "#593c28" if a.board == "wood" else dark
    label_font = font.getname() if font else a.font
    outer_w, outer_h = w, h
    floor_half_width = 0
    stand_z = max(-0.1, 0.05 - depth) if paper else -0.1
    stand_depth = depth + stand_z if paper else depth + 0.05
    for side, hand in enumerate(hands):
        flip = side == 1 and a.gote_orientation != "upright"
        z = 0.001
        sign = 1 - 2 * side
        if a.hands == "stands" or floor:
            cols = max(3, math.ceil(math.sqrt(max_n)))
            pitch = 1.18
            size = cols * pitch + 0.22
            cx, cy = sign * (w / 2 + a.margin + size / 2), -sign * (h - size) / 2
            area_w = area_h = size - 0.22
            if floor:
                z = -depth + 0.001
                floor_half_width = w / 2 + a.margin + size
            else:
                stand_block("Stand", cx, cy, size, size)
                z = stand_z + 0.001
        elif a.hands == "sides":
            cols = 1 if a.hand_layout == "line" else a.columns
            pitch = min(1.07, (h - 1.3) / max(1, math.ceil(max_n / cols)))
            sw = cols * pitch + 0.18 + a.margin
            outer_w = w + 2 * sw
            cx = sign * (w + sw) / 2

            def draw_reserve(side=side, flip=flip, sw=sw):
                im = hand_panel(sw, h, "#f4deb2" if not screen else "#c6d5de")
                im = art.write(
                    im,
                    0,
                    (h / 2 - 0.55) * (-1 if side and not flip else 1),
                    ("先 手", "後 手")[side],
                    min(0.39, sw / 3),
                    stand_style["ink"] if stand_style else dark,
                    flip,
                )
                return im

            im = memo(
                ("reserve", sw, h, side, flip, screen, a.seed if stand_style else None),
                draw_reserve,
            )
            block("Reserve", cx, 0, 0, sw, h, depth, im, style=stand_style)
            area_w, area_h = cols * pitch, h - 1.3
            cx = sign * (w / 2 + a.margin + area_w / 2)
            cy = sign * (-h / 2 + 0.18 + area_h / 2)
        else:
            pitch = 1.09
            cols = int((w - 0.32) / pitch)
            capacity = max_n if a.counts == "individual" else 7
            rows = max(1, math.ceil(capacity / cols))
            if a.hand_layout == "line":
                rows = 1
            if a.hand_layout in ("fan", "messy"):
                rows = max(2, rows)
            if a.hand_layout == "columns":
                rows = max(1, math.ceil(capacity / a.columns))
            area_w, area_h = w - 0.4, rows * pitch
            if a.bar_material == "wood":
                bh = area_h + 0.24
                outer_h = h + 2 * (bh + a.margin)
                cx, cy = 0, -sign * (h / 2 + a.margin + bh / 2)
                stand_block("Wooden bar", cx, cy, w, bh)
                z = stand_z + 0.001
            else:
                bh = pitch * rows + 0.86 + a.margin
                outer_h = h + 2 * bh

                def draw_bar(side=side, flip=flip, bh=bh):
                    im = hand_panel(w, bh, dark)
                    im = art.write(
                        im,
                        -w / 2 + 1.5,
                        (-bh / 2 + 0.4) * (-1 if side and not flip else 1),
                        ("▲ 先手", "△ 後手")[side],
                        0.42,
                        stand_style["ink"] if stand_style else "#ccf3df",
                        flip,
                    )
                    im = art.write(
                        im,
                        w / 2 - 1.48,
                        (-bh / 2 + 0.4) * (-1 if side and not flip else 1),
                        ("04:37", "05:00")[side],
                        0.48,
                        stand_style["ink"] if stand_style else "white",
                        flip,
                    )
                    return im

                im = memo(
                    ("bar", w, bh, side, flip, a.seed if stand_style else None),
                    draw_bar,
                )
                block(
                    "Hand bar",
                    0,
                    -sign * (h + bh) / 2,
                    0,
                    w,
                    bh,
                    depth,
                    im,
                    style=stand_style,
                )
                cx, cy = 0, -sign * (h / 2 + a.margin + area_h / 2)
        for point in reserve.layout(a, hand, side, area_w, area_h):
            level = z
            stack = a.counts == "stack"
            for layer in range(point.count if stack else 1):
                rear = place(
                    shogi.Piece(point.kind, side),
                    None,
                    cx + point.x,
                    cy + point.y,
                    level,
                    point.angle,
                    1 if stack else point.count,
                    point.scale,
                    point.index,
                    layer,
                )
                level += rear
    frame_depth = 0.14 if not floor and a.board in ("sheet", "screen") else 0
    if frame_depth:
        block(
            "Frame",
            0,
            0,
            -depth,
            outer_w + 0.34,
            outer_h + 0.34,
            frame_depth,
            art.panel(1, 1, rim),
        )
    if a.mount == "wall":
        # Local Y is vertical, Z points into the room. Keep the grid in board coordinates.
        wall_z = -depth - 0.24
        plaster = memo(
            "plaster",
            lambda: grain(
                random.Random(1) if backend else rng,
                "fabric_pattern_05",
                (218, 213, 197),
                1536,
            ),
        )
        wall = mesh.box(
            "Backdrop",
            0,
            0,
            wall_z - 0.1,
            180,
            180,
            0.1,
            material(
                surface_image("background", (1024, 1024)) if background else plaster
            ),
            0,
            repeat=14,
        )
        finish(wall, background)
        walnut = material(
            memo(
                "walnut",
                lambda: grain(
                    random.Random(2) if backend else rng,
                    "lacquered_cherry_wood",
                    (112, 67, 41),
                    1024,
                ),
            )
        )
        rail_y = -outer_h / 2 - 1.55
        mesh.box(
            "Backdrop.trim", 0, rail_y, wall_z, 100, 0.36, 0.17, walnut, 0.035, repeat=8
        )
        mesh.box(
            "Backdrop.panel",
            0,
            rail_y - 10.18,
            wall_z,
            100,
            20,
            0.08,
            walnut,
            0,
            repeat=6,
        )
        # Support each separate slab, including the two hand stands.
        for obj in list(backend.objects if backend else bpy.context.scene.objects):
            if obj.name.split(".")[0] not in {
                "Grid",
                "Stand",
                "Wooden bar",
                "Reserve",
                "Hand bar",
            }:
                continue
            x, y, z = obj.location
            width, height, _ = obj.dimensions
            mesh.box(
                "Backing",
                x,
                y,
                wall_z,
                width - 0.12,
                height - 0.12,
                z - wall_z,
                walnut,
                0.02,
            )
        for x in (-w * 0.35, w * 0.35):
            y = outer_h / 2
            mesh.box("Bracket", x, y, wall_z, 0.34, 0.87, 0.07, walnut, 0.03)
            if backend:
                mesh.box(
                    "Screw",
                    x,
                    y + 0.25,
                    wall_z + 0.06,
                    0.14,
                    0.14,
                    0.04,
                    material(art.panel(1, 1, "#cfac68")),
                    0,
                )
            else:
                bpy.ops.mesh.primitive_cylinder_add(
                    vertices=32,
                    radius=0.074,
                    depth=0.04,
                    location=(x, y + 0.25, wall_z + 0.08),
                )
                bpy.context.object.data.materials.append(
                    material(art.panel(1, 1, "#cfac68"))
                )
            mesh.box(
                "Screw slot", x, y + 0.25, wall_z + 0.101, 0.1, 0.018, 0.006, walnut, 0
            )
        return labels, w, h, label_font
    if background:
        back = surface_image("background", (1024, 1024))
    elif screen:
        back = art.panel(1, 1, "#0d1823")
    elif a.board == "wood":
        back = memo("wood_table_001", lambda: Image.open(ASSETS / "wood_table_001.jpg"))
    else:
        back = memo(
            "fabric_pattern_05", lambda: Image.open(ASSETS / "fabric_pattern_05.jpg")
        )
    props = backend and getattr(a, "props_count", 0)
    if props:
        # The frame sits below the sheet. A table at the top of
        # the frame would swallow the recessed stands and their hand pieces.
        depth += frame_depth
    if indoor:
        from .indoor import add_walls, mat_tile

        if background["material"] == "fabric":
            back = mat_tile(back)
        add_walls(backend, a, -depth)
    table = mesh.box(
        "Backdrop",
        0,
        0,
        -depth - (0.08 if paper or floor or props else 0.31),
        180,
        180,
        0.08,
        material(back, screen and not floor and not props),
        0,
        repeat=7,
    )
    finish(table, background)
    if props:
        backend.scatter(a, -depth, floor_half_width)
    return labels, w, h, label_font


def camera(scene, a):
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Matrix, Vector

    cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = "ORTHO" if a.projection == "ortho" else "PERSP"
    if a.lens is not None:
        cam.data.lens = a.lens
    cam.rotation_euler = (math.radians(90 - a.elevation), 0, math.radians(a.azimuth))
    bpy.context.view_layer.update()
    direction = cam.rotation_euler.to_matrix() @ Vector((0, 0, 1))
    if a.mount == "wall":
        right = Vector((0, 1, 0)).cross(direction).normalized()
        cam.rotation_euler = (
            Matrix((right, direction.cross(right), direction)).transposed().to_euler()
        )
    bounds = [
        obj.matrix_world @ Vector(v)
        for obj in scene.objects
        if obj.type == "MESH" and not obj.name.startswith("Backdrop")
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
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = a.samples
    scene.cycles.seed = a.seed % 1000000
    scene.cycles.max_bounces = 3
    scene.cycles.use_denoising = a.renderer != "fast"
    if a.jobs > 1:
        scene.render.threads_mode = "FIXED"
        scene.render.threads = max(1, (os.cpu_count() or 1) // a.jobs)
    scene.render.resolution_percentage = 100
    scene.render.resolution_x, scene.render.resolution_y = a.width, a.height
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 96
    scene.render.filepath = str(tmp / "frame.jpg")
    labels, w, h, font = build(a, board, tmp)
    project = camera(scene, a)

    def top(obj):
        vs = obj.data.vertices
        return [project(obj.matrix_world @ v.co) for v in list(vs)[len(vs) // 2 :]]

    data = metadata(a, board, labels, w, h, font, project, top)
    scene.world = bpy.data.worlds.new("Ambient")
    scene.world.color = (0.43,) * 3
    light = bpy.data.lights.new("Window", "AREA")
    light.energy = 1250
    light.size = 7
    lamp = bpy.data.objects.new("Window", light)
    scene.collection.objects.link(lamp)
    lamp.location = window_position(a)
    lamp.rotation_euler = (-lamp.location).to_track_quat("-Z", "Y").to_euler()
    scene.view_settings.view_transform = "Standard"
    bpy.ops.render.render(write_still=True)
    (tmp / "frame.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )


def metadata(a, board, labels, w, h, font, project, top, paper=None):
    def surface(x, y):
        return project((x, y, paper.height(x, y) if paper else 0))

    grid = [[surface(i - X, Y - j * DY) for i in range(10)] for j in range(10)]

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
        k: v
        for k, v in vars(a).items()
        if k not in ("directory", "sfen", "font_file", "dry_run")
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
            surface(x * w / 2, y * h / 2)
            for x, y in [(-1, 1), (1, 1), (1, -1), (-1, -1)]
        ],
    }
    if paper:
        data["folding" if a.board == "wood" else "paper"] = dict(
            paper.params,
            projection_matrix=project.matrix,
            intersection_z=paper.intersection_z.tolist(),
        )
    return data
