"""Offscreen Metal renderer. The board, poses and labels come from scene.py."""

import ctypes as ct
import json
import math
import subprocess
import sys
import tempfile
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from functools import cache, lru_cache, wraps
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import shogi
from PIL import Image

from ..positions import DY
from .hands import KINDS
from .props import Prop, scatter
from .scene import build, metadata, window_position
from .validate import check_data

_METAL_LOCK = threading.RLock()


def _locked(fn):
    @wraps(fn)
    def guarded(*args, **kwargs):
        with _METAL_LOCK:
            return fn(*args, **kwargs)

    return guarded


def _compile_library():
    src = Path(__file__).with_name("raster.m")
    with tempfile.TemporaryDirectory() as d:
        dylib = Path(d) / "raster.dylib"
        subprocess.run(
            [
                "/usr/bin/clang",
                "-O3",
                "-fobjc-arc",
                "-dynamiclib",
                "-framework",
                "Foundation",
                "-framework",
                "Metal",
                src,
                "-o",
                dylib,
            ],
            check=True,
        )
        return ct.CDLL(str(dylib))


# Compile at module load so even the first in-memory frame needs no temporary files.
_NATIVE = _compile_library() if sys.platform == "darwin" else None


@_locked
@cache
def library():
    if _NATIVE is None:
        raise RuntimeError("Metal requires macOS, use --renderer fast on other systems")
    lib = _NATIVE
    ptr = ct.c_void_p
    lib.initialize.argtypes = [ct.c_char_p]
    lib.deviceInfo.argtypes = [ct.c_char_p, ct.c_int, ct.POINTER(ct.c_uint64)]
    lib.deviceInfo.restype = ct.c_int
    lib.upload.argtypes = [ct.c_int, ct.c_int, ct.c_char_p]
    lib.upload.restype = ptr
    lib.uploadVertices.argtypes = [ptr, ct.c_size_t]
    lib.uploadVertices.restype = ptr
    lib.dropResource.argtypes = [ptr]
    lib.dropResource.restype = None
    lib.draw.argtypes = (
        [ct.c_int] * 3
        + [ptr] * 5
        + [ct.c_size_t, ptr, ptr]
        + [ct.c_float, ct.c_float, ct.c_uint32, ct.c_float, ct.c_float]
    )
    if lib.initialize(Path(__file__).with_name("raster.metal").read_bytes()):
        raise RuntimeError("Metal initialization failed")
    return lib


@_locked
def device_info() -> dict:
    lib = library()
    name = ct.create_string_buffer(256)
    size = ct.c_uint64()
    if lib.deviceInfo(name, len(name), ct.byref(size)):
        raise RuntimeError("Metal device unavailable")
    return {
        "device_name": name.value.decode("utf-8"),
        "recommended_max_working_set_bytes": size.value,
    }


@_locked
def texture(im):
    if not hasattr(im, "_metal_handle"):
        lib = library()
        handle = lib.upload(*im.size, im.convert("RGBA").tobytes())
        if not handle:
            raise MemoryError("Metal texture allocation failed")
        im._metal_handle = handle
        release = weakref.finalize(im, lib.dropResource, handle)
        release.atexit = False
    return im._metal_handle


@dataclass
class GPUAsset:
    vertices: int
    texture: int


@lru_cache(maxsize=192)
def _upload_asset(asset):
    # Called under draw's lock. Only retain the two GPU resources, not the
    # decoded pixels or a second copy of the vertex buffer.
    lib = library()
    vertices = np.fromfile(asset.mesh, dtype="<f4")
    if vertices.size != asset.n_verts * 8 or not np.isfinite(vertices).all():
        raise ValueError(f"Invalid vertex buffer: {asset.mesh}")
    positions = vertices.reshape(-1, 8)[:, :3]
    x, y, z = asset.extent
    if (
        np.any(np.abs(positions[:, :2]) > np.array([x, y]) / 2 + 0.00005)
        or abs(positions[:, 2].min()) > 0.0001
        or positions[:, 2].max() > z + 0.0001
    ):
        raise ValueError(f"Mesh outside manifest bounds: {asset.mesh}")
    with Image.open(asset.texture) as im:
        tex = lib.upload(*im.size, im.convert("RGBA").tobytes())
    if not tex:
        raise MemoryError("Metal prop texture allocation failed")
    resource = GPUAsset(0, tex)
    weakref.finalize(resource, lib.dropResource, tex).atexit = False
    resource.vertices = lib.uploadVertices(vertices.ctypes.data, vertices.nbytes)
    if not resource.vertices:
        raise MemoryError("Metal vertex allocation failed")
    weakref.finalize(resource, lib.dropResource, resource.vertices).atexit = False
    return resource


class Mesh:
    def __init__(self, name, xy, heights, mat, repeat):
        self.name = name
        self.location = (0, 0, 0)
        self.dimensions = (-2 * xy[0][0], -2 * xy[0][1], max(heights))
        self.rotation_euler = SimpleNamespace(z=0)
        self.image, self.flat = mat
        self.repeat = repeat
        self.vertices = [(x, y, z) for (x, y), z in zip(xy, heights, strict=True)]
        self.tip = heights[3]
        self.paper = None
        self.tilt = None
        self.gloss = -1

    def world(self, points):
        x, y, z = self.location
        u, v = math.cos(self.rotation_euler.z), math.sin(self.rotation_euler.z)
        if self.tilt is not None:
            return [
                self.location + self.tilt @ (u * i - v * j, v * i + u * j, k)
                for i, j, k in points
            ]
        return [(x + u * i - v * j, y + v * i + u * j, z + k) for i, j, k in points]

    def bounds(self):
        w, h, d = self.dimensions
        if self.paper is not None:
            d += float(self.paper.z.max() - self.paper.z.min())
        return self.world(
            [
                (i * w, j * h, k * d)
                for i in (-0.5, 0.5)
                for j in (-0.5, 0.5)
                for k in (0, 1)
            ]
        )

    def instance(self):
        return (
            *self.location,
            self.rotation_euler.z,
            *self.dimensions,
            self.tip,
            len(self.vertices),
            self.flat,
            self.object_id,
            self.repeat,
            *(self.tilt[:2, 2] if self.tilt is not None else (0, 0)),
            self.gloss,
            len(self.paper.x) if self.paper else 0,
        )


class Geometry:
    def __init__(self):
        self.objects = []
        self.props = []
        self.view = None

    def scatter(self, a, table_z, floor_half_width):
        self.table_z = table_z
        corners = _framing_corners(self.objects)
        self.view = _camera_from_corners(a, corners)
        # Include rotated tags, tilted pieces and even unused floor hand slots.
        w, h = np.abs(corners[:, :2]).max(axis=0)
        self.protected = [max(floor_half_width, float(w)) + 0.16, float(h) + 0.16]
        self.props = scatter(
            a, len(self.objects) + 1, self.protected, table_z, self.view[0]
        )
        self.objects.extend(self.props)

    def prism(self, name, xy, heights, mat, bevel, repeat=1):
        obj = Mesh(name, xy, heights, mat, repeat)
        self.objects.append(obj)
        obj.object_id = len(self.objects)
        return obj

    def box(self, name, x, y, z, w, h, d, mat, bevel, repeat=1):
        xy = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
        obj = self.prism(name, xy, [d] * 4, mat, bevel, repeat)
        obj.location = (x, y, z)
        return obj

    # Keep the PIL image and its associated Metal texture alive together.
    surfaces: ClassVar = OrderedDict()
    faces: ClassVar = OrderedDict()

    @_locked
    def memo(self, key, create):
        # Keep the small glyphs separate so a change of font cannot evict
        # all the full-size boards and backgrounds.
        small = isinstance(key, tuple) and key[0] in ("piece", "tag", "font")
        images, limit = (self.faces, 768) if small else (self.surfaces, 32)
        if key not in images:
            if len(images) >= limit:
                images.popitem(last=False)
            images[key] = create()
        images.move_to_end(key)
        return images[key]


def _framing_corners(objects):
    return np.array(
        [
            p
            for obj in objects
            if not obj.name.startswith("Backdrop") and not isinstance(obj, Prop)
            for p in obj.bounds()
        ]
    )


def camera(a, objects):
    return _camera_from_corners(a, _framing_corners(objects))


def _camera_from_corners(a, corners):
    az, el = map(math.radians, (a.azimuth, a.elevation))
    axis = np.array(
        [math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)]
    )
    wall = a.mount == "wall"
    right = (
        np.cross([0, 1, 0], axis) if wall else np.array([math.cos(az), math.sin(az), 0])
    )
    right /= np.linalg.norm(right)
    up = np.cross(axis, right)
    basis = np.stack([right, up, axis])
    corners = corners @ basis.T
    half = np.array([a.width, a.height]) * 0.5
    ortho = a.projection == "ortho"
    # Blender AUTO fits the longer image dimension to a 36 mm sensor.
    scale = max(half) * (2 if ortho else a.lens / 18)
    extent = np.abs(corners[:, :2]) * scale / (half * (1 - 2 * a.padding))
    size = np.max(extent if ortho else extent + corners[:, 2, None])
    size = math.ceil(size * 2**25 / 10000) * 10000 / 2**25
    distance = 40 if ortho else size
    focal = scale / size if ortho else scale
    light = window_position(a)
    uniforms = np.array(
        [*right, focal / half[0], *up, focal / half[1], *axis, distance, *light, ortho],
        np.float32,
    )

    def project(p):
        x, y, z = basis @ p
        f = focal if ortho else focal / (distance - z)
        return [round(float(half[0] + x * f), 4), round(float(half[1] - y * f), 4)]

    # Store the exact 3D-to-pixel mapping for independent checks of nonplanar labels.
    if a.board == "paper" or getattr(a, "fold_deg", 0):
        divisor = np.array([0, 0, 0, 1]) if ortho else np.r_[-axis, distance]
        project.matrix = np.stack(
            (
                np.r_[right * focal, 0] + half[0] * divisor,
                np.r_[-up * focal, 0] + half[1] * divisor,
                divisor,
            )
        ).tolist()
    return uniforms, project


def lens_parameters(a, uniforms, board_width, paper=None):
    # Camera looks down -axis. Depth, including the focus plane, is axial.
    pitch = a.board_width_mm / board_width
    distance = float(uniforms[11])
    if a.focus_mm is None:
        file, rank = a.focus_square
        x, y = 5 - int(file), (ord("e") - ord(rank)) * DY
        focus = (distance - float(uniforms[8]) * x - float(uniforms[9]) * y) * pitch
        if paper:
            focus -= float(uniforms[10]) * paper.height(x, y) * pitch
    else:
        focus = a.focus_mm
    f = a.focal_mm
    if focus <= f:
        raise ValueError("focus distance must exceed the actual focal length")
    # Diameter = scale * abs(1 - focus_depth / pixel_depth).
    scale = f * f / (a.f_stop * (focus - f)) * max(a.width, a.height) / a.sensor_mm
    return {
        "focus_mm": focus,
        "center_mm": distance * pitch,
        "mm_per_unit": pitch,
        "focus_depth": focus / pitch,
        "coc_scale_px": scale,
    }


@_locked
def draw(a, objects, uniforms, optics=None, *, passes=None):
    need_aux = a.passes if passes is None else passes
    lib = library()
    handles = ct.c_void_p * len(objects)
    images, buffers = handles(), handles()
    resources = []  # Keep all handles alive through command completion, even on eviction.
    for i, obj in enumerate(objects):
        if isinstance(obj, Prop):
            asset = _upload_asset(obj.asset)
            resources.append(asset)
            images[i], buffers[i] = asset.texture, asset.vertices
        else:
            images[i] = texture(obj.image)
    instances = np.array([o.instance() for o in objects], dtype=np.float32)
    sheet = next((o.paper.vertices() for o in objects if o.paper), None)
    pixels = np.empty((a.height, a.width, 4), np.uint8)
    aux = np.empty((a.height, a.width, 2), np.float32) if need_aux else None
    if lib.draw(
        a.width,
        a.height,
        len(objects),
        uniforms.ctypes.data,
        instances.ctypes.data,
        images,
        buffers,
        sheet.ctypes.data if sheet is not None else None,
        sheet.nbytes if sheet is not None else 0,
        pixels.ctypes.data,
        aux.ctypes.data if need_aux else None,
        a.reflection,
        a.sensor_noise,
        a.seed,
        optics["focus_depth"] if optics else 0.0,
        optics["coc_scale_px"] if optics else 0.0,
    ):
        raise RuntimeError("Metal rendering failed")
    return pixels, aux


@dataclass
class RenderedFrame:
    rgb: np.ndarray
    metadata: dict
    targets: dict
    passes: dict[str, np.ndarray] | None


_HAND_ORDER = tuple(shogi.Piece(k, shogi.BLACK).symbol() for k in KINDS)
_SQUARE_INDEX = {name: i for i, name in enumerate(shogi.SQUARE_NAMES)}


def extract_targets(data, *, tag_visibility=None, visibility_computed=False) -> dict:
    """Index board targets by USI square and count logical pieces in each hand."""
    tags = tag_visibility or {}
    symbols = ["."] * 81
    owners = np.full(81, -1, np.int8)
    kinds = np.zeros(81, np.int8)
    polys = np.full((81, 5, 2), np.nan, np.float32)
    centers = np.full((81, 2), np.nan, np.float32)
    inside = np.zeros(81, bool)
    pixels = np.full(81, -1, np.int32)
    fractions = np.full(81, np.nan, np.float32)
    counts = np.zeros((2, len(KINDS)), np.int32)
    visible_counts = np.zeros_like(counts)
    side_inside = np.ones(2, bool)
    side_visible = np.ones(2, bool)
    pieces = []
    for row in data["pieces"]:
        square = row["square"]
        symbol = row["symbol"]
        owner = "bw".index(row["owner"])
        kind = shogi.Piece.from_symbol(symbol).piece_type
        top = np.asarray(row["top"], np.float32)
        center = top.mean(axis=0)
        in_frame = bool(row["inside_frame"])
        n = int(row["count"])
        tag_id = row.get("tag_id")
        top_px = row["visible_top_pixels"] if visibility_computed else -1
        top_frac = row["visible_top_fraction"] if visibility_computed else np.nan
        tag_px, tag_frac = tags.get(tag_id, (-1, np.nan))
        pieces.append(
            {
                "square": square,
                "owner": row["owner"],
                "owner_id": owner,
                "symbol": symbol,
                "piece_type": kind,
                "text": row["text"],
                "count": n,
                "top": top,
                "center": center,
                "inside_frame": in_frame,
                "has_tag": "tag" in row,
                "tag": np.asarray(row["tag"], np.float32) if "tag" in row else None,
                "tag_angle_deg": row.get("tag_angle_deg"),
                "slot": row.get("slot"),
                "angle_deg": row.get("angle_deg"),
                "layer": row.get("layer"),
                "base_z": row.get("base_z"),
                "object_id": row.get("object_id"),
                "tag_id": tag_id,
                "visible_top_pixels": top_px,
                "visible_top_fraction": top_frac,
                "visible_tag_pixels": tag_px,
                "visible_tag_fraction": tag_frac,
            }
        )
        if square is not None:
            i = _SQUARE_INDEX[square]
            symbols[i], owners[i], kinds[i] = symbol, owner, kind
            polys[i], centers[i], inside[i] = top, center, in_frame
            pixels[i], fractions[i] = top_px, top_frac
        else:
            j = KINDS.index(kind)
            counts[owner, j] += n
            side_inside[owner] &= in_frame
            if in_frame and (not visibility_computed or top_px > 0):
                visible_counts[owner, j] += n
            else:
                side_visible[owner] = False

    return {
        "sfen": data["sfen"],
        "seed": data["seed"],
        "width": data["width"],
        "height": data["height"],
        "intersections": np.asarray(data["intersections"], np.float32),
        "grid": np.asarray(data["grid"], np.float32),
        "board_quad": np.asarray(data["board"], np.float32),
        "board_symbols": symbols,
        "board_owner": owners,
        "board_piece_type": kinds,
        "board_top_polys": polys,
        "board_top_centers": centers,
        "board_inside_frame": inside,
        "board_visible_top_pixels": pixels,
        "board_visible_top_fraction": fractions,
        "pieces": pieces,
        "hand_order": _HAND_ORDER,
        "hand_counts": counts,
        "hand_visible_counts": visible_counts,
        "hand_side_inside_frame": side_inside,
        "hand_side_visible": side_visible,
        "visibility_computed": bool(visibility_computed),
    }


def _visibility(counts, object_id, polygon):
    pixels = int(counts[object_id])
    # Matrix multiplication keeps the shoelace sums in the original NumPy 1.26
    # accumulation order on Apple Silicon. Vector dot products differ in NumPy 2.
    xy = np.asarray(polygon)
    products = xy.T @ np.roll(xy, 1, axis=0)
    area = abs(products[0, 1] - products[1, 0]) / 2
    return pixels, min(1.0, pixels / max(area, 1e-6))


def _passes(signed, depth, optics):
    result = {"object_id": np.abs(signed), "top": signed > 0, "depth": depth}
    if optics:
        ratio = np.divide(
            optics["focus_depth"], depth, out=np.zeros_like(depth), where=depth > 0
        )
        result["coc_px"] = optics["coc_scale_px"] * np.abs(1 - ratio)
    return result


def render_memory(
    a, board, *, compute_visibility=None, return_passes=None, validate=False
) -> RenderedFrame:
    want_passes = bool(a.passes) if return_passes is None else bool(return_passes)
    want_vis = (
        bool(a.passes) if compute_visibility is None else bool(compute_visibility)
    ) or want_passes
    geo = Geometry()
    labels, w, h, font = build(a, board, tmp=None, backend=geo)
    uniforms, project = geo.view or camera(a, geo.objects)

    def top(obj):
        return [project(p) for p in obj.world(obj.vertices)]

    paper = next((o.paper for o in geo.objects if o.paper), None)
    data = metadata(a, board, labels, w, h, font, project, top, paper)
    if geo.props:
        data["props"] = [p.metadata() for p in geo.props]
        data["protected_half_extent"] = geo.protected
        data["table_z"] = geo.table_z
    # Match JSON's array representation of Pillow's (family, style) pair.
    if isinstance(font, tuple):
        data["style"]["typeface"] = list(font)
    optics = lens_parameters(a, uniforms, w, paper) if a.dof else None
    if optics:
        data["optics"] = optics
    pixels, aux = draw(a, geo.objects, uniforms, optics, passes=want_vis)
    rgb = np.ascontiguousarray(pixels[:, :, :3])
    del pixels
    passes = None
    tag_visibility = {}
    if want_vis:
        signed = aux[:, :, 0].astype(np.int16)
        if want_passes:
            passes = _passes(signed, aux[:, :, 1].copy(), optics)
        del aux
        counts = np.bincount(signed.clip(min=0).ravel(), minlength=len(geo.objects) + 1)
        del signed
        data["objects"] = {str(o.object_id): o.name for o in geo.objects}
        for row, obj, badge in labels:
            row["object_id"] = obj.object_id
            if badge:
                row["tag_id"] = badge.object_id
                tag_visibility[badge.object_id] = _visibility(
                    counts, badge.object_id, row["tag"]
                )
            row["visible_top_pixels"], row["visible_top_fraction"] = _visibility(
                counts, obj.object_id, row["top"]
            )
    if validate:
        check_data(data, image_size=(a.width, a.height))
    targets = extract_targets(
        data, tag_visibility=tag_visibility, visibility_computed=want_vis
    )
    return RenderedFrame(rgb=rgb, metadata=data, targets=targets, passes=passes)


def render(a, board, tmp):
    frame = render_memory(
        a, board, compute_visibility=a.passes, return_passes=a.passes, validate=False
    )
    Image.fromarray(frame.rgb, "RGB").save(tmp / "frame.jpg", quality=96, subsampling=0)
    if frame.passes is not None:
        np.savez(tmp / "frame.npz", **frame.passes)
    (tmp / "frame.json").write_text(
        json.dumps(frame.metadata, ensure_ascii=False) + "\n"
    )
