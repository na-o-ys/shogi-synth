"""Offscreen Metal renderer. The board, poses and labels come from scene.py."""

import ctypes as ct
import json
import math
import subprocess
import sys
import tempfile
import weakref
from collections import OrderedDict
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
from PIL import Image

from ..positions import DY
from .scene import build, metadata, window_position


@cache
def library():
    if sys.platform != "darwin":
        raise RuntimeError("Metal requires macOS, use --renderer fast on other systems")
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
        lib = ct.CDLL(str(dylib))
    ptr = ct.c_void_p
    lib.initialize.argtypes = [ct.c_char_p]
    lib.upload.argtypes = [ct.c_int, ct.c_int, ct.c_char_p]
    lib.upload.restype = ptr
    lib.dropTexture.argtypes = [ptr]
    lib.dropTexture.restype = None
    lib.draw.argtypes = (
        [ct.c_int] * 3
        + [ptr] * 5
        + [ct.c_float, ct.c_float, ct.c_uint32, ct.c_float, ct.c_float]
    )
    if lib.initialize(src.with_suffix(".metal").read_bytes()):
        raise RuntimeError("Metal initialization failed")
    return lib


def texture(im):
    if not hasattr(im, "_metal_handle"):
        lib = library()
        handle = lib.upload(*im.size, im.convert("RGBA").tobytes())
        if not handle:
            raise MemoryError("Metal texture allocation failed")
        im._metal_handle = handle
        release = weakref.finalize(im, lib.dropTexture, handle)
        release.atexit = False
    return im._metal_handle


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

    def world(self, points):
        x, y, z = self.location
        u, v = math.cos(self.rotation_euler.z), math.sin(self.rotation_euler.z)
        return [(x + u * i - v * j, y + v * i + u * j, z + k) for i, j, k in points]

    def bounds(self):
        w, h, d = self.dimensions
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
        )


class Geometry:
    def __init__(self):
        self.objects = []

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


def camera(a, objects):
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
    corners = (
        np.array(
            [
                p
                for obj in objects
                if not obj.name.startswith("Backdrop")
                for p in obj.bounds()
            ]
        )
        @ basis.T
    )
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

    return uniforms, project


def lens_parameters(a, uniforms, board_width):
    # Camera looks down -axis. Depth, including the focus plane, is axial.
    pitch = a.board_width_mm / board_width
    distance = float(uniforms[11])
    if a.focus_mm is None:
        file, rank = a.focus_square
        focus = (
            distance
            - float(uniforms[8]) * (5 - int(file))
            - float(uniforms[9]) * (ord("e") - ord(rank)) * DY
        ) * pitch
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


def draw(a, objects, uniforms, optics=None):
    lib = library()
    images = (ct.c_void_p * len(objects))(*(texture(o.image) for o in objects))
    instances = np.array([o.instance() for o in objects], dtype=np.float32)
    pixels = np.empty((a.height, a.width, 4), np.uint8)
    aux = np.empty((a.height, a.width, 2), np.float32) if a.passes else None
    if lib.draw(
        a.width,
        a.height,
        len(objects),
        uniforms.ctypes.data,
        instances.ctypes.data,
        images,
        pixels.ctypes.data,
        aux.ctypes.data if a.passes else None,
        a.reflection,
        a.sensor_noise,
        a.seed,
        optics["focus_depth"] if optics else 0.0,
        optics["coc_scale_px"] if optics else 0.0,
    ):
        raise RuntimeError("Metal rendering failed")
    return pixels, aux


def render(a, board, tmp):
    geo = Geometry()
    labels, w, h, font = build(a, board, tmp, geo)
    uniforms, project = camera(a, geo.objects)

    def top(obj):
        return [project(p) for p in obj.world(obj.vertices)]

    data = metadata(a, board, labels, w, h, font, project, top)
    optics = lens_parameters(a, uniforms, w) if a.dof else None
    if optics:
        data["optics"] = optics
    pixels, aux = draw(a, geo.objects, uniforms, optics)
    Image.frombuffer("RGBX", (a.width, a.height), pixels, "raw", "RGBX", 0, 1).save(
        tmp / "frame.jpg", quality=96, subsampling=0
    )
    if aux is not None:
        signed = aux[:, :, 0].astype(np.int16)
        ids = np.abs(signed)
        depth = aux[:, :, 1]
        passes = {"object_id": ids, "top": signed > 0, "depth": depth}
        if optics:
            ratio = np.divide(
                optics["focus_depth"], depth, out=np.zeros_like(depth), where=depth > 0
            )
            passes["coc_px"] = optics["coc_scale_px"] * np.abs(1 - ratio)
        np.savez(tmp / "frame.npz", **passes)
        data["objects"] = {o.object_id: o.name for o in geo.objects}
        counts = np.bincount(signed.clip(min=0).ravel(), minlength=len(geo.objects) + 1)
        for row, obj, badge in labels:
            row["object_id"] = obj.object_id
            if badge:
                row["tag_id"] = badge.object_id
            row["visible_top_pixels"] = int(counts[obj.object_id])
            poly = np.array(row["top"])
            x, y = poly.T
            area = abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) / 2
            row["visible_top_fraction"] = min(
                1.0, row["visible_top_pixels"] / max(area, 1e-6)
            )
    (tmp / "frame.json").write_text(json.dumps(data, ensure_ascii=False) + "\n")
