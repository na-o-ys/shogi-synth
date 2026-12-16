"""Validated v2 settings, in-memory Metal frames and reproducibility metadata."""

import argparse
import hashlib
import subprocess
from pathlib import Path

from . import cli
from .art import resolve_font_path
from .metal import RenderedFrame, device_info, render_memory
from .positions import SuishoSession, boards_batch, suisho_paths


def build_cli_argv(
    seed, *, preset="random", renderer="metal", position="suisho", overrides=None
) -> list[str]:
    """Return CLI flags, leaving the output directory or mode to the caller."""
    options = {
        "seed": seed,
        "preset": preset,
        "renderer": renderer,
        "position": position,
    }
    options.update({k.replace("_", "-"): v for k, v in (overrides or {}).items()})
    if options.get("sfen") is not None:
        # The CLI infers position=sfen and rejects an explicit sampler alongside it.
        options.pop("position")
    argv = []
    for name, value in options.items():
        if value is None:
            continue
        if name == "props-count" and isinstance(value, (tuple, list)):
            value = "..".join(map(str, value))
        if (
            name in ("coordinates", "dof") or name.startswith("randomize-")
        ) and isinstance(value, bool):
            argv.append(f"--{name}" if value else f"--no-{name}")
        elif name in (
            "double",
            "tag-one",
            "passes",
            "dry-run",
            "sfen-only",
        ) and isinstance(value, bool):
            if value:
                argv.append(f"--{name}")
        else:
            argv.extend([f"--{name}", str(value)])
    return argv


def make_settings(
    seed, *, preset="random", renderer="metal", position="suisho", overrides=None
) -> argparse.Namespace:
    argv = build_cli_argv(
        seed, preset=preset, renderer=renderer, position=position, overrides=overrides
    )
    args = cli.parse([".", *argv])
    settings = cli.resolve(args, args.seed)
    settings.directory = None
    return settings


def render_settings(
    settings, board, *, compute_visibility=True, return_passes=False, validate=True
) -> RenderedFrame:
    if settings.renderer != "metal":
        raise ValueError("In-memory rendering requires --renderer metal")
    return render_memory(
        settings,
        board,
        compute_visibility=compute_visibility,
        return_passes=return_passes,
        validate=validate,
    )


def render_batch(
    settings_list,
    *,
    boards=None,
    session=None,
    compute_visibility=True,
    return_passes=False,
    validate=True,
) -> list[RenderedFrame]:
    """Render in input order, optionally bypassing all sampling with explicit boards."""
    if boards is None:
        pairs = boards_batch(settings_list, session=session)
    else:
        pairs = zip(settings_list, boards, strict=True)
    return [
        render_settings(
            settings,
            board,
            compute_visibility=compute_visibility,
            return_passes=return_passes,
            validate=validate,
        )
        for settings, board in pairs
    ]


class OnlineMetalRenderer:
    """Reuse one Suisho evaluator across batches. Create one per spawned worker."""

    def __init__(self):
        self.session = SuishoSession()

    def close(self):
        self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def render_one(
        self,
        settings,
        *,
        board=None,
        compute_visibility=True,
        return_passes=False,
        validate=True,
    ) -> RenderedFrame:
        if board is None:
            [(_, board)] = boards_batch([settings], session=self.session)
        return render_settings(
            settings,
            board,
            compute_visibility=compute_visibility,
            return_passes=return_passes,
            validate=validate,
        )

    def render_batch(
        self,
        settings_list,
        *,
        compute_visibility=True,
        return_passes=False,
        validate=True,
    ) -> list[RenderedFrame]:
        return render_batch(
            settings_list,
            session=self.session,
            compute_visibility=compute_visibility,
            return_passes=return_passes,
            validate=validate,
        )


def _sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _file_info(path):
    return {"path": str(path), "sha256": _sha256(path)}


def synth_provenance(*, font_names=(), font_files=()) -> dict:
    """Record actual source and input bytes, including uncommitted changes."""
    package = Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(package), *args], text=True)

    root = Path(git("rev-parse", "--show-toplevel").strip())
    status = git(
        "status", "--porcelain=v1", "--no-renames", "--untracked-files=all", "-z"
    )
    dirty = [entry[3:] for entry in status.split("\0") if entry]
    sources = [
        *package.rglob("*.py"),
        package / "v2/raster.m",
        package / "v2/raster.metal",
        root / "pyproject.toml",
        root / "uv.lock",
    ]
    assets = package / "assets"
    bundled = [
        *assets.glob("*.ttf"),
        *assets.glob("*.jpg"),
        *assets.glob("pieces/*.png"),
        assets / "pieces/sizes.json",
    ]

    def hashes(files):
        return {str(path.relative_to(root)): _sha256(path) for path in sorted(files)}

    fonts = {}
    for name in font_names:
        path = resolve_font_path(name)
        if path is not None:
            fonts[name] = _file_info(path.resolve())
    for file in font_files:
        path = resolve_font_path("custom", file).resolve()
        fonts[str(file)] = _file_info(path)
    suisho = suisho_paths()
    return {
        "git_root": str(root),
        "git_sha": git("rev-parse", "HEAD").strip(),
        "git_dirty": bool(dirty),
        "git_dirty_files": dirty,
        "source_sha256": hashes(sources),
        "asset_sha256": hashes(bundled),
        "fonts": fonts,
        "suisho": {
            key: _file_info(suisho[key])
            for key in (
                "demo_suisho",
                "worker",
                "extractor",
                "nnue_cpp",
                "weights",
                "release_meta",
            )
        },
        "metal": device_info(),
        "clang_version": subprocess.check_output(
            ["/usr/bin/clang", "--version"], text=True
        ).strip(),
    }
