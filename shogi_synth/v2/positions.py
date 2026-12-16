"""Keep position sampling independent of scene generation and Blender."""

import atexit
import os
import random
import subprocess
import threading
import weakref
from argparse import Namespace
from collections import deque
from collections.abc import Sequence
from itertools import islice
from pathlib import Path

import shogi

from ..positions import position


def suisho_paths() -> dict[str, Path]:
    root = Path(
        os.environ.get("SHOGI_SFEN_ROOT", Path(__file__).resolve().parents[3])
    ).resolve()
    coach = Path(
        os.environ.get("SHOGI_COACH_ROOT", root.parent / "shogi-coach")
    ).resolve()
    study = coach / "eval_study"
    return {
        "shogi_sfen_root": root,
        "shogi_coach_root": coach,
        # Preserve the venv's interpreter path even if python is a symlink.
        "coach_python": coach / ".venv/bin/python",
        "demo_suisho": root / "demo/suisho.py",
        "worker": Path(__file__).resolve().with_name("suisho_worker.py"),
        "extractor": study / "e5/extractor.py",
        "nnue_cpp": study / "e5/nnue_extract.cpp",
        "weights": study / "engine/eval/nn.bin",
        "release_meta": study / "engine/suisho5-release.json",
    }


def _worker_command():
    paths = suisho_paths()
    python, demo = paths["coach_python"], paths["demo_suisho"]
    if not python.is_file() or not demo.is_file():
        raise FileNotFoundError(
            f"Suisho needs {python} and {demo} (set SHOGI_COACH_ROOT and SHOGI_SFEN_ROOT)"
        )
    coach = paths["shogi_coach_root"]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(map(str, (demo.parent, coach))),
        PYTHONDONTWRITEBYTECODE="1",
    )
    return [str(python), str(paths["worker"])], coach, env


def suisho_batch(requests):
    # One isolated evaluator per CLI batch.
    command, coach, env = _worker_command()
    result = subprocess.run(
        command,
        cwd=coach,
        env=env,
        input="".join(f"{seed} {plies}\n" for seed, plies in requests),
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    )
    return result.stdout.splitlines()


_sessions = weakref.WeakSet()


@atexit.register
def _close_sessions():
    for session in list(_sessions):
        session.close()


class SuishoSession:
    """Serialize request/response pairs through one lazily started evaluator."""

    def __init__(self):
        self._lock = threading.Lock()
        self._process = None
        _sessions.add(self)

    def _start(self):
        command, coach, env = _worker_command()
        self._process = subprocess.Popen(
            command,
            cwd=coach,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        # Drain diagnostics concurrently so a full stderr pipe cannot stall stdout.
        # The thread holds no reference to the session itself.
        self._errors = deque(maxlen=64)
        self._reader = threading.Thread(
            target=self._errors.extend, args=(self._process.stderr,), daemon=True
        )
        self._reader.start()

    def generate_batch(
        self, requests: Sequence[tuple[int, int]], *, chunk_size: int = 256
    ) -> list[str]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        size = min(256, chunk_size)
        keys = [(int(seed), int(plies)) for seed, plies in requests]
        unique = list(dict.fromkeys(keys))
        if not unique:
            return []
        results = {}
        with self._lock:
            if self._process is None:
                self._start()
            proc = self._process
            try:
                for start in range(0, len(unique), size):
                    chunk = unique[start : start + size]
                    proc.stdin.write("".join(f"{s} {p}\n" for s, p in chunk))
                    proc.stdin.flush()
                    for key in chunk:
                        line = proc.stdout.readline().strip()
                        if not line:
                            raise EOFError(f"missing SFEN for {key}")
                        results[key] = line
            except (EOFError, OSError, UnicodeError) as exc:
                proc.kill()
                self._stop()
                detail = "".join(self._errors).strip()
                raise RuntimeError(f"Suisho worker failed ({exc}): {detail}") from exc
            except BaseException:
                # An interrupted exchange cannot be resumed without shifting replies.
                proc.kill()
                self._stop()
                raise
        return [results[key] for key in keys]

    def _stop(self):
        proc = self._process
        if proc is None:
            return
        self._process = None
        try:
            proc.stdin.close()
        except BrokenPipeError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        self._reader.join()
        proc.stdout.close()
        proc.stderr.close()

    def close(self):
        with self._lock:
            self._stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()


def boards_batch(
    settings_list, mode=None, *, session=None
) -> list[tuple[Namespace, shogi.Board]]:
    """Resolve mixed position sources, returning a separate board for every frame."""
    settings = list(settings_list)
    requests = list(
        dict.fromkeys(
            (a.position_seed, a.plies)
            for a in settings
            if (mode or a.position) == "suisho"
        )
    )
    results = {}
    if requests:
        generate = session.generate_batch if session is not None else suisho_batch
        results = dict(zip(requests, generate(requests), strict=True))
    pairs = []
    for a in settings:
        source = mode or a.position
        if source == "suisho":
            sfen = results[a.position_seed, a.plies]
            if not sfen:
                raise ValueError("Empty Suisho position")
            board = position(None, sfen)
        elif source in ("legacy", "sfen"):
            board = position(random.Random(a.position_seed), a.sfen, a.plies)
        else:
            raise ValueError(f"Unknown position source: {source}")
        pairs.append((a, board))
    return pairs


def boards(args, mode):
    if mode != "suisho":
        for a in args:
            yield a, position(random.Random(a.position_seed), a.sfen, a.plies)
        return
    args = iter(args)
    while batch := list(islice(args, 128)):
        yield from boards_batch(batch, mode)
