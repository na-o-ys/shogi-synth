"""Keep position sampling independent of scene generation and Blender."""

import os
import random
import subprocess
from itertools import islice
from pathlib import Path

from ..positions import position


def suisho_batch(requests):
    # The demo and coach share the frozen evaluator. Load its weights once per batch
    # in the coach environment, without importing its native dependencies into bpy.
    root = Path(
        os.environ.get("SHOGI_SFEN_ROOT", Path(__file__).resolve().parents[3])
    ).resolve()
    coach = Path(
        os.environ.get("SHOGI_COACH_ROOT", root.parent / "shogi-coach")
    ).resolve()
    python = coach / ".venv/bin/python"
    demo = root / "demo"
    if not python.is_file() or not (demo / "suisho.py").is_file():
        raise FileNotFoundError(
            f"Suisho needs {python} and {demo / 'suisho.py'} (set SHOGI_COACH_ROOT and SHOGI_SFEN_ROOT)"
        )
    result = subprocess.run(
        [python, Path(__file__).with_name("suisho_worker.py")],
        cwd=coach,
        env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (demo, coach)))),
        input="".join(f"{seed} {plies}\n" for seed, plies in requests),
        text=True,
        check=True,
        stdout=subprocess.PIPE,
    )
    return result.stdout.splitlines()


def boards(args, mode):
    if mode != "suisho":
        for a in args:
            yield a, position(random.Random(a.position_seed), a.sfen, a.plies)
        return
    while batch := list(islice(args, 128)):
        requests = list(dict.fromkeys((a.position_seed, a.plies) for a in batch))
        results = dict(zip(requests, suisho_batch(requests), strict=True))
        for a in batch:
            sfen = results[a.position_seed, a.plies]
            if not sfen:
                raise ValueError("Empty Suisho position")
            yield a, position(None, sfen)
