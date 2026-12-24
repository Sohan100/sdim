"""
The detector rows of the decoding cells, drawn by Stim, so that every tool decodes the same shots.

A cell of one shot goes through `POOL` rows, one a call. Where Stim cannot draw them, at q > 2 or
without Stim, `saved_rows` keeps the rows the first run drew, so that every later run of any version
decodes the same ones.
"""

from __future__ import annotations

import hashlib
import itertools
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# The rows a cell of one shot goes through.
POOL = 1024


def stim_rows(ir, batch: int, seed: int):
    """Detector rows (shots, detectors) as uint8, or None without Stim or for q > 2."""
    if ir.d != 2:
        return None
    try:
        import stim
    except ImportError:
        return None
    from circuits import to_stim_text

    dem = stim.Circuit(to_stim_text(ir)).detector_error_model()
    rows = dem.compile_sampler(seed=seed).sample(POOL if batch == 1 else batch)[0]
    return rows.astype("uint8")


def rows_file(spec, batch: int, seed: int) -> Path:
    """Where the rows of a cell are kept: GRID_ROWS_DIR, or a folder of the machine's temporary one."""
    import circuits
    # A change of the circuit generator makes new rows.
    source = Path(circuits.__file__).read_bytes()
    key = hashlib.sha1(source + repr((spec, batch, seed)).encode()).hexdigest()[:16]
    folder = os.environ.get("GRID_ROWS_DIR") or os.path.join(tempfile.gettempdir(), "sdim-grid-rows")
    return Path(folder) / f"{key}.npy"


def saved_rows(spec, batch: int, seed: int, draw):
    """
    The detector rows of a cell that Stim cannot draw. `draw(shots)` gives them the first time, and
    they are saved. Every later run reads that file, whichever version of the tool it times.
    """
    import numpy as np
    path = rows_file(spec, batch, seed)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(f"{path.stem}.{os.getpid()}.npy")
        np.save(part, draw(POOL if batch == 1 else batch))
        os.replace(part, path)
    return np.load(path)


def info(rows, batch: int) -> dict:
    return {"fired_per_shot": float((rows != 0).sum()) / len(rows),
            "shots_sha": hashlib.sha1(rows.tobytes()).hexdigest()[:12]}


def each_in_turn(decode, inputs):
    """A call that decodes the next of `inputs`, the same order for every tool."""
    turn = itertools.cycle(inputs)
    return lambda: decode(next(turn))


def script_case(ir, seed: int, code: str):
    """
    A whole script in a new process: it reads the circuit's Stim text and decodes the one shot
    that `ROW` in `code` stands for, the same shot for every tool. The process's memory is not
    that of this one, so the cell has none.
    """
    from api import Case, NotSupported
    from circuits import to_stim_text

    rows = stim_rows(ir, 1, seed + 1)
    if rows is None:
        raise NotSupported("the script's shot is drawn by Stim, at q = 2")
    code = code.replace("ROW", repr(rows[0].tolist()))
    text = to_stim_text(ir)

    def run():
        subprocess.run([sys.executable, "-c", code], input=text, text=True, check=True, capture_output=True)

    return Case(run, info=info(rows[:1], 1), memory=False)
