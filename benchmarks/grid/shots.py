"""
The detector rows of the decoding cells, drawn by Stim, so that every tool decodes the same shots.

A cell of one shot goes through `POOL` rows, one a call. A tool process without Stim gets None, and
the tool draws its own shots, which the win table marks.
"""

from __future__ import annotations

import hashlib
import itertools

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


def info(rows, batch: int) -> dict:
    return {"fired_per_shot": float((rows != 0).sum()) / len(rows),
            "shots_sha": hashlib.sha1(rows.tobytes()).hexdigest()[:12]}


def each_in_turn(decode, inputs):
    """A call that decodes the next of `inputs`, the same order for every tool."""
    turn = itertools.cycle(inputs)
    return lambda: decode(next(turn))
