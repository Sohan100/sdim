"""
Writes event_vectors.json: rows of the event sampler's streams, from the reference in tests/_poisson_reference.py.

Run it from the root of the repository after a change of the rules in docs/design/noise-events.md:

    python -m tests.testdata.make_event_vectors

Every kernel has to give the same rows. A case is a model, a seed, the first shot and the number of
shots, the non-zero values as "shot target value" and the SHA-256 of all rows as little-endian int64.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable
from tests import _poisson_reference as reference

PATH = Path(__file__).with_name("event_vectors.json")
DIMENSIONS = (2, 3, 5, 65537, 2147483629)


def mixed_model(q):
    """Every kind of source: equal lines, spans of rank 1 to 5, tables, sure events and rows of many sizes."""
    a, b = q - 1, max(1, q // 3)
    rates = PauliTable(2, [(1, 0), (0, 1), (1, 1)], [0.02, 0.03, 0.01])
    no_rates = PauliTable(4, [(1, 0, 0, 0), (a, 0, 0, 1), (0, b, 1, 0), (0, 0, 0, 1)], [0.05, 0.1, 0.02, 0.04])
    sure = PauliTable(2, [(1, 0), (0, 1)], [0.25, 0.75])
    mechanisms = [
        ErrorMechanism(0.01, [{0: 1, 3: a}]),
        ErrorMechanism(0.02, [{0: a, 3: 1}]),
        ErrorMechanism(0.05, [{1: 1, 2: b}, {2: 1, 4: a}]),
        ErrorMechanism(0.03, [{1: b, 2: 1}, {3: 1}, {5: 1}]),
        ErrorMechanism(0.04, [{2: 1}, {4: 1, 5: b}, {6: 1, 1: a}, {0: 1, 7: 1}]),
        ErrorMechanism(0.02, [{0: 1}, {1: 1}, {2: 1}, {3: 1}, {4: 1, 9: a}]),
        ErrorMechanism(0.03, [{t: 1 + t % a if a > 1 else 1 for t in range(12)}]),
        ErrorMechanism(0.001, [{t: 1 for t in range(5)}]),
        ErrorMechanism(rates.probability, [{0: 1, 1: 1}, {1: 1, 2: 1}], table=rates),
        ErrorMechanism(no_rates.probability, [{3: 1}, {4: 1}, {5: a}, {3: 1, 6: 1}], table=no_rates),
        ErrorMechanism(no_rates.probability, [{8: 1}, {9: 1}, {8: b}, {}], table=no_rates),
        ErrorMechanism(1.0, [{10: 1}]),
        ErrorMechanism(sure.probability, [{11: 1}, {10: 1, 11: a}], table=sure),
        ErrorMechanism(0.0, [{0: 1}]),
        ErrorMechanism(0.5, [{}]),
    ]
    return DetectorErrorModel(q, 11, 1, mechanisms)


def wide_model(q):
    """Long rows, so that a tile has 4 shots or 1, with a few sources far apart."""
    n = 1 << 20 if q == 2 else 1 << 18 if q < 256 else 1 << 17
    mechanisms = [ErrorMechanism(0.2, [{37 * k: 1, n - 1 - 41 * k: q - 1}]) for k in range(40)]
    return DetectorErrorModel(q, n - 1, 1, mechanisms)


def full_model(q):
    """One source with a mean above 2**14 events in a tile, next to rare ones."""
    return DetectorErrorModel(q, 3, 0, [ErrorMechanism(1.0 - 2.0 ** -53, [{0: 1, 1: 1}]),
                                        ErrorMechanism(1e-4, [{1: 1}, {2: 1}]), ErrorMechanism(1e-30, [{2: 1}])])


MODELS = {"mixed": (mixed_model, 11, 1000, 300), "wide": (wide_model, 12, 3, 14), "full": (full_model, 13, 0, 200)}


def digest(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def make(q, name):
    """The case `name` at dimension q, as a dict."""
    model, seed, first, shots = MODELS[name]
    rows = np.array(reference.rows(model(q), seed, shots, first), dtype=np.int64)
    values = " ".join(f"{s},{t},{rows[s, t]}" for s, t in zip(*map(np.ndarray.tolist, np.nonzero(rows[:40]))))
    return {"q": q, "model": name, "seed": seed, "first": first, "shots": shots, "sha256": digest(rows),
            "first_40_shots": values}


def main():
    cases = [make(q, name) for q in DIMENSIONS for name in MODELS]
    PATH.write_text(json.dumps(cases, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
