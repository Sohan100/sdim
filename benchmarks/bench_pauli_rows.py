"""
Times n Pauli strings through 20 n random gates on n qudits (sdim._pauli_rows), the circuit of
benchmarks/bench_pauli_run.py.  This gives, for example, the n stabilizers of the state after the circuit.

    python benchmarks/bench_pauli_rows.py --sizes 100 1000 10000 --dimensions 2 3 65537 [--threads 1 4] [--stim]

"Rows" is all n strings in place, "one by one" the same strings through PauliRun.run, from a tenth of them.  Stim's
Tableau.from_circuit makes all 2 n rows.  Times are medians of three, in ms.
"""

import argparse
import time

import numpy as np
from bench_pauli_run import STIM, X, Y, Z, CNOT, draw, median

from sdim import _backend
from sdim._pauli_rows import _state_type, run_rows
from sdim._pauli_run import PADDING, PauliRun, _qubit_tables


def packed(n, q):
    """The PauliRun of the random circuit, from its arrays."""
    gates, a, b = draw(n, 20 * n, 0)
    twice = np.where(gates == Y, 2, 1)
    a, b, ids = np.repeat(a, twice), np.repeat(b, twice), np.repeat(gates, twice)
    second = np.cumsum(twice)[gates == Y] - 1
    ids[second], ids[second - 1] = X, Z
    run = object.__new__(PauliRun)
    run.num_qudits, run.dimension, run._backend, run.phase_order = n, q, "auto", 4 if q == 2 else q
    run.words, run.last, run.scalars = np.zeros(len(ids) + PADDING, dtype=np.uint64), None, np.zeros((0, 2), np.int64)
    pack = run._kernels()
    ends = np.arange(1, len(ids) + 1)
    if q == 2:
        run.last = np.zeros(n, dtype=np.uint8)
        run.count = pack[0](ends, ids, a, b, n, _qubit_tables()[0], run.words, run.last)
    else:
        run.count = pack[1](ends, ids, a, b, np.zeros_like(ids), n, run.words)
    return run


def strings(n, q):
    rng = np.random.default_rng(1)
    if q == 2:
        x, z = rng.integers(2 ** 64, size=(2, n, (n + 63) // 64), dtype=np.uint64)
        if n % 64:
            x[:, -1] &= np.uint64(2 ** (n % 64) - 1)
            z[:, -1] &= np.uint64(2 ** (n % 64) - 1)
        return x, z, np.zeros(n, dtype=np.uint8)
    x, z = rng.integers(q, size=(2, n, n), dtype=_state_type(q))
    return x, z, np.zeros(n, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1000, 10000])
    parser.add_argument("--dimensions", type=int, nargs="+", default=[2, 3, 65537])
    parser.add_argument("--threads", type=int, nargs="+", default=[1])
    parser.add_argument("--stim", action="store_true")
    args = parser.parse_args()
    print(f"extension: {_backend._native() is not None}")
    print(f"{'n':>7} {'q':>6}", *(f"{f'rows, {t} thr.':>14}" for t in args.threads), f"{'one by one':>12} {'Stim':>10}")
    for n in args.sizes:
        for q in args.dimensions:
            run = packed(n, q)
            state = strings(n, q)
            rows = [1e3 * median(lambda t=t: run_rows(run, *state, threads=t), 3) for t in args.threads]
            one = np.random.default_rng(2).integers(min(q, 4), size=n if q == 2 else (n, 2))
            one = one.astype(np.uint8 if q == 2 else np.uint32)
            start = time.perf_counter()
            for _ in range(n // 10):
                run.run(one)
            single = 1e4 * (time.perf_counter() - start)
            stim_time = ""
            if args.stim and q == 2:
                import stim
                c = stim.Circuit()
                for g, a, b in zip(*(part.tolist() for part in draw(n, 20 * n, 0))):
                    c.append(STIM[g], [a, b] if g == CNOT else [a])
                stim_time = f"{1e3 * median(lambda: stim.Tableau.from_circuit(c), 3):.3f}"
            print(f"{n:>7} {q:>6}", *(f"{t:>14.3f}" for t in rows), f"{single:>12.2f} {stim_time:>10}", flush=True)


if __name__ == "__main__":
    main()
