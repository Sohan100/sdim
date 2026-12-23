"""
Times one Pauli string through 20 n random gates (sdim._pauli_run), with Stim's PauliString.after at
q = 2.  The gates are drawn uniformly from H, P, P_INV, X, Y, Z and CNOT, with Y as one gate for Stim and
as X after Z for sdim, on uniformly random qudits.  This is the random circuit of arXiv:2612.28715, table 2.

    python benchmarks/bench_pauli_run.py --sizes 100 1000 10000 --dimensions 2 3 65537 [--stim] [--numba]

"Pack" is one pass over a circuit's arrays, done once per circuit.  "Run" is one string, in place.
Times are medians of five, in ms, and in ns for each of the 20 n gates.
"""

import argparse
import statistics
import time

import numpy as np

from sdim import _backend, _pauli_run

H, P, P_INV, X, Y, Z, CNOT = 5, 7, 8, 1, -1, 3, 9
STIM = {H: "H", P: "S", P_INV: "S_DAG", X: "X", Y: "Y", Z: "Z", CNOT: "CX"}


def median(run, repeats=5):
    """The median time of a run in seconds, each repeat long enough (5 ms) for the clock."""
    start = time.perf_counter()
    run()
    calls = max(1, int(0.005 / (time.perf_counter() - start)))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(calls):
            run()
        times.append((time.perf_counter() - start) / calls)
    return statistics.median(times)


def draw(n, size, seed):
    """(gates, qudits, targets) of `size` gates of the random circuit, with Y still one gate."""
    rng = np.random.default_rng(seed)
    gates = np.array([H, P, P_INV, X, Y, Z, CNOT])[rng.integers(7, size=size)]
    a = rng.integers(n, size=size)
    b = (a + rng.integers(1, n, size=size)) % n
    return gates, a, b


def parts(n):
    """The 20 n gates, at most 10**7 at a time, so that a large circuit never has all its arrays in memory."""
    for start in range(0, 20 * n, 10 ** 7):
        yield draw(n, min(10 ** 7, 20 * n - start), start)


def ours(n, q, backend):
    """Median (pack, run) of sdim in seconds, and the number of words."""
    run = object.__new__(_pauli_run.PauliRun)
    run.num_qudits, run.dimension, run._backend = n, q, backend
    kernels = run._kernels()
    # Enough for the draws of the gates, which vary by a few standard deviations.
    size = 20 * n * (1 if q == 2 else 8) / 7
    words = np.zeros(int(size + 10 * size ** 0.5) + _pauli_run.PADDING, dtype=np.uint64)
    run.words, run.scalars, run.last = words, np.zeros((0, 2), dtype=np.int64), np.zeros(n, dtype=np.uint8)
    run.count, pack_time = 0, 0.0
    for gates, a, b in parts(n):
        each = 1 + (gates == Y)
        first = np.cumsum(each) - each
        at = first[each == 2]
        gates, a, b = (np.repeat(v, each) for v in (gates, a, b))
        gates[at], gates[at + 1] = Z, X
        ends = np.arange(1, len(gates) + 1)
        last = run.last.copy()

        def pack():
            if q == 2:
                run.last[:] = last
                return kernels[0](ends, gates, a, b, n, _pauli_run._qubit_tables()[0], words[run.count:], run.last)
            return kernels[1](ends, gates, a, b, gates, n, words[run.count:])
        pack_time += median(pack, 5 if n < 10 ** 6 else 2)
        run.count += pack()
        assert run.count + _pauli_run.PADDING <= len(words)
    del gates, a, b, ends
    rng = np.random.default_rng(1)
    state = rng.integers(4, size=n, dtype=np.uint8) if q == 2 else rng.integers(q, size=(n, 2), dtype=np.uint32)
    return pack_time, median(lambda: run.run(state)), run.count


def theirs(n):
    import stim
    circuit = stim.Circuit()
    for start in range(0, 20 * n, 10 ** 6):
        gates, a, b = draw(n, min(10 ** 6, 20 * n - start), start)
        circuit.append_from_stim_program_text("\n".join(
            f"{STIM[g]} {i} {j}" if g == CNOT else f"{STIM[g]} {i}"
            for g, i, j in zip(gates.tolist(), a.tolist(), b.tolist())))
    string = stim.PauliString.random(n)
    return median(lambda: string.after(circuit))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1000, 10000])
    parser.add_argument("--dimensions", type=int, nargs="+", default=[2, 3, 65537, 2147483629])
    parser.add_argument("--stim", action="store_true")
    parser.add_argument("--numba", action="store_true", help="the numba kernels instead of the native ones")
    args = parser.parse_args()
    print(_backend.report())
    print("| qudits | q | words | pack, ms | run, ms | run, ns per gate | Stim, ms | Stim, ns per gate |\n"
          "|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n in args.sizes:
        for q in args.dimensions:
            pack, run, count = ours(n, q, "numba" if args.numba else "auto")
            stim = theirs(n) if args.stim and q == 2 else None
            last = "" if stim is None else f"{stim * 1e3:.4g} | {stim * 1e9 / (20 * n):.1f}"
            print(f"| {n:,} | {q} | {count:,} | {pack * 1e3:.4g} | {run * 1e3:.4g} | {run * 1e9 / (20 * n):.2f} | "
                  f"{last or ' | '} |", flush=True)


if __name__ == "__main__":
    main()
