"""
Times the algebra of Clifford tableaus (sdim._clifford_tableau) next to Stim's: composing two, inverting one, and
making one from the n stabilizers of a state.

    taskset -c 1 python benchmarks/bench_tableau_algebra.py [--sizes 10 100 300 1000 3000] [--dimensions 2 3 65537]

The tableaus come from 20 n random gates, Stim's from Tableau.random.  At q = 2 both sides start and end with packed
rows.  With --numpy also the times without the C++ kernels.  Times are medians of --repeats runs, in ms.
"""

import argparse
import statistics
import time

import numpy as np

from sdim import _clifford_tableau
from sdim._clifford_tableau import CliffordTableau
from sdim._pauli_string import PauliString
from sdim.circuit import Circuit


def median(run, repeats):
    found = []
    for repeat in range(repeats + 1):
        start = time.perf_counter()
        run()
        if repeat:
            found.append((time.perf_counter() - start) * 1e3)
    return statistics.median(found)


def random_tableau(n, q, rng):
    circuit = Circuit(n, q)
    for _ in range(20):
        a = rng.permutation(n).tolist()
        for k in range(0, n - 1, 2):
            circuit.add_gate("CNOT", a[k], a[k + 1])
        circuit.add_gate("H", a[:n // 2])
        circuit.add_gate("P", a[n // 2:])
    return CliffordTableau.from_circuit(circuit)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 100, 300, 1000, 3000])
    parser.add_argument("--dimensions", type=int, nargs="+", default=[2, 3, 65537])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--numpy", action="store_true")
    args = parser.parse_args()
    print(f"{'n':>5} {'q':>6} {'':>6} {'then':>10} {'inverse':>10} {'from stabilizers':>17}")

    def show(n, q, name, runs):
        print(f"{n:>5} {q:>6} {name:>6} {runs[0]:>10.4f} {runs[1]:>10.4f} {runs[2]:>17.4f}", flush=True)

    for n in args.sizes:
        for q in args.dimensions:
            rng = np.random.default_rng(1)
            a, b = random_tableau(n, q, rng), random_tableau(n, q, rng)
            if q == 2:
                for part in (a.xs, a.zs, b.xs, b.zs):
                    part._as_words()
                a, b = (CliffordTableau._of(*(PauliString._of_words(*p._as_words(), p.phase, n) for p in (t.xs, t.zs)))
                        for t in (a, b))
            runs = [lambda: a.then(b), a.inverse, lambda: CliffordTableau.from_stabilizers(a.zs)]
            for name, backend in (("sdim", "auto"), ("numpy", "numba"))[:1 + args.numpy]:
                _clifford_tableau._BACKEND = backend
                show(n, q, name, [median(run, args.repeats) for run in runs])
            if q == 2:
                try:
                    import stim
                except ImportError:
                    continue
                c, d = stim.Tableau.random(n), stim.Tableau.random(n)
                rows = c.to_stabilizers()
                show(n, q, "stim", [median(run, args.repeats) for run in (
                    lambda: c.then(d), c.inverse, lambda: stim.Tableau.from_stabilizers(rows))])


if __name__ == "__main__":
    main()
