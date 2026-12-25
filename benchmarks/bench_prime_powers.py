"""One shot at a composite q by its prime powers, next to WeylTableau.  Times in ms, medians."""
import argparse
import random
import statistics
import time

import numpy as np

from sdim import _backend
from sdim._prime_powers import prime_powers
from sdim.tableau.tableau_composite import WeylTableau


def layers(n, depth, seed=2):
    """Layers of H or P on each qudit and CNOTs on random pairs, then a measurement of all qudits."""
    rng, ops = random.Random(seed), []
    for _ in range(depth):
        ops += [(rng.choice([0, 2]), a, 0) for a in range(n)]
        order = list(range(n))
        rng.shuffle(order)
        ops += [(4, order[i], order[i + 1]) for i in range(0, n - 1, 2)]
    return ops + [(9, a, 0) for a in range(n)]


def tableau(n, q, ops):
    t = WeylTableau(n, q)
    for code, a, b in ops:
        if code == 4:
            t.cnot(a, b)
        else:
            {0: t.hadamard, 2: t.phase, 9: t.measure_z}[code](a)


def frames(n, q, ops, draws):
    for p, e in prime_powers(q):
        _backend._native().PrimePowerFrame(n, p, e, _backend.native_isa()).run(ops, draws)


def median(call, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return 1e3 * statistics.median(times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, nargs="+", default=[10, 40, 80, 130, 1000])
    parser.add_argument("--q", type=int, nargs="+", default=[4, 8, 9, 12, 36, 1000006, 2147483646])
    parser.add_argument("--depth", type=int, default=12)
    parser.add_argument("--most", type=int, default=130, help="the largest n that runs on the tableau")
    args = parser.parse_args()
    print("q n frames tableau")
    for q in args.q:
        for n in args.n:
            ops = layers(n, args.depth)
            packed, draws = np.array(ops, dtype=np.int64), np.arange(n, dtype=np.int64)
            new = median(lambda: frames(n, q, packed, draws), 5)
            old = median(lambda: tableau(n, q, ops), 1) if n <= args.most else float("nan")
            print(f"{q} {n} {new:.3f} {old:.1f}", flush=True)
