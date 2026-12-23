"""
The active width of circuits with T gates under different orders, next to what `sdim.magic` needs.

    python benchmarks/bench_magic_order.py [name ...]

Names pick rows whose name contains them. `--write DIR` writes the circuits built here as Stim files instead, for
the width that another simulator reports. Columns:

* `T`: the T gates.
* `written`: the width in circuit order, with every free measurement taken at once.
* `search`: the best order of `sdim._magic_order.search_order`.
* `exact`: the best over all orders for one choice of the first stabilizers, `-` where the search is too large.
* `at least`: a bound for every order, from the exact widths of check layers.
* `sdim.magic`: 0 where the circuit is accepted, since its law is then linear algebra over F_q, or the refusal.
"""

import argparse
import sys
import time
from pathlib import Path

import magic_order_circuits as circuits

from sdim import _magic_order as order
from sdim.magic import MagicCircuitError, analyze
from sdim.stim_io import from_stim

FILES = Path(__file__).resolve().parent.parent / "tests" / "testdata" / "xtim" / "xdem"


def _rows() -> dict:
    rows = {path.stem: path.read_text for path in sorted(FILES.glob("*.stim"))}
    for d in (3, 5, 7):
        for end in ("fixed", "random"):
            rows[f"built_cultivation_d{d}_{end}"] = lambda d=d, end=end: circuits.cultivation(d, end=end)
    for k, n in ((1, 15), (2, 14), (4, 20)):
        for end in ("fixed", "random"):
            rows[f"built_distillation_{n}_to_{k}_{end}"] = lambda k=k, end=end: circuits.distillation(k, end=end)
    for n, t, m in ((6, 12, 12), (8, 24, 24), (12, 40, 60)):
        for seed in range(3):
            rows[f"random_n{n}_t{t}_m{m}_{seed}"] = lambda a=(n, t, m, seed): circuits.random_circuit(*a)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--write", metavar="DIR", type=Path)
    args = parser.parse_args()
    rows = {name: text for name, text in _rows().items() if not args.names or any(x in name for x in args.names)}
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
        for name, text in rows.items():
            (args.write / f"{name}.stim").write_text(text())
        return
    print("| circuit | T | written | search | exact | at least | sdim.magic | search time, s |")
    print("|---|---:|---:|---:|---:|---:|---|---:|")
    for name, text in rows.items():
        circuit = from_stim(text())
        try:
            analyze(circuit)
            today = "0"
        except MagicCircuitError as error:
            today = error.code
        problem = order.rotations_of(circuit)
        begin = time.perf_counter()
        # One greedy pass takes 20 s at d = 7, so the random restarts are for the smaller circuits.
        found = order.search_order(problem, tries=6 if len(problem.axes) < 60 else 0)[0]
        spent = time.perf_counter() - begin
        exact = order.optimal_width(problem, max_states=1500) if len(problem.axes) < 50 else None
        bound = exact if exact is not None else order.lower_bound(problem, parts=6, size=16, max_states=4000)
        print(f"| `{name}` | {len(problem.axes)} | {order.width_of(problem)} | {found} | "
              f"{'-' if exact is None else exact} | {bound} | {today} | {spent:.2f} |", flush=True)


if __name__ == "__main__":
    sys.exit(main())
