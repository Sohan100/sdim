"""
Times noiseless shots of rotated surface code memories: one run with symbols (sdim._symbol_run) and the shots
from its forms, with Stim's compile_sampler at q = 2.

    taskset -c 1 python benchmarks/bench_symbol_run.py [--distances 3 5 11 21] [--dimensions 2 3 65537]

"New" starts from the circuit, "prepared" from the run (or from Stim's compiled sampler).  Shots are a byte per
record at q < 128, and eight records per byte in the packed columns.  Neither side returns the records of the
resets.  Stim gets the same gates.  Times are medians of --repeats runs, in ms, each in turn with the others.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent / "compare"), str(Path(__file__).parent / "compare" / "adapters")]
import circuits  # noqa: E402
import sdim_adapter  # noqa: E402

from sdim._symbol_run import SymbolRun  # noqa: E402


def times(runs, repeats):
    """The median of each run in ms, all of them once per repeat after one that does not count."""
    found = [[] for _ in runs]
    for repeat in range(repeats + 1):
        for run, kept in zip(runs, found):
            start = time.perf_counter()
            run()
            if repeat:
                kept.append((time.perf_counter() - start) * 1e3)
    return [statistics.median(kept) for kept in found]


def ours(circuit, shots, packed, backend):
    prepared = SymbolRun(circuit, resets=False, backend=backend)
    return [lambda: SymbolRun(circuit, resets=False, backend=backend),
            *(f for count in shots for f in
              (lambda count=count: SymbolRun(circuit, resets=False, backend=backend).sample(count, 1, bit_packed=packed),
               lambda count=count: prepared.sample(count, 1, bit_packed=packed)))]


def stims(circuit, shots, packed):
    prepared = circuit.compile_sampler(seed=1)
    sample = "sample_bit_packed" if packed else "sample"
    return [lambda: circuit.compile_sampler(seed=1),
            *(f for count in shots for f in (lambda count=count: getattr(circuit.compile_sampler(seed=1), sample)(count),
                                             lambda count=count: getattr(prepared, sample)(count)))]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distances", type=int, nargs="+", default=[3, 5, 11, 21])
    parser.add_argument("--dimensions", type=int, nargs="+", default=[2, 3, 65537])
    parser.add_argument("--shots", type=int, nargs="+", default=[1000, 100000])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--numba", action="store_true", help="also the kernels without the C++ extension")
    args = parser.parse_args()
    print(f"{'d':>3} {'q':>6} {'':>12} {'compile':>9}",
          *(f"{f'{s} {what}':>16}" for s in args.shots for what in ("new", "prepared")))
    for d in args.distances:
        for q in args.dimensions:
            spec = circuits.build(circuits.Spec("surface", d, q, noise="none"))
            circuit = sdim_adapter.to_sdim(spec)
            # An output of more than 4 GB is left out.
            size = d ** 3 * (1 if q < 128 else 2 if q < 2 ** 15 else 4)
            for packed in (False, True) if q == 2 else (False,):
                shots = [s for s in args.shots if s * size // (8 if packed else 1) < 2 ** 32]
                rows = {"sdim": ours(circuit, shots, packed, "auto")}
                if args.numba:
                    rows["numba"] = ours(circuit, shots, packed, "numba")
                if q == 2:
                    import stim
                    rows["stim"] = stims(stim.Circuit(circuits.to_stim_text(spec)), shots, packed)
                for name, runs in rows.items():
                    found = times(runs, args.repeats)
                    print(f"{d:>3} {q:>6} {name + ' packed' * packed:>12} {found[0]:>9.3f}",
                          *(f"{t:>16.3f}" for t in found[1:]), flush=True)


if __name__ == "__main__":
    main()
