"""
The law of the measurement records at odd prime q against a state vector.

    python law_records.py sample TOOL --out DIR --label NAME
    python law_records.py check --out DIR          (needs scipy)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from law import chi_square  # noqa: E402
from records import RECORD_ADAPTERS, random_circuit  # noqa: E402

LAW = {f"random_q{q}_{k}": (lambda q=q, k=k: random_circuit(3, q, 30, seed=100 + 10 * q + k, mid=2))
       for q in (3, 5) for k in range(3)}


def distribution(circuit):
    """The probability of every record string, read as a number in base q, first record lowest."""
    n, q, ops = circuit
    w = np.exp(2j * np.pi / q)
    fourier = np.array([[w ** (j * k) for k in range(q)] for j in range(q)]) / q ** 0.5
    phase = np.diag([w ** (j * (j - 1) * pow(2, -1, q) % q) for j in range(q)])
    n_records = sum(op[0] == "M" for op in ops)
    out = np.zeros(q ** n_records)

    def one(state, u, a):
        return np.moveaxis(np.tensordot(u, state, axes=(1, a)), 0, a)

    def run(state, at, weight, code, done):
        for i in range(at, len(ops)):
            name, a = ops[i][0], ops[i][1]
            if name == "H":
                state = one(state, fourier, a)
            elif name == "H_INV":
                state = one(state, fourier.conj().T, a)
            elif name == "P":
                state = one(state, phase, a)
            elif name in ("CX", "CX_INV"):
                sign, b = 1 if name == "CX" else -1, ops[i][2]
                index = np.indices(state.shape)
                index[b] = (index[b] - sign * index[a]) % q
                state = state[tuple(index)]
            elif name == "M":
                for value in range(q):
                    part = np.zeros_like(state)
                    take = [slice(None)] * n
                    take[a] = value
                    part[tuple(take)] = state[tuple(take)]
                    p = np.vdot(part, part).real
                    if p > 1e-12:
                        run(part / p ** 0.5, i + 1, weight * p, code + value * q ** done, done + 1)
                return
            else:
                raise ValueError(f"the state vector does not know {name}")
        out[code] += weight

    start = np.zeros([q] * n, complex)
    start.flat[0] = 1
    run(start, 0, 1.0, 0, 0)
    return out


def sample(args):
    adapter = RECORD_ADAPTERS[args.tool](seed=2026)
    result = {"versions": adapter.versions(), "circuits": {}}
    for name, make in LAW.items():
        circuit = make()
        q = circuit[1]
        program, counts = adapter.compile(circuit), None
        for _ in range(8):
            records = np.asarray(adapter.sample(program, 250_000), dtype=np.int64) % q
            code = records @ (q ** np.arange(records.shape[1], dtype=np.int64))
            c = np.bincount(code, minlength=q ** records.shape[1])
            counts = c if counts is None else counts + c
        result["circuits"][name] = counts.tolist()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"{args.label or args.tool}.json").write_text(json.dumps(result))


def check(args):
    results = {p.stem: json.loads(p.read_text()) for p in sorted(Path(args.out).glob("*.json"))}
    print("| Circuit | outcomes | " + " | ".join(results) + " |")
    print("|---|---:|" + "---|" * len(results))
    for name, make in LAW.items():
        probs = distribution(make())
        cells = []
        for result in results.values():
            p = chi_square(np.array(result["circuits"][name]), probs)
            cells.append(f"{'pass' if p > 1e-4 else 'FAIL'} p={p:.3g}")
        print(f"| {name} | {int((probs > 1e-12).sum())} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("sample", "check"))
    ap.add_argument("tool", nargs="?")
    ap.add_argument("--label")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    (sample if args.what == "sample" else check)(args)


if __name__ == "__main__":
    main()
