"""
The law of each tool's output against exact enumeration, on small circuits with T gates.

    python law.py sample TOOL --shots N --out DIR     (in the tool's Python)
    python law.py check --out DIR                     (needs scipy)

`sample` writes the counts of the detector and observable outcomes of every law circuit, of all
shots and of the post-selected ones. `check` computes each circuit's outcome distribution from
density matrices and tests the counts against it.

A tool reports detectors against a noiseless reference shot. For a detector that is fixed in the
noiseless circuit the offset is that value, and the check holds the tool to it. For a random one
the reference is the tool's own shot, so the check accepts any one offset from the noiseless
support, the same for every shot.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from circuits import _file, mirror_cnot_t, random_clifford_t  # noqa: E402

LAW = {
    "reference_one": lambda: "R 0 1\nX 0\nX_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n",
    "tdag_cycle": lambda: _file("tdag_cycle"),
    "ch_cultivation": lambda: _file("ch_cultivation"),
    "ccz_toy_obs_p5": lambda: _file("ccz_toy_obs_p5"),
    "ex422_obs": lambda: _file("ex422_obs"),
    "miniature_oracle": lambda: _file("miniature_oracle"),
    "mirror_n4_a": lambda: mirror_cnot_t(4, 3, 4, seed=21, p=0.05),
    "mirror_n5_b": lambda: mirror_cnot_t(5, 4, 5, seed=22, p=0.03),
    "mirror_n6_c": lambda: mirror_cnot_t(6, 4, 8, seed=23, p=0.02),
    "random_n4_a": lambda: random_clifford_t(4, 6, 6, seed=11, p=0.05, mid_circuit=2),
    "random_n4_b": lambda: random_clifford_t(4, 6, 8, seed=12, p=0.05, mid_circuit=2),
    "random_n5_c": lambda: random_clifford_t(5, 6, 6, seed=13, p=0.03, mid_circuit=1),
    "random_n6_d": lambda: random_clifford_t(6, 8, 10, seed=14, p=0.02),
}

# ---- exact enumeration ----------------------------------------------------------------------

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
H = np.array([[1, 1], [1, -1]]) / 2 ** 0.5
ONE = {"H": H, "S": np.diag([1, 1j]), "S_DAG": np.diag([1, -1j]), "T": np.diag([1, np.exp(1j * np.pi / 4)]),
       "T_DAG": np.diag([1, np.exp(-1j * np.pi / 4)]), "X": X, "Y": Y, "Z": Z}
PAULI = {"X": X, "Y": Y, "Z": Z}
TWO = {
    "CX": np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]),
    "CZ": np.diag([1, 1, 1, -1]),
    "SWAP": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]),
    "CH": np.block([[I2, 0 * I2], [0 * I2, H]]),
}
CCZ = np.diag([1, 1, 1, 1, 1, 1, 1, -1])
KNOWN = set(ONE) | set(TWO) | {"MR", "I", "CCZ", "R", "RX", "M", "MX", "MPP", "X_ERROR", "Y_ERROR", "Z_ERROR",
                               "DEPOLARIZE1", "DEPOLARIZE2", "DETECTOR", "OBSERVABLE_INCLUDE", "TICK",
                               "QUBIT_COORDS", "SHIFT_COORDS"}
NOISE = {"X_ERROR", "Y_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2"}
ALIASES = {"CNOT": "CX", "ZCX": "CX", "ZCZ": "CZ", "MZ": "M", "RZ": "R"}


def parse(text):
    ops = []
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        m = re.match(r"([A-Z_0-9]+)(?:\[[^\]]*\])?(?:\(([^)]*)\))?\s*(.*)", line)
        name, args, rest = ALIASES.get(m[1], m[1]), m[2], m[3].split()
        if name not in KNOWN:
            raise ValueError(f"the enumeration does not know {name}")
        args = [float(a) for a in args.split(",")] if args else []
        if name in ("M", "MX") and args:
            raise ValueError("measurement noise is not enumerated")
        if name == "MR":
            if args or len(rest) != len(set(rest)):
                raise ValueError("MR with noise or a repeated target is not enumerated")
            ops += [("M", [], rest), ("R", [], rest)]
            continue
        ops.append((name, args, rest))
    return ops


class Sim:
    def __init__(self, n):
        self.n = n

    def full(self, m, qubits):
        """The matrix m on `qubits` (the first is the most significant in m) of n qubits."""
        n, k = self.n, len(qubits)
        rest = [q for q in range(n) if q not in qubits]
        big = np.kron(m, np.eye(2 ** (n - k))).reshape([2] * (2 * n))
        order = list(qubits) + rest
        axes = [order.index(q) for q in range(n)]
        return big.transpose(axes + [n + a for a in axes]).reshape(2 ** n, 2 ** n)


def distribution(text, noiseless=False):
    """{(detector bits..., observable bits...): probability}"""
    ops = parse(text)
    qubits = []
    for name, _, targets in ops:
        if name in ("DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS"):
            continue
        for t in targets:
            qubits += [int(x) for x in re.findall(r"(?<!rec\[)(?<!-)\d+", t) if not t.startswith("rec")]
    used = sorted(set(qubits))
    place = {q: i for i, q in enumerate(used)}
    sim = Sim(len(used))
    dim = 2 ** sim.n
    start = np.zeros((dim, dim), complex)
    start[0, 0] = 1
    state = {(): start}
    n_records, detectors, observables = 0, [], {}

    def apply(rho, u):
        return u @ rho @ u.conj().T

    def measure(products):
        nonlocal state, n_records
        for op, invert in products:
            plus, minus = (np.eye(dim) + op) / 2, (np.eye(dim) - op) / 2
            new = {}
            for rec, rho in state.items():
                for bit, proj in ((0, plus), (1, minus)):
                    branch = proj @ rho @ proj
                    if np.trace(branch).real > 1e-14:
                        key = rec + (bit ^ invert,)
                        new[key] = new.get(key, 0) + branch
            state = new
            n_records += 1

    for name, args, targets in ops:
        if name in ("TICK", "QUBIT_COORDS", "SHIFT_COORDS", "I") or (noiseless and name in NOISE):
            continue
        if name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            terms = [n_records + int(t[4:-1]) for t in targets]
            if name == "DETECTOR":
                detectors.append(terms)
            else:
                observables.setdefault(int(args[0]), []).extend(terms)
            continue
        if name == "MPP":
            for product in targets:
                invert = product.startswith("!")
                op = np.eye(dim)
                for factor in product.lstrip("!").split("*"):
                    op = op @ sim.full(PAULI[factor[0]], [place[int(factor[1:])]])
                measure([(op, int(invert))])
            continue
        if any(t.startswith("rec") for t in targets):
            for control, target in zip(targets[::2], targets[1::2]):
                if name not in ("CX", "CZ") or not control.startswith("rec"):
                    raise ValueError(f"feedback {name} is not enumerated")
                index = n_records + int(control[4:-1])
                u = sim.full(X if name == "CX" else Z, [place[int(target)]])
                state = {rec: apply(rho, u) if rec[index] else rho for rec, rho in state.items()}
            continue
        q = [place[int(t.lstrip("!"))] for t in targets]
        if name in ("M", "MX"):
            measure([(sim.full(Z if name == "M" else X, [a]), int(t.startswith("!"))) for a, t in zip(q, targets)])
        elif name in ("R", "RX"):
            for a in q:
                kraus = [sim.full(np.array(k), [a]) for k in ([[1, 0], [0, 0]], [[0, 1], [0, 0]])]
                if name == "RX":
                    h = sim.full(H, [a])
                    kraus = [h @ k @ h for k in kraus]
                state = {rec: sum(apply(rho, k) for k in kraus) for rec, rho in state.items()}
        elif name in ONE:
            for a in q:
                u = sim.full(ONE[name], [a])
                state = {rec: apply(rho, u) for rec, rho in state.items()}
        elif name in TWO or name == "CCZ":
            m, k = (CCZ, 3) if name == "CCZ" else (TWO[name], 2)
            for i in range(0, len(q), k):
                u = sim.full(m, q[i:i + k])
                state = {rec: apply(rho, u) for rec, rho in state.items()}
        else:
            p = args[0]
            if name == "DEPOLARIZE2":
                groups = [q[i:i + 2] for i in range(0, len(q), 2)]
                errors = [np.kron(a, b) for a, b in itertools.product([I2, X, Y, Z], repeat=2)][1:]
            else:
                groups = [[a] for a in q]
                errors = [X, Y, Z] if name == "DEPOLARIZE1" else [PAULI[name[0]]]
            for group in groups:
                us = [sim.full(e, group) for e in errors]
                state = {rec: (1 - p) * rho + p / len(us) * sum(apply(rho, u) for u in us)
                         for rec, rho in state.items()}
    terms = detectors + [observables[i] for i in sorted(observables)]
    out = {}
    for rec, rho in state.items():
        key = tuple(sum(rec[i] for i in t) % 2 for t in terms)
        out[key] = out.get(key, 0.0) + np.trace(rho).real
    return out, len(detectors)


# ---- sampling and testing -------------------------------------------------------------------

def codes(det, obs):
    bits = np.concatenate([np.asarray(det, dtype=np.int64), np.asarray(obs, dtype=np.int64)], axis=1) & 1
    return bits @ (1 << np.arange(bits.shape[1], dtype=np.int64)), bits.shape[1]


def sample(args):
    from tools import ADAPTERS
    adapter = ADAPTERS[args.tool](seed=2026)
    # Clifft and Tsim can report raw parities, which needs no offset and no reference shot.
    adapter.raw = True
    result = {"tool": args.tool, "versions": adapter.versions(), "shots": args.shots, "circuits": {},
              "raw": args.tool.startswith("clifft") or args.tool == "tsim"}
    for name, make in LAW.items():
        text, record = make(), {}
        for mode in ("all", "post"):
            try:
                sampler = adapter.compile(text, postselect=mode == "post")
                draw = adapter.sample if mode == "all" else adapter.postsample
                left, counts, width = args.shots, None, 0
                while left:
                    n = min(left, 250_000)
                    code, width = codes(*draw(sampler, n, 1))
                    c = np.bincount(code, minlength=1 << width)
                    counts = c if counts is None else counts + c
                    left -= n
                record[mode] = {"counts": counts.tolist(), "width": width}
            except Exception as e:
                record[mode] = {"error": f"{type(e).__name__}: {e}"[:200]}
        result["circuits"][name] = record
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"{args.label or args.tool}.json").write_text(json.dumps(result))


def chi_square(counts, probs):
    """p value of counts against probs, cells with expectation under 5 pooled. 0 for an impossible one."""
    from scipy.stats import chi2
    n = counts.sum()
    if counts[probs <= 1e-12].sum():
        return 0.0
    expected = probs * n
    big = expected >= 5
    o, e = list(counts[big]), list(expected[big])
    if (~big).any():
        o.append(counts[~big].sum())
        e.append(expected[~big].sum())
        if e[-1] < 5 and len(e) > 1:
            last_o, last_e = o.pop(), e.pop()
            o[-1] += last_o
            e[-1] += last_e
    if len(e) < 2:
        return 1.0
    o, e = np.array(o, float), np.array(e)
    return float(chi2.sf(((o - e) ** 2 / e).sum(), len(e) - 1))


def reference(text, n_det):
    """For each output bit the values it takes without noise, and the joint support."""
    support, _ = distribution(text, noiseless=True)
    return [key for key, p in support.items() if p > 1e-12]


def check(args):
    out = Path(args.out)
    results = {path.stem: json.loads(path.read_text()) for path in sorted(out.glob("*.json"))}
    threshold = 1e-4
    print("| Circuit | bits | " + " | ".join(results) + " |")
    print("|---|---:|" + "---|" * len(results))
    for name, make in LAW.items():
        text = make()
        dist, n_det = distribution(text)
        width = len(next(iter(dist)))
        probs = np.zeros(1 << width)
        for key, p in dist.items():
            probs[sum(b << i for i, b in enumerate(key))] += p
        offsets = sorted({sum(b << i for i, b in enumerate(key)) for key in reference(text, n_det)})
        cells = []
        for label, result in results.items():
            record = result["circuits"][name]
            if "error" in record["all"]:
                cells.append("refused: " + record["all"]["error"][:60])
                continue
            counts = np.array(record["all"]["counts"])
            index = np.arange(1 << width)
            # The state engine of sdim subtracts an output's noiseless value only where that output is constant,
            # which with random detectors need not be a noiseless row.
            rows = reference(text, n_det)
            fixed = sum(1 << j for j in range(width) if all(row[j] for row in rows))
            own = [fixed] if label.startswith("sdim_state") else offsets
            tried = [(chi_square(counts, probs[index ^ r]), r) for r in ([0] if result["raw"] else own)]
            p_all, r = max(tried)
            text_cell = f"{'pass' if p_all > threshold else 'FAIL'} p={p_all:.3g}"
            if "error" in record["post"]:
                text_cell += ", post refused"
            else:
                kept = np.array(record["post"]["counts"])
                # Post-selection keeps the shots whose reported detectors are all 0: true = r.
                shifted = probs[index ^ r]
                mask = (index & ((1 << n_det) - 1)) == 0
                rate = shifted[mask].sum()
                cond = np.where(mask, shifted, 0) / rate
                p_cond = chi_square(kept, cond)
                total = result["shots"]
                z = (kept.sum() - total * rate) / max((total * rate * (1 - rate)) ** 0.5, 1e-9)
                good = p_cond > threshold and abs(z) < 4
                text_cell += f"; post {'pass' if good else 'FAIL'} p={p_cond:.3g}, rate z={z:.1f}"
            cells.append(text_cell)
        print(f"| {name} | {width} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=("sample", "check"))
    ap.add_argument("tool", nargs="?")
    ap.add_argument("--label")
    ap.add_argument("--shots", type=int, default=2_000_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stim", action="append", default=[], metavar="NAME=PATH", help="check this file as well")
    args = ap.parse_args()
    for item in args.stim:
        name, path = item.split("=", 1)
        LAW[name] = lambda path=path: Path(path).read_text()
    (sample if args.what == "sample" else check)(args)


if __name__ == "__main__":
    main()
