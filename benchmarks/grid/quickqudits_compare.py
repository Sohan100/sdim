"""
sdim against QuickQudits on the steps both can do, at prime and composite q.

    python quickqudits_compare.py run --out R.jsonl --sdim PY --qq PY [--q 3 4] [--passes 0 1 2]
    python quickqudits_compare.py worker TOOL CIRCUIT Q STEP PASS      (used by run)

PY is the Python of each tool's own virtual environment. Every (tool, circuit, q, step) runs in a
process of its own, pinned to one core with one thread. A process reports its first call, its
second call and, in pass 0, the warm calls after them (at least 7). Pass 0 also fills the numba
caches, so first and second calls are taken from passes 1 and later. The order of the two tools
alternates between cells and between passes. A call that takes more than 300 s, or a process that
needs more than 12 GB, ends the cell.

Circuits: "rep-D" and "rot-D" are the repetition and rotated surface code memories of
benchmarks/compare/circuits.py with D rounds, fresh ancillas in every round (QuickQudits has no
reset) and one-qudit depolarizing noise (it has no two-qudit noise), p = 0.001. "rand-N" is a
random Clifford circuit on N qudits with 10 N gates from H, H^-1, S, CX, CX^-1, CZ, X, Z, then a
measurement of every qudit. Its noisy form has a depolarizing gate, p = 0.001, after each gate on
each of its qudits.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "compare"))

P = 0.001
CODES = [f"{c}-{d}" for c in ("rep", "rot") for d in (3, 5, 11, 21)]
RANDOM = [f"rand-{n}" for n in (10, 40, 100, 300)]
CIRCUITS = CODES + RANDOM
PRIMES = [3, 2, 5, 7, 65537, 2147483629]
COMPOSITE = [4, 6, 8, 9, 12, 36]
SHOTS = {"s1": 1, "s64": 64, "s1024": 1024, "s100k": 100_000}
STEPS = ["build", "read", "one", "s1", "s64", "s1024", "s100k", "det1024", "det100k"]
TIMEOUT = 300
MEMORY = 12 * 10**9
SLOW = 60   # a cell whose pass 0 process took longer gets no first-call passes
ONE_QUDIT = ("H", "H_INV", "S", "X", "Z")
TWO_QUDIT = ("CX", "CX_INV", "CZ")


def ops_of(circuit: str, q: int, noisy: bool):
    """(number of qudits, [(gate, targets)], the MemoryCircuit or None)."""
    kind, size = circuit.split("-")
    size = int(size)
    if kind == "rand":
        rng = random.Random(1000 + size)
        ops = []
        for _ in range(10 * size):
            gate = rng.choice(ONE_QUDIT + TWO_QUDIT)
            t = [rng.randrange(size)] if gate in ONE_QUDIT else rng.sample(range(size), 2)
            ops.append((gate, t))
            if noisy:
                ops.append(("DEP1", t))
        ops.append(("M", list(range(size))))
        return size, ops, None
    from circuits import Spec, build
    spec = Spec("repetition" if kind == "rep" else "surface", size, d=q, noise="dep1" if noisy else "none", p=P,
                fresh_ancillas=True)
    ir = build(spec)
    keep = ONE_QUDIT + TWO_QUDIT + ("M", "R", "DEP1")
    return ir.num_qudits, [(op.name, list(op.targets)) for op in ir.ops if op.name in keep], ir


class Sdim:
    def __init__(self, circuit, q, noisy):
        import sdim
        import sdim.circuit_io  # noqa: F401
        # sdim imports its modules on first use. Take them here, as QuickQudits' import does,
        # so that no timed call pays for an import. quickqudits_import.py times the imports.
        sdim.Program, sdim.Circuit
        self.sdim, self.q = sdim, q
        self.n, self.ops, self.ir = ops_of(circuit, q, noisy)
        self.detectors = []
        if self.ir is not None:
            from circuits import record_expression
            count = self.ir.num_records
            self.detectors = [("DETECTOR", record_expression(t, count, q)) for t in self.ir.detectors()]
            self.detectors += [("LOGICAL_OBSERVABLE", record_expression(t, count, q)) for t in self.ir.observables()]

    def build(self):
        c = self.sdim.Circuit(self.n, self.q)
        names = {"S": "P", "CX": "CNOT", "CX_INV": "CNOT_INV", "R": "RESET"}
        for name, t in self.ops:
            gate = names.get(name, name)
            if name in TWO_QUDIT:
                c.add_gates(gate, t[0::2], t[1::2])
            elif name == "DEP1":
                c.add_gates("N1", t, noise_channel="d", prob=P)
            else:
                c.add_gates(gate, t)
        for name, expr in self.detectors:
            c.add_gate(name, expr=expr)
        return c

    def save(self, circuit, path):
        from sdim.circuit_io import write_circuit
        write_circuit(circuit, os.path.basename(path), comment="", directory=os.path.dirname(path))

    def read(self, path):
        from sdim.circuit_io import read_circuit
        return read_circuit(path)

    def one(self, circuit):
        return self.sdim.Program(circuit).simulate()

    def sampler(self, circuit):
        program = self.sdim.Program(circuit)
        return program.sample_measurements

    def detector_sampler(self, circuit):
        program = self.sdim.Program(circuit)
        return program.sample_detectors


class QQ:
    def __init__(self, circuit, q, noisy):
        import numpy as np
        import quickqudits as qq
        self.np, self.qq, self.q = np, qq, q
        self.n, self.ops, self.ir = ops_of(circuit, q, noisy)
        self.prime = q in PRIMES
        self.T = qq.Tableau if self.prime else qq.CompositeTableau
        if noisy and q * q > 10**8:
            raise MemoryError(f"a noise channel is a dense table of q^2 = {q * q:.3g} probabilities")

    def build(self):
        qc = self.qq.QuantumCircuit(self.n, self.q)
        plain = {"M": qc.M, "H": qc.H, "H_INV": qc.Hdag, "S": qc.S, "X": qc.X, "Z": qc.Z}
        pairs = {"CX": qc.CX, "CX_INV": qc.CXdag, "CZ": qc.CZ}
        channel = None
        for name, t in self.ops:
            if name in plain:
                for a in t:
                    plain[name](a)
            elif name in pairs:
                for a, b in zip(t[0::2], t[1::2]):
                    pairs[name](a, b)
            elif name == "DEP1":
                for a in t:
                    if channel is None:
                        qc.add_noise_channel(a, P)
                        channel = qc.ops[-1][0]
                    else:
                        qc.append(channel, (a,))
        return qc

    def save(self, circuit, path):
        self.qq.io.save_circuit(circuit, path)

    def read(self, path):
        return self.qq.io.load_circuit(path)

    def one(self, circuit, how="measure_all"):
        rng = self.np.random.default_rng()
        tableau = self.T(self.n, self.q)
        tableau.apply_circuit(circuit)
        if how == "sample":
            return tableau.sample_measurements(1, rng=rng)
        if self.prime:
            return tableau.measure_all(rng=rng, in_place=True)[1]
        return tableau.measure_all(rng=rng)

    def sampler(self, circuit):
        tableau = self.T(self.n, self.q)
        rng = self.np.random.default_rng()
        return lambda shots: tableau.sample_measurements_noisy_pf(circuit, shots, rng=rng)

    def detector_sampler(self, circuit):
        from circuits import detector_values
        sample, ir = self.sampler(circuit), self.ir
        return lambda shots: detector_values(ir, sample(shots)[:, ir.record_qudit])


def worker(tool: str, circuit: str, q: int, step: str, pass_: int) -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))

    def emit(**row):
        row["rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        print("@" + json.dumps(row), flush=True)

    try:
        # At q^2 past what a dense noise table holds, QuickQudits samples the noiseless circuit,
        # and both tools get it, as the step "s64c" and so on.
        clean = step == "one" or step.endswith("c")
        base = step[:-1] if step.endswith("c") else step
        variant = None
        if base.startswith("one"):
            base, variant = "one", step[4:] or None
            clean = True
        t = (Sdim if tool == "sdim" else QQ)(circuit, q, not clean)
        if base == "build":
            call = t.build
        else:
            built = t.build()
            if base == "read":
                path = os.path.join(tempfile.mkdtemp(), "circuit.chp" if tool == "sdim" else "circuit.json")
                t.save(built, path)
                call = lambda: t.read(path)
            elif base == "one":
                call = (lambda: t.one(built, variant)) if variant else (lambda: t.one(built))
            else:
                detect = base.startswith("det")
                shots = SHOTS["s" + base[3:]] if detect else SHOTS[base]
                state = []

                def call():
                    if not state:
                        state.append((t.detector_sampler if detect else t.sampler)(built))
                    return state[0](shots)

        def timed():
            a = time.perf_counter()
            out = call()
            b = time.perf_counter()
            del out
            return b - a

        emit(first=timed())
        emit(second=timed())
        if pass_ == 0:
            warm, spent = [], 0.0
            while len(warm) < 7 or (spent < 0.3 and len(warm) < 200):
                warm.append(timed())
                spent += warm[-1]
                if spent > 60:
                    break
            emit(warm=sorted(warm)[len(warm) // 2], calls=len(warm))
    except MemoryError as e:
        emit(status="memory", reason=str(e)[:200])
    except Exception as e:  # noqa: BLE001
        emit(status="error", reason=f"{type(e).__name__}: {e}"[:200])


def steps_for(circuit: str, q: int, wanted) -> list[str]:
    out = []
    for s in wanted:
        if s.startswith("det") and circuit.startswith("rand"):
            continue
        out.append(s)
        if s == "one":
            out.append("one_sample")
        if q > 10_000 and s[0] in "sd":
            out.append(s + "c")
    return out


def run(args) -> None:
    done, dead, slow = set(), {}, set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["tool"], r["circuit"], r["q"], r["step"], r["pass"]))
            note_dead(dead, r)
            if r["pass"] == 0 and r.get("wall", 0) > SLOW:
                slow.add((r["tool"], r["circuit"], r["q"], r["step"]))
    ahead = set() if args.ahead is None else decided(args.out, args.ahead)
    pythons = {"sdim": args.sdim, "qq": args.qq}
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMBA_NUM_THREADS="1")
    out = open(args.out, "a")
    for pass_ in args.passes:
        k = pass_
        for circuit in args.circuits:
            for q in args.q:
                for step in steps_for(circuit, q, args.steps):
                    k += 1
                    for tool in (("sdim", "qq") if k % 2 else ("qq", "sdim")):
                        if step == "one_sample" and tool == "sdim":
                            continue
                        key = (tool, circuit, q, step, pass_)
                        if key in done or pass_ and key[:4] in slow or pass_ > 1 and key[1:4] in ahead:
                            continue
                        row = dict(tool=tool, circuit=circuit, q=q, step=step)
                        why = blocked(dead, row)
                        if why:
                            if pass_:
                                continue
                            row.update(status="skipped", reason=why)
                        else:
                            cmd = ["taskset", "-c", str(args.cpu), pythons[tool], os.path.abspath(__file__), "worker",
                                   tool, circuit, str(q), step, str(pass_)]
                            start = time.time()
                            try:
                                p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=TIMEOUT)
                                text, status, err = p.stdout, p.returncode, p.stderr
                            except subprocess.TimeoutExpired as e:
                                text, status, err = e.stdout or "", "timeout", ""
                                text = text.decode() if isinstance(text, bytes) else text
                            for line in text.splitlines():
                                if line.startswith("@"):
                                    row.update(json.loads(line[1:]))
                            if status == "timeout":
                                row.setdefault("status", "ok" if "second" in row else "timeout")
                            elif status != 0:
                                row.setdefault("status", "memory" if "Memory" in err else "crash")
                                row.setdefault("reason", err.strip().splitlines()[-1][:200] if err.strip() else str(status))
                            row.setdefault("status", "ok")
                            row["wall"] = round(time.time() - start, 2)
                        row["pass"] = pass_
                        note_dead(dead, row)
                        if pass_ == 0 and row.get("wall", 0) > SLOW:
                            slow.add(key[:4])
                        out.write(json.dumps(row) + "\n")
                        out.flush()


# A noiseless shot that does not finish costs the same at every prime q, and every sampling call
# contains one, so those cells are not attempted again.
def note_dead(dead, r) -> None:
    if r["step"] == "one" and r.get("status") in ("timeout", "memory"):
        dead[(r["tool"], r["circuit"], r["q"] in PRIMES)] = r["status"]


def blocked(dead, row) -> str | None:
    status = dead.get((row["tool"], row["circuit"], row["q"] in PRIMES))
    if status and row["step"] not in ("build", "read"):
        return f"one noiseless shot of this circuit already ended in {status}"
    return None


def decided(path, factor) -> set:
    """Cells (circuit, q, step) where one tool's warm time in pass 0 is at least `factor` times the
    other's, or only one tool finished. One repeat pass is enough for those."""
    warm, cells = {}, set()
    for line in open(path):
        r = json.loads(line)
        if r["pass"]:
            continue
        step = "one" if r["step"] == "one_sample" else r["step"]
        cell = (r["circuit"], r["q"], step)
        cells.add(cell)
        if r.get("status") == "ok" and "warm" in r:
            key = (r["tool"], cell)
            warm[key] = min(r["warm"], warm.get(key, r["warm"]))
    out = set()
    for cell in cells:
        a, b = warm.get(("sdim", cell)), warm.get(("qq", cell))
        if a is None or b is None or max(a, b) >= factor * min(a, b):
            out.add(cell)
    return out


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        tool, circuit, q, step, pass_ = sys.argv[2:7]
        worker(tool, circuit, int(q), step, int(pass_))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--sdim", required=True)
    ap.add_argument("--qq", required=True)
    ap.add_argument("--q", type=int, nargs="+", default=PRIMES + COMPOSITE)
    ap.add_argument("--circuits", nargs="+", default=CIRCUITS)
    ap.add_argument("--steps", nargs="+", default=STEPS)
    ap.add_argument("--passes", type=int, nargs="+", default=[0])
    ap.add_argument("--cpu", type=int, default=2)
    ap.add_argument("--ahead", type=float, help="from pass 2 on, leave out cells decided by this factor")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
