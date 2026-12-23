"""
One tool, one circuit, one call, in a process of its own.

    python worker.py JOB.json          time the call
    python worker.py JOB.json          with "check": write the outputs to job["check"] instead

The job names the tool (sdim, stim or ultsim), the op and the file of the circuit's Stim text.
The call is timed as "new" on inputs built just before it, and as "prepared" on what the tool keeps
after it: the compiled sampler (Stim), the Program (sdim), the symbolic result for more shots
(ultsim). A tool that keeps nothing does the same work again. The only output is one JSON line.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))  # for cells, also with PYTHONSAFEPATH

WARM = 3    # untimed calls before the prepared ones: sdim reuses its work from the fourth call at most
SHOTS = {"shots1k": (1000, 1), "shots100k": (1000, 100)}   # shots a call, calls


class NotSupported(Exception):
    pass


class Stim:
    def __init__(self, job, text):
        import stim
        self.stim, self.circuit = stim, stim.Circuit(text)

    def versions(self):
        import stim
        return {"stim": stim.__version__, "module": stim.Circuit.__module__}

    def call(self, op, seed, state):
        stim = self.stim
        if op in SHOTS:
            sampler = state.get("sampler")
            if sampler is None:
                sampler = state["sampler"] = self.circuit.compile_sampler(seed=seed)
            shots, calls = SHOTS[op]
            for _ in range(calls):
                out = sampler.sample(shots)
            return out
        if op == "pauli":
            return state["string"].after(self.circuit)
        if op == "generators":
            return stim.Tableau.from_circuit(self.circuit)
        sim = stim.TableauSimulator(seed=seed)
        sim.do_circuit(self.circuit)
        if op == "gates":
            return sim
        return sim.current_measurement_record()

    def prepare(self, op, n, state):
        if op == "pauli":
            from cells import pauli_string
            state["string"] = self.stim.PauliString(pauli_string(n))

    def records(self, out):
        return np.atleast_2d(np.asarray(out, np.uint8))

    def generators(self, op, out, n):
        if op == "gates":
            out = out.current_inverse_tableau().inverse()
        x = np.zeros((n, n), bool)
        z = np.zeros((n, n), bool)
        sign = np.zeros(n, bool)
        for i in range(n):
            p = out.z_output(i)
            x[i], z[i] = p.to_numpy()
            sign[i] = p.sign.real < 0
        return x, z, sign

    def pauli(self, out):
        return str(out).replace("_", "I")


class Sdim:
    def __init__(self, job, text):
        if job["op"] == "pauli":
            raise NotSupported("sdim has no call that conjugates a Pauli string by a circuit")
        from sdim import Program
        from sdim.stim_io import from_stim
        self.Program, self.circuit = Program, from_stim(text)
        names = [o.name for o in self.circuit.operations if o.name in ("M", "M_X", "RESET")]
        self.columns = [k for k, name in enumerate(names) if name != "RESET"]

    def versions(self):
        import sdim
        import sdim._backend as backend
        if backend.backend() != "native":
            raise RuntimeError("the compiled part of sdim is not built")
        return {"sdim": sdim.__version__, "backend": backend.report(), "file": sdim.__file__}

    def prepare(self, op, n, state):
        state["program"] = None

    def call(self, op, seed, state):
        program = state["program"]
        if program is None:
            program = state["program"] = self.Program(self.circuit)
        if op in SHOTS:
            shots, calls = SHOTS[op]
            for _ in range(calls):
                out = program.sample_measurements(shots, dtype="auto")
            return out
        if op == "oneshot":
            return program.sample_measurements(1, method="tableau", dtype="auto")
        program.simulate()
        if op == "generators":
            return program.stabilizer_tableau
        return program

    def records(self, out):
        return np.asarray(out)[:, self.columns].astype(np.uint8)

    def generators(self, op, out, n):
        t = out.stabilizer_tableau if op == "gates" else out
        x = np.asarray(t.x_block).T.astype(bool)          # sdim's generators are the columns
        z = np.asarray(t.z_block).T.astype(bool)
        sign = (np.asarray(t.phase_vector) - (x & z).sum(1)) % 4      # phase is a power of i on X^x Z^z
        if np.any(sign & 1):
            raise ValueError("a generator is not Hermitian")
        return x, z, sign == 2


class Ultsim:
    def __init__(self, job, text):
        sys.path.append(job["ultsim"])
        import stim
        import ultsim
        self.u = ultsim
        if ultsim.BACKEND != "c":
            raise RuntimeError("ultsim's C kernels are not in use")
        self.circuit = ultsim.Circuit.from_stim(stim.Circuit(text))

    def versions(self):
        return {"ultsim": "bd94cf3bca7cc99a901e1ce87ffa7eef307deae3", "backend": self.u.BACKEND,
                "threads": self.u.get_threads()}

    def prepare(self, op, n, state):
        if op == "pauli":
            state["string"] = self.u.PauliString.from_codes(_codes(n).tobytes())

    def call(self, op, seed, state):
        u = self.u
        if op in SHOTS:
            result = state.get("result")
            if result is None:
                result = state["result"] = u.simulate(self.circuit)
            shots, calls = SHOTS[op]
            for k in range(calls):
                out = result.sample(shots, seed=seed + k)
            return out
        if op == "pauli":
            return u.conjugate(state["string"], self.circuit)
        if op == "generators":
            n = self.circuit.num_qubits
            rows = u.PauliRows(n, n)                       # Z_0 .. Z_{n-1}
            q = np.arange(n)
            rows.Z[q, q >> 6] = np.uint64(1) << (q & 63).astype(np.uint64)
            return rows.apply(self.circuit)
        if op == "gates":
            return u.StabilizerConfiguration(self.circuit.num_qubits).run(self.circuit)
        return u.simulate(self.circuit, symbolic=False, seed=seed).values

    def records(self, out):
        return np.atleast_2d(np.asarray(out, np.uint8))[:, self.circuit.stim_record]

    def generators(self, op, out, n):
        x, z, k = out.to_arrays()
        if op == "gates":
            x, z, k = x[n:], z[n:], k[n:]                 # the first n rows are the destabilizers
        return x.astype(bool), z.astype(bool), np.asarray(k) % 4 == 2

    def pauli(self, out):
        return str(out)


class Symbols:
    """sdim with one run kept as forms of its random outcomes, and Pauli strings through the circuit."""

    def __init__(self, job, text):
        from sdim.stim_io import from_stim
        from sdim._pauli_run import PauliRun
        from sdim._pauli_string import PauliString
        from sdim._symbol_run import SymbolRun
        self.PauliRun, self.PauliString, self.SymbolRun = PauliRun, PauliString, SymbolRun
        self.circuit = from_stim(text)

    versions = Sdim.versions

    def prepare(self, op, n, state):
        if op == "pauli":
            from cells import pauli_string
            state["string"] = self.PauliString.from_text(pauli_string(n))
        if op in ("gates", "generators"):
            state["z"] = self.PauliString(np.zeros((n, n), np.int64), np.eye(n, dtype=np.int64))

    def call(self, op, seed, state):
        if op in SHOTS or op == "oneshot":
            forms = state.get("forms")
            if forms is None or op == "oneshot":            # one shot keeps nothing
                forms = state["forms"] = self.SymbolRun(self.circuit, resets=False)
            shots, calls = SHOTS.get(op, (1, 1))
            for k in range(calls):
                out = forms.sample(shots, seed + k)
            return out
        run = state.get("run")
        if run is None:
            run = state["run"] = self.PauliRun(self.circuit)
        return state["string" if op == "pauli" else "z"].after(run)

    def records(self, out):
        return np.asarray(out, np.uint8)

    def generators(self, op, out, n):
        x, z = out.x.astype(bool), out.z.astype(bool)
        sign = (np.asarray(out.phase) - (x & z).sum(1)) % 4     # phase is a power of i on X^x Z^z
        if np.any(sign & 1):
            raise ValueError("a generator is not Hermitian")
        return x, z, sign == 2

    def pauli(self, out):
        return str(out).replace("_", "I")


class OneShot(Sdim):
    """One noiseless shot by its own call of a later branch, sdim._symbol_run.one_shot."""

    def __init__(self, job, text):
        if job["op"] != "oneshot":
            raise NotSupported("one shot only")
        from sdim._symbol_run import one_shot
        from sdim.stim_io import from_stim
        self.one_shot, self.circuit = one_shot, from_stim(text)

    def prepare(self, op, n, state):
        pass

    def call(self, op, seed, state):
        return self.one_shot(self.circuit, seed, resets=False)

    def records(self, out):
        return np.atleast_2d(np.asarray(out, np.uint8))


class Direct:
    """
    The short entries of a later branch, sdim._pauli_direct, on strings and generators. A string
    goes in and out as one byte a qubit, x + 2 z, which are also ultsim's codes. Generators come
    out as rows of bits. sdim counts phases on X^x Z^z. With `signs` the call also turns them into
    the signs of the letters I, X, Y and Z, which is what ultsim returns.
    """

    signs = False

    def __init__(self, job, text):
        if job["op"] not in ("pauli", "generators"):
            raise NotSupported("strings and generators only")
        from sdim import _pauli_direct, _pauli_rows, _pauli_run    # noqa: F401  (loaded before timing)
        from sdim.stim_io import from_stim
        self.direct, self.PauliRun = _pauli_direct, _pauli_run.PauliRun
        self.circuit = from_stim(text)

    versions = Sdim.versions

    def prepare(self, op, n, state):
        if op == "pauli":
            state["codes"] = _codes(n)

    def call(self, op, seed, state):
        if op == "pauli":
            codes = state["codes"]
            out = codes.copy()
            run = state.get("run")
            gain = self.direct.string_through(self.circuit, out) if run is None else run.run(out)
            if gain is None:
                raise NotSupported("string_through left this circuit to PauliRun")
            if self.signs:
                gain = (np.count_nonzero(codes == 3) + gain - np.count_nonzero(out == 3)) % 4
            return out, gain
        run = state.get("run")
        if run is None:
            run = state["run"] = self.PauliRun(self.circuit)
        x, z, phase = self.direct.generators(run)
        if self.signs:
            phase = (phase - np.bitwise_count(x & z).sum(1, dtype=np.uint8)) & 3
        return x, z, phase

    def warm(self, op, state):
        """What a prepared string keeps. The new one reads the circuit and keeps nothing."""
        if op == "pauli":
            state["run"] = self.PauliRun(self.circuit)

    def generators(self, op, out, n):
        words, z, phase = out
        x, z = (np.unpackbits(part.view(np.uint8), axis=1, count=n, bitorder="little").astype(bool)
                for part in (words, z))
        letters = np.asarray(phase, np.int64)
        if not self.signs:
            letters = (letters - (x & z).sum(1)) % 4
        if np.any(letters & 1):
            raise ValueError("a generator is not Hermitian")
        return x, z, letters == 2

    def pauli(self, out):
        codes, phase = out
        if not self.signs:
            phase = (np.count_nonzero(_codes(len(codes)) == 3) + phase - np.count_nonzero(codes == 3)) % 4
        return {0: "+", 2: "-"}[int(phase)] + np.frombuffer(b"IXZY", np.uint8)[codes].tobytes().decode()


class DirectSigns(Direct):
    signs = True


def _codes(n):
    """The letters of cells.pauli_string(n) as one byte a qubit: 0 I, 1 X, 2 Z, 3 Y."""
    from cells import pauli_string
    letters = np.frombuffer(pauli_string(n).lstrip("+").encode(), np.uint8)
    table = np.zeros(128, np.uint8)
    table[list(b"IXZY")] = 0, 1, 2, 3
    return table[letters]


TOOLS = {"sdim-one-shot": OneShot, "sdim-direct": Direct, "sdim-direct-signs": DirectSigns, "sdim": Sdim, "sdim-symbols": Symbols, "sdim-batched": Sdim, "stim": Stim, "ultsim": Ultsim}


def _timed(f):
    t = time.perf_counter()
    f()
    return time.perf_counter() - t


def main() -> None:
    with open(sys.argv[1]) as f:
        job = json.load(f)
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[-job["threads"]:])
    with open(job["circuit"]) as f:
        text = f.read()
    op, n, seed = job["op"], job["n"], job["seed"]
    out = {"status": "ok"}
    try:
        tool = TOOLS[job["tool"]](job, text)
        del text
        out["versions"] = tool.versions()
        if job["tool"].startswith("sdim"):
            import random
            random.seed(seed)
            np.random.seed(seed)
        state = {}
        tool.prepare(op, n, state)
        if job.get("check"):
            _check_outputs(tool, job, op, n, seed, state)
        else:
            kept = {}
            out["new"] = _timed(lambda: kept.setdefault("out", tool.call(op, seed, state)))
            kept.clear()
            times = []
            if out["new"] < job["slow"]:
                if hasattr(tool, "warm"):
                    tool.warm(op, state)
                for _ in range(WARM if op in SHOTS else 0):
                    tool.call(op, seed, state)
                while len(times) < 3 or (sum(times) < 0.2 and len(times) < 200):
                    times.append(_timed(lambda: tool.call(op, seed, state)))
                out["prepared"] = statistics.median(times)
    except NotSupported as e:
        out = {"status": "not supported", "reason": str(e)}
    except MemoryError:
        out = {"status": "memory"}
    except Exception as e:
        out = {"status": "error", "reason": f"{type(e).__name__}: {e}"[:400]}
    print(json.dumps(out), flush=True)


def _check_outputs(tool, job, op, n, seed, state):
    """Outputs of the new call and of prepared ones, in the form check.py reads."""
    if op == "pauli":
        a = tool.pauli(tool.call(op, seed, state))
        if hasattr(tool, "warm"):
            tool.warm(op, state)                           # check the prepared way too
        b = tool.pauli(tool.call(op, seed + 1, state))
        np.savez(job["check"], pauli=np.array([a, b]))
    elif op in ("gates", "generators"):
        arrays = {}
        for k in range(2):
            x, z, s = tool.generators(op, tool.call(op, seed + k, state), n)
            arrays.update({f"x{k}": np.packbits(x, axis=1), f"z{k}": np.packbits(z, axis=1), f"s{k}": s})
        np.savez(job["check"], **arrays)
    elif op == "oneshot":
        rows = [tool.records(tool.call(op, seed + k, state))[0] for k in range(job["draws"])]
        np.savez(job["check"], rows=np.packbits(np.array(rows), axis=1), width=len(rows[0]))
    else:
        first = tool.records(tool.call(op, seed, state))
        second = tool.records(tool.call(op, seed + 1000, state))
        rows = np.concatenate([first, second])
        np.savez(job["check"], rows=np.packbits(rows, axis=1), width=rows.shape[1])


if __name__ == "__main__":
    main()
