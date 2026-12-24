"""
One cell of the large-size benchmark. It runs in a process of its own and prints one JSON line.

    python worker.py '{"tool": "sdim", "family": "rotated", "d": 101, "rounds": 101, "q": 2, "step": "det_1"}'

The tool is sdim, stim (which includes PyMatching for the decoder steps) or core (the circuit object of
sdim/_circuit_core.py, where a commit has it). `first` is the time of the first call in the process, `later` holds the
calls after it. A step that keeps its result on an object gets a new object for each call.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P = 0.001
# The most bytes that one call may return. More shots than that go through the call that gives them in parts.
MOST_BYTES = 1 << 30
TASKS = {"rotated": "surface_code:rotated_memory_z", "repetition": "repetition_code:memory"}
NOISE = {"after_clifford_depolarization": P, "before_round_data_depolarization": P,
         "before_measure_flip_probability": P, "after_reset_flip_probability": P}


def memory(field: str) -> float:
    """A field of /proc/self/status in MB."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024
    return 0.0


def reset_peak() -> None:
    with contextlib.suppress(OSError), open("/proc/self/clear_refs", "w") as f:
        f.write("5")


class Cell:
    def __init__(self, job: dict):
        self.job = job
        self.family, self.d, self.rounds = job["family"], job["d"], job.get("rounds") or job["d"]
        self.q, self.work = job.get("q", 2), Path(job["work"])
        self.threads = job.get("threads", 1)
        self.kept = {}

    def keep(self, name, make):
        if name not in self.kept:
            self.kept[name] = make()
        return self.kept[name]

    def file(self, suffix: str) -> Path:
        return self.work / f"{self.family}-d{self.d}-r{self.rounds}-q{self.q}{suffix}"

    def columns(self) -> int:
        """The number of detectors."""
        checks = self.d * self.d - 1 if self.family == "rotated" else self.d - 1
        return checks * self.rounds if self.family == "rotated" else checks * (self.rounds + 1)

    def records(self) -> int:
        if self.family == "clifford":
            return self.d
        data = self.d * self.d if self.family == "rotated" else self.d
        return (data - 1) * self.rounds + data

    def random_layers(self):
        """Ten layers of random gates on n qudits, each a one-qudit gate and a CNOT on random pairs."""
        import numpy as np
        rng = np.random.default_rng(5)
        for _ in range(10):
            kind = rng.integers(0, 3, self.d)
            order = rng.permutation(self.d)
            half = self.d // 2
            yield np.flatnonzero(kind == 0), np.flatnonzero(kind == 1), order[:half], order[half:2 * half]


# ----------------------------------------------------------------------------------------- sdim


def event_samplers(on: bool) -> None:
    """Turns the event samplers on or off, before sdim is imported."""
    for name in ("SDIM_DEM_EVENTS", "SDIM_FRAME_EVENTS"):       # the switches up to 2.0.2
        os.environ[name] = "1" if on else "0"
    try:
        from sdim import _streams
    except ImportError:
        return
    if hasattr(_streams, "EVENTS"):
        _streams.EVENTS = on


class Sdim(Cell):
    def __init__(self, job):
        super().__init__(job)
        if job.get("shepherd"):
            sys.path.insert(0, job["shepherd"])
        event_samplers(job["tool"] == "events")
        import numpy as np
        import sdim
        self.np, self.sdim = np, sdim
        self.wide = np.uint8 if self.q <= 256 else np.uint32
        self.packed = self.q == 2
        random.seed(7)
        np.random.seed(7)

    def new(self):
        if self.family == "clifford":
            c = self.sdim.Circuit(self.d, self.q)
            for h, p, a, b in self.random_layers():
                c.add_gates("H", h)
                c.add_gates("P", p)
                c.add_gates("CNOT", a, b)
            c.add_gates("M", self.np.arange(self.d))
            return c
        try:
            from sdim import _codes
        except ImportError:         # commits before the code circuits
            spec = importlib.util.spec_from_file_location("sdim._codes", HERE / "_codes.py")
            _codes = importlib.util.module_from_spec(spec)
            sys.modules["sdim._codes"] = _codes
            spec.loader.exec_module(_codes)
        return _codes.generated(TASKS[self.family], distance=self.d, rounds=self.rounds, dimension=self.q, **NOISE)

    def circuit(self):
        return self.keep("circuit", self.new)

    def dem_of(self, circuit):
        from sdim.dem import DetectorErrorModel
        return DetectorErrorModel.from_circuit(circuit)

    def dem(self):
        return self.keep("dem", lambda: self.dem_of(self.circuit()))

    # Each step returns (prepare, call). prepare runs before every call and isn't timed.
    def build(self):
        return None, lambda _: self.new()

    def read_stim(self):
        from sdim.stim_io import from_stim
        text = self.file(".stim").read_text()
        return None, lambda _: from_stim(text)

    def write_stim(self):
        from sdim.stim_io import to_stim
        return self.new, lambda c: len(to_stim(c))

    def read_chp(self):
        from sdim.circuit_io import read_circuit
        path = str(self.file(".chp"))
        if not os.path.exists(path):
            self.write_chp()[1](self.new())
        return None, lambda _: read_circuit(path)

    def write_chp(self):
        from sdim.circuit_io import write_circuit
        path = self.file(".chp")
        return self.new, lambda c: write_circuit(c, path.name, directory=str(path.parent)) and None

    def copy(self):
        return self.new, lambda c: c.copy()

    def join(self):
        return lambda: (self.new(), self.new()), lambda c: c[0] + c[1]

    def pickle(self):
        return self.new, lambda c: pickle.loads(pickle.dumps(c, 5))

    def shot_clean(self):
        from sdim import Program
        return lambda: self.new().without_noise(), lambda c: Program(c).sample_measurements(1, method="tableau")

    def shot_noisy(self):
        from sdim import Program
        return self.new, lambda c: Program(c).sample_measurements(1, method="tableau")

    def _draw(self, name: str, shots: int, columns: int):
        from sdim import Program
        program = Program(self.circuit())
        bits = 1 if self.packed else 8 * self.np.dtype(self.wide).itemsize
        chunk = max(1, min(shots, MOST_BYTES * 8 // (columns * bits)))
        if chunk < shots:
            iterate = getattr(program, "iter_" + name)

            def call(_):
                for part in iterate(shots, chunk_size=chunk, dtype="auto", bit_packed=self.packed):
                    del part
            self.job["chunk"] = chunk
            return None, call
        sample = getattr(program, "sample_" + name)
        return None, lambda _: sample(shots, dtype="auto", bit_packed=self.packed)

    def det(self, shots):
        return self._draw("detectors", shots, self.columns())

    def rec(self, shots):
        return self._draw("measurements", shots, self.records())

    def dem_build(self):
        return self.new, self.dem_of

    def dem_write(self):
        dem, path = self.dem(), self.file(".qdem")
        return None, lambda _: dem.write_to_file(str(path))

    def dem_read(self):
        from sdim.dem import DetectorErrorModel
        path = self.file(".qdem")
        self.dem().write_to_file(str(path))
        self.kept.clear()
        return None, lambda _: DetectorErrorModel.read_from_file(str(path))

    def dem_setup(self):
        # A model keeps its packed form, so each call gets a model that never sampled.
        return lambda: self.dem_of(self.circuit()), lambda m: m.compile_sampler(3, dtype="auto").sample(1)

    def dem_sample(self, shots):
        sampler = self.dem().compile_sampler(3, dtype="auto")
        return None, self._parts(lambda n: sampler.sample(n, bit_packed=self.packed), shots)

    def _parts(self, sample, shots):
        bits = 1 if self.packed else 8 * self.np.dtype(self.wide).itemsize
        chunk = max(1, min(shots, MOST_BYTES * 8 // (self.columns() * bits)))
        self.job["chunk"] = chunk

        def call(_):
            for at in range(0, shots, chunk):
                sample(min(chunk, shots - at))
        return call

    def _decoder(self, name):
        from shepherd.decoder import Decoder
        return lambda dem: Decoder.create(name).compile_decoder_for_dem(dem)

    def matching_setup(self):
        return lambda: self.dem_of(self.circuit()), self._decoder("pymatching")

    def union_find_setup(self):
        return lambda: self.dem_of(self.circuit()), self._decoder("union_find")

    def _decode(self, name, shots):
        decoder = self._decoder(name)(self.dem())
        detectors, _ = self.dem().compile_sampler(11, dtype="auto").sample(shots)
        if self.threads > 1:
            return None, lambda _: decoder._decode_shots_threads(detectors, self.threads)
        return None, lambda _: decoder.decode_shots(detectors)

    def matching(self, shots):
        return self._decode("pymatching", shots)

    def union_find(self, shots):
        return self._decode("union_find", shots)


class Core(Sdim):
    """The circuit object in C++."""

    def __init__(self, job):
        super().__init__(job)
        from sdim import _circuit_core
        self.engine = _circuit_core

    def core(self):
        held = self.engine.held_of(self.new())
        if held is None or held.core is None:
            raise ValueError("the object doesn't take this circuit")
        return held

    def _given(self, out):
        if out is None:
            raise ValueError("the object doesn't take this call")
        return out

    def read_stim(self):
        text = self.file(".stim").read_text()
        return None, lambda _: self._given(self.engine.core_of_text(text))

    def copy(self):
        return self.core, lambda h: h.copy()

    def shot_clean(self):
        return self.core, lambda h: self._given(self.engine.noiseless_shot(h.core, 5))

    def shot_noisy(self):
        return self.core, lambda h: self._given(self.engine.counted_shot(h.core, 5, h.objects))

    def det(self, shots):
        held = self.keep("held", self.core)
        call = self._parts(lambda n: self._given(self.engine.frame_shots(held.core, n, 5, "auto", held.objects)), shots)
        return None, call


# ----------------------------------------------------------------------------------------- Stim and PyMatching


class Stim(Cell):
    def __init__(self, job):
        super().__init__(job)
        if self.q != 2:
            raise ValueError("Stim is for q = 2")
        import stim
        self.stim = stim

    def new(self):
        if self.family == "clifford":
            c = self.stim.Circuit()
            for h, p, a, b in self.random_layers():
                c.append("H", h)
                c.append("S", p)
                pairs = [x for pair in zip(a.tolist(), b.tolist()) for x in pair]
                c.append("CX", pairs)
            c.append("M", range(self.d))
            return c
        return self.stim.Circuit.generated(TASKS[self.family], distance=self.d, rounds=self.rounds, **NOISE)

    def circuit(self):
        return self.keep("circuit", self.new)

    def build(self):
        return None, lambda _: self.new()

    def text(self):
        """Writes the text that both tools read."""
        return None, lambda _: self.file(".stim").write_text(str(self.circuit()))

    def read_stim(self):
        text = str(self.circuit())
        return None, lambda _: self.stim.Circuit(text)

    def write_stim(self):
        return self.new, lambda c: len(str(c))

    def copy(self):
        return self.new, lambda c: c.copy()

    def join(self):
        return lambda: (self.new(), self.new()), lambda c: c[0] + c[1]

    def pickle(self):
        return self.new, lambda c: pickle.loads(pickle.dumps(c, 5))

    def _shot(self, c):
        sim = self.stim.TableauSimulator(seed=5)
        sim.do_circuit(c)
        return len(sim.current_measurement_record())

    def shot_clean(self):
        return lambda: self.new().without_noise(), self._shot

    def shot_noisy(self):
        return self.new, self._shot

    def _parts(self, make, shots, columns):
        chunk = max(1, min(shots, MOST_BYTES * 8 // columns))
        self.job["chunk"] = chunk
        circuit = self.circuit()
        kept = []

        def call(_):
            if not kept:
                kept.append(make(circuit))
            for at in range(0, shots, chunk):
                kept[0].sample(min(chunk, shots - at), bit_packed=True)
        return None, call

    def det(self, shots):
        return self._parts(lambda c: c.compile_detector_sampler(seed=5), shots, self.columns())

    def rec(self, shots):
        return self._parts(lambda c: c.compile_sampler(seed=5), shots, self.records())

    def dem(self, **kw):
        return self.keep("dem", lambda: self.circuit().detector_error_model(**kw))

    def dem_build(self):
        # Without folding, as sdim's model has all rounds. dem_folded is Stim's default.
        return self.new, lambda c: c.detector_error_model(flatten_loops=True)

    def dem_folded(self):
        return self.new, lambda c: c.detector_error_model()

    def dem_write(self):
        dem, path = self.dem(flatten_loops=True), self.file(".dem")
        return None, lambda _: dem.to_file(str(path))

    def dem_read(self):
        path = self.file(".dem")
        self.dem(flatten_loops=True).to_file(str(path))
        self.kept.clear()
        return None, lambda _: self.stim.DetectorErrorModel.from_file(str(path))

    def dem_setup(self):
        return self.dem, lambda m: m.compile_sampler(seed=3).sample(1, bit_packed=True)

    def dem_sample(self, shots):
        dem = self.dem()
        # Stim holds the errors of a batch as well as its rows, so it gets smaller batches.
        return self._parts(lambda c: dem.compile_sampler(seed=3), shots, max(self.columns(), MOST_BYTES * 8 // 10_000))

    def matching_setup(self):
        import pymatching
        dem = self.dem(decompose_errors=True)
        return None, lambda _: pymatching.Matching.from_detector_error_model(dem)

    def matching(self, shots):
        import pymatching
        dem = self.dem(decompose_errors=True)
        decoder = pymatching.Matching.from_detector_error_model(dem)
        detectors = dem.compile_sampler(seed=11).sample(shots, bit_packed=True)[0]
        return None, lambda _: decoder.decode_batch(detectors, bit_packed_shots=True, bit_packed_predictions=True)


TOOLS = {"sdim": Sdim, "events": Sdim, "core": Core, "stim": Stim}


def main() -> None:
    job = json.loads(sys.argv[1])
    with contextlib.suppress(OSError), open("/proc/self/oom_score_adj", "w") as f:
        f.write("1000")         # a machine that runs out of memory ends this process and nothing else
    cell = TOOLS[job["tool"]](job)
    name, _, shots = job["step"].rpartition("_")
    if shots.isdigit():
        prepare, call = getattr(cell, name)(int(shots))
    else:
        prepare, call = getattr(cell, job["step"])()
    print("ready", flush=True)
    times, began = [], time.perf_counter()
    base = peak = 0.0
    while True:
        value = prepare() if prepare else None
        if not times:
            base = memory("VmRSS")
            reset_peak()
        start = time.perf_counter()
        out = call(value)
        times.append(time.perf_counter() - start)
        if len(times) == 1:
            peak = memory("VmHWM")
        del out, value
        spent = time.perf_counter() - began
        if job.get("once") or len(times) >= 200 or (len(times) >= 6 and spent > 0.3) or spent + times[-1] > job.get("budget", 20):
            break
    print(json.dumps({"first": times[0], "later": times[1:], "base_mb": base, "peak_mb": peak,
                      "chunk": job.get("chunk")}), flush=True)


if __name__ == "__main__":
    main()
