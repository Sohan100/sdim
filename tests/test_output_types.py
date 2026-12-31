"""Every sampler in every output type that holds its values, against int64 with the same seed, in memory that held other values."""

import random
import sys

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _frame_forward, _poisson_kernel, _streams
from sdim.dem import DetectorErrorModel, ErrorMechanism

# Both sides of the largest q of each type, for values and for the sum of two values. 128 and 256 are not prime.
DIMENSIONS = 2, 3, 127, 128, 131, 251, 256, 257, 32749, 32771, 65521, 65537, 2147483629
TYPES = "auto", np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.uint64
# Up to 512 shots (sdim.program._FEW_SHOTS), or 4096 with a small output, take a way of their own, which never goes around the caches.
SHOTS = 3, 300, 1100
# Rows of 512 values share their first and last lines of memory with others when they go around the caches, rows of 4,224
# have more than _SHARED_ROW bytes in each type.
ROUNDS = 4, 33


def circuit_of(q, rounds, noise):
    """Rounds of 128 records, half of them random, with a detector for each record and three observables."""
    circuit, qudits = Circuit(64, q), list(range(64))
    for r in range(rounds):
        for gate in ("H", "M", "N1", "M") if noise else ("H", "M", "M"):
            circuit.add_gate(gate, qudits, **({"prob": 0.02, "noise_channel": "d"} if gate == "N1" else {}))
        for i in range(128):
            circuit.add_gate("DETECTOR", expr=f"rec[{128 * r + i}] - rec[{128 * r + (i + 64) % 128}]")
    for i in range(3):
        circuit.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{128 * rounds - 1 - i}] - rec[{128 * rounds - 65 - i}]")
    return circuit


def model_of(q, width):
    ring = [ErrorMechanism(0.05, [{i: 1, (i + 1) % width: q - 1, width + i % 3: 1}], f"m{i}") for i in range(width)]
    return DetectorErrorModel(q, width, 3, ring)


def into(sampler, shots, width):
    found = tuple(np.full((shots, columns), np.iinfo(sampler.dtype).max, sampler.dtype) for columns in (width, 3))
    sampler.sample_into(*found)
    return found


@pytest.fixture(params=((True, 1), (True, 4), (False, 1), (False, 4), (True, 1, True)),
                ids=lambda p: f"events={p[0]}, threads={p[1]}" + ", cleared" * (len(p) > 2))
def settings(request, monkeypatch):
    events, threads, *cleared = request.param
    monkeypatch.setattr(_streams, "EVENTS", events)
    # Small samples take the way of large ones past the caches and to the threads.
    monkeypatch.setattr(_backend, "_STREAM_BYTES", 1 << 16)
    monkeypatch.setattr(_backend, "_SHARED_STREAM_BYTES", 1 << 16)
    # With `cleared` they are cleared first instead, if they have few values.
    monkeypatch.setattr(_backend, "_SPARSE_STREAM_BYTES", 1 << 40 if cleared else 1 << 16)
    for name, module in list(sys.modules.items()):
        for count in ("thread_count", "_thread_count"):
            if name.startswith("sdim.") and hasattr(module, count):
                monkeypatch.setattr(module, count, lambda: threads)
    if threads > 1:
        monkeypatch.setattr(_frame_forward, "_THREAD_NS", 1)
        monkeypatch.setattr(_poisson_kernel, "_THREAD_NS", 1)
        monkeypatch.setattr(_poisson_kernel, "_SERIAL_NS", 0)
        monkeypatch.setattr("sdim._poisson_plan.SERIAL_NS", 0)
    # Arrays from the pool of buffers, whose pages were written before.
    usual = _backend.output_empty

    def used_before(shape, dtype):
        made = usual(shape, dtype)
        made.view(np.uint8).fill(255)
        return made

    monkeypatch.setattr(_backend, "output_empty", used_before)
    monkeypatch.setattr(_backend, "output_empty_warm", lambda shape, dtype: (used_before(shape, dtype), True))
    monkeypatch.setattr(_backend, "output_empty_pages", lambda shape, dtype: (used_before(shape, dtype), True, False))
    return monkeypatch


def check(call, q, names):
    """Compares call(dtype) in all types with int64. No value may be what the memory held."""
    def rows(dtype):
        random.seed(11)
        np.random.seed(11)
        made = call(dtype)
        return made if isinstance(made, tuple) else (made,)

    expected = rows(np.int64)
    for part in expected:
        assert part.dtype == np.int64 and part.min(initial=0) >= 0 and part.max(initial=0) < q, names
    for dtype in TYPES:
        if dtype != "auto" and np.iinfo(dtype).max < q - 1:
            continue
        found = rows(dtype)
        for one, other in zip(found, expected, strict=True):
            assert one.dtype == (np.min_scalar_type(q - 1) if dtype == "auto" else dtype), names
            assert np.array_equal(one, other), (*names, dtype)
    return expected


# Each call at composite q runs its reference shot anew, which takes seconds for the long circuit.
@pytest.mark.parametrize("q, rounds", [(q, r) for q in DIMENSIONS for r in ROUNDS if r == 4 or q not in (128, 256)])
def test_samples_of_circuits(q, rounds, settings):
    composite, usual, around = q in (128, 256), _backend.streams, []
    settings.setattr(_backend, "streams", lambda *size: around.append(usual(*size)) or around[-1])
    for noise in (True,) if composite else (False, True):
        program = Program(circuit_of(q, rounds, noise))
        # 0 takes the noisy records and the detectors from the forward run.
        for limit in (_frame_forward._LONG,) if composite else (_frame_forward._LONG, 0):
            settings.setattr(_frame_forward, "_LONG", limit)
            for shots in SHOTS[2 * composite:]:
                names = q, rounds, noise, limit, shots
                calls = {"records": lambda **how: program.sample_measurements(shots, **how),
                         "detectors": lambda **how: program.sample_detectors(shots, **how)}
                for name, call in calls.items():
                    expected = check(lambda dtype: call(dtype=dtype), q, (name, *names))
                    assert name == "detectors" or shots < 100 or len(np.unique(expected[0])) > min(q, 100) // 2
                    if q == 2:
                        random.seed(11)
                        np.random.seed(11)
                        packed = call(bit_packed=True)
                        for one, other in zip(packed if isinstance(packed, tuple) else (packed,), expected, strict=True):
                            assert np.array_equal(one, np.packbits(other, axis=1, bitorder="little")), (name, *names)
    assert composite or not _streams.EVENTS or any(around), "no sample went around the caches"


@pytest.mark.parametrize("q", (128, 130, 144, 256, 258, 32768, 32772, 65536, 65538))
def test_samples_of_circuits_at_composite_q(q, settings):
    """With the samplers that sdim._streams.COMPOSITE turns on."""
    settings.setattr(_streams, "COMPOSITE", True)
    usual, around = _backend.streams, []
    settings.setattr(_backend, "streams", lambda *size: around.append(usual(*size)) or around[-1])
    for noise in (False, True):
        program = Program(circuit_of(q, 4, noise))
        for shots in SHOTS:
            names = q, noise, shots
            expected = check(lambda dtype: program.sample_measurements(shots, dtype=dtype), q, ("records", *names))
            assert shots < 100 or len(np.unique(expected[0])) > 50
            check(lambda dtype: program.sample_detectors(shots, dtype=dtype), q, ("detectors", *names))
    assert not _streams.EVENTS or any(around), "no sample went around the caches"


@pytest.mark.parametrize("width", (512, 4224))
@pytest.mark.parametrize("q", DIMENSIONS)
def test_samples_of_error_models(q, width, settings):
    dem = model_of(q, width)
    for shots in SHOTS:
        expected = check(lambda dtype: dem.sample(shots, seed=5, dtype=dtype), q, ("sample", q, width, shots))
        made = check(lambda dtype: dem.compile_sampler(5, dtype).sample(shots), q, ("sampler", q, width, shots))
        given = check(lambda dtype: into(dem.compile_sampler(5, dtype), shots, width), q, ("sample_into", q, width, shots))
        for parts in (made, given):
            assert all(map(np.array_equal, parts, expected))
        if q == 2:
            for packed in (dem.sample(shots, seed=5, bit_packed=True), dem.compile_sampler(5).sample(shots, bit_packed=True)):
                for one, other in zip(packed, expected, strict=True):
                    assert np.array_equal(one, np.packbits(other, axis=1, bitorder="little"))
