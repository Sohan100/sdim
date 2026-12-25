"""
Tests of the whole blocks that `sdim.magic.MagicSampler.sample` draws eight at a time.

Once a sampler has drawn enough shots it makes a plan for this. The rows must be those of the compiled
Python walk for the same seed, dense and bit-packed, for every instruction set and thread count, and
the calls before and after the plan is made must continue one stream.
"""
from __future__ import annotations

import numpy as np
import pytest

from sdim import _backend, magic
from sdim.stim_io import from_stim

from .test_magic_model import noisy_memory
from .test_magic_postselect import check, cultivation
from .test_magic_sampler_options import noisy_protocol, spp_circuit

SIZES = (100, 300, 20_000, 1, 257, 9000)


def chain(pairs: int):
    """Two chain positions per pair, with faults that cancel on a chain and faults that only cut it."""
    text = ("RX 0 1 2\n" + "T 0\nX_ERROR(0.05) 0\nT_DAG 0\n" * pairs + "T 1\nX_ERROR(0.3) 1\nY_ERROR(0.2) 1\nT_DAG 1\n"
            "Z_ERROR(0.1) 2\nMX 0 1 2\nDETECTOR rec[-1]\nDETECTOR rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-2]\n")
    return magic.model(from_stim(text), merge=False)


def gauges(n: int):
    """Faults with up to n coins that several axes share."""
    sites = " ".join(map(str, range(n + 1)))
    axes = [f"Z{i}*Z{j}" for i in range(n + 1) for j in range(i)]
    text = "\n".join([
        f"RX {sites}", *(f"TPP {p}" for p in axes), f"X_ERROR(0.1) {sites}", "Y_ERROR(0.03) 0 2",
        *(f"TPP_DAG {p}" for p in reversed(axes)), f"MX {sites}",
        "DETECTOR rec[-1]", *(f"OBSERVABLE_INCLUDE({i}) rec[-{i + 2}]" for i in range(n)),
    ])
    return magic.model(from_stim(text), merge=False)


def wide(n: int, detectors: int):
    """n targets, of which the first ones are detectors. A row then starts its observables anywhere in two words."""
    sites, axes = " ".join(map(str, range(n))), " ".join(map(str, range(0, n, 5)))
    text = "\n".join([f"RX {sites}", f"T {axes}", f"X_ERROR(0.02) {sites}", f"T_DAG {axes}", f"Z_ERROR(0.03) {sites}",
                      f"MX {sites}", *(f"DETECTOR rec[-{i + 1}]" for i in range(detectors)),
                      *(f"OBSERVABLE_INCLUDE({i}) rec[-{detectors + i + 1}]" for i in range(n - detectors))])
    return magic.model(from_stim(text), merge=False)


def groups(n: int, size: int):
    """n axes with a gauge each. A fault makes `size` of them odd, another one a single axis."""
    sites = " ".join(map(str, range(n)))
    text = "\n".join([f"RX {sites}", f"T {sites}",
                      *(f"E(0.3) {' '.join(f'X{q}' for q in range(i, i + size))}" for i in range(0, n, size)),
                      f"X_ERROR(0.02) {sites}", f"T_DAG {sites}", f"MX {sites}",
                      *(f"DETECTOR rec[-{i + 1}]" for i in range(n - 1)), f"OBSERVABLE_INCLUDE(0) rec[-{n}]"])
    return magic.model(from_stim(text), merge=False)


def cut(n: int):
    """Two chain positions in a row on each of n Bell pairs, with two faults between them that may cancel there."""
    sites, others = " ".join(map(str, range(n))), " ".join(map(str, range(n, 2 * n)))
    links = "CX " + " ".join(f"{q} {q + n}" for q in range(n))
    text = "\n".join([f"RX {sites}", f"R {others}", links, f"X_ERROR(0.2) {sites}", f"T {sites}", f"X_ERROR(0.2) {sites}",
                      *(f"E(0.2) X{q} X{q + n}" for q in range(n)), f"T {sites}", f"S_DAG {sites}", links,
                      f"MX {sites}", f"M {others}", *(f"DETECTOR rec[-{i + 1}]" for i in range(2 * n - 1)),
                      f"OBSERVABLE_INCLUDE(0) rec[-{2 * n}]"])
    return magic.model(from_stim(text), merge=False)


MODELS = {
    "memory": lambda: magic.model(noisy_memory(2, 5, 4)),
    "protocol": lambda: magic.model(noisy_protocol(2)),
    "no axes": lambda: magic.model(spp_circuit(2)),
    "one word": lambda: chain(10),
    "two words": lambda: chain(50),
    "four words": lambda: chain(100),
    "three gauges": lambda: gauges(3),
    "six gauges": lambda: gauges(6),
    "10 coins at a time": lambda: groups(40, 10),
    "20 coins at a time": lambda: groups(60, 20),
    "faults that cancel in a run": lambda: cut(5),
    "64 detectors": lambda: wide(67, 64),
    "128 detectors": lambda: wide(128, 128),
    "no detectors": lambda: wide(70, 0),
    "60 detectors": lambda: wide(128, 60),
    "100 detectors": lambda: wide(128, 100),
    "cultivation_d5": lambda: magic.model(cultivation("cultivation_d5")),
    "color5_cultivation": lambda: magic.model(cultivation("color5_cultivation")),
    "ch_cultivation": lambda: magic.model(cultivation("ch_cultivation")),
}


@pytest.fixture
def lanes(monkeypatch):
    """Makes the plan at the first call, for every model and instruction set the extension has a kernel for."""
    if not _backend.native_available():
        pytest.skip("needs sdim._native")

    def plan(self, shots):
        if self._lanes is None:
            self._lanes = self._make_kept_plan(np.zeros(0, dtype=np.int64)) or False
        return self._lanes or None

    monkeypatch.setattr(magic.MagicSampler, "_lane_plan", plan)


def python_rows(model, dtype, sizes, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(magic, "_native_magic_walk", lambda *args: None)
        patch.setattr(magic.MagicSampler, "_shot_walk", lambda self: None)
        patch.setattr(magic.MagicSampler, "_lane_plan", lambda self, shots: None)
        sampler = magic.compile_sampler(model, seed=11, dtype=dtype)
        return [sampler.sample(shots) for shots in sizes]


def assert_rows(got, want, packed=False):
    for a, b in zip(got, want, strict=True):
        if packed:
            b = np.packbits(b != 0, axis=1, bitorder="little")
        assert a.shape == b.shape and a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
@pytest.mark.parametrize("name", MODELS)
def test_blocks_are_the_rows_of_the_python_walk(name, isa, lanes, monkeypatch):
    if isa not in _backend.native_supported_isas():
        pytest.skip(f"this CPU has no {isa}")
    model = MODELS[name]()
    monkeypatch.setattr(_backend, "native_isa", lambda: isa)
    for dtype in ("auto", np.int64):
        want = python_rows(model, dtype, SIZES, monkeypatch)
        for threads in (1, 3):
            dense, packed = [magic.compile_sampler(model, seed=11, dtype=dtype) for _ in range(2)]
            for shots, rows in zip(SIZES, want):
                assert_rows(dense.sample(shots, threads=threads), rows)
                assert_rows(packed.sample(shots, bit_packed=True, threads=threads), rows, packed=True)
            # The kernel does not take the outcome tables of the protocol.
            assert bool(dense._lanes) == bool(packed._lanes) == (name != "protocol")


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
@pytest.mark.parametrize("name", ["six gauges", "10 coins at a time", "20 coins at a time", "faults that cancel in a run"])
def test_kept_rows_are_the_filtered_rows(name, isa, monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    if isa not in _backend.native_supported_isas():
        pytest.skip(f"this CPU has no {isa}")
    monkeypatch.setattr(_backend, "native_isa", lambda: isa)
    assert "native" in check(MODELS[name](), sizes=(100, 9000, 257, 3000))


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
def test_the_plan_continues_the_stream(isa, monkeypatch):
    """The first calls come from the older walk, and the later ones from the plan where one is faster."""
    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    if isa not in _backend.native_supported_isas():
        pytest.skip(f"this CPU has no {isa}")
    monkeypatch.setattr(_backend, "native_isa", lambda: isa)
    model = magic.model(noisy_memory(2, 5, 4))
    sizes = (600, 66_900, 777, 66_900)
    want = python_rows(model, "auto", sizes, monkeypatch)
    sampler = magic.compile_sampler(model, seed=11, dtype="auto")
    assert_rows(sampler.sample(sizes[0]), want[0])
    assert sampler._lanes is (False if isa == "scalar" else None)
    for shots, rows in zip(sizes[1:], want[1:]):
        assert_rows(sampler.sample(shots), rows)
    assert sampler._lanes is not None and (isa != "avx512" or sampler._lanes)


@pytest.mark.parametrize("name", MODELS)
def test_the_plan_is_made_when_it_has_paid_for_itself(name, monkeypatch):
    """
    By the counts of the model a sampler never takes more than twice the time of the better way.

    The better way is the plan from the first call or no plan at all. This compares the estimates of `_lane_costs`,
    so no clock runs.
    """
    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    monkeypatch.setattr(_backend, "native_isa", lambda: "avx2")
    model = MODELS[name]()
    if model.dimension != 2:
        pytest.skip("the plan is for q = 2")
    rng = np.random.default_rng(1)
    mixed = rng.choice([1, 100, 256, 1000, 4096, 20_000], size=60).tolist()
    for sizes in ([1] * 700, [256] * 60, [1000] * 60, [100_000, 1000], mixed):
        sampler = magic.compile_sampler(model, seed=1, dtype="auto")
        build, draw, shot = sampler._lane_costs()
        assert build > 0 and draw > 0 and shot >= 0
        lost = 0.0  # what the plan would have saved on the draws without it
        for n in sizes:
            drawn = sampler._next_block
            sampler.sample(n)
            blocks = sampler._next_block - drawn
            # Without axes and with few probabilities the plan does not draw the large calls.
            saves = draw + shot * 256 * blocks if blocks and n <= sampler._lane_most else 0.0
            # Then `_lanes` is the plan, or False for a small model that the older walk always draws faster.
            assert (sampler._lanes is not None) == (saves > 0 and lost + saves >= build)
            if sampler._lanes is not None:
                break
            lost += saves
        # Without the plan from the start the sampler has lost less than the plan costs, and without it for good it
        # would have lost at least that.
        assert lost < build


def test_the_other_calls_share_the_stream(lanes):
    """Calls that list the faults or keep some shots take turns with block draws."""
    model = magic.model(cultivation("cultivation_d5"))
    a, b = [magic.compile_sampler(model, seed=3) for _ in range(2)]
    full = a.sample(9000)
    first = b.sample(3000)
    fired = b.sample(1000, return_fired=True)
    mask = np.arange(b.num_detectors)
    kept = b.sample(2000, postselect=mask)
    last = b.sample(3000)
    assert_rows(first, [rows[:3000] for rows in full])
    assert_rows(fired[:2], [rows[3000:4000] for rows in full])
    keep = ~full[0][4000:6000].any(axis=1)
    assert_rows(kept[:2], [rows[4000:6000][keep] for rows in full])
    assert_rows(last, [rows[6000:] for rows in full])


@pytest.mark.parametrize("packed", [False, True])
def test_the_rows_do_not_depend_on_what_the_memory_held(packed, lanes):
    """The arrays come from a pool of used buffers. The kernel and the partial blocks must write all of them."""
    model = magic.model(cultivation("cultivation_d5"))
    used, clean = [magic.compile_sampler(model, seed=5) for _ in range(2)]
    clean._lanes = False
    clean._lane_plan = lambda shots: None
    for shots in (5000, 5001, 4999, 256, 5100):
        for rows in used.sample(shots, bit_packed=packed):
            rows[...] = 255 if packed else 1  # goes back to the pool like this
        del rows
        clean.sample(shots, bit_packed=packed)
        assert_rows(used.sample(shots, bit_packed=packed), clean.sample(shots, bit_packed=packed))


@pytest.mark.parametrize("text", [
    "RX 0\nR 1\nT 0\nX_ERROR(0.02) 0\nX_ERROR(0.1) 1\nT_DAG 0\nMX 0\nM 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n",
    "RX 0\nR 1\nT 0\nZ_ERROR(0.02) 0\nX_ERROR(0.1) 1\nT_DAG 0\nMX 0\nM 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"])
def test_a_used_buffer_does_not_show(text):
    """The rows come from the output pool, where a buffer still holds what its last user wrote."""
    from sdim.stim_io import from_stim

    circuit = from_stim(text)
    for packed in (False, True):
        sampler, again = (magic.compile_sampler(circuit, seed=4, dtype="auto") for _ in range(2))
        want = []
        for _ in range(4):
            det, obs = sampler.sample(100_000, bit_packed=packed)
            want.append(det.copy())
            det[:] = 255
            del det, obs
        with _backend._without_pool():
            for rows in want:
                assert again.sample(100_000, bit_packed=packed)[0].tobytes() == rows.tobytes()


@pytest.mark.parametrize("nd, no", [(31, 2), (32, 1), (33, 5), (40, 88), (63, 65), (64, 64), (65, 3), (96, 1), (100, 28),
                                    (127, 1), (128, 0)])
def test_rows_of_every_width(nd, no, monkeypatch):
    """Every detector and observable is hit, next to a detector that a gauge coin decides."""
    from sdim.stim_io import from_stim

    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    n = nd + no
    text = (f"RX 0\nR {' '.join(map(str, range(1, n)))}\nT 0\nX_ERROR(0.1) 0\nT_DAG 0\nX_ERROR(0.01) {' '.join(map(str, range(1, n)))}\n"
            f"MX 0\nM {' '.join(map(str, range(1, n)))}\n"
            + "".join(f"DETECTOR rec[{t - n}]\n" for t in range(nd))
            + "".join(f"OBSERVABLE_INCLUDE({t}) rec[{nd + t - n}]\n" for t in range(no)))
    model = magic.model(from_stim(text))
    rows = {}
    for isa in _backend.native_supported_isas():
        monkeypatch.setattr(_backend, "native_isa", lambda isa=isa: isa)
        sampler = magic.compile_sampler(model, seed=5, dtype="auto")
        rows[isa] = sampler.sample(30_000)
        assert bool(sampler._lanes) == (isa in ("avx2", "avx512"))
    det, obs = rows.pop("scalar")
    assert det.any(axis=0).all() and obs.any(axis=0).all()
    for isa, (d, o) in rows.items():
        assert d.tobytes() == det.tobytes() and o.tobytes() == obs.tobytes(), isa


@pytest.mark.parametrize("word", [0, 1])
@pytest.mark.parametrize("shift", [0, 16, 32, 48])
def test_tables_tell_keys_apart_that_differ_in_sixteen_bits(word, shift):
    """A collision changes no row, only the time. Keys that differed in the top 16 bits alone shared an entry."""
    native = _backend._native()
    if native is None:
        pytest.skip("needs sdim._native")
    rng = np.random.default_rng(5)
    base = [int(v) for v in rng.integers(1, 1 << 63, size=2)]
    keys = []
    for part in rng.choice(1 << 16, size=2000, replace=False).tolist():
        key = list(base)
        key[word] = key[word] & ~(0xFFFF << shift) | part << shift
        keys.append(native.magic_table_hashes(*key))
    for hashes in zip(*keys):
        # 2000 random keys leave about 1970 of the 65536 places of a table taken.
        assert len({h & 0xFFFF for h in hashes}) > 1900


def test_a_small_call_starts_no_threads(monkeypatch):
    """The estimate of a shot at q = 2 follows its fault candidates, not the size of its rotations."""
    from pathlib import Path

    from sdim import _magic_sample
    from sdim.stim_io import from_stim
    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    text = (Path(__file__).parent / "testdata" / "xtim" / "xdem" / "cultivation_d5.stim").read_text()
    text = "\n".join(line for line in text.splitlines() if not line.startswith("OUTPUT_QUBITS"))
    sampler, one = [magic.compile_sampler(from_stim(text), seed=2) for _ in range(2)]
    if sampler._lane_plan(4096) is None:
        pytest.skip("this CPU has no plan")
    used, run = [], _magic_sample._run_tasks
    monkeypatch.setattr(_magic_sample, "_run_tasks", lambda task, n, threads: used.append(threads) or run(task, n, threads))
    mask = np.arange(sampler.num_detectors)
    for options in ({}, {"postselect": mask}):
        for shots, threads in ((1024, 1), (2048, 1), (1 << 18, 4)):
            used.clear()
            got = sampler.sample(shots, threads=4, **options)
            assert max(used, default=1) == threads
            for a, b in zip(got, one.sample(shots, threads=1, **options), strict=True):
                np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("q", [2, 3, 2147483629])
def test_a_given_number_of_threads_takes_the_walk_of_the_default(q, monkeypatch):
    """The large calls of a model without axes and with few probabilities, for which the plan is no gain."""
    if not _backend.native_available():
        pytest.skip("needs sdim._native")
    from sdim import Circuit, _magic_sample
    circuit = Circuit(3, q)
    for name, a in (("T", 0), ("T_INV", 0), ("H", 1)):
        circuit.add_gate(name, a)
    for a in range(3):
        circuit.add_gate("N1", a, prob=0.01 * (a + 1), noise_channel="d")
    circuit.add_gate("H_INV" if q > 2 else "H", 1)
    for a in range(3):
        circuit.add_gate("M", a)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
    sizes = (5000, 20_000, 70_000, 300)
    sampler = magic.compile_sampler(circuit, seed=5)
    want = [sampler.sample(n) for n in sizes]
    assert want[1][0].any()

    def numba_walk(*_):
        raise AssertionError("the call went to the numba walk")

    monkeypatch.setattr(_magic_sample, "draw", numba_walk)
    for threads in (1, 2, 4):
        sampler = magic.compile_sampler(circuit, seed=5)
        for n, rows in zip(sizes, want):
            assert_rows(sampler.sample(n, threads=threads), rows)
