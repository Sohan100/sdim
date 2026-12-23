"""
sdim._native reads many plain detector expressions in one call (plain_record_templates and
plain_records_needed). It must give what _record_template and _records_needed give one at a time,
and leave every other spelling to them.
"""

import random
import subprocess
import sys

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, program


def _native():
    try:
        from sdim import _native
    except ImportError:
        pytest.skip("sdim._native is not built")
    if not hasattr(_native, "plain_record_templates"):
        pytest.skip("sdim._native is older than the plain detector parsers")
    return _native


_PIECES = ["rec[", "rec[-", "]", "0", "1", "2", "7", "12", "05", " ", "+", "-", "*", "(", ")", "rec", "x", "[", "i", "_",
           ".", "\u0663", "\n", "\t", "4611686018427387903", "4611686018427387904", "99999999999999999999"]


def _sources(rng):
    """Sums as from_stim and add_gate write them, then arbitrary strings of the same pieces."""
    out = ["0", "rec[0]", "rec[-1]", "rec[3] + rec[1]", "2*rec[4] + rec[4]", "rec[-2] - rec[-1]", "rec[-0]",
           "rec[0] + rec[-1]", "rec[-0002]", "2rec[1]", "rec [1]", "rec[ 1 ]", "rec[+1]", "rec[1][0]", "(rec[5])",
           "rec[00]", "", "rec[", "xrec[1]", "rec[1]x", "rec[1] + rec[2.5]", "(((rec[1]"]
    for _ in range(3000):
        sign = rng.choice(["", "-"])
        terms = [rng.choice(["", "2*", "3 * ", "(q - 1)*" if rng.random() < 0.05 else ""]) +
                 f"rec[{sign if rng.random() < 0.95 else '-'}{rng.randrange(0 if not sign else 1, 40)}]"
                 for _ in range(rng.randrange(1, 6))]
        out.append(rng.choice([" + ", " - ", "+"]).join(terms))
    for _ in range(6000):
        out.append("".join(rng.choice(_PIECES) for _ in range(rng.randrange(1, 10))))
    return list(dict.fromkeys(out))


def test_plain_templates_are_the_python_templates():
    native = _native()
    taken, cache = 0, {}
    for source in _sources(random.Random(1)):
        cache.clear()
        columns = native.plain_record_templates([source], cache, 1 << 14)
        if columns is None:
            continue
        taken += 1
        template = program._record_template(source)
        assert template is not None, source
        rewritten, arguments, needed, shift = template
        sources, source_of, needs, shifts, counts, flat = columns
        assert sources == [(rewritten, len(arguments))], source
        assert (source_of.tolist(), needs.tolist(), shifts.tolist()) == ([0], [needed], [shift]), source
        assert (counts.tolist(), flat.tolist()) == ([len(arguments)], list(arguments)), source
        assert cache == {source: (rewritten, tuple(arguments), needed, shift)}, source
    assert taken > 2000


def test_plain_templates_of_a_batch_share_sources():
    native = _native()
    batch = ["rec[9] + rec[2]", "rec[1] + rec[0]", "rec[-3]", "rec[5] + rec[5]"]
    cache = {}
    sources, source_of, needs, shifts, counts, flat = native.plain_record_templates(batch, cache, 4)
    assert cache == {s: (r, tuple(a), n, h) for s in batch for r, a, n, h in [program._record_template(s)]}
    assert sources == [("rec[0] + rec[1]", 2), ("rec[0]", 1), ("rec[0] + rec[0]", 1)]
    assert source_of.tolist() == [0, 0, 1, 2]
    assert needs.tolist() == [10, 2, 3, 6] and shifts.tolist() == [0, 0, 1, 0]
    assert counts.tolist() == [2, 2, 1, 1] and flat.tolist() == [9, 2, 1, 0, 0, 5]
    for bad in ("0", "rec[i]", 3):
        assert native.plain_record_templates(batch + [bad], {}, 100) is None
    # A batch larger than the cache stays out of it, and a full cache is emptied before an entry.
    cache = {"other": None}
    assert native.plain_record_templates(batch, cache, 3) is not None and cache == {"other": None}
    cache = dict.fromkeys("abcd")
    assert native.plain_record_templates(batch[:2], cache, 4) is not None and list(cache) == batch[:2]


def test_plain_records_needed_is_records_needed():
    native = _native()
    taken = 0
    for source in _sources(random.Random(2)):
        needs = native.plain_records_needed([source])
        if needs is None:
            continue
        taken += 1
        assert needs.dtype == np.int64 and needs.tolist() == [program._records_needed(source)], source
    assert taken > 2000


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_samples_do_not_depend_on_the_batched_parser(monkeypatch, q):
    _native()

    def circuit():
        c = Circuit(6, q)
        records = 0
        for r in range(120):
            for a in range(3):
                c.add_gate("H", a)
                c.add_gate("N1", a, noise_channel="d", prob=0.05)
                c.add_gate("M", a)
                c.add_gate("RESET", a)
                expr = f"rec[{records}]" if r == 0 else f"rec[{records}] + {q - 1}*rec[{records - 3}]"
                c.add_gate("DETECTOR", expr=expr if r % 7 else f"rec[-1] - rec[-{min(records + 1, 4)}]")
                records += 1
        c.add_gate("LOGICAL_OBSERVABLE", expr=" + ".join(f"rec[{k}]" for k in range(0, records, 3)))
        return c

    built = circuit()

    def outcomes():
        program._detector_caches()[0].clear()
        random.seed(q)
        np.random.seed(q % (2 ** 32))
        out = Program(built).sample_detectors(64, dtype="int64")
        return [a.tobytes() for a in out]

    batched = outcomes()
    monkeypatch.setattr(program, "_STOCK_RECORD_TEMPLATE", None)
    monkeypatch.setattr(program, "_STOCK_NEEDED_CACHED", None)
    assert outcomes() == batched


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_native_linear_targets_are_the_numba_kernel(q):
    native = _native()
    rng = np.random.default_rng(q % 1000)
    num_records, shots, targets = 30, 200, 17
    lengths = rng.integers(0, 6, targets)
    offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
    rows = rng.integers(0, num_records, offsets[-1]).astype(np.int64)
    coefs = rng.integers(0, q, offsets[-1]).astype(np.int64)
    coefs[::3], coefs[1::3] = 1, q - 1
    consts = rng.integers(0, q, targets).astype(np.int64)
    cols = rng.permutation(targets + 2)[:targets].astype(np.int64)
    linear = (offsets, rows, coefs, consts, cols)
    for record_type in (np.int32, np.int64):
        records = rng.integers(0, q, (num_records, shots)).astype(record_type)
        for dtype in (np.uint8, np.uint16, np.uint32, np.int32, np.int64):
            want = np.zeros((shots, targets + 2), dtype)
            program._linear_targets(records, *linear, q, np.empty(program._DETECTOR_TILE, np.int64), want)
            for isa in native.supported_isas():    # the module's own list: SDIM_NO_NATIVE empties _backend's
                got = np.zeros_like(want)
                native.frame_linear_targets(records, *linear, q, got, isa)
                np.testing.assert_array_equal(got, want, err_msg=isa)
    with pytest.raises(ValueError):
        native.frame_linear_targets(records, offsets, rows + num_records, coefs, consts, cols, q, got, "scalar")
    with pytest.raises(ValueError):
        native.frame_linear_targets(records, offsets, rows, coefs, consts, cols + 2, q, got[:, :2].copy(), "scalar")


@pytest.mark.parametrize("q", [3, 65537])
def test_a_few_samples_at_odd_q_do_not_load_numba(q):
    """The one case that takes the native pass: in a process that has numba, _linear_targets runs."""
    _native()
    if _backend.native_isa() is None:
        pytest.skip("SDIM_NO_NATIVE=1: the detector values come from numba")
    code = f"""
import sys
from sdim import Circuit, Program

circuit = Circuit(2, {q})
circuit.add_gate("H", 0)
circuit.add_gate("CNOT", 0, 1)
circuit.add_gate("N1", 1, prob=0.5)
circuit.add_gate("M", 0)
circuit.add_gate("M", 1)
for c in range(1, 301):    # one shot of many detectors goes through the pass over linear rows
    circuit.add_gate("DETECTOR", expr=f"{{c}}*rec[-2] - {{c}}*rec[-1]")
detectors = Program(circuit).sample_detectors(1, dtype="int64")[0]
assert detectors.shape == (1, 300), detectors.shape
assert (detectors == detectors[:, :1] * list(range(1, 301)) % {q}).all()
assert "numba" not in sys.modules, "numba was loaded"
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
