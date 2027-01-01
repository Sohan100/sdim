"""The public flat DEM of a repeated circuit, compared with the walk through all its rows."""
import copy
import gc
import pickle
import random
import sys
import threading
import weakref
from unittest.mock import patch

import numpy as np
import pytest

from sdim import Circuit, _backend, dem
from sdim._codes import generated
from sdim.circuit import operations_of
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim

from .test_core_errors import _same_mechanisms
from .test_dem_fast_paths import _assert_same_model

_FEWEST_SAVED = dem._FEWEST_SAVED


@pytest.fixture(autouse=True)
def _small_circuits_fold(monkeypatch):
    """These tests are about the folded way, which circuits as small as most of theirs don't take."""
    monkeypatch.setattr(dem, "_FEWEST_SAVED", 0)


def _memory(q, seed):
    rng = random.Random(seed)
    head, body, tail = (Circuit(2, q) for _ in range(3))
    head.add_gate("M", [0, 1])
    for _ in range(rng.randrange(1, 4)):
        a = rng.randrange(2)
        body.add_gate("N1", a, noise_channel=rng.choice("fdp"), prob=rng.random() / 8)
        body.add_gate("N2", a, 1 - a, prob=0.01)
        body.add_gate(rng.choice(["CNOT", "CNOT_INV", "SWAP"]), a, 1 - a)
    body.add_gate("M", [0, 1])
    body.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
    body.add_gate("DETECTOR", expr="rec[-2] - rec[-4]")
    tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]", **({"label": "final"} if seed & 1 else {}))
    if seed & 2:
        body = body * 3 + body
    return head + body * rng.randint(7, 17) + tail


@pytest.mark.parametrize("q", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("merge", [False, True])
def test_repeated_model_matches_flat(q, seed, merge):
    circuit = _memory(q, seed)
    build = DetectorErrorModel.from_circuit
    with patch.object(dem, "_SHARE_COMPILES", False):
        flat = build(_memory(q, seed), merge=merge, check_dimension_prime=q != 4)
    with patch.object(dem, "_walked_lines", wraps=dem._walked_lines) as walk:
        for _ in range(3):
            actual = build(circuit, merge=merge, check_dimension_prime=q != 4)
            assert not actual.approximate
            _same_mechanisms(actual, flat)
            _assert_same_model(actual, flat)
        if _backend.native_available() and q != 4 and not seed & 1:
            assert walk.call_count == 2
    if q == 4:
        with pytest.raises(ValueError, match="prime dimension"):
            build(circuit, merge=merge)


def _text():
    return from_stim("REPEAT 31 {\nR 0\nX_ERROR(0.125) 0\nX_ERROR(0.0625) 0\nM 0\nDETECTOR rec[-1]\n}\n")


def test_repeated_model_fresh_results():
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    c = _text()
    build = DetectorErrorModel.from_circuit
    with patch.object(dem, "_SHARE_COMPILES", False):
        flat = build(_text())
    with patch.object(dem, "_walked_lines", wraps=dem._walked_lines) as walk:
        build(c)
        a, b = build(c), build(c)
        assert walk.call_count == 2
    a.mechanisms[0].probability = 0.0
    a.mechanisms[0].generators[0].clear()
    a.mechanisms.pop()
    a.detector_labels[0] = "changed"
    _assert_same_model(b, flat)
    _assert_same_model(build(c), flat)
    assert len(build(c, merge=False).mechanisms) == 62
    _assert_same_model(build(c), flat)
    c.add_gate("DETECTOR", expr="rec[-1]")
    assert build(c).num_detectors == 32
    _assert_same_model(b, flat)


def test_repeated_model_fallback():
    build = DetectorErrorModel.from_circuit
    with patch.object(dem, "_SHARE_COMPILES", False):
        flat = build(_text())
    c = _text()
    with patch.object(dem, "_walked_lines", return_value=None):
        _assert_same_model(build(c), flat)
    build(c)
    build(c)
    with _backend._without_native(), patch.object(dem, "_walked_lines", side_effect=AssertionError):
        _assert_same_model(build(c), flat)


@pytest.mark.parametrize("q", [2, 3, 5, 65537, 2147483629])
@pytest.mark.parametrize("repeat", [False, True])
def test_numeric_text_needs_only_one_read(q, repeat):
    if not _backend.native_available():
        pytest.skip("needs the native text reader")
    text = "R 0\nX_ERROR(0.125) 0\nM 0\nDETECTOR rec[-1]\n"
    if repeat:
        text = "REPEAT 11 {\n" + text + "}\n"
    text += "OBSERVABLE_INCLUDE(0) rec[-1]\n"
    c = from_stim(text, dimension=q)
    store = operations_of(c)
    unread = store.unread
    assert unread is not None
    build = DetectorErrorModel.from_circuit
    with patch.object(dem, "_SHARE_COMPILES", False):
        flat = build(from_stim(text, dimension=q))
    for _ in range(3):
        actual = build(c)
        _same_mechanisms(actual, flat)
        _assert_same_model(actual, flat)
        assert store.unread is unread


def test_no_walk_on_flat_store():
    c = _unit()
    with patch.object(dem, "_repeated_model", side_effect=AssertionError):
        for _ in range(3):
            assert len(DetectorErrorModel.from_circuit(c).mechanisms) == 1


def test_repeated_model_row_limit():
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    c = Circuit(1, 2)
    c.add_gate("I", 0)
    with pytest.raises(OverflowError):
        DetectorErrorModel.from_circuit(c * 2 ** 31)


def _unit():
    c = Circuit(1, 2)
    c.add_gate("RESET", 0)
    c.add_gate("N1", 0, noise_channel="f", prob=0.125)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    return c


@pytest.mark.parametrize("bad_gate", [False, True])
def test_repeated_model_does_not_compare_parameter_types(bad_gate):
    class Meta(type):
        __hash__ = type.__hash__

        def __eq__(self, other):
            if armed and other is dict:
                raise AssertionError("comparing a parameter's class called user code")
            return self is other

    class Expression(str, metaclass=Meta):
        pass

    armed = False
    c = Circuit(1, 2)
    if bad_gate:
        c.add_gate("T", 0)
    c.add_gate("RESET", 0)
    c.add_gate("N1", 0, noise_channel="f", prob=0.125)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr=Expression("rec[-1]"))
    c = c * 31
    armed = True
    if bad_gate:
        with pytest.raises(ValueError, match="does not support T"):
            dem.DetectorErrorModel.from_circuit(c)
    else:
        assert len(dem.DetectorErrorModel.from_circuit(c).mechanisms) == 31


@pytest.mark.parametrize("cyclic", [True, False])
def test_repeated_model_cache_releases_columns_with_owner(cyclic):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    c = _unit() * 31
    if cyclic:
        c._cycle = c
    build = dem.DetectorErrorModel.from_circuit
    build(c)
    a, b = build(c), build(c)
    c_ref = weakref.ref(c)
    probability = weakref.ref(a.__dict__["mechanisms"].probability)
    assert probability() is b.__dict__["mechanisms"].probability
    del c, a
    gc.collect()
    assert c_ref() is None
    assert probability() is not None
    assert len(b.mechanisms) == 31
    assert probability() is None


@pytest.mark.parametrize("q", (2, 3, 5))
@pytest.mark.parametrize("merge", (False, True))
@pytest.mark.parametrize("before_repeat", (False, True))
def test_repeated_model_reads_edited_parameters(q, merge, before_repeat):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    head, body = Circuit(1, q), Circuit(1, q)
    head.add_gate("M", 0)
    body.add_gate("N1", 0, noise_channel="f", prob=0.012)
    body.add_gate("M", 0)
    body.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    if before_repeat:
        params = operations_of(body)[0].params
    c = head + body * 43
    if not before_repeat:
        # This read writes the loop out, while keeping the earlier rows in store.short.
        params = operations_of(c)[1 + 3 * 7].params

    def probabilities():
        model = DetectorErrorModel.from_circuit(c, merge=merge)
        return [m.probability.hex() for m in model.mechanisms]

    old = [(0.012 / (1 - 1 / q)).hex()] * 43
    for _ in range(3):
        assert probabilities() == old
    params["prob"] = 0.041
    expected = old.copy()
    if before_repeat:
        expected = [(0.041 / (1 - 1 / q)).hex()] * 43
    else:
        expected[7] = (0.041 / (1 - 1 / q)).hex()
    assert probabilities() == expected
    params["prob"] = 1.0
    with pytest.raises(ValueError, match="fully mixing"):
        probabilities()
    params["prob"] = 0.012
    assert probabilities() == old


def _code(q, rounds=25):
    return generated("repetition_code:memory", distance=3, rounds=rounds, dimension=q, after_clifford_depolarization=0.01,
                     before_measure_flip_probability=0.02)


def _keeps_loops(model):
    held = model.__dict__["mechanisms"]
    return getattr(held, "lines", None) is not None and held.lines.walk is not None


def _looped(q=3, seed=0):
    circuit = _code(q)
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    with patch.object(dem, "_repeated_model", return_value=None):
        flat = DetectorErrorModel.from_circuit(_code(q))
    flat.mechanisms
    return circuit, flat


@pytest.mark.parametrize("q", [2, 3, 5])
@pytest.mark.parametrize("merge", [False, True])
def test_lines_are_written_out_when_read(q, merge, tmp_path):
    _looped(q)      # skips without the extension
    with patch.object(dem, "_repeated_model", return_value=None):
        flat = DetectorErrorModel.from_circuit(_code(q), merge=merge)

    def saved(model):
        model.write_to_file(tmp_path / "model.dem")
        return (tmp_path / "model.dem").read_bytes()

    def merged(model):
        model.merge_lines()
        return str(model)

    def rows(model):
        return [part.tolist() for part in model.compile_sampler(seed=4).sample(50)]

    def one_call(model):
        return [part.tolist() for part in model.sample(50, seed=4)]

    for read in (str, repr, saved, merged, rows, one_call, copy.copy, copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m)),
                 lambda m: m.to_lines(), lambda m: m.to_generator_lines(), lambda m: len(m.mechanisms)):
        model = DetectorErrorModel.from_circuit(_code(q), merge=merge)
        assert model.num_detectors == flat.num_detectors and model.num_observables == flat.num_observables
        assert model.detector_labels == flat.detector_labels and model.observable_labels == flat.observable_labels
        assert _keeps_loops(model)
        assert read(model) == read(copy.deepcopy(flat))
        assert not _keeps_loops(model)
        assert model.mechanisms is model.mechanisms
    assert DetectorErrorModel.from_circuit(_code(q), merge=merge) == flat


def test_flat_text_is_written_out_at_once():
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    model = DetectorErrorModel.from_circuit(from_stim("R 0\nX_ERROR(0.125) 0\nM 0\nDETECTOR rec[-1]\n"))
    assert not _keeps_loops(model)
    assert len(model.mechanisms) == 1


@pytest.mark.parametrize("merge", [False, True])
def test_folded_rounds_snapshot_shared_probabilities(merge):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    body = _unit()
    params = operations_of(body)[1].params
    circuit = body * 256
    assert dem._held_core(circuit) is not None
    params["prob"] = 0.25
    old = DetectorErrorModel.from_circuit(circuit, merge=merge)
    assert _keeps_loops(old)
    params["prob"] = 0.125
    new = DetectorErrorModel.from_circuit(circuit, merge=merge)
    assert [m.probability for m in old.mechanisms] == [0.5] * 256
    assert [m.probability for m in new.mechanisms] == [0.25] * 256
    # Reading an individual round can expose a dictionary independent of the original body.
    operations_of(circuit)[1 + 4 * 103].params["prob"] = 0.0625
    edited = DetectorErrorModel.from_circuit(circuit, merge=merge)
    with patch.object(dem, "_repeated_model", return_value=None):
        flat = DetectorErrorModel.from_circuit(circuit, merge=merge)
    _same_mechanisms(edited, flat)


def test_a_change_during_the_snapshot_retries_on_the_live_rows(monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    body = _unit()
    params = operations_of(body)[1].params
    circuit = body * 256
    build = dem._core_of_store

    def change(*args):
        made = build(*args)
        params["prob"] = 0.25
        return made

    monkeypatch.setattr(dem, "_core_of_store", change)
    model = DetectorErrorModel.from_circuit(circuit)
    assert [m.probability for m in model.mechanisms] == [0.5] * 256


def test_an_edit_after_the_call_does_not_change_the_lines():
    circuit, flat = _looped()
    model = DetectorErrorModel.from_circuit(circuit)
    for op in operations_of(circuit):
        if op.gate_name == "N1":
            op.params["prob"] = 0.5
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.25)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]")
    assert _keeps_loops(model)
    assert model == flat
    assert DetectorErrorModel.from_circuit(circuit) != flat


def test_threads_read_the_same_lines():
    circuit, flat = _looped()
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for i in range(30):
            models = [DetectorErrorModel.from_circuit(circuit) for _ in range(1 + i % 3)]
            start, seen = threading.Barrier(8), [None] * 8

            def read(k):
                start.wait()
                model = models[k % len(models)]
                held = model.__dict__["mechanisms"]
                seen[k] = held.target if k % 2 and type(held) is not list else model.mechanisms

            threads = [threading.Thread(target=read, args=(k,)) for k in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            assert all(found is not None for found in seen)
            assert all(model == flat for model in models)
            lists = [found for k, found in enumerate(seen) if type(found) is list and k % len(models) == 0]
            assert all(found is lists[0] for found in lists)
    finally:
        sys.setswitchinterval(interval)


class _StoppedWalk:
    """A walk whose writing out raises `error` once."""

    def __init__(self, walk, error):
        self.walk, self.error = walk, error

    def columns(self, *args):
        error, self.error = self.error, None
        if error is not None:
            raise error
        return self.walk.columns(*args)


@pytest.mark.parametrize("error", [KeyboardInterrupt, MemoryError])
def test_a_stopped_read_leaves_the_model_whole(error):
    circuit, flat = _looped()
    model = DetectorErrorModel.from_circuit(circuit)
    lines = model.__dict__["mechanisms"].lines
    lines.walk = _StoppedWalk(lines.walk, error())
    with pytest.raises(error):
        model.mechanisms
    assert _keeps_loops(model)
    assert model == flat


def test_a_read_stopped_at_any_line_leaves_the_model_whole():
    circuit, flat = _looped()
    from sdim import _model_store
    stops, at = 0, 0
    while True:
        model, count = DetectorErrorModel.from_circuit(circuit), 0

        def trace(frame, event, arg):
            nonlocal count
            if frame.f_code.co_filename != _model_store.__file__:
                return None
            if event == "line":
                count += 1
                if count == at + 1:
                    raise KeyboardInterrupt
            return trace

        before = sys.gettrace()
        sys.settrace(trace)
        try:
            model.mechanisms
            done = True
        except KeyboardInterrupt:
            done = False
        finally:
            sys.settrace(before)
        assert model == flat
        if done:
            break
        stops, at = stops + 1, at + 1
    assert stops > 15


def test_models_too_large_to_write_out_go_the_old_way():
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    with patch.object(dem, "_walked_lines", side_effect=AssertionError):
        assert dem._repeated_model(_unit() * (2 ** 25 + 1), True, None) is None
    # The last size that fits is one that the walk writes out, by its own count.
    lines = Circuit(1, 2)
    lines.add_gate("I", 0)
    assert dem._repeated_model(lines * 2 ** 27, True, None).mechanisms == []
    assert dem._repeated_model(lines * (2 ** 27 + 1), True, None) is None


@pytest.mark.parametrize("q", [2, 3, 5, 65537])
@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("task", ["repetition_code:memory", "surface_code:rotated_memory_x",
                                  "surface_code:unrotated_memory_z", "color_code:memory_xyz"])
def test_codes_give_the_same_lines(q, merge, task):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    if task.startswith("color") and q > 2:
        q = 2
    rng = random.Random(f"{q} {merge} {task}")
    for rounds in (2, 3, 7, 40, 41):
        noise = {name: rng.choice([0.0, 0.01, 0.3]) / 4 for name in (
            "after_clifford_depolarization", "before_round_data_depolarization", "before_measure_flip_probability",
            "after_reset_flip_probability")}
        circuit = generated(task, distance=3, rounds=rounds, dimension=q, **noise)
        circuit = circuit * rng.choice([1, 1, 2])
        model = DetectorErrorModel.from_circuit(circuit, merge=merge)
        with patch.object(dem, "_repeated_model", return_value=None):
            flat = DetectorErrorModel.from_circuit(circuit, merge=merge)
        assert _keeps_loops(model) or rounds < 40
        _same_mechanisms(model, flat)
        _assert_same_model(model, flat)


def _with_extras(q, rounds=30):
    """A memory with labels, texts without spaces and noise of class keys."""
    head, body, tail = (Circuit(2, q) for _ in range(3))
    head.add_gate("M", [0, 1])
    body.add_gate("N1", 0, pauli_probs={"X*": 0.03})
    body.add_gate("N2", 0, 1, prob=0.01)
    body.add_gate("CNOT", 0, 1)
    body.add_gate("M", [0, 1])
    body.add_gate("DETECTOR", expr="rec[-1]-rec[-3]-rec[-2]", label="first \u00e9\n")
    body.add_gate("DETECTOR", expr="rec[-2] - rec[-4]")
    tail.add_gate("DETECTOR", expr="rec[-2] - rec[-4]", label=None)
    tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]", label="end")
    return head + body * rounds + tail


def _flat(circuit, **options):
    with patch.object(dem, "_repeated_model", return_value=None), patch.object(dem, "_kept_model", return_value=None):
        model = DetectorErrorModel.from_circuit(circuit, **options)
    model.mechanisms
    return model


@pytest.mark.parametrize("q", [2, 3, 5, 7])
@pytest.mark.parametrize("merge", [False, True])
def test_labels_and_class_keys_keep_their_loops(q, merge, monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    monkeypatch.setattr(dem, "_LONG_ODD", 0)
    flat = _flat(_with_extras(q), merge=merge)
    assert flat.detector_labels[:3] == ["first \u00e9\n", "", "first \u00e9\n"] and flat.observable_labels == ["end"]
    circuit = _with_extras(q)
    models = [DetectorErrorModel.from_circuit(circuit, merge=merge) for _ in range(4)]
    for model in models:
        assert _keeps_loops(model)
        assert model.detector_labels == flat.detector_labels and model.observable_labels == flat.observable_labels
    models[2].detector_labels[0] = models[2].observable_labels[0] = "changed"
    models[1].observable_labels.clear()
    assert models[3] == flat == models[0]
    _same_mechanisms(models[3], flat)
    _assert_same_model(DetectorErrorModel.from_circuit(circuit, merge=merge), flat)
    assert pickle.loads(pickle.dumps(models[0])) == copy.deepcopy(models[3]) == flat


@pytest.mark.parametrize("first_model", [False, True])
def test_edited_labels_and_tables_are_read_again(first_model, monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    monkeypatch.setattr(dem, "_LONG_ODD", 0)
    body = Circuit(1, 3)
    body.add_gate("RESET", 0)
    body.add_gate("N1", 0, pauli_probs={"X*": 0.03})
    body.add_gate("M", 0)
    body.add_gate("DETECTOR", expr="rec[-1]", label="a")
    circuit, before = body * 30, _flat(body * 30)
    models = [DetectorErrorModel.from_circuit(circuit) for _ in range(3 * first_model)]
    models += [DetectorErrorModel.from_circuit(body * 30)]
    assert _keeps_loops(models[-1])
    operations = circuit.operations
    table = operations[1].params["pauli_probs"]
    table[next(iter(table))] = 0.05
    operations[3].params["label"] = "b"
    assert all(model == before for model in models)
    after = DetectorErrorModel.from_circuit(circuit)
    assert after.detector_labels[0] == "b" and after.mechanisms[0].probability != before.mechanisms[0].probability
    table[next(iter(table))] = 5.0
    with pytest.raises(ValueError):
        DetectorErrorModel.from_circuit(circuit)


@pytest.mark.parametrize("change", [
    {"label": 5}, {"label": ["a"]}, {"expr": "rec[-1] + 1"}, {"expr": "rec[-1]*rec[-1]"}, {"expr": "rec[-9]*2"},
    {"expr": "2*rec[-1]", "label": ""}, {"expr": "0*rec[-1]"}])
@pytest.mark.parametrize("q", [2, 3])
def test_odd_params_give_what_they_gave(q, change, monkeypatch):
    monkeypatch.setattr(dem, "_LONG_ODD", 0)

    def looped():
        body = Circuit(1, q)
        body.add_gate("RESET", 0)
        body.add_gate("N1", 0, noise_channel="f", prob=0.1)
        body.add_gate("M", 0)
        body.add_gate("DETECTOR", **{"expr": "rec[-1]", **change})
        return body * 20

    def result(build):
        try:
            model = build(looped())
            return model.mechanisms, model.detector_labels
        except Exception as error:
            return type(error), str(error)

    assert result(DetectorErrorModel.from_circuit) == result(_flat)


@pytest.mark.parametrize("probs", [{"X": 0.02, "XZ": 0.01, "Z": 0.03}, {"X": 0.02}])
def test_tables_of_pauli_keys_give_the_same_model(probs, monkeypatch):
    monkeypatch.setattr(dem, "_LONG_ODD", 0)

    def looped():
        body = Circuit(1, 2)
        body.add_gate("RESET", 0)
        body.add_gate("N1", 0, pauli_probs=probs)
        body.add_gate("M", 0)
        body.add_gate("DETECTOR", expr="rec[-1]", label="a")
        return body * 20

    assert DetectorErrorModel.from_circuit(looped()) == _flat(looped())


@pytest.mark.parametrize("part", [{"label": "a"}, {"probs": {"X*": 0.1}}])
def test_short_circuits_with_odd_params_go_the_way_without_folding(part):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")

    def looped(rounds):
        body = Circuit(1, 2)
        body.add_gate("RESET", 0)
        body.add_gate("N1", 0, **({"pauli_probs": part["probs"]} if "probs" in part else {"prob": 0.1}))
        body.add_gate("M", 0)
        body.add_gate("DETECTOR", expr="rec[-1]", **({"label": "a"} if "label" in part else {}))
        return body * rounds

    short, long = dem._LONG_ODD // 4 - 1, dem._LONG_ODD // 4
    assert not _keeps_loops(DetectorErrorModel.from_circuit(looped(short)))
    assert _keeps_loops(DetectorErrorModel.from_circuit(looped(long)))
    assert DetectorErrorModel.from_circuit(looped(long)) == _flat(looped(long))


class _Own(Circuit):
    pass


@pytest.mark.parametrize("noise", [{"prob": 0.1}, {"pauli_probs": {"X": 0.1, "Z": 0.02}}])
@pytest.mark.parametrize("own", [False, True])
def test_a_call_makes_no_instructions(own, noise):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    body = Circuit(1, 2)
    body.add_gate("RESET", 0)
    body.add_gate("N1", 0, **noise)
    body.add_gate("M", 0)
    body.add_gate("DETECTOR", expr="rec[-1]")
    circuit = _Own(1, 2) if own else Circuit(1, 2)
    circuit += body * 300
    assert type(circuit) is (_Own if own else Circuit)
    assert DetectorErrorModel.from_circuit(circuit) == _flat(body * 300)
    store = circuit.__dict__["operations"]
    assert type(store) is not list and not store.closed and (store.folded or store.short is not None)


def test_a_call_makes_no_instructions_of_a_text_with_an_ancilla():
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    circuit = from_stim("REPEAT 300 {\nR 0\nPAULI_CHANNEL_1(0.1,0.05,0.02) 0\nMPP X0*X0\nM 0\nDETECTOR rec[-1]\n}\n")
    assert DetectorErrorModel.from_circuit(circuit).num_detectors == 300
    assert not circuit.__dict__["operations"].closed


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("merge", [False, True])
@pytest.mark.parametrize("rounds, saved", [((12, 18), 127), ((11, 19), 128)])
def test_loops_fold_from_128_saved_calls_on(rounds, saved, merge, q, monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs the native error walk")
    monkeypatch.setattr(dem, "_FEWEST_SAVED", _FEWEST_SAVED)

    def circuit():
        four, five = Circuit(1, q), Circuit(1, q)
        for body in (four, five):
            body.add_gate("RESET", 0)
            body.add_gate("N1", 0, prob=0.1)
            body.add_gate("M", 0)
            body.add_gate("DETECTOR", expr="rec[-1]")
        five.add_gate("H", 0)
        return four * rounds[0] + five * rounds[1]

    looped = circuit()
    rows = operations_of(looped).rows
    assert _backend._native().loop_totals(rows)[1] - len(rows) // 32 == saved
    model = DetectorErrorModel.from_circuit(looped, merge=merge)
    assert _keeps_loops(model) == (saved >= 128)
    _assert_same_model(_flat(circuit(), merge=merge), model)


def test_a_small_text_folds_below_128_saved_calls(monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs the native error walk")
    monkeypatch.setattr(dem, "_FEWEST_SAVED", _FEWEST_SAVED)
    text = "REPEAT 10 {\nR 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\n}\n"
    model = DetectorErrorModel.from_circuit(from_stim(text))
    assert _keeps_loops(model)
    _assert_same_model(_flat(from_stim(text)), model)


@pytest.mark.parametrize("rounds, walks", [(7, 0), (8, 1)])
def test_loops_too_short_to_fold_go_the_way_without_folding(rounds, walks):
    if not _backend.native_available():
        pytest.skip("needs the native error walk")
    circuit = _code(3, rounds + 1)
    with patch.object(dem, "_walked_lines", wraps=dem._walked_lines) as walked:
        model = DetectorErrorModel.from_circuit(circuit)
    assert walked.call_count == walks
    _assert_same_model(_flat(_code(3, rounds + 1)), model)


@pytest.mark.parametrize("merge", [False, True])
def test_later_calls_on_a_circuit_with_labels_share_a_walk(merge, monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs the native error walk")
    monkeypatch.setattr(dem, "_LONG_ODD", 0)
    DetectorErrorModel.from_circuit(_with_extras(3), merge=merge)      # the call before is on another circuit
    circuit, block = Circuit(2, 3), Circuit(2, 3)
    block.add_gate("RESET", 0)
    block.add_gate("N1", 0, noise_channel="d", prob=0.1)
    block.add_gate("M", 0)
    block.add_gate("DETECTOR", expr="rec[-1]", label="a")
    circuit = circuit + block * 30
    with patch.object(dem, "_core_of_store", wraps=dem._core_of_store) as made:
        models = [DetectorErrorModel.from_circuit(circuit, merge=merge) for _ in range(4)]
        assert made.call_count == 2
        models[0].detector_labels[0] = "b"
        assert models[3].detector_labels == ["a"] * 30
        circuit.add_gate("RESET", 0)
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]", label="c")
        assert DetectorErrorModel.from_circuit(circuit, merge=merge).detector_labels == ["a"] * 30 + ["c"]
        assert made.call_count == 3


@pytest.mark.parametrize("q", [2, 3, 65537])
def test_few_qudits_of_many(q):
    def circuit(n, a, b):
        block = Circuit(n, q)
        block.add_gate("CNOT", a, b)
        block.add_gate("N2", a, b, prob=0.1)
        block.add_gate("M", b)
        block.add_gate("RESET", b)
        block.add_gate("DETECTOR", expr="rec[-1]")
        start = Circuit(n, q)
        start.add_gate("RESET", [a, b])
        return start + block * 40

    few, all_used = (DetectorErrorModel.from_circuit(circuit(*size)) for size in ((5000, 17, 4321), (2, 0, 1)))
    assert few.num_detectors == all_used.num_detectors == 40
    assert [(m.probability, m.generators) for m in few.mechanisms] == [
        (m.probability, m.generators) for m in all_used.mechanisms]


@pytest.mark.parametrize("q", [2, 3, 5, 65537])
@pytest.mark.parametrize("merge", [False, True])
def test_errors_that_reach_more_detectors_every_round(q, merge):
    n = 4
    block = Circuit(n + 1, q)
    for i in range(n - 1):
        block.add_gate("CNOT" if i % 2 else "CNOT_INV", i, i + 1)
    block.add_gate("N1", list(range(n)), noise_channel="d", prob=0.01)
    block.add_gate("RESET", n)
    block.add_gate("CNOT", n - 1, n)
    block.add_gate("M", n)
    block.add_gate("DETECTOR", expr="rec[-1]")
    start = Circuit(n + 1, q)
    start.add_gate("RESET", list(range(n + 1)))
    _assert_same_model(_flat(start + block * 60, merge=merge), DetectorErrorModel.from_circuit(start + block * 60, merge=merge))


@pytest.mark.parametrize("q", [2, 3])
def test_a_loop_beside_qudits_that_wait_for_a_detector(q):
    """The loop acts on one qudit of many. Errors of the others reach detectors behind the loop, or none."""
    def circuit(n, far):
        block, start, end = (Circuit(n, q) for _ in range(3))
        start.add_gate("RESET", list(range(n)))
        start.add_gate("N1", far, noise_channel="d", prob=0.05)
        block.add_gate("N1", 0, noise_channel="d", prob=0.01)
        block.add_gate("M", 0)
        block.add_gate("RESET", 0)
        block.add_gate("DETECTOR", expr="rec[-1]")
        inside = block * 12 + block
        end.add_gate("M", far)
        end.add_gate("DETECTOR", expr="rec[-1]")
        return start + block * 50 + inside * 9 + end + block * 20

    for n, far in ((3, 1), (400, 399)):
        model = DetectorErrorModel.from_circuit(circuit(n, far))
        assert model.num_detectors == 50 + 9 * 13 + 1 + 20
        _assert_same_model(_flat(circuit(n, far)), model)


def _sites(n, rounds, q, label, front=0):
    """`n` checks in a loop, each with a class table of its own and with `label` a label, behind `front` more checks."""
    def add(circuit, i):
        circuit.add_gate("RESET", 0)
        circuit.add_gate("N1", 0, pauli_probs={"X*": 0.01 + i * 1e-5})
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]", **({"label": f"site {i}"} if label else {}))

    head, block = Circuit(1, q), Circuit(1, q)
    for i in range(front):
        add(head, n + i)
    for i in range(n):
        add(block, i)
    return head + block * rounds


@pytest.mark.parametrize("label", [False, True])
@pytest.mark.parametrize("q", [2, 3])
def test_a_later_call_sees_every_edit_of_a_class_table(q, label, monkeypatch):
    if not _backend.native_available():
        pytest.skip("needs the native error walk")
    monkeypatch.setattr(dem, "_LONG_ODD", 0)
    circuit = _sites(2, 40, q, label)
    with patch.object(dem, "_walked_lines", wraps=dem._walked_lines) as walked:
        models = [DetectorErrorModel.from_circuit(circuit) for _ in range(5)]
        assert walked.call_count == 2
    _assert_same_model(_flat(_sites(2, 40, q, label)), models[4])
    before = models[4].mechanisms[0].probability
    tables = [value for p in operations_of(circuit).params if type(p) is tuple for value in p if type(value) is dict]
    first, second = tables
    (x,), z = first, (0, "*")
    assert x == ("*", 0)

    def check():
        try:
            want = _flat(circuit)
        except ValueError as error:
            with pytest.raises(ValueError) as caught:
                DetectorErrorModel.from_circuit(circuit)
            assert str(caught.value) == str(error)
        else:
            _assert_same_model(want, DetectorErrorModel.from_circuit(circuit))

    first[x] = 0.06
    check()
    check()
    first[x] = 0.01
    check()
    first[z] = 0.02                      # a key more
    check()
    second[z] = first.pop(z)          # the same entries in all, in another table
    check()
    del second[z]
    first[x] = np.float64(0.03)
    for _ in range(3):
        check()
    first[x] = np.array(0.03)            # its owner can change this value in place
    for _ in range(3):
        check()
    first[x][()] = 0.05
    check()
    first[x] = 2.0
    check()
    with pytest.raises(ValueError):
        DetectorErrorModel.from_circuit(circuit)
    first[x] = 0.01
    check()
    first[z] = first.pop(x)                 # another key with the same value
    check()
    check()
    assert models[4].mechanisms[0].probability == before


@pytest.mark.parametrize("label", [False, True])
def test_later_calls_split_no_class_table_again(label):
    if not _backend.native_available():
        pytest.skip("needs the native error walk")
    circuit = _sites(1100, 40, 3, label)
    models = [DetectorErrorModel.from_circuit(circuit) for _ in range(2)]
    with patch("sdim._core_errors._noise_rows", side_effect=AssertionError):
        models += [DetectorErrorModel.from_circuit(circuit) for _ in range(2)]
    assert models[3] == models[0] and models[3].detector_labels == models[0].detector_labels


@pytest.mark.parametrize("label", [False, True])
def test_many_params_in_front_of_a_loop_go_the_way_without_folding(label):
    if not _backend.native_available():
        pytest.skip("needs the native loop store")
    folded, flat = _sites(1, 2000, 3, label, front=10), _sites(1, 2000, 3, label, front=1200)
    assert _keeps_loops(DetectorErrorModel.from_circuit(folded))
    with patch.object(dem, "_repeated_model", side_effect=AssertionError):
        model = DetectorErrorModel.from_circuit(flat)
    assert not _keeps_loops(model) and model.num_detectors == 3200


def test_an_edit_or_another_merge_is_not_answered_from_the_kept_walk():
    if not _backend.native_available():
        pytest.skip("needs the native error walk")
    circuit = _code(3, 40)
    for merge in (True, True, True, False, True, True, False, False):
        _assert_same_model(_flat(_code(3, 40), merge=merge), DetectorErrorModel.from_circuit(circuit, merge=merge))
    other = copy.deepcopy(circuit)
    circuit.add_gate("N1", 0, prob=0.2)
    circuit.add_gate("M", 0)
    circuit.add_gate("RESET", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-1]")
    _assert_same_model(_flat(circuit), DetectorErrorModel.from_circuit(circuit))
    _assert_same_model(_flat(_code(3, 40)), DetectorErrorModel.from_circuit(other))
    circuit.num_qudits += 1
    _assert_same_model(_flat(circuit), DetectorErrorModel.from_circuit(circuit))


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("text", ["0*rec[-1]", "3*rec[-1]", "rec[-1]+0", "(rec[-1])", "rec[-1] *2", " rec[-1] ", "02 * rec[-1]"])
def test_odd_texts_in_loops_give_the_same_model(q, text):
    def circuit():
        block = Circuit(2, q)
        block.add_gate("RESET", 0)
        block.add_gate("N1", 0, noise_channel="d", prob=0.01)
        block.add_gate("M", 0)
        block.add_gate("DETECTOR", expr=text)
        return block * 40

    try:
        want = _flat(circuit())
    except (ValueError, SyntaxError) as error:
        with pytest.raises(type(error)) as caught:
            DetectorErrorModel.from_circuit(circuit())
        assert str(caught.value) == str(error)
    else:
        _assert_same_model(want, DetectorErrorModel.from_circuit(circuit()))
