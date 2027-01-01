"""
Tasks whose circuit repeats many rounds (`shepherd._loop_task`) against the written-out model: the ids, the law of the shots, the
counts of errors, and what users do with a task: pickles, copies, edits of the circuit, stops and results files.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import pickle
import random
import re
import signal
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from sdim import Circuit  # noqa: E402
from sdim._backend import _without_native  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402
from sdim.stim_io import from_stim  # noqa: E402
from test_from_circuit import random_circuit  # noqa: E402

from shepherd import _loop_task, collect  # noqa: E402
from shepherd._loop_task import LoopModel  # noqa: E402
from shepherd.collect import _missing_cache_entries, _worker_task  # noqa: E402
from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders import _folded, _from_circuit  # noqa: E402
from shepherd.decoders._folded import _Folded  # noqa: E402
from shepherd.decoders._jit import sdim_native  # noqa: E402
from shepherd.stats import read_stats_file  # noqa: E402
from shepherd.task import STRONG_ID_SCHEMA, Task, _decoder_version  # noqa: E402
from shepherd.worker import WorkerState, _get_compiled, run_batch, run_fault_count_batch  # noqa: E402

native = pytest.mark.skipif(not hasattr(sdim_native(), "LoopText"), reason="sdim._native without LoopText")
DECODERS = ("union_find", "pymatching")


@pytest.fixture
def always(monkeypatch):
    """The short graph wherever it can be used, however short the loop is."""
    monkeypatch.setattr(_from_circuit, "_FEWEST", dict.fromkeys(_from_circuit._FEWEST, (0, 0)))
    monkeypatch.setattr(_folded, "_LONGEST", 24)
    monkeypatch.setattr(_loop_task, "_FEWEST", 1)
    monkeypatch.setattr(_loop_task, "_SMALLEST", 0)
    monkeypatch.setattr(_loop_task, "_MOST_LEFT", 1)


def id_before(task: Task) -> str:
    """`Task.strong_id` as it was written before a task could keep its loop, from the model of `from_circuit`."""
    payload = {"schema": STRONG_ID_SCHEMA, "dem": str(DetectorErrorModel.from_circuit(task.circuit)), "decoder": task.decoder,
               "decoder_version": _decoder_version(task.decoder), "postselection": list(task.postselection),
               "json_metadata": task.json_metadata}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def other_circuit(seed: int, q: int, passes: int) -> Circuit:
    """Loops with what `random_circuit` lacks: labels, tables of probabilities, observables in the rounds, no detectors."""
    rng = random.Random(seed)
    n = rng.randint(1, 3)
    body, tail = Circuit(n + 1, q), Circuit(n + 1, q)
    for i in range(n):
        if rng.random() < 0.5:
            body.add_gate("N1", i, pauli_probs={(1, 0): 0.01, (0, 1): rng.uniform(0.001, 0.01)})
        body.add_gate("N1", i, prob=rng.uniform(0.001, 0.02), noise_channel=rng.choice("dfp"))
        body.add_gate("CNOT", i, n)
    body.add_gate("M", n)
    kind = rng.randrange(5)
    label = {"label": rng.choice(["check", 'a "label"\n', "\u00e9 1", ""])} if rng.random() < 0.6 else {}
    if kind:
        body.add_gate("DETECTOR", expr=f"rec[-1] + {q - 1}*rec[-2]", **label)
    if kind == 1:
        body.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    if kind == 2:
        body.add_gate("RESET", n)
    head = Circuit(n + 1, q)
    head.add_gate("M", n)
    for i in range(n):
        tail.add_gate("M", i)
    if rng.random() < 0.5:
        tail.add_gate("DETECTOR", expr="rec[-1]", label="the last one")
    if rng.random() < 0.7:
        tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]", **label)
    return head + body * passes + tail


# -- the id --------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("part", range(8))
def test_the_id_is_that_of_the_written_out_model(always, part):
    """Circuits with one loop, several and none, whose numbers get another digit on the way."""
    kept = 0
    for seed in range(part * 1000, part * 1000 + 30):
        rng = random.Random(seed)
        q, passes = rng.choice((2, 3, 5)), rng.choice((1, 5, 14, 40, 130, 420))
        make = other_circuit if seed % 3 == 0 else random_circuit
        circuit = make(seed, q, passes)
        task = Task(circuit, rng.choice(("union_find", "pymatching", "none", "mine")),
                    json_metadata=rng.choice((None, {"p": 0.1, "a": '",\u00e9'}, [1, "dem"])))
        want = id_before(task)
        assert task.strong_id() == want, seed
        kept += isinstance(task._model(), LoopModel)
        # The model that comes out of the task then is that of `from_circuit`.
        assert str(task.dem()) == str(DetectorErrorModel.from_circuit(circuit)), seed
        assert task.strong_id() == Task(circuit, task.decoder, task.json_metadata, detector_error_model=task.dem()).strong_id()
    assert kept or not hasattr(sdim_native(), "LoopText")


@native
def test_the_text_in_pieces(always):
    """Pieces of any size are the escaped text, and a loop of a thousand passes and more is not written out for it."""
    from sdim import _loop_model
    for seed, q in ((1, 2), (4, 3), (9, 5)):
        circuit = random_circuit(seed, q, 1500)
        model = _loop_task.model_of(circuit)
        want = json.dumps(str(DetectorErrorModel.from_circuit(circuit)))[1:-1].encode()
        for size in (1, 1000, 1 << 20):
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(_loop_model, "_PIECE", size)
                pieces = list(model.text_pieces())
            assert b"".join(pieces) == want
        assert len(pieces) < 5


@native
def test_a_text_that_does_not_go_on_is_refused():
    few = "ERROR(0.1) D0=1 # N1[d]@1:q0\nERROR(0.1) D1=1 # N1[d]@3:q0\nERROR(0.1) D2=1 # N1[d]@5:q0\n"
    more = few + "ERROR(0.1) D3=1 # N1[d]@7:q0\n"
    made = sdim_native().LoopText(few, more, 1, 9)
    assert made.fits
    text = b"".join(iter(lambda: made.next(1), b"")).decode()
    assert text == "".join(f"ERROR(0.1) D{i}=1 # N1[d]@{2 * i + 1}:q0\\n" for i in range(12))
    changed = [more.replace("D3=1", "D4=1"), more.replace("D3=1", "D3=2"), more.replace("@7", "@8"),
               more.replace("0.1) D1", "0.2) D1"), few[:-1] + "|\n", more.replace("N1[d]@7", 'N"[d]@7'), ""]
    for other in changed:
        assert not sdim_native().LoopText(few, other, 1, 9).fits, other


# -- the shots -----------------------------------------------------------------------------------------------------------


def characters(model, probes: list[dict]) -> np.ndarray:
    """The mean of w ** (sum of c * value of t) over the shots of the model, w = exp(2 pi i / q), for each probe {t: c}."""
    q, out = model.dimension, []
    for probe in probes:
        mean = 1.0 + 0j
        for m in model.mechanisms:
            sums = [sum(probe.get(t, 0) * int(v) for t, v in g.items()) % q for g in m.generators]
            if m.table is None:
                mean *= 1.0 if not any(sums) else 1.0 - m.probability
            else:
                each = np.exp(2j * np.pi * ((np.asarray(m.table.coefficients, dtype=object) @ sums) % q).astype(float) / q)
                p = m.table.probabilities
                mean *= 1 - p.sum() + (p * each).sum()
        out.append(mean)
    return np.array(out)


def table_circuit(q: int, passes: int, loops: int = 1) -> Circuit:
    """Two data qudits and a check with an N1 channel given by a table, in one loop or in several equal ones."""
    head, body, tail = Circuit(3, q), Circuit(3, q), Circuit(3, q)
    body.add_gate("N1", 0, pauli_probs={(1, 0): 0.02, (q - 1, 1): 0.01})
    body.add_gate("N1", 1, prob=0.01)
    for circuit in (head, body, tail):
        circuit.add_gate("CNOT", 0, 2)
        circuit.add_gate("CNOT_INV", 1, 2)
        circuit.add_gate("M", 2)
        circuit.add_gate("RESET", 2)
    for circuit in (body, tail):
        circuit.add_gate("DETECTOR", expr=f"rec[-1] + {q - 1}*rec[-2]")
    tail.add_gate("M", 0)
    tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    out = head
    for _ in range(loops):
        out = out + body * passes + tail
    return out


@native
@pytest.mark.parametrize("q", (2, 3, 5, 2**31 - 1))
def test_the_law_of_the_shots(always, q):
    """
    All means and all pairs of near columns, and pairs of far ones, are those of the written-out model. The limit is 6 standard
    errors for some 5,000 numbers.
    """
    shots = 60_000
    for seed in (2, 3, 8, None):
        circuit = table_circuit(q, 40) if seed is None else random_circuit(seed, q, 40)
        model, written = _loop_task.model_of(circuit), DetectorErrorModel.from_circuit(circuit)
        assert isinstance(model, LoopModel)
        assert (model.num_detectors, model.num_observables) == (written.num_detectors, written.num_observables)
        from sdim._loop_model import LoopSampler
        sampler, width = LoopSampler.of(model._folded, seed), written.num_detectors + written.num_observables
        rows = np.zeros((shots, width), dtype=np.int64)
        for lo in range(0, shots, 20_000):
            offsets, detectors, values, obs = sampler.sample_sparse(20_000)
            shot = np.repeat(np.arange(20_000), np.diff(offsets))
            assert (np.diff(detectors)[np.diff(shot) == 0] > 0).all()
            assert values.min() > 0 and values.max() < q
            rows[lo + shot, detectors] = values
            rows[lo:lo + 20_000, written.num_detectors:] = obs
        assert seed is not None or any(m.table is not None for m in written.mechanisms)
        rng = random.Random(seed or 0)
        probes = [{t: 1} for t in range(width)]
        probes += [{t: rng.randrange(1, q), t + k: rng.randrange(1, q)} for k in (1, 2, 3, 5) for t in range(width - k)]
        probes += [{rng.randrange(width): 1, rng.randrange(width): 1} for _ in range(100)]
        probes += [{t: 1, width - 1: 1} for t in range(width - 1)]
        want, got = characters(written, probes), []
        for probe in probes:
            total = sum(c * rows[:, t] % q for t, c in probe.items()) % q
            values, counts = np.unique(total, return_counts=True)
            got.append(np.exp(2j * np.pi * values / q) @ counts / shots)
        assert np.abs(np.array(got) - want).max() < 6 * np.sqrt(1 / shots)


@native
def test_the_sections_are_the_lines_of_the_model(always):
    """The rates that the sampler draws, moved to every pass, are the lines of the written-out model bit for bit."""
    for seed in range(12):
        q = (2, 3, 5)[seed % 3]
        circuit = random_circuit(100 + seed, q, 30)
        folded = _loop_task.model_of(circuit)._folded
        detectors, _, written, blocks, sections = folded._sections()
        lines = []
        for i, (shift, model) in enumerate(sections):
            count, step = blocks[i // 2] if i % 2 else (1, 0)
            for p in range(count):
                move = shift + p * step
                lines += [(m.probability, [{t + move if t < written else t - written + detectors: v for t, v in g.items()}
                                           for g in m.generators]) for m in model.mechanisms]
        want = [(m.probability, m.generators) for m in DetectorErrorModel.from_circuit(circuit).mechanisms]
        assert sorted(map(repr, ((p, [sorted(g.items()) for g in gs]) for p, gs in lines))) == \
            sorted(map(repr, ((p, [sorted(g.items()) for g in gs]) for p, gs in want)))


@native
def test_shots_split_over_calls_and_threads(always):
    """Calls go on where the last one ended, places can be drawn in any order, and threads that draw at once get rows of their own."""
    from sdim._loop_model import LoopSampler
    folded = _loop_task.model_of(random_circuit(1, 3, 2000))._folded
    a, b = LoopSampler.of(folded, 5), LoopSampler.of(folded, 5)
    sizes = [1, 7, 300, 0, 2]
    places = b.places(sizes)
    later = [b.rows(place) for place in reversed(places)][::-1]
    for shots, y in zip(sizes, later):
        x = a.sample_sparse(shots)
        assert all(map(np.array_equal, x, y)) and len(x[0]) == shots + 1 and x[3].shape == (shots, 1)
    found = []
    threads = [threading.Thread(target=lambda: found.append(a.sample_sparse(50))) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({row[1].tobytes() for row in found}) == 6


# -- the batches --------------------------------------------------------------------------------------------------------


@native
@pytest.mark.parametrize("q", (2, 3, 65537, 2**31 - 1))
def test_written_model_from_intact_rounds(q):
    """The ordinary task model can be made without writing out the circuit first."""
    from sdim.circuit import _open_store

    from shepherd.benchmarking.ler import z_memory_circuit
    from shepherd.codes.css import repetition_code

    def build():
        return z_memory_circuit(repetition_code(9, q), rounds=100, p=0.005)

    task = Task(build(), "pymatching")
    store = _open_store(task.circuit)
    want = Task(build(), "pymatching")
    assert task.strong_id() == id_before(want)
    assert type(task._model()) is DetectorErrorModel and task.dem() is task._model()
    assert store.folded and store.short is None
    assert str(task.dem()) == str(want.dem())


@native
@pytest.mark.parametrize("q", (2, 3, 65537, 2**31 - 1))
def test_worker_decodes_wide_draws_in_order_or_once_per_syndrome(monkeypatch, q):
    """Compare every answer on the same rows, with a few duplicate shots and again with only two distinct shots."""
    from dataclasses import replace

    from shepherd import worker
    from shepherd.benchmarking.ler import z_memory_circuit
    from shepherd.codes.css import repetition_code

    task = Task(z_memory_circuit(repetition_code(9, q), rounds=100, p=0.005), "pymatching")
    sample = task.dem().compile_sampler(seed=6872, dtype="auto")
    rows, obs, dropped = sample.sample(512, postselect=())
    assert not dropped
    rows[-12:] = rows[:12]
    compiled = _get_compiled("it", state_of(task))
    decoder = compiled.decoder
    expected = worker.decode_batch(decoder, rows, obs.shape[1])
    seen = []

    class Draw:
        def sample(self, shots, postselect):
            assert shots == len(rows)
            return rows, obs, 0

    def check(syndromes):
        answers = decode(syndromes)
        seen.append((syndromes, answers))
        return answers

    decode = decoder.decode_shots
    monkeypatch.setattr(decoder, "decode_shots", check)
    compiled = replace(compiled, sampler=Draw())
    counts = worker._counted_apart(compiled, len(rows))
    assert len(seen) == 1 and seen[0][0] is rows
    assert np.array_equal(seen[0][1], expected)
    assert counts.errors == worker._wrong(expected, obs, q).sum() and counts.sparse_path_shots == 0

    # A varied prefix should not cause the remaining repeated shots to be decoded one by one.
    assert len(np.unique(rows[:32], axis=0)) == 32
    rows[32:] = np.tile(rows[:4], (120, 1))
    selected, inverse = decoder._matching_draws(rows)
    assert inverse is not None and selected.dtype == rows.dtype
    assert np.array_equal(selected[inverse], rows)
    counts = worker._counted_apart(compiled, len(rows))
    assert seen[-1][0].shape[0] == 32
    assert np.array_equal(seen[-1][1][inverse], decode(rows))
    assert counts.errors == worker._wrong(decode(rows), obs, q).sum()

    rows[2:] = rows[:2].repeat(255, axis=0)
    selected, inverse = decoder._matching_draws(rows)
    assert inverse is not None and selected.dtype == rows.dtype
    assert np.array_equal(selected[inverse], rows)
    counts = worker._counted_apart(compiled, len(rows))
    assert len(seen) == 3 and len(seen[-1][0]) == 2
    assert counts.errors == worker._wrong(decode(rows), obs, q).sum()


def state_of(task: Task, **decoders) -> WorkerState:
    return WorkerState({"it": _worker_task("it", task, decoders)}, decoders)


@native
@pytest.mark.parametrize("name", DECODERS)
@pytest.mark.parametrize("q", (2, 3, 5, 2**31 - 1))
def test_counts_of_equal_events(always, monkeypatch, name, q):
    """The decoder of the written-out model counts the same errors for the rows that the worker drew."""
    monkeypatch.setattr(_Folded, "_wants_whole", lambda self, to_come=0: False)    # test_from_many_events_on_the_whole_graph_decodes has that
    kept = 0
    for seed in range(8):
        circuit = random_circuit(200 + seed, q, 60 + 7 * seed, equal=seed % 2 == 1)
        task = Task(circuit, name)
        state = state_of(task)
        compiled = _get_compiled("it", state)
        if not compiled.by_passes:      # a hyperedge in union-find or no safe window in matching
            assert not isinstance(compiled.decoder, _Folded)
            assert isinstance(task.detector_error_model, DetectorErrorModel)
            continue
        kept += 1
        assert isinstance(compiled.decoder, _Folded) and task.__dict__.get("detector_error_model") is None
        flat = Decoder.create(name).compile_decoder_for_dem(DetectorErrorModel.from_circuit(circuit))
        drawn, draw = [], type(compiled.sampler).rows
        monkeypatch.setattr(type(compiled.sampler), "rows", lambda self, *a: drawn.append(draw(self, *a)) or drawn[-1])
        parts = seed % 4 > 1            # a piece is drawn in parts of 3 shots
        monkeypatch.setattr(_loop_task, "_EVENTS", 1000 if parts else 100)
        monkeypatch.setattr(_loop_task, "_BYTES", 3 * compiled.sampler.row_bytes if parts else 3 << 20)
        _, stats = run_batch("it", 500, state)
        monkeypatch.setattr(type(compiled.sampler), "rows", draw)
        assert stats.shots == 500 == sum(len(rows[0]) - 1 for rows in drawn) and len(drawn) > 1
        assert stats.errors == sum((flat.decode_shots_sparse(*rows) != obs).any(axis=1).sum() for *rows, obs in drawn)
        if name == "pymatching" and q > 2:
            for *rows, _ in drawn:
                np.testing.assert_array_equal(compiled.decoder.decode_shots_sparse(*rows), flat.decode_shots_sparse(*rows))
    if name == "pymatching":
        assert kept > 0


@native
@pytest.mark.parametrize("memory", (True, False))
def test_from_many_events_on_the_whole_graph_decodes(always, monkeypatch, memory):
    """
    A batch that has so many events goes on with the written-out model in the middle, and so do the next ones. Where there is no
    memory for it they stay with the short graph. Every shot is drawn once.
    """
    from shepherd.decoders import _sample_decode
    circuit = random_circuit(7, 2, 200, equal=True)
    task = Task(circuit, "pymatching")
    state = state_of(task)
    compiled = _get_compiled("it", state)
    assert compiled.by_passes and isinstance(compiled.decoder, _Folded)
    drawn, whole, draw, loop = [], [], type(compiled.sampler).rows, _sample_decode.count_errors
    monkeypatch.setattr(type(compiled.sampler), "rows", lambda self, *a: drawn.append(draw(self, *a)) or drawn[-1])

    def counted(*args, **settings):
        found = loop(*args, **settings)
        whole.extend([] if found is None else [found.shots])
        return found

    monkeypatch.setattr(_sample_decode, "count_errors", counted)
    monkeypatch.setattr(_loop_task, "_EVENTS", 100)
    monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE", 1)
    if not memory:
        def none(self):
            raise MemoryError
        monkeypatch.setattr(LoopModel, "written", none)
    shots = 20_000
    _, stats = run_batch("it", shots, state)
    first = sum(len(rows[0]) - 1 for rows in drawn)
    assert stats.shots == shots and 0 <= stats.errors <= shots and stats.seconds > 0
    assert _get_compiled("it", state).by_passes is not memory
    if memory:
        assert 0 < first < shots and sum(whole) <= shots - first
        _, more = run_batch("it", 300, state)
        assert more.shots == 300 and first == sum(len(rows[0]) - 1 for rows in drawn)
    else:
        assert first == shots and not whole
        flat = Decoder.create("pymatching").compile_decoder_for_dem(DetectorErrorModel.from_circuit(circuit))
        assert stats.errors == sum((flat.decode_shots_sparse(*rows) != obs).any(axis=1).sum() for *rows, obs in drawn)


@native
def test_a_long_run_goes_over_after_its_first_batch(always, monkeypatch):
    """With enough shots to come, only the matching decoder goes over to the written-out model, and only between two batches."""
    circuit, few = random_circuit(7, 2, 200, equal=True), 60

    def by_passes(name: str, shots: tuple, **settings) -> list:
        task = Task(circuit, name)
        state = WorkerState({"it": dataclasses.replace(_worker_task("it", task, {}), **settings)}, {})
        found = []
        for n in shots:
            assert run_batch("it", n, state)[1].shots == n
            found.append(state.compiled["it"].by_passes)
        return found

    compiled = _get_compiled("it", WorkerState({"it": _worker_task("it", Task(circuit, "pymatching"), {})}, {}))
    monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE",
                        20 * few * compiled.sampler.events / (compiled.decoder.passes * compiled.decoder.period.edges))
    assert by_passes("pymatching", (few, few)) == [True, True]
    assert by_passes("pymatching", (few, few), expected_shots=3 * few) == [True, True]
    assert by_passes("pymatching", (few, few), expected_shots=10**9) == [True, False]
    assert by_passes("union_find", (few, few), expected_shots=10**9) == [True, True]
    assert by_passes("pymatching", (few, 1000 * few)) == [True, False]


@native
@pytest.mark.parametrize("first", (True, False))
def test_done_pieces_are_not_shots_to_come(always, monkeypatch, first):
    """A batch that stays under the limit is drawn by passes to its end, however many pieces it has, and one far over it is not."""
    task = Task(random_circuit(7, 2, 200, equal=True), "pymatching")
    monkeypatch.setattr(_loop_task, "_EVENTS", 2000)
    monkeypatch.setattr(_loop_task, "_FIRST", 1)    # the seeds are fresh, and a piece with few events misses the mean by chance
    compiled = _get_compiled("it", WorkerState({"it": _worker_task("it", task, {})}, {}))
    sampler, decoder, shots = compiled.sampler, compiled.decoder, 4000
    if not first:
        assert _loop_task.count_errors(sampler, decoder, 200)[0] == 200
    edges = decoder.passes * decoder.period.edges
    monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE", 10**9)
    ptr = sampler.rows(sampler.places([2000])[0])[0]
    each = int(ptr[-1]) / 2000                      # events of a shot
    monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE", 1.4 * shots * each / edges)
    assert _loop_task.count_errors(sampler, decoder, shots)[0] == shots
    assert _loop_task.count_errors(sampler, decoder, 4 * shots)[0] < shots


@native
@pytest.mark.parametrize("name", DECODERS)
def test_only_the_first_piece_is_a_small_one(always, monkeypatch, name):
    """And only for matching, which can go over. The threads would have nothing to share otherwise."""
    monkeypatch.setattr(_loop_task, "_EVENTS", 2000)
    monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE", 10**9)
    compiled = _get_compiled("it", state_of(Task(random_circuit(7, 2, 200, equal=True), name)))
    drawn, draw = [], type(compiled.sampler).places
    monkeypatch.setattr(type(compiled.sampler), "places", lambda self, sizes: drawn.append(sizes) or draw(self, sizes))
    for _ in range(2):
        assert _loop_task.count_errors(compiled.sampler, compiled.decoder, 5000)[0] == 5000
    if name == "pymatching":
        assert len(drawn.pop(0)) == 1
    assert len(drawn) == 2 and min(map(len, drawn)) > 1


@native
@pytest.mark.parametrize("most, parts, calls", ((1, 64, 16), (3, 2, 167), (7, 64, 3), (1000, 64, 3)))
def test_the_parts_of_a_piece(always, monkeypatch, most, parts, calls):
    """Large rows are drawn a few at a time, and one call of the decoder takes them together, in the order of the stream."""
    compiled = _get_compiled("it", state_of(Task(random_circuit(7, 3, 200), "union_find")))
    sampler, decoder = compiled.sampler, compiled.decoder
    monkeypatch.setattr("shepherd.decoders._sample_decode._team", lambda: 1)
    monkeypatch.setattr(_loop_task, "_EVENTS", 400 * sampler.events)
    monkeypatch.setattr(_loop_task, "_BYTES", most * sampler.row_bytes)
    monkeypatch.setattr(_loop_task, "_PARTS", parts)
    drawn, got, draw, decode = [], [], type(sampler).rows, decoder._decode_piece
    monkeypatch.setattr(type(sampler), "rows", lambda self, place: drawn.append(draw(self, place)) or drawn[-1])
    monkeypatch.setattr(decoder, "_decode_piece", lambda *rows: got.append(rows) or decode(*rows), raising=False)
    assert _loop_task.count_errors(sampler, decoder, 1000)[0] == 1000
    assert len(got) == calls and max(len(ptr) - 1 for ptr, *_ in drawn) <= most
    for k in (1, 2):
        np.testing.assert_array_equal(np.concatenate([x[k] for x in got]), np.concatenate([x[k] for x in drawn]))
    np.testing.assert_array_equal(np.concatenate([np.diff(x[0]) for x in got]), np.concatenate([np.diff(x[0]) for x in drawn]))
    assert all(ptr[0] == 0 and ptr[-1] == len(det) == len(val) for ptr, det, val in got)


def test_sdim_keeps_the_records_of_a_part():
    """sdim frees larger records after every call. At q = 3 they have a byte and a bit for each detector."""
    source = Path(__file__).parents[2] / "native" / "src" / "poisson_sparse.hpp"
    if not source.exists():
        pytest.skip("no source of sdim's native module here")
    one, shift = re.search(r"kKeptBytes = size_t\{(\d+)\} << (\d+);", source.read_text()).groups()
    assert _loop_task._BYTES * 9 / 8 < int(one) << int(shift)


@pytest.mark.parametrize("q", (2, 3))
def test_a_loop_with_t_gates_has_no_loop_model(always, q):
    circuit = from_stim("R 0\nREPEAT 50 {\nT 0\nT_DAG 0\nX_ERROR(0.01) 0\nMR 0\nDETECTOR rec[-1]\n}\nM 0\nDETECTOR rec[-1]\n", q)
    assert _loop_task.model_of(circuit) is None
    task = Task(circuit, "union_find")
    assert type(task._model()).__name__ == "MagicDetectorErrorModel" and task._model() is task.dem()
    assert "_loops" not in task.__dict__


@native
@pytest.mark.parametrize("limit", (None, 10**6))
def test_what_collect_says_about_the_shots(always, monkeypatch, tmp_path, limit):
    """The shots that are left, also where an error limit could end the run. Both runs give the shots that were asked for."""
    from shepherd import worker
    seen, compiled = [], worker._get_compiled
    monkeypatch.setattr(worker, "_get_compiled",
                        lambda i, state, **more: seen.append(state.tasks[i].expected_shots) or compiled(i, state, **more))
    settings = dict(tasks=[Task(random_circuit(7, 2, 200, equal=True), "pymatching")], num_workers=0, max_errors=limit,
                    save_resume_filepath=tmp_path / "rows.csv")
    assert collect(max_shots=300, **settings)[0].shots == 300
    assert collect(max_shots=1000, **settings)[0].shots == 1000
    assert set(seen) == {300, 700}


@native
def test_detectors_outside_the_model_are_refused(always):
    """The native call writes to the detectors that the sections name, so the sampler looks at them first."""
    from sdim._loop_model import LoopSampler, _within
    folded = _loop_task.model_of(random_circuit(1, 3, 100))._folded
    detectors, observables, written, blocks, sections = folded._sections()
    assert LoopSampler.of(folded) is not None
    for i, (shift, model) in enumerate(sections):
        passes, step = blocks[i // 2] if i % 2 else (1, 0)
        last = shift + (passes - 1) * step
        assert _within(model, written, shift, last, detectors)
        if i == 1:
            assert not _within(model, written, shift, last + detectors, detectors)
            assert not _within(model, written, shift - detectors, last, detectors)


@native
def test_who_gets_the_loop(always):
    """What the loop does not take goes the way of the written-out model."""
    circuit = random_circuit(6, 2, 300)

    class Mine(type(Decoder.create("union_find"))):
        pass

    for task, decoders, loops in (
            (Task(circuit, "union_find"), {}, True), (Task(circuit, "pymatching"), {}, True),
            (Task(circuit, "union_find", postselection=(1,)), {}, False), (Task(circuit, "none"), {}, False),
            (Task(circuit, "mine"), {"mine": Mine()}, False), (Task(circuit, "mine"), {"mine": Decoder.create("union_find")}, True),
            (Task(circuit, "union_find", detector_error_model=DetectorErrorModel.from_circuit(circuit)), {}, False),
            (Task(random_circuit(6, 3, 300), "pymatching"), {}, True), (Task(random_circuit(6, 2, 3), "union_find"), {}, False)):
        task.strong_id()
        made = _worker_task("it", task, decoders)
        assert isinstance(made.dem, LoopModel) == loops, task.decoder
        _, stats = run_batch("it", 300, WorkerState({"it": made}, decoders))
        assert stats.shots == 300
    kept = Decoder.create("union_find")
    kept.cacheable = True
    assert not _loop_task.takes(kept, 2)
    task = Task(circuit, "union_find")
    assert not isinstance(_worker_task("it", task, {}, by_fault_count=True).dem, LoopModel)
    assert run_fault_count_batch("it", [(1, 20)], WorkerState({"it": _worker_task("it", Task(circuit, "union_find"), {})}, {}))[1].shots == 20


@native
def test_the_cache_and_the_worker_agree(always, tmp_path):
    class Kept(type(Decoder.create("union_find"))):
        cacheable = True

    circuit, kept = random_circuit(6, 2, 300), Kept()
    tasks = {"a": Task(circuit, "union_find"), "b": Task(circuit, "kept")}
    missing = _missing_cache_entries(tasks, {"kept": kept}, tmp_path)
    assert missing == ["b"] and isinstance(tasks["a"]._model(), (LoopModel, DetectorErrorModel))
    for name, task in tasks.items():
        state = WorkerState({name: _worker_task(name, task, {"kept": kept})}, {"kept": kept}, tmp_path)
        assert _get_compiled(name, state).by_passes == (name == "a")
    assert len(list(tmp_path.iterdir())) == 1


# -- what users do with a task ---------------------------------------------------------------------------------------------


@native
def test_the_model_of_a_task_that_kept_its_loop(always):
    """`detector_error_model` is None until something needed the model, as it always was, and then the written-out one."""
    circuit = random_circuit(6, 2, 100)
    want = str(DetectorErrorModel.from_circuit(circuit))
    task = Task(circuit, "union_find")
    assert task.detector_error_model is None and Task.detector_error_model is None
    task.strong_id()
    assert isinstance(task._model(), LoopModel)
    model = task.detector_error_model
    assert str(model) == want and task.dem() is model and task.detector_error_model is model and task._model() is model
    for made in (dataclasses.replace(task, decoder="none"), copy.copy(task), copy.deepcopy(task), pickle.loads(pickle.dumps(task))):
        assert str(made.dem()) == want
    assert [f.default for f in dataclasses.fields(Task) if f.name == "detector_error_model"] == [None]
    with pytest.raises(ValueError, match=r"postselection refers to detectors \[100000\]"):
        Task(circuit, "union_find", postselection=(100_000,)).strong_id()


@pytest.mark.parametrize("edit", ("gate", "list"))
@pytest.mark.parametrize("ask", ("id", "model", "pickle", "batch"))
def test_a_circuit_edited_after_the_id(always, ask, edit):
    """The task keeps the model that the circuit had when it was first asked for one."""
    circuit = random_circuit(6, 2, 100)
    want, name = str(DetectorErrorModel.from_circuit(circuit)), Task(circuit, "union_find").strong_id()
    task = Task(circuit, "union_find")
    assert task.strong_id() == name
    if edit == "gate":
        circuit.add_gate("N1", 0, prob=0.2)
        circuit.add_gate("M", 0)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
    else:
        circuit.operations.pop()
        circuit.operations.pop()
    assert str(DetectorErrorModel.from_circuit(circuit)) != want
    if ask == "pickle":
        task = pickle.loads(pickle.dumps(task))
    elif ask == "batch":
        assert run_batch("it", 200, state_of(task))[1].shots == 200
    elif ask == "id":
        assert copy.deepcopy(task).strong_id() == name
    assert task.strong_id() == name and str(task.dem()) == want
    assert Task(circuit, "union_find").strong_id() != name


@native
def test_pickles(always):
    task = Task(random_circuit(6, 2, 5000), "union_find", {"p": 1})
    fresh = pickle.loads(pickle.dumps(task))
    name = task.strong_id()
    assert fresh.strong_id() == name
    data = pickle.dumps(task)
    made = pickle.loads(data)
    assert isinstance(made._model(), LoopModel) and made.strong_id() == name
    worker = pickle.dumps(_worker_task(name, task, {}))
    assert len(worker) < 200_000
    assert run_batch(name, 100, WorkerState({name: pickle.loads(worker)}, {}))[1].shots == 100
    # A process without the extension makes the written-out model of it.
    with _without_native():
        made = pickle.loads(data)
        assert isinstance(made.__dict__["detector_error_model"], DetectorErrorModel) and "_loops" not in made.__dict__
        assert Task(made.circuit, "union_find", {"p": 1}).strong_id() == name


class OwnModel(Task):
    """A task whose model does not come from its circuit alone."""

    def dem(self):
        return DetectorErrorModel.from_circuit(random_circuit(6, 2, 30))


def test_a_task_with_its_own_way_to_a_model(always):
    task = OwnModel(random_circuit(6, 2, 4000), "union_find")
    assert task.strong_id() == Task(random_circuit(6, 2, 30), "union_find").strong_id()
    assert str(_worker_task("it", task, {}).dem) == str(task.dem())


@native
def test_several_long_loops():
    """Only one loop is kept, so a model that would mostly be written out anyway is written out. A small circuit goes the old way."""
    assert isinstance(_loop_task.model_of(table_circuit(2, 40000)), LoopModel)
    assert type(_loop_task.model_of(table_circuit(2, 40000, 2))) is DetectorErrorModel
    assert _loop_task.model_of(table_circuit(2, 400)) is None
    for loops in (1, 2, 4):
        task = Task(table_circuit(3, 40000 // loops, loops), "union_find")
        assert task.strong_id() == id_before(task)


def test_an_older_sdim(always, monkeypatch):
    """Without the names that sdim 2.1 has, a task writes its model out."""
    circuit = random_circuit(6, 2, 60)
    name = Task(circuit, "union_find").strong_id()
    for module in ("sdim._circuit_object", "sdim._core_errors", None):
        with monkeypatch.context() as patch:
            if module is None:
                patch.delattr("sdim._core_errors.FoldedErrorModel._sections")
            else:
                patch.setitem(sys.modules, module, None)
            task = Task(circuit, "union_find")
            assert task.strong_id() == name and type(task._model()) is DetectorErrorModel


@native
def test_threads_that_share_a_task(always):
    """Threads that ask one task for its id, its model and batches at once."""
    for _ in range(10):
        task, found = Task(random_circuit(6, 2, 400), "union_find"), []
        want = str(DetectorErrorModel.from_circuit(task.circuit))
        jobs = [lambda: found.append(task.strong_id()), lambda: found.append(str(task.dem()) == want),
                lambda: found.append(run_batch("it", 50, state_of(task))[1].shots),
                lambda: found.append(task.detector_error_model is None or str(task.detector_error_model) == want)] * 2
        threads = [threading.Thread(target=job) for job in jobs]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(found) == 8 and found.count(50) == 2 and len({x for x in found if isinstance(x, str)}) == 1
        assert found.count(False) == 0


@pytest.mark.parametrize("workers", (0, 1, 4))
def test_collect_goes_on_from_a_file(tmp_path, workers):
    """Workers get the loop, and a second run goes on from the rows of the first one and of a task with its model written out."""
    circuit = random_circuit(6, 2, 40000 if hasattr(sdim_native(), "LoopText") else 400)
    path, tasks = tmp_path / "rows.jsonl", [Task(circuit, name, {"r": 1}) for name in DECODERS]
    model = DetectorErrorModel.from_circuit(circuit)
    before = [Task(circuit, name, {"r": 1}, detector_error_model=model) for name in DECODERS]
    first = collect(tasks=before, num_workers=0, max_shots=300, save_resume_filepath=path)
    found = collect(tasks=tasks, num_workers=workers, max_shots=2000, save_resume_filepath=path)
    assert [s.shots for s in first] == [300, 300] and [s.shots for s in found] == [2000, 2000]
    assert [s.strong_id for s in found] == [s.strong_id for s in first]
    assert [s.decoder_settings for s in found] == [s.decoder_settings for s in first]
    assert sorted(s.shots for s in read_stats_file(path).values()) == [2000, 2000]
    if hasattr(sdim_native(), "LoopText"):
        assert all(isinstance(t._model(), LoopModel) for t in tasks)


@native
@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs timers")
def test_ctrl_c(always):
    """An interrupt at any moment leaves the task and the worker as they were or done."""
    class Stop(Exception):
        pass

    def stop(*_):
        raise Stop

    circuit = random_circuit(6, 2, 20_000)
    name = Task(circuit, "union_find").strong_id()
    before, stopped = signal.signal(signal.SIGALRM, stop), 0
    try:
        for i in range(60):
            task = Task(circuit, "union_find")
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.0005 * (i + 1))
                task.strong_id()
                state = state_of(task)
                while True:
                    run_batch("it", 200, state)
            except Stop:
                stopped += 1
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            assert task.strong_id() == name
            assert run_batch("it", 5, state_of(task))[1].shots == 5
    finally:
        signal.signal(signal.SIGALRM, before)
    assert stopped == 60


MEMORY_CHECK = """
from test_from_circuit import random_circuit
from shepherd.collect import _worker_task
from shepherd.task import Task
from shepherd.worker import WorkerState, run_batch

def peak():
    return next(int(line.split()[1]) for line in open("/proc/self/status") if line.startswith("VmHWM")) / 1024

def run(rounds):
    for name in ("union_find", "pymatching"):
        task = Task(random_circuit(6, 2, rounds), name)
        i = task.strong_id()
        assert run_batch(i, 40, WorkerState({i: _worker_task(i, task, {})}, {}))[1].shots == 40

run(10_000)
before = peak()
run(300_000)
print(peak() - before)
"""


@native
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_memory_does_not_grow_with_the_rounds():
    """Written out, 300,000 rounds take more than a GiB. What is left is for the events of the shots."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.dirname(__file__), *sys.path])}
    out = subprocess.run([sys.executable, "-c", MEMORY_CHECK], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr
    assert float(out.stdout) < 60


@native
def test_a_study_of_circuits_with_loops(always, tmp_path, monkeypatch):
    """The decoders of a point share the loop, with the ids, the rows and the plan of a study that writes the model out."""
    from shepherd.codes.css import surface_code
    from shepherd.noise_model import NoiseModel
    from shepherd.study import Study, plan, run_study
    monkeypatch.setattr(NoiseModel, "apply", lambda self, circuit: random_circuit(6, 2, 60))
    study = Study("s", "", "ler", lambda: [surface_code(3, 2)], NoiseModel.circuit_level, [0.001, 0.002],
                  experiment_params={"rounds": 2}, decoders=[*DECODERS, "none"], max_shots=200, max_errors=None)
    points = study.points()
    assert len({id(p.task._model()) for p in points[:3]}) == 1 and isinstance(points[0].task._model(), LoopModel)
    assert [p.task.strong_id() for p in points] == [id_before(p.task) for p in points]
    want = str(DetectorErrorModel.from_circuit(points[0].task.circuit))
    model = points[0].task.dem()
    assert str(model) == want and points[1].task.detector_error_model is model and points[3].task.dem() is not model
    with monkeypatch.context() as patch:            # a results file from before
        patch.setattr(_loop_task, "_SMALLEST", 1 << 60)
        assert type(study.points()[0].task._model()) is DetectorErrorModel
        run_study(study, results_dir=tmp_path, num_workers=0, print_progress=False)
        before = plan(study, results_dir=tmp_path)
    assert plan(study, results_dir=tmp_path) == before and all(row["done"] for row in before)
    found = run_study(study, results_dir=tmp_path, num_workers=0, max_shots=500, print_progress=False)
    assert len(found) == 6 and all(s.shots == 500 for s in found)
    assert len(read_stats_file(study.results_path(tmp_path))) == 6
