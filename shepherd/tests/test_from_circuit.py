"""
Decoders made from a circuit with a REPEAT (`shepherd.decoders._from_circuit`) against the decoders of the model that is
written out, bit for bit: random circuits with loops, codes, circuits that the short graph does not take, and planted
errors in where a loop starts, ends and repeats.
"""

from __future__ import annotations

import os
import pickle
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

pytest.importorskip("sdim.dem")
from sdim import Circuit  # noqa: E402
from sdim._backend import _without_native  # noqa: E402
from sdim._core_errors import FoldedErrorModel  # noqa: E402
from sdim.dem import DetectorErrorModel  # noqa: E402

from shepherd.decoder import Decoder  # noqa: E402
from shepherd.decoders import _folded, _from_circuit  # noqa: E402
from shepherd.decoders._folded import _Folded  # noqa: E402
from shepherd.decoders._from_circuit import (_on_a_short_graph, decoder_for_circuit, decoder_for_folded,  # noqa: E402
                                              short_passes)
from shepherd.decoders._jit import sdim_native  # noqa: E402

native = pytest.mark.skipif(not hasattr(sdim_native(), "decode_match_folded"),
                            reason="sdim._native without decode_match_folded")
DECODERS = ("union_find", "pymatching")


@pytest.fixture
def always(monkeypatch):
    """The short graph wherever it can be used, however short the loop is."""
    monkeypatch.setattr(_from_circuit, "_FEWEST", dict.fromkeys(_from_circuit._FEWEST, (0, 0)))
    monkeypatch.setattr(_folded, "_LONGEST", 24)


def random_circuit(seed: int, q: int, passes: int, *, equal: bool = False) -> Circuit:
    """
    Some checks on a line of qudits, measured in every round and compared with the round before. Other loops stand
    before and inside the long one in some of them. `equal` gives all errors one probability, so that ties are common.
    """
    rng = random.Random(f"{seed},{q},{equal}")
    data = rng.randint(2, 5)
    n, m = 2 * data - 1, data - 1                   # data qudits, then a check between each two neighbors
    rates = [0.02] if equal else [rng.uniform(0.002, 0.03) for _ in range(4)]
    coefficient = [rng.randrange(1, q) for _ in range(m)]

    def noise(circuit, qudit, other=None):
        p = rng.choice(rates)
        if other is None:
            circuit.add_gate("N1", qudit, prob=p, noise_channel=rng.choice("dff"))
        else:
            circuit.add_gate("N2", qudit, other, prob=p)

    def checks(circuit):
        for i in range(m):
            circuit.add_gate("CNOT", i, data + i)
            if rng.random() < 0.3:
                noise(circuit, i, data + i)
        for i in range(m):
            circuit.add_gate("CNOT_INV", i + 1, data + i)
        for i in range(m):
            if rng.random() < 0.7:
                noise(circuit, data + i)
            circuit.add_gate("M", data + i)
            circuit.add_gate("RESET", data + i)

    def compare(circuit):
        for i in range(m):
            c = coefficient[i]
            circuit.add_gate("DETECTOR", expr=f"{c}*rec[-{m - i}] + {q - c}*rec[-{2 * m - i}]")

    head, body, tail = Circuit(n, q), Circuit(n, q), Circuit(n, q)
    head.add_gate("RESET", list(range(n)))
    checks(head)
    if rng.random() < 0.3:                          # a short loop before the long one
        part = Circuit(n, q)
        noise(part, rng.randrange(data))
        checks(part)
        compare(part)
        head = head + part * rng.randint(2, 9)
    for i in range(data):
        if i == 0 or rng.random() < 0.8:
            noise(body, i)
    if rng.random() < 0.3:                          # a loop inside the long one
        part = Circuit(n, q)
        noise(part, rng.randrange(data))
        part.add_gate("TICK")
        body = body + part * rng.randint(2, 4)
    checks(body)
    compare(body)
    noise(tail, rng.randrange(data))
    checks(tail)
    compare(tail)
    tail.add_gate("M", list(range(data)))
    for i in range(m):
        tail.add_gate("DETECTOR", expr=f"rec[-{data - i}] + {q - 1}*rec[-{data - i - 1}] + {q - 1}*rec[-{data + m - i}]")
    tail.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-{data}]")
    return head + body * passes + tail


def shots_of(model, shots: int, seed: int) -> np.ndarray:
    """Shots of the model, and some of dense noise."""
    drawn = model.compile_sampler(seed).sample(shots)[0].astype(np.int64)
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, model.dimension, (4, model.num_detectors)) * (rng.random((4, model.num_detectors)) < 0.1)
    return np.concatenate([drawn, noise])


def compare_with_flat(name: str, circuit, shots: int = 60, seed: int = 3, **settings):
    """The decoder of the circuit, after its predictions were those of the written-out model."""
    decoder = Decoder.create(name, **settings)
    model = DetectorErrorModel.from_circuit(circuit)
    flat, made = decoder.compile_decoder_for_dem(model), decoder_for_circuit(decoder, circuit)
    rows = shots_of(model, shots, seed)
    want = flat.decode_shots(rows)
    np.testing.assert_array_equal(made.decode_shots(rows), want)
    np.testing.assert_array_equal(made.decode_shots(rows[::-1])[::-1], want)
    return made


@native
@pytest.mark.parametrize("equal", (False, True))
@pytest.mark.parametrize("q", (2, 3, 5, 257))
@pytest.mark.parametrize("name", DECODERS)
def test_random_circuits(always, name, q, equal):
    """At q > 2 "pymatching" stays on the written-out model."""
    short = 0
    for seed in range(12):
        circuit = random_circuit(seed, q, 100 + 37 * seed, equal=equal)
        short += isinstance(compare_with_flat(name, circuit, 40), _Folded)
    assert short >= 9 if name == "union_find" or q == 2 else short == 0


def far_circuit(q: int, span: int, passes: int) -> Circuit:
    """
    Three qudits that are measured in every round, each compared with its record `span` rounds before. A wrong record
    sets two detectors so far apart, and an error on two qudits sets four.
    """
    head, body, tail = Circuit(3, q), Circuit(3, q), Circuit(3, q)
    for _ in range(span):
        head.add_gate("M", [0, 1, 2])
    for circuit in (body, tail):
        circuit.add_gate("RESET", [0, 1, 2])
        for i, p in enumerate((0.02, 0.03, 0.02)):
            circuit.add_gate("N1", i, prob=p, noise_channel="f")
        circuit.add_gate("N2", 0, 1, prob=0.01)
        circuit.add_gate("N2", 1, 2, prob=0.02)
        circuit.add_gate("M", [0, 1, 2])
        for i in range(3):
            circuit.add_gate("DETECTOR", expr=f"rec[-{3 - i}] + {q - 1}*rec[-{3 - i + 3 * span}]")
    tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + rec[-5] + rec[-9]")
    return head + body * passes + tail


@native
@pytest.mark.parametrize("name, q", (("union_find", 2), ("union_find", 3), ("pymatching", 2)))
@pytest.mark.parametrize("span", (2, 5, 14))
def test_detectors_that_reach_back_for_many_rounds(always, name, q, span):
    """The short model has to grow with the reach. At 14 rounds twelve passes would not hold one that repeats."""
    circuit = far_circuit(q, span, 400)
    folded = FoldedErrorModel.from_circuit(circuit)
    assert max(folded.spans) >= span
    made = compare_with_flat(name, circuit)
    assert isinstance(made, _Folded) and made.short == short_passes(max(folded.spans))


@pytest.mark.parametrize("q", (2, 3, 5, 257))
@pytest.mark.parametrize("name", DECODERS)
def test_without_the_extension(always, name, q):
    circuit = random_circuit(4, q, 60)
    with _without_native():
        assert not isinstance(compare_with_flat(name, circuit, 20), _Folded)


MEMORY = """
R 0 1 2 3 4
MR 1 3
REPEAT {rounds} {{
    DEPOLARIZE1(0.01) 0 2 4
    CX 0 1 2 3
    CX 2 1 4 3
    X_ERROR(0.02) 1 3
    MR 1 3
    SHIFT_COORDS(1)
    DETECTOR rec[-2] rec[-4]
    DETECTOR rec[-1] rec[-3]
}}
M 0 2 4
OBSERVABLE_INCLUDE(0) rec[-1]
"""


@native
@pytest.mark.parametrize("name", DECODERS)
def test_a_text_with_a_repeat(always, name):
    from sdim.stim_io import from_stim
    text = MEMORY.format(rounds=400)
    decoder, model = Decoder.create(name), DetectorErrorModel.from_circuit(from_stim(text))
    made = decoder_for_circuit(decoder, text)
    assert isinstance(made, _Folded)
    rows = shots_of(model, 200, 5)
    np.testing.assert_array_equal(made.decode_shots(rows), decoder.compile_decoder_for_dem(model).decode_shots(rows))


@native
@pytest.mark.parametrize("name", DECODERS)
def test_an_observable_in_every_round_is_written_out(always, name):
    text = MEMORY.format(rounds=50).replace("SHIFT_COORDS(1)", "OBSERVABLE_INCLUDE(0) rec[-1]")
    assert not isinstance(decoder_for_circuit(Decoder.create(name), text), _Folded)


@native
def test_what_stays_on_the_written_out_model(always):
    circuit = random_circuit(2, 2, 300)
    for name, settings in (("none", {}), ("union_find", {"_weighting": "lengths"})):
        assert not isinstance(decoder_for_circuit(Decoder.create(name, **settings), circuit), _Folded)

    class Mine(type(Decoder.create("union_find"))):
        """A subclass may compile something else."""
    assert not isinstance(decoder_for_circuit(Mine(), circuit), _Folded)


def test_errors_are_those_of_the_written_out_model():
    """A random detector is refused in the words of `from_circuit`, whatever the length of its loop."""
    body = Circuit(1, 2)
    for gate in ("RESET", "H", "M"):
        body.add_gate(gate, 0)
    body.add_gate("DETECTOR", expr="rec[-1]")
    circuit = body * 500
    with pytest.raises(ValueError) as want:
        DetectorErrorModel.from_circuit(circuit)
    with pytest.raises(ValueError) as got:
        decoder_for_circuit(Decoder.create("union_find"), circuit)
    assert str(got.value) == str(want.value)


class Planted:
    """A folded model whose model of k passes is changed by `change(model, k)`, or whose spans are others."""

    def __init__(self, folded, change=None, spans=None):
        self._folded, self._change = folded, change
        self.dimension, self.blocks, self.spans = folded.dimension, folded.blocks, spans or folded.spans

    def with_passes(self, block, k):
        model = self._folded.with_passes(block, k)
        return model if self._change is None else self._change(model, k)


def altered(model, detector: int):
    """The model with the probabilities of the lines on one detector times 1.5."""
    lines = list(model.mechanisms)
    for line in lines:
        if any(detector in g for g in line.generators):
            line.probability *= 1.5
    return DetectorErrorModel(model.dimension, model.num_detectors, model.num_observables, lines)


@native
@pytest.mark.parametrize("where", ("start", "middle", "end"))
@pytest.mark.parametrize("name", DECODERS)
def test_a_model_that_does_not_go_on_is_refused(always, name, where):
    """
    The model of one more pass differs from what the short one promises in its first lines, in a pass between, or in its
    last lines. Each is found before a decoder is made.
    """
    circuit = random_circuit(2, 2, 300)
    folded, decoder = FoldedErrorModel.from_circuit(circuit), Decoder.create(name)
    assert isinstance(_on_a_short_graph(decoder, Planted(folded)), _Folded)
    short = short_passes(max(folded.spans))

    def change(model, k):
        if k != short + 1:
            return model
        n = model.num_detectors
        named = sorted({t for m in model.mechanisms for g in m.generators for t in g if t < n})
        return altered(model, named[{"start": 0, "middle": len(named) // 2, "end": -1}[where]])

    assert _on_a_short_graph(decoder, Planted(folded, change)) is None


@native
@pytest.mark.parametrize("name", DECODERS)
def test_a_wrong_period_is_refused(always, name):
    """Rounds of two kinds in turn, folded as if all were alike: a pass of one round is half of the period."""
    def rounds(k):
        head, tail = Circuit(3, 2), Circuit(3, 2)
        head.add_gate("RESET", [0, 1, 2])
        head.add_gate("M", 1)
        kinds = []
        for p in (0.01, 0.03):
            part = Circuit(3, 2)
            part.add_gate("N1", 0, prob=p, noise_channel="f")
            part.add_gate("N1", 2, prob=0.02, noise_channel="f")
            part.add_gate("CNOT", 0, 1)
            part.add_gate("CNOT", 2, 1)
            part.add_gate("N1", 1, prob=0.02, noise_channel="f")
            part.add_gate("M", 1)
            part.add_gate("RESET", 1)
            part.add_gate("DETECTOR", expr="rec[-1] + rec[-2]")
            kinds.append(part)
        body = (kinds[0] + kinds[1]) * (k // 2)
        tail.add_gate("M", [0, 2])
        tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
        return head + (body + kinds[0] if k % 2 else body) + tail

    class Wrong:
        dimension, blocks, spans = 2, ((300, 1, 3, ()),), (1,)

        @staticmethod
        def with_passes(block, k):
            return DetectorErrorModel.from_circuit(rounds(k))

    decoder = Decoder.create(name)
    assert _on_a_short_graph(decoder, Wrong()) is None
    made = compare_with_flat(name, rounds(600))         # the real period is two rounds
    assert isinstance(made, _Folded)


@native
@pytest.mark.parametrize("name", DECODERS)
def test_spans_that_are_too_small(always, name):
    """A model that says its errors reach no further than one pass, where they reach 14."""
    circuit = far_circuit(2, 14, 400)
    folded = FoldedErrorModel.from_circuit(circuit)
    assert _on_a_short_graph(Decoder.create(name), Planted(folded, spans=(1,) * len(folded.blocks))) is None


@native
@pytest.mark.parametrize("name", DECODERS)
def test_twelve_passes_are_too_few_for_a_long_reach(always, name):
    """
    Models of 12 and 13 passes of `far_circuit` whose detectors reach 14 back: each round compares with the records before
    the loop, so all passes look alike and the comparison of the two finds nothing. Yet they lack the edges between
    rounds i and i + 14 and the errors on four detectors in two rounds, and some predictions are wrong. The reach that
    sdim gives has to set the length, and with it they are right.
    """
    class Handed:
        dimension, blocks = 2, ((400, 3, 4, ()),)

        def __init__(self, span):
            self.spans = (span,)

        def with_passes(self, block, k):
            return DetectorErrorModel.from_circuit(far_circuit(2, 14, k))

    decoder, model = Decoder.create(name), DetectorErrorModel.from_circuit(far_circuit(2, 14, 400))
    rows = shots_of(model, 200, 1)
    want = decoder.compile_decoder_for_dem(model).decode_shots(rows)
    few, enough = (_on_a_short_graph(decoder, Handed(span)) for span in (1, 14))
    assert (few.short, enough.short) == (12, 60)
    assert (few.decode_shots(rows) != want).any()
    np.testing.assert_array_equal(enough.decode_shots(rows), want)


@native
@pytest.mark.parametrize("name", DECODERS)
@pytest.mark.parametrize("span", (13, 20, 30))
def test_twelve_passes_of_a_walked_circuit_are_refused(always, monkeypatch, name, span):
    """`FoldedErrorModel` writes out the first rounds until they are alike, so too few passes are seen here."""
    monkeypatch.setattr(_from_circuit, "short_passes", lambda span: 12)
    folded = FoldedErrorModel.from_circuit(far_circuit(2, span, 400))
    assert folded.spans == (span,)
    assert _on_a_short_graph(Decoder.create(name), folded) is None


def in_every_way(made, rows) -> list[np.ndarray]:
    """The predictions of one call, of four threads in it, of a call for each shot, and of such calls at the same time."""
    single = [rows[i:i + 1] for i in range(len(rows))]
    out = [made.decode_shots(rows), made._decode_shots_threads(rows, 4),
           np.concatenate([made.decode_shots(row) for row in single])]
    with ThreadPoolExecutor(4) as pool:
        out.append(np.concatenate(list(pool.map(made.decode_shots, single))))
    return out


@native
@pytest.mark.parametrize("equal", (False, True))
@pytest.mark.parametrize("name, q", (("union_find", 2), ("union_find", 3), ("pymatching", 2)))
def test_both_sides_of_the_border(name, q, equal):
    """The longest loop that is written out and the shortest one that is not, with the border as it is set."""
    decoder = Decoder.create(name)

    def make(passes):
        return decoder_for_circuit(decoder, random_circuit(3, q, passes, equal=equal))

    low, high = 20, 20_000
    assert not isinstance(make(low), _Folded) and isinstance(make(high), _Folded)
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if isinstance(make(middle), _Folded) else (middle, high)
    for passes in (low, high):
        model = DetectorErrorModel.from_circuit(random_circuit(3, q, passes, equal=equal))
        rows, flat = shots_of(model, 24, 5), decoder.compile_decoder_for_dem(model)
        want, made = flat.decode_shots(rows), make(passes)
        assert isinstance(made, _Folded) == (passes == high)
        for got in in_every_way(made, rows):
            np.testing.assert_array_equal(got, want)


@native
@pytest.mark.parametrize("equal", (False, True))
def test_calls_across_the_change_to_the_whole_graph(always, monkeypatch, equal):
    """One shot a call, and calls at the same time, while the decoder goes over to the whole graph between two of them."""
    circuit = random_circuit(5, 2, 400, equal=equal)
    decoder, model = Decoder.create("pymatching"), DetectorErrorModel.from_circuit(circuit)
    rows = shots_of(model, 60, 2)
    want = decoder.compile_decoder_for_dem(model).decode_shots(rows)
    made = decoder_for_circuit(decoder, circuit)
    monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE", 1)
    edges = made._enough_events()
    for part in (0.3, 0.6, 2.4):                       # of the events of one round over all shots
        monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE", part * np.count_nonzero(rows) / edges)
        made = decoder_for_circuit(decoder, circuit)
        for got in in_every_way(made, rows):
            np.testing.assert_array_equal(got, want)
        assert made._whole_pays(0)


@native
@pytest.mark.parametrize("name", DECODERS)
def test_a_folded_model(always, name):
    circuit = random_circuit(6, 2, 300)
    folded, decoder = FoldedErrorModel.from_circuit(circuit), Decoder.create(name)
    model = DetectorErrorModel.from_circuit(circuit)
    rows, flat = shots_of(model, 100, 1), decoder.compile_decoder_for_dem(model)
    made = decoder_for_folded(decoder, folded)
    assert isinstance(made, _Folded)
    short = decoder_for_folded(decoder, FoldedErrorModel.from_circuit(random_circuit(6, 2, 8)))
    assert not isinstance(short, _Folded)
    for each in (made, pickle.loads(pickle.dumps(made))):
        np.testing.assert_array_equal(each.decode_shots(rows), flat.decode_shots(rows))
    for got, want in zip(made.decode_shots_with_lines(rows), flat.decode_shots_with_lines(rows)):
        np.testing.assert_array_equal(got, want)


@native
@pytest.mark.parametrize("edges_per_event", (0, 10 ** 9))
def test_matching_goes_over_to_the_whole_graph(always, monkeypatch, edges_per_event):
    """After many events, or when most shots have a tie. The predictions stay the same."""
    monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE", edges_per_event)
    circuit = random_circuit(5, 2, 400, equal=True)
    decoder, model = Decoder.create("pymatching"), DetectorErrorModel.from_circuit(circuit)
    rows, flat = shots_of(model, 300, 2), decoder.compile_decoder_for_dem(model)
    made = decoder_for_circuit(decoder, circuit)
    assert made._whole is None
    for part in np.array_split(rows, 7):
        np.testing.assert_array_equal(made._decode_shots_threads(part, 2), flat.decode_shots(part))
    assert made._whole_pays(1) == (edges_per_event == 0 or 2 * made._ties > made._shots)


def clumps(rng, detectors: int, step: int, shots: int) -> tuple:
    """Rows of events in a few places, often at the first or the last detectors, as a tie is there more often than in a sample."""
    out = []
    for _ in range(shots):
        events = []
        for _ in range(rng.integers(1, 5)):
            wide = int(rng.integers(1, 8)) * step
            at = int(rng.choice([0, detectors - wide, rng.integers(0, detectors - wide)]))
            events.append(at + rng.integers(0, wide, int(rng.integers(1, 9))))
        out.append(np.unique(np.concatenate(events)))
    ptr = np.concatenate([[0], np.cumsum([o.size for o in out])]).astype(np.int64)
    det = np.concatenate(out).astype(np.int64)
    return ptr, det, np.ones_like(det)


def uneven_code(data: tuple, measured: tuple, passes: int) -> Circuit:
    """A repetition code with a rate for each data qudit and each check, so that edges have few but different weights."""
    n, m = len(data), len(measured)
    head, body, tail = (Circuit(n + m, 2) for _ in range(3))

    def checks(circuit, noisy):
        for i, p in enumerate(data):
            circuit.add_gate("N1", i, prob=p, noise_channel="f")
        for i, p in enumerate(measured):
            circuit.add_gate("CNOT", i, n + i)
            circuit.add_gate("CNOT", i + 1, n + i)
            if noisy:
                circuit.add_gate("N1", n + i, prob=p, noise_channel="f")
            circuit.add_gate("M", n + i)
            circuit.add_gate("RESET", n + i)

    head.add_gate("RESET", list(range(n + m)))
    checks(head, True)
    for i in range(m):
        head.add_gate("DETECTOR", expr=f"rec[-{m - i}]")
    checks(body, True)
    checks(tail, False)
    for circuit in (body, tail):
        for i in range(m):
            circuit.add_gate("DETECTOR", expr=f"rec[-{m - i}] + rec[-{2 * m - i}]")
    tail.add_gate("M", list(range(n)))
    for i in range(m):
        tail.add_gate("DETECTOR", expr=f"rec[-{n - i}] + rec[-{n - i - 1}] + rec[-{n + m - i}]")
    tail.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-{n}]")
    return head + body * passes + tail


@native
@pytest.mark.skipif(not hasattr(sdim_native(), "tie_events"), reason="sdim._native without tie_events")
def test_ties_without_the_whole_graph(always, monkeypatch):
    """PyMatching decodes only what is around a tie, on the short graph, and gives the answer of the whole graph."""
    monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE", 1e9)
    seen = {"ties": 0, "whole": 0, "alone": 0}
    ties = _folded.FoldedMatching._decode_ties

    def counted(self, shots, *rest):
        left = ties(self, shots, *rest)
        seen["ties"] += shots.size
        seen["whole"] += left.size
        return left

    monkeypatch.setattr(_folded.FoldedMatching, "_decode_ties", counted)
    rng = np.random.default_rng(8)
    decoder = Decoder.lookup("pymatching")()
    for seed in range(36):
        if seed % 3:                            # regions that never meet, but come to the two ends of one long edge
            n = int(rng.integers(3, 6))
            rates = [[0.002, 0.08], [0.001, 0.01, 0.1], [0.02, 0.05]][seed % 4 % 3]
            circuit = uneven_code(tuple(rng.choice(rates, n).tolist()), tuple(rng.choice(rates, n - 1).tolist()), 400 + 10 * seed)
        else:
            circuit = random_circuit(seed, 2, 400 + 10 * seed, equal=True)
        made = decoder_for_circuit(decoder, circuit)
        if not isinstance(made, _Folded):
            continue
        rows = clumps(rng, made.num_detectors, made.period.detectors, 400)
        flat = decoder.compile_decoder_for_dem(DetectorErrorModel.from_circuit(circuit))
        want = flat.decode_shots_sparse(*rows)
        np.testing.assert_array_equal(made.decode_shots_sparse(*rows), want)
        seen["alone"] += made._whole is None and made._ties == 0
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(made)).decode_shots_sparse(*rows), want)
    assert seen["ties"] > 100 and 2 * seen["whole"] < seen["ties"] and seen["alone"] > 4, seen


@native
def test_a_tie_with_an_event_across_an_edge(always):
    """The regions of the first event and of the others never meet, but an edge joins them, and the answer depends on it."""
    circuit = uneven_code((0.002, 0.08, 0.002, 0.08), (0.001,) * 3, 1000)
    decoder = Decoder.lookup("pymatching")()
    made, flat = decoder_for_circuit(decoder, circuit), decoder.compile_decoder_for_dem(DetectorErrorModel.from_circuit(circuit))
    assert isinstance(made, _Folded)
    events = np.array([590, 591, 593, 601], dtype=np.int64)
    for moved in range(-590, 2300, 3):
        rows = np.array([0, 4], dtype=np.int64), events + moved, np.ones(4, dtype=np.int64)
        np.testing.assert_array_equal(made.decode_shots_sparse(*rows), flat.decode_shots_sparse(*rows), err_msg=str(moved))


@native
def test_the_events_around_a_tie():
    """`tie_events` against the steps written out: an event reaches the detectors within its distance to the boundary, and two
    events belong together if a detector is in both reaches or an edge goes from one to the other."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    native_ties = getattr(sdim_native(), "tie_events", None)
    if native_ties is None:
        pytest.skip("sdim._native without tie_events")
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(5, 60))
        u, v = np.triu_indices(n, 1)
        use = rng.random(u.size) < 3 / n
        u, v, w = u[use], v[use], rng.integers(1, 9, int(use.sum()))
        ends = np.concatenate([u, v])
        order = np.argsort(ends, kind="stable")
        start = np.concatenate([[0], np.cumsum(np.bincount(ends, minlength=n))]).astype(np.int64)
        other = np.concatenate([v, u])[order].astype(np.int64)
        length = np.concatenate([w, w])[order].astype(np.int64)
        near = rng.integers(0, 12, n).astype(np.int64)
        distance = dijkstra(csr_matrix((w, (u, v)), shape=(n, n)), directed=False)
        # A way to the boundary is never longer than one by another detector.
        near = np.min(distance + near, axis=1).astype(np.int64)
        events = np.flatnonzero(rng.random(n) < 0.4).astype(np.int64)
        if not events.size:
            continue
        inside = (distance[events] <= near[events][:, None]).astype(np.int64)
        edge = np.eye(n, dtype=np.int64)
        edge[u, v] = edge[v, u] = 1
        meet = inside @ edge @ inside.T > 0
        name = connected_components(csr_matrix(meet), directed=False)[1]
        ptr = np.array([0, events.size], dtype=np.int64)
        for k, event in enumerate(events):
            moved, at, found = native_ties(start, other, length, np.stack([near] * 3), int(near.max()),
                                           np.array([1, 0, 0, n], dtype=np.int64), ptr, events, np.zeros(1, dtype=np.int64),
                                           np.array([0, 1], dtype=np.int64), np.array([event], dtype=np.int64))
            assert moved.tolist() == [0]
            assert found.tolist() == events[name == name[k]].tolist()


def test_a_short_loop_is_written_out():
    """The border as it is set. Below it the model is that of `from_circuit`, from the walk where there is one."""
    for name in DECODERS:
        assert not isinstance(compare_with_flat(name, random_circuit(3, 2, 100)), _Folded)


def ring_circuit(checks: int, passes: int) -> Circuit:
    """Checks on a ring of data qubits, each between two of them, so that no detector is next to a boundary."""
    head, body, tail = (Circuit(2 * checks, 2) for _ in range(3))
    for circuit, noisy in ((head, False), (body, True), (tail, False)):
        for i in range(checks if noisy else 0):
            circuit.add_gate("N1", i, prob=0.003, noise_channel="f")
        for i in range(checks):
            circuit.add_gate("CNOT", i, checks + i)
            circuit.add_gate("CNOT", (i + 1) % checks, checks + i)
        for i in range(checks):
            if noisy:
                circuit.add_gate("N1", checks + i, prob=0.003, noise_channel="f")
            circuit.add_gate("M", checks + i)
            circuit.add_gate("RESET", checks + i)
        for i in range(0 if circuit is head else checks):
            circuit.add_gate("DETECTOR", expr=f"rec[-{checks - i}] + rec[-{2 * checks - i}]")
    tail.add_gate("M", 0)
    tail.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return head + body * passes + tail


@native
@pytest.mark.parametrize("memory", (True, False))
def test_dense_shots_without_a_boundary(monkeypatch, memory):
    """
    Shots that are one part from end to end, with an even or an odd number of events. They go to the whole graph after one
    longer graph, and not to one of twice the passes again and again. Without the memory for it they still do.
    """
    circuit = ring_circuit(4, 1500)
    decoder, model = Decoder.create("pymatching"), DetectorErrorModel.from_circuit(circuit)
    rng = np.random.default_rng(1)
    rows = (rng.random((6, model.num_detectors)) < np.array([0.02, 0.02, 0.05, 0.05, 0.1, 0.1])[:, None]).astype(np.int64)
    rows[:, 0] ^= (rows.sum(axis=1) + np.arange(6)) % 2
    rows = np.concatenate([rows, shots_of(model, 20, 4)[:20]])
    want = decoder.compile_decoder_for_dem(model).decode_shots(rows)
    made = decoder_for_circuit(decoder, circuit)
    assert isinstance(made, _Folded)
    if not memory:
        monkeypatch.setattr(made, "_has_whole", lambda: False)
    for i in range(len(rows)):
        np.testing.assert_array_equal(made.decode_shots(rows[i:i + 1]), want[i:i + 1])
    assert (len(made._levels) <= 2) == memory


@native
def test_no_memory_for_the_whole_graph(always, monkeypatch):
    """The change to the whole graph only saves time, so a decoder without the memory for it goes on, and asks once."""
    circuit = random_circuit(5, 2, 400)
    decoder, model = Decoder.create("pymatching"), DetectorErrorModel.from_circuit(circuit)
    rows = shots_of(model, 100, 2)[:100]
    want = decoder.compile_decoder_for_dem(model).decode_shots(rows)
    made, asked = decoder_for_circuit(decoder, circuit), []
    own = made._compiled

    def compiled(passes):
        if passes == made.passes:
            asked.append(passes)
            raise MemoryError
        return own(passes)

    monkeypatch.setattr(made, "_compiled", compiled)
    monkeypatch.setattr(_folded, "_EVENTS_PER_EDGE", 0)
    for _ in range(3):
        np.testing.assert_array_equal(made.decode_shots(rows), want)
    assert asked == [made.passes] and made._whole is None


MEMORY_CHECK = """
import sys
import numpy as np
from test_from_circuit import random_circuit
from shepherd.decoder import Decoder
from shepherd.decoders._folded import _Folded
from shepherd.decoders._from_circuit import decoder_for_circuit

def peak():
    return next(int(line.split()[1]) for line in open("/proc/self/status") if line.startswith("VmHWM")) / 1024

def run(rounds):
    for name in ("union_find", "pymatching"):
        made = decoder_for_circuit(Decoder.create(name), random_circuit(7, 2, rounds))
        assert isinstance(made, _Folded)
        # Two events in the last rounds.
        made.decode_shots_sparse(np.array([0, 2]), made.num_detectors - np.array([9, 8]), np.array([1, 1]))
        assert made._whole is None

run(10_000)
before = peak()
run(100_000)
print(peak() - before)
"""


@native
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_memory_does_not_grow_with_the_rounds():
    """Ten times the rounds, 100,000 of them, take no more memory. Written out they would take several 100 MiB."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([os.path.dirname(__file__), *sys.path])}
    out = subprocess.run([sys.executable, "-c", MEMORY_CHECK], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0, out.stderr
    assert float(out.stdout) < 5
