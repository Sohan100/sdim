"""
A DetectorErrorModel held as flat arrays (sdim._model_store) against one that holds its list.

The reference is the list that `_Compiled.mechanisms` makes, which no store takes part in.
"""
import copy
import dataclasses
import pickle
import random
import threading

import numpy as np
import pytest

from sdim import Circuit, _backend, dem as dem_module
from sdim._model_store import ModelStore
from sdim.dem import DetectorErrorModel, ErrorMechanism

PRIMES = (2, 3, 5, 7, 65537, 2147483629)
needs_native = pytest.mark.skipif(_backend._native() is None, reason="needs the C++ extension")


def noisy_circuit(q: int, seed: int, rounds: int = 3, qudits: int = 5) -> Circuit:
    """A random repetition-code-like circuit whose detectors are deterministic without noise."""
    rng = random.Random(seed)
    data, anc = qudits, qudits - 1
    circuit = Circuit(data + anc, q)
    circuit.add_gate("RESET", list(range(data + anc)))
    m = 0
    for r in range(rounds):
        for a in range(anc):
            if rng.random() < 0.7:
                circuit.add_gate("N1", rng.randrange(data), prob=rng.choice([0.01, 0.02, 0.1]),
                                 noise_channel=rng.choice(["d", "f", "p"]))
            circuit.add_gate("CNOT", a, data + a)
            if rng.random() < 0.7:
                circuit.add_gate("N2", a, data + a, prob=rng.choice([0.01, 0.03]))
            circuit.add_gate("CNOT_INV", a + 1, data + a)
        circuit.add_gate("N1", list(range(data)), prob=0.005, noise_channel="d")
        for a in range(anc):
            circuit.add_gate("M", data + a)
            circuit.add_gate("DETECTOR", expr=f"rec[{m + a}]")
        circuit.add_gate("RESET", list(range(data, data + anc)))
        m += anc
    circuit.add_gate("M", list(range(data)))
    for a in range(anc):
        circuit.add_gate("DETECTOR", expr=f"rec[{m + a}] - rec[{m + a + 1}]", label=f"end {a}")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[{m}]")
    return circuit


def outcome(read, model):
    """What read(model) gives, or the error it raises."""
    try:
        return read(model)
    except ValueError as error:
        return str(error)


def held(model):
    return model.__dict__["mechanisms"]


def pair(q, seed=0, merge=True, **kwargs):
    """The same model twice: as from_circuit gives it, and holding a list from the start."""
    circuit = noisy_circuit(q, seed, **kwargs)
    model = DetectorErrorModel.from_circuit(circuit, merge=merge)
    listed = object.__new__(DetectorErrorModel)
    listed.__dict__.update(model.__dict__)      # in the same order, which pickles keep
    listed.mechanisms = dem_module._compile(circuit).mechanisms(merge)
    assert type(held(listed)) is list
    return model, listed


@needs_native
@pytest.mark.parametrize("q", PRIMES)
@pytest.mark.parametrize("merge", [True, False])
def test_the_list_made_from_a_store_is_the_list_of_the_mechanisms(q, merge):
    for seed in range(8):
        model, listed = pair(q, seed, merge)
        assert type(held(model)) is ModelStore
        assert len(held(model)) == len(listed.mechanisms)
        made = model.mechanisms
        assert held(model) is made and model.mechanisms is made
        assert made == listed.mechanisms and len(made) > 5
        for a, b in zip(made, listed.mechanisms):
            assert type(a) is ErrorMechanism and list(a.__dict__) == list(b.__dict__)
            assert type(a.probability) is float and type(a.source) is str
            assert [list(g.items()) for g in a.generators] == [list(g.items()) for g in b.generators]
            assert {type(x) for g in a.generators for item in g.items() for x in item} == {int}


@needs_native
@pytest.mark.parametrize("q", PRIMES)
def test_a_store_and_a_list_give_the_same_texts_pickles_copies_and_rows(q):
    def fresh():
        return pair(q, 3)

    readers = [repr, str, pickle.dumps, lambda m: pickle.dumps(m, 0), dataclasses.asdict,
               lambda m: pickle.dumps(copy.copy(m)), lambda m: pickle.dumps(copy.deepcopy(m)),
               lambda m: repr(dataclasses.replace(m, approximate=True)),
               lambda m: repr(m.to_lines()), lambda m: repr(m.to_generator_lines(approximate=True)),
               lambda m: (m.merge_lines(), repr(m))]
    for read in readers:
        model, listed = fresh()
        assert type(held(model)) is ModelStore
        assert outcome(read, model) == outcome(read, listed)
    model, listed = fresh()
    for a, b in zip(model.sample(3000, seed=4), listed.sample(3000, seed=4)):
        assert a.tobytes() == b.tobytes() and a.dtype == b.dtype
    model, listed = fresh()
    a, b = model.compile_sampler(seed=9), listed.compile_sampler(seed=9)
    for shots in (1, 700):
        assert all(x.tobytes() == y.tobytes() for x, y in zip(a.sample(shots), b.sample(shots)))
    model, listed = fresh()
    assert model == listed and listed == model


@needs_native
def test_dataclass_fields_and_the_constructor_are_unchanged():
    names = ["dimension", "num_detectors", "num_observables", "mechanisms", "detector_labels", "observable_labels",
             "approximate"]
    assert [f.name for f in dataclasses.fields(DetectorErrorModel)] == names
    a, b = DetectorErrorModel(3), DetectorErrorModel(3)
    assert a.mechanisms == [] and a.mechanisms is not b.mechanisms
    given = [ErrorMechanism(0.1, [{0: 1}])]
    assert DetectorErrorModel(3, 1, 0, given).mechanisms is given
    model, _ = pair(3)
    assert sorted(vars(model)) == sorted(names)
    del model.mechanisms
    with pytest.raises(AttributeError):
        model.mechanisms


@needs_native
def test_changes_after_the_first_read_belong_to_the_model():
    model, listed = pair(5)
    for m in (model, listed):
        m.mechanisms[0].probability = 0.5
        m.mechanisms.append(ErrorMechanism(0.25, [{0: 1}], "mine"))
        del m.mechanisms[2]
    assert str(model) == str(listed)
    model.mechanisms = []
    assert model.mechanisms == [] and not model.sample(5, seed=1)[0].any()
    shared = pair(3)[0]
    assert copy.copy(shared).mechanisms is shared.mechanisms


@needs_native
def test_a_subclass_keeps_a_list():
    class Mine(DetectorErrorModel):
        pass

    circuit = noisy_circuit(3, 1)
    mine = Mine.from_circuit(circuit)
    assert type(held(mine)) is list
    assert mine.mechanisms == DetectorErrorModel.from_circuit(circuit).mechanisms


@needs_native
def test_the_arrays_of_a_store_are_read_only():
    store = held(pair(3)[0])
    lines = held(pair(3)[0].to_lines())
    for part, names in [(store, ("probability", "first", "offset", "target", "coefficient")),
                        (store.sources, ("first", "rows")),
                        (lines, ("probability", "first", "offset", "target", "coefficient")),
                        (lines.sources, ("first", "rows", "pick_first", "pick"))]:
        for name in names:
            with pytest.raises(ValueError):
                getattr(part, name)[0] = 1


@needs_native
def test_threads_that_read_at_the_same_time_get_one_list():
    circuit = noisy_circuit(3, 2, rounds=30)
    for _ in range(20):
        model = DetectorErrorModel.from_circuit(circuit)
        gate, seen = threading.Barrier(4), []

        def read():
            gate.wait()
            seen.append(model.mechanisms)

        threads = [threading.Thread(target=read) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(seen) == 4 and all(s is model.mechanisms for s in seen)


@needs_native
def test_a_list_assigned_while_the_first_read_makes_its_own_stays(monkeypatch):
    dem, _ = pair(3)
    store = held(dem)
    make, other = ModelStore._list, []

    def slow(self, cls):
        made = make(self, cls)
        dem.mechanisms = other      # as another thread can at this point
        return made

    monkeypatch.setattr(ModelStore, "_list", slow)
    read = dem.mechanisms
    assert len(read) == len(store) > 0
    assert dem.mechanisms is other


@needs_native
def test_a_store_is_replaced_only_where_it_still_is():
    from sdim import _native
    held, made, other = object(), [1], [2]
    fields = {"mechanisms": held}
    _native.replace_held(fields, "mechanisms", held, made)
    assert fields == {"mechanisms": made}
    fields = {"mechanisms": other}
    _native.replace_held(fields, "mechanisms", held, made)
    assert fields["mechanisms"] is other
    fields = {}
    _native.replace_held(fields, "mechanisms", held, made)
    assert fields == {}


class SlotModel(DetectorErrorModel):
    __slots__ = ("tag",)


class SlotAndDictModel(DetectorErrorModel):
    __slots__ = ("tag",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.note = "in the __dict__"


class OwnStateModel(DetectorErrorModel):
    __slots__ = ("tag",)

    def __getstate__(self):
        return "own", super().__getstate__()

    def __setstate__(self, state):
        name, (fields, slots) = state
        assert name == "own"
        self.__dict__.update(fields)
        for key, value in slots.items():
            setattr(self, key, value)


class StateOfOtherBase:
    def __getstate__(self):
        return {**self.__dict__, "note": "from the other base"}


class TwoBasesModel(DetectorErrorModel, StateOfOtherBase):
    pass


@pytest.mark.parametrize("cls", [DetectorErrorModel, SlotModel, SlotAndDictModel, OwnStateModel, TwoBasesModel])
@pytest.mark.parametrize("again", [copy.copy, copy.deepcopy] + [
    lambda model, protocol=protocol: pickle.loads(pickle.dumps(model, protocol))
    for protocol in range(2, pickle.HIGHEST_PROTOCOL + 1)])
def test_copies_and_pickles_keep_what_a_subclass_adds(cls, again):
    # As at 2.0.0, whose model had no __getstate__.
    model = cls.from_circuit(noisy_circuit(3, 0))
    slots = "tag" in vars(cls)
    if slots:
        model.tag = 42
    model.extra = "x"
    made = again(model)
    assert type(made) is cls
    assert made == model
    assert type(held(made)) is list and made.mechanisms == model.mechanisms
    assert made.extra == "x"
    if slots:
        assert made.tag == 42
    if cls is SlotAndDictModel:
        assert made.note == "in the __dict__"
    if cls is TwoBasesModel:
        assert made.note == "from the other base"


@needs_native
def test_an_empty_model():
    circuit = Circuit(1, 3)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    model = DetectorErrorModel.from_circuit(circuit)
    assert model.mechanisms == [] and not model.sample(4, seed=0)[0].any()


@needs_native
def test_columns_that_do_not_fit_are_refused():
    make = _backend._native().model_mechanisms
    ints = lambda *v: np.array(v, dtype=np.int64)       # noqa: E731
    good = dict(probability=np.array([0.5]), first=ints(0, 1), offset=ints(0, 1), target=ints(0), coefficient=ints(1),
                source_first=ints(0, 1), source_rows=ints(0, 7, 2, -1), names=("N1[d]@",),
                pick_first=None, pick=None, share=0)
    assert make(ErrorMechanism, **good) == [ErrorMechanism(0.5, [{0: 1}], "N1[d]@7:q2")]
    for name, bad in [("first", ints(0, 2)), ("first", ints(1, 1)), ("first", ints(0)), ("offset", ints()),
                      ("offset", ints(0, 2)), ("target", ints(-1)), ("target", ints(0, 1)), ("target", ints(1 << 26)),
                      ("source_first", ints(0, 5)), ("source_rows", ints(1, 7, 2, -1)), ("source_rows", ints(0, 7)),
                      ("names", ()), ("names", ("\u00e9\u00e9",)), ("names", (3,))]:
        with pytest.raises(ValueError):
            make(ErrorMechanism, **{**good, name: bad})
    picked = dict(good, pick_first=ints(0, 2), pick=ints(0, 0))
    assert make(ErrorMechanism, **picked)[0].source == "N1[d]@7:q2+N1[d]@7:q2"
    for name, bad in [("pick", ints(0, 1)), ("pick", ints(-1, 0)), ("pick", ints(0)), ("pick_first", ints(0, 1)),
                      ("pick_first", ints(0))]:
        with pytest.raises(ValueError):
            make(ErrorMechanism, **{**picked, name: bad})
    merge = _backend._native().merge_line_groups
    assert [a.tolist() for a in merge(ints(0, 1, 0), np.array([0.5, 0.25, 0.5]))] == [[0.75, 0.25], [0, 1]]
    for group in (ints(1), ints(-1), ints(0, 2)):
        with pytest.raises(ValueError):
            merge(group, np.full(len(group), 0.5))
    with pytest.raises(ValueError):
        merge(ints(0, 0), np.array([0.5, 1.5]))


@needs_native
@pytest.mark.parametrize("q", PRIMES)
def test_sampling_reads_the_arrays_and_makes_no_list(q):
    reads = [lambda m: m.sample(500, seed=2), lambda m: m.sample(500, seed=2, dtype=np.int64),
             lambda m: m.compile_sampler(seed=3).sample(400),
             lambda m: m.compile_sampler(seed=3).sample(400, return_fired=True)[2],
             lambda m: m.compile_sampler(seed=np.random.SeedSequence(3)).sample(40),
             lambda m: m.compile_sampler(seed=3, fast=True).sample(400),
             lambda m: m.compile_sampler(seed=3).sample_with_fault_count(2, 50)[:2],
             lambda m: m.sample(500, seed=2, postselect=[0]),
             lambda m: dem_module._sampler_arrays(m, [])[1],
             lambda m: m._flatten()]
    for merge in (True, False):
        for read in reads:
            model, listed = pair(q, 6, merge)
            a, b = read(model), read(listed)
            assert type(held(model)) is ModelStore
            for x, y in zip(a, b, strict=True):
                x, y = np.asarray(x), np.asarray(y)
                assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()


@needs_native
def test_a_changed_model_is_checked_and_reduced_again():
    for change in ({"num_observables": 0}, {"num_detectors": 3}, {"dimension": 3}, {"dimension": 2}):
        model, listed = pair(5, 6)
        for m in (model, listed):
            m.__dict__.update(change)
        for read in (lambda m: [a.tolist() for a in m.sample(200, seed=1)], lambda m: [a.tolist() for a in m._flatten()],
                     lambda m: [a.tolist() for a in m.compile_sampler(seed=1).sample(9)]):
            assert outcome(read, model) == outcome(read, listed)
        assert type(held(model)) is ModelStore
    # The arrays of a store stay as they are.
    model, _ = pair(5, 6)
    before = held(model).coefficient.tobytes()
    model.dimension = 2
    model._flatten()
    assert held(model).coefficient.tobytes() == before


@needs_native
def test_reports_and_fault_counts_read_the_arrays():
    from sdim.fault_count import _counted_mechanisms
    from sdim.reports import _dem_part
    model, listed = pair(3, 6)
    assert _dem_part(model) == _dem_part(listed)
    for a, b in zip(_counted_mechanisms(model), _counted_mechanisms(listed), strict=True):
        assert a.tobytes() == b.tobytes() and a.dtype == b.dtype
    assert type(held(model)) is ModelStore


@needs_native
@pytest.mark.parametrize("merge", [True, False])
def test_every_way_to_build_a_model_gives_a_store(merge):
    # The direct path, then the responses kept for a second build, then a circuit with too many
    # calls for the direct path.
    small, large = noisy_circuit(3, 4), noisy_circuit(3, 4, rounds=200)
    for circuit in (small, small, small, large, large, large):
        model = DetectorErrorModel.from_circuit(circuit, merge=merge)
        assert type(held(model)) is ModelStore
        assert model.mechanisms == dem_module._compile(circuit).mechanisms(merge)


def chain(*names):
    """The model after the methods `names`, each a new model or a change in place."""
    def run(model):
        for name in names:
            made = getattr(model, name)(**({"approximate": True} if name == "to_generator_lines" else {}))
            model = model if made is None else made
        return model
    return run


CHAINS = [("to_lines",), ("to_generator_lines",), ("merge_lines",), ("to_generator_lines", "merge_lines"),
          ("to_lines", "merge_lines"), ("to_lines", "to_lines"), ("to_lines", "to_generator_lines", "merge_lines"),
          ("to_generator_lines", "to_lines")]


@needs_native
@pytest.mark.parametrize("q", (2, 3, 5, 7, 2147483629))
@pytest.mark.parametrize("names", CHAINS, ids="-".join)
def test_models_of_lines_are_made_from_the_arrays(q, names):
    run = chain(*names)
    for merge in (True, False):
        model, listed = pair(q, 11, merge)
        a, b = outcome(run, model), outcome(run, listed)
        if type(a) is str:
            assert a == b and q > 1000      # too many lines for one mechanism
            continue
        assert type(held(a)) is ModelStore and type(a) is type(b)
        assert "merge_lines" == names[0] or type(held(model)) is ModelStore
        assert pickle.dumps(a) == pickle.dumps(b) and a == b
        assert vars(a).keys() == vars(b).keys()


@needs_native
def test_many_lines_share_their_sources_as_before(monkeypatch):
    # The lines are made a batch at a time beyond _LINE_BATCH of them, and those of one batch that
    # come from the same mechanisms share one str, which a pickle shows.
    for batch in (7, 64, 1000):
        monkeypatch.setattr(dem_module, "_LINE_BATCH", batch)
        model, listed = pair(3, 12, False)
        assert pickle.dumps(model.to_lines()) == pickle.dumps(listed.to_lines())
        assert model._line_arrays()[0].tolist() == [m.probability for m in listed.to_lines().mechanisms]


@needs_native
def test_merging_refuses_a_probability_as_before():
    for bad in (1.5, -0.25, float("nan")):
        messages = []
        for model in pair(3, 5, False):
            store = held(model)
            if type(store) is ModelStore:
                probability = np.full(len(store), bad)
                model.mechanisms = ModelStore(probability, *store.columns()[1:], store.sources)
            else:
                for m in store:
                    m.probability = bad
            for read in (chain("merge_lines"), chain("to_lines")):
                messages.append(outcome(read, model))
        assert messages[:2] == messages[2:] and all(type(m) is str for m in messages)


@needs_native
def test_the_sampler_set_up_refuses_columns_that_do_not_fit():
    model, _ = pair(3)
    columns = held(model).columns()
    n = model.num_detectors + model.num_observables

    def plan(cols, targets=n):
        return _backend._native().dem_sampler_plan(cols, ErrorMechanism, 3, targets, True)

    assert plan(columns) is not None and plan(columns, 2) is None
    for k, array in enumerate(columns):
        for bad in (array[:-1], array[::2], array.astype(np.float32), array.reshape(1, -1), array.tolist(), None):
            assert plan(columns[:k] + (bad,) + columns[k + 1:]) is None
    assert plan(columns[:4]) is None
    assert plan((np.full(len(columns[0]), np.nan),) + columns[1:]) is None


@needs_native
@pytest.mark.parametrize("merge", [True, False])
@pytest.mark.parametrize("q", PRIMES)
def test_channels_of_class_keys(q, merge):
    one = [{"X*": 0.01}, {"X*": 0.01, "Z*": 0.03, "X*Z*": 0.01}]
    two = [{"Z*,I": 0.02}, {"X*,I": 0.02, "I,X*": 0.01, "X*,X*": 0.01}]
    names = set()
    for a in one:
        for b in two:
            circuit = Circuit(3, q)
            circuit.add_gate("RESET", [0, 1, 2])
            circuit.add_gate("N1", [0, 1], pauli_probs=a)
            circuit.add_gate("N1", [0, 2], prob=0.02, noise_channel="f")
            circuit.add_gate("N2", 0, 1, pauli_probs=b)
            circuit.add_gate("N2", 1, 2, prob=0.03)
            circuit.add_gate("M", [0, 1, 2])
            for k in range(3):
                circuit.add_gate("DETECTOR", expr=f"rec[{k}]")
            model = DetectorErrorModel.from_circuit(circuit, merge=merge)
            assert type(held(model)) is ModelStore
            listed = dem_module._compile(circuit).mechanisms(merge)
            assert type(listed) is list and listed
            assert repr(model.mechanisms) == repr(listed)
            names |= {part.split("@")[0] for m in listed for part in m.source.split("+")}
    assert {"N1[X*]", "N1[X*Z*]", "N1[f]", "N2", "N2[X*,X*]"} <= names


def random_text(q: int, seed: int) -> str:
    """A model's text that sdim would not write: entries out of order, repeated or 0, dependent generators, ..."""
    rng = random.Random(seed)
    nd, no = 5, 2
    lines = [f"DIMENSION {q}", f"DETECTORS {nd}", f"OBSERVABLES {no}", "DETECTOR D1 \"a\""]

    def generator():
        targets = [rng.choice([f"D{rng.randrange(nd)}", f"L{rng.randrange(no)}"]) for _ in range(rng.randrange(5))]
        return " ".join(f"{t}={rng.choice([0, 1, 1, 1, q - 1, -1, q, rng.randrange(q)])}" for t in targets)

    for _ in range(rng.randrange(25)):
        p = rng.choice(["0.01", "1e-3", "0.02", "0.0", "1.0", "0", repr(rng.random())])
        gens = [generator() for _ in range(rng.choice([1, 1, 1, 2, 2, 3]))]
        if len(gens) > 1 and rng.random() < 0.3:
            gens[1] = gens[0]
        source = rng.choice(["", " # ", " # N1[d]@3:q1", " # x", " # a \u00e9\u4e2d b", " # p # q", " # +\U0001f600+"])
        lines.append(f"ERROR({p}) {' | '.join(gens)}{source}")
    return "\n".join(lines) + "\n"


@needs_native
@pytest.mark.parametrize("q", [*PRIMES, 4, 6, 9, 2 ** 31 - 2])
def test_a_model_read_from_text_is_the_model_of_its_list(q, tmp_path):
    path = tmp_path / "model.dem"

    def merged(m):
        m.merge_lines()
        return m

    def written(m):
        m.write_to_file(tmp_path / "again.dem", comment="c")
        return (tmp_path / "again.dem").read_bytes()

    def sampled(m):
        return [a.tobytes() for a in m.sample(300, seed=4)]

    steps = [lambda m: repr(m), lambda m: str(m), written, lambda m: pickle.dumps(m), lambda m: repr(copy.deepcopy(m)),
             sampled, lambda m: m.compile_sampler(seed=1).sample(200)[0].tobytes(),
             lambda m: repr(merged(m)), lambda m: str(merged(merged(m))), lambda m: sampled(merged(m)),
             lambda m: repr(m.to_lines()), lambda m: str(m.to_lines()), lambda m: repr(merged(m).to_lines()),
             lambda m: repr(m.to_generator_lines()), lambda m: str(m.to_generator_lines()),
             lambda m: repr(m.to_generator_lines().line_mechanism),
             lambda m: repr(m == copy.deepcopy(m)), lambda m: [x.source for x in m.mechanisms]]
    results = set()
    for seed in range(3 if q == 65537 else 30):      # to_lines makes 65538 lines of each plane
        path.write_text(random_text(q, seed), encoding="utf-8")
        for step in steps:
            stored = DetectorErrorModel.read_from_file(path, check_dimension_prime=False)
            with _backend._without_native():
                listed = DetectorErrorModel.read_from_file(path, check_dimension_prime=False)
            assert type(held(stored)) is ModelStore and type(held(listed)) is list
            got = result_of(lambda: step(stored))
            assert got == result_of(lambda: step(listed)), (seed, steps.index(step))
            results.add(got[0])
    assert "ok" in results


def result_of(call):
    try:
        return "ok", call()
    except Exception as error:
        return "raised", type(error), str(error)


@needs_native
def test_a_text_that_no_store_holds_is_read_into_the_list(tmp_path):
    path = tmp_path / "model.dem"
    for text in ["DIMENSION 2147483659\nDETECTORS 1\nERROR(0.5) D0=1 # a\n",
                 "DIMENSION 2\nDETECTORS 1\nTABLE T0 2 0.25:0,1\nERROR[T0] D0=1 | 0 # a\nERROR(0.5) D0=1\n"]:
        path.write_text(text, encoding="utf-8")
        model = DetectorErrorModel.read_from_file(path)
        assert type(held(model)) is list
        with _backend._without_native():
            assert DetectorErrorModel.read_from_file(path) == model

    # Only the native part, since the model would hold a list of 2**26 labels.
    text = f"DIMENSION 3\nDETECTORS {(1 << 26) + 1}\nERROR(0.5) D0=1 | D%d=2 # a\n"
    for target, held_as in [((1 << 26) - 1, tuple), (1 << 26, list)]:
        read = _backend._native().read_dem(text % target, ErrorMechanism, lambda number, q: None, print, True)
        assert type(read[-1]) is held_as
    assert read[-1] == [ErrorMechanism(0.5, [{0: 1}, {1 << 26: 2}], "a")]

    class Mine(DetectorErrorModel):
        pass

    path.write_text("DIMENSION 3\nDETECTORS 1\nERROR(0.5) D0=1 # a\n", encoding="utf-8")
    assert type(held(Mine.read_from_file(path))) is list
    assert type(held(DetectorErrorModel.read_from_file(path))) is ModelStore


@needs_native
@pytest.mark.parametrize("q", PRIMES)
def test_writing_reads_the_arrays_and_makes_no_list(q, tmp_path):
    path = tmp_path / "model.dem"
    model = DetectorErrorModel.from_circuit(noisy_circuit(q, 3))
    for chain in (model, model.to_generator_lines()):
        text = str(chain)
        chain.write_to_file(path)
        assert type(held(chain)) is ModelStore
        again = DetectorErrorModel.read_from_file(path)
        assert str(again) == text and type(held(again)) is ModelStore
        copied = copy.deepcopy(chain)
        assert type(held(copied)) is list and str(copied) == text
        with _backend._without_native():
            assert str(copied) == text
