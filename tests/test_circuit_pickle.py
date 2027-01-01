"""Pickles, copies and comparisons of circuits that hold loops, or many operations."""
import copy
import os
import pickle
import random
import signal
import struct
import threading

import numpy as np
import pytest

from sdim import Circuit, Program, _circuit_equal, _circuit_pickle, circuit, read_circuit, write_circuit
from sdim._magic_tools import scale_noise
from sdim.stim_io import from_stim, to_stim

SEEDS = range(40)


def _open(c):
    return type(c.__dict__["operations"]) is not list


def _loops(c):
    store = c.__dict__["operations"]
    return _open(c) and (store.folded or store.short is not None)


def _text(rng, depth, records):
    """Stim text whose lookbacks stay behind the `records` that are there before it, and the records after it."""
    lines, seen = [], records
    for _ in range(rng.randint(1, 5)):
        a, b = rng.sample(range(5), 2)
        kind = rng.randrange(9)
        if kind == 0 and depth:
            inner, after = _text(rng, depth - 1, seen)
            times = rng.randint(1, 5)
            lines += [f"REPEAT {times} {{", *inner, "}"]
            seen += times * (after - seen)
        elif kind == 1:
            lines.append(f"M {a} {b}")
            seen += 2
        elif kind == 2 and seen:
            back = " ".join(f"rec[-{k}]" for k in rng.sample(range(1, seen + 1), min(seen, rng.randint(1, 3))))
            lines.append(rng.choice(["DETECTOR(1, 2) ", "DETECTOR ", "OBSERVABLE_INCLUDE(1) "]) + back)
        elif kind == 3 and seen:
            lines.append(f"CX rec[-{rng.randint(1, seen)}] {a}")
        else:
            lines.append(rng.choice([f"H {a} {b}", f"CX {a} {b}", f"X_ERROR(0.01) {a} {b}", "TICK", f"DEPOLARIZE2(0.02) {a} {b}",
                                     f"PAULI_CHANNEL_1(0.01, 0.02, 0) {a} {b}", f"R {a}", f"S {a}"]))
    return lines, seen


def _made(rng, q):
    """A circuit of random gates, tables and loops, made in several ways."""
    c = Circuit(5, q)
    for _ in range(rng.randint(1, 4)):
        kind = rng.randrange(7)
        if kind == 5:
            c.add_gate("OUTPUT_QUBITS", name=f"out{len(c.__dict__)}", qudits=[0, 2])
            c.add_gate("DECISION", index=0, rec="rec[-1]") if rng.random() < 0.3 else c.add_gate("X", [0, 1])
        elif kind == 6 and q < 10:
            flat = [0.9] + [0.0] * (q ** 4 - 2) + [0.1]
            c.add_gate("N2", [0, 1], [2, 3], prob_dist=flat)
            c.add_gate("N2", 0, 4, prob_dist=flat)
        elif kind == 0:
            table = {"X": 0.01, "Z": 0.02}
            c.add_gate("N1", [0, 3], pauli_probs=table)
            c.add_gate("N1", 1, pauli_probs=c.__dict__["operations"] and table)
        elif kind == 1:
            c.add_gate("M", rng.sample(range(5), 3))
            c.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
        elif kind == 2:
            c.add_gate("N2", [0, 1], [2, 3], prob=0.02)
            c.add_gate("CNOT", 0, [1, 2])
        elif kind == 3:
            more = Circuit(5, q)
            more.add_gate("H", [0, 1])
            more.add_gate("N1", rng.randrange(5), prob=0.03)
            c += more * rng.randint(2, 30)
        else:
            c = c * rng.randint(1, 3)
    return c


def _circuit(seed):
    rng = random.Random(seed)
    q = rng.choice([2, 3, 2147483629])
    if q == 2 and rng.random() < 0.7:
        c = from_stim("\n".join(_text(rng, 3, 0)[0]) + "\nH 4")
        return c * rng.randint(1, 3) if rng.random() < 0.3 else c
    return _made(rng, q)


def _all(c):
    """Every instruction, and which instructions, params and tables are one object."""
    numbers = {}
    sharing = []
    for op in c.operations:
        inner = [value for value in (op.params or {}).values() if type(value) in (dict, list)]
        sharing.append([numbers.setdefault(id(x), len(numbers)) for x in (op, op.params, *inner)])
    return [(op.gate_name, op.name, op.gate_id, op.qudit_index, op.target_index, op.params) for op in c.operations], sharing


@pytest.fixture
def arrays(monkeypatch):
    """Every circuit counts as a large one."""
    monkeypatch.setattr(circuit, "_FEW_PICKLED", 0)
    monkeypatch.setattr(circuit, "_SMALL_CALLS", -1)
    monkeypatch.setattr(circuit, "_FEW_CALLS", 0)
    monkeypatch.setattr(circuit, "_is_large", lambda store: store is not None)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_pickle_holds_the_arrays_and_gives_the_circuit_back(arrays, seed):
    c = _circuit(seed)
    loops, text = _loops(c), to_stim(c) if c.dimension == 2 else None
    for protocol in (2, 5):
        data = pickle.dumps(c, protocol)
        assert b"_circuit_saved_by_sdim_2_1" in data
        loaded, deep = pickle.loads(data), copy.deepcopy(c)
        for other in (loaded, deep):
            assert _open(other) and _loops(other) == loops
            assert text is None or to_stim(other) == text
            assert vars(other).keys() == vars(c).keys()
            assert all(vars(other)[k] == vars(c)[k] for k in vars(c) if k != "operations")
            assert other == c
        # One more pickle of the loaded circuit gives it again.
        again = pickle.loads(pickle.dumps(loaded))
    assert _open(c) and _loops(c) == loops
    whole = _all(c)
    assert _all(loaded) == _all(deep) == _all(again) == whole


@pytest.mark.parametrize("seed", SEEDS)
def test_a_loaded_circuit_goes_on_like_the_first(arrays, seed):
    c = _circuit(seed)
    loaded = pickle.loads(pickle.dumps(c))
    made = []
    for one in (c, loaded):
        one.add_gate("H", [0, 1])
        joined = one * 3 + one
        joined.add_gate("M", [0, 1, 2, 3, 4])
        one += joined
        try:
            random.seed(5)
            np.random.seed(5)
            shots = Program(one).sample_measurements(3) if one.dimension < 100 else None
        except (ValueError, NotImplementedError) as error:
            shots = str(error)
        made.append((_all(joined), _all(one), shots if type(shots) is str or shots is None else np.asarray(shots).tolist()))
    assert made[0] == made[1]


def test_small_circuits_keep_the_pickle_with_the_list():
    c = Circuit(3, 3)
    c.add_gate("H", 0)
    looped = from_stim("REPEAT 5 {\nH 0\nM 0\nDETECTOR rec[-1]\n}")
    for one in (c, looped, c * 1000):
        data = pickle.dumps(one)
        assert b"saved_by" not in data
        one.operations
        assert pickle.dumps(one) == data


def test_a_large_circuit_whose_list_was_read_keeps_the_pickle_with_the_list():
    c = from_stim("REPEAT 40000 {\nH 0\nM 0\n}")
    assert b"saved_by" in pickle.dumps(c)
    flat = Circuit(2, 3)
    for _ in range(40000):
        flat.add_gate("H", [0, 1])
    assert b"saved_by" in pickle.dumps(flat) and pickle.loads(pickle.dumps(flat)) == flat
    c.operations
    assert b"saved_by" not in pickle.dumps(c)


@pytest.mark.parametrize("change", ["getstate", "reduce"])
def test_a_subclass_with_a_pickle_of_its_own_keeps_it(change):
    class Own(Circuit):
        pass

    if change == "getstate":
        Own.__getstate__ = lambda self: {"num_qudits": 2, "seen": len(self.operations)}
        c = copy.copy(Own(2, 2))
        assert vars(c)["seen"] == 0
    else:
        Own.__reduce__ = lambda self: (Circuit, (7, 3))
        assert copy.copy(Own(2, 2)).num_qudits == 7


def _damaged(rng, form):
    """The parts of a form with one of them changed."""
    parts = list(form)
    at = rng.randrange(1, len(parts))
    part = parts[at]
    kind = rng.randrange(4)
    if type(part) is tuple and len(part) == 2 and kind:
        part = (part[0], _bytes(rng, part[1])) if kind < 3 else (rng.choice([1, 2, 4, 8, 3, None]), part[1])
    elif type(part) is bytes and kind:
        part = _bytes(rng, part)
    elif type(part) is list and part and kind:
        part = [*part]
        i = rng.randrange(len(part))
        if type(part[i]) is tuple and kind > 1 and part[i]:
            inner = [*part[i]]
            inner[rng.randrange(len(inner))] = rng.choice([None, 0, 99, "M", (), ("a",), 2 ** 40, -1])
            part[i] = tuple(inner)
        else:
            part[i] = rng.choice([None, (), (1, 2, 3), {}, {1: 2}, 5])
        if rng.random() < 0.3:
            part.pop()
    else:
        part = rng.choice([None, 0, b"", [], (), (8, b""), (1, b"123"), "text"])
    parts[at] = part
    return tuple(parts)


def _bytes(rng, data):
    data = bytearray(data)
    if not data:
        return b"\x01" * 8
    kind = rng.randrange(4)
    if kind == 0:
        del data[rng.randrange(len(data)):]
    elif kind == 1:
        data += data[:rng.choice([1, 8, 32])]
    elif kind == 2:
        data[rng.randrange(len(data))] ^= 1 << rng.randrange(8)
    else:
        at = rng.randrange(0, len(data), 4)
        data[at:at + 4] = rng.choice([b"\xff\xff\xff\xff", b"\xff\xff\xff\x7f", b"\0\0\0\x80", b"\x01\0\0\0"])[:len(data) - at]
    return bytes(data)


@pytest.mark.parametrize("seed", SEEDS)
def test_damaged_arrays_give_an_error_or_a_whole_circuit(arrays, seed):
    rng = random.Random(seed)
    c = _circuit(seed)
    _, (cls,), state = c.__reduce_ex__(4)
    refused = 0
    for _ in range(60):
        made = object.__new__(cls)
        try:
            made.__setstate__({**state, "operations": _damaged(rng, state["operations"])})
        except ValueError:
            refused += 1
            continue
        # What is loaded can be read everywhere: no loop runs so often that this takes long.
        store = made.__dict__["operations"]
        if _circuit_pickle._operations(np.frombuffer(bytes(store.rows), dtype=circuit._ROW_TYPE)) > 10 ** 5:
            continue
        made == c
        for read in (lambda: Program(made).sample_measurements(2), lambda: to_stim(made), made.without_noise, lambda: _all(made)):
            try:
                read()
            except (ValueError, IndexError, TypeError, KeyError, OverflowError, NotImplementedError, AttributeError):
                pass
    assert refused > 10


def test_a_cut_pickle_and_unknown_forms_are_refused(arrays):
    c = from_stim("REPEAT 5 {\nH 0\nM 0\nDETECTOR rec[-1]\n}")
    data = pickle.dumps(c)
    for size in range(0, len(data), 7):
        with pytest.raises(Exception):  # noqa: B017
            pickle.loads(data[:size])
    make, args, state = c.__reduce_ex__(4)
    form = state["operations"]
    for changed, words in (((2, *form[1:]), "newer version"), (form[:-1], "a part is missing")):
        with pytest.raises(ValueError, match=words):
            make(*args).__setstate__({**state, "operations": changed})
    rows = bytearray(form[1])
    rows[24] |= 64          # a bit of `kind` that has no meaning yet
    with pytest.raises(ValueError, match="damaged"):
        make(*args).__setstate__({**state, "operations": (1, bytes(rows), *form[2:])})
    for field, value in (("num_qudits", 0), ("num_qudits", "2"), ("dimension", 1), ("dimension", 2 ** 31), ("gate_data", None)):
        with pytest.raises(ValueError, match="without its size or gates"):
            make(*args).__setstate__({**state, field: value})
    with pytest.raises(ValueError, match="another class"):
        make(int)


def test_a_lookback_before_the_first_record_is_refused(arrays):
    c = from_stim("M 0\nREPEAT 5 {\nH 0\nM 0\nDETECTOR rec[-2]\n}\nDETECTOR rec[-6]")
    if not c.__dict__["operations"].term_ends:
        pytest.skip("the reader without sdim._native keeps the text of a lookback")
    make, args, state = c.__reduce_ex__(4)
    form = [*state["operations"]]
    form[6] = (1, bytes([256 - 2, 1, 256 - 7, 1]))
    with pytest.raises(ValueError, match="before the first one"):
        make(*args).__setstate__({**state, "operations": tuple(form)})


@pytest.mark.parametrize("seed", SEEDS)
def test_copy_copy_shares_one_list(arrays, seed):
    """As with the list made before the copy, whatever is done to either circuit."""
    made = []
    for read_first in (True, False):
        rng, c = random.Random(seed), _circuit(seed)
        if read_first:
            c.operations
        else:
            loops = _loops(c)
            before = c.__dict__["operations"]
            pending = circuit._copy_with_operations(c, [])
            assert _loops(c) == loops and c.__dict__["operations"] is before
            assert pending.operations == []
        other = copy.copy(c)
        assert type(c.__dict__["operations"]) is list
        assert other.__dict__["operations"] is c.__dict__["operations"]
        for _ in range(5):
            one = rng.choice([c, other])
            kind = rng.randrange(6)
            if kind == 0:
                one.add_gate("H", [0, 1])
            elif kind == 1:
                one += _made(random.Random(seed + 1), c.dimension)
            elif kind == 2:
                one *= 2
            elif kind == 3:
                one.operations.pop()
            elif kind == 4:
                one.add_gates("X", [2, 3])
            else:
                one.name = "x"
        assert c.operations is other.operations
        made.append((_all(c), c.num_qudits, other.num_qudits, vars(c).get("name"), vars(other).get("name")))
    assert made[0] == made[1]


def _pairs():
    for seed in range(60):
        yield seed, seed
        yield seed, seed + 1


@pytest.mark.parametrize("one, two", [*_pairs()])
def test_equality_is_that_of_the_lists(arrays, one, two):
    rng = random.Random(one)
    c, other = _circuit(one), _circuit(two)
    kind = rng.randrange(4)
    if kind == 1:
        other.add_gate("H", 0)
    elif kind == 2:
        other = other * 3
        c = c + (c * 2)         # the same, cut into other loops
    elif kind == 3 and one == two:
        store = other.__dict__["operations"].folded_store()
        flat, other = other, Circuit(other.num_qudits, other.dimension)
        assert store is not None
        for op in copy.deepcopy(flat).operations:
            place = [i for i in (op.qudit_index, op.target_index) if i is not None]
            other.add_gate(op.name, *place, **op.params)
    found = c == other
    assert _open(c) and _open(other)
    assert found == (c.operations == other.operations and c.num_qudits == other.num_qudits and c.dimension == other.dimension)


def test_loops_cut_in_other_ways_are_equal_without_writing_them_out(monkeypatch):
    monkeypatch.setattr(circuit, "_SMALL_CALLS", -1)
    def fail(self):
        raise AssertionError("the loops are written out")

    monkeypatch.setattr(circuit._OperationStore, "_unfold", fail)
    def many(*parts):
        made = Circuit(2, 2)
        for text, times in parts:
            part = from_stim(text)
            made += part * times if times > 1 else part
        assert _loops(made)
        made.num_qudits = 2
        return made

    short = many(("H 0\nM 0", 60000000), ("X 0", 1))
    long = many(("H 0\nM 0", 1), ("H 0\nREPEAT 1 {\nM 0\nH 0\n}\nM 0\nH 0\nM 0", 19999999), ("H 0\nM 0\nH 0\nM 0\nX 0", 1))
    other = many(("H 0\nM 0", 59999999), ("H 0\nM 1\nX 0", 1))
    assert short == long and long == short
    assert short != other
    assert short != many(("H 0\nM 0\nH 0\nM 1", 30000000), ("X 0", 1))


@pytest.mark.parametrize("seed", range(200))
@pytest.mark.parametrize("few", [0, 10 ** 9])
def test_noise_changes_are_those_of_the_lists(arrays, monkeypatch, seed, few):
    monkeypatch.setattr(circuit, "_FEW_CALLS", few)
    kept, read = _circuit(seed), _circuit(seed)
    loops = _loops(kept)
    read.operations
    for change in (Circuit.without_noise, lambda c: scale_noise(c, 5e-4)):
        a, b = change(kept), change(read)
        assert _loops(kept) == loops
        if a.dimension == 2:
            assert to_stim(a) == to_stim(b)
        assert (a.num_qudits, a.dimension, a.gate_data) == (b.num_qudits, b.dimension, b.gate_data)
        assert vars(a).keys() == vars(b).keys()
        assert _all(a)[0] == _all(b)[0]
        # No two gates share a dict, a list or a table that they do not share after a change of the list.
        known = {}
        for left, right in zip(_all(a)[1], _all(b)[1]):
            assert len(left) == len(right) and all(known.setdefault(x, y) == y for x, y in zip(left, right))


def test_reading_calls_leave_the_loops():
    text = "REPEAT 50000 {\nH 0\nX_ERROR(0.01) 0\nM 0\nDETECTOR rec[-1]\n}"
    c = from_stim(text)
    other = from_stim(text)
    if not _loops(c):
        pytest.skip("the reader without sdim._native writes the loops out")
    for call in (lambda x: circuit._copy_with_operations(x, []), copy.deepcopy, pickle.dumps, to_stim,
                 lambda x: x == other, Circuit.without_noise,
                 lambda x: x.num_sweep_bits, lambda x: scale_noise(x, 1e-3)):
        call(c)
        assert _loops(c)
    assert _loops(other)
    shallow = copy.copy(c)
    assert not _open(c) and shallow.__dict__["operations"] is c.__dict__["operations"]
    assert len(c.operations) == 200000 and _loops(other)


def test_threads_pickle_while_one_appends():
    c = from_stim("REPEAT 60000 {\nH 0\nM 0\n}")
    errors, stop = [], threading.Event()

    def read():
        try:
            while not stop.is_set():
                loaded = pickle.loads(pickle.dumps(c))
                assert len(loaded.__dict__["operations"]) >= 120000
                assert copy.copy(c).num_qudits == 1 and (loaded == c) in (True, False)
        except Exception as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=read) for _ in range(3)]
    for thread in threads:
        thread.start()
    for _ in range(300):
        c.add_gate("X", 0)
    stop.set()
    for thread in threads:
        thread.join()
    assert not errors
    assert pickle.loads(pickle.dumps(c)) == c


@pytest.mark.skipif(not hasattr(signal, "setitimer"), reason="needs setitimer")
def test_ctrl_c_leaves_the_circuit_whole():
    c = from_stim("REPEAT 30000 {\nH 0\nM 0\nX_ERROR(0.01) 0\nDETECTOR rec[-1]\n}")
    want, stopped = to_stim(c), 0
    shallow = from_stim(want)

    def stop(number, frame):
        raise KeyboardInterrupt

    old = signal.signal(signal.SIGALRM, stop)
    try:
        for i in range(60):
            for call in (pickle.dumps, copy.copy, copy.deepcopy, Circuit.without_noise):
                try:
                    signal.setitimer(signal.ITIMER_REAL, 0.00005 * (i + 1))
                    call(shallow if call is copy.copy else c)
                    signal.setitimer(signal.ITIMER_REAL, 0)
                except KeyboardInterrupt:
                    stopped += 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert stopped and _open(c) and to_stim(c) == want
    assert shallow == c


@pytest.mark.parametrize("version", ["2_0_0", "2_0_1", "2_0_2"])
def test_pickles_of_released_versions_load(version):
    with open(os.path.join(os.path.dirname(__file__), "testdata", f"circuit_{version}.pickle"), "rb") as file:
        data = file.read()
    c = Circuit(4, 3)
    c.add_gate("H", [0, 1])
    c.add_gate("CNOT", 0, [2, 3])
    c.add_gate("N1", [0, 1], prob=0.01, noise_channel="f")
    c.add_gate("N1", 2, pauli_probs={"X": 0.01, "Z2": 0.02})
    c.add_gate("M", [0, 1, 2, 3])
    c.add_gate("DETECTOR", expr="rec[-1] - rec[-3]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-4]")
    one, three = pickle.loads(data)
    assert (_all(one), _all(three)) == (_all(c), _all(c * 3))
    one.add_gate("X", 0)
    Program(three).sample_measurements(2)


def test_loops_out_of_step_are_compared_once(monkeypatch):
    monkeypatch.setattr(circuit, "_SMALL_CALLS", -1)

    def made(*parts):
        c = Circuit(1, 2)
        for gates, times in parts:
            part = Circuit(1, 2)
            for gate in gates:
                part.add_gate(gate, 0)
            c += part * times
        return c

    taken = []
    skip = _circuit_equal._Place.skip
    monkeypatch.setattr(_circuit_equal._Place, "skip", lambda self, count: taken.append(count) or skip(self, count))
    times = 10 ** 8
    one = made(("MHX", times))
    assert one == made(("M", 1), ("HXM", times - 1), ("HX", 1))
    assert one == made(("MH", 1), ("XMHXMH", times // 2 - 1), ("XMHX", 1))
    assert one != made(("M", 1), ("HXM", times - 1), ("HZ", 1))
    assert one != made(("M", 1), ("HXMHXX", times // 2 - 1), ("HXMHX", 1))
    assert len(taken) < 100


@pytest.mark.parametrize("q", [2, 3, 4])
@pytest.mark.parametrize("times", [1, 5])
def test_scaled_gates_have_a_prob_dist_each(arrays, q, times):
    def made():
        c = Circuit(5, q)
        c.add_gate("H", 0)
        c.add_gate("N2", [0, 2], [1, 3], prob_dist=[0.9] + [0.0] * (q ** 4 - 2) + [0.1])
        c.add_gate("N2", 1, 4, prob_dist=[0.8, 0.2] + [0.0] * (q ** 4 - 2))
        return scale_noise(c * times, 5e-4)

    scaled = made()
    assert times == 1 or scaled.__dict__["operations"].folded
    # The circuit itself, and what a pickle, both copies, * and + make of it. The last two are read from the source.
    joined = Circuit(5, q)
    joined += made()
    for c in (scaled, pickle.loads(pickle.dumps(made())), copy.deepcopy(made()), copy.copy(made()), joined, made() * 1):
        gates = [op for op in c.operations if op.name == "N2"]
        assert len(gates) == 3 * times
        assert len({id(op.params["prob_dist"]) for op in gates}) == len({id(op.params) for op in gates}) == 3 * times
        before = [[*op.params["prob_dist"]] for op in gates]
        gates[-3].params["prob_dist"][1] = 5.0
        before[-3][1] = 5.0
        assert [op.params["prob_dist"] for op in gates] == before


def test_a_list_that_gates_share_stays_shared(arrays, tmp_path):
    path = tmp_path / "shared.chp"
    path.write_text("c\n#\nd 2\n" + "".join(f'N2 {i} {i + 4} prob_dist="0.9{" 0" * 14} 0.1"\n' for i in range(4)))

    def groups(c):
        ids = [id(op.params["prob_dist"]) for op in c.operations]
        return [ids.index(i) for i in ids]

    expected = groups(read_circuit(str(path)))
    assert groups(pickle.loads(pickle.dumps(read_circuit(str(path))))) == expected
    assert groups(copy.deepcopy(read_circuit(str(path)))) == expected


def test_a_form_that_is_none_is_refused(arrays):
    c = from_stim("REPEAT 5 {\nH 0\nM 0\n}")
    make, args, state = c.__reduce_ex__(4)
    form = state["operations"]
    for changed in ((None, *form[1:]), ("1", *form[1:]), (True, *form[1:]), (), None, [], c.operations, 7):
        with pytest.raises(ValueError, match="damaged"):
            make(*args).__setstate__({**state, "operations": changed})
    with pytest.raises(ValueError, match="damaged"):
        make(*args).__setstate__({k: state[k] for k in state if k != "operations"})
    with pytest.raises(ValueError, match="damaged"):
        Circuit.__new__(Circuit).__setstate__({**state, "operations": (None, *form[1:])})
    # A circuit whose operations were set to a tuple is pickled and loaded with it, as before.
    c.operations = tuple(c.operations)
    assert type(pickle.loads(pickle.dumps(c)).operations) is tuple


def test_too_many_loops_inside_each_other_say_so(arrays):
    c = Circuit(1, 2)
    c.add_gate("H", 0)
    make, args, state = c.__reduce_ex__(4)
    form, depth = [*state["operations"]], 257
    loops = b"".join([struct.pack("<iiqqii", -1, 0, 0, 1, 0, depth - i) for i in range(depth)])
    form[1], form[8] = loops + form[1], (1, b"")
    with pytest.raises(ValueError, match="more than 256 loops"):
        make(*args).__setstate__({**state, "operations": tuple(form)})


@pytest.mark.parametrize("seed", range(40))
def test_the_quick_count_of_a_small_store(monkeypatch, seed):
    monkeypatch.setattr(circuit, "_SMALL_CALLS", -1)
    c, same = _circuit(seed), _circuit(seed)
    c.add_gate("H", 0)
    store, count = c.__dict__["operations"], len(same.operations) + 1
    before = bytes(store.rows)
    for most in (0, 1, count - 1, count, count + 1, 10 ** 6):
        assert circuit._has_fewer(store, most) == (count < most)
    assert bytes(store.rows) == before


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("border", [circuit._FEW_CALLS, circuit._FEW_PICKLED])
@pytest.mark.parametrize("more", [-1, 0, 1])
def test_both_ways_are_the_same_at_the_borders(monkeypatch, tmp_path, q, border, more):
    """Everything from the list, everything from the arrays, and the way that sdim takes."""
    count = border + more
    if circuit._NATIVE_STORE[0] is None:
        monkeypatch.setattr(circuit, "_SMALL_CALLS", -1)        # else * joins lists there, and no circuit has arrays

    def made():
        part = Circuit(4, q)
        part.add_gate("H", 0)
        part.add_gate("N1", [0, 1], prob=0.01)
        part.add_gate("N2", [0, 1], [2, 3], prob_dist=[0.9] + [0.0] * (q ** 4 - 2) + [0.1])
        part.add_gate("N1", [2, 3], pauli_probs={"X": 0.02})
        part.add_gate("M", 1)
        c = part * (count // 8)
        for _ in range(count % 8):
            c.add_gate("X", 3)
        return c

    def results():
        out = {"scaled": _all(scale_noise(made(), 5e-4)), "quiet": _all(made().without_noise()),
               "copy": _all(copy.copy(made())), "deepcopy": _all(copy.deepcopy(made())), "itself": _all(made())}
        data = pickle.dumps(made())
        out["pickle"] = _all(pickle.loads(data))
        write_circuit(made(), "c.chp", directory=str(tmp_path))
        out["chp"] = (tmp_path / "c.chp").read_bytes()
        other = made()
        other.add_gate("X", 0)
        out["=="] = made() == made(), made() == pickle.loads(data), made() == other, scale_noise(made(), 5e-4) == made()
        if q == 2:
            out["stim"] = to_stim(made().without_noise())
        return out, b"_circuit_saved_by_sdim_2_1" in data

    taken, as_arrays = results()
    assert as_arrays == (count >= circuit._FEW_PICKLED)
    assert circuit._has_fewer(made().__dict__["operations"], border) == (more < 0)
    assert taken["=="] == (True, True, False, False) and len(taken["itself"][0]) == count
    for few, arrays_expected in ((10 ** 12, False), (0, True)):
        monkeypatch.setattr(circuit, "_FEW_CALLS", few)
        monkeypatch.setattr(circuit, "_FEW_PICKLED", few)
        one_way, as_arrays = results()
        assert as_arrays == arrays_expected
        for name in taken:
            assert one_way[name] == taken[name], name


def _nested(q, rounds, extra=0):
    """10 operations in each round of loops in each other, with tags, tables, a sum of records and a detector."""
    inner = Circuit(4, q)
    inner.add_gate("H", 0, tag="a")
    inner.add_gate("N1", [0, 1], pauli_probs={"X": 0.02})
    inner.add_gate("N2", 0, 2, prob_dist=[0.9] + [0.0] * (q ** 4 - 2) + [0.1])
    part = inner * 2
    part.add_gate("M", 3)
    part.add_gate("DETECTOR", rec="rec[-1]")
    c = part * rounds
    for _ in range(extra):
        c.add_gate("X", 3)
    return c


CALLS = {
    "scale_noise": lambda c: scale_noise(c, 5e-4), "without_noise": lambda c: c.without_noise(), "copy": copy.copy,
    "deepcopy": copy.deepcopy, "dumps": lambda c: pickle.loads(pickle.dumps(c)), "==": lambda c: c == _nested(3, 1),
    "to_stim": lambda c: to_stim(c) if c.dimension == 2 else None,
}


@pytest.mark.parametrize("q", [2, 3])
@pytest.mark.parametrize("count", [40, 295, 300, 305, 65530, 65540])
@pytest.mark.parametrize("name", CALLS)
def test_a_call_leaves_the_circuit_it_reads_as_it_is(monkeypatch, name, count, q):
    monkeypatch.setattr(circuit, "_SMALL_CALLS", -1)

    def held(c):
        store = c.__dict__["operations"]
        made = [node.made is not None for node in store.leaves.values()]
        return type(store), store.folded, store.exposed(), store.made is None, made, len(store.rows), len(store.qudits)

    source, listed = _nested(q, count // 10, count % 10), _nested(q, count // 10, count % 10)
    assert source.__dict__["operations"].folded
    CALLS[name](_nested(q, 2))
    source.__dict__["operations"].folded_store()        # packs the calls that wait
    before = held(source)
    assert before[1:4] == (True, False, True)
    if name == "copy":
        replacement = []
        private = circuit._copy_with_operations(source, replacement)
        assert private.operations is replacement and held(source) == before
    result = CALLS[name](source)
    if name == "copy":
        assert not _open(source) and result.__dict__["operations"] is source.__dict__["operations"]
    else:
        assert held(source) == before
    assert len(listed.operations) == count
    expected = CALLS[name](listed)
    if name in ("scale_noise", "without_noise"):
        assert result.__dict__["operations"].folded
    if isinstance(result, Circuit):
        assert _all(result) == _all(expected)
    else:
        assert result == expected
    assert _all(source) == _all(listed)


@pytest.mark.parametrize("seed", range(120))
def test_the_list_that_is_not_kept(monkeypatch, seed):
    """It has the same instructions as Circuit.operations, and the same of them are one object."""
    monkeypatch.setattr(circuit, "_SMALL_CALLS", -1)
    c = _circuit(seed)
    store = c.__dict__["operations"]
    fresh = Circuit(1, 2)
    fresh.operations = store.listed()
    assert c.__dict__["operations"] is store and not store.exposed()
    other, loops = pickle.dumps(c), store.folded
    # Without loops pickle makes the list of the circuit, as it always has.
    assert not loops or c.__dict__["operations"] is store and store.folded and not store.exposed()
    assert _all(fresh) == _all(c)
    assert not {*map(id, fresh.operations)} & {*map(id, c.operations)}
    assert pickle.dumps(c) == other


def test_a_change_of_one_round_of_a_result_stays_there():
    def text(times):
        return from_stim(f"REPEAT {times} {{\nH 0\nPAULI_CHANNEL_1(0.1, 0, 0) 0 1\nM 0\n}}")

    for times in (20, 200):
        for made in (text, lambda times: _nested(2, times)):
            for call in ("scale_noise", "deepcopy", "dumps"):
                result, listed = CALLS[call](made(times)), made(times)
                listed.operations
                expected = CALLS[call](listed)
                for c in (result, expected):
                    changed = [op for op in c.operations if (op.params or {}).get("pauli_probs")]
                    changed[0].params["tag"] = "new"
                    changed[0].params["pauli_probs"][(1, 0)] = 0.5
                assert _all(result) == _all(expected)
