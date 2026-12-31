"""A shortcut must neither invoke a user key nor suppress normal Python lookups."""
import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

from . import _xdem_text


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_xdem_checked_one"), reason="needs native one-shot checks")
PLAIN = """xdem 1 detectors 1 observables 1 gauge 0 hidden 0 tc 1
error(1) D0 L0
"""
AXES = """xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1
axis Q0 img D0 gauge g0
error(1) rot +Q0
"""


class LookedUp(RuntimeError):
    pass


class Alias:
    def __init__(self, name):
        self.name = name
        self.count = 0

    def __hash__(self):
        return hash(self.name)

    def __eq__(self, other):
        if other != self.name:
            return False
        self.count += 1
        if self.count >= 2:
            raise LookedUp("line table lookup")
        return True


class TextAlias(str):
    __hash__ = str.__hash__

    def __init__(self, name):
        self.name = name
        self.count = 0

    __eq__ = Alias.__eq__


class Trap:
    armed = False

    def __hash__(self):
        return hash("_native_shots")

    def __eq__(self, other):
        if self.armed and other == "_native_shots":
            raise LookedUp("unnecessary hook lookup")
        return False


def _model(text):
    model = _xdem_text.read(text, sampler_only=True)
    assert "_flat" in vars(model) and type(vars(model)["lines"]) is mx._LineTable
    return model


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("threads", [None, 1])
@pytest.mark.parametrize("text", [PLAIN, AXES])
@pytest.mark.parametrize("alias", [Alias, TextAlias])
@pytest.mark.parametrize("combined", [False, True])
def test_model_keeps_membership_then_fetch(packed, threads, text, alias, combined):
    model = _model(text)
    model.sample(1, seed=7, bit_packed=packed, threads=threads)
    if combined:
        model.__dict__ = dict(vars(model))
    state = vars(model)
    key = alias("lines")
    state[key] = state.pop("lines")
    # Insertion can compare once with a removed key in a split dict.
    key.count = 0
    assert not NATIVE._xdem_same_bindings(mx._ONE_BINDINGS, state)
    assert key.count == 0
    with pytest.raises(LookedUp, match="line table lookup"):
        model.sample(1, seed=7, bit_packed=packed, threads=threads)
    assert key.count == 2


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("text", [PLAIN, AXES])
def test_dormant_hook_key_remains_unread(packed, text):
    model = _model(text)
    expected = model.sample(1, seed=4, bit_packed=packed)
    trap = Trap()
    vars(model)[trap] = object()
    trap.armed = True
    assert not NATIVE._xdem_same_bindings(mx._ONE_BINDINGS, vars(model))
    actual = model.sample(1, seed=4, bit_packed=packed)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)


class Record(tuple):
    def __iter__(self):
        raise LookedUp("record iteration")


class State(dict):
    def get(self, name, *args):
        if name == "_flat":
            raise LookedUp("state.get")
        return super().get(name, *args)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("threads", [None, 1])
@pytest.mark.parametrize("part", ["state", "record", "columns"])
def test_custom_containers_reach_python(packed, threads, part):
    model = _model(PLAIN)
    state = vars(model)
    raw, gauge = state["_flat"]
    if part == "state":
        model.__dict__ = State(state)
    elif part == "record":
        state["_flat"] = Record((raw, gauge))
    else:
        state["_flat"] = Record(raw), gauge
    with pytest.raises(LookedUp, match="state.get" if part == "state" else "record iteration"):
        model.sample(1, seed=3, threads=threads, bit_packed=packed)


def test_matcher_declines_custom_outer_containers_and_recovers():
    model = _model(PLAIN)
    groups, state = mx._ONE_BINDINGS, vars(model)
    check = NATIVE._xdem_same_bindings
    assert check(groups, state)
    assert not check(Record(groups), state)
    assert not check(groups, State(state))
    key = object()
    state[key] = 2
    assert not check(groups, state)
    state.pop(key)
    assert check(groups, state)
