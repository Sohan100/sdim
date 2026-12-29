"""Class access can hide a different implementation on instances."""
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx


class InstanceHookCalled(Exception):
    pass


class InstanceOnly:
    def __init__(self, original):
        self.original = original

    def __get__(self, instance, owner):
        if instance is None:
            return self.original

        def hook(*args, **kwargs):
            raise InstanceHookCalled

        return hook


@pytest.mark.parametrize("cls,name", [(mx.XdemLine, "__init__"), (mx.XdemAxis, "__init__"),
                                      (mx.XdemModel, "__init__"), (mx._Reader, "handle")])
def test_hidden_reader_descriptor(monkeypatch, cls, name):
    original = getattr(cls, name)
    monkeypatch.setattr(cls, name, InstanceOnly(original))
    assert getattr(cls, name) is original
    assert not mx._unhooked()


@pytest.mark.parametrize("name", ["_law_bits", "_composite", "_arrays", "_bitsets"])
def test_hidden_repeated_descriptor(monkeypatch, name):
    original = getattr(mx.XdemModel, name)
    monkeypatch.setattr(mx.XdemModel, name, InstanceOnly(original))
    assert getattr(mx.XdemModel, name) is original
    assert mx._replaced()


@pytest.mark.parametrize("name", ["_native_shots", "_readout_sizes", "_kernel_tables", "_selected"])
def test_hidden_sample_descriptor(monkeypatch, name):
    model = mx.read_xdem("error(0.125) D0\n")
    original = getattr(mx.XdemModel, name)
    monkeypatch.setattr(mx.XdemModel, name, InstanceOnly(original))
    assert getattr(mx.XdemModel, name) is original
    assert not mx._stock_sample(model)


@pytest.mark.skipif(not hasattr(_backend._native(), "_xdem_short_plan"), reason="uses native xDEM")
@pytest.mark.parametrize("shots", [1, 32])
@pytest.mark.parametrize("threads", [1, None])
def test_hidden_instance_call_after_warmup(monkeypatch, shots, threads):
    obj = mx.read_xdem("error(0.125) D0\n")
    expected = obj.sample(shots, seed=87, threads=threads, bit_packed=True)
    with monkeypatch.context() as patch:
        patch.setattr(mx.XdemModel, "_arrays", InstanceOnly(mx.XdemModel._arrays))
        with pytest.raises(InstanceHookCalled):
            obj.sample(shots, seed=87, threads=threads, bit_packed=True)
    actual = obj.sample(shots, seed=87, threads=threads, bit_packed=True)
    for a, b in zip(expected, actual, strict=True):
        assert (a == b).all()
