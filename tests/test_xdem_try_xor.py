"""The optional packed writer may decline a binding mismatch, never retry after writing."""
import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

from . import _xdem_text


NATIVE = _backend._native()
pytestmark = pytest.mark.skipif(not hasattr(NATIVE, "_stock_xor_xdem_full"), reason="needs native full writer")


def _case(n):
    model = _xdem_text.read("error(1) D0 L0\n" + "error(0) D0\n" * (n-1))
    _, _, ptr, idx = model._arrays(omit_empty_mask=True)
    det, obs = [np.zeros((4, 1), np.uint8) for _ in range(2)]
    first = np.full(n+1, 2, np.int64)
    first[0] = 0
    return model, [det, obs, 1, 1, np.array([0, 3], np.int64), first, ptr, idx]


@pytest.mark.parametrize("n", [1, 512, 513])
def test_bad_binding_declines_before_write(n):
    model, args = _case(n)
    probe = NATIVE._try_xor_xdem_full
    for i in (0, 1, 4, 5, 6, 7):
        original = args[i]
        for bad in (original.reshape(-1, 1, 1), original[::-1], original.astype(np.float32)):
            args[i] = bad
            assert probe(*args, True) is False
            assert not mx._live_packed_xor(model, *args)
            with pytest.raises(TypeError):
                NATIVE._xor_xdem_full(*args)
        args[i] = original
    for i in (0, 1):
        args[i].flags.writeable = False
        assert probe(*args, False) is False
        assert not mx._live_packed_xor(model, *args)
        args[i].flags.writeable = True
    for i in (2, 3):
        args[i] = 2**100
        assert not mx._live_packed_xor(model, *args)
        args[i] = 1
    assert not args[0].any() and not args[1].any()


@pytest.mark.parametrize("n", [1, 512])
@pytest.mark.parametrize("fail", [False, True])
def test_no_retry_after_writer(monkeypatch, n, fail):
    model, args = _case(n)
    native = NATIVE._stock_try_xor_xdem_full
    calls = []

    def writer(*a):
        calls.append(a[-1])
        assert native(*a)
        if fail:
            raise TypeError("callback after XOR")
        return True

    monkeypatch.setattr(_backend, "_default_isa", "avx2")
    monkeypatch.setattr(NATIVE, "_try_xor_xdem_full", writer)
    monkeypatch.setattr(NATIVE, "_stock_try_xor_xdem_full", writer)
    if fail:
        with pytest.raises(TypeError, match="callback after XOR"):
            mx._live_packed_xor(model, *args)
    else:
        assert mx._live_packed_xor(model, *args)
    assert calls == [n == 512]
    for a in args[:2]:
        np.testing.assert_array_equal(a[:, 0], [1, 0, 0, 1])


@pytest.mark.parametrize("key", ["_try_xor_xdem_full", "_stock_try_xor_xdem_full"])
def test_missing_or_replaced_binding_defers(monkeypatch, key):
    model, args = _case(512)
    monkeypatch.setattr(NATIVE, key, lambda *a: pytest.fail("replacement called"))
    assert not mx._live_packed_xor(model, *args)
    monkeypatch.delattr(NATIVE, key)
    assert not mx._live_packed_xor(model, *args)
    assert not args[0].any() and not args[1].any()


def test_readonly_inputs_are_allowed():
    model, args = _case(512)
    for a in args[4:]:
        a.flags.writeable = False
    assert mx._live_packed_xor(model, *args)
    for a in args[:2]:
        np.testing.assert_array_equal(a[:, 0], [1, 0, 0, 1])
