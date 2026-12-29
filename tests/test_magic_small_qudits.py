"""Shared native short-output path on ordinary qudit circuits without active rotations."""
import numpy as np
import pytest

from sdim import _backend, Circuit, magic


pytestmark = pytest.mark.skipif(_backend._native() is None, reason="requires native sampler")


@pytest.mark.parametrize("q,dtype", [(3, np.uint8), (5, np.int64), (251, np.uint8), (257, np.int64),
                                      (65537, np.int64), (2147483629, np.int64)])
def test_qudit_small_output_and_carry_match_materialized_model(q, dtype):
    c = Circuit(1, q)
    c.add_gate("N1", 0, noise_channel="d", prob=0.375)
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    sizes = (1, 63, 64, 127, 1, 255, 2, 256, 257, 1024, 4097)
    start = 867
    expected = magic.compile_sampler(magic.model(c), seed=start, dtype=dtype).sample(sum(sizes), threads=1)
    assert expected[0].any() and np.array_equal(*expected)
    assert 0 <= expected[0].min() and int(expected[0].max()) < q
    if q > 257:
        assert expected[0].max() > 255
    s = magic.compile_sampler(c, seed=start, dtype=dtype)
    assert s._axis_free and s._compiled is not None and s._first
    seen, old = 0, []
    for n in sizes:
        with pytest.raises(ValueError, match="q = 2"):
            s.sample(n, threads=1, bit_packed=True)
        pair = s.sample(n, threads=1)
        if seen < 256:
            # First and carry-only calls must have gone through Compiled.call.
            assert s._first and "_arrays" not in vars(s)
        for got, rows in zip(pair, expected, strict=True):
            assert got.dtype == dtype and got.shape == (n, 1)
            assert got.flags.c_contiguous and got.flags.writeable and got.flags.aligned
            assert got.tobytes() == rows[seen:seen+n].tobytes()
            assert all(not np.shares_memory(got, other) for other in old)
            got.fill(107)
            old.append(got)
        seen += n
    assert all((a == 107).all() for a in old)
