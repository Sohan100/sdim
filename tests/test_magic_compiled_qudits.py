"""Native compiled draws with noise that rotates live qudit T axes."""
import numpy as np
import pytest

from sdim import Circuit, _backend, magic


pytestmark = pytest.mark.skipif(_backend._native() is None, reason="requires native sampler")


def rotating_circuit(q):
    c = Circuit(2, q)
    c.add_gate("H", [0, 1])
    c.add_gate("T", [0, 1])
    c.add_gate("N1", [0, 1], noise_channel="f", prob=0.375)
    c.add_gate("T_INV", [0, 1])
    c.add_gate("M_X", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c


@pytest.mark.parametrize("q", [3, 5, 257, 2147483647])
@pytest.mark.parametrize("dtype", ["auto", np.int64])
def test_compiled_qudit_draws_match_one_materialized_draw(q, dtype):
    c = rotating_circuit(q)
    # Use only carry, finish a block, then draw 65 new blocks with a partial block left.
    sizes = (1, 63, 192, 257, 16641, 17, 255)
    expected = magic.compile_sampler(magic.model(c), seed=867, dtype=dtype).sample(sum(sizes), threads=1)
    assert all(rows.any() for rows in expected)
    sampler = magic.compile_sampler(c, seed=867, dtype=dtype)
    assert sampler._compiled is not None and not sampler._axis_free
    seen = 0
    for n in sizes:
        pair = sampler.sample(n, threads=1)
        assert sampler._first and sampler._compiled._found is None
        assert "_model" not in vars(sampler) and "_arrays" not in vars(sampler)
        for got, rows in zip(pair, expected, strict=True):
            assert got.dtype == rows.dtype
            np.testing.assert_array_equal(got, rows[seen:seen + n])
            got.fill(0)  # The next call may still need rows of the same block.
        seen += n


def test_compiled_qudit_walk_survives_reading_the_arrays():
    c = rotating_circuit(257)
    sampler = magic.compile_sampler(c, seed=13, dtype="auto")
    reference = magic.compile_sampler(magic.model(c), seed=13, dtype="auto")

    def check(n):
        got = sampler.sample(n, threads=1)
        want = reference.sample(n, threads=1)
        assert all(map(np.array_equal, got, want))

    check(16385)
    walk = sampler._compiled.held.qudit_walk
    assert walk is not None and sampler._shots is walk
    check(257)
    assert sampler._first and sampler._compiled.held.qudit_walk is walk
    assert sampler._arrays is not None
    check(513)
    assert not sampler._first and sampler._shots is walk


@pytest.mark.skipif(_backend.native_isa() not in ("avx2", "avx512"), reason="requires native lanes")
def test_compiled_qubit_switch_to_lanes_preserves_carry_until_fired():
    from .test_magic_model import noisy_memory

    c = noisy_memory(2, 5, 4)
    sampler = magic.compile_sampler(c, seed=43, dtype="auto")
    reference = magic.compile_sampler(magic.model(c), seed=43, dtype="auto")
    assert sampler._compiled is not None and not sampler._axis_free
    sizes = (1,) + (1000,) * 12
    expected = reference.sample(sum(sizes), threads=1)
    seen = 0
    for n in sizes:
        got = sampler.sample(n, threads=1)
        if n == 1:
            assert sampler._first and sampler._lanes is None
        assert sampler._compiled._found is None
        assert "_model" not in vars(sampler) and "_arrays" not in vars(sampler)
        for rows, want in zip(got, expected, strict=True):
            np.testing.assert_array_equal(rows, want[seen:seen + n])
        seen += n
    assert sampler._lanes and not sampler._first
    got = sampler.sample(513, threads=1, return_fired=True)
    want = reference.sample(513, threads=1, return_fired=True)
    assert "_arrays" in vars(sampler) and all(map(np.array_equal, got[:2], want[:2]))
    for name in ("offsets", "mechanism_index", "coefficient_offsets", "coefficients"):
        np.testing.assert_array_equal(getattr(got[2], name), getattr(want[2], name))
