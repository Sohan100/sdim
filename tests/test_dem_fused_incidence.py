"""Boundary cases of the native DEM compiler's noise rows and record incidence."""
import numpy as np
import pytest
from sdim import _backend, dem


def _blocks():
    # First and last positions are noise. Identity rows vanish, empty blocks
    # have no IR position, and an N1 block supplies two adjacent noise gates.
    flip = {"prob": 0.01, "noise_channel": "f"}
    ends = [0, 1, 3, 3, 5, 6, 7, 11, 12, 13, 14, 15, 16]
    ids = [0, dem._N1, 0, dem._N2, dem._N1, dem._N2, 0, dem._M,
           dem._OBSERVABLE, dem._DETECTOR, dem._OBSERVABLE, dem._DETECTOR, dem._N1]
    kinds = [1, 1, 1, 3, 1, 3, 1, 1, 0, 0, 0, 0, 1]
    params = [{}, flip, {}, {"prob": 0.02}, flip, {"prob": 0.03}, {}, {},
              {"expr": "rec[-4]"}, {"expr": "rec[-1] - rec[-4]"},
              {"expr": "rec[-1]"}, {"expr": "rec[-4] + rec[-1]"}, flip]
    qudits = [0, 0, 1, 1, 2, -4, 3, 0, 1, 2, 3, 0, 0, 0, 0, 0]
    targets = [0] * 16
    targets[5] = -1
    return [np.array(v, dtype=np.int64) if v is not params else v
            for v in (ends, ids, kinds, params, qudits, targets)]


def _compile(blocks, q, resolve=None):
    native = _backend._native()
    if native is None:
        pytest.skip("requires the native DEM compiler")
    den = [1.0 - 1 / q ** k for k in (1, 2, 4)]
    if resolve is None:
        resolve = dem._store_resolver(q)
    return native.dem_compile_store(*blocks, 4, q, q, resolve, dem._N1, *den,
                                    dem._PROBE_COUNT, dem._PROBE_QUDIT_FLAT, dem._PROBE_KIND_FLAT,
                                    dem._CODE_TWO_QUDIT_INT, dem._class_rows(q))


@pytest.mark.parametrize("q", [2, 3, 5])
def test_fused_interleaved_targets_and_empty_records(q):
    # Records 1 and 2 are empty. Each of 0 and 3 feeds two detectors and an
    # observable, including observables defined before either detector.
    data = _compile(_blocks(), q)
    assert data is not None
    compiled = dem._Compiled(q, *data)
    assert compiled.ir_index == [0, 1, 2, 3, 12]
    assert compiled.num_detectors == compiled.num_observables == 2
    first = [(0, q - 1), (1, 1), (2, 1)]
    last = [(0, 1), (1, 1), (3, 1)]
    assert [[list(r.items()) for r in loc.responses] for loc in compiled.locations()] == [
        [first], [[]], [[]], [first, [], last, []], [[]],
    ]


@pytest.mark.parametrize("row, index, value", [(0, 3, 2), (0, -1, 15), (4, 1, 4), (4, 3, -5), (5, 5, 4)])
def test_fused_invalid_block_declines_before_resolving(row, index, value):
    blocks = _blocks()
    blocks[row][index] = value

    def unexpected(expr):
        pytest.fail(f"invalid block reached the resolver for {expr!r}")

    assert _compile(blocks, 3, unexpected) is None


@pytest.mark.parametrize("record", [-1, 4])
def test_fused_out_of_range_record_declines(record):
    def invalid(expr):
        return 0, False, (record,), (1,)

    assert _compile(_blocks(), 3, invalid) is None


@pytest.mark.parametrize("split", [(), (("f", 1, 0.001), ("p", 2, 0.001))])
def test_fused_class_rows_keep_noise_gate_positions(monkeypatch, split):
    # The first noise gate can give no rows or two. Later gates still use
    # their own IR indices and probe positions, independent of row count.
    blocks = _blocks()
    blocks[3][1] = {"pauli_probs": {}}

    def class_rows(table, width):
        assert table == {} and width == 1
        # A recursive call must use different scratch vectors.
        assert _compile(_blocks(), 3) is not None
        return split

    monkeypatch.setattr(dem, "_class_rows", lambda q: class_rows)
    data = _compile(blocks, 3)
    assert data is not None
    compiled = dem._Compiled(3, *data)
    assert compiled.ir_index == [0] * len(split) + [1, 2, 3, 12]
    first = [(0, 2), (1, 1), (2, 1)]
    last = [(0, 1), (1, 1), (3, 1)]
    leading = [[first], [[]]] if split else []
    assert [[list(r.items()) for r in loc.responses] for loc in compiled.locations()] == leading + [
        [[]], [[]], [first, [], last, []], [[]],
    ]


def test_fused_shortened_ir_declines(monkeypatch):
    blocks = _blocks()
    blocks[3][1] = {"pauli_probs": {}}

    def shorten(table, width):
        # Change a detector to identity after noise positions were collected.
        # The final noise position now equals the shortened IR's length.
        blocks[1][11] = 0
        return ()

    monkeypatch.setattr(dem, "_class_rows", lambda q: shorten)
    assert _compile(blocks, 3) is None
    assert blocks[1][11] == 0


@pytest.mark.parametrize("needed, record", [(-(1 << 63), 0), (0, (1 << 63) - 1)])
def test_fused_declines_unrepresentable_record_offsets(needed, record):
    def resolve(expr):
        return needed, True, (record,), (1,)

    assert _compile(_blocks(), 3, resolve) is None


@pytest.mark.parametrize("q", [5, 7])
def test_fused_multipliers_after_noise_rows(q):
    # Both multipliers follow a noise block. They have different factors and
    # positions in the compact columns. A later call uses no scalar column.
    blocks = _blocks()
    blocks[1][2] = blocks[1][6] = dem._MUL
    blocks[3][2], blocks[3][6] = {"a": 2}, {"a": 3}
    data = _compile(blocks, q)
    assert data is not None
    compiled = dem._Compiled(q, *data)
    assert compiled.ir_index == [0, 3, 4, 5, 15]
    first = [(0, q - 1), (1, 1), (2, 1)]
    scaled = [(0, q - 2), (1, 2), (2, 2)]
    last = [(0, 3), (1, 3), (3, 3)]
    assert [[list(r.items()) for r in loc.responses] for loc in compiled.locations()] == [
        [scaled], [[]], [[]], [first, [], last, []], [[]],
    ]
    ordinary = dem._Compiled(q, *_compile(_blocks(), q))
    assert ordinary.ir_index == [0, 1, 2, 3, 12]
    assert list(next(iter(ordinary.locations())).responses[0].items()) == first
