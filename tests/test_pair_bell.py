"""Bell-pair controls for the binary forward table.

    SDIM_REQUIRE_NATIVE=1 python -PB -m pytest -q -p no:cacheprovider test_pair_bell.py
"""
import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim._frame_forward import ForwardShots, plan_of


@pytest.mark.parametrize("fixed", [False, True], ids=["uniform", "all-generators"])
def test_eight_destinations_per_event(fixed):
    # Decode two Bell pairs. X on either control changes its partner's
    # readout and Z changes its own. Y on both controls flips all four.
    # Give every readout two distinct destinations, all below bit 4096.
    # Eight destinations exceed the five slots of a complete-mask entry.
    # A full batch of 256 double-Y events can use all 2048 pair slots.
    width, sites = 1023, 512
    circuit = Circuit(5, 2)
    circuit.add_gates("H", [0, 2])
    circuit.add_gates("CNOT", [0, 2], [1, 3])
    channel = dict(pauli_probs={(1, 1, 1, 1): 0.02}) if fixed else dict(prob=0.02)
    circuit.add_gates("N2", [0] * sites, [2] * sites, **channel)
    circuit.add_gates("CNOT", [0, 2], [1, 3])
    circuit.add_gates("H", [0, 2])
    circuit.add_gates("M", [0, 1, 2, 3, 4])
    for col in range(width):
        record = col if col < 4 else col - width + 4 if col >= width - 4 else 4
        circuit.add_gate("DETECTOR", expr=f"rec[{record-5}]")
    plan = plan_of([circuit], 5, 2)
    assert (plan.native is not None) == _backend.native_available()
    assert plan.shots == 64 and plan.make_table("places")
    assert plan.widths == (width, 0)
    if plan.native is None:
        blocks = plan.blocks
        saved = plan.kernel_arrays().table
        assert saved[3].shape == (sites, 4)
    else:
        blocks, _ = plan.native.parts()
        start_bytes = plan.native.bytes()
    assert len(blocks) == 1 and blocks[0][4] == sites and blocks[0][7] > 512
    for first, count, packed in ((0, 6144, True), (13, 683, False), (64, 257, True)):
        rows = []
        for table in (False, True):
            source = ForwardShots(plan, 1009 + first, first + count, from_table=table)
            source.next(first)
            data = np.full((count, (width+7)//8 if packed else width), 255, np.uint8)
            source.fill(source.next(count), (data, np.empty((count, 0), np.uint8)), packed, threads=1)
            rows.append(data)
        assert np.array_equal(*rows)
        if plan.native is None:
            assert plan.kernel_arrays().table is saved
        else:
            assert 0 < plan.native.bytes() - start_bytes - 16 * sites <= 32
        if packed:
            assert not (rows[1][:, -1] >> 7).any()
        bits = np.unpackbits(rows[1], axis=1, count=width, bitorder="little") if packed else rows[1]
        assert np.array_equal(bits[:, :4], bits[:, -4:]) and not bits[:, 4:-4].any()
        values = np.packbits(bits[:, :4], axis=1, bitorder="little")
        assert set(np.unique(values)) == ({0, 15} if fixed else set(range(16)))
