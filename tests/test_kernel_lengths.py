"""
The native kernels check the lengths of their arrays.

Each kernel here is called once through the public API, and the arguments of
that call are kept.  Then one array is cut to nothing and the kernel is called
again.  It has to raise ValueError.  Before these checks it read or wrote past
the end of an array.

The checks take constant time.  An array that is only too short for the single
entries of another array, such as a table of scalars, is not caught, and no
such case is tested.
"""

import numpy as np
import pytest

from sdim import _backend
from sdim.circuit import Circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism, PauliTable
import sdim.fault_count as fc

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="sdim._native is not in use")


def _model(q):
    """Mechanisms of two probabilities and one table mechanism."""
    mechanisms = [ErrorMechanism(0.1 if i % 2 else 0.2, [{i % 4: 1, (i + 1) % 4: 1}]) for i in range(8)]
    table = PauliTable(2, [[1, 0], [0, 1]], [0.05, 0.05])
    mechanisms.append(ErrorMechanism(table.probability, [{0: 1}, {1: 1}], "t", table))
    return DetectorErrorModel(q, 4, 0, mechanisms)


def _noisy(q):
    """A circuit with noise, measurements, a feedback gate and a detector."""
    c = Circuit(3, q)
    c.add_gate("H", 0)
    c.add_gate("P", 1)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("N1", 0, prob=0.3, noise_channel="d")
    c.add_gate("N2", 1, 2, prob=0.3)
    c.add_gate("M", [0, 1])
    c.add_gate("FEEDBACK", 2, rec=-1, pauli="X")
    c.add_gate("M", 2)
    c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    return c


def _fault_count(monkeypatch):
    for branch in ("groups", "rejection"):
        monkeypatch.setattr(fc, "_FORCE_BRANCH", branch)
        sampler = _model(3).compile_sampler(seed=1)
        _, _, fired = sampler.sample_with_fault_count(3, 600, return_fired=True)
    sampler.apply_fired(fired)


def _fast_sampler(monkeypatch):
    for q in (2, 3):
        _model(q).sample(5000, seed=1, fast=True)


def _phase_space(monkeypatch):
    from sdim._feedback_rewrite import FeedbackProgram
    FeedbackProgram(_noisy(3)).sample_measurements(2000, method="phase_space")


def _symbolic(monkeypatch):
    from sdim._symbol_run import SymbolRun, one_shot
    c = Circuit(3, 2)
    c.add_gate("H", [0, 1])
    c.add_gate("CNOT", 0, 2)
    c.add_gate("M", [0, 1, 2])
    # A circuit with a store is run from it.  Without that way the arrays are made and passed.
    monkeypatch.setattr(_backend._native(), "symbol_values_of_store", lambda *args: None)
    SymbolRun(c, backend="native").sample(2000, 1)
    one_shot(c, 1, backend="native")


def _pauli(monkeypatch):
    from sdim._pauli_run import PauliRun
    # The same for the packing of a Pauli string's gates.
    for name in ("circuit_words", "pauli_store_words_qubits", "pauli_store_words_qudits"):
        monkeypatch.setattr(_backend._native(), name, lambda *args: None)
    for q in (2, 3):
        c = Circuit(3, q)
        c.add_gate("H", 0)
        c.add_gate("CNOT", 0, 1)
        c.add_gate("CZ", 1, 2)
        PauliRun(c, backend="native").after(np.array([1, 0, 1]), np.array([0, 1, 1]), 0)


def _flip(monkeypatch):
    from sdim._flip_simulator import FlipSimulator
    for q in (2, 5):
        FlipSimulator(batch_size=64, dimension=q, seed=1).do(_noisy_without_feedback(q))


def _noisy_without_feedback(q):
    c = Circuit(3, q)
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("N1", 0, prob=0.3, noise_channel="d")
    c.add_gate("N2", 1, 2, prob=0.3)
    c.add_gate("N1", 2, pauli_probs={(1, 0): 0.2})
    c.add_gate("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
    return c


def _rewrite(monkeypatch):
    from sdim._feedback_rewrite import rewrite
    rewrite(_noisy(3))


# kernel -> (the circuit work that calls it, the positions of the arrays to cut)
KERNELS = {
    "group_pmfs": (_fault_count, (1, 2)),
    "convolve_groups": (_fault_count, (1, 2)),
    "select_by_groups": (_fault_count, (7, 8, 9, 10, 11, 12, 13, 16, 17)),
    "select_by_rejection": (_fault_count, (7, 9, 12, 13)),
    "fire_listed": (_fault_count, (6, 7, 15, 17, 18)),
    "replay_fired": (_fault_count, (4, 5, 6, 7, 8, 9, 10, 11)),
    "pack_sizes": (_fault_count, (2, 3, 4)),
    "dem_fast_bits": (_fast_sampler, (9, 14)),
    "dem_fast_residues": (_fast_sampler, (9, 10, 11, 15)),
    "point_compile": (_phase_space, (3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 18, 19)),
    "point_run": (_phase_space, (9, 10, 11, 12, 13, 14, 23, 24)),
    "symbol_run": (_symbolic, (3, 4, 5, 6, 7)),
    "symbol_values": (_symbolic, (3, 4, 5, 6, 7)),
    "symbol_shots": (_symbolic, (9,)),
    "pauli_pack_qubits": (_pauli, (1, 2, 3, 5, 7)),
    "pauli_pack_qudits": (_pauli, (1, 2, 3, 4)),
    "pauli_run_qubits": (_pauli, (3, 4)),
    "flip_run_bits": (_flip, (1, 5, 6, 7, 9, 10, 12, 14, 16, 18)),
    "flip_run_mod": (_flip, (1, 5, 6, 7, 9, 10, 12, 14, 16, 18)),
    "flip_fill": (_flip, (1,)),
    "flip_check_qudits": (_flip, (2, 3)),
    "flip_number_noise": (_flip, (1,)),
    "flip_sums": (_flip, (1, 2)),
    "feedback_rewrite": (_rewrite, (1, 2, 4)),
}


def _copy(value):
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, (list, tuple)):
        return type(value)(value)
    return value


@pytest.fixture(scope="module")
def calls():
    """The arguments of the first call of each kernel."""
    native = _backend._native()
    kept = {}
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr("sdim._streams.EVENTS", False)      # its samplers call these kernels
        for name in KERNELS:
            def keep(*args, _name=name, _kernel=getattr(native, name)):
                if _name not in kept:
                    kept[_name] = [_copy(a) for a in args]
                return _kernel(*args)
            monkeypatch.setattr(native, name, keep)
        for work in dict.fromkeys(work for work, _ in KERNELS.values()):
            work(monkeypatch)
    return kept


# Where an empty array is a legal value, the array is cut to one entry.
CUT_TO_ONE = {("fire_listed", 17), ("dem_fast_residues", 9)}


@pytest.mark.usefixtures("streams_of_2_0")
@pytest.mark.parametrize("name, position", [(name, i) for name, (_, positions) in KERNELS.items() for i in positions])
def test_an_array_that_is_too_short_raises(calls, name, position):
    args = [_copy(a) for a in calls[name]]
    array = args[position]
    assert len(array), "the call that was kept has an empty array here"
    # flips and total of the flip simulator are cut in their width.
    args[position] = array[:, :0].copy() if name.startswith("flip_run") and position in (10, 18) else array[:1 if (name, position) in CUT_TO_ONE else 0]
    with pytest.raises(ValueError, match="has the wrong (length|shape)"):
        getattr(_backend._native(), name)(*args)
