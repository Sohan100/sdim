from __future__ import annotations

from typing import Tuple, Optional, Callable
from _thread import RLock
import weakref
from .circuit import _open_store, CircuitInstruction, Circuit, _OperationStore, _ROW_TYPE, _block_instructions, _run_lock_of
from .circuit import _fork_locks_of, _in_slot, _FORK_MODULE_LOCKS, _native_store, _load_store, _copy_with_operations
from .gatedata import OBSERVABLE_PART_ID, SWEEP_ID, _REFUSED_GATE_IDS, ObservablePartsError, _magic_gate_name, _non_clifford_gate_error
from ._records import _as_dataclass, _dataclass_eq, _dataclass_repr
from .tableau.tableau_composite import PendingWeyl, WeylTableau
from .tableau.tableau_prime import ExtendedTableau, PendingIdentity
from .tableau import tableau_prime as _tableau_prime
from .tableau.tableau_gates import *
from .tableau.tableau_gates import (
    _apply_pauli_powers, _draw_pauli_table_noise, _draw_single_qudit_noise, _draw_two_qudit_noise,
    apply_pauli_table_noise,
)
from .tableau.dataclasses import _MEASUREMENT_RESULT, _MEASUREMENT_RESULT_INIT, _MEASUREMENT_RESULT_CODE
from .pauli_channel import pauli_table_sampler
from .tableau._draws import SymbolOutcomes, outcome_generator, with_chosen_outcomes, with_private_draws
from ._geometric import _skip_unit, log_keep as _log_keep
from . import _lazy_jit
from ._lazy_jit import _kernel
from ._random import draw_seed as _draw_seed, randint as _randint
from ._sampling import _bit_packed_rows, _check_bit_packed, _sample_dtype
from . import _ancilla, _backend, _circuit_object, _streams
from ._circuit_object import ready as _READY
from itertools import chain, product, repeat
from ._primes import isprime
from ._gc import while_paused as _while_paused
from ._locks import FORKING as _FORKING, let_fork as _let_fork, load_first as _load_first, under_lock as _under_lock
from . import _observable_sums
import numpy as np
import ast
import copy
import copyreg
import functools
import math
import operator
import os as _os
import random
import re
import sys as _sys

_SDIM_MODULES: dict = {}


def _sdim_module(name: str):
    """The submodule sdim.<name>, imported on first use (it may import this module)."""
    module = _SDIM_MODULES.get(name)
    if module is None:
        # A module that is there is found faster than by importlib. One that another thread is loading has to be waited for.
        module = _sys.modules.get(f"{__package__}.{name}")
        if module is None or getattr(module.__spec__, "_initializing", True):
            _load_first(functools.partial(_load_sdim_module, name))
            module = _SDIM_MODULES[name]
        else:
            _SDIM_MODULES[name] = module
    return module


def _load_sdim_module(name: str) -> None:
    import importlib
    _SDIM_MODULES[name] = importlib.import_module(f"{__package__}.{name}")


# Gate function dictionary
GATE_FUNCTIONS: dict[int, Callable] = {
    0: apply_I,      # I gate
    1: apply_X,      # X gate
    2: apply_X_inv,   # X inverse gate
    3: apply_Z,      # Z gate
    4: apply_Z_inv,  # Z inverse gate
    5: apply_H,      # H gate
    6: apply_H_inv,  # H inverse gate
    7: apply_P,      # P gate
    8: apply_P_inv,  # P inverse gate
    9: apply_CNOT,   # CNOT gate
    10: apply_CNOT_inv,  # CNOT inverse gate
    11: apply_CZ,  # CZ gate
    12: apply_CZ_inv,  # CZ inverse gate
    13: apply_SWAP,  # SWAP gate
    14: apply_measure, # Measure gate in computational basis
    15: apply_measure_x, # Measure gate in X basis
    16: apply_reset, # Reset gate
    17: apply_single_qudit_noise, # Single qudit Pauli noise gate ('d', 'f', 'p' or a 'pauli_probs' table), skipped in the noiseless reference tableau shot of the frame sampler
    18: apply_two_qudit_noise, # 2 qudit Pauli noise gate, uniform non-identity with probability 'prob', an explicit 'prob_dist' over the q**4 Paulis, or a 'pauli_probs' table; skipped in the noiseless reference shot
    19: apply_I, # Generic detectors
    20: apply_I, # Logical operator detectors
    21: apply_I, # TICK, do nothing.
    22: apply_multiplication, # Multiplication gate
    34: apply_I, # OUTPUT_QUBITS, an annotation: do nothing.
    35: apply_I, # DECISION, an annotation: do nothing.
    37: apply_I, # I_ERROR, an annotation: do nothing.
    38: apply_I, # II_ERROR, an annotation: do nothing.
    40: apply_I, # PAULI_EXPECTATION, an annotation: do nothing.
}

MEASUREMENT_DTYPE = np.dtype([
    ('qudit_index', np.int64),
    ('meas_round', np.int64),
    ('shot', np.int64),
    ('deterministic', np.bool_),
    ('measurement_value', np.int64)
])

noise_gate_indices = {17, 18}


class _PendingEntries(tuple):
    """
    (detector_entries, its arguments) of sdim._native for the entries of a batch of detectors
    (see _detector_batch), which DetectorData.detector_data makes when it is first read.
    """
    __slots__ = ()

    def make(self) -> list:
        return self[0](*self[1:])


def _padded_entries(make, padded, expression_of, offsets, lengths, labels, logical, base) -> list:
    """
    sdim._native's detector_entries `make` on the arguments of _detector_batch's detectors of
    several functions: each detector's row of its expression in `padded`, moved by its offset.
    """
    return make(padded[expression_of] + offsets[:, None], lengths, labels, np.ascontiguousarray(logical), base)


def _sum_entries(offsets, arguments, labels, logical) -> list:
    """Recover the original record indices, not their measurement rows, for a frame sum batch."""
    starts = offsets.tolist()
    values = arguments.tolist()
    return [(i, labels[i], values[starts[i]:starts[i + 1]], flag) for i, flag in enumerate(logical.tolist())]


_PENDING_ENTRIES_LOCK = RLock()
_FORK_MODULE_LOCKS.append(_PENDING_ENTRIES_LOCK)


class _DetectorEntries:
    """
    DetectorData.detector_data: the value set, kept in the instance's __dict__ under the field's
    name.  A _PendingEntries value becomes its list on the first read, kept from then on, so every
    reader (and ==, repr, copies and pickles, see DetectorData.__getstate__) sees the same list as
    when it is made with the rest of the DetectorData.
    """

    def __get__(self, obj, objtype=None):
        if obj is None:
            return None     # the field's default
        state = obj.__dict__
        value = state.get("detector_data")
        if type(value) is _PendingEntries:
            return _under_lock(_PENDING_ENTRIES_LOCK, self._make, state)
        return value

    @staticmethod
    def _make(state):
        value = state["detector_data"]
        if type(value) is _PendingEntries:
            value = state["detector_data"] = value.make()
        return value

    def __set__(self, obj, value):
        obj.__dict__["detector_data"] = value

    def __delete__(self, obj):
        try:
            del obj.__dict__["detector_data"]
        except KeyError:
            raise AttributeError("detector_data") from None


# TODO: Clean up typing to expose the now hidden structure of detector_data
@_as_dataclass()
class DetectorData:
    """
    The detector definitions that Program collects from a circuit's DETECTOR and LOGICAL_OBSERVABLE
    lines, and the counts of measurements, detectors and observables.
    """
    detector_data : np.ndarray | None = _DetectorEntries() # Format is (unique_detector_function_index, label, arguments, is_logical)
    detector_functions : list = None
    total_measurements : int = 1
    num_detector_events : int = 0
    num_logical_operators : int = 0

    def __init__(self, detector_data: np.ndarray | None = None, detector_functions: list = None, total_measurements: int = 1, num_detector_events: int = 0, num_logical_operators: int = 0):
        self.detector_data = detector_data
        self.detector_functions = detector_functions
        self.total_measurements = total_measurements
        self.num_detector_events = num_detector_events
        self.num_logical_operators = num_logical_operators

    __init__.__annotations__["return"] = None

    __repr__ = _dataclass_repr("DetectorData", ("detector_data", "detector_functions", "total_measurements", "num_detector_events", "num_logical_operators"), generated=True)
    __eq__ = _dataclass_eq("DetectorData", ("detector_data", "detector_functions", "total_measurements", "num_detector_events", "num_logical_operators"))

    def __getstate__(self):
        self.detector_data      # pending entries are made first: a copy or pickle holds the list
        return self.__dict__

@_as_dataclass(init=False, repr=False, eq=False)
class DetectorResults:
    """
    The detector values and observable shifts of a simulation.

    Args:
        detection_events (np.ndarray): The detector values.
        logical_operator_shifts (np.ndarray): The observable values.
    """
    detection_events : np.ndarray = None
    logical_operator_shifts : np.ndarray = None

    # The methods @dataclass made (see sdim._records).
    def __init__(self, detection_events: np.ndarray = None, logical_operator_shifts: np.ndarray = None):
        self.detection_events = detection_events
        self.logical_operator_shifts = logical_operator_shifts

    __init__.__annotations__["return"] = None

    __repr__ = _dataclass_repr("DetectorResults", ("detection_events", "logical_operator_shifts"))
    __eq__ = _dataclass_eq("DetectorResults", ("detection_events", "logical_operator_shifts"))


@_as_dataclass(init=False, repr=False, eq=False)
class NoiseModel:
    """
    Per-noise-gate parameters for sampling noise inside the frame simulation.

    `Program._build_ir(..., sample_noise=False)` returns one of these instead of a pre-sampled
    noise array, and `simulate_frame` draws each gate's Paulis from it while it runs, so noise
    takes O(shots) memory per gate instead of O(noise gates x shots) in total.

    Entry j describes the j-th noise gate (N1 or N2) of the IR, in circuit order:
        kind[j]: 0 = N1 'd', 1 = N1 'f', 2 = N1 'p', 3 = N2 with prob, 4 = N2 with prob_dist,
            5 = N1 or N2 with pauli_probs, 6 = N1 or N2 with a pauli_probs table of class keys,
            7 = N1 or N2 with a pauli_probs table that mixes `*` with fixed exponents.
        mode[j]: 0 = never fires, 1 = fires on every shot, 2 = fires with probability p
            (sampled by geometric skipping with log_q[j] = log(1 - p)), 3 = prob_dist draw per shot.
            For kind 5, p is the table's total probability.
        log_q[j]: log(1 - p) when mode[j] == 2.
        cdf_offset[j]: start of this gate's cumulative distribution in cdf_data (kind 4 only, else -1).
        table_offset[j]: start of this gate's table in table_cdf and table_exponents (kinds 5 and 6
            only, else -1).
        table_size[j]: the number of entries of this gate's table (kinds 5 and 6 only, else 0).
    cdf_data holds the normalized cumulative distributions over the q**4 two-qudit Paulis, each
    computed exactly as np.random.choice computes it.
    table_cdf holds, for each distinct pauli_probs table, the cumulative distribution of its entry
    given that the gate fires, ending in 1.0, and table_exponents (shape (entries, 4)) holds the
    exponents (x1, z1, x2, z2) of each entry, with x2 = z2 = 0 for N1.  For a table of class keys
    (kind 6) a row holds the class's support pattern instead, 1 on a starred coordinate and 0
    elsewhere, and the kernel draws each starred exponent uniformly from 1 .. q - 1.  A row of kind 7
    holds -1 on a starred coordinate, drawn the same way, and its fixed exponents elsewhere.  Gates whose
    tables have equal content share one copy.  The table fields may be left out (None) when no
    gate has kind 5 or 6.  table_probs, when given, holds the probability of each entry of
    table_cdf (the table's float probabilities), from which the chain stream of `sdim.frame_chain`
    splits one-qudit tables into independent mechanisms; without it, tables are not split.
    """
    kind: np.ndarray
    mode: np.ndarray
    log_q: np.ndarray
    cdf_offset: np.ndarray
    cdf_data: np.ndarray
    table_offset: np.ndarray | None = None
    table_size: np.ndarray | None = None
    table_cdf: np.ndarray | None = None
    table_exponents: np.ndarray | None = None
    table_probs: np.ndarray | None = None

    # The methods @dataclass made (see sdim._records).
    def __init__(self, kind: np.ndarray, mode: np.ndarray, log_q: np.ndarray, cdf_offset: np.ndarray, cdf_data: np.ndarray, table_offset: np.ndarray | None = None, table_size: np.ndarray | None = None, table_cdf: np.ndarray | None = None, table_exponents: np.ndarray | None = None, table_probs: np.ndarray | None = None):
        self.kind = kind
        self.mode = mode
        self.log_q = log_q
        self.cdf_offset = cdf_offset
        self.cdf_data = cdf_data
        self.table_offset = table_offset
        self.table_size = table_size
        self.table_cdf = table_cdf
        self.table_exponents = table_exponents
        self.table_probs = table_probs

    __init__.__annotations__["return"] = None

    __repr__ = _dataclass_repr("NoiseModel", ("kind", "mode", "log_q", "cdf_offset", "cdf_data", "table_offset", "table_size", "table_cdf", "table_exponents", "table_probs"))
    __eq__ = _dataclass_eq("NoiseModel", ("kind", "mode", "log_q", "cdf_offset", "cdf_data", "table_offset", "table_size", "table_cdf", "table_exponents", "table_probs"))


# Noise kinds in NoiseModel.kind
_NOISE_N1_D = 0
_NOISE_N1_F = 1
_NOISE_N1_P = 2
_NOISE_N2_UNIFORM = 3
_NOISE_N2_DIST = 4
_NOISE_PAULI_TABLE = 5
_NOISE_PAULI_CLASS = 6
# A pauli_probs table that mixes * with fixed exponents: -1 in table_exponents stands for *.  Only the
# int64 frame kernel below draws it (see _FrameStream.mixed).
_NOISE_PAULI_MIXED = 7

# Noise modes in NoiseModel.mode
_NOISE_NEVER = 0
_NOISE_ALWAYS = 1
_NOISE_GEOMETRIC = 2
_NOISE_PER_SHOT = 3

# Gate ids that change the Pauli frame (everything else is a no-op for the frame)
_FRAME_GATES = np.array([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 22], dtype=np.int64)


def _gate_table(ids) -> np.ndarray:
    """A bool table indexed by gate id: True at `ids` (see _member)."""
    table = np.zeros(max(ids) + 1, dtype=np.bool_)
    table[list(ids)] = True
    return table


def _member(gate_ids: np.ndarray, table: np.ndarray) -> np.ndarray:
    """np.isin(gate_ids, the ids of `table`) for an int64 array: a lookup when all are in range."""
    if gate_ids.shape[0] and (int(gate_ids.min()) < 0 or int(gate_ids.max()) >= table.shape[0]):
        return np.isin(gate_ids, np.flatnonzero(table))
    return table[gate_ids]


# Lookup tables of _member.
_FRAME_GATE_TABLE = _gate_table(_FRAME_GATES.tolist())
_NON_CLIFFORD_TABLE = _gate_table(_REFUSED_GATE_IDS)
_TWO_QUDIT_FRAME_TABLE = _gate_table((9, 10, 11, 12, 13, 18))

# Below this many detectors and observables the setup takes its per-instruction loop, whose fixed
# cost is lower than that of _detector_batch (they give the same results and errors).
_BATCH_MIN_DETECTORS = 256

# Throwaway generator used only to run numpy's own validation of prob_dist (size=0 draws nothing),
# made at its first use: making it imports numpy.random, which nothing else here needs at import.
_PROB_DIST_VALIDATOR = None


def _prob_dist_validator():
    global _PROB_DIST_VALIDATOR
    if _PROB_DIST_VALIDATOR is None:
        _PROB_DIST_VALIDATOR = np.random.RandomState(0)
    return _PROB_DIST_VALIDATOR


def _event_probability_mode(probability: float) -> tuple[int, float]:
    """
    Turns a noise probability into (mode, log(1 - p)) for the frame kernel.

    The pre-sampled noise of Program._build_ir fires N1 when U >= 1 - p and N2 when U < p, for U
    uniform in [0, 1): an error with probability p.  Both fire on every shot for p >= 1 or
    p = NaN and never for p <= 0, and so does the sampled-noise kernel.
    """
    p = float(probability)
    mode = _PROBABILITY_MODES.get(p)
    if mode is not None:
        return mode
    if np.isnan(p) or p >= 1.0:
        return _NOISE_ALWAYS, 0.0
    if p <= 0.0:
        return _NOISE_NEVER, 0.0
    # Correctly rounded, so the same on every platform (see sdim._geometric).
    mode = _NOISE_GEOMETRIC, _log_keep(p)
    if len(_PROBABILITY_MODES) >= 4096:
        _PROBABILITY_MODES.clear()
    _PROBABILITY_MODES[p] = mode
    return mode


# _event_probability_mode of the probabilities in (0, 1) met so far, by value: it depends on p alone.
_PROBABILITY_MODES = {}


def _prob_dist_cdf(distribution, dimension: int) -> np.ndarray:
    """
    Validates an N2 prob_dist exactly as the sampled path does and returns its cumulative distribution.

    The checks run in the same order as before: the length, then the q**4 size limit, then
    np.random.choice's own checks (1-D, non-negative, no NaN, sums to 1).  The returned array is
    the normalized cumulative sum np.random.choice draws from, so searching it with a uniform
    draw gives the same distribution.
    """
    num_events = dimension ** 4
    if len(distribution) != num_events:
        raise ValueError(
            f"N2 prob_dist has length {len(distribution)} instead of the required {num_events}."
        )
    if num_events > 10 ** 7:
        raise ValueError(
            f"Listing all {dimension}**4 two-qudit Pauli operators would take too much memory. "
            "Use N2 with prob= and sdim.dem.DetectorErrorModel.from_circuit instead."
        )
    _prob_dist_validator().choice(a=num_events, size=0, p=distribution)
    cdf = np.asarray(distribution, dtype=np.float64).cumsum()
    cdf /= cdf[-1]
    return cdf


# --------------------------------------------------------------------------
# Random numbers for the frame kernel
#
# The sampled-noise kernel draws from its own xoshiro256** generator.  _run_frame seeds it with
# one draw from NumPy's global generator, so np.random.seed makes the frame shifts and the detectors
# reproducible.  The reference shot's outcomes, like N1 noise on the tableau, come from Python's
# random module, so reproducing the measurement values needs random.seed as well.

_SPLITMIX_GAMMA = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_M1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_M2 = np.uint64(0x94D049BB133111EB)
_MASK32 = np.uint64(0xFFFFFFFF)
_TWO32 = np.uint64(0x100000000)
_INT63_MAX = np.int64(0x7FFFFFFFFFFFFFFF)


@_kernel
def _rng_seed(state, seed):
    """Fills the xoshiro256** state from a 64-bit seed with splitmix64."""
    x = seed
    for i in range(4):
        x = x + _SPLITMIX_GAMMA
        r = x
        r = (r ^ (r >> np.uint64(30))) * _SPLITMIX_M1
        r = (r ^ (r >> np.uint64(27))) * _SPLITMIX_M2
        state[i] = r ^ (r >> np.uint64(31))


@_kernel
def _rng_next(state):
    """Next 64-bit output of xoshiro256**."""
    s0 = state[0]
    s1 = state[1]
    s2 = state[2]
    s3 = state[3]
    m = s1 * np.uint64(5)
    result = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
    t = s1 << np.uint64(17)
    s2 ^= s0
    s3 ^= s1
    s1 ^= s2
    s0 ^= s3
    s2 ^= t
    s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
    state[0] = s0
    state[1] = s1
    state[2] = s2
    state[3] = s3
    return result


@_kernel
def _rng_double(state):
    """Uniform float in [0, 1) with 53 random bits."""
    return np.float64(_rng_next(state) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@_kernel
def _rng_below(state, n):
    """Exactly uniform integer in [0, n), for 1 <= n < 2**63."""
    if n <= 0xFFFFFFFF:
        # Lemire's multiply-and-reject on 32 random bits.
        nn = np.uint64(n)
        m = (_rng_next(state) >> np.uint64(32)) * nn
        low = m & _MASK32
        if low < nn:
            threshold = (_TWO32 - nn) % nn
            while low < threshold:
                m = (_rng_next(state) >> np.uint64(32)) * nn
                low = m & _MASK32
        return np.int64(m >> np.uint64(32))
    # Reject 63-bit draws at or above the largest multiple of n.
    limit = (_INT63_MAX // n) * n
    while True:
        r = np.int64(_rng_next(state) >> np.uint64(1))
        if r < limit:
            return r % n


@_kernel
def _rng_fill_below(state, n, row, width):
    """
    row[0:width] = independent uniform integers in [0, n), for 1 <= n < 2**32.

    Same method as _rng_below (Lemire's multiply-and-reject on the top 32 bits of each output),
    with the generator state kept in registers for the whole row.
    """
    s0 = state[0]
    s1 = state[1]
    s2 = state[2]
    s3 = state[3]
    nn = np.uint64(n)
    threshold = (_TWO32 - nn) % nn
    for i in range(width):
        while True:
            m = s1 * np.uint64(5)
            out = ((m << np.uint64(7)) | (m >> np.uint64(57))) * np.uint64(9)
            t = s1 << np.uint64(17)
            s2 ^= s0
            s3 ^= s1
            s1 ^= s2
            s0 ^= s3
            s2 ^= t
            s3 = (s3 << np.uint64(45)) | (s3 >> np.uint64(19))
            prod = (out >> np.uint64(32)) * nn
            if (prod & _MASK32) >= threshold:
                break
        row[i] = np.int64(prod >> np.uint64(32))
    state[0] = s0
    state[1] = s1
    state[2] = s2
    state[3] = s3


@_kernel
def _rng_next_hit(state, log_q, s, limit):
    """
    Next shot after s, in [s + 1, limit), on which an event of probability p = 1 - exp(log_q)
    happens, or limit if there is none.  The gap is geometric, which is the same as an
    independent Bernoulli(p) trial on every shot.
    """
    u = 1.0 - _rng_double(state)  # (0, 1]
    # floor(log(u) / log_q) with a correctly rounded log, the same on every platform (sdim._geometric).
    gap = _skip_unit(u, log_q, limit - 1 - s)
    if gap >= limit - 1 - s:
        return limit
    return s + 1 + np.int64(gap)


# --------------------------------------------------------------------------
# Frame kernel
#
# Frame values are kept reduced to [0, q) after every gate, so no intermediate value exceeds
# 2 * q (or q**2 for MUL) and nothing can overflow int64 for q < 2**31.
#
# Z-frame liveness: the Z part of the frame only matters where it can still flow into the X part
# (through H, H_INV or M_X) before M or RESET overwrites it with a random value.  M_X records the
# Z part, leaves it unchanged, and replaces the X part with a random value instead, since the
# qudit is left in an X eigenstate.  A backward
# pass over the ops marks which Z updates are needed; the others are skipped.  Every X update and
# every measurement record is always computed.

_Z_A = 1  # the op's Z update of its first qudit is needed (for M / M_X / RESET: its new random Z)
_Z_B = 2  # the op's Z update of its second qudit is needed


@_kernel
def _z_liveness(op, qa, qb, flags, live):
    """
    Fills flags (zeros, one per op) with the _Z_A/_Z_B bits of the Z updates whose results can
    reach the X frame, and live (False, one per qudit) with which qudits' initial random Z can.
    The caller allocates both, so the kernel does not need numba's array constructors.
    """
    for i in range(op.shape[0] - 1, -1, -1):
        g = op[i]
        a = qa[i]
        b = qb[i]
        if g == 9 or g == 10:  # CNOT(_INV): z[a] -/+= z[b]
            if live[a]:
                flags[i] = _Z_A
                live[b] = True
        elif g == 11 or g == 12 or g == 18:  # CZ(_INV), N2: z[a] and z[b] each updated from x or noise
            f = 0
            if live[a]:
                f |= _Z_A
            if live[b]:
                f |= _Z_B
            flags[i] = f
        elif g == 7 or g == 8 or g == 17 or g == 22:  # P(_INV), N1, MUL: z[a] updated in place
            if live[a]:
                flags[i] = _Z_A
        elif g == 5 or g == 6:  # H(_INV): x[a] takes z[a], z[a] takes x[a]
            if live[a]:
                flags[i] = _Z_A
            live[a] = True
        elif g == 13:  # SWAP moves both rows
            t = live[a]
            live[a] = live[b]
            live[b] = t
            flags[i] = _Z_A | _Z_B
        elif g == 14 or g == 16:  # M, RESET: z[a] replaced by a random value
            if live[a]:
                flags[i] = _Z_A
            live[a] = False
        elif g == 15:  # M_X: records z[a] and keeps it; x[a] becomes random
            live[a] = True


@_kernel
def _add_mod(row, values, d, width):
    for s in range(width):
        v = row[s] + values[s]
        if v >= d:
            v -= d
        row[s] = v


@_kernel
def _sub_mod(row, values, d, width):
    for s in range(width):
        v = row[s] - values[s]
        if v < 0:
            v += d
        row[s] = v


@_kernel
def _add_injected_noise(x, z, a, b, f, two_qudit, noise, k, d, width):
    """
    Adds row k of an injected noise array to the frames: columns (x_a, z_a) for N1 and
    (x_a, z_a, x_b, z_b) for N2, in that order, skipping Z updates that are not live.
    """
    for c in range(4 if two_qudit else 2):
        q = a if c < 2 else b
        if c % 2 == 0:
            row = x[q]
        elif f & (_Z_A if c == 1 else _Z_B):
            row = z[q]
        else:
            continue
        for s in range(width):
            w = noise[k, s, c]
            if w < 0 or w >= d:  # the division is slow, and injected noise is normally in range
                w %= d
            v = row[s] + w
            if v >= d:
                v -= d
            row[s] = v


@_kernel
def _add_one(row, s, value, d):
    v = row[s] + value
    if v >= d:
        v -= d
    row[s] = v


@_kernel
def _apply_sampled_pauli(kind, a, b, s, za_live, zb_live, x, z, d, rng, table_start, table_len,
                         table_cdf, table_exponents):
    """
    Draws the non-identity Pauli of an N1 / N2-with-prob / pauli_probs gate and applies it on shot s.

    A pauli_probs gate (kind 5) picks its entry with one draw and a binary search of its
    conditional cumulative distribution, table_cdf[table_start:table_start + table_len], so the
    cost is logarithmic in the number of entries and does not depend on q.  A table of class keys
    (kind 6) picks its class the same way, and then draws an exponent uniformly from 1 .. q - 1
    for each starred coordinate (each 1 of the row), with _rng_below, which is exact for every q
    below 2**63.  It draws one number per starred coordinate whether or not the Z part is live.
    """
    if kind == _NOISE_N1_D:
        r = 1 + _rng_below(rng, d * d - 1)  # uniform non-identity (a, b), r = a + q * b
        _add_one(x[a], s, r % d, d)
        if za_live:
            _add_one(z[a], s, r // d, d)
    elif kind == _NOISE_N1_F:
        _add_one(x[a], s, 1 + _rng_below(rng, d - 1), d)
    elif kind == _NOISE_N1_P:
        v = 1 + _rng_below(rng, d - 1)
        if za_live:
            _add_one(z[a], s, v, d)
    elif kind == _NOISE_PAULI_TABLE or kind == _NOISE_PAULI_CLASS or kind == _NOISE_PAULI_MIXED:
        u = _rng_double(rng)
        lo = table_start
        hi = table_start + table_len - 1
        while lo < hi:  # smallest index with cdf > u; the last entry is 1.0 > u
            mid = (lo + hi) >> 1
            if table_cdf[mid] > u:
                hi = mid
            else:
                lo = mid + 1
        x1 = table_exponents[lo, 0]
        z1 = table_exponents[lo, 1]
        x2 = table_exponents[lo, 2]
        z2 = table_exponents[lo, 3]
        if kind == _NOISE_PAULI_CLASS:
            # The row is the class's support pattern: each starred coordinate gets an exponent
            # uniform on 1 .. q - 1.
            if x1 != 0:
                x1 = 1 + _rng_below(rng, d - 1)
            if z1 != 0:
                z1 = 1 + _rng_below(rng, d - 1)
            if x2 != 0:
                x2 = 1 + _rng_below(rng, d - 1)
            if z2 != 0:
                z2 = 1 + _rng_below(rng, d - 1)
        elif kind == _NOISE_PAULI_MIXED:
            # Each -1 is a * of the row, with its own exponent uniform on 1 .. q - 1.
            if x1 < 0:
                x1 = 1 + _rng_below(rng, d - 1)
            if z1 < 0:
                z1 = 1 + _rng_below(rng, d - 1)
            if x2 < 0:
                x2 = 1 + _rng_below(rng, d - 1)
            if z2 < 0:
                z2 = 1 + _rng_below(rng, d - 1)
        if x1 != 0:
            _add_one(x[a], s, x1, d)
        if za_live and z1 != 0:
            _add_one(z[a], s, z1, d)
        if x2 != 0:
            _add_one(x[b], s, x2, d)
        if zb_live and z2 != 0:
            _add_one(z[b], s, z2, d)
    else:
        # N2 with prob: uniform non-identity (x1, z1, x2, z2), redrawing the identity.
        while True:
            x1 = _rng_below(rng, d)
            z1 = _rng_below(rng, d)
            x2 = _rng_below(rng, d)
            z2 = _rng_below(rng, d)
            if x1 != 0 or z1 != 0 or x2 != 0 or z2 != 0:
                break
        _add_one(x[a], s, x1, d)
        if za_live:
            _add_one(z[a], s, z1, d)
        _add_one(x[b], s, x2, d)
        if zb_live:
            _add_one(z[b], s, z2, d)


@_kernel
def _apply_lazy_noise(k, a, b, f, x, z, d, width, col0, shots, kinds, modes, log_q, next_hit,
                      cdf_offset, cdf_data, cdf_len, table_offset, table_size, table_cdf, table_exponents,
                      rng):
    """Samples and applies noise gate k (on qudits a and b) to the shots col0..col0+width-1."""
    kind = kinds[k]
    mode = modes[k]
    za_live = (f & _Z_A) != 0
    zb_live = (f & _Z_B) != 0
    if mode == _NOISE_PER_SHOT:
        # N2 with prob_dist: one categorical draw per shot, like np.random.choice.
        off = cdf_offset[k]
        first = cdf_data[off]
        for s in range(width):
            u = _rng_double(rng)
            if u < first:
                continue  # identity
            lo = 1
            hi = cdf_len - 1
            while lo < hi:  # smallest index with cdf > u
                mid = (lo + hi) // 2
                if cdf_data[off + mid] > u:
                    hi = mid
                else:
                    lo = mid + 1
            idx = lo
            z2 = idx % d
            idx //= d
            x2 = idx % d
            idx //= d
            z1 = idx % d
            x1 = idx // d
            _add_one(x[a], s, x1, d)
            if za_live:
                _add_one(z[a], s, z1, d)
            _add_one(x[b], s, x2, d)
            if zb_live:
                _add_one(z[b], s, z2, d)
    elif mode == _NOISE_GEOMETRIC or mode == _NOISE_ALWAYS:
        # The gate fires on every shot (ALWAYS), or on the shots next_hit[k], then the next hits
        # drawn by geometric skipping (GEOMETRIC); next_hit[k] is over all blocks.  One call site
        # for _apply_sampled_pauli keeps the compiled kernel small.
        geometric = mode == _NOISE_GEOMETRIC
        end = col0 + width
        h = next_hit[k] if geometric else col0
        lq = log_q[k]
        table_start = table_offset[k]
        table_len = table_size[k]
        while h < end:
            _apply_sampled_pauli(kind, a, b, h - col0, za_live, zb_live, x, z, d, rng, table_start, table_len,
                                 table_cdf, table_exponents)
            if geometric:
                h = _rng_next_hit(rng, lq, h, shots)
            else:
                h += 1
        if geometric:
            next_hit[k] = h


@_kernel
def _init_sampled_noise(rng, seed, modes, log_q, shots, next_hit):
    """
    Seeds the kernel's generator and draws the first shot on which each geometric noise gate
    fires; the gates then step through the blocks in order, so each gate needs O(1) work per
    block plus O(1) per error.
    """
    _rng_seed(rng, seed)
    # A typed value rather than the literal -1: numba compiles a separate copy of a callee for
    # every literal argument it is called with.
    before_first = np.int64(-1)
    for k in range(modes.shape[0]):
        if modes[k] == _NOISE_GEOMETRIC:
            next_hit[k] = _rng_next_hit(rng, log_q[k], before_first, shots)


# The noise arrays of no gates (_FrameStream's seeding on the chain stream).
_NO_GATES_I64 = np.zeros(0, dtype=np.int64)
_NO_GATES_F64 = np.zeros(0, dtype=np.float64)

# A successful native seed stands in for the JIT's first int64 specialisation, process-wide.
# Only counts outside int64 can observe the difference (see Program._array_sampler).
_native_seeded_int64 = False


def _seed_sampled_noise(rng, seed, modes, log_q, shots, next_hit):
    """_init_sampled_noise, by sdim._native's init_sampled_noise where it takes the arrays (the same numbers)."""
    global _native_seeded_int64
    native = _backend._native()
    init = None if native is None else getattr(native, "init_sampled_noise", None)
    if init is None or init(rng, int(seed), modes, log_q, shots, next_hit,
                            _sdim_module("frame_packed")._draw_constants()) is None:
        _init_sampled_noise(rng, seed, modes, log_q, shots, next_hit)
    elif not _native_seeded_int64 and _lazy_jit.jit_enabled():
        _native_seeded_int64 = True


@_kernel
def _frame_ops(op, qa, qb, pa, pb, zf, start, end, d, x, z, z_live0, block, records, first, last, shots,
               noise, kinds, modes, log_q, next_hit, cdf_offset, cdf_data, cdf_len,
               table_offset, table_size, table_cdf, table_exponents, rng, lazy):
    """
    Applies frame ops start..end-1 to the shots first..last-1 of the `shots` shots.

    pa/pb carry per-op data: the record row for M/M_X/RESET, the noise gate index for N1/N2, and
    (a mod q, a^-1 mod q) for MUL; zf holds the Z-liveness flags.  Frame entries stay in [0, q).
    Measurement-like ops write the outcome shift of shot s into records[row, s - first].

    With lazy=True (sampled noise), the shots run in blocks of `block` shots, and x and z are
    scratch rows for one block: each block starts from x = 0 and a fresh random Z on the qudits
    in z_live0, noise comes from the NoiseModel arrays (with next_hit and rng set up by
    _init_sampled_noise), and the kernel re-randomizes the frame after each measurement.
    With lazy=False (injected noise), x and z hold all the shots, noise comes from the injected
    array (indexed by shot), and the caller re-randomizes the frame after each measurement, which
    keeps NumPy's random stream identical to the previous sampler.

    With lazy=True, the blocks start at first, so a run over consecutive ranges of shots, each
    starting at a multiple of `block`, draws the same numbers as one run over all of them.  With
    lazy=False, first is 0 and last is shots.

    Both paths share this one compiled function, so the first simulation compiles it only once.
    """
    col0 = np.int64(first)
    while col0 < last:
        if lazy:
            width = min(block, last - col0)
            x[:, :] = 0
            for q in range(z_live0.shape[0]):
                if z_live0[q]:
                    _rng_fill_below(rng, d, z[q], width)
        else:
            width = last - col0
        for i in range(start, end):
            g = op[i]
            a = qa[i]
            f = zf[i]
            if g == 9:  # CNOT
                b = qb[i]
                _add_mod(x[b], x[a], d, width)
                if f & _Z_A:
                    _sub_mod(z[a], z[b], d, width)
            elif g == 17 or g == 18:  # noise
                b = qb[i]
                k = pa[i]
                if lazy:
                    mode = modes[k]
                    # Fast path: most gates have no error in most blocks.
                    if mode == _NOISE_NEVER or (mode == _NOISE_GEOMETRIC and next_hit[k] >= col0 + width):
                        continue
                    _apply_lazy_noise(k, a, b, f, x, z, d, width, col0, shots, kinds, modes, log_q, next_hit,
                                      cdf_offset, cdf_data, cdf_len, table_offset, table_size, table_cdf,
                                      table_exponents, rng)
                else:
                    _add_injected_noise(x, z, a, b, f, g == 18, noise, k, d, width)
            elif g == 15:  # M_X: the outcome is the Z part, which stays; the X part becomes random
                zr = z[a]
                rec = records[pa[i]]
                for s in range(width):
                    rec[col0 - first + s] = zr[s]
                if lazy:
                    _rng_fill_below(rng, d, x[a], width)
            elif g == 14 or g == 16:  # M, RESET
                xr = x[a]
                rec = records[pa[i]]
                for s in range(width):
                    rec[col0 - first + s] = xr[s]
                if g == 16:  # RESET corrects the outcome back to |0>
                    for s in range(width):
                        xr[s] = 0
                if lazy and (f & _Z_A):
                    _rng_fill_below(rng, d, z[a], width)
            elif g == 5:  # H
                xr = x[a]
                zr = z[a]
                if f & _Z_A:
                    for s in range(width):
                        t = xr[s]
                        v = zr[s]
                        xr[s] = d - v if v != 0 else 0
                        zr[s] = t
                else:
                    for s in range(width):
                        v = zr[s]
                        xr[s] = d - v if v != 0 else 0
            elif g == 6:  # H inverse
                xr = x[a]
                zr = z[a]
                if f & _Z_A:
                    for s in range(width):
                        t = xr[s]
                        xr[s] = zr[s]
                        zr[s] = d - t if t != 0 else 0
                else:
                    for s in range(width):
                        xr[s] = zr[s]
            elif g == 7:  # P
                if f & _Z_A:
                    _add_mod(z[a], x[a], d, width)
            elif g == 8:  # P inverse
                if f & _Z_A:
                    _sub_mod(z[a], x[a], d, width)
            elif g == 10:  # CNOT inverse
                b = qb[i]
                _sub_mod(x[b], x[a], d, width)
                if f & _Z_A:
                    _add_mod(z[a], z[b], d, width)
            elif g == 11:  # CZ
                b = qb[i]
                if f & _Z_B:
                    _add_mod(z[b], x[a], d, width)
                if f & _Z_A:
                    _add_mod(z[a], x[b], d, width)
            elif g == 12:  # CZ inverse
                b = qb[i]
                if f & _Z_B:
                    _sub_mod(z[b], x[a], d, width)
                if f & _Z_A:
                    _sub_mod(z[a], x[b], d, width)
            elif g == 13:  # SWAP
                b = qb[i]
                if a != b:
                    xa = x[a]
                    xb = x[b]
                    za = z[a]
                    zb = z[b]
                    for s in range(width):
                        t = xa[s]
                        xa[s] = xb[s]
                        xb[s] = t
                        t = za[s]
                        za[s] = zb[s]
                        zb[s] = t
            elif g == 22:  # MUL: X -> X^a, Z -> Z^(a^-1)
                ma = pa[i]
                xr = x[a]
                for s in range(width):
                    xr[s] = xr[s] * ma % d
                if f & _Z_A:
                    mi = pb[i]
                    zr = z[a]
                    for s in range(width):
                        zr[s] = zr[s] * mi % d

        col0 += width


def _z_liveness_run(op, qa, qb, flags, live):
    """_z_liveness, by sdim._native where it has one (the same flags)."""
    native = _backend._native()
    if native is None or native.frame_z_liveness(op, qa, qb, flags, live) is None:
        _z_liveness(op, qa, qb, flags, live)


def _run_frame_ops(*args):
    """
    _frame_ops(*args), by sdim._native's frame_ops where it takes the arguments (the same records and
    generator state, without loading numba).
    """
    native = _backend._native()
    if native is not None:
        lazy = args[-1]
        constants = _sdim_module("frame_packed")._draw_constants() if lazy else ()
        try:
            if native.frame_ops(*args, constants, _backend.native_isa()) is not None:
                return
        except TypeError:
            # An array of a type or layout the extension has no version for: the numba kernel
            # takes it or raises its own error.
            pass
    _frame_ops(*args)


def _chain():
    """sdim.frame_chain when the frame samplers draw its chain stream (sdim.frame_chain.ENABLED), else None."""
    # Not loaded for the other streams. Nobody can have turned it on before it is.
    if "sdim.frame_chain" not in _sys.modules:
        return None
    from . import frame_chain       # this waits for another thread's import
    return frame_chain if frame_chain.ENABLED else None


# Calls of at most this many shots have a shorter way to the forward frame sampler (sdim._frame_forward.few_detectors).
_FEW_SHOTS = 512
# So have later calls of at most this many, if their output is small and one thread does them (sdim._frame_forward.is_small).
_MORE_SHOTS = 4096
# What answers the later calls for records of a program (sdim._measurement_records.next_calls), once a first one has had a plan.
_RECORD_CALLS = None


def _frame_forward(program):
    """
    sdim._frame_forward when the frame shots of a program draw noise events, else None. None too for a program that makes its
    own shots (see _own_shots), and at composite q without _streams.COMPOSITE: its records come from the frames of sdim 2.0, which are faster there, and
    the detectors of a seed are those of its records.
    """
    if (not _streams.EVENTS or _chain() is not None or _own_shots(program)
            or not _streams.events_at(program._tableau_size()[1])):
        return None
    return _SDIM_MODULES.get("_frame_forward") or _sdim_module("_frame_forward")


def _record_fills(program):
    """sdim._measurement_records when the records of a program need no reference shot, else None, as in _frame_forward."""
    return None if _frame_forward(program) is None else _sdim_module("_measurement_records")


def _frame_block_size(n_qudits: int, z_used: bool) -> int:
    """
    Shots per block in the sampled-noise kernel: keep the frame rows a block works on near 1 MiB
    (about one core's L2 cache).  Without any live Z update only the X frame is touched.
    """
    bytes_per_shot = (16 if z_used else 8) * max(int(n_qudits), 1)
    target = (1 << 20) // bytes_per_shot
    # The largest power of two at most target, kept in [64, 4096].
    return min(max(1 << max(target.bit_length() - 1, 0), 64), 4096)


def _table_arrays(noise_model: NoiseModel, kinds: np.ndarray, modes: np.ndarray, d: int) -> tuple:
    """
    The pauli_probs table arrays of a NoiseModel for the frame kernel, checked against kinds and
    modes, since the kernel does not bounds-check.

    Every gate of kind 5 or 6 that can fire must have a table inside table_cdf whose slice is a
    cumulative distribution: finite, non-decreasing and ending at exactly 1.0.  The rows of a
    gate of kind 6 are support patterns, with entries 0 and 1 only.  The checks cost one pass over
    the gates and one over the table entries, and nothing in q.

    Args:
        noise_model (NoiseModel): The noise model, with the table fields set or all None.
        kinds (np.ndarray): The model's kind array as int64.
        modes (np.ndarray): The model's mode array as int64.
        d (int): The qudit dimension.

    Returns:
        tuple: (table_offset, table_size, table_cdf, table_exponents) as contiguous int64,
            int64, float64 and int64 (entries, 4) arrays.  When the model has no table fields,
            the gates get offset -1 and size 0 and the tables are empty.

    Raises:
        ValueError: If a gate of kind 5 or 6 has mode 3 (a prob_dist draw), a gate of kind 5 or 6
            that can fire has no table, a table reaches outside table_cdf, a used slice of
            table_cdf is not finite, non-decreasing and ending at 1.0, table_exponents is not of
            shape (len(table_cdf), 4), an exponent is outside 0 .. q - 1, or a row used by a gate
            of kind 6 holds an entry other than 0 and 1.
    """
    num = kinds.shape[0]
    fields = (noise_model.table_offset, noise_model.table_size, noise_model.table_cdf,
              noise_model.table_exponents)
    if any(field is None for field in fields):
        table_offset = np.full(num, -1, dtype=np.int64)
        table_size = np.zeros(num, dtype=np.int64)
        table_cdf = np.zeros(0, dtype=np.float64)
        table_exponents = np.zeros((0, 4), dtype=np.int64)
    else:
        table_offset = np.ascontiguousarray(noise_model.table_offset, dtype=np.int64)
        table_size = np.ascontiguousarray(noise_model.table_size, dtype=np.int64)
        table_cdf = np.ascontiguousarray(noise_model.table_cdf, dtype=np.float64)
        table_exponents = np.ascontiguousarray(noise_model.table_exponents, dtype=np.int64)
        if table_offset.shape != (num,) or table_size.shape != (num,):
            raise ValueError(f"The noise model's table_offset and table_size need one entry per noise gate ({num}).")
        if table_exponents.shape != (table_cdf.shape[0], 4):
            raise ValueError(f"The noise model's table_exponents has shape {table_exponents.shape}, "
                             f"not ({table_cdf.shape[0]}, 4).")
        least = -1 if (kinds == _NOISE_PAULI_MIXED).any() else 0
        if table_exponents.size and (table_exponents.min() < least or table_exponents.max() >= d):
            raise ValueError(f"The noise model's table_exponents must be in 0 .. {d - 1}.")
    tables = (kinds == _NOISE_PAULI_TABLE) | (kinds == _NOISE_PAULI_CLASS) | (kinds == _NOISE_PAULI_MIXED)
    if (tables & (modes == _NOISE_PER_SHOT)).any():
        k = int(np.argmax(tables & (modes == _NOISE_PER_SHOT)))
        raise ValueError(f"Noise gate {k} has a pauli_probs table and mode {_NOISE_PER_SHOT}, which is for "
                         "prob_dist. A table gate never fires, fires on every shot, or fires by geometric skipping.")
    used = np.flatnonzero(tables & (modes != _NOISE_NEVER))
    if used.shape[0]:
        n = table_cdf.shape[0]
        start = table_offset[used]
        size = table_size[used]
        # start + size could wrap around int64, so each test keeps its operands in range.
        outside = (size < 1) | (start < 0)
        outside |= ~outside & ((start > n) | (size > n - start))
        if outside.any():
            k = int(used[np.argmax(outside)])
            raise ValueError(f"Noise gate {k} has a pauli_probs table that is empty or outside the "
                             "noise model's table arrays, but it can fire.")
        # Prefix counts of the entries that are not finite and of those below the entry before
        # them tell, for each slice, whether it holds either, without walking the slices.
        not_finite = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(~np.isfinite(table_cdf), out=not_finite[1:])
        decrease = np.zeros(n + 1, dtype=np.int64)
        if n > 1:
            np.cumsum(table_cdf[1:] < table_cdf[:-1], out=decrease[2:])
        end = start + size
        bad = ((not_finite[end] - not_finite[start] > 0) | (decrease[end] - decrease[start + 1] > 0)
               | (table_cdf[end - 1] != 1.0))
        if bad.any():
            k = int(used[np.argmax(bad)])
            raise ValueError(f"Noise gate {k} has a pauli_probs table whose cumulative distribution in "
                             "table_cdf is not finite, non-decreasing and ending at 1.0.")
        if (kinds == _NOISE_PAULI_MIXED).any():
            # Only the gates of kind 7 may have rows with -1.
            starred = np.zeros(n + 1, dtype=np.int64)
            np.cumsum((table_exponents < 0).any(axis=1), out=starred[1:])
            bad = (kinds[used] != _NOISE_PAULI_MIXED) & (starred[end] - starred[start] > 0)
            if bad.any():
                raise ValueError(f"Noise gate {int(used[np.argmax(bad)])} has a pauli_probs table with an exponent "
                                 "below 0 in table_exponents.")
        # The rows of a class table are support patterns: entries 0 and 1 only.
        classes = kinds[used] == _NOISE_PAULI_CLASS
        if classes.any():
            not_pattern = np.zeros(n + 1, dtype=np.int64)
            np.cumsum((table_exponents > 1).any(axis=1), out=not_pattern[1:])
            bad = classes & (not_pattern[end] - not_pattern[start] > 0)
            if bad.any():
                k = int(used[np.argmax(bad)])
                raise ValueError(f"Noise gate {k} has a pauli_probs table of class keys whose rows in "
                                 "table_exponents are not support patterns of 0 and 1.")
    return table_offset, table_size, table_cdf, table_exponents


@_as_dataclass(init=False, repr=False, eq=False)
class _FrameRun:
    """Raw output of the frame simulation, before it is turned into result objects."""
    records: np.ndarray            # (num_records, shots) int32: x mod q at each M / M_X / RESET, in circuit order
    record_qudit: np.ndarray       # qudit of each record
    record_round: np.ndarray       # measurement round of each record on its qudit
    detector_results: DetectorResults

    # The methods @dataclass made (see sdim._records).
    def __init__(self, records: np.ndarray, record_qudit: np.ndarray, record_round: np.ndarray, detector_results: DetectorResults):
        self.records = records
        self.record_qudit = record_qudit
        self.record_round = record_round
        self.detector_results = detector_results

    __init__.__annotations__["return"] = None

    __repr__ = _dataclass_repr("_FrameRun", ("records", "record_qudit", "record_round", "detector_results"))
    __eq__ = _dataclass_eq("_FrameRun", ("records", "record_qudit", "record_round", "detector_results"))


@_as_dataclass(init=False, repr=False, eq=False)
class _FramePlan:
    """The arrays the frame kernel runs on, prepared once from the IR (see _prepare_frame)."""
    dimension: int
    n_qudits: int
    shots: int
    gate_ids: np.ndarray           # gate id of every IR instruction
    op: np.ndarray                 # the frame ops (instructions that change the frame), in circuit order
    qa: np.ndarray
    qb: np.ndarray
    pa: np.ndarray                 # record row (M / M_X / RESET), noise gate index (N1 / N2), or a mod q (MUL)
    pb: np.ndarray                 # a^-1 mod q (MUL)
    zf: np.ndarray                 # Z-liveness flags of each op
    z_live0: np.ndarray            # which qudits' initial random Z can reach the X frame
    record_ops: np.ndarray         # the op index of each record
    record_qudit: np.ndarray
    record_round: np.ndarray
    measurement_rows: np.ndarray   # the record rows of the M and M_X records, which detectors read
    noise_ops: np.ndarray          # the op index of each noise gate

    # The methods @dataclass made (see sdim._records).
    def __init__(self, dimension: int, n_qudits: int, shots: int, gate_ids: np.ndarray, op: np.ndarray, qa: np.ndarray, qb: np.ndarray, pa: np.ndarray, pb: np.ndarray, zf: np.ndarray, z_live0: np.ndarray, record_ops: np.ndarray, record_qudit: np.ndarray, record_round: np.ndarray, measurement_rows: np.ndarray, noise_ops: np.ndarray):
        self.dimension = dimension
        self.n_qudits = n_qudits
        self.shots = shots
        self.gate_ids = gate_ids
        self.op = op
        self.qa = qa
        self.qb = qb
        self.pa = pa
        self.pb = pb
        self.zf = zf
        self.z_live0 = z_live0
        self.record_ops = record_ops
        self.record_qudit = record_qudit
        self.record_round = record_round
        self.measurement_rows = measurement_rows
        self.noise_ops = noise_ops

    __init__.__annotations__["return"] = None

    __repr__ = _dataclass_repr("_FramePlan", ("dimension", "n_qudits", "shots", "gate_ids", "op", "qa", "qb", "pa", "pb", "zf", "z_live0", "record_ops", "record_qudit", "record_round", "measurement_rows", "noise_ops"))
    __eq__ = _dataclass_eq("_FramePlan", ("dimension", "n_qudits", "shots", "gate_ids", "op", "qa", "qb", "pa", "pb", "zf", "z_live0", "record_ops", "record_qudit", "record_round", "measurement_rows", "noise_ops"))

    @property
    def num_records(self) -> int:
        return int(self.record_ops.shape[0])


def _prepare_frame(ir_array: np.ndarray, max_rounds: int, n_qudits: int, dimension: int,
                   extra_shots: int) -> _FramePlan:
    """
    Checks the IR and prepares the arrays of the frame kernel (see simulate_frame).  max_rounds
    is the number of rounds the reference results hold (their most measurements of one qudit).
    """
    d = int(dimension)
    n_qudits = int(n_qudits)
    shots = int(extra_shots)
    if d < 1:
        raise ValueError(f"Dimension must be positive, not {d}.")
    if d >= 2 ** 31:
        raise ValueError(f"Dimension must be below 2**31, not {d}.")

    gate_ids = np.asarray(ir_array['gate_id'], dtype=np.int64)
    from ._backend import _native
    native = _native()
    if native is not None:
        try:
            columns = tuple(np.ascontiguousarray(ir_array[name], dtype=np.int64)
                            for name in ('qudit_index', 'target_index', 'scalar'))
        except Exception as caught:
            if raised_by_signal_handler(caught):
                raise
            columns = None          # the loop below raises its error in its order
    if native is not None and columns is not None:
        # The same arrays and errors in one pass (None: a MUL factor without an inverse, raised below).
        out = native.prepare_frame(np.ascontiguousarray(gate_ids), *columns, _FRAME_GATE_TABLE, _NON_CLIFFORD_TABLE,
                                   _TWO_QUDIT_FRAME_TABLE, int(max_rounds), n_qudits, d)
        if out is not None:
            if type(out[0]) is str:
                kind, first, second = out
                if kind == "magic":
                    name = _magic_gate_name(second)
                    raise _non_clifford_gate_error(name, "The Pauli frame simulator (simulate_frame)", first)
                if kind == "rounds":
                    raise IndexError(f"Qudit {first} is measured {second} times, "
                                     f"but the reference results hold only {max_rounds} rounds.")
                raise IndexError(f"Gate {first} has {kind} index {second} outside a frame of {n_qudits} qudits.")
            return _FramePlan(d, n_qudits, shots, gate_ids, *out)
    # T and T_INV are not frame gates, so without this check they would be skipped silently.
    magic = np.flatnonzero(_member(gate_ids, _NON_CLIFFORD_TABLE))
    if magic.shape[0]:
        name = _magic_gate_name(gate_ids[magic[0]])
        raise _non_clifford_gate_error(name, "The Pauli frame simulator (simulate_frame)", int(magic[0]))
    keep = _member(gate_ids, _FRAME_GATE_TABLE)
    op = np.ascontiguousarray(gate_ids[keep])
    qa = np.ascontiguousarray(np.asarray(ir_array['qudit_index'], dtype=np.int64)[keep])
    qb = np.ascontiguousarray(np.asarray(ir_array['target_index'], dtype=np.int64)[keep])
    scalars = np.asarray(ir_array['scalar'], dtype=np.int64)[keep]
    num_ops = op.shape[0]

    # Qudit indices follow NumPy's indexing rules (negative ones count from the end), and must be
    # checked here because the kernel does not bounds-check.
    two_qudit = _member(op, _TWO_QUDIT_FRAME_TABLE)
    for name, idx, used in (("qudit", qa, np.ones(num_ops, dtype=bool)), ("target", qb, two_qudit)):
        bad = used & ((idx < -n_qudits) | (idx >= n_qudits))
        if bad.any():
            raise IndexError(f"Gate {int(op[bad][0])} has {name} index {int(idx[bad][0])} "
                             f"outside a frame of {n_qudits} qudits.")
        idx[used & (idx < 0)] += n_qudits
    qb[~two_qudit] = qa[~two_qudit]

    pa = np.zeros(num_ops, dtype=np.int64)
    pb = np.zeros(num_ops, dtype=np.int64)

    # Measurement records: one row per M / M_X / RESET in circuit order.
    is_record = (op == 14) | (op == 15) | (op == 16)
    record_ops = np.flatnonzero(is_record)
    num_records = record_ops.shape[0]
    pa[record_ops] = np.arange(num_records, dtype=np.int64)
    record_qudit = qa[record_ops]
    # Each record's round: how many records of its qudit come before it.
    counts = np.bincount(record_qudit, minlength=n_qudits).astype(np.int64, copy=False)
    order = np.argsort(record_qudit, kind="stable")
    record_round = np.empty(num_records, dtype=np.int64)
    record_round[order] = np.arange(num_records, dtype=np.int64) - (np.cumsum(counts) - counts)[record_qudit[order]]
    if num_records and int(record_round.max()) >= max_rounds:
        r = int(np.argmax(record_round >= max_rounds))
        raise IndexError(f"Qudit {int(record_qudit[r])} is measured {int(counts[record_qudit[r]])} times, "
                         f"but the reference results hold only {max_rounds} rounds.")
    # Shift rows seen by detectors: the M and M_X records, in order.
    measurement_rows = pa[record_ops[op[record_ops] != 16]]

    # MUL multiplies X by a and Z by a^-1 mod q.
    for i in np.flatnonzero(op == 22).tolist():
        scalar = int(scalars[i]) % d
        pa[i] = scalar
        pb[i] = pow(scalar, -1, d)

    # Noise gates, numbered in circuit order.
    noise_ops = np.flatnonzero((op == 17) | (op == 18))
    num_noise = noise_ops.shape[0]
    pa[noise_ops] = np.arange(num_noise, dtype=np.int64)

    zf = np.zeros(num_ops, dtype=np.int64)
    z_live0 = np.zeros(n_qudits, dtype=np.bool_)
    _z_liveness_run(op, qa, qb, zf, z_live0)
    return _FramePlan(d, n_qudits, shots, gate_ids, op, qa, qb, pa, pb, zf, z_live0, record_ops,
                      record_qudit, record_round, measurement_rows, noise_ops)


class _FrameStream:
    """
    The sampled-noise frame simulation of a plan's shots, run over consecutive ranges of them.

    The constructor checks the noise model and makes the run's one draw from NumPy's global
    generator, which seeds the kernel's generator.  Each `run(last)` then simulates the next shots
    up to `last`.  Every range starts at a multiple of the kernel's block size, so the ranges
    together draw the same numbers, and give the same records, as one run over all the shots.
    """

    # The arrays the constructor makes of the plan's noise, the same for every number of shots: given
    # back to it as `noise` by a caller that keeps them (see _FrameCache), with the same plan's noise
    # and noise model, which then are not checked again.
    _NOISE = ("kinds", "modes", "log_q", "cdf_offset", "cdf_data", "cdf_len", "table_offset", "table_size",
              "table_cdf", "table_exponents", "memo")

    def __init__(self, plan: _FramePlan, noise_model: NoiseModel | None, noise: tuple | None = None):
        if noise is not None:
            self.__dict__.update(zip(self._NOISE, noise))
        else:
            self._make_noise(plan, noise_model)
        # One draw from NumPy's global generator seeds the kernel's generator.
        seed = np.uint64(_draw_seed())
        self.plan = plan
        self.position = 0
        # Memoised on the plan, whose arrays do not change; a cached plan's copies share it.
        block = plan.__dict__.get("_block_size")
        if block is None:
            block = plan.__dict__["_block_size"] = _frame_block_size(
                plan.n_qudits, bool(plan.zf.any() or plan.z_live0.any()))
        self.block = block
        # The frame rows of `run`, made on its first call: the packed and event samplers never use them.
        self.x = self.z = None
        self.seed = seed
        # sdim.frame_chain when this stream is the chain stream.  A count beyond int64 keeps the
        # previous stream, whose kernels raise for it as they always did.
        self.chain = _chain() if plan.shots < _BEYOND_INT64 and not self.mixed else None
        if plan.shots:
            self.rng = np.zeros(4, dtype=np.uint64)
            self.next_hit = np.zeros(self.kinds.shape[0], dtype=np.int64)
            if self.chain is None:
                _seed_sampled_noise(self.rng, seed, self.modes, self.log_q, plan.shots, self.next_hit)
            else:
                # The previous stream's seeding without its gates: what it leaves for a later count
                # beyond int64 (see Program._array_sampler) stays the same.
                _seed_sampled_noise(self.rng, seed, _NO_GATES_I64, _NO_GATES_F64, plan.shots, _NO_GATES_I64)
                # The chain stream keeps no generator state: rng[0] holds its seed (for sdim._native's packed_run2).
                self.rng[0] = seed

    @property
    def mixed(self) -> bool:
        """
        Whether only _frame_ops runs the plan: a gate has a table that mixes `*` with fixed exponents, or a
        qudit is kept clean (see sdim._observables).
        """
        return self.memo.get("mixed", False) or "clean" in self.plan.__dict__

    @property
    def noise(self) -> tuple:
        """The `noise` argument that makes the same stream's noise for the plan with any number of shots."""
        return tuple(getattr(self, name) for name in self._NOISE)

    def _make_noise(self, plan: _FramePlan, noise_model: NoiseModel | None):
        # What is computed from the noise alone (see sdim.frame_packed.expected_events_per_shot).
        self.memo = {}
        d = plan.dimension
        num_noise = plan.noise_ops.shape[0]
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        empty_table = np.zeros((0, 4), dtype=np.int64)
        if num_noise and noise_model is None:
            raise ValueError("The circuit has noise gates, so simulate_frame needs a noise_array or a noise_model.")
        if noise_model is not None and num_noise:
            if len(noise_model.kind) < num_noise:
                raise IndexError(f"The noise model describes {len(noise_model.kind)} noise gates, "
                                 f"but the circuit has {num_noise}.")
            if d < 2:
                raise ValueError("Noise needs a dimension of at least 2.")
            self.kinds = np.ascontiguousarray(noise_model.kind, dtype=np.int64)
            self.modes = np.ascontiguousarray(noise_model.mode, dtype=np.int64)
            self.log_q = np.ascontiguousarray(noise_model.log_q, dtype=np.float64)
            self.cdf_offset = np.ascontiguousarray(noise_model.cdf_offset, dtype=np.int64)
            self.cdf_data = np.ascontiguousarray(noise_model.cdf_data, dtype=np.float64)
            self.cdf_len = d ** 4 if self.cdf_data.shape[0] else 0
            self.table_offset, self.table_size, self.table_cdf, self.table_exponents = _table_arrays(
                noise_model, self.kinds, self.modes, d)
            if (self.kinds == _NOISE_PAULI_MIXED).any():
                self.memo["mixed"] = True
            probs = getattr(noise_model, "table_probs", None)
            if probs is not None:
                probs = np.ascontiguousarray(probs, dtype=np.float64)
                if probs.shape == self.table_cdf.shape:
                    self.memo["table_probs"] = probs
        else:
            self.kinds, self.modes, self.log_q = empty_i, empty_i, empty_f
            self.cdf_offset, self.cdf_data, self.cdf_len = empty_i, empty_f, 0
            self.table_offset, self.table_size, self.table_cdf, self.table_exponents = (
                empty_i, empty_i, empty_f, empty_table)

    def run(self, last: int, records: np.ndarray | None = None) -> np.ndarray:
        """
        Simulates the shots from `position` up to `last` and returns their records, with shape
        (num_records, last - position), into `records` if it is given (int32 or int64).
        `last` must be a multiple of the block size or the plan's number of shots.
        """
        plan = self.plan
        first = self.position
        if not first <= last <= plan.shots or (last != plan.shots and last % self.block):
            raise ValueError(f"Cannot run the frame from shot {first} to shot {last} of {plan.shots} "
                             f"in blocks of {self.block}.")
        if records is None:
            # Records hold values in [0, q) with q < 2**31, so int32 is exact and halves their memory.
            records = np.empty((plan.num_records, last - first), dtype=np.int32)
        if last > first:
            if self.x is None:
                width = min(self.block, plan.shots)
                # Both rows made before either is published: `x` is the one checked.
                z = np.zeros((plan.n_qudits, width), dtype=np.int64)
                self.z = z
                self.x = np.zeros((plan.n_qudits, width), dtype=np.int64)
            chain = self.chain
            if chain is not None:
                chain.run_frame(self, first, last, records)
            else:
                run = _frame_ops if self.mixed else _run_frame_ops
                run(plan.op, plan.qa, plan.qb, plan.pa, plan.pb, plan.zf, 0, plan.op.shape[0],
                    plan.dimension, self.x, self.z, plan.z_live0, self.block, records, first, last,
                    plan.shots, np.zeros((0, 0, 4), dtype=np.int64), self.kinds, self.modes, self.log_q,
                    self.next_hit, self.cdf_offset, self.cdf_data, self.cdf_len, self.table_offset,
                    self.table_size, self.table_cdf, self.table_exponents, self.rng, True)
        self.position = last
        return records


def _run_frame(ir_array: np.ndarray, reference_results: np.ndarray, n_qudits: int, dimension: int,
               extra_shots: int, noise_array: np.ndarray | None, detector_info: DetectorData | None,
               noise_model: NoiseModel | None, records: np.ndarray | None = None,
               plan: _FramePlan | None = None) -> _FrameRun:
    """
    Runs the Pauli frame simulation and evaluates the detectors (see simulate_frame), or only evaluates the detectors if the
    `records` of the shots are there, a row of outcomes for each shot from Program._event_shots. `plan` is what _prepare_frame
    gives, where the caller has it.
    """
    max_rounds = reference_results.shape[1] if reference_results.ndim > 1 else 0
    if plan is None:
        plan = _prepare_frame(ir_array, max_rounds, n_qudits, dimension, extra_shots)
    d, n_qudits, shots = plan.dimension, plan.n_qudits, plan.shots
    op, qa, qb, pa, pb, zf, z_live0 = plan.op, plan.qa, plan.qb, plan.pa, plan.pb, plan.zf, plan.z_live0
    num_ops = op.shape[0]
    noise_ops, record_ops = plan.noise_ops, plan.record_ops
    num_noise = noise_ops.shape[0]
    empty_i = np.zeros(0, dtype=np.int64)
    empty_f = np.zeros(0, dtype=np.float64)
    empty_table = np.zeros((0, 4), dtype=np.int64)
    known = records is not None
    if known:
        records = _shifts(records, reference_results['measurement_value'][plan.record_qudit, plan.record_round], d)
    elif noise_array is None:
        records = _FrameStream(plan, noise_model).run(shots)
    else:
        # Records hold values in [0, q) with q < 2**31, so int32 is exact and halves their memory.
        records = np.empty((plan.num_records, shots), dtype=np.int32)
        # Injected noise: same random draws, in the same order, as the previous sampler.
        if num_noise:
            noise = np.asarray(noise_array)
            if not (np.issubdtype(noise.dtype, np.integer) or noise.dtype == np.bool_):
                raise TypeError(f"noise_array must hold integers, not {noise.dtype}.")
            if noise.ndim != 3:
                raise ValueError(f"noise_array must have shape (num_noise_gates, shots, 4), not {noise.shape}.")
            if noise.shape[0] < num_noise:
                raise IndexError(f"noise_array has {noise.shape[0]} rows, but the circuit has {num_noise} noise gates.")
            needed = 4 if np.any(op[noise_ops] == 18) else 2
            if noise.shape[2] < needed:
                raise IndexError(f"noise_array has {noise.shape[2]} columns, but the noise gates need {needed}.")
            if noise.shape[1] != shots:
                noise = np.broadcast_to(noise, (noise.shape[0], shots, noise.shape[2]))
            noise = np.ascontiguousarray(noise, dtype=np.int64)
        else:
            noise = np.zeros((0, 0, 4), dtype=np.int64)
        rng = np.zeros(4, dtype=np.uint64)
        x = np.zeros((n_qudits, shots), dtype=np.int64)
        z = np.ascontiguousarray(_randint(0, d, size=(n_qudits, shots)), dtype=np.int64)
        start = 0
        for pos in record_ops.tolist():
            _run_frame_ops(op, qa, qb, pa, pb, zf, start, pos + 1, d, x, z, z_live0, shots, records, 0, shots, shots,
                       noise, empty_i, empty_i, empty_f, empty_i, empty_i, empty_f, 0,
                       empty_i, empty_i, empty_f, empty_table, rng, False)
            row = _randint(0, d, size=shots)
            if op[pos] == 15:   # M_X is H_INV, M, then H: the random Z row ends up as -row in X
                x[qa[pos]] = (d - row) % d
            else:
                z[qa[pos]] = row
            start = pos + 1
        _run_frame_ops(op, qa, qb, pa, pb, zf, start, num_ops, d, x, z, z_live0, shots, records, 0, shots, shots,
                   noise, empty_i, empty_i, empty_f, empty_i, empty_i, empty_f, 0,
                   empty_i, empty_i, empty_f, empty_table, rng, False)

    if known and _backend._native() is not None:
        # One compiled loop, as in Program.sample_detectors, whose values these are.
        program = _DetectorProgram(detector_info, plan.measurement_rows, d)
        outs = [np.zeros((shots, width), dtype=np.int64) for width in (program.num_detectors, program.num_observables)]
        program.fill(records, *outs)
        detector_results = DetectorResults(*(np.ascontiguousarray(out.T) for out in outs))
    else:
        detector_results = _evaluate_detectors(plan.gate_ids, records, plan.measurement_rows, detector_info, shots)
    return _FrameRun(records, plan.record_qudit, plan.record_round, detector_results)


_FLOAT_EXACT_BOUND = 1 << 52


@_kernel
def _floor_mod_int64(values, d, out):
    """
    out[i] = values[i] % q with Python's sign rule, for q >= 1, without a hardware division.

    For |v| < 2**52, v and v * (1 / q) are within one rounding of exact, so the float quotient is
    off by at most one and the remainder needs at most one correction by q.  Larger values use
    the integer remainder.
    """
    inv = 1.0 / d
    for i in range(values.shape[0]):
        v = values[i]
        if -_FLOAT_EXACT_BOUND < v < _FLOAT_EXACT_BOUND:
            r = v - np.int64(np.floor(np.float64(v) * inv)) * d
            while r < 0:
                r += d
            while r >= d:
                r -= d
            out[i] = r
        else:
            out[i] = v % d


_INT64 = np.dtype(np.int64)


def _detector_mod(value, d: int):
    """
    Returns value % q, the last step of every compiled detector expression.  In the frame sampler,
    ring expressions are evaluated exactly mod q; other expressions are evaluated with NumPy int64
    arithmetic as before, which is exact as long as their intermediate values stay within int64.

    NumPy's int64 remainder costs a hardware division per entry, which dominates detector
    evaluation in the frame sampler, so plain int64 arrays go through _floor_mod_int64 instead.
    Every other input (Python ints, scalars, other dtypes) uses the % operator itself, so the
    result is the same as `value % d` for any input.
    """
    if (type(value) is np.ndarray and value.dtype == _INT64 and value.ndim > 0
            and type(d) is int and 0 < d < 2 ** 62):
        flat = np.ascontiguousarray(value)
        if flat.ndim > 1:
            flat = flat.reshape(-1)
        out = np.empty(flat.shape[0], dtype=_INT64)
        native = _backend._native()
        if native is None or not flat.flags.writeable:
            _floor_mod_int64(flat, d, out)
        else:
            native.frame_floor_mod(flat, d, out)
        # Detector values are rows, and reshaping costs as much as the remainder for a few shots.
        return out if value.ndim == 1 else out.reshape(value.shape)
    return value % d


def _pow_mod(base, exponent: int, d: int):
    """base ** exponent mod q for |base| < q and exponent >= 1, reducing every product mod q."""
    result = None
    while True:
        if exponent & 1:
            result = base if result is None else _detector_mod(result * base, d)
        exponent >>= 1
        if not exponent:
            return result
        base = _detector_mod(base * base, d)


class _LazyPattern:
    """
    A regular expression compiled at its first use, which then takes the place of this object under
    `name` in this module: the patterns that only some detector sources need are not compiled when
    sdim.program loads.
    """

    __slots__ = ("_name", "_args")

    def __init__(self, name: str, *args):
        self._name = name
        self._args = args

    def __getattr__(self, attribute):
        pattern = re.compile(*self._args)
        globals()[self._name] = pattern
        return getattr(pattern, attribute)


# A measurement record reference in a detector or observable expression: rec indexed by an
# integer literal with an optional sign, written rec[-1], rec[0], rec[+1], rec[ - 1], rec [2], ...
# Brackets that do not index rec (a list literal [5, 7][1], ...) are left as they are.
_RECORD_REFERENCE = _LazyPattern("_RECORD_REFERENCE", r"\brec\s*\[\s*([+-]?)\s*(\d+)\s*\]")
# Any indexing of rec, to catch references that are not integer literals (rec[i], rec[-1 - 1], ...)
_REC_INDEXING = _LazyPattern("_REC_INDEXING", r"\brec\s*\[")


def _resolve_record_references(source: str, num_records: int, name: str) -> tuple[str, list[int]]:
    """
    Resolves the measurement record references of a detector or observable expression.

    Records are the M and M_X outcomes, numbered 0, 1, ... in circuit order over the whole
    program (RESET does not add one).  rec[k] with k >= 0 is record k, and rec[-k] is the k-th
    most recent record before the detector, like Python indexing, so with n records so far
    -n <= k < n is required; anything else raises a ValueError naming the detector.  Only
    indexing of rec is a record reference; other brackets in the expression keep their meaning.

    Returns the expression with every reference rewritten as rec[j], where j is its position in
    the returned list of distinct absolute record indices (in order of first use).  Two
    references to the same record (rec[1] and rec[-1] with 2 records, ...) share one position.
    The compiled detector function is called with the shift rows of those records, in that order.
    """
    for match in _REC_INDEXING.finditer(source):
        if not _RECORD_REFERENCE.match(source, match.start()):
            raise ValueError(f"{name} indexes rec with something other than an integer: {source!r}. "
                             "Write record references as integer literals, like rec[-1] or rec[2].")
    arguments = []
    position = {}

    def resolve(match):
        k = int(match.group(1) + match.group(2))
        if not -num_records <= k < num_records:
            if num_records == 0:
                available = "no measurement (M or M_X) comes before it"
            else:
                available = (f"only {num_records} measurement{'s' if num_records != 1 else ''} (M or M_X) "
                             f"{'come' if num_records != 1 else 'comes'} before it, so the index must be "
                             f"in [{-num_records}, {num_records - 1}]")
            raise ValueError(f"{name} refers to rec[{k}], but {available}.")
        absolute = k + num_records if k < 0 else k
        j = position.get(absolute)
        if j is None:
            j = position[absolute] = len(arguments)
            arguments.append(absolute)
        return f"rec[{j}]"

    return _RECORD_REFERENCE.sub(resolve, source), arguments


# The record templates and compiled detector functions that _build_ir keeps between builds: by
# expression, and by (rewritten expression, dimension).  See _detector_caches.
_DETECTOR_CACHE_LIMIT = 1 << 14
_DETECTOR_CACHES = [None, {}, {}]


def _detector_caches() -> tuple:
    """
    The caches of record templates and of compiled detector functions that _build_ir shares
    between builds.  Each holds at most _DETECTOR_CACHE_LIMIT entries (_build_ir empties one that is
    full before it adds to it), so a stream of distinct expressions cannot grow them without
    bound.  Both are emptied when _record_template or _compile_detector is not the function that
    filled them (a test may replace one).
    """
    makers = (_record_template, _compile_detector)
    owner, templates, functions = _DETECTOR_CACHES
    if owner != makers:
        templates, functions = {}, {}
        _DETECTOR_CACHES[:] = [makers, templates, functions]
    return templates, functions

# The gates that _build_ir must look at one by one: noise, detectors and observables, and MUL.
_IR_SPECIAL_GATES = np.array([17, 18, 19, 20, 22], dtype=np.int64)
_IR_SPECIAL_TABLE = _gate_table(_IR_SPECIAL_GATES.tolist())
_GATE_ID_FIELD = operator.attrgetter("gate_id")
_QUDIT_FIELD = operator.attrgetter("qudit_index")
_TARGET_FIELD = operator.attrgetter("target_index")
_PARAMS_FIELD = operator.attrgetter("params")
_INT_OR_NONE = {int, type(None)}
# The int64 that None becomes in _bulk_ir_fields: {None: _NO_QUDIT}.get(x, x) is x for any int x.
_NO_QUDIT = -(2 ** 62)
_NONE_AS_NO_QUDIT = {None: _NO_QUDIT}.get


_IR_DTYPE = np.dtype([('gate_id', np.int64), ('qudit_index', np.int64), ('target_index', np.int64),
                      ('scalar', np.int64)])


# The sampling form of a pauli_probs table by content: (q, _table_content key) -> PauliTableSampler.
# The form depends on the table's entries and q alone, so the gates of a circuit, and of the
# circuits after it, given tables with the same entries share one.  Only checked tables are kept.
_TABLE_SAMPLERS: dict = {}
_MAX_TABLE_SAMPLERS = 1024


def _sampler_content(table, num_qudits: int):
    """
    The content key of a table for _TABLE_SAMPLERS, which spans builds: (num_qudits, its items) for
    a dict of tuple keys whose entries are exact ints or strs and float values, the stored form (see
    sdim.pauli_channel), else (num_qudits, each item as its key's type and value, the types of a
    tuple key's entries, its value's type and repr), or None.  Two dicts with equal keys of either
    kind have the same sampling form, or are both refused: the entry types tell (True, 0), which
    pauli_table_sampler refuses, from (1, 0).  In the stored form floats are equal but for 0.0 and
    -0.0, which a table never applies (pauli_table_sampler leaves out zero entries).  Keys of the
    two kinds never compare equal (their items are pairs and quintuples).
    """
    if type(table) is not dict:
        return None
    items = tuple(table.items())
    for key, value in items:
        if type(value) is not float or type(key) is not tuple:
            break
        for entry in key:
            if type(entry) is not int and type(entry) is not str:
                break
        else:
            continue
        break
    else:
        return num_qudits, items
    try:
        content = (num_qudits, tuple((type(k), k, tuple(map(type, k)) if type(k) is tuple else None, type(v), repr(v))
                                     for k, v in items))
        hash(content)
    except Exception as caught:
        if raised_by_signal_handler(caught):
            raise
        return None
    return content


def _cached_table_sampler(table, dimension: int, num_qudits: int, name: str):
    """`pauli_table_sampler(table, dimension, num_qudits, name)`, kept in _TABLE_SAMPLERS for a plain dict."""
    content = _sampler_content(table, num_qudits)
    key = None if content is None else (dimension, content)
    if key is not None:
        sampler = _TABLE_SAMPLERS.get(key)
        if sampler is not None:
            return sampler
    sampler = pauli_table_sampler(table, dimension, num_qudits, name)
    if key is not None:
        if len(_TABLE_SAMPLERS) >= _MAX_TABLE_SAMPLERS:
            _TABLE_SAMPLERS.clear()
        _TABLE_SAMPLERS[key] = sampler
    return sampler


class _TableRows:
    """
    The `table_row` of sdim._native's store_ir for a build with lazy noise at q = `dimension`:
    table_row(table, num_qudits) gives the noise row of an N1 (1) or N2 (2) gate with that
    pauli_probs table, (kind, mode, log_q, table offset, table size), as _build_ir's lazy
    _pauli_table_noise makes it.  The tables go in the NoiseModel's table arrays (see `arrays`) in
    the order _build_ir puts them: each distinct content once, at its first gate.  A table that
    pauli_table_sampler refuses gives None, which sends the build to Python, where it raises its
    error in its order.
    """

    __slots__ = ("dimension", "offsets", "cdf_parts", "exponent_parts", "prob_parts", "entries", "rows", "sampler_rows")

    def __init__(self, dimension: int):
        self.dimension = dimension
        self.offsets = {}           # (num_qudits, sampler key) -> offset in the table arrays
        self.cdf_parts = []
        self.exponent_parts = []
        self.prob_parts = []
        self.entries = 0
        self.rows = {}              # (id(table), num_qudits) -> (table, row), the table held for its id
        self.sampler_rows = {}      # id(sampler) -> (sampler, row): the tables of equal content share it

    def __call__(self, table, num_qudits: int):
        seen = self.rows.get((id(table), num_qudits))
        if seen is not None:
            return seen[1]
        try:
            sampler = _cached_table_sampler(table, self.dimension, num_qudits,
                                            "N1 pauli_probs" if num_qudits == 1 else "N2 pauli_probs")
        except Exception as caught:
            if raised_by_signal_handler(caught):
                raise
            return None
        if sampler.mixed:
            return None                     # the Python build takes it
        known = self.sampler_rows.get(id(sampler))
        if known is not None:
            self.rows[(id(table), num_qudits)] = (table, known[1])
            return known[1]
        content = (sampler.num_qudits, sampler.key)
        offset = self.offsets.get(content)
        if offset is None:
            offset = self.offsets[content] = self.entries
            exponents = np.zeros((len(sampler), 4), dtype=np.int64)
            exponents[:, :sampler.exponents.shape[1]] = sampler.exponents
            self.cdf_parts.append(sampler.conditional)
            self.exponent_parts.append(exponents)
            self.prob_parts.append(sampler.probabilities)
            self.entries += len(sampler)
        mode, log_q = _event_probability_mode(sampler.total)
        row = (_NOISE_PAULI_CLASS if sampler.uniform else _NOISE_PAULI_TABLE, mode, float(log_q), offset, len(sampler))
        self.rows[(id(table), num_qudits)] = (table, row)
        self.sampler_rows[id(sampler)] = (sampler, row)
        return row

    def arrays(self) -> tuple:
        """The NoiseModel's (table_cdf, table_exponents) of the tables met so far."""
        if not self.cdf_parts:
            return np.zeros(0, dtype=np.float64), np.zeros((0, 4), dtype=np.int64)
        if len(self.cdf_parts) == 1:
            return self.cdf_parts[0].copy(), self.exponent_parts[0].copy()
        return np.concatenate(self.cdf_parts), np.concatenate(self.exponent_parts)

    def probabilities(self) -> np.ndarray:
        """The NoiseModel's table_probs of the tables met so far (as _build_ir makes them)."""
        if not self.prob_parts:
            return np.zeros(0, dtype=np.float64)
        if len(self.prob_parts) == 1:
            return self.prob_parts[0].copy()
        return np.concatenate(self.prob_parts)


_STOCK_TABLE_ROW = _TableRows.__call__


def _can_reuse_table_rows(table_row) -> bool:
    """Only the original reader promises equal rows for equal stored tables within a build."""
    return type(table_row) is _TableRows and _TableRows.__call__ is _STOCK_TABLE_ROW


def _store_ir(circuit, num_qudits: int, dimension, table_row=None):
    """
    sdim._native's store_ir of a circuit held as a store, with the store last, or None where the
    Python build of Program._build_ir takes it (no extension, no store or no arrays, or anything
    store_ir leaves to it).  With `table_row` (a _TableRows), pauli_probs noise gates go in too, and
    the table offset and size of each noise row come before the store.
    """
    from ._backend import _native, compile_operations, is_store
    native = _native()
    if native is None:
        return None
    operations = compile_operations(circuit)
    if not is_store(operations):
        return None
    arrays = operations.block_arrays(False)
    if arrays is None or type(dimension) is not int or type(num_qudits) is not int:
        return None
    ends, gate_ids, kinds, params, _, qudits, targets, _ = arrays
    result = native.store_ir(ends, gate_ids, kinds, params, qudits, targets, num_qudits, dimension,
                             _event_probability_mode, table_row, _can_reuse_table_rows(table_row))
    return None if result is None else (*result, operations)


def _add_detector_entry(instruction, seen_measurements: int, num_detectors: int, num_observables: int,
                        record_templates: dict, compiled_detectors: dict, dimension: int, detector_data: list,
                        detector_list: list) -> None:
    """
    Program._build_ir's entry of one DETECTOR or LOGICAL_OBSERVABLE after `seen_measurements`
    measurements and num_detectors detectors and num_observables observables: appended to
    detector_data and its compiled function to detector_list, with the caches of the build.
    """
    if 'expr' not in instruction.params:
        raise ValueError("No detector provided.")
    is_logical = instruction.gate_id == 20
    label = instruction.params['label'] if 'label' in instruction.params else ''
    # TODO: Sanitize input; the expression is evaluated as Python code.
    expression = str(instruction.params['expr'])
    template = record_templates.get(expression, False)
    if template is False:
        template = _record_template(expression)
        if template is not None:
            template = (template[0], tuple(template[1]), template[2], template[3])
        if len(record_templates) >= _DETECTOR_CACHE_LIMIT:
            record_templates.clear()        # the cap holds inside a build too
        record_templates[expression] = template
    if template is not None and seen_measurements >= template[2]:
        # The usual case: a repeated expression is parsed and compiled once.
        source, arguments, needed, shift = template
        if shift:
            arguments = [a + seen_measurements - needed for a in arguments]
        else:
            arguments = list(arguments)
    else:
        name = _detector_name(instruction, num_observables if is_logical else num_detectors)
        source, arguments = _resolve_record_references(expression, seen_measurements, name)
    function = compiled_detectors.get((source, dimension))
    if function is None:
        function = _compile_detector(source, dimension)
        if len(compiled_detectors) >= _DETECTOR_CACHE_LIMIT:
            compiled_detectors.clear()
        compiled_detectors[(source, dimension)] = function
    # Store the compiled function, and the detector data that points to it
    detector_data.append((len(detector_list), label, arguments, is_logical))
    detector_list.append(function)


def _fill_detector_caches(arrays, detector_at: np.ndarray, detector_seen: np.ndarray, record_templates: dict,
                          compiled_detectors: dict, dimension) -> bool:
    """
    Puts in the caches of _detector_caches the record template and compiled function of each
    detector and observable at detector_at of a store (its block arrays) that _add_detector_entry
    would make, in order, as it makes them, so that sdim._native's store_frame_detectors then takes
    every one in its usual case.  Stops at the first that _add_detector_entry would take otherwise or
    raise at, which it leaves to that loop, and then returns False.
    """
    ends, params = arrays[0], arrays[3]
    for block, seen in zip(np.searchsorted(ends, detector_at, side="right").tolist(), detector_seen.tolist()):
        block_params = params[block] if block < len(params) else None
        if type(block_params) is not dict:
            return False
        expression = block_params.get('expr')
        if type(expression) is not str:
            return False
        template = record_templates.get(expression, False)
        if template is False:
            template = _record_template(expression)
            if template is not None:
                template = (template[0], tuple(template[1]), template[2], template[3])
            if len(record_templates) >= _DETECTOR_CACHE_LIMIT:
                record_templates.clear()
            record_templates[expression] = template
        if template is None or seen < template[2]:
            return False
        key = (template[0], dimension)
        if compiled_detectors.get(key) is None:
            try:
                function = _compile_detector(template[0], dimension)
            except Exception as caught:
                if raised_by_signal_handler(caught):
                    raise
                return False
            if len(compiled_detectors) >= _DETECTOR_CACHE_LIMIT:
                compiled_detectors.clear()
            compiled_detectors[key] = function
    return True


def _sum_rows(operations, detector_at: np.ndarray, detector_seen: np.ndarray, compiled_detectors: dict,
              dimension: int, rows: np.ndarray):
    """
    _linear_sums of the detectors and observables at detector_at that the store holds as numbers (the sums
    of a text), or None for others.  No text is made or parsed for each of them.
    """
    if not (hasattr(native := _backend._native(), "store_sums") and dimension < 2 ** 31):
        return None

    def read():
        if not (operations.folded or operations.pending or operations.odd):
            return native.store_sums(operations, detector_at, detector_seen)
    sums = operations.held(read)
    return None if sums is None else _linear_sums(sums, compiled_detectors, dimension, rows)


def _sum_of(params: dict):
    """
    The one text of a detector's params as (source, records) for sdim._native's loop_reference_prep: the
    source that _record_template makes of it, and its records, those that count back from the detector
    below 0.  None for other params and texts.
    """
    if len(params) != 1 or type(expression := params.get('expr')) is not str:
        return None
    template = _record_template(expression)
    if template is None:
        return None
    source, arguments, needed, shift = template
    return source, tuple([a - needed for a in arguments] if shift else arguments)


def _linear_sums(sums, compiled_detectors: dict, dimension: int, rows: np.ndarray):
    """
    The detector data of _store_detectors with lazy entries, for sdim._native's store_sums: (the kinds of
    sum, the kind of each detector, offsets, records, logical).  A kind is the source that _record_template
    makes of the text of such a detector, or the coefficients that it has there.  None for a sum that is
    not linear, or has a constant or a coefficient that is 0 mod q.
    """
    kinds, kind_of, offsets, records, logical = sums
    functions, widths, reduced = [], [], []
    for source in kinds:
        if type(source) is tuple:
            source = " + ".join([f"rec[{j}]" if c == 1 else f"{c}*rec[{j}]" for j, c in enumerate(source)])
        function = compiled_detectors.get((source, dimension))
        if function is None:
            try:
                function = _compile_detector(source, dimension)
            except Exception as caught:
                if raised_by_signal_handler(caught):
                    raise
                return None
            if len(compiled_detectors) >= _DETECTOR_CACHE_LIMIT:
                compiled_detectors.clear()
            compiled_detectors[(source, dimension)] = function
        form = _cached_linear_form(source, dimension)
        if form is None or form[0] != 0 or list(form[1]) != list(range(len(form[1]))):
            return None
        functions.append(function)
        widths.append(len(form[1]))
        reduced += form[1].values()
    # None for a record without a row, and for a coefficient that is 0 mod q.
    linear = _backend._native().sum_rows(kind_of, offsets, records, logical, np.array(widths, dtype=np.int64),
                                         np.array(reduced, dtype=np.int64), rows)
    if linear is None:
        return None
    function_of = functions * kind_of.shape[0] if len(functions) == 1 else (
        list(map(functions.__getitem__, kind_of.tolist())))
    entries = _PendingEntries((_sum_entries, offsets, records, [""] * logical.shape[0], logical))
    observables = int(np.count_nonzero(logical))
    return entries, function_of, None, [], logical.shape[0] - observables, observables, linear


def _store_detectors(operations, detector_at: np.ndarray, detector_seen: np.ndarray, dimension: int,
                     frame=None, lazy: bool = False):
    """
    The DetectorData of Program._build_ir for the detectors and observables at detector_at of a
    store (store_ir's positions, with the measurements before each), in a batch or one by one.
    With `frame`, (dimension, measurement rows) of a frame plan, sdim._native also gives the
    linear rows of _DetectorProgram on them where it takes every detector (else None), last.
    With `lazy`, the detector data of a native batch may be a _PendingEntries for
    DetectorData to make when read. A frame of resolved sums can build its linear
    rows directly, retaining the record indices and labels for those entries.
    """
    record_templates, compiled_detectors = _detector_caches()
    if frame is not None and detector_at.shape[0]:
        native = _backend._native()
        if detector_at.shape[0] >= 32 and lazy and type(dimension) is int and dimension == frame[0]:
            sums = _sum_rows(operations, detector_at, detector_seen, compiled_detectors, dimension, frame[1])
            if sums is not None:
                return sums
        arrays = operations.block_arrays()
        # A difference is a sum only at q=2. Avoid a speculative second scan for
        # nonbinary checks and for short batches where the checks cost more than they save.
        if (detector_at.shape[0] >= 32 and lazy and type(dimension) is int and dimension == frame[0] == 2
                and arrays is not None and hasattr(native, "frame_sum_rows")):
            sums = native.frame_sum_rows(arrays[0], arrays[1], arrays[3], detector_at, detector_seen,
                                         record_templates, compiled_detectors, _LINEAR_FORMS, dimension, frame[1])
            if sums is not None:
                functions, offsets, arguments, labels, logical, count, linear = sums
                entries = _PendingEntries((_sum_entries, offsets, arguments, labels, logical))
                return entries, functions, None, [], logical.size - count, count, linear
        if native is not None and arrays is not None and detector_at.shape[0] < _BATCH_MIN_DETECTORS:
            out = native.store_frame_detectors(arrays[0], arrays[1], arrays[3], detector_at, detector_seen,
                                               record_templates, compiled_detectors, dimension, frame[0],
                                               frame[1], _cached_linear_form)
            if out is None and _fill_detector_caches(arrays, detector_at, detector_seen, record_templates,
                                                     compiled_detectors, dimension):
                out = native.store_frame_detectors(arrays[0], arrays[1], arrays[3], detector_at, detector_seen,
                                                   record_templates, compiled_detectors, dimension, frame[0],
                                                   frame[1], _cached_linear_form)
            if out is not None:
                detector_data, detector_list, num_detector_events, num_logical_operators, linear = out
                return detector_data, detector_list, None, [], num_detector_events, num_logical_operators, linear
    detector_data = []
    detector_list = []
    detector_groups = []
    detector_logical = []
    num_detector_events = num_logical_operators = 0
    batch = None
    if detector_at.shape[0] >= _BATCH_MIN_DETECTORS:
        ends, gate_ids = operations.block_arrays()[:2]
        # Read both params and gate ids by block, without expanding every gate. Normally each
        # detector occupies one block; for empty or multi-operation blocks use the exact mapping.
        blocks = np.flatnonzero((gate_ids == 19) | (gate_ids == 20))
        if blocks.size != detector_at.size or not same_array(ends[blocks], detector_at + 1):
            blocks = np.searchsorted(ends, detector_at, side="right")
        batch = _detector_batch(operations, detector_at, gate_ids, detector_seen, record_templates,
                                compiled_detectors, dimension, 0, lazy, blocks)
    if batch is None:
        if detector_at.shape[0]:
            detector_groups = None
        arrays = operations.block_arrays()
        gate_ids, params = arrays[1].tolist(), arrays[3]
        for block, position, seen in zip(np.searchsorted(arrays[0], detector_at, side="right").tolist(),
                                         detector_at.tolist(), detector_seen.tolist()):
            # The usual case in place: a dict of params with a str expression whose template and
            # function are cached and whose references are in range.  Else _add_detector_entry
            # on the instruction, which reads the same dict (and the same objects) in its order.
            gate_id, block_params = gate_ids[block], params[block]
            template = function = None
            if type(block_params) is dict and type(block_params.get('expr')) is str:
                template = record_templates.get(block_params['expr'])
                if template is not None and seen >= template[2]:
                    function = compiled_detectors.get((template[0], dimension))
            if function is None:
                _add_detector_entry(operations.heads_at((position,))[0], seen, num_detector_events,
                                    num_logical_operators, record_templates, compiled_detectors, dimension,
                                    detector_data, detector_list)
            else:
                _, arguments, needed, shift = template
                if shift:
                    arguments = [a + seen - needed for a in arguments]
                else:
                    arguments = list(arguments)
                detector_data.append((len(detector_list), block_params.get('label', ''), arguments, gate_id == 20))
                detector_list.append(function)
            if gate_id == 19:
                num_detector_events += 1
            else:
                num_logical_operators += 1
    else:
        entries, functions, groups, logical = batch
        if type(entries) is _PendingEntries:
            detector_data = entries
        else:
            detector_data.extend(entries)
        detector_list.extend(functions)
        detector_groups.extend(groups)
        detector_logical.append(logical)
        num_logical_operators = int(np.count_nonzero(logical))
        num_detector_events = logical.shape[0] - num_logical_operators
    return (detector_data, detector_list, detector_groups, detector_logical, num_detector_events,
            num_logical_operators, None)


def _store_build_ir(circuit, num_qudits: int, dimension, lazy_noise: bool, extra_shots: int, fast=None,
                    frame=None, ir=True, lazy_entries=False, tables=None, detectors=None, noise=True):
    """
    Program._build_ir of one circuit held as a store, with lazy noise or without noise gates (the
    DEM's circuit without its noise gates): sdim._native builds the IR and the noise rows from the
    store's arrays (`fast`, from _store_ir, is made here when not given), and only the detectors go
    through Python.  None where the Python build takes the circuit.  `frame`, (dimension,
    measurement rows) of the frame plan of the IR, lets sdim._native make the linear rows of
    _DetectorProgram there too (see _store_detectors), which the detector data keeps for it.  With
    ir false, the IR array (the first item) is None: for a caller that does not read it.  With
    lazy_entries, the entries of the detector data of a native batch are made when first read (see
    _DetectorEntries): for a caller that may not read them.  `tables` is the _TableRows that made
    `fast` with its table columns; with lazy noise and no `fast`, one is made here.  `detectors` is
    what _store_detectors would give, where the caller has it.  With `noise` false, the NoiseModel is
    None: for a caller whose noise is drawn elsewhere.
    """
    if fast is None:
        if lazy_noise and type(dimension) is int:
            tables = _TableRows(dimension)
        fast = _store_ir(circuit, num_qudits, dimension, tables)
        if fast is None:
            return None
    if not lazy_noise and fast[1].shape[0]:
        return None         # noise to sample here
    ir_rows, noise_kind, noise_mode, noise_log_q, detector_at, detector_seen, seen_measurements = fast[:7]
    operations = fast[-1]
    if detectors is None:
        detectors = _store_detectors(operations, detector_at, detector_seen, dimension, frame, lazy_entries)
    (detector_data, detector_list, detector_groups, detector_logical, num_detector_events,
     num_logical_operators, linear) = detectors
    detection_info = DetectorData(
        detector_data=detector_data,
        detector_functions=detector_list,
        total_measurements=seen_measurements,
        num_detector_events=num_detector_events,
        num_logical_operators=num_logical_operators
    )
    if detector_groups is not None:
        detection_info._groups = (detector_groups, np.concatenate(detector_logical) if detector_logical
                                  else np.zeros(0, dtype=np.bool_))
    if linear is not None:
        detection_info._linear = (frame[1], frame[0], linear)
    ir_array = ir_rows.view(_IR_DTYPE).reshape(-1) if ir else None
    if not lazy_noise:
        return ir_array, np.empty((1, extra_shots, 2), dtype=np.int64), detection_info
    if not noise:
        return ir_array, None, detection_info, None
    count = noise_kind.shape[0]
    native = _backend._native()
    supplied = len(fast) == 10 and tables is not None
    make_defaults = getattr(native, "noise_defaults_with_columns" if supplied else "noise_defaults", None)
    defaults = None if make_defaults is None else make_defaults(count)
    if defaults is not None:
        cdf_offset, cdf_data, table_offset, table_size, table_cdf, table_exponents = defaults
    else:
        cdf_offset = np.empty(count, dtype=np.int64)
        cdf_offset.fill(-1)
        cdf_data = np.zeros(0, dtype=np.float64)
        if not supplied:
            table_offset = cdf_offset.copy()
            table_size = np.zeros(count, dtype=np.int64)
        table_cdf, table_exponents = np.zeros(0, dtype=np.float64), np.zeros((0, 4), dtype=np.int64)
    table_probs = np.zeros(0, dtype=np.float64)
    if supplied:
        # The rows of the pauli_probs gates point into the tables that `tables` gathered: offset 0 and
        # size 0 for an empty table, as the Python build gives (and -1 and 0 off the tables).
        table_offset, table_size = fast[7], fast[8]
        if tables.entries:
            table_cdf, table_exponents = tables.arrays()
            table_probs = tables.probabilities()
    noise_model = NoiseModel(
        kind=noise_kind,
        mode=noise_mode,
        log_q=noise_log_q,
        cdf_offset=cdf_offset,
        cdf_data=cdf_data,
        table_offset=table_offset,
        table_size=table_size,
        table_cdf=table_cdf,
        table_exponents=table_exponents,
        table_probs=table_probs,
    )
    return ir_array, None, detection_info, noise_model


def _bulk_ir_fields(operations, num_qudits: int):
    """
    The gate ids and the IR qudit and target indices of `operations` as int64 arrays, or None.

    The indices follow the rule of Program._build_ir: None becomes -1, a negative index from
    -num_qudits on becomes the qudit it counts back to, and any other index stays as it is.
    Returns None unless every gate id is a Python int and every index a Python int or None, all
    of them in int64.  The caller then takes its loop, which keeps its own handling of anything
    else.  Every pass runs in C, and with sdim._native all three fields come in one pass.
    """
    from ._backend import instruction_fields
    native = instruction_fields(operations)
    if native is not None:
        gid, x_q, x_t, none_q, none_t = native
        if (x_q == _NO_QUDIT).any() or (x_t == _NO_QUDIT).any():
            return None                 # as below, where that value stands for None
        for x, none in ((x_q, none_q), (x_t, none_t)):
            back = (x < 0) & (x >= -num_qudits)
            x[back] += num_qudits
            x[none] = -1
        return gid, x_q, x_t
    gate_ids = list(map(_GATE_ID_FIELD, operations))
    qudits = list(map(_QUDIT_FIELD, operations))
    targets = list(map(_TARGET_FIELD, operations))
    if not (set(map(type, gate_ids)) <= {int} and set(map(type, qudits)) <= _INT_OR_NONE
            and set(map(type, targets)) <= _INT_OR_NONE):
        return None
    count = len(gate_ids)
    try:
        gid = np.fromiter(gate_ids, dtype=np.int64, count=count)
        fields = []
        for values in (qudits, targets):
            # None becomes _NO_QUDIT on the way into int64.  An index equal to _NO_QUDIT itself
            # would be taken for None, which the count of None shows.
            x = np.fromiter(map(_NONE_AS_NO_QUDIT, values, values), dtype=np.int64, count=count)
            none = x == _NO_QUDIT
            if int(np.count_nonzero(none)) != values.count(None):
                return None
            back = (x < 0) & (x >= -num_qudits)
            x[back] += num_qudits
            x[none] = -1
            fields.append(x)
    except OverflowError:
        return None
    return gid, fields[0], fields[1]


# Gates that _build_ir does more for than append them to the IR (besides the measurements).
_IR_BUILD_GATES = frozenset((17, 18, 19, 20))
_NOISE_N1_KIND = {'d': _NOISE_N1_D, 'f': _NOISE_N1_F, 'p': _NOISE_N1_P}


def _record_template(source: str):
    """
    What `_resolve_record_references` makes of `source` at any number of records, or None.

    When every record reference of `source` is an integer literal and all of them have the same
    sign, the rewritten expression does not depend on the number of records n, and the record
    indices only shift with n: rec[-k] is record n - k, rec[k] is record k.  Returns (rewritten
    source, the indices at `needed` records, needed, shift), `needed` being the fewest records
    for which every reference is in range and `shift` 1 for negative references (the indices
    move with n) or 0.  For n >= needed records, `_resolve_record_references(source, n, name)`
    returns (rewritten source, [i + shift * (n - needed) for each index i]).  For other sources
    (a non-literal index, mixed signs, no reference) it returns None.
    """
    # The text between the references, then (sign, digits) of each reference and the text after it.
    # Every indexing of rec starts a reference exactly when there are as many of each: a reference
    # starts with an indexing of rec and ends before the next one.
    parts = _RECORD_REFERENCE.split(source)
    count = len(parts) // 3
    if not count or len(_REC_INDEXING.findall(source)) != count:
        return None
    ks = [int(parts[3 * i + 1] + parts[3 * i + 2]) for i in range(count)]
    negative = ks[0] < 0
    for k in ks:
        if (k < 0) != negative:
            return None
    needed = max(-k if k < 0 else k + 1 for k in ks)
    # What _resolve_record_references(source, needed, "") returns: every reference is in range at
    # `needed` records, and each one becomes rec[j], j the place of its record in order of first use.
    arguments = []
    position = {}
    pieces = [parts[0]]
    for i, k in enumerate(ks):
        absolute = k + needed if k < 0 else k
        j = position.get(absolute)
        if j is None:
            j = position[absolute] = len(arguments)
            arguments.append(absolute)
        pieces.append(f"rec[{j}]")
        pieces.append(parts[3 * i + 3])
    return "".join(pieces), arguments, needed, int(negative)


# The function above, to see whether a test or a subclass put another one in its place.
_STOCK_RECORD_TEMPLATE = _record_template


@functools.lru_cache(maxsize=4096)
def _records_needed(source: str) -> int | None:
    """
    The fewest measurement records before a detector with this expression for all of its record
    references to be in range (rec[k] needs k + 1 for k >= 0, and -k for k < 0), or None when
    it indexes rec with something other than an integer literal.
    """
    native = _backend._native()
    if native is not None:
        needed = native.relative_records_needed(source)
        if needed >= 0:
            return needed
    needed = 0
    for match in _REC_INDEXING.finditer(source):
        reference = _RECORD_REFERENCE.match(source, match.start())
        if reference is None:
            return None
        k = int(reference.group(1) + reference.group(2))
        needed = max(needed, -k if k < 0 else k + 1)
    return needed


# _records_needed of the expressions seen, a pure function of the string.  Entries are only added
# (one dict store each, atomic under the GIL) and the dict is replaced once it grows large.
_RECORDS_NEEDED = {}


def _records_needed_cached(source: str) -> int | None:
    """_records_needed(source), remembered for str sources."""
    global _RECORDS_NEEDED
    cache = _RECORDS_NEEDED
    needed = cache.get(source, -1)
    if needed == -1:
        needed = _records_needed(source)
        if type(source) is str:
            if len(cache) >= 4096:
                cache = _RECORDS_NEEDED = {}
            cache[source] = needed
    return needed


_STOCK_NEEDED_CACHED = _records_needed_cached
# From this many distinct expressions, _check_record_references has sdim._native read them in one call.
_BATCH_MIN_EXPRESSIONS = 64


def _detector_name(instruction: CircuitInstruction, index: int) -> str:
    """
    How errors name a DETECTOR or LOGICAL_OBSERVABLE: by its index among the detectors (or among
    the observables), followed by its label unless the label is empty, as in DETECTOR 3 or
    DETECTOR 6 (label 'parity').  A label such as 5 then cannot be mistaken for an index.
    """
    label = instruction.params.get('label', '')
    if isinstance(label, str) and label == '':
        return f"{instruction.name} {index}"
    return f"{instruction.name} {index} (label {label!r})"


_NOISE_COLUMN_TYPES = (np.int64, np.int64, np.float64, np.int64, np.int64, np.int64)


def _noise_columns(segments: list) -> list:
    """
    The six columns (kind, mode, log_q, cdf offset, table offset, table size) of the noise rows of
    Program._build_ir, from its segments: lists of rows, and (rows, keys) for rows[key] per key.
    """
    columns = []
    for segment in segments:
        if type(segment) is list:
            columns.append([np.array(column, dtype=kind) for column, kind in zip(zip(*segment), _NOISE_COLUMN_TYPES)])
        else:
            rows, keys = segment
            columns.append([np.array(column, dtype=kind)[keys] for column, kind in zip(zip(*rows), _NOISE_COLUMN_TYPES)])
    if not columns:
        return [np.array((), dtype=kind) for kind in _NOISE_COLUMN_TYPES]
    if len(columns) == 1:
        return columns[0]
    return [np.concatenate(parts) for parts in zip(*columns)]


def _noise_gate_count(circuit) -> int:
    """The number of N1 and N2 gates of a circuit."""
    from ._backend import compile_operations, is_store, shared_fields
    operations = compile_operations(circuit)
    if is_store(operations):
        ends, gate_ids, _, _, _, _, _, _ = operations.block_arrays()
        counts = np.diff(ends, prepend=0)
        return int(counts[(gate_ids == 17) | (gate_ids == 18)].sum())
    fields = shared_fields(operations)
    if fields is not None:
        return int(np.count_nonzero((fields[0] == 17) | (fields[0] == 18)))
    return sum(1 for instruction in operations if instruction.gate_id in (17, 18))


def _params_ids(operations: list, positions: np.ndarray) -> np.ndarray:
    """id(operations[i].params) for each i of `positions`, as uint64 (in one pass with sdim._native)."""
    from ._backend import _native, is_store
    if is_store(operations):
        ends, _, _, params, _, _, _, _ = operations.block_arrays()
        block_ids = np.fromiter(map(id, params), dtype=np.uint64, count=len(params))
        return block_ids[np.searchsorted(ends, positions, side="right")]
    native = _native()
    ids = np.empty(positions.shape[0], dtype=np.uint64)
    if native is not None and native.attribute_ids(operations, positions, "params", ids):
        return ids
    gates = operator.itemgetter(*positions.tolist())(operations)
    if positions.shape[0] == 1:
        gates = (gates,)
    return np.fromiter(map(id, map(_PARAMS_FIELD, gates)), dtype=np.uint64, count=positions.shape[0])


def _detector_expressions(operations: list, positions: np.ndarray, labels: bool, blocks=None):
    """
    sdim._native's `detector_expressions` of the detectors at `positions`: (expression index of
    each as int64, distinct expressions in order of first use, labels or None), or None when the
    extension is not there or the Python code must read them (see the function).
    """
    from ._backend import _native, is_store
    native = _native()
    if native is None or not positions.shape[0]:
        return None
    expression_of = np.empty(positions.shape[0], dtype=np.int64)
    if is_store(operations):
        arrays = operations.block_arrays()
        if arrays is None:
            out = native.params_expressions(operations.params_at(positions), expression_of, labels)
        else:
            if blocks is None:
                blocks = np.searchsorted(arrays[0], positions, side="right")
            out = native.params_expressions_at(arrays[3], np.ascontiguousarray(blocks, dtype=np.int64),
                                               expression_of, labels)
    else:
        out = native.detector_expressions(operations, np.ascontiguousarray(positions, dtype=np.int64),
                                          expression_of, labels)
    if out is None:
        return None
    return expression_of, out[0], out[1]


def _detector_batch(operations: list, positions: np.ndarray, gate_ids: np.ndarray, seen: np.ndarray,
                    record_templates: dict, compiled_detectors: dict, dimension: int, base: int,
                    lazy: bool = False, blocks=None):
    """
    The detector_data entries of Program._build_ir for the DETECTOR and LOGICAL_OBSERVABLE
    instructions at `positions` of `operations`, `seen` being the number of records before each,
    when each has a dict of params with an expression of a record template (see _record_template)
    whose references are all in range: then the entries are those of _build_ir's loop, with the
    same functions and the same caches.  Else None, and the loop takes them one by one, raising
    its errors in its order (this raises nothing). With `blocks`, the corresponding store block
    for each detector, `gate_ids` is indexed by block rather than by operation.

    Returns:
        tuple: The entries (base + k, label, arguments, is_logical), the function of
            each, the groups (function, positions among these detectors, (detectors, arguments)
            int64 array) of the detectors of each function, and whether each is an observable.
            With `lazy`, the entries sdim._native makes are a _PendingEntries that makes them.
    """
    native = _detector_expressions(operations, positions, True, blocks)
    if native is not None:
        expression_of, expression_ids, labels = native
        params = None
    else:
        instructions = [operations[i] for i in positions.tolist()]
        params = list(map(_PARAMS_FIELD, instructions))
        if set(map(type, params)) != {dict}:
            return None
        try:
            expressions = [str(p['expr']) for p in params]
        except Exception as caught:
            if raised_by_signal_handler(caught):
                raise
            return None
        # Per distinct expression, in order of first use: its template's parts, and an index for
        # the function (the rewritten source) it shares with other expressions.
        expression_ids = {}
        expression_of = [expression_ids.setdefault(expression, len(expression_ids)) for expression in expressions]
    # sdim._native makes the same columns, and the same cache entries, for the plain forms (sums of
    # rec[k] with literal indices) in one call.
    columns = None
    native_module = _backend._native()
    if native_module is not None and _record_template is _STOCK_RECORD_TEMPLATE:
        columns = native_module.plain_record_templates(
            expression_ids if type(expression_ids) is list else list(expression_ids), record_templates,
            _DETECTOR_CACHE_LIMIT)
    if columns is not None:
        sources, source_of, needs, shifts, counts, arguments = columns
    else:
        source_ids = {}
        source_of, needs, shifts, argument_lists, sources = [], [], [], [], []
        for expression in expression_ids:
            template = record_templates.get(expression, False)
            if template is False:
                try:
                    template = _record_template(expression)
                except Exception as caught:
                    if raised_by_signal_handler(caught):
                        raise
                    return None
                if template is not None:
                    template = (template[0], tuple(template[1]), template[2], template[3])
                if len(record_templates) >= _DETECTOR_CACHE_LIMIT:
                    record_templates.clear()
                record_templates[expression] = template
            if template is None:
                return None
            source, arguments, needed, shift = template
            source_id = source_ids.get(source)
            if source_id is None:
                source_id = source_ids[source] = len(sources)
                sources.append((source, len(arguments)))
            source_of.append(source_id)
            needs.append(needed)
            shifts.append(shift)
            argument_lists.append(arguments)
        if max(needs) > _INT64_MAX:
            return None
        counts = np.fromiter(map(len, argument_lists), dtype=np.int64, count=len(argument_lists))
        arguments = np.fromiter(chain.from_iterable(argument_lists), dtype=np.int64, count=int(counts.sum()))
    expression_of = np.array(expression_of, dtype=np.int64)
    needed = np.array(needs, dtype=np.int64)[expression_of]
    if bool((seen < needed).any()):
        return None
    source_functions = []
    for source, _ in sources:
        function = compiled_detectors.get((source, dimension))
        if function is None:
            try:
                function = _compile_detector(source, dimension)
            except Exception as caught:
                if raised_by_signal_handler(caught):
                    raise
                return None
            if len(compiled_detectors) >= _DETECTOR_CACHE_LIMIT:
                compiled_detectors.clear()
            compiled_detectors[(source, dimension)] = function
        source_functions.append(function)
    # Each expression's arguments at `needed` records, padded to one width, and each detector's
    # shift from there: rec[-k] moves with the records before the detector, rec[k] does not.
    # The mask holds the first len(arguments) places of each row, in the order of the chain.
    width = int(counts.max())
    padded = np.zeros((counts.shape[0], width), dtype=np.int64)
    padded[np.arange(width) < counts[:, None]] = arguments
    offsets = np.array(shifts, dtype=np.int64)[expression_of] * (seen - needed)
    source_of = np.array(source_of, dtype=np.int64)[expression_of]
    groups = []
    if len(sources) == 1:
        full = padded[expression_of, :sources[0][1]] + offsets[:, None]
        groups.append((source_functions[0], np.arange(expression_of.shape[0], dtype=np.int64), full))
        lengths = None
    else:
        # Each group at its own width: padding every detector to the widest (a long observable)
        # would take time and memory quadratic in the rounds of a memory circuit.
        full = None
        for source_id, (_, count) in enumerate(sources):
            indices = np.flatnonzero(source_of == source_id)
            groups.append((source_functions[source_id], indices,
                           padded[expression_of[indices], :count] + offsets[indices, None]))
        lengths = np.array([count for _, count in sources], dtype=np.int64)[source_of]
    if len(source_functions) == 1:
        functions = source_functions * expression_of.shape[0]
    else:
        table = np.empty(len(source_functions), dtype=object)
        for source_id, function in enumerate(source_functions):
            table[source_id] = function
        functions = table[source_of].tolist()
    logical = gate_ids[positions if blocks is None else blocks] == 20
    if params is None:
        from ._backend import _native
        make = _native().detector_entries
        if full is None:
            entries = (_padded_entries, make, padded, expression_of, offsets, lengths, labels, logical, base)
        else:
            entries = (make, np.ascontiguousarray(full), lengths, labels, np.ascontiguousarray(logical), base)
        entries = _PendingEntries(entries) if lazy else entries[0](*entries[1:])
        return entries, functions, groups, logical
    if lengths is None:
        arguments_of = full.tolist()
    else:
        arguments_of = [None] * len(source_of)
        for _, indices, rows in groups:
            for i, row in zip(indices.tolist(), rows.tolist()):
                arguments_of[i] = row
    entries = [(base + i, p['label'] if 'label' in p else '', row, is_logical)
               for i, (p, row, is_logical) in enumerate(zip(params, arguments_of, logical.tolist()))]
    return entries, functions, groups, logical


# Who refuses T and T_INV when a Program is built or run.
_PROGRAM_REFUSAL = "Program (the stabilizer tableau and the Pauli frame simulator)"
# Program() makes a default tableau of this many qudits or more itself, as at daa2041: its n x n
# blocks (8 TiB each at 2**20) fail to allocate there at once, while a pending one is made only after
# a shot has built its per-qudit result lists, which take all memory from about 2**31 qudits on.
_PENDING_MAX_QUDITS = 1 << 20
# What stands for a default tableau that nobody has read.
_PENDING_TABLEAUS = (PendingIdentity, PendingWeyl)
_NON_CLIFFORD_ID_SET = frozenset(_REFUSED_GATE_IDS)
# Up to this many gate ids, _refuse_non_clifford_gates looks them up in the set above.
_SMALL_ID_SCAN = 256
# The table of sdim._native's first_gate_in for that check, wide enough for every gate id.
_NON_CLIFFORD_SCAN = np.zeros(256, dtype=np.bool_)
_NON_CLIFFORD_SCAN[list(_REFUSED_GATE_IDS)] = True
# The same table for store_has_gate, which every Program() calls: bytes pass to C++ faster than an array.
_NON_CLIFFORD_BYTES = _NON_CLIFFORD_SCAN.tobytes()
_GATE_ID = operator.attrgetter("gate_id")


def _refuse_non_clifford_gates(circuits: list, where: str) -> None:
    """
    Raises the named error of sdim.gatedata on the first T or T_INV gate of the circuits.

    The stabilizer tableau, the Pauli frame simulator and sdim.dem cannot simulate these gates,
    so every entry point checks for them before it does any other work (see sdim.magic).  The
    check reads each gate id once, stops at the first T, and does not depend on the dimension:
    O(gates) time and O(1) memory.

    Args:
        circuits (list): The circuits of a program, in order.
        where (str): The part of sdim that refuses the gate, for the message.

    Raises:
        ValueError: On the first T or T_INV, naming the gate and its position over all the
            circuits' operations, and pointing to sdim.magic.
    """
    _native, compile_operations, is_store, shared_fields = (
        _backend._native, _backend.compile_operations, _backend.is_store, _backend.shared_fields)
    native = _native()
    if _checked_by_reading(circuits):
        return
    if type(circuits) is list and len(circuits) == 1 and (native is not None or _streams.EVENTS):
        store = _open_store(circuits[0])
        if (store is not None and _streams.EVENTS and not store.pending and not store.odd
                and _NON_CLIFFORD_ID_SET.isdisjoint([head[1] for head in store.heads])):
            # Every call has its gate id in one of the few heads. block_arrays would make a dict for each call,
            # which the forward frame sampler does not need.
            return
        if store is not None and store.folded and store.runs_gate(_NON_CLIFFORD_ID_SET) is False:
            return      # and the loops stay as they are
        if native is not None and store is not None and native.store_has_gate(store, _NON_CLIFFORD_BYTES) is False:
            store._derived["non_clifford"] = False
            return
        if native is not None and store is not None and store.block_arrays(False) is not None and store._derived.get("non_clifford") is False:
            return
    offset = 0
    for circuit in circuits:
        operations = compile_operations(circuit)
        fields = None if is_store(operations) else shared_fields(operations)
        if is_store(operations):
            # One gate id per block of the store, checked once until the next append.
            arrays = operations.block_arrays(False)
            derived = operations._derived
            found = derived.get("non_clifford")
            if found is None:
                gate_ids = arrays[1]
                # A set lookup over a few block ids costs less than the NumPy calls of _member.
                if gate_ids.shape[0] <= _SMALL_ID_SCAN:
                    found = not _NON_CLIFFORD_ID_SET.isdisjoint(gate_ids.tolist())
                else:
                    found = bool(_member(gate_ids, _NON_CLIFFORD_TABLE).any())
                derived["non_clifford"] = found
        elif fields is not None:
            found = bool(_member(fields[0], _NON_CLIFFORD_TABLE).any())
        else:
            # first_gate_in gives -2 for any other kind of sequence, and its binding refuses None (a deleted
            # Circuit.operations), which must raise TypeError on iterating it, as at daa2041.
            first = (-2 if native is None or type(operations) is not list
                     else native.first_gate_in(operations, _NON_CLIFFORD_SCAN))
            if first == -2:
                found = not _NON_CLIFFORD_ID_SET.isdisjoint(map(_GATE_ID, operations))
            else:
                found = first >= 0
        if found:
            for index, instruction in enumerate(operations):
                if instruction.gate_id in _NON_CLIFFORD_ID_SET:
                    raise _non_clifford_gate_error(instruction.name, where, offset + index)
        offset += len(operations)


def _refuse_unknown_gates(circuits: list) -> None:
    """
    _refuse_non_clifford_gates for a Program that is made or grows. LOGICAL_OBSERVABLE lines with an
    index or a Pauli product pass, since the sampling methods hand them to sdim._observables.
    """
    try:
        _refuse_non_clifford_gates(circuits, _PROGRAM_REFUSAL)
    except ObservablePartsError:
        rest = [_Operations([op for op in circuit.operations if op.gate_id not in (OBSERVABLE_PART_ID, SWEEP_ID)]) for circuit in circuits]
        _refuse_non_clifford_gates(rest, _PROGRAM_REFUSAL)


class _Operations:
    """A list of instructions, as a circuit that is only scanned."""

    def __init__(self, operations: list):
        self.operations = operations


def _references_in_range(operations: list, positions: np.ndarray, seen: np.ndarray) -> bool:
    """
    Whether the detectors at `positions` of `operations` all pass the check of
    _check_record_references, `seen` being the records before each: True when each has a dict of
    params with an expression whose references are integer literals in range.  False when
    the check must look at them one by one (it may still pass).
    """
    native = _detector_expressions(operations, positions, False)
    if native is not None:
        expression_of, ids, _ = native
    else:
        params = [operations[i].params for i in positions.tolist()]
        if set(map(type, params)) != {dict}:
            return False
        try:
            expressions = [str(p['expr']) for p in params]
        except Exception as caught:
            if raised_by_signal_handler(caught):
                raise
            return False
        ids = {}
        expression_of = [ids.setdefault(expression, len(ids)) for expression in expressions]
    needs = [_records_needed(expression) for expression in ids]
    if None in needs or max(needs) > _INT64_MAX:
        return False
    needed = np.array(needs, dtype=np.int64)[np.asarray(expression_of, dtype=np.int64)]
    return not bool((needed > seen).any())


# Up to so many operations with all rounds, a later tableau shot takes less time with the arrays, whatever repeats.
_FEW_WRITTEN = 1 << 14


def _keeps_loops(store) -> bool:
    """
    Whether a tableau shot takes the calls of this store with their loops as they are, by the object that held_core of
    sdim._circuit_object makes. The first shot of a circuit does. If that had to run most of the rounds, or the circuit is short, the later
    ones without noise write the loops out, since these shots take less time with the arrays.
    """
    if store.unread is not None or not store.folded:        # in this order, as `folded` reads the text
        return False
    kept = store.kept_core
    if kept is None or kept[:2] != (store.version, len(store.rows)):
        return True
    if kept[2] is None:
        return False
    core, _, known = kept[2]
    if core.has_noise() or "left_out" not in known:
        return True
    return core.totals()[0] > _FEW_WRITTEN and not core.worth_arrays(known["left_out"], 2)


def _check_loops(circuits: list, store) -> None:
    """_check_simulation for the only circuit of a program, whose store stays folded."""
    version, kept = (store.version, len(store.rows)), store.kept_core
    known = None if kept is None or kept[2] is None or kept[:2] != version else kept[2][2]
    if known is not None and "checked" in known:
        return
    _refuse_non_clifford_gates(circuits, _PROGRAM_REFUSAL)
    counted = _sums_in_range(store)
    if counted is None:
        _check_record_references(circuits)
    elif known is not None and not counted[0] and not counted[1]:       # or a params dict can change without a call
        known["checked"] = True


def _check_simulation(circuits: list, keep_loops: bool = False) -> None:
    """
    Validate the gates and records together on a previously checked single store. With `keep_loops` the loops of a store that
    _keeps_loops stay as they are. Otherwise this writes them out.
    """
    if _checked_by_reading(circuits):
        return
    if (keep_loops and _backend._native() is not None and type(circuits) is list and len(circuits) == 1 and type(circuits[0]) is Circuit
            and (store := _open_store(circuits[0])) is not None and _keeps_loops(store)):
        return _check_loops(circuits, store)
    if type(circuits) is list and len(circuits) == 1 and type(circuits[0]) is Circuit:
        store = _open_store(circuits[0])
        if store is not None and (native := _backend._native()) is not None:
            arrays = store.block_arrays(False)  # Refresh _derived after an append before reading either check.
            kept = store._derived.get("record_excess")
            if arrays is not None and store._derived.get("non_clifford") is False and kept is not None:
                expressions, (excess, _, _, _) = kept
                if excess is not None and excess <= 0:
                    if not expressions:
                        return
                    # The expressions are the ones checked while no watched params dict has changed
                    # since they were last read (store_detector_exprs_watched): a dict watcher counts
                    # every change.  The count is dropped with the rest of _derived on an append.
                    watched = store._derived.get("detector_events")
                    if watched is not None and watched == native.params_event_count():
                        return
                    arrays = store.block_arrays()
                    current, events = native.store_detector_exprs_watched(arrays[0], arrays[1], arrays[3])
                    if expressions == current:
                        if events is not None:
                            store._derived["detector_events"] = events
                        return
    _check_record_references(circuits, check_gates=True)


def _sums_in_range(store):
    """sdim._native's store_sums_in_range of a store, or None where the check reads every expression."""
    native = _backend._native()
    if not hasattr(native, "store_sums_in_range"):
        return None
    store = store.folded_store()
    return None if store.odd else native.store_sums_in_range(store, _params_need)


def _params_need(params: dict) -> int | None:
    """The records that must be there before a detector with these params, or None to check it one by one."""
    return _records_needed_cached(str(params['expr'])) if 'expr' in params else None


def _check_record_references(circuits: list, *, check_gates: bool = False) -> None:
    """
    Checks the record references of every DETECTOR and LOGICAL_OBSERVABLE expression, as
    Program._build_ir does, without compiling anything: a ValueError names the first one that
    refers to a measurement that does not exist (yet) or indexes rec with a non-integer.
    The tableau simulation does not evaluate detectors, so it runs this check instead.
    Each distinct expression is parsed once, so repeated detectors cost a dictionary lookup.
    With check_gates, refuse non-Clifford gates before parsing any detector.
    """
    if _checked_by_reading(circuits):
        return
    _native, compile_operations, is_store, shared_fields = (
        _backend._native, _backend.compile_operations, _backend.is_store, _backend.shared_fields)
    if type(circuits) is list and len(circuits) == 1 and type(circuits[0]) is Circuit:
        operations = circuits[0].__dict__.get("operations")
        if type(operations) is list and (native := _native()) is not None:
            if native.list_checks(operations, CircuitInstruction, _NON_CLIFFORD_SCAN, _RECORDS_NEEDED,
                                  _records_needed_cached):
                return
    if check_gates:
        _refuse_non_clifford_gates(circuits, _PROGRAM_REFUSAL)
    seen_measurements = 0
    counts = {19: 0, 20: 0}
    needed_by_source = {}
    for circuit in circuits:
        store = _open_store(circuit)
        if store is not None and (store.folded or store.term_ends and store._cache is None):
            # The loops as they are, and the sums that the store holds as numbers.
            counted = _sums_in_range(store)
            if counted is not None:
                counts[19] += counted[0]
                counts[20] += counted[1]
                seen_measurements += counted[2]
                continue
        operations = compile_operations(circuit)
        if is_store(operations):
            # The store's blocks in one native pass: an expression in range at its first detector
            # is in range at all of them (the records before a detector only grow).
            arrays = operations.block_arrays()
            native = _native()
            # The result below for the store, kept in its derived cache (until its next append)
            # with the detector expressions it read, and used while the params hold the same
            # expressions, so also after a params dict changed in place.
            derived = operations._derived
            kept = derived.get("record_excess")
            exprs = None
            if kept is not None and not kept[0]:
                # No detector blocks, hence no mutable expression to re-read.
                seen_measurements += kept[1][3]
                continue
            if kept is None and hasattr(native, "store_record_check"):
                exprs = native.store_record_check(arrays[0], arrays[1], arrays[3], _RECORDS_NEEDED)
                if type(exprs) is tuple:
                    kept = derived["record_excess"] = exprs
                    exprs = kept[0]
            elif kept is not None or hasattr(native, "store_detector_exprs"):
                exprs = native.store_detector_exprs(arrays[0], arrays[1], arrays[3])
            if kept is not None and exprs is not None and kept[0] == exprs:
                excess, num_detectors, num_observables, num_measured = kept[1]
                if excess is not None and excess <= seen_measurements:
                    counts[19] += num_detectors
                    counts[20] += num_observables
                    seen_measurements += num_measured
                    continue
                scan = None
            else:
                scan = native.store_detector_records(arrays[0], arrays[1], arrays[3])
            if scan is not None:
                expressions, first_seen, num_detectors, num_observables, num_measured = scan
                # The most records an expression needs beyond those before its first detector.
                needs = None
                if len(expressions) >= _BATCH_MIN_EXPRESSIONS and _records_needed_cached is _STOCK_NEEDED_CACHED:
                    needs = native.plain_records_needed(expressions)
                if needs is not None:
                    excess = int((needs - np.fromiter(first_seen, dtype=np.int64, count=len(first_seen))).max())
                else:
                    needs = list(map(_records_needed_cached, expressions))
                    excess = None if None in needs else max(map(int.__sub__, needs, first_seen), default=0)
                if exprs is not None:
                    derived["record_excess"] = (exprs, (excess, num_detectors, num_observables, num_measured))
                if excess is not None and excess <= seen_measurements:
                    counts[19] += num_detectors
                    counts[20] += num_observables
                    seen_measurements += num_measured
                    continue
            fields = operations.fields()
        else:
            fields = shared_fields(operations)
        if fields is not None:
            # The same checks on the detectors alone, with the measurements before each counted
            # from the gate ids.
            gid = fields[0]
            measured = (gid == 14) | (gid == 15)
            positions = np.flatnonzero((gid == 19) | (gid == 20))
            before = np.cumsum(measured)[positions] + seen_measurements
            if _references_in_range(operations, positions, before):
                counts[19] += int(np.count_nonzero(gid[positions] == 19))
                counts[20] += int(np.count_nonzero(gid[positions] == 20))
                seen_measurements += int(np.count_nonzero(measured))
                continue
            for position, seen in zip(positions.tolist(), before.tolist()):
                instruction = operations[position]
                params = instruction.params
                if params and 'expr' in params:
                    source = str(params['expr'])
                    needed = needed_by_source.get(source, -1)
                    if needed == -1:
                        needed = needed_by_source[source] = _records_needed(source)
                    if needed is None or needed > seen:
                        _resolve_record_references(source, seen, _detector_name(instruction, counts[instruction.gate_id]))
                counts[instruction.gate_id] += 1
            seen_measurements += int(np.count_nonzero(measured))
            continue
        for instruction in operations:
            gate_id = instruction.gate_id
            if gate_id == 14 or gate_id == 15:
                seen_measurements += 1
            elif gate_id == 19 or gate_id == 20:
                params = instruction.params
                if params and 'expr' in params:
                    source = str(params['expr'])
                    needed = needed_by_source.get(source, -1)
                    if needed == -1:
                        needed = needed_by_source[source] = _records_needed(source)
                    if needed is None or needed > seen_measurements:
                        # Raises the error that names the detector and the bad reference.
                        _resolve_record_references(source, seen_measurements,
                                                   _detector_name(instruction, counts[gate_id]))
                counts[gate_id] += 1


# --------------------------------------------------------------------------
# Ring expressions in the frame sampler
#
# The frame sampler evaluates detector expressions on int64 rows of record values in [0, q).  A sum
# of a few products already leaves int64 for q near 2**31, as do literals of 2**63 or more and
# powers of records at any q.  Ring expressions are built from integer literals, rec[j], +, -,
# unary + and -, *, ** by a non-negative literal and % by a literal that q divides, so they need
# their operands only mod q.  The frame sampler evaluates one that could leave int64 by calling its
# compiled function on _RingRows, which reduce operands mod q where needed (see _detector_values).

_INT64_MAX = 2 ** 63 - 1


# A sum of terms c * rec[j], c * c', rec[j] and c with c, c' < 10**4, with any signs.  Each term is
# below 10**4 * 2**31 < 2**45, and a source shorter than 2**17 characters has fewer than 2**16
# terms, so evaluating it stays inside int64.  The quantifiers are possessive, which is faster: no
# source of this shape needs backtracking.
_LINEAR_TERM = r"(?:[0-9]{1,4}+\s*+\*\s*+)?+(?:rec\[[0-9]++\]|[0-9]{1,4}+)"
_SMALL_LINEAR = _LazyPattern("_SMALL_LINEAR", rf"[-+\s]*+{_LINEAR_TERM}(?:\s*+[-+][-+\s]*+{_LINEAR_TERM})*+\s*+")
# The same for literals of any size, and one of its terms, read as (c, c') for c * c', (c, '') for
# c * rec[j], ('', c) for c and ('', '') for rec[j].
_ANY_LINEAR_TERM = r"(?:[0-9]++\s*+\*\s*+)?+(?:rec\[[0-9]++\]|[0-9]++)"
_LINEAR = _LazyPattern("_LINEAR", rf"[-+\s]*+{_ANY_LINEAR_TERM}(?:\s*+[-+][-+\s]*+{_ANY_LINEAR_TERM})*+\s*+")
_LINEAR_TERMS = _LazyPattern("_LINEAR_TERMS", r"(?:([0-9]++)\s*+\*\s*+)?+(?:rec\[[0-9]++\]|([0-9]++))")
# The tokens of ring expressions: rec[j], integer literals, + - * % ( ), white space and line
# continuations.  Besides arithmetic with the rows, they only make calls and empty tuples, such as
# rec[0](1) and (), which fail on _RingRows with _NotRing or a TypeError.  The first pattern is a
# faster one for the usual spelling: rec[j] as _resolve_record_references writes it and decimal
# literals.
_RING_TOKENS_FAST = _LazyPattern("_RING_TOKENS_FAST", r"[-+*%()\s0-9]*+(?:rec\[[0-9]++\][-+*%()\s0-9]*+)*+")
_RING_TOKENS = _LazyPattern("_RING_TOKENS", r"(?:[-+*%()\s]|\\[\r\n]|rec\s*+\[\s*+[-+]?+\s*+[0-9]++\s*+\]"
                              r"|(?:0[xX][0-9a-fA-F_]++|0[oO][0-7_]++|0[bB][01_]++|[0-9][0-9_]*+)(?![\w.]))*+")


class _NotRing(Exception):
    """An operation that _RingRows cannot follow (see _RingEvaluation)."""


class _RingEvaluation:
    """
    One call of a compiled detector function on _RingRows, for a dimension q below 2**31.

    `reduced` says whether an operand was reduced mod q, after which the rows hold values only mod
    q.  `other` says whether a % that is not a ring operation ran, which the rows follow in int64
    as the compiled function would.  A call that needs both raises _NotRing, as does an operand
    that is neither an int nor a _RingRow, or a power by anything but an int k >= 0.
    """
    __slots__ = ('d', 'reduced', 'other')

    def __init__(self, d: int):
        self.d = d
        self.reduced = False
        self.other = False

    def mark_reduced(self):
        if self.other:
            raise _NotRing
        self.reduced = True

    def term(self, x):
        """The (row or int, bound on its magnitude) of an operand."""
        if type(x) is _RingRow:
            return x.row, x.bound
        if type(x) is not int:
            raise _NotRing
        return (x, abs(x)) if abs(x) <= _INT64_MAX else self.reduce((x, abs(x)))

    def reduce(self, term):
        """The term mod q: as it is if its magnitude is below q, an int's residue of least magnitude, or the row mod q."""
        value, bound = term
        if bound < self.d:
            return term
        self.mark_reduced()
        if type(value) is int:
            r = value % self.d
            if r > self.d // 2:
                r -= self.d
            return r, abs(r)
        return _detector_mod(value, self.d), self.d - 1

    def ring(self, op, a, b):
        """op(a, b) for op in operator.add, sub and mul, on _RingRows and ints."""
        a, b = self.term(a), self.term(b)
        combine = operator.mul if op is operator.mul else operator.add
        # The right operand first: long sums nest to the left, so this reduces their terms rather
        # than the running sum.  Two reduced operands never leave int64, as (q - 1)**2 < 2**62.
        if combine(a[1], b[1]) > _INT64_MAX:
            b = self.reduce(b)
            if combine(a[1], b[1]) > _INT64_MAX:
                a = self.reduce(a)
        return _RingRow(op(a[0], b[0]), combine(a[1], b[1]), self)

    def power(self, base, k):
        """base ** k for a _RingRow base and an int k >= 0."""
        if type(k) is not int or k < 0:
            raise _NotRing
        term = self.term(base)
        bound = _power_bound(term[1], k)
        if bound is None:
            term = self.reduce(term)
            bound = _power_bound(term[1], k)
        if bound is None:
            self.mark_reduced()
            return _RingRow(_pow_mod(term[0], k, self.d), self.d - 1, self)
        # NumPy's integer power squares and multiplies, so no intermediate value is larger than
        # the bound on the result.
        return _RingRow(term[0] ** k, bound, self)

    def modulo(self, a, b):
        """a % b, where a or b is a _RingRow.  % by a nonzero int multiple of q is a ring operation."""
        if type(b) is int and b and b % self.d == 0:
            if abs(b) > _INT64_MAX:
                self.mark_reduced()
                return a  # a % b is a mod q
            return _RingRow(_detector_mod(a.row, b), abs(b) - 1, self)
        if self.reduced:
            raise _NotRing
        self.other = True
        a, b = self.term(a), self.term(b)
        # The compiled function gives these values again, with its own warnings (see _detector_values).
        with np.errstate(all='ignore'):
            row = a[0] % b[0]
        return _RingRow(row, max(b[1] - 1, 0), self)  # NumPy gives 0 for % 0


def _power_bound(bound: int, k: int):
    """A bound on |x ** k| for |x| <= bound and k >= 0, or None if it or k could leave int64."""
    if k > _INT64_MAX or (k >= 63 and bound > 1):
        return None
    power = bound ** k
    return power if power <= _INT64_MAX else None


def _ring_operator(op, reflected: bool):
    """The _RingRow method for op in operator.add, sub and mul, or its reflection."""
    combine = operator.mul if op is operator.mul else operator.add

    def method(self, other):
        if type(other) is _RingRow:
            bound, value = combine(self.bound, other.bound), other.row
        elif type(other) is int and -_INT64_MAX <= other <= _INT64_MAX:
            bound, value = combine(self.bound, abs(other)), other
        else:
            bound = None
        if bound is None or bound > _INT64_MAX:
            return self.evaluation.ring(op, other, self) if reflected else self.evaluation.ring(op, self, other)
        return _RingRow(op(value, self.row) if reflected else op(self.row, value), bound, self.evaluation)
    return method


class _RingRow:
    """
    The values of part of a detector expression, one int64 entry per shot, with a bound on their
    magnitude over all record rows in [0, q).  Its operators reduce operands mod q only where a
    value could leave int64, so the row holds the part's int64 values until an operand is reduced,
    and its values mod q after.
    """
    __slots__ = ('row', 'bound', 'evaluation')

    def __init__(self, row, bound, evaluation):
        self.row = row
        self.bound = bound
        self.evaluation = evaluation

    __add__ = _ring_operator(operator.add, False)
    __radd__ = _ring_operator(operator.add, True)
    __sub__ = _ring_operator(operator.sub, False)
    __rsub__ = _ring_operator(operator.sub, True)
    __mul__ = _ring_operator(operator.mul, False)
    __rmul__ = _ring_operator(operator.mul, True)

    def __neg__(self):
        return _RingRow(-self.row, self.bound, self.evaluation)

    def __pos__(self):
        return self

    def __pow__(self, k):
        # Only compiled functions call this, and their ring exponents are literals of at most 2**12
        # (see _large_powers): a larger k was computed, so the source is not a ring expression.
        if type(k) is int and k > 2 ** 12:
            raise _NotRing
        return self.evaluation.power(self, k)

    def __mod__(self, other):
        return self.evaluation.modulo(self, other)

    def __rmod__(self, other):
        return self.evaluation.modulo(other, self)


def _int_literal(node):
    """The value of an integer literal (not a bool) with an optional sign, or None."""
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return sign * node.value
    return None


# The nodes of a ring expression's syntax tree.
_RING_NODES = frozenset([ast.Expression, ast.Constant, ast.Subscript, ast.Name, ast.Load, ast.UnaryOp, ast.UAdd,
                         ast.USub, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Mod, ast.Pow])


def _ring_tree(source: str, d: int):
    """
    The syntax tree of a source made of _RING_TOKENS if it is a ring expression, else None: no
    call or tuple, every % by an integer literal that q divides and every ** by a non-negative one.
    _RingRows see only the values of these operands, which may come from arithmetic on literals
    instead.
    """
    try:
        tree = ast.parse('(' + source + ')', mode='eval')  # in parentheses, as compiled (see _compile_detector)
    except (SyntaxError, RecursionError):
        return None
    for node in ast.walk(tree):
        if type(node) not in _RING_NODES:
            return None
        if type(node) is ast.BinOp and type(node.op) in (ast.Mod, ast.Pow):
            k = _int_literal(node.right)
            if k is None or (k == 0 or k % d if isinstance(node.op, ast.Mod) else k < 0):
                return None
    return tree


# The exponent of a ** when it is an integer literal, past white space, line continuations, ( and +.
# In a source that compiles, a backslash there can only start a line continuation.
_EXPONENT = _LazyPattern("_EXPONENT", r"\*\*[(+\s\\]*+(0[xXoObB][0-9a-fA-F_]++|[0-9][0-9_]*+)")


def _large_powers(source: str) -> bool:
    """
    Whether the literal exponents in `source` are large enough (their product above 2**12, or one
    with more than 18 digits) for a power of a constant to take long to compute, so that the frame
    sampler evaluates it from its syntax tree (see _ring_tree_values).
    """
    product = 1
    for exponent in _EXPONENT.findall(source):
        if len(exponent) > 18:
            return True
        product *= max(int(exponent, 0), 1)
    return product > 2 ** 12


# A decimal number other than 0.
_NONZERO_NUMBER = _LazyPattern("_NONZERO_NUMBER", r"[1-9][0-9]*+")


def _could_leave_int64(source: str, d: int) -> bool:
    """
    Whether `source` is made of _RING_TOKENS and its compiled function could leave int64 on records
    in [0, q), as far as cheap bounds tell; _RingRows decide the rest exactly.

    Most detectors are short sums of records with small coefficients (see _SMALL_LINEAR).  Every
    value of another sum of terms c * rec[j], c * c', rec[j] and c is at most the sum over its
    terms of |c| * max(q - 1, 1), |c * c'|, max(q - 1, 1) and |c|.  In any other source of rec[j],
    decimal literals, + - * % and parentheses, as |a % b| < |b|, every value is at most the sum of
    max(q - 1, 1) per record and of its numbers other than 0 (literals, and record indices, which
    only make the bound larger) if it has no *, and else their product times 2 for each + or -.
    Literals are only read from sources of at most 4000 characters, which cannot hold one too long
    for int().
    """
    if len(source) < 2 ** 17 and _SMALL_LINEAR.fullmatch(source):
        return False
    if len(source) <= 4000 and _LINEAR.fullmatch(source):
        record = max(d - 1, 1)
        return sum((int(c) if c else 1) * (int(k) if k else record)
                   for c, k in _LINEAR_TERMS.findall(source)) > _INT64_MAX
    if _RING_TOKENS_FAST.fullmatch(source):
        if '**' in source or len(source) > 4000:
            return True
        numbers = [int(number) for number in _NONZERO_NUMBER.findall(source)]
        if '*' not in source:
            return sum(numbers) + max(d - 1, 1) * source.count('rec') > _INT64_MAX
        bound = math.prod(numbers) * max(d - 1, 1) ** source.count('rec')
        return bound << (source.count('+') + source.count('-')) > _INT64_MAX
    return _RING_TOKENS.fullmatch(source) is not None


# For each (source, dimension) of a function from _compile_detector that the frame sampler has
# evaluated: True for a ring expression that needs _RingRows, the syntax tree of one with large
# literal exponents (see _large_powers), and False for every other expression, whose function
# gives its values itself.
# Its keys are the functions' own compiled_from tuples.  It forgets its oldest half when it holds
# _RING_SOURCES_LIMIT sources, many more than a circuit usually has, which bounds its memory.
_RING_SOURCES = {}
_RING_SOURCES_LIMIT = 2 ** 17


def _ring_values(function, rows, d: int):
    """The function's value on _RingRows of the int64 shift rows, as a row, and the evaluation."""
    evaluation = _RingEvaluation(d)
    value = function([_RingRow(row, d - 1, evaluation) for row in rows])
    return (value.row if type(value) is _RingRow else value), evaluation


_RING_TREE_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Mod: operator.mod}


def _ring_tree_values(tree, rows, d: int):
    """
    The value mod q of a ring expression's syntax tree (see _ring_tree) on _RingRows of the int64
    shift rows, as a row.  Unlike its compiled function, this takes the large powers of constants
    mod q.  The tree is walked with a stack, as sources can nest deeply.
    """
    evaluation = _RingEvaluation(d)
    rec = [_RingRow(row, d - 1, evaluation) for row in rows]
    values = []
    stack = [(tree.body, False)]
    while stack:
        node, ready = stack.pop()
        if isinstance(node, ast.Constant):
            values.append(node.value)
        elif isinstance(node, ast.Subscript):
            values.append(rec[_int_literal(node.slice)])
        elif not ready:
            stack.append((node, True))
            if isinstance(node, ast.BinOp):
                stack.append((node.right, False))
                stack.append((node.left, False))
            else:
                stack.append((node.operand, False))
        elif isinstance(node, ast.UnaryOp):
            value = values.pop()
            values.append(-value if isinstance(node.op, ast.USub) else value)
        else:
            right = values.pop()
            left = values.pop()
            if isinstance(node.op, ast.Pow):
                if type(left) is int and abs(left) > 1 and left.bit_length() * right > 2 ** 16:
                    evaluation.mark_reduced()
                    values.append(pow(left, right, d))
                elif type(left) is _RingRow:
                    values.append(evaluation.power(left, right))  # by any literal, unlike left ** right
                else:
                    values.append(left ** right)
            else:
                values.append(_RING_TREE_OPERATORS[type(node.op)](left, right))
    value = values[0] % d
    return value.row if type(value) is _RingRow else value


def _detector_values(function, compiled_from, rows):
    """
    The values of a function from _compile_detector on int64 shift rows: exact mod q for a ring
    expression, and the function's own int64 values for any other.  The first call for each
    (source, dimension) finds out which, and records it in _RING_SOURCES; a call that fails for
    another reason, such as rows that do not fit the expression, records nothing.
    """
    source, dimension = compiled_from
    mode = _RING_SOURCES.get(compiled_from)
    if mode is True:
        return _ring_values(function, rows, int(dimension))[0]
    if mode is False:
        return function(rows)
    if mode is not None:
        return _ring_tree_values(mode, rows, int(dimension))
    mode = False
    values = None
    d = int(dimension) if isinstance(dimension, (int, np.integer)) else 0
    if 1 <= d < 2 ** 31 and _could_leave_int64(source, d):
        if '**' in source and _large_powers(source):
            tree = _ring_tree(source, d)
            if tree is not None:
                mode = tree
                values = _ring_tree_values(tree, rows, d)
        else:
            try:
                values, evaluation = _ring_values(function, rows, d)
            except (_NotRing, TypeError):
                pass  # not a ring expression, whatever the rows: the function gives its values or raises
            except MemoryError:
                raise  # rather than give int64 values that may be wrong
            except Exception as caught:
                if raised_by_signal_handler(caught):
                    raise
                # Not about the expression (rows that do not fit it, ...): record nothing, so that a
                # later call decides, and let the function raise its own error.
                return function(rows)
            else:
                # Values with no operand reduced are the function's own, but a % that is not a ring
                # operation ran without its warnings, so the function gives those values itself.
                mode = evaluation.reduced
                if evaluation.other or (mode and ('%' in source or '**' in source) and _ring_tree(source, d) is None):
                    mode = False
                    values = None
    if len(_RING_SOURCES) >= _RING_SOURCES_LIMIT:
        # Dicts keep insertion order, so this forgets the oldest decisions.
        for key in list(_RING_SOURCES)[:_RING_SOURCES_LIMIT // 2]:
            _RING_SOURCES.pop(key, None)  # another thread may have forgotten it already
    _RING_SOURCES[compiled_from] = mode
    return function(rows) if values is None else values


def _paired_parentheses(tokens: str, depth: int) -> str:
    """A pattern for `tokens` with groups of them in parentheses, nested up to `depth` deep."""
    pattern = tokens
    for _ in range(depth):
        pattern = rf"{tokens}(?:\({pattern}\){tokens})*+"
    return pattern


# A source made of rec[j], decimal literals, + - * %, spaces and tabs, and parentheses that pair
# up (nested up to 16 deep), which is not blank.  It cannot close a parenthesis that it did not
# open, so past its leading white space it is a complete expression on its own exactly when it is
# one in parentheses.
_PLAIN_SOURCE = _LazyPattern("_PLAIN_SOURCE", r"(?=[ \t]*+[^ \t])" + _paired_parentheses(r"(?:[-+*% \t0-9]++|rec\[[0-9]++\])*+", 16))


def _closes_only_its_own_parentheses(source: str) -> bool:
    """
    Whether a source that compiles in parentheses closes no parenthesis, bracket or brace that it
    did not open, so that the parentheses of `(source)` pair with each other.  The first one that it
    closed would close both the ( of `(source)` and the [ of `[source]`, and it cannot match both,
    so `[source]` compiles only if it closes none.  A few sources that close none do not compile in
    a list either, such as `yield rec[0]`, and give False.
    """
    try:
        compile('[' + source + ']', '<detector>', 'eval')
    except SyntaxError:
        return False
    return True


def _compile_detector(source: str, dimension: int):
    """
    Compiles a detector expression into `lambda rec : (source) % dimension`.

    When `source` is a complete expression on its own (past any leading white space), or in
    parentheses when it spans lines and closes no parenthesis that it did not open,
    `(source) % dimension` is that expression modulo dimension, and the function computes the
    modulo with _detector_mod, which gives the same value faster on int64 arrays.  Anything else,
    such as "rec[0]) + (rec[1]", is compiled exactly as written.  A plain source (see _PLAIN_SOURCE)
    is complete when the first lambda compiles, so it is compiled once.

    Only a function of the first kind keeps (source, dimension), as `compiled_from`, for the frame
    sampler: ring expressions are evaluated exactly mod q (see _RingRow); other expressions are
    evaluated with NumPy int64 arithmetic as before, which is exact as long as their intermediate
    values stay within int64.
    """
    try:
        # A sum of rec[j] terms (see _PLAIN_SUM) is a plain source; the check of the others compiles
        # _PLAIN_SOURCE, which nests 16 deep.
        if not (_PLAIN_SUM.fullmatch(source) or _PLAIN_SOURCE.fullmatch(source)):
            try:
                # Alone, leading white space is an unexpected indent; in the parentheses it is not.
                compile(source.lstrip(), '<detector>', 'eval')
            except SyntaxError:
                # Nor is a line break, if the parentheses hold all of the source; then the first
                # lambda compiles exactly when the source is complete in them.
                if ('\n' not in source and '\r' not in source) or not _closes_only_its_own_parentheses(source):
                    raise
        function = eval('lambda rec : _detector_mod((' + source + '), ' + str(dimension) + ')')
    except SyntaxError:
        return eval('lambda rec : (' + source + ") % " + str(dimension))
    function.compiled_from = source, dimension
    return function


def _detector_value(function, shift_params):
    """The value of a compiled detector function on int64 shift rows, as the frame sampler evaluates it."""
    compiled_from = getattr(function, 'compiled_from', None)
    if compiled_from is None or _RING_SOURCES.get(compiled_from) is False:
        return function(shift_params)
    return _detector_values(function, compiled_from, shift_params)


def _evaluate_detectors(gate_ids: np.ndarray, records: np.ndarray, measurement_rows: np.ndarray,
                        detector_info: DetectorData | None, shots: int) -> DetectorResults:
    """
    Evaluates the detector and observable functions, in circuit order, on the measurement shifts.

    Each function gets the list of shift rows (x mod q at each measurement it reads, one int64
    entry per shot) that the frame loop used to hand it.  Shift rows never change once written,
    so evaluating after the frame loop gives the same values as evaluating in place.

    Ring expressions are evaluated exactly mod q: a function from _compile_detector whose ring
    expression could leave int64 is called on _RingRows (see _detector_values).  Other expressions
    are evaluated with NumPy int64 arithmetic as before, which is exact as long as their
    intermediate values stay within int64.
    """
    detector_gates = gate_ids[(gate_ids == 19) | (gate_ids == 20)]
    if detector_info is None:
        if detector_gates.shape[0]:
            raise ValueError("The circuit has detectors, so simulate_frame needs detector_info.")
        detector_info = DetectorData(detector_data=[], detector_functions=[])
    detector_events = np.zeros((detector_info.num_detector_events, shots), dtype=np.int64)
    logical_operator_events = np.zeros((detector_info.num_logical_operators, shots), dtype=np.int64)
    detector_counter = 0
    lo_counter = 0
    for gate_id in detector_gates.tolist():
        function_index, _, arguments, _ = detector_info.detector_data[detector_counter + lo_counter]
        shift_params = [records[measurement_rows[a]].astype(np.int64) for a in arguments]
        value = _detector_value(detector_info.detector_functions[function_index], shift_params)
        if gate_id == 19:
            detector_events[detector_counter] = value
            detector_counter += 1
        else:
            logical_operator_events[lo_counter] = value
            lo_counter += 1
    return DetectorResults(
        detection_events=detector_events,
        logical_operator_shifts=logical_operator_events
    )


def simulate_frame(ir_array: np.ndarray, reference_results: np.ndarray,
                  n_qudits: int, dimension: int, extra_shots: int,
                  noise_array: np.ndarray = None, 
                  detector_info : DetectorData = None,
                  noise_model : NoiseModel = None) -> tuple[np.ndarray, DetectorResults]:
    """
    Simulates quantum circuit using Pauli frame simulation.

    The frame update loop runs in a compiled kernel and keeps every frame entry reduced mod q,
    so it cannot overflow for any dimension below 2**31.  Detector and observable expressions
    are evaluated on the measurement shifts: ring expressions (see _RingRow) are evaluated
    exactly mod q; other expressions are evaluated with NumPy int64 arithmetic as before, which
    is exact as long as their intermediate values stay within int64.
    
    Args:
        ir_array: Array of (gate_id, qudit_index, target_index, scalar) tuples
        reference_results: Reference measurement results
        n_qudits: Number of qudits
        dimension: Qudit dimension
        extra_shots: Number of additional shots to simulate
        noise_array: Pre-computed noise samples of shape (num_noise_gates, extra_shots, 4), as
            returned by Program._build_ir.  When it is None, noise is sampled while the frame
            runs from noise_model instead.
        detector_info: The detector data returned by Program._build_ir.
        noise_model: Per-noise-gate parameters from Program._build_ir(..., sample_noise=False),
            used when noise_array is None.  Needed only if the circuit has noise gates.
        
    Returns:
        frame_results: Array of simulated measurement results with shape (n_qudits, num_rounds, extra_shots)
        detector_results: Detection events and observable shifts, each indexed as (index, shot)

    Raises:
        ValueError: If the IR holds T or T_INV (gate ids 23 and 24), which are not Clifford gates
            (see sdim.magic).
    """
    run = _run_frame(ir_array, reference_results, n_qudits, dimension, extra_shots,
                     noise_array, detector_info, noise_model)
    shots = int(extra_shots)
    frame_results = np.zeros((int(n_qudits), reference_results.shape[1], shots), dtype=MEASUREMENT_DTYPE)
    shot_index = np.arange(shots, dtype=np.int64)
    for r in range(run.records.shape[0]):
        q = int(run.record_qudit[r])
        m = int(run.record_round[r])
        out = frame_results[q, m]
        out['qudit_index'] = q
        out['meas_round'] = m
        out['shot'] = shot_index
        out['deterministic'] = reference_results[q, m]['deterministic']
        out['measurement_value'] = (reference_results[q, m]['measurement_value'] + run.records[r].astype(np.int64)) % dimension
    return frame_results, run.detector_results


# --------------------------------------------------------------------------
# Array output of the frame simulator: Program.sample_detectors, Program.sample_measurements and
# their iterator forms.  The shots are simulated in pieces of at most `chunk_size` shots, so the
# working memory follows the piece and not the number of shots.

# The output rows of a chunk of the iterators by default, in bytes (see _default_chunk_size).
_DEFAULT_CHUNK_BYTES = 1 << 25
# The records of one simulated piece of shots, in bytes (see _piece_size): small enough to stay in
# cache while the detector and output kernels read them.
_PIECE_BYTES = 1 << 21


def _default_chunk_size(num_columns: int, itemsize: int, alignment: int) -> int:
    """
    Shots per chunk of the iterators when chunk_size is not given: as many as fit in about
    _DEFAULT_CHUNK_BYTES of output rows, as a multiple of `alignment`, and at least one block.
    """
    shots = _DEFAULT_CHUNK_BYTES // max(itemsize * num_columns, 1)
    return max(alignment, shots // alignment * alignment)


def _piece_size(num_records: int, bytes_per_record: int, alignment: int) -> int:
    """
    Shots per simulated piece: as many as fit in about _PIECE_BYTES of records, as a multiple of
    `alignment`, and at least one block.
    """
    shots = _PIECE_BYTES // max(bytes_per_record * num_records, 1)
    return max(alignment, shots // alignment * alignment)


def _add_forms(left, right, sign, d):
    """
    left + sign * right for linear forms [s, c, terms], which stand for s * (c + sum of v * rec[j]
    over terms j: v) with s = 1 or -1.  The smaller form is merged into the larger one, which is
    reused, so a long sum costs time linear in its length.
    """
    if len(left[2]) >= len(right[2]):
        big, small = left, right
        factor = big[0] * sign * small[0]
    else:
        # left + sign * right = sign * (right + sign * left), as sign * sign = 1.
        big, small = right, left
        big[0] *= sign
        factor = big[0] * small[0]
    terms = big[2]
    for j, v in small[2].items():
        terms[j] = (terms.get(j, 0) + factor * v) % d
    big[1] = (big[1] + factor * small[1]) % d
    return big


def _scale_form(form, c, d):
    """c times a linear form, as a new form with sign 1."""
    c = form[0] * c % d
    return [1, form[1] * c % d, {j: v * c % d for j, v in form[2].items()}]


# The linear forms of detector sources already read, by (source, dimension), for the calls after the
# one that read them (see _cached_linear_form).  The oldest half goes when it holds this many.
_LINEAR_FORMS: dict = {}
_LINEAR_FORMS_LIMIT = 1 << 14


def _cached_linear_form(source: str, d: int):
    """
    `_linear_form(source, d)`, kept for later calls: it depends on its arguments alone, and its
    results are only read.  A frame sampler call on a new program of the same circuits thus parses
    no detector source again.
    """
    key = (source, d)
    form = _LINEAR_FORMS.get(key, _LINEAR_FORMS)
    if form is _LINEAR_FORMS:
        form = _linear_form(source, d)
        if len(_LINEAR_FORMS) >= _LINEAR_FORMS_LIMIT:
            for old in list(_LINEAR_FORMS)[:_LINEAR_FORMS_LIMIT // 2]:
                _LINEAR_FORMS.pop(old, None)  # another thread may have forgotten it already
        _LINEAR_FORMS[key] = form
    return form


# Sources that are rec[j] terms (j a decimal literal) joined by + and -, with spaces and tabs: the
# rewritten sources of most detectors.  _linear_form reads them without a syntax tree.
_PLAIN_SUM = _LazyPattern("_PLAIN_SUM", r"[ \t]*rec\[(?:0|[1-9][0-9]*)\](?:[ \t]*[-+][ \t]*rec\[(?:0|[1-9][0-9]*)\])*[ \t]*")
_PLAIN_SUM_TERM = _LazyPattern("_PLAIN_SUM_TERM", r"([-+]?)[ \t]*rec\[(0|[1-9][0-9]*)\]")


def _linear_form(source: str, d: int):
    """
    The detector expression `source` as (constant, {j: coefficient}) mod q, when it is a ring
    expression (see _ring_tree) that is linear in its records rec[j], else None.

    The frame sampler evaluates ring expressions exactly mod q, so for these sources
    (constant + sum of coefficient * rec[j]) mod q is the value the compiled function gives.
    Literals and coefficients of any size are reduced mod q.  % by a nonzero multiple of q (the
    only % in a ring expression) keeps the value mod q.  A power of a constant is taken mod q, and
    a power of a record expression is linear only for the exponents 0 and 1.  The tree is walked
    with a stack, as sources can nest deeply.

    The caller checks that the source compiled as a complete expression (a function with
    `compiled_from`, see _compile_detector).  For another source, such as "rec[0]) + (rec[1]",
    the parse here differs from what the function computes.
    """
    if _PLAIN_SUM.fullmatch(source):
        # rec[j] terms joined by + and -: the walk below gives coefficient 1 to the first term and adds
        # +1 or -1 mod q for each later one, in order, and drops the zero coefficients at the end.
        terms = {}
        for sign, j in _PLAIN_SUM_TERM.findall(source):
            j = int(j)
            terms[j] = (terms.get(j, 0) + (-1 if sign == "-" else 1)) % d
        return 0, {j: v for j, v in terms.items() if v}
    tree = _ring_tree(source, d)
    if tree is None:
        return None
    values = []
    stack = [(tree.body, False)]
    while stack:
        node, ready = stack.pop()
        kind = type(node)
        if kind is ast.Constant:
            if type(node.value) is not int:
                return None
            values.append([1, node.value % d, {}])
        elif kind is ast.Subscript:
            j = _int_literal(node.slice)
            if type(node.value) is not ast.Name or node.value.id != 'rec' or j is None or j < 0:
                return None
            values.append([1, 0, {j: 1 % d}])
        elif kind is not ast.BinOp and kind is not ast.UnaryOp:
            return None
        elif not ready:
            stack.append((node, True))
            if kind is ast.BinOp:
                stack.append((node.right, False))
                stack.append((node.left, False))
            else:
                stack.append((node.operand, False))
        elif kind is ast.UnaryOp:
            if isinstance(node.op, ast.USub):
                values[-1][0] = -values[-1][0]
        else:
            right = values.pop()
            left = values.pop()
            operation = type(node.op)
            if operation is ast.Add or operation is ast.Sub:
                values.append(_add_forms(left, right, 1 if operation is ast.Add else -1, d))
            elif operation is ast.Mult:
                if not left[2]:
                    values.append(_scale_form(right, left[0] * left[1], d))
                elif not right[2]:
                    values.append(_scale_form(left, right[0] * right[1], d))
                else:
                    return None
            elif operation is ast.Mod:
                values.append(left)
            else:
                # ** by a non-negative integer literal, which _ring_tree checked.
                k = _int_literal(node.right)
                if not left[2]:
                    values.append([1, pow(left[0] * left[1], k, d), {}])
                elif k == 0:
                    values.append([1, 1 % d, {}])
                elif k == 1:
                    values.append(left)
                else:
                    return None
    sign, constant, terms = values[0]
    return sign * constant % d, {j: sign * v % d for j, v in terms.items() if sign * v % d}


_DETECTOR_TILE = 64


@_kernel
def _linear_targets(records, offsets, rows, coefs, consts, cols, d, acc, out):
    """
    out[s, cols[t]] = (consts[t] + sum of coefs[k] * records[rows[k], s]) mod q, with k from
    offsets[t] to offsets[t + 1] - 1, for every target t and shot s.

    Records and coefficients are in [0, q) with q < 2**31, so a product is below 2**62.
    Coefficients 1 and q - 1 add or subtract with one correction instead of a division.  The
    shots go in tiles of _DETECTOR_TILE, and acc (one entry per shot of a tile) holds the target's
    values while its terms are added.
    """
    num_targets = cols.shape[0]
    shots = records.shape[1]
    for start in range(0, shots, _DETECTOR_TILE):
        width = min(_DETECTOR_TILE, shots - start)
        for t in range(num_targets):
            c0 = consts[t]
            for s in range(width):
                acc[s] = c0
            for k in range(offsets[t], offsets[t + 1]):
                c = coefs[k]
                row = records[rows[k]]
                if c == 1:
                    for s in range(width):
                        v = acc[s] + np.int64(row[start + s])
                        if v >= d:
                            v -= d
                        acc[s] = v
                elif c == d - 1:
                    for s in range(width):
                        v = acc[s] - np.int64(row[start + s])
                        if v < 0:
                            v += d
                        acc[s] = v
                else:
                    for s in range(width):
                        acc[s] = (acc[s] + c * np.int64(row[start + s])) % d
            col = cols[t]
            for s in range(width):
                out[start + s, col] = acc[s]


def _linear_targets_run(records, linear, d: int, acc: np.ndarray, out: np.ndarray) -> None:
    """
    _linear_targets on the rows of `linear`, by sdim._native where numba is not loaded: loading it
    and the kernel costs far more than a few shots, and the values are the same.
    """
    if "numba" not in _sys.modules:
        native = _backend._native()
        if (native is not None and records.dtype.kind == "i" and records.dtype.itemsize in (4, 8)
                and records.flags.c_contiguous and out.flags.c_contiguous
                and (out.dtype.kind == "u" and out.dtype.itemsize <= 4
                     or out.dtype.kind == "i" and out.dtype.itemsize in (4, 8))):
            native.frame_linear_targets(records, *linear, d, out, _backend.native_isa())
            return
    _linear_targets(records, *linear, d, acc, out)


_RECORD_TILE = 64


@_kernel
def _records_by_shot(shifts, reference, d, out):
    """
    out[s, r] = (reference[r] + shifts[r, s]) mod q, for entries of both inputs in [0, q).

    The sum is below 2 * q, so one conditional subtraction reduces it.  Shots go in tiles of
    _RECORD_TILE, so a tile's rows of out stay in cache while every record is written into them.
    """
    num_records = shifts.shape[0]
    shots = shifts.shape[1]
    for start in range(0, shots, _RECORD_TILE):
        stop = min(start + _RECORD_TILE, shots)
        for r in range(num_records):
            base = reference[r]
            row = shifts[r]
            if d > 65536 and base == 0:
                # The frame shift is already a residue; a zero reference adds nothing.
                for s in range(start, stop):
                    out[s, r] = row[s]
                continue
            for s in range(start, stop):
                value = base + np.int64(row[s])
                if value >= d:
                    value -= d
                out[s, r] = value


def _records_by_shot_run(shifts, reference, d, out):
    """_records_by_shot, by sdim._native where it takes the arrays (the same values)."""
    native = _backend._native()
    if native is not None:
        try:
            native.frame_records_by_shot(shifts, reference, d, out)
            return
        except TypeError:
            pass
    _records_by_shot(shifts, reference, d, out)


_FIRST = operator.itemgetter(0)


def _detector_columns(logical: np.ndarray) -> np.ndarray:
    """Each detector's column among the detectors, or among the observables where logical."""
    return np.where(logical, np.cumsum(logical, dtype=np.int64) - 1, np.cumsum(~logical, dtype=np.int64) - 1)


class _DetectorProgram:
    """
    The detectors and observables of a program, ready to be evaluated on pieces of shot records.

    A linear ring expression (see _linear_form) becomes a sparse row of record rows and
    coefficients, and _linear_targets evaluates all of them with no Python call per detector, so
    per shot their cost follows their number of terms.  Any other expression is evaluated by its
    compiled function, exactly as simulate does.
    """

    def __init__(self, detector_info: DetectorData, measurement_rows: np.ndarray, dimension: int):
        self.dimension = dimension
        self.num_detectors = int(detector_info.num_detector_events)
        self.num_observables = int(detector_info.num_logical_operators)
        self.acc = np.empty(_DETECTOR_TILE, dtype=np.int64)
        # The rows that _store_build_ir made natively for these measurement rows, used once.
        prepared = getattr(detector_info, "__dict__", {}).pop("_linear", None)
        if prepared is not None and prepared[0] is measurement_rows and prepared[1] == dimension:
            self.other = {False: [], True: []}
            self.linear = {False: prepared[2][0], True: prepared[2][1]}
            return
        groups = getattr(detector_info, "_groups", None)
        if groups is not None:
            self._from_groups(*groups, measurement_rows, dimension)
            return
        packed = {False: ([0], [], [], [], []), True: ([0], [], [], [], [])}
        self.other = {False: [], True: []}
        forms = {}
        columns = {False: 0, True: 0}
        for function_index, _, arguments, is_logical in detector_info.detector_data:
            is_logical = bool(is_logical)
            col = columns[is_logical]
            columns[is_logical] += 1
            function = detector_info.detector_functions[function_index]
            compiled_from = getattr(function, 'compiled_from', None)
            form = None
            if compiled_from is not None and compiled_from[1] == dimension:
                source = compiled_from[0]
                if source not in forms:
                    forms[source] = _cached_linear_form(source, dimension)
                form = forms[source]
                if form is not None and any(j >= len(arguments) for j in form[1]):
                    form = None  # the function itself raises the error for such a reference
            if form is None:
                self.other[is_logical].append((col, function, [int(measurement_rows[a]) for a in arguments]))
                continue
            offsets, rows, coefs, consts, cols = packed[is_logical]
            for j, c in form[1].items():
                rows.append(int(measurement_rows[arguments[j]]))
                coefs.append(c)
            offsets.append(len(rows))
            consts.append(form[0])
            cols.append(col)
        self.linear = {}
        for is_logical, (offsets, rows, coefs, consts, cols) in packed.items():
            self.linear[is_logical] = (np.array(offsets, dtype=np.int64), np.array(rows, dtype=np.int64),
                                       np.array(coefs, dtype=np.int64), np.array(consts, dtype=np.int64),
                                       np.array(cols, dtype=np.int64)) if cols else None

    def _from_groups(self, groups: list, logical: np.ndarray, measurement_rows: np.ndarray, dimension: int):
        """
        What the loop of __init__ makes, from the groups of Program._build_ir's _detector_batch:
        the detectors of one expression share its function and linear form, and their arguments
        are the rows of an array, so the rows and coefficients of a group come in one gather.
        """
        self.other = {False: [], True: []}
        columns = None
        forms = {}
        linear = []
        for function, indices, table in groups:
            compiled_from = getattr(function, 'compiled_from', None)
            form = None
            if compiled_from is not None and compiled_from[1] == dimension:
                source = compiled_from[0]
                if source not in forms:
                    forms[source] = _cached_linear_form(source, dimension)
                form = forms[source]
                if form is not None and any(j >= table.shape[1] for j in form[1]):
                    form = None  # the function itself raises the error for such a reference
            if form is not None:
                terms = list(form[1].items())
                linear.append((indices, table, np.array([j for j, _ in terms], dtype=np.int64),
                               np.array([c for _, c in terms], dtype=np.int64), form[0]))
                continue
            if columns is None:
                columns = _detector_columns(logical)
            for col, is_logical, arguments in zip(columns[indices].tolist(), logical[indices].tolist(),
                                                  measurement_rows[table].tolist()):
                self.other[is_logical].append((col, function, arguments))
        for is_logical in (False, True):
            self.other[is_logical].sort(key=_FIRST)
        # The rows in one native pass where it takes them, else gathered by NumPy: the same arrays.
        native = _backend._native()
        if (native is not None and type(logical) is np.ndarray and logical.dtype == np.bool_
                and type(measurement_rows) is np.ndarray and measurement_rows.dtype == np.int64):
            made = native.linear_groups(logical, linear, measurement_rows)
            if made is not None:
                self.linear = {False: made[0], True: made[1]}
                return
        if columns is None:
            columns = _detector_columns(logical)
        parts = {False: [], True: []}
        for indices, table, places, coefs, const in linear:
            rows = measurement_rows[table[:, places]].astype(np.int64, copy=False)
            const = np.array(const, dtype=np.int64)
            group_logical = logical[indices]
            group_columns = columns[indices]
            for is_logical in (False, True):
                mask = group_logical == is_logical
                if mask.any():
                    parts[is_logical].append((group_columns[mask], rows[mask], coefs, const))
        self.linear = {}
        for is_logical, pieces in parts.items():
            if not pieces:
                self.linear[is_logical] = None
                continue
            cols = np.concatenate([piece[0] for piece in pieces])
            lengths = np.concatenate([np.full(piece[0].shape[0], piece[2].shape[0], dtype=np.int64)
                                      for piece in pieces])
            flat_rows = np.concatenate([piece[1].reshape(-1) for piece in pieces])
            flat_coefs = np.concatenate([np.tile(piece[2], piece[0].shape[0]) for piece in pieces])
            consts = np.concatenate([np.full(piece[0].shape[0], piece[3], dtype=np.int64) for piece in pieces])
            starts = np.cumsum(lengths) - lengths
            order = np.argsort(cols, kind="stable")
            lengths = lengths[order]
            offsets = np.zeros(order.shape[0] + 1, dtype=np.int64)
            np.cumsum(lengths, out=offsets[1:])
            gather = np.repeat(starts[order] - offsets[:-1], lengths) + np.arange(offsets[-1], dtype=np.int64)
            self.linear[is_logical] = (offsets, flat_rows[gather], flat_coefs[gather], consts[order], cols[order])

    def fill(self, records: np.ndarray, detectors: np.ndarray, observables: np.ndarray):
        """Writes the values of the shots of `records` (one column per shot) into the rows of the outputs."""
        if records.shape[1] == 0:
            return
        for is_logical, out in ((False, detectors), (True, observables)):
            linear = self.linear[is_logical]
            if linear is not None:
                _linear_targets_run(records, linear, self.dimension, self.acc, out)
            for col, function, rows in self.other[is_logical]:
                # simulate stores the values in int64 rows first, so they are cast the same way here.
                column = np.empty(records.shape[1], dtype=np.int64)
                column[...] = _detector_value(function, [records[r].astype(np.int64) for r in rows])
                if out.dtype != column.dtype:
                    limits = np.iinfo(out.dtype)
                    if column.min() < limits.min or column.max() > limits.max:
                        kind = "LOGICAL_OBSERVABLE" if is_logical else "DETECTOR"
                        raise ValueError(f"{kind} {col} has a value outside the range of dtype {out.dtype}.")
                out[:, col] = column


def _fill_results(results: list, measured: dict, ops: np.ndarray, values: np.ndarray,
                  deterministic: np.ndarray, count: int) -> list:
    """
    Puts the first `count` measurements of one shot, as TableauRunner.run_records returns them,
    into `results` (one list per qudit) as the gate-by-gate loop of Program._run_tableau does, and
    returns the flat list of results in qudit order that _run_tableau returns for one shot.
    """
    native = _backend._native()
    cls = MeasurementResult
    if native is not None:
        return native.fill_results(cls, _fast_result_class(cls), measured, ops, values, deterministic, count,
                                   results)
    for op, is_deterministic, value in zip(ops[:count].tolist(), deterministic[:count].tolist(),
                                           values[:count].tolist()):
        qudit_index = measured[op]
        results[qudit_index].append([cls(qudit_index, is_deterministic, value)])
    return [rounds[0] for per_qudit in results for rounds in per_qudit]


def _fast_result_class(cls) -> bool:
    """
    Whether sdim._native may make `cls`'s results as the unchanged dataclass's __init__ makes them
    (else it calls the class).
    """
    # Both native result paths store None for the omitted stabilizer_tableau argument.
    defaults = _MEASUREMENT_RESULT_INIT.__defaults__
    return (cls is _MEASUREMENT_RESULT and type(cls) is type and cls.__init__ is _MEASUREMENT_RESULT_INIT
            and cls.__init__.__code__ is _MEASUREMENT_RESULT_CODE
            and type(defaults) is tuple and len(defaults) == 1 and defaults[0] is None
            and cls.__new__ is object.__new__ and cls.__setattr__ is object.__setattr__)


# The arrays of an ExtendedTableau, in the order of its _arrays(), that _fresh_tableau copies.
_TABLEAU_ARRAYS = ("x_block", "z_block", "phase_vector", "destab_x_block", "destab_z_block", "destab_phase_vector")
# The values that copy.deepcopy returns as they are.
_ATOMIC_TYPES = frozenset((int, float, str, bool, type(None)))


def _default_tableau(n: int, d: int):
    """tableau_prime.default_extended_tableau(n, d), with its arrays made by sdim._native where it can."""
    native = _backend._native()
    arrays = None if native is None else native.tableau_identity(n)
    if arrays is None:
        return _tableau_prime.default_extended_tableau(n, d)
    phase, z, x, destab_phase, destab_z, destab_x = arrays
    tableau = object.__new__(ExtendedTableau)
    tableau.__dict__.update(
        num_qudits=n, dimension=d, phase_vector=phase, z_block=z, x_block=x, destab_phase_vector=destab_phase,
        destab_z_block=destab_z, destab_x_block=destab_x)
    return tableau


def _fresh_default_tableau(n: int, d: int):
    """
    _fresh_tableau(_default_tableau(n, d)) without the copy, where sdim._native makes the default
    tableau's arrays: nothing else holds that tableau, so its own arrays are those of a copy.
    None where _fresh_tableau would not take it this way (the caller then does both).
    """
    if (not _tableau_prime.JIT_ENABLED or not _tableau_prime.plain_copies()
            or type(n) is not int or type(d) is not int or not 2 <= d < 2 ** 31 or (d % 2 == 0 and d != 2)):
        return None
    native = _backend._native()
    arrays = None if native is None else native.tableau_identity(n)
    if arrays is None:
        return None
    phase, z, x, destab_phase, destab_z, destab_x = arrays
    tableau = object.__new__(ExtendedTableau)
    tableau.__dict__.update(
        num_qudits=n, dimension=d, phase_vector=phase, z_block=z, x_block=x, destab_phase_vector=destab_phase,
        destab_z_block=destab_z, destab_x_block=destab_x)
    tableau._fast_key = (x, z, phase, destab_x, destab_z, destab_phase, d, n, (d, d, 1) if d % 2 else (d, 2 * d, 2))
    return tableau


def _fresh_tableau(initial):
    """
    copy.deepcopy(initial), with the answer of its _fast_params cached, when that answer is the
    kernels' parameters: the kernels on, an ExtendedTableau whose copies run no hook (plain_copies), an int dimension that they take,
    an int number of qudits n, and a state of its six arrays, distinct, C-contiguous, int64 and of
    _fast_params' shapes, besides values that deepcopy keeps as they are.  The copies are then
    distinct, writeable and aligned too.  Else None, and the caller deep-copies.
    """
    if (not _tableau_prime.JIT_ENABLED or type(initial) is not ExtendedTableau
            or not _tableau_prime.plain_copies()):
        return None
    state = initial.__getstate__()
    native = _backend._native()
    if native is not None:
        # This function's checks, copies and tableau in one call where it takes the state.
        made = native.fresh_tableau(state, ExtendedTableau, _TABLEAU_ARRAYS, _ATOMIC_TYPES)
        if made is not None:
            return made or None
    n = state.get("num_qudits")
    d = state.get("dimension")
    if type(n) is not int or type(d) is not int or not 2 <= d < 2 ** 31 or (d % 2 == 0 and d != 2):
        return None
    arrays = [state.get(key) for key in _TABLEAU_ARRAYS]
    # The checks and the copies below in one call, for arrays of NumPy's own int64 dtype.
    copies = None if native is None else native.tableau_copies(*arrays, n)
    if copies is None:
        square, row = (n, n), (n,)
        for array, shape in zip(arrays, (square, square, row, square, square, row)):
            if (type(array) is not np.ndarray or array.dtype != _INT64 or array.shape != shape
                    or not array.flags.c_contiguous):
                return None
        if len(set(map(id, arrays))) != 6:
            return None
    if len(state) != 8:
        # Besides the six arrays, only values that deepcopy keeps as they are.
        for key, value in state.items():
            if key not in _TABLEAU_ARRAYS and type(value) not in _ATOMIC_TYPES:
                return None
    if copies is None:
        copies = [array.copy() for array in arrays]
    state.update(zip(_TABLEAU_ARRAYS, copies))
    tableau = object.__new__(ExtendedTableau)
    tableau.__dict__.update(state)
    tableau._fast_key = (*copies, d, n, (d, d, 1) if d % 2 else (d, 2 * d, 2))
    return tableau


class _SingleShotResults:
    """One result per round, grouped independently of the mutable flat list returned by simulate."""

    __slots__ = ("groups",)

    def __init__(self, groups):
        self.groups = groups

    def results(self) -> list:
        return [[[result] for result in group] for group in self.groups]


class _ReferenceRecords:
    """
    The measurements of a reference shot that `TableauRunner.run_records` ran, as arrays: each
    measurement's slot in the program's results (its qudit position), the qudit index its result
    holds, its outcome and whether it was deterministic, in circuit order.  `results` makes the
    nested lists of MeasurementResult that the gate-by-gate loop of Program._run_tableau makes.
    """

    def __init__(self, num_qudits: int, measured: dict | None, slots: np.ndarray, ops: np.ndarray,
                 values: np.ndarray, deterministic: np.ndarray, qudit_of: np.ndarray | None = None):
        self.num_qudits = num_qudits
        # The qudit index of each measuring operation's result, by operation, or (measured None) of
        # each measurement here, in qudit_of.
        self.measured = measured
        self.qudit_of = qudit_of
        self.slots = slots
        self.ops = ops
        self.values = values
        self.deterministic = deterministic

    def results(self) -> list:
        """The program's measurement_results: per qudit, per round, the one shot's MeasurementResult."""
        results = [[] for _ in range(self.num_qudits)]
        if self.measured is None:
            indices = self.qudit_of.tolist()
        else:
            indices = list(map(self.measured.__getitem__, self.ops.tolist()))
        for qudit_index, deterministic, value in zip(indices, self.deterministic.tolist(), self.values.tolist()):
            results[qudit_index].append([MeasurementResult(qudit_index, deterministic, value)])
        return results

    def max_rounds(self) -> int:
        """The most measurements of one qudit: the second size of Program._results_to_array's array."""
        if not self.slots.shape[0]:
            return 0
        return int(np.bincount(self.slots, minlength=self.num_qudits).max())

    def draws(self) -> int:
        """The number of random measurements, each of which drew its outcome."""
        return int(self.deterministic.shape[0] - np.count_nonzero(self.deterministic))

    def reference(self, record_qudit: np.ndarray, dimension: int) -> np.ndarray | None:
        """
        The outcomes mod q in the order of records on the qudits `record_qudit`, when that is the
        order of the measurements here (it is for records of the same circuits), else None.
        """
        if not same_array(self.slots, record_qudit):
            return None
        return self.values % dimension


class _FlatShotRecords:
    """The measurements of a shot of Program._flat_shot, made into the nested lists of results when they are read."""

    __slots__ = ("num_qudits", "records")

    def __init__(self, num_qudits: int, records):
        self.num_qudits = num_qudits
        self.records = records

    def results(self) -> list:
        """The program's measurement_results: per qudit, per round, the one shot's MeasurementResult."""
        groups = [[] for _ in range(self.num_qudits)]
        self.records.results(MeasurementResult, _fast_result_class(MeasurementResult), groups, False)
        return groups


class _LazyWeyl:
    """The tableau after a shot of Program._parted_shots, made from its records when it is first read."""

    __slots__ = ("num_qudits", "dimension", "records")

    def __init__(self, num_qudits: int, dimension: int, records):
        self.num_qudits = num_qudits
        self.dimension = dimension
        self.records = records

    def materialize(self) -> WeylTableau:
        tableau = WeylTableau(self.num_qudits, self.dimension)
        tableau.z_block, tableau.x_block, tableau.phase_vector = self.records.weyl_blocks()
        return tableau


class _FrameShots:
    """The records of the frame shots after the reference shot, piece by piece, for the array samplers."""

    def __init__(self, stream: _FrameStream, reference: np.ndarray):
        self.stream = stream
        self.reference = reference
        self.dimension = stream.plan.dimension
        self.shots = stream.plan.shots
        self.alignment = stream.block
        # A piece holds an int32 record per M, M_X and RESET per shot.
        self.bytes_per_record = 4
        self.measurement_rows = stream.plan.measurement_rows
        self.num_records = stream.plan.num_records
        self._buffer = None

    @property
    def position(self) -> int:
        return self.stream.position

    def next(self, count: int) -> np.ndarray:
        """The records of the next `count` shots, (num_records, count) int32, valid until the next call."""
        if self._buffer is None or self._buffer.shape[1] != count:
            self._buffer = None  # frees the old buffer before the new one is allocated
            self._buffer = np.empty((self.num_records, count), dtype=np.int32)
        return self.stream.run(self.position + count, self._buffer)


class _TableauShots:
    """
    The records of the shots after the reference shot, piece by piece, run on the tableau, for a
    program that does not start in a computational basis state.  Each piece continues the random
    draws of the last, so the pieces give the shots that one tableau run would.
    """

    def __init__(self, program, shots: int, reference_results, reference_tableau, slots, measurement_rows,
                 reference: np.ndarray):
        self.program = program
        self.shots = shots
        self.reference_results = reference_results
        self.reference_tableau = reference_tableau
        self.slots = slots
        self.measurement_rows = measurement_rows
        self.reference = reference
        self.dimension = reference_tableau.dimension
        self.num_records = len(slots)
        self.alignment = 1
        # A piece builds a MeasurementResult per record per shot, about 113 bytes each, and a list
        # of the values: its pieces hold fewer shots than the frame simulator's.
        self.bytes_per_record = 128
        self.position = 0

    def next(self, count: int) -> np.ndarray:
        """The shifts (value - reference value) mod q of the next `count` shots, (num_records, count) int64."""
        values = np.zeros((self.num_records, 0), dtype=np.int64)
        if count:
            results = _under_program(self.program, self._simulate, count)
            values = np.array([[r.measurement_value for r in results[q][m]] for q, m in self.slots],
                              dtype=np.int64).reshape(self.num_records, count)
        self.position += count
        return (values - self.reference[:, None]) % self.dimension

    def _simulate(self, count):
        program = self.program
        try:
            program._simulate_tableau(SimulationOptions(shots=count))
            return program.measurement_results
        finally:
            # The program's state is the reference shot's, as after the frame simulator.
            program.measurement_results = self.reference_results
            program.stabilizer_tableau = self.reference_tableau


# The frame samplers run their shots on the packed kernels of sdim.frame_packed at these
# dimensions, where they give the same values as the int64 kernel faster; False turns them off.
_PACKED_FRAME = True
_PACKED_DIMENSIONS = (2, 3)
# The detector samplers draw only the noise events when the frame's random fills reach no detector
# or observable (see sdim.frame_events; at q > 2 with the C++ extension only); False turns this off.
_EVENT_FRAME = True


def _packing_pays(stream) -> bool:
    """Whether the packed frame kernel is expected to be faster on stream (see sdim.frame_packed)."""
    from . import frame_packed
    return frame_packed.packing_pays(stream)


# Ops times shots up to which the int64 kernel of sdim._native takes a few milliseconds at most.
_SMALL_FRAME_WORK = 1 << 20


def _small_without_numba(plan) -> bool:
    """
    Whether to run a q = 3 frame with the int64 kernel of sdim._native rather than the packed one,
    which is numba's and would cost more to load than the whole run.  The records are the same.  With the samplers of
    sdim._streams only dense circuits come here.  On random encoders of 300 and 1,000 qudits the int64 kernel took 1.2 to 1.5
    times as long as the packed one, at 1,000 to 100,000 shots.
    """
    return (plan.dimension == 3 and "numba" not in _sys.modules and _backend._native() is not None
            and (_streams.EVENTS or plan.op.shape[0] * plan.shots <= _SMALL_FRAME_WORK))


def _measured_rows(circuits: list) -> np.ndarray:
    """The places of the M and M_X records among the records of the circuits, which RESET has too."""
    forward = _sdim_module("_frame_forward")
    kinds = []
    for circuit in circuits:
        try:
            fields = forward._store_fields(circuit)
        except forward._Unusual:
            fields = None
        gates = (np.array([op.gate_id for op in circuit.operations], dtype=np.int64) if fields is None
                 else np.asarray(fields[0][0]))
        kinds.append(gates[(gates >= 14) & (gates <= 16)])
    return np.flatnonzero(np.concatenate(kinds) != 16) if kinds else np.zeros(0, dtype=np.int64)


def _shifts(rows: np.ndarray, reference: np.ndarray, dimension: int) -> np.ndarray:
    """The shifts (value - reference value) mod q of rows of shots, as the frame kernels give them: a row for each record."""
    rows -= reference
    rows %= dimension
    return np.ascontiguousarray(rows.T, dtype=np.int32)


def _bit_packed_compute(compute, widths):
    """
    A compute function of _ArraySampler that writes the rows of `compute` (0 or 1 per entry, as
    uint8) bit-packed: column k is bit k % 8 of byte k // 8, as numpy.packbits with
    bitorder="little" packs them.
    """
    def packed_compute(records, outs):
        n = outs[0].shape[0]
        parts = tuple(np.empty((n, width), dtype=np.uint8) for width in widths)
        compute(records, parts)
        for out, part in zip(outs, parts):
            if out.shape[1]:
                out[...] = np.packbits(part, axis=1, bitorder="little")
    return packed_compute


# The first shot count that no int64 holds (see Program._array_sampler).
_BEYOND_INT64 = 2 ** 63


class _ArraySampler:
    """
    Returns the rows of a call's shots in order, `take(count)` at a time, for the array samplers.

    The shot source simulates pieces of at most `piece` shots, each starting at a multiple of its
    alignment (the frame kernel's block), so the values do not depend on how the rows are taken.
    A take that ends inside a block simulates the whole block and keeps the rows it does not
    return for the next take: at most one block of rows.  With `zeroed`, the rows that `compute`
    gets are zeros on entry (the DEM sampler adds into them).
    """

    def __init__(self, source, compute, widths, dtype: np.dtype, piece: int, zeroed: bool = False, *, warm_output=False):
        self.source = source
        self.compute = compute
        self.widths = widths
        self.dtype = dtype
        self.piece = piece
        # Without `zeroed`, compute writes every value of the rows it gets.
        self.alloc = _backend.output_zeros if zeroed else _backend.output_empty
        self.warm_output = warm_output
        self.shots = source.shots
        self.returned = 0
        self.rest = None

    def take(self, count: int) -> tuple:
        source = self.source
        whole = self.rest is None and 0 < count <= self.piece and count == source.shots - source.position
        if whole and self.warm_output:
            first, warm = _backend.output_empty_warm((count, self.widths[0]), self.dtype)
            outs = first, *(self.alloc((count, width), dtype=self.dtype) for width in self.widths[1:])
            self.compute(source.next(count), outs, warm)
            self.returned += count
            return outs
        outs = tuple(self.alloc((count, width), dtype=self.dtype) for width in self.widths)
        if whole:
            # All the remaining shots in one piece: what the loop below does for them.
            self.compute(source.next(count), outs)
            self.returned += count
            return outs
        done = 0
        if self.rest is not None:
            rest, used = self.rest
            k = min(count, rest[0].shape[0] - used)
            for out, part in zip(outs, rest):
                out[:k] = part[used:used + k]
            used += k
            done = k
            self.rest = (rest, used) if used < rest[0].shape[0] else None
        source = self.source
        alignment = source.alignment
        while done < count:
            remaining = count - done
            left = source.shots - source.position
            n = min(self.piece, remaining if remaining == left else remaining // alignment * alignment)
            if n:
                self.compute(source.next(n), tuple(out[done:done + n] for out in outs))
                done += n
                continue
            m = min(-(-remaining // alignment) * alignment, left)
            parts = tuple(self.alloc((m, width), dtype=self.dtype) for width in self.widths)
            self.compute(source.next(m), parts)
            for out, part in zip(outs, parts):
                out[done:] = part[:remaining]
            self.rest = (parts, remaining)
            done = count
        self.returned += count
        return outs

    def chunks(self, chunk_size: int):
        """Yields the outputs of the remaining rows, chunk_size rows at a time (the last chunk may be shorter)."""
        while self.returned < self.shots:
            outs = self.take(min(chunk_size, self.shots - self.returned))
            yield outs if len(outs) > 1 else outs[0]


class _FallbackArraySampler(_ArraySampler):
    def take(self, count: int) -> tuple:
        # Iterators take their first chunk after setup, possibly on another thread.
        with _backend._without_native():
            return super().take(count)


@_as_dataclass(init=False, repr=False, eq=False)
class SimulationOptions:
    """The options of one Program.simulate call, under the names of its arguments."""
    shots: int = 1
    show_measurement: bool = False
    record_tableau: bool = False
    force_tableau: bool = False
    verbose: bool = False
    show_gate: bool = False
    exact: bool = False
    raw_detector_output : bool = False

    # The methods @dataclass made (see sdim._records).
    def __init__(self, shots: int = 1, show_measurement: bool = False, record_tableau: bool = False, force_tableau: bool = False, verbose: bool = False, show_gate: bool = False, exact: bool = False, raw_detector_output: bool = False):
        self.shots = shots
        self.show_measurement = show_measurement
        self.record_tableau = record_tableau
        self.force_tableau = force_tableau
        self.verbose = verbose
        self.show_gate = show_gate
        self.exact = exact
        self.raw_detector_output = raw_detector_output

    __init__.__annotations__["return"] = None

    __repr__ = _dataclass_repr("SimulationOptions", ("shots", "show_measurement", "record_tableau", "force_tableau", "verbose", "show_gate", "exact", "raw_detector_output"))
    __eq__ = _dataclass_eq("SimulationOptions", ("shots", "show_measurement", "record_tableau", "force_tableau", "verbose", "show_gate", "exact", "raw_detector_output"))


_SIMULATION_OPTIONS = SimulationOptions
_SIMULATION_OPTIONS_INIT = SimulationOptions.__init__


def _table_content(table, num_qudits: int):
    """
    A key for the content of a pauli_probs dict, for `Program._build_ir`: (num_qudits, then each
    item as its key's type and value, its value's type and repr, in order), or None for a table
    that is not a plain dict or whose items do not give one.  Two tables with equal keys are
    read the same by `pauli_table_sampler`.
    """
    if type(table) is not dict:
        return None
    try:
        key = (num_qudits, tuple((type(k), k, type(v), repr(v)) for k, v in table.items()))
        hash(key)
    except Exception as caught:
        if raised_by_signal_handler(caught):
            raise
        return None
    return key


# The fields of an instruction that a frame sampler call reads, directly or through the reference
# shot on the tableau, besides its params (see _FrameCache).
_INSTRUCTION_FIELDS = operator.attrgetter("gate_name", "qudit_index", "target_index", "gate_id", "name")
_INSTRUCTION_PARAMS = operator.attrgetter("params")
_PLAIN_PARAM_TYPES = (int, float, str, bool, type(None))
_PLAIN_TYPE_SET = frozenset(_PLAIN_PARAM_TYPES)
_DICT_TYPE_SET = frozenset((dict,))


def _plain_params(params) -> bool:
    """Whether params is a dict whose values are all of _PLAIN_PARAM_TYPES (copied with dict.copy, compared with ==)."""
    return type(params) is dict and _PLAIN_TYPE_SET.issuperset(map(type, params.values()))


def _all_plain(params: list) -> bool:
    """all(map(_plain_params, params)), checked in C: thousands of params dicts in a fraction of the time."""
    return (_DICT_TYPE_SET.issuperset(map(type, params))
            and _PLAIN_TYPE_SET.issuperset(map(type, chain.from_iterable(map(dict.values, params)))))


def _store_params_snapshot(store, count: int):
    """The native snapshot of the plain params and small Pauli tables of the store's first `count` blocks, or None."""
    native = _backend._native()
    snapshot = getattr(native, "store_frame_params", None) or getattr(native, "store_params_snapshot", None)
    return None if snapshot is None else snapshot(store.params_list(count), count)


class _LoopSnapshot:
    """
    What _FrameCache keeps of the params of a store that holds its loops: its rows, the arrays they
    point into (which are replaced when the loops are written out, and only grow until then), and
    the store_params_snapshot of the params dicts in the rows.  Sums of records that the store has as numbers
    are not in the list, since nothing changes a number in a store.
    """

    __slots__ = ("rows", "listed", "arrays")

    def __init__(self, store, listed: list):
        self.rows, self.listed = bytes(store.rows), listed
        self.arrays = store.qudits, store.targets, store.heads, store.terms, store.term_ends

    @staticmethod
    def params(store):
        """Per row of the store its params dict, None for a loop and for a sum held as numbers; or None."""
        native = _backend._native()
        if not store.folded or store.pending or store.odd or not hasattr(native, "store_sums"):
            return None
        return native.store_params_list(store, len(store.rows) >> 5, False)

    @classmethod
    def of(cls, store):
        """The snapshot of a store, or None where it holds no loop or other params than plain ones."""
        params = cls.params(store)
        if params is None:
            return None
        dicts = [p for p in params if p is not None]
        listed = _backend._native().store_frame_params(dicts, len(dicts))
        return None if listed is None else cls(store, listed)

    def same(self, store) -> bool:
        params = self.params(store)
        if params is None or len(params) << 5 != len(self.rows):
            return False
        dicts = [p for p in params if p is not None]
        return _backend._native().store_params_same(dicts, len(dicts), self.listed)

    def blocks(self) -> list:
        """The calls of the store as it was, with the loops written out and params dicts of their own."""
        frozen = _OperationStore()
        rows = np.frombuffer(self.rows, dtype=_ROW_TYPE).copy()
        params = iter(_listed_params(self.listed))
        for row, (gate, param) in enumerate(zip(rows["gate"].tolist(), rows["param"].tolist())):
            if gate == -1 or (param <= -2 and gate in (19, 20)):
                continue
            own = next(params)
            rows["param"][row] = len(frozen.params) if own else -1
            if own:
                frozen.params.append(own)
        frozen.rows = bytearray(rows.tobytes())
        frozen.qudits, frozen.targets, frozen.heads, frozen.terms, frozen.term_ends = self.arrays
        frozen.folded = True
        return frozen._tuples()


def _listed_params(listed: list) -> list:
    """The params dicts that a store_params_snapshot lists: per block its size, then its keys and values."""
    dicts, at = [], 0
    while at < len(listed):
        end = at + 1 + 2 * listed[at]
        dicts.append(dict(zip(listed[at + 1:end:2], listed[at + 2:end:2])))
        at = end
    return dicts


def _same_parameter_key(a, b) -> bool:
    """Tuple coordinates must keep their scalar types. A custom tuple may also change its iteration."""
    if type(a) is not type(b):
        return False
    if type(a) is tuple:
        return a is b or _same_value(a, b)
    return not issubclass(type(a), tuple) and a == b


def _same_value(a, b) -> bool:
    """Whether two parameter values are equal: dicts, lists and tuples item by item, arrays by dtype, shape and entries."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and bool(same_array(a, b))
    if isinstance(a, dict):
        # Tuple keys in a Pauli table can compare equal after replacing an integer coordinate
        # with a bool or float. The table reader distinguishes these, so the snapshot must too.
        return (len(a) == len(b)
                and all(_same_parameter_key(k, j) for k, j in zip(a, b))
                and all(_same_value(x, y) for x, y in zip(a.values(), b.values())))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, _PLAIN_PARAM_TYPES) or isinstance(a, np.generic):
        return bool(a == b) or (a != a and b != b)
    return a is b


def _tableau_arrays(tableau) -> tuple:
    """The state of a tableau that a shot starts from: its type, size and arrays (see _FrameCache)."""
    arrays = (getattr(tableau, "x_block", None), getattr(tableau, "z_block", None),
              getattr(tableau, "phase_vector", None), getattr(tableau, "destab_x_block", None),
              getattr(tableau, "destab_z_block", None), getattr(tableau, "destab_phase_vector", None))
    return type(tableau), tableau.num_qudits, tableau.dimension, arrays


class _SparseArray:
    """A large int64 array of a cached tableau kept as its nonzero entries (see _compact_tableau)."""

    __slots__ = ("dtype", "shape", "index", "values")

    def __init__(self, array: np.ndarray):
        flat = array.reshape(-1)
        self.dtype = array.dtype
        self.shape = array.shape
        self.index = np.ascontiguousarray(np.flatnonzero(flat), dtype=np.int64)
        self.values = np.ascontiguousarray(flat[self.index], dtype=np.int64)

    def equals(self, x) -> bool:
        """Whether x is an ndarray of this dtype and shape with these entries."""
        if type(x) is not np.ndarray or x.dtype != self.dtype or x.shape != self.shape:
            return False
        from ._backend import _native
        module = _native()
        if module is not None and hasattr(module, "same_sparse") and x.flags.c_contiguous:
            return bool(module.same_sparse(x.reshape(-1), self.index, self.values))
        flat = x.reshape(-1)
        return int(np.count_nonzero(flat)) == self.index.shape[0] and same_array(flat[self.index], self.values)


def _compact_tableau(arrays: tuple) -> tuple:
    """
    A result of _tableau_arrays to compare against (_same_tableau): its large, mostly zero int64
    arrays (a basis state's blocks) as _SparseArray, so that a comparison reads the other side only.
    """
    def compact(x):
        if (type(x) is np.ndarray and x.dtype == np.int64 and x.nbytes > 1 << 16
                and 4 * int(np.count_nonzero(x)) < x.size):
            return _SparseArray(x)
        return x
    return arrays[:3] + (tuple(compact(x) for x in arrays[3]),)


def _same_bytes():
    """sdim._native.same_bytes, or None without the extension."""
    from ._backend import _native
    module = _native()
    return getattr(module, "same_bytes", None) if module is not None else None


def _same_tableau(a: tuple, b: tuple) -> bool:
    """Whether two results of _tableau_arrays are equal, arrays compared by dtype, shape and entries."""
    if a[:3] != b[:3]:
        return False
    native = _backend._native()
    if native is not None:
        # The loop below in one call, where it is sure of the answer (else -1).
        same = native.same_small_int_arrays(np.ndarray, a[3], b[3], 1 << 16)
        if same >= 0:
            return bool(same)
    for x, y in zip(a[3], b[3]):
        if x is None or y is None:
            if x is not y:
                return False
        elif type(y) is _SparseArray:
            if not y.equals(x):
                return False
        elif type(x) is not np.ndarray or type(y) is not np.ndarray or x.dtype != y.dtype or x.shape != y.shape:
            return False
        elif x.dtype.kind in "iub" and x.nbytes <= 1 << 16:
            # Integer entries are equal exactly when their bytes are; cheaper than array_equal when small.
            if x.tobytes() != y.tobytes():
                return False
        elif x.dtype.kind in "iub" and x.flags.c_contiguous and y.flags.c_contiguous and _same_bytes() is not None:
            # A large tableau: one memcmp, without array_equal's temporary.
            if not _same_bytes()(x, y):
                return False
        elif not same_array(x, y):
            return False
    return True


def _checked_by_reading(circuits) -> bool:
    """Whether this is one circuit whose text was read as an object, with only Clifford gates. Its sums are of records that are there."""
    return type(circuits) is list and len(circuits) == 1 and (store := _open_store(circuits[0])) is not None and _read_as_clifford(store)


def _read_as_clifford(store) -> bool:
    """Whether the store is that of a text that was read as an object, with only gates that a Program runs."""
    unread = store.unread       # which another thread may take away
    return unread is not None and not unread[1][0].has_gate(_NON_CLIFFORD_BYTES)


def _store_blocks(store) -> int:
    """store.count(), with its loops left as they are."""
    return store._written_rows() if store.folded and not store.pending else store.count()


def _operation_count(circuit) -> int:
    """len(circuit.operations), with the loops of a store left as they are."""
    store = _open_store(circuit)
    return len(store if store is not None and store.folded else _backend.compile_operations(circuit))


def _sizes(circuits) -> list:
    """What tells whether a circuit held as a store has changed: (circuit, store, qudits, dimension, gate data, operations) of each."""
    return [(c, _open_store(c), c.num_qudits, c.dimension, c.gate_data, _operation_count(c)) for c in circuits]


_FIXED_TYPES = frozenset({float, int, bool, str, type(None)})


def _store_params_can_change(store) -> bool:
    """Whether an open store has a param that its owner can change in place, such as the dict of pauli_probs."""
    if store.unread is not None:
        return False            # nobody has the params of a text before the store is read
    for value in store.params:
        if type(value) not in _FIXED_TYPES and not (type(value) is tuple and _FIXED_TYPES.issuperset(map(type, value))):
            return _sdim_module("_frame_forward")._params_can_change(store)
    return False


# The last _FrameCache made for a program of one circuit held as a store (see _FrameCache): one
# slot, so it holds at most one circuit's build besides the programs' own caches, until the next
# reference shot on such a circuit lets go of it (see Program._frame_shots).
_SHARED_FRAME_CACHE = [None]
# False keeps every program to its own cache (the tests' oracle of a fresh program).
_SHARE_FRAME_CACHES = True
# A program's first call of an array sampler keeps its _FrameCache (see Program._frame_shots) where
# _frame_cache_bytes estimates it at most this size; 0 keeps caches from the second call on only.
# _FIRST_CALL_CACHE_CAP is the cap it ships, is tested and is documented with.
_FIRST_CALL_CACHE_CAP = 64 << 20
_FIRST_CALL_CACHE_BYTES = _FIRST_CALL_CACHE_CAP
# A first call keeps its cache only where the arrays of its frame plan take at least this many
# bytes (see _frame_plan_bytes): a smaller plan comes from a call of about 2 ms or less, where the
# cache's fixed cost (about 0.05 ms) would be a larger share of a single use than 3%.
_FIRST_CALL_CACHE_MIN_PLAN_BYTES = 512 << 10
# Whether _frame_shots may run its first-call setup in one pass (see Program._fused_reference).
_FUSED_FRAME = True
# Whether that pass makes its runner program, IR and frame plan in one native call (else in one
# native call each, with the steps between them here).
_NATIVE_FUSED_PREP = True
# Whether _fused_reference runs the reference shot of a pending default tableau at q = 2 on a
# LazyTableau (False: on the int64 arrays of a fresh default tableau, the same results and tableau).
_LAZY_REFERENCE = True
# Whether calls run a cached reference shot again before they make the model of its outcomes (see
# _model_is_due), with the same outcomes. False makes the model at once at q = 2, and at q > 2 runs the
# shot on the tableau until the model is due.
_REPLAY_REFERENCE = True
# Whether _fused_reference has sdim._native build the detectors and their linear rows (see _store_detectors).
_NATIVE_FRAME_DETECTORS = True
# The first call of a packed frame sampler sets it up in one call of sdim._native (see
# sdim.frame_packed.native_setup); False keeps the Python set-up.
_NATIVE_PACKED_SETUP = True
# (weak reference to the circuit, number of instructions) of the last _frame_shots on a single
# circuit held as a store.
_LAST_FRAME_STORE = [None]


def _seen_again(slot, circuit, size) -> bool:
    """Whether `slot` holds (circuit, size), the circuit by weak reference; then puts them in it."""
    last = slot[0]
    try:
        slot[0] = (weakref.ref(circuit), size)
    except TypeError:               # a Circuit subclass without weak references
        slot[0] = None
        return False
    return last is not None and last[0]() is circuit and last[1] == size


def _seen_last(slot, circuit, size) -> bool:
    """Whether `slot` holds (circuit, size), as _seen_again tells, without changing it."""
    last = slot[0]
    return last is not None and last[0]() is circuit and last[1] == size


def _frame_plan_bound(counts, num_qudits) -> int:
    """
    An upper bound of _frame_plan_bytes for circuits of `counts` instructions on `num_qudits`
    qudits, known before the IR is built: the IR has at most one row per instruction, and each of
    the plan's arrays has at most one entry of at most 8 bytes per row, or per qudit (z_live0).
    """
    return 8 * (12 * sum(counts) + int(num_qudits))


def _shared_frame_cache(circuits):
    """The shared _FrameCache of `circuits` (a program's list), or None.  The caller checks that it matches."""
    cache = _SHARED_FRAME_CACHE[0]
    if _SHARE_FRAME_CACHES and cache is not None and len(circuits) == 1 and cache.circuits[0][0] is circuits[0]:
        return cache
    return None


def _frame_cache_bytes(plan, circuits, plan_bytes=None) -> int:
    """
    An upper estimate of the memory a _FrameCache of `plan` holds for a pending default tableau,
    native buffers included (see its memory paragraph): 4 times the plan's arrays (with the IR,
    noise tables, detectors and packed layout made from the same operations), about 300 bytes per
    instruction listed or block of a store (the snapshot), and 128 KiB.  The default tableau of n
    qudits is made only if asked (see _FrameCache.initial); its 4 n**2 + 2 n int64 are not counted,
    nor is the affine model, which has its own bound (see sdim._reference_affine).
    """
    if plan_bytes is None:
        plan_bytes = _frame_plan_bytes(plan)
    return 4 * plan_bytes + (128 << 10) + 300 * _frame_cache_items(circuits)


def _frame_plan_bytes(plan) -> int:
    """The bytes of the arrays of a frame plan."""
    return sum(value.nbytes for value in vars(plan).values() if type(value) is np.ndarray)


def _frame_cache_items(circuits) -> int:
    """The instructions listed, or blocks of a store, in `circuits`: what a _FrameCache snapshots."""
    total = 0
    for circuit in circuits:
        store = _open_store(circuit)
        total += _store_blocks(store) if store is not None else len(circuit.operations)
    return total


class _FrameCache:
    """
    What the array samplers keep between calls of one Program (see Program._frame_shots).

    A call of `sample_detectors`, `iter_detectors`, `sample_measurements` or `iter_measurements`
    runs the reference shot on the tableau, builds the IR, checks the detectors and prepares the
    frame plan.  None of that depends on the call's arguments or random draws except the reference
    shot's outcomes, which come from Python's `random` module.  The cache keeps what the call built,
    together with a snapshot of everything it was built from:

    * every circuit, its size, dimension and gate data, and the fields of each instruction
      (gate_name, qudit_index, target_index, gate_id, name, params), with a copy of each params
      dict, so a change to a circuit, an instruction or its params is seen.  A circuit whose
      instructions have not been made (its `_OperationStore`, see sdim.circuit) is held as the
      store and its number of blocks instead: nothing outside the store holds its blocks or their
      params dicts, so while the store stays the circuit's, open and of that size, its
      instructions are unchanged, and the copies of the params see a change to an object that
      a params dict holds (a pauli_probs table, a prob_dist).  Where every params dict of a store
      has str keys and values of _PLAIN_PARAM_TYPES, which cannot change, the frame cache holds
      one list of their sizes, keys and values instead of copies (see snapshot_and_kind), and
      sdim._native compares the dicts with it, as == does but with a value's type counted.
      It can include copies of small `pauli_probs` tables with immutable entries, comparing
      their keys in insertion order. Larger or mutable tables use the general deep copy.
    * the program's initial tableau, copied (the default tableau, where it was still pending, made
      only when a comparison or a reference shot needs it: see the initial property).
    * the number of qudits and the dimension of the current tableau, which size the IR.

    A later call uses the cache only when all of these are unchanged, and then builds nothing.
    The cache is made at a program's first call where the initial tableau is still the pending
    default one (no copy of it is made), the frame plan's arrays take at least
    _FIRST_CALL_CACHE_MIN_PLAN_BYTES (512 KiB), and _frame_cache_bytes estimates it at most
    _FIRST_CALL_CACHE_BYTES (_FIRST_CALL_CACHE_CAP, 64 MiB; 0 turns first-call caches off);
    otherwise at the second call on the same circuits, as before.
    The last cache made for a program of one circuit held as a store is also kept for every
    program (see _shared_frame_cache): a new Program of that circuit uses it under the same check,
    so `Program(circuit).sample_detectors(...)` in a loop builds once.  That one slot holds the
    cache and its circuit until a call on another such circuit replaces it.

    Memory: a tuple of fields and a params id per operation (none for a store), a copy of each
    params dict (for a store of plain params, one list of their sizes, keys and values), the IR, frame
    plan, noise tables and packed layout (some of them native buffers, outside tracemalloc), the
    detectors, the states of `random` before and after the reference shot (about 25 KB each), and a
    copy of the initial tableau (4 n**2 + 2 n int64 for n qudits; for a pending
    default tableau, made only when needed).  Measured as RSS after the calls of every sampler on
    a store at d = 17 and 21, a cache holds 2.4 to 3.3 times the plan's arrays at q = 2 and 1.5
    to 2.2 times at q = 3: 50 to 56 MB on the unrotated d = 21 surface code at q = 2 (282,414
    instructions, 17 MB of plan arrays) and 23 to 27 MB at d = 17; a circuit of listed
    instructions adds 155 to 170 bytes per instruction.  _frame_cache_bytes is 1.3 to 2.9 times
    those, so no first-call cache is above the cap.  The affine model of the reference shot, which
    a measurement call adds (see _affine_reference), is bounded by sdim._reference_affine's
    _MAX_ENTRIES.  A reused call frees the results and tableau of the shot before it until they
    are read.

    The reference shot draws `random.choice(range(q))` once per random measurement (q the
    dimension), and how many measurements are random does not depend on the outcomes.  The cache
    checks that model once, at its first use (see draws_hold), so a call that is never followed
    does not pay for it: the draws, replayed on a copy of the state the reference shot started
    from, end in the state it left; a cache that fails is not used.  A call using it then replays
    the same draws, so the `random` module ends in the state the reference shot would leave.
    Detectors and observables are computed from the frame's shifts, which the reference outcomes
    do not enter, so their values are those of a call that ran the reference shot.  The reference
    outcomes themselves (`measurement_results`, the final `stabilizer_tableau`, and the records of
    `sample_measurements`) are computed when they are read (see Program._settle_reference), from
    the snapshot and the state of `random` before the call, so they are exactly the outcomes the
    call would have computed.
    """

    def __init__(self, circuits, fields, params, param_copies, initial, size, ir_array, detector_info,
                 noise_model, plan, draws, state_before, reference, all_plain=None):
        self.circuits = circuits          # [(circuit, num_qudits, dimension, gate_data)]
        self.fields = fields              # per circuit, _INSTRUCTION_FIELDS and params ids (see snapshot)
        self.params = params              # the distinct params objects, and their copies
        self.param_copies = param_copies
        # Per circuit, the store_params_snapshot of an open store whose params it lists, which are not
        # in params (see snapshot_and_kind), else None; () where there is none.
        self.store_params = ()
        # Whether the extension was there.  A cache made in a moment without it is slower, so matches then says no.
        self.native = _backend._native() is not None
        # The params that are dicts of plain values (compared with ==), and the others.  all_plain,
        # where given, is _all_plain(params), from snapshot_and_kind.
        if all_plain is None:
            all_plain = _all_plain(params)
        if all_plain:
            self.params_by_kind = (list(params), list(param_copies), [], [])
        else:
            plain = list(map(_plain_params, params))
            self.params_by_kind = ([p for p, k in zip(params, plain) if k],
                                   [c for c, k in zip(param_copies, plain) if k],
                                   [p for p, k in zip(params, plain) if not k],
                                   [c for c, k in zip(param_copies, plain) if not k])
        # (deep copy of the initial tableau, its _tableau_arrays compacted), or None where the initial
        # tableau was a PendingIdentity (see pending_size and the initial property).
        self._initial = initial
        self.size = size                  # (num_qudits, dimension) of the current tableau
        self.ir_array = ir_array
        self.detector_info = detector_info
        self.noise_model = noise_model
        self.plan = plan
        self.draws = draws                # random.choice(range(q)) calls of the reference shot
        self.state_before = state_before  # random.getstate() before the reference shot it ran
        # random.getstate() after it, and whether replaying the draws on state_before ends there:
        # None until the cache's first use checks it (see draws_hold).
        self.state_after = None
        self.draws_held = None
        # Whether its outcomes are fixed and nothing was drawn (see Program._composite_frame_shots).
        self.fixed = False
        # The native records of that shot, for its results and its tableau. None if it ran on the tableau.
        self.records = None
        # Its _random_state_key, made when the cache is used (see Program._cached_frame_shots):
        # False until then, True after a first use that left _mt_reader unchecked.
        self.state_key = False
        self.reference = reference        # its outcome of each record mod q
        self.detector_program = None      # the _DetectorProgram of the cached detectors
        # What the samplers make of the plan whatever the number of shots: _FrameStream.noise,
        # PackedFrameShots.layout, and the PackedTargets of the detector program.
        self.stream_noise = None
        self.packed_layout = None
        self.packed_targets = None
        # The records of the reference shot's random measurements, in the order of its draws (None
        # where unknown), and the model of its outcomes as a function of the draws, made at the
        # first call that needs other outcomes (an AffineReference, False where there is none;
        # see sdim._reference_affine): made whole, then set by one assignment.  The rows come from
        # record_flags, the (slots, deterministic) arrays of the shot's _ReferenceRecords, when the
        # model is made (see model_rows).
        self.random_rows = None
        self.record_flags = None
        self.affine = None
        # The calls so far that ran the shot again for their outcomes (see Program._replayed_reference), and
        # the groups of equal records at q > 2, None until counted (see _model_is_due).
        self.replays = 0
        self.record_groups = None
        # The blocks of 64 bytes that such a run adds up at q > 2 (native residue_shot), None until one ran.
        self.shot_work = None
        # The replays before which the model is not due at q > 2 (see _odd_model_is_due).
        self.wait = 0
        # Whether the last try to run the shot for its records only did not run it.
        self.no_replay = False
        # (num_qudits, dimension) of the PendingIdentity the initial tableau was when the cache was
        # made, else None: a program whose initial tableau is still a PendingIdentity of that size
        # starts from the same tableau, which is not made to be compared (see matches).
        self.pending_size = None

    @property
    def initial(self) -> tuple:
        """
        (copy of the initial tableau, its _tableau_arrays compacted).  Where the initial tableau was a
        PendingIdentity, the default tableau it stands for, made when first asked: _default_tableau
        makes the same tableau at any time, and a cached call of a program whose tableau is still
        pending never asks (see matches), so most never pay for its n**2 entries.  Made whole, then
        set by one assignment.
        """
        initial = self._initial
        if initial is None:
            tableau = (_default_tableau if isprime(self.pending_size[1]) else WeylTableau)(*self.pending_size)
            initial = (tableau, _compact_tableau(_tableau_arrays(tableau)))
            self._initial = initial
        return initial

    @staticmethod
    def snapshot(circuits) -> tuple:
        """
        (circuits, fields, distinct params, their copies) of a list of circuits.  The fields of a
        circuit are (the list of _INSTRUCTION_FIELDS, the list of the ids of the params objects):
        tuples and lists of ints and strings, which the garbage collector does not walk once it
        has seen them.  The cache keeps the params objects alive, so their ids name them.
        """
        return _FrameCache.snapshot_and_kind(circuits)[:4]

    @staticmethod
    def snapshot_and_kind(circuits, listed: bool = False) -> tuple:
        """
        snapshot(circuits), whether all its params are dicts of plain values (see __init__), and,
        where `listed`, the store_params_snapshot of each open store that has one, else None: those
        params are left out of the snapshot's params and copies (see the class docstring).
        """
        entries, fields, store_params = [], [], []
        distinct = {}
        for circuit in circuits:
            entries.append((circuit, circuit.num_qudits, circuit.dimension, circuit.gate_data))
            store = _open_store(circuit)
            if store is not None:
                # The store and its number of blocks (see the class docstring).
                held = _LoopSnapshot.of(store) if listed and store.folded else None
                count = store.count() if held is None else _store_blocks(store)
                fields.append((store, count))
                if held is None and listed:
                    held = _store_params_snapshot(store, count)
                store_params.append(held)
                if held is None:
                    params = store.params_list(count)
                    distinct.update(zip(map(id, params), params))
                continue
            store_params.append(None)
            operations = circuit.operations
            params = list(map(_INSTRUCTION_PARAMS, operations))
            ids = list(map(id, params))
            distinct.update(zip(ids, params))
            fields.append((list(map(_INSTRUCTION_FIELDS, operations)), ids))
        params = list(distinct.values())
        plain = _all_plain(params)
        if plain:
            copies = list(map(dict.copy, params))
        else:
            copies = [p.copy() if _plain_params(p) else copy.deepcopy(p) for p in params]
        return entries, fields, params, copies, plain, (store_params if any(store_params) else ())

    @staticmethod
    def snapshot_before(circuits, listed: bool = False) -> tuple | None:
        """
        What snapshot_after needs from before a cache is built, or None for params that cannot be copied.

        A signal handler can change the circuits while the cache is built. The cache must not match them then, so that the
        next call builds it again. The store and its size tell whether a circuit has changed, since a store only grows. In one
        whose instructions have been made any field can change, so its snapshot is taken here. So is that of a store with a
        dict or another param that can change in place.
        """
        try:
            stores = [_open_store(circuit) for circuit in circuits]
            fixed = None not in stores and not any(map(_store_params_can_change, stores))
            return _sizes(circuits), None if fixed else _FrameCache.snapshot_and_kind(circuits, listed)
        except Exception as caught:
            if raised_by_signal_handler(caught):
                raise
            return None

    @staticmethod
    def snapshot_after(before, circuits, listed: bool = False) -> tuple | None:
        """
        The snapshot_and_kind for a cache that has been built since `before`, or None for params that cannot be copied and
        for stores that have changed since. That of a list differs from the circuits if they have.
        """
        if before is None or before[1] is not None:
            return before and before[1]
        try:
            snapshot = _FrameCache.snapshot_and_kind(circuits, listed)
            now = _sizes(circuits)
        except Exception as caught:
            if raised_by_signal_handler(caught):
                raise
            return None
        same = len(now) == len(before[0]) and all(a is b or type(a) is int and a == b
                                                  for old, new in zip(before[0], now) for a, b in zip(old, new))
        return snapshot if same else None

    def draws_hold(self) -> bool:
        """
        Whether the reference shot drew `draws` times random.choice(range(q)) and nothing else: the
        draws, replayed on a generator set to state_before, end in state_after.  Checked at the
        cache's first use rather than when it is made, so a call that is never followed pays
        nothing for it; a cache that fails is not used.  Every thread gets the same answer.
        """
        if self.fixed:
            return _streams.COMPOSITE
        held = self.draws_held
        if held is None:
            # A generator set to state_before: made without __init__, which would seed it from
            # os.urandom first (about 15 us) for setstate to overwrite.
            replay = random.Random.__new__(random.Random)
            replay.setstate(self.state_before)
            _choice_draws(replay, int(self.size[1]), self.draws)
            held = self.draws_held = replay.getstate() == self.state_after
        return held

    def model_rows(self):
        """random_rows, made from record_flags where it is not set yet (see __init__)."""
        rows = self.random_rows
        if rows is None and self.record_flags is not None:
            slots, deterministic = self.record_flags
            if same_array(slots, self.plan.record_qudit):
                rows = np.flatnonzero(~deterministic.astype(bool))
                if rows.shape[0] != self.draws:
                    rows = None
            self.random_rows = rows
        return rows

    def matches(self, program) -> bool:
        """Whether nothing the cached build read has changed since (see the class docstring)."""
        if not self.native and _backend._native() is not None:
            return False
        if program._tableau_size() != self.size or not self.same_circuits(program.circuits):
            return False
        initial = program.__dict__.get("initial_tableau")
        if (type(initial) is PendingIdentity and self.pending_size is not None
                and _tableau_prime.plain_copies()
                and (initial.num_qudits, initial.dimension) == self.pending_size):
            # The default tableau of (n, q) is made the same every time (see Program._make_identity), so
            # it is left pending rather than made and compared.  Under a copyreg entry or a copy hook on
            # the class set since, it is made (through them, as an uncached call copies it) and compared.
            return True
        if type(initial) is PendingWeyl and (initial.num_qudits, initial.dimension) == self.pending_size:
            return True
        return _same_tableau(_tableau_arrays(program.initial_tableau), self.initial[1])

    def same_circuits(self, circuits) -> bool:
        """Whether `circuits` are the snapshot's circuits, with the same instructions and params."""
        if type(circuits) is not list or len(circuits) != len(self.circuits):
            return False
        for circuit, (cached, num_qudits, dimension, gate_data), (fields, count) in zip(circuits, self.circuits,
                                                                                         self.fields):
            if (circuit is not cached or circuit.num_qudits != num_qudits or circuit.dimension != dimension
                    or circuit.gate_data is not gate_data):
                return False
            if type(fields) is _OperationStore:
                # The store, still the circuit's, open and of the same size (see the class docstring).
                if (_open_store(circuit) is not fields
                        or (_store_blocks(fields) if fields.folded else fields.count()) != count):
                    return False
            elif _open_store(circuit) is not None or len(circuit.operations) != len(fields):
                return False
        for circuit, (fields, ids) in zip(circuits, self.fields):
            if type(fields) is _OperationStore:
                continue
            operations = circuit.operations
            # Field by field, in C, and the params objects by identity.
            try:
                if any(map(operator.ne, map(_INSTRUCTION_FIELDS, operations), fields)):
                    return False
            except Exception as caught:
                if raised_by_signal_handler(caught):
                    raise
                return False            # a field whose != raises
            if list(map(id, map(_INSTRUCTION_PARAMS, operations))) != ids:
                return False
        # Params dicts of plain values compare with == in C, the others value by value, and those of a
        # store that store_params lists in sdim._native (see snapshot_and_kind).
        plain, plain_copies, other, other_copies = self.params_by_kind
        same_nested = getattr(_backend._native(), "same_nested_params", None) if other else None
        if same_nested is None or not same_nested(self.params, self.param_copies):
            if plain != plain_copies or (other and not all(map(_same_value, other, other_copies))):
                return False
        if self.store_params:
            same = getattr(_backend._native(), "store_params_same", None)
            if same is None:
                return False
            for (fields, count), held in zip(self.fields, self.store_params):
                if type(held) is _LoopSnapshot:
                    if not held.same(fields):
                        return False
                    continue
                if held is None:
                    continue
                # `same` only reads the first `count` items, so the list that params_list copies them from will do.
                kept = fields._cache
                if kept is None or kept[1] is None or kept[0] < count or fields.folded or fields.odd:
                    params = fields.params_list(count)
                else:
                    params = kept[1][3]
                if not same(params, count, held):
                    return False
        return True

    def frozen_circuits(self) -> list:
        """The circuits as the snapshot holds them: new instructions with the snapshot's fields and params."""
        copies = {id(params): params_copy for params, params_copy in zip(self.params, self.param_copies)}
        store_params = self.store_params or [None] * len(self.circuits)
        circuits = []
        for (circuit, num_qudits, dimension, gate_data), (fields, ids), held in zip(self.circuits, self.fields,
                                                                                    store_params):
            if type(fields) is _OperationStore:
                # The store's first `ids` blocks, with the copies of their params.  The circuit is
                # not copied with copy.copy, which would make its own instructions.
                if type(held) is _LoopSnapshot:
                    blocks = held.blocks()
                elif held is not None:
                    blocks = [block[:4] + (params,) + block[5:]
                              for block, params in zip(fields._tuples(0, ids), _listed_params(held))]
                else:
                    # Without a copy: a call without parameters, whose snapshot has the dict that all
                    # such calls share (see _OperationStore._pass_params).
                    blocks = [block[:4] + (copies[id(block[4])] if id(block[4]) in copies or block[4] else {},) + block[5:]
                              for block in fields._tuples(0, ids)]
                frozen = object.__new__(type(circuit))
                frozen.__dict__.update(circuit.__dict__)
                frozen.__dict__.update(num_qudits=num_qudits, dimension=dimension, gate_data=gate_data,
                                       operations=_block_instructions(blocks))
                circuits.append(frozen)
                continue
            operations = []
            for (gate_name, qudit_index, target_index, gate_id, name), params_id in zip(fields, ids):
                instruction = object.__new__(CircuitInstruction)
                instruction.__dict__.update(gate_data=gate_data, gate_name=gate_name, qudit_index=qudit_index,
                                            target_index=target_index, gate_id=gate_id, name=name,
                                            params=copies[params_id])
                operations.append(instruction)
            frozen = _copy_with_operations(circuit, operations)
            frozen.num_qudits, frozen.dimension, frozen.gate_data = num_qudits, dimension, gate_data
            circuits.append(frozen)
        return circuits


def _stream_noise(cache: _FrameCache) -> tuple:
    """The noise arrays of the cache's frame stream, made here where no call has made them yet."""
    noise = cache.stream_noise
    if noise is None:
        stream = object.__new__(_FrameStream)
        stream._make_noise(cache.plan, cache.noise_model)
        noise = stream.noise
    return noise


def _model_is_due(cache: _FrameCache) -> bool:
    """
    Whether the runs of the cached reference shot so far cost about as much as the model of its outcomes
    (sdim._reference_affine), so that a Program pays a few times the cheaper of the two at most, however
    often it is called. At q > 2 see _odd_model_is_due.

    At q = 2 both costs are estimates in nanoseconds from the circuit's G operations, n qudits, R records and k random
    ones: the model runs m = k + 64 noiseless frame shots, O(G m / 64), eliminates them,
    O(k m (k + m) / 512) word operations, and multiplies the records, O(R m^2 / 512). The shot takes O(G + n k), and
    above 192 qubits it also clears n^2 / 2 bytes, which the estimate has from 129 qubits on. On small circuits
    the shot costs about as much as the model's product, and the answer is always False.
    No clock is read, so the same calls take the same way on every machine. The factors were fitted on circuits
    of 20 to 1,000 qubits, for the C++ kernels of both: without them the shot does not run again.
    """
    n, d = cache.size
    if d != 2:
        return _odd_model_is_due(cache)
    operations, records, k = cache.plan.op.shape[0], cache.plan.num_records, cache.draws
    m = k + 64
    words = (m + 63) >> 6
    model = (56_000 + 7 * operations * words + k * m * (words + ((k + 63) >> 6)) // 16
             + records * (18 + 8 * words * words // 5))
    if n <= 128:
        shot = 2_500 + 2 * operations + 11 * n * k // 5
    else:
        shot = 5_700 + 29 * operations + 6 * n * k // 5 + n * n // 40
    # A call on the model reads its draws and multiplies, about 15 us more than the fixed cost of a shot.
    saved = shot - 15_000
    return saved > 0 and cache.replays * saved >= model


def _odd_model_is_due(cache: _FrameCache) -> bool:
    """
    _model_is_due at q > 2, from the same counts, and no clock.

    The model runs m = k + 16 noiseless frame shots, O((G + R) m), and eliminates them, O(k m g) steps for the g
    groups of equal records. A call on it takes O(k g + R). Where the shot runs for its records only, it takes
    O(G + n k) and the additions of strings, which it counts (cache.shot_work, O(n^2 k / 32) at worst), and what a call
    saves is the difference. Where it does not (cache.no_replay), the shot runs on the tableau, O(n (G + n + k)). It is
    then so much slower that the count also has the cached shot and the one this call would run, and a small circuit gets
    its model at the first call that needs one. The factors were fitted for the C++ kernels on 27 circuits of 17 to 1,921
    qudits, dense tableaus among them, at q = 3, 7, 65537 and 2147483629. There the estimates were 0.5 to 2.1 times the
    measured times for the model, 0.4 to 1.7 times for the shot and 0.3 to 1.5 times for a call on the model.
    cache.wait keeps the number of replays that the model takes, so that most calls compare two numbers only.
    """
    if cache.replays < cache.wait and not cache.no_replay:
        return False
    from ._lazy_jit import jit_enabled
    n, d = cache.size
    operations, records, k = cache.plan.op.shape[0], cache.plan.num_records, cache.draws
    if k == 0 or not jit_enabled():
        return True                 # the model costs nothing, or build says at once that there is none
    m = k + 16
    small = d < 1 << 15
    native = _backend._native() is not None
    work = cache.shot_work
    if work is None:
        shot = 0                    # every shot ran on the tableau
    elif d == 3:
        shot = 2_300 + operations + 3 * n * k // 2 + 18 * work
    elif small:
        shot = 1_800 + 13 * operations + 5 * n * k // 2 + 4 * work
    else:
        shot = 2_600 + 6 * operations + 5 * n * k // 2 + 9 * work

    # A call on the model makes its draws in Python, 10 to 30 us.
    def due(groups):
        if native:
            short = d <= 8191       # the elimination has 16-bit entries
            model = (20_000 + (5_900 if short else 8_100) * k + (10 if short else 14) * (operations + records) * m // 10
                     + (10 if short else 32) * k * m * (groups - k // 2) // 100)
        else:
            model = 115_000 + (4 * m // 5 + 20) * (operations + records) + (14 if small else 27) * k * m * groups // 10
        if cache.no_replay:
            return (cache.replays + 2) * (75_000 + n * (12 * operations + 120 * n + 830 * k) // 10) >= model
        call = 10_000 + 20 * k + (5 if small else 7) * k * groups // 10 + 13 * records // 10
        cache.wait = -(-model // (shot - call)) if shot > call else float("inf")
        return cache.replays >= cache.wait

    if not cache.replays and not cache.no_replay:
        return False                # no shot ran for its records yet, so there is nothing to compare
    # There are at least k groups and at most one per record. They are counted, once, only where that decides.
    if due(records):
        return True
    if not due(min(k, records)):
        return False
    if cache.record_groups is None:
        from ._reference_affine import record_groups
        cache.record_groups = record_groups(cache.plan, _stream_noise(cache))
    return due(cache.record_groups)


def _affine_reference(cache: _FrameCache, state, reference: np.ndarray):
    """
    The AffineReference of the cache's reference shot (see sdim._reference_affine), if it predicts
    `reference`, the outcomes the shot computed from the state `state` of `random`; else False.
    """
    model = None
    rows = cache.model_rows()
    if rows is not None and cache.reference is not None:
        noise = _stream_noise(cache)
        from ._reference_affine import build
        try:
            model = build(cache.plan, noise, rows, cache.reference)
        except MemoryError:
            model = None        # anything else, such as the exception of a signal handler, is the caller's
    if model is None:
        return False
    rng = random.Random()
    rng.setstate(state)
    d = int(cache.size[1])
    draws = _choice_draws(rng, d, cache.draws)
    if not same_array(model.outcomes(draws), np.asarray(reference, dtype=np.int64) % d):
        return False
    return model


def _slow_choice_draws(rng, d: int, count: int) -> np.ndarray:
    """[rng.choice(range(q)) for _ in range(count)], as an int64 array."""
    choice = rng.choice
    return np.array([choice(range(d)) for _ in range(count)], dtype=np.int64)


def _fast_choice_draws(rng, d: int, count: int) -> np.ndarray:
    """
    What _slow_choice_draws returns, with the generator left in the same state, for a plain
    random.Random and 2 <= q < 2**32.  rng.choice(range(q)) is _randbelow(q): getrandbits(k) with
    k = q.bit_length(), drawn again while it is q or more, and getrandbits(k) for k <= 32 is the
    top k bits of one 32-bit word of the Mersenne Twister.  getrandbits(32 m) is the next m words,
    the first one the least significant.  So the draws are the words below q (shifted) in order,
    and drawing m words, m the draws still to make, never takes a word past the last draw's.
    """
    shift = 32 - d.bit_length()
    getrandbits = rng.getrandbits
    parts = []
    need = count
    while need:
        words = np.frombuffer(getrandbits(32 * need).to_bytes(4 * need, "little"), dtype="<u4") >> shift
        kept = words[words < d]
        parts.append(kept)
        need -= kept.shape[0]
    return np.concatenate(parts).astype(np.int64) if parts else np.zeros(0, dtype=np.int64)


# Whether _fast_choice_draws gives what random.choice does: None until checked.
_FAST_CHOICE = None

# _choice_draws makes its draws with the calls themselves (about 1 us each) while _FAST_CHOICE is
# unchecked, until they would pass _REPLAY_CALLS in all; then it checks (about 2 ms, some 2000
# calls' worth).  So a process that draws little never pays for the check, and one that draws
# much pays at most about twice what the better choice would cost it.
_REPLAY_CALLS = 2048
_SLOW_DRAWS = 0


def _choice_draws(rng, d: int, count: int) -> np.ndarray:
    """
    The draws [rng.choice(range(q)) for _ in range(count)] of a reference shot as an int64 array,
    with rng (a random.Random, or the `random` module) left as those calls leave it.
    """
    global _FAST_CHOICE, _SLOW_DRAWS
    if rng is random:
        inst = getattr(random, "_inst", None)
        # The module's functions, unless replaced, are its generator's methods.
        if inst is None or random.choice != inst.choice or random.getrandbits != inst.getrandbits:
            return _slow_choice_draws(random, d, count)
        rng = inst
    if type(rng) is not random.Random or type(d) is not int or not 2 <= d < 2 ** 32:
        return _slow_choice_draws(rng, d, count)
    if _FAST_CHOICE is None and _SLOW_DRAWS + count <= _REPLAY_CALLS:
        _SLOW_DRAWS += count            # racing threads may miscount: it only moves the check
        return _slow_choice_draws(rng, d, count)
    if _FAST_CHOICE is None:
        same = True
        for seed, q, n in ((0, 2, 700), (1, 3, 333), (2, 5, 64), (3, 65537, 100), (4, 2147483629, 257),
                           (5, 2 ** 32 - 1, 50), (6, 2, 0), (7, 2, 1)):
            a, b = random.Random(seed), random.Random(seed)
            same &= (same_array(_fast_choice_draws(a, q, n), _slow_choice_draws(b, q, n))
                     and a.getstate() == b.getstate())
        _FAST_CHOICE = same
    if not _FAST_CHOICE:
        return _slow_choice_draws(rng, d, count)
    return _fast_choice_draws(rng, d, count)


# How the cached frame sampler calls compare the state of `random` with the cached one without
# random.getstate(), which copies 625 ints: None until checked, then (sdim._native, _random.Random)
# where sdim._native reads CPython's Mersenne Twister in place as getstate() reads it, else False, or ()
# where there was no sdim._native, which is looked for again.
_MT_READER = None
_RANDOM_GETSTATE = random.Random.getstate


def _mt_reader():
    """_MT_READER, checked on first use against getstate() of generators in several states."""
    global _MT_READER
    reader = _MT_READER
    if reader is None or reader == ():
        reader = False
        from ._backend import _native
        native = _native()
        if native is None:              # maybe only for now, so () has a later call ask again
            _MT_READER = ()
            return False
        try:
            import _random
            import struct
            base = _random.Random
            same = True
            for seed, draws in ((0, 0), (1, 1), (2 ** 70 + 5, 623), (12345, 625), (7, 2000)):
                generator = random.Random(seed)
                for _ in range(draws):
                    generator.getrandbits(32)
                internal = generator.getstate()[1]
                same &= native.mt_state(base, generator) == struct.pack("=i624I", internal[-1], *internal[:-1])
            if same:
                reader = (native, base)
        except Exception as caught:
            if raised_by_signal_handler(caught):
                raise
            reader = False
        _MT_READER = reader
    return reader


def _random_state_key(state):
    """
    (version, the index and words as sdim._native's mt_state gives them, gauss_next) of a result
    of random.getstate(), for _random_matches, or None.
    """
    if not _mt_reader():
        return None
    try:
        import struct
        version, internal, gauss = state
        if type(internal) is not tuple or len(internal) != 625:
            return None
        return version, struct.pack("=i624I", internal[-1], *internal[:-1]), gauss
    except Exception as caught:
        if raised_by_signal_handler(caught):
            raise
        return None


def _random_matches(key):
    """
    Whether random.getstate() would equal the state of `key` (see _random_state_key), read in
    place: True or False, or None where only getstate() can tell (no key, or a `random` whose
    getstate is not the standard library's of its own generator).
    """
    reader = _MT_READER
    if not reader or key is None:
        return None
    getstate = random.getstate
    generator = getattr(getstate, "__self__", None)
    if (type(generator) is not random.Random or getattr(getstate, "__func__", None) is not _RANDOM_GETSTATE
            or random.Random.getstate is not _RANDOM_GETSTATE):
        return None
    version, data, gauss = key
    # The comparisons of a tuple ==, in its order: version, the generator's words, gauss_next.
    now = generator.VERSION
    if not (now is version or now == version):
        return False
    if not reader[0].mt_state_equals(reader[1], generator, data):
        return False
    now = generator.gauss_next
    return now is gauss or now == gauss


class _PendingReference:
    """A reference shot that a cached call did not run (see _FrameCache): its cache and its random state."""

    def __init__(self, cache: _FrameCache, state, results: bool, tableau: bool):
        self.cache = cache
        self.state = state
        self.results = results            # whether measurement_results still waits for it
        self.tableau = tableau            # whether stabilizer_tableau still waits for it

    @property
    def fixed_records(self):
        """The records of a shot with fixed outcomes from sdim._native (see Program._composite_frame_shots), or None."""
        return self.cache.records

    def default_tableau(self):
        """A tableau of the cache's initial state, for the final blocks of the shot."""
        return copy.copy(self.cache.initial[0])


def _check_reference(reference, method: str) -> None:
    """The array samplers' argument `reference`: the frame simulator's reference shot."""
    if not isinstance(reference, str) or reference not in ("tableau", "phase_space"):
        raise ValueError(f'reference must be "tableau" or "phase_space", not {reference!r}.')
    if reference != "tableau" and method != "frame":
        raise ValueError(f'reference={reference!r} is for method="frame", since method={method!r} runs no '
                         'reference shot.')


# The detector samplers' values of `method`: the Pauli frame simulator, or the detector error model.
_DETECTOR_METHODS = ("frame", "dem")


class _DemCache(_FrameCache):
    """
    What `sample_detectors(method="dem")` and `iter_detectors(method="dem")` keep between calls of
    one Program: the detector error model of its circuits, packed for the DEM sampler, with the
    snapshot of the circuits it was built from (see _FrameCache.snapshot).

    A later call uses it while the circuits, their instructions and params, and the number of
    qudits and dimension of the program stay unchanged, and builds the model again otherwise.
    The model does not depend on the initial tableau, which these calls only check to be a
    computational basis state.  Memory: the snapshot, a tuple of fields per operation, and the
    fast walk's arrays (`sdim.dem_fast.FastWalk`), a few bytes per entry of the model. On the
    chain stream they are those of the chain walk (`sdim.dem_chain.ChainWalk`), and with
    `sdim._streams.EVENTS` the model and its plan of noise events (`sdim._dem_event_sampler.ModelEvents`).
    """

    def __init__(self, snapshot, size, arrays, num_detectors: int, num_observables: int, chain: bool = False,
                 switched: tuple | None = None):
        super().__init__(*snapshot, None, size, None, None, None, None, None, None, None)
        self.arrays = arrays              # the model packed for the fast walk (sdim.dem_fast.FastWalk)
        self.chain = chain                # whether `arrays` is a ChainWalk instead
        self.switched = switched          # the switches it was made under, which not every model uses
        self.num_detectors = num_detectors
        self.num_observables = num_observables

    def matches(self, program) -> bool:
        """Whether the program's size and circuits are those the model was built from."""
        return program._tableau_size() == self.size and self.same_circuits(program.circuits)


class _DemShots:
    """
    The shot source of _ArraySampler for `method="dem"`: the blocks of 256 shots of one stream of
    the DEM sampler (`sdim.dem._BlockStream`).  `next(count)` returns the index of the block the
    next `count` shots start in, which is where the rows of `_draw_blocks` start. With `chain`, the
    blocks are those of the chain walk, whose first 256 shots come in nine blocks (`sdim._blocks`).
    """

    def __init__(self, shots: int, stream, alignment: int, chain: bool = False):
        self.shots = shots
        self.position = 0
        self.stream = stream
        self.alignment = alignment
        self.chain = chain

    def next(self, count: int) -> int:
        if self.chain:
            from ._blocks import blocks_for
            first = blocks_for(0, self.position)
        else:
            first = self.position // self.alignment
        self.position += count
        return first


_NO_LOCK = object()


def _circuit_lock(circuit):
    # The store and its materialized list use the same RLock.  An object that is not a Circuit,
    # which daa2041 ran as one when it had the fields Program reads, has no lock, as none had then.
    operations = getattr(circuit, "__dict__", {}).get("operations")
    if type(operations) is _OperationStore:
        return operations
    return _run_lock_of(circuit) if isinstance(circuit, Circuit) else _NO_LOCK


def _under_circuit(circuit, work, *args):
    """Read the store or its list under the same lock, through the end of work(*args)."""
    lock = _circuit_lock(circuit)
    if type(lock) is _OperationStore:
        return lock.held(work, *args)
    return work(*args) if lock is _NO_LOCK else _under_lock(lock, work, *args)


def _sample_row(circuit, seed=None):
    """
    The row of `Program(circuit).sample_measurements(1, method="tableau")` for a noiseless circuit, without a
    Program: no tableau, no measurement_results and no state are kept. Private, to measure what they cost.

    The outcomes are drawn from Python's `random` as a Program draws them, or, with a seed (what
    numpy.random.SeedSequence takes), from the counter generator of the samplers (SeededDraw in
    native/src/tableau_run.cpp), and then the row is not the one that random.seed(seed) gives. None, with nothing drawn, for a circuit whose
    shot does not run from its arrays (see tableau_runner.flat_shot), such as one with noise or T gates.
    """
    native, store = _backend._native(), _open_store(circuit)
    if native is None or store is None:
        return None
    runner = _sdim_module("tableau.tableau_runner")
    n, d = circuit.num_qudits, circuit.dimension
    if (type(n) is not int or type(d) is not int or n < 1 or not (d == 2 or isprime(d)) or not runner.JIT_ENABLED
            or not runner.columns_run(n, d)):
        return None
    if seed is None:
        bits = runner.stock_getrandbits(runner.measurement_outcome)
    else:
        bits = native.seed_stream_key(seed) or _sdim_module("dem")._stream_key(seed)
    if bits is None:
        return None
    records = store.held(_shot_records, store, runner, native, n, d, bits)
    return None if records is None else records.row()


def _shot_records(store, runner, native, n, d, bits):
    if not runner.written_out(store):
        return None
    return native.flat_store_shot(store, store._derived, n, d, _records_needed_cached, True, bits,
                                  _backend.native_isa())


def _one_by_one(locks, at, work, args):
    """Without the extension there are no native appends, so the locks alone suffice."""
    if at == len(locks):
        return work(*args)
    one = locks[at]
    if type(one) is _OperationStore:     # an earlier extension, without _under_locks
        return one.held(_one_by_one, locks, at + 1, work, args)
    return _under_lock(one, _one_by_one, locks, at + 1, work, args)


def _under_circuits(circuits, work, *args):
    if len(circuits) == 1:
        return _under_circuit(circuits[0], work, *args)
    # Two Programs may run the same circuits in opposite orders.
    held = [_circuit_lock(circuit) for circuit in sorted(circuits, key=id)]
    locks = tuple([one.lock if type(one) is _OperationStore else one for one in held if one is not _NO_LOCK])
    if _load_store():
        native = _native_store()
        if hasattr(native, "_under_locks"):
            if _FORKING:
                _let_fork()     # the extension takes the locks in this call
            stores = tuple([one for one in held if type(one) is _OperationStore])
            return native._under_locks(stores, locks, work, args)
        return _one_by_one([one for one in held if one is not _NO_LOCK], 0, work, args)
    return _one_by_one(locks, 0, work, args)


def _under_program(program, work, *args):
    return _under_lock(program._lock, _with_circuits, program, work, args)


_NUMPY = vars(np)      # has "random" once numpy.random is loaded


def _load_for(program, call: str) -> None:
    """Loads the modules that the first call of a kind needs, so that nothing loads for the first time under a lock."""
    kind = type(program.__dict__.get("initial_tableau"))
    if (call, kind) not in _READY:
        _circuit_object.load_for_calls(call, kind, kind in (PendingWeyl, WeylTableau),
                                       lambda: _under_program(program, program._shot_has_noise))


def _unread_store(circuits):
    """The store of the only circuit of a program while it has just been read from a text, else None."""
    if type(circuits) is list and len(circuits) == 1 and type(circuit := circuits[0]) is Circuit:
        store = circuit.__dict__.get("operations")
        if type(store) is _OperationStore and store.unread is not None and not store.closed:
            return store
    return None


def _with_circuits(program, work, args):
    # Read the list only after taking the Program lock. append_circuit can still be changing it until then.
    circuits = program.circuits
    if len(circuits) == 1 and type(lock := _circuit_lock(circuits[0])) is _OperationStore:
        return lock.held(work, *args)
    return _under_circuits(circuits, work, *args)


def _fork_program_locks(value, found: list) -> None:
    # A Program's lock and its circuits' (see sdim.circuit._before_fork): its frames may hold the
    # circuits' locks through _under_circuits.  Runs no method of a class that isn't of sdim.
    if issubclass(type(value), Program):
        lock = _in_slot(Program.__dict__["_lock"], value)
        if lock is not None:
            found.append((lock, _after_fork_settle, value))
        circuits = dict.get(Program.__dict__["__dict__"].__get__(value), "circuits")
        for kind in (list, tuple):
            if issubclass(type(circuits), kind):
                for circuit in kind.__iter__(circuits):
                    if issubclass(type(circuit), Circuit):
                        _fork_locks_of(circuit, found, True)
                    else:
                        _fork_locks_of(dict.get(_plain_dict(circuit), "operations"), found, True)   # circuit-like


def _plain_dict(value) -> dict:
    """The `__dict__` of an object, without the methods and properties that its class or metaclass can define."""
    for base in type.__dict__["__mro__"].__get__(type(value)):
        slot = type.__dict__["__dict__"].__get__(base).get("__dict__")
        if type(slot) is type(type.__dict__["__dict__"]):
            return slot.__get__(value)
    return {}


def _after_fork_settle(program) -> None:
    # In a forked child, a Program whose lock another thread held: that thread's call does not
    # finish there, and may have left its tableau and results unset (a run sets them at its end)
    # or its run-time switches set.  As between calls: those switches as __init__ sets them, and a
    # tableau and results with nothing to make them from are the initial ones.
    state = Program.__dict__["__dict__"].__get__(program)
    state["_tableau_noise_enabled"] = True
    state["_pauli_samplers"] = None
    if state.get("_pending_reference") is None:
        if state.get("_stabilizer_tableau") is None and "_lazy_tableau" not in state:
            initial = state.get("initial_tableau")
            state["_stabilizer_tableau"] = initial if type(initial) in _PENDING_TABLEAUS else copy.copy(initial)
        if state.get("_measurement_results") is None and state.get("_reference_records") is None:
            state["_measurement_results"] = []



# The three below are `under_lock` written out, since many short calls come through them.
def _serialized(method):
    @functools.wraps(method)
    def call(self, *args, **kwargs):
        lock = self._lock
        if lock._is_owned():
            return method(self, *args, **kwargs)
        if _FORKING:
            _let_fork()
        try:
            lock.acquire()
            result = method(self, *args, **kwargs)
        finally:
            try:
                lock.release()
            except RuntimeError:
                pass
        return result
    return call


def _serialized_write(method):
    """`_serialized` for the setter of a property."""
    @functools.wraps(method)
    def write(self, value):
        lock = self._lock
        if lock._is_owned():
            return method(self, value)
        if _FORKING:
            _let_fork()
        try:
            lock.acquire()
            method(self, value)
        finally:
            try:
                lock.release()
            except RuntimeError:
                pass
    return write


def _serialized_read(method):
    """`_serialized` for the getter of a property."""
    @functools.wraps(method)
    def read(self):
        lock = self._lock
        if lock._is_owned():
            return method(self)
        if _FORKING:
            _let_fork()
        try:
            lock.acquire()
            result = method(self)
        finally:
            try:
                lock.release()
            except RuntimeError:
                pass
        return result
    return read


class Program:
    """
    Represents a quantum program with a circuit and stabilizer tableau.

    This class handles the initialization and simulation of a quantum program,
    including applying gates and managing measurement results.

    Calls sharing one Program take turns, including reads of its lazy results and tableau.
    An iterator releases the lock between chunks. See docs/dem.md in the repository ("The Pauli
    frame simulator" and "Threads, forks and iterators") for mutation and RNG rules.

    Attributes:
        stabilizer_tableau: The current state of the quantum system.
        circuits: The list of Circuit objects the program runs, in order: the constructor's circuit,
            then each one added with append_circuit.
        initial_tableau: The state every shot starts from: the constructor's tableau, or by default the
            all zero computational basis state, with any qudits that appended circuits add in |0>.
        measurement_results: The MeasurementResult objects of the last simulation, indexed as
            measurement_results[qudit][measurement round][shot].

    Args:
        circuit (Circuit): A Circuit object representing the quantum circuit.
        tableau (Optional[Tableau]): An optional stabilizer tableau. If not provided,
            the default is the all zero computational basis.

    Raises:
        ValueError: If the circuit holds T or T_INV, which are not Clifford gates (see sdim.magic).
            append_circuit and simulate refuse them as well.
    """
    __slots__ = ("_lock", "__dict__", "__weakref__")

    # Whether a class makes the shots of its reference and its frames itself, so that no event sampler takes them. None for
    # one that _own_shots decides about.
    _own_frames = None
    # In a shot of _parted_shots on the tableau, the error or None of each noise gate that is still to come.
    _given_errors = None

    def __init__(self, circuit: Circuit, tableau=None):
        self._lock = RLock()
        # Before the tableau is allocated: a circuit with T can never run here (see sdim.magic).
        # The native scan of an open store runs no Python code, so it needs no lock.
        native = _backend._native()
        if native is not None and tableau is None and type(self) is Program:
            state = native.program_state(circuit, _ONE_CALL)
            if state is not None:
                self.__dict__ = state
                return
        store = None if native is None else _open_store(circuit)
        if store is None or not _read_as_clifford(store) and native.store_has_gate(store, _NON_CLIFFORD_BYTES) is not False:
            _under_circuit(circuit, _refuse_unknown_gates, [circuit])
        if tableau is None and type(self) is Program:
            n, d = circuit.num_qudits, circuit.dimension
            if type(n) is int and type(d) is int and 0 <= n < _PENDING_MAX_QUDITS and (d == 2 or isprime(d)):
                # The fields that the steps below set, at once. Nobody else has the object yet.
                pending = PendingIdentity(n, d)
                self.__dict__ = {**_NEW_STATE, "_stabilizer_tableau": pending, "circuits": [circuit], "_measurement_results": [],
                                 "initial_tableau": pending}
                return
        # The frame samplers' cache and the reference shot it has not run yet (see _FrameCache).
        self._pending_reference = None
        self._frame_cache = None
        self._frame_signature = None
        # The packed detector error model of method="dem" (see _DemCache).
        self._dem_cache = None
        pending = None
        if tableau is None:
            n, d = circuit.num_qudits, circuit.dimension
            if (d == 2 and type(d) is int) or isprime(d):
                if type(n) is int and type(d) is int and 0 <= n < _PENDING_MAX_QUDITS:
                    # ExtendedTableau(n, d) and its copy, made when one of them is first read.
                    pending = PendingIdentity(n, d)
                    self.stabilizer_tableau = pending
                else:
                    self.stabilizer_tableau = ExtendedTableau(n, d)
            elif type(n) is int and type(d) is int and 0 <= n < _PENDING_MAX_QUDITS and 4 <= d < 1 << 31:
                pending = PendingWeyl(n, d)
                self.stabilizer_tableau = pending
            else:
                self.stabilizer_tableau = WeylTableau(circuit.num_qudits, circuit.dimension)
        else:
            self.stabilizer_tableau = tableau
            if type(tableau.num_qudits) is not int or type(tableau.dimension) is not int:
                # NumPy sizes break pow(a, -1, d) in MUL (and float ones never worked: TypeError here).
                # A copy keeps the caller's tableau as it is.
                self.stabilizer_tableau = copy.copy(tableau)
                self.stabilizer_tableau.num_qudits = operator.index(tableau.num_qudits)
                self.stabilizer_tableau.dimension = operator.index(tableau.dimension)
        self.circuits = [circuit]
        self.measurement_results = []
        if pending is not None:
            self.initial_tableau = pending
        else:
            tableau = self._stabilizer_tableau
            if type(tableau) is ExtendedTableau and _tableau_prime.plain_copies():
                # What copy.copy makes through ExtendedTableau.__copy__, without the calls.
                initial = object.__new__(ExtendedTableau)
                state = initial.__dict__
                state.update(tableau.__dict__)
                state.pop("_fast_key", None)
                self.initial_tableau = initial
            else:
                self.initial_tableau = copy.copy(tableau)
        self._tableau_noise_enabled = True
        # The sampling forms of the pauli_probs tables met while a tableau simulation runs (see
        # _simulate_tableau), or None outside one.
        self._pauli_samplers = None

    # The tableau and the measurement results are properties so that a reference shot that a cached
    # frame sampler call left out (see _FrameCache) runs when one of them is read.
    @property
    @_serialized_read
    def stabilizer_tableau(self):
        """
        The tableau as the last simulation left it. Reading it may first run a reference shot that a
        sampler put off.
        """
        while True:
            pending = self.__dict__.get("_pending_reference")
            if pending is not None and pending.tableau:
                self._settle_reference()
            tableau = self._stabilizer_tableau
            # A signal handler may have called a sampler meanwhile, whose reference shot waits now.
            later = self.__dict__.get("_pending_reference")
            if later is None or later is pending or not later.tableau:
                return tableau

    @stabilizer_tableau.setter
    @_serialized_write
    def stabilizer_tableau(self, value):
        # The value first, as in _leave_lazy. Until the shot that waits has lost its claim, it is what a read gives.
        self._stabilizer_tableau = value
        pending = self.__dict__.get("_pending_reference")
        if pending is not None:
            pending.tableau = False
            if not pending.results:
                self._pending_reference = None

    @property
    @_serialized_read
    def measurement_results(self):
        """
        The measurement results of the last simulation, or of a sampler's reference shot. Reading them
        may first run a reference shot that a sampler put off.
        """
        while True:
            pending = self.__dict__.get("_pending_reference")
            if pending is not None and pending.results:
                self._settle_reference(tableau=False)
            results = self._measurement_results
            later = self.__dict__.get("_pending_reference")
            if later is None or later is pending or not later.results:
                return results

    @measurement_results.setter
    @_serialized_write
    def measurement_results(self, value):
        self._measurement_results = value
        pending = self.__dict__.get("_pending_reference")
        if pending is not None:
            pending.results = False
            if not pending.tableau:
                self._pending_reference = None

    # The results of the last tableau shot.  The frame samplers' reference shot keeps them as arrays
    # (a _ReferenceRecords, see _run_tableau), made into the nested lists of MeasurementResult the
    # first time they are read.
    @property
    def _measurement_results(self):
        state = self.__dict__
        while True:
            while (records := state.get("_reference_records")) is not None:
                made = records.results()
                # As in _stabilizer_tableau.
                if "_reference_records" in state and state["_reference_records"] is records: state["_measurement_results"] = made; state["_reference_records"] = None      # noqa: E701, E702
            try:
                results = state["_measurement_results"]
            except KeyError:
                raise AttributeError("'Program' object has no attribute '_measurement_results'") from None
            if state.get("_reference_records") is None:
                return results

    @_measurement_results.setter
    def _measurement_results(self, value):
        self.__dict__.update(_reference_records=None, _measurement_results=value)       # no signal handler runs between the two

    # The tableau of the last tableau shot. A native shot may keep it in private storage (a
    # LazyTableau under "_lazy_tableau", only while there is one; see _run_lazy_shot), made into
    # the tableau the first time it is read.
    @property
    def _stabilizer_tableau(self):
        state = self.__dict__
        while True:
            while (lazy := state.get("_lazy_tableau")) is not None:
                made = lazy.materialize()
                # A signal handler may have read the tableau or run another shot meanwhile. This line calls nothing.
                if "_lazy_tableau" in state and state["_lazy_tableau"] is lazy: state["_stabilizer_tableau"] = made; del state["_lazy_tableau"]      # noqa: E701, E702
            try:
                tableau = state["_stabilizer_tableau"]
            except KeyError:
                raise AttributeError("'Program' object has no attribute '_stabilizer_tableau'") from None
            # What is there beside a shot of the handler may be a placeholder.
            if state.get("_lazy_tableau") is None:
                break
        if type(tableau) in _PENDING_TABLEAUS:
            self._make_identity(tableau)
            tableau = state["_stabilizer_tableau"]
        return tableau

    @_stabilizer_tableau.setter
    def _stabilizer_tableau(self, value):
        # In this order, as a signal handler that raises between the lines leaves the tableau that was there.
        self.__dict__["_stabilizer_tableau"] = value
        self.__dict__.pop("_lazy_tableau", None)

    def _leave_lazy(self, lazy) -> None:
        """Makes a LazyTableau the tableau of the last shot, with one there at every moment (a signal handler can raise)."""
        if type(self).stabilizer_tableau is not _PROGRAM_TABLEAU:
            try:
                self.stabilizer_tableau = None
            finally:                    # also after an exception, so that None does not stay
                self.__dict__["_lazy_tableau"] = lazy
            return
        state = self.__dict__
        state["_lazy_tableau"] = lazy       # before the tableau and the shot that waits, in whose place it is read
        if (pending := state.get("_pending_reference")) is not None:
            pending.tableau = False
            if not pending.results:
                state["_pending_reference"] = None
        state["_stabilizer_tableau"] = None

    # The initial tableau.  The default one, and the tableau that starts as its copy, are made when
    # one of them is first read (a PendingIdentity under both names until then; see _make_identity).
    @property
    @_serialized_read
    def initial_tableau(self):
        """
        The tableau that each shot starts from.

        Raises:
            AttributeError: If it was deleted.
        """
        state = self.__dict__
        try:
            tableau = state["initial_tableau"]
        except KeyError:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute 'initial_tableau'") from None
        if type(tableau) in _PENDING_TABLEAUS:
            self._make_identity(tableau)
            tableau = state["initial_tableau"]
        return tableau

    @initial_tableau.setter
    @_serialized_write
    def initial_tableau(self, value):
        self.__dict__["initial_tableau"] = value

    @initial_tableau.deleter
    @_serialized
    def initial_tableau(self):
        try:
            del self.__dict__["initial_tableau"]
        except KeyError:
            raise AttributeError(f"'{type(self).__name__}' object has no attribute 'initial_tableau'") from None

    def _make_identity(self, pending) -> None:
        """
        Makes the default tableau that __init__ left pending, as __init__ made it before: the
        tableau, ExtendedTableau(n, d) or WeylTableau(n, d), and the initial tableau, its shallow copy (which shares its
        arrays), both at once, under whichever of the two names still holds `pending`.
        """
        state = self.__dict__
        make = _default_tableau if type(pending) is PendingIdentity else WeylTableau
        tableau = make(pending.num_qudits, pending.dimension)
        initial = copy.copy(tableau)            # before either is set, so an error leaves both as they were
        if state.get("_stabilizer_tableau") is pending:
            state["_stabilizer_tableau"] = tableau
        if state.get("initial_tableau") is pending:
            state["initial_tableau"] = initial

    def _shot_initial(self):
        """The initial tableau as shots read it: a PendingIdentity stays one (see TableauRunner)."""
        tableau = self.__dict__.get("initial_tableau")
        return tableau if type(tableau) is PendingIdentity else self.initial_tableau

    @_serialized
    def __getstate__(self):
        # A copy or a pickle holds the reference shot itself, under the public names that a
        # Program without these properties uses, and no cache (it holds compiled detector
        # functions, which do not pickle).
        if self.__dict__.get("_pending_reference") is not None:
            self._settle_reference()
        if self.__dict__.get("_reference_records") is not None:
            self._measurement_results       # the result objects, from the arrays
        if "_lazy_tableau" in self.__dict__:
            self._stabilizer_tableau        # the tableau, from private native storage
        for name in ("_stabilizer_tableau", "initial_tableau"):
            pending = self.__dict__.get(name)
            if type(pending) in _PENDING_TABLEAUS:
                self._make_identity(pending)
        state = self.__dict__.copy()
        state.pop("_reference_records", None)
        for name in ("stabilizer_tableau", "measurement_results"):
            if "_" + name in state:
                state[name] = state.pop("_" + name)
        for name in ("_pending_reference", "_frame_cache", "_frame_signature", "_dem_cache", "_point_cache",
                     "_forward_plan", "_record_plan", "_first_row", "_record_refused", "_added_up", "_event_sums"):
            state.pop(name, None)
        return state

    def __setstate__(self, state):
        self._lock = RLock()
        state = dict(state)
        # The public names of __getstate__, as a Program pickled before these were properties has them too.
        for name in ("stabilizer_tableau", "measurement_results"):
            if name in state:
                state["_" + name] = state.pop(name)
        state.setdefault("_pending_reference", None)
        state.setdefault("_frame_cache", None)
        state.setdefault("_frame_signature", None)
        state.setdefault("_dem_cache", None)
        self.__dict__.update(state)

    def _tableau_size(self) -> tuple:
        """(num_qudits, dimension) of the current tableau, without running a pending reference shot."""
        pending = self.__dict__.get("_pending_reference")
        if pending is not None and pending.tableau:
            return pending.cache.size
        if "_lazy_tableau" in self.__dict__:
            lazy = self.__dict__["_lazy_tableau"]
            return lazy.num_qudits, lazy.dimension
        tableau = self.__dict__.get("_stabilizer_tableau")
        if type(tableau) not in _PENDING_TABLEAUS:
            tableau = self._stabilizer_tableau
        return tableau.num_qudits, tableau.dimension

    def _settle_reference(self, tableau: bool = True) -> None:
        """
        Runs the reference shot that a cached frame sampler call left out (see _FrameCache), from
        the state of `random` before that call, and keeps its results and final tableau where they
        are still the program's.  The shot draws from a private generator in that state
        (sdim.tableau._draws.with_private_draws), so the module's generator is not touched.  The shot
        runs on the circuits and initial tableau of the call: the program's circuits when they are
        unchanged, else the cache's snapshot of them, and the cache's copy of the initial tableau.

        Without `tableau`, a shot with fixed outcomes leaves the tableau for later, which takes much longer than the results.

        The shot stays pending until both are there. So after an interrupt or a failed allocation the next read runs it again.
        """
        # It waits until its values are there, so that an exception in the shot, such as Ctrl+C, loses nothing.
        pending = self._pending_reference
        cache = pending.cache
        records = getattr(pending, "fixed_records", None)
        if records is not None:
            state = self.__dict__
            if pending.results:
                groups = [[] for _ in range(cache.size[0])]
                records.results(MeasurementResult, _fast_result_class(MeasurementResult), groups, False)
                # As in _take_reference. An exception between the two lines leaves results that the next read makes again.
                if state["_pending_reference"] is pending and pending.results: state.update(_reference_records=None, _measurement_results=groups)      # noqa: E701
                pending.results = False
            if not pending.tableau:
                if state["_pending_reference"] is pending: state["_pending_reference"] = None      # noqa: E701
                return
            if not tableau:
                return
            if (blocks := records.weyl_blocks()) is not None:
                made = pending.default_tableau()
                made.z_block, made.x_block, made.phase_vector = blocks
                if state["_pending_reference"] is pending: state.pop("_lazy_tableau", None)      # noqa: E701
                if state["_pending_reference"] is pending: state.update(_stabilizer_tableau=made, _pending_reference=None)      # noqa: E701
                return
        if (shot := getattr(pending, "shot", None)) is not None:
            # The forward frame sampler has the gates of the call (see sdim._frame_forward.PendingFrame).
            self._take_reference(pending, shot())
            return
        # A shot of the phase space engine (sdim._phase_shots.PendingShot) gives the values itself.
        # The flags and the X and Z blocks come from the shot below, with any draws.
        point_shot = None if type(pending) is _PendingReference else pending
        helper = object.__new__(Program)
        helper._lock = self._lock
        helper.__dict__.update(_pending_reference=None, _frame_cache=None, _frame_signature=None, _dem_cache=None,
                               _tableau_noise_enabled=False, _pauli_samplers=None, _measurement_results=[])
        helper.initial_tableau = cache.initial[0]
        helper._stabilizer_tableau = cache.initial[0]
        # The shot draws from a generator of its own in the saved state, so the module's generator
        # is neither read nor set (another thread may be drawing from it).
        fixed = point_shot is None and cache.fixed
        rng = random.Random(0 if point_shot is not None or fixed else None)
        if point_shot is None and not fixed:
            rng.setstate(pending.state)
        # The list may hold something else by now, and frozen_circuits below looks at that.
        def run():
            helper.circuits = self.circuits if cache.same_circuits(self.circuits) else cache.frozen_circuits()
            with_private_draws(rng, helper._run_fixed_reference if fixed else lambda: helper._simulate_tableau(SimulationOptions(shots=1)))
        _under_circuits([circuit for circuit in self.circuits if circuit is not None], run)
        if point_shot is not None:
            point_shot.settle(helper)
        self._take_reference(pending, helper)

    def _take_reference(self, pending, helper) -> None:
        """Keeps what still waits for `pending` from the Program that ran its shot, all of it or, after an exception, nothing."""
        results = {"_reference_records": None, "_measurement_results": helper._measurement_results if pending.results else None}
        tableau = {"_stabilizer_tableau": helper._stabilizer_tableau if pending.tableau else None}
        kept = {(True, True): {**results, **tableau, "_pending_reference": None}, (True, False): {**results, "_pending_reference": None},
                (False, True): {**tableau, "_pending_reference": None}}
        state = self.__dict__
        # A signal handler may have read or set the values during the shot. Each of these lines makes one call, at its end.
        if state["_pending_reference"] is pending and pending.tableau: state.pop("_lazy_tableau", None)      # noqa: E701
        if state["_pending_reference"] is pending: state.update(kept[pending.results, pending.tableau])      # noqa: E701

    # def enumerate_detector_shifts(self) -> dict[str, dict[str, str | np.ndarray]]:

    #     return

    def _run_added_up(self, method: str, shots, /, **options):
        """A sampling method for joined circuits that have an observable in common (see sdim._observable_sums)."""
        return _under_lock(self._lock, _observable_sums.run, self, method, () if shots is None else (shots,), options)

    def _run_with_parts(self, method: str, shots, /, **options):
        """A sampling method for circuits that its usual way refuses: with an observable that several lines of a
        joined circuit add to (see sdim._observable_sums), or with observable parts (see sdim._observables)."""
        if _observable_sums.repeat(self.circuits):
            return self._run_added_up(method, shots, **options)
        return _under_lock(self._lock, _sdim_module("_observables").run, self, method, () if shots is None else (shots,), options)

    def simulate(self, shots: int = 1, show_measurement: bool = False, record_tableau: bool = False, force_tableau: bool = False,
                 verbose: bool = False, show_gate: bool = False, exact: bool = False, 
                 building_error_mechanism : bool = False, raw_detector_output : bool = False, options: SimulationOptions = None) -> list[list[list[MeasurementResult]]] | tuple[list[list[list[MeasurementResult]]], dict[str, list(dict[str, str | np.ndarray])]]:
        """
        Runs the list of `Circuit` and applies the gates to the `stabilizer_tableau`.
        
        Note that using multiple shots without `record_tableau=True` or `force_tableau=True` will use the Pauli frame sampler.
        The rows of these shots for a seed are those of `sample_measurements(shots - 1)`.  sdim 2.0 gives other rows, with the
        same law.  The detectors are computed from them.

        One shot without noise at a prime q takes its outcomes from one 64-bit seed, which it draws from `random`.  This shot
        is another one than shot 0 of a call with more shots, and than that of sdim 2.0.  At a prime q, `force_tableau=True` gives
        the shot of sdim 2.0.  At every q it is that of `sample_measurements(1, method="tableau")`.

        `show_gate` and `verbose` then print **only the first shot**, the noiseless reference shot, while it runs (also
        when the shots after it run on the tableau, see below).  `show_measurement` prints every shot, as returned,
        once the simulation is done.

        The Pauli frame sampler needs a program that starts in a computational basis state, such as the default |0...0>.
        If the initial `tableau` is not one, the shots after the reference shot run on the tableau instead, which is as
        slow as `force_tableau=True`, and the results take the frame sampler's form described below.  Detectors are then
        evaluated on each shot's outcome shifts from the reference shot, (value - reference value) mod q, as for frame shots.

        Random measurement outcomes are drawn from Python's `random` module, and noise (on the tableau and in the frame
        sampler) from NumPy's global generator (`np.random`), so seed both (`random.seed` and `np.random.seed`) to
        reproduce a noisy run.

        Args:
            shots (int): The number of times to run the simulation.
            show_measurement (bool): Whether to print the measurement results of each shot, numbered from 1,
                with the values that are returned.
            verbose (bool): Whether to print the stabilizer tableau at each time step (of the first shot only
                with the Pauli frame sampler).
            show_gate (bool): Whether to print the gate name at each time step (of the first shot only
                with the Pauli frame sampler).
            record_tableau (bool): Whether to record the tableau after each measurement.
            force_tableau (bool): Whether to force the use of the tableau method.
            exact (bool): Kept for compatibility. Composite-dimension measurements are always
                computed exactly, so it has no effect.
            building_error_mechanism (bool): Flag to generate exhaustive noise sequences to sample detector and logical operator shift data.
                Not for manual use, and only for programs that start in a computational basis state
            raw_detector_output (bool): Flag for returning 2D matrices for detection events indexed as (sequential detector index, shot)
            options (SimulationOptions): An optional SimulationOptions object.

        Returns:
            list, 3D list, or tuple: Depending on how the circuit is simulated:
                - If `shots == 1`, returns a list of `MeasurementResult` instances.
                - If `shots > 1` with `record_tableau=True` or `force_tableau=True`, returns a 3D list of
                `MeasurementResult` objects.  The first axis is the qudit position,
                the second axis is the measurement index (number of times a qudit was measured in a Circuit),
                and the third axis is the shot number.
                - Otherwise (`shots > 1` with the Pauli frame sampler), returns a tuple `(measurements, detectors)`.
                `measurements` is the 3D list described above, with shot 0 being the reference tableau shot.
                `detectors` is a dict with keys 'detectors' and 'logicals', each a list of {'label', 'data'} entries
                in circuit order, or a pair of 2D arrays indexed as (detector index, shot) when `raw_detector_output=True`.
                Detector data covers the `shots - 1` frame shots and does not include the reference shot.
                RESET also adds a measurement round for its qudit, since it is applied as a measurement followed by a correction.

        Raises:
            ValueError: If a circuit holds T or T_INV, in every mode: these gates are not Clifford, so neither
                the tableau nor the frame sampler can simulate them (see sdim.magic).  Also if a detector or
                observable refers to a measurement that does not exist.
        """
        if (options is None and SimulationOptions is _SIMULATION_OPTIONS
                and SimulationOptions.__init__ is _SIMULATION_OPTIONS_INIT and SimulationOptions.__new__ is object.__new__):
            shown = show_measurement or record_tableau or verbose or show_gate
            if (shown is False and type(shots) is int and shots == 1 and type(self) is Program and type(circuits := self.circuits) is list
                    and circuits and type(store := getattr(circuits[0], "__dict__", {}).get("operations")) is _OperationStore
                    and (unread := store.unread) is not None and not unread[1][0].has_noise() and force_tableau is exact is raw_detector_output is building_error_mechanism is False
                    and (made := self._text_shot()) is not None):
                return made
            options = SimulationOptions(shots, show_measurement, record_tableau, force_tableau,
                                        verbose, show_gate, exact, raw_detector_output)
        else:
            if options is None:
                options = SimulationOptions(
                    shots=shots,
                    show_measurement=show_measurement,
                    record_tableau=record_tableau,
                    force_tableau=force_tableau,
                    verbose=verbose,
                    show_gate=show_gate,
                    exact=exact,
                    raw_detector_output=raw_detector_output
                )
            shown = options.show_measurement or options.record_tableau or options.verbose or options.show_gate
        if _observable_sums.repeat(self.circuits):
            return self._run_added_up("simulate", None, options=options, building_error_mechanism=building_error_mechanism)
        if ("simulate", type(self.__dict__.get("initial_tableau"))) not in _READY or shown:
            few = options.record_tableau or options.force_tableau or type(options.shots) is int and options.shots == 1
            _load_for(self, "shots" if not few else "shown" if shown else "shot")
        try:
            made = _under_program(self, self._simulate, options, building_error_mechanism)
            if made is _object_shot.LOAD:
                made = _object_shot.with_random(self, _under_program, self, self._simulate, options, building_error_mechanism)
            return made
        except ObservablePartsError:
            pass
        return self._run_with_parts("simulate", None, options=options, building_error_mechanism=building_error_mechanism)

    def _simulate(self, options: SimulationOptions, building_error_mechanism: bool):
        # Every mode refuses T and T_INV (again: the circuits may have changed since the Program was
        # built) and checks the detector record references up front, before simulating anything.
        if (_streams.EVENTS and isinstance(options.shots, (int, np.integer)) and options.shots == 1
                and (made := self._symbol_shot(options)) is not None):
            return made
        if lacking := "random" not in _NUMPY:
            one = type(options.shots) is int and options.shots == 1
            composite = _streams.COMPOSITE and type(self.__dict__.get("initial_tableau")) in (PendingWeyl, WeylTableau)
            if one and not composite and self._shot_has_noise(options.verbose or options.show_gate or options.record_tableau
                                                              or options.show_measurement):
                return _object_shot.LOAD
        if (type(options) is _SIMULATION_OPTIONS and type(options.shots) is int and options.shots == 1
                and not (options.verbose or options.show_gate or options.record_tableau or options.show_measurement)):
            records = self._flat_shot()
            if records is not None:
                return self._flat_results(records)
        if (_streams.COMPOSITE and options.shots == 1 and hasattr(options.shots, "__index__")     # 1.0 raises below
                and (parted := self._parted_shots()) is not None):
            return parted(options, False)
        if (lacking and (composite or not one) and (one or options.record_tableau or options.force_tableau)
                and self._shot_has_noise(True)):
            return _object_shot.LOAD
        _check_simulation(self.circuits)
        if options.shots > 1 and not options.record_tableau and not options.force_tableau:
            if not self._starts_in_basis_state():
                return self._sample_with_tableau(options, building_error_mechanism)
            tableau_options = copy.copy(options)
            tableau_options.shots = 1
            tableau_options.show_measurement = False  # every shot is printed at the end
            events = None if building_error_mechanism else self._event_shots(options.shots - 1)
            try:
                self._tableau_noise_enabled = False
                if events is None:
                    self._simulate_tableau(tableau_options)
                elif self._pending_reference is not None or options.verbose or options.show_gate:
                    self._drawn_reference(events[1].seed, tableau_options)
            finally:
                self._tableau_noise_enabled = True
            
            # Convert flattened reference results to structured array
            ref_array = self._results_to_array(self.measurement_results)
            if events is None and not building_error_mechanism and self._keeps_fixed_reference():
                # The rows are those of the array methods, which have a reference shot of their own.
                ref_array["measurement_value"] = self._fixed_outcomes()
            
            # Build the IR.  Normal sampling draws noise inside the frame simulation, one gate at a time;
            # building error mechanisms enumerates every noise event up front instead.
            num_shots = options.shots - 1 if not building_error_mechanism else options.shots

            num_qudits = self.stabilizer_tableau.num_qudits
            noise = noise_model = plan = None
            if building_error_mechanism:
                ir_array, noise, detector_info = self._build_ir(self.circuits, num_shots, building_error_mechanism, num_qudits=num_qudits)
                noise_model = None
            else:
                built = None if events is None else self._drawn_frame(ref_array, num_shots, num_qudits)
                if built is not None:
                    ir_array, detector_info, plan = built
                else:
                    ir_array, noise, detector_info, noise_model = self._build_ir(self.circuits, num_shots, sample_noise=False, num_qudits=num_qudits)
            
            # Run frame simulation
            frame_run = _run_frame(
                ir_array, ref_array, 
                self.stabilizer_tableau.num_qudits,
                self.stabilizer_tableau.dimension,
                num_shots,
                noise, 
                detector_info,
                noise_model,
                None if events is None else events[0](),
                plan
            )
            
            # Combine results
            measurements = self._combine_frame_run(frame_run, ref_array, self.stabilizer_tableau.dimension)
            if options.show_measurement:
                for shot in range(num_shots + 1):
                    self._print_shot(shot)
            return measurements, self._combine_detector_results(detector_info, frame_run.detector_results, options.raw_detector_output)
        else:
            return self._simulate_tableau(options)

    def sample_detectors(self, shots: int, *, chunk_size: int | None = None, dtype=np.int64,
                         bit_packed: bool = False, method: str = "frame",
                         reference: str = "tableau") -> tuple[np.ndarray, np.ndarray]:
        """
        Samples detector and observable values, as arrays.

        The method draws the noise events of the `shots` noisy shots and adds up what they
        change in the detectors and observables.  It builds no `MeasurementResult` objects, which
        is where `simulate` spends nearly all of its time for many shots.  The arrays have the layout of
        `sdim.dem.DetectorErrorModel.sample`.  Row s holds the values of column s of the
        arrays that `simulate(shots=shots + 1, raw_detector_output=True)` returns.

        `shots` counts the noisy shots only, and the reference shot is not returned.  With
        the same seeds the rows are those of `simulate(shots=shots + 1)`.  (`simulate(shots=1)`
        runs one noisy shot on the tableau instead.)  The random numbers come from
        Python's `random` module and NumPy's global generator, so seed both with `random.seed`
        and `np.random.seed` to reproduce a call.  sdim 2.0 gives other rows for
        the same seeds, with the same law.  The values do not depend on chunk_size or dtype.  A
        detector that is random without noise can have other values here than in `simulate`.  To
        have such detectors and the records from the same shots, use `simulate`.

        Detectors and observables that are linear in their records (sums of integer multiples
        of rec[k] and integers, with % only by multiples of q and ** only of constants or by 0
        and 1) are evaluated mod q in a compiled loop, at a cost per shot that follows their
        number of terms.  Any other expression is evaluated by its compiled function, as in
        `simulate`.

        Some programs still run gate by gate in the Pauli frame simulator, such as those of a
        subclass that makes its own frame shots.  This depends on the program only.  At
        dimensions 2 and 3 the frame simulator packs 64 shots into each machine word (one bit
        plane at dimension 2, two at dimension 3) and runs each gate on whole words.  It makes the
        same random draws, and so returns the same values, as the kernel of the other dimensions,
        which keeps one shot per integer.  There a piece of shots keeps one bit per record per
        shot (two at dimension 3) rather than an int32, in about the same memory.

        The frame simulator keeps one piece of shots in memory: an int32 per record (M, M_X or
        RESET) per shot, about 2 MiB by default and at most chunk_size shots, plus a frame of
        about 1 MiB.  So the memory besides the returned array does not grow with shots.

        A program whose initial tableau is not a computational basis state cannot use the frame
        simulator.  As in `simulate`, its shots then run on the tableau, which is as slow as
        `force_tableau=True`, and detectors are evaluated on each outcome's shift from the
        reference shot, (value - reference value) mod q.

        Afterwards `measurement_results` holds a noiseless reference shot alone, and
        `stabilizer_tableau` its final state.  The shot runs when one of them is first read.  At composite
        q it is the same shot in every call.

        A call on the same circuits as the call before it keeps the IR, the frame plan and the
        compiled detectors on the program, and later calls reuse them while the circuits, their
        instructions and params, and the initial tableau stay unchanged.  The values, the
        states of both generators, `measurement_results` and `stabilizer_tableau` are what they
        would be without the reuse.  The kept build costs memory, about 34 MB more for a program
        of 146,414 operations on 881 qudits (see _FrameCache).

        With method="dem" the method samples the program's detector error model instead: the
        model that `sdim.dem.DetectorErrorModel.from_circuit` builds from the program's circuits,
        in order, on the program's qudits (negative indices count back from its last qudit, as
        above).  Where the model exists, its values have the law of the default's, since both add
        up the same faults' effects on the detectors and observables.  They come from another
        random stream, though, so under the same seeds they differ from the default's.  The call runs no reference shot.  It
        makes one draw from NumPy's global generator, s = int(np.random.randint(0, 2**64,
        dtype=np.uint64)), and its rows are those of
        `DetectorErrorModel.from_circuit(circuit).sample(shots, seed=s, fast=True)`, whatever
        chunk_size is.  Python's `random` module, `measurement_results` and `stabilizer_tableau` are left as
        they are.  The program keeps the packed model and reuses it while its circuits, their
        instructions and params, and its number of qudits and dimension stay unchanged, at the
        memory of the model's sampler arrays.  The model needs a prime dimension, an initial
        tableau that is a computational basis state, and detectors and observables that are
        linear in their records with no constant term and deterministic without noise (see
        `from_circuit`).  Like the frame simulator's, its values are the shifts from the
        noiseless values, so a detector that is 1 without noise reads 0 in a shot with no fault.

        Args:
            shots (int): Number of noisy shots, a Python or NumPy integer.
            chunk_size (int, optional): Most shots simulated at a time, a Python or NumPy
                integer of at least 1.  Rounded down to a multiple of the frame simulator's
                block of 64 to 4096 shots, and up to at least one block.  By default a piece
                holds about 2 MiB of records, which keeps it in cache.  On the tableau path
                each shot builds a `MeasurementResult` per record, so a default piece holds
                fewer shots there.  With method="dem" it only bounds the rows drawn at a
                time, in whole blocks of 256 shots.
            dtype ("auto" or an integer dtype, optional): dtype of the returned values.
                int64 by default.  "auto" picks the narrowest of uint8, uint16 and uint32 that
                holds q - 1.  Any other integer dtype must hold q - 1.
            bit_packed (bool, optional): Return the values bit-packed, in the format of stim's
                `bit_packed=True`: n columns become uint8 rows of ceil(n / 8) bytes, with
                column c in bit c % 8 (least significant first) of byte c // 8 and the bits
                past the last column 0.  For qubits (dimension 2) only.  dtype is still checked
                but not used.  False by default.
            method (str, optional): "frame" (the default) samples with the Pauli frame
                simulator, and "dem" samples the program's detector error model (see above).
            reference (str, optional): "tableau" (the default) runs the reference shot on the
                tableau.  "phase_space" makes it with the phase space engine, at odd q
                only.  The detector and observable values are the same under the same NumPy
                seed.  The draws from `random`, `measurement_results` and `stabilizer_tableau`
                differ (see sample_measurements).

        Returns:
            tuple[np.ndarray, np.ndarray]: Detector values with shape (shots, num_detectors)
                and observable values with shape (shots, num_observables), as C-contiguous
                residues mod q of the given dtype.  Columns follow the order of the DETECTOR
                and LOGICAL_OBSERVABLE gates in the circuits.  With bit_packed=True, uint8 arrays
                with shapes (shots, ceil(num_detectors / 8)) and (shots, ceil(num_observables / 8)).

        Raises:
            TypeError: If shots or chunk_size is not an integer.
            ValueError: If shots is negative, chunk_size is below 1, dtype is not "auto" or an
                integer dtype that holds q - 1, bit_packed is true for a dimension other than 2,
                method is not "frame" or "dem", or the program has a problem that `simulate`
                refuses with a ValueError when it uses the frame simulator, such as a detector
                that refers to a measurement record that does not exist.  With method="dem",
                also if the initial tableau is not a computational basis state, or the program
                has no detector error model that the DEM sampler can draw:
                `DetectorErrorModel.from_circuit` refuses its circuits (a dimension that is not
                prime, or a detector or observable that is not linear, has a constant term or
                is not deterministic without noise).
            IndexError: If a gate acts on a qudit outside the program.
        """
        try:
            rows = None
            if (type(shots) is int and 0 < shots <= _MORE_SHOTS and chunk_size is None and method == "frame"
                    and reference == "tableau" and self.__dict__.get("_event_sums") is None
                    and (forward := _frame_forward(self)) is not None):
                if _backend._native() is None:
                    _load_for(self, "detectors")
                rows = _under_lock(self._lock, forward.few_detectors, self, shots, dtype, bit_packed, shots > _FEW_SHOTS)
                if rows is forward.LOAD_CORE:
                    _circuit_object.circuit_core()
                    rows = _under_lock(self._lock, forward.few_detectors, self, shots, dtype, bit_packed, shots > _FEW_SHOTS)
                if rows:
                    return rows
            if ("detectors", type(self.__dict__.get("initial_tableau"))) not in _READY:
                _load_for(self, "detectors")
            return _under_program(self, self._draw_detectors, shots, chunk_size, dtype, bit_packed, method, reference,
                                  rows is not False)
        except ObservablePartsError:
            pass
        return self._run_with_parts("sample_detectors", shots, chunk_size=chunk_size, dtype=dtype, bit_packed=bit_packed,
                                    method=method, reference=reference)

    def _draw_detectors(self, shots, chunk_size, dtype, bit_packed, method, reference, forward):
        sampler = self._detector_sampler(shots, chunk_size, dtype, bool(bit_packed), method, reference, forward)
        return sampler.take(sampler.shots)

    def iter_detectors(self, shots: int, *, chunk_size: int | None = None, dtype=np.int64,
                       bit_packed: bool = False, method: str = "frame", reference: str = "tableau"):
        """
        Samples detector and observable values like `sample_detectors`, one chunk at a time.

        The call takes the draws from both global generators that `sample_detectors` takes, and
        returns an iterator.  The iterator simulates the shots as
        it goes and yields `(detectors, observables)` for chunk_size shots at a time (the last
        chunk may be shorter, and shots = 0 yields nothing).  Put together, the chunks equal what
        `sample_detectors(shots)` returns under the same seeds, whatever chunk_size is.  The
        memory in use follows chunk_size and not shots, so this is the form for many shots of a
        large circuit.

        For a program whose initial tableau is not a computational basis state, the shots run
        on the tableau as the iterator goes, so they keep drawing from Python's `random` module
        and NumPy's global generator, and other draws between chunks change them.

        With method="dem" the chunks are drawn from the program's detector error model, as in
        `sample_detectors(method="dem")`: the call builds or reuses the model and makes the one
        draw from NumPy's global generator that seeds the stream, and the iterator draws nothing
        from the global generators, so the chunks put together equal
        `sample_detectors(shots, method="dem")` under the same seed, whatever chunk_size is.

        Args:
            shots (int): Number of noisy shots, a Python or NumPy integer.
            chunk_size (int, optional): Shots per chunk, a Python or NumPy integer of at
                least 1.  By default as many as fit in about 32 MiB of output rows.  The shots
                are simulated in pieces of about 2 MiB of records (fewer shots on the tableau
                path, where each shot builds a `MeasurementResult` per record), and of at most
                chunk_size shots.  The frame simulator runs whole blocks of 64 to 4096 shots,
                and keeps the rows of at most one block for the next chunk.  With method="dem"
                the blocks hold 256 shots.
            dtype ("auto" or an integer dtype, optional): dtype of the returned values.
                int64 by default.  "auto" picks the narrowest of uint8, uint16 and uint32 that
                holds q - 1.  Any other integer dtype must hold q - 1.
            bit_packed (bool, optional): Return the values bit-packed, in the format of stim's
                `bit_packed=True`: n columns become uint8 rows of ceil(n / 8) bytes, with
                column c in bit c % 8 (least significant first) of byte c // 8 and the bits
                past the last column 0.  For qubits (dimension 2) only.  dtype is still checked
                but not used.  False by default.
            method (str, optional): "frame" (the default) samples with the Pauli frame
                simulator, and "dem" samples the program's detector error model, as in
                `sample_detectors`.
            reference (str, optional): "tableau" (the default) runs the reference shot on the
                tableau.  "phase_space" makes it with the phase space engine, at odd q
                only, as in `sample_detectors`.

        Returns:
            Iterator[tuple[np.ndarray, np.ndarray]]: For each chunk of n shots, detector values
                with shape (n, num_detectors) and observable values with shape
                (n, num_observables), as in `sample_detectors`, or bit-packed with bit_packed=True.

        Raises:
            TypeError: If shots or chunk_size is not an integer.
            ValueError: If shots is negative, chunk_size is below 1, dtype is not "auto" or an
                integer dtype that holds q - 1, bit_packed is true for a dimension other than 2,
                method is not "frame" or "dem", or the program has a problem that `simulate`
                refuses with a ValueError when it uses the frame simulator, such as a detector
                that refers to a measurement record that does not exist.  With method="dem",
                also as in `sample_detectors`.
            IndexError: If a gate acts on a qudit outside the program.
        """
        try:
            def make():
                return self._detector_sampler(shots, chunk_size, dtype, bool(bit_packed), method, reference)
            _load_for(self, "detectors")
            sampler = _under_program(self, make)
            return sampler.chunks(sampler.chunk_size)
        except ObservablePartsError:
            pass
        return self._run_with_parts("iter_detectors", shots, chunk_size=chunk_size, dtype=dtype, bit_packed=bit_packed,
                                        method=method, reference=reference)

    def sample_measurements(self, shots: int, *, chunk_size: int | None = None, dtype=np.int64,
                            bit_packed: bool = False, method: str = "frame",
                            reference: str = "tableau", _reset_columns: bool = True) -> np.ndarray:
        """
        Samples measurement outcomes, as one array.

        The method draws the noise events of the `shots` noisy shots and one uniform number for
        each random outcome, and builds no `MeasurementResult` objects.  The
        difference (row - `measurement_results`) mod q of any row satisfies every linear relation
        that the outcomes have without noise, up to the effect of the row's own noise.  So a
        detector computed from the differences has the value of the detector in that shot, less
        its value without noise.  The random outcomes of a row need not be a frame shift away
        from those of the reference shot.

        Column r is the r-th M, M_X or RESET of the program in circuit order, over the
        program's circuits in the order they were added.  A RESET has a column because it is
        applied as a measurement followed by a correction, as in `simulate`.  The detector
        record rec[k] counts only M and M_X, so in a program with RESET the column of rec[k]
        is not k.  If column r measures qudit index q, and m earlier columns measure q, then

            sample_measurements(shots)[s, r] == measurements[q][m][s + 1].measurement_value

        where `measurements` is the first element that `simulate(shots=shots + 1)` returns
        under the same seeds.  Index 0 of its last axis is the noiseless reference shot, which
        this array does not include.  The `deterministic` flags of `MeasurementResult` are
        not returned.

        `shots` counts the noisy shots only, and the reference shot is not returned.  With
        the same seeds the rows are those of `simulate(shots=shots + 1)`.  (`simulate(shots=1)`
        runs one noisy shot on the tableau instead.)  The random numbers come from
        Python's `random` module and NumPy's global generator, so seed both with `random.seed`
        and `np.random.seed` to reproduce a call.  sdim 2.0 gives other rows for
        the same seeds, with the same law.  The values do not depend on chunk_size or dtype.

        Some programs still run gate by gate in the Pauli frame simulator, such as those of a
        subclass that makes its own frame shots.  This depends on the program only.  At
        dimensions 2 and 3 the frame simulator packs 64 shots into each machine word (one bit
        plane at dimension 2, two at dimension 3) and runs each gate on whole words.  It makes the
        same random draws, and so returns the same values, as the kernel of the other dimensions,
        which keeps one shot per integer.  There a piece of shots keeps one bit per record per
        shot (two at dimension 3) rather than an int32, in about the same memory.

        The frame simulator keeps one piece of shots in memory: an int32 per record (M, M_X or
        RESET) per shot, about 2 MiB by default and at most chunk_size shots, plus a frame of
        about 1 MiB.  So the memory besides the returned array does not grow with shots.

        A program whose initial tableau is not a computational basis state cannot use the frame
        simulator.  As in `simulate`, its shots then run on the tableau, which is as slow as
        `force_tableau=True`, and detectors are evaluated on each outcome's shift from the
        reference shot, (value - reference value) mod q.

        Afterwards `measurement_results` holds a noiseless reference shot alone, and
        `stabilizer_tableau` its final state.  The shot runs when one of them is first read.  At composite
        q it is the same shot in every call.

        A call on the same circuits as the call before it keeps the IR, the frame plan and the
        compiled detectors on the program, and later calls reuse them while the circuits, their
        instructions and params, and the initial tableau stay unchanged.  The values, the
        states of both generators, `measurement_results` and `stabilizer_tableau` are what they
        would be without the reuse.  The kept build costs memory, about 34 MB more for a program
        of 146,414 operations on 881 qudits (see _FrameCache).

        With method="tableau" the method runs every shot on the stabilizer tableau instead, as
        `simulate(shots=1, force_tableau=True)` does, noise included, and returns its outcomes as an array without
        building a `MeasurementResult` per measurement.  Row s holds the outcomes of the s-th of
        `shots` successive calls of that kind, in the column order above: the call makes
        the same random draws from `random` and `np.random`, in the same order, as those calls,
        and leaves the same `measurement_results` and `stabilizer_tableau` as the last of them
        (the result objects are made when `measurement_results` is first read).  If a draw
        raises, the results before it and the tableau where the shot stopped are kept, as in
        `simulate`.  There is no reference shot and no frame simulator, and chunk_size is
        checked but not used.  With shots = 0 nothing runs.

        With method="phase_space", at odd q only, prime or not, every shot follows one point of
        phase space (see sdim/tableau/PHASE_SPACE.md).  The rows are independent noisy shots with
        exactly the law of method="tableau", but other values under the same seeds.  A shot costs a
        few additions per gate, whatever q and the number of qudits are.  Any initial
        ExtendedTableau works, and at composite q the start must be |0...0>.  The call makes one
        draw from `random` and one from NumPy's global generator, which seed all its shots, so the
        last rows depend on `shots`.  chunk_size is checked but not used.  Afterwards
        `measurement_results` and `stabilizer_tableau` are those of the last shot.  Both run one
        shot on the tableau when they are first read, for the `deterministic` flags and the X and Z
        blocks.  The destabilizers' phases, which no outcome depends on, are not those of the shot.
        With shots = 0 nothing runs.

        With reference="phase_space", at odd q only, the frame simulator's reference shot
        comes from the same engine, which saves the tableau shot at the first call.  It makes one
        64-bit draw from `random` instead of one draw per random measurement, so its outcomes are
        others under the same seeds, with the same law.  The draw from NumPy's generator and the
        frame shifts stay the same.  `measurement_results` and `stabilizer_tableau` hold the
        reference shot and run the tableau when they are read, as above.

        Args:
            shots (int): Number of noisy shots, a Python or NumPy integer.
            chunk_size (int, optional): Most shots simulated at a time, a Python or NumPy
                integer of at least 1.  Rounded down to a multiple of the frame simulator's
                block of 64 to 4096 shots, and up to at least one block.  By default a piece
                holds about 2 MiB of records, which keeps it in cache.  On the tableau path
                each shot builds a `MeasurementResult` per record, so a default piece holds
                fewer shots there.
            dtype ("auto" or an integer dtype, optional): dtype of the returned values.
                int64 by default.  "auto" picks the narrowest of uint8, uint16 and uint32 that
                holds q - 1.  Any other integer dtype must hold q - 1.
            bit_packed (bool, optional): Return the values bit-packed, in the format of stim's
                `bit_packed=True`: n columns become uint8 rows of ceil(n / 8) bytes, with
                column c in bit c % 8 (least significant first) of byte c // 8 and the bits
                past the last column 0.  For qubits (dimension 2) only.  dtype is still checked
                but not used.  False by default.
            method (str, optional): "frame" (the default) samples with the Pauli frame
                simulator after a reference shot, "tableau" runs each shot on the tableau
                as `simulate(shots=1, force_tableau=True)` does, and "phase_space" follows one point of phase space
                per shot (see above).
            reference (str, optional): "tableau" (the default) runs the reference shot on the
                tableau.  "phase_space" makes it with the phase space engine, at odd q
                only (see above).

        Returns:
            np.ndarray: The outcomes with shape (shots, number of M, M_X and RESET gates), as
                C-contiguous residues mod q of the given dtype.  With bit_packed=True, a uint8
                array with shape (shots, ceil(number of those gates / 8)).

        Raises:
            TypeError: If shots or chunk_size is not an integer.
            ValueError: If shots is negative, chunk_size is below 1, dtype is not "auto" or an
                integer dtype that holds q - 1, bit_packed is true for a dimension other than 2,
                method or reference is not one of the names above, "phase_space" is asked for at an
                even dimension or a start it does not take, or the program has a problem that `simulate`
                refuses with a ValueError when it uses the frame simulator, such as a detector
                that refers to a measurement record that does not exist.  With
                method="tableau", what `simulate(shots=1)` raises.
        """
        try:
            if (method == "tableau" and dtype is np.int64 and type(shots) is int and shots == 1 and chunk_size is None
                    and bit_packed is False and reference == "tableau" and _reset_columns is True):
                row = self._one_shot_row()
                if row is not None:
                    return row
            records = None
            if (type(shots) is int and shots == 1 and "_record_plan" not in self.__dict__ and chunk_size is None and method == "frame"
                    and reference == "tableau" and _reset_columns is True and type(self) is Program
                    and _unread_store(self.circuits) is not None and (row := self._text_row(dtype, bit_packed)) is not None):
                return row
            if type(shots) is int and 0 < shots <= _MORE_SHOTS and chunk_size is None and method == "frame" and reference == "tableau":
                if _RECORD_CALLS is not None and "_record_plan" in self.__dict__:
                    if _FORKING:
                        _let_fork()     # the extension takes the lock in this call
                    rows = _RECORD_CALLS.next(self, shots, dtype, bit_packed, _reset_columns)
                    if rows is not None:
                        return rows
                records = _record_fills(self)
            if (call := "tableau" if method == "tableau" else "records", type(self.__dict__.get("initial_tableau"))) not in _READY:
                _load_for(self, call)
            rows = _under_program(self, self._draw_measurements, shots, chunk_size, dtype, bit_packed, method,
                                  reference, _reset_columns, records)
            if rows is _object_shot.LOAD:
                rows = _object_shot.with_random(self, _under_program, self, self._draw_measurements, shots, chunk_size, dtype,
                                                bit_packed, method, reference, _reset_columns, records)
            return rows
        except ObservablePartsError:
            pass
        return self._run_with_parts("sample_measurements", shots, chunk_size=chunk_size, dtype=dtype,
                                    bit_packed=bit_packed, method=method, reference=reference,
                                    **({} if _reset_columns else {"_reset_columns": False}))

    def _text_row(self, dtype, bit_packed) -> np.ndarray | None:
        """The row of sample_measurements(1) for the first call on a circuit from a text (see _object_shot.first_row), or None."""
        if ("_first_row" in self.__dict__ or _backend._native() is None or not _streams.EVENTS
                or _chain() is not None or _own_shots(self)):
            return None
        return _under_lock(self._lock, _object_shot.first_row, self, dtype, bit_packed)

    def _draw_measurements(self, shots, chunk_size, dtype, bit_packed, method, reference, _reset_columns, records):
        if reference != "tableau":
            _check_reference(reference, method)
        if method == "tableau":
            return self._tableau_measurements(shots, chunk_size, dtype, bool(bit_packed), bool(_reset_columns))
        if method == "phase_space":
            return _sdim_module("_phase_shots").sample_measurements(self, shots, chunk_size, dtype,
                                                                    bool(bit_packed), bool(_reset_columns))
        if method != "frame":
            raise ValueError(f'method must be "frame", "tableau" or "phase_space", not {method!r}.')
        if records is not None:
            rows = records.few_records(self, shots, dtype, bool(bit_packed), bool(_reset_columns), shots > _FEW_SHOTS)
            if rows is not None:
                if _RECORD_CALLS is None:
                    globals()["_RECORD_CALLS"] = records.next_calls()
                return rows
        sampler = self._array_sampler(shots, chunk_size, dtype, detectors=False, bit_packed=bool(bit_packed),
                                      reference=reference, reset_columns=bool(_reset_columns))
        return sampler.take(sampler.shots)[0]

    def _tableau_measurements(self, shots, chunk_size, dtype, bit_packed: bool, reset_columns: bool = True, *,
                              tried: bool = False) -> np.ndarray:
        """
        sample_measurements(method="tableau"): `shots` shots of simulate(shots=1, force_tableau=True), as one array.  `tried`:
        _lazy_array_shot has just returned None for this call.
        """
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"Cannot sample a negative number of shots, {shots}.")
        if chunk_size is not None:
            chunk_size = operator.index(chunk_size)
            if chunk_size < 1:
                raise ValueError(f"chunk_size must be at least 1, not {chunk_size}.")
        dimension = self._tableau_size()[1]
        # int64 already holds every supported residue.
        if dtype is not np.int64 or bit_packed or type(dimension) is not int:
            dtype = _sample_dtype(dtype, dimension)
            if bit_packed:
                _check_bit_packed(dimension)
        if shots == 1 and dtype is np.int64 and not bit_packed and type(dimension) is int:
            values = None if tried else self._lazy_array_shot()    # makes simulate's checks
            if values is not None:
                return values if reset_columns or values is _object_shot.LOAD else values[:, _measured_rows(self.circuits)]
        else:
            # simulate's checks, up front.
            _check_simulation(self.circuits)
        shown = None if reset_columns else _measured_rows(self.circuits)
        out = None
        options = SimulationOptions(shots=1)
        single = shots == 1 and dtype is np.int64 and not bit_packed and type(dimension) is int
        qubits = type(dimension) is int and dimension == 2
        parted = self._parted_shots() if _streams.COMPOSITE and not single else None
        if parted is None and shots and _object_shot.lacks_random() and self._shot_has_noise(True):
            return _object_shot.LOAD
        for shot in range(shots):
            values = self._simulate_tableau(options, array=True) if parted is None else parted(options, True)
            if values is _object_shot.LOAD:     # at the first shot, if ever
                return values
            values = values if parted is None else values[0]
            if shown is not None:
                values = values[shown]
            if single:
                # Reduce the row view directly into an independent (1, count) array.
                values = values[None, :]
                return values & 1 if qubits else values % dimension
            if out is None:
                out = np.empty((shots, values.shape[0]), dtype=dtype)
            out[shot] = values & 1 if qubits else values % dimension
        if out is None:
            count = sum(instruction.gate_id in (14, 15, 16)
                        for circuit in self.circuits for instruction in circuit.operations)
            out = np.empty((0, count if shown is None else shown.shape[0]), dtype=dtype)
        return _bit_packed_rows(out.astype(np.uint8)) if bit_packed else out

    def _one_shot_row(self):
        """
        _tableau_measurements(1, None, np.int64, False) under the locks of _under_program,
        with fewer steps before the shot.  For a program of one circuit in
        an open store that starts from the default tableau.  None for any other, with nothing done.
        """
        native = _backend._native() if type(self) is Program else None      # not under the lock, since it may load
        if native is None:
            _load_for(self, "tableau")
        # `_serialized` written out, which saves a short shot one more Python call.
        lock = self._lock
        outer = lock._is_owned()
        if _FORKING and not outer:
            _let_fork()
        try:
            if not outer:
                lock.acquire()
            row = None if native is None else native.program_shot(self.__dict__, _ONE_CALL)
            if row is None:
                circuits = self.circuits
                store = _open_store(circuits[0]) if type(circuits) is list and len(circuits) == 1 else None
                if store is not None and type(self.__dict__.get("initial_tableau")) is PendingIdentity:
                    row = store.held(self._one_shot_row_now)
        finally:
            if not outer:
                try:
                    lock.release()
                except RuntimeError:
                    pass
        if row is _object_shot.LOAD:
            return _object_shot.with_random(self, self._one_shot_row)
        return row

    def _one_shot_row_now(self):
        if _object_shot.lacks_random() and self._shot_has_noise():
            return _object_shot.LOAD
        row = self._lazy_array_shot()
        return self._tableau_measurements(1, None, np.int64, False, tried=True) if row is None else row

    def _flat_shot(self):
        """
        One tableau shot from the default tableau, run by sdim._native on the object of the program's one
        circuit (see _object_shot.tableau_shot) or straight from the arrays that hold its operations
        (tableau_runner.flat_shot).  It makes the checks of _check_simulation first and then the same draws,
        and leaves the same tableau and measurement_results behind as _run_tableau, both made when they are read.

        Returns:
            sdim._native.CoreRecords | sdim._native.FlatRecords | None: The records, or None where the shot does
                not run that way, also where a check fails, unless it raises the error itself.  Then nothing has
                changed and nothing was drawn.
        """
        circuits = self.circuits
        if (type(self) is not Program or Program.measurement_results is not _PROGRAM_RESULTS
                or Program.stabilizer_tableau is not _PROGRAM_TABLEAU
                or type(circuits) is not list or len(circuits) != 1 or type(circuits[0]) is not Circuit):
            return None
        store = _open_store(circuits[0])
        initial = self.__dict__.get("initial_tableau")
        if store is None or type(initial) is not PendingIdentity:
            return None
        runner = _sdim_module("tableau.tableau_runner")
        ran, noise_on = None, self._tableau_noise_enabled
        # A circuit without an object is taken for a noiseless one first. flat_shot stops at a noise gate.
        if store.unread is None and store.folded and not _keeps_loops(store):
            _check_simulation(circuits)     # which writes them out
        plain = store.unread is None and not store.folded and store.kept_core is None
        if plain:
            ran = runner.flat_shot(store, initial, noise_on, _records_needed_cached)
        if ran is None and (store.unread is not None or store.folded or runner._has_noise_gate(store)) and self._native_noise():
            if store.unread is None:
                _check_simulation(circuits, True)
            ran = _object_shot.tableau_shot(circuits[0], initial)
        if ran is None and not plain:
            ran = runner.flat_shot(store, initial, noise_on, _records_needed_cached)
        if ran is None:
            return None
        lazy, records = ran
        # The results and the tableau of an earlier reference shot that nobody has read are replaced too.
        self._keep_shot(lazy, _FlatShotRecords(initial.num_qudits, records))
        return records

    def _text_shot(self) -> list | None:
        """
        simulate() with its defaults for a program of one circuit that has only been read from a text: the shot of `_symbol_shot`
        in one call of sdim._native. None for any other program, with nothing done.
        """
        circuits = self.circuits
        store = _unread_store(circuits)
        if (store is None or (unread := store.unread) is None or "apply_gate" in self.__dict__ or unread[1][0].has_noise()
                or (native := _backend._native()) is None):
            return None
        return None if _observable_sums.repeat(circuits) else _under_lock(self._lock, self._text_shot_now, native)

    def _text_shot_now(self, native) -> list | None:
        records = native.program_records(self.__dict__, _ONE_SIMULATE)
        if type(records) is int:            # a seed, for a circuit that only the tableau runs
            outcomes = SymbolOutcomes(self.__dict__["initial_tableau"].dimension, records)
            return _with_circuits(self, with_private_draws, (outcomes, lambda: self._simulate_tableau(_SIMULATION_OPTIONS())))
        return None if records is None else self._flat_results(records)

    def _shot_has_noise(self, two: bool = False) -> bool:
        """
        Whether a tableau shot draws noise, or with `two` whether it has an N2, the only gate whose noise the tableau itself draws from
        NumPy. Call it with the locks of the program and its circuits.
        """
        if not self._tableau_noise_enabled:
            return False
        for circuit in self.circuits:
            store = _open_store(circuit)
            unread = None if store is None else store.unread
            if (unread[1][0].has_noise(bool(two)) if unread is not None
                    else _tableau_runner._has_noise_gate(circuit.operations if store is None else store, two)):
                return True
        return False

    def _symbol_shot(self, options: SimulationOptions) -> list | None:
        """
        simulate() for one shot while _streams.EVENTS is set. Without noise at a prime q the random outcomes are those of
        sdim._symbol_run.one_shot, for a seed that is one draw of 64 bits from `random`. So a shot depends on the circuits, their start, q and
        the seed only. sdim._native makes it with the run of one_shot. Where that can't run, as for several circuits or another
        start, the tableau takes the same random outcomes.

        Returns:
            list | None: What _simulate_tableau does. None, with nothing drawn, for the shots that keep the draws of 2.0: with noise,
                record_tableau or force_tableau, of a subclass that makes its own shots, or while with_private_draws holds.
        """
        circuits, initial = self.circuits, self.__dict__.get("initial_tableau")
        if (options.record_tableau or options.force_tableau or type(initial) not in (PendingIdentity, ExtendedTableau)
                or type(self) is not Program or _own_shots(self)
                or Program.measurement_results is not _PROGRAM_RESULTS or Program.stabilizer_tableau is not _PROGRAM_TABLEAU
                or not circuits or any(type(circuit) is not Circuit or circuit.dimension != initial.dimension for circuit in circuits)
                or outcome_generator() is not random):
            return None
        circuit, n, q = circuits[0], initial.num_qudits, initial.dimension
        if q >= 1 << 31 or type(initial) is ExtendedTableau and not isprime(q):
            return None
        runner = _sdim_module("tableau.tableau_runner")
        store, operations, core = _open_store(circuit), None, None
        if (store is not None and type(initial) is PendingIdentity and len(circuits) == 1 and circuit.num_qudits == n
                and _backend._native() is not None and runner._NATIVE_RUN and runner.JIT_ENABLED and runner._BIT_ROWS
                and not (options.verbose or options.show_gate or options.show_measurement)):
            if store.unread is None and store.folded and not _keeps_loops(store):
                _check_simulation(circuits)     # which writes them out
            if store.unread is None and not store.folded:
                operations = runner.flat_operations(store, n, q, _records_needed_cached, True)      # makes simulate's checks
            elif (held := _circuit_object.held_core(circuit)) is not None:
                core = held[0]
        if operations is not None:
            noise = operations.noise
        elif core is not None:
            noise = core.has_noise()
        else:
            noise = any(runner._has_noise_gate(_open_store(one) or one.operations) for one in circuits)
        if noise:
            return None
        if operations is None and (core is None or store.unread is None):
            _check_simulation(circuits, core is not None)
        seed, records = random.getrandbits(64), None
        if (operations is not None or core is not None) and (lazy := runner.LazyTableau.after(initial)) is not None:
            if core is None:
                records = _sdim_module("_symbol_run").shot_records(store, operations, seed)
            else:
                records = core.noiseless_records(seed, _backend.native_isa())
                if records is not None and store.unread is None and "left_out" not in held[2]:
                    held[2]["left_out"] = records.left_out()
        if records is None:
            return with_private_draws(SymbolOutcomes(q, seed), lambda: self._simulate_tableau(options))
        lazy.records = records
        self._keep_shot(lazy, _FlatShotRecords(n, records))
        return self._flat_results(records)

    def _keep_shot(self, lazy, records) -> None:
        """Keeps the tableau and the results of a finished shot, all in one call, so that no signal handler runs in between."""
        self.__dict__.update(_pending_reference=None, _stabilizer_tableau=None, _measurement_results=None, _lazy_tableau=lazy,
                             _reference_records=records)

    def _parted_shots(self):
        """
        The tableau shots of a program at composite q, by the prime powers of q, while _streams.COMPOSITE is set. Each takes one
        draw of 64 bits from `random` as the key of its noise and its outcomes, and none from NumPy.

        Returns:
            Callable | None: run(options, array) makes one shot. It gives what _simulate_tableau does, with the outcomes mod q in
                a row of an array of shape (1, count) for `array`. sdim._native runs it (sdim._circuit_core.composite_records),
                or else the tableau with the same errors and outcomes. Noise that the samplers of noise events refuse is drawn by
                the tableau. None for a program that keeps the stream of 2.0, with nothing drawn. Neither depends on the extension.
        """
        initial, circuits = self.__dict__.get("initial_tableau"), self.circuits
        if (not _streams.COMPOSITE or type(initial) not in (PendingWeyl, WeylTableau) or type(self) is not Program
                or not self._tableau_noise_enabled or _own_shots(self)
                or Program.measurement_results is not _PROGRAM_RESULTS or Program.stabilizer_tableau is not _PROGRAM_TABLEAU
                or type(circuits) is not list or not circuits or any(type(circuit) is not Circuit for circuit in circuits)
                or any((circuit.num_qudits, circuit.dimension) != (initial.num_qudits, initial.dimension) for circuit in circuits)
                or type(initial) is WeylTableau and not _sdim_module("_frame_forward")._is_default(initial)):
            return None
        if len(circuits) > 1 or (store := _open_store(circuits[0])) is None or store.unread is None:
            _check_simulation(circuits)
        n, q = initial.num_qudits, initial.dimension
        found = errors = None
        if _backend._native() is not None:
            cores = _sdim_module("_circuit_core")
            if len(circuits) == 1:
                found = cores.any_core(circuits[0])
            if found is None:
                found = cores.any_core(_sdim_module("_composite_shot").joined(circuits, n, q))

        def run(options, array: bool):
            nonlocal errors
            key = self.__dict__.pop("_given_key", None)
            if key is None:
                key = random.getrandbits(64)
            if found is not None and not (options.verbose or options.show_gate or options.record_tableau or options.show_measurement):
                records = _sdim_module("_circuit_core").composite_records(found[0], key, found[1])
                if records is not None:
                    self._keep_shot(_LazyWeyl(n, q, records), _FlatShotRecords(n, records))
                    return records.row() if array else self._flat_results(records)
            if errors is None:
                errors = _sdim_module("_composite_shot").errors_of(circuits, n, q) or False
            if not errors:              # the tableau draws the shot itself, after the key
                if _object_shot.lacks_random() and self._shot_has_noise(True):
                    self.__dict__["_given_key"] = key
                    return _object_shot.LOAD
                made = self._simulate_tableau(options, array=array)
                return made[None, :] % q if array else made
            try:
                self._given_errors = iter(errors(key))
                made = with_chosen_outcomes(_sdim_module("_prime_powers").seeded_outcomes(q, key),
                                            lambda: self._simulate_tableau(options, array=array))
            finally:
                self.__dict__.pop("_given_errors", None)
            return made[None, :] % q if array else made
        return run

    def _flat_results(self, records) -> list:
        """The results of a shot that _flat_shot or _parted_shots ran in sdim._native, which the program keeps too."""
        groups = [[] for _ in range(self.__dict__["initial_tableau"].num_qudits)]
        flat = records.results(MeasurementResult, _fast_result_class(MeasurementResult), groups, True)
        self.__dict__["_reference_records"] = _SingleShotResults(groups)
        return flat

    def _lazy_array_shot(self):
        """
        simulate's checks, then the outcomes mod q of
        `_simulate_tableau(SimulationOptions(shots=1), array=True)` as a new array of shape (1, count),
        for a plain Program whose shot runs from the arrays of its circuit (_flat_shot) or as a lazy
        single shot (TableauRunner.lazy_shot) on a runner an earlier call compiled and kept
        (TableauRunner.kept_runner): the same steps as _run_tableau's lazy array branch,
        and the same state left behind, without the options and the general loop.  For
        sample_measurements(1, method="tableau") only; call it with the program's and its circuits'
        locks held.

        Returns None where the shot does not run that way, and at once without sdim._native.
        Then nothing has changed but measurement_results, made empty as _run_tableau makes it
        first, and the caller runs _simulate_tableau, which does the same steps again and
        compiles as before.
        """
        records = self._flat_shot()
        if records is not None:
            return records.row()
        if _streams.COMPOSITE and (parted := self._parted_shots()) is not None:
            return parted(SimulationOptions(shots=1), True)
        _check_simulation(self.circuits)
        if (type(self) is not Program or self._pending_reference is not None
                or Program.measurement_results is not _PROGRAM_RESULTS
                or Program.stabilizer_tableau is not _PROGRAM_TABLEAU or _backend._native() is None):
            return None
        num_qudits = self._tableau_size()[0]
        self._measurement_results = [[] for _ in range(num_qudits)]
        initial = self._shot_initial()
        noise_on = self._tableau_noise_enabled
        native_noise = self._native_noise()
        found, runner = _sdim_module("tableau.tableau_runner").TableauRunner.kept_runner(
            self.circuits, initial, noise_on, 1, native_noise=native_noise)
        if runner is None:
            return None
        noise = self._noise_draws(runner) if native_noise else None
        lazy, bits = runner.lazy_shot_draws(initial, noise_on, noise)
        if lazy is None:
            return None
        # From here as _run_tableau's lazy branch, which runs no code of others before the shot, so
        # the generator `bits` came from is the one the shot reads.
        self._leave_lazy(lazy)
        arrays = runner.record_arrays()
        try:
            self._pauli_samplers = {}
            runner.run_lazy_shot(lazy, *arrays, bits=bits, noise=noise)
        finally:
            self._pauli_samplers = None
            values = self._keep_records(runner, num_qudits, arrays, lazy.shot.count)
        # The row view reduced into an independent (1, count) array.
        values = values[None, :]
        return values & 1 if initial.dimension == 2 else values % initial.dimension

    def _keep_records(self, runner, num_qudits: int, arrays, count: int) -> np.ndarray:
        """Keeps the first `count` records of `arrays` as the shot's measurement_results; returns the outcomes."""
        ops, values, deterministic = arrays
        if count != len(ops):
            ops, values, deterministic = ops[:count], values[:count], deterministic[:count]
        self.__dict__["_reference_records"] = _ReferenceRecords(num_qudits, runner._measured, runner._qs[ops], ops,
                                                                values, deterministic)
        return values

    def _record_chunks(self, runner, tableau, num_qudits, arrays) -> np.ndarray:
        """Keep the compiled loop's records, including partial results if a draw raises."""
        ops, values, deterministic = arrays
        deterministic.fill(True)
        k = 0
        try:
            for first, second in runner._chunks(tableau, self._shot_gate(), self._tableau_noise_enabled):
                if second is None:
                    m = first.shape[0]
                    ops[k:k + m] = first[:, 0]
                    values[k:k + m] = first[:, 1]
                    k += m
                else:
                    ops[k] = first
                    values[k] = second
                    deterministic[k] = False
                    k += 1
        finally:
            values = self._keep_records(runner, num_qudits, arrays, k)
        tableau.modulo()
        return values

    def iter_measurements(self, shots: int, *, chunk_size: int | None = None, dtype=np.int64,
                          bit_packed: bool = False, reference: str = "tableau", _reset_columns: bool = True):
        """
        Samples measurement outcomes like `sample_measurements`, one chunk at a time.

        The call takes the draws from both global generators that `sample_measurements` takes, and
        returns an iterator.  The iterator simulates the shots
        as it goes and yields an array for chunk_size shots at a time (the last chunk may be
        shorter, and shots = 0 yields nothing), with the columns of `sample_measurements`.  Put
        together, the chunks equal what `sample_measurements(shots)` returns under the same
        seeds, whatever chunk_size is.  The memory in use follows chunk_size and not shots.

        For a program whose initial tableau is not a computational basis state, the shots run
        on the tableau as the iterator goes, so they keep drawing from Python's `random` module
        and NumPy's global generator, and other draws between chunks change them.

        Args:
            shots (int): Number of noisy shots, a Python or NumPy integer.
            chunk_size (int, optional): Shots per chunk, a Python or NumPy integer of at
                least 1.  By default as many as fit in about 32 MiB of output rows.  The shots
                are simulated in pieces of about 2 MiB of records (fewer shots on the tableau
                path, where each shot builds a `MeasurementResult` per record), and of at most
                chunk_size shots.  The frame simulator runs whole blocks of 64 to 4096 shots,
                and keeps the rows of at most one block for the next chunk.
            dtype ("auto" or an integer dtype, optional): dtype of the returned values.
                int64 by default.  "auto" picks the narrowest of uint8, uint16 and uint32 that
                holds q - 1.  Any other integer dtype must hold q - 1.
            bit_packed (bool, optional): Return the values bit-packed, in the format of stim's
                `bit_packed=True`: n columns become uint8 rows of ceil(n / 8) bytes, with
                column c in bit c % 8 (least significant first) of byte c // 8 and the bits
                past the last column 0.  For qubits (dimension 2) only.  dtype is still checked
                but not used.  False by default.
            reference (str, optional): "tableau" (the default) runs the reference shot on the
                tableau.  "phase_space" makes it with the phase space engine, at odd q
                only, as in `sample_measurements`.

        Returns:
            Iterator[np.ndarray]: For each chunk of n shots, the outcomes with shape
                (n, number of M, M_X and RESET gates), as in `sample_measurements`, or bit-packed
                with bit_packed=True.

        Raises:
            TypeError: If shots or chunk_size is not an integer.
            ValueError: If shots is negative, chunk_size is below 1, dtype is not "auto" or an
                integer dtype that holds q - 1, bit_packed is true for a dimension other than 2,
                or the program has a problem that `simulate`
                refuses with a ValueError when it uses the frame simulator, such as a detector
                that refers to a measurement record that does not exist.
        """
        try:
            def make():
                return self._array_sampler(shots, chunk_size, dtype, detectors=False, bit_packed=bool(bit_packed),
                                           reference=reference, reset_columns=bool(_reset_columns))
            _load_for(self, "records")
            sampler = _under_program(self, make)
            return sampler.chunks(sampler.chunk_size)
        except ObservablePartsError:
            pass
        return self._run_with_parts("iter_measurements", shots, chunk_size=chunk_size, dtype=dtype,
                                        bit_packed=bit_packed, reference=reference,
                                        **({} if _reset_columns else {"_reset_columns": False}))

    def _detector_sampler(self, shots, chunk_size, dtype, bit_packed: bool, method, reference,
                          forward: bool = True) -> _ArraySampler:
        """
        The _ArraySampler of sample_detectors and iter_detectors with `method` (see _DETECTOR_METHODS). forward=False says
        that this call has already found that sdim._frame_forward refuses the circuits.
        """
        if not (isinstance(method, str) and method in _DETECTOR_METHODS):
            raise ValueError(f'method must be "frame" or "dem", not {method!r}.')
        if type(reference) is not str or reference != "tableau":
            _check_reference(reference, method)
        if method == "dem":
            return self._dem_array_sampler(shots, chunk_size, dtype, bit_packed)
        return self._array_sampler(shots, chunk_size, dtype, detectors=True, bit_packed=bit_packed,
                                   reference=reference, forward=forward)

    def _dem_array_sampler(self, shots, chunk_size, dtype, bit_packed: bool) -> _ArraySampler:
        """
        Checks the arguments of sample_detectors(method="dem"), builds or reuses the program's
        detector error model packed for the fast walk (see _DemCache), and makes the one draw from
        NumPy's global generator that seeds the walk's stream.  The rows are those of
        `DetectorErrorModel.sample(shots, seed, fast=True)` for that seed, on either stream.
        """
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"Cannot sample a negative number of shots, {shots}.")
        if chunk_size is not None:
            chunk_size = operator.index(chunk_size)
            if chunk_size < 1:
                raise ValueError(f"chunk_size must be at least 1, not {chunk_size}.")
        from .dem import _CHAIN_STREAM, _SAMPLE_CHUNK, _BlockStream
        size = self._tableau_size()
        dtype = _sample_dtype(dtype, size[1])
        if bit_packed:
            _check_bit_packed(size[1])
        if not self._starts_in_basis_state():
            raise ValueError('method="dem" needs an initial tableau that is a computational basis state, the '
                             'state a detector error model starts from; method="frame" samples any initial state.')
        cache = self._dem_cache
        if cache is None or cache.switched != (_CHAIN_STREAM, _streams.EVENTS) or not cache.matches(self):
            self._dem_cache = None
            _observable_sums.refuse(self.circuits, "This way of sampling")
            cache = self._new_dem_cache(size)
        seed = _draw_seed()
        walk = cache.arrays
        on_events = hasattr(walk, "rows")
        if on_events:
            # The pieces come in the order of the shots, so each is the next of the stream.
            stream = walk.rows(seed)

            def compute(first, outs):
                stream.fill(outs[0], outs[1], bit_packed)
        else:
            stream = _BlockStream(seed)

            def compute(first, outs):
                if outs[0].shape[0]:
                    walk.draw(stream, first, outs[0], outs[1], bit_packed)

        widths = (cache.num_detectors, cache.num_observables)
        if bit_packed:
            widths = tuple((width + 7) // 8 for width in widths)
            dtype = np.dtype(np.uint8)
        if chunk_size is None:
            chunk_size = _default_chunk_size(sum(widths), dtype.itemsize, _SAMPLE_CHUNK)
        # The sampler needs no memory besides the rows, so one piece fills a whole take.
        piece = max(_SAMPLE_CHUNK, -(-shots // _SAMPLE_CHUNK) * _SAMPLE_CHUNK)
        # The chain walk and the events write every value, the fast walk only the nonzero ones.
        sampler = _ArraySampler(_DemShots(shots, stream, _SAMPLE_CHUNK, cache.chain), compute, widths, dtype, piece,
                                zeroed=not (cache.chain or on_events))
        sampler.chunk_size = chunk_size
        return sampler

    def _new_dem_cache(self, size: tuple) -> _DemCache:
        """
        Builds the detector error model of the program's circuits and packs it for the fast walk of
        the DEM sampler (see _DemCache).  The program keeps it, unless the params of its circuits cannot be copied
        for the snapshot.

        Raises:
            ValueError: If `DetectorErrorModel.from_circuit` or `_sampler_arrays` refuses the circuits.
            IndexError: If a gate acts on a qudit outside the program.
        """
        from .dem import _CHAIN_STREAM, DetectorErrorModel, _has_mixed_table, _held_mechanisms
        num_qudits, dimension = size
        circuits = self.circuits
        single = len(circuits) == 1 and (circuits[0].num_qudits, circuits[0].dimension) == (num_qudits, dimension)
        if not single:
            for circuit in circuits:
                circuit.operations      # made here, since a store that becomes a list later counts as changed
        snapshot = _FrameCache.snapshot_before(circuits)
        if single:
            circuit = circuits[0]
        else:
            # The circuits in order on the program's qudits, which negative indices count back from.
            circuit = Circuit(num_qudits, dimension)
            circuit.operations = [instruction for c in circuits for instruction in c.operations]
        try:
            dem = DetectorErrorModel.from_circuit(circuit)
            arrays = None
            # The chain walk does not draw tables that mix * with fixed exponents. The fast walk does.
            chain = _CHAIN_STREAM and not _has_mixed_table(_held_mechanisms(dem))
            if chain:
                from .dem_chain import ChainWalk
                arrays = ChainWalk.of_model(dem)
            elif _streams.EVENTS and not _CHAIN_STREAM and _streams.events_at(dimension):
                from ._dem_event_sampler import ModelEvents
                arrays = ModelEvents.of_model(dem)
            if arrays is None:
                from .dem_fast import FastWalk
                arrays = FastWalk(dem)
        except (ValueError, IndexError) as error:
            kind = IndexError if isinstance(error, IndexError) else ValueError
            raise kind(f'method="dem" cannot sample this program: {error}') from error
        # Without a snapshot nothing is kept.
        snapshot = _FrameCache.snapshot_after(snapshot, circuits)
        cache = _DemCache(snapshot[:4] if snapshot else ([], [], [], []), size, arrays, dem.num_detectors, dem.num_observables,
                          chain, (_CHAIN_STREAM, _streams.EVENTS))
        if snapshot is not None:
            self._dem_cache = cache
        return cache

    def _array_sampler(self, shots, chunk_size, dtype, detectors: bool, bit_packed: bool = False,
                       reference: str = "tableau", forward: bool = True,
                       reset_columns: bool = True) -> _ArraySampler:
        if type(reference) is not str or reference != "tableau":
            _check_reference(reference, "frame")
        def make():
            count = operator.index(shots)
            if count < _BEYOND_INT64 or _native_seeded_int64:
                return self._frame_array_sampler(count, chunk_size, dtype, detectors, bit_packed,
                                                 engine=reference, forward=forward, reset_columns=reset_columns)
            # Without an earlier signed specialisation (or with the JIT off), numba can
            # accept an unsigned count and fail later. Let the fallback decide where and how.
            with _backend._without_native():
                return self._frame_array_sampler(count, chunk_size, dtype, detectors, bit_packed,
                                                 _FallbackArraySampler, engine=reference, forward=forward,
                                                 reset_columns=reset_columns)

        # The checks, the reference shot and the IR all read the circuits' fields: once is enough.
        return _backend.with_shared_fields(make)

    def _frame_array_sampler(self, shots, chunk_size, dtype, detectors: bool, bit_packed: bool,
                             sampler_type=_ArraySampler, engine: str = "tableau",
                             forward: bool = True, reset_columns: bool = True) -> _ArraySampler:
        """
        Checks the arguments of the array samplers, runs the reference shot and prepares the
        noisy shots, with the random draws of `simulate(shots=shots + 1)` up to its frame run.
        forward is that of `_detector_sampler`.
        """
        if shots < 0:
            raise ValueError(f"Cannot sample a negative number of shots, {shots}.")
        if chunk_size is not None:
            chunk_size = operator.index(chunk_size)
            if chunk_size < 1:
                raise ValueError(f"chunk_size must be at least 1, not {chunk_size}.")
        # Lines of joined circuits that add to one observable are refused here, before anything is drawn (see
        # _run_with_parts).  A cache that still holds for lists of instructions says that there are none, and
        # its check reads every instruction already.
        cache, holds = self._frame_cache if engine == "tableau" else None, None
        if cache is not None and cache.fields and type(cache.fields[0][0]) is not _OperationStore:
            holds = cache.matches(self)
        if not holds:
            _observable_sums.refuse(self.circuits, "This way of sampling")
        ways = []
        if shots < _BEYOND_INT64:
            if not detectors:
                ways.append(lambda: self._event_records(shots, bit_packed, reset_columns))
            elif (events := _frame_forward(self)) is not None:
                if forward:
                    ways.append(lambda: events.frame_sampler(self, shots, True, bit_packed))
                ways.append(lambda: self._event_detectors(shots, bit_packed))
                if forward and self.__dict__.get("_event_sums") is not None and self._kept_sums() is not None:
                    del ways[0]     # it left out these detectors in the call before
        elif _record_fills(self) is not None or _frame_forward(self) is not None:
            raise OverflowError("int too big to convert")       # as the kernels of the reference shot say it

        def first():
            # Not a generator, which can end while it holds what a signal handler raised. Python then drops it.
            for make in ways:
                sampler = self._forward_sampler(make, chunk_size, dtype, bit_packed)
                if sampler is not None:
                    return sampler
            return None

        if ways and _frame_forward(self) is not None:
            sampler = first() if engine == "tableau" else _sdim_module("_phase_shots").with_reference(self, first)
            if sampler is not None:
                return sampler
        # A cache from an earlier call, when nothing it was built from has changed (see _FrameCache):
        # the program's own, or the one kept for its circuit.  Its first use checks the reference
        # shot's draws (see _FrameCache.draws_hold).
        # A reference shot of the phase space engine keeps a cache of its own (see sdim._phase_shots).
        cache = None
        if engine == "tableau":
            cache = self._frame_cache
            if cache is None:
                cache, holds = _shared_frame_cache(self.circuits), None
            if cache is not None and not ((cache.matches(self) if holds is None else holds) and cache.draws_hold()):
                cache = None
            self._frame_cache = cache
        # Every mode checks the detector record references up front, before simulating anything.
        # The cached call checked them on the same circuits.
        if cache is None:
            _check_record_references(self.circuits)
        dimension = cache.size[1] if cache is not None else self._tableau_size()[1]
        dtype = _sample_dtype(dtype, dimension)
        if bit_packed:
            _check_bit_packed(dimension)
        if engine != "tableau":
            source, detector_info, kept = _sdim_module("_phase_shots").frame_shots(self, shots)
        else:
            if cache is not None:
                source, detector_info = self._cached_frame_shots(cache, shots, detectors)
            else:
                source, detector_info = (self._frame_shots(shots) if self._starts_in_basis_state()
                                         else self._tableau_shots(shots))
            kept = self._frame_cache
        program = None
        if detectors:
            cache = kept
            program = None if cache is None else cache.detector_program
            if program is None:
                program = _DetectorProgram(detector_info, source.measurement_rows, source.dimension)
                if cache is not None:
                    cache.detector_program = program
            widths = (program.num_detectors, program.num_observables)
        else:
            # The records that have a column, or None for all.
            shown = None if reset_columns else source.measurement_rows
            widths = (source.num_records if shown is None else shown.shape[0],)
        events = None
        # Counts beyond int64 fail (or, without the JIT, run) in the frame kernels as before the event sampler.
        if (_EVENT_FRAME and program is not None and type(source) is _FrameShots and source.dimension >= 2
                and not (program.other[False] or program.other[True]) and source.shots < _BEYOND_INT64
                and not source.stream.mixed):
            frame_events = _sdim_module("frame_events")
            events = frame_events.event_frame(source.stream, program, widths, bit_packed)
        packed = (events is None and _PACKED_FRAME and type(source) is _FrameShots
                  and source.dimension in _PACKED_DIMENSIONS and not source.stream.mixed
                  and (program is None or not (program.other[False] or program.other[True]))
                  and not _small_without_numba(source.stream.plan))
        native_packed = None
        cache = kept
        if packed and _NATIVE_PACKED_SETUP and (cache is None or cache.packed_layout is None):
            frame_packed = _sdim_module("frame_packed")
            native_packed = frame_packed.native_setup(source.stream, source.reference, program, widths)
            if native_packed is False:
                packed = False
            elif native_packed and cache is not None:
                native_packed = self._keep_packed_setup(cache, source, program, *native_packed)
        if packed and native_packed is None:
            packed = _packing_pays(source.stream)
        if events is not None:
            source, compute = events
        elif native_packed:
            source, compute = self._packed_compute(*native_packed, source, widths, bit_packed,
                                                   None if detectors else shown)
        elif packed:
            source, compute = self._packed_frame(source, program, widths, bit_packed, kept, None if detectors else shown)
        elif detectors:
            def compute(records, outs):
                program.fill(records, *outs)
        else:
            reference, d = source.reference if shown is None else source.reference[shown], source.dimension

            def compute(records, outs):
                if outs[0].size:
                    if shown is not None:
                        records = records[shown]
                    _records_by_shot_run(records, reference, d, outs[0])
        if bit_packed and not packed and events is None:
            compute = _bit_packed_compute(compute, widths)
        if bit_packed:
            widths = tuple((width + 7) // 8 for width in widths)
            dtype = np.dtype(np.uint8)
        alignment = source.alignment
        if packed or events is not None:
            piece = source.piece
        else:
            piece = _piece_size(source.num_records, source.bytes_per_record, alignment)
        if chunk_size is None:
            chunk_size = _default_chunk_size(sum(widths), dtype.itemsize, alignment)
        else:
            piece = min(piece, max(alignment, chunk_size // alignment * alignment))
        # Only flat blocks can stream without mixing cached and streaming
        # stores at every row boundary. Packed output is already byte-aligned.
        warm_output = (events is not None and dimension == 2 and dtype.itemsize == 1
                       and (bit_packed or widths[0] % 8 == 0))
        sampler = sampler_type(source, compute, widths, dtype, piece, warm_output=warm_output)
        sampler.chunk_size = chunk_size
        return sampler

    @staticmethod
    def _reference_seed() -> int:
        """The seed of the reference shot that a call of an event sampler leaves."""
        return random.getrandbits(64)

    def _event_records(self, shots: int, bit_packed: bool = False, reset_columns: bool = True):
        """
        The (source, compute, widths) of sample_measurements on an event sampler, or None if none is on or none takes the
        program. Then nothing has been drawn.
        """
        if (records := _record_fills(self)) is not None:
            made = records.record_sampler(self, shots, bit_packed, reset_columns)
            if made is not None:
                return made
            n, q = self._tableau_size()
            if not _streams.FRAMES and isprime(q) and records.is_refused(self, self.circuits, n, q):
                return None     # its relations are long, and the forward run is slower on such a circuit too
        if (forward := _frame_forward(self)) is not None:
            return forward.frame_sampler(self, shots, False, bit_packed, reset_columns)
        return None

    def _event_detectors(self, shots: int, bit_packed: bool):
        """
        (source, compute, widths) for detectors that the forward run leaves out, such as a product of records: they are
        evaluated on the records of _event_records, less those of the reference shot. None as there.
        """
        if not self._starts_in_basis_state():
            return None
        n, q = self._tableau_size()
        program = self._kept_sums()
        if program is None:
            try:
                _refuse_non_clifford_gates(self.circuits, "")
            except ValueError:
                return None     # the other sampler refuses them with its own message
            _check_record_references(self.circuits)
            before = self._sums_key()       # a signal handler can change the circuit from here on
            # This compiles the detectors, so a bad one fails before a draw.
            ir_array, _, detector_info, _ = self._build_ir(self.circuits, shots, sample_noise=False, num_qudits=n)
        made = self._event_records(shots)
        if made is None:
            return None
        source, write, (num_records,) = made
        reference = source.pending.values(self.measurement_results)
        if program is None:
            rounds = max(map(len, self.measurement_results), default=0)
            plan = _prepare_frame(ir_array, rounds, n, q, shots)
            program = _DetectorProgram(detector_info, plan.measurement_rows, q)
            self._keep_sums(before, program)
        # A piece has some MiB of records, in whole tiles.
        most = max(1, (1 << 18) // max(1, num_records) // source.alignment) * source.alignment

        def compute(records, outs):
            first, count = records
            for lo in range(0, count, most):
                rows = np.empty((min(most, count - lo), num_records), dtype=np.int64)
                write((first + lo, len(rows)), (rows,))
                program.fill(_shifts(rows, reference, q), *(out[lo:lo + len(rows)] for out in outs))
        widths = program.num_detectors, program.num_observables
        return source, _bit_packed_compute(compute, widths) if bit_packed else compute, widths

    def _sums_key(self):
        """
        What a kept _DetectorProgram of _event_detectors belongs to: the open store of the only circuit, its size, and the
        list of its expressions as the last check has read it. None for circuits that may have changed.
        """
        _check_simulation(self.circuits)
        store = _open_store(self.circuits[0]) if len(self.circuits) == 1 else None
        checked = None if store is None or store.folded else store._derived.get("record_excess")
        if checked is None:
            return None
        return store, len(store.rows), len(store.pending), checked[0], self._tableau_size()

    def _keep_sums(self, key, program: _DetectorProgram) -> None:
        """Keeps what was made since `key`, which no longer fits if the circuit has changed meanwhile."""
        self.__dict__["_event_sums"] = None if key is None or _backend._native() is None else (key, program)

    def _kept_sums(self) -> _DetectorProgram | None:
        """The _DetectorProgram that a call before left, if nothing can have changed since."""
        kept = self.__dict__.pop("_event_sums", None)
        if kept is None:
            return None
        key = self._sums_key()
        if key is None or any(a is not b and (type(a) is not type(b) or type(a) not in (int, tuple) or a != b)
                              for a, b in zip(key, kept[0])):
            return None
        self.__dict__["_event_sums"] = kept
        return kept[1]

    def _event_shots(self, shots):
        """
        (records, pending) for the shots of `simulate` after its reference shot, from the samplers of sample_measurements, or
        None as in _event_records. records() gives the records, a row for each shot. pending is the reference shot of the
        call, and it has run already if self._pending_reference is None.
        """
        if not isinstance(shots, int) or shots >= _BEYOND_INT64 or _frame_forward(self) is None:
            return None
        made = self._event_records(shots)
        if made is None:
            return None
        source, write, (num_records,) = made

        def records():
            rows = np.empty((shots, num_records), dtype=np.int64)
            write(source.next(shots), (rows,))
            return rows
        return records, source.pending

    def _drawn_reference(self, seed: int, options) -> None:
        """
        The reference shot of `simulate` for shots whose records come from _event_shots, without noise and with outcomes from
        the seed. At composite q each prime power has outcomes of its own, and sdim._native runs them one by one.
        """
        n, q = self._tableau_size()
        if not _streams.COMPOSITE or isprime(q):
            with_private_draws(random.Random(seed), lambda: self._simulate_tableau(options))
            return
        initial = self.__dict__.get("initial_tableau")
        if (len(self.circuits) == 1 and not (options.verbose or options.show_gate)
                and (type(initial) is PendingWeyl or type(initial) is WeylTableau and _sdim_module("_frame_forward")._is_default(initial))
                and (records := _sdim_module("_circuit_core").composite_reference(self.circuits[0], seed)) is not None):
            self._keep_shot(_LazyWeyl(n, q, records), _FlatShotRecords(n, records))
            return
        with_chosen_outcomes(_sdim_module("_prime_powers").seeded_outcomes(q, seed), lambda: self._simulate_tableau(options))

    def _drawn_frame(self, reference: np.ndarray, shots: int, num_qudits: int) -> tuple | None:
        """
        (IR, detectors, frame plan) of the only circuit for shots whose records another sampler draws: no noise model, and the
        linear rows of _DetectorProgram in the same pass. None for circuits that _build_ir takes.
        """
        circuit = self.circuits[0]
        dimension = circuit.dimension
        if len(self.circuits) != 1 or type(dimension) is not int:
            return None
        tables = _TableRows(dimension)
        fast = _store_ir(circuit, num_qudits, dimension, tables)
        if fast is None:
            return None
        ir_array = fast[0].view(_IR_DTYPE).reshape(-1)
        plan = _prepare_frame(ir_array, reference.shape[1], num_qudits, dimension, shots)
        detectors = _store_build_ir(circuit, num_qudits, dimension, True, shots, fast, (dimension, plan.measurement_rows),
                                    ir=False, tables=tables, noise=False)[2]
        return ir_array, detectors, plan

    def _forward_sampler(self, make, chunk_size, dtype, bit_packed: bool):
        """The sampler of a call from make(), of sdim._frame_forward or sdim._measurement_records, or None if that is None."""
        dimension = self._tableau_size()[1]
        dtype = _sample_dtype(dtype, dimension)
        if bit_packed:
            _check_bit_packed(dimension)
        made = make()
        if made is None:
            return None
        source, compute, widths = made
        if bit_packed:
            widths = tuple((width + 7) // 8 for width in widths)
            dtype = np.dtype(np.uint8)
        sampler = _ArraySampler(source, compute, widths, dtype, source.piece, warm_output=getattr(compute, "asks_warm", False))
        sampler.chunk_size = (_default_chunk_size(sum(widths), dtype.itemsize, source.alignment)
                              if chunk_size is None else chunk_size)
        return sampler

    @staticmethod
    def _keep_packed_setup(cache, source: _FrameShots, program, packed, targets) -> tuple:
        """
        Keeps in `cache` what native_setup made of its plan that does not depend on the number of
        shots, as _packed_frame keeps what it makes (native_setup makes the same objects), and
        returns (packed, targets) for this call.
        """
        if source.stream.plan.op is not cache.plan.op:
            return packed, targets
        if cache.packed_layout is None:
            cache.packed_layout = packed.layout
        if targets is not None and cache.packed_targets is None and cache.detector_program is program:
            cache.packed_targets = targets
            targets = tuple(target.fresh() for target in targets)
        return packed, targets

    @staticmethod
    def _packed_frame(source: _FrameShots, program, widths, bit_packed: bool, cache=None, shown=None) -> tuple:
        """
        The packed frame source (see sdim.frame_packed) of a frame source at a packed dimension,
        and the compute function of _ArraySampler on its words, for detectors (program) or
        measurements (program None).  The values are those of the int64 frame kernel.  A
        _FrameCache that made the source keeps what does not depend on its number of shots.
        """
        frame_packed = _sdim_module("frame_packed")
        if cache is not None and source.stream.plan.op is not cache.plan.op:
            cache = None
        packed = frame_packed.PackedFrameShots(source.stream, source.reference,
                                               None if cache is None else cache.packed_layout)
        if cache is not None and cache.packed_layout is None:
            cache.packed_layout = packed.layout
        targets = None
        if program is not None:
            if cache is not None and cache.packed_targets is not None and cache.detector_program is program:
                targets = tuple(target.fresh() for target in cache.packed_targets)
            else:
                targets = tuple(frame_packed.PackedTargets(program.linear[is_logical], width, packed.dimension)
                                for is_logical, width in zip((False, True), widths))
                if cache is not None and cache.detector_program is program:
                    cache.packed_targets = targets
                    targets = tuple(target.fresh() for target in targets)
        return Program._packed_compute(packed, targets, source, widths, bit_packed, shown)

    @staticmethod
    def _native_fills(frame_packed, targets):
        """
        The arguments of sdim._native's packed_fill that PackedTargets.fill passes for each target
        (None for one that fills nothing) and the function, or None where a target is not a plain
        PackedTargets or would not take the native call.
        """
        native = _backend._native()
        call = None if native is None else getattr(native, "packed_fill", None)
        fill = frame_packed.PackedTargets.fill
        if call is None or fill.__module__ != "sdim.frame_packed" or fill.__qualname__ != "PackedTargets.fill":
            return None
        args = []
        for target in targets:
            if type(target) is not frame_packed.PackedTargets:
                return None
            if target.num_columns == 0:
                args.append(None)
            elif target.consts.shape[0] == target.num_columns:
                args.append((target.q, target.offsets, target.rows, target.coefs, target.consts, target.zero_flip))
            else:
                return None
        return args, call

    @staticmethod
    def _packed_compute(packed, targets, source: _FrameShots, widths, bit_packed: bool, shown=None) -> tuple:
        """
        _packed_frame's result from its packed source and its targets (None for measurements).  `shown`
        has the records that get a column, None for all.
        """
        frame_packed = _sdim_module("frame_packed")
        q = packed.dimension
        if targets is not None:
            fills = Program._native_fills(frame_packed, targets)
            if fills is not None:
                fill, call = fills

                def compute(records, outs):
                    rec_lo, rec_hi, count = records
                    if count:
                        for target, args, out in zip(targets, fill, outs):
                            # What target.fill does, with its arguments read once.
                            if args is None:
                                continue
                            try:
                                if call(rec_lo, rec_hi, *args, count, out, bit_packed):
                                    continue
                            except TypeError:
                                pass
                            target.fill(rec_lo, rec_hi, count, out, bit_packed)
                return packed, compute

            def compute(records, outs):
                rec_lo, rec_hi, count = records
                for target, out in zip(targets, outs):
                    target.fill(rec_lo, rec_hi, count, out, bit_packed)
        else:
            flip = np.ascontiguousarray(source.reference if shown is None else source.reference[shown],
                                        dtype=np.int64)

            def compute(records, outs):
                rec_lo, rec_hi, count = records
                if count and widths[0]:
                    if shown is not None:
                        # A piece of words is in cache, so its rows are copied and not picked by the kernel.
                        rec_lo, rec_hi = rec_lo[shown], rec_hi[shown] if q == 3 else rec_hi
                    frame_packed.write(rec_lo, rec_hi, q, flip, count, outs[0], bit_packed)
        return packed, compute

    def _frame_shots(self, shots: int) -> tuple:
        """
        Runs the reference shot and prepares the frame simulator's `shots` shots (see _array_sampler).
        Keeps what it built as the program's _FrameCache: at the program's first call where its
        initial tableau is the pending default one, its frame plan's arrays take at least
        _FIRST_CALL_CACHE_MIN_PLAN_BYTES, and the cache is estimated at most
        _FIRST_CALL_CACHE_BYTES, else at a call on the circuits of the call before it.  Results
        and random draws are those of a call that keeps nothing.
        """
        size = self._tableau_size()
        if self._keeps_fixed_reference():
            return self._composite_frame_shots(shots, size)
        signature = (tuple(map(id, self.circuits)), tuple(map(_operation_count, self.circuits)))
        store_circuit = (len(self.circuits) == 1 and _SHARE_FRAME_CACHES
                         and _open_store(self.circuits[0]) is not None)
        if store_circuit:
            # The shared cache, which this call did not use, goes before the reference shot rather
            # than when this call's cache replaces it below: the call then reuses its memory instead
            # of growing the process by a second cache.  No cache changes a result.
            _SHARED_FRAME_CACHE[0] = None
        # The states of `random` around the reference shot, which a cache keeps (see below): taken
        # only where this call may keep one, since random.getstate() copies 625 ints (about 10 us,
        # a share of a small call's cost).  A first call keeps one only where its plan takes at
        # least _FIRST_CALL_CACHE_MIN_PLAN_BYTES, which _frame_plan_bound bounds from above.
        seen = (signature == self._frame_signature
                or store_circuit and _seen_last(_LAST_FRAME_STORE, self.circuits[0], signature[1][0]))
        keep_states = (seen or _FIRST_CALL_CACHE_BYTES > 0
                       and _frame_plan_bound(signature[1], size[0]) >= _FIRST_CALL_CACHE_MIN_PLAN_BYTES)
        state_before = random.getstate() if keep_states else None
        before = self._cache_start(seen) if keep_states else None
        fused = self._fused_reference(shots)
        if fused is not None:
            records, ir_array, detector_info, noise_model, plan, noise, reference = fused
            dimension = plan.dimension
            state_after = random.getstate() if keep_states else None
        else:
            noise = None
            self._tableau_noise_enabled = False
            try:
                records = self._simulate_tableau(SimulationOptions(shots=1), records=True)
            finally:
                self._tableau_noise_enabled = True
            state_after = random.getstate() if keep_states else None
            if records is None:
                reference_array = self._results_to_array(self.measurement_results)
                max_rounds = reference_array.shape[1] if reference_array.ndim > 1 else 0
            else:
                max_rounds = records.max_rounds()
            num_qudits = self.stabilizer_tableau.num_qudits
            dimension = self.stabilizer_tableau.dimension
            ir_array, _, detector_info, noise_model = self._build_ir(
                self.circuits, shots, sample_noise=False, num_qudits=num_qudits)
            plan = _prepare_frame(ir_array, max_rounds, num_qudits, dimension, shots)
        stream = _FrameStream(plan, noise_model, noise)
        if fused is None:
            reference = None if records is None else records.reference(plan.record_qudit, dimension)
        if reference is None:
            # Read from the reference shot's result objects, so every record must have one.
            results = self._measurement_results
            reference = np.array(
                [results[q][m][0].measurement_value % dimension
                 for q, m in zip(plan.record_qudit.tolist(), plan.record_round.tolist())],
                dtype=np.int64)
        # The call keeps what it built for the calls after it (see _FrameCache): a first call whose
        # plan's arrays take at least _FIRST_CALL_CACHE_MIN_PLAN_BYTES where the cache is estimated
        # at most _FIRST_CALL_CACHE_BYTES (see _frame_cache_bytes), and any call on the circuits of
        # the call before it, by identity and number of instructions.  A smaller or larger first
        # call, or one after the circuits grew, keeps nothing, so it costs what it always did.
        # The cache of a program of one circuit held as a store is also kept for every program of
        # the circuit (see _shared_frame_cache); so is a larger one at a call of any program on that
        # circuit, unchanged in size since the last such call.
        share = False
        if store_circuit:
            share = _seen_again(_LAST_FRAME_STORE, self.circuits[0], signature[1][0])
        again = signature == self._frame_signature or share
        if keep_states and (again or _FIRST_CALL_CACHE_BYTES > 0):
            cache = self._new_frame_cache(size, before, state_before, state_after, ir_array, detector_info,
                                          noise_model, plan, reference,
                                          limit=None if again else _FIRST_CALL_CACHE_BYTES)
            if cache is not None:
                cache.stream_noise = stream.noise
            self._frame_cache = cache
            if cache is not None and store_circuit:
                _SHARED_FRAME_CACHE[0] = cache
        self._frame_signature = signature
        return _FrameShots(stream, reference), detector_info

    def _keeps_fixed_reference(self) -> bool:
        """Whether the frame sampler takes _composite_frame_shots."""
        return _streams.COMPOSITE and type(self) is Program and not _own_shots(self) and (
            type(self.__dict__.get("initial_tableau")) is PendingWeyl or type(self._shot_initial()) is WeylTableau)

    def _composite_frame_shots(self, shots: int, size) -> tuple:
        """
        _frame_shots at a composite dimension, with a reference shot whose random outcomes are the least
        allowed ones of each prime power of q (sdim._prime_powers.least_outcomes).

        One such shot is enough for all calls.  The outcomes that a measurement allows are kappa + eta k, where
        eta Z_q is the set of its commutators with the stabilizer group.  The frame of a shot begins with a uniform
        element of that group and gets one more after each measurement, which moves the outcome uniformly over
        all allowed values.  So the call draws nothing here, and the cache keeps the outcomes of its first call.
        """
        initial, dimension = self.__dict__.get("initial_tableau"), size[1]
        pending = type(initial) is PendingWeyl and (initial.num_qudits, initial.dimension) == size
        if not pending:
            initial = self.initial_tableau
        records = None
        _check_simulation(self.circuits)
        snapshot, first, kept = self._cache_start(True)

        def default(tableau) -> bool:
            # Its generators are the Z of each qudit.
            return ((tableau.num_qudits, tableau.dimension) == size and not tableau.x_block.any() and not tableau.phase_vector.any()
                    and same_array(tableau.z_block, np.eye(size[0], dtype=tableau.z_block.dtype)))

        if len(self.circuits) == 1 and (pending or default(initial)):
            records = _sdim_module("_circuit_core").composite_reference(self.circuits[0])
        if records is None:
            self._run_fixed_reference()
            max_rounds = max(map(len, self._measurement_results), default=0)
        else:
            qudits, values, _ = records.arrays()
            max_rounds = int(np.bincount(qudits).max()) if qudits.size else 0
        ir_array, _, detector_info, noise_model = self._build_ir(self.circuits, shots, sample_noise=False,
                                                                 num_qudits=size[0])
        plan = _prepare_frame(ir_array, max_rounds, *size, shots)
        stream = _FrameStream(plan, noise_model, None)
        if records is None:
            results = self._measurement_results
            values = np.array([results[q][m][0].measurement_value
                               for q, m in zip(plan.record_qudit.tolist(), plan.record_round.tolist())], dtype=np.int64)
        elif not same_array(qudits, plan.record_qudit):
            raise RuntimeError("the reference shot has other records than the frame plan")
        snapshot = _FrameCache.snapshot_after(snapshot, self.circuits, True)
        now = self.__dict__.get("initial_tableau")
        # The shot above makes a pending default tableau.
        if snapshot is None or now is not first and not (pending and default(now)):
            cache = None                # params that cannot be copied, or a tableau that a signal handler has set
            if records is not None:
                self._run_fixed_reference()
        else:
            entries, fields, params, copies, plain, store_params = snapshot
            cache = _FrameCache(entries, fields, params, copies, None if pending else (kept, _compact_tableau(_tableau_arrays(kept))),
                                size, ir_array, detector_info, noise_model, plan, 0, None, values, plain)
            cache.pending_size = size if pending else None
            cache.store_params = store_params
            cache.fixed = True
            cache.stream_noise = stream.noise
            if records is not None:
                cache.records = records
                self._pending_reference = _PendingReference(cache, None, True, True)
                self._measurement_results = self._stabilizer_tableau = None
            # The shared cache keeps the circuit alive, so it takes the circuits that _frame_shots takes, large ones and those of
            # the call before.
            if len(self.circuits) == 1 and _SHARE_FRAME_CACHES and _open_store(self.circuits[0]) is not None:
                again = _seen_again(_LAST_FRAME_STORE, self.circuits[0], _operation_count(self.circuits[0]))
                plan_bytes = _frame_plan_bytes(plan)
                large = (plan_bytes >= _FIRST_CALL_CACHE_MIN_PLAN_BYTES
                         and _frame_cache_bytes(plan, self.circuits, plan_bytes) <= _FIRST_CALL_CACHE_BYTES)
                _SHARED_FRAME_CACHE[0] = cache if again or large else None
        self._frame_cache = cache
        return _FrameShots(stream, values), detector_info

    def _fixed_outcomes(self) -> np.ndarray:
        """The outcomes of the shot of _composite_frame_shots by qudit and round, as in _results_to_array. The program stays as it is."""
        shot = Program.__new__(Program)
        shot._lock = self._lock
        shot.__dict__.update(self.__dict__)
        shot._run_fixed_reference()
        return shot._results_to_array(shot.measurement_results)["measurement_value"]

    def _run_fixed_reference(self) -> None:
        """The shot of _composite_frame_shots on the tableau."""
        noise = self._tableau_noise_enabled
        self._tableau_noise_enabled = False
        try:
            with_chosen_outcomes(_sdim_module("_prime_powers").least_outcomes(self._tableau_size()[1]),
                                 lambda: self._simulate_tableau(SimulationOptions(shots=1)))
        finally:
            self._tableau_noise_enabled = noise

    def _fused_reference(self, shots: int):
        """
        What _frame_shots computes up to its frame plan, (reference records, IR, detector data,
        noise model, plan), for a program of one circuit held as a store whose initial tableau
        the compiled gate loop runs natively in one pass (see TableauRunner.compile and
        _native_records): sdim._native's runner program, IR and frame plan are all made before the
        reference shot runs, with the same draws and the same state of the program after it, and
        only the detectors are compiled after it, as _build_ir does.  None, with nothing changed,
        wherever _frame_shots takes another path or may raise before its detectors.
        """
        if not _FUSED_FRAME or len(self.circuits) != 1:
            return None
        _native, compile_operations, is_store = _backend._native, _backend.compile_operations, _backend.is_store
        runner = _sdim_module("tableau.tableau_runner")
        native = _native()
        # A pending default tableau stays pending: the shot starts from a tableau made like it.
        initial = self._shot_initial()
        # A generator that is not stock runs the reference shot in the gate loop, as _native_records
        # does: the native loop keeps each draw as an int64.
        if (native is None or not runner._NATIVE_RUN or not runner.TableauRunner.supports(initial)
                or runner.stock_getrandbits(runner.measurement_outcome) is None):
            return None
        circuit = self.circuits[0]
        looped = self._looped_reference(shots, initial)
        if looped is not None:
            return looped
        operations = compile_operations(circuit)
        if not is_store(operations):
            return None
        arrays = operations.block_arrays(False)
        n, d = initial.num_qudits, initial.dimension
        count = len(operations)
        # The shot on the packed columns makes no n x n array, so it needs no least number of operations.
        packed = (type(initial) is PendingIdentity and _LAZY_REFERENCE and runner.JIT_ENABLED
                  and type(n) is int and type(d) is int and runner.columns_run(n, d))
        if arrays is None or not count or not packed and (
                count < runner._MIN_WORK or count < runner._MIN_PER_SHOT
                or count * runner._QUDITS_SQUARED_PER_OPERATION < n ** 2):
            return None
        # The pauli_probs noise gates' rows and tables (see _TableRows).
        tables = _TableRows(circuit.dimension) if type(circuit.dimension) is int else None
        if _NATIVE_FUSED_PREP:
            # The checks, the runner program, the IR and the frame plan below, in one call.
            prep = native.frame_reference_prep(
                arrays[0], arrays[1], arrays[2], arrays[3], arrays[5], arrays[6], n, d, circuit.dimension,
                _event_probability_mode, _NON_CLIFFORD_TABLE, runner._ONE_QUDIT_TABLE, runner._TWO_QUDIT_TABLE,
                runner._ANNOTATION_TABLE, runner._PAULI_TABLE, runner._PAULI_A_TABLE, runner._PAULI_B_TABLE,
                runner._SKIP, runner._MEASURE, runner._MEASURE_X, runner._RESET, _FRAME_GATE_TABLE,
                _TWO_QUDIT_FRAME_TABLE, tables, _can_reuse_table_rows(tables))
            if prep is None:
                return None
            program, k, fast, gate_ids, out, z_used = prep
            fast = (*fast, operations)
        else:
            if _member(arrays[1], _NON_CLIFFORD_TABLE).any():
                return None
            program = native.store_runner_program(
                arrays[0], arrays[1], arrays[2], arrays[5], arrays[6], n, d, runner._ONE_QUDIT_TABLE,
                runner._TWO_QUDIT_TABLE, runner._ANNOTATION_TABLE, runner._PAULI_TABLE, runner._PAULI_A_TABLE,
                runner._PAULI_B_TABLE, runner._SKIP)
            if program is None:
                return None
            codes = program[:, 0]
            if (codes < 0).any():
                return None
            fast = _store_ir(circuit, n, circuit.dimension, tables)
            if fast is None:
                return None
            rows = fast[0]
            measuring = np.flatnonzero((codes == runner._MEASURE) | (codes == runner._MEASURE_X)
                                       | (codes == runner._RESET))
            slots = program[measuring, 1]
            max_rounds = int(np.bincount(slots).max()) if slots.shape[0] else 0
            gate_ids = np.ascontiguousarray(rows[:, 0])
            out = native.prepare_frame(gate_ids, np.ascontiguousarray(rows[:, 1]),
                                       np.ascontiguousarray(rows[:, 2]), np.ascontiguousarray(rows[:, 3]),
                                       _FRAME_GATE_TABLE, _NON_CLIFFORD_TABLE, _TWO_QUDIT_FRAME_TABLE, max_rounds,
                                       n, d)
            if out is None or type(out[0]) is str:
                return None
            k = measuring.shape[0]
            z_used = None
        # Stock draws run random.Random's own loop of getrandbits in the native code: the same
        # calls, outcomes and generator state as draw(d).
        draw = runner.measurement_outcome
        bits = runner.stock_getrandbits(draw)
        tableau = lazy = flat = None
        if type(initial) is PendingIdentity:
            if _LAZY_REFERENCE and runner.columns_run(n, d):
                # The shot keeps its records only, and the tableau is made from them when it is read.
                flat = runner.flat_shot(operations, initial, False, _records_needed_cached)
            if flat is not None:
                lazy = flat[0]
            elif d == 2 and runner._BIT_ROWS and _LAZY_REFERENCE:
                # The shot runs on the bit-packed rows of the |0...0> tableau and keeps them until the
                # tableau is read (see _run_lazy_shot): no n x n arrays are made, reduced or packed.
                lazy = runner.LazyTableau.identity(initial, native)
            if lazy is None:
                tableau = _fresh_default_tableau(n, d)
                if tableau is None:
                    initial = _default_tableau(n, d)
        if tableau is None and lazy is None:
            tableau = _fresh_tableau(initial)
            if tableau is None:
                tableau = copy.deepcopy(initial)
                if not (type(tableau.dimension) is int and tableau._fast_params() is not None
                        and tableau._writeable()):
                    return None
        # The reference shot, as _run_tableau runs it with records (see _simulate_tableau): modulo(),
        # the run, modulo() again, in one call.
        num_qudits = self._tableau_size()[0]
        self.measurement_results = [[] for _ in range(num_qudits)]
        if lazy is not None:
            self._leave_lazy(lazy)
            if flat is not None:
                ops, values, deterministic, slots, qudit_of, reference = flat[1].reference(
                    program, *runner._MEASUREMENTS, arrays[5], out[8])
            else:
                ops, values, deterministic, slots, qudit_of, reference = lazy.shot.run_reference(
                    program, runner._BIT_CODES, k, arrays[5], out[8], draw, bits)
        else:
            self.stabilizer_tableau = tableau
            fast_d, order, phase_order = tableau._fast_params()
            ops, values, deterministic, slots, qudit_of, reference = native.tableau_run_reference(
                program, runner._BIT_CODES, tableau.x_block, tableau.z_block, tableau.phase_vector,
                tableau.destab_x_block, tableau.destab_z_block, tableau.destab_phase_vector, fast_d, order,
                phase_order, d == 2 and runner._BIT_ROWS, k, arrays[5], out[8], draw, bits)
        records = _ReferenceRecords(num_qudits, None, slots, ops, values, deterministic, qudit_of)
        return (records, *self._fused_plan(circuit, n, d, shots, records, fast, gate_ids, out, z_used, tables),
                reference)

    def _looped_reference(self, shots: int, initial):
        """
        _fused_reference of a circuit held with its loops, from the default tableau, without writing them out
        and without the run of every round (see sdim._folded_reference).  The tableau after the shot is run
        when it is read.  None, with nothing changed, where the operations should be written out.
        """
        circuit = self.circuits[0]
        store, native = _open_store(circuit), _backend._native()
        if (store is None or not (store.folded or store.short) or type(initial) is not PendingIdentity
                or not _LAZY_REFERENCE or not _NATIVE_FUSED_PREP or type(circuit.dimension) is not int
                or not hasattr(native, "loop_reference_prep")):
            return None
        runner, reference = _sdim_module("tableau.tableau_runner"), _sdim_module("_folded_reference")
        n, d = initial.num_qudits, initial.dimension
        lazy = runner.LazyTableau.after(initial)
        store = store.folded_store()
        if lazy is None or not store.folded or store.odd or d != circuit.dimension:
            return None
        parts = reference.looped_parts(store, n, d)
        if parts is None:
            return None
        tables = _TableRows(d)
        prep = native.loop_reference_prep(
            store, n, d, d, _event_probability_mode, _NON_CLIFFORD_TABLE, runner._ONE_QUDIT_TABLE,
            runner._TWO_QUDIT_TABLE, runner._ANNOTATION_TABLE, runner._PAULI_TABLE, runner._PAULI_A_TABLE,
            runner._PAULI_B_TABLE, runner._SKIP, _FRAME_GATE_TABLE, _TWO_QUDIT_FRAME_TABLE, tables,
            _can_reuse_table_rows(tables), _sum_of)
        if prep is None:
            return None
        num_records, fast, gate_ids, out, z_used, sums = prep
        detectors = ([], [], [], [], 0, 0, None)
        if sums[1].shape[0]:
            detectors = _linear_sums(sums, _detector_caches()[1], d, out[10])
            if detectors is None:
                return None
        draw = runner.measurement_outcome
        num_qudits = self._tableau_size()[0]
        values, deterministic, lazy.shot = reference.drawn_shot(parts, n, d, num_records, draw,
                                                                runner.stock_getrandbits(draw))
        self.measurement_results = [[] for _ in range(num_qudits)]
        self._leave_lazy(lazy)
        records = _ReferenceRecords(num_qudits, None, out[8], None, values, deterministic, out[8])
        return (records, *self._fused_plan(circuit, n, d, shots, records, fast, gate_ids, out, z_used, tables,
                                           detectors), values.copy())

    def _fused_plan(self, circuit, n, d, shots, records, fast, gate_ids, out, z_used, tables, detectors=None) -> tuple:
        """What _fused_reference returns between its records and its reference, after the shot."""
        self.__dict__["_reference_records"] = records
        self._pauli_samplers = None
        self._tableau_noise_enabled = True
        frame = (int(d), out[10]) if _NATIVE_FRAME_DETECTORS else None
        # No IR array: the plan above is made without it, and a frame cache does not read it.
        # Nor are the detector entries made until read: no frame call reads them (_DetectorProgram
        # takes the linear rows or the groups).
        ir_array, _, detector_info, noise_model = _store_build_ir(circuit, n, circuit.dimension, True, shots, fast,
                                                                  frame, ir=False, lazy_entries=True, tables=tables,
                                                                  detectors=detectors)
        plan = _FramePlan(int(d), int(n), int(shots), gate_ids, *out)
        if z_used is not None:
            # _FrameStream's block size, from what sdim._native saw of zf and z_live0.
            plan.__dict__["_block_size"] = _frame_block_size(plan.n_qudits, z_used)
        # _FrameStream's noise arrays, which _make_noise makes the same: store_ir's noise rows are
        # one per noise gate of the plan, of kinds 0 to 3, or 5 and 6 with tables that _TableRows
        # made from checked samplers (a table's slice of table_cdf is its conditional distribution,
        # ending at 1.0, and its exponents or support patterns are in range), so its checks pass.
        memo = {}
        probs = noise_model.table_probs
        if probs is not None and probs.shape == noise_model.table_cdf.shape:
            memo["table_probs"] = probs     # (as _make_noise keeps them, for sdim.frame_chain's split)
        noise = (noise_model.kind, noise_model.mode, noise_model.log_q, noise_model.cdf_offset,
                 noise_model.cdf_data, 0, noise_model.table_offset, noise_model.table_size,
                 noise_model.table_cdf, noise_model.table_exponents, memo)
        return ir_array, detector_info, noise_model, plan, noise

    def _cache_start(self, seen: bool) -> tuple:
        """
        What a cache of the program holds of its circuits and its initial tableau, (_FrameCache.snapshot_before, the initial
        tableau, a copy of it), for the start of a call.  The copy is None for a pending default tableau.  Without `seen` the
        call is a first one, which keeps nothing for another tableau, and then nothing is copied.
        """
        initial = self.__dict__.get("initial_tableau")
        pending = type(initial) in _PENDING_TABLEAUS
        snapshot = _FrameCache.snapshot_before(self.circuits, True) if seen or pending else None
        if snapshot is None or pending:
            return snapshot, initial, None
        try:
            return snapshot, initial, copy.deepcopy(initial)
        except Exception as caught:
            if raised_by_signal_handler(caught):
                raise
            return None, initial, None

    def _new_frame_cache(self, size, before, state_before, state_after, ir_array, detector_info, noise_model, plan,
                         reference, limit=None):
        """
        A _FrameCache of what _frame_shots built, or None where its model of the reference shot's
        draws does not hold: a tableau other than the int64-free prime-dimension ExtendedTableau, or
        a current tableau of another size than the initial one.  Whether the draws are
        random.choice(range(q)) once per random measurement, q being the dimension, is checked at
        the cache's first use (see _FrameCache.draws_hold).  Also None where `limit` is given (a
        first call) and the frame plan's arrays take less than _FIRST_CALL_CACHE_MIN_PLAN_BYTES,
        the initial tableau is not the pending default one, whose copy the cache would make, or
        _frame_cache_bytes estimates the cache above it.
        """
        plan_bytes = None
        if limit is not None:
            plan_bytes = _frame_plan_bytes(plan)
            if plan_bytes < _FIRST_CALL_CACHE_MIN_PLAN_BYTES:
                return None
        initial = self._shot_initial()
        pending = type(initial) is PendingIdentity and _tableau_prime.plain_copies()
        # A first call that keeps nothing leaves the program as the uncached call does: it checks
        # before self.initial_tableau, which would make a pending tableau that a copy hook then copies.
        if limit is not None and (not pending or _frame_cache_bytes(plan, self.circuits, plan_bytes) > limit):
            return None
        if not pending:
            initial = self.initial_tableau
        if type(initial) is not ExtendedTableau and not pending or (initial.num_qudits, initial.dimension) != size:
            return None
        records = self.__dict__.get("_reference_records")
        if records is not None:
            draws = records.draws()
        else:
            draws = sum(1 for rounds in self._measurement_results for shots in rounds for result in shots
                        if not result.deterministic)
        snapshot, first, initial_copy = before
        snapshot = _FrameCache.snapshot_after(snapshot, self.circuits, True)
        if snapshot is None:
            return None                 # params that cannot be copied
        entries, fields, params, copies, plain, store_params = snapshot
        if pending or initial_copy is not None:
            if self.__dict__.get("initial_tableau") is not first:
                return None             # a signal handler has set another one
        elif _tableau_prime.plain_copies():
            return None
        else:
            # The default tableau, which a copy hook keeps from staying pending.
            try:
                initial_copy = copy.deepcopy(initial)
            except Exception as caught:
                if raised_by_signal_handler(caught):
                    raise
                return None
        cache = _FrameCache(entries, fields, params, copies,
                            None if pending else (initial_copy, _compact_tableau(_tableau_arrays(initial_copy))),
                            size, ir_array, detector_info, noise_model, plan, draws, state_before, reference, plain)
        cache.store_params = store_params
        cache.state_after = state_after
        if pending:
            cache.pending_size = (initial.num_qudits, initial.dimension)
        if records is not None:
            cache.record_flags = (records.slots, records.deterministic)
        else:
            results = self._measurement_results
            rows = np.flatnonzero(np.array(
                [not results[q][m][0].deterministic
                 for q, m in zip(plan.record_qudit.tolist(), plan.record_round.tolist())], dtype=bool))
            cache.random_rows = rows if rows.shape[0] == draws else None
        return cache

    def _cached_frame_shots(self, cache: _FrameCache, shots: int, detectors: bool) -> tuple:
        """
        What _frame_shots returns, from a cache that matches the program: the reference shot's
        draws are replayed and the shot itself is left pending (see _FrameCache).  Measurements
        sampled from a state of `random` other than the cached shot's need that shot's outcomes:
        they come from a run of the shot for its records only (see _replayed_reference), or from
        the model of the outcomes as a function of the draws (see sdim._reference_affine), which is made
        and checked against the cached shot once the shots that ran are worth it; where there is neither, the shot runs as in _frame_shots.
        """
        if cache.fixed:
            self._pending_reference = _PendingReference(cache, None, True, True)
            self._measurement_results = self._stabilizer_tableau = None
            return self._cached_stream(cache, shots, cache.reference)
        key = cache.state_key
        if key is False and _MT_READER is None:
            # The cache's first use compares random.getstate() and leaves _mt_reader's check
            # (about 2 ms, once per process) to a cache used again.
            cache.state_key = True
            key = None
        elif key is False or key is True:
            # Every thread that gets here makes the same key, so racing assignments agree.
            key = cache.state_key = _random_state_key(cache.state_before)
        same = _random_matches(key)
        if same is None:
            state = random.getstate()
            same = state == cache.state_before
        elif same:
            state = cache.state_before
        else:
            state = random.getstate()
        replayed = None
        if not (detectors or same or cache.affine):
            # A model that could not be made is False: such a cache runs the shot again at every call.
            due = cache.affine is None and _model_is_due(cache)
            if not due:
                replayed = self._replayed_reference(cache)
                cache.no_replay = replayed is None
                if replayed is None and cache.affine is None:
                    # At q = 2 the model is made at once. At q > 2 the shot runs on the tableau below until the
                    # model is due.
                    due = cache.size[1] == 2 or _model_is_due(cache)
            if due:
                # A call holds the locks of its program and its circuit, and only programs of one circuit
                # object share a cache, so the model is made once.
                cache.affine = _affine_reference(cache, cache.state_before, cache.reference)
                if not cache.affine:
                    replayed = self._replayed_reference(cache)
        if detectors or same:
            _choice_draws(random, int(cache.size[1]), cache.draws)
            self._pending_reference = _PendingReference(cache, state, True, True)
            # The earlier shot's results and tableau are no longer the program's: free them.
            self._measurement_results = self._stabilizer_tableau = None
            reference = cache.reference if same else None
        elif replayed is not None:
            self._pending_reference = _PendingReference(cache, state, True, True)
            self._measurement_results = self._stabilizer_tableau = None
            reference = replayed
        elif cache.affine:
            # The outcomes of the shot's draws from its model (see sdim._reference_affine): the
            # same draws as above, and the shot itself left pending.
            draws = _choice_draws(random, int(cache.size[1]), cache.draws)
            self._pending_reference = _PendingReference(cache, state, True, True)
            self._measurement_results = self._stabilizer_tableau = None
            reference = cache.affine.outcomes(draws)
        else:
            # As _frame_shots runs it: with records, natively where it can.
            cache.replays += 1
            self._tableau_noise_enabled = False
            try:
                records = self._simulate_tableau(SimulationOptions(shots=1), records=True)
            finally:
                self._tableau_noise_enabled = True
            dimension = int(cache.size[1])
            plan = cache.plan
            reference = None if records is None else records.reference(plan.record_qudit, dimension)
            if reference is None:
                reference = np.array(
                    [self._measurement_results[q][m][0].measurement_value % dimension
                     for q, m in zip(plan.record_qudit.tolist(), plan.record_round.tolist())],
                    dtype=np.int64)
        return self._cached_stream(cache, shots, reference)

    @staticmethod
    def _cached_stream(cache: _FrameCache, shots: int, reference) -> tuple:
        """What _cached_frame_shots returns, for the outcomes of its reference shot."""
        # dataclasses.replace(cache.plan, shots=shots), without its __init__ call.
        plan = object.__new__(_FramePlan)
        plan.__dict__.update(cache.plan.__dict__)
        plan.shots = int(shots)
        stream = _FrameStream(plan, cache.noise_model, cache.stream_noise)
        if cache.stream_noise is None:
            cache.stream_noise = stream.noise
        return _FrameShots(stream, reference), cache.detector_info

    def _replayed_reference(self, cache: _FrameCache):
        """
        The outcomes mod q of the cached reference shot for the draws that `random` makes next, by
        plan record, from a noiseless shot that keeps no tableau (tableau_runner.flat_reference).
        None, with nothing drawn, where that shot does not run.
        """
        if not _REPLAY_REFERENCE or cache.pending_size is None or len(self.circuits) != 1:
            return None
        store = _open_store(self.circuits[0])
        if store is None:
            return None
        records = _sdim_module("tableau.tableau_runner").flat_reference(store, *cache.size, _records_needed_cached)
        if records is None:
            return None
        cache.shot_work = records.work
        cache.replays += 1      # racing threads may miscount, which only moves the change to the model
        return records.row()[0]

    def _tableau_shots(self, shots: int) -> tuple:
        """
        Runs the reference shot and prepares `shots` shots on the tableau, for an initial state
        that is not a computational basis state, with the random draws of `_sample_with_tableau`.
        """
        self._tableau_noise_enabled = False
        try:
            self._simulate_tableau(SimulationOptions(shots=1))
        finally:
            self._tableau_noise_enabled = True
        reference_results, reference_tableau = self.measurement_results, self.stabilizer_tableau
        dimension = reference_tableau.dimension
        # Compiles the detectors before the slow shots, so a bad expression fails right away.
        _, _, detector_info, _ = self._build_ir(self.circuits, shots, sample_noise=False)
        # The M, M_X and RESET outcomes in circuit order.  Detectors read only M and M_X.
        rounds_seen = [0] * len(reference_results)
        slots, reference, measurement_rows = [], [], []
        for circuit in self.circuits:
            for instruction in circuit.operations:
                if instruction.gate_id in (14, 15, 16):
                    q = instruction.qudit_index
                    m = rounds_seen[q]
                    rounds_seen[q] += 1
                    if instruction.gate_id != 16:
                        measurement_rows.append(len(slots))
                    slots.append((q, m))
                    reference.append(reference_results[q][m][0].measurement_value)
        reference = np.array(reference, dtype=np.int64) % dimension
        source = _TableauShots(self, shots, reference_results, reference_tableau, slots,
                               np.array(measurement_rows, dtype=np.int64), reference)
        return source, detector_info

    def _simulate_tableau(self, options: SimulationOptions, records: bool = False, *,
                          array: bool = False) -> list | _ReferenceRecords | np.ndarray | None:
        """
        Runs _run_tableau(options) with a cache of the sampling forms of the pauli_probs tables.

        No caller code runs during the simulation, so a table cannot change, and each table object
        is checked and prepared once (see _apply_pauli_table) instead of at every gate of every
        shot.  The cache holds each table object, which keeps its id unique, and is dropped when
        the simulation ends, so a table changed between two simulations is checked again.

        Args:
            options (SimulationOptions): The simulation parameters, as for _run_tableau.
            records (bool): As for _run_tableau.
            array (bool): As for _run_tableau.

        Returns:
            list: What _run_tableau returns: a flat list of MeasurementResult objects for one
                shot, or the 3D list indexed by qudit, measurement round and shot.  With records,
                a _ReferenceRecords or None. With array, the outcomes in circuit order.

        Raises:
            ValueError: As _run_tableau, including for a pauli_probs table that is not valid.
        """
        self._pauli_samplers = {}
        try:
            return self._run_tableau(options, records, array=array)
        finally:
            self._pauli_samplers = None

    def _run_tableau(self, options: SimulationOptions, records: bool = False, *,
                     array: bool = False) -> list | _ReferenceRecords | np.ndarray | None:
        """
        Simulates the circuit using the stabilizer tableau method.
        
        In single-shot mode (options.shots == 1), the simulation returns a flattened list of 
        MeasurementResult objects—one per measurement round per qudit—by taking the first (and only)
        shot from the internal 3D measurement results structure:
        
            self.measurement_results[qudit_index][measurement_round][shot]
        
        For multiple shots (shots > 1) when not recording the tableau, a single reference shot is computed
        via the full tableau simulation and its measurement outcomes are stored in the internal grouped
        structure (by qudit and measurement round). Later, extra shots are generated using a vectorized
        Pauli frame simulation (via _simulate_frame) and then recombined with the reference shot using
        _combine_results. The final combined results are returned as a 3D list of MeasurementResult objects
        with dimensions:
        
            [qudit_index][measurement_round][shot]
        
        where shot index 0 is the reference simulation result.
        
        Args:
            options: A SimulationOptions object containing simulation parameters (e.g., shots, verbose, etc.)
            records: For the frame samplers' reference shot (one shot, no printing).  When the
                compiled gate loop runs it, the results are kept as arrays (a _ReferenceRecords),
                which `measurement_results` turns into the result objects when it is first read,
                and this returns them; else it returns None after the same simulation.
            array: For sample_measurements(method="tableau"): one shot, returning the values in
                circuit order. Only the output changes; compilation and the copy of the initial
                tableau happen exactly once even if the runner declines the copy.
        
        Returns:
            If options.shots == 1, a flat list of MeasurementResult objects (one per measurement round) is returned.
            If options.shots > 1, a 3D list of MeasurementResult objects is returned, where the axes correspond to 
            qudit index, measurement round, and shot number.
        """
        # The size alone, so a reference shot that a cached frame sampler call left out does not run
        # (see _FrameCache): its tableau is replaced below.
        num_qudits = self._tableau_size()[0]
        # Already under the Program lock. Keep the public setters for subclasses and
        # for a pending frame reference, whose results and tableau settle independently.
        empty = [[] for _ in range(num_qudits)]
        if (type(self) is Program and self._pending_reference is None
                and Program.measurement_results is _PROGRAM_RESULTS):
            self._measurement_results = empty
        else:
            self.measurement_results = empty

        # Set exact mode if necessary.  A pending reference shot's tableau is an ExtendedTableau.
        pending = self._pending_reference
        if options.exact and (pending is None or not pending.tableau) and isinstance(self.stabilizer_tableau, WeylTableau):
            self.stabilizer_tableau.exact = True

        # The compiled gate loop (sdim/tableau/tableau_runner.py) gives the same tableau and the same
        # record, with the same draws, without a Python call per gate or the periodic modulo.  It
        # does not print, so it only runs without verbose, show_gate and record_tableau.
        runner = None
        native_noise = options.shots == 1 and not records and self._native_noise()
        if not (options.verbose or options.show_gate or options.record_tableau):
            TableauRunner = _sdim_module("tableau.tableau_runner").TableauRunner
            runner = TableauRunner.compile(self.circuits, self._shot_initial(), self._qudit_positions,
                                           self._tableau_noise_enabled, options.shots, native_noise=native_noise)
        noise = self._noise_draws(runner) if native_noise and runner is not None else None

        # The loops below hold the results and the tableau of the shot in locals: both are
        # properties, and nothing in a shot replaces the objects.
        results = self._measurement_results

        # Before the lazy single shot, which only runs with sdim._native: a shot count that is not an
        # integer (1.0 == 1) raises TypeError there as in the shot loop below and at daa2041.
        shot_range = range(options.shots)
        if options.shots == 1 and not records and runner is not None:
            lazy = runner.lazy_shot(self._shot_initial(), self._tableau_noise_enabled, noise)
            if lazy is not None:
                self._leave_lazy(lazy)
                if array:
                    arrays = runner.record_arrays()
                    try:
                        runner.run_lazy_shot(lazy, *arrays, noise=noise)
                    finally:
                        values = self._keep_records(runner, num_qudits, arrays, lazy.shot.count)
                    return values
                return self._run_lazy_shot(runner, lazy, results, options, noise)
        compile_operations = _backend.compile_operations
        if options.show_gate:
            length = sum(len(compile_operations(circuit)) for circuit in self.circuits)

        # Iterate over each shot.
        for shot in shot_range:
            initial = self._shot_initial()
            fresh = type(initial) is PendingIdentity and _tableau_prime.plain_copies()
            if fresh:
                # What the deep copy of the tableau it stands for is.
                self.stabilizer_tableau = initial.make()
            else:
                self.stabilizer_tableau = copy.deepcopy(self.initial_tableau)
            tableau = self._stabilizer_tableau
            if records and runner is not None and options.shots == 1 and not options.show_measurement \
                    and runner.accepts(tableau):
                ops, values, deterministic = runner.run_records(tableau, self._shot_gate(),
                                                                self._tableau_noise_enabled)
                tableau.modulo()
                reference_records = _ReferenceRecords(num_qudits, runner._measured, runner._qs[ops], ops, values,
                                                      deterministic)
                self.__dict__["_reference_records"] = reference_records
                return reference_records
            if options.shots == 1 and runner is not None and runner.accepts(tableau):
                # One shot whose noise is off or drawn by `noise` runs in sdim._native's tableau_run, with the
                # draws and the final tableau of runner.run, and its results are made from the arrays.
                arrays = runner.record_arrays()
                arrays[0].fill(-1)
                try:
                    native_records = runner._native_records(tableau, self._tableau_noise_enabled, arrays, fresh=fresh,
                                                            noise=noise)
                except BaseException:
                    # The results before a draw that raised, as the loop below keeps them: the
                    # records are written in order, over operation indices of -1.
                    written = np.flatnonzero(arrays[0] < 0)
                    count = int(written[0]) if written.size else arrays[0].shape[0]
                    if array:
                        self._keep_records(runner, num_qudits, arrays, count)
                    else:
                        _fill_results(results, runner._measured, *arrays, count)
                    raise
                if native_records is not None:
                    ops, values, deterministic = native_records
                    if array:
                        return self._keep_records(runner, num_qudits, arrays, ops.shape[0])
                    flat = _fill_results(results, runner._measured, ops, values, deterministic, ops.shape[0])
                    if options.show_measurement:
                        self._print_shot(shot)
                    return None if records else flat
                if array:
                    return self._record_chunks(runner, tableau, num_qudits, arrays)
            measurement_counts = [0] * num_qudits
            if runner is not None and runner.accepts(tableau):
                for _, measurement_result in runner.run(tableau, self._shot_gate(), self._tableau_noise_enabled):
                    qudit_index = measurement_result.qudit_index
                    rounds = results[qudit_index]
                    measurement_number = measurement_counts[qudit_index]
                    measurement_counts[qudit_index] = measurement_number + 1
                    if len(rounds) <= measurement_number:
                        rounds.append([measurement_result])
                    else:
                        rounds[measurement_number].append(measurement_result)
                tableau.modulo()
                if options.show_measurement:
                    self._print_shot(shot)
                continue
            outcomes = [] if array else None
            apply_gate = self._shot_gate()
            for circuit in self.circuits:
                # One shot reads the operations once, so new instructions cost no more than the list.
                for time, gate in enumerate(compile_operations(circuit) if options.shots == 1
                                            else circuit.operations):
                    if time == 0 and options.verbose:
                        print("Initial state")
                        tableau.print_tableau()
                        print("\n")
                    if time % 64 == 0:
                        tableau.modulo()

                    measurement_result = apply_gate(gate)
                    if measurement_result is not None:
                        if outcomes is not None:
                            outcomes.append(measurement_result.measurement_value)
                        qudit_index = measurement_result.qudit_index
                        if options.record_tableau:
                            measurement_result.stabilizer_tableau = copy.deepcopy(tableau)

                        measurement_number = measurement_counts[qudit_index]
                        measurement_counts[qudit_index] += 1

                        if len(results[qudit_index]) <= measurement_number:
                            results[qudit_index].append([])

                        results[qudit_index][measurement_number].append(measurement_result)

                        # Handle reset gate (gate_id == 16)
                        if gate.gate_id == 16:
                            # Shift the measured value back to |0> with a single power of X.
                            steps_to_zero = (-measurement_result.measurement_value) % tableau.dimension
                            _apply_pauli_powers(tableau, gate.qudit_index, steps_to_zero, 0)

                    if options.show_gate:
                        gate_info = gate.target_index if gate.target_index is not None else ""
                        if time < length - 1:
                            print("Time step", time, "\t", gate.name, gate.qudit_index, gate_info)
                        else:
                            print("Final step", time, "\t", gate.name, gate.qudit_index, gate_info)

                    if options.verbose:
                        self.stabilizer_tableau.print_tableau()
                        print("\n")
            self.stabilizer_tableau.modulo()
            if outcomes is not None:
                return np.asarray(outcomes, dtype=np.int64)
            if options.show_measurement:
                self._print_shot(shot)

        # Return results in the desired format.
        if records:
            return None
        if options.shots == 1:
            flattened_results = []
            for measurements_per_qudit in self.measurement_results:
                # Each qudit may have multiple measurement rounds; we take the first shot.
                for shots_list in measurements_per_qudit:
                    flattened_results.append(shots_list[0])
            return flattened_results
        else:
            return self.measurement_results

    def _run_lazy_shot(self, runner, lazy, results: list, options: SimulationOptions, noise=None) -> list:
        """
        The one shot of _run_tableau in native storage (TableauRunner.lazy_shot), with the draws,
        results and final tableau of the loop below: the tableau stays private until it is read (a
        LazyTableau), and sdim._native makes the results in the same call.  If the shot raises, the
        results before that are kept and the tableau is where the shot stopped, as in the loop.
        """
        cls = MeasurementResult
        flat = runner.run_lazy_results(lazy, cls, _fast_result_class(cls), results,
                                       defer_rounds=not options.show_measurement, noise=noise)
        if type(flat) is tuple:
            flat, groups = flat
            self.__dict__["_reference_records"] = _SingleShotResults(groups)
        if options.show_measurement:
            self._print_shot(0)
        return flat

    def _print_shot(self, shot: int):
        """Prints the stored results of one shot, numbered from 1, for show_measurement."""
        print(f"Measurement results for shot {shot + 1}:")
        # Only this shot: the stored results also hold the others.
        shot_results = [shots_list[shot] for rounds in self.measurement_results for shots_list in rounds]
        print("\n".join(map(str, shot_results)) if shot_results else "No measurements recorded.")
    
    def _starts_in_basis_state(self) -> bool:
        """
        Whether the initial state is a computational basis state, which the Pauli frame sampler
        assumes: it gives every qudit a uniformly random Z frame at the start, and only basis
        states are unchanged by that.  A stabilizer state is one exactly when no generator has an
        X part mod q.
        """
        if type(self.__dict__.get("initial_tableau")) in _PENDING_TABLEAUS:
            return True
        initial = self.initial_tableau
        x_block = initial.x_block
        native = _backend._native()
        found = None if native is None else native.basis_state(x_block, initial.dimension)
        if found is not None:
            return found
        # The default tableau has no nonzero entry at all, which is much quicker to see than x mod q.
        return not x_block.any() or not (x_block % initial.dimension != 0).any()

    def _sample_with_tableau(self, options: SimulationOptions, building_error_mechanism: bool = False) -> tuple:
        """
        The frame sampler's simulation for an initial state that is not a computational basis state.

        The noiseless reference shot and the shots after it all run on the tableau, and the results
        take the frame sampler's form: the reference shot comes first, and detectors are evaluated
        on the shift of each M / M_X outcome from the reference shot, (value - reference) mod q.
        """
        if building_error_mechanism:
            raise ValueError("Error mechanisms can only be built for a program that starts in a computational basis state.")
        reference_options = copy.copy(options)
        reference_options.shots = 1
        reference_options.show_measurement = False  # every shot is printed at the end
        self._tableau_noise_enabled = False
        try:
            self._simulate_tableau(reference_options)
        finally:
            self._tableau_noise_enabled = True
        reference_results, reference_tableau = self.measurement_results, self.stabilizer_tableau
        # Compiles the detectors before the slow shots, so a bad expression fails right away.
        ir_array, _, detector_info, _ = self._build_ir(self.circuits, options.shots - 1, sample_noise=False)

        self._simulate_tableau(SimulationOptions(shots=options.shots - 1, exact=options.exact))
        for reference_rounds, rounds in zip(reference_results, self.measurement_results):
            for reference_shots, shots_list in zip(reference_rounds, rounds):
                reference_shots.extend(shots_list)
        # The program's state is the reference shot's, as after the frame sampler.
        self.measurement_results, self.stabilizer_tableau = reference_results, reference_tableau

        # The M and M_X outcomes in circuit order.  RESET adds a measurement round, but no record.
        rounds_seen = [0] * len(self.measurement_results)
        records = []
        for circuit in self.circuits:
            for instruction in circuit.operations:
                if instruction.gate_id in (14, 15, 16):
                    q = instruction.qudit_index
                    if instruction.gate_id != 16:
                        records.append([m.measurement_value for m in self.measurement_results[q][rounds_seen[q]]])
                    rounds_seen[q] += 1
        values = np.array(records, dtype=np.int64).reshape(len(records), options.shots)
        shifts = (values[:, 1:] - values[:, :1]) % self.stabilizer_tableau.dimension
        detector_results = _evaluate_detectors(ir_array['gate_id'], shifts, np.arange(len(records)),
                                               detector_info, options.shots - 1)
        if options.show_measurement:
            for shot in range(options.shots):
                self._print_shot(shot)
        return self.measurement_results, self._combine_detector_results(detector_info, detector_results, options.raw_detector_output)

    def _shot_gate(self):
        # The run already holds the lock. Keep overrides, but don't re-lock once per gate.
        gate = self.apply_gate
        if getattr(gate, "__func__", None) is _PROGRAM_APPLY_GATE and gate.__self__ is self:
            return _PROGRAM_APPLY_GATE.__wrapped__.__get__(self)
        return gate

    @_serialized
    def apply_gate(self, instruc: CircuitInstruction) -> MeasurementResult:
        """
        Applies a gate to the stabilizer tableau.

        Negative qudit indices count from the end of the program's qudits, and a measurement
        result holds the qudit's non-negative index. A RESET measures the qudit, returns that
        result, and takes the qudit to |0>.

        Args:
            instruc (CircuitInstruction): A CircuitInstruction object from a Circuit's operation list.

        Returns:
            MeasurementResult: A MeasurementResult object if the gate is a measurement gate or a RESET, otherwise None.

        Raises:
            ValueError: If an invalid gate value is provided, the gate is T or T_INV (not Clifford;
                see sdim.magic), or a two-qudit gate acts on one qudit twice.
            IndexError: If a qudit index is outside the program's qudits.
        """
        try:
            gate_function = GATE_FUNCTIONS[instruc.gate_id]
        except KeyError:
            if instruc.gate_id in _REFUSED_GATE_IDS:
                raise _non_clifford_gate_error(instruc.name, "The stabilizer tableau simulator") from None
            raise ValueError("Invalid gate value") from None
        # The property only when a reference shot is pending (see _FrameCache): this runs per gate.
        tableau = self._stabilizer_tableau if self._pending_reference is None else self.stabilizer_tableau
        qudit_index, target_index = instruc.qudit_index, instruc.target_index
        n = tableau.num_qudits
        # Checked before noise gates are skipped, so the reference shot rejects the same indices
        # as the other shots.
        if not (qudit_index is None or 0 <= qudit_index < n) or not (target_index is None or 0 <= target_index < n):
            qudit_index, target_index = self._qudit_positions(instruc, n)
        if instruc.gate_id == 17 or instruc.gate_id == 18:
            if not self._tableau_noise_enabled:
                return None
            if self._given_errors is not None:
                if (error := next(self._given_errors)) is not None:
                    _apply_pauli_powers(tableau, qudit_index, *error[:2])
                    if instruc.gate_id == 18:
                        _apply_pauli_powers(tableau, target_index, *error[2:])
                return None
            params = instruc.params
            if params and params.get('pauli_probs') is not None:
                self._apply_pauli_table(tableau, instruc, qudit_index, target_index)
                return None
        result = gate_function(tableau, qudit_index, target_index, instruc.params)
        if instruc.gate_id == 16 and getattr(self, "_pauli_samplers", None) is None:
            # The shot loop of _run_tableau, which _pauli_samplers marks, shifts the qudit itself,
            # after it has kept the tableau that record_tableau asks for.
            _apply_pauli_powers(tableau, qudit_index, -result.measurement_value, 0)
        return result

    def _apply_pauli_table(self, tableau, instruc: CircuitInstruction, qudit_index: int, target_index) -> None:
        """
        Applies an N1 or N2 gate with pauli_probs to the tableau (see apply_pauli_table_noise).

        During a tableau simulation the table's sampling form comes from the simulation's cache, so
        the gate costs one draw and a binary search over the table's entries.  Outside one, the
        table is checked and prepared for this call alone.

        Args:
            tableau: The stabilizer tableau to update.
            instruc (CircuitInstruction): The N1 or N2 gate, whose params hold 'pauli_probs'.
            qudit_index (int): The gate's qudit (N1) or first qudit (N2), already non-negative.
            target_index (int | None): The second qudit of N2, already non-negative.

        Returns:
            None

        Raises:
            ValueError: If the table is not valid (see sdim.pauli_channel.pauli_table_sampler).
        """
        apply_pauli_table_noise(tableau, qudit_index, target_index, self._pauli_sampler(instruc, tableau.dimension))

    def _pauli_sampler(self, instruc: CircuitInstruction, d: int):
        """The sampling form of the pauli_probs table of an N1 or N2 gate (see _apply_pauli_table)."""
        table = instruc.params['pauli_probs']
        num_table_qudits = 1 if instruc.gate_id == 17 else 2
        name = f"N{num_table_qudits} pauli_probs"
        cache = getattr(self, '_pauli_samplers', None)
        if cache is None:
            return pauli_table_sampler(table, d, num_table_qudits, name)
        else:
            memo = (id(table), num_table_qudits)
            entry = cache.get(memo)
            if entry is None:
                entry = cache[memo] = (table, pauli_table_sampler(table, d, num_table_qudits, name))
            return entry[1]

    def _native_noise(self) -> bool:
        """Whether the noise gates of a tableau shot are the ones of this module, so that _noise_draws can draw them."""
        gate, table = self.apply_gate, self._apply_pauli_table
        return (self._tableau_noise_enabled and _backend._native() is not None
                and getattr(gate, "__func__", None) is _PROGRAM_APPLY_GATE and gate.__self__ is self
                and getattr(table, "__func__", None) is _PROGRAM_PAULI_TABLE and table.__self__ is self
                and GATE_FUNCTIONS.get(17) is _NOISE_GATES[0] and GATE_FUNCTIONS.get(18) is _NOISE_GATES[1])

    def _noise_draws(self, runner):
        """
        A function of the operation of a noise gate of `runner` that makes the draws of apply_gate for
        it and returns the powers of the error, or None for no error (see TableauRunner.run_lazy_shot).
        None for a circuit without noise.
        """
        if not runner._has_noise:
            return None
        instructions, d = runner._instructions, runner.dimension

        def drawn(op):
            instruc = instructions[op]
            params = instruc.params
            if params and params.get('pauli_probs') is not None:
                error = _draw_pauli_table_noise(d, self._pauli_sampler(instruc, d))
                return None if error is None else tuple(map(int, error))
            if instruc.gate_id == 17:
                return _draw_single_qudit_noise(d, params)
            return _draw_two_qudit_noise(d, params)

        return drawn

    @staticmethod
    def _qudit_positions(instruc: CircuitInstruction, num_qudits: int) -> tuple:
        """
        Returns the qudit and target index of a gate with negative indices counted from the end
        of the program's num_qudits qudits.  The target of a one-qudit gate, and the indices of
        DETECTOR, LOGICAL_OBSERVABLE and TICK, are returned as they are, since nothing uses them.

        Raises:
            IndexError: If an index is not in -num_qudits .. num_qudits - 1.
            ValueError: If both indices of a two-qudit gate are the same qudit.
        """
        positions = [instruc.qudit_index, instruc.target_index]
        if instruc.gate_id in (19, 20, 21, 34, 35, 37, 38, 40):
            return tuple(positions)
        two_qudit = instruc.gate_id in (9, 10, 11, 12, 13, 18)
        for i in range(2 if two_qudit else 1):
            index = positions[i]
            if index is None:
                continue
            if not -num_qudits <= index < num_qudits:
                raise IndexError(f"{instruc.name} acts on qudit {index}, but the program has {num_qudits} qudits.")
            if index < 0:
                positions[i] = index + num_qudits
        if two_qudit and positions[0] == positions[1]:
            raise ValueError(f"{instruc.name} needs two different qudits, but {instruc.qudit_index} and "
                             f"{instruc.target_index} are both qudit {positions[0]} of the program's {num_qudits}.")
        return tuple(positions)

    @staticmethod
    def _results_to_array(measurements: list) -> np.ndarray:
        """
        Converts measurement results to a structured NumPy array.

        Returns:
            A structured array with shape (num_qudits, max_rounds) containing measurement data
        """
        def measurement_to_tuple(m: MeasurementResult, meas_round: int = 0, shot: int = 0):
            return (m.qudit_index, meas_round, shot, m.deterministic, m.measurement_value)
        # Ensure the list is not empty and has the expected nested structure.
        if not measurements:
            raise ValueError("Empty measurement results format")

        # A circuit without measurements: no rounds on any qudit.
        if not any(measurements):
            return np.empty((len(measurements), 0), dtype=MEASUREMENT_DTYPE)

        # find the first non-empty element of the list
        j = 0
        while (not measurements[j]):
            j += 1

        # If it's a 3D list (i.e., each measurement round is a list of shots)
        if isinstance(measurements[j][0], list):
            max_rounds = max(len(m) for m in measurements)
            reference_results = np.empty((len(measurements), max_rounds), dtype=MEASUREMENT_DTYPE)
            for q, measurements_per_qudit in enumerate(measurements):
                for m, shots_list in enumerate(measurements_per_qudit):
                    # Convert the first shot in each round into a tuple.
                    reference_results[q, m] = measurement_to_tuple(shots_list[0], meas_round=m, shot=0)
            return reference_results
        # If it's a 2D list (each sublist contains MeasurementResult objects, one per round)
        elif isinstance(measurements[j][0], MeasurementResult):
            max_rounds = max(len(m) for m in measurements)
            reference_results = np.empty((len(measurements), max_rounds), dtype=MEASUREMENT_DTYPE)
            for q, shots_list in enumerate(measurements):
                for m, measurement in enumerate(shots_list):
                    reference_results[q, m] = measurement_to_tuple(measurement, meas_round=m, shot=0)
            return reference_results

        else:
            raise ValueError("Invalid measurement results format")

    def _combine_results(self, frame_results) -> list:
        """
        Combines the reference simulation (stored in self.measurement_results) with
        the extra shots computed in frame_results.

        The frame_results is expected to be a 3D structured array with shape:
            (n_qudits, num_rounds, extra_shots)
        where each element is a record with fields:
            ('qudit_index', 'meas_round', 'shot', 'deterministic', 'measurement_value').

        For each qudit and each measurement round, we create a list of MeasurementResult
        objects (one per shot) and append them.
        """
        n_qudits = frame_results.shape[0]
        # Pull whole field columns out as Python ints and bools, then build the objects in bulk.
        qudit_column = frame_results['qudit_index']
        deterministic_column = frame_results['deterministic']
        value_column = frame_results['measurement_value']

        def combine():
            for qudit_index in range(n_qudits):
                # It may be that len(self.measurement_results[qudit_index]) equals the number of rounds.
                num_rounds = len(self.measurement_results[qudit_index])
                for meas_round in range(num_rounds):
                    # Extend the already-existing list for this measurement round
                    self.measurement_results[qudit_index][meas_round].extend(map(
                        MeasurementResult,
                        qudit_column[qudit_index, meas_round].tolist(),
                        deterministic_column[qudit_index, meas_round].tolist(),
                        value_column[qudit_index, meas_round].tolist(),
                    ))

        _while_paused(combine)
        return self.measurement_results

    def _combine_frame_run(self, frame_run: _FrameRun, reference_results: np.ndarray, dimension: int) -> list:
        """
        Appends the frame shots of `frame_run` to the reference shot in self.measurement_results.

        Gives the same result as `_combine_results` on simulate_frame's structured array: every
        shot of a (qudit, round) slot has the slot's qudit index and the reference shot's
        deterministic flag, and its value is (reference value + frame shift) mod q.
        """
        shots = frame_run.records.shape[1]
        values = np.empty(shots, dtype=np.int64)
        results = self.measurement_results
        native = _backend._native()
        extend = None if native is None else getattr(native, "extend_results", None)
        if (extend is not None and frame_run.records.dtype == np.int32 and dimension < 1 << 31
                and _fast_result_class(MeasurementResult)):
            places = frame_run.record_qudit, frame_run.record_round
            if not len(places[0]) or places[1].max() < reference_results.shape[1]:
                of_reference = reference_results[places]
                if _while_paused(extend, MeasurementResult, results, *(place.astype(np.int64) for place in places),
                                 of_reference['deterministic'].astype(bool),
                                 of_reference['measurement_value'].astype(np.int64) % dimension,
                                 np.ascontiguousarray(frame_run.records), dimension):
                    return results

        def combine():
            for r in range(frame_run.records.shape[0]):
                q = int(frame_run.record_qudit[r])
                m = int(frame_run.record_round[r])
                if m >= len(results[q]):
                    continue
                # The int64 loop: NumPy 1.x would add the int32 records to the reference value in int32.
                np.add(frame_run.records[r], reference_results[q, m]['measurement_value'], out=values, dtype=np.int64)
                np.remainder(values, dimension, out=values)
                deterministic = bool(reference_results[q, m]['deterministic'])
                results[q][m].extend(map(
                    MeasurementResult, repeat(q, shots), repeat(deterministic, shots), values.tolist()
                ))

        _while_paused(combine)
        return results

    def _combine_detector_results(self, info : DetectorData, raw_results : DetectorResults, raw_detector_output : bool = False) -> dict[str, list(dict[str, str | np.ndarray])] | tuple[np.array, np.array]:
        """
        Combines all detector mechanism results into a single dictionary organized by their quantitative (e.g. order in the circuit) and qualitative information (e.g. label).
        The topmost dictionary has keys: 'detectors', 'logicals'.
        The list enumerates the detectors / frame change data in order of occurence in the circuit.  
        Finally, the bottom most dictionary has keys: 'label', 'data'
        (unique-index, label, arguments)
        Alternatively, the user may have the 
        """

        detector_events = raw_results.detection_events
        logical_events = raw_results.logical_operator_shifts

        if raw_detector_output:
            return detector_events, logical_events

        else:
            d_ind = 0
            l_ind = 0
            results = {'detectors' : list(), 'logicals' : list()}

            for d_data in info.detector_data:
                label = d_data[1]
                is_logical = d_data[3]

                entry_type, data, index = ('logicals', logical_events, l_ind) if is_logical else ('detectors', detector_events, d_ind)

                event_info = {
                    'label' : label, 
                    'data' : data[index]
                }

                results[entry_type].append(event_info)

                if is_logical:
                    l_ind += 1
                else:
                    d_ind += 1

            return results
        
    @staticmethod
    def _build_ir(circuits: list[Circuit], extra_shots: int, 
    building_error_mechanism : bool = False, sample_noise : bool = True, num_qudits : int | None = None, rng=None) -> tuple[np.ndarray, np.ndarray, DetectorData] | tuple[np.ndarray, None, DetectorData, NoiseModel]:
        """
        Builds an intermediate representation (IR) for the given circuits and also precomputes
        an array of sampled Pauli noise outcomes for noise gates (if applicable)
        
        Args:
            circuits (list[Circuit]): A list of Circuit objects.
            extra_shots (int): The number of extra shots for which noise outcomes
                            will be sampled.
            building_error_mechanism (bool): Flag for sampling errors in the circuit to build error mechanisms in a detector-error model.
            sample_noise (bool): When False (and not building error mechanisms), no noise is sampled here.
                The noise output is None and a fourth element, a NoiseModel holding each noise gate's
                parameters, is returned so that simulate_frame can sample the noise as it runs.
            num_qudits (int, optional): The program's number of qudits, which negative qudit indices
                count back from.  Defaults to the number of qudits of the widest circuit.
            rng (np.random.RandomState, optional): Where the pre-sampled noise is drawn from.  Defaults to
                NumPy's global generator.
        
        Returns:
            tuple:
                - A NumPy array of IR instructions with each element as a tuple
                (gate_id, qudit_index, target_index, scalar).  Negative qudit indices from -num_qudits
                on are replaced by the qudit they count back to, and -1 stands for no qudit.
                - A NumPy array of shape (num_noise_gates, extra_shots, [x_block, z_block]) containing
                pre-sampled noise outcomes for each noise gate encountered.
                If no noise gate is present, an empty array is returned.
                With sample_noise=False this is None.
                - A DetectorData object containing runtime information for the detection events in the circuit. 
                If no detectors are present, a default object is returned.
                - With sample_noise=False only: a NoiseModel with the parameters of each noise gate.

        Raises:
            ValueError: If a circuit holds T or T_INV, which the frame simulator cannot simulate
                (see sdim.magic), or a gate or detector is invalid.
        """
        return _program_ir._build_ir(circuits, extra_shots, building_error_mechanism=building_error_mechanism, sample_noise=sample_noise, num_qudits=num_qudits, rng=rng)

    @_serialized
    def append_circuit(self, circuit: Circuit):
        """
        Appends a circuit to the existing Program.

        A circuit on more qudits than the program adds the extra qudits in |0>: the program then
        starts in the tensor product of its initial state and |0...0>.  The circuits are not modified.
        Negative qudit indices count from the end of the program's qudits, as in `c1 + c2`, so in
        the earlier circuits they move to the new last qudits after a wider circuit is appended.
        The ancilla of a circuit from sdim.stim_io.from_stim moves as in `c1 + c2`.  The program then
        holds a copy of the circuit whose ancilla has moved, and gates added to the original later
        are not in the program.

        Args:
            circuit (Circuit): The Circuit object to append.

        Raises:
            ValueError: If the circuits have different dimensions, or a circuit holds T or T_INV
                (not Clifford gates; see sdim.magic).
        """
        if self.circuits[-1].dimension != circuit.dimension:
            raise ValueError("Circuits must have the same dimension")
        circuits, num_qudits = _under_circuits(self.circuits + [circuit], self._place_added, circuit)
        initial_tableau = self._with_zero_qudits(self.initial_tableau, num_qudits)
        stabilizer_tableau = self._with_zero_qudits(self.stabilizer_tableau, num_qudits)
        self.initial_tableau, self.stabilizer_tableau = initial_tableau, stabilizer_tableau
        self.circuits[:] = circuits

    def _place_added(self, circuit):
        _refuse_unknown_gates(self.circuits + [circuit])
        circuits, num_qudits = self.circuits + [circuit], circuit.num_qudits
        placed = _ancilla.place(circuits, strict=len(circuits) - 1, width=self.initial_tableau.num_qudits)
        if placed is not None:
            num_qudits = placed[2]
            circuits = [_ancilla.replaced(c, placed, k) for k, c in enumerate(circuits)]
        return circuits, num_qudits

    @staticmethod
    def _with_zero_qudits(tableau, num_qudits: int):
        """
        Returns the tableau extended to num_qudits qudits by qudits in |0>, which get the stabilizer
        Z (and in an ExtendedTableau the destabilizer X) of their own, or the tableau itself if it
        has enough qudits.  The tableau is not modified.
        """
        n = tableau.num_qudits
        k = num_qudits - n
        if k <= 0:
            return tableau

        def extend(block, new_block):
            # Rows are qudits and columns generators, so the new qudits also add k columns.
            columns = block.shape[1]
            extended = np.zeros((n + k, columns + k), dtype=block.dtype)
            extended[:n, :columns] = block
            extended[n:, columns:] = new_block
            return extended

        def extend_phases(phases):
            return np.concatenate((phases, np.zeros(k, dtype=phases.dtype)))

        identity = np.eye(k, dtype=np.int64)
        extended = copy.copy(tableau)
        extended.num_qudits = num_qudits
        extended.z_block = extend(tableau.z_block, identity)
        extended.x_block = extend(tableau.x_block, 0)
        extended.phase_vector = extend_phases(tableau.phase_vector)
        if isinstance(tableau, ExtendedTableau):
            extended.destab_z_block = extend(tableau.destab_z_block, 0)
            extended.destab_x_block = extend(tableau.destab_x_block, identity)
            extended.destab_phase_vector = extend_phases(tableau.destab_phase_vector)
        return extended

    @_serialized
    def print_measurements(self):
        """
        Prints the measurement results.

        This method iterates through the stored measurement results and prints each one.
        """
        shot_count = 0
        for qudit_measurements in self.measurement_results:
            for measurement_group in qudit_measurements:
                shot_count = max(shot_count, len(measurement_group))
                
        if shot_count == 0:
            print("No measurements recorded.")
            return
        if shot_count == 1:
            # The stored shot, in the order simulate() returns it, without simulating again.
            for measurements_per_qudit in self.measurement_results:
                for shots_list in measurements_per_qudit:
                    print(shots_list[0])
        else:
            for shot_index in range(shot_count):
                print(f"Shot {shot_index + 1}:")
                for qudit_index, measurements_per_qudit in enumerate(self.measurement_results):
                    for measurement_number, shots_list in enumerate(measurements_per_qudit):
                        measurement_result = shots_list[shot_index]
                        print(f"{measurement_result} during measurement {measurement_number}")
                print()

    @_serialized
    def __str__(self) -> str:
        return str(self.stabilizer_tableau)


def _own_shots(program: Program) -> bool:
    """
    Whether the shots of a program have to be made by its own methods: those of a subclass that overrides one that makes them,
    or an apply_gate that somebody has replaced. The look at a class is made once.
    """
    if "apply_gate" in program.__dict__ or Program.apply_gate is not _PROGRAM_APPLY_GATE:
        return True
    kind = type(program)
    if kind is Program:
        return False
    if kind._own_frames is not None:
        return kind._own_frames
    own = _OWN_SHOTS.get(kind)
    if own is None:
        before = kind.__mro__[:kind.__mro__.index(Program)]
        own = _OWN_SHOTS[kind] = any(not vars(one).keys().isdisjoint(_MAKE_SHOTS) for one in before)
    return own


_PROGRAM_APPLY_GATE = Program.apply_gate
# Every name of Program that is not a call of the user or a field of any class.
_MAKE_SHOTS = frozenset(name for name in vars(Program) if not name.startswith("__")) - {
    "simulate", "sample_detectors", "sample_measurements", "iter_detectors", "iter_measurements", "append_circuit", "_lock",
    "_own_frames"} | {"__getattribute__", "__getattr__", "__setattr__"}
_OWN_SHOTS = weakref.WeakKeyDictionary()
_PROGRAM_PAULI_TABLE = Program._apply_pauli_table
_NOISE_GATES = (apply_single_qudit_noise, apply_two_qudit_noise)
_PROGRAM_RESULTS = Program.measurement_results
_PROGRAM_TABLEAU = Program.stabilizer_tableau

from . import _program_ir as _program_ir


# Modules that a first simulation needs.  They take about 2.5 ms here and as long in the first call otherwise.
from . import _form_shots as _forms  # noqa: E402,F401
from . import _composite_records as _composites  # noqa: E402,F401
from . import _pauli_run as _pauli  # noqa: E402,F401
from .tableau import _draws, tableau_runner as _tableau_runner  # noqa: E402,F401
from . import _object_shot  # noqa: E402
_SDIM_MODULES["tableau.tableau_runner"] = _tableau_runner       # what _sdim_module finds at its first call
# The __dict__ of a new Program from the default tableau, with None for what depends on its circuit.
_NEW_STATE = {
    "_pending_reference": None, "_frame_cache": None, "_frame_signature": None, "_dem_cache": None, "_stabilizer_tableau": None,
    "circuits": None, "_reference_records": None, "_measurement_results": None, "initial_tableau": None,
    "_tableau_noise_enabled": True, "_pauli_samplers": None}
# What program_state and program_shot of sdim._native compare with: classes, modules, attributes that must be what they are here,
# the arguments of plain_copies, stock_getrandbits and flat_shot, the names that the calls look up, and what a new Program needs.
_ONE_CALL = (
    Circuit, PendingIdentity, _tableau_runner.LazyTableau, _FlatShotRecords, _tableau_runner, _backend,
    ((Program, "measurement_results", _PROGRAM_RESULTS), (Program, "stabilizer_tableau", _PROGRAM_TABLEAU),
     (Program, "_flat_shot", Program._flat_shot), (Program, "_lazy_array_shot", Program._lazy_array_shot),
     (Program, "_keep_shot", Program._keep_shot),
     (_tableau_runner, "_NATIVE_RUN", True), (_tableau_runner, "JIT_ENABLED", True), (_tableau_runner, "_BIT_ROWS", True),
     (_tableau_runner, "columns_run", _tableau_runner.columns_run), (_tableau_runner, "flat_shot", _tableau_runner.flat_shot),
     (_tableau_runner, "measurement_outcome", _draws.measurement_outcome), (_backend, "native_isa", _backend.native_isa),
     (_object_shot, "tableau_shot", _object_shot.tableau_shot)),
    (ExtendedTableau, copyreg.dispatch_table, _tableau_prime._PLAIN_ATTRIBUTES), (random, _draws._local, _draws._STOCK),
    _records_needed_cached,
    ("circuits", "initial_tableau", "_tableau_noise_enabled", "operations", "_COLUMN_QUDITS", "_COLUMN_QUDITS_ODD", "_default_isa",
     "num_qudits", "dimension", "items", "shot", "records", "_pending_reference", "_stabilizer_tableau", "_measurement_results",
     "_lazy_tableau", "_reference_records", "expr", "flat_operations", "choice", "_randbelow", "getrandbits", "__dict__",
     "rng", "__setstate__", "unread", "closed", "readers", "_derived", "left_out", "shot_arrays",
     "wants_forms", "noiseless_records"),
    # The names are ShotName in native/src/tableau_run.cpp.
    _NEW_STATE, _NON_CLIFFORD_BYTES, _PENDING_MAX_QUDITS, _OperationStore)
# The same for program_records, with the attributes that simulate() goes through.
_ONE_SIMULATE = (
    *_ONE_CALL[:6],
    (*((Program, name, getattr(Program, name)) for name in ("stabilizer_tableau", "measurement_results", "apply_gate", "_simulate",
                                                            "_symbol_shot", "_keep_shot", "_simulate_tableau")),
     *((_tableau_runner, name, True) for name in ("_NATIVE_RUN", "JIT_ENABLED", "_BIT_ROWS")), (_streams, "EVENTS", True),
     (_tableau_runner, "LazyTableau", _tableau_runner.LazyTableau), (_circuit_object, "held_core", _circuit_object.held_core),
     (_backend, "native_isa", _backend.native_isa)),
    *_ONE_CALL[7:])
from ._signals import raised_by_signal_handler
from ._arrays import same_array
from . import _extension

# Who imports this module is about to use the extension. Its load takes about 2 ms here and as long in the first call otherwise.
# Only the first use decides whether it runs, so an error or SDIM_NO_NATIVE does there what it did without this line.
_extension.load()
