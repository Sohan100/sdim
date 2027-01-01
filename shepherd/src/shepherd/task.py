"""
task.py -- one unit of work for the collector, modeled on sinter.Task.

A Task is a noisy sdim circuit plus the name of the decoder to run on it. Its strong_id is a
hash of everything that determines its statistics: the detector error model the shots are drawn
from, the decoder (its name, and its `version` when it is a registered Decoder, so results from
before and after a change to a decoder are not added together), the postselection, the
metadata, and the correction when it is "exact".

A circuit with T or T_INV gates is sampled exactly by `sdim.magic`: its model is the
`MagicDetectorErrorModel` of the circuit instead of the `DetectorErrorModel`, and decoders are
compiled from that model's first-order lines (`decoder_model`, built once per model and only for
a decoder that reads mechanisms). Post-selection works the same way for both. With
`correction="exact"` the decoder's prediction is corrected after decoding: the lines it fired
are read as a hypothesis, and the prediction is the readout of largest probability given that
hypothesis and the syndrome under the exact law (`sdim.magic.ExactCorrector`). Decoder settings
are not part of it. Every results row records the settings it was decoded with, and rows of one
id whose settings change predictions are not summed (see stats.py). Two tasks with the same
strong_id are the same experiment, so their results can be added together; change any of those
and the id changes.
"""

from __future__ import annotations

import hashlib
import json
import operator
import sys
import weakref
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sdim import Circuit
from sdim import circuit as _circuit_module
from sdim import gatedata as _gatedata
from sdim.dem import DetectorErrorModel, GeneratorLineModel
from sdim.gatedata import (MAGIC_ONLY_CLIFFORD_GATE_IDS, MAGIC_ONLY_CLIFFORD_GATES, NON_CLIFFORD_GATE_IDS,
                           NON_CLIFFORD_GATES, GateData)
from shepherd._loop_task import LoopModel, model_of

# Prepend to strong_id to avoid diluting results from different versions
STRONG_ID_SCHEMA = "shepherd-task-v2"     # v2: decoder version in the id

# The values of `Task.correction`. "r2b" and "optimal" are the Clifford corrections of section 20 of
# sdim/tableau/MAGIC.md, scored in the loop of `sdim.magic.MagicLoop`.
CORRECTIONS = ("first_order", "exact", "r2b", "optimal")
# The version of how `sdim.magic` reads a decoder's lines, part of the id of a task with a correction.
_LINE_READING = 2
# The corrections that sample and score through `sdim.magic.MagicLoop` on the circuit's operator model.
LOOP_CORRECTIONS = ("r2b", "optimal")


_dimension_prime = getattr(_gatedata, "_is_prime_dimension", None)


def _is_prime(n: int) -> bool:
    # Use the same cached test as the circuit for ordinary dimensions. Keep the old check for older sdim,
    # other number types and integers outside the range of the native simulator.
    if type(n) is int and 2 <= n < 2**31 and _dimension_prime is not None:
        return _dimension_prime(n)
    if n < 2:
        return False
    i = 2
    while i * i <= n:
        if n % i == 0:
            return False
        i += 1
    return True


def _decoder_version(name: str) -> int | None:
    """`version` of the registered Decoder called `name`; None for a name only given to collect."""
    from shepherd.decoder import Decoder
    try:
        return Decoder.lookup(name).version
    except KeyError:
        return None


_MAGIC_GATES = frozenset(NON_CLIFFORD_GATES + MAGIC_ONLY_CLIFFORD_GATES)
_MAGIC_GATE_IDS = frozenset(NON_CLIFFORD_GATE_IDS + MAGIC_ONLY_CLIFFORD_GATE_IDS)
_open_store = getattr(_circuit_module, "_open_store", None)


def has_t_gates(circuit: Circuit) -> bool:
    """
    Whether the circuit has a gate that only `sdim.magic` runs, so that `sdim.magic` samples it.

    These are the non-Clifford gates of `sdim.gatedata.NON_CLIFFORD_GATES` (`T`, `T_INV`, `CS`,
    `CS_INV`, `CCZ`, `CH`, `TPP`, `TPP_INV`) and the Clifford gates of
    `sdim.gatedata.MAGIC_ONLY_CLIFFORD_GATES` that `sdim.dem` refuses (`SPP`, `SPP_INV` and the
    record-controlled `FEEDBACK`).

    Args:
        circuit: An sdim circuit.

    Returns:
        bool: True if any instruction is one of those gates. It does not make the
            list `circuit.operations` for a circuit without them.
    """
    # A circuit whose instructions have not been made tells it from its arrays (sdim 2.1), and keeps its loops.
    store = None if _open_store is None else _open_store(circuit)
    if store is not None and type(circuit.gate_data) is GateData:
        return store.runs_gate(_MAGIC_GATE_IDS)
    return any(op.name in _MAGIC_GATES for op in circuit.operations)


def circuit_model(circuit: Circuit) -> Any:
    """
    The model a task samples a circuit from, as `Task.dem` builds it.

    Args:
        circuit: A noisy sdim circuit with detectors and observables.

    Returns:
        DetectorErrorModel, or the `sdim.magic.MagicDetectorErrorModel` (`sdim.magic.to_dem`) of a
        circuit with T or T_INV gates.

    Raises:
        sdim.magic.MagicCircuitError: A ValueError, for a circuit with T gates outside the class
            that `sdim.magic` accepts.
    """
    if has_t_gates(circuit):
        from sdim.magic import to_dem
        return to_dem(circuit)
    return DetectorErrorModel.from_circuit(circuit)


def is_magic_model(model: Any) -> bool:
    """Whether `model` is an `sdim.magic.MagicDetectorErrorModel` (without importing sdim.magic first)."""
    magic = sys.modules.get("sdim.magic")
    # The class is missing while another thread is still importing sdim.magic: no model is one yet.
    kind = getattr(magic, "MagicDetectorErrorModel", None)
    return kind is not None and isinstance(model, kind)


# id(model) -> the first-order decoder model of a MagicDetectorErrorModel, kept while the model
# lives. The settings collect writes, the decoder cache key and the compiled decoder all read it,
# and it takes seconds to build for a large circuit, so it is built once.
_decoder_models: dict[int, GeneratorLineModel] = {}


def decoder_model(model: Any, decoder: Any = None) -> Any:
    """
    The model a decoder is compiled from, for the model a task samples from.

    A `DetectorErrorModel` is returned as it is. For a `MagicDetectorErrorModel` (a circuit with
    T gates) it is the first-order decoder model `to_generator_lines(approximate=True)`: for each
    mechanism, lines whose span holds every outcome of its faults, without the law of a rotating
    fault (see `sdim.magic`). It is built on the first call for a model and the same object is
    returned while the model lives; the model must not be changed in place after that. A decoder
    with `reads_mechanisms = False` (see `shepherd.decoder.Decoder`), such as "none", gets the
    exact model itself, and nothing is built. Sampling always uses the exact model.

    Args:
        model: A `DetectorErrorModel` or a `MagicDetectorErrorModel`.
        decoder: The decoder (or its class) that will read the result. None for one that reads
            the mechanisms.

    Returns:
        DetectorErrorModel, GeneratorLineModel or MagicDetectorErrorModel: What the decoder's
        `compile_decoder_for_dem` and `resolved_params` take.
    """
    if not is_magic_model(model) or not getattr(decoder, "reads_mechanisms", True):
        return model
    key = id(model)
    lines = _decoder_models.get(key)
    if lines is None:
        lines = model.to_generator_lines(approximate=True)
        _decoder_models[key] = lines
        # Runs before the id can be reused by another object.
        weakref.finalize(model, _decoder_models.pop, key, None)
    return lines


def compile_task_sampler(model: Any, dtype: Any = np.int64) -> Any:
    """
    A sampler of the model with fresh entropy: `CompiledDemSampler` or `sdim.magic.MagicSampler`.

    Both take `sample(shots, postselect=...)` and return (detectors, observables, discarded) with
    a mask. Only the `CompiledDemSampler` has `sample_sparse`.

    Args:
        model: A `DetectorErrorModel` or a `MagicDetectorErrorModel`.
        dtype: The sampler's dtype, or "auto". Defaults to np.int64.

    Returns:
        The compiled sampler.
    """
    if is_magic_model(model):
        from sdim.magic import compile_sampler
        return compile_sampler(model, seed=None, dtype=dtype)
    return model.compile_sampler(seed=None, dtype=dtype)


def _payload_hash(payload: dict, dem: Any) -> str:
    """
    SHA-256 of `json.dumps({**payload, "dem": str(dem)}, sort_keys=True, separators=(",", ":"))`. The text of a `LoopModel`
    goes into the hash in pieces and is never there as a whole.
    """
    pieces = dem.text_pieces() if isinstance(dem, LoopModel) else None
    if pieces is None:
        text = str(dem.written() if isinstance(dem, LoopModel) else dem)
        blob = json.dumps({**payload, "dem": text}, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()
    before, behind = (json.dumps({k: v for k, v in payload.items() if (k < "dem") == first}, sort_keys=True,
                                 separators=(",", ":"))[1:-1].encode() for first in (True, False))
    digest = hashlib.sha256(b"{" + before + b',"dem":"')
    for piece in pieces:
        digest.update(piece)
    digest.update(b'",' + behind + b"}")
    return digest.hexdigest()


def _detector_indices(postselection) -> tuple[int, ...]:
    """The distinct detector indices of a postselection, sorted, as Python ints.

    Entries must be integers: Python ints or NumPy integers. A float such as 1.7, a string
    or a bool is refused, where int() would turn it into an index silently.
    """
    if isinstance(postselection, (str, bytes)):
        raise TypeError(f"postselection must be a collection of detector indices, not the string {postselection!r}")
    indices = set()
    for i in postselection:
        if isinstance(i, (bool, np.bool_)):
            raise TypeError(f"postselection must hold detector indices (integers), not the bool {i!r}; "
                            "pass the indices of a bool mask, such as np.flatnonzero(mask)")
        try:
            indices.add(operator.index(i))
        except TypeError:
            raise TypeError(f"postselection must hold detector indices (integers), not {i!r}") from None
    return tuple(sorted(indices))


@dataclass(frozen=True, eq=False)
class Task:
    """
    Attributes:
        circuit: Noisy circuit with N1/N2 noise and DETECTOR / LOGICAL_OBSERVABLE instructions.
        decoder: Name of the decoder: a key of `collect(custom_decoders=...)`, or a name in the
            `Decoder` registry.
        json_metadata: Anything JSON can hold. Not used by the collector; it's copied into every
            results row so you can group and plot by it (e.g. {"d": 3, "p": 1e-3}).
        postselection: Detector indices. A shot in which any of them is non-zero is discarded,
            not decoded, and counted in `discards`.
        detector_error_model: The circuit's DEM, if you already have it. Built from the circuit
            when omitted: `DetectorErrorModel.from_circuit` for a Clifford circuit, and
            `sdim.magic.to_dem` (a `MagicDetectorErrorModel`, exact for circuits with T gates
            in the class of `sdim.magic`) when the circuit has a T or T_INV gate.
        correction: For a circuit with T gates, how a prediction is made. "first_order" (the
            default) takes the decoder's prediction on the first-order decoder model as it is.
            "exact" also reads the lines the decoder fired as a hypothesis, and predicts the
            readout of largest probability given it and the syndrome under the exact law of the
            circuit (`sdim.magic.ExactCorrector`, section 14 of `sdim/tableau/MAGIC.md`). It
            needs a decoder that names its lines (`Decoder.names_lines`: "union_find" and
            "pymatching"). "r2b" and "optimal" apply the Clifford corrections of section 20 of
            `MAGIC.md` before the readout, with the hypothesis that the decoder's lines name
            ("genie" takes the faults that fired). Such a task samples the operator model of the
            circuit (`sdim.magic.operator_model`) through `sdim.magic.MagicLoop`, decodes on its
            first-order lines, and draws whether each kept shot fails from its exact pass
            probability Pr(observables = prediction | detectors, faults, correction), so each row
            is a sample of the corrected readout. "r2b" needs a circuit where it is defined
            (`MagicOperatorModel.r2b_available`). The id of a task with a correction other than
            "first_order" covers the word, so its rows never add to those of a first-order task;
            a first-order task has the id it had before the option.

    Raises:
        ValueError: If correction is not one of "first_order", "exact", "r2b" and "optimal", or is
            not "first_order" for a circuit without T gates, whose first-order prediction is
            already exact.
        TypeError: If an entry of postselection is not an integer (a Python int or a NumPy
            integer): a float, a string or a bool, say.
    """

    circuit: Circuit
    decoder: str
    json_metadata: Any = None
    postselection: tuple[int, ...] = ()
    detector_error_model: Any = None
    correction: str = "first_order"
    _strong_id: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        d = self.circuit.dimension
        
        # sanity checking
        if not _is_prime(d):
            raise ValueError(f"shepherd supports only prime qudit dimensions for now; got q = {d}")
        if not isinstance(self.decoder, str) or not self.decoder:
            raise TypeError(f"decoder must be a non-empty string, got {self.decoder!r}")
        try:
            json.dumps(self.json_metadata, sort_keys=True)
        except (TypeError, ValueError) as e:
            raise TypeError(f"json_metadata must be JSON-serializable: {e}") from None
        
        object.__setattr__(self, "postselection", _detector_indices(self.postselection))

        if self.detector_error_model is not None and self.detector_error_model.dimension != d:
            raise ValueError("detector_error_model and circuit have different dimensions")

        if self.correction not in CORRECTIONS:
            raise ValueError(f"correction must be one of {CORRECTIONS}, not {self.correction!r}")
        if self.correction != "first_order" and not has_t_gates(self.circuit):
            raise ValueError(f"correction={self.correction!r} is for a circuit with T gates: this circuit has none, "
                             "so its DetectorErrorModel is exact and the first-order prediction is the exact one")

    @property
    def dimension(self) -> int:
        """The qudit dimension q of the task's circuit."""
        return self.circuit.dimension

    def operator_model(self) -> Any:
        """
        The operator model of the circuit (`sdim.magic.operator_model`), built on first use, for a
        task with correction "r2b" or "optimal". Its fault table is what such a task samples and
        what its decoder's lines name.

        Raises:
            ValueError: For a task with another correction, or as `sdim.magic.operator_model`
                raises; for "r2b" on a circuit where it is not defined.
        """
        if self.correction not in LOOP_CORRECTIONS:
            raise ValueError(f"a task with correction={self.correction!r} samples its DEM, not the operator model")
        found = self.__dict__.get("_operator_model")
        if found is None:
            from sdim.magic import operator_model
            found = operator_model(self.circuit)
            if self.correction == "r2b":
                ok, reason = found.r2b_available
                if not ok:
                    raise ValueError(f"correction='r2b' is not defined for this circuit: {reason}")
            object.__setattr__(self, "_operator_model", found)
        return found

    def dem(self) -> Any:
        """
        The task's detector error model, built from the circuit on first use.

        Returns:
            DetectorErrorModel, or the `sdim.magic.MagicDetectorErrorModel` of a circuit with T
                gates.

        Raises:
            ValueError: If the postselection names a detector the model does not have, or the
                model cannot be built (`sdim.magic.MagicCircuitError`, a ValueError, for a circuit
                with T gates outside the class that `sdim.magic` accepts).
        """
        dem = self.detector_error_model
        if dem is None:
            dem = self.__dict__["detector_error_model"] = circuit_model(self.circuit)
        self._check_postselection(dem)
        return dem

    def _check_postselection(self, dem: Any) -> None:
        bad = [i for i in self.postselection if not 0 <= i < dem.num_detectors]
        if bad:
            raise ValueError(f"postselection refers to detectors {bad}, but the model has "
                             f"{dem.num_detectors} detectors")

    def _model(self) -> Any:
        """
        `dem()`, or the `LoopModel` that stands for it (see _loop_task.py) while nobody has asked for the written-out model
        of a circuit with a long loop. Both are of the circuit as it was at the first call.
        """
        if type(self).dem is not Task.dem:      # a subclass with a model of its own
            return self.dem()
        fields = self.__dict__
        loops = fields.get("_loops")
        if loops is None and fields.get("detector_error_model") is None:
            found = model_of(self.circuit)
            if isinstance(found, LoopModel):
                loops = fields.setdefault("_loops", found)
                if fields.get("detector_error_model") is None:
                    fields.pop("detector_error_model", None)        # from here on `_WrittenOnDemand` answers for it
            elif found is not None:
                fields["detector_error_model"] = found
        if loops is None:
            return self.dem()
        self._check_postselection(loops)
        return loops

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        loops = state.get("_loops")
        if loops is not None and not isinstance(loops, LoopModel):      # see LoopModel.__reduce__
            del self.__dict__["_loops"]
            self.__dict__["detector_error_model"] = loops

    def strong_id(self, sampling: str = "direct") -> str:
        """
        SHA-256 over the DEM text, decoder and its version, postselection and metadata, and the
        correction when it is "exact" (a first-order task, the default, hashes the payload it
        hashed before `correction` existed).

        `sampling` is how `collect` draws the task's shots: "direct" (the default) or
        "fault_count". A fault-count id also covers the word "fault_count", so the two kinds of
        rows of one task never share an id and are never summed. The direct id is the id of
        before the argument existed.

        No decoder setting is part of the id, so a task has one id whichever settings decode it.
        The settings guard keeps results of different settings apart: every results row records
        the settings as they resolved for the task's model, and `collect` and `TaskStats.__add__`
        refuse to combine rows of one id whose settings differ in a setting that changes
        predictions (`edges`, for one). A change to what a decoder predicts at its default
        settings bumps its `version` instead, which is in the id.

        Raises:
            ValueError: If `sampling` is not "direct" or "fault_count", or as `dem()` when the
                task's model cannot be built.
        """
        if sampling not in ("direct", "fault_count"):
            raise ValueError(f"sampling must be 'direct' or 'fault_count', not {sampling!r}")
        if sampling == "fault_count":
            return hashlib.sha256(f"{self.strong_id()}:fault_count".encode()).hexdigest()
        if self._strong_id is None:
            dem = self._model()
            payload = {
                "schema": STRONG_ID_SCHEMA,
                "decoder": self.decoder,
                "decoder_version": _decoder_version(self.decoder),
                "postselection": list(self.postselection),
                "json_metadata": self.json_metadata,
            }
            if self.correction != "first_order":
                payload["correction"] = self.correction
                # Up to 2.0.1 a fired line that names no fault was read as no fault at all (version 1).
                payload["line_reading"] = _LINE_READING
            object.__setattr__(self, "_strong_id", _payload_hash(payload, dem))

        return self._strong_id


class _WrittenOnDemand:
    """
    `Task.detector_error_model` of a task that has only a `LoopModel`: the written-out model, made when it is read and kept from
    then on. A task with a model, or with None, has it in its own fields, which come before this.
    """

    def __get__(self, task: Task | None, owner: type | None = None) -> Any:
        loops = None if task is None else task.__dict__.get("_loops")
        if loops is None:
            return None if task is None else task.__dict__.get("detector_error_model")
        model = task.__dict__.setdefault("detector_error_model", loops.shared_or_written())
        task.__dict__.pop("_loops", None)
        return model


# After the class, so that the dataclass still has None for its default.
Task.detector_error_model = _WrittenOnDemand()


def share_model(tasks: list) -> None:
    """Gives tasks of one circuit, none of which has a model yet, one model between them, as the circuit is now."""
    model = tasks[0]._model()
    if isinstance(model, LoopModel):
        model.share()
    for task in tasks[1:]:
        if isinstance(model, LoopModel):
            task.__dict__["_loops"] = model
            task.__dict__.pop("detector_error_model", None)
        else:
            task.__dict__["detector_error_model"] = model
