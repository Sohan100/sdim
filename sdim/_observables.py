"""
Observables with a number and observables that read Paulis, internal for now.

`add_gate("LOGICAL_OBSERVABLE", index=k, expr=..., pauli=...)` adds to observable k. All lines with one
index add up, over the whole circuit. `expr` reads measurement records as always. `pauli` reads the
eigenvalue of a Pauli product at that place, without measuring it. Such a line is stored as the
gate `OBSERVABLE_PART` of `sdim.gatedata`, which has an id of its own, so that a simulator that does
not know it refuses the circuit. Nothing is on while `sdim.gatedata._OBSERVABLE_PARTS` is False.

Numbers. An observable with an index has that number. The lines without an index follow after the
largest index of the circuit, in their order, and never share a number.

Values. The product P = W(a, b), with exponents a_j of X and b_j of Z on qudit j, has the eigenvalues
w^s. An error X^x Z^z moves s by sum_j (b_j x_j - a_j z_j), and that shift is what the line adds. This is
the convention of the records:

    line                             adds to the observable
    pauli="Z0"                       the shift of the record of M on qudit 0
    pauli="X0"                       minus the shift of the record of M_X on qudit 0
    pauli="Z0*Z1"                    the sum of the shifts of the records of M on both
    pauli="X0^-1"                    the shift of the record of M_X on qudit 0

At q = 2 the signs vanish. A memory experiment that reads P at its start and its end takes P^-1 at the
start, for end minus start.

How it runs. `lowered` writes the circuit without such lines. Each read becomes gates on one ancilla,
which is the last qudit: RESET, copies of the product's exponents, M. The ancilla is clean, which means
that the frame's Z part on it stays 0 where RESET and M make it random. Without that random part the
copies act on nothing but the ancilla, so the read does not disturb the qudits it reads. This only has a
meaning for Pauli frames (`sdim.program` and `sdim.dem`), never for a state.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import _observable_sums, _sweep
from .circuit import Circuit, CircuitInstruction, _OperationStore, operations_of
from .gatedata import OBSERVABLE_PART, OBSERVABLE_PART_ID, SWEEP, SWEEP_ID, _non_clifford_gate_error, parse_pauli_product

# The largest number of observables that indices may ask for.
MAX_OBSERVABLES = 10 ** 6


class Lowered(NamedTuple):
    """
    A circuit without observable parts.

    circuit: every observable is a LOGICAL_OBSERVABLE line at the end, in the order of the numbers.
    clean: the ancilla that carries the reads, or None without a read (the qudits are then the circuit's).
    ir_index: for each instruction of `circuit` that is not I, the place of the instruction it stands
        for in the original circuit, counted without I.
    """
    circuit: Circuit
    clean: int | None
    ir_index: list


def has_parts(circuit, ids=(OBSERVABLE_PART_ID, SWEEP_ID)) -> bool:
    """Whether a line of the circuit has an index or reads a Pauli product, or a gate is a SWEEP."""
    operations = operations_of(circuit)
    if type(operations) is _OperationStore:
        # The heads of a store say it, so the instructions are not made.
        found = operations.held(_heads_have_parts, operations, ids)
        if found is not None:
            return found
        operations = circuit.operations
    return any(op.gate_id in ids for op in operations)


def _heads_have_parts(operations, ids):
    if operations.pending:
        operations._pack()
    if not operations.closed and not operations.odd:
        return any(head[1] in ids for head in operations.heads)
    return None


def refuse_parts(circuit, where: str) -> None:
    """Raises the named error where the circuit has a line with an index or a Pauli product, or a SWEEP."""
    for name, gate_id in ((OBSERVABLE_PART, OBSERVABLE_PART_ID), (SWEEP, SWEEP_ID)):
        if has_parts(circuit, (gate_id,)):
            raise _non_clifford_gate_error(name, where)


def part_params(circuit, params: dict) -> dict:
    """
    The stored parameters of a part, from those given to add_gate: index, pauli (its canonical text, if
    given), expr, and whatever else was given.

    Raises:
        ValueError: For a missing or bad index, a bad product, or a product at a composite dimension.
    """
    from .gatedata import _is_prime_dimension
    index = params.get("index")
    if index is None:
        raise ValueError("LOGICAL_OBSERVABLE with a Pauli product needs the number of its observable, as index=.")
    if isinstance(index, (bool, np.bool_)) or not hasattr(index, "__index__") or not 0 <= int(index) < MAX_OBSERVABLES:
        raise ValueError(f"LOGICAL_OBSERVABLE index must be an integer in 0 .. {MAX_OBSERVABLES - 1}, not {index!r}.")
    out = {"index": int(index)}
    if params.get("pauli") is not None:
        d = int(circuit.dimension)
        if not _is_prime_dimension(d):
            raise ValueError(f"LOGICAL_OBSERVABLE reads a Pauli product at a prime dimension only, not at {d}.")
        product = parse_pauli_product(params["pauli"], d, circuit.num_qudits)
        # A sign does not move the shift, so it is not kept.
        out["pauli"] = parse_pauli_product(product.factors, d).text
    out.update((key, value) for key, value in params.items() if key not in out and key != "pauli")
    out.setdefault("expr", "0")
    return out


def _instruction(like, name, qudit=None, target=None, params=None):
    return CircuitInstruction(like, name, qudit, target, params={} if params is None else params)


def _copy(gates, qudit: int, ancilla: int, scale: int, d: int) -> list:
    """The gates that add scale times the X part of the qudit's frame to the ancilla's."""
    if scale == 1 or scale == d - 1:
        return [_instruction(gates, "CNOT" if scale == 1 else "CNOT_INV", qudit, ancilla)]
    return [_instruction(gates, "MUL", ancilla, params={"a": pow(scale, -1, d)}),
            _instruction(gates, "CNOT", qudit, ancilla),
            _instruction(gates, "MUL", ancilla, params={"a": scale})]


def _read(gates, text: str, ancilla: int, d: int) -> list:
    """The gates of one read. H turns a frame (x, z) into (-z, x), so after it the X part is -z."""
    out = [_instruction(gates, "RESET", ancilla)]
    for qudit, a, b in parse_pauli_product(text, d).factors:
        if b:
            out += _copy(gates, qudit, ancilla, b, d)
        if a:
            out += [_instruction(gates, "H", qudit), *_copy(gates, qudit, ancilla, a, d),
                    _instruction(gates, "H_INV", qudit)]
    out.append(_instruction(gates, "M", ancilla))
    return out


def _forms(circuit) -> tuple:
    """The records and coefficients of every detector and of every observable line, in order (see sdim.dem)."""
    from ._random import unread_draws
    from .dem import _detector_coefficients
    from .program import Program
    lines = Circuit(circuit.num_qudits, circuit.dimension)
    lines.operations = [
        _instruction(circuit.gate_data, "LOGICAL_OBSERVABLE", params={"expr": op.params.get("expr", "0")})
        if op.gate_id == OBSERVABLE_PART_ID else op
        for op in circuit.operations if op.gate_id in (14, 15, 19, 20, OBSERVABLE_PART_ID)]
    dets, obs, _, _ = _detector_coefficients(Program._build_ir([lines], 1, rng=unread_draws())[2],
                                             int(circuit.dimension))
    return dets, obs


def _text(form: dict) -> str:
    return " + ".join(f"{'' if c == 1 else f'{c}*'}rec[{r}]" for r, c in sorted(form.items())) or "0"


def lowered(circuit, reads: bool = True) -> Lowered:
    """
    The circuit without parts and without SWEEP gates, which move no detector. With reads=False the Pauli products are left out, which leaves the
    records and the state of the circuit as they are.

    Raises:
        ValueError: For an expression that is not a sum of records with coefficients.
        IndexError: For a SWEEP on a qudit outside the circuit.
    """
    d = int(circuit.dimension)
    n = circuit.num_qudits
    gates = circuit.gate_data
    dets, obs = _forms(circuit)
    operations = circuit.operations
    parts = [op.params for op in operations if op.gate_id == OBSERVABLE_PART_ID]
    first_free = max((p["index"] for p in parts), default=-1) + 1
    reads = reads and any("pauli" in p for p in parts)
    sums = [{} for _ in range(first_free)]
    labels = [""] * first_free
    ends = [-1] * first_free
    out, places, record_of, virtual = [], [], [], []
    records = det_i = obs_i = 0
    place = -1

    def add(form, terms):
        for r, c in terms:
            form[r] = (form.get(r, 0) + c) % d

    for op in operations:
        g = op.gate_id
        place += g != 0
        if g == SWEEP_ID:
            _sweep.check_qudits(op, n)
            continue
        if g == 19 and reads:
            # The records of the reads come in between, so the detectors are written with their own numbers.
            op = CircuitInstruction(op.gate_data, op.gate_name, None, None,
                                    params={**op.params, "expr": dets[det_i]})
            det_i += 1
        elif g == 20 or g == OBSERVABLE_PART_ID:
            params = op.params
            if g == 20:
                sums.append(dict(obs[obs_i]))
                labels.append(params.get("label") or "")
                ends.append(place)
            else:
                k = params["index"]
                add(sums[k], obs[obs_i].items())
                labels[k] = labels[k] or params.get("label") or ""
                ends[k] = place
                if reads and "pauli" in params:
                    new = _read(gates, params["pauli"], n, d)
                    out += new
                    places += [place] * len(new)
                    virtual.append((k, records))
                    records += 1
            obs_i += 1
            continue
        elif g == 14 or g == 15:
            record_of.append(records)
            records += 1
        if reads:
            # The circuit gets one more qudit, and negative indices count from the end.
            q, t = op.qudit_index, op.target_index
            if (q is not None and q < 0) or (t is not None and t < 0):
                if (q is not None and q < -n) or (t is not None and t < -n):
                    raise IndexError(f"a gate acts on qudit {min(v for v in (q, t) if v is not None)}, but the "
                                     f"circuit has {n} qudits")
                op = CircuitInstruction(op.gate_data, op.gate_name, q if q is None else q % n,
                                        t if t is None else t % n, params=op.params)
            if any(v is not None and v >= n for v in (op.qudit_index, op.target_index)):
                raise IndexError(f"a gate acts on qudit {max(v for v in (op.qudit_index, op.target_index) if v is not None)}"
                                 f", but the circuit has {n} qudits")
        out.append(op)
        if g:
            places.append(place)
    if reads:
        for op in out:
            if op.gate_id == 19:
                op.params["expr"] = _text({record_of[r]: c for r, c in op.params["expr"].items()})
    sums = [{record_of[r]: c for r, c in form.items() if c} for form in sums]
    for k, r in virtual:
        sums[k][r] = 1
    for form, label, end in zip(sums, labels, ends):
        params = {"expr": _text(form)}
        if label:
            params["label"] = label
        out.append(_instruction(gates, "LOGICAL_OBSERVABLE", params=params))
        places.append(end)
    new = Circuit(n + 1 if reads else n, circuit.dimension)
    new.operations = out
    return Lowered(new, n if reads else None, places)


def _joined(program) -> Circuit:
    """The program's circuits as one, on the program's qudits."""
    n, d = program._tableau_size()
    joined = Circuit(n, d)
    joined.operations = [op for circuit in program.circuits for op in circuit.operations]
    return joined


def _on(program, circuit, kind=None):
    """A program on another circuit of the same width, from the program's initial state."""
    from .program import Program
    new = (kind or Program)(circuit)
    new.initial_tableau = program.initial_tableau
    return new


def _frame_program(circuit: Lowered):
    """A program whose frame simulator keeps the ancilla of the reads clean. Only its frame simulator is used."""
    from .program import Program, _FrameShots, _FrameStream, _prepare_frame

    class _Reads(Program):
        _own_frames = True

        def _frame_shots(self, shots):
            ir, _, detector_info, noise_model = self._build_ir(self.circuits, shots, sample_noise=False,
                                                               num_qudits=self.circuits[0].num_qudits)
            plan = _prepare_frame(ir, len(ir) + 1, self.circuits[0].num_qudits, self.circuits[0].dimension, shots)
            # Z is random on every other qudit at the start, and after each M and RESET on it.
            random = ((plan.op == 14) | (plan.op == 16)) & (plan.qa == circuit.clean)
            plan.zf[random] = 0
            plan.z_live0[circuit.clean] = False
            plan.clean = circuit.clean
            stream = _FrameStream(plan, noise_model)
            return _FrameShots(stream, np.zeros(plan.num_records, dtype=np.int64)), detector_info

    return _Reads(circuit.circuit)


def run(program, method: str, args: tuple, kwargs: dict, made: dict):
    """
    A sampling method of a Program whose circuits have parts.

    Afterwards the program holds the reference shot as it does without parts. The Pauli products are
    read by the detector samplers. The measurement samplers leave them out, since they move no record.
    `made` keeps the circuits for a second try, see `_with_threads` of sdim.program.

    Raises:
        ValueError: For `simulate`, a start that is not a computational basis state, or
            reference="phase_space" with a circuit that reads a Pauli product.
    """
    if not made or not _observable_sums._same(program.circuits, made["state"]):
        made["state"] = _observable_sums._state(program.circuits)
        made["whole"] = _joined(program)
        made.pop("plain", None)
    whole = made["whole"]
    if method not in ("sample_detectors", "iter_detectors") and has_parts(whole, (SWEEP_ID,)):
        raise _non_clifford_gate_error(SWEEP, f"Program.{method}")
    if "plain" not in made:
        made["plain"] = lowered(whole, reads=False).circuit
    plain = _on(program, made["plain"])
    plain.__dict__["_runs_for_another"] = True
    reads = any(op.gate_id == OBSERVABLE_PART_ID and "pauli" in op.params for op in whole.operations)
    if not reads or method in ("sample_measurements", "iter_measurements"):
        out = getattr(plain, method)(*args, **kwargs)
    elif method == "simulate":
        raise ValueError("Program.simulate does not support LOGICAL_OBSERVABLE with a Pauli product. "
                         "sample_detectors reads it, and sample_measurements samples the records.")
    else:
        if not plain._starts_in_basis_state():
            raise ValueError("LOGICAL_OBSERVABLE with a Pauli product is read in the Pauli frame, which needs an "
                             "initial tableau that is a computational basis state.")
        if kwargs.get("method", "frame") == "dem":
            out = getattr(_on(program, whole), method)(*args, **kwargs)
            return out
        if kwargs.get("reference", "tableau") != "tableau":
            raise ValueError('reference="phase_space" does not support LOGICAL_OBSERVABLE with a Pauli product.')
        out = getattr(_frame_program(lowered(whole)), method)(*args, **kwargs)
        plain.sample_measurements(0)
    program.measurement_results = plain.measurement_results
    program.stabilizer_tableau = plain.stabilizer_tableau
    return out


__all__ = ["Lowered", "has_parts", "lowered", "part_params", "refuse_parts", "run"]
