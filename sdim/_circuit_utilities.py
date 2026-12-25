"""
Questions about a Circuit that need no simulation: its layers and depth, whether it is unitary, its
operations and its Paulis as arrays, and a rewriting of its gates into H, P, CNOT and Paulis.

The names are not public yet, see docs/proposals/circuit-utilities.md.

Operation i is circuit.operations[i].  A circuit held in its arrays is read from them, so no
CircuitInstruction is made, and REPEAT blocks in the arrays are read written out.  Every function
takes time linear in the number of operations (expand_to_generators in that of its result).
"""

from __future__ import annotations

import copy
from typing import NamedTuple

import numpy as np

from . import _backend
from ._observable_sums import carry
from .circuit import _ROW_TYPE, Circuit, operations_of
from .gatedata import _is_prime_dimension, parse_pauli_product
from ._signals import whole_tuple

(_I, _X, _X_INV, _Z, _Z_INV, _H, _H_INV, _P, _P_INV, _CNOT, _CNOT_INV, _CZ, _CZ_INV, _SWAP,
 _M, _M_X, _RESET, _N1, _N2, _DETECTOR, _OBSERVABLE, _TICK, _MUL) = range(23)
_CCZ, _TPP, _TPP_INV, _SPP, _SPP_INV, _FEEDBACK = 27, 29, 30, 31, 32, 33
_SWEEP = 39
_GATE_IDS = 41

_NOISE = (_N1, _N2)
# Annotations, which act on no qudit.  I_ERROR and II_ERROR (37, 38) are noise that does nothing.
_ANNOTATIONS = (_DETECTOR, _OBSERVABLE, _TICK, 34, 35, 36, 37, 38, 40)
# Gates whose qudits are in their params, so their rows have no operand.
_PARAM_QUDITS = (_CCZ, _TPP, _TPP_INV, _SPP, _SPP_INV)
_NOT_UNITARY = (_M, _M_X, _RESET, _N1, _N2, _FEEDBACK, _SWEEP)


class OpsArrays(NamedTuple):
    """
    One entry per operation, all int64.

    gate is the gate id (circuit.gate_data.get_gate_name gives the name).  qudit and target are -1
    where the operation has none: annotations, and CCZ, TPP and SPP, whose qudits are in their
    params.  scalar is the scalar of a MUL mod q and 0 for every other gate.
    """
    gate: np.ndarray
    qudit: np.ndarray
    target: np.ndarray
    scalar: np.ndarray


class PauliArrays(NamedTuple):
    """
    The Pauli gates and the noise of a circuit as exponents of X and Z.

    Attributes:
        gate_op (np.ndarray): The operation index of each gate I, X, X_INV, Z or Z_INV.
        gate_qudit (np.ndarray): Its qudit.
        gate_exponents (np.ndarray): Shape (gates, 2), the (x, z) of X^x Z^z in [0, q).
        noise_op (np.ndarray): The operation index of each N1 and N2.
        noise_qudits (np.ndarray): Shape (noise, 2), its qudits, the second -1 for N1.
        noise_channel (np.ndarray): Its entry of `channels`.
        channels (list): Pairs (exponents, probabilities).  exponents has shape (terms, 4), the
            (x, z) of the first qudit and then of the second, and probabilities shape (terms,).  An
            exponent -1 stands for each of 1 to q - 1 with an equal share of the term's probability
            (at q = 2 it is written 1).  The rest of the probability is the identity.
    """
    gate_op: np.ndarray
    gate_qudit: np.ndarray
    gate_exponents: np.ndarray
    noise_op: np.ndarray
    noise_qudits: np.ndarray
    noise_channel: np.ndarray
    channels: list


class _Rows(NamedTuple):
    """The operations row by row, a row being consecutive operations of one gate."""
    ends: np.ndarray
    gates: np.ndarray
    kinds: np.ndarray       # 1: the operations have a qudit, 2: and a target
    params: object          # indexed by row
    qudits: np.ndarray      # per operation, 0 where there is none
    targets: np.ndarray


def _rows(circuit) -> _Rows:
    operations = operations_of(circuit)
    if _backend.is_store(operations):
        arrays = operations.block_arrays(sums=False)
        if arrays is not None:
            ends, gates, kinds, params, _, qudits, targets, _ = arrays
            return _Rows(ends, gates, kinds, params, qudits, targets)
    operations = circuit.operations
    size = len(operations)
    gates = np.fromiter((op.gate_id for op in operations), np.int64, size)
    kinds = np.fromiter(((op.qudit_index is not None) | (op.target_index is not None) << 1 for op in operations),
                        np.int64, size)
    qudits = np.fromiter((op.qudit_index or 0 for op in operations), np.int64, size)
    targets = np.fromiter((op.target_index or 0 for op in operations), np.int64, size)
    return _Rows(np.arange(1, size + 1, dtype=np.int64), gates, kinds, [op.params for op in operations],
                 qudits, targets)


def _sizes(rows: _Rows) -> np.ndarray:
    return np.diff(rows.ends, prepend=np.int64(0))


def _rows_of(rows: _Rows, *gates) -> np.ndarray:
    """The rows with one of these gates."""
    return np.flatnonzero(np.isin(rows.gates, gates))


def _operations_of_rows(rows: _Rows, chosen: np.ndarray):
    """(operation indices, row of each) of the chosen rows, in order."""
    sizes = _sizes(rows)[chosen]
    row = np.repeat(chosen, sizes)
    ops = np.repeat(rows.ends[chosen] - np.cumsum(sizes), sizes) + np.arange(len(row))
    return ops, row


def _mul_scalar(params, q: int) -> int:
    value = (params or {}).get("a", (params or {}).get("scalar"))
    return int(value) % q


def ops_array(circuit: Circuit) -> OpsArrays:
    """
    The operations of a circuit as arrays.

    Args:
        circuit (Circuit): Any circuit.

    Returns:
        OpsArrays: gate, qudit, target and scalar, one entry per operation.
    """
    rows = _rows(circuit)
    sizes = _sizes(rows)
    kinds = np.repeat(rows.kinds, sizes)
    qudit = np.where(kinds & 1, rows.qudits, -1)
    target = np.where(kinds & 2, rows.targets, -1)
    scalar = np.zeros(len(rows.gates), dtype=np.int64)
    for row in _rows_of(rows, _MUL).tolist():
        scalar[row] = _mul_scalar(rows.params[row], circuit.dimension)
    return OpsArrays(np.repeat(rows.gates, sizes), qudit, target, np.repeat(scalar, sizes))


def _stored_rows(circuit):
    """
    (rows, qudits, targets) of a circuit held in arrays, its loops not written out, else None.  rows
    has the fields of sdim.circuit._ROW_TYPE: a loop row has the gate -1, its repetitions in "param"
    and the number of rows of its body, which follow it, in "body".  No params are made.
    """
    operations = operations_of(circuit)
    if not _backend.is_store(operations):
        return None
    view = operations.folded_store()
    if view.odd or view.open_loops:
        return None
    rows = np.frombuffer(view.rows, dtype=_ROW_TYPE)
    size = int(rows["end"][-1]) if len(rows) else 0
    # Copies of the operands, so that the circuit can grow while they are read.
    return (rows, np.frombuffer(view.qudits[:8 * size], dtype=np.int64),
            np.frombuffer(view.targets[:8 * size], dtype=np.int64))


def is_unitary(circuit: Circuit) -> bool:
    """
    Whether the circuit is a unitary: no M, M_X, RESET, N1, N2, FEEDBACK or SWEEP.

    Annotations and I_ERROR, which do nothing to the state, are allowed.
    """
    operations = operations_of(circuit)
    if _backend.is_store(operations):
        if operations.folded or operations.odd or operations.pending:
            return not operations.runs_gate(_NOT_UNITARY)
        rows = np.frombuffer(bytes(operations.rows), dtype=_ROW_TYPE)
        return not np.isin(rows["gate"], _NOT_UNITARY).any()
    return not any(op.gate_id in _NOT_UNITARY for op in operations)


def _param_qudits(gate: int, params, q: int) -> list:
    if gate == _CCZ:
        return list(params["qudits"])
    return [factor[0] for factor in parse_pauli_product(params["pauli"], q).factors]


def _check_qudits(qudits, targets, kinds, ends, n: int) -> None:
    """kinds and ends row by row, qudits and targets per operation."""
    for operands, bit in ((qudits, 1), (targets, 2)):
        if len(operands) and (operands.min() < 0 or operands.max() >= n):
            used = np.repeat(kinds & bit, np.diff(ends, prepend=np.int64(0))) != 0
            bad = used & ((operands < 0) | (operands >= n))
            if bad.any():
                i = int(np.argmax(bad))
                raise ValueError(f"Operation {i} acts on qudit {int(operands[i])}, which a circuit of {n} "
                                 "qudits does not have.")


def _gate_flags(noise: bool, kernel) -> np.ndarray:
    flags = np.zeros(_GATE_IDS, dtype=np.int64)
    flags[list(_ANNOTATIONS)] = kernel.SKIP
    if not noise:
        flags[list(_NOISE)] = kernel.SKIP
    flags[[_M, _M_X]] = kernel.MEASURE
    return flags


def _stored_depth(rows, qudits, targets, n: int, noise: bool):
    """
    The depth from the stored arrays, or None where a row needs the circuit written out.

    One round of a loop maps the first free layers of its qudits by sums and maxima.  The two-qudit
    gates split the qudits into connected parts, which do not affect each other.  Within a part the
    layers, taken from the largest of the part, come back after some number c of rounds, and from
    then on every c rounds add the same amount.  So the rest of the rounds is added in one step.
    """
    from . import _circuit_utilities_kernel as kernel

    gates, ends = rows["gate"].astype(np.int64), rows["end"].astype(np.int64)
    if np.isin(gates, (*_PARAM_QUDITS, _FEEDBACK)).any():
        return None
    kinds = rows["kind"].astype(np.int64) & 3
    loop = gates < 0
    kinds[loop] = 0
    _check_qudits(qudits, targets, kinds, ends, n)
    # Without FEEDBACK nothing reads the layers of the records.
    flags = np.where(loop, kernel.SKIP, _gate_flags(noise, kernel)[np.where(loop, 0, gates)] & kernel.SKIP)
    front = np.zeros(n, dtype=np.int64)
    empty = np.zeros(0, dtype=np.int64)
    loops = np.flatnonzero(loop)
    repetitions, bodies = rows["param"], rows["body"]

    def run(start, stop):
        while start < stop:
            k = np.searchsorted(loops, start)
            at = int(loops[k]) if k < len(loops) and loops[k] < stop else stop
            whole_tuple(kernel.schedule(ends, flags, kinds, qudits, targets, front, empty, empty, start, at, 0, 0))
            if at == stop:
                return
            first, start = at + 1, at + 1 + int(bodies[at])
            repeat(first, start, int(repetitions[at]))

    def repeat(first, stop, times):
        if not times:
            return
        parent = np.arange(n, dtype=np.int64)
        kernel.join_pairs(ends, flags, kinds, qudits, targets, parent, first, stop)
        kernel.roots(parent)
        low = int(ends[first - 1]) if first else 0
        used = flags[first:stop] & kernel.SKIP == 0
        sizes = np.diff(ends[first:stop], prepend=low)
        touched = np.zeros(n, dtype=bool)
        for operands, bit in ((qudits, 1), (targets, 2)):
            touched[operands[low:int(ends[stop - 1]) if stop else 0][np.repeat(used & (kinds[first:stop] & bit != 0),
                                                                              sizes)]] = True
        touched = np.flatnonzero(touched)
        if len(touched):
            rounds(first, stop, times, touched, parent[touched])

    def rounds(first, stop, times, touched, root):
        # Entry k of the arrays below is qudit touched[k].  `part` numbers its connected part, and
        # the arrays over parts have one entry each.
        parts, part = np.unique(root, return_inverse=True)
        lead = np.searchsorted(touched, parts)[part]
        count = len(parts)
        due = np.full(count, -1, dtype=np.int64)     # the round at which the part's end is known
        jumps = np.zeros(len(touched), dtype=np.int64)
        gain = np.zeros(len(touched), dtype=np.int64)
        final = np.zeros(len(touched), dtype=np.int64)
        done = np.zeros(count, dtype=bool)
        saved, saved_top, saved_at = None, None, 0
        for now in range(1, times + 1):
            before = front[touched]
            run(first, stop)
            after = front[touched]
            if (due < 0).any():
                # One amount for the whole part: the same in every later round.
                step = after - before
                uneven = np.zeros(count, dtype=bool)
                uneven[part[step != step[lead]]] = True
                top = np.zeros(count, dtype=np.int64)
                np.maximum.at(top, part, after)
                relative = after - top[part]
                # Or the layers from the top of the part are those of a saved round.
                came_back = np.zeros(count, dtype=bool)
                period = np.ones(count, dtype=np.int64)
                amount = np.zeros(len(touched), dtype=np.int64)
                if saved is not None:
                    came_back[:] = True
                    came_back[part[relative != saved]] = False
                    period[came_back] = now - saved_at
                    amount = (top - saved_top)[part]
                period[~uneven] = 1
                amount = np.where(uneven[part], amount, step)
                new = (due < 0) & (~uneven | came_back)
                members = new[part]
                left = times - now
                due[new] = now + left % period[new]
                jumps[members] = left // period[part[members]]
                gain[members] = amount[members]
                # Brent: the saved round moves to each power of two, so every period is met.
                if now & (now - 1) == 0:
                    saved, saved_top, saved_at = relative, top, now
            ending = due == now
            if ending.any():
                members = ending[part]
                if np.any(after[members] + jumps[members] * gain[members].astype(float) >= 2.0 ** 62):
                    raise OverflowError("the depth does not fit in int64")
                final[members] = after[members] + jumps[members] * gain[members]
                done[ending] = True
                if done.all():
                    break
        front[touched] = np.where(done[part], final, front[touched])

    run(0, len(rows))
    return int(front.max())


def _schedule(circuit: Circuit, noise: bool, keep: bool):
    """(layer of each operation or an empty array, depth)."""
    from . import _circuit_utilities_kernel as kernel

    n, q = circuit.num_qudits, circuit.dimension
    if not keep:
        stored = _stored_rows(circuit)
        if stored is not None:
            found = _stored_depth(*stored, n, noise)
            if found is not None:
                return None, found
    rows = _rows(circuit)
    count = len(rows.qudits)
    _check_qudits(rows.qudits, rows.targets, rows.kinds, rows.ends, n)
    flags = _gate_flags(noise, kernel)[rows.gates]
    measured = int(_sizes(rows)[flags == kernel.MEASURE].sum())
    front = np.zeros(n, dtype=np.int64)
    records = np.zeros(measured, dtype=np.int64)
    layer = np.zeros(count if keep else 0, dtype=np.int64)
    seen = depth = start = 0
    # The loop does the rows of plain gates.  The others are placed here, one by one.
    for row in [*_rows_of(rows, *_PARAM_QUDITS, _FEEDBACK).tolist(), len(rows.gates)]:
        seen, depth = whole_tuple(kernel.schedule(rows.ends, flags, rows.kinds, rows.qudits, rows.targets, front, layer,
                                                  records, start, row, seen, depth))
        start = row + 1
        if row == len(rows.gates):
            break
        gate, params = int(rows.gates[row]), rows.params[row]
        for i in range(int(rows.ends[row - 1]) if row else 0, int(rows.ends[row])):
            if gate == _FEEDBACK:
                qudits = [int(rows.qudits[i])]
                record = int(params["rec"])
                after = int(records[record + seen if record < 0 else record]) + 1
            else:
                qudits, after = _param_qudits(gate, params, q), 0
                if max(qudits) >= n or min(qudits) < 0:
                    raise ValueError(f"Operation {i} acts on qudits {qudits}, and the circuit has {n}.")
            at = max(after, int(front[qudits].max()))
            front[qudits] = at + 1
            if keep:
                layer[i] = at
            depth = max(depth, at + 1)
    return layer, int(depth)


def depth(circuit: Circuit, *, noise: bool = False) -> int:
    """
    The number of layers when each qudit is used at most once per layer and every operation is
    placed as early as it can be.

    Gates, measurements and resets count, I included.  A Pauli controlled by a record (FEEDBACK)
    comes after the layer of its measurement.  Annotations (TICK, DETECTOR, ...) neither count nor
    hold anything back.

    Args:
        circuit (Circuit): Any circuit.
        noise (bool): Count N1 and N2 as operations of their qudits.  Defaults to False.

    Returns:
        int: The depth.

    Raises:
        ValueError: If an operation names a qudit that the circuit does not have.
    """
    return _schedule(circuit, noise, False)[1]


def layers(circuit: Circuit, *, noise: bool = False) -> list:
    """
    The layers that `depth` counts.

    Args:
        circuit (Circuit): Any circuit.
        noise (bool): As for `depth`.

    Returns:
        list: One int64 array per layer, the indices of its operations in increasing order.  The
            operations left out (annotations, and noise when noise is False) are in none.
    """
    from . import _circuit_utilities_kernel as kernel

    layer, count = _schedule(circuit, noise, True)
    starts = np.zeros(count + 1, dtype=np.int64)
    order = np.zeros(int(np.count_nonzero(layer >= 0)), dtype=np.int64)
    kernel.group_layers(layer, starts, order)
    return [order[a:b] for a, b in zip(starts[:-1].tolist(), starts[1:].tolist())]


def _channel(gate: int, params: dict, q: int):
    """(exponents, probabilities) of an N1 or N2, as PauliArrays.channels has them."""
    two = gate == _N2
    table = params.get("pauli_probs")
    if table is not None:
        exponents = [[-1 if e == "*" else e for e in key] + [0, 0] * (not two) for key in table]
        probs = list(table.values())
    elif two and params.get("prob_dist") is not None:
        full = np.asarray(params["prob_dist"], dtype=np.float64)
        index = np.flatnonzero(full[1:]) + 1
        exponents = np.stack(np.unravel_index(index, (q, q, q, q)), axis=1)
        probs = full[index]
    else:
        prob = float(params["prob"])
        kind = "d" if two else params.get("noise_channel", params.get("channel", "d"))
        if kind == "d":
            # Uniform over the q**k - 1 non-identity Paulis, by which exponents are not 0.
            places = 4 if two else 2
            exponents, probs = [], []
            for support in range(1, 2 ** places):
                row = [-(support >> (places - 1 - j) & 1) for j in range(places)]
                exponents.append(row + [0, 0] * (not two))
                probs.append(prob * (q - 1) ** bin(support).count("1") / (q ** places - 1))
        else:
            exponents = [[-1, 0, 0, 0] if kind == "f" else [0, -1, 0, 0]]
            probs = [prob]
    exponents = np.array(exponents, dtype=np.int64).reshape(-1, 4)
    if q == 2:
        exponents = np.abs(exponents)
    return exponents, np.array(probs, dtype=np.float64)


def pauli_arrays(circuit: Circuit) -> PauliArrays:
    """
    The Pauli gates and the noise of a circuit as arrays of exponents.

    Args:
        circuit (Circuit): Any circuit.  Its other operations are left out.

    Returns:
        PauliArrays: The gates, the noise operations and the distinct noise channels.
    """
    rows, q = _rows(circuit), circuit.dimension
    ops, row = _operations_of_rows(rows, _rows_of(rows, _I, _X, _X_INV, _Z, _Z_INV))
    table = np.array([[0, 0], [1, 0], [q - 1, 0], [0, 1], [0, q - 1]], dtype=np.int64)
    gates = (ops, rows.qudits[ops], table[rows.gates[row]])

    chosen = _rows_of(rows, *_NOISE)
    channels, found, seen = [], {}, {}
    of_row = np.zeros(len(rows.gates), dtype=np.int64)
    for r in chosen.tolist():
        gate, params = int(rows.gates[r]), rows.params[r]
        # A table is known by its object, the other channels by their values.
        table = params.get("pauli_probs", params.get("prob_dist"))
        key = (gate, id(table)) if table is not None else (
            gate, params["prob"], params.get("noise_channel"), params.get("channel"))
        index = seen.get(key)
        if index is None:
            exponents, probs = _channel(gate, params, q)
            content = (exponents.tobytes(), probs.tobytes())
            index = found.get(content)
            if index is None:
                index = found[content] = len(channels)
                channels.append((exponents, probs))
            seen[key] = index
        of_row[r] = index
    ops, row = _operations_of_rows(rows, chosen)
    qudits = np.stack([rows.qudits[ops], np.where(rows.kinds[row] & 2, rows.targets[ops], -1)], axis=1)
    return PauliArrays(*gates, ops, qudits, of_row[row], channels)


# Rewriting into H, P, CNOT and Paulis.  A word is a list of steps (gate id, operands, count) in
# circuit order, the operands being positions among the qudits of the gate rewritten.

def _pauli_steps(at: int, x: int, z: int, q: int) -> list:
    """X^x Z^z, with the Paulis or their inverses, whichever are fewer."""
    steps = []
    for power, gate, inverse in ((z % q, _Z, _Z_INV), (x % q, _X, _X_INV)):
        if power:
            steps.append((gate, (at,), power) if 2 * power <= q else (inverse, (at,), q - power))
    return steps


def _image(word: list, x: int, z: int, q: int):
    """
    (phase, x', z') with C (X^x Z^z) C^dag = e^(i pi phase / q) X^x' Z^z' for a one-qudit word C of
    H, P and Paulis.
    """
    # P X P^dag = e^(i pi tau / q) X Z, by sdim's P gate at this q.
    tau = q * q + 1 if q == 2 or not _is_prime_dimension(q) else 0
    phase = 0
    for gate, _, count in word:
        if gate == _H:
            for _ in range(count % 4):
                phase -= 2 * x * z
                x, z = -z % q, x
        elif gate == _P:
            phase += count * (tau * x + x * (x - 1))
            z = (z + count * x) % q
        elif gate in (_Z, _Z_INV):
            phase += 2 * x * count * (1 if gate == _Z else -1)
        else:
            phase -= 2 * z * count * (1 if gate == _X else -1)
    return phase % (2 * q), x % q, z % q


def _mul_word(a: int, q: int) -> list:
    """MUL(a), |k> -> |a k>, up to a global phase."""
    if a == 1:
        return []
    if a == q - 1:
        return [(_H, (0,), 2)]
    inverse = pow(a, -1, q)
    word = [(_P, (0,), a), (_H, (0,), 1), (_P, (0,), inverse), (_H, (0,), 1), (_P, (0,), a), (_H, (0,), 1)]
    # The word is MUL(a) times a Pauli, which the images of X and Z give.
    first, x, z = _image(word, 1, 0, q)
    assert (x, z) == (a, 0)
    second, x, z = _image(word, 0, 1, q)
    assert (x, z) == (0, inverse)
    return word + _pauli_steps(0, second // 2 * a, -(first // 2) * inverse, q)


def _p_inverse(at: int, q: int) -> list:
    steps = [(_P, (at,), q - 1)]
    if q % 2 == 0:
        steps += _pauli_steps(at, 0, q // 2, q)
    return steps


def _inverse_word(word: list, q: int) -> list:
    """The inverse of a word of H, P, CNOT and Paulis."""
    made = []
    for gate, at, count in reversed(word):
        if gate == _H:
            made.append((_H, at, 3 * count % 4))
        elif gate == _P:
            for step in _p_inverse(at[0], q):
                made.append((step[0], step[1], step[2] * count))
        else:
            made.append(({_X: _X_INV, _X_INV: _X, _Z: _Z_INV, _Z_INV: _Z}[gate], at, count))
    return made


def _on(word: list, at: int) -> list:
    return [(gate, (at,), count) for gate, _, count in word]


def _cnot_inverse(control: int, target: int, q: int) -> list:
    if q == 2:
        return [(_CNOT, (control, target), 1)]
    return [(_H, (target,), 2), (_CNOT, (control, target), 1), (_H, (target,), 2)]


def _spp_word(gate: int, factors: tuple, negated: bool, q: int) -> list:
    """SPP or SPP_INV about s W(u), on the positions of its factors."""
    basis = []
    for at, (_, x, z) in enumerate(factors):
        # A word C with C W(x, z) C^dag a multiple of Z.
        if x == 0:
            word = _mul_word(z, q)
        else:
            word = [(_P, (0,), -z * pow(x, -1, q) % q), (_H, (0,), 1)] + _mul_word(x, q)
        phase, image_x, image_z = _image(word, x, z, q)
        assert (image_x, image_z) == (0, 1 % q)
        # W = e^(i pi w / q) X^x Z^z, and X^m takes the phase e^(2 pi i m / q) off Z.
        phase += x * z if q == 2 else x * z * (q + 1)
        if negated and at == 0:
            phase += q
        assert phase % 2 == 0
        basis += _on(word + _pauli_steps(0, phase // 2, 0, q), at)
    last = len(factors) - 1
    into = [(_CNOT, (at, last), 1) for at in range(last)]
    out = [step for at in range(last) for step in _cnot_inverse(at, last, q)]
    middle = [(_P, (last,), 1)] if gate == _SPP else _p_inverse(last, q)
    return basis + into + middle + out + _inverse_word(basis, q)


def _gate_word(gate: int, params, q: int):
    """The word of a gate, or None for one that is kept as it is."""
    two = q == 2
    if gate == _H_INV:
        return [(_H, (0,), 3)]
    if gate == _P_INV:
        return _p_inverse(0, q)
    if gate == _CNOT_INV:
        return _cnot_inverse(0, 1, q)
    if gate in (_CZ, _CZ_INV):
        before, after = (3, 1) if gate == _CZ else (1, 3)
        return [(_H, (1,), before), (_CNOT, (0, 1), 1), (_H, (1,), after)]
    if gate == _SWAP:
        negate = [] if two else [(_H, (0,), 2)]
        return ([(_CNOT, (0, 1), 1), *negate, (_CNOT, (1, 0), 1), *negate, (_CNOT, (0, 1), 1), *negate])
    if gate == _MUL:
        return _mul_word(_mul_scalar(params, q), q)
    return None


def _blocks(circuit):
    """(qudits, targets, gate id, kind, params, upper-case name, table name) of each row."""
    operations = operations_of(circuit)
    if _backend.is_store(operations):
        for block in operations._tuples(0, operations.count()):
            yield (*block[:5], *block[6:])
        return
    for op in operations:
        yield ([op.qudit_index] if op.qudit_index is not None else (None,),
               None if op.target_index is None else [op.target_index], op.gate_id,
               (op.qudit_index is not None) | (op.target_index is not None) << 1, op.params or {},
               op.gate_name, op.name)


def _own(params: dict, copies: dict) -> dict:
    """The params of a kept row, with their own tables.  `copies` copies each table once."""
    return {key: value if isinstance(value, (str, int, float)) else copy.deepcopy(value, copies)
            for key, value in params.items()}


def expand_to_generators(circuit: Circuit, *, max_operations: int = 10 ** 7) -> Circuit:
    """
    The circuit with its gates written in H, P, CNOT and the Paulis I, X, X_INV, Z and Z_INV.

    The unitary of the result is that of `circuit` up to a global phase, with P and every other gate
    as sdim defines them at this q.  H_INV, P_INV, CNOT_INV, CZ, CZ_INV, SWAP, MUL, SPP and SPP_INV
    are rewritten.  Measurements, resets, noise, annotations, FEEDBACK and SWEEP stay as they are
    and where they are, so the records keep their numbers.  Every gate written for a rewritten one
    has its tag.

    REPEAT blocks come out unrolled, so time and memory grow with the number of rounds, and
    max_operations does not count the operations that are kept as they are.

    The words have a fixed length except for powers of P and of Paulis, which grow with q: P_INV is
    q - 1 copies of P, and MUL(a) holds up to about 3 q of them.

    Args:
        circuit (Circuit): A circuit without T, CS, CCZ, CH or TPP.
        max_operations (int): The most operations that the rewritten gates may take.

    Returns:
        Circuit: A new circuit.

    Raises:
        ValueError: For a gate that is not Clifford, or a result above max_operations.
    """
    q, n = circuit.dimension, circuit.num_qudits
    made, copies = Circuit(n, q), {}
    store, gate_data = made.__dict__["operations"], made.gate_data
    names = {gate: gate_data.get_gate_name(gate) for gate in (_X, _X_INV, _Z, _Z_INV, _H, _P, _CNOT)}
    words, total, observables = {}, 0, False
    for controls, targets, gate, kind, params, gate_name, name in _blocks(circuit):
        observables |= gate == _OBSERVABLE
        if gate in (23, 24, 25, 26, _CCZ, 28, _TPP, _TPP_INV):
            raise ValueError(f"{name} is not a Clifford gate, so it has no rewriting into H, P, CNOT and Paulis.")
        if gate in (_SPP, _SPP_INV):
            product = parse_pauli_product(params["pauli"], q, n)
            word = _spp_word(gate, product.factors, product.negated, q)
            groups = [tuple(factor[0] for factor in product.factors)] * len(controls)
        else:
            key = (gate, _mul_scalar(params, q) if gate == _MUL else 0)
            word = words[key] if key in words else words.setdefault(key, _gate_word(gate, params, q))
            if word is None:
                store.append((list(controls) if kind & 1 else controls, None if targets is None else list(targets),
                              gate, kind, _own(params, copies), gate_data, gate_name, name))
                continue
            groups = [*zip(controls, targets)] if kind & 2 else [(c,) for c in controls]
        tag = {"tag": params["tag"]} if "tag" in params else {}
        total += len(groups) * sum(step[2] for step in word)
        if total > max_operations:
            raise ValueError(f"The rewritten gates take more than max_operations = {max_operations} operations. "
                             f"Powers of P and of Paulis grow with q = {q}.")
        # Gates on separate qudits can go side by side: then each step is one call.
        apart = gate not in (_SPP, _SPP_INV) and len({qudit for group in groups for qudit in group}) == sum(
            map(len, groups))
        for part in [groups] if apart else [[group] for group in groups]:
            for step, at, count in word:
                if not count:
                    continue
                first = [group[at[0]] for group in part] * count
                second = [group[at[1]] for group in part] * count if len(at) == 2 else None
                store.append((first, second, step, 1 if second is None else 3, dict(tag), gate_data, names[step],
                              names[step]))
    if observables:
        carry(circuit.copy(), made)     # a copy, since reading its instructions would change how a circuit is stored
    return made
