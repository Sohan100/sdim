"""The active width of `sdim._magic_order`: its laws, its searches and its reduction, against direct computations."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

from sdim import Circuit
from sdim import _magic_order as order
from sdim.magic import MagicCircuitError, analyze, model
from sdim.stim_io import from_stim, read_stim

ROOT = Path(__file__).resolve().parent.parent
FILES = ROOT / "tests" / "testdata" / "xtim" / "xdem"


def _standard_form(half: int, q: int) -> np.ndarray:
    eye, zero = np.eye(half, dtype=np.int64), np.zeros((half, half), dtype=np.int64)
    return np.block([[zero, eye], [-eye, zero]]) % q


def _random_problem(rng, q: int, half: int, rotations: int, outputs: int, fixed: int) -> order.Rotations:
    """Random axes, commuting outputs, and a first state with `fixed` independent stabilizers."""
    form = _standard_form(half, q)

    def commuting(count):
        rows = np.zeros((0, 2 * half), dtype=np.int64)
        while len(rows) < count:
            v = rng.integers(q, size=2 * half)
            if v.any() and not (rows @ form @ v % q).any():
                rows = np.vstack([rows, v])
        return rows

    start = np.zeros((0, 2 * half), dtype=np.int64)
    while len(start) < fixed:
        v = rng.integers(q, size=2 * half)
        if not (start @ form @ v % q).any():
            start = order._reduce(np.vstack([start, v]), q)[0]
    axes = rng.integers(q, size=(rotations, 2 * half))
    axes[~axes.any(axis=1), 0] = 1
    return order.Rotations(q, form, axes, commuting(outputs), start)


def _projectors(v, q: int) -> np.ndarray:
    """The q eigenprojectors of the Weyl operator of v = (x, z)."""
    half = len(v) // 2
    w = np.exp(2j * np.pi / q)
    op = np.eye(1)
    for x, z in zip(v[:half], v[half:]):
        shift = np.roll(np.eye(q), int(x), axis=0)
        clock = np.diag(w ** (np.arange(q) * int(z) % q))
        # The phase makes the q-th power of the operator the identity.
        phase = 1j ** (int(x) * int(z)) if q == 2 else w ** (int(x) * int(z) * (q + 1) // 2 % q)
        op = np.kron(op, phase * shift @ clock)
    powers = [np.linalg.matrix_power(op, k) for k in range(q)]
    assert np.allclose(powers[-1] @ op, np.eye(len(op)))
    return np.array([sum(w ** (-j * k) * powers[k] for k in range(q)) / q for j in range(q)])


def _rotation(v, q: int) -> np.ndarray:
    phases = np.exp(2j * np.pi * np.array([0, 1 / 8] if q == 2 else [j**3 / (9 if q == 3 else q) for j in range(q)]))
    return np.tensordot(phases, _projectors(v, q), axes=1)


def _law(rho, outputs, q: int) -> np.ndarray:
    found = []
    parts = [_projectors(v, q) for v in outputs]
    for values in itertools.product(range(q), repeat=len(outputs)):
        m = rho
        for part, j in zip(parts, values):
            m = part[j] @ m
        found.append(np.trace(m).real)
    return np.array(found)


class _Traced(order._State):
    """A state that also carries the density matrix and one pure branch of it."""

    def carry(self, rng, lift, rho):
        self.rng, self.lift, self.rho = rng, lift, rho
        self.branch = None

    def rotate(self, i):
        super().rotate(i)
        u = _rotation(self.lift(self.p.axes[i]), self.p.q)
        self.rho = u @ self.rho @ u.conj().T
        self.branch = u @ self.branch

    def _add(self, v, bigger):
        super()._add(v, bigger)
        parts = _projectors(self.lift(v), self.p.q)
        self.rho = sum(p @ self.rho @ p for p in parts)
        weights = np.array([np.linalg.norm(p @ self.branch) ** 2 for p in parts])
        k = self.rng.choice(self.p.q, p=weights / weights.sum())
        self.branch = parts[k] @ self.branch / np.sqrt(weights[k])

    def check(self):
        for v in self.group:
            weights = [np.linalg.norm(p @ self.branch) for p in _projectors(self.lift(v), self.p.q)]
            assert np.isclose(max(weights), 1), "the state is not a stabilizer state of its group"


def _lift(problem, half: int):
    """The rows of `pure(problem)` as (x, z): the first 2 half digits are standard, the rest have a form of their own."""
    twin = problem.form[2 * half:, 2 * half:]
    # <e_i, e_j> = x_i z_j - z_i x_j with x the unit vectors.
    z = np.triu(twin, 1).T
    return lambda v: np.concatenate([v[:half], v[2 * half:], v[half:2 * half], v[2 * half:] @ z % problem.q])


@pytest.mark.parametrize("q,half,fixed", [(2, 3, 3), (2, 3, 1), (2, 2, 0), (3, 2, 2), (3, 2, 1), (5, 2, 2), (5, 1, 0)])
def test_reordering_keeps_the_law_and_the_group_is_right(q, half, fixed):
    # The joint law of the outputs with every rotation in circuit order and no early measurement, against the
    # order of the search with its early measurements. The width counts what the group leaves, so the group is
    # compared with the state after every step.
    rng = np.random.default_rng(100 * q + 10 * half + fixed)
    for _ in range(12):
        p = _random_problem(rng, q, half, rotations=6, outputs=min(half, 2), fixed=fixed)
        _, found = order.search_order(p, tries=3)
        whole = order.pure(p)
        assert len(whole.start) == whole.half
        lift = _lift(whole, half)
        size = q ** (len(lift(whole.axes[0])) // 2)
        rho = np.eye(size, dtype=complex)
        for v in whole.start:
            rho = _projectors(lift(v), q)[0] @ rho
        rho /= np.trace(rho).real
        # The first state restricted to the qudits of the problem has the given stabilizers and no others.
        inner = rho.reshape((q**half, size // q**half) * 2).trace(axis1=1, axis2=3)
        assert np.isclose(np.trace(inner @ inner).real, q ** float(fixed - half))
        assert all(np.isclose(max(_law(inner, [v], q)), 1) for v in p.start)
        plain = rho
        for v in whole.axes:
            u = _rotation(lift(v), q)
            plain = u @ plain @ u.conj().T
        state = _Traced(p)
        state.carry(rng, lift, rho)
        branch = rho @ (rng.normal(size=size) + 1j * rng.normal(size=size))
        state.branch = branch / np.linalg.norm(branch)
        state.check()
        for i in found:
            state.rotate(i)
            state.check()
            state._forget()
            state.check()
        outputs = [lift(v) for v in whole.outputs]
        np.testing.assert_allclose(_law(state.rho, outputs, q), _law(plain, outputs, q), atol=1e-10)


def _legal_orders(p):
    clash = p.axes @ p.form @ p.axes.T % p.q != 0
    for perm in itertools.permutations(range(len(p.axes))):
        place = np.argsort(perm)
        if all(place[i] < place[j] for i, j in itertools.combinations(perm, 2) if i < j and clash[i, j]) and all(
                place[i] < place[j] for i, j in itertools.combinations(range(len(perm)), 2) if clash[i, j]):
            yield perm


@pytest.mark.parametrize("q", [2, 3, 7])
def test_the_exact_search_equals_all_orders(q):
    rng = np.random.default_rng(q)
    widths = set()
    for k in range(12):
        p = _random_problem(rng, q, half=4, rotations=1 + k % 5, outputs=2, fixed=4)
        # Mostly commuting axes, so that there are orders to choose from.
        p.axes[:, 4:] *= rng.random((1 + k % 5, 4)) < (0.05, 0.2, 0.5)[k % 3]
        p.axes[~p.axes.any(axis=1), 0] = 1
        best = min(order.width_of(p, perm) for perm in _legal_orders(p))
        assert order.optimal_width(p) == best
        found = order.search_order(p, tries=4)
        assert best <= found[0]
        assert order.width_of(p, found[1]) <= found[0]
        assert order.lower_bound(p, parts=3, size=4) <= best
        widths.add(best)
    assert len(widths) > 1


def _smallest_width(p) -> int:
    """The smallest peak width over all orders and all measurements that keep the law, by a search over all states."""
    p, q = order.pure(p), p.q
    w = p.form
    vectors = np.array(list(itertools.product(range(q), repeat=len(w))))[1:]
    clash = p.axes @ w @ p.axes.T % q != 0

    def without(group, v):
        """The part of the group that commutes with v."""
        return order._reduce(order._dot(order._kernel((group @ w @ v % q)[None], q), group, q), q)[0]

    for limit in range(p.half + 1):
        start = tuple(range(len(p.axes))), order._reduce(p.start, q)[0]
        stack, seen = [start], set()
        while stack:
            left, group = stack.pop()
            if not left:
                return limit
            after = []
            for i in left:
                if not any(clash[i, j] for j in left if j < i):
                    after.append((tuple(j for j in left if j != i), without(group, p.axes[i])))
            later = np.vstack([p.axes[list(left)], p.outputs])
            for m in vectors[~(later @ w @ vectors.T % q).any(axis=0)]:
                after.append((left, order._reduce(np.vstack([without(group, m), m]), q)[0]))
            for state in after:
                key = state[0], state[1].tobytes()
                if p.half - len(state[1]) <= limit and key not in seen:
                    seen.add(key)
                    stack.append(state)
    raise AssertionError


@pytest.mark.parametrize("q,half,fixed,count", [(2, 2, 2, 30), (2, 3, 3, 20), (2, 2, 1, 20), (2, 1, 0, 8), (3, 2, 2, 8),
                                                (5, 1, 1, 12)])
def test_the_exact_search_equals_all_orders_and_all_measurements(q, half, fixed, count):
    rng = np.random.default_rng(7 * q + half + fixed)
    for k in range(count):
        p = _random_problem(rng, q, half, rotations=2 + k % 4, outputs=1 + k % half, fixed=fixed)
        if k % 2:
            p.axes[:, half:] *= rng.random((len(p.axes), half)) < 0.3
            p.axes[~p.axes.any(axis=1), 0] = 1
        assert order.optimal_width(p) == _smallest_width(p)


def test_a_measurement_that_replaces_a_stabilizer_saves_a_qudit():
    # Two qubits in |0>, a T gate about X on each, and nothing reads them. The parity XX can be measured first,
    # and then both T gates are about one axis.
    form = _standard_form(3, 2)
    axes = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]])
    outputs = np.array([[1, 0, 0, 0, 0, 0]])
    p = order.Rotations(2, form, axes, outputs, np.eye(6, dtype=np.int64)[3:])
    assert order.optimal_width(p) == _smallest_width(p) == 0


@pytest.mark.parametrize("q", [2, 3])
def test_fewer_rotations_never_need_a_larger_width(q):
    # The lower bound rests on this.
    rng = np.random.default_rng(q)
    smaller = 0
    for k in range(60):
        p = _random_problem(rng, q, 3, rotations=7, outputs=2, fixed=k % 4)
        if k % 3:
            p.axes[:, 3:] *= rng.random((7, 3)) < 0.3
            p.axes[~p.axes.any(axis=1), 0] = 1
        part = order.part_of(p, rng.choice(7, 3 + k % 4, replace=False).tolist())
        assert order.optimal_width(part) <= order.optimal_width(p)
        smaller += order.optimal_width(part) < order.optimal_width(p)
    assert smaller


def test_an_order_that_swaps_clashing_rotations_is_refused():
    p = order.Rotations(3, _standard_form(1, 3), np.array([[1, 0], [0, 1]]), np.zeros((0, 2), dtype=np.int64),
                        np.array([[0, 1]]))
    assert order.width_of(p, [0, 1]) == 1
    with pytest.raises(ValueError, match="does not commute"):
        order.width_of(p, [1, 0])
    with pytest.raises(ValueError, match="leaves out"):
        order.width_of(p, [0])


def _random_circuit(rng, q: int, n: int = 3, gates: int = 40):
    circuit = Circuit(n, q)
    ops, records = [], 0
    for _ in range(gates):
        a, b = rng.choice(n, 2, replace=False).tolist()
        name = rng.choice(["H", "P", "CNOT", "CZ", "T", "M", "RESET"], p=[0.25, 0.15, 0.2, 0.1, 0.15, 0.1, 0.05])
        circuit.add_gate(str(name), a, b) if name in ("CNOT", "CZ") else circuit.add_gate(str(name), a)
        ops.append((str(name), a, b))
        if name == "M":
            circuit.add_gate("DETECTOR", expr="rec[-1]")
            records += 1
    for a in range(n):
        circuit.add_gate("M", a)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
        ops.append(("M", a, 0))
    return circuit, ops


def _direct(ops, q: int, n: int):
    """The reduced problem from explicit Pauli vectors, every record and reset on a qudit of its own."""
    size = n + sum(name in ("M", "RESET") for name, _, _ in ops)
    x, z = np.zeros((0, size), dtype=np.int64), np.zeros((0, size), dtype=np.int64)
    where, fresh, outputs, axes = list(range(n)), n, [], []
    for name, a, b in ops:
        a, b = where[a], where[b]
        if name == "H":
            x[:, a], z[:, a] = -z[:, a] % q, x[:, a].copy()
        elif name == "P":
            z[:, a] = (z[:, a] + x[:, a]) % q
        elif name == "CNOT":
            x[:, b], z[:, a] = (x[:, b] + x[:, a]) % q, (z[:, a] - z[:, b]) % q
        elif name == "CZ":
            z[:, a], z[:, b] = (z[:, a] + x[:, b]) % q, (z[:, b] + x[:, a]) % q
        elif name == "T":
            axes.append(len(x))
            x = np.vstack([x, np.zeros(size, dtype=np.int64)])
            z = np.vstack([z, np.eye(size, dtype=np.int64)[a]])
        else:
            if name == "M":
                # A CNOT onto the qudit of the record.
                x[:, fresh], z[:, a] = (x[:, fresh] + x[:, a]) % q, (z[:, a] - z[:, fresh]) % q
                outputs.append(fresh)
            else:
                where[where.index(a)] = fresh
            fresh += 1
    out = np.eye(size, dtype=np.int64)[outputs]
    x, z = np.vstack([x, 0 * out]), np.vstack([z, out])
    return order._dot(x, z.T, q) - order._dot(z, x.T, q), len(axes)


@pytest.mark.parametrize("q", [2, 3, 5, 7, 65537, 2147483629])
def test_the_reduction_equals_explicit_paulis(q):
    rng = np.random.default_rng(q % 1000)
    for _ in range(8):
        circuit, ops = _random_circuit(rng, q)
        p = order.rotations_of(circuit)
        commutators, m = _direct(ops, q, 3)
        assert len(p.axes) == m
        rows = np.vstack([p.axes, p.outputs])
        found = order._dot(order._dot(rows, p.form, q), rows.T, q)
        assert (found == commutators % q).all() or (found == -commutators % q).all()
        # The stabilizers of the first state commute, and no more than half of W fits.
        assert not order._dot(order._dot(p.start, p.form, q), p.start.T, q).any()
        assert len(p.start) <= p.half
        assert order.width_of(p) <= order.width_of(p, early=False) <= p.half
        found = order.search_order(p, tries=2)
        assert order.width_of(p, found[1]) <= found[0] <= order.width_of(p)


def test_the_first_stabilizers_of_small_circuits():
    # T on |0> does nothing. T on |+> needs one qudit until its measurement.
    for q in (2, 3, 5):
        for gates, start_width in ((["T", "H", "M"], 0), (["H", "T", "H", "M"], 1)):
            circuit = Circuit(1, q)
            for name in gates:
                circuit.add_gate(name, 0)
            circuit.add_gate("DETECTOR", expr="rec[-1]")
            p = order.rotations_of(circuit)
            assert order.width_of(p) == order.optimal_width(p) == order.lower_bound(p, parts=1) == start_width


# The width of the circuit order and the best one. The best ones are also what Tsim 1.1.0 reports.
@pytest.mark.parametrize("name,written,best", [
    ("cultivation_d3_faithful", 4, 4), ("distillation_15_1_3_gatenoise", 4, 4), ("rm15rep", 5, 4), ("toy2obs", 2, 1),
    ("code_switching_faithful_noobs", 4, 4), ("miniature_oracle", 1, 1)])
def test_widths_of_the_example_files(name, written, best):
    p = order.rotations_of(read_stim(FILES / f"{name}.stim"))
    assert order.width_of(p) == written
    assert order.search_order(p, tries=6)[0] == best


@pytest.fixture(scope="module")
def circuits():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    try:
        import magic_order_circuits
    finally:
        sys.path.pop(0)
    return magic_order_circuits


@pytest.mark.parametrize("distance,written", [(3, 4), (5, 10), (7, 19)])
def test_the_cultivation_circuits_are_correct(circuits, distance, written):
    # `analyze` proves every detector and the observable deterministic, with the value 0.
    circuit = from_stim(circuits.cultivation(distance))
    analysis = analyze(circuit)
    assert not analysis.reference.any()
    assert analysis.num_axes == 2 + 2 * sum((3 * d * d + 1) // 4 for d in range(3, distance + 1, 2))
    assert order.width_of(order.rotations_of(circuit)) == written
    with pytest.raises(MagicCircuitError, match="NONDETERMINISTIC_DETECTOR"):
        analyze(from_stim(circuits.cultivation(distance, end="random")))


def test_every_single_fault_of_the_cultivation_circuit_is_seen_or_harmless(circuits):
    # Every point of the law of every fault, at d = 3: no detector fires only when the observable is right.
    noisy = model(from_stim(circuits.cultivation(3)), merge=False)
    n_det = noisy.analysis.num_detectors
    checked = 0
    for k in range(noisy.num_mechanisms):
        for fault in itertools.product((0, 1), repeat=len(noisy.rows(k))):
            if not any(fault):
                continue
            law = noisy.law([(k, fault)])
            points = {frozenset(law.offset)}
            for b in law.basis:
                points |= {point ^ frozenset(b) for point in points}
            assert not any(point and min(point) >= n_det for point in points), noisy.source(k)
            checked += 1
    assert checked > 1000


@pytest.mark.parametrize("num_out,num_in", [(1, 15), (2, 14), (4, 20)])
def test_the_distillation_circuits_are_correct(circuits, num_out, num_in):
    circuit = from_stim(circuits.distillation(num_out))
    analysis = analyze(circuit)
    assert analysis.num_axes == num_in + num_out
    assert not analysis.reference.any()
    assert order.search_order(order.rotations_of(circuit), tries=6)[0] == 4
