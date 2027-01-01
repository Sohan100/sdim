"""
The search for the relations between records leaves out rounds that repeat (`skip_rounds` of native/src/record_search.hpp). It has to
give the relations of the search through all gates, and stop at the same limits.
"""
import random

import numpy as np
import pytest

from sdim import _backend

native = _backend._native()
pytestmark = pytest.mark.skipif(native is None, reason="needs the extension")
H, H_INV, P, P_INV, CNOT, CNOT_INV, CZ, CZ_INV, SWAP, M, M_X, RESET, MUL = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 22
ONE = (1, 3, H, H_INV, P, P_INV, MUL, M, M, M_X, RESET, RESET)
TWO = (CNOT, CNOT, CNOT_INV, CZ, CZ_INV, SWAP)
NO_LIMIT = 1 << 60


def search(n, q, gates, factors, terms=NO_LIMIT, solving=1 << 30, clearing=NO_LIMIT, **options):
    """(the relations as lists or how the search ended, the gates that it skipped)"""
    found = native.record_relations(n, q, np.array(gates, dtype=np.int64).ravel(), np.array(factors, dtype=np.int64), terms, solving,
                                    clearing, **options)
    if not found:
        return found, 0
    return [column.tolist() for column in found[:4]], found[4] if len(found) > 4 else 0


def check(n, q, gates, factors=(), **limits):
    want, _ = search(n, q, gates, factors, **limits)
    found, skipped = search(n, q, gates, factors, rounds=True, **limits)
    assert found == want
    return want, skipped


def some_gates(rng, n, count, factors):
    gates = []
    for _ in range(count):
        code = rng.choice(ONE + 2 * TWO)
        if code in TWO:
            if n > 1:
                gates.append((code, *rng.sample(range(n), 2)))
        else:
            gates.append((code, rng.randrange(n), rng.randrange(factors) if code == MUL else 0))
    return gates


def checks(rng, n, parts):
    """The rounds of a code on a line whose checks change places from part to part."""
    gates = []
    for part in range(parts):
        for a in range(part % 2, n - 2, 2):
            gates += [(RESET, a + 1, 0)] * rng.randint(0, 1) + [(CNOT, a, a + 1), (CNOT_INV, a + 2, a + 1), (M, a + 1, 0)]
        if rng.random() < 0.3:
            gates += [(H, a, 0) for a in range(n)]
    return gates


def random_rounds(rng, q):
    n = rng.randint(1, 8)
    values = [rng.randrange(1, q) for _ in range(3)]
    factors = [v for a in values for v in (a, pow(a, -1, q))]
    gates = some_gates(rng, n, rng.randint(0, 9), 3)
    for _ in range(rng.randint(1, 2)):
        one = some_gates(rng, n, rng.randint(2, 14), 3)
        if rng.random() < 0.6:
            one = checks(rng, n, rng.randint(1, 3)) + one[:rng.randint(0, 3)]
        if rng.random() < 0.3:          # a loop in a loop
            one = one * rng.randint(2, 40) + some_gates(rng, n, rng.randint(1, 4), 3)
        gates += one * (2500 // max(len(one), 1) + rng.randint(3, 9)) + some_gates(rng, n, rng.randint(0, 6), 3)
    return n, gates + [(M, a, 0) for a in range(n)], factors


@pytest.mark.parametrize("q", (2, 3, 5, 257, 65537))
def test_random_rounds(q):
    rng = random.Random(q)
    skipped = 0
    for _ in range(80):
        skipped += check(*(lambda n, gates, factors: (n, q, gates, factors))(*random_rounds(rng, q)))[1] > 0
    assert skipped > 25


def wide_rounds(rng):
    """Rounds of products of X or Z on 60 to 220 qudits, whose sums can have more records than a word has bits."""
    n = rng.randint(60, 220)
    checks_ = rng.randint(n // 3, n * 2 // 3)
    code, x = rng.choice((M, M_X, RESET)), rng.random() < 0.6
    one = [(H, a, 0) for a in range(checks_)] * x
    for part in range(rng.randint(1, 3)):
        data = [checks_ + (a + part) % (n - checks_) for a in range(checks_)]
        one += [(rng.choice((CNOT, CNOT_INV)), *((a, b) if x else (b, a))) for a, b in enumerate(data)]
    one += [(H_INV, a, 0) for a in range(checks_)] * x + [(code, a, 0) for a in range(checks_)]
    one += [(RESET, a, 0) for a in range(checks_)] * (rng.random() < 0.7) + [(SWAP, *rng.sample(range(n), 2))] * (rng.random() < 0.2)
    before = [(M, rng.randrange(n), 0) for _ in range(rng.randint(0, 2))]
    after = [(rng.choice((M, M_X)), a, 0) for a in range(rng.choice((0, 0, 1, n)))]
    return n, before + one * max(4, 2100 // len(one) + rng.randint(1, 12)) + after


@pytest.mark.parametrize("q", (2, 3, 257, 65537))
def test_random_rounds_of_wide_circuits(q):
    rng = random.Random(q)
    skipped = long = 0
    for _ in range(150):
        n, gates = wide_rounds(rng)
        (ends, *_), left_out = check(n, q, gates)
        skipped += left_out > 0
        long += len(ends) > 1 and max(np.diff(ends)) > 66
    assert skipped > 75 and long > 0


@pytest.mark.parametrize("q", (2, 3, 65537))
def test_limits_end_the_search_at_the_same_place(q):
    """Also when the limit falls into rounds that would be skipped."""
    rng = random.Random(q + 1)
    ended = {"terms": 0, "clearing": 0}
    for _ in range(25):
        n, gates, factors = random_rounds(rng, q)
        (ends, *_), _ = check(n, q, gates, factors)
        for terms in {0, ends[-1] - 1, ends[-1], *(rng.randint(0, ends[-1] + 1) for _ in range(3))} - {-1}:
            ended["terms"] += check(n, q, gates, factors, terms=terms)[0] is None
        for clearing in (0, 10, rng.randint(0, 1000), rng.randint(0, 20_000)):
            ended["clearing"] += check(n, q, gates, factors, clearing=clearing)[0] == ()
        for solving in (0, 100, 10_000, rng.randint(0, 1 << 22)):       # then some relations stay longer
            check(n, q, gates, factors, solving=solving)
        check(n, q, gates, factors, terms=rng.randint(0, ends[-1] + 1), clearing=rng.randint(0, 20_000), solving=rng.randint(0, 1 << 20))
        check(n, q, gates, factors, large=0)
        for terms in (0, rng.randint(0, ends[-1])):         # both limits at once
            check(n, q, gates, factors, terms=terms, clearing=rng.randint(0, 20_000))
    assert min(ended.values()) > 20


@pytest.mark.parametrize("q", (2, 3, 257))
@pytest.mark.parametrize("parts", (1, 2, 3))
def test_a_code_skips_nearly_all_rounds(q, parts):
    """Also one whose state repeats only after two or three equal rounds, since a SWAP moves its qudits."""
    one = checks(random.Random(3), 9, parts) + [(SWAP, 0, 2), (SWAP, 2, 4)] * (parts > 1)
    gates = [(RESET, a, 0) for a in range(9)] + one * 1000 + [(M, a, 0) for a in range(9)]
    _, skipped = check(9, q, gates)
    assert skipped > 0.9 * len(gates)


def test_rounds_that_differ_in_one_gate():
    one = checks(random.Random(3), 9, 1)
    gates = one * 1000
    for at in (0, 700, 5000, len(gates) - 1):
        changed = list(gates)
        changed[at] = (H, 1, 0)
        _, skipped = check(9, 2, changed)
        assert 0 < skipped < len(gates)


def toric_code(d, rounds, code, before=0):
    """X checks only, from the first gate on. The first outcomes have product 1, so one sum at the end has d * d terms."""
    def data(k, i, j):
        return k * d * d + i % d * d + j % d

    checks = [(2 * d * d + i * d + j, i, j) for i in range(d) for j in range(d)]
    one = [(H, a, 0) for a, _, _ in checks]
    for k, down, right in ((0, 0, 0), (0, -1, 0), (1, 0, 0), (1, 0, -1)):
        one += [(CNOT if k == right == 0 or k and right else CNOT_INV, a, data(k, i + down, j + right)) for a, i, j in checks]
    one += [(H_INV, a, 0) for a, _, _ in checks] + [(code, a, 0) for a, _, _ in checks]
    if code != RESET:
        one += [(RESET, a, 0) for a, _, _ in checks]
    return 3 * d * d, [(M, 0, 0)] * before + one * rounds


@pytest.mark.parametrize("q", (2, 3, 257, 65537))
@pytest.mark.parametrize("code", (M, M_X, RESET))
def test_long_sums_that_end_after_a_skip(q, code):
    """No measurement comes after the skipped rounds, and the last sums are long enough to become rows."""
    for d in (9, 12):
        for before in (0, 1):
            n, gates = toric_code(d, 12, code, before)
            for options in ({}, {"large": 0}):
                (_, *_), skipped = check(n, q, gates, **options)
                assert skipped > 0


def check_without_the_extension(n, q, gates):
    """The relations next to those of the numba kernel, with the constants from a shot of the circuit."""
    from sdim import Circuit
    from sdim import _measurement_records as records
    from sdim._measurement_records_kernel import record_relations

    names = {H: "H", H_INV: "H_INV", P: "P", P_INV: "P_INV", CNOT: "CNOT", CNOT_INV: "CNOT_INV", CZ: "CZ", CZ_INV: "CZ_INV",
             SWAP: "SWAP", M: "M", M_X: "M_X", RESET: "RESET"}
    found, _ = search(n, q, gates, ())
    want = record_relations(n, q, np.array(gates, dtype=np.int64).ravel(), np.zeros(0, dtype=np.int64), 1 << 40, 1 << 30)
    assert [column.tolist() for column in want[:3]] == found[:3]
    circuit = Circuit(n, q)
    for code, a, b in gates:
        circuit.add_gate(names[code], a, *([b] if code in TWO else []))
    relations = tuple(np.array(column, dtype=np.int64) for column in found[:3])
    assert records._shot_constants([circuit], None, q, relations).tolist() == found[3]
    same, _ = search(n, q, gates, (), rounds=True, large=0)
    assert same == found
    return found


def test_a_solve_of_the_sums_that_can_cancel_gives_the_relations_of_the_way_without_the_extension():
    """The search leaves out sums that are alone in a row before it solves."""
    # The last look at the sums solves here, after the X parts became 0.
    last = [(H, 4, 0), (CNOT_INV, 4, 0), (M_X, 5, 0), (CNOT, 2, 6), (CNOT, 5, 3), (P_INV, 3, 0), (H_INV, 2, 0), (CNOT, 2, 6),
            (SWAP, 1, 0), (H, 3, 0), (CNOT, 1, 6), (RESET, 1, 0), (M, 2, 0), (M, 3, 0), (M, 5, 0), (M, 6, 0)]
    check_without_the_extension(7, 2, last)
    rng, several = random.Random(29), 0
    for case in range(400):
        q, n = (2, 2, 2, 3, 257, 65537)[case % 6], rng.randint(3, 20)
        gates = []
        for _ in range(rng.randint(1, 3)):
            some = []
            for _ in range(rng.randint(3, 4 * n)):
                a, b = rng.sample(range(n), 2)
                c = (b + 1) % n if (b + 1) % n != a else b
                some += [(RESET, a, 0), (CNOT, b, a), (CNOT, c, a), (M, a, 0)] if rng.random() < 0.6 else \
                    [(RESET, a, 0), (H, a, 0), (CNOT, a, b), (H_INV, a, 0), (M, a, 0)]
            gates += some * rng.choice((1, 1, 2, 7))
        gates += [(M, a, 0) for a in range(n) if rng.random() < 0.8]
        several += len(check_without_the_extension(n, q, gates)[3]) > 5
    assert several > 50


def test_a_search_with_a_guard_ends_like_the_probe_and_the_search_after_it():
    rng, ends = random.Random(31), {"tangled": 0, "costly": 0, "found": 0}
    for case in range(600):
        q, n = (2, 2, 3, 5, 257, 65537)[case % 6], rng.randint(2, 14)
        if case % 3 == 0:
            gates = [gate for _ in range(rng.randint(2, 12)) for gate in
                     [(CNOT, a, a + 1) for a in range(n - 1)] + [(rng.choice((M, M_X)), a, 0) for a in range(n)]]
        else:
            part = checks(rng, max(n, 3), 2) if case % 3 == 1 else some_gates(rng, n, 5 * n, 1)
            part = [gate for gate in part if gate[0] != MUL]
            gates = some_gates(rng, n, 4, 1) + part * rng.randint(1, 12) + some_gates(rng, n, 9, 1)
            gates = [gate for gate in gates if gate[0] != MUL]
        n = max(n, 3)
        flat, none = np.array(gates, dtype=np.int64).ravel(), np.zeros(0, dtype=np.int64)
        for _ in range(6):
            guard = rng.choice((0, 3, 20, 100)), rng.choice((0, 1, 2)), rng.choice((1, n, 40, 10 ** 6))
            limits = {"terms": rng.choice((40, NO_LIMIT)), "solving": rng.choice((0, 10 ** 4, 1 << 30)), "clearing": rng.choice((9, NO_LIMIT))}
            for rounds in (False, True):
                found, _ = search(n, q, gates, (), rounds=rounds, guard=guard, **limits)
                if native.tangled_records(n, q, flat, none, *guard):
                    assert found is None
                    ends["tangled"] += 1
                else:
                    want, _ = search(n, q, gates, (), **limits)
                    assert found == want
                    ends["costly" if found == () else "found"] += found is not None
    assert min(ends.values()) > 100, ends


def layers_of_a_code(rng, n, parts):
    """Layers of checks of up to four data qudits on a circle of n qudits, with fills of X and Z checks, and some gates of each kind."""
    gates, half = [], n // 2
    for _ in range(parts):
        x = [a for a in range(half) if rng.random() < 0.5]
        z = [a for a in range(half) if a not in set(x)]
        gates += [(RESET, a, 0) for a in range(half)] * (rng.random() < 0.8) + [(H, a, 0) for a in x]
        for step in rng.sample(range(n - half), min(n - half, rng.randint(1, 4))):
            gates += [(CNOT, a, half + (a + step) % (n - half)) for a in x] + [(CNOT, half + (a + step) % (n - half), a) for a in z]
        gates += [(H_INV, a, 0) for a in x] + some_gates(rng, n, rng.choice((0, 0, 0, 5)), 1)
        gates += [(rng.choice((M, M, M, M_X)), a, 0) for a in range(half)]
    return [gate for gate in gates if gate[0] != MUL]


@pytest.mark.parametrize("q", (2, 3, 257))
def test_the_search_goes_through_rows_of_each_width(q):
    """At q = 2 a row has a word for 64 sums. From 9 words on the gates go through some blocks of a row only. The numba twin has no rows."""
    from sdim._measurement_records_kernel import record_relations

    rng, widest = random.Random(q), 0
    for n in (2, 20, 70, 130, 200, 300, 420, 600) if q == 2 else (2, 20, 70, 130):
        gates = layers_of_a_code(rng, n, rng.randint(2, 4)) + [(M, a, 0) for a in range(n)]
        flat, none = np.array(gates, dtype=np.int64).ravel(), np.zeros(0, dtype=np.int64)
        want, _ = search(n, q, gates, [])
        assert all(np.array_equal(a, b) for a, b in zip(want, record_relations(n, q, flat, none, 1 << 40, 1 << 30), strict=False)), n
        for isa in _backend.native_supported_isas():
            for large in (0, 1 << 30):
                for rounds in (False, True):
                    assert search(n, q, gates, [], isa=isa, large=large, rounds=rounds)[0] == want, (n, isa, large, rounds)
        for guard in ((0, 0, n), (5, 1, 40), (40, 2, 192), (1 << 30, 0, 192)):
            found, _ = search(n, q, gates, [], rounds=True, guard=guard)
            assert found == (None if native.tangled_records(n, q, flat, none, *guard) else want), (n, guard)
        widest = max(widest, len(want[0]))
    assert widest > (600 if q == 2 else 60)
