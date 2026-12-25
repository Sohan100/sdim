"""
The measurement records of docs/design/measurement-records.md in plain Python, for tests.

It finds the relations by elimination on what each fill of the frame does to each record. The package looks for them in
another way, and by Lemma 9 the rows must be the same.
"""

import random
from collections import defaultdict

from sdim import Program
from sdim import _frame_draws as rules
from sdim import _poisson_plan as plan
from sdim.dem import _stream_key

from ._frame_reference import MASK, Frame, Generator

STREAM = 2          # the D of the fills


def fill_values(key, group, n_fills, f, q):
    """The values of random record number f in the 64 shots of a group."""
    blocks = -(-n_fills // rules.FILL_BLOCK)
    generator = Generator(key, STREAM, group * blocks + f // rules.FILL_BLOCK)
    f %= rules.FILL_BLOCK
    if q == 2:
        for _ in range(f // 8):
            generator.step()
        word = generator.step()[f % 8]
        return [word >> s & 1 for s in range(64)]
    width = rules.fill_words(plan.values_per_word(q))
    for _ in range(f * (width // 8)):
        generator.step()
    words = [w for _ in range(width // 8) for w in generator.step()]
    out = []
    for _ in range(64 // width):
        out += [w * q >> 64 for w in words]
        words = [w * q & MASK for w in words]
    return out


def one_shot(circuit, seed=1):
    """The outcomes of a shot without noise and whether each was deterministic, in the order of the circuit."""
    program = Program(circuit)
    program._tableau_noise_enabled = False
    state = random.getstate()
    random.seed(seed)
    try:
        program.simulate(force_tableau=True)
    finally:
        random.setstate(state)
    rounds = [iter(own) for own in program.measurement_results]
    results = [next(rounds[op.qudit_index])[0] for op in circuit.operations if op.gate_id in (14, 15, 16)]
    return [int(r.measurement_value) for r in results], [bool(r.deterministic) for r in results]


class Records:
    """The split of the records of a circuit into random and fixed ones, with a relation for each fixed one."""

    def __init__(self, circuit):
        self.frame = frame = Frame(circuit)
        self.q = q = frame.q
        self.n = n = len(frame.record_of)
        frame.columns = [defaultdict(int, {r: 1}) for r in range(n)]
        self.gates, fills = frame.responses()
        rows = [dict() for _ in range(n)]       # what each fill does to a record
        for f, columns in fills.items():
            for r, v in columns.items():
                rows[r][f] = v
        shot, self.deterministic = one_shot(circuit)
        basis = []                              # (fill, its row with 1 there, the records it is made of)
        self.relations = {}                     # of a fixed record: the factors of the earlier ones, and the constant
        for r in range(n):
            row, made = dict(rows[r]), {r: 1}
            for f, other, parts in basis:
                c = row.get(f, 0)
                if c:
                    for k, v in other.items():
                        row[k] = (row.get(k, 0) - c * v) % q
                    for k, v in parts.items():
                        made[k] = (made.get(k, 0) - c * v) % q
            row = {k: v for k, v in row.items() if v}
            if row:
                f, v = next(iter(row.items()))
                back = pow(v, -1, q)
                basis.append((f, {k: u * back % q for k, u in row.items()}, {k: u * back % q for k, u in made.items()}))
            else:
                self.relations[r] = made, sum(v * shot[k] for k, v in made.items()) % q
        self.random = [r for r in range(n) if r not in self.relations]

    def rows(self, seed, first, shots):
        """The records of the shots first .. first + shots - 1."""
        key, q, T = _stream_key(seed), self.q, self.frame.shots
        out = []
        for number in range(first // T, -(-(first + shots) // T)):
            shift = [[0] * self.n for _ in range(T)]        # by the noise alone
            found, _ = self.frame.tile_events(key, number)
            for at, hits in found.items():
                for s, values in hits:
                    for value, columns in zip(values, self.gates[at]):
                        for r, v in columns.items():
                            shift[s][r] = (shift[s][r] + value * v) % q
            tile = [[0] * self.n for _ in range(T)]
            for group in range(T // 64):
                for f, r in enumerate(self.random):
                    for s, v in enumerate(fill_values(key, number * T // 64 + group, len(self.random), f, q)):
                        tile[64 * group + s][r] = v
            for r, (made, constant) in sorted(self.relations.items()):
                for own, moved in zip(tile, shift):
                    own[r] = (constant + sum(v * (moved[k] - (own[k] if k != r else 0)) for k, v in made.items())) % q
            out += tile
        return out[first % T:first % T + shots]
