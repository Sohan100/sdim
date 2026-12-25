"""
The draws of docs/design/frame-events.md in plain Python, small and slow: the reference of the frame kernels.

It follows the text rule by rule and shares with the kernels only the rates, the tables and the constants.
`forward` runs the frame through the gates, one shot at a time. `backward` pulls the detectors back through the
gates and adds up the inputs that they see. Both give the rows of a seed as lists of residues.
"""

import re
from collections import defaultdict
from fractions import Fraction
from math import lcm

from ._poisson_reference import MASK, Generator, choose

from sdim import _frame_draws as rules
from sdim import _poisson_plan as plan
from sdim._poisson_rates import RATE_BITS, neg_log_ratio, subgroup_rate
from sdim._poisson_tables import choice_table, count_table
from sdim.dem import _stream_key
from sdim.pauli_channel import pauli_table_sampler

H, H_INV, P, P_INV, CNOT, CNOT_INV, CZ, CZ_INV, SWAP, M, M_X, RESET, N1, N2, DETECTOR, OBSERVABLE = range(5, 21)
MUL = 22


class Source:
    """A noise gate that can fire: its place in the circuit, form, rate (None for an event in every shot) and table."""

    def __init__(self, at, a, b, form, rate, rank=0, rows=None, weights=None):
        self.at, self.a, self.b = at, a, b
        self.form, self.rate, self.rank, self.rows = form, rate, rank, rows
        self.table = choice_table(weights) if rows else None
        self.stars = False


def first_rate(s):
    """The rate of first events with total probability s, a Fraction below 1."""
    return neg_log_ratio(s.denominator - s.numerator, s.denominator)


def source(at, op, q):
    """The source of a noise gate by rule 1, or None."""
    params = op.params
    a, b = op.qudit_index, op.target_index
    two = op.gate_id == N2
    if params.get("pauli_probs") is not None or params.get("prob_dist") is not None:
        if params.get("pauli_probs") is not None:
            table = pauli_table_sampler(params["pauli_probs"], q, 1 + two)
            stars = bool(table.uniform)
            rows = [tuple(int(v) for v in row) + (0,) * (0 if two else 2) for row in table.exponents]
            weights, total = [Fraction(float(p)) for p in table.probabilities], 1
        else:
            stars = False
            rows = [(i // q ** 3, i // q ** 2 % q, i // q % q, i % q) for i in range(1, q ** 4)]
            weights = [Fraction(float(p)) for p in params["prob_dist"]]
            total = sum(weights)
            weights = weights[1:]
        kept = [(r, w) for r, w in zip(rows, weights, strict=True) if w]
        if not kept:
            return None
        rows, weights = [r for r, _ in kept], [w for _, w in kept]
        s = sum(weights) / total
        scale = lcm(*(w.denominator for w in weights))
        words = 1 + (max(sum(map(bool, r)) for r in rows) if stars and q > 2 else 0)
        rate = first_rate(s) if s < 1 else None
        found = Source(at, a, b, rules.FIRST + words, rate, rows=rows, weights=[int(w * scale) for w in weights])
        found.stars = stars
        return None if rate == 0 else found
    p = float(params["prob"])
    channel = "2" if two else params["noise_channel"]
    form, rank = {"f": (rules.FLIP, 1), "p": (rules.PHASE, 1), "d": (rules.ONE, 2), "2": (rules.TWO, 4)}[channel]
    if p <= 0:
        return None
    exact = Fraction(min(p, 2.0) if p == p else 2.0) / (1 - Fraction(1, q ** rank))
    pi = exact.numerator / exact.denominator        # rounded to the nearest binary64 number
    if pi > 1:
        rate = first_rate(Fraction(p)) if p < 1 else None
        return Source(at, a, b, rules.FIRST + 1 + rank, rate, rank=form)
    rate = subgroup_rate(pi)
    if rate is not None and rank == 1:
        rate = rate // 2 if q == 2 else rate * (q - 1) // q
    return None if rate == 0 else Source(at, a, b, form, rate, rank)


def value_words(s, q):
    if s.form >= rules.FIRST:
        return s.form - rules.FIRST
    if q == 2:
        return 0
    return 1 if s.rank == 1 else -(-s.rank // plan.values_per_word(q))


def blocks(sources, q):
    """The shots of a tile, and the blocks as lists of sources with their largest rate, by rule 2."""
    shots = rules.tile_shots(sum(1 << RATE_BITS if s.rate is None else s.rate for s in sources), RATE_BITS)
    groups = defaultdict(list)
    for s in sources:
        groups[s.form, float("-inf") if s.rate is None else -rules.rate_class(s.rate)].append(s)
    out = []
    for key in sorted(groups):
        group = groups[key]
        if group[0].rate is None:
            out += [([s], None) for s in group]
            continue
        largest = max(s.rate for s in group)
        size = rules.block_sources(largest, shots, RATE_BITS)
        out += [(group[i:i + size], largest) for i in range(0, len(group), size)]
    return shots, out


def pauli(s, field, words, q):
    """The exponents (x1, z1, x2, z2) of an event."""
    if s.form < rules.FIRST:
        if s.rank == 1:
            # With one event in every shot the source is a span, zero included.
            if s.rate is None:
                a = field >> plan.COEFFICIENT_BIT & 1 if q == 2 else words[0] * q >> 64
            else:
                a = 1 if q == 2 else 1 + (words[0] * (q - 1) >> 64)
            values = [a]
        elif q == 2:
            values = [field >> plan.COEFFICIENT_BIT + t & 1 for t in range(s.rank)]
        else:
            values = []
            for word in words:
                for _ in range(min(plan.values_per_word(q), s.rank - len(values))):
                    values.append(word * q >> 64)
                    word = word * q & MASK
        form = s.form
    elif s.table is not None:
        row = s.rows[choose(s.table, words[0])]
        if s.stars and q > 2:
            values = iter(words[1:])
            return tuple(1 + (next(values) * (q - 1) >> 64) if v else 0 for v in row)
        return tuple(row)
    else:
        form = s.rank
        r = len(words) - 1
        bounds = [(q ** r - q ** (r - 1 - t) << 64) // (q ** r - 1) for t in range(r)]
        bounds[-1] = 1 << 64
        t = next(t for t in range(r) if words[0] < bounds[t])
        values = [0] * t + [1 + (words[1 + t] * (q - 1) >> 64)] + [w * q >> 64 for w in words[2 + t:]]
    if form == rules.PHASE:
        values = [0] + values
    return tuple(values) + (0,) * (4 - len(values))


def events(block, largest, generator, shots, q):
    """The events of a tile and block that count, as (source, shot, exponents)."""
    k = len(block)
    first = generator.step()
    n = shots
    if largest is not None:
        counts = count_table(shots * k * largest)
        n = counts.first + sum(int(c) <= first[0] for c in counts.thresholds)
    seen = set()
    for i in range(0, n, 8):
        batch = i // 8
        if batch % 4 == 0:
            where = generator.step()
        picks = generator.step()
        words = [generator.step() for _ in range(value_words(block[0], q))]
        for lane in range(min(8, n - i)):
            field = where[lane] >> 16 * (batch % 4) & 0xFFFF
            shot = field % shots
            index = picks[lane] * k >> 64
            s = block[index]
            if largest is None:
                shot = i + lane
            elif s.rate != largest and picks[lane] * k & MASK >= (s.rate << 64) // largest:
                continue
            if s.form >= rules.FIRST:
                if (index, shot) in seen:
                    continue
                seen.add((index, shot))
            yield s, shot, pauli(s, field, [w[lane] for w in words], q)


def fill_values(key, base, f, group, q):
    """The values of fill f in 64 shots of a tile whose first pair of fills is `base`, by rule 5."""
    generator = Generator(key, plan.FRAME_STREAM, base + f // rules.FILL_BLOCK)
    f %= rules.FILL_BLOCK
    if q == 2:
        for _ in range(rules.FILL_BLOCK // 8 * group + f // 8):
            generator.step()
        word = generator.step()[f % 8]
        return [word >> s & 1 for s in range(64)]
    width = rules.fill_words(plan.values_per_word(q))
    for _ in range((rules.FILL_BLOCK * group + f) * (width // 8)):
        generator.step()
    words = [w for _ in range(width // 8) for w in generator.step()]
    out = []
    for _ in range(64 // width):
        out += [w * q >> 64 for w in words]
        words = [w * q & MASK for w in words]
    return out


class Frame:
    """A circuit as the reference reads it: its gates, sources, records and linear detectors."""

    def __init__(self, circuit):
        self.q, self.n = q, n = int(circuit.dimension), circuit.num_qudits
        self.ops = list(circuit.operations)
        self.sources, self.record_of, self.columns = [], {}, []
        measured = []
        observables = []
        for at, op in enumerate(self.ops):
            if op.gate_id in (M, M_X, RESET):
                if op.gate_id != RESET:
                    measured.append(len(self.record_of))
                self.record_of[at] = len(self.record_of)
            elif op.gate_id in (N1, N2):
                found = source(at, op, q)
                if found:
                    self.sources.append(found)
            elif op.gate_id in (DETECTOR, OBSERVABLE):
                column = defaultdict(int)
                for sign, factor, record in re.findall(r"([+-]?)\s*(?:(\d+)\*)?rec\[(-?\d+)\]", op.params["expr"]):
                    column[measured[int(record)]] += (-1 if sign == "-" else 1) * int(factor or 1)
                (self.columns if op.gate_id == DETECTOR else observables).append(column)
        self.columns += observables
        self.shots, self.blocks = blocks(self.sources, q)
        self.n_fills = n + len(self.record_of)

    def tile_events(self, key, number):
        """All events of a tile, by the place of their gate."""
        found = defaultdict(list)
        pairs = len(self.blocks) - (-self.n_fills // rules.FILL_BLOCK)
        for b, (block, largest) in enumerate(self.blocks):
            generator = Generator(key, plan.FRAME_STREAM, number * pairs + b)
            for s, shot, values in events(block, largest, generator, self.shots, self.q):
                found[s.at].append((shot, values))
        return found, number * pairs + len(self.blocks)

    def forward(self, seed, first, shots):
        """The records and the rows of the shots first .. first + shots - 1, gate by gate."""
        key, records = _stream_key(seed), []
        for number in range(first // self.shots, -(-(first + shots) // self.shots)):
            records += self._forward_tile(key, number)
        skip = first % self.shots
        records = records[skip:skip + shots]
        return records, [[sum(c * r[k] for k, c in column.items()) % self.q for column in self.columns]
                         for r in records]

    def _forward_tile(self, key, number):
        q, T, n = self.q, self.shots, self.n
        found, base = self.tile_events(key, number)

        def fill(f):
            return [v for group in range(T // 64) for v in fill_values(key, base, f, group, q)]

        x = [[0] * T for _ in range(n)]
        z = [fill(i) for i in range(n)]
        records = [[] for _ in range(T)]

        def add(to, source, factor):
            for s in range(T):
                to[s] = (to[s] + factor * source[s]) % q

        for at, op in enumerate(self.ops):
            g, a, b = op.gate_id, op.qudit_index, op.target_index
            if g in (H, H_INV):
                x[a], z[a] = z[a], x[a]
                add_to = x[a] if g == H else z[a]
                for s in range(T):
                    add_to[s] = -add_to[s] % q
            elif g in (P, P_INV):
                add(z[a], x[a], 1 if g == P else -1)
            elif g in (CNOT, CNOT_INV):
                sign = 1 if g == CNOT else -1
                add(x[b], x[a], sign)
                add(z[a], z[b], -sign)
            elif g in (CZ, CZ_INV):
                sign = 1 if g == CZ else -1
                add(z[b], x[a], sign)
                add(z[a], x[b], sign)
            elif g == SWAP:
                x[a], x[b] = x[b], x[a]
                z[a], z[b] = z[b], z[a]
            elif g == MUL:
                factor = int(op.params["a"])
                x[a] = [v * factor % q for v in x[a]]
                z[a] = [v * pow(factor, -1, q) % q for v in z[a]]
            elif g in (M, M_X, RESET):
                for s, value in enumerate(z[a] if g == M_X else x[a]):
                    records[s].append(value)
                if g == RESET:
                    x[a] = [0] * T
                (x if g == M_X else z)[a] = fill(n + self.record_of[at])
            elif g in (N1, N2):
                for s, (x1, z1, x2, z2) in found.get(at, ()):
                    x[a][s] = (x[a][s] + x1) % q
                    z[a][s] = (z[a][s] + z1) % q
                    if g == N2:
                        x[b][s] = (x[b][s] + x2) % q
                        z[b][s] = (z[b][s] + z2) % q
        return records

    def responses(self):
        """What each detector sees: per noise gate the columns of X1, Z1, X2, Z2, and per fill its columns."""
        q, n = self.q, self.n
        x = [defaultdict(int) for _ in range(n)]
        z = [defaultdict(int) for _ in range(n)]
        gates, fills = {}, {}
        readers = defaultdict(dict)
        for c, column in enumerate(self.columns):
            for record, factor in column.items():
                readers[record][c] = factor

        def add(to, source, factor):
            for c, v in source.items():
                to[c] = (to[c] + factor * v) % q

        for at in range(len(self.ops) - 1, -1, -1):
            op = self.ops[at]
            g, a, b = op.gate_id, op.qudit_index, op.target_index
            if g in (H, H_INV):
                # X becomes Z and Z becomes -X at H, the other way round at its inverse.
                after_x, after_z = x[a], z[a]
                x[a], z[a] = defaultdict(int), defaultdict(int)
                add(x[a], after_z, 1 if g == H else -1)
                add(z[a], after_x, -1 if g == H else 1)
            elif g in (P, P_INV):
                add(x[a], z[a], 1 if g == P else -1)
            elif g in (CNOT, CNOT_INV):
                sign = 1 if g == CNOT else -1
                add(x[a], x[b], sign)
                add(z[b], z[a], -sign)
            elif g in (CZ, CZ_INV):
                sign = 1 if g == CZ else -1
                xa, xb = dict(z[b]), dict(z[a])
                add(x[a], xa, sign)
                add(x[b], xb, sign)
            elif g == SWAP:
                x[a], x[b] = x[b], x[a]
                z[a], z[b] = z[b], z[a]
            elif g == MUL:
                factor = int(op.params["a"])
                x[a] = defaultdict(int, {c: v * factor % q for c, v in x[a].items()})
                z[a] = defaultdict(int, {c: v * pow(factor, -1, q) % q for c, v in z[a].items()})
            elif g in (M, M_X, RESET):
                r = self.record_of[at]
                filled, kept = (x, z) if g == M_X else (z, x)
                fills[n + r] = filled[a]
                filled[a] = defaultdict(int)
                if g == RESET:
                    kept[a] = defaultdict(int)
                add(kept[a], readers[r], 1)
            elif g in (N1, N2):
                gates[at] = [dict(m) for m in ((x[a], z[a], x[b], z[b]) if g == N2 else (x[a], z[a]))]
        fills.update(enumerate(z))
        return gates, {f: {c: v for c, v in m.items() if v} for f, m in fills.items()}

    def backward(self, seed, first, shots):
        """The rows of the shots first .. first + shots - 1, from what each detector sees."""
        q, T = self.q, self.shots
        gates, fills = self.responses()
        key, rows = _stream_key(seed), []
        for number in range(first // T, -(-(first + shots) // T)):
            tile = [[0] * len(self.columns) for _ in range(T)]
            found, base = self.tile_events(key, number)
            for at, hits in found.items():
                for s, values in hits:
                    for value, columns in zip(values, gates[at]):
                        for c, v in columns.items():
                            tile[s][c] = (tile[s][c] + value * v) % q
            for f, columns in fills.items():
                if columns:
                    for group in range(T // 64):
                        for s, value in enumerate(fill_values(key, base, f, group, q)):
                            for c, v in columns.items():
                                row = tile[64 * group + s]
                                row[c] = (row[c] + value * v) % q
            rows += tile
        skip = first % T
        return rows[skip:skip + shots]
