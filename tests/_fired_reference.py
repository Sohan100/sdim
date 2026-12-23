"""
The lists of fired mechanisms of docs/noise-events.md in plain Python, small and slow: the reference of the kernels.

`lists(dem, seed, shots)` gives for each shot the pairs (mechanism, numbers) of `FiredMechanisms`, in the order of the
model. It reads the events of `_poisson_reference` and draws what they leave open from the stream of the lists.
"""

from fractions import Fraction

from sdim import _poisson_plan as plan
from sdim._poisson_rates import (FIXED, LINE, ONCE, RATE_BITS, Source, _add_row, event_sources, neg_log_ratio,
                                 subgroup_rate)
from sdim._poisson_tables import choice_table, count_table
from sdim._primes import isprime
from sdim.dem import DetectorErrorModel, _stream_key

from . import _poisson_reference as reference
from ._poisson_reference import MASK, Generator, choose


class OfMechanism(Source):
    """A source that knows its mechanism."""


def frozen(row):
    return tuple(sorted(row.items()))


def combination(factors, rows, q):
    out = {}
    for factor, row in zip(factors, rows, strict=True):
        _add_row(out, dict(row), factor, q)
    return out


class Mechanism:
    """The generators of a mechanism, what they can make, and the rows of its table."""

    def __init__(self, number, mechanism, q):
        self.number, self.q, self.table = number, q, mechanism.table
        self.probability = mechanism.probability
        self.generators = [combination([1], [g], q) for g in mechanism.generators]
        self.listed = any(map(len, mechanism.generators))
        self.basic, self.kernel = [], []
        self.reduced = []       # (row, its coefficients over the generators), each with a pivot of its own
        n = len(self.generators)
        for g, generator in enumerate(self.generators):
            unit = [int(i == g) for i in range(n)]
            if isprime(q):
                rest, made = self.reduce(generator)
                left = [(u - m) % q for u, m in zip(unit, made)]
            else:
                rest, left = generator, unit
            if not rest:
                self.kernel.append(left)
                continue
            self.basic.append(g)
            if isprime(q):
                inverse = pow(rest[min(rest)], -1, q)
                self.reduced.append(({t: v * inverse % q for t, v in rest.items()}, [v * inverse % q for v in left]))
        self.effects = {}
        if self.table is not None:
            for k, (row, p) in enumerate(zip(self.table.coefficients.tolist(), self.table.probabilities.tolist())):
                if p > 0:
                    effect = frozen(self.effect(row, self.generators))
                    self.effects.setdefault(effect, []).append((k, Fraction(p)))

    def effect(self, factors, rows):
        """
        What tells the rows of a table apart: what they add, or at composite q their coefficients on the generators
        that aren't empty.
        """
        if isprime(self.q):
            return combination(factors, rows, self.q)
        if rows is self.generators:
            factors = [factors[g] for g in self.basic]
        return {g: factor for g, factor in enumerate(factors) if factor}

    def reduce(self, row):
        """What is left of a row, and the coefficients of what was taken away."""
        row, made = dict(row), [0] * len(self.generators)
        for other, how in self.reduced:
            factor = row.get(min(other), 0)
            if factor:
                _add_row(row, other, -factor, self.q)
                made = [(m + factor * h) % self.q for m, h in zip(made, how)]
        return row, made

    def solution(self, source, factors):
        """The coefficients over basic generators that add what an event of the source added."""
        if not isprime(self.q):
            out = [0] * len(self.generators)
            for g, factor in zip(self.basic, factors, strict=True):
                out[g] = factor
            return out
        rest, made = self.reduce(combination(factors, source.rows, self.q))
        assert not rest
        return made

    def steps(self):
        """The value steps of an event of the mechanism."""
        if self.table is not None:
            return int(any(len(rows) > 1 for effect, rows in self.effects.items() if effect))
        return -(-len(self.kernel) // plan.values_per_word(self.q))

    def free(self, words):
        """A uniform solution of "adds nothing"."""
        out, values = [0] * len(self.generators), []
        for word in words:
            for _ in range(plan.values_per_word(self.q)):
                values.append(word * self.q >> 64)
                word = word * self.q & MASK
        for c, row in zip(values, self.kernel):
            out = [(o + c * v) % self.q for o, v in zip(out, row)]
        return out

    def row(self, effect, word):
        """A row of the table with this effect."""
        rows = self.effects[effect]
        if len(rows) == 1:
            return rows[0][0]
        scale = max(p.denominator for _, p in rows)
        return rows[choose(choice_table([int(p * scale) for _, p in rows]), word)][0]

    def zero_rate(self):
        """The rate of the events that add nothing and that the first draw leaves out: 0 for none, None for sure."""
        if not self.listed or self.probability <= 0:
            return 0
        if self.table is None:
            rate, rank = subgroup_rate(self.probability), len(self.basic)
            if rank > 1 or (rate is None and rank == 1):
                return 0
            return rate if rate is None else rate // self.q ** rank
        zero = sum(p for _, p in self.effects.get((), []))
        if zero == 0:
            return 0
        rest = 1 - sum(p for effect, rows in self.effects.items() if effect for _, p in rows)
        return None if zero >= rest else neg_log_ratio((rest - zero).numerator * rest.denominator,
                                                       rest.numerator * (rest - zero).denominator)


def zero_blocks(mechanisms, shots, q):
    """The mechanisms with zero events, as blocks of (mechanism, rate, value steps)."""
    found = []
    for m in mechanisms:
        rate = m.zero_rate()
        if rate == 0:
            continue
        steps = m.steps() if m.table is None else int(len(m.effects[()]) > 1)
        found.append(((rate is None, m.table is not None, steps), m, rate))
    out, last, mean = [], None, 0
    for key, m, rate in sorted(found, key=lambda item: item[0]):
        full = rate is None or len(out[-1] if out else ()) == plan.MAX_BLOCK_WORK // shots
        if key != last or full or (mean + rate) * shots > plan.MAX_BLOCK_EVENTS << RATE_BITS:
            out.append([])
            mean = 0
        out[-1].append((m, rate, key[2]))
        mean += rate or 0
        last = key
    return out


def zero_events(block, generator, shots):
    """The events of a block of `zero_blocks` in a tile, as (mechanism, shot, words)."""
    every, steps = block[0][1] is None, block[0][2]
    word = generator.step()[0]
    n = shots
    if not every:
        counts = count_table(shots * sum(rate for _, rate, _ in block))
        n = counts.first + sum(int(c) <= word for c in counts.thresholds)
        table = choice_table([rate for _, rate, _ in block])
    for i in range(0, n, 8):
        batch = i // 8
        if batch % 4 == 0:
            where = generator.step()
        picks = generator.step()
        values = [generator.step() for _ in range(steps)]
        for lane in range(min(8, n - i)):
            shot = i + lane if every else (where[lane] >> 16 * (batch % 4)) % shots
            yield block[0 if every else choose(table, picks[lane])][0], shot, [v[lane] for v in values]


def tile(mechanisms, sources, key, stream, number, n, q):
    """For each shot of a tile a dict from fired mechanisms to their numbers."""
    shots = plan.tile_shots(n, q)
    parts, zeros = reference.blocks(sources, shots, q), zero_blocks(mechanisms, shots, q)
    each = len(parts) + len(zeros)
    drawn = [{} for _ in range(shots)]      # the coefficients of a mechanism
    tables = [{} for _ in range(shots)]     # what the events of a table added, and the words of its first event
    for b, block in enumerate(parts):
        steps = max(mechanisms[s.mechanism].steps() for s in block)
        marks = Generator(key, plan.FIRED_STREAM, number * each + b)
        first = Generator(key, stream, number * len(parts) + b)
        words, batch = [], -1
        for i, source, shot, factors in reference.numbered_events(block, first, shots, q):
            while batch < i // 8:
                words, batch = [marks.step() for _ in range(steps)], batch + 1
            mine, m = [w[i % 8] for w in words], mechanisms[source.mechanism]
            if m.table is not None:
                effect, word = tables[shot].get(m.number, ({}, mine))
                effect = dict(effect)
                _add_row(effect, m.effect(factors, source.rows), 1, q)
                tables[shot][m.number] = effect, word
                continue
            made = [(a + c) % q for a, c in zip(m.solution(source, factors), m.free(mine[:m.steps()]))]
            old = drawn[shot].get(m.number, [0] * len(made))
            drawn[shot][m.number] = [(a + c) % q for a, c in zip(old, made)]
    for shot, found in enumerate(tables):
        for number_, (effect, word) in found.items():
            if effect:
                drawn[shot][number_] = [mechanisms[number_].row(frozen(effect), (word + [0])[0])]
    for b, block in enumerate(zeros):
        generator = Generator(key, plan.FIRED_STREAM, number * each + len(parts) + b)
        for m, shot, words in zero_events(block, generator, shots):
            if m.table is not None:
                drawn[shot].setdefault(m.number, [m.row((), (words + [0])[0])])
                continue
            made = m.free(words)
            old = drawn[shot].get(m.number, [0] * len(made))
            drawn[shot][m.number] = [(a + c) % q for a, c in zip(old, made)]
    return drawn


def parts_of(dem):
    q = int(dem.dimension)
    mechanisms = [Mechanism(i, m, q) for i, m in enumerate(dem.mechanisms)]
    sources = []
    for i, m in enumerate(dem.mechanisms):
        for source in event_sources(DetectorErrorModel(q, dem.num_detectors, dem.num_observables, [m])):
            sources.append(OfMechanism(*source))
            sources[-1].mechanism = i
    return mechanisms, sources


def lists(dem, seed, shots, first=0, stream=plan.DEM_STREAM):
    """The lists of shots first .. first + shots - 1 of the stream of a seed."""
    q, n = int(dem.dimension), dem.num_detectors + dem.num_observables
    mechanisms, sources = parts_of(dem)
    key, size = _stream_key(seed), plan.tile_shots(n, q)
    out = []
    for number in range(first // size, -(-(first + shots) // size)):
        out += tile(mechanisms, sources, key, stream, number, n, q)
    skip = first % size
    return [[(m, tuple(shot[m])) for m in sorted(shot)] for shot in out[skip:skip + shots]]
