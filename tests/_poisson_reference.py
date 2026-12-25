"""
The event sampler of docs/design/noise-events.md in plain Python, small and slow: the reference of its kernels.

It follows the text rule by rule, with Python integers, and shares with the kernels only the rates, the tables
(both tested on their own) and the constants. `rows(dem, seed, shots)` gives the first rows of the stream of a
seed, as lists of residues, detectors first.
"""

from sdim import _poisson_plan as plan
from sdim._poisson_rates import FIXED, LINE, ONCE, RATE_BITS, SPAN, event_sources
from sdim._poisson_tables import choice_table, count_table
from sdim.dem import _stream_key

MASK = (1 << 64) - 1


def mix(z):
    """The output function of SplitMix64."""
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & MASK
    z = (z ^ z >> 27) * 0x94D049BB133111EB & MASK
    return z ^ z >> 31


def rotl(x, k):
    return (x << k | x >> 64 - k) & MASK


class Generator:
    """Eight xoshiro256++ generators side by side. `step()` returns one word of each."""

    def __init__(self, key, stream, pair):
        start, gamma = key
        first = (1 << 63) + (stream << 61) + 32 * pair
        words = [mix(start + (first + k + 1) * gamma & MASK) for k in range(32)]
        self.lanes = [words[4 * lane:4 * lane + 4] for lane in range(8)]

    def step(self):
        out = []
        for s in self.lanes:
            out.append(rotl(s[0] + s[3] & MASK, 23) + s[0] & MASK)
            t = s[1] << 17 & MASK
            s[2] ^= s[0]
            s[3] ^= s[1]
            s[1] ^= s[2]
            s[0] ^= s[3]
            s[2] ^= t
            s[3] = rotl(s[3], 45)
        return out


def choose(table, word):
    """The choice of a word from a ChoiceTable."""
    rest = 64 - table.bits
    cell = word >> rest
    return cell if word & (1 << rest) - 1 < int(table.threshold[cell]) else int(table.alias[cell])


def in_field(source, q):
    """Whether the coefficients of a span are in the field of the shot."""
    return q == 2 and source.kind == SPAN and len(source.rows) <= plan.FIELD_ROWS


def sort_key(source, q):
    entries = [t for row in source.rows for t, _ in row]
    if in_field(source, q):
        rank, size = 0, len(set(entries))
    else:
        rank, size = len(source.rows) if source.kind in (SPAN, ONCE) else 0, len(entries)
    return (source.rate is None, source.kind, rank, plan.size_class(size))


class Block:
    """
    Sources that share a generator, from one class of rates or from several, each a list of sources.

    `largest` has the largest rate of each class in the whole model. `cells` has the cells of each of several classes,
    `cell` the rate that a cell stands for, and `mean` the rate of the candidates in one shot.
    """

    def __init__(self, classes, largest):
        self.classes, self.largest = classes, largest
        self.sources = [source for members in classes for source in members]
        self.every = self.sources[0].rate is None
        self.cells = self.cell = None
        if self.every:
            self.mean = 0
        elif len(classes) == 1:
            self.mean = len(self.sources) * largest[0]
        else:
            loads = [len(members) * most for members, most in zip(classes, largest)]
            self.cell = max(1, sum(loads) // (plan.CLASS_CELLS * len(classes)))
            self.cells = [-(-load // self.cell) for load in loads]
            self.mean = sum(self.cells) * self.cell

    def bound(self, number, source):
        """A candidate for this source of class `number` stays if the rest of its word is below this."""
        most = self.largest[number]
        if self.cells is None:
            if source.rate == most:
                return 1 << 64
            above, below = 1, most
        else:
            above, below = len(self.classes[number]), self.cells[number] * self.cell
        bits = most.bit_length()
        scale = min(MASK, (above << 63 + bits) // below)
        return max(1, min(MASK, ((source.rate << 64 >> bits) * scale) >> 63))

    def pick(self, word):
        """The number of the source that a word chooses, or None if the candidate does not stay."""
        number = before = 0
        if self.cells is not None:
            cell, word = word * sum(self.cells) >> 64, word * sum(self.cells) & MASK
            while cell >= self.cells[number]:
                cell -= self.cells[number]
                before += len(self.classes[number])
                number += 1
        members = self.classes[number]
        i, rest = word * len(members) >> 64, word * len(members) & MASK
        return before + i if rest < self.bound(number, members[i]) else None


def blocks(sources, shots, q, sort_key=sort_key):
    """The sources in blocks."""
    out = []
    events, most_sources = plan.MAX_BLOCK_EVENTS << RATE_BITS, plan.MAX_BLOCK_WORK // shots
    for key in sorted({sort_key(source, q) for source in sources}):
        group = [source for source in sources if sort_key(source, q) == key]
        if key[0]:
            out += [Block([[source]], None) for source in group]
            continue
        classes = {}
        for source in group:
            # e with 2**(e - 1) < rate <= 2**e.
            classes.setdefault((source.rate - 1).bit_length(), []).append(source)
        shared = []
        for _, members in sorted(classes.items(), reverse=True):
            largest = max(source.rate for source in members)
            if shots * len(members) * largest > events or len(members) > most_sources:
                step = max(1, min(most_sources, events // (shots * largest)))
                out += [Block([members[i:i + step]], [largest]) for i in range(0, len(members), step)]
            else:
                shared.append((members, largest))
        while shared:
            n = load = count = 0
            for members, largest in shared:
                n += len(members)
                if count and (shots * (load + len(members) * largest) > events or n > most_sources
                              or largest << plan.RATE_SPAN_BITS < load):
                    break
                load += len(members) * largest
                count += 1
            out.append(Block([members for members, _ in shared[:count]], [largest for _, largest in shared[:count]]))
            del shared[:count]
    return out


def value_steps(source, q):
    if in_field(source, q):
        return 0
    if source.kind == SPAN:
        return -(-len(source.rows) // plan.values_per_word(q))
    return 0 if source.kind == FIXED else 1


def coefficients(source, field, words, q):
    """The factor of each row of the source, from the field of the shot and the words of the event's value steps."""
    if source.kind == FIXED:
        return [1]
    if in_field(source, q):
        return [field >> plan.COEFFICIENT_BIT + t & 1 for t in range(len(source.rows))]
    if source.kind == LINE:
        return [1 + (words[0] * (q - 1) >> 64)]
    if source.kind == ONCE:
        return source.choices[choose(choice_table(source.weights), words[0])]
    out = []
    per_word = plan.values_per_word(q)
    for word in words:
        for _ in range(min(per_word, len(source.rows) - len(out))):
            out.append(word * q >> 64)
            word = word * q & MASK
    return out


def events(block, generator, shots, q):
    """The events of one tile and block that count, as (source, shot, factors), in order."""
    for _, source, shot, factors in numbered_events(block, generator, shots, q):
        yield source, shot, factors


def numbered_events(block, generator, shots, q):
    """`events` with the number of the candidate in front."""
    first = generator.step()
    if block.every:
        n = shots
    else:
        counts = count_table(shots * block.mean)
        n = counts.first + sum(int(c) <= first[0] for c in counts.thresholds)
    steps = value_steps(block.sources[0], q)
    seen = set()
    for i in range(0, n, 8):
        batch = i // 8
        if batch % 4 == 0:
            where = generator.step()
        picks = generator.step()
        values = [generator.step() for _ in range(steps)]
        for lane in range(min(8, n - i)):
            field = where[lane] >> 16 * (batch % 4) & 0xFFFF
            shot = i + lane if block.every else field % shots
            index = 0 if block.every else block.pick(picks[lane])
            if index is None:
                continue
            source = block.sources[index]
            if source.kind == ONCE:
                if (index, shot) in seen:
                    continue
                seen.add((index, shot))
            yield i + lane, source, shot, coefficients(source, field, [v[lane] for v in values], q)


def tile(sources, key, stream, number, n, q):
    """The rows of one tile."""
    shots = plan.tile_shots(n, q)
    out = [[0] * n for _ in range(shots)]
    parts = blocks(sources, shots, q)
    for b, block in enumerate(parts):
        pair = number * len(parts) + b
        assert pair < plan.MAX_PAIRS
        for source, shot, factors in events(block, Generator(key, stream, pair), shots, q):
            for factor, row in zip(factors, source.rows, strict=True):
                for target, value in row:
                    out[shot][target] = (out[shot][target] + factor * value) % q
    return out


def rows(dem, seed, shots, first=0, stream=plan.DEM_STREAM):
    """Rows first .. first + shots - 1 of the stream of a seed."""
    q, n = int(dem.dimension), dem.num_detectors + dem.num_observables
    sources, key, size = event_sources(dem), _stream_key(seed), plan.tile_shots(n, q)
    out = []
    for number in range(first // size, -(-(first + shots) // size)):
        out += tile(sources, key, stream, number, n, q)
    skip = first % size
    return out[skip:skip + shots]
