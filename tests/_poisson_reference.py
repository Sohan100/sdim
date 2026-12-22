"""
The event sampler of docs/noise-events.md in plain Python, small and slow: the reference of its kernels.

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


def sort_key(source):
    entries = sum(map(len, source.rows))
    rank = len(source.rows) if source.kind in (SPAN, ONCE) else 0
    return (source.rate is None, source.kind, rank, plan.size_class(entries), min(t for row in source.rows for t, _ in row))


def blocks(sources, shots):
    """The sources in blocks, as a list of lists."""
    out = []
    last = None
    mean = 0
    for source in sorted(sources, key=sort_key):
        key = sort_key(source)[:4]
        rate = source.rate or 0
        if (key != last or source.rate is None or len(out[-1]) == plan.MAX_BLOCK_WORK // shots
                or (mean + rate) * shots > plan.MAX_BLOCK_EVENTS << RATE_BITS):
            out.append([])
            mean = 0
        out[-1].append(source)
        mean += rate
        last = key
    return out


def value_steps(source, q):
    if source.kind == SPAN:
        return -(-len(source.rows) // plan.values_per_word(q))
    return 0 if source.kind == FIXED else 1


def coefficients(source, words, q):
    """The factor of each row of the source, from the words of the event's value steps."""
    if source.kind == FIXED:
        return [1]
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
    every = block[0].rate is None
    first = generator.step()
    if every:
        n = shots
        table = None
    else:
        counts = count_table(shots * sum(s.rate for s in block))
        n = counts.first + sum(int(c) <= first[0] for c in counts.thresholds)
        table = choice_table([s.rate for s in block])
    steps = value_steps(block[0], q)
    seen = set()
    for i in range(0, n, 8):
        batch = i // 8
        if batch % 4 == 0:
            where = generator.step()
        picks = generator.step()
        values = [generator.step() for _ in range(steps)]
        for lane in range(min(8, n - i)):
            shot = i + lane if every else (where[lane] >> 16 * (batch % 4) & 0xFFFF) % shots
            index = 0 if every else choose(table, picks[lane])
            if block[index].kind == ONCE:
                if (index, shot) in seen:
                    continue
                seen.add((index, shot))
            yield block[index], shot, coefficients(block[index], [v[lane] for v in values], q)


def tile(sources, key, stream, number, n, q):
    """The rows of one tile."""
    shots = plan.tile_shots(n, q)
    out = [[0] * n for _ in range(shots)]
    parts = blocks(sources, shots)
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
