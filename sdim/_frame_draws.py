"""
The constants of the random draws of a frame sampler that draws noise events.

`docs/design/frame-events.md` has the rules. The constants below are the only copy of them, and with those of
`sdim._poisson_plan` they are part of the seeded output of these draws.
"""

from __future__ import annotations

# A tile has the fewest shots, a power of two in this range, that hold MIN_EVENTS events on average.
MIN_TILE_SHOTS = 1 << 6
MAX_TILE_SHOTS = 1 << 10
MIN_EVENTS = 256
# A block has at most MAX_BLOCK_WORK / (shots of a tile) sources, and more than one source only while its mean
# number of candidates in a tile is at most MAX_BLOCK_EVENTS.
MAX_BLOCK_WORK = 1 << 20
MAX_BLOCK_EVENTS = 1 << 14
# A block of fills has this many fills, each with the values of FILL_SHOTS shots at a time.
FILL_BLOCK = 1 << 10
FILL_SHOTS = 1 << 6
# The forms of a source: X^a, Z^a, a uniform Pauli on one or two qudits, and first events. FIRST + V is the form
# of a first event with V value words.
FLIP, PHASE, ONE, TWO, FIRST = range(5)


def tile_shots(total: int, rate_bits: int) -> int:
    """The shots of a tile, from the sum of all rates in units of 2**-rate_bits."""
    shots = MIN_TILE_SHOTS
    while shots < MAX_TILE_SHOTS and shots * total < MIN_EVENTS << rate_bits:
        shots *= 2
    return shots


def rate_class(rate: int) -> int:
    """The integer e with 2**(e - 1) < rate <= 2**e."""
    return (rate - 1).bit_length()


def block_sources(largest: int, shots: int, rate_bits: int) -> int:
    """The number of sources in a block of a form and class whose largest rate is `largest`."""
    return max(1, min(MAX_BLOCK_WORK // shots, (MAX_BLOCK_EVENTS << rate_bits) // (shots * largest)))


def fill_words(values_per_word: int) -> int:
    """The words of one fill at q > 2 for FILL_SHOTS shots, from the number of digits that a word can give."""
    words = 8
    while FILL_SHOTS // words > values_per_word:
        words *= 2
    return words
