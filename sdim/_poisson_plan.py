"""
How the event sampler divides its work: shots into tiles, and sources into blocks.

`docs/design/noise-events.md` has the rules. The constants below are the only copy of them. Compiled kernels get
the finished plan and know none of these numbers. They are part of the seeded output of the engine.
"""

from __future__ import annotations

from functools import lru_cache

# A tile has at most this many shots, and its packed rows at most this many bytes.
MAX_TILE_SHOTS = 1 << 10
MAX_TILE_BYTES = 1 << 19
# A block has at most MAX_BLOCK_WORK / (shots of a tile) sources, and more than one source only while they have at most
# MAX_BLOCK_EVENTS events in a tile on average, each counted with the largest rate of its class.
MAX_BLOCK_WORK = 1 << 20
MAX_BLOCK_EVENTS = 1 << 14
# A class of rates joins a block only while its largest rate times 2**RATE_SPAN_BITS reaches the sum of the block.
RATE_SPAN_BITS = 32
# A block of several classes has about CLASS_CELLS cells for each of them.
CLASS_CELLS = 16
# A generator has this many lanes, and one shot step serves this many batches of events.
LANES = 8
BATCHES = 4
# A pair of a tile and a block has a number below this.
MAX_PAIRS = 1 << 56
# The shot of an event is in the low bits of a field of 16 bits. At q = 2 the bits from COEFFICIENT_BIT on are the
# coefficients of a span with at most FIELD_ROWS rows.
COEFFICIENT_BIT = 12
FIELD_ROWS = 4
# The values of one word have at most 2**VALUE_BITS joint outcomes (but one value always fits).
VALUE_BITS = 32
# The streams of the seeding sequence: rows from a model, frame rows, T-gate circuits, fired lists.
DEM_STREAM, FRAME_STREAM, MAGIC_STREAM, FIRED_STREAM = range(4)


def value_bytes(q: int) -> int:
    """The bytes of one residue in a packed row at q > 2."""
    return 1 if q <= 1 << 8 else 2 if q <= 1 << 16 else 4


def row_bytes(n: int, q: int) -> int:
    """The bytes of a packed row of n detectors and observables: bits at q = 2, small integers otherwise."""
    return (n + 7) // 8 if q == 2 else n * value_bytes(q)


def tile_shots(n: int, q: int) -> int:
    """The shots of a tile for rows of n values."""
    shots = MAX_TILE_SHOTS
    while shots > 1 and shots * row_bytes(n, q) > MAX_TILE_BYTES:
        shots //= 2
    return shots


@lru_cache(maxsize=64)
def values_per_word(q: int) -> int:
    """How many uniform values below q one 64-bit word gives."""
    m = 1
    while q ** (m + 1) <= 1 << VALUE_BITS:
        m += 1
    return m


def size_class(entries: int) -> int:
    """The number of entries of a source, rounded up to 1, 2, 4, 6, 8, 16, 32, ..."""
    if entries <= 8:
        return entries + (entries & 1 if entries > 1 else 0)
    return 1 << (entries - 1).bit_length()
