"""
Which random numbers the samplers draw.

With EVENTS, which is on by default, the samplers of `sdim.dem` and `sdim.program` draw noise events (docs/design/noise-events.md,
docs/design/frame-events.md) and the records of `sdim._measurement_records`. Without it they draw the streams of sdim 2.0, so a
seed gives the rows of 2.0.2.
The law of a shot is the same either way. sdim reads EVENTS at every call. It is for the tests and for comparisons with 2.0.2,
and no part of the public interface.

The chain streams of `sdim.frame_chain.ENABLED` and `sdim.dem._CHAIN_STREAM`, which are off, go first.
"""

from ._primes import isprime

EVENTS = True

# Whether composite dimensions draw streams of their own as well. The frame shots then have one fixed reference shot (see
# `sdim.program.Program._composite_frame_shots`), a tableau shot runs by the prime powers of q (`Program._parted_shots`), and
# with EVENTS the samplers of noise events and records take composite q too. On by default and internal, as EVENTS is.
COMPOSITE = True

# Whether records of a prime q whose relations are too long come from frames that carry their own fills, on a reference shot whose
# random outcomes are all 0 (see "Frames with fills" in docs/design/measurement-records.md). The first row of a call is the one
# that the relations give. On by default and internal, as EVENTS is.
FRAMES = True


def events_at(dimension: int) -> bool:
    """
    Whether shots of this dimension draw noise events when EVENTS is on. The records, the detectors and the error models of
    a composite q change together, by COMPOSITE, so the detectors of a seed are always those of its records.
    """
    try:
        q = int(dimension)
        return isprime(q) or COMPOSITE and q > 1
    except (TypeError, ValueError, OverflowError):
        return False        # no number, and the samplers of 2.0 say what is wrong with it
