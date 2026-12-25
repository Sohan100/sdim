"""
Which random numbers the samplers draw.

With EVENTS the samplers of `sdim.dem` and `sdim.program` draw noise events (docs/noise-events.md, docs/frame-events.md) and
the records of `sdim._measurement_records`. Without it they draw the streams of sdim 2.0, so a seed gives the rows of 2.0.2.
The law of a shot is the same either way. sdim reads EVENTS at every call. It is for the tests and for comparisons with 2.0.2,
and no part of the public interface.

The chain streams of `sdim.frame_chain.ENABLED` and `sdim.dem._CHAIN_STREAM`, which are off, go first.
"""

from ._primes import isprime

EVENTS = False


def events_at(dimension: int) -> bool:
    """
    Whether shots of this dimension draw noise events when EVENTS is on. At composite q records come from the frames of
    sdim 2.0, which are faster there, and the detectors of a seed are those of its records. An error model at composite q
    has no native plan of events yet, so its first call would import numba.
    """
    try:
        return isprime(int(dimension))
    except (TypeError, ValueError, OverflowError):
        return False        # no number, and the samplers of 2.0 say what is wrong with it
