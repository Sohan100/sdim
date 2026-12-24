"""
Which random numbers the samplers draw.

With EVENTS the samplers of `sdim.dem` and `sdim.program` draw noise events (docs/noise-events.md, docs/frame-events.md) and
the records of `sdim._measurement_records`. Without it they draw the streams of sdim 2.0, so a seed gives the rows of 2.0.2.
The law of a shot is the same either way. sdim reads EVENTS at every call. It is for the tests and for comparisons with 2.0.2,
and no part of the public interface.

The chain streams of `sdim.frame_chain.ENABLED` and `sdim.dem._CHAIN_STREAM`, which are off, go first.
"""

EVENTS = False
