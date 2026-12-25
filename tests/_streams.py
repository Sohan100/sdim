"""
Which random streams the samplers draw from in this run, and the marks of the tests that hold for one only.

`sdim._streams.EVENTS` and `COMPOSITE` turn on the noise events, and are on by default. `sdim.frame_chain.ENABLED` and `sdim.dem._CHAIN_STREAM` turn on the
chain streams of the frame samplers and of the DEM sampler. A seed gives other rows on them, so a test of seeded rows, or
of the steps that a stream takes, runs on its own stream. `tests/test_chain_streams.py` runs the files with such tests
again with both chain streams on.
"""

import sys

import pytest

from sdim import _streams, dem

DEM_CHAIN = dem._CHAIN_STREAM

dem_default_only = pytest.mark.skipif(DEM_CHAIN, reason="a test of the DEM sampler's default stream")
dem_chain_only = pytest.mark.skipif(not DEM_CHAIN, reason="a test of the chain stream")


def switched(events: bool | None = None, frame_chain: bool = False, dem_chain: bool = False) -> str:
    """Code for the start of a new process that turns the streams on or off. events=None leaves the default."""
    lines = [] if events is None else [
        f"import sdim._streams; sdim._streams.EVENTS = sdim._streams.COMPOSITE = {bool(events)}"]
    if frame_chain:
        lines.append("import sdim.frame_chain; sdim.frame_chain.ENABLED = True")
    if dem_chain:
        lines.append("import sdim.dem; sdim.dem._CHAIN_STREAM = True")
    return "\n".join([*lines, ""])


def own_streams() -> str:
    """switched() for the streams of this process."""
    chain = sys.modules.get("sdim.frame_chain")
    return switched(_streams.EVENTS, chain is not None and chain.ENABLED, dem._CHAIN_STREAM)
