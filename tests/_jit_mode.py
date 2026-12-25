"""
What the tests do with numba's JIT switched off (NUMBA_DISABLE_JIT=1).

sdim then runs its kernels as plain Python, so it leaves off the routes that are only fast compiled: the
compiled gate loop of the tableau, the fused reference shot of the frame sampler and its affine model.  A
test of one of those routes has nothing to check in this mode and is skipped.  Slow tests run a smaller size.
"""

import pytest

from sdim._lazy_jit import jit_enabled

JIT = jit_enabled()


def compiled_only(what: str):
    """A mark that skips a test of `what`, a route that sdim takes only with the JIT on."""
    return pytest.mark.skipif(not JIT, reason=f"checks {what}, which sdim leaves off with numba's JIT off")


def sized(full, small):
    """`full`, or with the JIT off the smaller `small`."""
    return full if JIT else small
