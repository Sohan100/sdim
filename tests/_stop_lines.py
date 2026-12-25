"""The lines of sdim at which the trace function of a test must not raise."""
import linecache

_KERNELS = "_jit.py", "_lazy_jit.py"


def keeps_a_lock(frame) -> bool:
    """
    Whether an exception of a trace function in this line can leave a lock of another package held, for which the later tests
    of the process then wait. The line of a `with` comes again on the way out, before the lock is given back, and a trace
    function raises there outside of the block. Python runs a signal handler right after a call, still inside of it.

    These are the lines that load kernels, under the compiler lock of numba, and the one that takes the lock of NumPy's
    global generator.
    """
    path = frame.f_code.co_filename
    return path.endswith(_KERNELS) or linecache.getline(path, frame.f_lineno).strip() == "with generator.lock:"
