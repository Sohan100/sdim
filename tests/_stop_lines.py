"""The lines of sdim at which the trace function of a test must not raise."""
import ast
import inspect
import linecache

import sdim._backend
import sdim._gc
import sdim._locks

_KERNELS = "_jit.py", "_lazy_jit.py"


def _last_blocks(source) -> set:
    """(file, line) of what stands in the `finally` blocks of a module or function."""
    lines, first = inspect.getsourcelines(source)
    return {(inspect.getsourcefile(source), max(first, 1) + line - 1) for node in ast.walk(ast.parse("".join(lines)))
            if isinstance(node, ast.Try) and node.finalbody
            for line in range(node.finalbody[0].lineno, node.finalbody[-1].end_lineno + 1)}


# Where sdim gives back a lock of its own, switches the collector on or takes the shared fields away. A signal handler runs
# after a call, so not between the start of these blocks and what they do first. A trace function can raise there, and a
# later test then meets what is left.
GIVING_BACK = _last_blocks(sdim._locks) | _last_blocks(sdim._gc) | _last_blocks(sdim._backend.with_shared_fields)


def keeps_a_lock(frame) -> bool:
    """
    Whether an exception of a trace function in this line can leave something held, for which the later tests of the process
    then wait. The line of a `with` comes again on the way out, before the lock is given back, and a trace function raises
    there outside of the block. Python runs a signal handler right after a call, still inside of it.

    These are the lines that load kernels, under the compiler lock of numba, the one that takes the lock of NumPy's
    global generator, and those of GIVING_BACK.
    """
    path = frame.f_code.co_filename
    return (path.endswith(_KERNELS) or (path, frame.f_lineno) in GIVING_BACK
            or linecache.getline(path, frame.f_lineno).strip() == "with generator.lock:")
