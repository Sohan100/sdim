"""Defer Numba and dispatcher construction until a fallback kernel is needed."""

import functools
import os
import sys
from _thread import RLock

from ._locks import under_lock
from ._signals import raised_by_signal_handler


_env_jit_enabled = None
_no_jit_lock = RLock()


def _after_fork_child():
    global _no_jit_lock
    _no_jit_lock = RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


def _refresh_registries():
    # Numba reaches a kernel here through __getattr__ while it compiles a caller (types it, or
    # inlines it into an outside @njit), holding its compiler lock. Making the kernel can register
    # overloads midway through that compile (importing `_jit` registers `_jit_words`; shepherd's
    # first kernel registers `_certify`'s), after the caller's contexts were loaded, so load them
    # now. Contexts exist whenever a compile or cache load holds the lock, so this makes none that
    # would not be made anyway.
    from numba.core.compiler_lock import global_compiler_lock
    if global_compiler_lock.is_locked():
        from numba.core.registry import cpu_target
        cpu_target.typing_context.refresh()
        cpu_target.target_context.refresh()


def _resolution_lock(jit):
    # Disabled JIT only creates Python wrappers, so it need not take Numba's
    # compiler lock, which can be inherited locked by a forked child.
    if jit.numba.config.DISABLE_JIT:
        return _no_jit_lock
    # Numba makes its CPU contexts under a lock of their own and then takes its compiler lock.
    # Make them before the caller takes the compiler lock: making the first dispatcher under it
    # deadlocks with another thread's first numba.njit. Once made, reading them takes no lock.
    from numba.core.registry import cpu_target
    cpu_target.typing_context
    cpu_target.target_context
    return jit.global_compiler_lock


def _under_resolution(jit, work, *args):
    lock = _resolution_lock(jit)
    if lock is _no_jit_lock:
        return under_lock(lock, work, *args)
    return jit._under_compiler_lock(work, *args)


def jit_enabled():
    # Respect an existing config. For YAML or an invalid setting, let Numba
    # interpret it (including its own warnings) rather than guessing.
    # The environment's answer is read once, as Numba reads it once at import
    # (and again only when it compiles); decoders ask on every call.
    global _env_jit_enabled
    if "numba" not in sys.modules:
        if _env_jit_enabled is not None:
            return _env_jit_enabled
        if not os.path.isfile(".numba_config.yaml"):
            try:
                _env_jit_enabled = not int(os.environ.get("NUMBA_DISABLE_JIT", "0"))
                return _env_jit_enabled
            except ValueError:
                pass
    from numba import config
    return not config.DISABLE_JIT


def thread_count():
    """Numba's configured thread count without starting its pool."""
    if "numba" not in sys.modules and not os.path.isfile(".numba_config.yaml"):
        value = os.environ.get("NUMBA_NUM_THREADS")
        if value is None:
            if hasattr(os, "sched_getaffinity"):
                return max(1, len(os.sched_getaffinity(0)))
            return max(1, os.cpu_count() or 1)
        try:
            return max(1, int(value))
        except ValueError:
            pass
    import numba
    from numba.np.ufunc import parallel
    if getattr(parallel, "_is_initialized", False):
        # numba.get_num_threads() takes a lock of the process on every call. A signal handler that
        # raises can leave it held, and then the next call in another thread waits forever.
        count = getattr(parallel, "_get_num_threads", None) or numba.get_num_threads
        return max(1, int(count()))
    return max(1, int(numba.config.NUMBA_NUM_THREADS))


_checked_modules = set()


def _check_source(name: str) -> None:
    """
    Run when a module declares its first kernel, just after Python read its file. The sources of its
    package were recorded at the package's import; where this file is another one by now, the module
    holds other code than they say, and no kernel that depends on the package is loaded or saved.
    """
    # Only modules that declare a kernel come here. A module that holds only constants, such as
    # _poisson_rates.py, is not compared again: after an edit between the first kernel and its first
    # import, this process can load a kernel with the old constants, and the next one is right again.
    if name in _checked_modules:
        return
    _checked_modules.add(name)
    package = sys.modules.get(name.partition(".")[0])
    sources = getattr(package, "_SOURCES", None)
    path = getattr(sys.modules.get(name), "__file__", None)
    if not sources or not path or not path.endswith(".py"):
        return
    try:
        status = os.stat(path)
        found = (path, status.st_size, status.st_mtime_ns, status.st_ctime_ns)
    except OSError as caught:
        if raised_by_signal_handler(caught):
            raise
        found = None
    if found not in sources:
        package._SOURCES = False


class _Kernel:
    def __init__(self, func, options, cached):
        _check_source(func.__module__)
        functools.update_wrapper(self, func)
        self._options = options
        self._cached = cached
        self._dispatcher = None

    def resolve(self):
        if self._dispatcher is None:
            from . import _jit
            # Numba can also reach us under this reentrant lock while typing a
            # caller. Take no separate lock that could invert that order.
            _under_resolution(_jit, self._make, _jit)
        return self._dispatcher

    def _make(self, _jit):
        if self._dispatcher is None:
            func = self.__wrapped__
            if self._cached:
                dispatcher = _jit._kernel(func, **self._options)
            else:
                dispatcher = _jit.njit(**self._options)(func)
            self._dispatcher = dispatcher
            # Keep existing imports callable; subsequent module lookups
            # go straight to the dispatcher, including in hot loops.
            if func.__globals__.get(func.__name__) is self:
                func.__globals__[func.__name__] = dispatcher

    def __call__(self, *args, **kwargs):
        return self.resolve()(*args, **kwargs)

    def __getattr__(self, name):
        # Includes _numba_type_ when another kernel references this one.
        if name.startswith("__"):
            raise AttributeError(name)
        fresh = self._dispatcher is None
        dispatcher = self.resolve()
        if fresh:
            _refresh_registries()
        return getattr(dispatcher, name)


def _kernel(func=None, **options):
    if func is None:
        return functools.partial(_kernel, **options)
    return _Kernel(func, options, True)


def njit(**options):
    """The uncached, always-inlined helpers of the DEM kernels."""
    return lambda func: _Kernel(func, options, False)
