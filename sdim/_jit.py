"""
The decorator of sdim's numba kernels.

Every cached kernel in the package is declared with `_kernel`, so all of them behave the same
when numba has nowhere to write its cache and when its JIT is switched off.

Kernels load from numba's cache through `_QuickLoadCache`, which skips numba's typing and lowering
registries, and into `_LazyLinkLibrary`s, which parse a kernel's LLVM bitcode only when a kernel
compiled later links it.  Both use numba internals, and so does `_CheckedCacheFile`, which reads
the cache files.  They are used only with the numba releases in `_TESTED_NUMBA` (0.57 to 0.68,
each tested), whose code for them is the same; with any other numba, or one missing an internal
they need, kernels load numba's own way.  The machine code is the same either way.
"""

import functools
import hashlib
import os as _os
import re
import sys
import threading
from _thread import RLock

import numba
import numpy as np
from numba import njit
from numba.core import sigutils
from numba.core.bytecode import FunctionIdentity
from numba.core.caching import FunctionCache, IndexDataCacheFile
from numba.core.compiler_lock import global_compiler_lock
from numba.core.dispatcher import Dispatcher
from numba.core.typing.templates import Signature

from . import _jit_words  # Register overloads before compiling any sampler.
from ._locks import under_lock
from ._signals import raised_by_signal_handler

try:
    from numba.core.runtime import rtsys as _rtsys
except ImportError:  # a numba without its runtime here loads every kernel the usual way
    _rtsys = None

try:
    from numba.core import codegen as _codegen
    _JITCodeLibrary = _codegen.JITCodeLibrary
except (ImportError, AttributeError):  # a numba without this JIT code library loads kernels the usual way
    _JITCodeLibrary = None

# The sdim release that saves a kernel, part of the mark of its numba cache (see `_cache_marks`).
# numba reads a saved kernel as current from its own source file alone: its time and size before
# numba 0.68, its contents from 0.68 on.  A function of another file that was compiled into the
# kernel can change while that file does not.  bump_version.sh writes the release here.
_CACHE_MARK = "2.0.1"


def _sources_unchanged(package: str) -> bool:
    """Whether the source files of an imported package are those that `package._SOURCES` recorded."""
    module = sys.modules.get(package)
    sources = getattr(module, "_SOURCES", None)
    if sources is None or sources is False:
        return sources is None
    return module._snapshot(_os.path.dirname(module.__file__)) == sources


@functools.cache
def _source_digest(package: str):
    """
    A digest of the names and contents of the source files of an imported package, so that two states
    of a checkout with one version number do not share saved kernels.  "" for a module without
    `_SOURCES`, and for a package that cannot be listed (a zip), whose release is then its only mark.
    None if a file cannot be looked at or is not the one the import found: the modules in memory may
    hold the code from before, which must not be saved under the mark of the new files.
    """
    module = sys.modules.get(package)
    sources = getattr(module, "_SOURCES", None)
    if sources is None:
        return ""
    if sources is False:
        return None
    root = _os.path.dirname(module.__file__)
    # A copy with only .pyc files has no sources to list, so such copies of one release share a mark.
    digest = hashlib.sha256()
    for path, size, *_ in sources:
        try:
            with open(path, "rb") as source:
                contents = source.read()
        except FileNotFoundError:
            return None
        digest.update(f"{_os.path.relpath(path, root)}\0{len(contents)}\0".encode())
        digest.update(contents)
    # Looked at after the reading, so that a change during it is seen too.
    return digest.hexdigest()[:16] if _sources_unchanged(package) else None


def _packages(module: str) -> tuple:
    """The packages whose sources a kernel of `module` depends on."""
    package = module.partition(".")[0]
    return ("sdim",) if package == "sdim" else ("sdim", package)


def _modules_match_sources(module: str) -> bool:
    """False once a module with kernels was found to be read from a changed file (see _lazy_jit)."""
    return all(getattr(sys.modules.get(package), "_SOURCES", None) is not False for package in _packages(module))


def _cache_marks(module: str) -> tuple:
    """
    What a saved kernel of `module` must have been saved under: sdim's release and files, and for a
    kernel of another package (shepherd) that package's release (its `_CACHE_MARK`) and files.
    Raises OSError if a source file has changed since the import.
    """
    marks = ()
    for package in _packages(module):
        digest = _source_digest(package)
        if digest is None:
            raise OSError(f"a source file of {package} changed after its import")
        release = _CACHE_MARK if package == "sdim" else getattr(sys.modules.get(package), "_CACHE_MARK", "")
        marks += (release, digest)
    return marks


def _mark_cache_file(cache_file, module: str) -> bool:
    """
    Puts the marks of `module` into numba's cache file of one of its kernels: into the stamp of the
    index, and into the names of the data files.  numba writes the index first and the data file
    after it, so with the old name the new index would for a moment, or for good if the process
    ends there, name the kernel that another release left.  Returns False where numba's object is
    not as expected, and the kernel must then go without the cache.
    """
    pattern = getattr(cache_file, "_data_name_pattern", None)
    if not (isinstance(pattern, str) and pattern.endswith(".{number:d}.nbc") and hasattr(cache_file, "_source_stamp")):
        return False
    try:
        marks = _cache_marks(module)
    except OSError as caught:
        if raised_by_signal_handler(caught):
            raise
        return False
    tag = hashlib.sha256(repr(marks).encode()).hexdigest()[:16]
    cache_file._data_name_pattern = pattern.replace(".{number:d}.nbc", f".{tag}.{{number:d}}.nbc")
    name = getattr(cache_file, "_data_name", None)
    if not (callable(name) and f".{tag}." in name(1)):
        return False
    cache_file._source_stamp = (cache_file._source_stamp, marks)
    return True


def _drop_other_marks(cache_file) -> None:
    """
    Removes the data files of this kernel that were saved under other marks, which the index no
    longer names: without this a checkout would keep one set for every state it has had.
    """
    pattern = cache_file._data_name_pattern
    current = pattern[:-len("{number:d}.nbc")]
    base = current.rstrip(".").rpartition(".")[0]
    data = re.compile(re.escape(base) + r"\.(?:[0-9a-f]{16}\.)?[0-9]+\.nbc")
    try:
        for name in _os.listdir(cache_file._cache_path):
            if data.fullmatch(name) and not name.startswith(current):
                _os.unlink(_os.path.join(cache_file._cache_path, name))
    except (OSError, AttributeError) as caught:  # another process removed one, or the folder cannot be written
        if raised_by_signal_handler(caught):
            raise
        pass

# Whether a kernel without the JIT is running on this thread, with overflow warnings off.
_quiet = threading.local()

# The numba releases (major, minor) whose internals `_QuickLoadCache`, `_CheckedCacheFile` and
# `_LazyLinkLibrary` were checked against: the steps of `FunctionCache.load_overload`, the cache
# files of `IndexDataCacheFile`, the machine-code branch of `JITCodeLibrary._unserialize` and the
# symbol lookups of the JIT engine.  Any other numba loads every kernel its own way.
_TESTED_NUMBA = {(0, minor) for minor in range(57, 69)}


def _numba_release():
    try:
        return tuple(int(part) for part in numba.__version__.split(".")[:2])
    except ValueError:
        return None


_TESTED = _numba_release() in _TESTED_NUMBA


def _under_compiler_lock(work, *args):
    """Hold numba's own RLock around our call, preserving the events of its compiler lock."""
    lock = getattr(global_compiler_lock, "_lock", None)
    if not _TESTED or type(lock) is not RLock:
        # A compiler lock whose internals we don't know must use numba's own protocol.
        with global_compiler_lock:
            return work(*args)
    from numba.core import event
    event.start_event("numba:compiler_lock")
    try:
        result = under_lock(lock, work, *args)
    finally:
        event.end_event("numba:compiler_lock")
    return result


# Whether this numba is one of those and has the two steps of `FunctionCache.load_overload` that
# `_QuickLoadCache` calls apart.  Without them every kernel loads the usual way.
_QUICK_LOAD = (_TESTED and _rtsys is not None and hasattr(_rtsys, "initialize")
               and callable(getattr(FunctionCache, "_load_overload", None))
               and callable(getattr(FunctionCache, "_guard_against_spurious_io_errors", None)))

# Whether this numba is one of those and reads its cache files as `_CheckedCacheFile` expects.
_CHECKED_FILES = (_TESTED and all(callable(getattr(IndexDataCacheFile, name, None))
                                  for name in ("load", "_load_index", "_load_data")))


# Whether this numba is one of those, and builds code libraries, unserializes cached ones and looks
# up their symbols as `_LazyLinkLibrary` expects.
_LAZY_LINK = (_JITCodeLibrary is not None
              and _TESTED
              and callable(getattr(getattr(_codegen, "ll", None), "parse_bitcode", None))
              and all(callable(getattr(_JITCodeLibrary, name, None)) for name in (
                  "_unserialize", "_get_module_for_linking", "get_pointer_to_function",
                  "enable_object_caching", "_set_compiled_object", "_finalize_final_module",
                  "_ensure_finalized"))
              and all(callable(getattr(getattr(_codegen, "JitEngine", None), name, None))
                      for name in ("_load_defined_symbols", "get_function_address")))


if _LAZY_LINK:
    class _LazyLinkLibrary(_JITCodeLibrary):
        """
        The code library of a kernel loaded from numba's cache, which parses its LLVM bitcode only
        when a kernel compiled later links it.

        numba's cache stores a kernel's machine code and the bitcode of its LLVM module.  Running the
        kernel needs only the machine code.  The bitcode is there to be linked into a kernel that
        calls this one and compiles later, yet numba parses it when it loads the kernel and walks
        it to record the kernel's symbols: about half the load time of a kernel.  This library keeps
        the bytes and parses them on the first link (`_get_module_for_linking`) instead.  It looks
        up the kernel's entry point in the JIT engine itself, which holds the machine code.
        """

        _linking_bitcode = None

        @classmethod
        def _unserialize(cls, codegen, state):
            name, kind, data = state
            if kind != "object":
                return super()._unserialize(codegen, state)
            # What JITCodeLibrary._unserialize does for machine code, without parsing the bitcode.
            object_code, linking_bitcode = data
            self = codegen.create_library(name)
            self.enable_object_caching()
            self._set_compiled_object(object_code)
            self._linking_bitcode = linking_bitcode
            self._finalize_final_module()
            return self

        def _parse_linking_bitcode(self):
            if self._linking_bitcode is None:
                return
            # One thread parses.  `_linking_bitcode` clears only once the engine lists the symbols,
            # since `get_pointer_to_function` asks the engine's list from then on.
            _under_compiler_lock(self._parse_locked)

        def _parse_locked(self):
            if self._linking_bitcode is not None:
                # numba's own llvmlite.binding, as in JITCodeLibrary._unserialize.
                self._shared_module = _codegen.ll.parse_bitcode(self._linking_bitcode)
                self._codegen._engine._load_defined_symbols(self._shared_module)
                self._linking_bitcode = None

        def _get_module_for_linking(self):
            self._parse_linking_bitcode()
            return super()._get_module_for_linking()

        def get_pointer_to_function(self, name):
            if self._linking_bitcode is None:
                return super().get_pointer_to_function(name)
            # The engine does not list this library's symbols yet; it finds them in the machine code.
            self._ensure_finalized()
            return self._codegen._engine.get_function_address(name)


def _holds_overload_of(data, sig) -> bool:
    """
    Whether `data`, a kernel's overload as numba's cache stores it, is the overload of the argument
    types `sig`.

    Args:
        data (tuple): The unpickled data file (`CompileResult._reduce`), which holds the
            overload's `Signature`.
        sig: The argument types, as `Dispatcher.compile` passes them to the cache.

    Returns:
        bool: False if the data holds a signature with other argument types.
    """
    args, _ = sigutils.normalize_signature(sig)
    for item in data:
        if isinstance(item, Signature):
            return tuple(item.args) == tuple(args)
    return True


class _RandomIds:
    """
    An endless iterator of random function ids from `_FIRST_RANDOM_ID` up, for numba's
    `FunctionIdentity`.

    numba tells two functions with the same qualified name and argument types apart by an id in
    their symbol names, and it counts the ids from 1 in every process.  The helpers of `np.sort` and
    `np.argsort` are such functions: both are closures named `partition`, `insertion_sort` and so on.
    One process can then save a kernel that sorts with the helper `partition` of id 24, and another
    process a kernel, or compile a function of the user, whose `partition` of id 24 is the one of
    `np.argsort`.  A process that has both gets one of the two for both names, and one of them
    returns wrong values without an error.

    Ids drawn from the operating system do not repeat across processes, forked ones included.
    """

    def __iter__(self):
        return self

    def __next__(self) -> int:
        return _FIRST_RANDOM_ID | int.from_bytes(_os.urandom(8), "little") >> 2


# The random ids are 62 random bits with this bit set, so an id below it is one that numba counted.
_FIRST_RANDOM_ID = 1 << 62

# The id in the symbol name of a compiled function (`itanium_mangler.mangle_identifier`), as the tag
# B<length>v<id>.
_ID_TAG = re.compile(r"B\d+v(\d+)(?=B|E|$)")

# Whether numba draws its function ids from `_RandomIds`.  Without it no kernel is saved.
_RANDOM_IDS = hasattr(FunctionIdentity, "_unique_ids")
if _RANDOM_IDS:
    FunctionIdentity._unique_ids = _RandomIds()


def _has_only_random_ids(library) -> bool:
    """
    Whether every function in the code library of a compiled kernel has a random id in its name.

    A helper that numba compiled before this module was imported has a counted id, and a kernel
    compiled later links that same helper.
    """
    if not _RANDOM_IDS:
        return False
    ids = [int(tag) for function in library._final_module.functions for tag in _ID_TAG.findall(function.name)]
    return bool(ids) and min(ids) >= _FIRST_RANDOM_ID


class _CheckedCacheFile(IndexDataCacheFile):
    """
    The index and data files of one kernel in numba's cache, where a file that cannot be used reads
    as a missing entry.

    numba raises when an index or data file does not unpickle, for example a file left empty or
    cut short by a full disk or a crash, and the kernel then fails on every call until the cache is
    deleted.  numba also trusts its index.  When two processes add entries to one kernel's index at
    the same moment, the index keeps one of them and both processes write the same data file.  The
    entry left can then name the data that the other process wrote, which holds the kernel for
    other argument types, and its machine code would run on arguments of the wrong types.

    Here an index that does not unpickle reads as empty, as numba reads the index of another numba
    release, and a data file that does not unpickle or holds the overload of other argument types
    reads as missing.  The kernel then compiles, and numba's save writes a new index or rewrites
    that data file.  Errors of the file system (OSError) are raised or handled as numba does.
    """

    def _load_index(self):
        try:
            return super()._load_index()
        except OSError:
            raise
        except Exception as caught:
            if raised_by_signal_handler(caught):
                raise
            return {}

    def load(self, key):
        try:
            data = super().load(key)
        except OSError:
            raise
        except Exception as caught:
            if raised_by_signal_handler(caught):
                raise
            return None
        if data is not None and not _holds_overload_of(data, key[0]):
            return None
        return data


class _QuickLoadCache(FunctionCache):
    """
    numba's on-disk cache of one kernel, which loads a cached kernel without loading all of numba.

    Before it loads a kernel from its cache, numba loads every typing and lowering registry it has
    (`BaseContext.refresh`), once per process: about 0.2 s, half of it importing scipy.linalg to
    look for BLAS.  A cached kernel is machine code and needs none of them.  It needs numba's
    runtime (NRT), whose functions its code calls, so this cache starts the runtime and then loads
    the kernel as numba does.  A kernel that is not in the cache compiles as before, and numba's
    compiler loads the registries itself then.

    The kernel's code library is a `_LazyLinkLibrary`, which parses the kernel's LLVM bitcode only
    if a kernel compiled later links it.  The cache reads its files through `_CheckedCacheFile`,
    which compiles the kernel again in place of an entry that it cannot use.

    Its index and the names of its data files hold the marks of `_cache_marks`, so a kernel that
    another sdim release or another state of the sources saved reads as missing.  They are made
    when the cache is first asked.  Where numba's cache file cannot take them, or a source file
    has changed since the import, nothing is loaded or saved, and no kernel is saved after a later
    change either.

    It saves only kernels whose functions all have random ids (`_RandomIds`), so no name in a saved
    kernel is the name of another function in the process that loads it.  A kernel that links a
    helper compiled before sdim's first kernel is not saved, and compiles again in each such process.
    """

    def __init__(self, py_func):
        super().__init__(py_func)
        self._module = py_func.__module__
        self._marked = None
        if _CHECKED_FILES and type(getattr(self, "_cache_file", None)) is IndexDataCacheFile:
            self._cache_file.__class__ = _CheckedCacheFile

    def _usable(self) -> bool:
        if self._marked is None:
            self._marked = _mark_cache_file(getattr(self, "_cache_file", None), self._module)
        return self._marked

    def save_overload(self, sig, data):
        # The sources once more: a module read after the first use of the cache holds the code of then.
        if (self._usable() and all(map(_sources_unchanged, _packages(self._module)))
                and _has_only_random_ids(data.library)):
            super().save_overload(sig, data)
            _drop_other_marks(self._cache_file)

    def load_overload(self, sig, target_context):
        if not (self._usable() and _modules_match_sources(self._module)):
            return None
        if not _QUICK_LOAD:
            return super().load_overload(sig, target_context)
        _rtsys.initialize(target_context)
        with self._guard_against_spurious_io_errors():
            return self._load_overload(sig, target_context)

    def _load_overload(self, sig, target_context):
        codegen = target_context.codegen()
        if (not _LAZY_LINK or "_library_class" in vars(codegen)
                or type(codegen)._library_class is not _JITCodeLibrary):
            return super()._load_overload(sig, target_context)
        # The JIT codegen is one object for the whole process.  It makes `_LazyLinkLibrary`s only
        # while this kernel loads, under the lock that every numba compile and load holds.
        return _under_compiler_lock(self._load_lazy, codegen, sig, target_context)

    def _load_lazy(self, codegen, sig, target_context):
        try:
            codegen._library_class = _LazyLinkLibrary
            result = super()._load_overload(sig, target_context)
        finally:
            if "_library_class" in codegen.__dict__:    # unless interrupted before the assignment
                del codegen._library_class
        return result


def _kernel(func=None, **options):
    """
    `njit(cache=True, **options)`, written `@_kernel` or `@_kernel(nogil=True)`.  The kernel
    compiles on its first call, or loads from numba's on-disk cache when an earlier process
    compiled it.  It loads through `_QuickLoadCache`, which skips the registries that numba loads
    before its first cache load in a process.

    numba picks the cache directory when the cache is made (NUMBA_CACHE_DIR, the package's
    __pycache__ or the user-wide cache directory) and raises RuntimeError if none of them is
    writable, for example for a read-only install with a read-only home directory.  The package
    must still import then, so the kernel goes without the cache and compiles again in each
    process.  Any other error is raised.

    With the JIT switched off (NUMBA_DISABLE_JIT=1) the kernel runs as plain Python on NumPy
    scalars.  Its uint64 arithmetic (the random number generators) wraps around as in compiled
    code, but NumPy warns about every such overflow, so it runs with overflow warnings off. Compiled
    code reports no underflow either, so a probability near zero raises nothing.
    """
    if func is None:
        return functools.partial(_kernel, **options)
    kernel = njit(**options)(func)
    if isinstance(kernel, Dispatcher):
        # What njit(cache=True) does (Dispatcher.enable_caching), with the quick-loading cache.
        try:
            kernel._cache = _QuickLoadCache(func)
        except RuntimeError as error:
            if "no locator available" not in str(error):
                raise
        return kernel

    @functools.wraps(func)
    def without_overflow_warnings(*args, **kwargs):
        # Kernels call each other for every random draw, and np.errstate costs more than most of
        # them, so only the outermost call sets it.
        if getattr(_quiet, "on", False):
            return func(*args, **kwargs)
        _quiet.on = True
        try:
            with np.errstate(over="ignore", under="ignore"):
                return func(*args, **kwargs)
        finally:
            _quiet.on = False

    return without_overflow_warnings
