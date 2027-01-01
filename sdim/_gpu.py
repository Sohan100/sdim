"""
The GPUs of NVIDIA, through the CUDA driver. Internal, and nothing here runs unless a caller asks for a GPU.

The driver is a library with plain C functions (libcuda.so.1, nvcuda.dll) that comes with the GPU. `ctypes` loads it on the
first call, so sdim needs no CUDA toolkit, neither here nor in its build. The kernels are PTX files in `sdim/_gpu_ptx`, which
the driver compiles for its GPU. `docs/design/gpu.md` has the plan, and says how to add a kernel.

`available()`, `why_not()` and `devices()` never raise for a missing GPU. `device(number)` does, with the reason.
"""

from __future__ import annotations

import collections
import contextlib
import ctypes
import functools
import itertools
import operator
import os
import sys
import threading
import weakref
from pathlib import Path

import numpy as np

from ctypes import c_int, c_size_t, c_uint, c_uint64, c_void_p

from ._locks import under_lock

_LIBRARIES = ("nvcuda.dll",) if sys.platform == "win32" else ("libcuda.so.1", "libcuda.so")
_KERNELS = Path(__file__).with_name("_gpu_ptx")
# The work items of a group. The kernels do not depend on it.
_GROUP = 256
_OUT_OF_MEMORY = 2

# The arguments of the functions of the driver that sdim calls, by their names in the library.
_HANDLE = ctypes.POINTER(c_void_p)
_FUNCTIONS = {
    "cuInit": (c_uint,),
    "cuDriverGetVersion": (ctypes.POINTER(c_int),),
    "cuDeviceGetCount": (ctypes.POINTER(c_int),),
    "cuDeviceGet": (ctypes.POINTER(c_int), c_int),
    "cuDeviceGetName": (ctypes.c_char_p, c_int, c_int),
    "cuDeviceTotalMem_v2": (ctypes.POINTER(c_size_t), c_int),
    "cuDevicePrimaryCtxRetain": (_HANDLE, c_int),
    "cuCtxPushCurrent_v2": (c_void_p,),
    "cuCtxPopCurrent_v2": (_HANDLE,),
    "cuModuleLoadDataEx": (_HANDLE, ctypes.c_char_p, c_uint, ctypes.POINTER(c_int), ctypes.POINTER(c_void_p)),
    "cuModuleGetFunction": (_HANDLE, c_void_p, ctypes.c_char_p),
    "cuMemGetInfo_v2": (ctypes.POINTER(c_size_t), ctypes.POINTER(c_size_t)),
    "cuMemAlloc_v2": (ctypes.POINTER(c_uint64), c_size_t),
    "cuMemFree_v2": (c_uint64,),
    "cuMemAllocHost_v2": (_HANDLE, c_size_t),
    "cuMemFreeHost": (c_void_p,),
    "cuMemcpyHtoD_v2": (c_uint64, c_void_p, c_size_t),
    "cuMemcpyDtoH_v2": (c_void_p, c_uint64, c_size_t),
    "cuMemcpyDtoHAsync_v2": (c_void_p, c_uint64, c_size_t, c_void_p),
    "cuMemsetD8Async": (c_uint64, ctypes.c_ubyte, c_size_t, c_void_p),
    "cuStreamCreate": (_HANDLE, c_uint),
    "cuStreamDestroy_v2": (c_void_p,),
    "cuStreamSynchronize": (c_void_p,),
    "cuLaunchKernel": (c_void_p, *(c_uint,) * 7, c_void_p, ctypes.POINTER(c_void_p), c_void_p),
}

_CALL = operator.methodcaller("__call__")
# Runs an iterator to its end. Python looks for signals between its own instructions only, so with functions in C there is no
# Ctrl+C before the end.
drain = functools.partial(collections.deque, maxlen=0)


class GpuError(RuntimeError):
    """A GPU that is not there, or a call of the CUDA driver that failed."""


class GpuMemoryError(GpuError, MemoryError):
    """The memory of the GPU, or the host memory that the driver pins, is full."""


class _Driver:
    """The loaded driver library after cuInit. A call raises for every result but success."""

    def __init__(self):
        self.raw: dict = {}         # the functions without a check of the result
        errors = []
        for name in _LIBRARIES:
            try:
                library = ctypes.CDLL(name)
                break
            except OSError as error:
                errors.append(str(error))
        else:
            raise GpuError(f"the CUDA driver was not found ({errors[0]})")
        try:
            self._text = library.cuGetErrorString
            self._text.argtypes, self._text.restype = (c_int, ctypes.POINTER(ctypes.c_char_p)), c_int
            for name, arguments in _FUNCTIONS.items():
                if name == "cuMemcpyDtoH_v2" and not hasattr(library, name):
                    continue       # optional direct transfer into ordinary host memory
                function = getattr(library, name)
                function.argtypes, function.restype = arguments, c_int
                self.raw[name] = function
                setattr(self, name, self._checked(name, function))
        except AttributeError as error:
            raise GpuError(f"the CUDA driver is too old for sdim ({error})") from None
        self.library = library
        self._memory_info = self.cuMemGetInfo_v2
        self.cuInit(0)

    def _checked(self, name: str, function):
        def call(*arguments):
            result = function(*arguments)
            if result:
                text = ctypes.c_char_p()
                self._text(result, ctypes.byref(text))
                kind = GpuMemoryError if result == _OUT_OF_MEMORY else GpuError
                raise kind(f"{name} failed: {(text.value or b'unknown error').decode()} (CUDA error {result})")
        return call

    def number(self, function, kind=c_int, *arguments) -> int:
        value = kind()
        function(ctypes.byref(value), *arguments)
        return value.value

    def close(self, name: str, *arguments) -> None:
        """A call that gives something back. What it raises would hide the error that led here."""
        with contextlib.suppress(GpuError):
            getattr(self, name)(*arguments)


class Device:
    """One GPU. Its context is the primary one, which every CUDA library of the process shares."""

    def __init__(self, driver: _Driver, number: int):
        self.driver, self.number = driver, number
        self._id = driver.number(driver.cuDeviceGet, c_int, number)
        text = ctypes.create_string_buffer(256)
        driver.cuDeviceGetName(text, len(text), self._id)
        self.name = text.value.decode(errors="replace")
        self.memory = driver.number(driver.cuDeviceTotalMem_v2, c_size_t, self._id)
        # The garbage collector can give a Memory back in a thread that has the lock.
        self._lock = threading.RLock()
        self._context = None
        self._modules: dict = {}

    def __repr__(self) -> str:
        return f"<GPU {self.number}: {self.name}, {self.memory / 2 ** 30:.0f} GiB>"

    @contextlib.contextmanager
    def current(self):
        """The calling thread talks to this GPU in the block."""
        _check_process()
        under_lock(self._lock, self._retain)
        self.driver.cuCtxPushCurrent_v2(self._context)
        try:
            yield self
        finally:
            self.driver.close("cuCtxPopCurrent_v2", ctypes.byref(c_void_p()))

    def _retain(self) -> None:
        if self._context is None:
            self._context = self.driver.number(self.driver.cuDevicePrimaryCtxRetain, c_void_p, self._id)

    def kernel(self, module: str, name: str) -> int:
        """The kernel `name` of sdim/_gpu_ptx/<module>.ptx. Call it in a `current` block."""
        return under_lock(self._lock, self._kernel, module, name)

    def _kernel(self, module: str, name: str) -> int:
        loaded = self._modules.get(module)
        if loaded is None:
            text = (_KERNELS / f"{module}.ptx").read_bytes()
            loaded = self._load(module, text), {}
            self._modules[module] = loaded
        handle, kernels = loaded
        if name not in kernels:
            kernels[name] = self.driver.number(self.driver.cuModuleGetFunction, c_void_p, handle, name.encode())
        return kernels[name]

    def _load(self, module: str, text: bytes) -> int:
        log = ctypes.create_string_buffer(8192)
        # CU_JIT_ERROR_LOG_BUFFER and CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
        options, values = (c_int * 2)(5, 6), (c_void_p * 2)(ctypes.addressof(log), len(log))
        try:
            return self.driver.number(self.driver.cuModuleLoadDataEx, c_void_p, text, 2, options, values)
        except GpuError as error:
            said = log.value.decode(errors="replace").strip()
            raise type(error)(f"{error}, for {module}.ptx" + (f". The driver says: {said}" if said else "")) from None

    def free_memory(self) -> int:
        free, total = c_size_t(), c_size_t()
        self.driver.cuMemGetInfo_v2(ctypes.byref(free), ctypes.byref(total))
        return free.value


class Memory:
    """
    Memory of a GPU, pinned host memory and streams that are given back together, by `close` or with the object.

    `close` waits for the streams first, so nothing still writes to what it frees.
    """

    def __init__(self, gpu: Device):
        self.gpu = gpu
        self._held: list = []
        weakref.finalize(self, _give_back, gpu, self._held).atexit = False      # the process gives it back

    def close(self) -> None:
        _give_back(self.gpu, self._held)

    def _new(self, end: str, kind, make, *arguments) -> int:
        """What make(address, *arguments) writes to the address. The driver's function `end` gives it back."""
        # Ctrl+C can come right after the call, so the place of the handle is held before it.
        handle = kind()
        call = functools.partial(self.gpu.driver.raw[end], handle)
        call.end = end
        self._held.append(call)
        make(ctypes.byref(handle), *arguments)
        return handle.value

    def room(self, size: int) -> int:
        """The address of `size` bytes on the GPU, with any content."""
        return self._new("cuMemFree_v2", c_uint64, self.gpu.driver.cuMemAlloc_v2, max(8, size))

    def copy_of(self, array: np.ndarray) -> int:
        """The address of a copy of a C-contiguous array on the GPU."""
        array = np.ascontiguousarray(array)
        at = self.room(array.nbytes)
        if array.nbytes:
            self.gpu.driver.cuMemcpyHtoD_v2(at, array.ctypes.data, array.nbytes)
        return at

    def pinned(self, size: int) -> np.ndarray:
        """Bytes of the host that the GPU copies to at full speed. They live as long as this object."""
        at = self._new("cuMemFreeHost", c_void_p, self.gpu.driver.cuMemAllocHost_v2, max(1, size))
        return np.ctypeslib.as_array(ctypes.cast(at, ctypes.POINTER(ctypes.c_ubyte)), (size,))

    def stream(self) -> int:
        # The flag has to be 0. The launches then wait for the copies of `copy_of`, which can return before the data has arrived
        # when they come from ordinary memory of the host.
        return self._new("cuStreamDestroy_v2", c_void_p, self.gpu.driver.cuStreamCreate, 0)


def waits(gpu: Device, streams) -> map:
    """
    For `drain`, which then waits for all the streams. Make it before the work starts: drain(it) in a `finally` is one call
    without any instruction of Python, so Ctrl+C cannot end it early.
    """
    return map(gpu.driver.raw["cuStreamSynchronize"], streams)


def _give_back(gpu: Device, held: list) -> None:
    """Waits for the streams of `held` and gives everything in it back, also when Ctrl+C comes in between, which it raises."""
    if os.getpid() != _process:
        return      # they belong to the process that this one was forked from
    try:
        _free(gpu, held)
    finally:
        if held:
            _free(gpu, held)


def _free(gpu: Device, held: list) -> None:
    if not held:
        return
    with contextlib.suppress(GpuError), gpu.current():
        _free_current(gpu, held)


def _free_current(gpu: Device, held: list) -> None:
    # Run the comprehensions in a call so that an interrupt on a loop jump also restores the context on Python 3.13.
    held[:] = [call for call in held if call.args[0].value]         # not those of a call that failed
    drain(waits(gpu, [call.args[0] for call in held if call.end == "cuStreamDestroy_v2"]))
    # The last one leaves the list before it is called, so nothing is given back twice.
    drain(map(_CALL, map(held.pop, itertools.repeat(-1, len(held)))))


def launch(gpu: Device, kernel: int, arguments: ctypes.Structure, stream: int) -> None:
    """Starts a kernel whose one argument is a structure with the number of its work items in `items`."""
    groups = -(-arguments.items // _GROUP)
    if groups:
        pointers = (c_void_p * 1)(ctypes.addressof(arguments))
        gpu.driver.cuLaunchKernel(kernel, groups, 1, 1, _GROUP, 1, 1, 0, stream, pointers, None)


_lock = threading.RLock()
_process: int | None = None     # that called cuInit
_found: tuple | None = None     # the devices and why there are none


def _check_process() -> None:
    if _process is not None and os.getpid() != _process:
        raise GpuError("CUDA does not work in a process that was forked after its first use. Start processes with the "
                       "'spawn' or 'forkserver' method of multiprocessing.")


def _look() -> tuple:
    if _found is not None:
        _check_process()
        return _found
    return under_lock(_lock, _look_once)


def _look_once() -> tuple:
    global _process, _found
    if _found is None:
        process = os.getpid()
        try:
            driver = _Driver()
            made = [Device(driver, i) for i in range(driver.number(driver.cuDeviceGetCount))]
            found = made, None if made else "the CUDA driver has no GPU"
        except GpuError as error:
            process, found = None, ([], str(error))
        if _found is None:          # else a signal handler has looked in the meantime, and may use its devices
            _process, _found = process, found
    return _found


def available() -> bool:
    """Whether this process can use a GPU."""
    return why_not() is None


def why_not() -> str | None:
    """Why this process cannot use a GPU, or None if it can."""
    try:
        return _look()[1]
    except GpuError as error:
        return str(error)


def devices() -> list:
    """The GPUs, in the order of the driver (see CUDA_VISIBLE_DEVICES). Empty without one."""
    return list(_look()[0]) if available() else []


def device(number: int = 0) -> Device:
    """
    GPU `number`.

    Raises:
        GpuError: If there is none, with the reason.
    """
    reason = why_not()
    if reason is not None:
        raise GpuError(f"sdim cannot use a GPU: {reason}")
    found = _look()[0]
    if not 0 <= number < len(found):
        raise GpuError(f"there is no GPU {number}, only {len(found)} of them, counted from 0")
    return found[number]
