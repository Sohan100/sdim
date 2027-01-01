"""Private samplers for both xDEM encodings. Only explicit callers load the driver.

A file uses NumPy's firing subsets for the whole call and independent PCG64 coin streams.
An xDEM with explicit dimension uses the geometric walk of MagicSampler. See docs/design/gpu.md.
"""

from __future__ import annotations

import ctypes
import math
import operator
from contextlib import closing
from functools import lru_cache
from weakref import ref

import numpy as np

from . import _gpu
from ._geometric import _skip_unit
from ._lazy_jit import _kernel
from ._locks import under_lock
from ._magic_xdem import XdemModel, _check_threads, _fired, _mask_of
from .dem import _open_unit, _postselect_indices, _postselected

_BLOCK = 256
_PIECE_BYTES = 1 << 28


class XdemArgs(ctypes.Structure):
    """XdemArgs of native/src/gpu/xdem.cpp."""

    _fields_ = [(k, ctypes.c_uint64) for k in (
        "items shots words axes gauges stride first t_ptr t_idx e_ptr e_axis e_val x_ptr x_axis img gauge sign "
        "cuts lines states prefix scratch rows").split()]


class PackedLineArgs(ctypes.Structure):
    """PackedLineArgs of native/src/gpu/xdem.cpp."""

    _fields_ = [(k, ctypes.c_uint64) for k in (
        "items sources lane_bits detectors t_ptr t_idx first hits rows").split()]


class PackedReadoutArgs(ctypes.Structure):
    """PackedReadoutArgs of native/src/gpu/xdem.cpp."""

    _fields_ = [(k, ctypes.c_uint64) for k in (
        "items sources lane_bits detectors observables t_ptr t_idx first hits rows").split()]


def _check_columns(key, column, offsets, values, count, limit):
    if (count < 0 or len(offsets) != count + 1 or offsets[0] or int(offsets[-1]) != len(values)
            or (offsets[1:] < offsets[:-1]).any()):
        raise ValueError(f"invalid {key} firing ranges")
    if len(values) and int(values.max()) >= limit:
        raise IndexError(f"{column} outside its range of {limit} entries")


def _same_target_bytes(column, saved):
    # Exact contiguous int64 arrays export all their bytes as a simple
    # buffer. Equal lengths turn the prefix test into a full comparison.
    return type(saved) is bytes and len(saved) == column.nbytes and saved.startswith(column)


def _upload_columns(table, args, arrays, extra, previous):
    """Reuse an exact validated prefix of this allocation. Always refresh the firing columns."""
    from . import _magic_xdem as core

    direct = type(args) is PackedLineArgs or type(args) is PackedReadoutArgs
    keys = ("first", "hits") if direct else ("cuts", "lines")
    if (not np.little_endian or np.empty is not core._SHORT_EMPTY
            or (not direct and type(args) is not XdemArgs) or tuple(arrays) != ("t_ptr", "t_idx", *keys)
            or any(type(a) is not np.ndarray or a.ndim != 1 or a.dtype != "int64"
                   or not a.flags.c_contiguous for a in arrays.values())):
        return None
    ptr, idx, cuts, hits = arrays.values()
    n_ptr, n_idx = len(ptr), len(idx)
    fixed = 8 * (n_ptr + n_idx)
    if not (1 << 18) <= fixed <= (1 << 20):
        return None
    if direct:
        count, limit = args.sources, args.detectors + getattr(args, "observables", 0)
        rows, bound = count, args.items
    else:
        count, limit = n_ptr - 1, 64 * args.words
        rows, bound = extra // (8 * (args.words + 1)), count
    # Equality of bytes is required even for read-only views. An alias
    # may edit the underlying storage, including an interior CSR offset.
    layout = (type(args), count, limit, n_ptr, n_idx)
    reuse = (previous is not None and layout == previous[0] and table.base is not None
             and _same_target_bytes(ptr, previous[1]) and _same_target_bytes(idx, previous[2]))
    start = 0 if reuse else n_ptr + n_idx
    words = np.empty(start + len(cuts) + len(hits), dtype="uint64")
    if (words.shape != (start + len(cuts) + len(hits),) or words.dtype != "uint64"
            or not words.flags.c_contiguous or not words.flags.owndata):
        raise ValueError("invalid packed transfer buffer")
    if not reuse:
        a, b = words[:n_ptr], words[n_ptr:start]
        a[:] = ptr
        b[:] = idx
        _check_columns("t_ptr", "t_idx", a, b, count, limit)
        # Snapshot the actual transfer, never the mutable source arrays.
        previous = layout, a.tobytes(), b.tobytes()
    a, b = words[start:start + len(cuts)], words[start + len(cuts):]
    a[:] = cuts
    b[:] = hits
    _check_columns(*keys, a, b, rows, bound)
    base = table.room(fixed + a.nbytes + b.nbytes + extra)
    sent = base + fixed if reuse else base
    table.gpu.driver.cuMemcpyHtoD_v2(sent, words.ctypes.data, words.nbytes)
    args.t_ptr, args.t_idx = base, base + 8 * n_ptr
    setattr(args, keys[0], base + fixed)
    setattr(args, keys[1], base + fixed + a.nbytes)
    table.targets = previous
    return sent + words.nbytes


def _check_packed(args, arrays):
    """Check the actual unsigned upload, including any negative index that wrapped."""
    targets = args.detectors + (args.observables if type(args) is PackedReadoutArgs else 0)
    for key, column, limit in (("t_ptr", "t_idx", targets), ("first", "hits", args.items)):
        _check_columns(key, column, arrays[key], arrays[column], args.sources, limit)


def _upload(table, args, arrays, extra=0):
    """Copy the read-only columns with one allocation and one transfer."""
    if type(table) is _Scratch:
        # Every full upload can replace the prefix, even on a different
        # layout or an ineligible draw. Invalidate before touching the block.
        previous, table.targets = table.targets, None
        if extra and len(arrays["t_ptr"]) > 4096:
            end = _upload_columns(table, args, arrays, extra, previous)
            if end is not None:
                return end
    words = np.empty(sum(np.size(a) for a in arrays.values()), dtype=np.uint64)
    offsets = {}
    grouped = type(args) is XdemArgs
    checked = {} if grouped or type(args) in (PackedLineArgs, PackedReadoutArgs) else None
    at = 0
    for name, a in arrays.items():
        offsets[name] = at * 8
        end = at + np.size(a)
        words[at:end] = np.ravel(a)
        if checked is not None:
            checked[name] = words[at:end]
        at = end
    if checked is not None:
        if (words.shape != (at,) or words.dtype != np.uint64 or not words.flags.c_contiguous
                or not words.flags.owndata):
            raise ValueError("invalid packed transfer buffer")
        if grouped:
            sources = len(checked["t_ptr"]) - 1
            _check_columns("t_ptr", "t_idx", checked["t_ptr"], checked["t_idx"], sources, 64 * args.words)
            if extra:
                rows = extra // (8 * (args.words + 1))
                _check_columns("cuts", "lines", checked["cuts"], checked["lines"], rows, sources)
        else:
            _check_packed(args, checked)
    if extra:
        words = np.ascontiguousarray(words)
        base = table.room(words.nbytes + extra)
        table.gpu.driver.cuMemcpyHtoD_v2(base, words.ctypes.data, words.nbytes)
    else:
        base = table.copy_of(words)
    for name, offset in offsets.items():
        setattr(args, name, base + offset)
    return base + words.nbytes


def _pieces(gpu, args, arrays, shots, out, launch):
    """Keep static columns across pieces. Each attempt owns its stream, including on an interrupt."""
    # On Python 3.13 a signal at a loop's backward jump can miss the enclosing with.
    def draw(table):
        _upload(table, args, arrays)
        budget = min(_PIECE_BYTES, gpu.free_memory() // 8)
        file = isinstance(args, XdemArgs)
        # These ordinary host rows already belong to this call. A synchronous
        # download after the stream fence needs no extra pinned staging buffer.
        direct = getattr(gpu.driver, "cuMemcpyDtoH_v2", None)
        if not (type(out) is np.ndarray and out.ndim == 2 and out.flags.owndata and out.flags.c_contiguous
                and out.flags.writeable and out.dtype == (np.uint8 if file else np.uint32) and out.nbytes):
            direct = None
        block_bytes = out.strides[0] * _BLOCK + 8 * args.stride * (_BLOCK if file else 1)
        step = max(1, budget // max(block_bytes, 1))
        first = 0
        while first < shots:
            last = min(shots, first + _BLOCK * step)
            rows = out[first:last]
            args.shots = last - first
            blocks = -(-len(rows) // _BLOCK)
            size = 8 * args.stride * (len(rows) if file else blocks)
            try:
                with closing(_gpu.Memory(gpu)) as memory:
                    stream = memory.stream()
                    args.rows = memory.room(rows.nbytes)
                    args.scratch = memory.room(size)
                    if direct is None:
                        host = memory.pinned(rows.nbytes)
                    if rows.nbytes:
                        gpu.driver.cuMemsetD8Async(args.rows, 0, rows.nbytes, stream)
                    if file:
                        gpu.driver.cuMemsetD8Async(args.scratch, 0, size, stream)
                    launch(memory, stream, first, last, blocks)
                    if direct is None and rows.nbytes:
                        gpu.driver.cuMemcpyDtoHAsync_v2(host.ctypes.data, args.rows, rows.nbytes, stream)
                    gpu.driver.cuStreamSynchronize(stream)
                    if direct is None:
                        rows.view(np.uint8).reshape(-1)[:] = host
                    else:
                        direct(rows.ctypes.data, args.rows, rows.nbytes)
            except _gpu.GpuMemoryError:
                if blocks == 1:
                    raise
                step = blocks // 2
            else:
                first = last

    with gpu.current(), closing(_gpu.Memory(gpu)) as table:
        draw(table)


def _pcg_states(root, first, blocks):
    """Low and high halves of PCG64's state and increment before its first draw in each block."""
    mask = (1 << 64) - 1
    out = np.empty((blocks, 4), dtype=np.uint64)
    for i in range(blocks):
        child = np.random.SeedSequence(root.entropy, spawn_key=(*root.spawn_key, 1, first + i))
        state = np.random.PCG64(child).state["state"]
        x, y = state["state"], state["inc"]
        out[i] = x & mask, x >> 64, y & mask, y >> 64
    return out


def _indices(values, n, what):
    if len(values) and (values.min() < 0 or values.max() >= n):
        raise ValueError(f"{what} outside its range of {n} entries")


@_kernel(nogil=True)
def _group_lines(fs, first, shots):
    """From the shots of each line to the lines of each shot, in file order."""
    cuts = np.zeros(shots + 1, dtype=np.int64)
    for shot in fs:
        cuts[shot] += 1
    for shot in range(shots):
        cuts[shot + 1] += cuts[shot]
    # Each end becomes the start when all lines of its shot have been written.
    lines = np.empty_like(fs)
    for line in range(len(first) - 2, -1, -1):
        for k in range(first[line], first[line + 1]):
            shot = fs[k]
            cuts[shot] -= 1
            lines[cuts[shot]] = line
    return cuts, lines


_GROUP_LINES, _FIRED = _group_lines, _fired


def _plain_groups(fs, first, shots):
    """Transpose ordinary binary firings without loading the JIT on a native first call."""
    if (type(shots) is int and 0 <= shots <= 1 << 24 and _fired is _FIRED and _group_lines is not None
            and (_group_lines is _GROUP_LINES or _group_lines is _GROUP_LINES._dispatcher)
            and type(fs) is np.ndarray and type(first) is np.ndarray and fs.ndim == first.ndim == 1
            and fs.dtype == first.dtype == np.int64 and fs.flags.c_contiguous and first.flags.c_contiguous
            and fs.flags.aligned and first.flags.aligned):
        from ._backend import _native

        native = _native()
        group = getattr(native, "_xdem_group_lines", None)
        if group is not None and group is getattr(native, "_stock_xdem_group_lines", None):
            answer = group(fs, first, shots)
            if answer is not None:
                return answer
    return _group_lines(fs, first, shots)


def _retry_btpe(shots, rate, lo, hi, inc_lo, inc_hi):
    """Let this NumPy resolve one uncertain BTPE line on an independent stream."""
    from . import _magic_xdem as core

    scratch = core._GENERATOR(core._PCG64(0))
    state = scratch.bit_generator.state
    inc = inc_lo | (inc_hi << 64)
    state["state"].update(state=lo | (hi << 64), inc=inc)
    scratch.bit_generator.state = state
    k = scratch.binomial(shots, rate)
    after = scratch.bit_generator.state
    if after["has_uint32"] or after["uinteger"] or after["state"]["inc"] != inc:
        return None
    word = after["state"]["state"]
    return int(k), word & ((1 << 64) - 1), word >> 64


_RETRY_BTPE = _retry_btpe


def _offsets_from_state(draw, rng, shots, p):
    """Advance a private PCG64 only after a whole count vector has succeeded."""
    bitgen = rng.bit_generator
    saved = bitgen.state
    if saved.get("bit_generator") != "PCG64" or saved.get("has_uint32") != 0:
        return None
    state, inc = saved["state"]["state"], saved["state"]["inc"]
    mask = (1 << 64) - 1
    result = draw(shots, p, state & mask, state >> 64, inc & mask, inc >> 64, _RETRY_BTPE)
    if result is None:
        return None
    first, lo, hi = result
    saved["state"]["state"] = lo | (hi << 64)
    bitgen.state = saved
    return first


@lru_cache(maxsize=None)
def _large_draw_agrees(draw, prefix, version):
    """Exercise both count laws, the power-of-two prefix and the buffered tail."""
    from . import _magic_xdem as core

    for shots in (16384, 32768, 65536):
        p = np.resize(np.array([0.1, 2.2, 9.25, 19.8, 29.9]) / shots, 4096)
        p[::128] = np.resize(np.array([34.9, 113.47, 211.9]) / shots, 32)
        if shots == 65536:
            # The BTPE radius is at an integer boundary. Include a retry
            # and its successor in the whole-vector compatibility check.
            p[1] = 0.0010962705556834891
        ours, theirs = (core._GENERATOR(core._PCG64(shots)) for _ in range(2))
        first = _offsets_from_state(draw, ours, shots, p)
        if (first is None or not np.array_equal(np.diff(first), theirs.binomial(shots, p))
                or ours.bit_generator.state != theirs.bit_generator.state):
            return False
        hits = core._pcg_hits(prefix, ours, shots, 67)
        if (hits is None or not np.array_equal(hits, theirs.integers(0, shots, size=67, dtype=np.int64))
                or ours.bit_generator.state != theirs.bit_generator.state):
            return False
    return True


def _large_offsets(rng, shots, p):
    """Decline if even one of the CPU draw hooks, types or capabilities changed."""
    from . import _backend, _magic_xdem as core

    if (_retry_btpe is not _RETRY_BTPE or np.random.Generator is not core._GENERATOR
            or np.random.PCG64 is not core._PCG64
            or type(rng) is not core._GENERATOR or type(rng.bit_generator) is not core._PCG64
            or np.empty is not core._SHORT_EMPTY or _backend._native is not core._native
            or type(shots) is not int or shots not in (16384, 32768, 65536)
            or type(p) is not np.ndarray or p.ndim != 1 or not 4096 <= len(p) <= 262144
            or p.dtype != np.float64 or not p.flags.c_contiguous or not p.flags.aligned):
        return None
    hooks = (core._native, core._try_count_offsets, core._pcg_counts, core._pcg_hits, core._native_redraw,
             core._draws_as_choice, core._draws_as_binomial, core._pcg_compatible, core._hits_compatible)
    if any(f is not g for f, g in zip(hooks, core._BYTE_HOOKS, strict=True)):
        return None
    native = core._native()
    for name in ("_xdem_gpu_firing_offsets", "_xdem_pcg_shot_prefix", "xdem_count_offsets", "xdem_repeats", "xdem_redraw"):
        member = getattr(native, name, None)
        if member is None or member is not getattr(native, "_stock_" + name.lstrip("_"), None):
            return None
    draw = native._xdem_gpu_firing_offsets
    if draw is not getattr(native, "_stock_xdem_gpu_retry_offsets", None):
        return None  # Older private build without the optional retry argument.
    if (core._draws_as_binomial(native.xdem_count_offsets)
            and _large_draw_agrees(draw, native._xdem_pcg_shot_prefix, np.__version__)):
        return _offsets_from_state(draw, rng, shots, p)
    return None


_LARGE_OFFSETS = _large_offsets


def _indexed_draw(slot, native, rng, p):
    """Use only the existing checked NumPy law and an immutable GPU-local line index."""
    from . import _backend, _magic_xdem as core

    if (type(p) is not np.ndarray or not 4096 <= len(p) <= 131072 or p.dtype != np.float64
            or not p.flags.c_contiguous or not p.flags.aligned or np.empty is not core._SHORT_EMPTY
            or np.random.Generator is not core._GENERATOR or np.random.PCG64 is not core._PCG64
            or type(rng.bit_generator) is not core._PCG64 or _backend._native is not core._native
            or core._pcg_counts is not core._PCG_COUNTS):
        return None
    hooks = (core._native, core._try_count_offsets, core._pcg_counts, core._pcg_hits, core._native_redraw,
             core._draws_as_choice, core._draws_as_binomial, core._pcg_compatible, core._hits_compatible)
    if any(f is not g for f, g in zip(hooks, core._BYTE_HOOKS, strict=True)):
        return None
    indexed = getattr(native, "xdem_indexed_count_offsets", None)
    words = getattr(native, "_xdem_pcg_offsets", None)
    if (indexed is None or indexed is not getattr(native, "_stock_xdem_indexed_count_offsets", None)
            or words is None or words is not getattr(native, "_stock_xdem_pcg_offsets", None)
            or not core._draws_as_binomial(native.xdem_count_offsets)):
        return None

    def offsets(source, shots, rates):
        # No pointer to an editable array is retained. Both native calls
        # compare every current rate bit with the index before accepting it.
        out = np.empty(len(rates) + 1, dtype=np.int64)
        previous = slot.rates
        if type(previous) is native._XdemRateIndex:
            if (core._pcg_compatible(words, indexed, np.__version__)
                    and core._pcg_counts(words, source, shots, rates, out, previous)):
                return out
        else:
            previous = None
        # A changed rate, a buffered word or a delicate inversion boundary
        # uses a disposable stream. Refusal leaves the original untouched.
        trial = core._GENERATOR(core._PCG64(0))
        trial.bit_generator.state = source.bit_generator.state
        index = indexed(trial.bit_generator.capsule, trial.binomial, shots, rates, out, previous)
        if type(index) is not native._XdemRateIndex:
            return None
        slot.rates = index
        source.bit_generator.state = trial.bit_generator.state
        return out

    return offsets


def _short_from_state(draw, rng, shots, p):
    """Commit one complete ordinary GPU firing draw, including any saved upper word."""
    bitgen = rng.bit_generator
    saved = bitgen.state
    if saved.get("bit_generator") != "PCG64" or saved.get("has_uint32") != 0:
        return None
    state, inc = saved["state"]["state"], saved["state"]["inc"]
    mask = (1 << 64) - 1
    result = draw(shots, p, state & mask, state >> 64, inc & mask, inc >> 64, np.empty)
    if result is None:
        return None
    hits, first, lo, hi, held, word = result
    saved["state"]["state"] = lo | (hi << 64)
    # A zero-hit draw consumes no bounded integers. Its unused word
    # must survive too, even when has_uint32 is clear.
    if len(hits):
        saved["has_uint32"], saved["uinteger"] = held, word
    bitgen.state = saved
    return hits, first


@lru_cache(maxsize=None)
def _short_draw_agrees(draw, version):
    """Check the installed NumPy's counts, hit order, redraws and full final state."""
    from . import _magic_xdem as core

    from sys import modules

    # A hook installed before either SDIM import can already be in the
    # stock binding tuple. Check the original NumPy exports as well.
    base = modules.get("numpy._core" if version.startswith("2.") else "numpy.core")
    index = modules.get("numpy.lib._index_tricks_impl" if version.startswith("2.") else "numpy.lib.index_tricks")
    if type(base) is not type(np) or type(index) is not type(np):
        return False
    aliases = "ndarray float64 int64 uint8 empty zeros array array_equal asarray arange cumsum repeat multiply"
    if (any(name not in vars(base) or vars(base)[name] is not vars(np).get(name) for name in aliases.split())
            or vars(index).get("r_") is not vars(np).get("r_")):
        return False
    pieces = version.split(".")
    if len(pieces) != 3 or not all(p.isdecimal() for p in pieces):
        return False
    major, minor, patch = map(int, pieces)
    if not ((1, 23, 2) <= (major, minor, patch) < (1, 27, 0) or major == 2 and minor <= 5):
        return False
    for n, seed in ((3, 0), (31, 734), (256, 1), (1024, 2**64 - 1)):
        p = np.zeros(128)
        p[:8] = ([.125, .25, .5, .75, .875, .01, 0., 1.] if n == 256 else
                 [0., 1., .75/n, .125/n, 1. - .5/n, 2./n, min(8./n, .5), 1./n])
        child = np.random.SeedSequence(seed, spawn_key=(0,))
        a, b = core._GENERATOR(core._PCG64(child)), core._GENERATOR(core._PCG64(child))
        got = _short_from_state(draw, a, n, p)
        if got is None:
            return False
        counts = b.binomial(n, p)
        hits = b.integers(0, n, size=int(counts.sum()), dtype=np.int64)
        if not np.array_equal(got[1][1:], np.cumsum(counts)) or got[1][0]:
            return False
        # The cumulative check above covers every offset. Only the
        # first eight rates can fire. Avoid boxing long rows of shot IDs.
        starts = got[1][:9].tolist()
        for start, end in zip(starts[:-1], starts[1:], strict=True):
            count = end - start
            if count <= 1:
                continue
            row = hits[start:end]
            if count < 24:
                repeated = len(set(row)) < count
            else:
                seen = np.zeros(n, np.uint8)
                seen[row] = 1
                repeated = int(seen.sum()) < count
            if repeated:
                row[:] = b.choice(n, size=count, replace=False)
        if not np.array_equal(got[0], hits) or a.bit_generator.state != b.bit_generator.state:
            return False
    return True


def _short_gpu_draw(model, factory, rng, shots, p):
    """Small ordinary files with the exact stock draw and output hooks."""
    from . import _magic_xdem as core

    if (factory is not core._DEFAULT_RNG or type(rng) is not core._GENERATOR
            or type(rng.bit_generator) is not core._PCG64 or _fired is not core._REPEATED[0]
            or _plain_fired is not _LINE_INPUTS[0] or core._native is not core._ONE_NATIVE
            or p.dtype != np.float64 or not p.flags.c_contiguous or not p.flags.aligned):
        return None
    # Only a repeated file with its original workspace can use this.
    state = object.__getattribute__(model, "__dict__")
    if type(state) is not dict or any(type(k) is not str for k in state):
        return None
    slot = state.get("_gpu_workspace")
    if type(slot) is not _Slot or slot.model() is not model:
        return None
    native = core._native()
    if type(native) is not type(np):
        return None
    ext = vars(native)
    matches = ext.get("_stock_xdem_same_bindings")
    draw = ext.get("_stock_xdem_gpu_short_firings")
    if (matches is None or ext.get("_xdem_same_bindings") is not matches
            or draw is None or ext.get("_xdem_gpu_short_firings") is not draw
            or ext.get("xdem_redraw") is None or ext.get("xdem_repeats") is None
            or ext.get("xdem_redraw") is not ext.get("_stock_xdem_redraw")
            or ext.get("xdem_repeats") is not ext.get("_stock_xdem_repeats")):
        return None
    if not matches(core._DENSE_BINDINGS, state) or not core._unhooked() or core._replaced():
        return None
    table = state.get("lines", state.get("_view"))
    if type(table) is not core._LineTable:
        if (type(table) is not core._FullView or core._FullView.__base__ is not core._LineTable
                or vars(core._FullView).keys() != core._FULL_VIEW_FIELDS):
            return None
    if table._p is not p or not _short_draw_agrees(draw, np.__version__):
        return None
    return _short_from_state(draw, rng, shots, p)


def _plain_fired(model, factory, rng, shots, p):
    """Use the CPU's private repeated-rate draw only for an ordinary, unhooked table.

    A refused draw leaves the stream untouched for
    the usual NumPy draws, collision test and repeat draws in _fired.
    """
    fire = _fired
    if (type(shots) is int and 2 <= shots <= 1024 and type(p) is np.ndarray
            and p.ndim == 1 and 128 <= p.size < 4096 and fire is _FIRED and type(model) is XdemModel):
        small = _short_gpu_draw(model, factory, rng, shots, p)
        if small is not None:
            return small
    if ((2 <= shots <= 12000 or shots in (16384, 32768, 65536))
            and type(p) is np.ndarray and p.ndim == 1 and p.size >= 4096
            and fire is _FIRED and type(model) is XdemModel):
        from . import _magic_xdem as core

        if (factory is core._DEFAULT_RNG and type(rng) is core._GENERATOR
                and fire is core._REPEATED[0] and core._try_count_offsets is core._TRY_COUNT_OFFSETS
                and core._unhooked() and not core._replaced()):
            state = model.__dict__
            table = state.get("lines", state.get("_view"))
            if ("_arrays" not in state and (type(table) is core._LineTable or type(table) is core._FullView)
                    and getattr(table, "_p", None) is p):
                native = core._native()
                counts = getattr(native, "xdem_count_offsets", None)
                if counts is not None and counts is getattr(native, "_stock_xdem_count_offsets", None):
                    if shots <= 12000:
                        slot = state.get("_gpu_workspace")
                        if type(slot) is _Slot and slot.model() is model:
                            draw = _indexed_draw(slot, native, rng, p)
                            if draw is not None:
                                return fire(rng, shots, p, ranges=True, _gpu_offsets=draw)
                        return fire(rng, shots, p, ranges=True, _compact=True)
                    if _large_offsets is _LARGE_OFFSETS:
                        return fire(rng, shots, p, ranges=True, _gpu_offsets=_large_offsets)
    return fire(rng, shots, p, ranges=True)


# At most one idle allocation per repeatedly sampled compact model.
# Never retain a stream, mutable input, random state or result.
_SCRATCH_LIMIT = 2 << 20
_GPU_MEMORY = _gpu.Memory
_FREE_MEMORY = _gpu.Device.free_memory


class _Scratch:
    def __init__(self, gpu, capacity):
        self.gpu = gpu
        self.memory = _gpu.Memory(gpu)
        self.capacity = capacity
        self.base = None
        self.targets = None

    def room(self, size):
        if size > self.capacity:
            raise _gpu.GpuMemoryError("the packed GPU table grew during upload")
        if self.base is None:
            try:
                self.base = self.memory.room(self.capacity)
            except _gpu.GpuMemoryError:
                if self.capacity == size:
                    raise
                # Allow the exact request even when rounding up cost too much.
                self.memory.close()
                self.memory = _gpu.Memory(self.gpu)
                self.capacity = size
                self.base = self.memory.room(size)
        return self.base


def _large_owner(gpu):
    owner = vars(gpu).get("_xdem_large")
    return owner() if type(owner) is ref else owner


class _Slot:
    """Transfer ownership under the device lock. No lock across a draw."""
    def __init__(self, model, gpu):
        self.model, self.device = ref(model), ref(gpu)
        self.context = gpu._context
        self.idle = {}
        self.rates = None

    def resident(self, gpu, size, cap):
        """Take an existing reservation only. Never grow it on this route."""
        candidate = self.idle.get(0)
        if (type(candidate) is not _Scratch or candidate.gpu is not gpu or not candidate.base
                or not size <= candidate.capacity <= cap
                or (candidate.capacity > _SCRATCH_LIMIT and _large_owner(gpu) is not candidate)):
            return None
        # A competing draw may have taken the block or replaced it since
        # the size check. Only the identical, fully allocated block qualifies.
        block = under_lock(gpu._lock, self.idle.pop, 0, None)
        if block is candidate:
            return block
        if block is not None:
            block.memory.close()
        return None

    def take(self, gpu, size, limit):
        # A busy or competing model keeps its ordinary per-call policy.
        # This is only a hint. Publication rechecks the owner under lock.
        if size > _SCRATCH_LIMIT:
            owner = _large_owner(gpu)
            if owner is not None and owner is not self.idle.get(0):
                return None
        # Nothing reachable through the model while the block is in use.
        # A concurrent or reentrant draw gets its own allocation.
        block = under_lock(gpu._lock, self.idle.pop, 0, None)
        if block is not None:
            if size <= block.capacity <= limit:
                return block
            block.memory.close()
        return _Scratch(gpu, min(limit, (size + 65535) & ~65535))

    def _offer_large(self, block):
        owner = _large_owner(block.gpu)
        if owner is not None and owner is not block:
            return False
        # Only the model owns the block. Publish the weak reservation
        # before placing it there, so an interrupt cannot leave two owners.
        block.gpu._xdem_large = ref(block)
        return self.idle.setdefault(0, block) is block

    def give_back(self, block):
        # Publish only completed work. Once published, this thread must
        # never free the buffer, even when interrupted on return.
        if block.capacity > _SCRATCH_LIMIT:
            lock = block.gpu._lock
            # A callback inside another publication must not overtake it.
            if lock._is_owned() or not under_lock(lock, self._offer_large, block):
                block.memory.close()
        elif under_lock(block.gpu._lock, self.idle.setdefault, 0, block) is not block:
            block.memory.close()


def _workspace(model, gpu, size, cap=None, *, create=True):
    if (size > (_SCRATCH_LIMIT if cap is None else cap) or type(model) is not XdemModel or type(gpu) is not _gpu.Device
            or _gpu.Memory is not _GPU_MEMORY or _upload is not _LINE_INPUTS[3]
            or _plain_fired is not _LINE_INPUTS[0] or _plain_groups is not _LINE_INPUTS[1]
            or _fired is not _FIRED):
        return None
    from . import _magic_xdem as core

    if size > _SCRATCH_LIMIT:
        # Only the process's primary Device for this context may claim a
        # large reservation. Never initialize or rediscover a driver here.
        known = _gpu._found
        if known is None or not any(gpu is device for device in known[0]):
            return None
    if not core._unhooked() or core._replaced():
        return None
    state = model.__dict__
    table = state.get("lines", state.get("_view"))
    if (type(table) is not core._LineTable and type(table) is not core._FullView) or "_arrays" in state:
        return None
    slot = state.get("_gpu_workspace")
    if slot is None:
        if not create:
            return None
        # One-shot calls never retain an allocation. Do not store a
        # pointer on the device, in the module or in a global model map.
        state.setdefault("_gpu_workspace", _Slot(model, gpu))
        return None
    if (type(slot) is _Slot and slot.model() is model and slot.device() is gpu
            and slot.context == gpu._context):
        return slot
    return None


_RESIDENT_INPUTS = _workspace, _Slot.take, _Scratch.room


def _source_grid(shots, sources):
    """Enough lines to spread a short packed draw across more blocks."""
    return 1024 <= shots < 16384 and max(8192, 4 * shots) <= sources <= 65536


def _plain_piece(gpu, args, arrays, cuts, lines, out, obs=None, *, model=None):
    """Draw a whole ordinary file with one allocation. Return False to use the piecewise path."""
    driver = gpu.driver
    copy = getattr(driver, "cuMemcpyDtoH_v2", None)
    split = type(args) is PackedReadoutArgs
    direct = split or type(args) is PackedLineArgs
    if split:
        if (not args.observables or type(obs) is not np.ndarray or obs.dtype != np.uint8 or not obs.flags.c_contiguous
                or not obs.flags.writeable or not obs.flags.owndata or obs is out
                or obs.shape != (args.items, -(-args.observables // 8))):
            return False
    elif obs is not None:
        return False
    width = -(-args.detectors // 8) if direct else 8 * args.words
    if (copy is None or type(out) is not np.ndarray or out.dtype != np.uint8 or not out.flags.c_contiguous
            or not out.flags.writeable or not out.flags.owndata or out.shape[1:] != (width,)):
        return False
    if direct:
        if (args.items != len(out) or not width or not args.sources or args.lane_bits > 24
                or args.sources > 1 << 24 or not 1 <= args.items <= 1 << 24):
            return False
        # Atomic XOR can touch the whole last word, including the bytes past the final row.
        storage = (out.nbytes + (obs.nbytes if split else 0) + 3) & ~3
        columns = dict(arrays, first=cuts, hits=lines)
        kernel = "sdim_xdem_packed_readout" if split else "sdim_xdem_packed_lines"
    else:
        # Reserve the grouped kernel's rank word even without axes.
        storage = out.nbytes + 8 * len(out)
        columns = dict(arrays, cuts=cuts, lines=lines)
        kernel = "sdim_xdem_file"
    total = storage + 8 * sum(int(a.size) for a in columns.values())
    if total > _PIECE_BYTES:
        return False
    with gpu.current():
        cap = _SCRATCH_LIMIT
        # A long packed draw can outgrow the small buffer on output alone,
        # even with very few source lines. The device still has just one
        # large reservation, shared under the same memory and ownership limits.
        large = (total > cap and cap == 2 << 20 and direct
                 and (args.sources >= 4096 or args.items >= 65536) and type(gpu) is _gpu.Device)
        if large:
            cap = min(16 << 20, gpu.memory // 64)
        # Free memory limits new reservations. An existing reservation
        # already counts against it, and can serve the whole request even
        # if some other user of the device has consumed the remaining space.
        scratch = None
        if (type(model) is XdemModel and "_gpu_workspace" in vars(model)
                and type(gpu) is _gpu.Device and type(driver) is _gpu._Driver
                and "free_memory" not in vars(gpu) and _gpu.Device.free_memory is _FREE_MEMORY
                and driver.cuMemGetInfo_v2 is driver._memory_info
                and _workspace is _RESIDENT_INPUTS[0] and _Slot.take is _RESIDENT_INPUTS[1]
                and _Scratch.room is _RESIDENT_INPUTS[2]):
            slot = _workspace(model, gpu, total, cap, create=False)
            if slot is not None:
                scratch = slot.resident(gpu, total, min(cap, _PIECE_BYTES))
        if scratch is None:
            limit = min(_PIECE_BYTES, gpu.free_memory() // 8)
            if total > limit:
                return False
            if large:
                cap = min(cap, limit // 4)
            slot = _workspace(model, gpu, total, cap)
            scratch = slot.take(gpu, total, min(limit, cap)) if slot is not None else None
        success = False
        try:
            with closing(_gpu.Memory(gpu)) as memory:
                stream = memory.stream()
                try:
                    table = memory if scratch is None else scratch
                    args.rows = _upload(table, args, columns, storage)
                except _gpu.GpuMemoryError:
                    return False       # several small allocations may still fit
                if not direct:
                    args.scratch = args.rows + out.nbytes
                    args.items = args.shots = len(out)
                elif type(args) is PackedLineArgs and not args.lane_bits and _source_grid(args.items, args.sources):
                    # Only this kernel uses items solely as a work stride.
                    # All bounds, transfers and row addresses above used the
                    # true shot count. Never widen the two-plane stride.
                    args.items = args.sources
                driver.cuMemsetD8Async(args.rows, 0, storage, stream)
                _gpu.launch(gpu, gpu.kernel("xdem", kernel), args, stream)
                # Wait for this stream before a synchronous copy into ordinary NumPy memory.
                # On exceptions Memory.close drains it before releasing the allocation.
                driver.cuStreamSynchronize(stream)
                copy(out.ctypes.data, args.rows, out.nbytes)
                if split:
                    copy(obs.ctypes.data, args.rows + out.nbytes, obs.nbytes)
            success = True
        except _gpu.GpuMemoryError:
            if len(out) <= _BLOCK:
                raise
            return False
        finally:
            # Stream ownership is local to this call. It has been drained
            # and destroyed before the allocation can be published again.
            if scratch is not None:
                if success:
                    slot.give_back(scratch)
                else:
                    scratch.memory.close()
    return True


_LINE_INPUTS = _plain_fired, _plain_groups, _plain_piece, _upload


def _packed_lines(gpu, model, factory, nd, shots, arrays, fs, first, no=0):
    """Return packed detector and observable rows, or None to group by shot."""
    from . import _magic_xdem as core

    if (not np.little_endian or factory is not core._DEFAULT_RNG or _fired is not _FIRED
            or _plain_fired is not _LINE_INPUTS[0] or _plain_groups is not _LINE_INPUTS[1]
            or _plain_piece is not _LINE_INPUTS[2] or _upload is not _LINE_INPUTS[3]
            or _group_lines is None or (_group_lines is not _GROUP_LINES and _group_lines is not _GROUP_LINES._dispatcher)
            or np.empty is not core._SHORT_EMPTY or np.uint8 is not core._SHORT_U8
            or not core._unhooked() or core._replaced() or "_arrays" in model.__dict__):
        return None
    native = core._native()
    if getattr(native, "_xdem_group_lines", None) is not getattr(native, "_stock_xdem_group_lines", None):
        return None
    for a in (first, fs, arrays["t_ptr"], arrays["t_idx"]):
        if type(a) is not np.ndarray or a.ndim != 1 or a.dtype != np.int64 or not a.flags.c_contiguous:
            return None
    sources, width, obs_width = len(first) - 1, -(-nd // 8), -(-no // 8)
    # Limit the number of atomics. A dense file or a wide update uses one
    # exclusive worker per shot in the usual grouped kernel.
    if (sources < 32 or len(fs) > 8 * shots or len(arrays["t_idx"]) > 8 * sources
            or shots * (width + obs_width) > _PIECE_BYTES):
        return None
    split_at = 0
    if (no and not nd % 8 and shots * (width + obs_width) <= 1 << 20 and _source_grid(shots, sources)):
        # An integral detector byte count preserves every observable bit
        # in the joined row. Bound the extra host allocation for splitting.
        split_at = width
        nd, width, no = nd + no, width + obs_width, 0
    bits = ((shots - 1) // sources).bit_length()
    args = (PackedReadoutArgs(items=shots, sources=sources, lane_bits=bits, detectors=nd, observables=no)
            if no else PackedLineArgs(items=shots, sources=sources, lane_bits=bits, detectors=nd))
    out = np.empty((shots, width), dtype=np.uint8)
    obs = np.empty((shots, obs_width), dtype=np.uint8) if no else None
    if _plain_piece(gpu, args, arrays, first, fs, out, obs, model=model):
        if split_at:
            return out[:, :split_at].copy(), out[:, split_at:].copy()
        return out, obs if no else np.empty((shots, 0), np.uint8)
    return None


def _file(model, shots, seed, postselect, bit_packed, gpu):
    """XdemModel.sample, with a parallel law solve and one stream of pivot bits per 256 shots."""
    nd, no = model._readout_sizes()
    if nd < 0 or no < 0:
        raise ValueError("negative dimensions are not allowed")
    mask = _mask_of(postselect, nd)
    root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    factory = np.random.default_rng
    rng = factory(np.random.SeedSequence(root.entropy, spawn_key=(*root.spawn_key, 0)))
    p, extended, t_ptr, t_idx = model._arrays()
    if len(t_ptr) != len(p) + 1:
        raise ValueError("invalid t_ptr firing ranges")
    _indices(t_idx, nd + no, "target")
    arrays = dict(t_ptr=t_ptr, t_idx=t_idx)
    axes = gauges = 0
    words = max(1, -(-(nd + no) // 64))
    special = extended.any()
    if special:
        tables = model._kernel_tables((t_ptr, t_idx))
        names = "e_ptr e_axis e_val x_ptr x_axis img gauge sign".split()
        arrays.update(zip(names, tables[2:]))
        axes = len(arrays["sign"])
        _indices(arrays["e_axis"], axes, "exponent axis")
        _indices(arrays["x_axis"], axes, "X axis")
        # The kernel tables can compact the gauge indices. Size the workspace by the ones in use.
        for w, bits in enumerate(np.bitwise_or.reduce(arrays["gauge"], axis=0)):
            if bits:
                gauges = 64 * w + int(bits).bit_length()
        arrays["gauge"] = arrays["gauge"][:, :-(-gauges // 64)]
    stride = 1 + -(-axes // 8) + gauges * (words + -(-axes // 64) + -(-gauges // 64))
    args = XdemArgs(words=words, axes=axes, gauges=gauges, stride=stride)
    # For a seed of up to four words the pool after key 1 has a known number of mixing steps.
    # Other seeds get their NumPy states individually, including arbitrary spawn keys.
    if (gauges and type(root.entropy) is int and root.entropy.bit_length() <= 128
            and not root.spawn_key and shots <= _BLOCK << 32):
        arrays["prefix"] = np.random.SeedSequence(root.entropy, spawn_key=(1,)).pool
    packed = shots and nd and bit_packed is True and not special and type(model) is XdemModel
    plain = packed and not no
    split = packed and no and 1024 <= shots <= 1 << 24 and len(p) >= 32 and _plain_fired is _LINE_INPUTS[0]
    if plain or split:
        fs, first = _plain_fired(model, factory, rng, shots, p)
        if split or 16384 <= shots <= 1 << 24 or _source_grid(shots, len(p)):
            rows = _packed_lines(gpu, model, factory, nd, shots, arrays, fs, first, no)
            if rows is not None:
                return model._selected(*rows, mask, bit_packed)
    else:
        fs, first = _fired(rng, shots, p, ranges=True)
    cuts, lines = _plain_groups(fs, first, shots) if plain else _group_lines(fs, first, shots)
    del fs, first

    def launch(memory, stream, first, last, blocks):
        args.cuts = memory.copy_of(cuts[first:last + 1] - cuts[first])
        args.lines = memory.copy_of(lines[cuts[first]:cuts[last]])
        args.items = last - first
        _gpu.launch(gpu, gpu.kernel("xdem", "sdim_xdem_file"), args, stream)
        if gauges:
            args.first = first // _BLOCK
            if not args.prefix:
                args.states = memory.copy_of(_pcg_states(root, args.first, blocks))
            args.items = blocks
            _gpu.launch(gpu, gpu.kernel("xdem", "sdim_xdem_coins"), args, stream)

    out = np.empty((shots, words * 8), dtype=np.uint8)
    if plain and out.shape == (shots, words * 8) and (
            _plain_piece(gpu, args, arrays, cuts, lines, out, model=model)
            if _plain_piece is _LINE_INPUTS[2] else _plain_piece(gpu, args, arrays, cuts, lines, out)):
        # No shared byte with observables. Drop the kernel's whole-word padding.
        width = -(-nd // 8)
        if width in (2, 4) and shots >= 1024:
            # Copy one native-width value per shot instead of a 2-D byte slice.
            # Both views have the same byte order and no numeric conversion.
            item = np.uint32 if width == 4 else np.uint16
            det = np.empty((shots, width), dtype=np.uint8)
            det.view(item)[:, 0] = out.view(item)[:, 0]
        else:
            det = out if width == out.shape[1] else out[:, :width].copy()
        if nd % 8:
            det[:, -1] &= (1 << (nd % 8)) - 1
        return model._selected(det, np.empty((shots, 0), np.uint8), mask, bit_packed)
    _pieces(gpu, args, arrays, shots, out, launch)
    if bit_packed:
        from ._magic_xdem_kernel import split_packed
        det = np.zeros((shots, -(-nd // 8)), dtype=np.uint8)
        obs = np.zeros((shots, -(-no // 8)), dtype=np.uint8)
        split_packed(out, np.arange(shots, dtype=np.int64), nd, det, obs)
    else:
        rows = np.unpackbits(out, axis=1, count=nd + no, bitorder="little")
        det, obs = rows[:, :nd], rows[:, nd:]
    return model._selected(det, obs, mask, bit_packed)


class QxdemArgs(ctypes.Structure):
    """QxdemArgs of native/src/gpu/xdem.cpp."""

    _fields_ = [(k, ctypes.c_uint64) for k in (
        "items shots width axes gauges stride q nprime lam thresh bins fixed "
        "bin_ptr offset thin skip_ptr cuts always pack tables keep alias values "
        "ch_end run_of run_end prefix live phase img_ptr img_tgt img_val kap_ptr kap_col kap_val "
        "states scratch rows").split()]


@_kernel(nogil=True)
def _skip_cuts(lk, limit):
    """First 53-bit numerator giving a skip <= k, through the last possible skip in a block."""
    largest = _skip_unit(_open_unit(np.uint64(0)), lk, limit)
    n = limit if largest >= limit else int(largest)
    cuts = np.empty(n, dtype=np.uint64)
    for k in range(n):
        # exp only gives a starting guess. Check both sides with the sampler's rounded arithmetic.
        x = int(math.exp((k + 1) * lk) * (1 << 53))
        while x > 0 and _skip_unit(_open_unit(np.uint64(x - 1) << np.uint64(11)), lk, k + 1) < k + 1:
            x -= 1
        while x < (1 << 53) and _skip_unit(_open_unit(np.uint64(x) << np.uint64(11)), lk, k + 1) >= k + 1:
            x += 1
        cuts[k] = x
    return cuts


@_kernel(nogil=True)
def _thin_cuts(ptr, pmax, prob):
    """First numerator rejected by thinning. A bin maximum uses no draw at all."""
    cuts = np.full(len(prob), np.uint64(0xffffffffffffffff), dtype=np.uint64)
    for b in range(len(pmax)):
        for i in range(ptr[b], ptr[b + 1]):
            if prob[i] < pmax[b]:
                lo, hi = 0, 1 << 53
                while lo < hi:
                    mid = (lo + hi) // 2
                    if _open_unit(np.uint64(mid) << np.uint64(11)) * pmax[b] < prob[i]:
                        lo = mid + 1
                    else:
                        hi = mid
                cuts[i] = lo
    return cuts


def _pack_qubit_rows(rows: np.ndarray) -> np.ndarray:
    """Pack a detector or observable table of binary residues in little-endian order."""
    shots, width = rows.shape
    if shots < 1024 or not 2 <= width <= 4 or rows.dtype != np.uint8:
        from .magic import _pack_magic_rows

        return _pack_magic_rows(rows)
    # For very short rows, combine whole columns instead of packing each row separately.
    out = np.empty((shots, 1), dtype=np.uint8)
    out[:, 0] = rows[:, 0]
    for j in range(1, width):
        out[:, 0] |= rows[:, j] << j
    return out


def _qxdem(model, shots, seed, dtype, postselect, bit_packed, gpu):
    """Sample from a packed residue xDEM with the same 256-shot blocks as MagicSampler."""
    sampler = model.compile_sampler(seed, dtype)
    nd = sampler.num_detectors
    mask = None if postselect is None else _postselect_indices(postselect, nd)
    bp, pm, lk, info, info_p, always = sampler._arrays.bins
    pack, q, thresh, nprime, tables, keep, alias, values = sampler._arrays.walk
    if bit_packed and q != 2:
        raise ValueError(f"bit_packed rows need q = 2, not q = {q}")
    (width, _, lam, ch_end, run_of, _, run_end, prefix, _, live, phase, img_ptr, img_tgt, img_val,
     kap_ptr, kap_col, kap_val, _) = sampler._arrays.axes
    # Renumber only the columns used. Their order in each CSR row still sets the order of gauge draws.
    used, cols = np.unique(kap_col, return_inverse=True)
    gauges, axes = len(used), len(ch_end)
    # Per block, in uint64 words. Each axis has a total and a slot in the list of touched positions.
    stride = len(pm) + 2 * axes + gauges
    if q == 2:
        stride += axes + gauges * (-(-gauges // 64) + -(-axes // 64))
    else:
        # Pre-scale the image and gauge values for one Montgomery product, and lam for three.
        img_val = (img_val.astype(np.uint64) << 32) % np.uint64(q)
        kap_val = (kap_val.astype(np.uint64) << 32) % np.uint64(q)
        lam = (int(lam) << 96) % int(q)
    args = QxdemArgs(width=width, axes=axes, gauges=gauges, stride=stride, q=q, nprime=int(nprime),
                     lam=lam, thresh=int(thresh), bins=len(pm), fixed=len(always))
    thin = _thin_cuts(bp, pm, info_p[:, 1])
    skip_ptr = [0]
    cuts = []
    for b in range(len(pm)):
        limit = int(bp[b + 1] - bp[b]) * min(shots, _BLOCK)
        cuts.append(_skip_cuts(lk[b], limit))
        skip_ptr.append(skip_ptr[-1] + len(cuts[-1]))
    arrays = dict(bin_ptr=bp, offset=info[:, 0], thin=thin, skip_ptr=skip_ptr,
                  cuts=np.concatenate(cuts) if cuts else [], always=always, pack=pack,
                  tables=tables, keep=keep, alias=alias, values=values, ch_end=ch_end, run_of=run_of,
                  run_end=run_end, prefix=prefix % (4 if q == 2 else q), live=live, phase=phase,
                  img_ptr=img_ptr, img_tgt=img_tgt, img_val=img_val,
                  kap_ptr=kap_ptr, kap_col=cols, kap_val=kap_val)

    def launch(memory, stream, first, last, blocks):
        args.states = memory.copy_of(sampler._stream.states(first // _BLOCK, blocks))
        args.items = blocks
        _gpu.launch(gpu, gpu.kernel("xdem", "sdim_qxdem_sparse"), args, stream)

    out = np.empty((shots, width), dtype=np.uint32)
    _pieces(gpu, args, arrays, shots, out, launch)
    # The sampler already validated dtype. Packed qubits need only a byte per residue before filtering.
    rows = out.astype(np.uint8 if bit_packed else sampler.dtype, copy=False)
    result = rows[:, :nd], rows[:, nd:]
    if mask is not None:
        result = _postselected(result, mask)
    if bit_packed:
        result = tuple(_pack_qubit_rows(row) for row in result[:2]) + result[2:]
    return result


def _sample(model, shots, *, seed=None, dtype=None, postselect=None, bit_packed=False, threads=None, gpu=None):
    """Private single-call sampler. CPU thread count does not affect the device's block streams."""
    from .magic import MagicDetectorErrorModel

    shots = operator.index(shots)
    if shots < 0:
        raise ValueError(f"shots must be non-negative, not {shots}")
    _check_threads(threads)
    if gpu is None:
        gpu = _gpu.device()
    if isinstance(model, XdemModel):
        if dtype is not None:
            raise TypeError("XdemModel returns uint8 rows")
        return _file(model, shots, seed, postselect, bit_packed, gpu)
    if isinstance(model, MagicDetectorErrorModel):
        return _qxdem(model, shots, seed, np.int64 if dtype is None else dtype, postselect, bit_packed, gpu)
    raise TypeError("expected an XdemModel or MagicDetectorErrorModel")
