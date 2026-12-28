"""Private samplers for both xDEM encodings. Only explicit callers load the driver.

A file uses NumPy's firing subsets for the whole call and independent PCG64 coin streams.
An xDEM with explicit dimension uses the geometric walk of MagicSampler. See docs/design/gpu.md.
"""

from __future__ import annotations

import ctypes
import math
import operator
from contextlib import closing

import numpy as np

from . import _gpu
from ._geometric import _skip_unit
from ._lazy_jit import _kernel
from ._magic_xdem import XdemModel, _check_threads, _fired, _mask_of
from .dem import _open_unit, _postselect_indices, _postselected

_BLOCK = 256
_PIECE_BYTES = 1 << 28


class XdemArgs(ctypes.Structure):
    """XdemArgs of native/src/gpu/xdem.cpp."""

    _fields_ = [(k, ctypes.c_uint64) for k in (
        "items shots words axes gauges stride first t_ptr t_idx e_ptr e_axis e_val x_ptr x_axis img gauge sign "
        "cuts lines states prefix scratch rows").split()]


def _upload(table, args, arrays):
    """Copy the read-only columns with one allocation and one transfer."""
    words = np.empty(sum(np.size(a) for a in arrays.values()), dtype=np.uint64)
    offsets = {}
    at = 0
    for name, a in arrays.items():
        offsets[name] = at * 8
        end = at + np.size(a)
        words[at:end] = np.ravel(a)
        at = end
    base = table.copy_of(words)
    for name, offset in offsets.items():
        setattr(args, name, base + offset)


def _pieces(gpu, args, arrays, shots, out, launch):
    """Keep static columns across pieces. Each attempt owns its stream, including on an interrupt."""
    # On Python 3.13 a signal at a loop's backward jump can miss the enclosing with.
    def draw(table):
        _upload(table, args, arrays)
        budget = min(_PIECE_BYTES, gpu.free_memory() // 8)
        file = isinstance(args, XdemArgs)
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
                    host = memory.pinned(rows.nbytes)
                    if rows.nbytes:
                        gpu.driver.cuMemsetD8Async(args.rows, 0, rows.nbytes, stream)
                    if file:
                        gpu.driver.cuMemsetD8Async(args.scratch, 0, size, stream)
                    launch(memory, stream, first, last, blocks)
                    if rows.nbytes:
                        gpu.driver.cuMemcpyDtoHAsync_v2(host.ctypes.data, args.rows, rows.nbytes, stream)
                    gpu.driver.cuStreamSynchronize(stream)
                    rows.view(np.uint8).reshape(-1)[:] = host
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


def _file(model, shots, seed, postselect, bit_packed, gpu):
    """XdemModel.sample, with a parallel law solve and one stream of pivot bits per 256 shots."""
    nd, no = model._readout_sizes()
    if nd < 0 or no < 0:
        raise ValueError("negative dimensions are not allowed")
    mask = _mask_of(postselect, nd)
    root = seed if isinstance(seed, np.random.SeedSequence) else np.random.SeedSequence(seed)
    rng = np.random.default_rng(np.random.SeedSequence(root.entropy, spawn_key=(*root.spawn_key, 0)))
    p, extended, t_ptr, t_idx = model._arrays()
    _indices(t_idx, nd + no, "target")
    arrays = dict(t_ptr=t_ptr, t_idx=t_idx)
    axes = gauges = 0
    words = max(1, -(-(nd + no) // 64))
    if extended.any():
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
    fs, first = _fired(rng, shots, p, ranges=True)
    cuts, lines = _group_lines(fs, first, shots)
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
    rows = out.astype(sampler.dtype, copy=False)
    result = rows[:, :nd], rows[:, nd:]
    if mask is not None:
        result = _postselected(result, mask)
    if bit_packed:
        result = tuple(np.packbits(row, axis=1, bitorder="little") for row in result[:2]) + result[2:]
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
