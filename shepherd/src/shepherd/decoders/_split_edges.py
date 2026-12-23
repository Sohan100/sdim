"""
The lines of a model for the "split" edge set of "pymatching", at q = 2.

"lines" expands each mechanism into its line mechanisms and makes an edge of every one that
touches two detectors. Some of those are the sum of two lines of the same mechanism that touch one
detector each, observables included. "split" leaves such a line out, so it makes no edge and adds
nothing to the weight of an edge that another mechanism makes. The two one-detector lines keep
their own probabilities.

`DetectorErrorModel` has no record of channels beyond the mechanisms, so a channel here is one
mechanism. A table mechanism counts as one channel for all its first-order lines.

The native builder (sdim's `matching_graph`, form 3) does the same while it expands each
mechanism. This module serves the models that the native builder leaves to Python, and every
model when there is no native module.
"""

from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _split_kernel(channel, lptr, ltgt, lval, nd, source, out_channel):
    """
    The lines that are not split, as indices into the lines given, in order: `source` and
    `out_channel` hold the indices. Returns their count.
    """
    n_lines = lptr.shape[0] - 1
    n = 0
    start = 0
    while start < n_lines:
        stop = start + 1
        while stop < n_lines and channel[stop] == channel[start]:
            stop += 1
        for line in range(start, stop):
            first = lptr[line]
            end = lptr[line + 1]
            found_a = -1
            found_b = -1
            if end - first >= 2 and ltgt[first + 1] < nd and (end - first == 2 or ltgt[first + 2] >= nd):
                a = ltgt[first]
                b = ltgt[first + 1]
                for i in range(start, stop):
                    if not _one_detector(lptr, ltgt, i, a, nd):
                        continue
                    for j in range(start, stop):
                        if _one_detector(lptr, ltgt, j, b, nd) and _adds_up(lptr, ltgt, i, j, line):
                            found_a = i
                            found_b = j
                            break
                    if found_a >= 0:
                        break
            if found_a < 0:
                source[n] = line
                out_channel[n] = line
                n += 1
        start = stop
    return n


@njit(cache=True)
def _one_detector(lptr, ltgt, line, detector, nd):
    """Whether `line` touches the detector `detector` and no other."""
    first = lptr[line]
    end = lptr[line + 1]
    return end > first and ltgt[first] == detector and (end - first == 1 or ltgt[first + 1] >= nd)


@njit(cache=True)
def _adds_up(lptr, ltgt, i, j, line):
    """Whether the observables of the lines i and j add up, mod 2, to those of `line`."""
    x = lptr[i] + 1
    y = lptr[j] + 1
    z = lptr[line] + 2
    x_end = lptr[i + 1]
    y_end = lptr[j + 1]
    z_end = lptr[line + 1]
    while x < x_end or y < y_end:
        if x < x_end and y < y_end and ltgt[x] == ltgt[y]:
            x += 1
            y += 1
            continue
        if y >= y_end or (x < x_end and ltgt[x] < ltgt[y]):
            t = ltgt[x]
            x += 1
        else:
            t = ltgt[y]
            y += 1
        if z >= z_end or ltgt[z] != t:
            return False
        z += 1
    return z == z_end


def split_lines(dem) -> tuple:
    """
    (probability, lptr, ltgt, lval) of the merged lines of `dem` after the split, in the layout of
    `DetectorErrorModel._line_arrays`.

    Raises:
        ValueError: If the dimension is not 2, or as `dem.to_lines(approximate=True)`.
    """
    from sdim.dem import _expanded_lines, _line_groups, _merge_line_groups, _segments, _table_lines

    if dem.dimension != 2:
        raise ValueError(f'edges="split" needs q = 2, not q = {dem.dimension}')
    d, has_tables, mechs, pls = dem._line_inputs(10 ** 6, True)
    expanded = _expanded_lines(mechs, d)
    if expanded is None:
        raise ValueError('edges="split" needs mechanisms whose targets are integers that fit in 64 bits')
    line_mech, lptr, ltgt, lval = expanded
    if ltgt.shape[0] and (int(ltgt.min()) < 0 or int(ltgt.max()) >= dem.num_detectors + dem.num_observables):
        raise IndexError("a mechanism of the model has a target outside its detectors and observables")
    channel = line_mech
    if has_tables:
        rows: dict = {}
        counts = [1 if mech.table is None else len(_table_lines(mech, d, rows)) for mech in dem.mechanisms]
        channel = np.repeat(np.arange(len(counts), dtype=np.int64), counts)[line_mech]

    n_lines = lptr.shape[0] - 1
    source = np.empty(2 * n_lines, dtype=np.int64)
    carries = np.empty(2 * n_lines, dtype=np.int64)
    n = _split_kernel(channel, lptr, ltgt, lval, dem.num_detectors, source, carries)
    source, carries = source[:n], carries[:n]
    probability = np.array(pls, dtype=np.float64)[line_mech][carries]
    sizes = lptr[source + 1] - lptr[source]
    sptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(sizes, out=sptr[1:])
    take = _segments(lptr[source], sizes)
    stgt, sval = ltgt[take], lval[take]

    group = _line_groups(sptr, stgt, sval)
    n_groups = int(group.max()) + 1 if group.shape[0] else 0
    merged = np.empty(n_groups, dtype=np.float64)
    first = np.empty(n_groups, dtype=np.int64)
    if _merge_line_groups(group, probability, merged, first) >= 0:
        raise ValueError('edges="split" cannot merge the probabilities of two equal lines of this model')
    sizes = sptr[first + 1] - sptr[first]
    rptr = np.zeros(n_groups + 1, dtype=np.int64)
    np.cumsum(sizes, out=rptr[1:])
    take = _segments(sptr[first], sizes)
    return merged, rptr, stgt[take], sval[take]


def split_model(dem):
    """`split_lines(dem)` as a model of line mechanisms, for the walk in Python."""
    from sdim.dem import DetectorErrorModel, ErrorMechanism

    probability, lptr, ltgt, lval = split_lines(dem)
    targets, values, ptr = ltgt.tolist(), lval.tolist(), lptr.tolist()
    mechanisms = [ErrorMechanism(p, [dict(zip(targets[a:b], values[a:b]))])
                  for p, a, b in zip(probability.tolist(), ptr, ptr[1:])]
    return DetectorErrorModel(dem.dimension, dem.num_detectors, dem.num_observables, mechanisms)
