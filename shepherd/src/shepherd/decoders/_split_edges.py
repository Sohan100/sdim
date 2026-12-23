"""
The lines of a model for the "split" edge set of "pymatching", at q = 2.

"lines" expands each mechanism into its line mechanisms and makes an edge of every one that
touches two detectors. A mechanism splits such a line when two of its own lines, each on one of
the two detectors, add up to it, observables included. "split" leaves out the two-detector lines
that every mechanism holding them splits. A line that some mechanism does not split stays, with the
probability merged from all of them, so every edge that stays has the weight it has under "lines".

`DetectorErrorModel` has no record of channels beyond the mechanisms, so a channel here is one
mechanism. A table mechanism counts as one channel for all its first-order lines.

The native builder (sdim's `matching_graph`, form 3) does the same while it expands each
mechanism. This module serves the models that the native builder leaves to Python, and every
model when there is no native module.
"""

from __future__ import annotations

import numpy as np

from shepherd.decoders._jit import _kernel, njit


@_kernel
def _keep_kernel(channel, lptr, ltgt, lval, nd, group, keep):
    """
    Sets keep[g] for every merged line g that some channel holds without splitting it. The lines
    of a channel are consecutive, and group[line] is the merged line of each.
    """
    n_lines = lptr.shape[0] - 1
    start = 0
    while start < n_lines:
        stop = start + 1
        while stop < n_lines and channel[stop] == channel[start]:
            stop += 1
        for line in range(start, stop):
            first = lptr[line]
            end = lptr[line + 1]
            split = False
            if _two_detectors(lptr, ltgt, line, nd):
                a = ltgt[first]
                b = ltgt[first + 1]
                for i in range(start, stop):
                    if not _one_detector(lptr, ltgt, i, a, nd):
                        continue
                    for j in range(start, stop):
                        if _one_detector(lptr, ltgt, j, b, nd) and _adds_up(lptr, ltgt, i, j, line):
                            split = True
                            break
                    if split:
                        break
            if not split:
                keep[group[line]] = True
        start = stop


@njit(inline="always")
def _two_detectors(lptr, ltgt, line, nd):
    """Whether `line` touches two detectors."""
    first = lptr[line]
    end = lptr[line + 1]
    return end - first >= 2 and ltgt[first + 1] < nd and (end - first == 2 or ltgt[first + 2] >= nd)


@njit(inline="always")
def _one_detector(lptr, ltgt, line, detector, nd):
    """Whether `line` touches the detector `detector` and no other."""
    first = lptr[line]
    end = lptr[line + 1]
    return end > first and ltgt[first] == detector and (end - first == 1 or ltgt[first + 1] >= nd)


@njit(inline="always")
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

    group = _line_groups(lptr, ltgt, lval)
    n_groups = int(group.max()) + 1 if group.shape[0] else 0
    merged = np.empty(n_groups, dtype=np.float64)
    first = np.empty(n_groups, dtype=np.int64)
    if _merge_line_groups(group, np.array(pls, dtype=np.float64)[line_mech], merged, first) >= 0:
        raise ValueError('edges="split" cannot merge the probabilities of two equal lines of this model')
    keep = np.zeros(n_groups, dtype=np.bool_)
    _keep_kernel(channel, lptr, ltgt, lval, dem.num_detectors, group, keep)
    for g in np.flatnonzero(~keep):          # a line on any other number of detectors stays
        keep[g] = not _two_detectors(lptr, ltgt, first[g], dem.num_detectors)
    merged, first = merged[keep], first[keep]
    sizes = lptr[first + 1] - lptr[first]
    rptr = np.zeros(len(first) + 1, dtype=np.int64)
    np.cumsum(sizes, out=rptr[1:])
    take = _segments(lptr[first], sizes)
    return merged, rptr, ltgt[take], lval[take]


def split_model(dem):
    """`split_lines(dem)` as a model of line mechanisms, for the walk in Python."""
    from sdim.dem import DetectorErrorModel, ErrorMechanism

    probability, lptr, ltgt, lval = split_lines(dem)
    targets, values, ptr = ltgt.tolist(), lval.tolist(), lptr.tolist()
    mechanisms = [ErrorMechanism(p, [dict(zip(targets[a:b], values[a:b]))])
                  for p, a, b in zip(probability.tolist(), ptr, ptr[1:])]
    return DetectorErrorModel(dem.dimension, dem.num_detectors, dem.num_observables, mechanisms)
