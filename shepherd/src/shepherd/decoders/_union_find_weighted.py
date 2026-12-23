"""
The set-up and the numba kernel of the private `_weighting` option of "union_find": edge lengths from
the chances of the edges, and a second pass that starts likely partners half grown. The rule is stated
in `_union_find_weighted_reference`, which is also its Python reference.

`weighting` gives three flat arrays: the length of every edge and the partners of every edge in CSR
form. Without lengths every length is 2, and without the second pass no edge has a partner.
`_decode_weighted` takes them in place of `_decode_batch`, and native/src/decode_growth.cpp takes
them through `growth_tables`.
"""

from __future__ import annotations

import numpy as np

from shepherd.decoders._jit import _kernel
from shepherd.decoders._union_find_weighted_reference import _ONE, edge_lengths
from shepherd.decoders.union_find import (_eliminate, _fill_cluster, _find, _min_weight_from_rref,
                                          _sparse_cluster)

_LOW = (1 << 32) - 1


def _edges_of_mechanisms(lines, edge_dets, edge_coefs, num_detectors: int, q: int) -> tuple:
    """
    (mechanism, edge) int64 arrays with one entry for each edge of each mechanism, sorted by
    mechanism. `lines` is the generator-line model the edges were made from.
    """
    edge_of = {tuple(zip(dets, coefs)): e for e, (dets, coefs) in enumerate(zip(edge_dets, edge_coefs))}
    mechanism, edge = [], []
    for line, m in zip(lines.mechanisms, lines.line_mechanism):
        dets = sorted((t, v % q) for t, v in line.generators[0].items() if t < num_detectors and v % q)
        if not dets:
            continue
        inverse = pow(dets[0][1], -1, q)
        mechanism.append(m)
        edge.append(edge_of[tuple((t, v * inverse % q) for t, v in dets)])
    ne = max(1, len(edge_dets))
    pairs = np.unique(np.asarray(mechanism, dtype=np.int64) * ne + np.asarray(edge, dtype=np.int64))
    return pairs // ne, pairs % ne


def _sums(index: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    """
    (size, 2) int64: for each i the exact sum of values[index == i], as high and low halves of 32
    bits. The values are below 2**63 and a sum can pass 2**64.
    """
    out = np.zeros((size, 2), dtype=np.int64)
    np.add.at(out[:, 0], index, values >> 32)
    np.add.at(out[:, 1], index, values & _LOW)
    out[:, 0] += out[:, 1] >> 32
    out[:, 1] &= _LOW
    return out


def _parts(edge_dets, num_detectors: int) -> np.ndarray:
    """
    For every edge, a label of the connected part of the detector graph that holds it: the edges
    on two detectors join them, an edge on one detector joins nothing.
    """
    parent = list(range(num_detectors))

    def find(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for dets in edge_dets:
        if len(dets) == 2:
            parent[find(dets[0])] = find(dets[1])
    return np.fromiter((find(dets[0]) for dets in edge_dets), dtype=np.int64, count=len(edge_dets))


def _partners(mechanism, edge, chance, total, part, ne: int, q: int) -> tuple:
    """(partner_ptr, partner): the partners of edge a are partner[ptr[a]:ptr[a + 1]], increasing."""
    empty = np.zeros(ne + 1, dtype=np.int64), np.zeros(0, dtype=np.int32)
    if not mechanism.size:
        return empty
    count = np.bincount(mechanism)
    first = np.cumsum(count) - count
    each = count[mechanism]                          # every entry meets all entries of its mechanism
    a = np.repeat(np.arange(mechanism.size), each)
    b = np.repeat(first[mechanism] - (np.cumsum(each) - each), each) + np.arange(a.size)
    keep = (a != b) & (part[edge[a]] != part[edge[b]])      # partners are in different parts
    a, b = a[keep], b[keep]
    if not a.size:
        return empty
    key, which = np.unique(edge[a] * ne + edge[b], return_inverse=True)
    joint = _sums(which.reshape(-1), chance[mechanism[a]], key.size)
    left, right = key // ne, key % ne
    # 10 (q - 1) SJ >= 3 q S(a) in Python ints, once for every different pair of sums.
    values, at = np.unique(np.concatenate([joint, total[left]], axis=1), axis=0, return_inverse=True)
    likely = np.array([(jh << 32 | jl) > 0 and 10 * (q - 1) * (jh << 32 | jl) >= 3 * q * (th << 32 | tl)
                       for jh, jl, th, tl in values.tolist()], dtype=np.bool_)[at.reshape(-1)]
    ptr = np.zeros(ne + 1, dtype=np.int64)
    np.cumsum(np.bincount(left[likely], minlength=ne), out=ptr[1:])
    return ptr, right[likely].astype(np.int32)


def weighting(dem, lines, edge_dets, edge_coefs, *, lengths: bool, second_pass: bool) -> tuple:
    """
    (length, partner_ptr, partner) of the edges of a "union_find" decoder of `dem`, whose
    generator-line model is `lines`. The work and the memory are linear in the size of the model.

    Raises:
        ValueError: A mechanism's probability is NaN or outside [0, 1], which has no length.
    """
    q, ne = int(dem.dimension), len(edge_dets)
    probability = np.fromiter((m.probability for m in dem.mechanisms), dtype=np.float64, count=len(dem.mechanisms))
    outside = np.flatnonzero(~((probability >= 0.0) & (probability <= 1.0)))
    if outside.size:
        i = int(outside[0])
        raise ValueError(f"mechanism {i} (source {dem.mechanisms[i].source!r}) has probability "
                         f"{float(probability[i])!r}: _weighting needs probabilities in [0, 1]")
    mechanism, edge = _edges_of_mechanisms(lines, edge_dets, edge_coefs, dem.num_detectors, q)
    chance = np.floor(probability * float(_ONE)).astype(np.int64)
    total = _sums(edge, chance[mechanism], ne)
    if lengths:
        values, at = np.unique(total, axis=0, return_inverse=True)
        different = [h << 32 | low for h, low in values.tolist()]
        length = np.asarray(edge_lengths(different, q, at.reshape(-1)), dtype=np.int32)
    else:
        length = np.full(ne, 2, dtype=np.int32)
    if second_pass:
        partner_ptr, partner = _partners(mechanism, edge, chance, total,
                                         _parts(edge_dets, dem.num_detectors), ne, q)
    else:
        partner_ptr, partner = np.zeros(ne + 1, dtype=np.int64), np.zeros(0, dtype=np.int32)
    return length, partner_ptr, partner


@_kernel
def _decode_weighted(shot_ptr, defect_det, defect_val, nd, q, det_ptr, det_edge, edge_ptr, edge_det,
                     edge_coef, edge_obs, length, partner_ptr, partner, cap, max_cells, fallback_cells,
                     max_nodes, out, sparse_rows, info, record=None, record_count=None):
    """
    `_decode_batch` with edge lengths and partners. The arguments are its arguments, and `length`,
    `partner_ptr` and `partner` as `weighting` gives them. The return value is its return value.
    """
    shots = shot_ptr.size - 1
    ne = edge_ptr.size - 1
    no = out.shape[1]

    det_epoch = np.zeros(nd, dtype=np.int64)
    parent = np.empty(nd, dtype=np.int64)
    size = np.empty(nd, dtype=np.int64)
    mnext = np.empty(nd, dtype=np.int64)
    mtail = np.empty(nd, dtype=np.int64)
    ghead = np.empty(nd, dtype=np.int64)
    gtail = np.empty(nd, dtype=np.int64)
    gcount = np.empty(nd, dtype=np.int64)
    valid = np.empty(nd, dtype=np.bool_)
    sval = np.empty(nd, dtype=np.int64)
    created = np.empty(nd, dtype=np.int64)
    checked = np.zeros(nd, dtype=np.int64)
    row_of = np.empty(nd, dtype=np.int64)
    pivots = np.empty(nd + 1, dtype=np.int64)

    # Per edge. growth[e] is current when growth_epoch[e] is the epoch of the pass.
    growth_epoch = np.zeros(ne, dtype=np.int64)
    growth = np.empty(ne, dtype=np.int32)
    touched = np.zeros(ne, dtype=np.int64)
    inc_stamp = np.zeros(ne, dtype=np.int64)
    inc = np.empty(ne, dtype=np.int32)
    inc_list = np.empty(ne, dtype=np.int64)
    changed = np.empty(ne, dtype=np.int64)
    gnext = np.empty(ne, dtype=np.int64)
    col_edge = np.empty(ne, dtype=np.int64)
    x = np.empty(ne, dtype=np.int64)
    best = np.empty(ne, dtype=np.int64)
    free = np.empty(ne, dtype=np.int64)
    digits = np.empty(ne, dtype=np.int64)
    steps = np.empty(ne + 1, dtype=np.int64)
    inverse = np.empty(ne, dtype=np.int64)

    # The edges of the first correction, and the set the second pass starts half grown.
    used = np.empty(ne, dtype=np.int64)
    used_mark = np.zeros(ne, dtype=np.int64)
    start = np.empty(ne, dtype=np.int64)
    start_mark = np.zeros(ne, dtype=np.int64)

    buf = np.empty(min(4096, max_cells), dtype=np.int32)
    stamp = 0
    epoch = 0

    for shot in range(shots):
        nstart = 0
        recorded = 0 if record is None else record_count[0]
        for second in range(2):
            epoch += 1
            ncreated = 0
            for k in range(shot_ptr[shot], shot_ptr[shot + 1]):
                v = defect_val[k] % q
                if v != 0:
                    t = defect_det[k]
                    det_epoch[t] = epoch
                    parent[t] = t
                    size[t] = 1
                    mnext[t] = -1
                    mtail[t] = t
                    ghead[t] = -1
                    gtail[t] = -1
                    gcount[t] = 0
                    valid[t] = False
                    sval[t] = v
                    created[ncreated] = t
                    ncreated += 1
            if ncreated == 0:
                break
            for i in range(nstart):
                e = start[i]
                growth_epoch[e] = epoch
                growth[e] = length[e] // 2

            while True:
                # The edges that grow, in the order of first touch, each with its speed.
                stamp += 1
                step = stamp
                ninc = 0
                for ci in range(ncreated):
                    root = created[ci]
                    if parent[root] != root or valid[root]:
                        continue
                    stamp += 1
                    t = root
                    while t >= 0:
                        for k in range(det_ptr[t], det_ptr[t + 1]):
                            e = det_edge[k]
                            if touched[e] == stamp:
                                continue
                            if growth_epoch[e] != epoch:
                                growth_epoch[e] = epoch
                                growth[e] = 0
                            elif growth[e] >= length[e]:
                                continue
                            touched[e] = stamp
                            if inc_stamp[e] != step:
                                inc_stamp[e] = step
                                inc[e] = 1
                                inc_list[ninc] = e
                                ninc += 1
                            else:
                                inc[e] = 2            # an edge has two ends
                        t = mnext[t]
                if ninc == 0:
                    break

                # The time to the next edge that is full.
                ahead = 1 << 30
                for ii in range(ninc):
                    e = inc_list[ii]
                    need = length[e] - growth[e]
                    if inc[e] == 2:
                        need = (need + 1) // 2
                    ahead = min(ahead, need)

                nchanged = 0
                for ii in range(ninc):
                    e = inc_list[ii]
                    growth[e] += inc[e] * ahead
                    if growth[e] < length[e]:
                        continue
                    root = -1
                    for k in range(edge_ptr[e], edge_ptr[e + 1]):
                        t = edge_det[k]
                        if det_epoch[t] != epoch:
                            det_epoch[t] = epoch
                            parent[t] = t
                            size[t] = 1
                            mnext[t] = -1
                            mtail[t] = t
                            ghead[t] = -1
                            gtail[t] = -1
                            gcount[t] = 0
                            valid[t] = True
                            sval[t] = 0
                            created[ncreated] = t
                            ncreated += 1
                        rt = _find(parent, t)
                        if root < 0:
                            root = rt
                        elif root != rt:
                            big, small = root, rt
                            if size[big] < size[small]:
                                big, small = small, big
                            parent[small] = big
                            size[big] += size[small]
                            mnext[mtail[big]] = small
                            mtail[big] = mtail[small]
                            if gcount[small] > 0:
                                if gcount[big] == 0:
                                    ghead[big] = ghead[small]
                                else:
                                    gnext[gtail[big]] = ghead[small]
                                gtail[big] = gtail[small]
                                gcount[big] += gcount[small]
                            root = big
                    if root < 0:
                        continue
                    gnext[e] = -1
                    if gcount[root] == 0:
                        ghead[root] = e
                    else:
                        gnext[gtail[root]] = e
                    gtail[root] = e
                    gcount[root] += 1
                    changed[nchanged] = root
                    nchanged += 1

                for ii in range(nchanged):
                    root = _find(parent, changed[ii])
                    if checked[root] == step:
                        continue
                    checked[root] = step
                    n = gcount[root]
                    need = size[root] * (n + 1)
                    if need > max_cells:
                        sparse_rows[shot] = True
                        status = _sparse_cluster(root, size[root], n, q, cap, False,
                                                 fallback_cells, max_nodes, mnext, sval, row_of,
                                                 ghead, gnext, edge_ptr, edge_det, edge_coef,
                                                 col_edge, x, info)
                        if status == 3:
                            return shot
                        if status == 2:
                            info[2] += 1
                            own = np.empty(need, dtype=np.int32)
                            m = _fill_cluster(own, root, n, mnext, sval, row_of, ghead, gnext,
                                              edge_ptr, edge_det, edge_coef, col_edge)
                            status = int(_eliminate(own, m, n, q, pivots, False) >= 0)
                        valid[root] = status == 1
                        continue
                    if need > buf.size:
                        buf = np.empty(min(max(need, 2 * buf.size), max_cells), dtype=np.int32)
                    m = _fill_cluster(buf, root, n, mnext, sval, row_of, ghead, gnext, edge_ptr,
                                      edge_det, edge_coef, col_edge)
                    valid[root] = _eliminate(buf, m, n, q, pivots, False) >= 0

            nused = 0
            for ci in range(ncreated):
                root = created[ci]
                if parent[root] != root or not valid[root] or gcount[root] == 0:
                    continue
                n = gcount[root]
                need = size[root] * (n + 1)
                if need > max_cells:
                    sparse_rows[shot] = True
                    status = _sparse_cluster(root, size[root], n, q, cap, True, fallback_cells,
                                             max_nodes, mnext, sval, row_of, ghead, gnext, edge_ptr,
                                             edge_det, edge_coef, col_edge, x, info)
                    if status == 3:
                        return shot
                    if status == 2:
                        info[2] += 1
                        own = np.empty(need, dtype=np.int32)
                        m = _fill_cluster(own, root, n, mnext, sval, row_of, ghead, gnext, edge_ptr,
                                          edge_det, edge_coef, col_edge)
                        rank = _eliminate(own, m, n, q, pivots, True)
                        _min_weight_from_rref(own, n, rank, q, pivots, cap, x, best, free, digits,
                                              steps, inverse)
                else:
                    if need > buf.size:
                        buf = np.empty(min(max(need, 2 * buf.size), max_cells), dtype=np.int32)
                    m = _fill_cluster(buf, root, n, mnext, sval, row_of, ghead, gnext, edge_ptr,
                                      edge_det, edge_coef, col_edge)
                    rank = _eliminate(buf, m, n, q, pivots, True)
                    _min_weight_from_rref(buf, n, rank, q, pivots, cap, x, best, free, digits, steps,
                                          inverse)
                for j in range(n):
                    xj = x[j]
                    if xj != 0:
                        e = col_edge[j]
                        used[nused] = e
                        nused += 1
                        for o in range(no):
                            out[shot, o] = (out[shot, o] + xj * edge_obs[e, o]) % q
                        if record is not None:
                            k = record_count[0]
                            if k < record.shape[0]:
                                record[k, 0] = shot
                                record[k, 1] = e
                                record[k, 2] = xj
                            record_count[0] = k + 1

            if second:
                break
            for i in range(nused):
                used_mark[used[i]] = shot + 1
            for i in range(nused):
                a = used[i]
                for k in range(partner_ptr[a], partner_ptr[a + 1]):
                    b = partner[k]
                    if used_mark[b] != shot + 1 and start_mark[b] != shot + 1:
                        start_mark[b] = shot + 1
                        start[nstart] = b
                        nstart += 1
            if nstart == 0:
                break
            # The second pass is the answer: drop the first one.
            for o in range(no):
                out[shot, o] = 0
            if record is not None:
                record_count[0] = recorded
    return -1
