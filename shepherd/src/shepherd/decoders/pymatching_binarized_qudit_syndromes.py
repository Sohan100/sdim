"""
pymatching_binarized_qudit_syndromes.py -- the "pymatching" decoder: minimum-weight perfect
matching on binarized qudit syndromes, with the matched edges lifted back to Z_q.

PyMatching works over Z_2, so it is given only *which* detectors fired (value != 0 mod q), not by
how much. Compiling and decoding go like this:

1. `dem.to_lines()` splits every mechanism into independent line mechanisms: with probability pi
   a line adds a * v to the detectors and observables, with a uniform on Z_q.
2. A line touching one or two detectors is an edge (one detector: an edge to the boundary). A line
   touching three or more (a "hyperedge") is written, if possible, as a sum of multiples of edges
   that already exist, and its probability is added to theirs, like stim's decompose_errors.
   The `hyperedges` setting says what happens to lines that cannot be split this way.
3. Lines on the same pair of detectors become one matching edge. Its weight is
   log((1 - t) / t), where t is the chance that at least one of those lines makes a non-zero shift
   (a line does so with probability pi * (q - 1) / q). The most likely line gives the edge's
   coefficients: which multiple of the shift lands on each endpoint and on each observable.
4. To decode a shot, PyMatching matches the detectors that fired. The matched edges form a forest,
   and their powers are found by peeling it from the leaves. At a leaf detector with residual r and
   one remaining edge e, the power is a = r / e[leaf] mod q. That multiple of e is subtracted from
   the residuals of both of e's endpoints, the edge is removed, and the next leaf is peeled. The
   prediction is the sum of a * e[observables] over all matched edges. PyMatching is called once
   per distinct syndrome of a call, and a numba kernel (`_lift_pass`) then peels the matchings of all shots at once.
   At q = 2 the peeling gives every matched edge power 1, so where nothing rounds an edge weight
   to zero `decode_shots` asks PyMatching's `decode_batch` for the whole block instead, with the
   same predictions (see `CompiledMatchingDecoder._decode_batch`). With sdim's native module
   `decode_match` first solves each shot's matching itself, and predicts it unless corrections of
   the same least weight move the observables differently. (Without the module `presolve` predicts
   the shots whose matching is provably unique, and only those matched wholly to the boundary when
   the edges' observables are not a coboundary.) The others are matched on a cheaper graph, and a certificate (`_certify.py`) proves per shot that the
   prediction is the one `_decode_batch` gives; the shots it cannot prove are decoded again by
   `_decode_batch`'s graph (see `CompiledMatchingDecoder._decode_certified`). The first shots of a
   decoder with more than `_matching_edges._MOST_COLUMNS` edges are solved with `decode_match` too,
   and so are all shots while the process has not loaded PyMatching. PyMatching's graphs are made
   when a shot is left to them (see `CompiledMatchingDecoder._decode_first`). Calls with few shots go to
   `decode_match` in one call (see `CompiledMatchingDecoder._decode_few`). The `fast` setting, off by
   default, makes that call cheaper, and can then change the prediction of a shot that has two
   or more corrections of minimum weight (see `MatchingDecoder`).
5. Binarizing loses the syndrome values while matching. For q > 2 the detectors that fired need
   not pair up the way their values do (an edge moves +a to one end and -a to the other, so it
   cannot explain D3=2, D5=2), and peeling can then leave a non-zero residual. That residual is a
   syndrome too, so it is matched and peeled again, up to `matching_passes` times in all. On the
   qudit repetition code in the tests, a second pass cuts the logical error rate about 4x.
   Before loading PyMatching, the native decoder can answer an empty syndrome or one that
   provably matches on disjoint edges and leaves no residual. See `_disjoint_lift` for the
   strict inequalities that rule out a different minimum. Other shots take the usual passes.

Limitations:
- Not the decoder for large q. Use "union_find" there. Binarizing keeps which detectors fired and
  drops their values, and at large q almost every fired mechanism of rank 2 lights three
  detectors whose values add to zero, which matching cannot pair. This decoder compiles and
  decodes at any prime q below 2**31 (see the `edges` setting), but from distance 7 on it is
  worse than not decoding at large q. Logical error rates on circuit-level surface codes at
  p = 0.003:
    distance 5, lines, 200,000 shots: 0.037 at q = 3, 0.072 at q = 5, 0.092 at q = 7 and 0.121
      at q = 17, against 0.112, 0.127, 0.134 and 0.145 without decoding. Union-find on the same
      model gives 0.0004, 0.0013, 0.0002 and 0.003 (1,000 to 10,000 shots).
    distance 5, generators, 20,000 shots: 0.146 at q = 65537 and 0.147 at q = 2147483629,
      against 0.155 and 0.151 without decoding.
    distance 7, large q: 0.29 to 0.30, against 0.25 to 0.275 without decoding.
    distance 11, large q: 0.69 to 0.77, against 0.49 to 0.54 without decoding.
    distance 7, q = 257, 2,000 shots: 596 errors on lines and 577 on generators, against 547
      without decoding.
- Even with re-matching, this decoder is not optimal for qudits. Detection events whose values
  add to zero mod q (D0=D1=D2=1 at q = 3) need no boundary, but their binarized count is odd, so
  matching sends one of them to the boundary anyway.
  Two faults on edges that share a detector make such a triple whenever their powers do not
  cancel there, which at q > 2 is most of the time. So some pairs of faults fail at any code
  distance: the logical error rate grows about as p**2 and rises with the distance and with q,
  where union-find falls. On the circuit-level surface memory at p = 0.005 (10,000 shots),
  q = 3: 0.015, 0.021 and 0.044 at distance 3, 5 and 7, against 0.009, 0.005 and 0.001 for
  union-find (q = 2: 0.010, 0.005 and 0.001). Use "union_find" for qudit circuits; this decoder
  is for q = 2 and for comparison.
- A shot whose fired detectors have odd parity in a component with no boundary cannot be matched.
  It is predicted as "no logical shift" (and will usually count as an error).
- to_lines makes (q**k - 1) / (q - 1) lines from a rank-k mechanism, and an N2 mechanism has rank
  up to 4, so compiling from lines gets slow for large q. The `edges` setting switches step 1 to
  `dem.to_generator_lines()`, whose size does not depend on q (see `MatchingDecoder`).
"""

from __future__ import annotations

import functools
import importlib.util
import math
import sys
import time
from collections import defaultdict
from types import BuiltinFunctionType
from typing import TYPE_CHECKING

import numpy as np

from sdim.dem import _merge_pair, _mod_inverse, merge_subgroup_probabilities

from shepherd.decoder import CompiledDecoder, Decoder, _aligned_contiguous, _reduce_uint64, checked_sparse_rows
from shepherd.decoders import _clock, _matching_core, _matching_edges, _threads
from shepherd.decoders._jit import _kernel, jit_enabled
from shepherd.decoders.edges import AUTO_MAX_LINES_PER_MECHANISM, check_edges, edge_model, has_tables
from shepherd.decoders.edges import resolve_edges, resolved_settings
from shepherd.decoders.edges import edge_sources
from shepherd.decoders._certify import _BUCKET, _MAX_PRESOLVED, _masks, certify, coboundary
from shepherd.decoders._certify import integer_weights, presolve, tables
from shepherd.decoders._matching_edges import matching_edge_arrays, native_matching_edges
from sdim._signals import raised_by_signal_handler, whole_tuple

if TYPE_CHECKING:
    import pymatching
    from sdim.dem import DetectorErrorModel

_NEEDS_PYMATCHING = "The 'pymatching' decoder needs PyMatching. Install it with: pip install -e \".[mwpm]\""

# The package loads networkx, scipy and matplotlib, so it is itself loaded with the first graph (`_pymatching`).
if importlib.util.find_spec("pymatching") is None:
    raise ImportError(_NEEDS_PYMATCHING)

HYPEREDGE_MODES = ("decompose", "drop", "raise")

# Probabilities are clipped to [_MIN_Q, 1/2] before taking weights, so that weights are finite and
# non-negative.
_MIN_Q = 1e-300


def _pymatching():
    """The pymatching package. It was found when this module was loaded, so an error here is one of its own."""
    try:
        import pymatching
    except Exception as e:
        if raised_by_signal_handler(e):
            raise
        raise ImportError("The 'pymatching' decoder needs PyMatching, which is installed but failed to load: "
                          f"{type(e).__name__}: {e}") from e
    return pymatching


def _is_loaded() -> bool:
    """Whether this process has loaded the pymatching package."""
    return "pymatching" in sys.modules


def _canonical(gen: dict[int, int], d: int) -> tuple[tuple[int, int], ...]:
    """The line spanned by `gen`, as a hashable key: sorted, reduced mod q, first coefficient 1."""
    items = tuple(gen.items())
    if items and items[0][1] == 1:
        # The lines of `edge_model` are in this form already (`_canonical_slow` gives them back).
        previous = -1
        for t, v in items:
            if type(v) is not int or not 0 < v < d or not t > previous:
                break
            previous = t
        else:
            return items
    return _canonical_slow(gen, d)


def _canonical_slow(gen: dict[int, int], d: int) -> tuple[tuple[int, int], ...]:
    """`_canonical` for any `gen`: sorts, reduces and scales it."""
    items = sorted((t, v % d) for t, v in gen.items() if v % d)
    if not items:
        return ()
    inv = pow(items[0][1], -1, d)
    return tuple((t, v * inv % d) for t, v in items)


def _mends_graphs(call):
    """
    `call` of a compiled decoder. A PyMatching graph is of no use any more after memory ran out in one of its
    calls, so the decoder drops its graphs then.
    """
    @functools.wraps(call)
    def mending(self, *args, **kwargs):
        try:
            return call(self, *args, **kwargs)
        except MemoryError:
            self._forget_graphs()
            raise
    return mending


class _GuardedRows:
    """`decode_batch` of a decoder's graph where PyMatching may not return, for `MatchRows` (see `_clock`)."""

    def __init__(self, decoder):
        self._decoder = decoder

    def decode_batch(self, packed, *, bit_packed_shots):
        return self._decoder._predict_packed(packed).astype(np.uint8)


class CompiledMatchingDecoder(CompiledDecoder):
    """
    A PyMatching graph for one DEM, plus each edge's coefficients mod q for lifting the result.

    Equal syndromes always get equal predictions (PyMatching is deterministic), so the worker may
    decode each distinct syndrome once.

    `approximate_tables` is True when the DEM had a table mechanism, which the graph holds as
    first-order lines (see decoders/edges.py).

    `fast` is the setting of `MatchingDecoder`: True gives PyMatching only the edges' own
    observables as fault ids (see `_decode_batch`).
    """

    # A decoder pickled before the attribute existed was built from a model without tables.
    approximate_tables = False
    # A decoder pickled before the attribute existed decodes as the default.
    fast = False

    # decode_shots converts every block to int64 before any arithmetic (`_residuals`), so the
    # worker passes the sampler's narrow arrays without an int64 copy of its own.
    takes_narrow_detections = True
    # The line of the compiled model behind each edge, and its power per unit power of the edge
    # (see `edges.edge_sources`). `compile_decoder_for_dem` keeps its model in `_lines_model`,
    # and `_find_edge_lines` sets them from it on the first `decode_shots_with_lines` call or
    # when the decoder is pickled, so a decoder that never names its lines never pays for them.
    # None on a decoder built directly or pickled before they existed: `decode_shots_with_lines`
    # then refuses.
    edge_line = None
    edge_line_scale = None
    _lines_model = None
    # A reference to _near and the tables of _loop_tables made from it.
    _shots_tables = None

    def __init__(self, *, dimension: int, num_detectors: int, num_observables: int,
                 edge_u: np.ndarray, edge_cu: np.ndarray, edge_v: np.ndarray, edge_cv: np.ndarray,
                 edge_obs: np.ndarray, edge_weight: np.ndarray, num_dropped_hyperedges: int = 0,
                 matching_passes: int = 4, fast: bool = False, _columns=None):
        self.dimension = dimension
        self.matching_passes = matching_passes
        self.fast = bool(fast)
        self.num_detectors = num_detectors
        self.num_observables = num_observables
        # Edge k joins detector edge_u[k] to detector edge_v[k] (-1 = the boundary). When its line
        # fires with power a, it adds a * edge_cu[k] to edge_u[k], a * edge_cv[k] to edge_v[k],
        # and a * edge_obs[k] to the observables.
        self.edge_u, self.edge_cu = edge_u, edge_cu
        self.edge_v, self.edge_cv = edge_v, edge_cv
        self.edge_obs = edge_obs
        self.edge_weight = edge_weight
        self.num_dropped_hyperedges = num_dropped_hyperedges   # for inspection only
        self._build(_columns)

    def _build(self, columns=None) -> None:
        """
        Derived state: the PyMatching graph, and the arrays the lifting kernel reads, which
        `_build_lift` makes on first use. Rebuilt after unpickling, so a decoder pickled by an
        older version gets them too. `columns`: what `graph_columns` gives for these edges, when
        the caller has it (`compile_decoder_for_dem`).
        """
        # `_clock.guard` of the graph: None until a shot goes to PyMatching, False when no shot can
        # pass the limit of PyMatching's times.
        self._clock = None
        self.__dict__.pop("_binary", None)
        if type(self) is CompiledMatchingDecoder:
            self.__dict__.pop("_fixed_edges", None)
        if not self._build_native(columns):
            self._batch = _batch_applies(self)
            self._matching = _matching_graph(self)
            # PyMatching wants syndromes of exactly its own length, which ends at the last
            # detector that has an edge. Detectors without edges can never be matched, so they
            # are left out.
            self._num_nodes = self._graph().num_detectors
            has_edge = np.zeros(self.num_detectors, dtype=bool)
            has_edge[self.edge_u] = True
            has_edge[self.edge_v[self.edge_v >= 0]] = True
            self._matchable = has_edge[:self._num_nodes]
        if type(self) is CompiledMatchingDecoder and "_matching" in self.__dict__:
            self._freeze_graph()    # the graph has already read the edges
        # The graph with the observables as its only fault ids and `certify`'s tables, made on
        # the first block that `_decode_certified` may decode once they pay (`_worth_building`):
        # None until then, False when it may not.
        self._certified = None
        # `decode_match`'s tables, made with them, or None without sdim's native kernels.
        self._near = None
        # The native call that decodes a few shots with those tables, or None (`_few_rows`).
        self._few = None
        # The one before that (None without the module) and whether it has `_few_local`'s tables,
        # or False until it is made.
        self._packed = False
        # `_local_tables`' result, False until it is made.
        self._local = False
        # `_match_and_lift` for a few shots, with the graph it was made for (`_lift_few`).
        self._lift_rows = None, None
        # A graph supplied by a caller may have the same type but different weights.
        if not self._batch and "_matching" in self.__dict__:
            self._original_matching = self._graph(), getattr(self._graph(), "_matching_graph", None)
        # The seconds of `_decode_batch` at which a call of a few shots next asks `_certifies`.
        self._few_due = 0.0
        # Seconds per shot of the last blocks decoded by `_decode_certified` and by
        # `_decode_batch` alone, which `_certifies` weighs (None until measured), the blocks
        # seen, whether a block was decoded each way, the seconds `_decode_batch` took in all,
        # whether the observables are a coboundary (None until `_worth_building` asks), the
        # seconds per shot of `_decode_batch`'s first block and the small blocks handed out
        # (`_block_shots`).
        self._costs = [None, None, 0, False, False, 0.0, None, None, 0]
        # `_decode_first`'s tables (None until its first block, False when it is over or PyMatching's
        # graph is there already), the seconds that it has taken and its shots.
        state = self.__dict__
        self._first = [False if "_matching" in state else None, 0.0, 0]
        if type(self) is CompiledMatchingDecoder:
            # Only a rebuild can have a lift or projection mask to discard.
            state.pop("_unread", None)
            state.pop("_first_bounds", None)
            if "_adj_start" in state:
                for name in _LIFT:
                    state.pop(name, None)
        state.pop("_shots_tables", None)

    def _freeze_graph(self):
        """The endpoints, weights and dimension when the graph or its first solver reads them."""
        if self._batch:
            return self._binary_edges(packed=True)[0]
        state = self.__dict__
        fixed = state.get("_fixed_edges")
        if fixed is None:
            fixed = state.setdefault("_fixed_edges", (np.array(self.edge_u), np.array(self.edge_v),
                                                      np.array(self.edge_weight), self.dimension))
        return fixed

    def _binary_edges(self, *, packed=False):
        """Keep the first binary solver's graph and labels together.

        A later solver, including one built after a failed call, must use
        those same inputs. Publish all of them at once. With packed=True
        the labels may be the masks that the local solver reads.
        """
        state = self.__dict__
        edges = state.get("_binary")
        if edges is None:
            if type(self) is not CompiledMatchingDecoder:
                return ((self.edge_u, self.edge_v, self.edge_weight, self.dimension),
                        (self.edge_cu, self.edge_cv, self.edge_obs))
            graph = np.array(self.edge_u), np.array(self.edge_v), np.array(self.edge_weight), self.dimension
            obs = self.edge_obs
            pack = getattr(_sdim_native(), "_matching_masks", None) if "_matching" in state else None
            if (pack is not None and type(obs) is np.ndarray and obs.flags.c_contiguous and obs.flags.aligned
                    and obs.dtype == np.int64 and 0 < self.num_observables <= 64
                    and all(a.dtype == np.int64 and a.ndim == 1 and a.flags.c_contiguous for a in graph[:2])
                    and graph[2].dtype == np.float64 and graph[2].ndim == 1 and graph[2].flags.c_contiguous
                    and obs.shape == (len(graph[0]), self.num_observables)):
                labels = pack(obs)
            else:
                labels = np.array(self.edge_cu), np.array(self.edge_cv), np.array(obs)
            edges = state.setdefault("_binary", (graph, labels))
        if type(edges[0]) is np.ndarray:
            # Each row of the local solver already has a packed label.
            # Only a later solver or a request for source lines needs
            # the rows. Batch edges have odd coefficients at both ends.
            data, weights = edges
            if data.ndim == 1:
                u = (data >> 48).astype(np.int64)
                v = ((data >> 32) & 65535).astype(np.int64) - 1
                masks = data & 0xffffffff
            else:
                ends, masks = data.T
                u = (ends >> 32).astype(np.int64)
                v = ends.astype(np.int32).astype(np.int64)
            if len(weights) == 1:
                weights = np.full(len(u), weights[0])
            graph = u, v, weights, 2
            edges = state["_binary"] = graph, masks
        if not packed and type(edges[1]) is np.ndarray:
            graph, masks = edges
            u, v, _, _ = graph
            obs = np.empty((len(u), self.num_observables), dtype=np.int64)
            np.right_shift(masks[:, None], np.arange(self.num_observables, dtype=np.uint64), out=obs.view(np.uint64))
            obs &= 1
            labels = np.ones_like(u), (v >= 0).astype(np.int64), obs
            edges = state["_binary"] = graph, labels
        return edges

    def _labels(self):
        if self.__dict__.get("_batch"):
            return self._binary_edges()[1]
        return self.edge_cu, self.edge_cv, self.edge_obs

    def _observables(self):
        return self._labels()[2]

    def _build_native(self, found=None) -> bool:
        """
        `_build`'s `_batch`, `_matching`, `_num_nodes` and `_matchable` from one call to
        sdim._native (`graph_columns` in native/src/dem_edges.cpp, the steps of `_batch_applies`
        and `_graph_from_columns` with the same results) and PyMatching's check-matrix loader,
        which gives the graph `_graph_edge_by_edge` builds (`_graph_from_check_matrix`). False,
        having set nothing, where it does not apply: no native module, or edges that are not
        C-contiguous 1-D int64 nodes and coefficients, float64 weights and int64 observables, or
        that the native call leaves to `_build`. `found`: that call's result, when the caller has
        it.
        """
        if found is None:
            found = self._native_columns()
            # A model without edges has no matching nodes, even when it
            # has detectors. Neither solver needs loading to predict zeros.
            if (found is None and type(self) is CompiledMatchingDecoder
                    and type(self.num_detectors) is int and self.num_detectors >= 0
                    and type(self.num_observables) is int and self.num_observables >= 0
                    and all(type(a) is np.ndarray and a.shape == (0,) for a in (
                        self.edge_u, self.edge_v, self.edge_cu, self.edge_cv, self.edge_weight))
                    and type(self.edge_obs) is np.ndarray and self.edge_obs.shape == (0, self.num_observables)):
                found = False, 0, np.empty(0, dtype=bool)
        return found is not None and self._load_native(found)

    def _native_columns(self):
        """
        What sdim._native's `graph_columns` gives for this decoder's edges, or None: no native
        module, edges of other types than `_build_native` names, or edges that call refuses.
        """
        u, cu, v, cv, w, obs = self.edge_u, self.edge_cu, self.edge_v, self.edge_cv, self.edge_weight, self.edge_obs
        nd, no = self.num_detectors, self.num_observables
        if not (type(u) is type(cu) is type(v) is type(cv) is type(w) is type(obs) is np.ndarray
                and u.dtype == cu.dtype == v.dtype == cv.dtype == obs.dtype == np.int64
                and w.dtype == np.float64 and type(nd) is int and type(no) is int and 0 < nd < 2 ** 62
                and 0 <= no < 2 ** 62 and type(self.dimension) is int
                and all(a.flags.c_contiguous for a in (u, cu, v, cv, w, obs))):
            return None
        graph_columns = getattr(_sdim_native(), "graph_columns", None)
        if graph_columns is None:
            return None
        return graph_columns(u, cu, v, cv, w, obs, nd, no, self.dimension == 2, _MAX_EDGE_WEIGHT)

    def _load_native(self, found) -> bool:
        """
        `_build_native` from what `graph_columns` gave for this decoder's edges, or without
        PyMatching's graph from (batch, nodes, detectors with an edge). `_matching` is then made
        when it is first read (`_load_matching`). Leave the first decoder without a
        graph. Once a shot has loaded the solver, use the columns already here
        for the next large graph, even when the Python package is still absent.
        """
        if len(found) == 3:
            batch, nodes, has_edge = found
        else:
            batch, nodes, has_edge = found[0], found[4], found[8]
            if _is_loaded():
                self._matching = self._columns_matching(found)
            elif type(self) is CompiledMatchingDecoder and _use_columns(self.edge_u):
                self._matching = self._columns_matching(found, _matching_core._core)
        self._batch = batch
        self._num_nodes = nodes
        self._matchable = has_edge if nodes == self.num_detectors else has_edge[:nodes]
        return True

    def _columns_matching(self, found, core=None) -> pymatching.Matching:
        """`_matching` from what `graph_columns` gave for this decoder's edges."""
        matching = _native_columns_graph(found, self.edge_weight, core)
        if found[0]:
            no = self.num_observables
            matching.ensure_num_fault_ids(no if self.fast else max(no, _BATCH_MIN_FAULT_IDS))
        return matching

    def _graph(self):
        """The graph used for decoding, with its Python interface only after it was requested."""
        try:
            return self.__dict__["_matching"]
        except KeyError:
            pass
        return self._load_matching()

    @property
    def _matching(self):
        """Explicit access always gives PyMatching's own object, over the same graph."""
        if "_matching" not in self.__dict__ and "_num_nodes" not in self.__dict__:
            raise AttributeError("_matching")
        graph = self._graph()
        if type(graph) is not _FirstMatching:
            return graph
        # The import can let another thread finish this promotion or replace the graph.
        cls = _pymatching().Matching
        made = cls.__new__(cls)
        made._matching_graph = graph._matching_graph
        public = graph.__dict__.setdefault("public", made)
        if self.__dict__.get("_matching") is graph:
            key = self.__dict__.get("_original_matching")
            if key is not None and key[0] is graph:
                self._original_matching = public, key[1]
            self.__dict__["_matching"] = public
        return public

    @_matching.setter
    def _matching(self, graph):
        self.__dict__["_matching"] = graph

    @_matching.deleter
    def _matching(self):
        del self.__dict__["_matching"]

    def _graph_inputs(self):
        """A temporary view for a new graph, including a recovery or a change of fault ids."""
        if type(self) is not CompiledMatchingDecoder:
            return self
        u, v, weight, dimension = self._freeze_graph()
        labels = self._labels() if self._batch else None
        edges = object.__new__(CompiledMatchingDecoder)
        edges.__dict__.update(self.__dict__, edge_u=u, edge_v=v, edge_weight=weight, dimension=dimension)
        if labels is not None:
            edges.edge_cu, edges.edge_cv, edges.edge_obs = labels
        return edges

    def _load_matching(self):
        """
        The PyMatching graph of a decoder that `_load_native` left without one. Threads that need
        it at the same time may each make one, and all of them use the one that is kept.
        """
        edges = self._graph_inputs()
        # Large models leave the columns until a shot really needs
        # them. A previous graph may already have loaded the solver.
        made = None
        if (type(self) is CompiledMatchingDecoder and _matching_edges._MOST_COLUMNS < len(edges.edge_u) <= _FIRST_GRAPH_EDGES
                and not _is_loaded() and _use_columns(edges.edge_u)):
            found = edges._native_columns()
            if found is not None and found[0] == self._batch:
                made = edges._columns_matching(found, _matching_core._core)
        if made is None:
            made = _first_matching(edges)
        if made is None:
            found = edges._native_columns()
            made = _matching_graph(edges) if found is None else edges._columns_matching(found)
        graph = self.__dict__.setdefault("_matching", made)
        if graph is made and not self._batch:
            self._original_matching = graph, getattr(graph, "_matching_graph", None)
        self.__dict__.pop("_first_bounds", None)
        return graph

    def _forget_graphs(self) -> None:
        """Drops PyMatching's graphs. The next call that needs one makes it again."""
        self.__dict__.pop("_matching", None)
        self.__dict__.pop("_original_matching", None)
        self.__dict__.pop("_first_bounds", None)
        # Keep the edge snapshot. The lift, a concurrent graph build and any recorded line
        # numbers all refer to those edges. Only the PyMatching graph needs rebuilding.
        self._near = self._few = self._clock = self._shots_tables = self._local = None
        if type(self) is CompiledMatchingDecoder:
            self._unread = None
        self._lift_rows = None, None
        # The time spent on recovery must not trigger an optional table build.
        # After an allocation failure, keep this decoder on the ordinary batch
        # path. Rebuild only the graph needed for the next matching call.
        self._certified = self._first[0] = False
        self._packed = None, False

    def _lift_graph(self):
        """Endpoints, weights and dimension used by both the graph and its lift."""
        binary = self.__dict__.get("_binary")
        if binary is not None:
            return self._binary_edges(packed=True)[0]
        fixed = self.__dict__.get("_fixed_edges")
        if fixed is not None:
            return fixed
        return self.edge_u, self.edge_v, self.edge_weight, self.dimension

    def _guard(self):
        """The `_clock.Guard` that every shot has to pass before PyMatching gets it, or False."""
        guard = self._clock         # another thread may drop it with `_forget_graphs`
        if guard is None:
            u, v, weight, _ = self._lift_graph()
            guard = _clock.guard(self._num_nodes, u, v, weight) or False
            self._clock = guard
        return guard

    @property
    def _rows_graph(self):
        """What `MatchRows` calls `decode_batch` of for the shots it leaves: `_matching`, behind its guard if it has one."""
        matching = self._graph()
        return _GuardedRows(self) if self._guard() else matching

    def _by_guard(self, fired: np.ndarray, graph) -> np.ndarray:
        """
        The predictions at q = 2 on a graph with a guard, from `graph` (`_matching` or
        `_decode_certified`'s) for the shots that stay below the limit. A refused shot predicts no
        shift, as in the lift.
        """
        no = self.num_observables
        out = np.zeros((len(fired), no), dtype=np.int64)
        kinds, past = self._guard().rows(fired)
        below = np.flatnonzero(kinds == _clock.RETURNS)
        if len(below):
            out[below] = graph.decode_batch(fired[below])[:, :no]
        for row, edges in past.items():
            out[row] = np.asarray(self._observables())[edges].reshape(len(edges), no).sum(axis=0) % 2
        return out

    def __getattr__(self, name: str):
        # Only called for a missing attribute: the lift's arrays and a large decoder's graph
        # before their first use.
        if name in _LIFT:
            # Not from the attributes, which `_certifies` may drop on another thread.
            return self._build_lift()[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _build_lift(self) -> dict:
        """
        The arrays the lifting kernel and `_certify.tables` read (`_LIFT`). At q = 2 most decoders
        decode every block with `decode_batch`, so they are made on first use, not by `_build`.
        Two threads may both make them; each publishes complete arrays, all at once, so no
        thread reads an array another is still filling.
        """
        # The adjacency and the endpoint arrays must keep describing
        # the same edges even when a warm solver skipped _can_start.
        if type(self) is CompiledMatchingDecoder and "_batch" in self.__dict__:
            u, v, _, d = self._freeze_graph()
        else:
            u, v, d = self.edge_u, self.edge_v, self.dimension
        # The kernel finds the edge of a matched pair (u, v) in u's adjacency list: entries
        # adj_start[u] .. adj_start[u + 1] - 1 of adj_other (the other end, -1 for the
        # boundary) and adj_edge (the edge index). Every edge is listed at both of its ends.
        # "disallow" above refuses a second edge on the same pair, so the lookup is unique.
        edge_u = np.ascontiguousarray(u, dtype=np.int64)
        edge_v = np.ascontiguousarray(v, dtype=np.int64)
        lift = self._native_lift(edge_u, edge_v, d)
        if lift is None:
            inner = np.flatnonzero(edge_v >= 0)
            ends = np.concatenate([edge_u, edge_v[inner]])
            order = np.argsort(ends, kind="stable")
            adj_start = np.zeros(self.num_detectors + 1, dtype=np.int64)
            np.cumsum(np.bincount(ends, minlength=self.num_detectors), out=adj_start[1:])
            # Coefficients reduced mod q (the same residues as the stored ones, so every product
            # in the kernel is below q**2 < 2**62), and each edge's inverse coefficient at both
            # ends, 0 where there is none (the boundary end, or a coefficient that shares a
            # factor with q).
            cu, cv, labels = self._labels()
            coef_u = np.ascontiguousarray(np.asarray(cu, dtype=np.int64) % d)
            coef_v = np.ascontiguousarray(np.asarray(cv, dtype=np.int64) % d)
            lift = (adj_start, np.concatenate([edge_v, edge_u[inner]])[order],
                    np.concatenate([np.arange(len(edge_u), dtype=np.int64), inner])[order],
                    coef_u, coef_v, _inverses_of(coef_u, d), _inverses_of(coef_v, d),
                    np.ascontiguousarray(
                        np.asarray(labels, dtype=np.int64).reshape(len(edge_u), self.num_observables) % d))
        # Every array is finished before any is published, and all are published by one
        # dict update, so a thread that reads them sees none of them or all of them, complete.
        adj_start, adj_other, adj_edge, coef_u, coef_v, inv_u, inv_v, obs = lift
        arrays = {
            "_adj_other": adj_other,
            "_adj_edge": adj_edge,
            "_adj_start": adj_start,
            "_edge_u": edge_u,
            "_edge_v": edge_v,
            "_coef_u": coef_u,
            "_coef_v": coef_v,
            "_inv_u": inv_u,
            "_inv_v": inv_v,
            "_obs": obs,
        }
        if type(self) is CompiledMatchingDecoder:
            self.__dict__.update(arrays, _unread=None, _lift_rows=(None, None))
        else:
            self.__dict__.update(arrays)
        return arrays

    def _native_lift(self, edge_u: np.ndarray, edge_v: np.ndarray, d: int):
        """
        `_build_lift`'s arrays after edge_u and edge_v (contiguous int64) from sdim's native module
        (`decode_lift`, the same values), or None: no such kernel, arguments it does not take, or
        an edge with an end out of range, which the NumPy steps refuse as before.
        """
        native = _native_lift()
        nd, no = self.num_detectors, self.num_observables
        cu, cv, obs = self._labels()
        m = len(edge_u)
        if (native is None or type(d) is not int or not 0 < d < 1 << 63 or type(nd) is not int
                or not 0 <= nd < 1 << 62 or type(no) is not int or not 0 <= no < 1 << 62
                or edge_u.ndim != 1 or edge_v.shape != (m,)
                or not all(isinstance(a, np.ndarray) and a.dtype == np.int64 and a.flags.c_contiguous
                           for a in (cu, cv, obs))
                or cu.shape != (m,) or cv.shape != (m,) or obs.size != m * no):
            return None
        found = native(nd, d, edge_u, edge_v, cu, cv, obs.reshape(-1))
        if found is None:
            return None
        return found[:7] + (found[7].reshape(m, no),)

    @staticmethod
    def _key(u: int, v: int) -> tuple[int, int]:
        """A matched pair (u, v) as (lower, higher), or as (detector, -1) for the boundary."""
        if u < 0:
            u, v = v, u
        return (u, v) if v < 0 else (min(u, v), max(u, v))

    def __copy__(self):
        # The lift can read a contiguous array of endpoints in place. A
        # shallow copy must not let the new decoder edit those endpoints,
        # even when the solver was already loaded at the first shot.
        state = self.__getstate__()
        if type(self) is CompiledMatchingDecoder:
            for name in ("edge_u", "edge_v", "edge_weight", "edge_cu", "edge_cv", "edge_obs",
                         "edge_line", "edge_line_scale"):
                a = state.get(name)
                if isinstance(a, np.ndarray):
                    state[name] = a.copy()
        other = object.__new__(type(self))
        other.__setstate__(state)
        return other

    def __getstate__(self) -> dict:
        # The pickle carries the edges' lines, not the model they are read from.
        self._find_edge_lines()
        state = self.__dict__.copy()
        # A model has one edge per pair. Its source lines are derived
        # from the running graph and must follow a reordering in a copy.
        if type(self) is CompiledMatchingDecoder and self.edge_line is not None:
            u, v, _, _ = self._lift_graph()
            if not np.array_equal(u, self.edge_u) or not np.array_equal(v, self.edge_v):
                old = {pair: k for k, pair in enumerate(zip(u, v))}
                order = [old.get(pair, -1) for pair in zip(self.edge_u, self.edge_v)]
                if len(order) == len(old) and -1 not in order:
                    state["edge_line"] = self.edge_line[order]
                    state["edge_line_scale"] = self.edge_line_scale[order]
        # Copies rebuild from the caller's current arrays. A running
        # graph and its retries alone use the snapshots from first use.
        for k in _DERIVED:
            state.pop(k, None)
        if type(self) is CompiledMatchingDecoder:
            state.pop("_unread", None)
        state.pop("_lines_model", None)
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._build()

    def _find_edge_lines(self) -> None:
        """
        Sets `edge_line` and `edge_line_scale` from the model `compile_decoder_for_dem` kept, once,
        and then drops the model. Each edge's key is the one `compile_decoder_for_dem` built it
        from: its one or two detectors and its observables (at num_detectors + o) with their
        coefficients, by increasing target. Does nothing when there is no model to read.
        """
        dem = self.__dict__.get("_lines_model")
        if dem is None:
            return
        nd = self.num_detectors
        edge_u, edge_v, _, _ = self._lift_graph()
        # A lift and its recorded lines must name the same edges,
        # including when the caller reused the arrays after decoding.
        if type(self) is CompiledMatchingDecoder and "_coef_u" in self.__dict__ and not self._batch:
            cu_rows, cv_rows, obs_rows = self._coef_u, self._coef_v, self._obs
        else:
            binary = self.__dict__.get("_binary")
            cu_rows, cv_rows, obs = self._labels() if binary is not None else (self.edge_cu, self.edge_cv, self.edge_obs)
            obs_rows = np.asarray(obs, dtype=np.int64).reshape(len(edge_u), self.num_observables)
        keys = [tuple(sorted([(u, cu)] + ([(v, cv)] if v >= 0 else [])
                             + [(nd + o, c) for o, c in enumerate(obs) if c]))
                for u, cu, v, cv, obs in zip(*(np.asarray(a, dtype=np.int64).tolist() for a in (
                    edge_u, cu_rows, edge_v, cv_rows)), obs_rows.tolist())]
        line, scale = edge_sources(dem, keys)
        # Threads may make the first call together. Each one that still sees the model reads the
        # same lines, `edge_line` is set after `edge_line_scale` (a reader that sees it sees both),
        # and the model goes last, so no thread finds neither the model nor the lines.
        self.edge_line_scale = scale
        self.edge_line = line
        self.__dict__.pop("_lines_model", None)

    def _matching_draws(self, detections: np.ndarray) -> tuple[np.ndarray, np.ndarray | None] | None:
        """Rows to match and an optional map back to shot order. None leaves batching to the worker."""
        shots, width = detections.shape
        if (not 256 <= shots <= _MORE_SHOTS or width < 256 or detections.size > _MORE_ENTRIES
                or detections.dtype.kind not in "iu" or not detections.flags.c_contiguous or _sdim_native() is None):
            return None
        # Sample across the batch so a varied prefix cannot hide a long run of repetitions.
        # Use full rows as opaque bytes. Only equality is needed, even for wide residues.
        row_bytes = width * detections.itemsize
        keys = detections.view(np.dtype((np.void, row_bytes))).reshape(-1)
        if len(set(keys[::shots // 32][:32].tolist())) >= 16:
            return detections, None

        # On repeated rows, sorting can cost more than matching. The dictionary checks the
        # complete bytes of each key and keeps first-occurrence order. Bound the temporary
        # list of strings even for wide rows. The result has the original dtype and width.
        seen = {}
        inverse = np.empty(shots, dtype=np.intp)
        block = max(1, (1 << 20) // row_bytes)
        for start in range(0, shots, block):
            chunk = keys[start:start + block].tolist()
            inverse[start:start + block] = [seen.setdefault(key, len(seen)) for key in chunk]
        if len(seen) == shots:
            return detections, None
        rows = np.frombuffer(bytearray().join(seen), dtype=detections.dtype).reshape(-1, width)
        return rows, inverse

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """
        Matches and lifts every shot, up to `matching_passes` times (see the module docstring).

        Args:
            detections: (shots, num_detectors) array of detector values, of any integer dtype.
                Values are taken mod q.

        Returns:
            (shots, num_observables) int64 array of predicted observable shifts mod q.

        Raises:
            KeyError: PyMatching matched a pair of nodes that no edge joins.
            ValueError: `detections` is not (shots, num_detectors), or an edge coefficient has
                no inverse mod q (q is not prime).
        """
        if type(detections) is np.ndarray and detections.ndim == 2 and (
                len(detections) <= _FEW_SHOTS or (detections.size <= _MORE_ENTRIES and (
                    len(detections) <= _MORE_SHOTS or (len(detections) <= _LIFT_BATCH and not self._batch
                                                       and type(self.dimension) is int and self.dimension > 2)))):
            try:
                predictions = self._decode_few(detections) if self._batch else self._lift_few(detections)
            except MemoryError:
                self._forget_graphs()       # as in `_mends_graphs`, which would cost a tenth of a short call
                raise
            if predictions is not None:
                return predictions
        return self._decode_blocks(detections)

    @_mends_graphs
    def _decode_blocks(self, detections: np.ndarray) -> np.ndarray:
        """`decode_shots` block by block, for any number of shots."""
        _check_shape(detections, self.num_detectors)
        shots = detections.shape[0]
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        if self._num_nodes == 0 or self.num_observables == 0:
            return out
        # Blocks of shots, so that the int64 residuals and the fired masks take about
        # _BLOCK_ENTRIES entries whatever the batch size.
        step = max(1, _BLOCK_ENTRIES // max(1, detections.shape[1]))
        # `_decode_certified` keeps no int64 arrays of a block, so it takes larger ones.
        wide = step * _CERTIFIED_BLOCK
        buffer = None
        start = 0
        while start < shots:
            # Only the dense certificates interpret detector bytes as little-endian words.
            certified = (self._batch and np.little_endian
                         and self._certifies(shots - start, start == 0))
            if certified:
                size = wide
            elif self._first_tables() is not None:
                size = self._first_block(step)
            else:
                size = self._block_shots(step, shots - start)
            stop = start + size
            block = detections[start:stop]
            begin, start = start, stop
            if self._batch:
                began = time.perf_counter()
                if certified:
                    if buffer is None:
                        width = -(-self._num_nodes // 8)
                        rows = min(wide, shots)
                        buffer = (np.empty((rows, width), dtype=np.uint64),
                                  np.empty((rows, -(-width // 8)), dtype=np.uint64))
                    done = self._decode_certified(block, buffer, out[begin:stop])
                else:
                    fired = _fired_mod2(block, self._matchable)
                    if fired is None and self.fast:
                        # A float array: `fast` must not fall back to the lift (see
                        # `_decode_batch`), so its values go through `_residuals` first.
                        fired = _fired_mod2(_residuals(block, 2), self._matchable)
                    # Timed as `_decode_batch`, so that `_certifies`' tables come when they pay.
                    done = fired is not None and (
                        (self._first[0] is not False and self._decode_first(fired, out[begin:stop]))
                        or self._decode_batch(fired, out[begin:stop]))
                if done:
                    self._timed(certified, began, block.shape[0], begin == 0 or block.shape[0] == size)
                    continue
            stop = min(stop, shots)
            q = self._lift_graph()[3]
            for at in range(begin, stop, step):
                residuals = _residuals(detections[at:min(at + step, stop)], q)
                values = out[at:min(at + step, stop)]
                if type(self) is CompiledMatchingDecoder and type(q) is int and q > 2:
                    self._match_and_lift(residuals, values, self.matching_passes, None, True)
                else:
                    self._match_and_lift(residuals, values, self.matching_passes)
        return out

    def _decode_few(self, detections: np.ndarray):
        """
        `decode_shots` for at most `_MORE_SHOTS` shots at q = 2 with sdim's native module, where
        the checks and small arrays of the general way would take most of the time, or None when
        that way must decode them (see `DetectorRows` in native/src/decode_rows.hpp). The shots
        go to `decode_match`, with `_certifies`' tables once the decoder has them, else with those
        of `_local_tables`, which cost less than a call of `_decode_batch` on a small graph.
        PyMatching gets the first shots of the graphs that `_few_local` leaves to it.
        """
        if len(detections) > _FEW_SHOTS and detections.size > _BLOCK_ENTRIES:
            return self._decode_more(detections)
        if self._few is not None and not self.fast:
            return self._few(detections, self)
        if self._certified:
            return None
        if self._packed is False:
            local = self._few_local
            # Existing overrides can send all shots straight to PyMatching.
            tables = (local(len(detections)) if getattr(local, "__func__", None) is _DEFAULT_FEW_LOCAL
                      else local())
            most = ()
            if (tables is not None and tables.weights <= 2
                    and ("_matching" in self.__dict__ or _is_loaded() or not self._is_small())):
                limit = int(_DENSEST_TIED * self._num_nodes)
                # In a narrow strip with uniform weights the exact local solver often finishes every shot.
                # Even a single row sent away can cost the construction of the entire graph. Keep the old
                # limit on deep graphs and bound the extra work on long strips. Ties still go to PyMatching.
                if tables.weights == 1 and tables.depth <= 8:
                    limit = max(limit, min(64, int(_DENSEST_FIRST * self._num_nodes)))
                most = (limit,)
            self._packed = _few_rows(self, tables, *most), tables is not None
        packed, local = self._packed
        if packed is None:
            return None
        shots = len(detections)
        costs = self._costs
        if (self._certified is None and (shots > _FEW_SHOTS or costs[5] >= self._few_due) and np.little_endian
                and not packed.leaves):      # better tables would leave such shots too
            if (local and shots <= _FEW_SHOTS and costs[1] is None and costs[5] == 0
                    and _BUILD_SCALE and "_build_cost" not in self.__dict__):
                # There is no timing yet, so _worth_building would refuse.
                # Wait at least for the cheapest per-edge work before
                # checking the full cost of the installed kernels.
                self._few_due = _FEW_AMORTIZE * _BUILD_SCALE * len(self.edge_u) * _NATIVE_BUILD_SECONDS_PER_EDGE[True]
            else:
                if self._certifies(shots, True, few=True):
                    return self._decode_few(detections)
                # The calls before this one must pay for them, as the shots of one call are too few.
                cost = self._build_cost(costs[6] is not False)
                self._few_due = _FEW_AMORTIZE * cost if local else max(_AMORTIZE * cost, _SHORT_RUN_SECONDS)
        began = time.perf_counter()
        predictions = packed(detections, self)
        if predictions is not None:
            if not local:
                self._timed(False, began, shots)
            else:
                # Not the seconds per shot of `_decode_batch`, but the tables of `_certifies` are faster still.
                costs[5] += time.perf_counter() - began
        return predictions

    def _decode_more(self, detections: np.ndarray):
        """
        `_decode_few` for more shots than `_FEW_SHOTS` in more than one block, or None. It takes them until the
        decoder has `_certifies`' tables, on a graph where `_few_local` gives tables and leaves no shot for its
        number of events. So a dense shot does not make the first call load PyMatching. It does not make
        `_certifies`' tables, with which `_decode_blocks` was no faster on surface and repetition codes. But
        where more than `_RETRY_FRACTION` of the shots are left to PyMatching, that way goes on, since it
        chooses the faster decoding. A few shots then tell it the time that PyMatching alone takes.
        """
        _check_shape(detections, self.num_detectors)
        if self._certified:
            return None
        made = self._packed
        if made is False:
            tables = self._few_local()
            if tables is None or tables.weights <= 2:
                return None
            self._packed = made = _few_rows(self, tables), True
        packed, local = made        # another thread may drop `_packed`
        tables = self._local       # a concurrent recovery can drop it
        if packed is None or not local or tables is None or tables.weights <= 2:
            return None
        parts = []
        step = max(1, _BLOCK_ENTRIES // detections.shape[1])
        for start in range(0, len(detections), step):
            if packed.share > _RETRY_FRACTION:
                for shots in _BATCH_PROBES if self._costs[1] is None else ():
                    block = detections[start:start + shots]
                    began = time.perf_counter()
                    fired, part = _fired_mod2(block, self._matchable), np.zeros((len(block), self.num_observables), np.int64)
                    if not len(block) or fired is None or not self._decode_batch(fired, part):
                        break
                    self._timed(False, began, len(block))
                    parts.append(part)
                    start += len(block)
                parts.append(self._decode_blocks(detections[start:]))
                break
            began = time.perf_counter()
            part = packed(detections[start:start + step], self)
            if part is None:
                return None
            self._costs[5] += time.perf_counter() - began
            parts.append(part)
        return np.concatenate(parts)

    def _few_local(self, shots=None):
        """
        `_local_tables` for `_decode_few`, or None where PyMatching takes less time for the first
        shots, without a boundary. With one or two edge weights it gets the
        dense shots too (`_DENSEST_TIED`), since ties leave many of them to it anyway. Other graphs
        keep their dense shots here, unlike in `_decode_first`. On rotated
        surface codes of distance 3 to 21 and repetition codes of distance 9 to 81, the first 200
        shots took 0.2 to 0.96 of PyMatching's time with up to a third of the detectors fired.
        A small decoder (`_is_small`) keeps all of its shots here while PyMatching is not loaded.
        """
        tables = None if self.fast else self._local_tables(shots is None or shots >= _PART_SHOTS)
        if tables is None or tables.depth == math.inf and (
                "_matching" in self.__dict__ or _is_loaded() or not self._is_small()):
            return None
        return tables

    def _lift_few(self, detections: np.ndarray):
        """
        `_match_and_lift` for a few shots in one native call. An
        equal-weight solver may take larger, sparse batches too. It returns
        None when the general way must decode them.
        """
        key, lift = self._lift_rows
        large = len(detections) > _LIFT_SHOTS
        # Check both identities before using the cached bound method.
        # A short batch needs no further checks (see _row_lift).
        if (key is not None and not large and lift is not None and key[0] is self.__dict__.get("_matching")
                and key[1] is getattr(key[0], "_matching_graph", None)):
            return lift(detections, self.matching_passes)
        if not self._num_nodes:
            if detections.shape[1] != self.num_detectors:
                return None
            return np.zeros((len(detections), self.num_observables), dtype=np.int64)
        if key is None and not large and "_matching" in self.__dict__:
            # Before making the solver, a loaded graph can see many entirely empty batches.
            # With no key, the cached function only tests for zeros, on any graph.
            quiet = lift
            if (quiet is None and type(self) is CompiledMatchingDecoder and type(self.dimension) is int
                    and 2 < self.dimension < 1 << 31 and type(self.matching_passes) is int and self.matching_passes > 0):
                quiet = getattr(getattr(_sdim_native(), "LiftRows", None), "_quiet", None)
                if quiet is not None and self.__dict__.get("_lines_model") is None:
                    graph = self.__dict__.get("_matching")
                    if (not self._original_graph(graph, getattr(graph, "_matching_graph", None))
                            or self._guard() or not self._num_nodes or not self.num_observables):
                        quiet = None
            if quiet is not None:
                answer = quiet(detections, self.num_detectors, self.num_observables)
                if answer is not None:
                    if lift is None:
                        self._freeze_graph()
                        if self.__dict__.get("_lines_model") is None:
                            # A caller can still own the arrays of a hand-built graph.
                            # Validate and freeze its coefficients as an ordinary lift would.
                            _ = self._adj_start
                        self._lift_rows = None, quiet
                    return answer
        # The solver caches paths for a block of up to _FEW_SHOTS rows. Even
        # a sparse pair can need a path across nearly the entire graph.
        bounded = not large or min(len(detections), _FEW_SHOTS) * self.num_detectors <= _BLOCK_ENTRIES
        # Before the first graph is loaded, try the answer that needs no PyMatching.
        if key is None and "_matching" not in self.__dict__ and self._can_start():
            if (large and bounded and self.__dict__.get("_lines_model") is not None
                    and len(detections) * self.num_observables <= _BLOCK_ENTRIES):
                answer = self._first_pairs(detections)
                if answer is not None and "_matching" not in self.__dict__:
                    return answer
            if ("_matching" not in self.__dict__ and detections.shape[1] == self.num_detectors
                    and detections.size <= _MORE_ENTRIES
                    and detections.dtype.isnative and detections.dtype.kind in "biu"
                    and (detections.size <= _BLOCK_ENTRIES or (detections.flags.aligned
                         and detections.flags.c_contiguous and detections.dtype != np.uint64))
                    and (detections.size <= _FIRST_EVENTS or np.count_nonzero(detections) <= _FIRST_EVENTS)):
                # A short quiet call has already counted against the first-call budget.
                # Leave the event arrays unmade when no entry needs reduction.
                if (not large and detections.size <= 256 and not np.count_nonzero(detections)
                        and "_matching" not in self.__dict__):
                    return np.zeros((len(detections), self.num_observables), dtype=np.int64)
                scan = getattr(_sdim_native(), "fired_detectors", None)
                if scan is not None:
                    events = scan(_aligned_contiguous(_reduce_uint64(detections, self.dimension)), self.dimension)
                    answer = self._first_edges(*events)
                    if answer is not None and "_matching" not in self.__dict__:
                        return answer
                    del events
                    # A tie or a residual needs the ordinary passes. Load the graph before
                    # the first large block holds its dense int64 copy through the import.
                    if len(detections) > _LIFT_SHOTS and not self._guard():
                        # A first shot sent to PyMatching would have built the equal-weight
                        # solver too. Keep it available without caching more paths than
                        # one ordinary block can hold.
                        if bounded:
                            self._row_lift(False)
                        else:
                            _ = self._graph()
        if not bounded:
            return None
        lift = self._row_lift(large)
        return None if lift is None else lift(detections, self.matching_passes)

    def _can_start(self) -> bool:
        """The native reader left PyMatching unloaded. Never bypass a replacement graph."""
        if not (type(self) is CompiledMatchingDecoder and type(self.dimension) is int
                and 2 < self.dimension < 1 << 31 and type(self.matching_passes) is int
                and self.matching_passes > 0 and not _is_loaded()
                and (_matching_core._core is None or len(self.edge_u) > _FIRST_GRAPH_EDGES)):
            return False
        # Compilation from a model keeps one edge per pair. For hand-built graphs, let the
        # loader refuse duplicates even when the first events are on another component.
        state = self.__dict__
        cell = state.get("_first_bounds")
        if cell is not None:
            # These answers take longer than a loaded solver does. After many of them loading it costs less.
            cell[1] -= 1
            fixed = state.get("_fixed_edges")
            return cell[1] > 0 and (fixed is None or fixed[3] == self.dimension)
        fixed = state.get("_fixed_edges")
        if fixed is not None and fixed[3] != self.dimension:
            return False
        if state.get("_lines_model") is None:
            if self.num_detectors >= 1 << 31:
                return False
            u, v = (self.edge_u, self.edge_v) if fixed is None else fixed[:2]
            key = np.minimum(u, v) * self.num_detectors + np.maximum(u, v)
            key.sort()
            if (key[:-1] == key[1:]).any():
                return False
        # Validate once. A first nonempty shot fills the bounds, shared by later calls
        # until the graph is loaded. Keep the cell separate so recovery can discard it.
        # The edges that the graph will get are those of this call.
        if fixed is None:
            self._freeze_graph()
        # The length bounds, remaining budget and direct solver share the same lifetime.
        state.setdefault("_first_bounds", [None, _FIRST_BUDGET, None])
        if "_matching" in state:  # another thread finished loading the graph while the keys were sorted
            state.pop("_first_bounds", None)
            return False
        return True

    def _first_pairs(self, detections):
        """A first batch made entirely of forced edges. Leave an undecided batch to the usual route."""
        cell = self.__dict__.get("_first_bounds")
        if cell is None:
            return None
        if cell[2] is None:
            fixed = self.__dict__.get("_fixed_edges")
            if fixed is None:
                return None
            w = fixed[2]
            if (type(w) is not np.ndarray or w.dtype != np.float64 or w.ndim != 1
                    or not 0 < w.size <= _BLOCK_ENTRIES or not np.all(w == w[0]) or self._guard()):
                cell[2] = False
            else:
                cell[2] = _lift_rows(self, direct=True) or False
        if not cell[2] or "_matching" in self.__dict__:
            return None
        result = cell[2](detections, self.matching_passes)
        if result is None:
            return None
        answer, active = result
        if active:
            cell[1] -= _EVENT_COST
        return answer

    def _first_edges(self, ptr, det, val):
        if not det.size or not self.num_observables or not self._num_nodes:
            return np.zeros((ptr.size - 1, self.num_observables), dtype=np.int64)
        # Bound both the observable columns gathered per event and the result per shot.
        if (det.size > 4096 or max(det.size, ptr.size - 1) * self.num_observables > _BLOCK_ENTRIES
                or self._guard()):
            return None
        cell = self.__dict__.get("_first_bounds")
        if cell is not None:
            cell[1] -= _EVENT_COST
        bounds = cell[0] if cell is not None else None
        if bounds is None:
            u, v, weight, _ = self._lift_graph()
            lengths = integer_weights(weight)[0]
            least = int(lengths.min())
            if least <= 0:
                return None
            inner = v >= 0
            reach = int(np.abs(u[inner] - v[inner]).max(initial=0))
            bounds = lengths < 2 * least, reach
            if cell is not None:
                cell[0] = bounds
        return self._disjoint_lift(ptr, det, val, *bounds)

    def _disjoint_lift(self, ptr, det, val, short_edges, reach):
        """A unique correction by disjoint edges, before loading PyMatching, or None.

        Write L for the least edge length. Two events that are each other's only neighbour
        get half the length of their edge each. A single event gets the length of its edge
        to the boundary. Every chosen edge must be shorter than 2L.

        The sum of these shares is a strict lower bound on every other matching. A different
        pair of paired events needs at least two edges and has shares below 2L. A single is
        at least four edges from every other event, and the two shares are below 4L. A path
        to the boundary from a paired event costs at least L, more than its share. Check that
        peeling the chosen edges leaves no residual, so later passes have nothing to do.
        """
        n, q = self.num_detectors, self.dimension
        if (det.size > 4096 or n * ptr.size >= 1 << 62
                or det.size * self.num_observables > _BLOCK_ENTRIES):
            return None
        # Look up the neighbours of every event in the ordered list of (row, detector).
        # The extra place between rows keeps a boundary (-1) from finding a detector.
        row = np.repeat(np.arange(ptr.size - 1, dtype=np.int64), np.diff(ptr))
        base = row * (n + 1)
        keys = base + det
        first = self._adj_start[det]
        sizes = self._adj_start[det + 1] - first
        if sizes.sum() > 1 << 16:
            return None
        event = np.repeat(np.arange(det.size), sizes)
        adj = (first - np.cumsum(sizes) + sizes)[event] + np.arange(event.size)
        other = self._adj_other[adj]
        want = base[event] + other
        at = np.searchsorted(keys, want)
        paired = keys[np.minimum(at, det.size - 1)] == want
        pair = event[paired]
        if (np.diff(pair) == 0).any():
            return None
        single = np.ones(det.size, dtype=bool)
        single[pair] = False
        if single.any():
            close = (row[1:] == row[:-1]) & (np.diff(det) <= 3 * reach)
            if (close & (single[1:] | single[:-1])).any():
                return None
        edge = self._adj_edge[adj[paired | (single[event] & (other == -1))]]
        if edge.size != det.size or not short_edges[edge].all():
            return None
        left = self._edge_u[edge] == det
        power = (val % q) * np.where(left, self._inv_u[edge], self._inv_v[edge]) % q
        if not power.all() or (power[pair] != power[at[paired]]).any():
            return None
        out = np.zeros((ptr.size - 1, self.num_observables), dtype=np.int64)
        np.add.at(out, row[left], power[left, None] * self._obs[edge[left]] % q)
        out %= q
        return out

    def _row_lift(self, large: bool):
        """The native solver with its graph. Large batches are for equal weights only."""
        key, lift = self._lift_rows
        if large and key is not None:
            matching = self._graph()
            graph = getattr(matching, "_matching_graph", None)
            if key[0] is matching and key[1] is graph:
                return lift if getattr(lift, "_uniform", False) else None
            if not self._original_graph(matching, graph):
                return None
        if large:
            # Let a first batch use the same solver as a later one. Leave other graphs
            # and callbacks to the general lift, which can group repeated event sets.
            _, _, w, q = self._lift_graph()
            if (type(self) is not CompiledMatchingDecoder or type(q) is not int
                    or q <= 2 or type(w) is not np.ndarray or w.ndim != 1
                    or not 0 < w.size <= _BLOCK_ENTRIES
                    or w.dtype != np.float64 or not np.all(w == w[0])):
                return None
            lift = self._row_lift(False)
            return lift if getattr(lift, "_uniform", False) else None
        # LiftRows holds a bound method. Either its owner or the outer
        # matching object can change while the other one stays in place.
        matching = self._graph()
        graph = getattr(matching, "_matching_graph", None)
        if key is None or key[0] is not matching or key[1] is not graph:
            lift = None if self._guard() else _lift_rows(self)      # it calls PyMatching itself
            self._lift_rows = (matching, graph), lift
        return lift

    @_mends_graphs
    def _lift_sparse(self, ptr, det, val) -> np.ndarray:
        """The loop sampler's checked rows. Leave gaps between events out of every matching pass."""
        solve = getattr(self._row_lift(False), "_sparse", None)
        if solve is not None:
            out = solve(ptr, det, val, self.matching_passes)
            if out is not None:
                return out
        return self.decode_shots_sparse(ptr, det, val)

    # The native dense sampler is faster than sample_sparse on the matching
    # grid. A caller that already has sparse rows can use them directly.
    prefers_dense_samples = True

    @_mends_graphs
    def decode_shots_sparse(self, shot_ptr: np.ndarray, detectors: np.ndarray,
                            values: np.ndarray) -> np.ndarray:
        """Predict observable shifts from the three arrays of a SparseDetectors batch.

        Use `decoder.decode_shots_sparse(*rows)` for the rows from `sample_sparse`.
        Detector indices must be strictly increasing within each shot. Values
        are reduced mod q. At q = 2, graphs eligible for batch matching use
        only the event lists and bit-packed rows. Other graphs need the
        ordinary lift, so they expand one bounded block at a time.
        """
        # Reading q alone must not expand every packed binary label.
        q = 2 if self._batch else self._lift_graph()[3]
        ptr, idx, val = checked_sparse_rows(shot_ptr, detectors, values, self.num_detectors, q)
        shots = len(ptr) - 1
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        if not shots or not self._num_nodes or not self.num_observables or not len(idx):
            return out
        if not self._batch:
            from sdim.dem import SparseDetectors
            step = max(1, _BLOCK_ENTRIES // self.num_detectors)

            def original(method, implementation):
                return getattr(method, "__func__", None) is implementation and getattr(method, "__self__", None) is self

            direct = (type(self) is CompiledMatchingDecoder and type(q) is int
                      and 2 <= q < 1 << 31
                      and original(self.decode_shots, _DEFAULT_DECODE)
                      and original(self._decode_blocks, _DEFAULT_BLOCKS))
            if (direct and self._lift_rows[0] is None and "_matching" not in self.__dict__
                    and shots <= _MORE_SHOTS and idx.size <= _FIRST_EVENTS and self._can_start()):
                answer = self._first_edges(ptr, idx, val)
                if answer is not None:
                    return answer
            for start in range(0, shots, step):
                stop = min(start + step, shots)
                lo, hi = ptr[start], ptr[stop]
                offsets = ptr[start:stop + 1] - lo
                if not direct or stop - start <= _LIFT_SHOTS:
                    rows = SparseDetectors(offsets, idx[lo:hi], val[lo:hi])
                    out[start:stop] = self.decode_shots(rows.to_dense(self.num_detectors))
                    continue
                if lo == hi:
                    continue
                # Empty syndromes predict zero. When there are fewer entries than
                # shots, expand only the nonempty rows, preserving their order.
                live = None
                if hi - lo < stop - start:
                    live = np.flatnonzero(offsets[1:] != offsets[:-1])
                    offsets = np.append(offsets[live], hi - lo)
                    live += start
                # Reduce the listed entries before expansion. The new dense
                # block can serve as the lift's private, writable residuals.
                rows = SparseDetectors(offsets, idx[lo:hi], val[lo:hi] % q)
                residuals = rows.to_dense(self.num_detectors)
                target = out[start:stop] if live is None else np.zeros((len(live), self.num_observables), np.int64)
                self._match_and_lift(residuals, target, self.matching_passes, None, q > 2)
                if live is not None:
                    out[live] = target
            return out

        ptr, idx = self._matched_events(ptr, idx, val)
        n = self._num_nodes
        width = (n + 7) // 8
        step = max(1, _BLOCK_ENTRIES // width)
        match = getattr(_sdim_native(), "decode_match_sparse", None)
        stop = 0
        while stop < shots:
            use_solver = (match is not None and self._certifies(shots - stop, stop == 0)
                          and self._near is not None)
            size = step if use_solver or self._first_tables() is None else self._first_block(step)
            start, stop = stop, min(stop + size, shots)
            lo, hi = ptr[start], ptr[stop]
            if lo == hi:
                continue
            offsets = ptr[start:stop + 1] - lo
            events = idx[lo:hi]
            target = out[start:stop]
            began = time.perf_counter()
            if use_solver:
                packed = np.empty((len(target), width), dtype=np.uint8)
                rest = np.empty(len(target), dtype=np.int64)
                predictions = (True,) if getattr(self._near, "has_unread", False) else ()
                left = match(self._near, offsets, events, packed, target, rest, *predictions)
                self._certified[2] = left / len(target)
                if left:
                    target[rest[:left]] = self._predict_packed(packed[:left])
            elif (self._first[0] is not False
                    and self._decode_first_events(offsets, events, target, self._predict_packed)):
                continue
            else:
                target[:] = self._predict_packed(_packed_rows(offsets, events, width))
            if match is not None:
                self._timed(use_solver, began, len(target), start == 0 or len(target) == step)
        return out

    def _matched_events(self, ptr, idx, val) -> tuple:
        """(offsets, events) of the events that `_fired_mod2` would set. A prefix sum remaps the offsets."""
        keep = (val & 1).astype(bool)
        if self._num_nodes < self.num_detectors:
            keep &= idx < self._num_nodes
        if not self._matchable.all():
            keep[keep] = self._matchable[idx[keep]]
        if keep.all():
            return ptr, idx
        counts = np.empty(len(keep) + 1, dtype=np.int64)
        counts[0] = 0
        np.cumsum(keep, out=counts[1:])
        return counts[ptr], idx[keep]

    def _loop_tables(self, shots: int) -> tuple | None:
        """
        The tables for the loop that samples and decodes (_sample_decode.py) and `shots` more shots, or None where
        `decode_shots` would not take `decode_match` now, as before its tables pay for themselves.
        """
        if (self.fast or not self._batch or not self._num_nodes or not 0 < self.num_observables <= 64
                or self._certified is False or not hasattr(_sdim_native(), "MatchShots")):
            return None
        if not self._certifies(shots, True) or self._near is None:
            return None
        if self._shots_tables is None or self._shots_tables[0] is not self._near:
            self._shots_tables = self._near, _sdim_native().MatchShots(
                self._near, self._matchable.astype(np.uint8), self.num_detectors, self.num_observables)
        return self._shots_tables[1], 0, 0, 0

    def _loop_left(self, offsets, detectors, values) -> np.ndarray:
        """The predictions of shots that the loop left, by PyMatching."""
        ptr, events = self._matched_events(offsets, detectors, values)
        shots, width = len(ptr) - 1, (self._num_nodes + 7) // 8
        out = np.empty((shots, self.num_observables), dtype=np.int64)
        step = max(1, _BLOCK_ENTRIES // width)
        for start in range(0, shots, step):
            part = ptr[start:start + step + 1]
            out[start:start + step] = self._predict_packed(_packed_rows(part - part[0], events[part[0]:part[-1]], width))
        return out

    def _decode_shots_threads(self, detections: np.ndarray, threads: int) -> np.ndarray:
        """
        `decode_shots` on up to `threads` threads, with the same predictions (see `_threads`).
        At q above 2 "pymatching" stays on one thread, whatever `threads` is.
        """
        if (type(detections) is np.ndarray and detections.ndim == 2 and len(detections) < _threads.FEWEST_SHOTS
                and type(threads) is int and threads > 0):
            return self.decode_shots(detections)
        return _threads.decode_matching(self, detections, _threads.check_threads(threads))

    def _decode_shots_sparse_threads(self, shot_ptr, detectors, values, threads: int) -> np.ndarray:
        """
        `decode_shots_sparse` on up to `threads` threads, with the same predictions. At q above 2
        "pymatching" stays on one thread.
        """
        return _threads.decode_matching_sparse(self, shot_ptr, detectors, values,
                                               _threads.check_threads(threads))

    @_mends_graphs
    def _predict_packed(self, packed):
        """Use the original graph for ties. Isolate an unmatchable shot on refusal."""
        if self._guard():
            return self._by_guard(np.unpackbits(packed, axis=1, count=self._num_nodes, bitorder="little"),
                                  self._graph())
        try:
            return self._graph().decode_batch(packed, bit_packed_shots=True)[:, :self.num_observables]
        except ValueError:
            # Odd parity in a component without a boundary predicts no shift.
            predictions = np.zeros((len(packed), self.num_observables), dtype=np.int64)
            for i, row in enumerate(packed):
                try:
                    result = self._graph().decode_batch(row[None, :], bit_packed_shots=True)
                    predictions[i] = result[0, :self.num_observables]
                except ValueError:
                    pass
            return predictions

    def _first_block(self, step: int) -> int:
        """
        The most shots of the next block while `_decode_first` may take it: a few for the first one,
        which tells `_worth_building` the time per shot, then `step`.
        """
        return step if self._first[2] else min(step, max(1, _BLOCK_ENTRIES // (64 * self._num_nodes)))

    def _first_tables(self):
        """
        The tables with which `_decode_first` may take the next block, or None. It takes blocks
        while no shot has needed PyMatching's graph, which a large decoder makes when it is first
        read, and until `_certifies` has made its tables. Where it makes none, it takes them until
        the shots have taken about as long as the graph would. Another thread may
        end this at any time, so the caller uses the tables it got and does not read `_first` again.
        """
        tables = self._first[0]
        if tables is False or not self._batch:
            return None
        if "_matching" in self.__dict__ or self._certified or (
                (self.fast or self._certified is False or not np.little_endian) and self._first[1]
                > _GRAPH_SECONDS_PER_EDGE * len(self.edge_u) + (0.0 if _is_loaded() else _LOAD_SECONDS)):
            self._first[0] = tables = False
        elif tables is None:
            made = self._local_tables()
            # Without a way to the boundary nearly every shot is left to PyMatching.
            self._first[0] = tables = (made if made is not None and (self._is_small() or made.depth < math.inf)
                                       else False)
        return None if tables is False else tables

    def _local_tables(self, check_parts=True):
        """
        `match_tables_local`'s tables, made once in one pass over the edges, or None: no such
        kernel, more than 64 observables, or edges that it does not take.
        """
        if self._local is False:
            native = _sdim_native()
            make = getattr(native, "match_tables_local", None)
            if not check_parts:
                make = getattr(native, "_match_tables_first", make)
            made = None
            save = (getattr(native, "_saved_match_tables", None)
                    if type(self) is CompiledMatchingDecoder and "_binary" not in self.__dict__ else None)
            masks = False
            if save is None:
                (u, v, weight, _), labels = self._binary_edges(packed=True)
                masks = type(labels) is np.ndarray and hasattr(native, "_match_tables_masks")
                edges = u, v, weight, labels if masks else self._observables()
            else:
                edges = self.edge_u, self.edge_v, self.edge_weight, self.edge_obs
            if (masks and all(isinstance(a, np.ndarray) and a.flags.c_contiguous and a.flags.aligned and a.dtype == t
                              for a, t in zip(edges, (np.int64, np.int64, np.float64, np.uint64)))):
                made = native._match_tables_masks(self._num_nodes, *edges, check_parts)
            elif (make is not None and 0 < self.num_observables <= 64
                    and all(isinstance(a, np.ndarray) and a.flags.c_contiguous and a.flags.aligned and a.dtype == t
                            for a, t in zip(edges, (np.int64, np.int64, np.float64, np.int64)))
                    and edges[3].shape == (len(edges[0]), self.num_observables)):
                if save is None:
                    made = make(self._num_nodes, *edges)
                else:
                    made, saved = save(self._num_nodes, *edges, check_parts)
                    if saved is not None:
                        self.__dict__.setdefault("_binary", saved)
            # An unsupported shape or a weight outside the bucket
            # range can leave all-zero rows to the ordinary solver.
            # This is still the first read, even with no graph yet.
            if save is not None and "_binary" not in self.__dict__:
                self._binary_edges()
            if made is not None and (check_parts or self._num_nodes > _MANY_NODES):
                made = self._without_guard(made)
            self._local = made if made is not None and made.usable else None
        return self._local

    def _without_guard(self, tables):
        """
        `tables`, told when no shot of a very large graph needs the guard. The bound of `clock_bound` in
        native/src/match_kernel.hpp falls with the nodes, and there it would leave ordinary shots.
        """
        if self._num_nodes > _MANY_NODES and not self._guard():
            tables.guarded = False
        if getattr(tables, "has_unread", False):
            # A distant event may cause _clock to round the weights of the entire shot.
            # With a parity-only guard, all closed components are still checked.
            guard = self._guard()
            if not guard or guard.parity_only:
                tables._allow_unread()
        return tables

    def _is_small(self) -> bool:
        """
        Whether PyMatching's graph takes far less time than loading PyMatching. Such a decoder starts
        without it only while PyMatching is not loaded, whatever the graph and the shots are.
        """
        return len(self.edge_u) <= _matching_edges._MOST_COLUMNS

    def _decode_first(self, fired: np.ndarray, out: np.ndarray) -> bool:
        """
        The predictions of `_decode_batch` for the first shots of a large decoder. They come from
        `decode_match` with tables that are made around the events of each shot
        (`match_tables_local` in native/src/decode_match.cpp), which takes one pass over the edges.
        PyMatching's graph takes some twenty times as long, and it is made only when a shot has
        corrections of least weight that move different observables. False, with `out` untouched,
        when it does not apply (`_decode_first_events`) or PyMatching refused one of those shots.
        """
        offsets = np.zeros(fired.shape[0] + 1, dtype=np.int64)
        flat = np.flatnonzero(fired)
        np.cumsum(np.bincount(flat // fired.shape[1], minlength=fired.shape[0]), out=offsets[1:])
        flat %= fired.shape[1]

        def rest_of(packed):
            rows = np.unpackbits(packed, axis=1, count=fired.shape[1], bitorder="little")
            found = np.zeros((len(rows), self.num_observables), dtype=np.int64)
            return found if self._decode_batch(rows, found) else None

        return self._decode_first_events(offsets, flat, out, rest_of)

    def _decode_first_events(self, offsets, events, out: np.ndarray, rest_of) -> bool:
        """
        `_decode_first` from the events of each shot. `rest_of(packed)`: the predictions of the
        shots that are left to PyMatching, from their bit-packed rows, or None. A block with a
        dense shot goes to PyMatching (see `_DENSEST_FIRST`).
        """
        tables = self._first_tables()
        if tables is None:
            return False
        densest = _DENSEST_FIRST if tables.weights > 2 else _DENSEST_TIED
        if not self._is_small() and np.diff(offsets).max(initial=0) > densest * self._num_nodes:
            return False
        began = time.perf_counter()
        shots = out.shape[0]
        predicted = np.zeros(out.shape, dtype=np.int64)
        packed = np.empty((shots, (self._num_nodes + 7) // 8), dtype=np.uint8)
        rest = np.empty(shots, dtype=np.int64)
        predictions = (True,) if getattr(tables, "has_unread", False) else ()
        left = _sdim_native().decode_match_sparse(tables, offsets, events, packed, predicted, rest, *predictions)
        self._first[1] += time.perf_counter() - began
        self._first[2] += shots
        if left:
            found = rest_of(packed[:left])
            if found is None:
                return False
            predicted[rest[:left]] = found
        out[:] = predicted
        return True

    def _decode_batch(self, fired: np.ndarray, out: np.ndarray) -> bool:
        """
        The predictions of `_match_and_lift` at q = 2 from one `decode_batch` call, when the
        decoder qualifies (`_batch_applies`).

        With more than 64 fault ids, PyMatching's decode_batch XORs the fault ids of the edges
        on the same shortest paths, between the same matched detection events, that
        `decode_to_edges_array` returns, on the same graph. With every edge weight positive
        after PyMatching rounds it, those edges are a forest whose odd-degree detectors are the
        fired ones. Peeling it at q = 2 then gives every edge power 1 and leaves no residual on
        a matchable detector, so the lift's prediction is the XOR of the edges' observables,
        which is what decode_batch returns, and the later passes have nothing to do.

        With `fast`, the edges carry only the observables as fault ids, so there are at most 64
        of them, and decode_batch reads the prediction off the 64-bit observable masks that it
        carries along while matching. The matching and its weight are the same, but between two
        matched detection events the masks may follow another path of the same weight than the
        one `decode_to_edges_array` returns. A prediction can then differ from the lift's only
        on a shot that has two or more corrections of minimum weight with different
        observables. With more than 64 observables, PyMatching reads the shortest paths as
        above, and `fast` changes nothing.

        A block that PyMatching refuses goes to the lift without `fast`, which gives the same
        predictions. With `fast` the lift could break a tie another way, and a shot's prediction
        would then depend on the other shots of its block. So with `fast` each shot of a
        refused block is decoded alone with `Matching.decode`, which reads the same 64-bit
        masks as decode_batch, and a shot PyMatching refuses predicts no shift, as in the lift.

        Args:
            fired: (shots, matching nodes) uint8 array from `_fired_mod2`, 1 where a matchable
                detector has an odd value.
            out: (shots, num_observables) int64 array of zeros, filled in place.

        Returns:
            bool: False, with `out` untouched, when PyMatching refused the block (a shot with odd
                parity in a component without a boundary) and `fast` is off. The caller then
                decodes the block shot by shot, which predicts no shift for such a shot.
        """
        no = self.num_observables
        if self._guard():
            out[:] = self._by_guard(fired, self._graph())
            return True
        try:
            predictions = self._graph().decode_batch(fired)
        except ValueError:
            if not self.fast:
                return False
            for s in np.flatnonzero(fired.any(axis=1)).tolist():
                try:
                    out[s] = self._graph().decode(fired[s])[:no]
                except ValueError:
                    pass
            return True
        out[:] = predictions[:, :no]
        return True

    def _certifies(self, remaining: int = 0, first: bool = False, few: bool = False) -> bool:
        """
        Whether `decode_shots` decodes its next block with `_decode_certified` rather than
        `_decode_batch`. Both give the same predictions, so this only weighs their speed: not
        before its tables pay for themselves (`_worth_building`), then the certified decoding,
        unless the last blocks decoded each way found it slower. It is tried again every
        `_RETRY_BLOCKS` blocks, and `_decode_batch` is first timed after a block where
        `_decode_certified` decoded more than `_RETRY_FRACTION` of the shots again.

        Args:
            remaining: The shots of this `decode_shots` call from the next block on.
            first: Whether the next block is the first of its call.
            few: Whether `_decode_few` asks, whose own seconds then count.
        """
        if self.fast or not self._batch:
            return False
        if self._certified is None:
            if not self._worth_building(remaining, first, few):
                return False
            made = _masks_and_tables(self)
            if made:
                self._near = _match_tables(self, made[1])
                guard = self._near is None and self._guard()
                if guard and not guard.parity_only:
                    # `presolve` keeps the full weights where the guard rounds them, and does not know which
                    # shots these are. So the guard gets them all, and a shot has one answer.
                    made = False
            if made:
                self._few = _few_rows(self, self._near) if self._near is not None else None
            self._certified = made
            if made:
                self._first[0] = False
                if not self._is_small():
                    # On a large graph these take a third of what the tables do. The lift makes them again.
                    for name in _LIFT:
                        self.__dict__.pop(name, None)
        if self._certified is False:
            return False
        certified, exact, blocks = self._costs[:3]
        if certified is None or blocks % _RETRY_BLOCKS == 0:
            return True
        if exact is None:
            return self._certified[2] <= _RETRY_FRACTION
        return certified <= exact

    def _worth_building(self, remaining: int, first: bool, few: bool = False) -> bool:
        """
        Whether to make `_decode_certified`'s tables before the next block, which costs about
        `_BUILD_SECONDS` once per process (loading the kernels) and `_BUILD_SECONDS_PER_EDGE`
        per edge, or with sdim's native kernels (`_native_tables`) `_NATIVE_BUILD_SECONDS` per
        decoder and `_NATIVE_BUILD_SECONDS_PER_EDGE` per edge, and saves some `_gain` of
        `_decode_batch`'s time per shot. They are made when
        the rest of this call saves that much, or, at the start of a call, when `_decode_batch`
        has already taken `_AMORTIZE` times as long and at least `_SHORT_RUN_SECONDS`. With
        `_local_tables` a call of more than `_FEW_SHOTS` shots gets them once decoding has taken as long
        as they do, and a smaller one after `_FEW_AMORTIZE` times that. A first
        call so is never made slower by more than the estimate is off, and the cost is paid
        for many small calls, but not in a run whose decoding takes less than
        `_SHORT_RUN_SECONDS`, which the tables of a small decoder would make slower if it ended
        soon after them. The estimates are those of a slow shared machine; they change only
        when the tables are made.
        While `_decode_first` takes the blocks, its time per shot is weighed instead, and the tables
        are made at the start of a call once its shots have taken as long as they do. PyMatching's
        graph takes about as long as the tables and much more memory, and on surface and repetition
        codes with a flat noise model no shot needed it once they were there.
        """
        if not jit_enabled() or self.num_observables > 64:
            self._certified = False
            return False
        costs = self._costs
        per_shot = costs[1]
        if _BUILD_SCALE == 0:
            return True
        seconds, shots = self._first[1:]
        first_way = remaining > 0 and not few and self._first_tables() is not None
        if first_way:
            per_shot = max(seconds / shots if shots else 0.0, _FIRST_SECONDS_PER_EDGE * len(self.edge_u))
        if per_shot is None:
            if not first or costs[5] == 0:
                return False
            per_shot = 0.0

        def pays(cob: bool) -> bool:
            cost = self._build_cost(cob)
            if first_way:
                return remaining * per_shot * _gain(cob) >= cost or (first and seconds + costs[5] >= cost)
            if few and self._packed and self._packed[1]:
                # A caller of batches goes on for longer.
                least = cost if remaining > _FEW_SHOTS else _FEW_AMORTIZE * cost
            else:
                least = max(_AMORTIZE * cost, _SHORT_RUN_SECONDS)
            return remaining * per_shot * _gain(cob) >= cost or (first and costs[5] >= least)

        if not pays(True):
            return False
        if costs[6] is None:
            self._build_lift()
            costs[6] = coboundary(self._num_nodes, self._edge_u, self._edge_v, self._observables(),
                                  self.num_observables, self._adj_start, self._adj_other, self._adj_edge)
        return pays(costs[6])

    def _build_cost(self, cob: bool) -> float:
        """`_worth_building`'s estimate of the seconds that making the tables takes."""
        if _native_tables():
            return _BUILD_SCALE * (_NATIVE_BUILD_SECONDS + len(self.edge_u) * _NATIVE_BUILD_SECONDS_PER_EDGE[cob])
        return _BUILD_SCALE * ((0 if _LOADED else _BUILD_SECONDS) + len(self.edge_u) * _BUILD_SECONDS_PER_EDGE[cob])

    def _block_shots(self, step: int, remaining: int) -> int:
        """
        The shots of `decode_shots`' next block for `_decode_batch`: `step`, or, with sdim's
        native kernels (`_native_tables`) while `_decode_batch`'s seconds per shot are unknown
        and the tables undecided, `step >> _PROBE_SHIFT` when at least `step` shots remain.
        The first of these probes prepares PyMatching's graph and is not timed; the second is
        taken only when the tables could pay for themselves in this call even at the seconds
        per shot of the first, which bound them from above. The call so learns, after a small
        block rather than a whole one, whether the tables pay in its own remaining shots (a
        fresh decoder's one call of 200,000 shots at repetition d = 3 is two blocks, which
        would otherwise both be decoded before it knows). A decoder gets at most two of them,
        also when PyMatching refuses them (they are then not timed). The predictions are the
        same for any blocks.

        Args:
            step: The shots of a whole block.
            remaining: The shots of this `decode_shots` call from the next block on.
        """
        costs = self._costs
        if (remaining < step or self._certified is not None or costs[1] is not None or costs[8] >= 2
                or self.fast or not self._batch or not _native_tables()):
            return step
        if costs[4]:
            bound = costs[7]
            if bound is None or remaining * bound * _gain(True) < self._build_cost(True):
                return step
        elif not math.isfinite(self._build_cost(True)):
            return step
        costs[8] += 1
        return max(1, step >> _PROBE_SHIFT)

    def _timed(self, certified: bool, began: float, shots: int, whole: bool = True) -> None:
        """
        Records the seconds per shot of a block that `_certifies` chose to decode as it did.
        The short last block of a call of more than one block (`whole` false) is mostly the
        fixed cost of a call (a call of 2^20 shots at repetition d = 5 ends with 16 shots, which
        took about 100 times as long a shot as its whole blocks), so it only adds to
        `_decode_batch`'s seconds in all; kept, it would make the next call choose the slower
        decoding until `_RETRY_BLOCKS` blocks later.
        """
        if not self._batch or self.fast or self._certified is False or shots == 0:
            return
        costs = self._costs
        if not certified:
            costs[5] += time.perf_counter() - began
        if not whole:
            return
        costs[2] += 1
        # The first block of each kind also prepares PyMatching's graph, so it is not timed; its
        # seconds per shot bound `_decode_batch`'s from above (`_block_shots`).
        if costs[3 + (not certified)]:
            costs[0 if certified else 1] = (time.perf_counter() - began) / shots
        elif not certified:
            costs[7] = (time.perf_counter() - began) / shots
        costs[3 + (not certified)] = True

    def _decode_certified(self, block: np.ndarray, buffer: np.ndarray, out: np.ndarray):
        """
        The predictions of `_decode_batch`, without PyMatching for the shots where sdim's native
        `decode_match` finds that every correction of least weight moves the same observables
        (without it, those whose matching `_certify.presolve` proves to be the only one of least
        weight), and read off PyMatching's
        64-bit observable masks for the shots that `_certify.certify` proves they equal on. The
        other shots are decoded again by `_decode_batch`'s graph.

        The graph with only the observables as fault ids finds the same matchings, and refuses
        the same shots, as `_decode_batch`'s graph (the fault ids do not change the matching),
        and both kernels leave every shot that could be refused to it: a block with such a shot
        returns False, as there.

        Args:
            block: (shots, num_detectors) array of detector values. A C-contiguous array of
                1-byte integers or booleans with a multiple of 8 detectors is read in place,
                as 64-bit words, and any other one is copied byte for byte (bit 0 of each byte
                is x mod 2, and a boolean is 1 where its byte is not 0). Any other integer or
                boolean array goes through `_fired_mod2`.
            buffer: (bytes, packed) uint64 scratch arrays of >= shots rows: ceil(matching nodes
                / 8) words, and ceil(that / 8) words for the bit-packed syndromes.
            out: As for `_decode_batch`.

        Returns:
            True when `out` is set, False when PyMatching refused the block (`out` is then
            untouched), and None when `block` is neither an integer nor a boolean array.
        """
        masks, found, _, stats, keep = self._certified
        n, scale, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle, p, to_boundary, ties = found
        no = self.num_observables
        shots = block.shape[0]
        width = keep.shape[0]
        raw, packed = buffer
        packed = packed[:shots]
        if not (isinstance(block, np.ndarray) and block.ndim == 2):
            return None
        match, native = _native_match(), _native_presolve()
        booleans = ()
        if block.dtype.kind == "b":
            # A boolean is true whatever its byte is. `decode_match` is told, the others read bit 0.
            if match is not None and self._near is not None and _reads_booleans():
                booleans = (True,)
            else:
                block = block.view(np.uint8) != 0
        if (block.dtype.itemsize == 1 and block.dtype.kind in "biu" and block.flags.c_contiguous
                and block.shape[1] % 8 == 0 and block.shape[1] >= 8 * width):
            src = block.view(np.uint64)
            if not src.flags.aligned:
                # Reuse the aligned scratch space even for a contiguous byte slice.
                raw[:shots] = src[:, :width]
                src = raw[:shots]
        elif block.dtype.itemsize == 1 and block.dtype.kind in "biu":
            # Bit 0 of each byte is x mod 2 for 1-byte integers; the bytes past the
            # last node are left as they are, and `keep` clears them.
            src = raw[:shots]
            cols = min(block.shape[1], 8 * width)
            np.copyto(src.view(np.uint8)[:, :cols], block[:, :cols], casting="unsafe")
        else:
            fired = _fired_mod2(block, self._matchable, padded=True)
            if fired is None:
                return None
            src = fired.base.view(np.uint64)
        predicted = np.zeros((shots, no), dtype=np.int64)
        rest = np.empty(shots, dtype=np.int64)
        if match is not None and self._near is not None:
            left = match(self._near, np.ascontiguousarray(src), keep, packed, predicted, rest, _NO_WEIGHTS,
                         *booleans)
        elif native is not None:
            left = native(src, keep, packed, wide, shift, ball_ptr, ball_node, ball_dist, radius, int(cycle),
                          p, to_boundary, predicted, rest, stats)
        else:
            left = presolve(src, keep, packed, head, wide, shift, ball_ptr, ball_node, ball_dist, radius, cycle,
                            p, to_boundary, predicted, rest, stats)
        again = few = 0
        if left and self._guard():
            rows = np.unpackbits(packed[:left].view(np.uint8), axis=1, count=n, bitorder="little")
            predicted[rest[:left]] = self._by_guard(rows, self._graph())
            few, left = left, 0
        elif left and masks is None:
            if self._near is not None and left <= _RETRY_FRACTION * shots:
                # A few shots that `decode_match` left, mostly for their ties, are not worth that graph.
                rows = packed[:left].view(np.uint8)[:, :(self._num_nodes + 7) // 8]
                predicted[rest[:left]] = self._predict_packed(np.ascontiguousarray(rows))
                few, left = left, 0
            else:
                masks = self._certified[0] = _masks_graph(self)
        if left:
            # The same detection events, in the same order, as the uint8 syndromes would give.
            matched = packed[:left].view(np.uint8)[:, :width]
            try:
                predictions, weights = masks.decode_batch(matched, return_weights=True, bit_packed_shots=True)
            except ValueError:
                return False
            native_certify = _native_certify()
            if native_certify is not None and weights.dtype == np.float64:
                ok = native_certify(packed[:left], n, weights, scale, head, wide, shift, ball_ptr, ball_node,
                                    ball_dist, radius, int(cycle), ties)
            else:
                ok = certify(packed[:left], n, weights, scale, head, wide, shift,
                             ball_ptr, ball_node, ball_dist, radius, cycle, ties)
            redo = np.flatnonzero(~ok)
            again = redo.size
            if again:
                predictions[redo] = self._graph().decode_batch(matched[redo], bit_packed_shots=True)[:, :no]
            predicted[rest[:left]] = predictions[:, :no]
        self._certified[2] = max(again, few) / max(1, shots)
        out[:] = predicted
        return True

    def decode_shots_with_lines(self, detections: np.ndarray) -> tuple:
        """
        The predictions of `decode_shots`, with the lines of the compiled model behind them.

        Every pass peels each matched edge e of a shot with a power a, and the prediction is the
        sum of a * e[observables]. Each edge is a line of the model the decoder was compiled on
        (`edges.edge_sources`), and this method names it with its power on that line's
        generator. Over the entries of a shot, the sum of power * generator is the correction:
        its observable part is the prediction, and its detector part is the syndrome less the
        residual the passes leave. `sdim.magic.ExactCorrector.read_lines` reads such lines, of
        the model `ExactCorrector.lines`, as a hypothesis.
        The edges' lines are read from the compiled model on the first call (one pass over
        its mechanisms), so that model must not change between compiling and that call.

        The passes are those of `decode_shots`, and the kernel writes each peeled edge out as
        well, at O(1) per edge, so the predictions are equal. This method matches shot by shot
        even with `fast` set, so it then predicts what `decode_shots` predicts without `fast`,
        which differs from the fast predictions only on shots with two or more corrections of
        minimum weight (see `_decode_batch`).

        Args:
            detections: As for `decode_shots`.

        Returns:
            tuple: (predictions, shot_ptr, line, power). predictions is what `decode_shots`
                returns. Shot r has the entries shot_ptr[r]:shot_ptr[r + 1] of line and power
                (int64), pass by pass in the order of peeling, one per peeled edge with a
                non-zero power. An edge peeled in two passes appears twice. line is an index
                into the compiled model's `mechanisms`, and power is in [1, dimension). An edge
                without a source line (a line that only a mechanism of rank 2 or more holds)
                has line -1 and power 0.

        Raises:
            KeyError, ValueError: As for `decode_shots`, and ValueError when the decoder was not
                compiled by `compile_decoder_for_dem`, so it does not know its lines.
        """
        self._find_edge_lines()
        if self.edge_line is None:
            raise ValueError("this decoder does not know the lines behind its edges: compile it with "
                             "compile_decoder_for_dem")
        _check_shape(detections, self.num_detectors)
        shots = detections.shape[0]
        out = np.zeros((shots, self.num_observables), dtype=np.int64)
        q = self._lift_graph()[3]
        records = [np.zeros((0, 3), dtype=np.int64)]
        if self._num_nodes and self.num_observables:
            step = max(1, _BLOCK_ENTRIES // max(1, detections.shape[1]))
            for start in range(0, shots, step):
                block = detections[start:start + step]
                residuals = _residuals(block, q)
                peeled = []
                self._match_and_lift(residuals, out[start:start + step], self.matching_passes, peeled)
                for rec in peeled:
                    rec[:, 0] += start
                records.extend(peeled)
        record = np.concatenate(records)
        record = record[np.argsort(record[:, 0], kind="stable")]
        ptr = np.zeros(shots + 1, dtype=np.int64)
        np.cumsum(np.bincount(record[:, 0], minlength=shots), out=ptr[1:])
        edge = record[:, 1]
        line = np.asarray(self.edge_line, dtype=np.int64)[edge]
        power = record[:, 2] % q * np.asarray(self.edge_line_scale, dtype=np.int64)[edge]
        return out, ptr, line, power % q

    def _original_graph(self, matching, graph):
        key = self.__dict__.get("_original_matching")
        return key is not None and matching is key[0] and graph is key[1]

    def _lift_unread(self) -> tuple:
        """Optional mask for unguarded predictions. Any row sent to PyMatching keeps every event."""
        if type(self) is not CompiledMatchingDecoder:
            return ()
        matching = self._graph()
        graph = getattr(matching, "_matching_graph", None)
        if not self._original_graph(matching, graph) or not _native_graph(matching, graph):
            return ()
        known = self.__dict__.get("_unread")
        if known is not None:
            return known
        make = getattr(_sdim_native(), "match_lift_unread", None)
        u, v, weight, dimension = self._lift_graph()
        if (make is None or self._batch or type(dimension) is not int or not 2 < dimension < 1 << 31
                or type(weight) is not np.ndarray or weight.ndim != 1 or weight.dtype != np.float64
                or not weight.flags.aligned or type(self.num_observables) is not int):
            return ()
        shape = weight.shape
        for a in (u, v, self.edge_cu, self.edge_cv):
            if type(a) is not np.ndarray or a.dtype != np.int64 or not a.flags.aligned or a.shape != shape:
                return ()
        obs = self.edge_obs
        if (type(obs) is not np.ndarray or obs.dtype != np.int64 or not obs.flags.aligned
                or obs.shape != (len(weight), self.num_observables)):
            return ()
        skip = make(self._matchable, self._edge_u, self._edge_v, np.ascontiguousarray(weight),
                    self._inv_u, self._inv_v, self._obs)
        known = () if skip is None else (skip,)
        self._unread = known
        return known

    @_mends_graphs
    def _match_and_lift(self, residuals: np.ndarray, out: np.ndarray, passes: int,
                        record: list | None = None, predictions: bool = False) -> None:
        """
        Runs `passes` matching passes over all shots, one pass at a time.

        In each pass, PyMatching matches the fired detectors of every shot that is still active,
        one call per distinct set of events (see `_edges_call`), and one kernel call then peels all of the
        pass's matchings. A shot stops when no matchable detector has a residual left, or when
        PyMatching raises ValueError for it (odd parity in a component without a boundary, see
        the module docstring). Each shot goes through the same steps, in the same order, as it
        would on its own.

        Args:
            residuals: (shots, num_detectors) C-contiguous int64 array of values mod q. Updated
                in place: each pass subtracts what its matched edges explain.
            out: (shots, num_observables) int64 array of predictions mod q, updated in place.
            passes: The number of passes to run (at least 1).
            record: Optional list. Each pass appends to it a (peeled edges, 3) int64 array of
                rows (row of `residuals`, edge, power), one per edge peeled with a non-zero power.
            predictions: Only predictions are needed. Residuals in unread components may remain unpeeled.

        Raises:
            KeyError: PyMatching matched a pair of nodes that no edge joins.
            ValueError: an edge coefficient has no inverse mod q (q is not prime).
        """
        decode = _edges_call(self._graph())
        q = self._lift_graph()[3]
        guard = self._guard()
        if guard:
            decode = functools.partial(guard.decode, own=decode)
        # sdim._native's kernels where it has them, else numba's (the same results).
        native = _sdim_native()
        distinct_events = getattr(native, "decode_distinct_events", None) or _distinct_events
        lift_pass = getattr(native, "decode_lift_pass", None) or _lift_pass
        unread = (self._lift_unread() if predictions and record is None and not guard
                  and distinct_events is not _distinct_events else ())
        active = np.arange(residuals.shape[0], dtype=np.int64)
        for _ in range(passes):
            # PyMatching is deterministic, so each distinct set of events is decoded once and
            # its edges are reused for every row that has it.
            active, ptr, events, rep = whole_tuple(distinct_events(residuals, active, self._matchable, *unread))
            if len(active) == 0:
                return
            found = []
            failed = []
            for i, r in enumerate(rep.tolist()):
                if r != i:
                    found.append(found[r])
                    if found[r] is _NO_PAIRS:
                        failed.append(i)
                    continue
                try:
                    found.append(decode(events[ptr[i]:ptr[i + 1]]))
                except ValueError:
                    found.append(_NO_PAIRS)
                    failed.append(i)
            starts = np.zeros(len(found) + 1, dtype=np.int64)
            np.cumsum(np.fromiter(map(len, found), dtype=np.int64, count=len(found)),
                      out=starts[1:])
            pairs = np.concatenate(found)
            extra = ()
            if record is not None:
                # A pass peels each matched pair once at most, so a row per pair is room enough.
                extra = (np.zeros((len(pairs), 3), dtype=np.int64), np.zeros(1, dtype=np.int64))
            status, x, y = whole_tuple(lift_pass(
                residuals, out, active, pairs, starts, self._adj_start,
                self._adj_other, self._adj_edge, self._edge_u, self._edge_v, self._coef_u,
                self._coef_v, self._inv_u, self._inv_v, self._obs, q, *extra))
            if extra:
                record.append(extra[0][:extra[1][0]])
            if status == _NO_EDGE:
                raise KeyError(self._key(int(x), int(y)))
            if status == _NOT_INVERTIBLE:
                raise ValueError(f"the coefficient of edge {x} at detector {y} has no inverse "
                                 f"mod {q}")
            if failed:
                active = np.delete(active, failed)


# Reusing a sparse block as scratch must preserve dense overrides.
_DEFAULT_DECODE = CompiledMatchingDecoder.decode_shots
_DEFAULT_BLOCKS = CompiledMatchingDecoder._decode_blocks
_DEFAULT_FEW_LOCAL = CompiledMatchingDecoder._few_local


def _packed_rows(offsets, events, width: int) -> np.ndarray:
    """The bit-packed rows of `width` bytes of the shots with these events."""
    packed = np.zeros((len(offsets) - 1, width), dtype=np.uint8)
    shot = np.repeat(np.arange(len(packed)), np.diff(offsets))
    np.bitwise_or.at(packed, (shot, events >> 3), (1 << (events & 7)).astype(np.uint8))
    return packed


def _check_shape(detections: np.ndarray, num_detectors: int) -> None:
    """Raises ValueError unless `detections` is a (shots, num_detectors) array."""
    shape = np.shape(detections)
    if len(shape) != 2 or shape[1] != num_detectors:
        raise ValueError(f"detections must have shape (shots, {num_detectors}), not {shape}")


def _residuals(block, d: int) -> np.ndarray:
    """
    The detector values modulo d as a new C-contiguous int64 array.

    A sampler returns values in [0, q) already, so for an integer or boolean array the mod, one
    division per entry, runs only when some value is outside [0, q). A boolean or unsigned array
    of at most 32 bits converts to int64 exactly, so its own max tells, which reads a quarter of
    the bytes of the copy or less. Other integer arrays are checked by a min and a max over the
    copy, except that uint64 must be reduced before casting. Lists and floats convert to
    int64 before reduction.
    """
    if not (isinstance(block, np.ndarray) and block.dtype.kind in "biu"):
        return np.ascontiguousarray(np.asarray(block, dtype=np.int64) % d)
    reduced = _reduce_uint64(block, d)
    if reduced is not block:
        return reduced
    exact = block.dtype.kind == "b" or (block.dtype.kind == "u" and block.dtype.itemsize <= 4)
    reduce = exact and block.size > 0 and int(block.max()) >= d
    residuals = np.array(block, dtype=np.int64, order="C")
    if not exact:
        reduce = residuals.size > 0 and (residuals.min() < 0 or residuals.max() >= d)
    if reduce:
        np.remainder(residuals, d, out=residuals)
    return residuals


def _fired_mod2(block, matchable: np.ndarray, padded: bool = False) -> np.ndarray | None:
    """
    The binarized syndromes of a block at q = 2, read from the caller's array without an int64
    copy, or None when `block` is not an integer or boolean array (the caller then takes the
    path through `_residuals`).

    For an integer x of any width and sign, x mod 2 is x & 1 (two's complement), so the result
    equals what `_fired_rows` gives on `_residuals(block, 2)`, with a row of zeros for each shot
    that has no fired matchable detector.

    Args:
        block: (shots, num_detectors) array of detector values.
        matchable: (matching nodes,) bool, True for the detectors that have an edge.
        padded: Whether to write the result into the first columns of a C-contiguous array of
            zeros with a multiple of 8 columns (its `base`), as `_decode_certified` reads it.

    Returns:
        (shots, matching nodes) uint8 array, or None.
    """
    if not (isinstance(block, np.ndarray) and block.dtype.kind in "biu"):
        return None
    nodes = matchable.shape[0]
    head = block[:, :nodes]
    if padded:
        fired = np.zeros((block.shape[0], -(-nodes // 8) * 8), dtype=np.uint8)[:, :nodes]
        if block.dtype.kind == "b":
            fired[...] = head
        else:
            np.bitwise_and(head, 1, out=fired, casting="unsafe")
    elif block.dtype.kind == "b":
        fired = head.astype(np.uint8)
    else:
        fired = np.bitwise_and(head, 1).astype(np.uint8, copy=False)   # a new array
    if not matchable.all():
        fired[:, ~matchable] = 0
    return fired


def _batch_applies(decoder: CompiledMatchingDecoder) -> bool:
    """
    Whether `decode_shots` may decode with one `decode_batch` call (`_decode_batch`): q = 2,
    observables to predict, every edge coefficient odd (invertible mod 2), and every edge weight
    at least 1 after PyMatching scales the weights before rounding them to integers (by 1 when
    they are all integers, else by (2**24 - 1) / the largest weight), so that no edge rounds to
    weight 0.
    """
    if decoder.dimension != 2 or decoder.num_observables == 0 or len(decoder.edge_u) == 0:
        return False
    arrays = (decoder.edge_cu, decoder.edge_v, decoder.edge_cv, decoder.edge_weight)
    if (jit_enabled() and all(type(a) is np.ndarray and a.ndim == 1 for a in arrays)
            and arrays[0].dtype == arrays[1].dtype == arrays[2].dtype == np.int64
            and arrays[3].dtype == np.float64 and len({a.shape[0] for a in arrays}) == 1):
        return bool(_batch_edges(*arrays))     # the same test in one pass
    inner = np.asarray(decoder.edge_v) >= 0
    if not (np.all(np.asarray(decoder.edge_cu) % 2 == 1)
            and np.all(np.asarray(decoder.edge_cv)[inner] % 2 == 1)):
        return False
    w = np.asarray(decoder.edge_weight, dtype=np.float64)
    if not np.all(np.isfinite(w)) or w.min() <= 0:
        return False
    scale = 1.0 if np.all(w == np.round(w)) else (2 ** 24 - 1) / w.max()
    return bool(w.min() * scale >= 1)


@_kernel
def _batch_edges(cu, v, cv, w):
    """The edge test of `_batch_applies` on int64 coefficients and float64 weights of one length."""
    for k in range(cu.shape[0]):
        if cu[k] % 2 != 1 or (v[k] >= 0 and cv[k] % 2 != 1):
            return False
    lo = np.inf
    hi = -np.inf
    integral = True
    for k in range(w.shape[0]):
        x = w[k]
        if not np.isfinite(x):
            return False
        lo = min(lo, x)
        hi = max(hi, x)
        if integral and math.floor(x) != x:
            integral = False
    if lo <= 0:
        return False
    scale = 1.0 if integral else (2 ** 24 - 1) / hi
    return lo * scale >= 1


def _masks_and_tables(decoder: CompiledMatchingDecoder):
    """
    What `_decode_certified` needs: [None, for the graph of `_matching_graph` with the observables
    as its only fault ids, which it makes when it needs it, `certify`'s tables, the fraction of shots the last block decoded again,
    `presolve`'s counts, the uint64 words of bytes that are 1 at the matchable nodes], or
    False when it cannot certify anything (more than 64 observables, observables that are not
    a coboundary with a negative weight, an edge heavier than _MAX_EDGE_WEIGHT, which PyMatching
    leaves out of its graph, or numba's JIT switched off, which would make `certify` slower than
    decoding).
    """
    if not jit_enabled() or decoder.num_observables > 64:
        return False
    weight = decoder._binary_edges(packed=True)[0][2]
    if not bool(np.all(np.abs(weight) <= _MAX_EDGE_WEIGHT)):
        return False
    found = tables(decoder._num_nodes, decoder._edge_u, decoder._edge_v, weight,
                   decoder._observables(), decoder.num_observables, decoder._adj_start, decoder._adj_other,
                   decoder._adj_edge)
    if found is None:
        return False
    # Loads the kernel now, so that the first block's time is the decoding's alone.
    if _native_certify() is None:
        certify(np.zeros((0, 1), dtype=np.uint64), found[0], np.zeros(0), *found[1:10], found[12])
    width = -(-decoder._num_nodes // 8)
    keep = np.zeros(8 * width, dtype=np.uint8)
    keep[:decoder._num_nodes] = decoder._matchable
    keep = keep.view(np.uint64)
    empty = np.zeros((0, width), dtype=np.uint64)
    if _native_presolve() is None:
        presolve(empty, keep, empty, *found[2:12],
                 np.zeros((0, decoder.num_observables), dtype=np.int64), np.zeros(0, dtype=np.int64),
                 np.zeros((1, 3), dtype=np.int64))
    stats = np.zeros((_MAX_PRESOLVED // _BUCKET + 1, 3), dtype=np.int64)
    global _LOADED
    _LOADED = True
    return [None, found, 0.0, stats, keep]


# At 100,000 edges these calls take 69-74 ms on one core. At larger
# sizes use the check-matrix loader, which makes all edges at once.
_FIRST_GRAPH_EDGES = 100_000


class _FirstMatching:
    """Only the operations of Matching used inside this decoder, on its compiled graph."""

    __slots__ = ("_matching_graph", "graph_type", "__dict__")

    def __init__(self, module, graph=None):
        self._matching_graph = module.MatchingGraph() if graph is None else graph
        self.graph_type = module.MatchingGraph

    def ensure_num_fault_ids(self, count):
        self._matching_graph.set_min_num_observables(count)

    @property
    def num_detectors(self):
        return self._matching_graph.get_num_detectors()

    def decode_batch(self, shots, *, bit_packed_shots=False, return_weights=False):
        decoded = self._matching_graph.decode_batch(shots, bit_packed_shots=bit_packed_shots)
        return decoded if return_weights else decoded[0]

    def decode(self, row):
        return self._matching_graph.decode(np.flatnonzero(row).astype(np.uint64))[0]


def _native_graph(matching, graph):
    if type(matching) is _FirstMatching:
        return type(graph) is matching.graph_type
    return type(matching) is _pymatching().Matching and type(graph) is getattr(_cpp_pymatching(), "MatchingGraph", None)


def _first_matching(decoder, masks=False):
    """A first graph that does not require the Python package or SciPy."""
    if (_is_loaded() or type(decoder) is not CompiledMatchingDecoder
            or not 0 < len(decoder.edge_u) <= _FIRST_GRAPH_EDGES):
        return None
    core = _matching_core.graph_module()
    if core is None:
        return None
    graph_type = getattr(core, "MatchingGraph", None)
    if not all(hasattr(graph_type, method) for method in (
        "get_num_detectors", "add_edge", "add_boundary_edge", "set_min_num_observables", "decode_to_edges_array",
        "decode_batch", "decode",
    )):
        return None
    matching = _FirstMatching(core)
    fault_ids = None
    if decoder._batch:
        obs = np.asarray(decoder._observables(), dtype=np.int64).reshape(len(decoder.edge_u), -1)
        fault_ids = np.nonzero(obs % 2)
    _add_edges(matching, decoder, fault_ids)
    if decoder._batch:
        no = decoder.num_observables
        matching._matching_graph.set_min_num_observables(no if decoder.fast or masks else max(no, _BATCH_MIN_FAULT_IDS))
    return matching


def _masks_graph(decoder: CompiledMatchingDecoder) -> pymatching.Matching:
    """
    `_matching_graph(decoder, masks=True)`, from the matrices of sdim._native's `graph_columns`
    where that call gives them for the decoder's edges with its batch flag (the matrices of
    `_check_columns`, as `_build_native` makes the decoder's own graph), else from
    `_matching_graph`. With the native module the certified tables so load no numba kernel:
    loading `_check_columns` takes some 60 ms of a process's first build.
    """
    decoder = decoder._graph_inputs()
    short = _first_matching(decoder, masks=True)
    if short is not None:
        return short
    found = decoder._native_columns()
    if found is None or found[0] != decoder._batch:
        return _matching_graph(decoder, masks=True)
    matching = _native_columns_graph(found, decoder.edge_weight)
    if decoder._batch:
        matching.ensure_num_fault_ids(decoder.num_observables)
    return matching


def _use_columns(edges):
    """Can a subsequent graph use the same bulk loader as the full package?"""
    core = _matching_core._core
    if (core is None or len(edges) < _COLUMNS_MIN_EDGES
            or not hasattr(core, "sparse_column_check_matrix_to_matching_graph")):
        return False
    if _CSC_MATRIX is None:
        # Never start a long optional import while another thread could
        # fork. The edge-by-edge graph works without SciPy too.
        sparse = sys.modules.get("scipy.sparse")
        if sparse is None:
            import _thread
            import threading

            # Workers started with _thread may be absent from threading's count.
            if (threading.get_ident() != threading.main_thread().ident or threading.active_count() != 1
                    or getattr(_thread, "_count", lambda: 0)()):
                return False
        elif getattr(getattr(sparse, "__spec__", None), "_initializing", False):
            return False
        try:
            _load_csc()
        except Exception as error:
            if raised_by_signal_handler(error) or isinstance(error, MemoryError):
                raise
            return False
    return True


def _native_columns_graph(found, w: np.ndarray, core=None) -> pymatching.Matching:
    """The graph of `_graph_from_columns` from the matrices `graph_columns` gave (`found`)."""
    _, ones, indices, indptr, nodes, ids, fptr, rows, _ = found
    m = w.shape[0]
    check = _csc(ones[:indices.shape[0]], indices, indptr, (nodes, m))
    faults = _csc(ones[:ids.shape[0]], ids, fptr, (rows, m))
    if core is not None:
        loader = core.sparse_column_check_matrix_to_matching_graph
        return _FirstMatching(core, loader(check, w, _no_probabilities(m), "disallow", True, 1, None, None, faults))
    return _load_columns(check, faults, w)


def _matching_graph(decoder: CompiledMatchingDecoder, masks: bool = False) -> pymatching.Matching:
    """
    The PyMatching graph of the decoder's edges, in edge order, with "disallow" for a second
    edge on the same pair. When the decoder qualifies for `_decode_batch`, each edge carries its
    observables as fault ids (fault ids do not change the matching or the edges it returns) and
    the graph has at least `_BATCH_MIN_FAULT_IDS` of them, or exactly `num_observables` with
    `fast` or `masks` (the graph `_decode_certified` reads the masks of).

    The graph is built in one call from a check matrix where that gives the graph
    `_graph_edge_by_edge` builds and there are enough edges to pay for the matrices: made in
    numba by `_graph_from_columns` (some 17 us, the time of some 36 `add_edge` calls), else with
    numpy by `_graph_from_check_matrix` (about 20 us), and edge by edge otherwise.
    """
    matching = _first_matching(decoder, masks)
    if matching is not None:
        return matching
    if len(decoder.edge_u) >= _COLUMNS_MIN_EDGES:
        matching = _graph_from_columns(decoder, decoder._batch)
    if matching is None:
        fault_ids = None
        if decoder._batch:
            m = len(decoder.edge_u)
            fault_ids = np.nonzero(np.asarray(decoder._observables(), dtype=np.int64).reshape(m, -1) % 2)
        if len(decoder.edge_u) >= _CHECK_MATRIX_MIN_EDGES:
            matching = _graph_from_check_matrix(decoder, fault_ids)
    if matching is None:
        matching = _graph_edge_by_edge(decoder, fault_ids)
    if decoder._batch:
        no = decoder.num_observables
        matching.ensure_num_fault_ids(no if decoder.fast or masks else max(no, _BATCH_MIN_FAULT_IDS))
    return matching


def _graph_edge_by_edge(decoder: CompiledMatchingDecoder, fault_ids) -> pymatching.Matching:
    """
    The graph of `_matching_graph`, one `add_edge` or `add_boundary_edge` call per edge.

    Args:
        decoder: The decoder whose edges to add (edge_u, edge_v, edge_weight).
        fault_ids: None, or (edges, ids) as `np.nonzero` gives them: edge edges[i] carries
            fault id ids[i]. Most edges carry none and get None.
    """
    matching = _pymatching().Matching()
    _add_edges(matching, decoder, fault_ids)
    return matching


def _add_edges(matching, decoder, fault_ids):
    """The same edges, in the same order, with either Python interface."""
    obs_ids = [None] * len(decoder.edge_u)
    if fault_ids is not None:
        for k, o in zip(fault_ids[0].tolist(), fault_ids[1].tolist()):
            if obs_ids[k] is None:
                obs_ids[k] = {o}
            else:
                obs_ids[k].add(o)
    # Matching.add_edge and add_boundary_edge only turn fault_ids=None into an empty set and
    # error_probability=None into -1 before they call the graph's own method, which is called
    # here directly. Each call copies its set of fault ids, so the edges without any share one.
    graph = matching._matching_graph
    add_edge, add_boundary_edge = graph.add_edge, graph.add_boundary_edge
    none = set()
    for u, v, w, f in zip(decoder.edge_u.tolist(), decoder.edge_v.tolist(),
                          decoder.edge_weight.tolist(), obs_ids):
        if v < 0:
            add_boundary_edge(u, none if f is None else f, w, -1.0, "disallow")
        else:
            add_edge(u, v, none if f is None else f, w, -1.0, "disallow")


def _graph_from_check_matrix(decoder: CompiledMatchingDecoder, fault_ids) -> pymatching.Matching | None:
    """
    The graph of `_graph_edge_by_edge` from one `Matching.load_from_check_matrix` call, or None
    where that call would not build the same graph.

    PyMatching's loader adds column c of the check matrix with the same C++ call that
    `add_edge` (two rows: node1, node2 in the column's stored order) or `add_boundary_edge`
    (one row, with `use_virtual_boundary_node=True`) makes, with column c of the faults matrix
    as fault ids, weight `weights[c]` and no error probability, column by column. It starts from
    as many nodes and fault ids as the matrices have rows, which here are the largest node and
    fault id plus one, the sizes that adding the edges one by one ends with. So the edges, their
    order and each node's list of neighbours are those of `_graph_edge_by_edge`.

    The loader differs from `add_edge` where it adds an edge whose weight is above PyMatching's
    largest (2**24 - 1 in absolute value; `add_edge` warns and leaves it out) and on a negative
    node, a self-loop or a node or weight that is not a plain integer or float, so such a decoder
    (only a hand-built one) returns None. So does one without edges.

    Args:
        decoder: As for `_graph_edge_by_edge`.
        fault_ids: As for `_graph_edge_by_edge`.
    """
    u = np.asarray(decoder.edge_u)
    v = np.asarray(decoder.edge_v)
    w = np.asarray(decoder.edge_weight)
    m = u.shape[0] if u.ndim == 1 else 0
    if m == 0 or v.shape != u.shape or w.shape != u.shape:
        return None
    if any(a.dtype.kind not in "iu" or (a.dtype.kind == "u" and a.dtype.itemsize >= 8) for a in (u, v)):
        return None
    if w.dtype.kind not in "iuf":
        return None
    u = u.astype(np.int64)
    v = v.astype(np.int64)
    w = w.astype(np.float64)
    if int(u.min()) < 0 or bool(np.any(u == v)) or not bool(np.all(np.abs(w) <= _MAX_EDGE_WEIGHT)):
        return None
    inner = v >= 0
    indptr = np.zeros(m + 1, dtype=np.int64)
    np.cumsum(1 + inner, out=indptr[1:])
    indices = np.empty(int(indptr[-1]), dtype=np.int64)
    indices[indptr[:-1]] = u
    indices[indptr[:-1][inner] + 1] = v[inner]
    nodes = int(max(int(u.max()), int(v.max()))) + 1
    check = _csc(np.ones(indices.shape[0], dtype=np.uint8), indices, indptr, (nodes, m))
    if fault_ids is None or len(fault_ids[0]) == 0:
        faults = _csc(np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.int64), np.zeros(m + 1, dtype=np.int64),
                      (0, m))
    else:
        edges, ids = (np.asarray(a, dtype=np.int64) for a in fault_ids)
        fptr = np.zeros(m + 1, dtype=np.int64)
        np.cumsum(np.bincount(edges, minlength=m), out=fptr[1:])
        # np.nonzero lists the ids edge by edge and in increasing order within an edge, the order
        # in which `add_edge` stores a set of them.
        faults = _csc(np.ones(ids.shape[0], dtype=np.uint8), ids, fptr, (int(ids.max()) + 1, m))
    return _load_columns(check, faults, w)


def _graph_from_columns(decoder: CompiledMatchingDecoder, faulted: bool) -> pymatching.Matching | None:
    """
    The graph of `_graph_from_check_matrix`, with the fault ids `_matching_graph` gives it when
    `faulted`, its matrices made in one numba pass (`_check_columns`); or None where the edges
    are not 1-D int64 nodes, float64 weights and (for `faulted`) int64 observables of one length,
    or numba's JIT is off: `_graph_from_check_matrix` then decides.
    """
    if not jit_enabled():
        return None
    u, v, w = decoder.edge_u, decoder.edge_v, decoder.edge_weight
    obs = decoder._observables() if faulted else _NO_OBS
    if not (type(u) is type(v) is type(w) is type(obs) is np.ndarray and u.ndim == v.ndim == w.ndim == 1
            and u.dtype == v.dtype == obs.dtype == np.int64 and w.dtype == np.float64):
        return None
    m = u.shape[0]
    if m == 0 or v.shape[0] != m or w.shape[0] != m:
        return None
    if faulted:
        no = decoder.num_observables
        if type(no) is not int or no < 1 or obs.size != m * no or obs.shape[0] != m:
            return None
        obs = obs.reshape(m, no)
    ok, indices, indptr, nodes, ids, fptr, rows = whole_tuple(_check_columns(u, v, w, obs, _MAX_EDGE_WEIGHT))
    if not ok:
        return None
    check = _csc(np.ones(indices.shape[0], dtype=np.uint8), indices, indptr, (nodes, m))
    faults = _csc(np.ones(ids.shape[0], dtype=np.uint8), ids, fptr, (rows, m))
    return _load_columns(check, faults, w)


_NO_OBS = np.zeros((0, 0), dtype=np.int64)


@_kernel
def _check_columns(u, v, w, obs, max_weight):
    """
    The arrays `_graph_from_check_matrix` makes: the check matrix's indices, indptr and number
    of rows, and those of the faults matrix (the odd observables of each edge, by row of `obs`;
    none for a 0 x 0 `obs`), with ok False where it would return None.
    """
    m = u.shape[0]
    indptr = np.empty(m + 1, dtype=np.int64)
    fptr = np.zeros(m + 1, dtype=np.int64)
    indptr[0] = 0
    nodes = 0
    rows = 0
    faulted = obs.shape[0] == m
    for k in range(m):
        a = u[k]
        b = v[k]
        if a < 0 or a == b or not abs(w[k]) <= max_weight:
            return False, indptr[:0], indptr, 0, fptr[:0], fptr, 0
        indptr[k + 1] = indptr[k] + (2 if b >= 0 else 1)
        nodes = max(nodes, a + 1, b + 1)
        fptr[k + 1] = fptr[k]
        if faulted:
            for o in range(obs.shape[1]):
                if obs[k, o] % 2 != 0:
                    fptr[k + 1] += 1
                    rows = max(rows, o + 1)
    indices = np.empty(indptr[m], dtype=np.int64)
    ids = np.empty(fptr[m], dtype=np.int64)
    for k in range(m):
        indices[indptr[k]] = u[k]
        if v[k] >= 0:
            indices[indptr[k] + 1] = v[k]
        j = fptr[k]
        if faulted:
            for o in range(obs.shape[1]):
                if obs[k, o] % 2 != 0:
                    ids[j] = o
                    j += 1
    return True, indices, indptr, nodes, ids, fptr, rows


def _load_columns(check, faults, w) -> pymatching.Matching:
    """The graph of PyMatching's check-matrix loader on these matrices and weights."""
    m = w.shape[0]
    pymatching = _pymatching()
    global _LOADER
    if _LOADER is None:
        _LOADER = getattr(_cpp_pymatching(), "sparse_column_check_matrix_to_matching_graph", False)
    loader = _LOADER
    if not loader:
        matching = pymatching.Matching()
        matching.load_from_check_matrix(check, weights=w, faults_matrix=faults, merge_strategy="disallow",
                                        use_virtual_boundary_node=True)
    else:
        # What load_from_check_matrix does for these arguments: its other steps (converting the
        # matrices to csc_matrix, dropping stored zeros, error probabilities of -1, no
        # repetitions) change nothing here. Matching() would make an empty graph only to drop it:
        # its __init__ sets nothing but the graph.
        matching = pymatching.Matching.__new__(pymatching.Matching)
        matching._matching_graph = loader(check, w, _no_probabilities(m), "disallow", True, 1, None, None, faults)
    return matching


# PyMatching's C++ check-matrix loader, False where it has none, None until looked up;
# scipy.sparse.csc_matrix, None until imported.
_LOADER = None
_CSC_MATRIX = None


def _no_probabilities(m: int) -> np.ndarray:
    """m error probabilities of -1 (none), a read-only view of one shared array."""
    global _NO_PROBABILITIES
    shared = _NO_PROBABILITIES      # read once: another thread may replace it meanwhile
    if shared.shape[0] < m:
        shared = np.full(max(m, 2 * shared.shape[0]), -1.0)
        shared.flags.writeable = False
        _NO_PROBABILITIES = shared
    return shared[:m]


_NO_PROBABILITIES = np.full(0, -1.0)


def _sdim_native():
    """sdim's native module, or None (none built, or SDIM_NO_NATIVE set)."""
    from sdim._backend import _native

    return _native()


def _gain(cob: bool) -> float:
    """The share of `_decode_batch`'s time that `_decode_certified` is taken to save (`_worth_building`)."""
    return (_GAIN if _native_match() is None else _MATCH_GAIN)[cob]


def _native_match():
    """
    `decode_match` in sdim's native module (native/src/decode_match.cpp), or None. It solves a
    shot's matching exactly and predicts it when every correction of minimum weight, in
    PyMatching's integers, moves the same observables. It takes the place of `presolve`, which
    proves fewer shots.
    """
    return getattr(_sdim_native(), "decode_match", None)


def _reads_booleans() -> bool:
    """Whether `_native_match()` can be told that its bytes are booleans. An older module cannot."""
    return hasattr(_sdim_native(), "MatchRows")


def _match_tables(decoder: CompiledMatchingDecoder, found: tuple):
    """The tables of `decode_match` from `_certify.tables`' `found`, or None without sdim's native kernels."""
    make = getattr(_sdim_native(), "match_tables", None)
    if make is None:
        return None
    n, _, _, wide, _, ball_ptr, ball_node, ball_dist, radius, cycle, p, to_boundary, _ = found
    made = make(n, wide, ball_ptr, ball_node, ball_dist, radius, int(cycle), p, to_boundary,
                integer_weights(decoder._lift_graph()[2])[0],
                _masks(decoder._observables(), len(decoder._edge_u), decoder.num_observables),
                decoder._adj_start, decoder._adj_other, decoder._adj_edge)
    return decoder._without_guard(made) if made.usable else None


def _few_rows(decoder: CompiledMatchingDecoder, tables=None, *most):
    """
    `MatchRows` of sdim's native module, or None where it does not apply. It is `decode_shots` for
    a few shots in one call, with work arrays that it keeps between calls. `tables`: those of
    `decode_match`, or None to hand every shot to PyMatching, as it does the shots with more than
    `most` events. It returns None for an argument that
    is not a plain integer or boolean array of the right shape, and for more shots than it takes.
    """
    make = getattr(_sdim_native(), "MatchRows", None)
    if make is None or decoder._num_nodes == 0 or decoder.num_observables == 0:
        return None
    if tables is not None and _native_match() is None:
        return None         # the tables are of no use without `decode_match`
    # MatchRows copies the mask. Its bool entries are already bytes.
    mask = decoder._matchable
    raw = mask.view(np.uint8) if mask.dtype == np.bool_ and mask.flags.c_contiguous else mask.astype(np.uint8)
    return make(tables, raw, decoder.num_detectors, decoder.num_observables, *most, graph="_matching" in decoder.__dict__)


def _lift_rows(decoder: CompiledMatchingDecoder, *, direct=False):
    """`LiftRows` of sdim's native module for `decoder`, or None where it does not apply."""
    make = getattr(_sdim_native(), "LiftRows", None)
    if make is None or decoder._num_nodes == 0 or decoder.num_observables == 0:
        return None
    if direct and not hasattr(make, "_direct_only"):
        return None
    graph = None if direct else decoder._graph()
    decode = None if direct else _edges_call(graph)
    _, _, weight, dimension = decoder._lift_graph()
    made = make(decode, decoder._matchable, decoder.num_detectors, decoder.num_observables,
                decoder._adj_start, decoder._adj_other, decoder._adj_edge, decoder._edge_u, decoder._edge_v,
                decoder._coef_u, decoder._coef_v, decoder._inv_u, decoder._inv_v, decoder._obs, dimension,
                *(decoder._lift_unread() if not direct and type(decoder) is CompiledMatchingDecoder else ()))
    if direct:
        made._uniform_edges(np.ascontiguousarray(weight))
        return made if made._uniform else None
    # A replacement graph or callback must still receive every event list.
    if (type(decoder) is CompiledMatchingDecoder and decoder.__dict__.get("_unread") is not None
            and hasattr(made, "_uniform_edges")
            and decoder._original_graph(graph, getattr(decode, "__self__", None))
            and _native_graph(graph, getattr(decode, "__self__", None))
            and type(getattr(decode, "__func__", decode)) is BuiltinFunctionType):
        made._uniform_edges(np.ascontiguousarray(weight))
    return made


def _native_presolve():
    """
    `_certify.presolve` in sdim's native module (`decode_presolve`, which takes the same
    arguments but `head` and gives the same results), or None: no native module, or one built
    before it had the kernel.
    """
    return getattr(_sdim_native(), "decode_presolve", None)


def _native_certify():
    """
    `_certify.certify` in sdim's native module (`decode_certify`, which takes the same arguments
    with an int `cycle` and float64 weights and gives the same results), or None.
    """
    return getattr(_sdim_native(), "decode_certify", None)


def _native_inverses():
    """`_inverses` in sdim's native module (`decode_inverses`, for q >= 1), or None."""
    return getattr(_sdim_native(), "decode_inverses", None)


def _native_lift():
    """`_build_lift`'s NumPy steps in sdim's native module (`decode_lift`, for q >= 1), or None."""
    return getattr(_sdim_native(), "decode_lift", None)


def _native_tables() -> bool:
    """
    Whether sdim's native module makes and reads the certified tables (no numba kernel to
    load): it has `tables`, `coboundary`, `certify`, `presolve`, `_inverses` and the columns of
    the graph with the observables as fault ids.
    """
    native = _sdim_native()
    return native is not None and all(
        hasattr(native, name) for name in ("decode_tables", "decode_coboundary", "decode_certify",
                                           "decode_presolve", "decode_inverses", "graph_columns"))


def _cpp_pymatching():
    """PyMatching's C++ module, or None."""
    try:
        from pymatching import _cpp_pymatching
    except ImportError:
        return None
    return _cpp_pymatching


def _load_csc():
    global _CSC_MATRIX
    from scipy.sparse import csc_matrix

    _CSC_MATRIX = csc_matrix


def _csc(data, indices, indptr, shape):
    """
    The scipy.sparse.csc_matrix with these arrays (data all ones), made without scipy's checks
    and copies where scipy allows it: PyMatching's loader reads only its data, indices, indptr
    and shape. The arrays are made by `_graph_from_check_matrix`, and valid.
    """
    if _CSC_MATRIX is None:
        _load_csc()
    csc_matrix = _CSC_MATRIX
    matrix = csc_matrix.__new__(csc_matrix)
    try:
        matrix.data, matrix.indices, matrix.indptr, matrix._shape = data, indices, indptr, shape
        if matrix.shape == shape and matrix.data is data and matrix.indices is indices and matrix.indptr is indptr:
            return matrix
    except Exception as caught:
        if raised_by_signal_handler(caught):
            raise
        pass
    return csc_matrix((data, indices, indptr), shape=shape)


# What PyMatching's graph takes per edge, with its first shot (`_first_tables`).
_GRAPH_SECONDS_PER_EDGE = 1.5e-6
# About the least that a shot takes `decode_match` per edge of the graph, with the tables of `_first_tables`.
_FIRST_SECONDS_PER_EDGE = 3e-9
# What loading PyMatching takes, with the packages it loads.
_LOAD_SECONDS = 0.2
# When `_decode_first` leaves a block to PyMatching. We measured the mean time of a first shot with
# `decode_match`, and with PyMatching where that leaves it the shot, over the time with PyMatching
# alone, on 6,000 to 180,000 edges:
# - Rotated surface codes of distance 3 to 31: 0.03 to 0.30 with up to a quarter of the nodes fired.
#   Distance 101: 0.04 with a fiftieth.
# - Grids 10 to 100 wide between two boundaries, with random weights: 0.04 to 0.8 with a fiftieth to an
#   eighth fired. With fewer events most shots are left to PyMatching, after a tenth of its time.
# - Grids 200 and 300 wide: 0.7 to 1.2 with a fiftieth to a twentieth fired, up to 2.1 with an eighth. The
#   kernel bounds its work there (`kNodesPerEdge` in native/src/decode_match.cpp).
# - Toric codes, without a boundary: 0.8 to 2.1, since nearly every shot is left to PyMatching.
# - Grids with one or two weights: up to 1.7 with a fiftieth fired. Most of the
#   denser shots have ties, which are PyMatching's.
_DENSEST_FIRST = 1 / 8     # the largest share of the nodes that fired in a shot
_DENSEST_TIED = 1 / 50     # the same for a graph with one or two different weights

# The fewest edges for which `_matching_graph` builds from a check matrix, made in numba
# (`_graph_from_columns`) or with numpy (`_graph_from_check_matrix`).
_COLUMNS_MIN_EDGES = 36
_CHECK_MATRIX_MIN_EDGES = 40

# PyMatching's largest edge weight in absolute value: `add_edge` leaves out an edge above it.
_MAX_EDGE_WEIGHT = 2 ** 24 - 1

# With more than 64 fault ids, PyMatching's decode_batch reads observables off the shortest paths
# that decode_to_edges_array returns (not off its 64-bit masks, which may take another path of
# equal weight). The `fast` setting gives it only the observables.
_BATCH_MIN_FAULT_IDS = 65

# The lift's arrays, which `_build_lift` makes on first use.
_LIFT = ("_adj_start", "_adj_other", "_adj_edge", "_edge_u", "_edge_v", "_coef_u", "_coef_v", "_inv_u",
         "_inv_v", "_obs")

# Derived attributes: _build makes them (the lift's on first use), and pickles leave them out.
_DERIVED = ("_batch", "_matching", "_clock", "_certified", "_near", "_few", "_packed", "_local", "_few_due", "_lift_rows",
            "_costs", "_first", "_first_bounds", "_fixed_edges", "_original_matching", "_num_nodes", "_matchable",
            "_shots_tables", "_binary") + _LIFT

# `_certifies` tries `_decode_certified` again every this many blocks, and `_decode_batch` after a
# block where `_decode_certified` decoded more than this fraction of the shots again.
_RETRY_BLOCKS = 32
_RETRY_FRACTION = 0.02
# The shots with which `_decode_more` times `_decode_batch`. The first of them prepare PyMatching's graph.
_BATCH_PROBES = 8, 40

# `_decode_certified` takes blocks this many times as large as the others.
_CERTIFIED_BLOCK = 4

# `_worth_building`'s estimates, indexed by whether the observables are a coboundary: the
# seconds to load the kernels, then per edge to make the tables (`_odd_cycle` makes the others
# dearer), and the share of `_decode_batch`'s time the certified decoding saves. Tests set
# _BUILD_SCALE to 0 to make the tables at once; _LOADED is set once a process has made them.
_BUILD_SECONDS = 0.06
_BUILD_SECONDS_PER_EDGE = (1.4e-5, 2.5e-6)
# The same with sdim's native kernels, which load nothing: per decoder, then per edge (some
# twice what a Perlmutter node takes).
_NATIVE_BUILD_SECONDS = 5e-4
_NATIVE_BUILD_SECONDS_PER_EDGE = (1.2e-5, 2e-6)
_GAIN = (0.12, 0.25)
# The same share with `decode_match`: 0.6 to 0.8 on the circuits of benchmarks/bench_decoder_stages.py.
_MATCH_GAIN = (0.5, 0.5)
_AMORTIZE = 3
# A first short call keeps all events. On two repetition memories at distances
# 11 and 21, checking components cost 20 to 23 percent for one shot and saved
# 14 to 20 percent at 32. Full tables still check them after a short start.
_PART_SHOTS = 32
# From this many nodes on `_without_guard` looks whether the graph needs a guard.
_MANY_NODES = 1 << 20
# The same for `_decode_few` with `_local_tables`. On surface codes of distance 3 to 21 at p = 0.001 to
# 0.008, with 1 or 10 shots a call, the time from the set-up on was lower than with 3 and a minimum by
# 7 percent over 400 to 5,000 calls. With 1 it is lower still in the end, but higher around the call
# that makes the tables, by up to half.
_FEW_AMORTIZE = 2
# Many small calls make the tables only once `_decode_batch` has taken this long in all.
_SHORT_RUN_SECONDS = 0.05
# `_block_shots`' probes are blocks this many times smaller than a whole one.
_PROBE_SHIFT = 4
# `_decode_few` takes calls of at most `_FEW_SHOTS` shots, and of at most `_MORE_SHOTS`, the most that its
# native call takes, when they have at most `_MORE_ENTRIES` entries. `_lift_few` takes at most
# `_LIFT_SHOTS` at unequal weights. At equal weights the native solver also checks larger batches
# up to _LIFT_BATCH shots for sparse rows. The same input limit applies. Above eight detectors
# it drops cached paths every _FEW_SHOTS rows, so longer batches need no larger work arrays.
_FEW_SHOTS = 256
_MORE_SHOTS = 4096
_MORE_ENTRIES = 1 << 23
_LIFT_SHOTS = 64
_LIFT_BATCH = 1 << 17
# Bound the two int64 event arrays for an initial lift to one MiB together.
_FIRST_EVENTS = 1 << 16
# A decoder answers about 256 calls with events or 4,096 without before it loads the graph on its own. Either takes about
# 10 ms, a small part of loading PyMatching, and a loaded solver takes 1 us for a shot where this way takes 40.
_FIRST_BUDGET, _EVENT_COST = 1 << 12, 15
_SINGLE_SHOTS = 16
_BUILD_SCALE = 1.0
_LOADED = False

# decode_shots works on blocks of about this many (shot, detector) entries.
_BLOCK_ENTRIES = 1 << 20

_NO_PAIRS = np.zeros((0, 2), dtype=np.int64)
_NO_WEIGHTS = np.zeros(0, dtype=np.int64)

# Status codes of _lift_pass.
_OK, _NO_EDGE, _NOT_INVERTIBLE = 0, 1, 2


def _inverses_of(values, d):
    """`_inverses`, in sdim's native module when it has it and q is an int from 1 to 2**63 - 1."""
    native = _native_inverses()
    if (native is not None and type(d) is int and 0 < d < 1 << 63 and isinstance(values, np.ndarray)
            and values.dtype == np.int64 and values.ndim == 1 and values.flags.c_contiguous):
        return native(values, d)
    return _inverses(values, d)


@_kernel
def _inverses(values, d):
    """
    The inverse of each value mod q.

    Args:
        values: int64 array of residues mod q.
        d: The dimension.

    Returns:
        int64 array: values[i] ** -1 mod q by extended Euclid, or 0 if gcd(values[i], q) != 1.
    """
    out = np.empty(values.shape[0], dtype=np.int64)
    for i in range(values.shape[0]):
        out[i] = max(_mod_inverse(values[i], d), 0)
    return out


@_kernel
def _fired_rows(residuals, active, matchable):
    """
    The shots of `active` that still have a residual on a matchable detector.

    Args:
        residuals: (shots, num_detectors) int64 values mod q.
        active: int64 row indices into `residuals`.
        matchable: (matching nodes,) bool, True for the detectors that have an edge.

    Returns:
        tuple: (kept, fired). kept lists the rows of `active` with a non-zero residual on a
            matchable detector, in order, and fired[i] is the uint8 syndrome PyMatching gets for
            row kept[i]: 1 where the residual is non-zero and the detector is matchable.
    """
    n_nodes = matchable.shape[0]
    fired = np.zeros((active.shape[0], n_nodes), dtype=np.uint8)
    kept = np.empty(active.shape[0], dtype=np.int64)
    m = 0
    for i in range(active.shape[0]):
        s = active[i]
        hit = False
        for t in range(n_nodes):
            if matchable[t] and residuals[s, t] != 0:
                fired[m, t] = 1
                hit = True
        if hit:
            kept[m] = s
            m += 1
    return kept[:m], fired[:m]


def _edges_call(matching):
    """
    The function that decodes one shot, given as its sorted fired node indices, to matched edges.

    `pymatching.Matching.decode_to_edges_array` takes a dense syndrome, turns it into these
    indices with `np.nonzero` and hands them to its compiled graph. This returns the compiled
    graph's method itself, which skips that conversion and returns the same edges, or a wrapper
    around the public method when the installed PyMatching has no such graph attribute.
    """
    graph = getattr(matching, "_matching_graph", None)
    if graph is not None and hasattr(graph, "decode_to_edges_array"):
        return graph.decode_to_edges_array
    n = matching.num_detectors
    def decode(events):
        syndrome = np.zeros(n, dtype=np.uint8)
        syndrome[events] = 1
        return matching.decode_to_edges_array(syndrome)
    return decode


@_kernel
def _fired_events(residuals, active, matchable):
    """
    The shots of `active` that still have a residual on a matchable detector, with the indices
    of those detectors.

    Args:
        residuals: (shots, num_detectors) int64 values mod q.
        active: int64 row indices into `residuals`.
        matchable: (matching nodes,) bool, True for the detectors that have an edge.

    Returns:
        tuple: (kept, ptr, events). kept lists the rows of `active` with a non-zero residual on
            a matchable detector, in order. Row kept[i] has the detection events
            events[ptr[i]:ptr[i + 1]]: its matchable detectors with a non-zero residual, in
            increasing order, as int64. These are the indices `np.nonzero` gives on the row of
            `_fired_rows`. Time is linear in len(active) times the number of matching nodes,
            and memory is linear in the number of events.
    """
    n_nodes = matchable.shape[0]
    kept = np.empty(active.shape[0], dtype=np.int64)
    ptr = np.zeros(active.shape[0] + 1, dtype=np.int64)
    total = 0
    for i in range(active.shape[0]):
        s = active[i]
        for t in range(n_nodes):
            if matchable[t] and residuals[s, t] != 0:
                total += 1
    events = np.empty(total, dtype=np.int64)
    m = 0
    e = 0
    for i in range(active.shape[0]):
        s = active[i]
        start = e
        for t in range(n_nodes):
            if matchable[t] and residuals[s, t] != 0:
                events[e] = t
                e += 1
        if e > start:
            kept[m] = s
            m += 1
            ptr[m] = e
    return kept[:m], ptr[:m + 1], events


@_kernel
def _distinct_events(residuals, active, matchable):
    """
    `_fired_events`, and for each kept row the first kept row with the same events.

    One kernel for both steps, so that a process loads one cached kernel for them.

    Returns:
        tuple: (kept, ptr, events, rep). kept, ptr and events are those of `_fired_events`,
            and rep is `_first_equal(ptr, events, _event_hashes(ptr, events))`.
    """
    kept, ptr, events = _fired_events(residuals, active, matchable)
    return kept, ptr, events, _first_equal(ptr, events, _event_hashes(ptr, events))


@_kernel
def _event_hashes(ptr, events):
    """
    A 64-bit FNV-1a hash of each row's events: row i has events[ptr[i]:ptr[i + 1]].

    Equal rows get equal hashes. Unequal rows may collide, and `_first_equal` compares the
    events themselves, so a collision costs time and never changes a result.
    """
    n = ptr.shape[0] - 1
    out = np.empty(n, dtype=np.uint64)
    for i in range(n):
        h = np.uint64(14695981039346656037)
        for j in range(ptr[i], ptr[i + 1]):
            h = (h ^ np.uint64(events[j])) * np.uint64(1099511628211)
        h = (h ^ np.uint64(ptr[i + 1] - ptr[i])) * np.uint64(1099511628211)
        out[i] = h
    return out


@_kernel
def _first_equal(ptr, events, hashes):
    """
    For each row, the first row (lowest index) with exactly the same events.

    An open-addressing table with linear probing holds the first row of each distinct set of
    events, at a slot chosen by its hash. A row probes from its own slot, compares the events of
    every first row with an equal hash it meets, and either finds its first row or takes the
    empty slot it reaches.

    Args:
        ptr, events: Row i has the events events[ptr[i]:ptr[i + 1]].
        hashes: uint64 hash of each row. Equal rows must have equal hashes; any such function
            gives the same result.

    Returns:
        int64 array rep, rep[i] <= i, with rep[rep[i]] == rep[i]: row i and row rep[i] have
            equal events, and rep[i] is the lowest such row. Expected time is linear in the
            number of events when hashes rarely collide, and memory is linear in the rows.
    """
    n = ptr.shape[0] - 1
    size = 2
    while size < 2 * n:
        size *= 2
    mask = np.uint64(size - 1)
    table = np.full(size, -1, dtype=np.int64)
    rep = np.empty(n, dtype=np.int64)
    for i in range(n):
        slot = np.int64(hashes[i] & mask)
        length = ptr[i + 1] - ptr[i]
        while True:
            r = table[slot]
            if r < 0:
                table[slot] = i
                rep[i] = i
                break
            if hashes[r] == hashes[i] and ptr[r + 1] - ptr[r] == length:
                same = True
                for j in range(length):
                    if events[ptr[i] + j] != events[ptr[r] + j]:
                        same = False
                        break
                if same:
                    rep[i] = r
                    break
            slot = (slot + 1) & (size - 1)
    return rep


@_kernel
def _lift_pass(residuals, out, shots, pairs, starts, adj_start, adj_other, adj_edge,
               edge_u, edge_v, coef_u, coef_v, inv_u, inv_v, obs, d, record=None,
               record_count=None):
    """
    Peels the matched edges of one pass for every shot in `shots`, as described in step 4 of the
    module docstring.

    Shot shots[i] has the matched pairs pairs[starts[i]:starts[i + 1]], in PyMatching's order.
    Within a shot, the matched edges are numbered by their position in that list, and each
    detector they touch keeps how many of them it still has (`count`) and the XOR of their
    positions (`xor`), which is the remaining edge's position once the count is 1.

    The order of peeling decides which detector of a tree without a boundary keeps the
    residual, so it follows the Python reference exactly:
    1. Detectors are listed in the order they are first touched: for each pair in order, the
       edge's edge_u end, then its edge_v end unless that is the boundary.
    2. The initial stack holds the detectors of that list with one edge, in list order.
    3. The detector on top of the stack is taken, and skipped unless it still has one edge.
    4. A detector whose count drops to 1 while peeling is pushed on top of the stack.
    Each detector is pushed at most once (counts only fall), so the stack needs no more room than
    the list. Edges left when the stack is empty would form a cycle, which a minimum-weight
    matching with positive weights does not contain, so they are ignored.

    Every product is of two values below q < 2**31, so it fits int64, and every sum or difference
    is reduced mod q before the next product. Time is linear in the number of pairs times the
    smaller degree of each pair's two detectors (the edge lookup), and scratch space is linear in
    num_detectors.

    Args:
        residuals: (shots, num_detectors) int64 values mod q, updated in place.
        out: (shots, num_observables) int64 predictions mod q, updated in place.
        shots: The rows of `residuals` and `out` this pass works on.
        pairs: (pairs, 2) int64 node pairs from PyMatching, -1 for the boundary.
        starts: len(shots) + 1 offsets into `pairs`.
        adj_start, adj_other, adj_edge: The adjacency lists of the matching graph (see _build).
        edge_u, edge_v: The two ends of each edge, edge_v -1 for the boundary.
        coef_u, coef_v: Each edge's coefficient at edge_u and at edge_v, mod q.
        inv_u, inv_v: Their inverses mod q, 0 where there is none.
        obs: (edges, num_observables) observable coefficients of each edge, mod q.
        d: The dimension.
        record, record_count: Optional. record is a (len(pairs), 3) int64 array and
            record_count an int64 array of length 1 holding 0. Each edge peeled with a non-zero
            power a is written as the row (shot, edge, a) of record, at record_count[0], which
            is then incremented. Without them (the default) nothing is recorded, and numba
            compiles the kernel without the step.

    Returns:
        tuple: (status, x, y). status is _OK, _NO_EDGE (no edge joins the pair (x, y)), or
            _NOT_INVERTIBLE (edge x has a coefficient without an inverse at detector y). The
            kernel stops at the first error, so rows of an unfinished pass are partly peeled.
    """
    num_detectors = residuals.shape[1]
    num_observables = out.shape[1]
    max_pairs = 0
    for i in range(shots.shape[0]):
        max_pairs = max(max_pairs, starts[i + 1] - starts[i])
    count = np.zeros(num_detectors, dtype=np.int64)
    xor = np.zeros(num_detectors, dtype=np.int64)
    stamp = np.full(num_detectors, -1, dtype=np.int64)   # the last shot that touched a detector
    edges = np.empty(max_pairs, dtype=np.int64)
    touched = np.empty(2 * max_pairs, dtype=np.int64)
    stack = np.empty(2 * max_pairs, dtype=np.int64)
    for i in range(shots.shape[0]):
        s = shots[i]
        first = starts[i]
        n_pairs = starts[i + 1] - first
        for j in range(n_pairs):
            a = pairs[first + j, 0]
            b = pairs[first + j, 1]
            if a < 0:
                a, b = b, a
            k = -1
            if 0 <= a < num_detectors:
                if 0 <= b < num_detectors and (adj_start[b + 1] - adj_start[b]
                                               < adj_start[a + 1] - adj_start[a]):
                    a, b = b, a   # search the shorter adjacency list
                for t in range(adj_start[a], adj_start[a + 1]):
                    if adj_other[t] == b:
                        k = adj_edge[t]
                        break
            if k < 0:
                return _NO_EDGE, pairs[first + j, 0], pairs[first + j, 1]
            edges[j] = k
        n_touched = 0
        for j in range(n_pairs):
            k = edges[j]
            for end in range(2):
                n = edge_u[k] if end == 0 else edge_v[k]
                if n < 0:
                    continue
                if stamp[n] != i:
                    stamp[n] = i
                    count[n] = 0
                    xor[n] = 0
                    touched[n_touched] = n
                    n_touched += 1
                count[n] += 1
                xor[n] ^= j
        top = 0
        for t in range(n_touched):
            if count[touched[t]] == 1:
                stack[top] = touched[t]
                top += 1
        while top > 0:
            top -= 1
            n = stack[top]
            if count[n] != 1:
                continue
            j = xor[n]
            count[n] = 0
            xor[n] = 0
            k = edges[j]
            u = edge_u[k]
            v = edge_v[k]
            inv = inv_u[k] if n == u else inv_v[k]
            if inv == 0:
                return _NOT_INVERTIBLE, k, n
            a = residuals[s, n] * inv % d
            if a != 0:
                residuals[s, u] = (residuals[s, u] - a * coef_u[k]) % d
                if v >= 0:
                    residuals[s, v] = (residuals[s, v] - a * coef_v[k]) % d
                for o in range(num_observables):
                    out[s, o] = (out[s, o] + a * obs[k, o]) % d
                if record is not None:
                    r = record_count[0]
                    record[r, 0] = s
                    record[r, 1] = k
                    record[r, 2] = a
                    record_count[0] = r + 1
            other = v if n == u else u
            if other >= 0:
                count[other] -= 1
                xor[other] ^= j
                if count[other] == 1:
                    stack[top] = other
                    top += 1
    return _OK, 0, 0


class MatchingDecoder(Decoder, name="pymatching"):
    """
    Minimum-weight perfect matching (PyMatching) on binarized syndromes, lifted back to Z_q.

    Settings:
        hyperedges: What to do with lines that touch 3 or more detectors.
            "decompose" (default): split each into multiples of existing edges, and leave out the
                ones that cannot be split (CompiledMatchingDecoder.num_dropped_hyperedges counts
                them).
            "raise": the same, but raise a ValueError for any line that cannot be split.
            "drop": leave every hyperedge out.
        matching_passes: How many times to match and peel each shot (at least 1). Every pass
            after the first works on the residual the passes before it left (see the module
            docstring).
        edges: Where the lines come from (see decoders/edges.py).
            "lines": `dem.to_lines()`. Exact, and it grows with q.
            "generators": `dem.to_generator_lines()`, one line per basis vector of each
                mechanism, with the mechanism's probability. Its size does not depend on q. The
                basis prefers vectors on one or two detectors, so most of its lines are edges,
                and the rest go through `hyperedges` like any other line. An edge that is a
                basis vector gets the weight "lines" would give it when the other lines of its
                mechanism decompose onto the basis (those lines merge to the mechanism's
                probability). Edges that only exist as combinations of basis vectors are missing
                from the graph, so a fault along one is matched as two edges.
            "auto" (default): "lines" when no mechanism makes more than
                `edges.AUTO_MAX_LINES_PER_MECHANISM` lines, "generators" otherwise. This depends
                on q and the ranks of the noise model, not on the size of the code.
            The compiled decoder holds the resolved choice in its `edges` attribute.
            Table mechanisms (general Pauli channels) become first-order lines under every
            choice, at most one per row of the table (see decoders/edges.py). The compiled
            decoder then has `approximate_tables = True`, and the results rows of the task have
            `"approximate_tables": true` in their settings.
        fast: False (default) or True. True gives PyMatching only the observables of each edge
            as its fault ids, as stim does, where the default adds fault ids up to 65 so that
            the predictions are those of the lift (see `CompiledMatchingDecoder._decode_batch`).
            PyMatching then reads the predictions off 64-bit masks, which is faster. The
            correction it picks has the same total weight, but between two matched detection
            events the masks may follow another path of the same weight, so a prediction can
            change only on a shot that has two or more corrections of minimum weight with
            different observables. Where the minimum-weight correction is unique, the
            predictions are equal. Fast predictions are deterministic like the default's: the
            same shots give the same predictions on every platform. With the default, the
            predictions, the fingerprint and the results rows are those of the decoder before
            this setting existed. True takes effect where `decode_shots` decodes a block with
            one `decode_batch` call (q = 2, see `_batch_applies`) and the model has at most 64
            observables. Elsewhere the decoder decodes as the default does, and the reasons are
            as follows:
            1. At q >= 3 every pass must lift each matched edge to a power in Z_q, and only
               `decode_to_edges_array` returns the matched edges. decode_batch returns the
               observables mod 2 only.
            2. At q = 2, a graph with an edge weight that PyMatching rounds to 0 goes shot by
               shot through the lift in both settings.
            3. With more than 64 observables, PyMatching needs more than 64 fault ids and reads
               the observables off the matched edges in both settings.
            4. `decode_shots_with_lines` (correction="exact") names the lines behind each
               matched edge, so it lifts shot by shot.
            In a block that PyMatching refuses (a shot with odd parity in a component without
            a boundary), True decodes each shot alone with the same masks, so that a shot's
            prediction does not depend on the other shots of its block, and the shot that
            PyMatching refuses predicts no shift, as with the default.
            A task decoded with True records `"fast": true` in its settings, so its rows are
            never summed with rows decoded with the default. To use it, pass an instance:
            `custom_decoders={"pymatching_fast": MatchingDecoder(fast=True)}`.
    """

    # 2: predictions are those of version 1. The bump keeps results apart now that the task id
    # holds no decoder setting. Version 1 hashed the edge model into the id when "auto" resolved
    # to "generators" (a mechanism with more than 8 lines, such as rank 2 at q >= 11). Without
    # that term such a task would get the id that results decoded on lines had before the
    # `edges` setting existed, and those rows record no settings, so nothing would refuse to sum
    # them with rows decoded on generators.
    version = 2

    # The default for instances pickled before `fast` existed (they have no such attribute).
    fast = False

    # Compiled decoders have decode_shots_with_lines, for correction="exact".
    names_lines = True

    def __init__(self, hyperedges: str = "decompose", matching_passes: int = 4, edges: str = "auto",
                 fast: bool = False):
        check_edges(edges)
        if hyperedges not in HYPEREDGE_MODES:
            raise ValueError(f"hyperedges must be one of {HYPEREDGE_MODES}, got {hyperedges!r}")
        if not isinstance(matching_passes, int) or isinstance(matching_passes, bool) or matching_passes < 1:
            raise ValueError(f"matching_passes must be an integer >= 1, got {matching_passes!r}")
        if not isinstance(fast, (bool, np.bool_)):
            raise ValueError(f"fast must be True or False, got {fast!r}")
        fast = bool(fast)
        # `fast` enters the settings only when it is True, so that the default keeps the
        # fingerprint and the results rows it had before the setting existed.
        super().__init__(hyperedges=hyperedges, matching_passes=matching_passes, edges=edges)
        if fast:
            self.params["fast"] = True
        self.hyperedges = hyperedges
        self.matching_passes = matching_passes
        self.edges = edges
        self.fast = fast

    def resolved_params(self, dem: DetectorErrorModel) -> dict:
        """
        The settings with `edges` resolved for this model ("auto" becomes what it picks), and
        `"approximate_tables": True` when the model has a table mechanism. `fast` is omitted when
        the model's dimension or observable count prevents the fast path.
        """
        settings = resolved_settings(self.params, self.edges, dem)
        if self.fast and (dem.dimension != 2 or not 1 <= dem.num_observables <= 64):
            settings.pop("fast")
        return settings

    def _edges_from_lines(self, lines: DetectorErrorModel, d: int, nd: int, no: int) -> tuple:
        """
        The matching edges of the line mechanisms `lines`, built in Python: (edge_u, edge_cu,
        edge_v, edge_cv, edge_obs, edge_weight, dropped), as `compile_decoder_for_dem` takes them.
        """
        # 1. Edges (lines on 1 or 2 detectors), merged by line.
        edge_prob: dict[tuple, float] = {}
        hyper: list[tuple[tuple, float]] = []
        for mech in lines.mechanisms:
            key = _canonical(mech.generators[0], d)
            n_det = sum(1 for t, _ in key if t < nd)
            if n_det == 0:
                continue                  # moves only observables: no decoder can see it
            if n_det <= 2:
                prev = edge_prob.get(key)
                edge_prob[key] = mech.probability if prev is None else _merge_pair(prev, mech.probability)
            else:
                hyper.append((key, mech.probability))

        # 2. Hyperedges, split into multiples of existing edges where possible.
        by_detector: dict[int, list[tuple]] = defaultdict(list)
        for key in edge_prob:
            for t, _ in key:
                if t < nd:
                    by_detector[t].append(key)
        dropped = 0
        for key, p in hyper:
            parts = None if self.hyperedges == "drop" else _decompose(dict(key), nd, d, by_detector)
            if parts is None:
                if self.hyperedges == "raise":
                    raise ValueError(f"cannot decompose the hyperedge {key} into edges of the "
                                     f"matching graph (hyperedges='decompose' leaves such "
                                     f"lines out)")
                dropped += 1
                continue
            for part in parts:
                edge_prob[part] = _merge_pair(edge_prob[part], p)

        # 3. One matching edge per detector pair.
        groups: dict[tuple[int, int], list[tuple[tuple, float]]] = defaultdict(list)
        for key, p in edge_prob.items():
            dets = [t for t, _ in key if t < nd]
            pair = (dets[0], dets[1]) if len(dets) == 2 else (dets[0], -1)
            groups[pair].append((key, p))

        m = len(groups)
        edge_u = np.empty(m, dtype=np.int64)
        edge_v = np.empty(m, dtype=np.int64)
        edge_cu = np.empty(m, dtype=np.int64)
        edge_cv = np.zeros(m, dtype=np.int64)
        edge_obs = np.zeros((m, no), dtype=np.int64)
        edge_weight = np.empty(m, dtype=np.float64)
        for k, ((u, v), members) in enumerate(sorted(groups.items())):
            key, _ = max(members, key=lambda kp: kp[1])
            coef = dict(key)
            edge_u[k], edge_v[k] = u, v
            edge_cu[k] = coef[u]
            if v >= 0:
                edge_cv[k] = coef[v]
            for t, c in key:
                if t >= nd:
                    edge_obs[k, t - nd] = c
            # Chance that at least one line on this pair makes a non-zero shift.
            q = 1.0 - math.prod(1.0 - p * (d - 1) / d for _, p in members)
            q = min(max(q, _MIN_Q), 0.5)
            edge_weight[k] = math.log((1.0 - q) / q)

        return edge_u, edge_cu, edge_v, edge_cv, edge_obs, edge_weight, dropped

    def compile_decoder_for_dem(self, dem: DetectorErrorModel) -> CompiledMatchingDecoder:
        d = dem.dimension
        nd, no = dem.num_detectors, dem.num_observables
        # The edges in one native call for a model on "lines" without table mechanisms, else from
        # arrays in numba where it can (see decoders/_matching_edges.py), else from the line
        # mechanisms in Python. All three give the same edges bit for bit.
        check_edges(self.edges)
        columns = None
        edges = native_matching_edges(dem, self.edges, self.hyperedges, _MIN_Q, AUTO_MAX_LINES_PER_MECHANISM,
                                      _MAX_EDGE_WEIGHT)
        if edges is not None:
            edges, columns, resolved = edges
            tables = False
        else:
            resolved = resolve_edges(self.edges, dem)
            edges = matching_edge_arrays(dem, resolved, self.hyperedges, _MIN_Q)
            if edges is None:
                edges = self._edges_from_lines(edge_model(dem, resolved), d, nd, no)
            tables = has_tables(dem)
        edge_u, edge_cu, edge_v, edge_cv, edge_obs, edge_weight, dropped = edges

        compiled = CompiledMatchingDecoder(
            dimension=d, num_detectors=nd, num_observables=no,
            edge_u=edge_u, edge_cu=edge_cu, edge_v=edge_v, edge_cv=edge_cv,
            edge_obs=edge_obs, edge_weight=edge_weight, num_dropped_hyperedges=dropped,
            matching_passes=self.matching_passes, fast=self.fast, _columns=columns)

        compiled.edges = resolved              # "lines" or "generators": what the lines were built from
        compiled.approximate_tables = tables
        compiled._lines_model = dem            # read on the first decode_shots_with_lines call
        return compiled

def _decompose(vec: dict[int, int], nd: int, d: int,
               by_detector: dict[int, list[tuple]]) -> list[tuple] | None:
    """
    Writes `vec` (sparse, mod q) as a sum of multiples of edge lines, or returns None if it cannot.

    The lowest detector in `vec` has to be covered by some edge e within vec's detectors. The
    multiple of e is then fixed: it has to cancel that detector. The search recurses on what is left.
    """
    dets = sorted(t for t in vec if t < nd)
    if not dets:
        return [] if not vec else None   # an observable change left over cannot be explained
    first = dets[0]
    support = set(dets)
    for key in by_detector.get(first, ()):
        coef = dict(key)
        if not {t for t in coef if t < nd} <= support:
            continue
        c = vec[first] * pow(coef[first], -1, d) % d
        rest = dict(vec)
        for t, v in coef.items():
            r = (rest.get(t, 0) - c * v) % d
            if r:
                rest[t] = r
            else:
                rest.pop(t, None)
        sub = _decompose(rest, nd, d, by_detector)
        if sub is not None:
            return [key, *sub]
    return None


def _warm_up(calls: int = 10) -> None:
    """
    Builds a two-detector decoder `calls` times on the native path, so that the first decoders a
    program builds do not pay for the steps done once per process (the caches of this module and
    of `_matching_edges`, PyMatching's loader) or for a cold interpreter (Python specializes code
    on its first runs). Nothing where sdim._native is not loaded: the numba path would compile
    its kernels here. Any error is left for a real build to raise.
    """
    try:
        from sdim._backend import _native
        from sdim.dem import DetectorErrorModel, ErrorMechanism

        if _native() is None:
            return
        dem = DetectorErrorModel(2, 2, 1, [ErrorMechanism(0.01, [{0: 1, 1: 1}]),
                                           ErrorMechanism(0.02, [{0: 1, 2: 1}]),
                                           ErrorMechanism(0.01, [{0: 1}, {1: 1}])])
        decoder = MatchingDecoder()
        for _ in range(calls):
            decoder.compile_decoder_for_dem(dem)
    except Exception as caught:
        if raised_by_signal_handler(caught):
            raise
        pass


_warm_up()
