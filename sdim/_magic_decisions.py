"""
Decision records of noisy Clifford+T circuits at odd prime q: their joint law with the detectors and
observables, and an exact sampler (section 24 of `sdim/tableau/MAGIC.md`).

A decision is a linear combination of measurement records, like a detector, that may be random
without noise. xtim writes it `DECISION(k) rec[-j]` and returns its bit per shot next to the
detectors and observables. sdim takes the decisions as expressions over the records, and returns
their raw values in Z_q: the values the records combine to, not shifts from a reference shot.

What is accepted. The circuit must be accepted by `sdim.magic` (the T gates commute and every
detector and observable is deterministic without noise). The joint law of the detectors, observables
and decisions must be uniform on a coset for every fault set. It is when each decision passes
condition (D1) of section 7 of the note (Theorem 24.1), and also for some decisions that fail it and
read a T-rotated axis (Theorem 24.5 at q = 2 and Theorem 24.6 at odd q). Other decisions have Born
probabilities, at q >= 3 exponential sums of a cubic phase with no closed form over F_q, and are refused
by name (`BORN_DECISION`, at q = 2 `QUBIT_ROTATED_DECISION`). `sdim.port` draws them with a state vector.

How it works. The decisions are appended to a copy of the circuit as extra observables, and the
sweep of `sdim.magic` gives their rows img, zeta and c with no determinism test on them. The coin
row of decision k over the gauge columns is

    zeta'_k = zeta_k - lam sum_g sigma_g s_gk b_g kappa_g,   s_gk = -img_gk,

and its reference value is r_k = c_k - lam sum_g sigma_g s_gk b_g**2 / 2 at q >= 5 (section 24.3
gives q = 3). A shot draws the gauge coins u and adds zeta'_k . u to the decisions next to the
terms of equation (15.3) of the note, with the coins shared, so the joint law is exact.

Cost. One sweep of `sdim.magic` with the decisions as extra targets, then sums over the runs with
a net sign that each decision sees, as in the determinism test. A shot costs what a shot of
`MagicSampler` costs, plus the entries of the coin rows zeta' of the decisions. Nothing depends on
q: every value is a residue below q < 2**31, every product of two residues is reduced at once, and
no table is indexed by a residue.
"""

from __future__ import annotations

import itertools
import operator
import re
import threading
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from . import _dem_event_first, _magic_qubit, _magic_qubit_decisions
from ._lazy_jit import _kernel
from .circuit import Circuit
from .dem import (DetectorErrorModel, ErrorMechanism, _gc_paused, _hypothesis_terms, _sample_dtype)
from .magic import (CosetLaw, MagicCircuitError, MagicSampler, _add_row, _analyze, _build_model, _chain_lists,
                    _chain_rows, _chains_of, _expand, _law_chain, _determinism, _kept_seed, _net_run_kappas, _restarts, _row_reduce, _run_table, _target_name,
                    _terms, _true_kappa)
from ._observable_sums import one_added_up
from ._locks import alone_under_lock
from ._signals import whole_tuple

__all__ = ["DecisionModel", "DecisionSampler", "compile_decision_sampler", "decision_model"]

# The Born test at odd q looks at no more than so many combinations of decisions, each up to a factor. A circuit with
# more is refused without it.
MAX_SEARCH = 4096

_REC = re.compile(r"\brec\s*\[\s*([+-]?)\s*(\d+)\s*\]")
_NUM = re.compile(r"^\s*([+-]?\s*\d+)\s*(?:\*\s*)?$")


def _num_records(circuit: Circuit) -> int:
    return sum(1 for op in circuit.operations if op.name in ("M", "M_X"))


def _absolute(expr: str, available: int, label: str) -> str:
    """The expression with every rec[k] made absolute, rec[-k] counting back from `available` records."""
    def repl(m):
        k = int(m.group(1) + m.group(2))
        if not -available <= k < available:
            raise ValueError(f"{label} refers to rec[{k}] with {available} records before it")
        return f"rec[{k + available if k < 0 else k}]"
    return _REC.sub(repl, expr)


def _decision_expressions(circuit: Circuit, decisions) -> tuple:
    """
    The decisions as absolute record expressions, and the circuit without `DECISION` instructions.

    `decisions` is a sequence of record indices (negative ones count back from the end of the
    circuit) or of expressions such as "rec[3]" or "rec[-1] + 2*rec[-2]" (rec[-k] counting back
    from the end). `DECISION` instructions in the circuit come first, ordered by their index k
    (params "index" and "rec", as `add_gate("DECISION", index=k, rec=-1)` gives them), with a
    negative rec counted back from their own place. Of two with the same index the later one counts,
    as in xtim. A record that does not exist before the instruction is refused with a ValueError.
    """
    total = _num_records(circuit)
    exprs = []
    plain = circuit
    if any(op.name == "DECISION" for op in circuit.operations):
        plain = Circuit(circuit.num_qudits, circuit.dimension)
        seen = 0
        indexed, unnamed = {}, set()
        for op in circuit.operations:
            if op.name == "DECISION":
                params = op.params or {}
                k = params.get("index", len(indexed))
                if "rec" in params:
                    rec = params["rec"]
                    expr = rec if isinstance(rec, str) else f"rec[{int(rec)}]"
                elif "expr" in params:
                    expr = params["expr"]
                else:
                    raise ValueError(f"DECISION {k} names no record: give rec= (or expr=)")
                if "index" not in params:
                    unnamed.add(k)
                if k in indexed and k in unnamed:
                    raise ValueError(f"DECISION index {k} is declared twice")
                indexed[k] = _absolute(str(expr), seen, f"DECISION {k}")
                continue
            if op.name in ("M", "M_X"):
                seen += 1
            plain.operations.append(op)
        exprs.extend(indexed[k] for k in sorted(indexed))
    for i, item in enumerate(() if decisions is None else decisions):
        if isinstance(item, str):
            exprs.append(_absolute(item, total, f"decision {len(exprs)}"))
            continue
        try:
            k = operator.index(item)
        except TypeError:
            raise TypeError(f"decision {i} is {item!r}: give a record index or an expression such as 'rec[-1]'") \
                from None
        if not -total <= k < total:
            raise ValueError(f"decision {i} names record {k}, but the circuit has {total} records")
        exprs.append(f"rec[{k + total if k < 0 else k}]")
    return plain, exprs


def _num_declared(circuit: Circuit) -> int:
    """The number of decisions that the `DECISION` instructions of a circuit give."""
    declared = [(op.params or {}).get("index") for op in circuit.operations if op.name == "DECISION"]
    return len(set(declared) - {None}) + declared.count(None)


def _with_targets(circuit: Circuit, exprs: list) -> Circuit:
    """A copy of the circuit with one LOGICAL_OBSERVABLE per decision expression at its end."""
    copy = Circuit(circuit.num_qudits, circuit.dimension)
    copy.operations.extend(circuit.operations)
    total = _num_records(circuit)
    for e in exprs:
        # sdim reads rec[k] >= 0 as absolute, so the absolute form needs no change at the end.
        _absolute(e, total, "decision")
        copy.add_gate("LOGICAL_OBSERVABLE", expr=e)
    return copy


class _Restart(NamedTuple):
    column: int
    kappa: dict


def _restart_rows(an) -> list:
    """
    The restarts of the gauge coordinates of section 15.4 that `sdim.magic._build_chains` chose.

    Returns one (private column k(h), kappa_h) per restarted run, h the first axis of the run, in
    chain order within each chain. The choice is recomputed with the same function and the same
    inputs, so it is the one behind the rows kappa' of the chain form.
    """
    d = int(an.dimension)
    ch = _chains_of(an)
    n = len(an.axis_sign)
    kap_ptr, kap_col, kap_val = an.kappa_ptr, an.kappa_column, an.kappa_value
    kap_len = np.diff(kap_ptr)
    n_cols = an.num_gauge_columns
    holders = np.bincount(kap_col, minlength=max(n_cols, 1))
    private = np.full(n, -1, dtype=np.int64)
    first_private = np.flatnonzero(holders[kap_col] == 1)
    if len(first_private):
        owner = np.repeat(np.arange(n, dtype=np.int64), kap_len)[first_private]
        keep = np.r_[True, owner[1:] != owner[:-1]]
        private[owner[keep]] = kap_col[first_private[keep]]
    kp_l, kc_l, kv_l = kap_ptr.tolist(), kap_col.tolist(), kap_val.tolist()
    private_l, ch_end_l = private.tolist(), ch.ch_end.tolist()
    run_start_l, run_live_l, order_l = ch.run_start.tolist(), ch.run_live.tolist(), ch.order.tolist()

    def add_chain_row(acc, g):
        for e in range(kp_l[g], kp_l[g + 1]):
            k = kc_l[e]
            y = (acc.get(k, 0) + kv_l[e]) % d
            if y:
                acc[k] = y
            else:
                acc.pop(k, None)

    out = []
    r = 0
    while r < len(run_start_l):
        end = ch_end_l[run_start_l[r]]
        stop = r
        while stop < len(run_start_l) and run_start_l[stop] < end:
            stop += 1
        firsts = [order_l[run_start_l[q]] for q in range(r, stop)]
        restart = _restarts(firsts, private_l, add_chain_row, run_live_l[r:stop])
        for q, g in enumerate(firsts):
            if restart[q]:
                out.append(_Restart(private_l[g], _true_kappa(an, g)))
        r = stop
    return out


def _to_chain_coordinates(rows: list, restarts: list, d: int) -> list:
    """
    The rows zeta' in the gauge coordinates of section 15.4: w with w . u' = zeta' . u for every u.

    u' = L u with u'_k(h) = kappa_h . u at each restart h and u'_k = u_k elsewhere, so w solves
    L^T w = zeta'. The private column k(h) of a restart lies in kappa_h and in kappa of the
    restarts after h on its chain only, so the restarts are solved last to first:
    w_k(h) = (zeta'_k(h) - sum over later h2 of w_k(h2) kappa_h2[k(h)]) / kappa_h[k(h)], and then
    w_c = zeta'_c - sum_h w_k(h) kappa_h[c] on the other columns.
    """
    if not restarts:
        return [dict(r) for r in rows]
    private = {rs.column for rs in restarts}
    out = []
    for row in rows:
        if not any(c in private for c in row):
            out.append(dict(row))
            continue
        residual = dict(row)
        w = {}
        for rs in reversed(restarts):
            y = residual.get(rs.column, 0)
            if not y:
                continue
            coef = y * pow(rs.kappa[rs.column], -1, d) % d
            w[rs.column] = coef
            _add_row(residual, rs.kappa, -coef, d)
        for c, y in residual.items():
            if c in private:
                raise RuntimeError("the change to the gauge coordinates of the chain form is not triangular")
            w[c] = y
        out.append({c: y for c, y in w.items() if y})
    return out


# A model keeps this many models of single frames that it does not serve itself.
_FRAME_MODELS = 64


class DecisionModel:
    """
    The joint model of the detectors, observables and decisions of a noisy Clifford+T circuit.

    Made by `decision_model`. Targets are numbered as in `sdim.magic`: the detectors, then the
    observables, then the decisions (target `num_detectors + num_observables + k` is decision k).
    Detector and observable values are shifts from their noiseless values, as sdim reports them.
    Decision values are raw: the value of the decision's record expression mod q.

    Attributes:
        dimension (int): The qudit dimension q.
        num_detectors (int), num_observables (int), num_decisions (int): The numbers of targets.
        model (sdim.magic.MagicModel): The model of the circuit with the decisions as extra
            observables. Its `law` ignores the gauge rows of the decisions: use `law` here.
        classes (list[str]): Per decision, "deterministic" (zeta'_k = 0: a constant without
            noise) or "coin" (a uniform coin without noise, possibly tied to other decisions).
        reference (np.ndarray): r_k, a point of the noiseless law of the decisions (equal to
            the decision when it is deterministic).
        coin_rows (list[dict]): zeta'_k, the coin row of each decision over the gauge columns
            of `model.analysis`. At odd q the columns `num_gauge_columns` + k after them are the coins of
            the decisions that fail (D1) and are coins all the same (Theorem 24.6). At q = 2 it is f_0 of (24.16), or the gauge row zeta_k for a
            decision that fails (D1) and is a coin all the same.
    """

    def __init__(self, model, n_det: int, n_obs: int, n_dec: int, coin_rows: list, chain_rows: list,
                 reference: np.ndarray, expressions: list):
        self.model = model
        self.dimension = int(model.dimension)
        self.num_detectors = n_det
        self.num_observables = n_obs
        self.num_decisions = n_dec
        self.coin_rows = coin_rows
        self._chain_coin_rows = chain_rows
        self.reference = reference
        self.expressions = list(expressions)
        self.classes = ["coin" if row else "deterministic" for row in coin_rows]
        self.port_rows = []
        self._frame_checks = []
        # At q = 2, how the random decisions that read a T axis hang together (`QubitTies`), or None.
        self._ties = None
        # For a model with ports: how it was built, and the models of single frames that it does not serve.
        self._source = None
        self._of_frame = {}

    @property
    def num_targets(self) -> int:
        """Detectors, observables and decisions together."""
        return self.num_detectors + self.num_observables + self.num_decisions

    def target_name(self, j: int) -> str:
        """`D<j>`, `L<k>` or `C<k>` (decision k)."""
        n_real = self.num_detectors + self.num_observables
        return _target_name(j, self.num_detectors) if j < n_real else f"C{j - n_real}"

    def law(self, faults=(), frame=None) -> CosetLaw:
        """
        The exact joint law of the detectors, observables and decisions when these faults fire.

        Theorem 24.1 of `MAGIC.md`: uniform on offset + coins, with the offset of (6.1) plus the
        references of the decisions, and one coin row per gauge column k: the row of (6.2) plus
        zeta'_k on the decisions. Computed in chain form (section 15.3), with the coin rows of
        the decisions in the coordinates of section 15.4.

        Args:
            faults: Pairs (mechanism, coefficients) of `self.model`, as `MagicModel.fault` takes
                them. Empty for the noiseless law.

            frame (optional): For a model with ports (a carried state, section 24.8), the Pauli
                on the input port: the X powers of all port qudits, then their Z powers.

        Returns:
            CosetLaw: Over all targets. Detector and observable entries are shifts, decision
                entries raw values.
        """
        faults = list(faults)
        F, chain = self.model._totals_chain(faults)
        if frame is not None:
            frame = self._frame(frame)
            other = self.for_frame(frame)
            if other is not self:
                if len(faults):
                    self._refuse(frame, other)
                return other.law(frame=frame)
            for v, (f, ch) in zip(frame, self.port_rows):
                _add_row(F, f, v, self.dimension)
                _add_row(chain, ch, v, self.dimension)
        return self._law(F, chain)

    def for_frame(self, frame) -> "DecisionModel":
        """
        The model that serves this input frame (section 24.8), which is this one for most frames.

        A model with ports can need two gates on the two sides of a port merged, and it then serves the
        frames that commute with their axis. Another model of the same circuit, with other merges, can
        serve a frame that this one does not. `law(frame=...)` and the sampler look it up themselves.
        The fault tables of two such models can differ, so read the faults of a sample
        (`return_fired`) with the model it came from.

        Args:
            frame: The Pauli on the input port, as for `law`.

        Raises:
            MagicCircuitError: `FAULT_BETWEEN_MERGED_GATES` if no choice of merges serves the frame.
        """
        frame = self._frame(frame)
        if self._serves(frame):
            return self
        key = tuple(frame)
        found = self._of_frame.get(key)
        if found is None:
            try:
                with _gc_paused():
                    found = _decision_model(*self._source, frame=frame)
            except MagicCircuitError:
                self._refuse(frame)
            if not found._serves(frame):
                self._refuse(frame)
            if len(self._of_frame) >= _FRAME_MODELS:
                self._of_frame.pop(next(iter(self._of_frame)))
            self._of_frame[key] = found
        return found

    def _frame(self, frame) -> list:
        """A frame as residues mod q."""
        frame = [operator.index(v) % self.dimension for v in frame]
        if len(frame) != len(self.port_rows):
            raise ValueError(f"the frame has {len(frame)} entries, but the model has {len(self.port_rows)} port "
                             "coordinates")
        return frame

    def _failed(self, frames: np.ndarray) -> np.ndarray:
        """Per row of residues mod q, the first of `_frame_checks` that the frame fails, or -1."""
        d = self.dimension
        failed = np.full(len(frames), -1, dtype=np.int64)
        for i, (row, *_) in enumerate(self._frame_checks):
            total = np.zeros(len(frames), dtype=np.int64)
            for c in np.flatnonzero(row).tolist():
                total = (total + frames[:, c] * row[c]) % d
            failed[(failed < 0) & (total != 0)] = i
        return failed

    def _serves(self, frame: list) -> bool:
        return self._failed(np.array([frame], dtype=np.int64))[0] < 0

    def _refuse(self, frame: list, other=None):
        """Raises the refusal of a frame that no model serves, or that only the model `other` serves."""
        _, gates, names, port = self._frame_checks[self._failed(np.array([frame], dtype=np.int64))[0]]
        raise MagicCircuitError(
            "FAULT_BETWEEN_MERGED_GATES",
            f"this model needs {names[0]} at instruction {gates[0]} and {names[1]} at instruction {gates[1]}, on "
            "the two sides of the input port, merged, and this input frame does not commute with their axis. "
            + ("Frames that commute with it are served." if other is None else
               "`for_frame(frame)` is a model that serves this frame. Its faults and coins can have other numbers, so "
               "use its own `law` and sampler for them."), gates=gates, noise_gates=(port,))

    def _law(self, F: dict, chain: dict) -> CosetLaw:
        if self.dimension == 2:
            return self._law_qubit(F, chain)
        law = self._law_formula(F, chain)
        if self.dimension == 3 and self.num_decisions and chain:
            law = self._exact_at_q3(law, F, chain)
        return law

    def _phase_tables(self) -> tuple:
        """Per target, the axes it does not commute with and img; and the noiseless raw references."""
        found = self.__dict__.get("_phases")
        if found is None:
            an = self.model.analysis
            per = {}
            ip, it, iv = an.img_ptr.tolist(), an.img_target.tolist(), an.img_value.tolist()
            for g in range(len(an.axis_sign)):
                for e in range(ip[g], ip[g + 1]):
                    per.setdefault(it[e], []).append((g, iv[e]))
            n_real = self.num_detectors + self.num_observables
            ref = [int(an.reference[t]) for t in range(n_real)] + [0] * self.num_decisions
            found = self.__dict__["_phases"] = (per, ref)
        return found

    def _exact_at_q3(self, law: CosetLaw, F: dict, chain: dict) -> CosetLaw:
        """
        The offset of the law at q = 3 solved from the exact phase of (24.9) (section 24.3).

        The law is uniform on a coset, so its offset is fixed by J . x = phi(J) on a basis of the
        annihilator of the coin space. In reduced form that basis is J = e_j - sum_p v_p[j] e_p over
        the coordinates j that are not pivots. For a detector or observable j every pivot p with
        v_p[j] != 0 is a detector or observable too, and section 8 already gives its offset. For a
        decision j we compute phi(J) = J . F + c_J - (lam/2) sum_g w_g s_g (b_g + T_g)^2 plus the
        ninth-root part -2 sum_g w_g h_g^3 / 3 (h_g = 2 s_g mod 3), whose sum is a multiple of 3 on
        the support, and move the offset on j by the difference. w_g is the weight of the axis
        (Proposition 16.1): +-1 for `T`, +-2 in `CS` and `CCZ`.
        """
        an = self.model.analysis
        d = 3
        lam = int(an.lam)
        n_real = self.num_detectors + self.num_observables
        per, ref = self._phase_tables()
        T = _expand(an, chain)
        pivots = {min(row): row for row in law.basis}
        offset = dict(law.offset)
        weight = an.axis_sign
        b = an.axis_phase
        c = an.target_phase
        for j in range(n_real, n_real + self.num_decisions):
            if j in pivots:
                continue
            J = {j: 1}
            for p, row in pivots.items():
                if row.get(j):
                    J[p] = (-row[j]) % d
            s: dict = {}
            phase = 0
            seen_x = 0
            for t, a in J.items():
                phase += a * (F.get(t, 0) + int(c[t]))
                seen_x += a * ((offset.get(t, 0) + ref[t]) % d)
                for g, v in per.get(t, ()):
                    s[g] = (s.get(g, 0) - a * v) % d
            ninth = 0
            for g, sg in s.items():
                if not sg:
                    continue
                w = int(weight[g])
                mu = (int(b[g]) + T.get(g, 0)) % d
                phase -= w * sg * mu * mu * lam * 2          # (lam / 2) = lam * 2 mod 3
                h = 2 * sg % 3
                ninth -= 2 * w * h ** 3
            ninth %= 9
            if ninth % 3:
                raise RuntimeError("a deterministic combination has a ninth-root phase that is not a cube root of unity")
            phase = (phase + ninth // 3) % d
            miss = (phase - seen_x) % d
            if miss:
                offset[j] = (offset.get(j, 0) + miss) % d
                if not offset[j]:
                    del offset[j]
        return CosetLaw(dict(sorted(offset.items())), law.basis)

    def _law_qubit(self, F: dict, chain: dict) -> CosetLaw:
        """At q = 2: the law of section 19 on every target, with the decisions' references and coins added."""
        an = self.model.analysis
        base = _law_chain(an, F, chain)
        n_real = self.num_detectors + self.num_observables
        if self._ties is not None:
            return self._law_tied(F, chain, base)
        offset = dict(base.offset)
        for k, r in enumerate(self.reference.tolist()):
            _add_row(offset, {n_real + k: r}, 1, 2)
        coins: dict = {}
        for k, row in enumerate(self.coin_rows):
            for c in row:
                _add_row(coins.setdefault(c, {}), {n_real + k: 1}, 1, 2)
        basis = _row_reduce(list(base.basis) + list(coins.values()), 2)
        for row in basis:
            pivot = min(row)
            if pivot in offset:
                _add_row(offset, row, -offset[pivot], 2)
        return CosetLaw(dict(sorted(offset.items())), [dict(sorted(row.items())) for row in basis])

    def _law_tied(self, F: dict, chain: dict, base: CosetLaw) -> CosetLaw:
        """
        At q = 2 with random decisions on T axes: the law `base` of the other targets, and the plan of the shot.

        A random decision is a constant plus free coins plus the shifts of other targets beyond F, so
        its entry in the offset and in each coin row is that sum of the entries of `base`.
        """
        ties = self._ties
        n_real = self.num_detectors + self.num_observables
        plan = ties.plan(ties.key(_terms(self.model.analysis, [chain])[0]))
        random = {n_real + k for k in ties.random}
        offset = {t for t in base.offset if t not in random}
        rows = [{t for t in row if t not in random} for row in base.basis]
        free: dict = {}
        beyond = offset ^ {t for t, v in F.items() if v % 2 and t not in random}
        for k in ties.random:
            t = n_real + k
            if (F.get(t, 0) + plan.constant[k] + sum(j in beyond for j in plan.shifts[k])) % 2:
                offset.add(t)
            for row in rows:
                if sum(j in row for j in plan.shifts[k]) % 2:
                    row.add(t)
            for c in plan.coins[k]:
                free.setdefault(c, set()).add(t)
        offset ^= {n_real + k for k, r in enumerate(self.reference.tolist()) if r and n_real + k not in random}
        point, basis = _magic_qubit._canonical_offset(offset, rows + list(free.values()))
        return CosetLaw({j: 1 for j in sorted(point)}, [dict(sorted(row.items())) for row in basis])

    def _law_formula(self, F: dict, chain: dict) -> CosetLaw:
        an = self.model.analysis
        d = self.dimension
        lam = int(an.lam)
        inv2 = (d + 1) // 2
        n_real = self.num_detectors + self.num_observables
        runs = _run_table(an)
        offset = dict(F)
        for k, r in enumerate(self.reference.tolist()):
            _add_row(offset, {n_real + k: r}, 1, d)
        coins: dict = {}
        for r, w, a in _terms(an, [chain])[0]:
            phase, img, kap = runs[r]
            scale = lam * w % d * a % d
            _add_row(offset, img, scale * ((a * inv2 + phase) % d), d)
            for k, y in kap.items():
                _add_row(coins.setdefault(k, {}), img, scale * y, d)
        for i, row in enumerate(self._chain_coin_rows):
            for k, y in row.items():
                _add_row(coins.setdefault(k, {}), {n_real + i: y}, 1, d)
        basis = _row_reduce(coins.values(), d)
        for row in basis:
            pivot = min(row)
            if pivot in offset:
                _add_row(offset, row, -offset[pivot], d)
        return CosetLaw(dict(sorted(offset.items())), [dict(sorted(row.items())) for row in basis])

    def compile_sampler(self, seed=None, dtype=np.int64) -> "DecisionSampler":
        """An exact sampler of this model, see `DecisionSampler`."""
        return DecisionSampler(self, seed=seed, dtype=dtype)


def _decision_rows(an, n_real: int, n_dec: int) -> tuple:
    """
    The coin rows zeta', the (D1) test and the references of the decisions (section 24.2 and 24.3).

    The sums over the axes run over the runs with a net sign that each decision sees, with the
    gauge rows kappa_g of `sdim.magic._net_run_kappas`, as in the determinism test.

    Returns:
        tuple: (coin_rows, forms, reference): zeta'_k as dicts, the quadratic form of (24.1) per decision as
            {(column, column): value}, which is empty for one that passes (D1), and r_k (q >= 5) or None (q = 3,
            where `_reference_q3` computes it).
    """
    d = int(an.dimension)
    lam = int(an.lam)
    inv2 = (d + 1) // 2
    ch = _chains_of(an)
    net_kappa = _net_run_kappas(d, ch, an.kappa_ptr, an.kappa_column, an.kappa_value, max(an.num_gauge_columns, 1))
    kp, kc, kv = (x.tolist() for x in net_kappa)
    run_w = ((ch.sign_prefix[ch.run_end] - ch.sign_prefix[ch.run_start]) % d).tolist()
    ip, it, iv = ch.img_ptr.tolist(), ch.img_tgt.tolist(), ch.img_val.tolist()
    phases = ch.run_phase.tolist()
    coin = [an.zeta(n_real + k) for k in range(n_dec)]
    quad = [{} for _ in range(n_dec)]
    ref = [int(an.target_phase[n_real + k]) % d for k in range(n_dec)]
    for n, r in enumerate(ch.net_runs.tolist()):
        kap = dict(zip(kc[kp[n]:kp[n + 1]], kv[kp[n]:kp[n + 1]]))
        w = run_w[r]
        b = phases[r]
        for e in range(ip[r], ip[r + 1]):
            j = it[e]
            if j < n_real:
                continue
            k = j - n_real
            s = (d - iv[e]) % d
            ws = w * s % d
            _add_row(coin[k], kap, -(lam * ws % d * b % d), d)
            ref[k] = (ref[k] - lam * ws % d * (b * b % d) % d * inv2) % d
            items = list(kap.items())
            for x, (c1, y1) in enumerate(items):
                for c2, y2 in items[x:]:
                    key = (c1, c2)
                    v = (quad[k].get(key, 0) + ws * (y1 * y2 % d)) % d
                    if v:
                        quad[k][key] = v
                    else:
                        quad[k].pop(key, None)
    return coin, quad, (np.array(ref, dtype=np.int64) if d > 3 else None)


def _is_in_span(row: dict, basis: list, d: int) -> bool:
    """Whether a row is in the span of the rows of `_row_reduce`."""
    row = dict(row)
    for vector in basis:
        pivot = min(vector)
        if row.get(pivot):
            _add_row(row, vector, -row[pivot], d)
    return not row


def _born_decisions(an, n_real: int, coin: list, forms: list, noise: bool) -> list:
    """
    The decisions of the combinations c with A_c != 0 whose characteristic function (24.7) can be nonzero (Theorem 24.6).

    With noise this asks for every set of faults, also for those that the noise of the circuit cannot give. Then c is one
    of them when zeta'_c is in the span of the rows kappa_g of the axes that c or some detector reads. Without
    noise zeta'_c has to be in the image of A_c.
    """
    d, n_dec = int(an.dimension), len(coin)
    if not any(forms):
        return []
    ptr, target, value = an.img_ptr.tolist(), an.img_target.tolist(), an.img_value.tolist()
    reads: list = [[] for _ in range(n_dec)]
    checked, kappa = set(), {}
    for g in range(len(ptr) - 1):
        for e in range(ptr[g], ptr[g + 1]):
            if target[e] < n_real:
                checked.add(g)
            else:
                reads[target[e] - n_real].append((g, value[e]))
            kappa[g] = None
    for g in kappa:
        kappa[g] = _true_kappa(an, g)
    # The combinations with zeta'_c in the span of all rows kappa.
    width = int(an.num_gauge_columns)
    rows = _row_reduce(kappa.values(), d)
    found = _row_reduce([*rows, *({**coin[k], width + k: 1} for k in range(n_dec))], d)
    kernel = [{t - width: y for t, y in row.items()} for row in found if min(row) >= width]

    def combined(c: dict, parts: list) -> dict:
        out: dict = {}
        for k, y in c.items():
            _add_row(out, parts[k], y, d)
        return out

    if not any(combined(c, forms) for c in kernel):
        return []
    if sum(d ** i for i in range(len(kernel))) > MAX_SEARCH:
        return sorted({k for c in kernel for k in c if forms[k]})
    fixed = _row_reduce([kappa[g] for g in checked], d)
    born: set = set()
    for n in range(len(kernel)):
        # One combination of each line, with the coefficient 1 on the first vector that it holds.
        for rest in itertools.product(range(d), repeat=len(kernel) - n - 1):
            c = combined(dict(enumerate((1, *rest))), kernel[n:])
            form = combined(c, forms)
            if not form:
                continue
            if noise:
                axes = combined(c, [dict(r) for r in reads])
                span = _row_reduce([*fixed, *(kappa[g] for g in axes)], d)
            else:
                image: dict = {}
                for (a, b), y in form.items():      # the entries of the symmetric matrix A_c with a before b
                    image.setdefault(a, {})[b] = y
                    image.setdefault(b, {})[a] = y
                span = _row_reduce(image.values(), d)
            if _is_in_span(combined(c, coin), span, d):
                born.update(k for k in c if forms[k])
    return sorted(born)


def _free_columns(forms: list, first: int, d: int) -> list:
    """
    The coins of the decisions that fail (D1), as rows over the columns `first` + k (Theorem 24.6).

    Row k holds the coefficients of A_k in a basis of the forms, so a combination of rows is 0 exactly when the same
    combination of forms is. Each basis form is named by the first decision that needs it, and row k reads the
    decisions up to k only.
    """
    taken: list = []
    rows: list = []
    for k, form in enumerate(forms):
        rest, row = dict(form), {}
        for i, pivot, vector in taken:
            if rest.get(pivot):
                row[first + i] = rest[pivot]
                _add_row(rest, vector, -rest[pivot], d)
        if rest:
            pivot = min(rest)
            inverse = pow(rest[pivot], -1, d)
            row[first + k] = rest[pivot]
            taken.append((k, pivot, {t: y * inverse % d for t, y in rest.items()}))
        rows.append(row)
    return rows


def _reference_q3(an, n_real: int, coin: list) -> np.ndarray:
    """
    The references of the decisions at q = 3 (section 24.3): a point r with J . r = r_J for every
    combination J of decisions that is deterministic without noise (zeta'_J = 0), r_J the value
    of section 7 of the note on the target O^J, whose sum mod 9 is a multiple of 3.
    """
    d = 3
    n_dec = len(coin)
    # The combinations with zeta'_J = 0: the kernel of the map J -> sum J_k zeta'_k, tracked by
    # eliminating the rows (zeta'_k | e_k). The decisions are numbered from the last one, so that
    # each kernel vector has its pivot on its last decision: a decision's reference then depends
    # on the decisions before it only (the prefix contract of section 24.5).
    width = max([max(r) + 1 for r in coin if r] + [0])
    rows = [{**coin[k], width + (n_dec - 1 - k): 1} for k in range(n_dec)]
    reduced = _row_reduce(rows, d)
    kernel = [{n_dec - 1 - (t - width): y for t, y in row.items()} for row in reduced if min(row) >= width]
    # Per axis entries on the decisions: s and the per-axis terms of section 7 at q = 3.
    sig = an.axis_sign.tolist()
    b = (np.asarray(an.axis_phase) % 3).tolist()
    entries = [[] for _ in range(n_dec)]
    ip, it, iv = an.img_ptr.tolist(), an.img_target.tolist(), an.img_value.tolist()
    for g in range(len(sig)):
        for e in range(ip[g], ip[g + 1]):
            if it[e] >= n_real:
                entries[it[e] - n_real].append((g, iv[e]))
    c = [int(an.target_phase[n_real + k]) % 3 for k in range(n_dec)]
    conditions = []
    for J in kernel:
        s_tot: dict = {}
        cj = 0
        for k, a in J.items():
            cj += a * c[k]
            for g, v in entries[k]:
                s_tot[g] = (s_tot.get(g, 0) - a * v) % 3
        plain = sum(sig[g] * s * (1 + b[g] * b[g]) for g, s in s_tot.items() if s)
        ninth = sum(sig[g] * (s ** 3 % 9) for g, s in s_tot.items() if s) % 9
        if ninth % 3:
            raise RuntimeError("a deterministic combination of decisions has a ninth-root phase that is not a cube "
                               "root of unity")
        conditions.append((J, (cj - plain - ninth // 3) % 3))
    # Solve J . r = r_J on the kernel basis, each J for its pivot, its last decision, in order.
    ref = np.zeros(n_dec, dtype=np.int64)
    for J, value in sorted(conditions, key=lambda item: max(item[0])):
        pivot = max(J)
        rest = sum(y * int(ref[k]) for k, y in J.items() if k != pivot)
        ref[pivot] = (value - rest) * pow(J[pivot], -1, 3) % 3
    return ref


def decision_model(circuit: Circuit, decisions=None, *, merge: bool = True, compress: bool = True) -> DecisionModel:
    """
    Builds the joint model of the detectors, observables and decisions of a noisy Clifford+T circuit.

    Args:
        circuit (Circuit): The circuit, at an odd prime dimension. `DECISION` instructions in it
            (with expr=) are decisions, in circuit order.
        decisions (optional): More decisions, after those of the circuit: record indices
            (negative ones count back from the end) or record expressions such as "rec[-1]" or
            "rec[2] + 2*rec[5]".
        merge (bool): As for `sdim.magic.model`. Defaults to True.
        compress (bool): Restrict the gauge rows to a column basis (section 5.5 of `MAGIC.md`).
            The law is the same either way. With False every gauge event is a column, which a
            sampler of a noiseless circuit needs for the prefix contract of section 24.5.

    Returns:
        DecisionModel: The model.

    Raises:
        MagicCircuitError: The refusals of `sdim.magic.model`, and `BORN_DECISION` (at q = 2
            `QUBIT_ROTATED_DECISION`) for decisions whose law is not uniform on a coset for some set of
            faults. It has no closed form over F_q (section 24.4 of `MAGIC.md`). The message names the
            decisions. `sdim.port` and `sdim.attempts` draw them all the same.
        ValueError: If a decision expression refers to a record that does not exist.
    """
    circuit = one_added_up(circuit)
    with _gc_paused():
        return _decision_model(circuit, decisions, merge, (), compress)


def _decision_model(circuit: Circuit, decisions, merge: bool, ports: tuple = (), compress: bool = True,
                    frame: list | None = None) -> DecisionModel:
    """
    `decision_model`, with the `N1` gates `ports` as input ports for a frame (section 24.8).

    Gates merge across a port only where the axes need it, since each such merge refuses frames.
    Two gates that stay apart keep an axis, and a random decision can then read it where the circuit
    without ports has no axis. So a refused decision is tried again with the gates merged whose axes
    it reads, and at last with every gate. With a `frame`, gates merge across a port only where this frame
    commutes with their axis, so the model serves it.
    """
    # Read once: an iterator would be empty at the second try.
    decisions = None if decisions is None else tuple(decisions)
    if ports and circuit.dimension == 2:
        # A model whose random decisions read no T axis comes first, as merges across the ports give it.
        # Only a circuit without one takes the ties of section 24.9.
        try:
            return _try_merges(circuit, decisions, merge, ports, compress, frame, False)
        except MagicCircuitError as error:
            if error.code != "QUBIT_ROTATED_DECISION":
                raise
    return _try_merges(circuit, decisions, merge, ports, compress, frame, True)


def _try_merges(circuit, decisions, merge, ports, compress, frame, tied) -> DecisionModel:
    """The merges of `_decision_model`, tried in turn. With `tied` False every random decision on a T axis is refused."""
    refused, across = None, frozenset()
    everything = frozenset(range(len(circuit.operations))) if ports else across
    for attempt in range(5):
        try:
            model = _build_decision_model(circuit, decisions, merge, ports, compress, across, frame, tied)
            if ports:
                model._source = circuit, decisions, merge, ports, compress
            return model
        except MagicCircuitError as error:
            if refused is None:
                if not ports or error.code not in ("QUBIT_ROTATED_DECISION", "BORN_DECISION"):
                    raise
                refused = error
            if across == everything:
                break
            more = across.union(error.gates)
            across = everything if more == across or attempt == 3 else more
    raise refused


def _build_decision_model(circuit, decisions, merge, ports, compress, across, frame, tied=True) -> DecisionModel:
    if not isinstance(circuit, Circuit):
        raise TypeError(f"decision_model takes an sdim Circuit, not {type(circuit).__name__}")
    plain, exprs = _decision_expressions(circuit, decisions)
    copy = _with_targets(plain, exprs)
    # A frame puts a Pauli on a port, so gates merge across one only if the axes do not commute
    # otherwise (or for the gates `across`), and each such merge refuses the frames that do not
    # commute with its axis.
    held = {id(op): i for i, op in enumerate(ports)}
    port_at = {i: held[id(op)] for i, op in enumerate(copy.operations) if id(op) in held} if held else {}
    at_port = None if frame is None else {(i, kind): frame[kind * len(ports) + p] for i, p in port_at.items()
                                          for kind in (0, 1) if frame[kind * len(ports) + p]}
    an, faults = _analyze(copy, compress, check=False, noise=True, fires=frozenset(port_at),
                          across=across, frame=at_port)
    frame_checks = _frame_checks(an, port_at)
    port_rows = _port_rows(copy, an, faults, ports)
    n_dec = len(exprs)
    n_all = an.num_targets
    n_real = n_all - n_dec
    n_det = an.num_detectors
    d = int(an.dimension)
    # The determinism test on the detectors and observables, as `sdim.magic` runs it.
    ch = an.__dict__["_chain_form"]
    n_cols = max(an.num_gauge_columns, 1)
    random = _random_targets(an)
    bad = np.flatnonzero(random[:n_real]).tolist()
    if bad:
        names = [_target_name(j, n_det) for j in bad]
        raise MagicCircuitError(
            "NONDETERMINISTIC_DETECTOR",
            "These detectors / observables are random without noise, so the circuit has no extended detector "
            f"error model: {', '.join(names[:20])}" + (" ..." if len(names) > 20 else "")
            + ". Declare a random record as a decision instead.", targets=tuple(names))
    if d == 2:
        dm = _qubit_decision_model(plain, exprs, an, faults, merge, n_det, n_real, n_dec, port_rows, tied)
        dm._frame_checks = frame_checks
        return dm
    coin, forms, ref = _decision_rows(an, n_real, n_dec)
    born = _born_decisions(an, n_real, coin, forms, bool(port_rows) or len(faults[1]) > 1)
    if born:
        names = [f"C{k}" for k in born]
        raise MagicCircuitError(
            "BORN_DECISION",
            "These decisions read a T-rotated axis with a law that is not uniform on a coset: "
            f"{', '.join(names[:20])}" + (" ..." if len(names) > 20 else "")
            + f". At q = {d} their Born probabilities are exponential sums of a cubic phase, which have no closed "
            "form over F_q, so sdim refuses them rather than loop over residues (section 24.4 of MAGIC.md). "
            "Undo the rotation before the measurement, or measure a Pauli that commutes with the T axes.",
            targets=tuple(names))
    if any(forms):
        coin = [{**row, **more} for row, more in zip(coin, _free_columns(forms, int(an.num_gauge_columns), d))]
    if ref is None:
        ref = _reference_q3(an, n_real, coin)
    chain_coin = _to_chain_coordinates(coin, _restart_rows(an), d)
    model = _build_model(an, faults, merge)
    dm = DecisionModel(model, n_det, n_real - n_det, n_dec, coin, chain_coin, ref, exprs)
    dm.port_rows = port_rows
    dm._frame_checks = frame_checks
    return dm


def _random_targets(an) -> np.ndarray:
    """The targets that fail the determinism test of `sdim.magic` (section 7, or 19.6 at q = 2)."""
    d = int(an.dimension)
    ch = an.__dict__["_chain_form"]
    n_cols = max(an.num_gauge_columns, 1)
    net = _net_run_kappas(d, ch, an.kappa_ptr, an.kappa_column, an.kappa_value, n_cols)
    if d == 2:
        random, _ = _magic_qubit.determinism(an.num_targets, an.axis_sign, an.axis_phase, an.target_phase, an.img_ptr,
                                             an.img_target, an.zeta_ptr, an.zeta_column, ch, net, n_cols)
        return random
    random, _ = _determinism(d, int(an.lam), an.num_targets, n_cols, an.axis_sign, an.axis_phase, an.target_phase,
                             an.img_ptr, an.img_target, an.img_value, an.zeta_ptr, an.zeta_column, an.zeta_value, ch,
                             net)
    return random


def _qubit_decision_model(plain, exprs, an, faults, merge, n_det, n_real, n_dec, port_rows, tied) -> DecisionModel:
    """
    Decisions at q = 2 (section 24.9 of `MAGIC.md`).

    A decision that is deterministic without noise (the test of section 19.6, T axes included) is
    an ordinary target of the law of section 19.5, with its noiseless value as its reference. A
    random decision that sees no T axis is a Clifford record: no rotation term reaches it, so its
    raw value is r_k + zeta_k . u + F_k, with zeta_k its gauge row mod 2. When its gauge columns
    are not in the row kappa' of a run that can be a term, its coins are independent of those of
    the terms, and the joint law is the law of section 19.5 with the decisions' coins added. The
    references of the random decisions are solved as at q = 3: section 19.6 gives the value of each
    combination of them with no coin, read as one more observable of a second sweep. Random
    decisions that see a T axis, or share a gauge column with a term, go to `_tied_decision_model`,
    or are refused with `tied` False.
    """
    d = 2
    random = _random_targets(an)[n_real:n_real + n_dec]
    seen = {int(t) - n_real for t in an.img_target.tolist() if t >= n_real}
    rotated = [k for k in range(n_dec) if random[k] and k in seen]
    coin = [{c: 1 for c, v in an.zeta(n_real + k).items() if v % 2} if random[k] else {} for k in range(n_dec)]
    live_cols = set(_chains_of(an).kap_col.tolist())
    shared = [k for k in range(n_dec) if live_cols.intersection(coin[k])]
    if (rotated or shared) and not tied:
        ch = _chains_of(an)
        entries = np.flatnonzero(np.isin(ch.kap_col, sorted({c for k in shared for c in coin[k]})))
        runs = np.unique(np.searchsorted(ch.kap_ptr, entries, side="right") - 1).tolist()
        axes = [g for r in runs for g in ch.order[ch.run_start[r]:ch.run_end[r]].tolist()]
        raise _rotated(an, rotated or shared, _seen_axes(an, n_real, rotated) if rotated else axes)
    if rotated or shared:
        return _tied_decision_model(exprs, an, faults, merge, n_det, n_real, n_dec, port_rows, random)
    ref = np.zeros(n_dec, dtype=np.int64)
    for k in range(n_dec):
        if not random[k]:
            ref[k] = int(an.reference[n_real + k]) % 2
    # The combinations of random decisions with no coin, each pivoting on its last decision.
    rand = [k for k in range(n_dec) if random[k]]
    width = max([max(r) + 1 for r in coin if r] + [0])
    rows = [{**coin[k], width + (n_dec - 1 - k): 1} for k in rand]
    kernel = [{n_dec - 1 - (t - width): y for t, y in row.items()} for row in _row_reduce(rows, d)
              if min(row) >= width]
    if kernel:
        combos = [" + ".join(f"({exprs[k]})" for k in sorted(J)) for J in kernel]
        extra = _with_targets(plain, exprs + combos)
        an2 = _analyze(extra, True, check=False)
        values = an2.reference[n_real + n_dec:].tolist()
        for J, value in sorted(zip(kernel, values), key=lambda item: max(item[0])):
            pivot = max(J)
            rest = sum(int(ref[k]) for k in J if k != pivot)
            ref[pivot] = (int(value) - rest) % 2
    model = _build_model(an, faults, merge)
    dm = DecisionModel(model, n_det, n_real - n_det, n_dec, coin, coin, ref, exprs)
    dm.port_rows = port_rows
    return dm


def _tied_decision_model(exprs, an, faults, merge, n_det, n_real, n_dec, port_rows, random) -> DecisionModel:
    """Random decisions at q = 2 that read a T axis or share a gauge column with one (section 24.9)."""
    chosen = [k for k in range(n_dec) if random[k]]
    ties, born = _magic_qubit_decisions.find_ties(an, n_real, chosen, an.reference,
                                                    bool(port_rows) or len(faults[1]) > 1)
    if born:
        raise _rotated(an, born, _seen_axes(an, n_real, born))
    constant = ties.plan(()).constant
    ref = np.array([constant[k] if random[k] else int(an.reference[n_real + k]) % 2 for k in range(n_dec)],
                   dtype=np.int64)
    rows = [ties.coin_rows[k] if random[k] else {} for k in range(n_dec)]
    dm = DecisionModel(_build_model(an, faults, merge), n_det, n_real - n_det, n_dec, rows, rows, ref, exprs)
    dm.classes = ["coin" if random[k] else "deterministic" for k in range(n_dec)]
    dm.port_rows = port_rows
    dm._ties = ties
    return dm


def _seen_axes(an, n_real: int, decisions: list) -> list:
    """The axes that these decisions do not commute with."""
    entries = np.flatnonzero(np.isin(an.img_target, np.array(decisions) + n_real))
    return (np.searchsorted(an.img_ptr, entries, side="right") - 1).tolist()


def _rotated(an, decisions: list, axes: list) -> MagicCircuitError:
    """The refusal of random decisions on T axes at q = 2."""
    names = [f"C{k}" for k in decisions]
    return MagicCircuitError(
        "QUBIT_ROTATED_DECISION",
        f"These random decisions read a T axis at q = 2 and their law is not uniform on a coset: {', '.join(names[:20])}"
        + (" ..." if len(names) > 20 else "") + ". xtim calls such a decision BORN. sdim samples the random decisions "
        "that are plain coins under every fault, alone and together with the detectors (section 24.9 of MAGIC.md).",
        targets=tuple(names), gates=_gates_of(an, axes))


def _gates_of(an, axes) -> tuple:
    """The instruction indices of the gates of some axes."""
    return tuple(sorted({int(an.axis_instruction[g]) for g in axes}))


def _frame_checks(an, port_at: dict) -> list:
    """
    The conditions of the merges across the ports, as (row, instructions of the two gates, their
    names, instruction of a port between them). A frame passes when row . frame = 0 mod q, in the
    layout of `_port_rows`. `port_at` gives the number of the port at each port instruction.
    """
    report = getattr(an._sweep, "merge_report", None)
    out = []
    for gates, names, entries in report.port_checks if report is not None else ():
        row = np.zeros(2 * len(port_at), dtype=np.int64)
        for (instruction, kind), v in entries.items():
            row[kind * len(port_at) + port_at[instruction]] = v
        out.append((row, gates, names, min(instruction for instruction, _ in entries)))
    return out


def _port_rows(copy: Circuit, an, faults, ports) -> list:
    """
    The unit rows (f, chain row of tau) of the X and Z faults right after each port gate.

    `ports` holds the instruction objects of the port gates (zero-probability `N1` gates of one
    qudit each), in order. The rows are the X faults of all ports, then their Z faults, which
    is the layout of xtim's `input_pauli`.
    """
    if not ports:
        return []
    noise, row_ptr, row_tgt, row_val, _ = faults
    n_all = an.num_targets
    where = {id(op): i for i, op in enumerate(copy.operations)}
    probe_instr = noise.instruction[noise.probe_gate].tolist()
    kinds = noise.probe_kind.tolist()
    found = {}
    for r, (ins, kind) in enumerate(zip(probe_instr, kinds)):
        found[(ins, kind)] = r
    out = []
    # xtim's input_pauli layout: the X parts of all port qudits, then their Z parts.
    for kind in (0, 1):
        for op in ports:
            ins = where[id(op)]
            r = found[(ins, kind)]
            F, chain = {}, {}
            for e in range(int(row_ptr[r]), int(row_ptr[r + 1])):
                t, v = int(row_tgt[e]), int(row_val[e])
                if t < n_all:
                    F[t] = v
                else:
                    chain[t - n_all] = v
            out.append((F, chain))
    return out


# ------------------------------------------------------------------------------------------- sampling
def _mirror_dem(model) -> tuple:
    """
    A `DetectorErrorModel` whose mechanisms are those of `model`, one generator per row of the
    fault table, for its walk and its fired lists. Each generator also holds the entry 1 on a
    sink observable after the real targets, so that no generator is empty and dropped. Its
    values are discarded.
    """
    an = model.analysis
    d = int(an.dimension)
    n_det = an.num_detectors
    sink = an.num_targets
    mechanisms = []
    for m in range(model.num_mechanisms):
        gens = []
        for r in model.rows(m):
            g = model.f(r)
            g[sink] = 1
            gens.append(g)
        mechanisms.append(ErrorMechanism(float(model.probability[m]), gens, "", model.table(m)))
    dem = DetectorErrorModel(d, n_det, an.num_targets - n_det + 1, mechanisms)
    return dem


@_kernel(nogil=True)
def _expand_fired(offsets, mech, coef_off, coefs, gen_ptr, table_of, tab_ptr, tab_coef, tab_cols):
    """
    The rows of the fault table and their coefficients of every shot from the fired lists of the
    mirror model: a subgroup mechanism gives its rows with its drawn coefficients, a table
    mechanism the rows of its coordinates with the coefficients of the drawn table row.
    """
    shots = offsets.shape[0] - 1
    count = 0
    for i in range(mech.shape[0]):
        m = mech[i]
        count += gen_ptr[m + 1] - gen_ptr[m]
    ptr = np.zeros(shots + 1, dtype=np.int64)
    rows = np.empty(count, dtype=np.int64)
    vals = np.empty(count, dtype=np.int64)
    n = 0
    for s in range(shots):
        for i in range(offsets[s], offsets[s + 1]):
            m = mech[i]
            t = table_of[m]
            a = gen_ptr[m]
            b = gen_ptr[m + 1]
            if t < 0:
                for j in range(b - a):
                    rows[n] = a + j
                    vals[n] = coefs[coef_off[i] + j]
                    n += 1
            else:
                k = coefs[coef_off[i]]
                base = tab_ptr[t] + k * tab_cols[t]
                for j in range(b - a):
                    rows[n] = a + j
                    vals[n] = tab_coef[base + j]
                    n += 1
        ptr[s + 1] = n
    return ptr, rows[:n], vals[:n]


@_kernel(nogil=True)
def _merge_frames(hyp_ptr, hyp_row, hyp_coef, frame, base):
    """The hypothesis lists of every shot with the rows base + i and coefficients frame[s, i] added."""
    shots = hyp_ptr.shape[0] - 1
    m = frame.shape[1]
    count = hyp_row.shape[0]
    for s in range(shots):
        for i in range(m):
            if frame[s, i] != 0:
                count += 1
    ptr = np.zeros(shots + 1, dtype=np.int64)
    rows = np.empty(count, dtype=np.int64)
    vals = np.empty(count, dtype=np.int64)
    n = 0
    for s in range(shots):
        for e in range(hyp_ptr[s], hyp_ptr[s + 1]):
            rows[n] = hyp_row[e]
            vals[n] = hyp_coef[e]
            n += 1
        for i in range(m):
            if frame[s, i] != 0:
                rows[n] = base + i
                vals[n] = frame[s, i]
                n += 1
        ptr[s + 1] = n
    return ptr, rows, vals


@_kernel(nogil=True)
def _coin(key, shot, column, d):
    """A coin uniform on Z_q for (key, shot, column): SplitMix64 of a counter, with rejection."""
    du = np.uint64(d)
    limit = np.uint64(0xFFFFFFFFFFFFFFFF) - (np.uint64(0xFFFFFFFFFFFFFFFF) % du)
    x = key ^ (np.uint64(shot) * np.uint64(0x9E3779B97F4A7C15)) ^ (column * np.uint64(0xD1B54A32D192ED03))
    while True:
        x += np.uint64(0x9E3779B97F4A7C15)
        z = x
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        if z < limit:
            return np.int64(z % du)


@_kernel(nogil=True)
def _add_rotations(det, obs, first_shot, key, d, lam, inv2, n_obs, term_ptr, term_run, term_w, term_a, run_phase,
                   img_ptr, img_tgt, img_val, kap_ptr, kap_col, kap_val, dec_cols, dec_ptr, dec_tgt, dec_val,
                   n_cols, col_key, reference):
    """
    Adds the terms of (15.3), the coins of the decisions and their references to every shot.

    det and obs hold F: the detectors, then the observables followed by the decisions (and
    possibly more columns, which are left alone). Target t is det[:, t] below det.shape[1] and
    obs[:, t - det.shape[1]] above. The coin u_k of gauge column k is
    `_coin(key, shot, col_key[k])`, col_key[k] naming the gauge event of the column (its
    instruction, qudit and kind), so a column that a term and a decision both read has one value
    in the shot, and a column has the same coin in two circuits that share the event. Decision i
    adds sum over dec_cols k of u_k times its entry in the row dec_ptr[k]:dec_ptr[k + 1], and its
    reference.

    At q = 2 a term rotates by S_Q(eta) with eta = -W mod 4 (Theorem 19.1, as in
    `sdim._magic_qubit._offset_and_coins`): eta = 2 flips img and reads no coin, and an odd
    eta = 1 + 2 h adds h + b + kappa' . u times img. The terms then include those of
    `sdim._magic_qubit.flip_terms`.
    """
    shots = det.shape[0]
    nd = det.shape[1]
    uval = np.zeros(max(n_cols, 1), dtype=np.int64)
    ustamp = np.full(max(n_cols, 1), -1, dtype=np.int64)
    n_dec = reference.shape[0]
    for s in range(shots):
        shot = first_shot + s
        for i in range(term_ptr[s], term_ptr[s + 1]):
            r = term_run[i]
            tg = term_a[i]
            eta = (-term_w[i]) & 3
            if d == 2 and eta & 1 == 0:
                c = eta >> 1
            else:
                acc = (eta >> 1 if d == 2 else (tg * inv2) % d) + run_phase[r]
                for e in range(kap_ptr[r], kap_ptr[r + 1]):
                    k = kap_col[e]
                    if ustamp[k] != shot:
                        ustamp[k] = shot
                        uval[k] = _coin(key, shot, col_key[k], d)
                    acc = (acc + (kap_val[e] * uval[k]) % d) % d
                c = acc % d if d == 2 else (((((lam * term_w[i]) % d) * tg) % d) * acc) % d
            if c == 0:
                continue
            for e in range(img_ptr[r], img_ptr[r + 1]):
                t = img_tgt[e]
                inc = (c * img_val[e]) % d
                if t < nd:
                    det[s, t] = (np.int64(det[s, t]) + inc) % d
                else:
                    obs[s, t - nd] = (np.int64(obs[s, t - nd]) + inc) % d
        for x in range(dec_cols.shape[0]):
            k = dec_cols[x]
            if ustamp[k] != shot:
                ustamp[k] = shot
                uval[k] = _coin(key, shot, col_key[k], d)
            u = uval[k]
            if u == 0:
                continue
            for e in range(dec_ptr[x], dec_ptr[x + 1]):
                t = n_obs + dec_tgt[e]
                obs[s, t] = (np.int64(obs[s, t]) + (u * dec_val[e]) % d) % d
        for i in range(n_dec):
            if reference[i]:
                obs[s, n_obs + i] = (np.int64(obs[s, n_obs + i]) + reference[i]) % d


def _coin_columns(rows: dict, n_dec: int) -> tuple:
    """The gauge columns of {decision: columns} as CSR rows over all decisions (empty for the others)."""
    ptr, col = [0], []
    for k in range(n_dec):
        col.extend(rows.get(k, ()))
        ptr.append(len(col))
    return np.array(ptr, dtype=np.int64), np.array(col, dtype=np.int64)


@_kernel(nogil=True)
def _free_coins(out, first_shot, key, ptr, col, col_key):
    """
    One bit per (shot, decision): the sum of the coins of the decision's gauge columns, or, for a
    decision without columns, a coin of its own under the key 2^63 + k, which names no gauge event.
    """
    for s in range(out.shape[0]):
        shot = first_shot + s
        for k in range(out.shape[1]):
            if ptr[k] == ptr[k + 1]:
                out[s, k] = _coin(key, shot, np.uint64(1 << 63) + np.uint64(k), 2)
                continue
            v = 0
            for e in range(ptr[k], ptr[k + 1]):
                v ^= _coin(key, shot, col_key[col[e]], 2)
            out[s, k] = v


@_kernel(nogil=True)
def _shot_coins(first_shot, key, d, term_ptr, term_run, kap_ptr, kap_col, pre_ptr, pre_col, pre_val, dec_cols,
                col_key, n_cols):
    """
    The coins of every shot, in the order `_add_rotations` reads them: the columns of the terms' rows
    kappa' (or, given pre_ptr, the coins another sampler drew for them), then the decisions' columns
    not read yet. Returns (offsets, column, value) of a `MagicCoins`.
    """
    shots = term_ptr.shape[0] - 1
    stamp = np.full(max(n_cols, 1), -1, dtype=np.int64)
    cap = 16 + pre_col.shape[0] + shots * dec_cols.shape[0]
    for s in range(shots):
        for i in range(term_ptr[s], term_ptr[s + 1]):
            r = term_run[i]
            cap += kap_ptr[r + 1] - kap_ptr[r]
    offsets = np.zeros(shots + 1, dtype=np.int64)
    column = np.empty(cap, dtype=np.int64)
    value = np.empty(cap, dtype=np.int64)
    n = 0
    for s in range(shots):
        shot = first_shot + s
        if pre_ptr.shape[0] > 0:
            for e in range(pre_ptr[s], pre_ptr[s + 1]):
                k = pre_col[e]
                stamp[k] = shot
                column[n] = k
                value[n] = pre_val[e]
                n += 1
        for i in range(term_ptr[s], term_ptr[s + 1]):
            r = term_run[i]
            for e in range(kap_ptr[r], kap_ptr[r + 1]):
                k = kap_col[e]
                if stamp[k] != shot:
                    stamp[k] = shot
                    column[n] = k
                    value[n] = _coin(key, shot, col_key[k], d)
                    n += 1
        for x in range(dec_cols.shape[0]):
            k = dec_cols[x]
            if stamp[k] != shot:
                stamp[k] = shot
                column[n] = k
                value[n] = _coin(key, shot, col_key[k], d)
                n += 1
        offsets[s + 1] = n
    return offsets, column[:n], value[:n]


@_kernel(nogil=True)
def _add_frame_shifts(det, obs, frame, dense, d):
    """Adds sum_i frame[s, i] f_i to the targets of every shot, f_i the rows f of the port faults (dense)."""
    nd = det.shape[1]
    for s in range(det.shape[0]):
        for i in range(frame.shape[1]):
            a = frame[s, i]
            if a == 0:
                continue
            for t in range(dense.shape[1]):
                v = dense[i, t]
                if v == 0:
                    continue
                inc = (a * v) % d
                if t < nd:
                    det[s, t] = (np.int64(det[s, t]) + inc) % d
                else:
                    obs[s, t - nd] = (np.int64(obs[s, t - nd]) + inc) % d


def _read_frame(input_frame, shots: int, width: int, d: int):
    """A frame as residues mod d in int64, or None if it is zero."""
    frame = np.asarray(input_frame)
    if frame.ndim != 2 or frame.shape != (shots, width) or not np.issubdtype(frame.dtype, np.integer):
        raise ValueError(f"input_frame must be an integer array of shape ({shots}, {width}), not "
                         f"{frame.shape} of {frame.dtype}")
    # The dimension may not fit the frame's dtype (int8 at q = 131), so the residues are taken in 64 bits.
    wide = np.uint64 if frame.dtype.kind == "u" else np.int64
    frame = np.ascontiguousarray(frame.astype(wide) % wide(d), dtype=np.int64)
    return frame if frame.any() else None


def _group_rows(rows):
    """Indices of first appearances and the group of each row of a rectangular integer array."""
    # Comparing the structured rows of np.unique(axis=0) can turn an interrupt into a TypeError.
    # Each row has a fixed number of bytes. Only equality matters: callers visit groups in order of first use.
    width = rows.shape[1] * rows.itemsize
    keys = np.ascontiguousarray(rows).view(f"V{width}").ravel() if width else np.zeros(len(rows), dtype=np.uint8)
    _, first, group = np.unique(keys, return_index=True, return_inverse=True)
    return first, group.reshape(-1)


class DecisionSampler:
    """
    Draws detectors, observables and decisions of a noisy Clifford+T circuit, exactly.

    Made by `compile_decision_sampler` or `DecisionModel.compile_sampler`. A shot is drawn as
    follows (Theorem 24.1 of `MAGIC.md`):

    1. The faults come from the compiled sampler of `sdim.dem` on a model with the
       mechanisms of the fault table, which gives F and the fired rows.
    2. The fired rows give the chain totals and the terms (run, W, A) of section 15.3, by the
       kernel that `sdim.magic`'s law and correction use.
    3. Each gauge column that a term or a decision reads gets a coin u_k uniform on Z_q, a pure
       function of (seed, shot index, column), and the shot adds
       lam W A (A / 2 + b + kappa' . u) img for every term and r + w . u to the decisions, w the
       coin rows zeta' in the coordinates of section 15.4.

    Detectors and observables are shifts from their noiseless values. Decisions are raw values.
    A seed gives the same rows however the shots are split between calls and whatever the
    number of threads. The streams are not those of `MagicSampler`: the laws are the same.

    Calls from several threads take turns: each gets its own rows, and together they are the rows
    that one thread would draw. A call that raises leaves the stream where it was, or, if an
    interrupt (Ctrl-C) comes just as it returns, skips the call's rows. A signal handler or
    finalizer that calls `sample` while this thread is inside one gets a RuntimeError.

    When no gauge column that a decision reads is in the row kappa' of a run that can be a term,
    the decisions' coins are independent of the terms' coins. The sampler then draws the
    detectors, observables and the terms of the decisions with `MagicSampler` (and its native
    walk) and adds the decisions' coins and references after, which is the same law.

    Cost per shot: the faults, the entries of the fired rows, the terms with their
    rows kappa' and img, and the entries of the decisions' coin rows. Nothing depends on q.
    """

    def __init__(self, model: DecisionModel, seed=None, dtype=np.int64):
        self._model = model
        self._dimension = model.dimension
        self._dtype = _sample_dtype(dtype, self._dimension)
        # Spawn from a snapshot, including any children already drawn by the caller.
        seq = np.random.SeedSequence(**_kept_seed(seed).state)
        walk_seed, coin_seed = seq.spawn(2)
        self._seq = seq
        self._others = []  # the samplers of the frames that the model does not serve
        self._engine = None  # the sampler of the frames that no model serves, and what `_look_up` keeps
        self._axes, self._unserved = None, {}
        self._key = np.uint64(int(coin_seed.generate_state(1, dtype=np.uint64)[0]))
        mm = model.model
        an = mm.analysis
        self._n_real = model.num_detectors + model.num_observables
        self._n_all = model.num_targets
        self._has_mechanisms = mm.num_mechanisms > 0
        self._walk_seed = walk_seed
        tables = mm.tables
        self._gen_ptr = np.ascontiguousarray(mm.generator_ptr, dtype=np.int64)
        self._table_of = np.ascontiguousarray(mm.table_index, dtype=np.int64)
        sizes = [t.coefficients.size for t in tables]
        self._tab_ptr = np.zeros(len(tables) + 1, dtype=np.int64)
        np.cumsum(sizes, out=self._tab_ptr[1:])
        self._tab_coef = (np.concatenate([t.coefficients.reshape(-1) % self._dimension for t in tables])
                          if tables else np.zeros(0, dtype=np.int64)).astype(np.int64)
        self._tab_cols = np.array([t.num_coords for t in tables] or [0], dtype=np.int64)
        ch = _chains_of(an)
        self._chain = ch
        row_ptr, row_tgt, row_val = _chain_rows(mm)[:3]
        self._n_ports = len(model.port_rows)
        if self._n_ports:
            # The port rows after the rows of the fault table, chain entries on positions.
            n_all_targets = an.num_targets
            ptr, tgt, val = list(row_ptr.tolist()), list(row_tgt.tolist()), list(row_val.tolist())
            dense = np.zeros((self._n_ports, n_all_targets), dtype=np.int64)
            for i, (f, chain) in enumerate(model.port_rows):
                for t, v in sorted(f.items()):
                    tgt.append(t)
                    val.append(v)
                    dense[i, t] = v
                for g, v in sorted(chain.items(), key=lambda kv: int(ch.position[kv[0]])):
                    tgt.append(n_all_targets + int(ch.position[g]))
                    val.append(v)
                ptr.append(len(tgt))
            row_ptr, row_tgt, row_val = (np.array(x, dtype=np.int64) for x in (ptr, tgt, val))
            self._port_f = dense
        self._port_base = mm.num_rows
        self._rows = (row_ptr, row_tgt, row_val)
        # Without a fault or a frame that can fire, no term is ever drawn, and the coins of the
        # decisions can be read in the gauge columns of section 5.5 (zeta') rather than in the
        # coordinates of the chain form (whose restarts depend on later gates).
        noiseless = not self._has_mechanisms or not (np.asarray(mm.probability) > 0).any()
        noiseless = noiseless and not model.port_rows
        dec_rows = model.coin_rows if noiseless else model._chain_coin_rows
        cols = sorted({k for row in dec_rows for k in row})
        ptr, tgt, val = [0], [], []
        for k in cols:
            for i, row in enumerate(dec_rows):
                if k in row:
                    tgt.append(i)
                    val.append(row[k])
            ptr.append(len(tgt))
        self._dec = (np.array(cols, dtype=np.int64), np.array(ptr, dtype=np.int64), np.array(tgt, dtype=np.int64),
                     np.array(val, dtype=np.int64))
        self._n_cols = int(an.num_gauge_columns)
        kinds = np.asarray(an.gauge_kind, dtype=np.int64)
        self._col_key = ((np.asarray(an.gauge_instruction, dtype=np.int64) + 1) * (1 << 34)
                         + np.asarray(an.gauge_qudit, dtype=np.int64) * 4 + kinds).astype(np.uint64)
        extra = [k for k in cols if k >= self._n_cols]
        if extra:
            # A column of `_free_columns` is named by its decision, and no gauge event has such a key.
            more = extra[-1] + 1 - self._n_cols
            self._col_key = np.concatenate((self._col_key, np.arange(more, dtype=np.uint64) + np.uint64(1 << 63)))
            self._n_cols += more
        if not len(self._col_key):
            self._col_key = np.zeros(1, dtype=np.uint64)
        self._lam = int(an.lam)
        self._shot = 0
        self._lock = threading.RLock()
        self._reference = np.ascontiguousarray(model.reference % self._dimension, dtype=np.int64)
        # The split path: when no column that a decision reads is a column of a live run's row
        # kappa', the coins of the decisions are independent of those of the terms, and the
        # detectors, observables and the img terms of the decisions come from `MagicSampler`
        # (with its native walk), the decisions' coins being added after.
        live_cols = set(ch.kap_col.tolist())
        # At q = 3 a shot with a term can need the offset correction of section 24.3, which reads
        # the shot's chain totals, so the decisions there always take the general path.
        self._q3_fix = self._dimension == 3 and model.num_decisions > 0
        self._split = not self._n_ports and not live_cols.intersection(cols) and not self._q3_fix
        self._ties = model._ties
        if self._ties is not None:
            self._split = False
            self._start_ties(noiseless)
        self._q3_cache: dict = {}
        if self._split:
            self._magic = MagicSampler(mm, seed=walk_seed, dtype=self._dtype)
        elif self._has_mechanisms:
            self._walk = _mirror_dem(mm).compile_sampler(seed=walk_seed, dtype=self._dtype)

    def __reduce_ex__(self, protocol):
        raise TypeError("a DecisionSampler cannot be copied or pickled, since the copy would return the same rows as "
                        "the original")

    @property
    def num_detectors(self) -> int:
        return self._model.num_detectors

    @property
    def num_observables(self) -> int:
        return self._model.num_observables

    @property
    def num_decisions(self) -> int:
        return self._model.num_decisions

    def sample(self, shots: int, input_frame=None, *, return_fired: bool = False, return_coins: bool = False):
        """
        Draws the next `shots` shots.

        With `return_fired` the call also returns the fired faults of each shot as a
        `sdim.magic.Hypothesis` on the rows of `model.model` (a frame's Pauli on an input port
        appears as rows `model.model.num_rows + i`, one per port coordinate). With `return_coins` it
        also returns a `sdim.magic.MagicCoins`: per shot, the gauge columns that its terms and its
        decisions read and their values, in the coordinates of section 15.4 of `MAGIC.md` (in
        those of section 5.5 for a circuit with no fault that can fire). The detectors,
        observables and decisions of a shot are a function of these two and of the model. The
        rows are those of the call without the options.

        Args:
            shots (int): The number of shots.
            input_frame (optional): For a sampler of a carried state (section 24.8 of
                `MAGIC.md`), the Pauli on the input port of each shot, as integers of shape
                (shots, 2 * ports): the X powers of the port qudits, then their Z powers, as
                xtim's `input_pauli`. A zero row is the shot without a
                frame. It acts as a fault at the port, so the law of each shot is (24.4) with its
                rows added. A shot whose frame only another model of the circuit serves
                (`DecisionModel.for_frame`) is drawn from that model, on a stream of its own. A state
                vector gives a shot whose frame no model serves, on another stream of its own.
                `return_fired` and `return_coins` refuse such a frame.
            return_fired (bool, optional): Also return the fired faults. Defaults to False.
            return_coins (bool, optional): Also return the gauge values read. Defaults to False.

        Returns:
            tuple: detectors (shots, num_detectors), observables (shots, num_observables) and
                decisions (shots, num_decisions), residues mod q in the sampler's dtype, then the
                `Hypothesis` with `return_fired` and the `MagicCoins` with `return_coins`.
        """
        if self._has_mechanisms and not self._split:
            _dem_event_first._rest()    # for `self._walk`, before the lock
        return alone_under_lock(self._lock, self._go_back_on_error, shots, input_frame, return_fired, return_coins)

    def _go_back_on_error(self, shots: int, input_frame, return_fired: bool, return_coins: bool):
        """`sample` with the lock held. When it raises, the stream is where it was."""
        place = self._place()
        try:
            return self._sample(shots, input_frame, return_fired, return_coins)
        except BaseException:
            self._go_to(place)
            raise

    def _walker(self):
        """The sampler that draws the faults, or None."""
        return self._magic if self._split else getattr(self, "_walk", None)

    def _place(self) -> tuple:
        """Where the streams of this sampler, of `_engine` and of the samplers in `_others` are."""
        walk = self._walker()
        drawn = None if walk is None else walk._place()
        states = (0, None) if self._engine is None else self._engine._place()
        return self._shot, drawn, states, [other._place() for other in self._others]

    def _go_to(self, place: tuple) -> None:
        """Back to a `_place`. A sampler made since then goes back to its start."""
        shot, drawn, states, others = place
        self._shot = shot
        walk = self._walker()
        if walk is not None:
            walk._go_to(drawn)
        if self._engine is not None:
            self._engine._go_to(states)
        for i, other in enumerate(self._others):
            other._go_to(others[i] if i < len(others) else (0, None, (0, None), []))

    def _sample(self, shots: int, input_frame, return_fired: bool, return_coins: bool):
        """`sample` without the lock."""
        shots = operator.index(shots)
        if shots < 0:
            raise ValueError(f"cannot draw {shots} shots")
        d = self._dimension
        n_all = self._n_all
        n_det, n_obs = self._model.num_detectors, self._model.num_observables
        n_dec = self._model.num_decisions
        frame = None
        if input_frame is not None:
            frame = _read_frame(input_frame, shots, self._n_ports, d)
            if frame is not None:
                served = self._route(frame, return_fired or return_coins)
                if served is not None:
                    return self._sample_routed(shots, frame, served)
        empty = np.zeros(0, dtype=np.int64)
        term_ptr = np.zeros(shots + 1, dtype=np.int64)
        term_run = term_w = term_a = empty
        hyp_ptr = np.zeros(shots + 1, dtype=np.int64)
        hyp_row = hyp_coef = empty
        turned = (term_ptr, term_run, term_w)
        pre = (empty, empty, empty)
        if self._split:
            if return_fired or return_coins:
                out = self._magic.sample(shots, return_fired=return_fired, return_coins=return_coins)
                det, obs = out[0], out[1]
                if return_fired:
                    fired = out[2]
                    hyp_ptr, hyp_row, hyp_coef = whole_tuple(_expand_fired(
                        np.asarray(fired.offsets, dtype=np.int64), np.asarray(fired.mechanism_index, dtype=np.int64),
                        np.asarray(fired.coefficient_offsets, dtype=np.int64),
                        np.asarray(fired.coefficients, dtype=np.int64), self._gen_ptr, self._table_of, self._tab_ptr,
                        self._tab_coef, self._tab_cols))
                if return_coins:
                    coins = out[-1]
                    pre = (np.asarray(coins.offsets, dtype=np.int64), np.asarray(coins.column, dtype=np.int64),
                           np.asarray(coins.value, dtype=np.int64))
            else:
                det, obs = self._magic.sample(shots)
        elif (self._has_mechanisms or frame is not None) and shots:
            if self._has_mechanisms:
                det, obs, fired = self._walk.sample(shots, return_fired=True)
                hyp_ptr, hyp_row, hyp_coef = whole_tuple(_expand_fired(
                    np.asarray(fired.offsets, dtype=np.int64), np.asarray(fired.mechanism_index, dtype=np.int64),
                    np.asarray(fired.coefficient_offsets, dtype=np.int64),
                    np.asarray(fired.coefficients, dtype=np.int64), self._gen_ptr, self._table_of, self._tab_ptr,
                    self._tab_coef, self._tab_cols))
            else:
                det = np.zeros((shots, n_det), dtype=self._dtype)
                obs = np.zeros((shots, n_all - n_det + 1), dtype=self._dtype)
            if frame is not None:
                _add_frame_shifts(det, obs, frame, self._port_f, d)
                hyp_ptr, hyp_row, hyp_coef = whole_tuple(_merge_frames(hyp_ptr, hyp_row, hyp_coef, frame,
                                                                       self._port_base))
            row_ptr, row_tgt, row_val = self._rows
            ch = self._chain
            term_ptr, term_run, term_w, term_a = whole_tuple(_hypothesis_terms(
                hyp_ptr, hyp_row, hyp_coef, row_ptr, row_tgt, row_val, n_all, d, ch.ch_end, ch.run_of, ch.run_start,
                ch.run_end, ch.sign_prefix, ch.net_runs, ch.run_live))
            turned = (term_ptr, term_run, term_w)
            if d == 2:
                # The solve of Theorem 19.1, as extra terms that flip img.
                term_ptr, term_run, term_w, term_a = _magic_qubit.flip_terms(term_ptr, term_run, term_w, term_a,
                                                                             self._model.model.analysis)
        else:
            det = np.zeros((shots, n_det), dtype=self._dtype)
            obs = np.zeros((shots, n_all - n_det), dtype=self._dtype)
        ch = self._chain
        cols, ptr, tgt, val = self._dec
        if self._ties is not None:
            free = self._draw_tied(det, obs, term_ptr, term_run, term_w, term_a, turned)
        else:
            _add_rotations(det, obs, self._shot, self._key, d, self._lam, (d + 1) // 2, n_obs, term_ptr, term_run,
                           term_w, term_a, ch.run_phase, ch.img_ptr, ch.img_tgt, ch.img_val, ch.kap_ptr, ch.kap_col,
                           ch.kap_val, cols, ptr, tgt, val, self._n_cols, self._col_key, self._reference)
        if self._q3_fix and len(term_run):
            self._correct_q3(obs, n_obs, term_ptr, hyp_ptr, hyp_row, hyp_coef, term_run, term_w, term_a)
        result = [det, obs[:, :n_obs], obs[:, n_obs:n_obs + n_dec]]
        if return_fired:
            from .magic import Hypothesis
            result.append(Hypothesis(hyp_ptr, hyp_row, hyp_coef))
        if return_coins:
            from ._magic_sample import MagicCoins
            if self._split:
                # The terms' coins come from MagicSampler, and the decisions read columns that no term reads.
                term_ptr = np.zeros(shots + 1, dtype=np.int64)
                term_run = empty
                if not len(pre[0]):
                    pre = (np.zeros(shots + 1, dtype=np.int64), empty, empty)
            elif d == 2:
                # A term with an even W flips img and reads no coin.
                odd = term_w % 2 == 1
                term_ptr = np.concatenate(([0], np.cumsum(odd)))[term_ptr].astype(np.int64)
                term_run = term_run[odd]
            offsets, column, value = whole_tuple(_shot_coins(self._shot, self._key, d, term_ptr, term_run, ch.kap_ptr,
                                                             ch.kap_col,
                                                             pre[0], pre[1], pre[2], cols, self._col_key, self._n_cols))
            if self._ties is not None:
                offsets, column, value = self._tied_coins(offsets, column, value, free)
            result.append(MagicCoins(offsets, column, value))
        result = tuple(result)
        self._shot += shots
        return result

    def _start_ties(self, noiseless: bool) -> None:
        """What `_draw_tied` reads: no coin rows, and the source of the coin of each random decision."""
        ties = self._ties
        empty = np.zeros(0, dtype=np.int64)
        self._dec = (empty, np.zeros(1, dtype=np.int64), empty, empty)
        # Without faults a decision reads the coins of its gauge events (section 24.5). With faults the
        # detectors read those too, so each free decision has a coin of its own, named by its index.
        rows = ties.noiseless_rows if noiseless else {}
        self._tie_random = np.array(ties.random, dtype=np.int64)
        self._tie_rows = _coin_columns(rows, self._model.num_decisions)
        self._tie_index: dict = {}
        self._tie_plans: list = []
        self._tie_packed = None

    def _draw_tied(self, det, obs, term_ptr, term_run, term_w, term_a, turned) -> np.ndarray:
        """
        The rotations and the decisions of every shot at q = 2 with random decisions on T axes.

        det and obs hold the shifts F. The detectors, observables and deterministic decisions get the
        terms as in every shot of section 19.5. The random decisions follow the plan of the shot's terms.
        Returns the coins of the free decisions, one per (shot, decision).
        """
        ch, ties = self._chain, self._ties
        n_obs = self._model.num_observables
        det0, obs0 = det.copy(), obs.copy()
        cols, ptr, tgt, val = self._dec
        _add_rotations(det, obs, self._shot, self._key, 2, self._lam, 1, n_obs, term_ptr, term_run, term_w, term_a,
                       ch.run_phase, ch.img_ptr, ch.img_tgt, ch.img_val, ch.kap_ptr, ch.kap_col, ch.kap_val, cols, ptr,
                       tgt, val, self._n_cols, self._col_key, np.zeros_like(self._reference))
        shots = len(det)
        plan_of = np.zeros(shots, dtype=np.int64)
        index, plans = self._tie_index, self._tie_plans
        if not plans:
            index[b""] = 0
            plans.append(ties.solve(()))
        old = len(plans)
        ptr, run, weight = turned
        pairs = np.stack((run, weight), axis=1)
        for s in np.flatnonzero(np.diff(ptr) > 0).tolist():
            a, b = int(ptr[s]), int(ptr[s + 1])
            name = pairs[a:b].tobytes()
            found = index.get(name)
            if found is None:
                found = index[name] = len(plans)
                plans.append(ties.solve(ties.key([(r, w, 1) for r, w in pairs[a:b].tolist()])))
            plan_of[s] = found
        if self._tie_packed is None or len(plans) != old:
            self._tie_packed = _magic_qubit_decisions.pack_plans(plans, ties.random)
        free = np.zeros((shots, self._model.num_decisions), dtype=np.int64)
        _free_coins(free, self._shot, self._key, *self._tie_rows, self._col_key)
        _magic_qubit_decisions.apply_plans(det, obs, det0, obs0, n_obs, plan_of, self._tie_random, *self._tie_packed,
                                           free)
        for k in np.flatnonzero(self._reference).tolist():
            if k not in ties.coin_rows:
                obs[:, n_obs + k] ^= 1
        # The plans of a circuit with many faults are many: start again rather than grow without a bound.
        if len(plans) > 1 << 16:
            index.clear()
            plans.clear()
            self._tie_packed = None
        return free

    def _tied_coins(self, offsets, column, value, free) -> tuple:
        """The coins of `return_coins` with the coin of random decision k added as column num_gauge_columns + k."""
        shots, m = len(offsets) - 1, len(self._tie_random)
        counts = np.diff(offsets)
        out = np.zeros(shots + 1, dtype=np.int64)
        np.cumsum(counts + m, out=out[1:])
        owner = np.repeat(np.arange(shots, dtype=np.int64), counts)
        at = np.arange(len(column), dtype=np.int64) + owner * m
        col, val = np.empty(out[-1], dtype=np.int64), np.empty(out[-1], dtype=np.int64)
        col[at], val[at] = column, value
        last = (out[1:, None] - m) + np.arange(m, dtype=np.int64)
        col[last] = self._n_cols + self._tie_random
        val[last] = free[:, self._tie_random]
        return out, col, val

    def _route(self, frame: np.ndarray, alone: bool):
        """
        Per shot, 0 for this sampler, i + 1 for `_others[i]` and -1 for `_engine`, or None when this one serves every
        frame.

        Every sampler that a new frame needs is made here. A refused call makes none, so it does not
        change the rows of the next one. The frames of `_engine` change nothing for the others: they are looked up last,
        and its stream is no child that `spawn` gives.
        """
        left = np.flatnonzero(self._model._failed(frame) >= 0)
        if not len(left):
            return None
        served = np.zeros(len(frame), dtype=np.int64)
        models = [other._model for other in self._others]
        at = 0
        while len(left):
            first = frame[left[0]].tolist()
            if at == len(models):
                if alone:
                    models.append(self._model.for_frame(first))
                else:
                    lost, found = self._look_up(frame[left])
                    served[left[lost]] = -1
                    left = left[~lost]
                    if found is None:
                        break
                    models.append(found)
            if alone:
                self._model._refuse(first, models[at])
            mine = models[at]._failed(frame[left]) < 0
            at += 1
            served[left[mine]] = at
            left = left[~mine]
        for model in models[len(self._others):]:
            self._others.append(DecisionSampler(model, seed=self._seq.spawn(1)[0], dtype=self._dtype))
        return served

    def _look_up(self, frames: np.ndarray) -> tuple:
        """
        (whether each frame is known to have no model, the model of the first other one or None if there is none).

        Merges across a port read a frame only by its commutators with the axes of the T gates, and by whether sums of
        these are 0. So one refusal holds for every frame with the same row of commutators, up to a factor. Axes that
        commute with all others of a group and differ from them change nothing for the merges of the group, so the row
        needs only the group of the two gates that do not commute.
        """
        from ._magic_engine import framed_rows

        d = self._dimension
        if self._axes is None:
            self._axes = self._port_axes()
        rows = framed_rows(frames, self._axes[0], d)
        first, kind = _group_rows(rows)
        lost, found = np.zeros(len(first), dtype=bool), None

        def key(row):
            scale = 1
            for value in row:
                if value:
                    scale = pow(value, -1, d)
                    break
            return tuple(v * scale % d for v in row)

        for k in np.argsort(first).tolist():
            row = rows[first[k]].tolist()
            for group, known in self._unserved.items():
                if key([row[i] for i in group]) in known:
                    lost[k] = True
                    break
            if lost[k]:
                continue
            try:
                found = self._model.for_frame(frames[first[k]].tolist())
                break
            except MagicCircuitError as error:
                if self._engine is None:
                    self._engine = self._drawn(error.with_traceback(None))
                group = self._group_of(error.__context__)
            self._unserved.setdefault(group, set()).add(key([row[i] for i in group]))
            lost[k] = True
        return lost[kind], found

    def _port_axes(self) -> tuple:
        """(commutators of each X and Z of the ports with the axis of each T gate, the instructions, groups of the axes)."""
        from . import _magic_state
        from ._magic_engine import framed_rows

        d = self._dimension
        circuit, decisions, _, ports, _ = self._model._source
        plain, _ = _decision_expressions(circuit, decisions)
        places = {id(op): i for i, op in enumerate(plain.operations)}
        units = [(places[id(op)], op.qudit_index, 1 - kind, kind) for kind in (0, 1) for op in ports]
        normal = _magic_state.normal_form(plain, units)
        x, z = normal.axes[:, :normal.size] % d, normal.axes[:, normal.size:2 * normal.size] % d
        # Two axes are in one group when they do not commute or are the same up to a power, and so on along a chain.
        lines: dict = {}
        for g, row in enumerate(np.concatenate([x, z], axis=1).tolist()):
            scale = pow(next((v for v in row if v), 1), -1, d)
            lines.setdefault(tuple(v * scale % d for v in row), []).append(g)
        members = list(lines.values())
        some = np.array([gates[0] for gates in members], dtype=np.int64)
        group = np.arange(len(members))
        for i, g in enumerate(some.tolist()):
            form = framed_rows(x[g:g + 1], z[some].T, d)[0] - framed_rows(z[g:g + 1], x[some].T, d)[0]
            near = np.flatnonzero(form % d)
            if len(near):
                group[np.isin(group, group[near])] = group[i]
        of = np.zeros(len(x), dtype=np.int64)
        for i, gates in enumerate(members):
            of[gates] = group[i]
        return np.asarray(normal.axis_faults, dtype=np.int64).T % d, normal.gates, of

    def _group_of(self, error) -> tuple:
        """The axes in the groups of the gates that an error names, or all axes."""
        _, gates, of = self._axes
        if getattr(error, "code", None) in ("NONCOMMUTING_T_GATES", "FAULT_BETWEEN_MERGED_GATES"):
            named = np.isin(gates, error.gates)
            if named.any():
                return tuple(np.flatnonzero(np.isin(of, of[named])).tolist())
        return tuple(range(len(of)))

    def _drawn(self, refused):
        """The sampler of the frames that no model serves, on a stream of its own."""
        from ._born_decisions import DrawnSampler, JoinedState

        circuit, decisions, _, ports, _ = self._model._source
        reference = self._model.model.analysis.reference[:self._n_real]
        seq = np.random.SeedSequence(self._seq.entropy, spawn_key=(*self._seq.spawn_key, 2**32 - 1), pool_size=self._seq.pool_size)
        try:
            return DrawnSampler(JoinedState(circuit, refused, decisions, ports, reference), seq, self._dtype)
        except MagicCircuitError as error:
            raise error from refused

    def _sample_routed(self, shots: int, frame: np.ndarray, served: np.ndarray) -> tuple:
        """
        `sample` when some shots come from `_others`. This sampler draws every shot, with no frame in
        those, so that its other shots are the ones it draws without them.
        """
        out = self._sample(shots, np.where((served == 0)[:, None], frame, 0), False, False)
        for i, other in enumerate(self._others):
            rows = np.flatnonzero(served == i + 1)
            if len(rows):
                for to, part in zip(out, other.sample(len(rows), frame[rows])):
                    to[rows] = part
        rows = np.flatnonzero(served < 0)
        if len(rows):
            for to, part in zip(out, self._engine.sample(len(rows), frame[rows])):
                to[rows] = part
        return out

    def _correct_q3(self, obs, n_obs, term_ptr, hyp_ptr, hyp_row, hyp_coef, term_run, term_w, term_a) -> None:
        """
        Adds the correction of section 24.3 to the decisions of each shot with a term, at q = 3.

        The correction is the exact offset minus the offset of the formula (24.4). It reads the
        totals T_g only through the terms (run, W, A) of the shot (equation (15.3)), not F or the
        coins, so the terms are the key of a cache and the chain totals are rebuilt only for a
        new key.
        """
        model = self._model
        mm = model.model
        d = 3
        n_rows = mm.num_rows
        n_real = model.num_detectors + model.num_observables
        cache = self._q3_cache
        has = np.flatnonzero(np.diff(term_ptr) > 0)
        stacked = np.stack((term_run, term_w, term_a), axis=1)
        for s_ in has.tolist():
            a, b = int(term_ptr[s_]), int(term_ptr[s_ + 1])
            key = stacked[a:b].tobytes()
            delta = cache.get(key)
            if delta is None:
                chain: dict = {}
                for e in range(int(hyp_ptr[s_]), int(hyp_ptr[s_ + 1])):
                    r, c = int(hyp_row[e]), int(hyp_coef[e])
                    part = mm._chain_row(r) if r < n_rows else model.port_rows[r - n_rows][1]
                    _add_row(chain, part, c, d)
                plain = model._law_formula({}, chain)
                exact = model._exact_at_q3(plain, {}, chain)
                delta = [(k - n_real, (exact.offset.get(k, 0) - plain.offset.get(k, 0)) % d)
                         for k in range(n_real, n_real + model.num_decisions)]
                delta = [(k, v) for k, v in delta if v]
                if len(cache) < 1 << 16:
                    cache[key] = delta
            for k, v in delta:
                obs[s_, n_obs + k] = (int(obs[s_, n_obs + k]) + v) % d


def compile_decision_sampler(circuit: Circuit, decisions=None, seed: int | Sequence[int] | np.random.SeedSequence
                             | None = None, dtype=np.int64, *, merge: bool = True,
                             compress: bool = True, _state: bool = False) -> DecisionSampler:
    """
    Compiles an exact sampler of the detectors, observables and decisions of a noisy Clifford+T circuit.

    Args:
        circuit (Circuit): The circuit, see `decision_model`.
        decisions (optional): Decisions after the `DECISION` instructions of the circuit, see
            `decision_model`.
        seed (optional): Seed of the streams. A SeedSequence is read without advancing it.
            Fresh entropy if None.
        dtype (optional): Integer dtype of the arrays, or "auto". Defaults to np.int64.
        merge (bool): As for `sdim.magic.model`.
        compress (bool): As for `decision_model`. With False, a noiseless circuit's decisions
            satisfy the prefix contract of section 24.5 of `MAGIC.md`: with the same seed, a
            decision has the same value at every shot index in two circuits whose text agrees up
            to the last record it reads.

    Returns:
        DecisionSampler: The sampler. `sample(shots)` returns (detectors, observables, decisions).

    Raises:
        MagicCircuitError: As `decision_model`.
    """
    circuit = one_added_up(circuit)
    decisions = None if decisions is None else tuple(decisions)
    try:
        return decision_model(circuit, decisions, merge=merge, compress=compress).compile_sampler(seed=seed, dtype=dtype)
    except MagicCircuitError as error:
        # `_state` is private: a refused circuit then goes to the state engine.
        from . import _magic_engine
        if not _state or error.code not in _magic_engine.CODES:
            raise
    plain, exprs = _decision_expressions(circuit, decisions)
    return _magic_engine.StateSampler(plain, seed, dtype, decisions=exprs, strict=True)
