"""
Holds the outputs of one worker (worker.py with "check") against Stim.

A noiseless Clifford circuit has measurement records that are uniform on an affine space over
GF(2). Stim's samples span that space, a tool's records have to lie in it, and a tool's shots have
to span all of it when there are enough of them. A tool's generators have to stabilize Stim's final
state, one for one independent. A conjugated Pauli string has to equal Stim's, sign included.
"""

from __future__ import annotations

import numba
import numpy as np
import stim


def _words(bits: np.ndarray) -> np.ndarray:
    """A bool or packed uint8 matrix as uint64 words, one row a word row."""
    packed = bits if bits.dtype == np.uint8 else np.packbits(bits, axis=1, bitorder="big")
    packed = np.pad(packed, ((0, 0), (0, -packed.shape[1] % 8)))
    return np.ascontiguousarray(packed).view(np.uint64)


@numba.njit(cache=True)
def _eliminate(a, words, bits):
    """Row echelon form in place. Returns how many rows are kept, with their index and pivot."""
    kept = np.empty(len(a), np.int64)
    rank = 0
    for i in range(a.shape[0]):
        for w in range(a.shape[1]):
            if a[i, w]:
                bit = a[i, w] & (~a[i, w] + np.uint64(1))
                for j in range(i + 1, a.shape[0]):
                    if a[j, w] & bit:
                        for k in range(w, a.shape[1]):
                            a[j, k] ^= a[i, k]
                kept[rank], words[rank], bits[rank] = i, w, bit
                rank += 1
                break
    return kept[:rank]


@numba.njit(cache=True)
def _reduce(a, basis, words, bits):
    for r in range(basis.shape[0]):
        for i in range(a.shape[0]):
            if a[i, words[r]] & bits[r]:
                for k in range(basis.shape[1]):
                    a[i, k] ^= basis[r, k]


def echelon(rows: np.ndarray):
    """(basis, words, bits) of the row space: basis row i alone among the later ones has its pivot bit."""
    a = rows.copy()
    words = np.empty(len(a), np.int64)
    bits = np.empty(len(a), np.uint64)
    kept = _eliminate(a, words, bits)
    return a[kept], words[: len(kept)], bits[: len(kept)]


def outside(rows: np.ndarray, basis, words, bits) -> int:
    """How many rows are not in the row space."""
    a = rows.copy()
    _reduce(a, basis, words, bits)
    return int(np.count_nonzero(a.any(axis=1)))


def _spread_out(circuit_text: str, extra: int):
    """
    The same law on the circuit's records, sampled at other places of Stim's random stream: `extra`
    random measurements of a spare qubit before every measuring line. Returns the circuit and the
    mask of its records that are the circuit's own.
    """
    spare = stim.Circuit(circuit_text).num_qubits
    lines, mine = [], []
    for line in circuit_text.split("\n"):
        name, *targets = line.split()
        if name in ("M", "MR"):
            lines += [f"H {spare}", f"M {spare}"] * extra
            mine += [False] * extra + [True] * len(targets)
        lines.append(line)
    return stim.Circuit("\n".join(lines)), np.array(mine)


class Law:
    """
    The record law of a circuit, from Stim samples: a reference record plus a space over GF(2).

    Stim draws from a generator with 19,937 bits of linear state, so the shots of one circuit span
    no more dimensions than that. A larger law is gathered from variants of the circuit that use
    the stream elsewhere. A span made this way can't exceed the law, so a record inside it is
    right. `complete` says whether the dimensions stopped growing.
    """

    STATE = 19937

    def __init__(self, circuit_text: str, seed: int = 1):
        circuit = stim.Circuit(circuit_text)
        m = self.width = circuit.num_measurements
        self.origin = circuit.reference_sample(bit_packed=True)
        basis = np.empty((0, (m + 63) // 64), np.uint64)
        self.complete = False
        for extra in range(8):
            variant, mine = _spread_out(circuit_text, extra)
            sampler = variant.compile_sampler(seed=seed + extra)
            shots = 256
            while True:
                rows = sampler.sample(shots, bit_packed=True)
                if extra:
                    bits = np.unpackbits(rows, axis=1, count=len(mine), bitorder="little")[:, mine]
                    rows = np.packbits(bits, axis=1, bitorder="little")
                found = echelon(_words(rows ^ self.origin))[0]
                if len(found) <= shots - 40 or shots >= min(m + 64, self.STATE + 64):
                    break
                shots = min(2 * shots, m + 64, self.STATE + 64)
            before = len(basis)
            basis = echelon(np.concatenate([basis, found]))[0]
            if len(found) < self.STATE - 64 or (extra and len(basis) == before):
                self.complete = True
                break
        # The kept rows are reduced once more, so that their pivots are in the order _reduce needs.
        self.basis, self.words, self.bits = echelon(basis)
        self.rank = len(self.basis)

    def judge(self, bits: np.ndarray, spread: bool = False) -> str:
        """`bits` is rows x width of 0 and 1. Returns "ok" or the first failure."""
        if bits.shape[1] != self.width:
            return f"{bits.shape[1]} records, Stim has {self.width}"
        diff = _words(np.packbits(bits, axis=1, bitorder="little") ^ self.origin)
        bad = outside(diff, self.basis, self.words, self.bits)
        if bad:
            return f"{bad} of {len(bits)} records are outside Stim's law"
        need = min(len(bits) - 1, self.rank)
        own = len(echelon(_words(np.packbits(bits[1:] ^ bits[0], axis=1)))[0])
        if len(bits) >= self.rank + 40 and own != self.rank:
            return f"{len(bits)} shots span {own} dimensions, Stim's law has {self.rank}"
        if own < need - 8:
            return f"{len(bits)} draws span {own} dimensions, expected about {need}"
        if spread and self.rank:
            rng = np.random.default_rng(5)
            masks = rng.integers(2, size=(64, self.width), dtype=np.uint8)
            parity = np.stack([np.bitwise_xor.reduce(bits[:, m.astype(bool)], axis=1) for m in masks], axis=1)
            mean = parity.mean(axis=0)
            vary = (mean > 0) & (mean < 1)
            z = np.abs(mean[vary] - 0.5) * 2 * np.sqrt(len(bits))
            if len(z) and z.max() > 5:
                return f"a parity of the records is biased, z = {z.max():.1f}"
        return "ok"


def check_records(circuit_text: str, npz, law: Law | None, shots: bool):
    law = law or Law(circuit_text)
    width = int(npz["width"])
    bits = np.unpackbits(npz["rows"], axis=1, count=width)
    return law.judge(bits=bits, spread=shots), law


def check_generators(circuit_text: str, npz, n: int) -> str:
    sim = stim.TableauSimulator()
    sim.do_circuit(stim.Circuit(circuit_text))
    sim.set_num_qubits(n)
    inverse = sim.current_inverse_tableau()
    for k in range(2):
        x = np.unpackbits(npz[f"x{k}"], axis=1, count=n).astype(bool)
        z = np.unpackbits(npz[f"z{k}"], axis=1, count=n).astype(bool)
        sign = npz[f"s{k}"]
        if len(x) != n:
            return f"{len(x)} generators for {n} qubits"
        for i in range(n):
            p = stim.PauliString.from_numpy(xs=x[i], zs=z[i], sign=-1 if sign[i] else 1)
            q = inverse(p)
            if q.to_numpy()[0].any() or q.sign != 1:
                return f"generator {i} of call {k} does not stabilize Stim's state"
        rank = len(echelon(_words(np.concatenate([x, z], axis=1)))[0])
        if rank != n:
            return f"the generators of call {k} have rank {rank}, not {n}"
    return "ok"


def check_pauli(circuit_text: str, npz, string: str) -> str:
    want = str(stim.PauliString(string).after(stim.Circuit(circuit_text))).replace("_", "I")
    got = [str(s).replace("_", "I") for s in npz["pauli"]]
    return "ok" if all(g == want for g in got) else "the string differs from Stim's"
