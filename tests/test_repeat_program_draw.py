"""Repeated small programmatic frame calls must notice edits even when the sizes agree."""

import random

import numpy as np
import pytest

from sdim import Program, _frame_forward as forward, _streams
from sdim.circuit import operations_of

from .test_frame_forward_program import outcomes, seeded
from .test_frame_small import native_only, needs_generator, plain_circuit, same


@native_only
@needs_generator
@pytest.mark.parametrize("change", ["same", "replace", "edit", "repeat"])
@pytest.mark.parametrize("packed", [True, False])
def test_repeated_store_keys_and_draws(change, packed, monkeypatch):
    monkeypatch.setattr(_streams, "EVENTS", True)

    def circuit(rate):
        c = plain_circuit(2, 81, distance=3, rounds=1, least=rate)
        operations_of(c)._packed()
        return c

    if change == "replace":
        # A first encounter with a rate goes through _check_gate, whose
        # append bumps the version. Give both stores the same known calls.
        circuit(0.01)
        circuit(0.43)

    def run(chunked):
        seeded(173)
        c = circuit(0.01)
        api = Program(c)
        store = operations_of(c)
        results = []

        def draws():
            for n in (1, 64):
                rows = api.sample_detectors(n, dtype="auto", bit_packed=packed,
                                            **({"chunk_size": n} if chunked else {}))
                results.append((rows, np.random.bytes(17), random.getrandbits(97)))

        draws()
        key = forward._store_key(store, 5, 2, False)
        if not chunked:
            kept = api.__dict__["_forward_plan"]
            assert kept[0][0] is store and kept[0] == key and kept[2]
        if change == "replace":
            other = circuit(0.43)
            other_store = operations_of(other)
            assert other_store is not store and forward._store_key(other_store, 5, 2, False)[1:] == key[1:]
            api.circuits[0] = other
        elif change == "edit":
            params = store.blocks[1][4]
            params["prob"] = 0.43
            assert store.version != key[1] and len(store.rows) == key[2]
        elif change == "repeat":
            c *= 2
            assert operations_of(c) is store and store.folded
        draws()
        if change == "edit":
            version = store.version
            params["prob"] = 0.02
            assert store.version == version
            draws()
        return results, outcomes(api)

    actual, last = run(False)
    expected, reference = run(True)
    assert len(actual) == len(expected) and last == reference
    for (got, ng, rg), (want, nw, rw) in zip(actual, expected):
        assert same(got, want) and (ng, rg) == (nw, rw)
