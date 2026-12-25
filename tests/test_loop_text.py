"""Stim text with REPEAT blocks: the instructions of the text written out, and no longer with more rounds."""
import random

import pytest

from sdim import Circuit, _backend
from sdim._loop_text import to_stim_loops
from sdim.stim_io import from_stim, to_stim


def lines(circuit):
    return to_stim(circuit).split("\n")


def random_text(rng, depth, records):
    """Lines of text, and how many records there are after them."""
    out = []
    for _ in range(rng.randint(1, 6)):
        pick = rng.randrange(9)
        if pick < 2:
            out.append(rng.choice(["H 0 1", "S 2", "CX 0 1", "SWAP 1 2", "R 0", "TICK", "X 1", "I 0"]))
        elif pick < 4:
            out.append(rng.choice(["M 0", "MR 1 2", "MX 0 1 2"]))
            records += {"M 0": 1, "MR 1 2": 2, "MX 0 1 2": 3}[out[-1]]
        elif pick < 5:
            out.append(rng.choice(["X_ERROR(0.125) 0 2", "DEPOLARIZE2(0.25) 0 1", "PAULI_CHANNEL_1(0.1, 0.2, 0.05) 1"]))
        elif pick < 7:
            looks = [rng.randint(1, records) for _ in range(rng.randint(0, 3))] if records else []
            out.append("DETECTOR " + " ".join(f"rec[-{k}]" for k in looks))
        elif depth:
            times = rng.randint(1, 4)
            inside, after = random_text(rng, depth - 1, records)
            out += [f"REPEAT {times} {{", *inside, "}"]
            records += times * (after - records)
    return out, records


@pytest.mark.parametrize("seed", range(120))
def test_the_text_with_loops_reads_as_the_text_without(seed):
    rng = random.Random(seed)
    text, records = random_text(rng, 3, 0)
    for number in range(rng.randint(0, 2) if records else 0):
        text.append(f"OBSERVABLE_INCLUDE({number}) rec[-{rng.randint(1, records)}]")
    circuit = from_stim("\n".join(text) + "\n")
    if rng.random() < 0.3:
        circuit = circuit * rng.randint(1, 3)
    folded = to_stim_loops(circuit)
    assert lines(from_stim(folded)) == lines(circuit)


@pytest.mark.skipif(_backend._native() is None, reason="Python writes the loops of a text out as it reads it")
def test_the_length_does_not_grow_with_the_rounds():
    head = "R 0 1 2\nM 1\n"
    body = "CX 0 1 2 1\nDEPOLARIZE1(0.001) 0 1 2\nMR 1\nDETECTOR rec[-1] rec[-2]\n"
    text = head + f"REPEAT 1000000 {{\n{body}}}\nM 0 2\nDETECTOR rec[-1] rec[-2] rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
    circuit = from_stim(text)
    folded = to_stim_loops(circuit)
    assert "REPEAT 1000000 {" in folded and len(folded.splitlines()) < 30
    small = from_stim(text.replace("1000000", "4"))
    assert to_stim_loops(small) == folded.replace("1000000", "4")


def test_rounds_of_a_repeated_circuit(monkeypatch):
    monkeypatch.setattr("sdim.circuit._SMALL_CALLS", -1)       # the loop of so few calls is a list otherwise
    body = Circuit(2)
    body.add_gate("CNOT", 0, 1)
    body.add_gate("M", 1)
    body.add_gate("DETECTOR", expr="rec[-1]")
    assert to_stim_loops(body * 50) == "REPEAT 50 {\n    CX 0 1\n    M 1\n    DETECTOR rec[-1]\n}\n"
    body.add_gate("DETECTOR", expr="rec[0]")        # the first record in every round
    assert to_stim_loops(body * 50) == to_stim(body * 50)


def test_what_is_written_out():
    assert to_stim_loops(from_stim("H 0\n")) == "H 0\n"
    text = "M 0\nREPEAT 3 {\nCX rec[-1] 0\nM 0\n}\n"
    folded = to_stim_loops(from_stim(text))
    if _backend._native() is None:
        assert folded == to_stim(from_stim(text))
    else:
        assert folded == "M 0\nREPEAT 3 {\n    CX rec[-1] 0\n    M 0\n}\n"
    circuit = Circuit(2) * 3
    assert to_stim_loops(circuit) == to_stim(circuit)
    with pytest.raises(ValueError):
        to_stim_loops(Circuit(2, 3) * 3)
