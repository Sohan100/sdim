"""
Probes for Stim's gates and noise channels, GateData, DetectorErrorModel and its parts, and the compiled
samplers and converter.

A unitary gate is shown on Bell pairs (reference qubits first, then the gate's targets): the text ends
with `MPP` of the 2n stabilizers that Stim's tableau gives for the state (U X U^dag and U Z U^dag times
the reference's X and Z, signs included), so every record is 0 exactly when the gate is Stim's, up to a
global phase. Stim runs the same text, which checks the list. At odd q, where sdim reads only the gates
with a qudit meaning, the snippet instead undoes the gate with sdim's own inverse gate and reads the
Bell pairs back, which must give 0.
"""

from __future__ import annotations

from . import DIFF, MISSING, SAME, entry

PROBES = []


def add(*args, **kwargs):
    PROBES.append(entry(*args, **kwargs))


T1 = "tests/test_stim_io.py::test_one_qubit_table_is_stims_gate"
T2 = "tests/test_stim_io.py::test_two_qubit_table_is_stims_gate"
TLAW = "tests/test_stim_io.py::test_random_noisy_circuits_have_stims_law"
TCHAIN = "tests/test_stim_io.py::test_correlated_error_chains_and_pauli_channels"
TCOORD = "tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat"
TREFUSE = "tests/test_stim_io.py::test_refusals"
TOPT = "tests/test_stim_io.py::test_optional_stim_arguments"

# ---------------------------------------------------------------- snippet parts

# The columns of sdim's sample_measurements that are M / M_X records (RESET has a column too).
RECORDS = """
import random
import numpy as np
from sdim import Circuit, Program
from sdim.stim_io import from_stim

def records(c, shots=64):
    random.seed(1); np.random.seed(1)
    kinds = [o.name for o in c.operations if o.name in ("M", "M_X", "RESET")]
    keep = [i for i, k in enumerate(kinds) if k != "RESET"]
    return Program(c).sample_measurements(shots)[:, keep]
"""

STIM_RECORDS = """
import stim

def records(text, shots=64):
    return stim.Circuit(text).compile_sampler(seed=1).sample(shots).astype(int)
"""

# The exact law of the detectors and observables: index bit i is detector i (observables after them).
SDIM_LAW = """
import itertools
from sdim.dem import DetectorErrorModel

def law(c):
    dem = DetectorErrorModel.from_circuit(c)
    if q != 2:  # 2**bits indexing is a qubit notion; return each mechanism's probability and rank
        return [[m.probability, len(m.generators)] for m in dem.mechanisms]
    out = [0.0] * 2 ** (dem.num_detectors + dem.num_observables)
    out[0] = 1.0
    for m in dem.mechanisms:
        if m.table is None:
            k = len(m.generators)
            rows = [(row, m.probability / 2 ** k) for row in itertools.product((0, 1), repeat=k)]
        else:
            rows = list(zip(m.table.coefficients.tolist(), m.table.probabilities.tolist()))
        step = {0: 1 - m.probability}
        for row, p in rows:
            mask = 0
            for c_, g in zip(row, m.generators):
                if c_ % 2:
                    for t, v in g.items():
                        mask ^= (v % 2) << t
            step[mask] = step.get(mask, 0.0) + p
        out = [sum(p * out[i ^ mask] for mask, p in step.items()) for i in range(len(out))]
    return out
"""

STIM_LAW = """
import stim

def law(text):
    dem = stim.Circuit(text).detector_error_model()
    nd = dem.num_detectors
    out = [0.0] * 2 ** (nd + dem.num_observables)
    out[0] = 1.0
    for i in dem.flattened():
        if i.type != "error":
            continue
        p, mask = i.args_copy()[0], 0
        for t in i.targets_copy():
            if t.is_relative_detector_id():
                mask ^= 1 << t.val
            elif t.is_logical_observable_id():
                mask ^= 1 << (nd + t.val)
        out = [(1 - p) * out[j] + p * out[j ^ mask] for j in range(len(out))]
    return out
"""

# ---------------------------------------------------------------- unitary gates

STABILIZERS = {
    "CX": "X0*X2*X3 Z0*Z2 X1*X3 Z1*Z2*Z3",
    "CXSWAP": "X0*X2*X3 Z0*Z3 X1*X2 Z1*Z2*Z3",
    "CY": "X0*X2*Y3 Z0*Z2 X1*Z2*X3 Z1*Z2*Z3",
    "CZ": "X0*X2*Z3 Z0*Z2 X1*Z2*X3 Z1*Z3",
    "CZSWAP": "X0*Z2*X3 Z0*Z3 X1*X2*Z3 Z1*Z2",
    "C_NXYZ": "!X0*Y1 !Z0*X1",
    "C_NZYX": "!X0*Z1 !Z0*Y1",
    "C_XNYZ": "!X0*Y1 Z0*X1",
    "C_XYNZ": "X0*Y1 !Z0*X1",
    "C_XYZ": "X0*Y1 Z0*X1",
    "C_ZNYX": "X0*Z1 !Z0*Y1",
    "C_ZYNX": "!X0*Z1 Z0*Y1",
    "C_ZYX": "X0*Z1 Z0*Y1",
    "H": "X0*Z1 Z0*X1",
    "H_NXY": "!X0*Y1 !Z0*Z1",
    "H_NXZ": "!X0*Z1 !Z0*X1",
    "H_NYZ": "!X0*X1 !Z0*Y1",
    "H_XY": "X0*Y1 !Z0*Z1",
    "H_YZ": "!X0*X1 Z0*Y1",
    "I": "X0*X1 Z0*Z1",
    "II": "X0*X2 Z0*Z2 X1*X3 Z1*Z3",
    "ISWAP": "X0*Z2*Y3 Z0*Z3 X1*Y2*Z3 Z1*Z2",
    "ISWAP_DAG": "!X0*Z2*Y3 Z0*Z3 !X1*Y2*Z3 Z1*Z2",
    "S": "X0*Y1 Z0*Z1",
    "SQRT_X": "X0*X1 !Z0*Y1",
    "SQRT_XX": "X0*X2 !Z0*Y2*X3 X1*X3 !Z1*X2*Y3",
    "SQRT_XX_DAG": "X0*X2 Z0*Y2*X3 X1*X3 Z1*X2*Y3",
    "SQRT_X_DAG": "X0*X1 Z0*Y1",
    "SQRT_Y": "!X0*Z1 Z0*X1",
    "SQRT_YY": "!X0*Z2*Y3 Z0*X2*Y3 !X1*Y2*Z3 Z1*Y2*X3",
    "SQRT_YY_DAG": "X0*Z2*Y3 !Z0*X2*Y3 X1*Y2*Z3 !Z1*Y2*X3",
    "SQRT_Y_DAG": "X0*Z1 !Z0*X1",
    "SQRT_ZZ": "X0*Y2*Z3 Z0*Z2 X1*Z2*Y3 Z1*Z3",
    "SQRT_ZZ_DAG": "!X0*Y2*Z3 Z0*Z2 !X1*Z2*Y3 Z1*Z3",
    "SWAP": "X0*X3 Z0*Z3 X1*X2 Z1*Z2",
    "SWAPCX": "X0*X3 Z0*Z2*Z3 X1*X2*X3 Z1*Z2",
    "S_DAG": "!X0*Y1 Z0*Z1",
    "X": "X0*X1 !Z0*Z1",
    "XCX": "X0*X2 Z0*Z2*X3 X1*X3 Z1*X2*Z3",
    "XCY": "X0*X2 Z0*Z2*Y3 X1*X2*X3 Z1*X2*Z3",
    "XCZ": "X0*X2 Z0*Z2*Z3 X1*X2*X3 Z1*Z3",
    "Y": "!X0*X1 !Z0*Z1",
    "YCX": "X0*X2*X3 Z0*Z2*X3 X1*X3 Z1*Y2*Z3",
    "YCY": "X0*X2*Y3 Z0*Z2*Y3 X1*Y2*X3 Z1*Y2*Z3",
    "YCZ": "X0*X2*Z3 Z0*Z2*Z3 X1*Y2*X3 Z1*Z3",
    "Z": "!X0*X1 Z0*Z1",
}
TWO = {"CX", "CXSWAP", "CY", "CZ", "CZSWAP", "II", "ISWAP", "ISWAP_DAG", "SQRT_XX", "SQRT_XX_DAG", "SQRT_YY",
       "SQRT_YY_DAG", "SQRT_ZZ", "SQRT_ZZ_DAG", "SWAP", "SWAPCX", "XCX", "XCY", "XCZ", "YCX", "YCY", "YCZ"}
# sdim's native inverse of the gates that have a qudit meaning.
QUDIT_INVERSE = {"I": "I", "X": "X_INV", "Z": "Z_INV", "H": "H_INV", "S": "P_INV", "S_DAG": "P", "CX": "CNOT_INV",
                 "CZ": "CZ_INV", "SWAP": "SWAP"}
ALIASES = {"CX": ["CNOT", "CX", "ZCX"], "CY": ["CY", "ZCY"], "CZ": ["CZ", "ZCZ"], "CZSWAP": ["CZSWAP", "SWAPCZ"],
           "H": ["H", "H_XZ"], "S": ["S", "SQRT_Z"], "S_DAG": ["SQRT_Z_DAG", "S_DAG"]}


def bell(name):
    """(preparation, targets) for the gate `name`."""
    return ("H 0 1\nCX 0 2 1 3\n", "2 3") if name in TWO else ("H 0\nCX 0 1\n", "1")


def unitary_ref(name):
    prep, targets = bell(name)
    return STIM_RECORDS + f"""
out = {{a: records({prep!r} + a + " {targets}\\nMPP {STABILIZERS[name]}").any(axis=0)
       for a in {ALIASES.get(name, [name])!r}}}
"""


def unitary_code(name):
    prep, targets = bell(name)
    aliases = ALIASES.get(name, [name])
    qudit = ""
    if name in QUDIT_INVERSE:
        undo = [f"c.add_gate({QUDIT_INVERSE[name]!r}, {targets.replace(' ', ', ')})"]
        pairs = [(0, 2), (1, 3)] if name in TWO else [(0, 1)]
        undo += [f"c.add_gate('CNOT_INV', {r}, {t}); c.add_gate('H_INV', {r}); c.add_gate('M', [{r}, {t}])"
                 for r, t in pairs]
        body = "\n        ".join(undo)
        qudit = f"""
    if q != 2:
        c = from_stim({prep!r} + a + " {targets}", q)
        {body}
        rec = records(c)
        assert not rec.any(), "gate followed by sdim's inverse is not the identity"
        out[a] = rec.any(axis=0)
        continue"""
    return RECORDS + f"""
out = {{}}
for a in {aliases!r}:{qudit}
    c = from_stim({prep!r} + a + " {targets}\\nMPP {STABILIZERS[name]}", q)
    out[a] = records(c).any(axis=0)
"""


SWEEP_NOTE = "Stim also takes sweep[k] as the control; sdim has no sweep bits and refuses the line."
# name -> (note, extra text of the reference, extra code of sdim)
EXTRA_REF = """
def accepts(text):
    try:
        stim.Circuit(text)
        return "accepted"
    except ValueError:
        return "refused"
"""
EXTRA_SDIM = """
def accepts(text):
    try:
        from_stim(text, q)
        return "accepted"
    except ValueError:
        return "refused"
"""
# name -> (feedback text whose records are [1, 1], sweep line, other forms Stim takes)
CONTROLLED = {
    "CX": ("X 0\nM 0\nCX rec[-1] 1\nM 1", "CX sweep[0] 1", []),
    "CY": ("X 0\nM 0\nCY rec[-1] 1\nM 1", "CY sweep[0] 1", []),
    "CZ": ("RX 1\nX 0\nM 0\nCZ rec[-1] 1\nMX 1", "CZ sweep[0] 1", ["M 0 1\nCZ rec[-1] rec[-2]"]),
    "XCZ": ("X 0\nM 0\nXCZ 1 rec[-1]\nM 1", "XCZ 1 sweep[0]", []),
    "YCZ": ("X 0\nM 0\nYCZ 1 rec[-1]\nM 1", "YCZ 1 sweep[0]", []),
}
CONTROLLED_NOTE = {
    "CX": "Unitary action agrees for CNOT, CX, ZCX (every prime q). Stim's rec[-k] feedback runs in sdim.magic only (Program and sdim.dem refuse FEEDBACK), at every prime q. " + SWEEP_NOTE,
    "CY": "Unitary action agrees; sdim.stim_io reads CY at q=2 only. Stim's rec[-k] feedback runs in sdim.magic only (Program and sdim.dem refuse FEEDBACK). " + SWEEP_NOTE,
    "CZ": "Unitary action agrees (every prime q). Stim's rec[-k] feedback runs in sdim.magic only (Program and sdim.dem refuse FEEDBACK). sdim refuses CZ between two "
          "records (a no-op in Stim). " + SWEEP_NOTE,
    "XCZ": "Unitary action agrees at q=2 (refused at odd q). Stim takes a record as the Z side "
           "(XCZ q rec[-1] is classical X feedback); sdim refuses it, only CX/CY/CZ feedback is read. " + SWEEP_NOTE,
    "YCZ": "Unitary action agrees at q=2 (refused at odd q). Stim takes a record as the Z side "
           "(YCZ q rec[-1] is classical Y feedback); sdim refuses it, only CX/CY/CZ feedback is read. " + SWEEP_NOTE,
}

for name in STABILIZERS:
    ref, code = unitary_ref(name), unitary_code(name)
    sdim_name = "sdim.stim_io.from_stim"
    if name in QUDIT_INVERSE:
        sdim_name += f" / Circuit.add_gate({ {'CX': 'CNOT', 'S': 'P', 'S_DAG': 'P_INV'}.get(name, name)!r})"
    test = T2 if name in TWO else T1
    if name == "I":
        test = "none"
    if name in CONTROLLED:
        feedback, sweep, others = CONTROLLED[name]
        ref += EXTRA_REF + f"""
out["feedback"] = records({feedback!r}).any(axis=0) * 1
out["sweep"] = accepts({sweep!r})
out["other forms"] = [accepts(t) for t in {others!r}]
"""
        code += EXTRA_SDIM + f"""
from sdim._magic_decisions import compile_decision_sampler
try:
    c = from_stim({feedback!r}, q)
except ValueError:
    out["feedback"] = "refused"
else:  # Program refuses FEEDBACK; sdim.magic runs it, and returns the records declared DECISION
    for k in range(sum(o.name in ("M", "M_X") for o in c.operations)):
        c.add_gate("DECISION", index=k, rec=k)
    got = compile_decision_sampler(c, seed=1).sample(32)[2]
    assert q == 2 or (got != 0).all()
    out["feedback"] = (got != 0).any(axis=0) * 1
out["sweep"] = accepts({sweep!r})
out["other forms"] = [accepts(t) for t in {others!r}]
"""
        add(f"stim-gate.{name}", DIFF, sdim=sdim_name, ref=ref, code=code, note=CONTROLLED_NOTE[name], test=test)
        continue
    note = ""
    if name == "II":
        note = "Refused at odd q, unlike I and II_ERROR, although it does nothing."
    elif name not in QUDIT_INVERSE:
        note = "Read at q=2 only (a product of sdim gates); sdim.stim_io refuses it at odd q."
    add(f"stim-gate.{name}", SAME, sdim=sdim_name, ref=ref, code=code, note=note, test=test)

# ---------------------------------------------------------------- SPP

for name, inverse, stabilizers in (
        ("SPP", "SPP_DAG", "!X0*Y2 !Z0*X2*Y3 X1*Y2*Z3 !Z1*Y2*X3"),
        ("SPP_DAG", "SPP", "X0*Y2 !Z0*X2*Y3 X1*Y2*Z3 !Z1*Y2*X3")):
    text = f"H 0 1\nCX 0 2 1 3\n{name} X2*Y3 !Z2\n"
    add(f"stim-gate.{name}", DIFF, sdim=f"from_stim / Circuit.add_gate({name.replace('_DAG', '_INV')!r}, pauli=...), "
        "run by sdim.magic only",
        ref=f"""
import stim
c = stim.Circuit({text!r} + "MPP {stabilizers}")
out = {{"records": c.compile_sampler(seed=1).sample(32).astype(int).any(axis=0),
       "stabilizer sampler": "runs", "dem": "runs" if stim.Circuit("{name} X0\\nI 0").detector_error_model() is not None else ""}}
""",
        code=f"""
from sdim import Circuit, Program
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim
from sdim._magic_decisions import compile_decision_sampler

def run(c):
    n = sum(o.name == "M" for o in c.operations)
    for k in range(n):
        c.add_gate("DECISION", index=k, rec=k)
    return compile_decision_sampler(c, seed=1).sample(32)[2].any(axis=0)

if q == 2:
    c = from_stim({text!r} + "MPP {stabilizers}", q)
    rec = run(c)
else:  # from_stim refuses {name} at odd q, the native gate does not
    c = Circuit(1, q)
    c.add_gate({name.replace('_DAG', '_INV')!r}, pauli="X0")
    c.add_gate({inverse.replace('_DAG', '_INV')!r}, pauli="X0")
    c.add_gate("M", 0)
    rec = run(c)
    assert not rec.any()
out = {{"records": rec}}
one = Circuit(1, q)
one.add_gate({name.replace('_DAG', '_INV')!r}, pauli="X0")
one.add_gate("M", 0)
for key, f in (("stabilizer sampler", lambda: Program(one).sample_measurements(1)),
               ("dem", lambda: DetectorErrorModel.from_circuit(one))):
    try:
        f()
        out[key] = "runs"
    except ValueError:
        out[key] = "refused"
""",
        note="Action agrees at q=2 through sdim.magic. Program (tableau and frame samplers) and sdim.dem refuse the "
             "gate, so a circuit with it has no stabilizer sampling path or compact DEM; sdim.magic returns raw "
             "records only for records declared DECISION. from_stim reads it at q=2 only (add_gate takes any prime q).",
        test="tests/test_stim_io.py::test_spp_read_from_stim_is_stims_gate")

# ---------------------------------------------------------------- measurements and resets

# basis -> (reset, a Pauli that gives outcome 1 on the reset state, measurement, correlated pair value at q=2)
BASIS = {"Z": ("R", "X", "M"), "X": ("RX", "Z", "MX"), "Y": ("RY", "X", "MY")}


def measure_ref(names, basis, reset_first):
    reset, flip, meas = BASIS[basis]
    return STIM_RECORDS + STIM_LAW + f"""
out = {{}}
for g in {names!r}:
    rec = records("{reset} 0 1\\n{flip} 0 1\\n" + g + " 0 !1\\n{meas} 0 1\\nRX 2\\nR 3\\nCX 2 3\\n" + g + " 2 3\\n")
    out[g] = {{"eigenstates, then measured again": rec[0, :4],
              "Bell pair a+b and a-b": [sorted(set(((rec[:, 4] + s * rec[:, 5]) % 2).tolist())) for s in (1, -1)],
              "Bell outcomes vary": len(set(rec[:, 4].tolist())) > 1,
              "noisy law": law("{reset} 0\\n" + g + "(0.125) 0\\nDETECTOR rec[-1]\\n{meas} 0\\nDETECTOR rec[-1]\\n")}}
"""


def measure_code(names, basis, reset_first):
    reset, flip, meas = BASIS[basis]
    return RECORDS + SDIM_LAW + f"""
bang = "!" if q == 2 else ""  # an inverted record is a qubit notion
out = {{}}
for g in {names!r}:
    c = from_stim("{reset} 0 1\\n{flip} 0 1\\n" + g + " 0 " + bang + "1\\n{meas} 0 1\\nRX 2\\nR 3\\nCX 2 3\\n" + g + " 2 3\\n", q)
    rec = records(c)
    signs = (1, -1)
    out[g] = {{"eigenstates, then measured again": rec[0, :4],
              "Bell pair a+b and a-b": [sorted(set(((rec[:, 4] + s * rec[:, 5]) % q).tolist())) for s in signs],
              "Bell outcomes vary": len(set(rec[:, 4].tolist())) > 1,
              "noisy law": law(from_stim("{reset} 0\\n" + g + "(0.125) 0\\nDETECTOR rec[-1]\\n{meas} 0\\nDETECTOR rec[-1]\\n", q))}}
    if q != 2 and "{basis}" != "Y":
        a = rec[0]
        assert a[0] != 0 and a[1] != 0, "an eigenstate with eigenvalue other than 1 was read as 0"
        if {reset_first}:
            assert a[2] == 0 and a[3] == 0, "the reset did not happen"
        else:
            assert a[1] == a[3] and a[0] == a[2], "the second measurement does not repeat the first"
        assert out[g]["Bell pair a+b and a-b"][{0 if basis == 'X' else 1}] == [0]
"""


for gate, names, basis in (("M", ["M", "MZ"], "Z"), ("MX", ["MX"], "X"), ("MY", ["MY"], "Y"),
                           ("MR", ["MR", "MRZ"], "Z"), ("MRX", ["MRX"], "X"), ("MRY", ["MRY"], "Y")):
    add(f"stim-gate.{gate}", SAME, sdim="sdim.stim_io.from_stim / Circuit.add_gate('M', 'M_X', 'RESET', 'N1')",
        ref=measure_ref(names, basis, gate.startswith("MR")), code=measure_code(names, basis, gate.startswith("MR")),
        note=("MY and MRY are read at q=2 only. " if basis == "Y" else "") +
             "Inverted targets '!' are refused at odd q. A noisy measurement M(p) is built with an ancilla; sdim has "
             "no noisy measurement gate of its own.", test=TLAW)

for gate, names, basis in (("R", ["R", "RZ"], "Z"), ("RX", ["RX"], "X"), ("RY", ["RY"], "Y")):
    reset, flip, meas = BASIS[basis]
    text = f'"RX 0\\nR 1\\nCX 0 1\\n" + g + " 0\\n{meas} 0\\nM 1\\n{reset} 2\\n{flip} 2\\n" + g + " 2\\n{meas} 2\\n"'
    body = """
    out[g] = {"reset after entangling": sorted(set(rec[:, 0].tolist())), "partner stays random": len(set(rec[:, 1].tolist())) > 1,
              "reset after flip": sorted(set(rec[:, 2].tolist()))}
"""
    add(f"stim-gate.{gate}", SAME, sdim="sdim.stim_io.from_stim / Circuit.add_gate('RESET')",
        ref=STIM_RECORDS + f"out = {{}}\nfor g in {names!r}:\n    rec = records({text}){body}",
        code=RECORDS + f"out = {{}}\nfor g in {names!r}:\n    rec = records(from_stim({text}, q)){body}" +
             "    assert out[g]['reset after entangling'] == [0] and out[g]['reset after flip'] == [0]\n",
        note="RY is read at q=2 only." if basis == "Y" else "", test=TLAW)

PAIR_BODY = """
    out[g] = {"Bell": rec[0, :2], "random, repeated": [bool((rec[:, 2] == rec[:, 3]).all()), len(set(rec[:, 2].tolist())) > 1],
              "noisy law": law(noisy)}
"""
for gate in ("MXX", "MYY", "MZZ"):
    basis = "RX" if gate != "MXX" else "R"
    text = f'"RX 0\\nR 1\\nCX 0 1\\n" + g + " 0 1\\n" + g + " !0 1\\n{basis} 2 3\\n" + g + " 2 3\\n" + g + " 2 3\\n"'
    reset = {"MXX": "RX", "MYY": "RY", "MZZ": "R"}[gate]
    noisy = f'"{reset} 0 1\\n" + g + "(0.125) 0 1\\nDETECTOR rec[-1]\\n" + g + " 0 1\\nDETECTOR rec[-1]\\n"'
    add(f"stim-gate.{gate}", SAME, sdim="sdim.stim_io.from_stim (ancilla circuit)",
        ref=STIM_RECORDS + STIM_LAW + f"""
out = {{}}
for g in ["{gate}"]:
    rec = records({text})
    noisy = {noisy}{PAIR_BODY}""",
        code=RECORDS + SDIM_LAW + f"""
out = {{}}
for g in ["{gate}"]:
    rec = records(from_stim({text}, q))
    noisy = from_stim({noisy}, q){PAIR_BODY}""",
        note="q=2 only; sdim has no Pauli-product measurement gate, from_stim builds it with an ancilla.", test=TLAW)

mpp = '"R 0 1\\nMPP X0*X1 Z0*Z1 !Y0*Y1\\nMPP X0*X1 Z0*Z0 !Z1*Z1\\n"'
mpp_noisy = '"R 0 1 2\\nMPP(0.125) Z0*Z1*Z2\\nDETECTOR rec[-1]\\n"'
MPP_BODY = """
out = {"r1": sorted(set(rec[:, 1].tolist())), "parity": sorted(set((rec[:, 0] ^ rec[:, 2]).tolist())),
       "repeat": sorted(set((rec[:, 0] ^ rec[:, 3]).tolist())), "constants": rec[0, 4:], "varies": len(set(rec[:, 0].tolist())) > 1,
       "noisy law": law(noisy)}
"""
add("stim-gate.MPP", SAME, sdim="sdim.stim_io.from_stim (ancilla circuit)",
    ref=STIM_RECORDS + STIM_LAW + f"rec = records({mpp})\nnoisy = {mpp_noisy}{MPP_BODY}",
    code=RECORDS + SDIM_LAW + f"rec = records(from_stim({mpp}, q))\nnoisy = from_stim({mpp_noisy}, q){MPP_BODY}",
    note="q=2 only; sdim has no Pauli-product measurement gate, from_stim builds it with an ancilla.", test=TLAW)

mpad = '"MPAD 0 1 1\\nMPAD 0\\n"'
mpad_noisy = '"MPAD(0.125) 1\\nDETECTOR rec[-1]\\n"'
add("stim-gate.MPAD", SAME, sdim="sdim.stim_io.from_stim (ancilla circuit)",
    ref=STIM_RECORDS + STIM_LAW + f'out = {{"records": records({mpad})[0], "noisy law": law({mpad_noisy})}}',
    code=RECORDS + SDIM_LAW +
         f'out = {{"records": records(from_stim({mpad}, q))[0], "noisy law": law(from_stim({mpad_noisy}, q))}}',
    note="q=2 only (at odd q MPAD is refused); sdim has no padding gate, from_stim uses an ancilla.",
    test="tests/test_stim_io.py::test_probabilities_above_one_half_and_repeated_qubits_are_stims")

# ---------------------------------------------------------------- noise channels


def noise_texts(line, two=False):
    """Bell pairs, the noise on the targets, pairs read back: 2 detectors (Z part, X part) per target."""
    if two:
        prep = "H 0 1\nCX 0 2 1 3\n"
        undo = [(0, 2), (1, 3)]
    else:
        prep = "H 0\nCX 0 1\n"
        undo = [(0, 1)]
    stim_text = prep + line + "\n"
    stim_text += "".join(f"CX {r} {t}\nH {r}\nM {r} {t}\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n" for r, t in undo)
    sdim_build = f"c = from_stim({prep + line!r}, q)\n" + "".join(
        f"c.add_gate('CNOT_INV', {r}, {t}); c.add_gate('H_INV', {r}); c.add_gate('M', [{r}, {t}])\n"
        "c.add_gate('DETECTOR', expr='rec[-2]'); c.add_gate('DETECTOR', expr='rec[-1]')\n" for r, t in undo)
    return stim_text, sdim_build


def noise_exact(ident, names, line, two=False, extra_ref="", extra_code="", status=SAME, note="", test=TLAW):
    """For channels whose Stim DEM is exact: both laws from the models."""
    ref, code = STIM_LAW + "out = {}\n", "from sdim.stim_io import from_stim\n" + SDIM_LAW + "out = {}\n"
    for name in names:
        stim_text, build = noise_texts(line.replace("NAME", name), two)
        ref += f"out[{name!r}] = law({stim_text!r})\n"
        code += build + f"out[{name!r}] = law(c)\n"
    add(ident, status, sdim="from_stim / Circuit.add_gate('N1' or 'N2')", ref=ref + extra_ref,
        code=code + extra_code, note=note, test=test)


def noise_sampled(ident, names, line, expected, two=False, extra_ref="", extra_code="", status=SAME, note="",
                  test=TCHAIN):
    """For channels that Stim's DEM approximates or refuses: 10^6 Stim shots against sdim's exact law."""
    ref = "import numpy as np\nimport stim\nout = {}\n" + f"expected = {expected!r}\n"
    code = "from sdim.stim_io import from_stim\n" + SDIM_LAW + "out = {}\n" + f"expected = {expected!r}\n"
    for name in names:
        stim_text, build = noise_texts(line.replace("NAME", name), two)
        ref += f"""
N = 10 ** 6
det = stim.Circuit({stim_text!r}).compile_detector_sampler(seed=1).sample(N)
freq = np.bincount(det @ (1 << np.arange(det.shape[1])), minlength=len(expected)) / N
p = np.array(expected)
out[{name!r}] = expected if (np.abs(freq - p) <= 6 * np.sqrt(p * (1 - p) / N) + 1e-12).all() else freq
"""
        code += build + f"""
got = law(c)
if q == 2:
    out[{name!r}] = expected if max(abs(a - b) for a, b in zip(got, expected)) < 1e-12 else got
else:
    out[{name!r}] = got
"""
    add(ident, status, sdim="from_stim / Circuit.add_gate('N1' or 'N2', pauli_probs=...)", ref=ref + extra_ref,
        code=code + extra_code, note=note, test=test)


noise_exact("stim-gate.X_ERROR", ["X_ERROR"], "NAME(0.125) 1", note="")
noise_exact("stim-gate.Z_ERROR", ["Z_ERROR"], "NAME(0.125) 1")
noise_exact("stim-gate.Y_ERROR", ["Y_ERROR"], "NAME(0.125) 1", note="q=2 only (no qudit Y error through from_stim).")

for gate, line, two, big in (("DEPOLARIZE1", "NAME(0.125) 1", False, "DEPOLARIZE1(0.9) 0"),
                             ("DEPOLARIZE2", "NAME(0.125) 2 3", True, "DEPOLARIZE2(0.99) 0 1")):
    noise_exact(f"stim-gate.{gate}", [gate], line, two, status=DIFF,
                extra_ref=f"""
try:
    stim.Circuit({big!r}).compile_sampler().sample(1)
    out["above full mixing"] = "accepted"
except ValueError:
    out["above full mixing"] = "refused"
""",
                extra_code=f"""
try:
    from_stim({big!r}, q)
    out["above full mixing"] = "accepted"
except ValueError:
    out["above full mixing"] = "refused"
""",
                note="Same law up to full mixing. Stim samples p up to 1; from_stim (and sdim.dem) refuse p above "
                     "1 - 1/q^2 (one qudit) or 1 - 1/q^4 (two), e.g. DEPOLARIZE1(0.9) at q=2.")

noise_exact("stim-gate.E", ["E", "CORRELATED_ERROR"], "NAME(0.125) X2 Z3", two=True,
            note="q=2 only (refused at odd q). A product on two or more qubits is built with an ancilla.")

noise_sampled("stim-gate.PAULI_CHANNEL_1", ["PAULI_CHANNEL_1"], "NAME(0.1, 0.2, 0.05) 1", [0.65, 0.05, 0.1, 0.2],
              note="q=2 only; sdim's qudit form is N1 with pauli_probs.")

# PAULI_CHANNEL_2: argument order IX IY IZ XI ... ZZ; index bits are (Z2, X2, Z3, X3).
_bits = {"I": 0, "Z": 1, "X": 2, "Y": 3}
_pairs = [a + b for a in "IXYZ" for b in "IXYZ"][1:]
_probs = [0.004 * (k + 1) for k in range(15)]
_law = [0.0] * 16
_law[0] = 1 - sum(_probs)
for _pair, _p in zip(_pairs, _probs):
    _law[_bits[_pair[0]] + 4 * _bits[_pair[1]]] = _p
noise_sampled("stim-gate.PAULI_CHANNEL_2", ["PAULI_CHANNEL_2"],
              "NAME(" + ", ".join(f"{p:.3f}" for p in _probs) + ") 2 3", _law, two=True,
              note="q=2 only; sdim's qudit form is N2 with pauli_probs or prob_dist.")

# ELSE_CORRELATED_ERROR: X2 with 0.1, else Z3 with 0.2, else X2*X3 with 0.3.
_law = [0.0] * 16
_law[2], _law[4], _law[10] = 0.1, 0.9 * 0.2, 0.9 * 0.8 * 0.3
_law[0] = 1 - sum(_law)
_three = "E(0.1) X0\nELSE_CORRELATED_ERROR(0.1) X1 X2 Z0"
noise_sampled("stim-gate.ELSE_CORRELATED_ERROR", ["ELSE_CORRELATED_ERROR"],
              "E(0.1) X2\nNAME(0.2) Z3\nNAME(0.3) X2 X3", _law, two=True, status=DIFF,
              extra_ref=f"""
try:
    stim.Circuit({_three!r}).compile_sampler().sample(1)
    out["chain on three qubits"] = "accepted"
except ValueError:
    out["chain on three qubits"] = "refused"
""",
              extra_code=f"""
try:
    from_stim({_three!r}, q)
    out["chain on three qubits"] = "accepted"
except ValueError:
    out["chain on three qubits"] = "refused"
""",
              note="Same law for a chain on at most two qubits, q=2 only. A chain that names three or more qubits is "
                   "refused: sdim noise gates act on at most two qudits.")

for gate, line, n in (("I_ERROR", "I_ERROR", "5"), ("II_ERROR", "II_ERROR", "4 5")):
    bad = f"{gate}(2) {n}"
    text = f"X 0\n{gate}(0.1) {n}\nM 0\n"
    add(f"stim-gate.{gate}", DIFF, sdim="sdim.stim_io.from_stim (ignored)",
        ref=STIM_RECORDS + f"""
c = stim.Circuit({text!r})
out = {{"record": records({text!r})[0], "num_qubits": c.num_qubits}}
try:
    stim.Circuit({bad!r})
    out["probability 2"] = "accepted"
except ValueError:
    out["probability 2"] = "refused"
""",
        code=RECORDS + f"""
c, info = from_stim({text!r}, q, return_info=True)
out = {{"record": records(c)[0], "num_qubits": info.num_qubits}}
try:
    from_stim({bad!r}, q)
    out["probability 2"] = "accepted"
except ValueError:
    out["probability 2"] = "refused"
""",
        note="A no-op in both (any q). from_stim skips the line without reading it: the qubits it names are not "
             "counted (num_qubits 1, Stim 6) and invalid probability arguments are accepted.", test=TOPT)

for gate, line, expected_ref, use, work in (
        ("HERALDED_ERASE", "HERALDED_ERASE(0.25) 0", "", 2, "L"),
        ("HERALDED_PAULI_CHANNEL_1", "HERALDED_PAULI_CHANNEL_1(0.05, 0.1, 0.05, 0.05) 0", "", 2, "L")):
    add(f"stim-gate.{gate}", MISSING,
        ref=f"""
import stim
c = stim.Circuit("R 0\\n{line}\\nM 0\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]")
out = str(c.detector_error_model(approximate_disjoint_errors=True))
""",
        code=f"""
from sdim.stim_io import from_stim
c = from_stim({line + chr(10) + 'M 0'!r}, q)
""",
        note="Noise that writes a herald bit to the record. sdim has no noise gate that appends a record; from_stim "
             "refuses it. For qudits: with probability p replace the state by the maximally mixed one (uniform "
             "X^a Z^b) and record the flag, so detectors and the DEM can use the erasure location.",
        use=use, work=work, test=TREFUSE)

# ---------------------------------------------------------------- annotations

det_text = ("R 0 1\nX 1\nX_ERROR(0.125) 0 1\nM 0 1\nDETECTOR(1, 2) rec[-2] rec[-1]\nSHIFT_COORDS(10, 0)\n"
            "DETECTOR(3) rec[-1]\nDETECTOR\n")
add("stim-gate.DETECTOR", SAME, sdim="from_stim / Circuit.add_gate('DETECTOR', expr=...)",
    ref=STIM_LAW + f"""
c = stim.Circuit({det_text!r})
out = {{"law": law({det_text!r}), "coords": [list(c.get_detector_coordinates()[i]) for i in range(c.num_detectors)],
       "noiseless shots": stim.Circuit({det_text!r}).without_noise().compile_detector_sampler().sample(4).astype(int)}}
""",
    code=SDIM_LAW + f"""
import random
import numpy as np
from sdim import Program
from sdim.stim_io import from_stim

c, info = from_stim({det_text!r}, q, return_info=True)
random.seed(1); np.random.seed(1)
quiet = from_stim({det_text.replace('X_ERROR(0.125) 0 1' + chr(10), '')!r}, q)
out = {{"law": law(c), "coords": [list(x) for x in info.detector_coords],
       "noiseless shots": Program(quiet).sample_detectors(4)[0]}}
""",
    note="Coordinates are in StimInfo, not in the Circuit. A Stim DETECTOR sums its records with coefficient 1, so "
         "at odd q a two-record check such as `rec[-1] rec[-2]` of a repeated measurement is not a parity check; "
         "write the difference with add_gate(expr=...).", test=TCOORD)

obs_text = "R 0 1\nX_ERROR(0.125) 0 1\nM 0 1\nOBSERVABLE_INCLUDE(1) rec[-1]\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-2]\n"
pauli_obs = "R 0\nOBSERVABLE_INCLUDE(0) Z0\n"
add("stim-gate.OBSERVABLE_INCLUDE", DIFF, sdim="from_stim / Circuit.add_gate('LOGICAL_OBSERVABLE', expr=...)",
    ref=STIM_LAW + f"""
out = {{"law": law({obs_text!r})}}
try:
    stim.Circuit({pauli_obs!r}).detector_error_model()
    out["Pauli targets"] = "accepted"
except ValueError:
    out["Pauli targets"] = "refused"
""",
    code=SDIM_LAW + f"""
from sdim.stim_io import from_stim
out = {{"law": law(from_stim({obs_text!r}, q))}}
try:
    from_stim({pauli_obs!r}, q)
    out["Pauli targets"] = "accepted"
except ValueError:
    out["Pauli targets"] = "refused"
""",
    note="Record targets agree. Stim's Pauli targets (OBSERVABLE_INCLUDE(k) X0 Z1) are refused. The observables are "
         "written at the end of the circuit.", test=TREFUSE)

coords_text = "QUBIT_COORDS(1, 2) 0\nSHIFT_COORDS(10, 100)\nQUBIT_COORDS(3, 4) 1\nSHIFT_COORDS(0, 1, 7)\nQUBIT_COORDS(0, 0, 0) 2\nM 0\nDETECTOR(5, 5, 5) rec[-1]\n"
for gate in ("QUBIT_COORDS", "SHIFT_COORDS"):
    add(f"stim-gate.{gate}", SAME, sdim="sdim.stim_io.from_stim(return_info=True)",
        ref=f"""
import stim
c = stim.Circuit({coords_text!r})
out = {{"qubits": {{k: v for k, v in c.get_final_qubit_coordinates().items()}}, "detectors": list(c.get_detector_coordinates()[0])}}
""",
        code=f"""
from sdim.stim_io import from_stim
c, info = from_stim({coords_text!r}, q, return_info=True)
out = {{"qubits": {{k: list(v) for k, v in info.qubit_coords.items()}}, "detectors": list(info.detector_coords[0])}}
""",
        note="Read into StimInfo; the sdim Circuit holds no coordinates.", test=TCOORD)

add("stim-gate.TICK", SAME, sdim="from_stim / Circuit.add_gate('TICK')",
    ref='import stim\nout = stim.Circuit("H 0\\nTICK\\nM 0\\nTICK\\nTICK\\n").num_ticks',
    code='from sdim.stim_io import from_stim\nc = from_stim("H 0\\nTICK\\nM 0\\nTICK\\nTICK\\n", q)\n'
         'out = sum(o.name == "TICK" for o in c.operations)', test="none")

rep = "R 0\nREPEAT 5 {\n    X_ERROR(0.125) 0\n    M 0\n    DETECTOR rec[-1]\n    R 0\n}\n"
add("stim-gate.REPEAT", DIFF, sdim="sdim.stim_io.from_stim (unrolls)",
    ref=f"""
import stim
c = stim.Circuit({rep!r})
out = {{"detectors": c.num_detectors, "stored instructions": len(c)}}
""",
    code=f"""
from sdim.stim_io import from_stim
c = from_stim({rep!r}, q)
out = {{"detectors": sum(o.name == "DETECTOR" for o in c.operations), "stored instructions": len(c.operations)}}
""",
    note="Read by unrolling (up to MAX_INSTRUCTIONS = 1e8); a Circuit has no repeat block, so memory and time grow "
         "with the count and to_stim writes it flat.", test=TCOORD, grid="read", task="loops kept folded")

# ---------------------------------------------------------------- GateData

SDIM_GATES = """
from sdim.gatedata import GateData, Gate
gd = GateData(q)

def gate(name):
    return gd.gateMap[gd.aliasMap.get(name, name)]
"""


def gd(ident, status, sref, scode, note, **kw):
    add(ident, status, sdim=kw.pop("sdim", "sdim.gatedata.GateData"), ref="import stim\n" + sref,
        code=SDIM_GATES + scode if scode else "", note=note, **kw)


gd("stim.GateData", DIFF, "g = stim.gate_data('cnot')\nout = [g.name, g.is_two_qubit_gate]",
   "g = gate('CNOT')\nout = [g.name, g.arg_count == 2]",
   "A sdim Gate holds name, arg_count, gate_id and noise defaults only, under sdim's own names (CNOT, P, M_X, N1); "
   "lower-case names are not found and most of Stim's gates (SQRT_X, ISWAP, MPP, ...) are not sdim gates.")
gd("stim.gate_data", DIFF,
   "d = stim.gate_data()\nout = [len(d), sorted(d)[:5], stim.gate_data('CZ').name]",
   "out = [len(gd.gateMap), sorted(gd.gateMap)[:5], gate('CZ').name]",
   "GateData(q).gateMap is the table of sdim's own gates (36), not Stim's 81, and has no one-name function.")
gd("stim.GateData.__eq__", SAME, "g = stim.gate_data\nout = [g('CNOT') == g('CX'), g('H') == g('X')]",
   "out = [gate('CNOT') == gate('CX'), gate('H') == gate('X')]", "")
gd("stim.GateData.__init__", DIFF, "out = stim.GateData('mz').name",
   "out = gate('MZ').name", "No Gate-by-name constructor; look up gateMap/aliasMap (case-sensitive).")
gd("stim.GateData.__repr__", SAME, "g = stim.gate_data('CZ')\nout = eval(repr(g), {'stim': stim}) == g",
   "g = gate('CZ')\nout = eval(repr(g), {'Gate': Gate}) == g", "")
gd("stim.GateData.__str__", DIFF, "out = str(stim.gate_data('H'))[:200]", "out = str(gate('H'))",
   "Stim prints the gate's documentation (description, decompositions, stabilizer generators, matrix); sdim "
   "prints 'name id'.")
gd("stim.GateData.aliases", DIFF, "out = stim.gate_data('CX').aliases",
   "out = sorted(['CNOT'] + [a for a, n in gd.aliasMap.items() if n == 'CNOT'])",
   "No property; aliasMap inverted gives sdim's aliases (CNOT, SUM, CX, C), which differ from Stim's (no ZCX).")
gd("stim.GateData.name", DIFF, "out = [stim.gate_data(n).name for n in ['CNOT', 'S', 'MX']]",
   "out = [gate(n).name for n in ['CNOT', 'S', 'MX']]", "sdim's canonical names differ (CNOT, P, M_X).")
gd("stim.GateData.is_single_qubit_gate", DIFF,
   "out = [stim.gate_data(n).is_single_qubit_gate for n in ['H', 'M', 'CX', 'DETECTOR', 'MPP', 'SPP']]",
   "out = [gate(n).arg_count == 1 for n in ['H', 'M', 'CX', 'DETECTOR']] + ['MPP' in gd.gateMap, gate('SPP').arg_count == 1]",
   "Read from arg_count; there is no property, and sdim has no MPP gate.", sdim="Gate.arg_count == 1")
gd("stim.GateData.is_two_qubit_gate", DIFF,
   "out = [stim.gate_data(n).is_two_qubit_gate for n in ['H', 'CX', 'SWAP', 'DEPOLARIZE2', 'MZZ']]",
   "out = [gate(n).arg_count == 2 for n in ['H', 'CX', 'SWAP', 'N2']] + ['MZZ' in gd.gateMap]",
   "Read from arg_count; there is no property, and sdim has no MXX/MYY/MZZ gates.", sdim="Gate.arg_count == 2")

# The matrices sdim.unitary makes; dense q x q, so not built above q = 1000.
add("stim.GateData.unitary_matrix", DIFF, sdim="sdim.unitary.generate_h_matrix / _p_ / _x_ / _z_ / _cnot_matrix",
    ref="""
import stim
def m(name):
    a = stim.gate_data(name).unitary_matrix
    return [[[round(float(z.real), 6), round(float(z.imag), 6)] for z in row] for row in a]
out = {n: m(n) for n in ["H", "S", "X", "Z", "CX", "SQRT_X"]}
""",
    code="""
from sdim import unitary as u
if q > 1000:
    raise MemoryError("a dense q x q matrix cannot be built")
def m(a):
    return [[[round(float(z.real), 6), round(float(z.imag), 6)] for z in row] for row in a]
out = {"H": m(u.generate_h_matrix(q)), "S": m(u.generate_p_matrix(q)), "X": m(u.generate_x_matrix(q)),
       "Z": m(u.generate_z_matrix(q)), "CX": m(u.generate_cnot_matrix(q))}
""",
    note="Only H, P, X, Z, CNOT, M_a, T, CS, CCZ, CH and Pauli rotations have generators, by function and not from "
         "a GateData; CNOT uses the other qubit order (big-endian), and there is no matrix for the other Stim gates. "
         "Dense q x q, so not usable at large q.", test="tests/test_gate.py::test_matrix_generation")

for member, expr, use, work, task, note in (
        ("flows", "len(stim.gate_data('H').flows)", 1, "M", "error search, regions and flows",
         "The stabilizer flows of a gate (X -> Z, ...), for qudits Weyl operator images with phases."),
        ("tableau", "str(stim.gate_data('H').tableau)", 2, "M", "error search, regions and flows",
         "The gate's Clifford tableau; sdim has no tableau-of-a-gate object. For qudits, images of X and Z in Z_q."),
        ("generalized_inverse", "stim.gate_data('R').generalized_inverse.name", 1, "S", "none",
         "The inverse used to reverse a circuit (R and M swap, noise is its own). Same table at prime q."),
        ("inverse", "stim.gate_data('S').inverse.name", 1, "S", "none",
         "The inverse gate of a unitary gate; sdim has the X_INV, H_INV, P_INV, CNOT_INV names but no lookup."),
        ("hadamard_conjugated", "stim.gate_data('CX').hadamard_conjugated().name", 1, "S", "none",
         "The gate conjugated by H on every target."),
        ("is_noisy_gate", "stim.gate_data('X_ERROR').is_noisy_gate", 1, "S", "none", "Flag: takes a noise probability."),
        ("is_reset", "stim.gate_data('MR').is_reset", 1, "S", "none", "Flag: resets its targets."),
        ("is_symmetric_gate", "stim.gate_data('CZ').is_symmetric_gate", 1, "S", "none",
         "Flag: swapping the two targets changes nothing."),
        ("is_unitary", "stim.gate_data('H').is_unitary", 1, "S", "none", "Flag: a unitary gate."),
        ("num_parens_arguments_range", "list(stim.gate_data('PAULI_CHANNEL_1').num_parens_arguments_range)", 1, "S",
         "none", "How many numeric arguments the gate takes."),
        ("produces_measurements", "stim.gate_data('MPP').produces_measurements", 1, "S", "none",
         "Flag: appends measurement records."),
        ("takes_measurement_record_targets", "stim.gate_data('CX').takes_measurement_record_targets", 1, "S", "none",
         "Flag: accepts rec[-k] targets."),
        ("takes_pauli_targets", "stim.gate_data('MPP').takes_pauli_targets", 1, "S", "none",
         "Flag: takes Pauli-product targets.")):
    add(f"stim.GateData.{member}", MISSING, ref=f"import stim\nout = {expr}",
        absent=(f"sdim.gatedata.Gate.{member}",), note=note, use=use, work=work, task=task)

# ---------------------------------------------------------------- DetectorErrorModel

# Stim's model and the same one from an sdim circuit: two independent flips, one also flips observable 0.
STIM_MODEL = """
import stim
d = stim.DetectorErrorModel("error(0.125) D0\\nerror(0.25) D1 L0\\n")

def lines(m):
    return [[i.args_copy()[0], [t.val if t.is_relative_detector_id() else m.num_detectors + t.val
                                for t in i.targets_copy() if not t.is_separator()]] for i in m.flattened() if i.type == "error"]
"""
SDIM_MODEL = """
import copy
from sdim import Circuit
from sdim.dem import DetectorErrorModel, ErrorMechanism

c = Circuit(2, q)
c.add_gate("N1", 0, noise_channel="f", prob=0.125)
c.add_gate("N1", 1, noise_channel="f", prob=0.25)
c.add_gate("M", [0, 1])
c.add_gate("DETECTOR", expr="rec[-2]")
c.add_gate("DETECTOR", expr="rec[-1]")
c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
d = DetectorErrorModel.from_circuit(c)

def lines(m):  # [probability that the line changes something, its targets]
    ms = m.mechanisms if isinstance(m, DetectorErrorModel) else m
    return [[x.probability * (q - 1) / q, sorted(x.generators[0])] for x in ms]
"""
TDEM = "tests/test_stim_io.py::test_random_noisy_circuits_have_stims_law"
TXDEM = "tests/test_magic_xdem_q2.py::test_plain_dem_reads_as_lines"


def dem(ident, status, sref, scode, note="", sdim="sdim.dem.DetectorErrorModel", **kw):
    add(ident, status, sdim=sdim, ref=STIM_MODEL + sref, code=SDIM_MODEL + scode, note=note, **kw)


def dem_missing(ident, sref, name, note, use, work, task="none"):
    add(ident, MISSING, ref=STIM_MODEL + sref, absent=(name,), note=note, use=use, work=work, task=task)


DEM_NOTE = ("A sdim model is a flat list of mechanisms plus detector/observable counts and labels: no repeat blocks, "
            "shift_detectors, coordinates, decompositions (^) or tags, and probabilities are of 'a uniform element "
            "is added' (at q=2 twice Stim's flip probability).")

dem("stim.DetectorErrorModel", DIFF,
    "out = [type(d).__name__, d.num_detectors, d.num_observables, lines(d), str(d)]",
    "out = [type(d).__name__, d.num_detectors, d.num_observables, lines(d), str(d)]",
    DEM_NOTE, test=TDEM)
dem("stim.DetectorErrorModel.__add__", DIFF,
    "s = d + d\nout = [len(s), lines(s)]",
    "s = DetectorErrorModel(q, d.num_detectors, d.num_observables, d.mechanisms + d.mechanisms)\n"
    "out = [len(s.mechanisms), lines(s)]",
    "No operator; concatenate the mechanism lists and pass the larger counts to the constructor.")
dem("stim.DetectorErrorModel.__iadd__", DIFF,
    "d += stim.DetectorErrorModel('error(0.5) D1')\nout = [lines(d), type(d).__name__]",
    "d.mechanisms += [ErrorMechanism(0.5 * q / (q - 1), [{1: 1}])]\nout = [lines(d), 'list +=']",
    "No operator; extend mechanisms (the counts are not updated).")
dem("stim.DetectorErrorModel.__eq__", SAME,
    "out = [d == d.copy(), d == stim.DetectorErrorModel('error(0.125) D0'), d != d.copy()]",
    "out = [d == copy.deepcopy(d), d == DetectorErrorModel(q, 1, 0, d.mechanisms[:1]), d != copy.deepcopy(d)]",
    "Dataclass equality over dimension, counts, mechanisms, labels and the approximate flag.")
dem("stim.DetectorErrorModel.__getitem__", DIFF,
    "out = [d[0].args_copy(), lines(d[1:]), str(d[-1])]",
    "out = [[d.mechanisms[0].probability], lines(d.mechanisms[1:]), str(d.mechanisms[-1])]",
    "Model is not indexable; index or slice model.mechanisms (a slice is a list, not a model).")
for op, sref, scode in (
        ("__mul__", "s = d * 3", "s = DetectorErrorModel(q, 2, 1, d.mechanisms * 3)"),
        ("__rmul__", "s = 3 * d", "s = DetectorErrorModel(q, 2, 1, 3 * d.mechanisms)"),
        ("__imul__", "s = d\ns *= 3", "d.mechanisms *= 3\ns = d")):
    dem(f"stim.DetectorErrorModel.{op}", DIFF, sref + "\nout = [len(s), str(s).split()[0], lines(s)]",
        scode + "\nout = [len(s.mechanisms), 'ERROR', lines(s)]",
        "No operator and no repeat block: repeat the mechanism list by hand (stored flat). A block with "
        "shift_detectors needs the detector indices rewritten.", task="loops kept folded")
dem("stim.DetectorErrorModel.__len__", DIFF,
    "d += stim.DetectorErrorModel('detector D1')\nout = len(d)", "out = len(d.mechanisms)",
    "No len(model); len(model.mechanisms) counts errors only, Stim counts every instruction and repeat block.")
dem("stim.DetectorErrorModel.__repr__", SAME, "out = eval(repr(d), {'stim': stim}) == d",
    "out = eval(repr(d), {'DetectorErrorModel': DetectorErrorModel, 'ErrorMechanism': ErrorMechanism}) == d",
    "")
dem("stim.DetectorErrorModel.__str__", DIFF, "out = str(d).splitlines()",
    """
if q == 2:
    from sdim.magic import detector_error_model_text
    out = [str(d).splitlines(), detector_error_model_text(c).splitlines()]
else:
    out = str(d).splitlines()
""",
    "str(model) is sdim's .qdem text (DIMENSION header, ERROR(p) D0=v). Stim's text, at q=2 only, comes from "
    "sdim.magic.detector_error_model_text(circuit), made from the circuit and not from the model.", test=TDEM)
dem("stim.DetectorErrorModel.__init__", DIFF,
    "m = stim.DetectorErrorModel('repeat 2 {\\n error(0.125) D0 ^ D1\\n shift_detectors 2\\n}\\nlogical_observable L0')\n"
    "out = [m.num_detectors, m.num_observables, lines(m)]",
    """
if q == 2:
    from sdim.magic import read_xdem
    m = read_xdem('repeat 2 {\\n error(0.125) D0 ^ D1\\n shift_detectors 2\\n}\\nlogical_observable L0')
    out = [m.num_detectors, m.num_observables, [[x.p, sorted(x.targets)] for x in m.lines]]
else:
    import pathlib
    pathlib.Path("m.qdem").write_text(f"DIMENSION {q}\\nDETECTORS 2\\nOBSERVABLES 1\\nERROR(0.25) D0=1 D1=1\\n")
    m = DetectorErrorModel.read_from_file("m.qdem")
    out = [m.num_detectors, m.num_observables, lines(m)]
""",
    "DetectorErrorModel(...) takes counts and mechanism objects, not text. Stim DEM text is read by "
    "sdim.magic.read_xdem at q=2 into an XdemModel (flattened, ^ combined, tags dropped; .to_dem() gives a sdim "
    "model); at odd q only sdim's .qdem format through read_from_file.",
    sdim="sdim.magic.read_xdem / DetectorErrorModel.read_from_file", test=TXDEM)
dem("stim.DetectorErrorModel.append", DIFF,
    "d.append('error', 0.25, [stim.target_relative_detector_id(0), stim.target_logical_observable_id(0)])\n"
    "out = [lines(d), d.num_errors]",
    "d.mechanisms.append(ErrorMechanism(0.25 * q / (q - 1), [{0: 1, 2: 1}]))\nout = [lines(d), len(d.mechanisms)]",
    "No append(instruction, args, targets, tag); append an ErrorMechanism (errors only; detector/observable "
    "counts are attributes set by hand).")
dem_missing("stim.DetectorErrorModel.approx_equals",
            "out = d.approx_equals(stim.DetectorErrorModel('error(0.1250001) D0\\nerror(0.25) D1 L0'), atol=1e-4)",
            "sdim.dem.DetectorErrorModel.approx_equals",
            "Equality with a probability tolerance; == on sdim models is exact. For qudits also compare the "
            "generator coefficients up to a unit of Z_q.", 1, "S")
dem("stim.DetectorErrorModel.clear", DIFF, "d.clear()\nout = [len(d), d.num_detectors]",
    "d.mechanisms.clear()\nout = [len(d.mechanisms), d.num_detectors]",
    "d.mechanisms.clear() removes the errors but keeps the detector and observable counts.")

# The rates of a sampled batch against the model's, so that both tools give the expected list.
RATES = """
def rates(det, obs, N):
    got = [float((det[:, 0] != 0).mean()), float((det[:, 1] != 0).mean()), float((obs[:, 0] != 0).mean())]
    want = [0.125, 0.25, 0.25]
    ok = all(abs(g - w) < 6 * (w * (1 - w) / N) ** 0.5 for g, w in zip(got, want))
    return want if ok else got
"""
dem("stim.DetectorErrorModel.compile_sampler", SAME,
    RATES + "det, obs, _ = d.compile_sampler(seed=3).sample(200000)\n"
            "again = d.compile_sampler(seed=3).sample(200000)\n"
            "out = [rates(det, obs, 200000), bool((again[0] == det).all())]",
    RATES + "det, obs = d.compile_sampler(seed=3).sample(200000)\n"
            "again = d.compile_sampler(seed=3).sample(200000)\n"
            "out = [rates(det, obs, 200000), bool((again[0] == det).all())]",
    "", sdim="DetectorErrorModel.compile_sampler(seed, fast, dtype)",
    test="tests/test_dem_sampler_compiled.py::test_sample_into_reuses_buffers_and_continues_the_stream",
    grid="dem_setup")
dem("stim.DetectorErrorModel.copy", DIFF,
    "m = d.copy()\nm.append('error', 0.5, [stim.target_relative_detector_id(0)])\nout = [len(d), len(m), 'copy']",
    "m = copy.deepcopy(d)\nm.mechanisms.append(ErrorMechanism(0.5, [{0: 1}]))\n"
    "out = [len(d.mechanisms), len(m.mechanisms), 'copy.deepcopy']",
    "No copy() method; copy.deepcopy (copy.copy would share the mechanism list).")
dem_missing("stim.DetectorErrorModel.diagram", "out = str(d.diagram('matchgraph-svg'))[:4]",
            "sdim.dem.DetectorErrorModel.diagram",
            "Draws the matching graph. For qudits the same graph with coefficients on the edge ends.", 2, "M", "error search, regions and flows")

flat = "R 0\nREPEAT 3 {\n    X_ERROR(0.125) 0\n    M 0\n    DETECTOR rec[-1]\n    R 0\n}\n"
add("stim.DetectorErrorModel.flattened", DIFF, sdim="sdim.dem.DetectorErrorModel (always flat)",
    ref=f"""
import stim
m = stim.Circuit({flat!r}).detector_error_model()
f = m.flattened()
out = {{"errors": [i.args_copy()[0] for i in f if i.type == "error"], "detectors": f.num_detectors, "had repeat": "repeat" in str(m)}}
""",
    code=f"""
from sdim.stim_io import from_stim
from sdim.dem import DetectorErrorModel
m = DetectorErrorModel.from_circuit(from_stim({flat!r}, q))
out = {{"errors": [x.probability * (q - 1) / q for x in m.mechanisms], "detectors": m.num_detectors, "had repeat": "repeat" in str(m)}}
""",
    note="There is nothing to flatten and no method: from_circuit unrolls, so a model never holds a repeat block "
         "(had repeat is False in sdim, True in Stim).", task="loops kept folded", test=TDEM)
dem("stim.DetectorErrorModel.from_file", DIFF,
    "d.to_file('m.dem')\nm = stim.DetectorErrorModel.from_file('m.dem')\nout = [lines(m), 'm == d', m == d]",
    """
if q == 2:
    import pathlib
    from sdim.magic import XdemModel
    pathlib.Path("m.dem").write_text("error(0.125) D0\\nerror(0.25) D1 L0\\n")
    m = XdemModel.from_file("m.dem")
    out = [[[x.p, sorted(x.targets)] for x in m.lines], type(m).__name__]
else:
    d.write_to_file("m.qdem")
    m = DetectorErrorModel.read_from_file("m.qdem")
    out = [lines(m), 'm == d', m == d]
""",
    "read_from_file reads sdim's .qdem only. A Stim .dem file is read at q=2 by sdim.magic.XdemModel.from_file "
    "(another class; to_dem() converts).", sdim="XdemModel.from_file / DetectorErrorModel.read_from_file",
    test=TXDEM)
coords = "M 0 1\nDETECTOR(1, 2) rec[-2]\nDETECTOR rec[-1]\n"
add("stim.DetectorErrorModel.get_detector_coordinates", DIFF,
    sdim="from_stim(return_info=True).detector_coords / read_xdem(text).detector_coords",
    ref=f"""
import stim
m = stim.Circuit({coords!r}).detector_error_model()
out = {{"all": m.get_detector_coordinates(), "only 0": m.get_detector_coordinates(only=[0]), "from": "model"}}
""",
    code=f"""
from sdim.stim_io import from_stim
info = from_stim({coords!r}, q, return_info=True)[1]
all_ = {{i: list(x) for i, x in enumerate(info.detector_coords)}}
out = {{"all": all_, "only 0": {{i: all_[i] for i in [0]}}, "from": "StimInfo"}}
""",
    note="A sdim DetectorErrorModel holds no coordinates (and no only= query): take them from StimInfo, or at q=2 "
         "from read_xdem of DEM text, where they are strings and undeclared detectors are absent.",
    test=TCOORD)
dem("stim.DetectorErrorModel.num_detectors", SAME, "out = d.num_detectors", "out = d.num_detectors", "", test=TDEM)
add("stim.DetectorErrorModel.num_observables", SAME, sdim="DetectorErrorModel.num_observables",
    ref='import stim\nout = stim.Circuit("M 0\\nOBSERVABLE_INCLUDE(2) rec[-1]").detector_error_model().num_observables',
    code='from sdim.stim_io import from_stim\nfrom sdim.dem import DetectorErrorModel\n'
         'out = DetectorErrorModel.from_circuit(from_stim("M 0\\nOBSERVABLE_INCLUDE(2) rec[-1]", q)).num_observables',
    note="", test=TDEM)
dep = "DEPOLARIZE1(0.125) 0 \nH 1\nCX 1 0\nM 0\nDETECTOR rec[-1]\n"
add("stim.DetectorErrorModel.num_errors", DIFF, sdim="len(DetectorErrorModel.mechanisms)",
    ref='import stim\nc = stim.Circuit("R 0 1\\nDEPOLARIZE1(0.125) 0\\nM 0\\nMX 1\\nDETECTOR rec[-2]\\nOBSERVABLE_INCLUDE(0) rec[-2]")\n'
        'm = stim.Circuit("RX 0\\nDEPOLARIZE2(0.125) 0 1\\nMX 0\\nDETECTOR rec[-1]\\nM 1\\nDETECTOR rec[-1]").detector_error_model() if False else '
        'stim.Circuit("R 0 1\\nH 0\\nCX 0 1\\nDEPOLARIZE1(0.125) 0\\nCX 0 1\\nH 0\\nM 0 1\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]").detector_error_model()\n'
        'out = m.num_errors',
    code='from sdim.stim_io import from_stim\nfrom sdim.dem import DetectorErrorModel\n'
         'c = from_stim("R 0 1\\nH 0\\nCX 0 1\\nDEPOLARIZE1(0.125) 0", q)\n'
         'c.add_gate("CNOT_INV", 0, 1); c.add_gate("H_INV", 0); c.add_gate("M", [0, 1])\n'
         'c.add_gate("DETECTOR", expr="rec[-2]"); c.add_gate("DETECTOR", expr="rec[-1]")\n'
         'out = len(DetectorErrorModel.from_circuit(c).mechanisms)',
    note="No property. A depolarizing gate is one subgroup mechanism in sdim and several errors in Stim (here 1 "
         "against 3); to_lines() gives the line count at small q.", test=TDEM)
dem_missing("stim.DetectorErrorModel.rounded", "out = str(d.rounded(1))", "sdim.dem.DetectorErrorModel.rounded",
            "A copy with probabilities rounded to n digits, for comparing models and for files.", 1, "S")
dem_missing("stim.DetectorErrorModel.shortest_graphlike_error",
            "m = stim.DetectorErrorModel('error(0.1) D0\\nerror(0.1) D0 D1\\nerror(0.1) D1 L0')\n"
            "out = len(m.shortest_graphlike_error())",
            "sdim.dem.DetectorErrorModel.shortest_graphlike_error",
            "The fewest graphlike errors that flip a logical with no detector: the code distance check. For qudits "
            "a shortest path over Z_q with coefficients.", 2, "M", "error search, regions and flows")
dem("stim.DetectorErrorModel.to_file", DIFF,
    "d.to_file('m.dem')\nout = open('m.dem').read().splitlines()",
    """
if q == 2:
    from sdim.magic import detector_error_model_text
    with open("m.dem", "w") as f:
        f.write(detector_error_model_text(c))
else:
    d.write_to_file("m.qdem")
out = [open("m.dem" if q == 2 else "m.qdem").read().splitlines()]
""",
    "write_to_file writes sdim's .qdem, which Stim cannot read. At q=2 a Stim .dem is written from the circuit "
    "with sdim.magic.detector_error_model_text and your own file write.",
    sdim="DetectorErrorModel.write_to_file", test=TDEM)
dem("stim.DetectorErrorModel.without_tags", DIFF,
    "m = stim.DetectorErrorModel('error[a](0.125) D0').without_tags()\nout = [str(m), 'DetectorErrorModel']",
    """
if q == 2:
    from sdim.magic import read_xdem
    out = [read_xdem('error[a](0.125) D0').to_text(), 'XdemModel']
else:
    out = [str(d), 'DetectorErrorModel']
""",
    "sdim models have no tags, so there is nothing to strip; read_xdem of tagged Stim text drops them "
    "(to_text() then writes no tags).", sdim="sdim.magic.read_xdem(text).to_text()",
    test="tests/test_magic_xdem_q2.py::test_tagged_dem_texts_read_as_stims_lines")

# ---------------------------------------------------------------- DEM instructions, repeat blocks, targets

dem("stim.DemInstruction", DIFF,
    "i = d[0]\nout = [type(i).__name__, i.type, i.args_copy(), [t.val for t in i.targets_copy()]]",
    "i = d.mechanisms[0]\nout = [type(i).__name__, i.probability, i.generators, i.source]",
    "sdim.dem.ErrorMechanism is the only instruction: (probability, generators {target: coefficient}, source, table). "
    "No detector/logical_observable/shift_detectors instructions and no tag.", sdim="sdim.dem.ErrorMechanism")
dem("stim.DemInstruction.__eq__", SAME, "out = [d[0] == d.copy()[0], d[0] == d[1]]",
    "out = [d.mechanisms[0] == copy.deepcopy(d).mechanisms[0], d.mechanisms[0] == d.mechanisms[1]]",
    "Compares probability, generators, source and table.", sdim="ErrorMechanism.__eq__")
dem("stim.DemInstruction.__init__", DIFF,
    "i = stim.DemInstruction('error', [0.25], [stim.target_relative_detector_id(1)], tag='t')\n"
    "out = [i.args_copy(), [t.val for t in i.targets_copy()], i.tag]",
    "i = ErrorMechanism(0.25, [{1: 1}], 't')\nout = [[i.probability], sorted(i.generators[0]), i.source]",
    "ErrorMechanism(probability, generators, source, table): no type argument (errors only), no tag (source is a "
    "comment string).", sdim="sdim.dem.ErrorMechanism")
dem("stim.DemInstruction.__repr__", SAME, "out = eval(repr(d[0]), {'stim': stim}) == d[0]",
    "out = eval(repr(d.mechanisms[0]), {'ErrorMechanism': ErrorMechanism}) == d.mechanisms[0]", "",
    sdim="ErrorMechanism.__repr__")
dem("stim.DemInstruction.__str__", DIFF, "out = str(d[0])",
    "out = [str(d.mechanisms[0]), str(d).splitlines()[3]]",
    "str(mechanism) is its repr; the line form exists only inside str(model), as 'ERROR(p) D0=1 # source'.",
    sdim="str(DetectorErrorModel)")
dem("stim.DemInstruction.args_copy", DIFF, "out = d[0].args_copy()", "out = [d.mechanisms[0].probability]",
    "Read .probability (one number; no detector coordinates). At q=2 it is twice Stim's argument (0.25 for 0.125).",
    sdim="ErrorMechanism.probability")
dem("stim.DemInstruction.targets_copy", DIFF,
    "out = [[repr(t) for t in d[1].targets_copy()]]", "out = [d.mechanisms[1].generators]",
    "Targets are ints (observable k is num_detectors + k) with a coefficient in Z_q, in one dict per generator.",
    sdim="ErrorMechanism.generators")
dem_missing("stim.DemInstruction.tag", "out = stim.DetectorErrorModel('error[x](0.1) D0')[0].tag",
            "sdim.dem.ErrorMechanism.tag",
            "A user string on each instruction; source is a comment that names the noise gate.", 1, "S")
dem_missing("stim.DemInstruction.target_groups",
            "out = [[t.val for t in g] for g in stim.DetectorErrorModel('error(0.1) D0 D1 ^ D2')[0].target_groups()]",
            "sdim.dem.ErrorMechanism.target_groups",
            "The parts of a decomposed error (separated by ^), used by matching decoders. sdim keeps no "
            "decomposition (to_lines splits a mechanism into independent lines). For qudits each part needs its "
            "coefficient vector and the parts must sum to the mechanism.", 2, "M")
dem_missing("stim.DemInstruction.type", "out = [i.type for i in stim.DetectorErrorModel('error(0.1) D0\\ndetector D0')]",
            "sdim.dem.ErrorMechanism.type",
            "The instruction kind; sdim has only errors, so there is nothing to tell apart.", 1, "S")

REPEAT_MODEL = "r = stim.DetectorErrorModel('repeat 3 {\\n    error(0.125) D0\\n    shift_detectors 1\\n}')[0]\n"
for ident, expr, use, work, what in (
        ("stim.DemRepeatBlock", "[type(r).__name__, r.repeat_count]", 2, "M", "A repeated block inside a model, so "
         "that r rounds cost one block of memory"),
        ("stim.DemRepeatBlock.__eq__", "r == r", 1, "S", "Equality of repeat blocks"),
        ("stim.DemRepeatBlock.__init__", "stim.DemRepeatBlock(2, stim.DetectorErrorModel('error(0.1) D0')).repeat_count",
         1, "S", "Builds a repeat block"),
        ("stim.DemRepeatBlock.__repr__", "repr(r)", 1, "S", "repr of a repeat block"),
        ("stim.DemRepeatBlock.body_copy", "str(r.body_copy())", 1, "S", "The block's body as a model"),
        ("stim.DemRepeatBlock.repeat_count", "r.repeat_count", 2, "S", "The number of repetitions"),
        ("stim.DemRepeatBlock.type", "r.type", 1, "S", "The kind 'repeat'")):
    add(ident, MISSING, ref=f"import stim\n{REPEAT_MODEL}out = {expr}", absent=("sdim.dem.DemRepeatBlock",),
        note=what + "; sdim models are flat lists (read_xdem unrolls repeat blocks). Same for qudits.",
        use=use, work=work, task="loops kept folded")

dem("stim.DemTarget", DIFF, "out = [repr(t) for t in d[1].targets_copy()]",
    "out = [sorted(d.mechanisms[1].generators[0])]",
    "No target class: detector i is the int i, observable k the int num_detectors + k; no separator.",
    sdim="int keys of ErrorMechanism.generators")
dem("stim.DemTarget.__eq__", SAME,
    "a, b = d[0].targets_copy()[0], d[1].targets_copy()[1]\nout = [a == stim.DemTarget('D0'), a == b]",
    "a, b = sorted(d.mechanisms[0].generators[0])[0], sorted(d.mechanisms[1].generators[0])[1]\n"
    "out = [a == 0, a == b]", "Plain int equality (D0 is 0, L0 is num_detectors).", sdim="int ==")
dem_missing("stim.DemTarget.__init__", "out = str(stim.DemTarget('L3'))", "sdim.dem.DemTarget",
            "Parses 'D3', 'L0' or '^' into a target; sdim has only ints, whose meaning depends on num_detectors.", 1, "S")
dem_missing("stim.DemTarget.__repr__", "out = repr(d[0].targets_copy()[0])", "sdim.dem.DemTarget",
            "repr of a typed target; an int does not say detector or observable.", 1, "S")
dem("stim.DemTarget.__str__", DIFF, "out = [str(t) for t in d[1].targets_copy()]",
    "out = [w.split('=')[0] for w in str(d).splitlines()[4].split() if '=' in w]\nassert out",
    "No str of one target; only str(model) writes D0 / L0 tokens (each with =coefficient).",
    sdim="str(DetectorErrorModel)")
for ident, sref, scode, note, sdim in (
        ("is_logical_observable_id", "out = [t.is_logical_observable_id() for t in d[1].targets_copy()]",
         "out = [t >= d.num_detectors for t in sorted(d.mechanisms[1].generators[0])]",
         "Compare the int with num_detectors.", "t >= dem.num_detectors"),
        ("is_relative_detector_id", "out = [t.is_relative_detector_id() for t in d[1].targets_copy()]",
         "out = [t < d.num_detectors for t in sorted(d.mechanisms[1].generators[0])]",
         "Compare the int with num_detectors; indices are absolute, never relative.", "t < dem.num_detectors"),
        ("logical_observable_id", "out = str(stim.DemTarget.logical_observable_id(0))", "out = d.num_detectors + 0",
         "The int num_detectors + k, which depends on the model.", "dem.num_detectors + k"),
        ("relative_detector_id", "out = str(stim.DemTarget.relative_detector_id(1))", "out = sorted({1: 1})[0]\n"
         "assert any(out in m.generators[0] for m in d.mechanisms)", "The int i itself.", "int i"),
        ("val", "out = [t.val for t in d[1].targets_copy()]",
         "out = [t if t < d.num_detectors else t - d.num_detectors for t in sorted(d.mechanisms[1].generators[0])]",
         "The int, minus num_detectors for an observable; computed by hand.", "int keys of generators")):
    dem(f"stim.DemTarget.{ident}", DIFF, sref, scode, note, sdim=sdim)
for ident, sref, note in (
        ("is_separator", "out = [t.is_separator() for t in stim.DetectorErrorModel('error(0.1) D0 ^ D1')[0].targets_copy()]",
         "Tells the ^ separator apart; sdim keeps no decompositions."),
        ("separator", "out = str(stim.DemTarget.separator())",
         "The ^ target of a decomposed error; sdim keeps no decompositions.")):
    dem_missing(f"stim.DemTarget.{ident}", sref, "sdim.dem.DemTarget", note, 1, "M")

EXPLAIN = ("c = stim.Circuit('R 0\\nX_ERROR(0.1) 0\\nM 0\\nDETECTOR(4, 5) rec[-1]')\n"
           "t = c.explain_detector_error_model_errors()[0].dem_error_terms[0]\n")
for ident, expr in (("", "[type(t).__name__, t.coords]"),
                    (".__init__", "stim.DemTargetWithCoords(stim.DemTarget('D0'), [1.0]).coords"),
                    (".coords", "t.coords"), (".dem_target", "str(t.dem_target)")):
    add(f"stim.DemTargetWithCoords{ident}", MISSING, ref=f"import stim\n{EXPLAIN}out = {expr}",
        absent=("sdim.dem.DemTargetWithCoords",),
        note="A target with its coordinates, as error explanations report it. sdim has the coordinates only as "
             "StimInfo.detector_coords[i] and no error explanation that pairs them. Same for qudits.",
        use=1, work="S")

# ---------------------------------------------------------------- CompiledDemSampler

TFIRED = "tests/test_dem_fired.py::test_replay_reproduces_the_sampled_rows"
dem("stim.CompiledDemSampler", DIFF,
    "s = d.compile_sampler(seed=1)\ndet, obs, err = s.sample(100)\nout = [type(s).__name__, det.shape, obs.shape, det.dtype.name, err]",
    "s = d.compile_sampler(seed=1)\ndet, obs = s.sample(100)\nout = [type(s).__name__, det.shape, obs.shape, det.dtype.name, None]",
    "sdim.dem.CompiledDemSampler: values mod q as int64 (Stim bool); see its methods.",
    sdim="sdim.dem.CompiledDemSampler", test=TFIRED)
dem("stim.CompiledDemSampler.sample", DIFF,
    "s = d.compile_sampler(seed=1)\ndet, obs, err = s.sample(100, return_errors=True)\n"
    "d2, o2, _ = d.compile_sampler(seed=9).sample(100, recorded_errors_to_replay=err)\n"
    "packed = d.compile_sampler(seed=1).sample(100, bit_packed=True)[0]\n"
    "out = [bool((d2 == det).all() and (o2 == obs).all()), packed.shape, err.shape]",
    "s = d.compile_sampler(seed=1)\ndet, obs, fired = s.sample(100, return_fired=True)\n"
    "d2, o2 = s.apply_fired(fired)\n"
    "packed = d.compile_sampler(seed=1).sample(100, bit_packed=True)[0] if q == 2 else None\n"
    "out = [bool((d2 == det).all() and (o2 == obs).all()), None if packed is None else packed.shape, fired.offsets.shape]",
    "Stim's return_errors (bool matrix shots x errors) is return_fired (FiredMechanisms in CSR form, with the drawn "
    "coefficients); recorded_errors_to_replay is apply_fired; bit_packed at q=2 only. sdim adds postselect.",
    sdim="CompiledDemSampler.sample(shots, return_fired, postselect, bit_packed) / apply_fired",
    test=TFIRED, grid="dem_sample")
add("stim.CompiledDemSampler.sample_write", MISSING,
    ref=STIM_MODEL + "d.compile_sampler(seed=1).sample_write(5, det_out_file='d.01', obs_out_file='o.01')\n"
                     "out = len(open('d.01').read().splitlines())",
    absent=("sdim.dem.CompiledDemSampler.sample_write",),
    note="Samples straight to det/obs/error files (01, b8, r8, dets) and replays errors from a file. For qudits "
         "the formats need values mod q (csv or uint8/16/32 rows); numpy.save covers part of it by hand.",
    use=2, work="S")

# ---------------------------------------------------------------- samplers of a circuit

CIRCUIT = "R 0 1\\nX 1\\nX_ERROR(0.25) 0\\nM 0 1\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]\\nOBSERVABLE_INCLUDE(0) rec[-1]"
STIM_C = f"import stim\nc = stim.Circuit('{CIRCUIT}')\n"
SDIM_C = ("import random\nimport numpy as np\nfrom sdim import Program\nfrom sdim.dem import DetectorErrorModel\n"
          f"from sdim.stim_io import from_stim\nc = from_stim('{CIRCUIT}', q)\nrandom.seed(1); np.random.seed(1)\n")
TDET = "tests/test_sample_detectors_dem.py::test_values_are_shifts_from_the_noiseless_values"
TMEAS = "tests/test_frame_arrays.py::test_same_seeds_give_the_same_arrays"
TPACK = "tests/test_frame_events.py::test_values_equal_frame_kernels"


def smp(ident, sref, scode, note, sdim, **kw):
    add(ident, DIFF, sdim=sdim, ref=STIM_C + sref, code=SDIM_C + scode, note=note, **kw)


smp("stim.CompiledDetectorSampler",
    "s = c.compile_detector_sampler(seed=1)\nx = s.sample(64)\nout = [type(s).__name__, x.shape, x.dtype.name]",
    "p = Program(c)\ndet, obs = p.sample_detectors(64)\nout = [type(p).__name__, det.shape, det.dtype.name]",
    "No compiled sampler object: call Program.sample_detectors (which keeps its build between calls), or compile "
    "DetectorErrorModel.from_circuit(c).compile_sampler(seed).", "Program.sample_detectors", test=TDET,
    grid="frame_setup")
smp("stim.CompiledDetectorSampler.__init__",
    "a = c.compile_detector_sampler(seed=5).sample(64)\nb = c.compile_detector_sampler(seed=5).sample(64)\n"
    "out = [bool((a == b).all()), 'seed=']",
    "a = DetectorErrorModel.from_circuit(c).compile_sampler(seed=5).sample(64)\n"
    "b = DetectorErrorModel.from_circuit(c).compile_sampler(seed=5).sample(64)\n"
    "out = [bool((a[0] == b[0]).all()), 'DEM sampler seed=']",
    "The frame sampler takes no seed (seed random and numpy.random globally); a seeded object exists only for the "
    "DEM sampler.", "DetectorErrorModel.from_circuit(c).compile_sampler(seed)", grid="frame_setup")
add("stim.CompiledDetectorSampler.__repr__", MISSING,
    ref=STIM_C + "out = repr(c.compile_detector_sampler())[:30]", absent=("sdim.program.CompiledDetectorSampler",),
    note="repr of the sampler object; sdim has no detector sampler object for a circuit.", use=1, work="S")
smp("stim.CompiledDetectorSampler.sample",
    "s = c.compile_detector_sampler(seed=1)\ndet, obs = s.sample(4000, separate_observables=True)\n"
    "both = s.sample(10, append_observables=True)\n"
    "out = [bool(abs(det[:, 0].mean() - 0.25) < 0.05), int(det[:, 1].sum()), int(obs.sum()), both.shape]",
    "det, obs = Program(c).sample_detectors(4000)\nboth = np.hstack([det, obs])[:10]\n"
    "out = [bool(abs((det[:, 0] != 0).mean() - 0.25) < 0.05), int(det[:, 1].sum()), int(obs.sum()), both.shape]",
    "Always returns (detectors, observables) as int64 values mod q: no prepend_observables, append_observables, "
    "separate_observables, dets_out or obs_out. sdim adds chunk_size, dtype, method, reference.",
    "Program.sample_detectors(shots, bit_packed=...)", test=TDET, grid="frame_sample")
smp("stim.CompiledDetectorSampler.sample_bit_packed",
    "x = c.compile_detector_sampler(seed=1).sample_bit_packed(64, append_observables=True)\n"
    "out = [x.shape, x.dtype.name]",
    "det, obs = Program(c).sample_detectors(64, bit_packed=True)\nout = [det.shape, det.dtype.name]",
    "bit_packed=True of sample_detectors, q=2 only; no prepend_observables / append_observables.",
    "Program.sample_detectors(shots, bit_packed=True)", test=TPACK, grid="frame_sample")
add("stim.CompiledDetectorSampler.sample_write", MISSING,
    ref=STIM_C + "c.compile_detector_sampler(seed=1).sample_write(5, filepath='d.01')\n"
                 "out = len(open('d.01').read().splitlines())",
    absent=("sdim.program.Program.sample_write",),
    note="Writes detection events (and observables) to a file in 01, b8, r8, ptb64 or dets format, the input of "
         "external decoders. For qudits a values-mod-q format is needed.", use=2, work="S")

smp("stim.CompiledMeasurementSampler",
    "s = c.compile_sampler(seed=1)\nout = [type(s).__name__, s.sample(64).shape, s.sample(1).dtype.name]",
    "p = Program(c)\nx = p.sample_measurements(64)\nout = [type(p).__name__, x.shape, x.dtype.name]",
    "No sampler object: Program.sample_measurements. Columns include one per RESET as well as per M/M_X, so drop "
    "the reset columns to get Stim's records (here 4 columns, Stim 2).", "Program.sample_measurements",
    test=TMEAS, grid="measure_sample")
smp("stim.CompiledMeasurementSampler.__init__",
    "a = c.compile_sampler(seed=5, skip_reference_sample=False, reference_sample=None).sample(64)\n"
    "b = c.compile_sampler(seed=5).sample(64)\nout = [bool((a == b).all()), 'per-object seed']",
    "random.seed(5); np.random.seed(5)\na = Program(c).sample_measurements(64)\n"
    "random.seed(5); np.random.seed(5)\nb = Program(c).sample_measurements(64)\n"
    "out = [bool((a == b).all()), 'global seeds']",
    "No skip_reference_sample, reference_sample or seed: the generators of random and numpy.random are seeded "
    "globally (reference= only chooses the engine of the noiseless shot).", "Program.sample_measurements",
    test=TMEAS)
add("stim.CompiledMeasurementSampler.__repr__", MISSING,
    ref=STIM_C + "out = repr(c.compile_sampler())[:30]", absent=("sdim.program.CompiledMeasurementSampler",),
    note="repr of the sampler object; sdim has no measurement sampler object.", use=1, work="S")
smp("stim.CompiledMeasurementSampler.sample",
    "x = c.compile_sampler(seed=1).sample(4000)\nout = [bool(abs(x[:, 0].mean() - 0.25) < 0.05), int(x[:, 1].sum()), x.shape[1]]",
    "x = Program(c).sample_measurements(4000)\nout = [bool(abs((x[:, -2] != 0).mean() - 0.25) < 0.05), int(x[:, -1].sum()) , x.shape[1]]",
    "int64 values mod q, one column per M, M_X and RESET (Stim: per measurement).",
    "Program.sample_measurements(shots, bit_packed=...)", test=TMEAS, grid="measure_sample")
smp("stim.CompiledMeasurementSampler.sample_bit_packed",
    "x = c.compile_sampler(seed=1).sample_bit_packed(64)\nout = [x.shape, x.dtype.name, x.max() <= 3]\nout[2] = bool(out[2])",
    "x = Program(c).sample_measurements(64, bit_packed=True)\nout = [x.shape, x.dtype.name, bool(x.max() <= 3)]",
    "bit_packed=True of sample_measurements, q=2 only; the packed bits include the RESET columns.",
    "Program.sample_measurements(shots, bit_packed=True)", test=TPACK, grid="measure_sample")
add("stim.CompiledMeasurementSampler.sample_write", MISSING,
    ref=STIM_C + "c.compile_sampler(seed=1).sample_write(5, filepath='m.01')\nout = len(open('m.01').read().splitlines())",
    absent=("sdim.program.Program.sample_write",),
    note="Writes measurement records to a file (01, b8, r8, ...). For qudits a values-mod-q format is needed.",
    use=1, work="S")

CONV = STIM_C + "import numpy as np\nm = np.array([[0, 1], [1, 1]], dtype=bool)\n"
for ident, sref, use, work, note in (
        ("", "v = c.compile_m2d_converter()\nout = [type(v).__name__, v.convert(measurements=m, append_observables=True)]",
         2, "M", "Turns measured records (from hardware or another simulator) into detection events and observable "
                 "flips. For qudits: evaluate each detector expression mod q on the records minus the reference."),
        (".__init__", "v = stim.CompiledMeasurementsToDetectionEventsConverter(c, skip_reference_sample=False)\n"
                      "out = v.convert(measurements=m, append_observables=False)",
         2, "M", "Compiles the converter (computes the reference sample unless skip_reference_sample). sdim "
                 "evaluates detectors only inside its samplers."),
        (".__repr__", "out = repr(c.compile_m2d_converter())[:30]", 1, "S", "repr of the converter object."),
        (".convert", "out = c.compile_m2d_converter().convert(measurements=m, separate_observables=True)", 2, "M",
         "convert(measurements, sweep_bits, separate_observables, append_observables, bit_packed) on arrays; "
         "needed to decode experimental shots. For qudits values mod q; no sweep bits in sdim."),
        (".convert_file", "open('m.01', 'w').write('01\\n11\\n')\nc.compile_m2d_converter().convert_file("
                          "measurements_filepath='m.01', detection_events_filepath='d.01')\nout = open('d.01').read()",
         1, "S", "The same conversion from file to file, with sweep bits and observable files.")):
    add(f"stim.CompiledMeasurementsToDetectionEventsConverter{ident}", MISSING, ref=CONV + sref,
        absent=("sdim.program.Program.convert", "sdim.CompiledMeasurementsToDetectionEventsConverter",
                "sdim.program.CompiledMeasurementsToDetectionEventsConverter"),
        note=note, use=use, work=work)
