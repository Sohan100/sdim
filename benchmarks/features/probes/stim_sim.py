"""
Stim 1.16.0's TableauSimulator, Tableau, PauliString, CliffordString, Flow and FlipSimulator.

sdim's counterparts are its state tableau (`ExtendedTableau`, whose stabilizer columns are the images of
Z_i and destabilizer columns the images of X_i), `Program.apply_gate`, the Pauli frame sampler behind
`Program.sample_detectors`, and `gatedata.parse_pauli_product`. It has no Pauli or Clifford algebra.
"""

from __future__ import annotations

from . import DIFF, MISSING, SAME, UNWANTED, entry

PROBES = []


def add(ident, status, **kwargs):
    PROBES.append(entry(ident, status, **kwargs))


# Tests of sdim.
T_FLIP = "tests/test_circuit.py::test_qubit_flip"
T_KICK = "tests/test_circuit.py::test_phase_kickback"
T_SWAP = "tests/test_circuit.py::test_qudit_swap_computational_basis"
T_APPEND = "tests/test_composite_tableau.py::test_appended_circuit_keeps_even_dimension_signs"
T_PRODUCT = "tests/test_magic_gates.py::test_pauli_product_text"
T_WEYL = "tests/test_magic_gates.py::test_rotations_about_a_pauli_product"
T_CIRQ = "tests/test_circuit_io.py::test_cirq_conversion_handles_every_gate_but_noise"
T_DETECTORS = "tests/test_frame_arrays.py::test_noiseless_outcomes_are_the_prepared_values"
T_NOISE = "tests/test_program.py::test_tableau_noise_gate_is_not_replaced_by_identity"
T_TABLES = "tests/test_frame_arrays.py::test_pauli_table_noise_matches_simulate_chunked_and_unchunked"

# ---------------------------------------------------------------------------------------------- helpers

# Reference: the signed stabilizer group of a simulator's state, and a tableau's images.
R_GROUP = """
import stim
def group(sim):
    gens = sim.canonical_stabilizers()
    found = []
    for mask in range(2 ** len(gens)):
        p = stim.PauliString(sim.num_qubits)
        for i, g in enumerate(gens):
            if mask >> i & 1:
                p *= g
        found.append(str(p))
    return sorted(found)
"""
R_IMAGES = """
import stim
def images(t):
    return [[str(t.x_output(i)) for i in range(len(t))], [str(t.z_output(i)) for i in range(len(t))]]
"""

# sdim: the same from the tableau's public arrays. At q = 2 a column is i^phase X^x Z^z. At other q the
# helpers return the raw (phase, x, z) columns: they are only run to see that the feature works there.
S_HEAD = """
import copy, random
import numpy as np
from sdim import Circuit, Program, ExtendedTableau
from sdim.tableau.tableau_gates import apply_X, apply_Z, apply_CZ, apply_SWAP
random.seed(1)
np.random.seed(1)
def column(phase, x, z, i):
    xs = [int(v) % q for v in x[:, i]]
    zs = [int(v) % q for v in z[:, i]]
    if q != 2:
        return [int(phase[i]), xs, zs]
    k = (int(phase[i]) - sum(a * b for a, b in zip(xs, zs))) % 4
    return {0: '+', 1: '+i', 2: '-', 3: '-i'}[k] + ''.join('_XZY'[a + 2 * b] for a, b in zip(xs, zs))
def z_images(t):
    return [column(t.phase_vector, t.x_block, t.z_block, i) for i in range(t.num_qudits)]
def x_images(t):
    return [column(t.destab_phase_vector, t.destab_x_block, t.destab_z_block, i) for i in range(t.num_qudits)]
def images(t):
    return [x_images(t), z_images(t)]
def group(t):
    if q != 2:
        return z_images(t)
    n = t.num_qudits
    found = []
    for mask in range(2 ** n):
        k, x, z = 0, [0] * n, [0] * n
        for i in range(n):
            if mask >> i & 1:
                gx = [int(v) % 2 for v in t.x_block[:, i]]
                gz = [int(v) % 2 for v in t.z_block[:, i]]
                k += int(t.phase_vector[i]) + 2 * sum(a * b for a, b in zip(z, gx))
                x = [a ^ b for a, b in zip(x, gx)]
                z = [a ^ b for a, b in zip(z, gz)]
        k = (k - sum(a * b for a, b in zip(x, z))) % 4
        found.append({0: '+', 2: '-'}[k] + ''.join('_XZY'[a + 2 * b] for a, b in zip(x, z)))
    return sorted(found)
"""

# ------------------------------------------------------------------------------------- TableauSimulator

# sdim operations used to build a gate, in time order.
OPS = {
    "H": "t.hadamard({0})",
    "S": "t.phase({0})",
    "Sd": "t.phase_inv({0})",
    "X": "apply_X(t, {0})",
    "Z": "apply_Z(t, {0})",
    "CX": "t.cnot({0}, {1})",
    "CZ": "apply_CZ(t, {0}, {1})",
    "SWAP": "apply_SWAP(t, {0}, {1})",
}


def gate(name, arity, ops, status, sdim, note="", test="none"):
    """A TableauSimulator gate, applied to one half of `arity` Bell pairs, so the state fixes the gate."""
    a, b = 0, 1
    prep = [f"sim.h({i}); sim.cnot({i}, {i + arity})" for i in range(arity)]
    ref = R_GROUP + "\n".join(["sim = stim.TableauSimulator(seed=1)", *prep,
                               f"sim.{name}({', '.join(map(str, range(arity)))})", "out = group(sim)"])
    lines = [f"t = ExtendedTableau({2 * arity}, q)"]
    lines += [f"t.hadamard({i}); t.cnot({i}, {i + arity})" for i in range(arity)]
    for op in ops.split():
        kind, _, who = op.partition(":")
        pair = {"": (a, b), "a": (a, b), "b": (b, a), "ab": (a, b), "ba": (b, a)}[who]
        lines.append(OPS[kind].format(*pair))
    lines.append("out = group(t)")
    add(f"stim.TableauSimulator.{name}", status, sdim=sdim, ref=ref, code=S_HEAD + "\n".join(lines),
        note=note, test=test)


ONE_TARGET = "One qudit per call, where Stim takes *targets."
gate("h", 1, "H", SAME, "ExtendedTableau.hadamard", ONE_TARGET, T_KICK)
gate("h_xz", 1, "H", SAME, "ExtendedTableau.hadamard", ONE_TARGET, T_KICK)
gate("s", 1, "S", SAME, "ExtendedTableau.phase", ONE_TARGET, T_KICK)
gate("s_dag", 1, "Sd", SAME, "ExtendedTableau.phase_inv", ONE_TARGET)
gate("x", 1, "X", SAME, "tableau.tableau_gates.apply_X", ONE_TARGET, T_FLIP)
gate("z", 1, "Z", SAME, "tableau.tableau_gates.apply_Z", ONE_TARGET)
gate("cnot", 2, "CX", SAME, "ExtendedTableau.cnot", "One pair per call.", T_KICK)
gate("cx", 2, "CX", SAME, "ExtendedTableau.cnot", "One pair per call.", T_KICK)
gate("zcx", 2, "CX", SAME, "ExtendedTableau.cnot", "One pair per call.", T_KICK)
gate("cz", 2, "CZ", SAME, "tableau.tableau_gates.apply_CZ", "One pair per call.", T_CIRQ)
gate("zcz", 2, "CZ", SAME, "tableau.tableau_gates.apply_CZ", "One pair per call.", T_CIRQ)
gate("swap", 2, "SWAP", SAME, "tableau.tableau_gates.apply_SWAP", "One pair per call.", T_SWAP)


def composed(name, arity, ops, words):
    gate(name, arity, ops, DIFF, "ExtendedTableau gate methods, composed",
         f"sdim has no such gate (tableau or circuit): a user composes it, at q = 2 as {words} "
         "(up to global phase). At odd q the same list runs but is one choice of qudit generalisation.")


composed("y", 1, "Z X", "Z then X")
composed("c_xyz", 1, "Sd H", "P_INV then H")
composed("c_zyx", 1, "H S", "H then P")
composed("h_xy", 1, "X S", "X then P")
composed("h_yz", 1, "Z H Sd H", "Z, H, P_INV, H")
composed("sqrt_x", 1, "H S H", "H, P, H")
composed("sqrt_x_dag", 1, "H Sd H", "H, P_INV, H")
composed("sqrt_y", 1, "Z H", "Z then H")
composed("sqrt_y_dag", 1, "H Z", "H then Z")
composed("cy", 2, "Sd:b CX:ab S:b", "P_INV on the target, CNOT, P on the target")
composed("zcy", 2, "Sd:b CX:ab S:b", "P_INV on the target, CNOT, P on the target")
composed("xcx", 2, "H:a CX:ab H:a", "H, CNOT, H on the first qudit")
composed("xcz", 2, "CX:ba", "CNOT with control and target exchanged")
composed("xcy", 2, "H:a Sd:b CX:ab S:b H:a", "CY conjugated by H on the first qudit")
composed("ycz", 2, "Sd:a CX:ba S:a", "CY with the qudits exchanged")
composed("ycx", 2, "H:b Sd:a CX:ba S:a H:b", "XCY with the qudits exchanged")
composed("ycy", 2, "H:a S:a H:a Sd:b CX:ab S:b H:a Sd:a H:a", "CNOT between basis changes of both qudits")
composed("iswap", 2, "SWAP:ab CZ:ab S:a S:b", "SWAP, CZ, P on both")
composed("iswap_dag", 2, "SWAP:ab CZ:ab Sd:a Sd:b", "SWAP, CZ, P_INV on both")

TS = "stim.TableauSimulator"

add(TS, DIFF, sdim="sdim.ExtendedTableau / sdim.Program.apply_gate",
    ref=R_GROUP + "sim = stim.TableauSimulator(seed=1)\nsim.h(0)\nsim.cnot(0, 1)\nout = group(sim)",
    code=S_HEAD + "t = ExtendedTableau(2, q)\nt.hadamard(0)\nt.cnot(0, 1)\nout = group(t)",
    note="An interactive state with H, P, CNOT, MUL and Z measurement as methods; other gates as module "
         "functions or by composition. No growth on demand, no own seed (Python's random), no postselection, "
         "kickback, expectation values or canonical form.", test=T_KICK)

add(f"{TS}.__init__", DIFF, sdim="sdim.ExtendedTableau(n, q)",
    ref="import stim\ns = stim.TableauSimulator(seed=5)\ns.h(0)\ns.cnot(0, 1)\nout = [s.num_qubits, s.measure(0) == s.measure(1)]",
    code=S_HEAD + "t = ExtendedTableau(2, q)\nt.hadamard(0)\nt.cnot(0, 1)\n"
         "a = t.measure(0).measurement_value\nb = t.measure(1).measurement_value\nout = [t.num_qudits, a == b]",
    note="The number of qudits is fixed at construction and there is no seed argument: random.seed sets the "
         "outcomes of every tableau.", test=T_KICK)

add(f"{TS}.copy", DIFF, sdim="copy.deepcopy(tableau)",
    ref="import stim\ns = stim.TableauSimulator(seed=1)\nc = s.copy()\nc.x(0)\nout = [s.measure(0), c.measure(0)]",
    code=S_HEAD + "t = ExtendedTableau(1, q)\nc = copy.deepcopy(t)\napply_X(c, 0)\n"
         "out = [bool(t.measure(0).measurement_value), bool(c.measure(0).measurement_value)]",
    note="The state copies; there is no copy_rng or seed (outcomes come from Python's global random).")

add(f"{TS}.num_qubits", SAME, sdim="ExtendedTableau.num_qudits",
    ref="import stim\ns = stim.TableauSimulator()\ns.h(2)\nout = s.num_qubits",
    code=S_HEAD + "t = ExtendedTableau(3, q)\nt.hadamard(2)\nout = t.num_qudits", test=T_KICK)

add(f"{TS}.set_num_qubits", DIFF, sdim="Program.append_circuit of a wider circuit",
    ref="import stim\ns = stim.TableauSimulator()\ns.x(0)\ns.set_num_qubits(3)\nout = [s.num_qubits, s.measure(0), s.measure(2)]",
    code=S_HEAD + "c = Circuit(1, q)\nc.add_gate('X', 0)\np = Program(c)\np.simulate()\n"
         "p.append_circuit(Circuit(3, q))\nt = p.stabilizer_tableau\n"
         "out = [t.num_qudits, bool(t.measure(0).measurement_value), bool(t.measure(2).measurement_value)]",
    note="Qudits in |0> can be added by appending a wider circuit; the number cannot be reduced.", test=T_APPEND)

add(f"{TS}.measure", SAME, sdim="ExtendedTableau.measure",
    ref="import stim\ns = stim.TableauSimulator(seed=1)\ns.x(0)\ns.h(1)\ns.cnot(1, 2)\nout = [s.measure(0), s.measure(1) == s.measure(2)]",
    code=S_HEAD + "t = ExtendedTableau(3, q)\napply_X(t, 0)\nt.hadamard(1)\nt.cnot(1, 2)\n"
         "a = t.measure(0).measurement_value\nb = t.measure(1).measurement_value\nc = t.measure(2).measurement_value\n"
         "out = [bool(a), b == c]", test=T_FLIP, grid="measure_sample")

add(f"{TS}.measure_many", DIFF, sdim="ExtendedTableau.measure in a loop",
    ref="import stim\ns = stim.TableauSimulator(seed=1)\ns.x(0, 2)\nout = s.measure_many(0, 1, 2)",
    code=S_HEAD + "t = ExtendedTableau(3, q)\napply_X(t, 0)\napply_X(t, 2)\n"
         "out = [bool(t.measure(i).measurement_value) for i in range(3)]",
    note="One qudit per call. Outcomes are values mod q.", test=T_FLIP)

add(f"{TS}.measure_kickback", MISSING, use=1, work="S",
    ref="import stim\ns = stim.TableauSimulator(seed=1)\ns.h(0)\ns.cnot(0, 1)\nbit, kick = s.measure_kickback(0)\nout = str(kick)",
    absent=("sdim.ExtendedTableau.measure_kickback",),
    note="Would also return the Pauli that relates the two outcomes of a random measurement: the stabilizer "
         "that was replaced, a Weyl product at prime q whose power k shifts the outcome by k.")

add(f"{TS}.measure_observable", DIFF, sdim="Program: an ancilla circuit",
    ref="import stim\ns = stim.TableauSimulator(seed=1)\ns.h(0)\ns.cnot(0, 1)\n"
        "out = [int(s.measure_observable(stim.PauliString('XX'))),\n"
        "       int(s.measure_observable(stim.PauliString('ZZ'), flip_probability=1.0))]",
    code=S_HEAD + """
c = Circuit(4, q)
c.add_gate('H', 0)
c.add_gate('CNOT', 0, 1)
c.add_gate('H', 2)
c.add_gate('CNOT', 2, [0, 1])
c.add_gate('H_INV', 2)
c.add_gate('M', 2)
c.add_gate('CNOT', [0, 1], 3)
c.add_gate('N1', 3, noise_channel='f', prob=1.0)
c.add_gate('M', 3)
p = Program(c)
values = {r.qudit_index: r.measurement_value for r in p.simulate()}
out = [values[2], 1 if values[3] else 0]
""",
    note="No direct call: a user writes the parity ancilla circuit for each observable (and N1 on the ancilla "
         "for flip_probability).", test=T_KICK)

PEEK_SD = S_HEAD + """
def peek(t, basis):
    c = copy.deepcopy(t)
    if basis == 'X':
        c.hadamard_inv(0)
    if basis == 'Y':
        c.phase_inv(0)
        c.hadamard_inv(0)
    r = c.measure(0)
    if not r.deterministic:
        return 0
    return 1 if r.measurement_value == 0 else -1
"""
PREP = {"x": ("s.h(0)\ns.z(0)", "t.hadamard(0)\napply_Z(t, 0)"),
        "y": ("s.h(0)\ns.s(0)", "t.hadamard(0)\nt.phase(0)"),
        "z": ("s.x(0)", "apply_X(t, 0)")}
for basis, (stim_prep, sdim_prep) in PREP.items():
    add(f"{TS}.peek_{basis}", DIFF, sdim="copy the tableau, rotate, measure",
        ref=f"import stim\ns = stim.TableauSimulator()\n{stim_prep}\nout = [s.peek_x(0), s.peek_y(0), s.peek_z(0)]"
            f"\nout = out['xyz'.index('{basis}')]",
        code=PEEK_SD + f"t = ExtendedTableau(1, q)\n{sdim_prep}\nout = peek(t, '{basis.upper()}')",
        note="No peek: measure a copy and read `deterministic` (0 when random). At odd q a value is in 0..q-1, "
             "not a sign.", task="expectation values")

add(f"{TS}.peek_bloch", DIFF, sdim="copy the tableau, rotate, measure (three times)",
    ref="import stim\ns = stim.TableauSimulator()\ns.h(0)\ns.s(0)\nout = str(s.peek_bloch(0))",
    code=PEEK_SD + "t = ExtendedTableau(1, q)\nt.hadamard(0)\nt.phase(0)\nout = '+I'\n"
         "for basis in 'XYZ':\n    v = peek(t, basis)\n    if v:\n        out = ('+' if v > 0 else '-') + basis",
    note="No Bloch query: a user tries X, Y and Z on copies of the state.", task="expectation values")

add(f"{TS}.peek_observable_expectation", DIFF, sdim="Program: an ancilla circuit, read `deterministic`",
    ref="import stim\ns = stim.TableauSimulator()\ns.h(0)\ns.cnot(0, 1)\n"
        "out = [s.peek_observable_expectation(stim.PauliString('XX')), s.peek_observable_expectation(stim.PauliString('ZI'))]",
    code=S_HEAD + """
def expectation(letters):
    c = Circuit(3, q)
    c.add_gate('H', 0)
    c.add_gate('CNOT', 0, 1)
    if letters == 'XX':
        c.add_gate('H', 2)
        c.add_gate('CNOT', 2, [0, 1])
        c.add_gate('H_INV', 2)
    else:
        c.add_gate('CNOT', 0, 2)
    c.add_gate('M', 2)
    r = Program(c).simulate()[0]
    if not r.deterministic:
        return 0
    return 1 if r.measurement_value == 0 else -1
out = [expectation('XX'), expectation('ZI')]
""",
    note="No direct call: an ancilla circuit per observable, run from the start; `deterministic` tells 0 from "
         "+-1. It gives no phase for a value other than 0 or q/2 at odd q.", task="expectation values")

POSTSELECT = [
    ("postselect_x", "s.postselect_x(0, desired_value=True)\nout = [s.peek_x(0), s.peek_x(1)]", "X"),
    ("postselect_y", "s.postselect_y(0, desired_value=True)\nout = [s.peek_y(0), s.peek_y(1)]", "Y"),
    ("postselect_z", "s.postselect_z(0, desired_value=True)\nout = [s.peek_z(0), s.peek_z(1)]", "Z"),
    ("postselect_observable", "s.postselect_observable(stim.PauliString('ZI'), desired_value=True)\n"
                              "out = [s.peek_z(0), s.peek_z(1)]", "observable"),
]
for name, body, what in POSTSELECT:
    add(f"{TS}.{name}", MISSING, use=2, work="S",
        ref=f"import stim\ns = stim.TableauSimulator()\ns.h(0)\ns.cnot(0, 1)\n{body}",
        absent=("sdim.ExtendedTableau.postselect", f"sdim.ExtendedTableau.{name}"),
        note=f"Would project on a chosen outcome ({what}) and refuse an impossible one; at prime q the outcome "
             "is any value mod q. Retrying measurement on copies works but takes about q tries.")

RESET = [("reset", "", "M"), ("reset_z", "", "M"), ("reset_x", "c.add_gate('H', 0)\n", "M_X"),
         ("reset_y", "c.add_gate('H', 0)\nc.add_gate('P', 0)\n", "Y")]
for name, basis_change, _ in RESET:
    peek = {"reset": "z", "reset_z": "z", "reset_x": "x", "reset_y": "y"}[name]
    add(f"{TS}.{name}", DIFF, sdim="circuit gate RESET" + (" then basis change" if basis_change else ""),
        ref=f"import stim\ns = stim.TableauSimulator(seed=1)\ns.x(0)\ns.h(0)\ns.{name}(0)\nout = s.peek_{peek}(0)",
        code=PEEK_SD + "c = Circuit(1, q)\nc.add_gate('X', 0)\nc.add_gate('H', 0)\nc.add_gate('RESET', 0)\n"
             f"{basis_change}p = Program(c)\np.simulate()\nout = peek(p.stabilizer_tableau, '{peek.upper()}')",
        note="No reset method on the tableau, and Program.apply_gate of RESET only measures: RESET resets inside "
             "Program.simulate. It adds a column to sample_measurements. " +
             ("The X / Y basis reset is RESET followed by H (and P)." if basis_change else ""),
        test="tests/test_frame_arrays.py::test_reset_and_measure_x_match_simulate")

NOISE_SD = S_HEAD + """
def rate(prepare, noise, undo, shots, qudits=1):
    hits = 0
    for _ in range(shots):
        c = Circuit(qudits, q)
        for g in prepare:
            c.add_gate(g, 0)
        noise(c)
        for g in undo:
            c.add_gate(g, 0)
        c.add_gate('M', 0)
        p = Program(Circuit(qudits, q))
        for op in c.operations:
            r = p.apply_gate(op)
        hits += r.measurement_value != 0
    return hits / shots
"""
NOTE_NOISE = "A noise gate applied with Program.apply_gate; at odd q the channel draws over the qudit's Paulis."
add(f"{TS}.x_error", SAME, sdim="N1(noise_channel='f') through Program.apply_gate",
    ref="import stim\ns = stim.TableauSimulator(seed=1)\ns.x_error(0, p=1)\nout = float(s.measure(0))",
    code=NOISE_SD + "out = rate([], lambda c: c.add_gate('N1', 0, noise_channel='f', prob=1.0), [], 1)",
    note=NOTE_NOISE, test=T_NOISE)
add(f"{TS}.z_error", SAME, sdim="N1(noise_channel='p') through Program.apply_gate",
    ref="import stim\ns = stim.TableauSimulator(seed=1)\ns.h(0)\ns.z_error(0, p=1)\ns.h(0)\nout = float(s.measure(0))",
    code=NOISE_SD + "out = rate(['H'], lambda c: c.add_gate('N1', 0, noise_channel='p', prob=1.0), ['H_INV'], 1)",
    note=NOTE_NOISE, test=T_NOISE)
add(f"{TS}.y_error", DIFF, sdim="N1(pauli_probs={'XZ': p})",
    ref="import stim\ns = stim.TableauSimulator(seed=1)\ns.h(0)\ns.y_error(0, p=1)\ns.h(0)\nout = float(s.measure(0))",
    code=NOISE_SD + "out = rate(['H'], lambda c: c.add_gate('N1', 0, pauli_probs={'XZ': 1.0}), ['H_INV'], 1)",
    note="No Y channel by name: the pauli_probs key 'XZ' (Y up to phase at q = 2).", test=T_TABLES)
add(f"{TS}.depolarize1", SAME, sdim="N1(noise_channel='d') through Program.apply_gate",
    ref="import stim\ns = stim.TableauSimulator(seed=1)\nhits = 0\nfor _ in range(4000):\n    s.reset(0)\n"
        "    s.depolarize1(0, p=0.75)\n    hits += s.measure(0)\nout = round(hits / 4000, 1)",
    code=NOISE_SD + "out = round(rate([], lambda c: c.add_gate('N1', 0, noise_channel='d', prob=0.75), [], 4000), 1)",
    note=NOTE_NOISE, test="tests/test_dem_compact.py::test_line_decomposition_reproduces_depolarizing")
add(f"{TS}.depolarize2", SAME, sdim="N2(prob=p) through Program.apply_gate",
    ref="import stim\ns = stim.TableauSimulator(seed=1)\nhits = 0\nfor _ in range(4000):\n    s.reset(0, 1)\n"
        "    s.depolarize2(0, 1, p=0.75)\n    hits += s.measure(0)\nout = round(hits / 4000, 1)",
    code=NOISE_SD + "out = round(rate([], lambda c: c.add_gate('N2', 0, 1, prob=0.75), [], 4000, qudits=2), 1)",
    note=NOTE_NOISE, test="tests/test_dem_compact.py::test_line_decomposition_reproduces_depolarizing")

for name in ("do", "do_circuit"):
    add(f"{TS}.{name}", DIFF, sdim="Program.apply_gate for each instruction",
        ref=f"import stim\ns = stim.TableauSimulator(seed=1)\ns.{name}(stim.Circuit('X 0\\nCNOT 0 1\\nM 1'))\n"
            "out = [int(v) for v in s.current_measurement_record()]",
        code=S_HEAD + "c = Circuit(2, q)\nc.add_gate('X', 0)\nc.add_gate('CNOT', 0, 1)\nc.add_gate('M', 1)\n"
             "p = Program(Circuit(2, q))\nout = []\nfor op in c.operations:\n    r = p.apply_gate(op)\n"
             "    if r is not None:\n        out.append(r.measurement_value)",
        note="No call that runs a circuit on the current state: loop over its instructions (RESET then does not "
             "reset), or append_circuit and simulate, which reruns everything from the start."
             + (" do() does not take a Pauli string." if name == "do" else ""),
        test="tests/test_composite_tableau.py::test_random_appended_circuits_match_statevector")

add(f"{TS}.do_pauli_string", DIFF, sdim="parse_pauli_product and apply_X / apply_Z",
    ref="import stim\ns = stim.TableauSimulator()\ns.do_pauli_string(stim.PauliString('X_X'))\nout = [int(s.measure(i)) for i in range(3)]",
    code=S_HEAD + "from sdim.gatedata import parse_pauli_product\nt = ExtendedTableau(3, q)\n"
         "for i, x, z in parse_pauli_product('X0*X2', q).factors:\n    for _ in range(x):\n        apply_X(t, i)\n"
         "    for _ in range(z):\n        apply_Z(t, i)\nout = [t.measure(i).measurement_value for i in range(3)]",
    note="No call: a user applies the factors one by one.", test=T_FLIP)

add(f"{TS}.do_tableau", MISSING, use=1, work="M", ref="import stim\ns = stim.TableauSimulator()\n"
    "s.do_tableau(stim.Tableau.from_named_gate('X'), [0])\nout = int(s.measure(0))",
    absent=("sdim.ExtendedTableau.apply_tableau", "sdim.ExtendedTableau.do_tableau"),
    note="Would apply an arbitrary Clifford tableau over Z_q to chosen qudits of the state (with stim.Tableau).")

add(f"{TS}.canonical_stabilizers", DIFF, sdim="stabilizer_tableau.x_block / z_block / phase_vector",
    ref="import stim\ns = stim.TableauSimulator()\ns.h(0)\ns.cnot(0, 1)\nout = [str(p) for p in s.canonical_stabilizers()]",
    code=S_HEAD + "t = ExtendedTableau(2, q)\nt.hadamard(0)\nt.cnot(0, 1)\nout = sorted(z_images(t))",
    note="The generators can be read from the arrays but are not brought to a canonical form: two equal states "
         "can show different generators, and a user must row-reduce over Z_q.", test=T_KICK)

add(f"{TS}.current_inverse_tableau", MISSING, use=1, work="M",
    ref="import stim\ns = stim.TableauSimulator()\ns.s(0)\nout = str(s.current_inverse_tableau().x_output(0))",
    absent=("sdim.ExtendedTableau.inverse", "sdim.ExtendedTableau.inverse_tableau"),
    note="sdim stores the forward tableau (destabilizers, stabilizers) and has no inversion (with stim.Tableau).")
add(f"{TS}.set_inverse_tableau", MISSING, use=1, work="M",
    ref="import stim\ns = stim.TableauSimulator()\ns.set_inverse_tableau(stim.Tableau.from_named_gate('X'))\nout = int(s.measure(0))",
    absent=("sdim.ExtendedTableau.set_inverse_tableau", "sdim.ExtendedTableau.inverse"),
    note="Would set the state from an inverse tableau. Program(circuit, tableau) takes forward arrays only.")
add(f"{TS}.set_state_from_stabilizers", MISSING, use=2, work="M",
    ref="import stim\ns = stim.TableauSimulator()\n"
        "s.set_state_from_stabilizers([stim.PauliString('XX'), stim.PauliString('ZZ')])\nout = s.num_qubits",
    absent=("sdim.ExtendedTableau.from_stabilizers", "sdim.ExtendedTableau.set_state_from_stabilizers"),
    note="Would prepare the state from stabilizer generators over Z_q, completing destabilizers (with "
         "stim.Tableau.from_stabilizers). Today a user must supply both halves of the arrays by hand.")
add(f"{TS}.set_state_from_state_vector", MISSING, use=1, work="M",
    ref="import stim\ns = stim.TableauSimulator()\ns.set_state_from_state_vector([0, 1], endian='little')\nout = int(s.measure(0))",
    absent=("sdim.ExtendedTableau.from_state_vector", "sdim.ExtendedTableau.set_state_from_state_vector"),
    note="Would recognise a stabilizer state vector and build its tableau (with stim.Tableau.from_state_vector).")

add(f"{TS}.state_vector", DIFF, sdim="sdim.cirq_statevector_from_circuit",
    ref="import stim\ns = stim.TableauSimulator()\ns.h(0)\ns.cnot(0, 1)\nout = [[float(a.real), float(a.imag)] for a in s.state_vector(endian='big')]\n"
        "out = [[round(v, 5) for v in a] for a in out]",
    code="from sdim import Circuit, cirq_statevector_from_circuit\nc = Circuit(2, q)\nc.add_gate('H', 0)\n"
         "c.add_gate('CNOT', 0, 1)\nout = [[round(float(a.real), 5), round(float(a.imag), 5)] for a in cirq_statevector_from_circuit(c)]",
    note="The vector comes from a circuit (cirq), not from the tableau state: noise and measurements are left "
         "out. Big-endian only, and dense, so it stops at large q.", test=T_CIRQ)

add(f"{TS}.current_measurement_record", DIFF, sdim="Program.sample_measurements(1) / simulate()",
    ref="import stim\ns = stim.TableauSimulator()\ns.x(1)\ns.measure(1)\ns.measure(0)\nout = [int(v) for v in s.current_measurement_record()]",
    code=S_HEAD + "c = Circuit(2, q)\nc.add_gate('X', 1)\nc.add_gate('M', 1)\nc.add_gate('M', 0)\n"
         "out = [int(v) for v in Program(c).sample_measurements(1)[0]]",
    note="The tableau keeps no record. sample_measurements returns a whole circuit's records in order; "
         "simulate() groups its results by qudit, not by time.",
    test="tests/test_frame_arrays.py::test_noiseless_outcomes_are_the_prepared_values")

# ---------------------------------------------------------------------------------------------- Tableau

TB = "stim.Tableau"
CIRC_R = "c = stim.Circuit('H 0\\nS 0\\nCNOT 0 1')\nt = stim.Tableau.from_circuit(c)\n"
CIRC_S = ("c = Circuit(2, q)\nc.add_gate('H', 0)\nc.add_gate('P', 0)\nc.add_gate('CNOT', 0, 1)\n"
          "p = Program(c)\np.simulate()\nt = p.stabilizer_tableau\n")
READ = "Read from the arrays of the state tableau after simulating the circuit from |0...0>. "


def tableau(name, ref, code, note, *, status=DIFF, sdim="ExtendedTableau arrays", test=T_KICK, task="none"):
    add(f"{TB}.{name}" if name else TB, status, sdim=sdim, ref=R_IMAGES + ref, code=S_HEAD + code, note=note,
        test=test, task=task)


tableau("", CIRC_R + "out = images(t)", CIRC_S + "out = images(t)",
        "ExtendedTableau holds the images of every X_i and Z_i, signs included, but it is a state: no "
        "composition, inversion, application to a Pauli or conversion.", sdim="sdim.ExtendedTableau")
tableau("__init__", "out = images(stim.Tableau(2))", "out = images(ExtendedTableau(2, q))", "",
        status=SAME, sdim="sdim.ExtendedTableau(n, q)")
tableau("__len__", CIRC_R + "out = len(t)", CIRC_S + "out = t.num_qudits", "", status=SAME,
        sdim="ExtendedTableau.num_qudits")
tableau("copy", CIRC_R + "u = t.copy()\nu.append(stim.Tableau.from_named_gate('X'), [0])\nout = [images(t), images(u)]",
        CIRC_S + "u = copy.deepcopy(t)\napply_X(u, 0)\nout = [images(t), images(u)]", "", status=SAME,
        sdim="copy.deepcopy")
for letter, half in (("x", 0), ("z", 1)):
    fn = f"{letter}_images"
    tableau(f"{letter}_output", CIRC_R + f"out = [str(t.{letter}_output(i)) for i in range(2)]",
            CIRC_S + f"out = {fn}(t)", READ + "The user converts a column to a Pauli string.")
    tableau(f"{letter}_sign", CIRC_R + f"out = [t.{letter}_sign(i) for i in range(2)]",
            CIRC_S + f"out = [(1 if v[0] == '+' else -1) if q == 2 else v[0] for v in {fn}(t)]",
            READ + "The sign is the phase entry, less one i per Y at q = 2.")
    tableau(f"{letter}_output_pauli",
            CIRC_R + f"out = [[t.{letter}_output_pauli(i, j) for j in range(2)] for i in range(2)]",
            CIRC_S + ("x, z = t.destab_x_block, t.destab_z_block\n" if letter == "x" else "x, z = t.x_block, t.z_block\n")
            + "code = lambda a, b: {(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}[a, b] if q == 2 else [a, b]\n"
              "out = [[code(int(x[j, i]) % q, int(z[j, i]) % q) for j in range(2)] for i in range(2)]",
            READ + "An entry is the pair (x, z) mod q.")
# The image of Y = i X Z: the X image of the circuit with P in front.
Y_S = ("c = Circuit(2, q)\nfor i in range(2):\n    c.add_gate('P', i)\nc.add_gate('H', 0)\nc.add_gate('P', 0)\n"
       "c.add_gate('CNOT', 0, 1)\np = Program(c)\n")
for name, stim_out, sdim_out in (
        ("y_output", "[str(t.y_output(0))]", "[x_images(t)[0]]"),
        ("y_sign", "[t.y_sign(0)]", "[(1 if x_images(t)[0][0] == '+' else -1) if q == 2 else x_images(t)[0][0]]"),
        ("y_output_pauli", "[t.y_output_pauli(0, j) for j in range(2)]",
         "[{(0, 0): 0, (1, 0): 1, (1, 1): 2, (0, 1): 3}.get((int(t.destab_x_block[j, 0]) % q, "
         "int(t.destab_z_block[j, 0]) % q)) for j in range(2)]")):
    tableau(name, CIRC_R + f"out = {stim_out}", Y_S + f"p.simulate()\nt = p.stabilizer_tableau\nout = {sdim_out}",
            "Y images are not stored: a user simulates the circuit again with P in front, whose X column is then "
            "the image of Y. Needs the circuit, not only the tableau.")

tableau("from_circuit", CIRC_R + "out = images(t)", CIRC_S + "out = images(t)",
        "Program(circuit).simulate() then stabilizer_tableau. Exact for a unitary circuit; a measurement or reset "
        "collapses the state, so ignore_noise / ignore_measurement / ignore_reset need the user to remove gates "
        "(Circuit.without_noise for noise).", sdim="Program(circuit).simulate(); .stabilizer_tableau")
tableau("from_named_gate", "out = images(stim.Tableau.from_named_gate('CZ'))",
        "c = Circuit(2, q)\nc.add_gate('CZ', 0, 1)\np = Program(c)\np.simulate()\nout = images(p.stabilizer_tableau)",
        "Through a one-gate circuit, for the gates sdim has (I, X, Z, H, P, CNOT, CZ, SWAP, MUL and inverses).",
        sdim="a one-gate circuit, simulated", test=T_CIRQ)
tableau("append", "t = stim.Tableau(2)\nt.append(stim.Tableau.from_named_gate('H'), [0])\n"
        "t.append(stim.Tableau.from_named_gate('CNOT'), [0, 1])\nout = images(t)",
        "t = ExtendedTableau(2, q)\nt.hadamard(0)\nt.cnot(0, 1)\nout = images(t)",
        "Only named gates, by their methods; not an arbitrary tableau on chosen targets.",
        sdim="ExtendedTableau gate methods")
NUMPY_R = ("import numpy as np\nb = lambda v: np.array(v, dtype=np.bool_)\n"
           "t = stim.Tableau.from_numpy(x2x=b([[1, 1], [0, 1]]), x2z=b([[0, 0], [0, 0]]), z2x=b([[0, 0], [0, 0]]),\n"
           "                            z2z=b([[1, 0], [1, 1]]), x_signs=b([0, 0]), z_signs=b([0, 1]))\n")
ARRAYS_S = ("a = lambda v: np.array(v, dtype=np.int64)\n"
            "t = ExtendedTableau(2, q, phase_vector=a([0, (q % 2 == 0 and 2) or 1]), z_block=a([[1, 1], [0, 1]]),\n"
            "                    x_block=a([[0, 0], [0, 0]]), destab_phase_vector=a([0, 0]),\n"
            "                    destab_z_block=a([[0, 0], [0, 0]]), destab_x_block=a([[1, 0], [1, 1]]))\n")
tableau("from_numpy", NUMPY_R + "out = images(t)", ARRAYS_S + "out = images(t)",
        "The constructor takes the blocks (qudits by generators, so the transposes of Stim's) and phases. Nothing "
        "checks that they commute as a tableau must, and signs are encoded in the phase convention.",
        sdim="sdim.ExtendedTableau(n, q, phase_vector=..., x_block=..., ...)", test="none")
tableau("from_conjugated_generators",
        "P = stim.PauliString\nt = stim.Tableau.from_conjugated_generators(xs=[P('XX'), P('_X')], zs=[P('Z_'), P('-ZZ')])\n"
        "out = images(t)", ARRAYS_S + "out = images(t)",
        "Same constructor: a user writes each image as a column. No Pauli strings and no commutation check.",
        sdim="sdim.ExtendedTableau(n, q, ...)", test="none")
tableau("to_numpy", CIRC_R + "x2x, x2z, z2x, z2z, xs, zs = t.to_numpy()\nout = [m.astype(int).tolist() for m in (x2x, x2z, z2x, z2z)]",
        CIRC_S + "out = [(m.T % q).tolist() for m in (t.destab_x_block, t.destab_z_block, t.x_block, t.z_block)]",
        "Public arrays, transposed with respect to Stim's (qudit by generator), int64, possibly unreduced mod q; "
        "signs are folded into the phase vectors and there is no bit_packed form.",
        sdim="ExtendedTableau.destab_x_block, destab_z_block, x_block, z_block")
tableau("to_stabilizers", CIRC_R + "out = [str(p) for p in t.to_stabilizers()]", CIRC_S + "out = z_images(t)",
        READ + "No canonicalize option.", sdim="ExtendedTableau.x_block, z_block, phase_vector")
tableau("__str__", CIRC_R + "out = 'X' in str(t)",
        CIRC_S + "import contextlib, io\nbuf = io.StringIO()\nwith contextlib.redirect_stdout(buf):\n"
        "    t.print_tableau()\nout = 'X Block' in buf.getvalue()",
        "str() gives the dataclass text of the arrays; print_tableau prints the blocks. No Pauli-string table.",
        sdim="ExtendedTableau.print_tableau")
tableau("__repr__", CIRC_R + "out = eval(repr(t), {'stim': stim}) == t",
        CIRC_S + "out = repr(t).startswith('ExtendedTableau(num_qudits=2')",
        "The dataclass repr of the arrays; it does not evaluate back (`array` is not in scope).", sdim="repr(tableau)")
tableau("random", "t = stim.Tableau.random(3)\nout = len(t)",
        "from sdim import generate_random_clifford_circuit\n"
        "c = generate_random_clifford_circuit(3, 60, q, seed=1)\np = Program(c)\np.simulate()\n"
        "out = p.stabilizer_tableau.num_qudits",
        "Through a random circuit of gates, which is not a uniformly random Clifford.",
        sdim="generate_random_clifford_circuit, simulated",
        test="tests/test_cleanup.py::test_random_circuits_place_swap_and_n2_on_two_qudits")
tableau("to_state_vector", CIRC_R + "out = [round(float(abs(a)), 5) for a in t.to_state_vector(endian='big')]",
        "from sdim import cirq_statevector_from_circuit\n" + CIRC_S +
        "out = [round(float(abs(a)), 5) for a in cirq_statevector_from_circuit(c)]",
        "From the circuit (cirq), not from a tableau; big-endian only, and dense.",
        sdim="sdim.cirq_statevector_from_circuit", test=T_CIRQ)
tableau("to_unitary_matrix",
        "t = stim.Tableau.from_named_gate('CNOT')\n"
        "out = [[round(float(abs(v)), 5) for v in row] for row in t.to_unitary_matrix(endian='big')]",
        "import cirq\nfrom sdim import circuit_to_cirq_circuit\nc = Circuit(2, q)\nc.add_gate('CNOT', 0, 1)\n"
        "out = [[round(float(abs(v)), 5) for v in row] for row in cirq.unitary(circuit_to_cirq_circuit(c))]",
        "From a circuit (cirq.unitary of the exported circuit), not from a tableau; dense.",
        sdim="cirq.unitary(sdim.circuit_to_cirq_circuit(c))", test=T_CIRQ)

add(f"{TB}.__eq__", MISSING, use=2, work="S",
    ref="import stim\nout = stim.Tableau(2) == stim.Tableau(2)",
    code="from sdim import ExtendedTableau\nout = bool(ExtendedTableau(2, q) == ExtendedTableau(2, q))",
    note="== on two ExtendedTableaus of two or more qudits raises ValueError (the dataclass compares NumPy "
         "arrays). Would compare the blocks and phases reduced mod q (with stim.Tableau).")


def lack(ident, ref, names, note, *, use=1, work="M", task="none"):
    add(ident, MISSING, ref=ref, absent=names, note=note, use=use, work=work, task=task)


T2 = "import stim\na = stim.Tableau.from_named_gate('H')\nb = stim.Tableau.from_named_gate('S')\n"
ALG = "With stim.Tableau: a Clifford algebra over Z_q (symplectic matrix and phases). "
lack(f"{TB}.__add__", T2 + "out = len(a + b)", ("sdim.ExtendedTableau.__add__",),
     ALG + "Direct sum of two tableaus.")
lack(f"{TB}.__iadd__", T2 + "a += b\nout = len(a)", ("sdim.ExtendedTableau.__iadd__",),
     ALG + "In-place direct sum.")
lack(f"{TB}.__mul__", T2 + "out = str((a * b).x_output(0))", ("sdim.ExtendedTableau.__mul__",),
     ALG + "Product of two tableaus. For circuits, c1 + c2 then simulating gives the composite.", use=2)
lack(f"{TB}.then", T2 + "out = str(a.then(b).x_output(0))", ("sdim.ExtendedTableau.then",),
     ALG + "Composition. For circuits, c1 + c2 then simulating gives the composite.", use=2)
lack(f"{TB}.__pow__", T2 + "out = str((b ** -1).x_output(0))", ("sdim.ExtendedTableau.__pow__",),
     ALG + "Integer powers, negative included.")
lack(f"{TB}.inverse", T2 + "out = str(b.inverse().x_output(0))", ("sdim.ExtendedTableau.inverse",),
     ALG + "Inverse (symplectic inverse mod q and its phases).", use=2)
lack(f"{TB}.__call__", T2 + "out = str(b(stim.PauliString('X')))",
     ("sdim.ExtendedTableau.apply_pauli_string", "sdim.PauliString"),
     ALG + "Image of a Pauli string: multiply the stored columns with phases.", use=2, work="S", task="one Pauli string through a circuit")
lack(f"{TB}.prepend", T2 + "a.prepend(b, [0])\nout = str(a.x_output(0))", ("sdim.ExtendedTableau.prepend",),
     ALG + "Apply a gate before the Clifford.")
for letter in "xyz":
    lack(f"{TB}.inverse_{letter}_output", T2 + f"out = str(b.inverse_{letter}_output(0))",
         (f"sdim.ExtendedTableau.inverse_{letter}_output", "sdim.ExtendedTableau.inverse"),
         ALG + f"Image of {letter.upper()} under the inverse.", work="S")
    lack(f"{TB}.inverse_{letter}_output_pauli", T2 + f"out = b.inverse_{letter}_output_pauli(0, 0)",
         (f"sdim.ExtendedTableau.inverse_{letter}_output_pauli", "sdim.ExtendedTableau.inverse"),
         ALG + f"One entry of the image of {letter.upper()} under the inverse.", work="S")
lack(f"{TB}.from_stabilizers",
     "import stim\nt = stim.Tableau.from_stabilizers([stim.PauliString('XX'), stim.PauliString('ZZ')])\nout = len(t)",
     ("sdim.ExtendedTableau.from_stabilizers",),
     "Would complete stabilizer generators over Z_q to a full tableau, with the redundant and underconstrained "
     "options.", use=2)
lack(f"{TB}.from_state_vector",
     "import stim\nout = len(stim.Tableau.from_state_vector([0, 1], endian='little'))",
     ("sdim.ExtendedTableau.from_state_vector",), "Would build the tableau of a stabilizer state vector over qudits.")
lack(f"{TB}.from_unitary_matrix",
     "import stim\nout = str(stim.Tableau.from_unitary_matrix([[0, 1], [1, 0]], endian='little').z_output(0))",
     ("sdim.ExtendedTableau.from_unitary_matrix",),
     "Would recognise a qudit Clifford unitary and give its images of X_i and Z_i.", task="error search, regions and flows")
lack(f"{TB}.to_circuit", T2 + "out = len(a.to_circuit())", ("sdim.ExtendedTableau.to_circuit",),
     "Would synthesise a circuit of H, P, CNOT, MUL and Paulis over Z_q from a tableau.", use=2)
lack(f"{TB}.to_pauli_string", "import stim\nout = str(stim.Tableau.from_named_gate('X').to_pauli_string())",
     ("sdim.ExtendedTableau.to_pauli_string", "sdim.PauliString"),
     "Would return the Pauli that a Pauli tableau stands for (read from the signs).", work="S")
lack(f"{TB}.iter_all", "import stim\nout = len(list(stim.Tableau.iter_all(1)))",
     ("sdim.ExtendedTableau.iter_all",),
     "Would enumerate all n-qudit Cliffords (the number grows fast with q).")
for name, expr in (("", "type(it).__name__"), (".__iter__", "iter(it) is not None"), (".__next__", "len(next(it))")):
    lack(f"stim.TableauIterator{name}", f"import stim\nit = stim.Tableau.iter_all(1)\nout = {expr}",
         ("sdim.TableauIterator", "sdim.ExtendedTableau.iter_all"),
         "With stim.Tableau.iter_all: iterator over all Cliffords.")

# ------------------------------------------------------------------------------------------ PauliString

PS = "stim.PauliString"
S_P = "from sdim.gatedata import parse_pauli_product\n"


def pauli(name, ref, code, note, *, sdim="sdim.gatedata.parse_pauli_product", test=T_PRODUCT):
    add(f"{PS}.{name}" if name else PS, DIFF, sdim=sdim, ref="import stim\n" + ref, code=S_P + code, note=note,
        test=test)


SPARSE = ("A PauliProduct is a sparse tuple of (qudit, x, z) factors with a text form: no identity string, no "
          "length, no algebra. ")
pauli("", "p = stim.PauliString('X_Z')\nout = [p.weight, p.pauli_indices()]",
      "p = parse_pauli_product('X0*Z2', q)\nout = [len(p.factors), [f[0] for f in p.factors]]",
      SPARSE + "It exists to name the product of a TPP / SPP gate.")
pauli("__init__", "out = [[i, stim.PauliString('X_Z')[i]] for i in (0, 2)]",
      "out = [[i, {(1, 0): 1, (1, 1): 2, (0, 1): 3}[x, z]] for i, x, z in parse_pauli_product('X0*Z2', q).factors]",
      SPARSE + "Text is 'X0*Z2' (qudit numbers and powers), not 'X_Z'; signs only as '!' at q = 2.")
pauli("__str__", "out = str(stim.PauliString('X_Z'))", "out = parse_pauli_product('X0*Z2', q).text",
      SPARSE + "The text is 'X0*Z2', where Stim writes '+X_Z'.")
pauli("__repr__", "out = repr(stim.PauliString('X_Z'))", "out = repr(parse_pauli_product('X0*Z2', q))",
      "repr is that of the underlying tuple, not an expression that rebuilds it.")
pauli("__eq__", "out = [stim.PauliString('XZ') == stim.PauliString('XZ'), stim.PauliString('X_') == stim.PauliString('_X')]",
      "a, b = parse_pauli_product('X0*Z1', q), parse_pauli_product('Z1*X0', q)\n"
      "out = [a == parse_pauli_product('X0*Z1', q), a == b]",
      "Tuple equality, which keeps the order the factors were written in: X0*Z1 != Z1*X0.")
pauli("weight", "out = stim.PauliString('X_ZY').weight", "out = len(parse_pauli_product('X0*Z2*Y3', q).factors)",
      "The number of factors.")
pauli("pauli_indices", "out = stim.PauliString('X_ZY').pauli_indices()",
      "out = [i for i, x, z in parse_pauli_product('X0*Z2*Y3', q).factors]",
      "A list comprehension over .factors; included_paulis is a filter the user writes.")
pauli("sign", "out = [int(stim.PauliString('-X').sign.real), int(stim.PauliString('X').sign.real)]",
      "out = [-1 if parse_pauli_product(t, 2 if q == 2 else q).negated else 1 for t in (('!X0' if q == 2 else 'X0'), 'X0')]\n"
      "if q != 2:\n    out[0] = -out[0]",
      "Only .negated (+1 or -1) at q = 2; no imaginary signs, and at odd q no phase at all.")
pauli("__neg__", "out = str(-stim.PauliString('X'))[0]",
      "p = parse_pauli_product('X0', q)\nn = parse_pauli_product('!' + p.text, q)\nout = '-' if n.negated else '+'",
      "Negation is writing '!' into the text, at q = 2 only; odd q refuses it (-1 is not a power of w).")
pauli("copy", "p = stim.PauliString('X_Z')\nout = p.copy() == p",
      "import copy\np = parse_pauli_product('X0*Z2', q)\nout = copy.copy(p) == p",
      "The tuple is immutable; copy.copy works.")
pauli("from_numpy",
      "import numpy as np\np = stim.PauliString.from_numpy(xs=np.array([1, 0, 0], dtype=np.bool_), zs=np.array([0, 0, 1], dtype=np.bool_))\n"
      "out = p.pauli_indices()",
      "xs, zs = [1, 0, 0], [0, 0, 1]\np = parse_pauli_product([(i, x, z) for i, (x, z) in enumerate(zip(xs, zs)) if x or z], q)\n"
      "out = [f[0] for f in p.factors]",
      "A user turns the arrays into (qudit, x, z) triples; identities must be dropped, and there is no sign.")
pauli("to_numpy", "xs, zs = stim.PauliString('X_Z').to_numpy()\nout = [xs.astype(int).tolist(), zs.astype(int).tolist()]",
      "xs, zs = [0] * 3, [0] * 3\nfor i, x, z in parse_pauli_product('X0*Z2', q).factors:\n    xs[i], zs[i] = x, z\nout = [xs, zs]",
      "A user fills the arrays from .factors; the length is not stored.")

add(f"{PS}.to_unitary_matrix", SAME, sdim="sdim.unitary.weyl_matrix",
    ref="import stim\nm = stim.PauliString('XY').to_unitary_matrix(endian='big')\n"
        "out = [[[round(float(v.real), 5) + 0.0, round(float(v.imag), 5) + 0.0] for v in row] for row in m]",
    code=S_P + "from sdim.unitary import weyl_matrix\np = parse_pauli_product('X0*Y1', q)\nm = weyl_matrix(q, p.factors, 2, p.negated)\n"
         "out = [[[round(float(v.real), 5) + 0.0, round(float(v.imag), 5) + 0.0] for v in row] for row in m]",
    note="Big-endian only, and dense.", test=T_WEYL)

P2 = "import stim\na = stim.PauliString('X')\nb = stim.PauliString('Z')\n"
PNOTE = "With stim.PauliString: a Weyl operator type over Z_q with a phase. "


def lack_p(name, ref, note, *, use=1, work="M", task="none"):
    lack(f"{PS}.{name}", ref, ("sdim.PauliString",), PNOTE + note, use=use, work=work, task=task)


lack_p("__len__", P2 + "out = len(stim.PauliString('X_Z'))",
       "Length including identities. len() of sdim's PauliProduct is 3, the size of its tuple, not the qudit count.")
lack_p("__getitem__", P2 + "out = [stim.PauliString('X_Z')[2], str(stim.PauliString('X_Z')[1:])]",
       "Read one qudit's (x, z) or a slice.")
lack_p("__setitem__", P2 + "a[0] = 'Y'\nout = str(a)", "Set one qudit's Pauli.")
lack_p("__mul__", P2 + "out = str(a * b)", "Product with the exact phase w^(k).", use=3, work="S")
lack_p("__imul__", P2 + "a *= b\nout = str(a)", "In-place product.", use=2, work="S")
lack_p("__rmul__", P2 + "out = str(1j * a)", "Phase times a Pauli string.", work="S")
lack_p("__truediv__", P2 + "out = str(a / 1j)", "Divide by a phase.", work="S")
lack_p("__itruediv__", P2 + "a /= 1j\nout = str(a)", "In-place division by a phase.", work="S")
lack_p("__add__", P2 + "out = str(a + b)", "Tensor concatenation.", work="S")
lack_p("__iadd__", P2 + "a += b\nout = str(a)", "In-place concatenation.", work="S")
lack_p("commutes", P2 + "out = a.commutes(b)",
       "Commutation test (symplectic product mod q), and at prime q its value.", use=3, work="S")
lack_p("extended_product", P2 + "out = str(a.extended_product(b)[0])", "Product and phase returned separately.",
       work="S")
lack_p("after", P2 + "out = str(a.after(stim.Circuit('H 0')))",
       "Conjugation of a Pauli by a circuit or gate.", use=2, task="one Pauli string through a circuit")
lack_p("before", P2 + "out = str(a.before(stim.Circuit('S 0')))",
       "Conjugation of a Pauli backwards through a circuit or gate.", use=2, task="one Pauli string through a circuit")
lack_p("random", "import stim\nout = len(stim.PauliString.random(4))", "Uniform random Pauli string.", work="S")
lack_p("iter_all", "import stim\nout = len(list(stim.PauliString.iter_all(2, max_weight=1)))",
       "Enumerate Pauli strings by weight.", work="S")
lack_p("to_tableau", P2 + "out = str(a.to_tableau().z_output(0))", "The tableau of the Pauli (with stim.Tableau).")
lack_p("from_unitary_matrix",
       "import stim\nout = str(stim.PauliString.from_unitary_matrix([[0, 1], [1, 0]]))",
       "Recognise a Weyl operator given as a matrix.", work="S")
for name, expr in (("", "type(it).__name__"), (".__iter__", "iter(it) is not None"), (".__next__", "str(next(it))")):
    lack(f"stim.PauliStringIterator{name}", f"import stim\nit = stim.PauliString.iter_all(2)\nout = {expr}",
         ("sdim.PauliStringIterator", "sdim.PauliString"),
         "With stim.PauliString.iter_all: iterator over Pauli strings.", work="S")

# --------------------------------------------------------------------------------------- CliffordString

C = "import stim\nc = stim.CliffordString('H,S,X')\nd = stim.CliffordString('S,S,H')\n"
CLIFFORD = [
    ("", C + "out = str(c)", "A string of one-qudit Cliffords, each a SL(2, Z_q) matrix and a Pauli."),
    (".__init__", C + "out = len(stim.CliffordString(4))", "Construct from a length, names or a circuit."),
    (".__add__", C + "out = str(c + d)", "Concatenate."),
    (".__iadd__", C + "c += d\nout = str(c)", "Concatenate in place."),
    (".__eq__", C + "out = c == c.copy()", "Equality."),
    (".__getitem__", C + "out = c[1].name", "One gate or a slice."),
    (".__setitem__", C + "c[0] = 'X'\nout = str(c)", "Replace gates."),
    (".__len__", C + "out = len(c)", "Length."),
    (".__mul__", C + "out = str(c * d)", "Qudit-wise composition."),
    (".__imul__", C + "c *= d\nout = str(c)", "Composition in place."),
    (".__rmul__", C + "out = str(2 * c)", "Repeat."),
    (".__pow__", C + "out = str(c ** 2)", "Qudit-wise powers."),
    (".__ipow__", C + "c **= 2\nout = str(c)", "Powers in place."),
    (".__repr__", C + "out = repr(c)", "Text form that rebuilds it."),
    (".__str__", C + "out = str(c)", "Text form."),
    (".copy", C + "out = str(c.copy())", "Copy."),
    (".random", "import stim\nout = len(stim.CliffordString.random(5))", "Uniform random one-qudit Cliffords."),
    (".all_cliffords_string", "import stim\nout = len(stim.CliffordString.all_cliffords_string())",
     "All one-qudit Cliffords (q^3 (q^2 - 1) of them mod phase, so only small q)."),
    (".x_outputs", C + "out = str(c.x_outputs()[0])", "Images of X on every qudit."),
    (".y_outputs", C + "out = str(c.y_outputs()[0])", "Images of Y on every qudit."),
    (".z_outputs", C + "out = str(c.z_outputs()[0])", "Images of Z on every qudit."),
]
for suffix, ref, note in CLIFFORD:
    lack(f"stim.CliffordString{suffix}", ref, ("sdim.CliffordString",), "With stim.CliffordString. " + note, work="S")

# ------------------------------------------------------------------------------------------------- Flow

F = "import stim\nf = stim.Flow('X_ -> XX xor rec[-1]')\ng = stim.Flow('Z_ -> Z_')\n"
FLOWS = [
    ("", F + "out = str(f)", "A stabilizer flow P -> Q xor records, checked against a circuit."),
    (".__init__", F + "out = str(stim.Flow(input=stim.PauliString('X'), output=stim.PauliString('Z'), measurements=[0]))",
     "Build from text or parts."),
    (".__eq__", F + "out = f == g", "Equality."),
    (".__mul__", F + "out = str(f * g)", "Product of two flows."),
    (".__str__", F + "out = str(f)", "Text form."),
    (".__repr__", F + "out = repr(f)", "Text form that rebuilds it."),
    (".input_copy", F + "out = str(f.input_copy())", "The input Pauli."),
    (".output_copy", F + "out = str(f.output_copy())", "The output Pauli."),
    (".measurements_copy", F + "out = f.measurements_copy()", "The record indices."),
    (".included_observables_copy", F + "out = stim.Flow('X -> X xor obs[2]').included_observables_copy()",
     "The observable indices."),
]
for suffix, ref, note in FLOWS:
    lack(f"stim.Flow{suffix}", ref, ("sdim.Flow",), "With stim.Flow. " + note, use=2, work="M", task="error search, regions and flows")

# ---------------------------------------------------------------------------------------- FlipSimulator

FS = "stim.FlipSimulator"
# A circuit with a certain X error before a measurement, a detector and an observable.
F_R = ("import stim\nc = stim.Circuit('X_ERROR(1) 0\\nM 0 1\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]\\n"
       "OBSERVABLE_INCLUDE(0) rec[-2]')\ns = stim.FlipSimulator(batch_size=3, seed=1)\ns.do(c)\n")
F_S = ("import random\nimport numpy as np\nfrom sdim import Circuit, Program\nrandom.seed(1)\nnp.random.seed(1)\n"
       "c = Circuit(2, q)\nc.add_gate('N1', 0, noise_channel='f', prob=1.0)\nc.add_gate('M', [0, 1])\n"
       "c.add_gate('DETECTOR', expr='rec[-2]')\nc.add_gate('DETECTOR', expr='rec[-1]')\n"
       "c.add_gate('LOGICAL_OBSERVABLE', expr='rec[-2]')\ndet, obs = Program(c).sample_detectors(3)\n")
WHOLE = ("No simulator object: Program.sample_detectors runs the Pauli frame sampler over a whole circuit, "
         "with shots in place of batch_size; its arrays are shots by detectors, the transpose of Stim's. ")


def flips(name, ref, code, note, *, grid="frame_sample"):
    add(f"{FS}{name}", DIFF, sdim="Program(circuit).sample_detectors / sample_measurements", ref=F_R + ref,
        code=F_S + code, note=WHOLE + note, test=T_DETECTORS, grid=grid)


DET_R, DET_S = "out = s.get_detector_flips().astype(int).tolist()", "out = (det.T != 0).astype(int).tolist()"
flips("", DET_R, DET_S, "Flips are values mod q. No incremental stepping or frame access.")
flips(".__init__", "out = s.batch_size", "out = det.shape[0]",
      "disable_stabilizer_randomization has no equal; seeding is by np.random.seed and random.seed.")
flips(".batch_size", "out = s.batch_size", "out = det.shape[0]", "It is the shots argument.")
flips(".do", DET_R, DET_S, "A circuit cannot be fed in pieces that continue the same frames.")
flips(".get_detector_flips", DET_R, DET_S, "All detectors at once; index by slicing, no bit_packed per detector.")
flips(".get_observable_flips", "out = s.get_observable_flips().astype(int).tolist()",
      "out = (obs.T != 0).astype(int).tolist()", "The second returned array, shots by observables (transposed from Stim's).")
flips(".get_measurement_flips", "out = s.get_measurement_flips().astype(int).tolist()",
      "noisy = Program(c).sample_measurements(3)\nclean = Program(c.without_noise()).sample_measurements(3)\n"
      "out = ((noisy - clean) % q != 0).T.astype(int).tolist()",
      "Outcomes, not flips: a user subtracts a noiseless reference, which is valid only for deterministic records.")
flips(".num_detectors", "out = s.num_detectors", "out = det.shape[1]", "The second axis of the array.", grid="none")
flips(".num_observables", "out = s.num_observables", "out = obs.shape[1]", "The second axis of the array.",
      grid="none")
flips(".num_measurements", "out = s.num_measurements", "out = Program(c).sample_measurements(3).shape[1]",
      "The second axis of the measurement array.", grid="none")
flips(".num_qubits", "out = s.num_qubits", "out = c.num_qudits", "Circuit.num_qudits.", grid="none")

SF = "import stim\nimport numpy as np\ns = stim.FlipSimulator(batch_size=2, num_qubits=2, seed=1, disable_stabilizer_randomization=True)\n"
FRAMES = [
    ("append_measurement_flips", "s.append_measurement_flips(np.array([[True, False]]))\nout = s.num_measurements", 1,
     "Inject record flips computed outside."),
    ("broadcast_pauli_errors",
     "s.broadcast_pauli_errors(pauli='X', mask=np.array([[True, False], [False, False]]))\n"
     "out = [str(p) for p in s.peek_pauli_flips()]", 2,
     "Apply X^a Z^b to the frames selected by a (qudit, shot) mask; an N1 gate cannot choose shots."),
    ("set_pauli_flip", "s.set_pauli_flip('X', qubit_index=1, instance_index=0)\nout = str(s.peek_pauli_flips(instance_index=0))", 2,
     "Set one frame entry (x, z mod q)."),
    ("peek_pauli_flips", "s.do(stim.Circuit('X_ERROR(1) 0'))\nout = [str(p) for p in s.peek_pauli_flips()]", 2,
     "Read the Pauli frame of each shot between instructions."),
    ("to_numpy", "xs, zs, *_ = s.to_numpy(output_xs=True, output_zs=True)\nout = [list(xs.shape), list(zs.shape)]", 1,
     "Export the frames and record flips as arrays."),
    ("copy", "out = s.copy().batch_size", 1, "Copy a simulator mid-circuit."),
    ("clear", "s.do(stim.Circuit('M 0'))\ns.clear()\nout = s.num_measurements", 1,
     "Reset the frames and records for reuse."),
]
for name, body, use, what in FRAMES:
    lack(f"{FS}.{name}", SF + body, ("sdim.FlipSimulator",),
         "With stim.FlipSimulator (an interactive frame simulator over sdim's frame kernel). " + what,
         use=use, work="M")

add(f"{FS}.generate_bernoulli_samples", UNWANTED,
    ref="import stim\ns = stim.FlipSimulator(batch_size=1, seed=1)\nout = int(s.generate_bernoulli_samples(8, p=1).sum())",
    note="A random-bit utility unrelated to simulating: numpy.random.Generator.random(n) < p is the same thing "
         "for anyone writing custom masks.")
