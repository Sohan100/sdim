"""Every instruction of xtim's circuit language: the same action in sdim."""

from . import DIFF, MISSING, SAME, UNWANTED, entry
from .xtim_common import LAW, SD, SD_STATE, XT, XT_STATE

PROBES = []

GATES_TEST = "tests/test_stim_io.py::{}"
ONE_QUBIT_TEST = GATES_TEST.format("test_one_qubit_table_is_stims_gate")
TWO_QUBIT_TEST = GATES_TEST.format("test_two_qubit_table_is_stims_gate")


def add(name, status, **kw):
    PROBES.append(entry(f"xtim-gate.{name}", status, **kw))


# ------------------------------------------------------------------ unitary gates: the Choi state
def choi(gates, n):
    """The gate on one half of n maximally entangled pairs: the output state fixes the gate."""
    return "".join(f"H {n + i}\nCX {n + i} {i}\n" for i in range(n)) + gates + "\n"


def choi_snippets(body, n):
    ref = XT_STATE + (f"text = {body!r} + 'OUTPUT_QUBITS out {' '.join(map(str, range(2 * n)))}'\n"
                      f"out = state(xtim.Circuit(text), range({2 * n}))\n")
    code = SD_STATE + (f"c = from_stim({body!r}, q)\n"
                       f"c.add_gate('OUTPUT_QUBITS', name='out', qudits=list(range({2 * n})))\n"
                       f"out = state(c, range({2 * n}))\n")
    return ref, code


def unitary(name, gates, n, sdim, test, extra_ref="", extra_code="", status=SAME, note="", grid="build"):
    ref, code = choi_snippets(choi(gates, n), n)
    add(name, status, sdim=sdim, ref=ref + extra_ref, code=code + extra_code, note=note, test=test, grid=grid)


ONE = {"H": "H", "H_XZ": "H", "S": "P", "SQRT_Z": "P", "S_DAG": "P_INV", "SQRT_Z_DAG": "P_INV", "X": "X",
       "Z": "Z", "I": "I", "Y": "from_stim (P_INV, X, P)"}
for name in ("H H_XZ S SQRT_Z S_DAG SQRT_Z_DAG X Y Z I SQRT_X SQRT_X_DAG SQRT_Y SQRT_Y_DAG H_XY H_YZ H_NXY "
             "H_NXZ H_NYZ C_XYZ C_ZYX C_NXYZ C_NZYX C_XNYZ C_XYNZ C_ZNYX C_ZYNX").split():
    unitary(name, f"{name} 0", 1, ONE.get(name, "from_stim (a product of H, P, P_INV)"), ONE_QUBIT_TEST)

TWO = {"CZ": "CZ", "ZCZ": "CZ", "SWAP": "SWAP", "II": "I"}
for name in ("CZSWAP SWAPCZ SWAP CXSWAP SWAPCX ISWAP ISWAP_DAG SQRT_XX SQRT_XX_DAG SQRT_YY SQRT_YY_DAG SQRT_ZZ "
             "SQRT_ZZ_DAG XCX XCY YCX YCY II").split():
    unitary(name, f"{name} 0 1", 2, TWO.get(name, "from_stim (a product of H, P, CNOT, CZ, SWAP)"), TWO_QUBIT_TEST)

# Controlled Paulis, also controlled by a measurement record (the record is copied onto qubit 8).
def feedback(line):
    return (f"body2 = 'X 0\\nH 8\\nM 0\\n{line}\\n'\n",
            )


for name, sdim, line in (("CX", "CNOT", "CX rec[-1] 8"), ("CNOT", "CNOT", "CNOT rec[-1] 8"),
                         ("ZCX", "CNOT", "ZCX rec[-1] 8"), ("CY", "from_stim (CNOT between P_INV and P)", "CY rec[-1] 8"),
                         ("ZCY", "from_stim (CNOT between P_INV and P)", "ZCY rec[-1] 8"),
                         ("CZ", "CZ", "CZ rec[-1] 8"), ("ZCZ", "CZ", "ZCZ rec[-1] 8")):
    fed = f"X 0\n{'H 8' + chr(10) if 'Z' in line.split()[0][-1] else ''}M 0\n{line}\n"
    ref = f"feed = xtim.Circuit({fed!r} + 'OUTPUT_QUBITS f 8')\nout = [out, state(feed, [8])]\n"
    code = (f"feed = from_stim({fed!r}, q)\nfeed.add_gate('OUTPUT_QUBITS', name='f', qudits=[8])\n"
            "out = [out, state(feed, [8])]\n")
    unitary(name, f"{name} 0 1", 2, sdim, "tests/test_magic_feedback.py::test_feedback_law_matches_xtim_at_q2",
            ref, code)

for name in ("XCZ", "YCZ"):
    fed = f"X 0\nM 0\n{name} 8 rec[-1]\n"
    ref = f"feed = xtim.Circuit({fed!r} + 'OUTPUT_QUBITS f 8')\nout = [out, state(feed, [8])]\n"
    code = (f"try:\n    from_stim({fed!r}, q)\n    out = [out, 'read']\n"
            "except ValueError as error:\n    out = [out, 'refused: ' + str(error)]\n")
    unitary(name, f"{name} 0 1", 2, "from_stim (CNOT reversed, with basis changes)", TWO_QUBIT_TEST, ref, code,
            status=DIFF, note=f"The unitary is the same. xtim (as Stim) also takes `{name} q rec[-k]` as feedback; "
                              "sdim's from_stim refuses that form (write CX or CY rec[-k] q).")

GATE_TEST = "tests/test_magic_gates.py::{}"
for name, gates, n, sdim in (("T", "T 0", 1, "T"), ("T_DAG", "T_DAG 0", 1, "T_INV (alias T_DAG)"),
                             ("CS", "CS 0 1", 2, "CS"), ("CS_DAG", "CS_DAG 0 1", 2, "CS_INV (alias CS_DAG)"),
                             ("CCZ", "CCZ 0 1 2", 3, "CCZ"), ("CH", "CH 0 1", 2, "CH")):
    unitary(name, gates, n, sdim, GATE_TEST.format("test_qubit_laws_match_xtim"))
for name, sdim in (("TPP", "TPP"), ("TPP_DAG", "TPP_INV (alias TPP_DAG)"), ("SPP", "SPP"),
                   ("SPP_DAG", "SPP_INV (alias SPP_DAG)")):
    unitary(name, f"{name} !X0*Y1 Z0*Z1", 2, sdim, GATE_TEST.format("test_qubit_rotations_follow_xtim_and_stim"))


# ------------------------------------------------------------------ measurements and resets
def copied(body, qubits):
    """Runs `body` and gives the exact state of `qubits`, which hold copies of the records."""
    out = " ".join(map(str, qubits))
    ref = XT_STATE + f"out = state(xtim.Circuit({body!r} + 'OUTPUT_QUBITS o {out}'), {list(qubits)})\n"
    code = SD_STATE + (f"c = from_stim({body!r}, q)\nc.add_gate('OUTPUT_QUBITS', name='o', qudits={list(qubits)})\n"
                       f"out = state(c, {list(qubits)})\n")
    return ref, code


def noisy_record(line, prep):
    """The exact law of a noisy measurement M(0.125): the flip changes the record only."""
    text = f"{prep}{line}\\nDETECTOR rec[-1]\\n{line.replace('(0.125)', '')}\\nDETECTOR rec[-1]\\n"
    ref = LAW + f"flips = law(xtim.Circuit('{text}').detector_error_model_text())\nout = [out, flips]\n"
    code = LAW + (f"if q == 2:\n    out = [out, law(M.detector_error_model_text(from_stim('{text}', q)))]\n"
                  f"else:\n    from sdim.dem import DetectorErrorModel\n"
                  f"    DetectorErrorModel.from_circuit(from_stim('{text}', q)).compile_sampler(seed=1).sample(100)\n")
    return ref, code


def measure(name, prep0, prep1, sdim, noisy, ready=""):
    # Eigenstates of the measured basis, one with record 0 and one with record 1, and an inverted
    # target. Each qubit is measured twice, which shows the state that the measurement leaves.
    op = name
    body = (f"{prep0}\n{prep1}\n{op} 0\nCX rec[-1] 10\n{op} 0\nCX rec[-1] 11\n{op} 1\nCX rec[-1] 12\n"
            f"{op} 1\nCX rec[-1] 13\n{op} !1\nCX rec[-1] 14\n")
    ref, code = copied(body, range(10, 15))
    # An inverted record is a qubit notion: the sdim snippet leaves those two lines out at odd q.
    code = code.replace(f"c = from_stim({body!r}, q)",
                        f"c = from_stim({body!r} if q == 2 else {body.replace(f'{op} !1{chr(10)}CX rec[-1] 14{chr(10)}', f'{op} 1{chr(10)}CX rec[-1] 14{chr(10)}')!r}, q)")
    if noisy:
        r2, c2 = noisy_record(noisy, ready)
        ref, code = ref + r2, code + c2
    add(name, SAME, sdim=sdim, ref=ref, code=code, test="tests/test_stim_io.py::test_written_text_has_the_same_law",
        grid="measure_sample")


measure("M", "R 0", "X 1", "MEASURE (alias M)", "M(0.125) 0")
measure("MZ", "R 0", "X 1", "MEASURE (alias M)", "MZ(0.125) 0")
measure("MX", "H 0", "H 1\nZ 1", "M_X", "MX(0.125) 0", "RX 0\\n")
measure("MY", "H_YZ 0\nZ 0", "H_YZ 1", "from_stim (P_INV, M_X, P)", "MY(0.125) 0", "RY 0\\n")
# Measure and reset: the second record of each qubit is that of the reset state.
measure("MR", "R 0", "X 1", "MEASURE and RESET", "MR(0.125) 0")
measure("MRZ", "R 0", "X 1", "MEASURE and RESET", "MRZ(0.125) 0")
measure("MRX", "H 0", "H 1\nZ 1", "M_X, RESET and H", "MRX(0.125) 0", "RX 0\\n")
measure("MRY", "H_YZ 0\nZ 0", "H_YZ 1", "from_stim (P_INV, M_X, P, RESET)", "MRY(0.125) 0", "RY 0\\n")

# Products: a stabilizer state with known values, measured, and left in place.
for name, noisy in (("MPP", None), ("MXX", "MXX(0.125) 0 1"), ("MYY", "MYY(0.125) 0 1"), ("MZZ", "MZZ(0.125) 0 1")):
    if name == "MPP":
        body = ("H 0\nCX 0 1\nMPP X0*X1\nCX rec[-1] 10\nMPP Y0*Y1\nCX rec[-1] 11\nMPP !Z0*Z1\nCX rec[-1] 12\n")
        noisy = "MPP(0.125) Z0*Z1"
    else:
        body = (f"H 0\nCX 0 1\nMXX 0 1\nCX rec[-1] 9\n{name} 0 1\nCX rec[-1] 10\n{name} !0 1\nCX rec[-1] 11\n"
                "X 1\n" f"{name} 0 1\nCX rec[-1] 12\n")
    qubits = [0, 1, 10, 11, 12]
    ref, code = copied(body, qubits)
    if noisy:
        ready = {"MXX": "RX 0 1\\n", "MYY": "H 0\\nCX 0 1\\n"}.get(name, "")
        r2, c2 = noisy_record(noisy, ready)
        ref, code = ref + r2, code + c2
    add(name, SAME, sdim="from_stim (the product through one ancilla qubit)", ref=ref, code=code,
        test="tests/test_stim_io.py::test_random_noisy_circuits_have_stims_law", grid="measure_sample")

ref, code = copied("MPAD 1 0 1\nCX rec[-3] 10\nCX rec[-2] 11\nCX rec[-1] 12\n", range(10, 13))
add("MPAD", SAME, sdim="from_stim (measures the ancilla)", ref=ref, code=code,
    test="tests/test_stim_io.py::test_written_text_has_the_same_law", grid="measure_sample")

for name, prep, sdim in (("R", "H 0\nZ 0", "RESET (alias R)"), ("RZ", "X 0", "RESET"),
                         ("RX", "X 0", "RESET and H"), ("RY", "X 0", "from_stim (RESET, H, P)")):
    ref, code = copied(f"{prep}\n{name} 0\n", [0])
    add(name, SAME, sdim=sdim, ref=ref, code=code,
        test="tests/test_stim_io.py::test_written_text_has_the_same_law", grid="build")


# ------------------------------------------------------------------ noise: the exact law of its flips
def noise(name, line, n, sdim, approximate=False, status=SAME, note="", test=""):
    """Bell pairs, the channel, the pairs undone: the detectors give each qubit's X and Z error."""
    pre = "".join(f"H {n + i}\nCX {n + i} {i}\n" for i in range(n))
    post = "".join(f"CX {n + i} {i}\nH {n + i}\n" for i in range(n))
    ends = "M " + " ".join(map(str, range(2 * n))) + "\n" + "".join(f"DETECTOR rec[-{2 * n - i}]\n"
                                                                   for i in range(2 * n))
    text = f"{pre}{line}\n{post}{ends}"
    kw = "approximate_disjoint_errors=True" if approximate else ""
    ref = XT + LAW + f"out = law(xtim.Circuit({text!r}).detector_error_model_text({kw}))\n"
    # The Bell circuit is not its own inverse at odd q, so there the channel is sampled on |0> and |+>.
    odd = ("R " + " ".join(map(str, range(n))) + f"\nRX " + " ".join(map(str, range(n, 2 * n))) + f"\n{line}\n"
           + line.replace(" " + " ".join(map(str, range(n))), " " + " ".join(map(str, range(n, 2 * n))))
           if line.endswith(" ".join(map(str, range(n)))) else "R 0 1\nRX 2 3\n" + line)
    odd += ("\nM " + " ".join(map(str, range(n))) + "\nMX " + " ".join(map(str, range(n, 2 * n))) + "\n"
            + "".join(f"DETECTOR rec[-{2 * n - i}]\n" for i in range(2 * n)))
    code = SD + LAW + (f"if q == 2:\n    out = law(M.detector_error_model_text(from_stim({text!r}, q), {kw}))\n"
                       f"else:\n    from sdim.dem import DetectorErrorModel\n"
                       f"    model = DetectorErrorModel.from_circuit(from_stim({odd!r}, q))\n"
                       f"    det, _ = model.compile_sampler(seed=1, dtype='auto').sample(20000)\n"
                       f"    assert det.any()\n")
    add(name, status, sdim=sdim, ref=ref, code=code, note=note,
        test=test or "tests/test_stim_io.py::test_random_noisy_circuits_have_stims_law", grid="dem_sample")


noise("X_ERROR", "X_ERROR(0.125) 0", 1, "N1 with noise_channel='f'")
noise("Z_ERROR", "Z_ERROR(0.125) 0", 1, "N1 with noise_channel='p'")
noise("Y_ERROR", "Y_ERROR(0.125) 0", 1, "from_stim (N1 'f' between P_INV and P)")
noise("DEPOLARIZE1", "DEPOLARIZE1(0.125) 0", 1, "N1 with noise_channel='d'")
noise("DEPOLARIZE2", "DEPOLARIZE2(0.125) 0 1", 2, "N2")
noise("PAULI_CHANNEL_1", "PAULI_CHANNEL_1(0.1,0.02,0.03) 0", 1, "N1 with pauli_probs",
      test="tests/test_stim_io.py::test_correlated_error_chains_and_pauli_channels")
noise("PAULI_CHANNEL_2", "PAULI_CHANNEL_2(0.01,0.02,0.003,0.004,0.005,0.006,0.007,0.008,0.009,0.01,0.011,0.012,"
      "0.013,0.014,0.015) 0 1", 2, "N2 with pauli_probs",
      test="tests/test_stim_io.py::test_correlated_error_chains_and_pauli_channels")
CHAIN_TEST = "tests/test_stim_io.py::test_correlated_error_chains_and_pauli_channels"
noise("E", "E(0.2) X0 Z1", 2, "from_stim (N1/N2 pauli_probs, or an ancilla flip)", test=CHAIN_TEST)
noise("CORRELATED_ERROR", "CORRELATED_ERROR(0.2) X0 Y1", 2, "from_stim (N2 pauli_probs, or an ancilla flip)",
      test=CHAIN_TEST)
noise("ELSE_CORRELATED_ERROR", "E(0.2) X0\nELSE_CORRELATED_ERROR(0.3) Z0 Y1", 2, "from_stim (N2 pauli_probs)",
      approximate=True, status=DIFF, test=CHAIN_TEST,
      note="The DEM with approximate_disjoint_errors agrees at q = 2. sdim's from_stim refuses a chain of several "
           "alternatives on three or more qubits (xtim takes it).")

for name, line, n in (("I_ERROR", "I_ERROR(0.125) 0", 1), ("II_ERROR", "II_ERROR(0.125) 0 1", 2)):
    pre = "".join(f"H {n + i}\nCX {n + i} {i}\n" for i in range(n))
    post = "".join(f"CX {n + i} {i}\nH {n + i}\n" for i in range(n))
    body = f"{pre}{line}\n{post}"
    ref, code = copied(body, range(2 * n))
    add(name, SAME, sdim="from_stim (no gate)", ref=ref, code=code,
        test="tests/test_stim_io.py::test_qubits_named_only_by_zero_noise_are_kept", grid="build")


# ------------------------------------------------------------------ annotations and blocks
def dem_probe(name, text, sdim, status=SAME, note="", test=""):
    ref = XT + LAW + f"out = law(xtim.Circuit({text!r}).detector_error_model_text())\n"
    code = SD + LAW + (f"c = from_stim({text!r}, q)\nif q == 2:\n    out = law(M.detector_error_model_text(c))\n"
                       "else:\n    from sdim.dem import DetectorErrorModel\n"
                       "    out = str(DetectorErrorModel.from_circuit(c))\n")
    add(name, status, sdim=sdim, ref=ref, code=code, note=note, test=test, grid="dem")


BASE = "X_ERROR(0.125) 0\nX_ERROR(0.0625) 1\nM 0 1\n"
dem_probe("DETECTOR", BASE + "DETECTOR rec[-1]\nDETECTOR rec[-1] rec[-2]\n", "DETECTOR with expr=",
          test="tests/test_stim_io.py::test_random_noisy_circuits_have_stims_law")
dem_probe("OBSERVABLE_INCLUDE", BASE + "OBSERVABLE_INCLUDE(1) rec[-1]\nDETECTOR rec[-1]\n"
          "OBSERVABLE_INCLUDE(1) rec[-2]\n", "LOGICAL_OBSERVABLE with expr=",
          test="tests/test_stim_io.py::test_random_noisy_circuits_have_stims_law")
dem_probe("TICK", "X_ERROR(0.125) 0\nTICK\nM 0\nDETECTOR rec[-1]\n", "TICK",
          test="tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat")
dem_probe("REPEAT", "REPEAT 3 {\nX_ERROR(0.125) 0\nM 0\nDETECTOR rec[-1]\nR 0\n}\n", "from_stim unrolls it",
          status=DIFF, test="tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat",
          note="Same law. sdim has no REPEAT block: from_stim unrolls it, so memory and time grow with the "
               "count, and to_stim writes the unrolled lines.")

COORDS = "QUBIT_COORDS(1, 2) 0\nSHIFT_COORDS(10, 100)\nQUBIT_COORDS(3, 4) 1\nM 0 1\nSHIFT_COORDS(1, 1)\nDETECTOR(5, 6) rec[-1]\n"
for name in ("QUBIT_COORDS", "SHIFT_COORDS"):
    add(name, SAME, sdim="StimInfo.qubit_coords, detector_coords (from_stim(..., return_info=True))",
        ref=XT + f"c = xtim.Circuit({COORDS!r})\n"
                 "out = [c.get_final_qubit_coordinates(), c.get_detector_coordinates()]\n",
        code=SD + f"c, info = from_stim({COORDS!r}, q, return_info=True)\n"
                  "out = [info.qubit_coords, {k: v for k, v in enumerate(info.detector_coords)} "
                  "if isinstance(info.detector_coords, list) else info.detector_coords]\n",
        test="tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat", grid="read")

ref, code = copied("H 0\nCX 0 1\nT 0\n", [0, 1])
add("OUTPUT_QUBITS", SAME, sdim="OUTPUT_QUBITS (add_gate or from_stim)", ref=ref,
    code=SD_STATE + "text = 'H 0\\nCX 0 1\\nT 0\\n' + ('OUTPUT_QUBITS o 0 1' if q == 2 else '')\n"
                    "c = from_stim(text, q)\nif q != 2:\n    c.add_gate('OUTPUT_QUBITS', name='o', qudits=[0, 1])\n"
                    "out = state(c, [0, 1])\n",
    test="tests/test_stim_io.py::test_coordinates_output_qubits_decisions_and_repeat", grid="read")

DECIDE = "X 0\nM 0\nDECISION(0) rec[-1]\nR 1\nM 1\nDECISION(1) rec[-1]\n"
add("DECISION", DIFF, sdim="DECISION, sdim.magic.compile_decision_sampler",
    ref=XT + f"d = xtim.compile_twirl_sampler({DECIDE!r}).sample(4, seed=1).decisions\n"
             "bits = [[int(v) & 1, int(v) >> 1 & 1] for v in d.ravel()]\n"
             "T_AXIS = 'H 0\\nT 0\\nH 0\\nM 0\\nDECISION(0) rec[-1]'\n"
             "n = len(xtim.compile_twirl_sampler(T_AXIS).sample(64, seed=1).decisions)\nout = [bits, n]\n",
    code=SD + f"c = from_stim({DECIDE!r}, q) if q == 2 else None\n"
              "if c is None:\n    from sdim import Circuit\n    c = Circuit(2, q)\n    c.add_gate('X', 0)\n"
              "    c.add_gate('M', 0)\n    c.add_gate('DECISION', index=0, rec=0)\n    c.add_gate('M', 1)\n"
              "    c.add_gate('DECISION', index=1, rec=1)\n"
              "bits = M.compile_decision_sampler(c, seed=1).sample(4)[2].tolist()\nn = 'refused'\n"
              "if q == 2:\n    try:\n        t = from_stim('H 0\\nT 0\\nH 0\\nM 0\\nDECISION(0) rec[-1]', q)\n"
              "        n = len(M.compile_decision_sampler(t, seed=1).sample(64)[2])\n"
              "    except M.MagicCircuitError as error:\n        n = error.code\nout = [bits, n]\n",
    note="Same values for deterministic decisions. At q = 2 sdim refuses a random decision that reads a T axis "
         "(QUBIT_ROTATED_DECISION); xtim samples it.",
    test="tests/test_magic_columns_xtim.py::test_decisions_against_stored_xtim", grid="frame_sample")

add("PAULI_EXPECTATION", DIFF, sdim="sdim.magic.expectation_model(circuit, [(pauli, frame)])",
    ref=XT + "text = 'H 0\\nCX 0 1\\nPAULI_EXPECTATION(0) Z0*Z1\\nPAULI_EXPECTATION(1) X0*X1\\nZ_ERROR(0.125) 0'\n"
             "dem = xtim.Circuit(text + '\\nPAULI_EXPECTATION(2) Y0*Y1').detector_error_model_text()\n"
             "out = sorted(l for l in dem.splitlines() if l.startswith('error'))\n",
    code=SD + "from sdim import Circuit\nc = from_stim('H 0\\nCX 0 1\\nZ_ERROR(0.125) 0', q)\n"
              "m = M.expectation_model(c, ['Y0*Y1' if q == 2 else 'X0*X1'])\nvalue = m.value(0).value\n"
              "out = [m.num_expectations, str(m.to_dem())]\n"
              "try:\n    from_stim('PAULI_EXPECTATION(0) Z0', q)\nexcept ValueError:\n    out.append('no text form')\n",
    note="sdim has no PAULI_EXPECTATION instruction in circuit text (from_stim refuses it): declarations are "
         "passed to expectation_model. At q = 2 a random declaration that reads a T axis is refused.",
    test="tests/test_magic_expectations.py::test_qubit_dem_column_against_xtim", grid="dem")

add("IF", DIFF, sdim="sdim.magic.BranchedCircuit.add_if, compile_partitioned_sampler",
    ref=XT + "text = 'INPUT_BITS b 1\\nIF b[0] {\\nX_ERROR(1) 0\\n}\\nM 0\\nDETECTOR rec[-1]\\nOBSERVABLE_INCLUDE(0) rec[-1]'\n"
             "s = xtim.compile_twirl_sampler(text)\n"
             "bits = np.array([[0], [1], [0], [1]], np.uint8)\n"
             "det, obs, live, *_ = s.sample(4, seed=1, decision_bits=bits, return_mask=True)\n"
             "out = [det.ravel().tolist(), obs.ravel().tolist()]\n",
    code=SD + "from sdim import Circuit\nb = M.BranchedCircuit(1, q, 1)\np = 1 if q == 2 else 0.5\nflip = from_stim(f'X_ERROR({p}) 0', q)\n"
              "b.add_if(0, flip)\nrest = Circuit(1, q)\nrest.add_gate('M', 0)\n"
              "rest.add_gate('DETECTOR', expr='rec[-1]')\nrest.add_gate('LOGICAL_OBSERVABLE', expr='rec[-1]')\n"
              "b.add(rest)\nres = M.compile_partitioned_sampler(b, seed=1).sample([[0], [1], [0], [1]])\n"
              "out = [np.asarray(res[0]).ravel().tolist(), np.asarray(res[1]).ravel().tolist()]\n",
    note="sdim has no IF text (from_stim refuses it): the branches are built with BranchedCircuit.",
    test="tests/test_magic_branches.py::test_partitioned_sampler", grid="frame_sample")

add("INPUT_BITS", DIFF, sdim="sdim.magic.BranchedCircuit(num_qudits, dimension, num_inputs)",
    ref=XT + "text = 'INPUT_BITS b 2\\nIF b[1] {\\nX_ERROR(1) 0\\n}\\nIF !b[0] {\\nX_ERROR(1) 1\\n}\\nM 0 1\\n"
             "OBSERVABLE_INCLUDE(0) rec[-2]\\nOBSERVABLE_INCLUDE(1) rec[-1]'\n"
             "bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], np.uint8)\n"
             "det, obs = xtim.compile_twirl_sampler(text).sample(4, seed=1, decision_bits=bits)\n"
             "out = [[int(v) & 1, int(v) >> 1 & 1] for v in obs.ravel()]\n",
    code=SD + "from sdim import Circuit\nb = M.BranchedCircuit(2, q, 2)\n"
              "p = 1 if q == 2 else 0.5\ndef x(k):\n    return from_stim(f'X_ERROR({p}) {k}\\nI {1 - k}', q)\n"
              "b.add_if(1, x(0))\nb.add_if(0, x(1), value=0)\nrest = Circuit(2, q)\nrest.add_gate('M', [0, 1])\n"
              "rest.add_gate('LOGICAL_OBSERVABLE', expr='rec[-2]')\n"
              "rest.add_gate('LOGICAL_OBSERVABLE', expr='rec[-1]')\nb.add(rest)\n"
              "res = M.compile_partitioned_sampler(b, seed=1).sample([[0, 0], [0, 1], [1, 0], [1, 1]])\n"
              "out = np.asarray(res[1]).tolist()\n",
    note="Same law. sdim has no INPUT_BITS instruction and no named ports: the inputs are numbered in the "
         "BranchedCircuit, built in Python.",
    test="tests/test_magic_branches.py::test_partitioned_sampler", grid="frame_sample")

add("INPUT_QUBITS", DIFF, sdim="sdim.magic.input_state_of, compile_sampler_from_carried_state(input_qudits=)",
    ref=XT + "s = xtim.compile_twirl_sampler('INPUT_QUBITS a 0\\nM 0\\nDETECTOR rec[-1]')\n"
             "frames = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], np.uint8)\n"
             "out = s.sample(4, seed=1, input_pauli=frames)[0].ravel().tolist()\n",
    code=SD + "from sdim import Circuit\nstate = M.input_state_of(Circuit(1, q), [0])\n"
              "c = Circuit(1, q)\nc.add_gate('M', 0)\nc.add_gate('DETECTOR', expr='rec[-1]')\n"
              "s = M.compile_sampler_from_carried_state(c, state, [0], seed=1)\n"
              "det = s.sample(4, input_frame=np.array([[0, 0], [1, 0], [0, 1], [1, 1]]))[0]\n"
              "out = np.asarray(det).ravel().tolist()\n",
    note="Same law. sdim has no INPUT_QUBITS instruction: the ports are the argument input_qudits, and the "
         "carried state is that of a producer circuit.",
    test="tests/test_magic_branches.py::test_carried_state_law_matches_the_statevector", grid="frame_sample")

for name, line in (("HERALDED_ERASE", "HERALDED_ERASE(0.2) 0"),
                   ("HERALDED_PAULI_CHANNEL_1", "HERALDED_PAULI_CHANNEL_1(0.1,0.1,0,0) 0")):
    add(name, UNWANTED, ref=XT + f"try:\n    xtim.Circuit({line!r})\n    out = 'read'\n"
                                 "except xtim.XtimParseError as error:\n    out = str(error)\n",
        note="xtim 4.4.0 knows the name only to refuse it (XtimParseError: heralded noise is not supported), so "
             "there is no behaviour to match. sdim's from_stim refuses it too.")
