"""xtim's exception and warning classes: how each is raised, and what sdim raises for the same request."""

from . import DIFF, MISSING, SAME, UNWANTED, entry
from .xtim_common import RAISED, SD, XT

PROBES = []


def add(name, status, ref="", code="", **kw):
    PROBES.append(entry(f"xtim.{name}", status, ref=XT + RAISED + ref if ref else "",
                        code=SD + RAISED + code if code else "", **kw))


def raising(name, ref, code, sdim, note, test, status=DIFF, q=""):
    add(name, status, ref=ref, code=code, sdim=sdim, note=note, test=test, grid="none", q=q)


RANDOM = "H 0\\nM 0\\nDETECTOR rec[-1]"
T_DEPTH = "H 0\\nT 0\\nH 0\\nT 0\\nH 0\\nM 0\\nDETECTOR rec[-1]"

raising("XtimError",
        "out = []\nfor f in (lambda: xtim.Circuit('FOO 0'), lambda: xtim.XdemSampler('xdem 9')):\n"
        "    try:\n        f()\n    except xtim.XtimError as error:\n        out.append(type(error).__name__)\n",
        "out = []\nfor f in (lambda: from_stim('FOO 0', q), lambda: M.read_xdem('xdem 9')):\n"
        "    try:\n        f()\n    except ValueError as error:\n        out.append(type(error).__name__)\n",
        "ValueError (MagicCircuitError, sdim._magic_xdem.XdemError)",
        "sdim has no common base class of its own: every refusal is a ValueError.",
        "tests/test_stim_io.py::test_refusals")
raising("XtimParseError",
        "try:\n    xtim.Circuit('H 0\\nFOO 1')\nexcept xtim.XtimParseError as e:\n"
        "    out = [type(e).__name__, [line for line, _ in e.errors], bool(e.hint), e.location]\n",
        "try:\n    from_stim('H 0\\nFOO 1', q)\nexcept ValueError as e:\n"
        "    out = [type(e).__name__, str(e), hasattr(e, 'errors'), hasattr(e, 'hint')]\n",
        "ValueError", "A plain ValueError whose message names the line. No errors list, .hint or .location, and "
        "only the first bad line is reported.", "tests/test_stim_io.py::test_refusals")
raising("XtimRejectError",
        f"try:\n    xtim.Circuit('{T_DEPTH}').detector_error_model_text()\nexcept xtim.XtimRejectError as e:\n"
        "    out = [type(e).__name__, e.kind, e.gate_index]\n",
        f"try:\n    M.detector_error_model_text(from_stim('{T_DEPTH}', q))\nexcept M.MagicCircuitError as e:\n"
        "    out = [type(e).__name__, e.code, list(e.gates)]\n",
        "sdim.magic.MagicCircuitError (.code, .gates)",
        "A ValueError with a code and the two instruction indices, in place of kind and gate_index.",
        "tests/test_magic_merge.py::test_noncommuting_after_merging_is_refused_by_name")
raising("XtimDemError",
        f"out = raised(lambda: xtim.Circuit('{RANDOM}').detector_error_model_text())\n",
        f"c = from_stim('{RANDOM}', q)\nif q == 2:\n    out = raised(lambda: M.detector_error_model_text(c))\n"
        "else:\n    from sdim.dem import DetectorErrorModel\n"
        "    out = raised(lambda: DetectorErrorModel.from_circuit(c))\n",
        "ValueError / MagicCircuitError (NONDETERMINISTIC_DETECTOR)",
        "A ValueError subclass or ValueError; no .hint and no .nondeterministic list (MagicCircuitError has "
        ".targets).", "tests/test_magic_sampler.py::test_api")
raising("XtimXdemError",
        "out = raised(lambda: xtim.XdemSampler('xdem 9'))\n",
        "out = raised(lambda: M.read_xdem('xdem 9'))\n",
        "XdemError (a ValueError)", "A ValueError subclass that sdim.magic does not export by name; catch ValueError.",
        "tests/test_magic_xdem_q2.py::test_reader_is_xtims", q="reading an xdem text takes no circuit dimension")
raising("XtimTwirlRefusal",
        f"try:\n    xtim.compile_twirl_sampler('{T_DEPTH}')\nexcept xtim.XtimTwirlRefusal as e:\n"
        "    out = [type(e).__name__, e.twirl_class.value]\n",
        f"try:\n    M.compile_sampler(from_stim('{T_DEPTH}', q))\nexcept M.MagicCircuitError as e:\n"
        "    out = [type(e).__name__, e.twirl_class]\n",
        "sdim.magic.MagicCircuitError (.twirl_class)",
        "Same class name in .twirl_class (a string, not an enum), on another exception type.",
        "tests/test_magic_merge.py::test_merge_verdicts_agree_with_xtim_at_q2")

NOT_STRICT = "H 0\\nH 1\\nCX 0 1\\nT 1\\nMX 0\\nDETECTOR rec[-1]"
raising("XtimFidelityRefusal",
        "out = []\nfor text in ('H 0', 'M 0\\nOUTPUT_QUBITS o 0'):\n"
        "    try:\n        xtim.RecordFidelity(xtim.compile_twirl_sampler(text))\n"
        "    except xtim.XtimFidelityRefusal as e:\n        out.append(e.code)\n",
        "out = []\nfor text in ('H 0', 'M 0\\nOUTPUT_QUBITS o 0'):\n    c = from_stim(text.split('\\nOUT')[0], q)\n"
        "    if 'OUT' in text:\n        c.add_gate('OUTPUT_QUBITS', name='o', qudits=[0])\n"
        "    try:\n        M.RecordFidelity(M.compile_fidelity(c))\n"
        "    except M.MagicCircuitError as e:\n        out.append(e.code)\n",
        "sdim.magic.MagicCircuitError (.code, the RF_* names)",
        "MagicCircuitError with xtim's RF_* code in most cases. A measured output qubit is RF_RECORD_ON_OUTPUT in "
        "sdim, where xtim says RF_OUTPUT_MEASURED.", "tests/test_magic_output.py::test_every_named_refusal")

BIG = "''.join(f'RX {i}\\nT {i}\\n' for i in range(40)) + 'OUTPUT_QUBITS o ' + ' '.join(map(str, range(40)))"
raising("XtimCapacityError",
        f"out = raised(lambda: xtim.compile_twirl_sampler({BIG}))\n",
        "c = from_stim(''.join(f'RX {i}\\nT {i}\\n' for i in range(40)), q)\n"
        "c.add_gate('OUTPUT_QUBITS', name='o', qudits=list(range(40)))\n"
        "M.compile_fidelity(c).sample(10, seed=1)\nout = 'no error'\n",
        "none (the circuit is accepted)",
        "sdim keeps no state of 2^rank branches, so the circuit that overflows xtim's state is sampled. Where sdim "
        "has a size limit of its own (DEM lines) it raises ValueError, and a failed allocation MemoryError.",
        "tests/test_magic_dem_lines.py::test_budget_refuses_by_count_at_large_q")

add("XtimInvariantError", UNWANTED, ref="out = xtim.XtimInvariantError.__doc__\n",
    note="Signals a bug inside xtim's engine ('please report it'); no request of a user raises it.")
add("XtimGpuError", MISSING, ref="out = raised(lambda: xtim.XdemSampler('', device='cuda'))\n"
    "assert out == 'XtimGpuError', out\n", absent=("sdim.gpu",), use=1, work="S",
    note="sdim has no GPU sampler, so nothing raises a GPU error. It comes with GPU sampling.")
raising("XtimStimMissingError",
        "import sys\nsys.modules['stim'] = None\nout = raised(lambda: xtim.Circuit('M 0').detector_error_model())\n",
        "import sys\nsys.modules['stim'] = None\n"
        "out = raised(lambda: M.detector_error_model(from_stim('M 0', q)))\n",
        "ImportError", "A plain ImportError (ModuleNotFoundError), with no sdim class of its own.",
        "tests/test_magic_dem_lines.py::test_stim_text_of_clifford_circuits_is_stims_dem")

add("XtimWarning", DIFF,
    ref="out = [issubclass(xtim.XtimDemWarning, xtim.XtimWarning), issubclass(xtim.XtimWarning, UserWarning)]\n",
    code="import warnings\nfrom sdim.examples import load_example\nc = load_example('magic_state_verification', dimension=q)\n"
         "with warnings.catch_warnings(record=True) as seen:\n    warnings.simplefilter('always')\n"
         "    r = M.postselected_logical_error_rate(c, p=1e-3, shots=100, seed=1)\n"
         "out = [type(r.warnings).__name__, len(seen)]\n",
    sdim="UserWarning, and lists such as PostselectedLER.warnings",
    note="sdim has no warning base class or subclasses of its own, so a filter by category cannot single out sdim.",
    test="tests/test_magic_tools.py::test_rescaling_and_warnings")

add("XtimDemWarning", MISSING,
    ref="import warnings\nwith warnings.catch_warnings(record=True) as seen:\n    warnings.simplefilter('always')\n"
        "    xtim.Circuit('H 0\\nM 0\\nPAULI_EXPECTATION(0) Z0').detector_error_model_text()\n"
        "out = [w.category.__name__ for w in seen]\nassert out == ['XtimDemWarning']\n",
    code="import warnings\nfrom sdim import Circuit\nc = Circuit(1, q)\nc.add_gate('H', 0)\nc.add_gate('M', 0)\n"
         "with warnings.catch_warnings(record=True) as seen:\n    warnings.simplefilter('always')\n"
         "    M.expectation_model(c, ['Z0']).to_dem()\n"
         "assert seen, 'the gauge column was dropped without a warning'\n",
    use=1, work="S",
    note="ExpectationModel.to_dem(drop_gauge=True) leaves a gauge column out silently; xtim warns once.")

for name, reason in (
        ("XtimPerformanceWarning", "xtim's own text says that nothing raises it since engine 13 (no slow path is "
                                   "left to warn about)."),
        ("XtimCorrectnessWarning", "Raised only when xtim's self-check finds a bug in its own engine."),
        ("XtimVerificationWarning", "xtim's own text says that the production samplers no longer raise it.")):
    add(name, UNWANTED, ref=f"out = xtim.{name}.__doc__\n", note=reason)

# The classes of refusal.
add("TwirlClass", DIFF,
    ref="out = [c.value for c in xtim.TwirlClass]\n",
    code="out = sorted({M.MagicCircuitError(c, '').twirl_class for c in "
         "('NONCOMMUTING_T_GATES', 'FAULT_BETWEEN_MERGED_GATES')})\n",
    sdim="MagicCircuitError.twirl_class (a string)",
    note="No enum. sdim names the two classes that are refusals of a circuit (OUTSIDE_T_DEPTH_1, "
         "NONCOMMUTING_MAGIC); the other four are limits of xtim's engine.",
    test="tests/test_magic_merge.py::test_merge_verdicts_agree_with_xtim_at_q2", q="it lists names")

for name, text in (("OUTSIDE_T_DEPTH_1", T_DEPTH),
                   ("NONCOMMUTING_MAGIC",
                    "H 0\\nT 0\\nH 0\\nT 0\\nX_ERROR(0.1) 0\\nT_DAG 0\\nH 0\\nT_DAG 0\\nH 0\\nM 0")):
    raising(f"TwirlClass.{name}",
            f"try:\n    xtim.compile_twirl_sampler('{text}')\nexcept xtim.XtimTwirlRefusal as e:\n"
            "    out = e.twirl_class.value\n",
            f"try:\n    M.compile_sampler(from_stim('{text}', q))\nexcept M.MagicCircuitError as e:\n"
            "    out = e.twirl_class\n",
            "MagicCircuitError.twirl_class", "", "tests/test_magic_merge.py::test_merge_verdicts_agree_with_xtim_at_q2",
            status=SAME)

# 64 rounds of a check whose blocks merge: xtim's propagation table meets the faults first.
ROUNDS = r'''
block = "T_DAG 0\nH 0\nT 0\nH 0\nH 0\nT_DAG 0\nH 0\nDEPOLARIZE1(0.01) 0\nH 1\nCX 1 0\nT 0\n"
block += "DEPOLARIZE1(0.01) 0\nDEPOLARIZE1(0.01) 1\nMX 1\nR 1\nDETECTOR rec[-1]\n"
text = "H 0\nT 0\n" + block * 64 + "T_DAG 0\nMX 0\nDETECTOR rec[-1]\n"
'''
add("TwirlClass.LAW_LIMITATION_PROPAGATION", UNWANTED,
    ref=ROUNDS + "try:\n    xtim.compile_twirl_sampler(text)\n    out = 'accepted'\n"
                 "except xtim.XtimTwirlRefusal as e:\n    out = e.twirl_class.value\n",
    note="A limit of xtim's propagation table, not a feature: sdim accepts such circuits and gives the exact law "
         "(tests/test_magic_merge.py::test_a_circuit_that_xtim_refuses_as_propagation_limited_is_exact).")
add("TwirlClass.LAW_LIMITATION_CARRIED_AXIS", UNWANTED, ref="out = xtim.TwirlClass.LAW_LIMITATION_CARRIED_AXIS.value\n",
    note="A limit of xtim's carried-state route (a test API by its own text). sdim composes producer and consumer "
         "into one circuit and has no such refusal.")
add("TwirlClass.EXPECTATIONS_NOT_SERVED", UNWANTED,
    ref="s = xtim.compile_twirl_sampler('M 0')\ntry:\n    xtim.Circuit('M 0').compile_detector_sampler(seed=1)"
        ".sample(1, return_expectations=True)\nexcept xtim.XtimTwirlRefusal as e:\n    out = e.twirl_class.value\n",
    note="Names a request that xtim refuses. sdim's sampler has no return_expectations argument (TypeError); "
         "values come from sdim.magic.expectation_model.")
add("TwirlClass.RAW_RECORDS_NOT_SERVED", UNWANTED,
    ref="try:\n    xtim.Circuit('M 0').compile_detector_sampler(seed=1).sample(1, return_measurements=True)\n"
        "except xtim.XtimTwirlRefusal as e:\n    out = e.twirl_class.value\n",
    note="Names a request that xtim refuses. sdim's magic sampler has no return_measurements argument either; raw "
         "records of a Clifford circuit come from sdim.Program.")
