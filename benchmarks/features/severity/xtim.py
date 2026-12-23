"""
Does code written for xtim 4.4.0 get a wrong result from sdim without an error?

SEVERITY maps every "differs" id of the xtim comparison to (class, explanation):
"silent" (same spelling accepted, other result or meaning), "error" (xtim's spelling raises),
"name" (another name or shape, or extras that raise by themselves).

SILENT holds one pair per distinct silent problem, worst first: `ref` runs with xtim, `code` with
sdim, each in an empty directory, and the two `out` values differ.
"""

_XDEM = '"xdem 1 detectors 1 observables 1 gauge 1 hidden 0 tc 1\\naxis Q0 img D0 L0 gauge g0\\nerror(0.2) x Q0 rot -Q0\\n"'

_CLI = """import subprocess, sys
open('c.stim', 'w').write('X_ERROR(0.5) 0\\nM 0\\nDETECTOR rec[-1]\\n')
def run(*args):
    return subprocess.run([sys.executable, '-m', '{mod}', 'detect', '--in', 'c.stim', *args],
                          capture_output=True, check=True).stdout.decode()
"""


def _xt(body):
    return "import numpy as np\nimport xtim\n" + body


def _sd(body):
    return "import numpy as np\nimport sdim.magic as M\nfrom sdim.stim_io import from_stim\n" + body


def _item(name, ref, code, note):
    return dict(name=name, ref=ref, code=code, note=note)


_DEM_T = "'R 0 1\\nH 0\\nCX 0 1\\nPAULI_CHANNEL_1(0.2,0,0.3) 0\\nMPP X0*X1 Z0*Z1\\nDETECTOR rec[-1]\\nDETECTOR rec[-2]'"
_THRESHOLD = """try:
    {call}
    out = 'DEM returned'
except Exception:
    out = 'refused: 0.2 is above the threshold 0.01'
"""

_CONCAT = ("a = {read}('X_ERROR(1) 0\\nMPP Z0')\n"
           "b = {read}('M 1\\nOBSERVABLE_INCLUDE(0) rec[-1]')\n")

_SAMPLE_T = "'X_ERROR(1) 0\\nM 0 1\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]'"

_DECODER = """def decoder(dets):
    flips = np.zeros((len(dets), 1), bool)
    flips[dets[:, 0]] = True        # xtim passes bool rows: a mask
    return flips
"""

_LINE_REF = _xt("x = xtim.XdemSampler(" + _XDEM + """)
dets, st = x.sample(20000, seed=1, fired=True)
# a decoder that names line 0 (D0 L0) whenever D0 fired
lines = [np.array([0] if d else [], np.int64) for d in dets[:, 0]]
out = round(float(x.score(st, lines=lines, correction='none').mean()), 2)
""")

_LINE_CODE = _sd("x = M.compile_loop(M.read_xdem(" + _XDEM + """), seed=1)
dets, obs, st = x.sample(20000)
# the same decoder on x.lines, whose line 0 is D0 L0
fired = dets[:, 0]
ptr = np.concatenate(([0], np.cumsum(fired)))
lines = (ptr, np.zeros(ptr[-1], int), np.ones(ptr[-1], int))
out = round(float(x.score(st, lines=lines, correction='none').mean()), 2)
""")

SILENT = [
    _item("approximate_disjoint_errors_threshold",
          _xt(_THRESHOLD.format(call="xtim.Circuit(" + _DEM_T + ").detector_error_model_text(approximate_disjoint_errors=0.01)")),
          _sd(_THRESHOLD.format(call="M.detector_error_model_text(from_stim(" + _DEM_T + "), approximate_disjoint_errors=0.01)")),
          "A float threshold is read as True: the approximation is made however large the probabilities are."),
    _item("decoder_lines_dropped",
          _LINE_REF, _LINE_CODE,
          "MagicLoop.read_lines turns a line of x.lines made by a rotating fault into no fault at all, "
          "so score(lines=) and infidelity(lines=True) ignore the decoder's answer."),
    _item("concat_shares_hidden_ancilla",
          _xt(_CONCAT.format(read="xtim.Circuit") +
              "d, o = (a + b).compile_detector_sampler(seed=1).sample(3, separate_observables=True)\n"
              "out = o[:, 0].astype(int).tolist()\n"),
          _sd(_CONCAT.format(read="from_stim") +
              "d, o = M.compile_sampler(a + b, seed=1).sample(3)\nout = o[:, 0].tolist()\n"),
          "from_stim's ancilla for MPP (and noisy or pair measurements) is a numbered qudit; after a + b "
          "the second circuit's qubit of that number starts in the ancilla's state."),
    _item("sample_returns_tuple",
          _xt("s = xtim.Circuit(" + _SAMPLE_T + ").compile_detector_sampler(seed=1)\n"
              "dets = s.sample(10)\nout = len(dets)\n"),
          _sd("s = M.compile_sampler(from_stim(" + _SAMPLE_T + "), seed=1)\ndets = s.sample(10)\nout = len(dets)\n"),
          "sample(shots) gives (detectors, observables), not the detector array."),
    _item("sample_integers_not_bool",
          _xt("s = xtim.Circuit(" + _SAMPLE_T + ").compile_detector_sampler(seed=1)\n"
              "dets = s.sample(4, separate_observables=True)[0]\n"
              "out = dets[dets[:, 0]].shape[0]        # shots in which D0 fired\n"
              "out = [out, int((~dets[:, 1]).sum())]  # shots in which D1 did not\n"),
          _sd("s = M.compile_sampler(from_stim(" + _SAMPLE_T + "), seed=1)\n"
              "dets = s.sample(4)[0]\n"
              "out = dets[dets[:, 0]].tolist()\n"
              "out = [out, int((~dets[:, 1]).sum())]\n"),
          "Rows are int64 (XdemLaw: uint8), so masks become integer indices and ~ gives -1 and -2."),
    _item("decoder_gets_integers",
          _xt("x = xtim.XdemSampler('error(0.25) D0 L0\\nerror(0.25) D1\\n')\n" + _DECODER +
              "out = round(x.infidelity(20000, decoder, seed=1).mean, 2)\n"),
          _sd("x = M.compile_loop(M.read_xdem('error(0.25) D0 L0\\nerror(0.25) D1\\n'), seed=1)\n" + _DECODER +
              "out = round(x.infidelity(20000, decoder, seed=1).mean, 2)\n"),
          "infidelity passes int64 detectors to the decoder, not bool: an xtim decoder that masks with them is "
          "scored wrong."),
    _item("xdem_sample_other_pair",
          _xt("x = xtim.XdemSampler('error(1) D0\\nerror(1) D1 L0\\n')\n"
              "dets, status = x.sample(4, seed=1)\nout = [dets[0].tolist(), len(status)]\n"),
          _sd("x = M.read_xdem('error(1) D0\\nerror(1) D1 L0\\n')\n"
              "dets, status = x.sample(4, seed=1)\nout = [dets[0].tolist(), len(status)]\n"),
          "XdemModel.sample gives (unpacked detectors, observables) where xtim gives (b8-packed detectors, status)."),
    _item("output_state_signs",
          _xt("s = xtim.output_state(xtim.Circuit('R 0\\nX 0\\nRX 1'), [0, 1])\n"
              "out = sorted([p, v] for p, v in s.pauli_stabilizers)\n"),
          _sd("s = M.output_state(from_stim('R 0\\nX 0\\nRX 1'), [0, 1])\n"
              "out = sorted([p, v] for p, v in s.pauli_stabilizers)\n"),
          "Signs are exponents of -1 (0 means +1, 1 means -1) where xtim gives +1 and -1."),
    _item("extract_frame_pairs",
          _xt("out = xtim.extract_frame(xtim.Circuit('H 0\\nT 0\\nCX 0 1\\nM 1'), 'Z0')\n"),
          _sd("out = M.extract_frame(from_stim('H 0\\nT 0\\nCX 0 1\\nM 1'), 'Z0')\nout = [list(v) for v in out]\n"),
          "Pairs (k, coefficient) instead of k; here xtim gives [] (no record controls it) and sdim a record."),
    _item("cli_default_seed",
          _CLI.format(mod="xtim") + "out = run('--shots', '64') == run('--shots', '64')\n",
          _CLI.format(mod="sdim") + "out = run('--shots', '64') == run('--shots', '64')\n",
          "`detect` without --seed is reproducible in xtim (seed 0) and random in sdim."),
    _item("cli_dash_is_a_file",
          _CLI.format(mod="xtim") + "out = len(run('--shots', '5', '--seed', '1', '--out', '-').split())\n",
          _CLI.format(mod="sdim") + "out = len(run('--shots', '5', '--seed', '1', '--out', '-').split())\n",
          "`--out -` (and --obs_out -) is stdout in xtim; sdim writes a file named '-' and exits 0."),
    _item("dem_without_detector_coordinates",
          _xt("t = 'X_ERROR(0.1) 0\\nM 0\\nDETECTOR(1,2) rec[-1]'\n"
              "text = xtim.Circuit(t).detector_error_model_text()\nout = 'detector(1, 2) D0' in text\n"),
          _sd("t = 'X_ERROR(0.1) 0\\nM 0\\nDETECTOR(1,2) rec[-1]'\n"
              "text = M.detector_error_model_text(from_stim(t))\nout = 'detector(1, 2) D0' in text\n"),
          "The Python DEM functions drop DETECTOR coordinates unless detector_coordinates= is passed (the CLI keeps them)."),
    _item("from_stim_concat_detectors",
          _xt("c = xtim.Circuit('X_ERROR(1) 0\\nM 0\\nR 0\\nDETECTOR rec[-1]') + xtim.Circuit('M 1\\nDETECTOR rec[-1]')\n"
              "out = c.compile_detector_sampler(seed=1).sample(1)[0].astype(int).tolist()\n"),
          _sd("c = from_stim('X_ERROR(1) 0\\nM 0\\nR 0\\nDETECTOR rec[-1]') + from_stim('M 1\\nDETECTOR rec[-1]')\n"
              "out = M.compile_sampler(c, seed=1).sample(1)[0][0].tolist()\n"),
          "Known: with + or * the added detectors and observables still read the first copy's records."),
    _item("status_len_is_field_count",
          _xt("x = xtim.XdemSampler('error(0.1) D0\\n')\nout = len(x.sample(100, seed=1)[1])\n"),
          _sd("x = M.compile_loop(M.read_xdem('error(0.1) D0\\n'), seed=1)\nout = len(x.sample(100)[2])\n"),
          "Known: len(MagicStatus) is 8, the number of fields, not the number of shots."),
    _item("status_fired_other_numbering",
          _xt("x = xtim.XdemSampler(" + _XDEM + ")\ndets, st = x.sample(2000, seed=1, fired=True)\n"
              "out = [round(len(st.fired[1]) / 2000, 1)]\n"),
          _sd("x = M.compile_loop(M.read_xdem(" + _XDEM + "), seed=1)\nst = x.sample(2000)[2]\n"
              "out = [round(len(st.fired[1]) / 2000, 1)]\n"),
          "status.fired lists mechanisms of sdim's model with coefficients, not xdem line ids "
          "(here two entries per fired line)."),
    _item("dem_probability_convention",
          _xt("r = xtim.Circuit('X_ERROR(0.2) 0\\nM 0\\nDETECTOR rec[-1]').detector_error_model_with_reject()\n"
              "out = round(float(str(r.dem).split('(')[1].split(')')[0]), 3)\n"),
          _sd("r = M.detector_error_model_with_reject(from_stim('X_ERROR(0.2) 0\\nM 0\\nDETECTOR rec[-1]'))\n"
              "out = round(float(str(r.dem).split('(')[1].split(')')[0]), 3)\n"),
          "r.dem is sdim's compact DEM, whose probability is that of a uniform draw (q/(q-1) times stim's)."),
    _item("consume_positional",
          _xt("c = xtim.port.Consume(True, True)\nout = sorted(k for k in ('dets', 'decisions', 'observables') if getattr(c, k, False))\n"),
          "from sdim.port import Consume\nc = Consume(True, True)\n"
          "out = sorted(k for k in ('detectors', 'decisions', 'observables') if getattr(c, k, False))\n",
          "The second positional flag is decisions in xtim and observables in sdim."),
    _item("str_circuit_is_not_text",
          _xt("a, b = (xtim.Circuit(f'X_ERROR({p}) 0') for p in (0.1, 0.4))\nout = str(a) == str(b)\n"),
          _sd("a, b = (from_stim(f'X_ERROR({p}) 0') for p in (0.1, 0.4))\nout = str(a) == str(b)\n"),
          "str(circuit) is a gate-number listing without noise parameters, not circuit text."),
    _item("counters_shots",
          _xt("x = xtim.XdemSampler('error(0.1) D0 L0\\n')\nx.infidelity(1000, None, seed=1)\nout = x.counters()['shots']\n"),
          _sd("x = M.compile_loop(M.read_xdem('error(0.1) D0 L0\\n'), seed=1)\nx.infidelity(1000, None, seed=1)\n"
              "out = x.counters()['shots']\n"),
          "counters()['shots'] does not count infidelity's (or default sample) shots."),
    _item("group_partition",
          _xt("t = 'R 0 1\\nX_ERROR(0.5) 0 1\\nM 0 1\\nDETECTOR rec[-1] rec[-2]'\n"
              "r = xtim.compile_segment(t, xtim.port.Consume(dets=True, groups=True)).run(1000, 1)\n"
              "out = int(r.group_id.max()) + 1\n"),
          "from sdim.stim_io import from_stim\nfrom sdim.port import Consume, compile_segment\n"
          "t = 'R 0 1\\nX_ERROR(0.5) 0 1\\nM 0 1\\nDETECTOR rec[-1] rec[-2]'\n"
          "r = compile_segment(from_stim(t), Consume(detectors=True, groups=True)).run(1000, 1)\n"
          "out = int(r.group_id.max()) + 1\n",
          "Documented: group_id and group_keys group by the detector and axis totals, not by xtim's plan and residual Pauli."),
]


def _all(cls, why, *ids):
    return {i: (cls, why) for i in ids}


_C = "xtim.Circuit."
SEVERITY = {
    **_all("error", "from_stim raises on the instructions and targets it does not read.",
           "xtim-format.circuit-text(extended Stim)", "xtim-gate.IF", "xtim-gate.INPUT_BITS", "xtim-gate.INPUT_QUBITS",
           "xtim-gate.PAULI_EXPECTATION", "xtim-gate.XCZ", "xtim-gate.YCZ"),
    "xtim-gate.DECISION": ("error", "Deterministic decisions agree; a random one that reads a T axis is refused."),
    "xtim-gate.ELSE_CORRELATED_ERROR": ("error", "Longer chains on three or more qubits are refused by from_stim."),
    "xtim-gate.REPEAT": ("name", "Same law; from_stim unrolls the block, so only time and memory differ."),
    "xtim.Circuit": ("name", "sdim.Circuit takes (num_qudits, dimension); text goes through from_stim."),
    **_all("silent", "from_stim circuits: added detectors read the first copy (known), and + lets the second circuit "
           "use the first's hidden ancilla (new).", _C + "__add__", _C + "__iadd__"),
    **_all("silent", "Known: repeated from_stim detectors and observables still read the first copy's records.",
           _C + "__imul__", _C + "__mul__", _C + "__rmul__"),
    _C + "__init__": ("error", "sdim.Circuit(text) and sdim.Circuit() raise."),
    _C + "__len__": ("error", "len(c) raises. Edge: an empty sdim circuit is truthy, xtim's is falsy."),
    _C + "__repr__": ("name", "Display only."),
    _C + "__str__": ("silent", "str(c) is not circuit text and omits noise probabilities."),
    _C + "append": ("error", "No append method."),
    _C + "detector_error_model": ("silent", "sdim.magic's function drops coordinates and reads a float "
                                  "approximate_disjoint_errors threshold as True."),
    _C + "detector_error_model_text": ("silent", "Drops detector coordinates; a float approximate_disjoint_errors "
                                       "threshold is read as True."),
    _C + "detector_error_model_with_reject": ("silent", "Same two problems; the flags and reject list agree."),
    _C + "extract_frame": ("error", "No method (the function sdim.magic.extract_frame differs silently)."),
    _C + "get_detector_coordinates": ("error", "No method; StimInfo.detector_coords holds them."),
    _C + "num_expectations": ("error", "No attribute on a circuit."),
    _C + "num_qubits": ("error", "No attribute; num_qudits also counts from_stim's ancilla."),
    _C + "postselected_logical_error_rate": ("name", "A function of sdim.magic; refuses p > 1/2 on Pauli noise."),
    _C + "text": ("error", "No attribute; to_stim writes other text."),
    _C + "to_file": ("error", "No method."),
    "xtim.Consume": ("silent", "Keywords raise, but positional flags change meaning (decisions -> observables)."),
    "xtim.Consume.__init__": ("silent", "Consume(True, True) declares observables where xtim declares decisions."),
    "xtim.Consume.__repr__": ("name", "Display only."),
    "xtim.Consume.residual_law": ("error", "Consume(residual_law=True) raises TypeError."),
    "xtim.DemWithReject": ("name", "Same flags on circuits sdim reads; r.dem is another type."),
    "xtim.DemWithReject.__repr__": ("name", "Display only."),
    "xtim.DemWithReject.dem": ("silent", "sdim DetectorErrorModel: other text and API, and probabilities in the "
                               "uniform-draw convention (0.4 for a flip probability of 0.2)."),
    **_all("name", "Agree without PAULI_EXPECTATION, which sdim's text reader refuses; flag_unmodelled is an extra.",
           "xtim.DemWithReject.postselect_faults", "xtim.DemWithReject.reject_detectors"),
    "xtim.ENGINE_VERSION": ("error", "No attribute."),
    "xtim.OutputState": ("silent", "Signs are 0/1 exponents, not +1/-1 (and qubits is called qudits)."),
    "xtim.OutputState.__repr__": ("name", "Display only; shows the 0/1 signs."),
    "xtim.PostselectedLER": ("error", "No mode or p field; the numbers agree."),
    "xtim.PostselectedLER.__repr__": ("name", "Display only."),
    "xtim.PostselectedLER.warnings": ("name", "Same findings in other words."),
    "xtim.RecordFidelity": ("name", "Wraps compile_fidelity; no clear, content_structures or stats."),
    "xtim.RecordFidelity.__init__": ("error", "Passing a sampler raises TypeError."),
    "xtim.Result": ("name", "Other field names (detectors, num_groups), which raise when read xtim's way."),
    "xtim.Result.__repr__": ("name", "Display only."),
    "xtim.Result.group_keys": ("silent", "Opaque keys of another partition of the shots (documented)."),
    "xtim.Result.group_plan": ("error", "No method; group_law and group_totals instead."),
    "xtim.Segment": ("name", "No born_dec, plan_structure, record_layout or output_wires."),
    "xtim.Segment.__repr__": ("name", "Display only."),
    "xtim.TwirlClass": ("error", "No enum; twirl_class is a string."),
    "xtim.TwirlDetectorSampler": ("silent", "sample() returns a tuple of integer arrays."),
    "xtim.TwirlDetectorSampler.__repr__": ("name", "Display only."),
    "xtim.TwirlDetectorSampler.engine_report": ("error", "No method; sdim.reports.engine_report(sampler)."),
    "xtim.TwirlDetectorSampler.record_report": ("error", "No method; counters() instead."),
    "xtim.TwirlDetectorSampler.sample": ("silent", "Returns (detectors, observables) as int64, also with "
                                         "append_observables (a 1-tuple)."),
    "xtim.XdemSampler": ("silent", "compile_loop/XdemModel reuse sample, score, infidelity and counters with other "
                         "return values and types."),
    "xtim.XdemSampler.__init__": ("name", "read_xdem(text); the extra arguments raise."),
    "xtim.XdemSampler.__repr__": ("name", "Display only."),
    "xtim.XdemSampler.correction": ("name", "Lines are a triple (an xtim-style list raises); another result object."),
    "xtim.XdemSampler.counters": ("silent", "counters()['shots'] leaves out infidelity's shots; other keys differ."),
    "xtim.XdemSampler.infidelity": ("silent", "The decoder gets int64 detectors, not bool."),
    "xtim.XdemSampler.sample": ("silent", "XdemModel.sample returns (detectors, observables), not (b8, status)."),
    "xtim.XdemSampler.score": ("silent", "Once lines are a triple, lines of rotating faults read as no fault; the "
                               "default rule is also 'frame', not 'r2b'."),
    "xtim.XtimCapacityError": ("name", "sdim samples the circuit; catching the xtim name raises."),
    **_all("error", "No such class: an except clause with xtim's name raises; sdim refuses with ValueError or ImportError.",
           "xtim.XtimDemError", "xtim.XtimError", "xtim.XtimFidelityRefusal", "xtim.XtimParseError",
           "xtim.XtimRejectError", "xtim.XtimStimMissingError", "xtim.XtimTwirlRefusal", "xtim.XtimWarning",
           "xtim.XtimXdemError", "xtim.attempts.XtimAttemptRefusal"),
    "xtim.attempts.AttemptProgram": ("name", "Holds the model; no sampler, p_factor, decisions or text_sha256."),
    **_all("error", "copy raises TypeError.",
           "xtim.attempts.AttemptProgram.__copy__", "xtim.attempts.AttemptProgram.__deepcopy__"),
    "xtim.attempts.AttemptProgram.__repr__": ("name", "Display only."),
    "xtim.attempts.AttemptProgram.classify": ("error", "Takes one value per detector; b8 rows of 2 or more "
                                              "detectors have the wrong shape and raise."),
    "xtim.attempts.AttemptProgram.sampler": ("error", "No attribute; compile_sampler(seed)."),
    "xtim.attempts.sample_until_accept": ("name", "Same rule and fields; threads= raises; its own random stream."),
    **_all("name", "Returns a CarriedState (circuit and qudits), not a state with amplitudes.",
           "xtim.bare_state_of", "xtim.input_state_of"),
    "xtim.compile_segment": ("error", "Circuit text raises TypeError."),
    "xtim.compile_twirl_sampler": ("name", "compile_sampler(circuit, seed, p_factor=)."),
    "xtim.compile_twirl_sampler_from_ideal_state": ("name", "compile_sampler_from_carried_state."),
    **_all("name", "sdim.examples has its own names; xtim's example names raise.",
           "xtim.example_path", "xtim.list_examples", "xtim.load_example"),
    "xtim.extract_frame": ("silent", "Pairs (k, coefficient) instead of k, and other answers on magic directions."),
    "xtim.output_is_deterministic": ("name", "Same verdict and code; other explanation text."),
    "xtim.output_state": ("silent", "Signs are 0/1, not +1/-1."),
    "xtim.postselected_logical_error_rate": ("name", "Same numbers, no .mode or .p; refuses p > 1/2 on Pauli noise."),
    "xtim.scale_noise": ("error", "Circuit text raises; takes an sdim Circuit."),
    "xtim.score_plain": ("error", "bit_packed= raises; unpacked values are accepted."),
    "xtim.twirl.PartitionedTwirlSampler": ("error", "IF text raises; a BranchedCircuit is built instead."),
    **_all("error", "PartitionedSampler has no such attribute (BranchedCircuit.num_detectors counts IF detectors too).",
           "xtim.twirl.PartitionedTwirlSampler.num_decisions", "xtim.twirl.PartitionedTwirlSampler.num_detectors"),
    "xtim.twirl.PartitionedTwirlSampler.sample": ("error", "sample(shots, seed=...) raises; it takes the inputs."),
    "xtim.twirl.TwirlBatch": ("name", "A plain tuple in another order (index 2 is decisions, xtim's is live_mask)."),
    "xtim.twirl.TwirlBatch.__repr__": ("name", "Display only."),
    "xtim.xdem.InfidelityResult": ("name", "Same field names, plus counters."),
    "xtim.xdem.InfidelityResult.__repr__": ("name", "Display only."),
    "xtim.xdem.XdemCorrection": ("name", "Another object, the operator in a dict per shot."),
    "xtim.xdem.XdemCorrection.axes": ("error", "Read from details[s]."),
    "xtim.xdem.XdemCorrection.frame": ("error", "Read from details[s]."),
    "xtim.xdem.XdemCorrection.pivots": ("error", "Read from details[s]."),
    "xtim.xdem.XdemCorrection.y": ("error", "Read from details[s]."),
    "xtim.xdem.XdemCorrection.late_tau": ("error", "Read from details[s]."),
    "xtim.xdem.XdemStatus.cspace": ("error", "MagicStatus.rank and .open."),
    "xtim.xdem.XdemStatus.cspaces": ("error", "MagicStatus.rank and .open."),
    "xtim.xdem.XdemCorrection.__repr__": ("name", "Display only."),
    "xtim.xdem.XdemCorrection.applied": ("name", "Agrees for 'r2b'; for 'optimal' an array where xtim has None."),
    "xtim.xdem.XdemCorrection.c": ("error", "Called predictions."),
    "xtim.xdem.XdemLaw.__repr__": ("name", "Display only (the uint8 dtype of the law's arrays is in the integer item)."),
    "xtim.xdem.XdemStatus": ("silent", "len() and fired mean other things."),
    "xtim.xdem.XdemStatus.__len__": ("silent", "Known: 8, the number of fields."),
    "xtim.xdem.XdemStatus.__repr__": ("name", "Display only."),
    "xtim.xdem.XdemStatus.fired": ("silent", "Mechanism indices of sdim's model, not xdem line ids."),
}
