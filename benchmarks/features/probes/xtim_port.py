"""The declared-consumption port: `xtim.compile_segment`, `Consume`, `Segment`, `Result`."""

from . import DIFF, MISSING, SAME, UNWANTED, entry
from .xtim_common import SD, XT

PROBES = []

XP = XT + "import struct\nfrom xtim import port\n"
SP = SD + "from sdim import port\n"
TEST = "tests/test_port.py::test_declared_outputs_only"
RECORD_TEST = "tests/test_port.py::test_record_route_follows_the_exact_law"

# One T gate on an unread qubit, so that the magic route runs; P is the fault probability.
TEXT = r'''
def text(P):
    return f"RX 2\nT 2\nX_ERROR({P}) 0\nM 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]\n"
P = 1
'''
# At odd q the certain fault is not used: from_stim's X_ERROR is uniform over the q-1 shifts there.
SD_TEXT = TEXT.replace("P = 1\n", "P = 1 if q == 2 else 0.5\n")


def add(name, status, ref="", code="", grid="none", **kw):
    PROBES.append(entry(f"xtim.{name}", status, ref=XP + TEXT + ref if ref else "",
                        code=SP + SD_TEXT + code if code else "", grid=grid, **kw))


def made_by(name, maker):
    add(name, UNWANTED, ref=f"out = {name.split('.')[0]!r} + '.__init__'\n",
        note=f"The constructor of a result object, which only {maker} calls; a user reads the object and never "
             "builds one.")


ALL = "c = port.Consume(dets=True, decisions=True, groups=True, residual_law=True)\n"
SALL = "c = port.Consume(detectors=True, observables=True, groups=True, model=True)\n"

add("Consume", DIFF,
    ref=ALL + "s = xtim.compile_segment(text(P), c)\nr = s.run(shots=4, seed=1)\nout = [r.dets.astype(int).tolist(), r.n_groups]\n",
    code=SALL + "s = port.compile_segment(from_stim(text(P), q), c)\nr = s.run(shots=4, seed=1)\n"
         "out = [r.detectors.tolist(), r.num_groups]\n",
    sdim="sdim.port.Consume", note="sdim declares detectors, observables, groups, model; it has no decisions "
    "field, and dets is called detectors, residual_law model.", test=TEST, grid="frame_setup")
add("Consume.__init__", DIFF,
    ref="c = port.Consume(True, False, True)\nout = [c.dets, c.decisions, c.groups, c.residual_law]\n",
    code="c = port.Consume(True, False, True)\nout = [c.detectors, c.observables, c.groups, c.model]\n",
    sdim="Consume(detectors, observables, groups, model)",
    note="The positional order differs: xtim (dets, decisions, groups, residual_law), sdim (detectors, "
         "observables, groups, model), so the second argument means something else.", test=TEST,
    q="a declaration has no dimension")
add("Consume.__eq__", SAME,
    ref="a = port.Consume(dets=1, groups=1)\nout = [a == port.Consume(dets=True, groups=True), a == port.Consume(), "
        "hash(a) == hash(port.Consume(dets=True, groups=True))]\n",
    code="a = port.Consume(detectors=1, groups=1)\nout = [a == port.Consume(detectors=True, groups=True), "
         "a == port.Consume(), hash(a) == hash(port.Consume(detectors=True, groups=True))]\n",
    sdim="Consume ==", test=TEST, q="a declaration has no dimension")
add("Consume.__repr__", DIFF, ref="out = repr(port.Consume(dets=True))\n",
    code="out = repr(port.Consume(detectors=True))\n", sdim="repr(Consume)", note="Field names differ.",
    test="none", q="a declaration has no dimension")
add("Consume.dets", SAME,
    ref="s = xtim.compile_segment(text(P), port.Consume(dets=True))\nr = s.run(4, seed=1)\n"
        "out = r.dets.astype(int).tolist()\n",
    code="s = port.compile_segment(from_stim(text(P), q), port.Consume(detectors=True))\nr = s.run(4, seed=1)\n"
         "out = r.detectors.tolist()\n",
    sdim="Consume.detectors", test=TEST)
add("Consume.decisions", MISSING,
    ref="t = 'X 0\\nM 0\\nDECISION(0) rec[-1]\\n'\ns = xtim.compile_segment(t, port.Consume(dets=True, decisions=True))\n"
        "out = s.run(4, seed=1).decisions.shape\nassert out == (4, 1), out\n",
    code="port.Consume(detectors=True, decisions=True)\n", use=1, work="M", task="none",
    note="sdim.port serves no DECISION bits; sdim.magic.compile_partitioned_sampler returns them.")
add("Consume.groups", SAME,
    ref="r = xtim.compile_segment(text(0.25), port.Consume(dets=True, groups=True)).run(200, seed=1)\n"
        "d = r.dets\nout = [r.n_groups, bool((r.group_dets[r.group_id] == d).all())]\n",
    code="r = port.compile_segment(from_stim(text(0.25), q), port.Consume(detectors=True, groups=True)).run(200, seed=1)\n"
         "out = [r.num_groups, bool((r.group_detectors[r.group_id] == r.detectors).all())]\n",
    sdim="Consume.groups", test=RECORD_TEST)
add("Consume.residual_law", DIFF,
    ref="s = xtim.compile_segment(text(P), port.Consume(residual_law=True))\nout = sorted(s.born_dec)\n",
    code="s = port.compile_segment(from_stim(text(P), q), port.Consume(model=True))\n"
         "out = [s.consume.model, type(s.model).__name__]\n",
    sdim="Consume.model", note="sdim hands out the exact model and its axes (Segment.model, .analysis), not "
    "xtim's plan-structure read model (born_dec, plan_structure).", test="tests/test_port.py::test_model_source_and_dem")

SEG = "s = xtim.compile_segment(text(P), port.Consume(dets=True, groups=True, residual_law=True))\n"
SSEG = ("s = port.compile_segment(from_stim(text(P), q), port.Consume(detectors=True, observables=True, "
        "groups=True, model=True))\n")
add("Segment", DIFF, ref=SEG + "out = [type(s).__name__, s.run(3, seed=1).dets.astype(int).tolist()]\n",
    code=SSEG + "out = [type(s).__name__, s.run(3, seed=1).detectors.tolist()]\n", sdim="sdim.port.Segment",
    note="sdim's segment has consume, dimension, num_detectors, num_observables, model, analysis, run; no "
         "born_dec, plan_structure, record_layout or output_wires.", test=TEST, grid="frame_setup")
made_by("Segment.__init__", "compile_segment")
add("Segment.__repr__", DIFF, ref=SEG + "out = repr(s)\n", code=SSEG + "out = repr(s)\n", sdim="repr(Segment)",
    note="Other fields are printed (backend and dimension, not n_dec and route).", test="none")
add("Segment.run", SAME, ref=SEG + "out = s.run(shots=4, seed=1).dets.astype(int).tolist()\n",
    code=SSEG + "out = s.run(shots=4, seed=1).detectors.tolist()\n", sdim="Segment.run(shots, seed)",
    test=RECORD_TEST, grid="frame_sample")
add("compile_segment", DIFF,
    ref=SEG + "out = s.run(4, seed=1).dets.astype(int).tolist()\n",
    code="c = from_stim(text(P), q)\n" + SSEG + "out = s.run(4, seed=1).detectors.tolist()\n",
    sdim="sdim.port.compile_segment(circuit, consume, merge=)",
    note="Takes an sdim Circuit (or a MagicModel), not circuit text, and does not cache the segment per (text, "
         "consume). Same rows.", test=TEST, grid="frame_setup")
add("Segment.born_dec", MISSING, ref=SEG + "out = sorted(s.born_dec)\n", code=SSEG + "out = s.born_dec\n",
    use=1, work="L", note="No table of the Born-measured DECISION operators.")
add("Segment.plan_structure", MISSING,
    ref=SEG + "r = s.run(2, seed=1)\nkind, content, _ = r.group_plan_content[0]\n"
              "out = sorted(s.plan_structure(bytes([kind]) + struct.pack('<I', len(content)) + content))\n",
    code=SSEG + "out = s.plan_structure(b'')\n", use=1, work="L",
    note="No per-plan read model for a consumer that does its own feed-forward; Segment.analysis gives the axes "
         "of the model and Result.group_law the exact law of a group.")
add("Segment.record_layout", UNWANTED, ref=SEG + "out = str(s.record_layout)\n",
    note="The byte layout of xtim's record keys; sdim's group keys are opaque bytes with no layout to read.")
add("Segment.output_wires", UNWANTED, ref=SEG + "out = list(s.output_wires)\n",
    note="Wire numbers of xtim's internal deferred-measurement form. sdim's circuits keep the user's qudit "
         "numbers (OUTPUT_QUBITS declarations).")

RUN = SEG + "r = s.run(shots=4, seed=1)\n"
SRUN = SSEG + "r = s.run(shots=4, seed=1)\n"
NOISY = "s = xtim.compile_segment(text(0.25), port.Consume(dets=True, groups=True))\nr = s.run(200, seed=1)\n"
SNOISY = ("s = port.compile_segment(from_stim(text(0.25), q), port.Consume(detectors=True, observables=True, "
          "groups=True))\nr = s.run(200, seed=1)\n")

add("Result", DIFF, ref=RUN + "out = [r.dets.astype(int).tolist(), r.group_id.tolist(), r.n_groups]\n",
    code=SRUN + "out = [r.detectors.tolist(), r.group_id.tolist(), r.num_groups]\n", sdim="sdim.port.Result",
    note="detectors, observables, group_id, num_groups, group_keys, group_first_shot, group_detectors, "
         "group_observables, group_law, group_totals, counters. No decisions, group_decisions, group_outcomes, "
         "plans, prefixes or signs.", test=TEST, grid="frame_sample")
made_by("Result.__init__", "Segment.run")
add("Result.__repr__", DIFF, ref=RUN + "out = repr(r)\n", code=SRUN + "out = repr(r)[:80]\n", sdim="repr(Result)",
    note="sdim does not print shapes.", test="none")
add("Result.dets", SAME, ref=RUN + "out = r.dets.astype(int).tolist()\n", code=SRUN + "out = r.detectors.tolist()\n",
    sdim="Result.detectors", test=TEST, grid="frame_sample")
add("Result.decisions", MISSING,
    ref="t = 'X 0\\nM 0\\nDECISION(0) rec[-1]\\n'\nr = xtim.compile_segment(t, port.Consume(decisions=True)).run(4, seed=1)\n"
        "out = r.decisions.shape\nassert out == (4, 1), out\n",
    code=SRUN + "out = r.decisions\n", use=1, work="M", note="No DECISION bits in the port's result.")
add("Result.group_id", SAME,
    ref=NOISY + "first = [int((r.group_id == g).argmax()) for g in range(r.n_groups)]\n"
        "out = [r.group_id.shape, first == sorted(first), first == r.group_first_shot.tolist(), "
        "bool((r.group_dets[r.group_id] == r.dets).all())]\n",
    code=SNOISY + "first = [int((r.group_id == g).argmax()) for g in range(r.num_groups)]\n"
         "out = [r.group_id.shape, first == sorted(first), first == r.group_first_shot.tolist(), "
         "bool((r.group_detectors[r.group_id] == r.detectors).all())]\n",
    sdim="Result.group_id", test=RECORD_TEST, grid="frame_sample")
add("Result.n_groups", SAME, ref=NOISY + "out = r.n_groups\n", code=SNOISY + "out = r.num_groups\n",
    sdim="Result.num_groups", test=RECORD_TEST)
add("Result.group_first_shot", SAME,
    ref=RUN + "out = r.group_first_shot.tolist()\n", code=SRUN + "out = r.group_first_shot.tolist()\n",
    sdim="Result.group_first_shot", test=RECORD_TEST)
add("Result.group_dets", SAME, ref=RUN + "out = r.group_dets.astype(int).tolist()\n",
    code=SRUN + "out = r.group_detectors.tolist()\n", sdim="Result.group_detectors", test=RECORD_TEST)
add("Result.group_keys", DIFF, ref=NOISY + "out = [len(set(r.group_keys)), len(r.group_keys[0])]\n",
    code=SNOISY + "out = [len(set(r.group_keys)), len(r.group_keys[0])]\n", sdim="Result.group_keys",
    note="One opaque bytes key per group in both, with different contents: sdim keys by the shot's totals (F, T), "
         "xtim by its plan and residual Pauli, so the partition into groups can differ.",
    test="tests/test_port.py::test_equal_keys_give_equal_laws")
add("Result.group_decisions", MISSING,
    ref="t = 'X 0\\nM 0\\nDECISION(0) rec[-1]\\n'\n"
        "r = xtim.compile_segment(t, port.Consume(decisions=True, groups=True)).run(4, seed=1)\nout = r.group_decisions.shape\n",
    code=SRUN + "out = r.group_decisions\n", use=1, work="M", note="No DECISION bits in the port's result.")
add("Result.group_outcomes", MISSING, ref=RUN + "out = [list(o) for o in r.group_outcomes]\n",
    code=SRUN + "out = r.group_outcomes\n", use=1, work="M",
    note="No outcome record of a group; group_totals(g) gives the shot totals (F, T) instead.")
add("Result.group_plan", DIFF, ref=RUN + "out = sorted(r.group_plan(0))\n",
    code=SRUN + "out = [type(r.group_law(0)).__name__, [list(map(int, v)) for v in (r.group_totals(0)[0],)]]\n",
    sdim="Result.group_law(g), group_totals(g)",
    note="xtim gives the engine's plan (kind, content, digest) that a consumer interprets; sdim gives the exact law "
         "of the group's shots and its totals.", test=RECORD_TEST)
add("Result.group_plan_content", MISSING, ref=RUN + "out = [k for k, _, _ in r.group_plan_content]\n",
    code=SRUN + "out = r.group_plan_content\n", use=1, work="L",
    note="No plan bytes; a group is described by group_law(g) and group_totals(g).")
add("Result.group_prefix", MISSING, ref=RUN + "out = r.group_prefix.tolist()\n",
    code=SRUN + "out = r.group_prefix\n", use=1, work="M",
    note="The residual Pauli of a group is not exported as Pauli words.")
PAULI = "import numpy as np\nP = (np.zeros(6, np.uint8), np.eye(6, dtype=np.uint8)[0], 0)\n"
add("Result.group_signs", MISSING, ref=RUN + PAULI + "out = r.group_signs([P]).tolist()\n",
    code=SRUN + "out = r.group_signs(['Z0'])\n", use=1, work="M",
    note="No signs of chosen Paulis on a group's state.")
add("Result.signs", MISSING, ref=RUN + PAULI + "out = r.signs([P]).tolist()\n",
    code=SRUN + "out = r.signs(['Z0'])\n", use=1, work="M", note="No signs of chosen Paulis per shot.")
