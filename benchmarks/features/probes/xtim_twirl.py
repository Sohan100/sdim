"""The twirl samplers: `compile_twirl_sampler`, `TwirlDetectorSampler`, `PartitionedTwirlSampler`, `TwirlBatch`."""

from . import DIFF, MISSING, SAME, UNWANTED, entry
from .xtim_common import SD, XT

PROBES = []

ST = "tests/test_magic_sampler.py::{}"
BT = "tests/test_magic_branches.py::test_partitioned_sampler"
PERF = "sdim.magic.MagicSampler"


def add(name, status, ref="", code="", grid="none", **kw):
    PROBES.append(entry(f"xtim.{name}", status, ref=XT + ref if ref else "",
                        code=SD + code if code else "", grid=grid, **kw))


def made_by(name, maker):
    add(name, UNWANTED, ref=f"out = {name!r}\n",
        note=f"A constructor that only {maker} calls; a user never calls it.")


# A T gate on an unread qubit and a certain detector (uniform at odd q, where from_stim's X_ERROR is).
TEXT = "RX 0\\nT 0\\nX 1\\nM 1\\nDETECTOR rec[-1]\\nOBSERVABLE_INCLUDE(0) rec[-1]\\n"
XS = f"d = xtim.Circuit('{TEXT}').compile_detector_sampler(seed=5)\n"
SS = f"d = M.compile_sampler(from_stim('{TEXT}', q), seed=5)\n"

add("compile_twirl_sampler", DIFF,
    ref=f"s = xtim.compile_twirl_sampler('{TEXT}', 1.0, selfcheck=10, decisions=True, plan_payload_budget=None)\n"
        "det, obs = s.sample(4, seed=1)\nout = [det.tolist(), obs.tolist()]\n",
    code=f"s = M.compile_sampler(from_stim('{TEXT}', q), seed=1, p_factor=1.0)\ndet, obs = s.sample(4)\n"
         "out = [det.tolist(), obs.tolist()]\n",
    sdim="sdim.magic.compile_sampler(circuit, seed, p_factor=)",
    note="The seed is given at compile, not at sample(); no selfcheck, decisions or plan_payload_budget argument; "
         "the rows come unpacked (bit_packed=True packs them at q = 2).",
    test=ST.format("test_api"), grid="frame_setup")

add("TwirlDetectorSampler", DIFF, ref=XS + "out = [type(d).__name__, d.sample(3).astype(int).tolist()]\n",
    code=SS + "out = [type(d).__name__, d.sample(3)[0].tolist()]\n", sdim=PERF,
    note="sample() always returns (detectors, observables); it takes no separate_observables, "
         "return_expectations or return_measurements.", test=ST.format("test_api"), grid="frame_sample")
made_by("TwirlDetectorSampler.__init__", "Circuit.compile_detector_sampler")
add("TwirlDetectorSampler.__repr__", DIFF, ref=XS + "out = repr(d)\n", code=SS + "out = repr(d)[:30]\n",
    sdim="repr(MagicSampler)", note="sdim has the default object repr, without the seed.", test="none")
add("TwirlDetectorSampler.seed", SAME, ref=XS + "out = d.seed\n", code=SS + "out = d.seed\n",
    sdim="MagicSampler.seed", test=ST.format("test_api"))
add("TwirlDetectorSampler.sample", DIFF,
    ref=XS + "a = d.sample(3, append_observables=True, bit_packed=True, threads=2)\n"
             "det, obs = d.sample(3, separate_observables=True)\n"
             "out = [a.tolist(), det.astype(int).tolist(), obs.astype(int).tolist()]\n",
    code=SS + "a = d.sample(3, append_observables=True, bit_packed=q == 2, threads=2)[0]\ndet, obs = d.sample(3)\n"
              "out = [a.tolist(), det.tolist(), obs.tolist()]\n",
    sdim="MagicSampler.sample(shots, append_observables=, bit_packed=, threads=, postselect=, counts=)",
    note="Same rows, but sdim returns a tuple also for append_observables and always returns the observables "
         "apart; no separate_observables, return_expectations, return_measurements.",
    test=ST.format("test_api"), grid="frame_sample")
add("TwirlDetectorSampler.engine_report", DIFF, ref=XS + "out = d.engine_report()\n",
    code=SS + "from sdim.reports import engine_report\nout = sorted(engine_report(d))\n",
    sdim="sdim.reports.engine_report(sampler)",
    note="sdim reports engine, native, numba_threads and version; engine is None for a magic sampler.",
    test="none", grid="none")
add("TwirlDetectorSampler.record_report", DIFF, ref=XS + "d.sample(3)\nout = sorted(d.record_report())\n",
    code=SS + "d.sample(3)\nout = sorted(d.counters())\n", sdim="MagicSampler.counters()",
    note="Counters only: no record classes, lists of nondeterministic detectors, plans or thread report.",
    test=ST.format("test_api"))

# IF blocks: the bit x decides a flip and whether the second detector exists.
IF = ("INPUT_BITS x 1\\nM 1\\nIF x[0] {\\nX 0\\n}\\nM 0\\nDETECTOR rec[-1]\\nDECISION(0) rec[-1]\\n")
XI = f"s = xtim.compile_twirl_sampler('{IF}')\nbits = np.array([[0], [1], [1], [0]], np.uint8)\n"
SI = ("from sdim import Circuit\nb = M.BranchedCircuit(2, q, 1)\nflip = Circuit(2, q)\nflip.add_gate('X', 0)\n"
      "b.add_if(0, flip)\nrest = Circuit(2, q)\nrest.add_gate('M', 0)\nrest.add_gate('DETECTOR', expr='rec[-1]')\n"
      "if q == 2:\n    rest.add_gate('DECISION', index=0, rec=-1)\nb.add(rest)\n"
      "s = M.compile_partitioned_sampler(b, seed=1)\nbits = [[0], [1], [1], [0]]\n")
XB = XI + "batch = s.sample(4, seed=1, decision_bits=bits, return_mask=True)\n"
SB = SI + "det, obs, dec, live = s.sample(bits)\n"
# With detectors inside an IF block the live mask says which columns exist in a shot.
IF2 = ("INPUT_BITS x 1\\nIF x[0] {\\nX 0\\nM 0\\nDETECTOR rec[-1]\\n}\\nM 1\\nDETECTOR rec[-1]\\n")
XL = (f"s = xtim.compile_twirl_sampler('{IF2}')\nbits = np.array([[0], [1], [1], [0]], np.uint8)\n"
      "batch = s.sample(4, seed=1, decision_bits=bits, return_mask=True)\n")
SL = ("from sdim import Circuit\nb = M.BranchedCircuit(2, q, 1)\non = Circuit(2, q)\non.add_gate('X', 0)\n"
      "on.add_gate('M', 0)\non.add_gate('DETECTOR', expr='rec[-1]')\nb.add_if(0, on)\nrest = Circuit(2, q)\n"
      "rest.add_gate('M', 1)\nrest.add_gate('DETECTOR', expr='rec[-1]')\nb.add(rest)\n"
      "det, obs, dec, live = M.compile_partitioned_sampler(b, seed=1).sample([[0], [1], [1], [0]])\n")
UNPACK = "def unpack(a, n=2):\n    return [[int(row[0]) >> i & 1 for i in range(n)] for row in a]\n"
NAMES = "sdim.magic.compile_partitioned_sampler(BranchedCircuit) -> PartitionedSampler"
TEXTLESS = "sdim has no IF or INPUT_BITS text: the branches are built as a BranchedCircuit."

add("twirl.PartitionedTwirlSampler", DIFF, ref=XL + UNPACK + "out = [unpack(batch.dets), unpack(batch.live_mask)]\n",
    code=SL + "out = [det.tolist(), live.astype(int).tolist()]\n", sdim=NAMES, note=TEXTLESS, test=BT,
    grid="frame_sample")
made_by("twirl.PartitionedTwirlSampler.__init__", "compile_twirl_sampler")
add("twirl.PartitionedTwirlSampler.num_detectors", DIFF, ref=XL + "out = s.num_detectors\n",
    code=SL + "out = b.num_detectors\n", sdim="BranchedCircuit.num_detectors",
    note="xtim gives the count of the all-zeros input pattern (1 here); sdim counts every detector, those inside "
         "IF blocks included (2).", test=BT)
add("twirl.PartitionedTwirlSampler.num_observables", SAME, ref=XL + "out = s.num_observables\n",
    code=SL + "out = b.num_observables\n", sdim="BranchedCircuit.num_observables", test=BT)
add("twirl.PartitionedTwirlSampler.num_decisions", DIFF, ref=XI + "out = s.num_decisions\n",
    code=SB + "out = dec.shape[1]\n", sdim="the width of the decisions array of PartitionedSampler.sample",
    note="No attribute; only the shape of what sample() returns (DECISION exists at q = 2).", test=BT)
add("twirl.PartitionedTwirlSampler.record_report", MISSING, ref=XL + "out = sorted(s.record_report())\n",
    code=SL + "from sdim.reports import report\nreport(M.compile_partitioned_sampler(b, seed=1))\n", use=1, work="S",
    note="sdim.reports.report refuses a PartitionedSampler, and it has no counters.")
add("twirl.PartitionedTwirlSampler.sample", DIFF,
    ref=XL + UNPACK + "out = [unpack(batch.dets), unpack(batch.live_mask)]\n"
             "try:\n    s.sample(4, seed=1, decision_bits=bits)\nexcept ValueError:\n    out.append('needs return_mask')\n",
    code=SL + "out = [det.tolist(), live.astype(int).tolist()]\n", sdim="PartitionedSampler.sample(inputs)",
    note="Returns (detectors, observables, decisions, live) unpacked, always; the seed is given at compile; no "
         "input_pauli, threads or return_mask. " + TEXTLESS, test=BT, grid="frame_sample")
add("twirl.PartitionedTwirlSampler.sample_barrier", UNWANTED,
    ref=XL + "try:\n    s.sample_barrier(4, seed=1)\nexcept ValueError as e:\n    out = str(e)[:60]\n",
    note="A method that always refuses by name (no input pattern is right by itself).")
add("twirl.PartitionedTwirlSampler.sampler_for_pattern", SAME,
    ref=XI + "det = s.sampler_for_pattern([1]).sample(3, seed=1)[0]\nout = det.ravel().tolist()\n",
    code=SI + "out = s.sampler_for_pattern([1]).sample(3)[0].ravel().tolist()\n",
    sdim="PartitionedSampler.sampler_for_pattern(bits)", test=BT, grid="frame_setup")

add("twirl.TwirlBatch", DIFF, ref=XB + "out = [type(batch).__name__, batch.dets.ravel().tolist()]\n",
    code=SB + "out = [type((det, obs, dec, live)).__name__, det.ravel().tolist()]\n",
    sdim="the tuple (detectors, observables, decisions, live)",
    note="A plain tuple, in this order; no amps field.", test=BT, grid="frame_sample")
add("twirl.TwirlBatch.__repr__", DIFF, ref=XB + "out = repr(batch)[:40]\n",
    code=SB + "out = repr((det, obs, dec, live))[:40]\n", sdim="a plain tuple", note="No named fields.",
    test="none")
add("twirl.TwirlBatch.dets", SAME, ref=XB + "out = batch.dets.ravel().tolist()\n",
    code=SB + "out = det.ravel().tolist()\n", sdim="PartitionedSampler.sample(...)[0]", test=BT,
    grid="frame_sample")
add("twirl.TwirlBatch.obs", SAME,
    ref=f"s = xtim.compile_twirl_sampler('{IF}OBSERVABLE_INCLUDE(0) rec[-1]\\n')\n"
        "batch = s.sample(4, seed=1, decision_bits=np.array([[0], [1], [1], [0]], np.uint8), return_mask=True)\n"
        "out = batch.obs.ravel().tolist()\n",
    code=SI.replace("b.add(rest)\n", "rest.add_gate('LOGICAL_OBSERVABLE', expr='rec[-1]')\nb.add(rest)\n")
         + "out = s.sample(bits)[1].ravel().tolist()\n",
    sdim="PartitionedSampler.sample(...)[1]", test=BT, grid="frame_sample")
add("twirl.TwirlBatch.live_mask", SAME, ref=XL + UNPACK + "out = unpack(batch.live_mask)\n",
    code=SL + "out = live.astype(int).tolist()\n", sdim="PartitionedSampler.sample(...)[3] (bools, not bits)",
    test=BT, grid="frame_sample")
add("twirl.TwirlBatch.decisions", SAME, ref=XB + "out = batch.decisions.ravel().tolist()\n",
    code=SB.replace("if q == 2:\n    rest", "if True:\n    rest") + "out = dec.ravel().tolist()\n",
    sdim="PartitionedSampler.sample(...)[2]", test=BT, grid="frame_sample")
add("twirl.TwirlBatch.amps", UNWANTED, ref=XB + "out = batch.amps\n",
    note="xtim's source calls it reserved: it is always None.")
