"""`xtim.XdemSampler` and `xtim.xdem`: sampling, scoring and the exact law of an xdem error model."""

from . import DIFF, MISSING, SAME, UNWANTED, entry
from .xtim_common import SD, XT

PROBES = []

# One T axis with a gauge record and one rotating error line; and a plain model without a T axis.
TEXTS = r'''
TX = ("xdem 1 detectors 1 observables 1 gauge 1 hidden 0 tc 1\naxis Q0 img D0 L0 gauge g0\n"
      "error(0.2) x Q0 rot -Q0\n")
PLAIN = "error(1) D0\nerror(1) D1 L0\n"
LAWT = "error(0.25) D0\nerror(0.5) D1 L0\nerror(0.5) L1\n"
'''
TEST = "tests/test_magic_xdem_loop.py::{}"
Q2 = "tests/test_magic_xdem_q2.py::test_reader_is_xtims"
WHY = "an xdem file is a qubit model and takes no circuit dimension"
LOOP = "sdim.magic.read_xdem, compile_loop(model, seed) -> MagicLoop"


def add(name, status, ref="", code="", grid="none", q=WHY, **kw):
    PROBES.append(entry(f"xtim.{name}", status, ref=XT + TEXTS + ref if ref else "",
                        code=SD + TEXTS + code if code else "", grid=grid, q=q, **kw))


def made_by(name, maker):
    add(name, UNWANTED, ref=f"out = {name!r}\n",
        note=f"The constructor of a result object, which only {maker} calls; a user never builds one.")


XS = "x = xtim.XdemSampler(TX)\n"
SS = "x = M.compile_loop(M.read_xdem(TX), seed=1)\n"
XSHOT = XS + "n = 20000\nfirst, st = x.sample(n, seed=1, fired=True)\n"
SSHOT = SS + "n = 20000\ndet, obs, st = x.sample(n)\n"
# One hypothesis (line 0) for each of 3 shots, in each tool's own form.
XL = XS + ("first, st = x.sample(3, seed=1, fired=True)\nL = [np.array([0]), np.array([], np.int64), np.array([0])]\n")
SL = SS + ("det, obs, st = x.sample(3)\nL = (np.array([0, 1, 1, 2]), np.array([0, 0]), np.array([1, 1]))\n")

add("XdemSampler", DIFF,
    ref="x = xtim.XdemSampler(PLAIN)\ndet, st = x.sample(3, seed=1)\nout = [det.ravel().tolist(), st.obs.ravel().tolist()]\n",
    code="x = M.read_xdem(PLAIN)\ndet, obs = x.sample(3, seed=1, bit_packed=True)\n"
         "out = [det.ravel().tolist(), obs.ravel().tolist()]\n",
    sdim="sdim.magic.read_xdem -> XdemModel (sampling, law); compile_loop -> MagicLoop (scoring)",
    note="Two objects in sdim; no device=, cache_cap=, fast_dual_m=.", test=Q2, grid="frame_setup")
add("XdemSampler.__init__", DIFF,
    ref="x = xtim.XdemSampler(PLAIN, cache_cap=16, device='cpu', fast_dual_m=False, threads=1)\nout = x.num_lines\n",
    code="x = M.read_xdem(PLAIN)\nout = x.num_lines\ntry:\n    M.read_xdem(PLAIN, cache_cap=16, device='cpu', threads=1)\n"
         "    out = 'taken'\nexcept TypeError:\n    pass\n",
    sdim="sdim.magic.read_xdem(text)",
    note="Takes the text only: no cache_cap, device, fast_dual_m or threads (XdemModel.from_file has threads and "
         "sampler_only).", test=Q2, grid="frame_setup")
add("XdemSampler.__repr__", DIFF, ref=XS + "out = repr(x)\n", code=SS + "out = repr(x)[:40]\n",
    sdim="repr(MagicLoop), repr(XdemModel)", note="MagicLoop has the default object repr.", test="none")
add("XdemSampler.from_file", SAME,
    ref="open('m.xdem', 'w').write(PLAIN)\nx = xtim.XdemSampler.from_file('m.xdem')\ndet, st = x.sample(3, seed=1)\n"
        "out = [x.num_lines, det.ravel().tolist()]\n",
    code="from sdim.magic import XdemModel\nopen('m.xdem', 'w').write(PLAIN)\nx = XdemModel.from_file('m.xdem')\n"
         "det, obs = x.sample(3, seed=1, bit_packed=True)\nout = [x.num_lines, det.ravel().tolist()]\n",
    sdim="sdim.magic.XdemModel.from_file", test=Q2, grid="read")
add("XdemSampler.sample", DIFF,
    ref="x = xtim.XdemSampler(PLAIN)\ndet, st = x.sample(4, seed=1, threads=2, postselect=None, fired=True)\n"
        "out = [det.ravel().tolist(), st.obs.ravel().tolist(), len(st.fired[0]) - 1]\n",
    code="x = M.read_xdem(PLAIN)\ndet, obs = x.sample(4, seed=1, threads=2, postselect=None, bit_packed=True)\n"
         "lp = M.compile_loop(M.read_xdem(TX), seed=1)\nst = lp.sample(4)[2]\n"
         "out = [det.ravel().tolist(), obs.ravel().tolist(), len(st.fired.offsets) - 1]\n",
    sdim="XdemModel.sample(shots, seed=, ...); MagicLoop.sample(shots)",
    note="XdemModel.sample returns (detectors, observables), unpacked unless bit_packed=True, with no status; the "
         "fired lines come from MagicLoop.sample. No status= or compute_cspace=.", test=Q2, grid="frame_sample")
add("XdemSampler.law", SAME,
    ref="l = xtim.XdemSampler(LAWT).law([0, 2])\nm = xtim.XdemSampler(TX).law([0])\n"
        "out = [[v.offset.astype(int).tolist(), v.coins.astype(int).tolist(), v.acceptance, "
        "v.observable_marginals.tolist(), v.p_observables_all_zero] for v in (l, m)]\n",
    code="l = M.read_xdem(LAWT).law([0, 2])\nm = M.read_xdem(TX).law([0])\n"
         "out = [[v.offset.astype(int).tolist(), v.coins.astype(int).tolist(), v.acceptance, "
         "v.observable_marginals.tolist(), v.p_observables_all_zero] for v in (l, m)]\n",
    sdim="XdemModel.law(lines, postselect=)", test=Q2)

FLIPS = "np.array([[0], [1], [0]], np.uint8)"
add("XdemSampler.score", DIFF,
    ref=XL + f"out = [x.score(st, {FLIPS}).shape, x.score(st, lines=L, correction='optimal').shape]\n",
    code=SL + "out = [x.score(st, np.zeros((3, 1), int)).shape, x.score(st, lines=L, correction='optimal').shape]\n",
    sdim="MagicLoop.score(status, flips) or (status, lines=(shot_ptr, line, power), correction=)",
    note="Same scores; lines are a CSR triple with powers instead of a list per shot, the default correction is "
         "'frame' (xtim: 'r2b'), flips are not bit-packed and there is no threads=.",
    test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="decode")
add("XdemSampler.correction", DIFF,
    ref=XL + "k = x.correction(st, lines=L, correction='optimal')\nout = [k.kind, len(k.y)]\n",
    code=SL + "k = x.correction(st, lines=L, correction='optimal')\nout = [k.rule, len(k.predictions)]\n",
    sdim="MagicLoop.correction(status, lines=, correction=) -> CliffordCorrection",
    note="Gives the corrected flips, lossy and applied, not the correction operator itself (no axes, pivots, y, "
         "frame, late, late_tau).", test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="decode")
RUN = "r = x.infidelity(20000, lambda d: np.zeros((len(d), 1), {t}), seed=1)\n"
XRUN, SRUN = XS + RUN.format(t="np.uint8"), SS + RUN.format(t="int")
SUM = "out = [round(r.mean, 1), r.stderr < 0.01, r.shots, r.accepted, r.giveup_fraction]\n"
add("XdemSampler.infidelity", DIFF, ref=XRUN + SUM, code=SRUN + SUM,
    sdim="MagicLoop.infidelity(shots, decoder, seed=, threads=, batch=, postselect=, lines=, correction=)",
    note="Same estimate. The decoder gets integer detectors, lines=True returns take (shot_ptr, line, power), and "
         "there is no decoder=None.", test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="one_shot")
add("XdemSampler.counters", DIFF, ref=XSHOT + "out = sorted(x.counters())\n", code=SSHOT + "out = sorted(x.counters())\n",
    sdim="MagicLoop.counters()", note="Other counters (no cache, kmemo or thread-slot counters).", test="none")

for name, status in (("num_detectors", SAME), ("num_observables", SAME), ("num_lines", SAME),
                     ("num_axes", SAME), ("num_gauge", SAME), ("num_hidden", SAME), ("num_rotating", SAME),
                     ("tc", SAME), ("invisible_residues", SAME)):
    add(f"XdemSampler.{name}", status, ref=XS + f"out = x.{name}\n", code=SS + f"out = x.{name}\n",
        sdim=f"MagicLoop.{name}", test=Q2 if name.startswith("num_") else "none")
add("XdemSampler.late_axes", SAME, ref=XS + "out = list(x.late_axes)\n", code=SS + "out = list(x.late_axes)\n",
    sdim="MagicLoop.late_axes", test="none")
add("XdemSampler.r2b_available", SAME, ref=XS + "out = list(x.r2b_available)\n",
    code=SS + "out = list(x.r2b_available)\n", sdim="MagicLoop.r2b_available", test="none")
add("XdemSampler.extended", SAME, ref="out = [xtim.XdemSampler(TX).extended, xtim.XdemSampler(PLAIN).extended]\n",
    code="out = [M.read_xdem(TX).extended, M.read_xdem(PLAIN).extended]\n", sdim="XdemModel.extended", test=Q2)
add("XdemSampler.sampler_only", SAME,
    ref="open('m.xdem', 'w').write(TX)\nout = [xtim.XdemSampler.from_file('m.xdem', sampler_only=True).sampler_only, "
        "xtim.XdemSampler(TX).sampler_only]\n",
    code="from sdim.magic import XdemModel\nopen('m.xdem', 'w').write(TX)\n"
         "out = [XdemModel.from_file('m.xdem', sampler_only=True).sampler_only, M.read_xdem(TX).sampler_only]\n",
    sdim="XdemModel.sampler_only", test=Q2)
add("XdemSampler.device", MISSING, ref="out = xtim.XdemSampler(TX).device\n",
    code="M.read_xdem(TX, device='cpu')\n", use=2, work="L",
    note="sdim has no GPU sampling: no device= argument and no .device (xtim samples and scores on CUDA or Metal).")
add("XdemSampler.fast_dual_m", UNWANTED, ref="out = xtim.XdemSampler(TX).fast_dual_m\n",
    note="A switch between two internal evaluation routes of xtim's engine with the same output.")

# ── result objects ───────────────────────────────────────────────────────────
add("xdem.InfidelityResult", DIFF, ref=XRUN + "out = [type(r).__name__] + " + SUM.split("= ", 1)[1],
    code=SRUN + "out = [type(r).__name__] + " + SUM.split("= ", 1)[1] + "out.append(sorted(r.counters)[:2])\n",
    sdim="sdim.magic.InfidelityResult", note="The same fields, and counters in addition.",
    test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="one_shot")
made_by("xdem.InfidelityResult.__init__", "XdemSampler.infidelity")
add("xdem.InfidelityResult.__eq__", SAME, ref=XRUN + XRUN.split("\n", 1)[1].replace("r =", "s =") + "out = [r == r, r == s, r == 3]\n",
    code=SRUN + SRUN.split("\n", 1)[1].replace("r =", "s =") + "out = [r == r, r == s, r == 3]\n",
    sdim="InfidelityResult ==", test="none")
add("xdem.InfidelityResult.__repr__", DIFF, ref=XRUN + "out = repr(r)\n", code=SRUN + "out = repr(r)\n",
    sdim="repr(InfidelityResult)", note="sdim also prints counters.", test="none")
for field, expr in (("mean", "round(r.mean, 1)"), ("stderr", "[r.stderr > 0, r.stderr < 0.01]"),
                    ("shots", "r.shots"), ("accepted", "r.accepted"), ("giveup_fraction", "r.giveup_fraction")):
    add(f"xdem.InfidelityResult.{field}", SAME, ref=XRUN + f"out = {expr}\n", code=SRUN + f"out = {expr}\n",
        sdim=f"InfidelityResult.{field}", test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="one_shot")

add("xdem.XdemStatus", DIFF,
    ref=XSHOT + "out = [type(st).__name__, st.obs.shape]\n",
    code=SSHOT + "out = [type(st).__name__, st.observables.shape]\n", sdim="sdim.magic.MagicStatus (from MagicLoop.sample)",
    note="Fields detectors, observables, fired, faults, rank, open, rotating, coins; no cspace, cspaces, "
         "num_cspaces.", test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="frame_sample")
made_by("xdem.XdemStatus.__init__", "XdemSampler.sample")
add("xdem.XdemStatus.__len__", DIFF, ref=XSHOT + "out = len(st)\n", code=SSHOT + "out = len(st)\n",
    sdim="len(status.observables)",
    note="len(MagicStatus) is the number of its fields (8), not the number of shots, because it is a named tuple.",
    test="none")
add("xdem.XdemStatus.__repr__", DIFF, ref=XL + "out = repr(st)\n", code=SL + "out = repr(st)[:40]\n",
    sdim="repr(MagicStatus)", note="sdim prints every array.", test="none")
add("xdem.XdemStatus.obs", SAME, ref=XSHOT + "out = [st.obs.shape, round(float(st.obs.mean()), 1)]\n",
    code=SSHOT + "out = [st.observables.shape, round(float(st.observables.mean()), 1)]\n",
    sdim="MagicStatus.observables (unpacked)", test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="frame_sample")
add("xdem.XdemStatus.fired", DIFF,
    ref=XSHOT + "p, ids = st.fired\nout = [len(p) - 1, int(p[-1]) == len(ids), round(len(ids) / n, 1)]\n",
    code=SSHOT + "f = st.fired\np, ids = f.offsets, f.mechanism_index\n"
                 "out = [len(p) - 1, int(p[-1]) == len(ids), round(len(ids) / n, 1)]\n",
    sdim="MagicStatus.fired (offsets, mechanism_index, coefficients)",
    note="The same CSR idea over the mechanisms of sdim's model, with coefficients: not xdem line ids, and a line can "
         "be several mechanisms (twice as many entries here).",
    test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="frame_sample")
add("xdem.XdemStatus.num_cspaces", MISSING, ref=XSHOT + "out = st.num_cspaces\n", code=SSHOT + "out = st.num_cspaces\n",
    use=1, work="M", note="No table of the distinct coin spaces; MagicStatus.rank and .open hold the coin space of each shot.")
for field, held in (("cspace", "rank"), ("cspaces", "open")):
    add(f"xdem.XdemStatus.{field}", DIFF, ref=XSHOT + f"out = len(st.{field})\n",
        code=SSHOT + f"out = len(st.{held})\n", sdim=f"MagicStatus.{held}", test="none",
        note="The coin space of each shot, with no table of the distinct spaces and no index into one.")

add("xdem.XdemLaw", SAME,
    ref="l = xtim.XdemSampler(TX).law([0])\nout = [type(l).__name__, l.offset.astype(int).tolist(), l.coins.astype(int).tolist()]\n",
    code="l = M.read_xdem(TX).law([0])\nout = [type(l).__name__, l.offset.astype(int).tolist(), l.coins.astype(int).tolist()]\n",
    sdim="sdim.magic.XdemLaw", test=Q2)
made_by("xdem.XdemLaw.__init__", "XdemSampler.law")
add("xdem.XdemLaw.__repr__", DIFF, ref="out = repr(xtim.XdemSampler(TX).law([0]))\n",
    code="out = repr(M.read_xdem(TX).law([0]))\n", sdim="repr(XdemLaw)", note="uint8 arrays and no dim.", test="none")
for field, expr in (("acceptance", "l.acceptance"), ("coins", "l.coins.astype(int).tolist()"),
                    ("observable_marginals", "l.observable_marginals.tolist()"),
                    ("offset", "l.offset.astype(int).tolist()"),
                    ("p_observables_all_zero", "l.p_observables_all_zero")):
    add(f"xdem.XdemLaw.{field}", SAME, ref=f"l = xtim.XdemSampler(TX).law([0])\nout = {expr}\n",
        code=f"l = M.read_xdem(TX).law([0])\nout = {expr}\n", sdim=f"XdemLaw.{field}", test=Q2)
add("xdem.XdemLaw.dim", MISSING, ref="out = xtim.XdemSampler(TX).law([0]).dim\n",
    code="out = M.read_xdem(TX).law([0]).dim\n", use=1, work="S", note="No .dim; it is len(law.coins).")

# The correction object.
CORR = XL + "k = x.correction(st, lines=L, correction='optimal')\n"
SCORR = SL + "k = x.correction(st, lines=L, correction='optimal')\n"
add("xdem.XdemCorrection", DIFF, ref=CORR + "out = [type(k).__name__, k.kind]\n",
    code=SCORR + "out = [type(k).__name__, k.rule]\n", sdim="sdim.magic.CliffordCorrection",
    note="rule, predictions, lossy, outside, applied, details. The operator is in details, a dict per shot.", test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="decode")
made_by("xdem.XdemCorrection.__init__", "XdemSampler.correction")
add("xdem.XdemCorrection.__repr__", DIFF, ref=CORR + "out = repr(k)\n", code=SCORR + "out = repr(k)\n",
    sdim="repr(CliffordCorrection)", note="Other fields.", test="none")
add("xdem.XdemCorrection.kind", SAME, ref=CORR + "out = k.kind\n", code=SCORR + "out = k.rule\n",
    sdim="CliffordCorrection.rule", test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="decode")
add("xdem.XdemCorrection.c", DIFF,
    ref=XL + "k = x.correction(st, lines=L, correction='r2b')\nout = [k.c.shape, str(k.c.dtype)]\n",
    code=SL + "k = x.correction(st, lines=L, correction='r2b')\nout = [k.predictions.shape, str(k.predictions.dtype)]\n",
    sdim="CliffordCorrection.predictions",
    note="sdim gives the corrected flip of each observable (the hypothesis' flips included).",
    test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="decode")
add("xdem.XdemCorrection.applied", DIFF,
    ref=XL + "k = x.correction(st, lines=L, correction='r2b')\nout = k.applied.astype(int).tolist()\n",
    code=SL + "k = x.correction(st, lines=L, correction='r2b')\nout = k.applied.astype(int).tolist()\n",
    sdim="CliffordCorrection.applied", note="Set by 'r2b' as in xtim; for 'optimal' xtim gives None.",
    test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="decode")
add("xdem.XdemCorrection.lossy", SAME, ref=CORR + "out = k.lossy.astype(int).tolist()\n",
    code=SCORR + "out = k.lossy.astype(int).tolist()\n", sdim="CliffordCorrection.lossy",
    test=TEST.format("test_a_loop_from_a_file_samples_scores_and_corrects"), grid="decode")
DETAIL = SS + "det, obs, st = x.sample(200)\nk = x.correction(st, hypothesis=st.faults, correction='{}')\n" + \
    "d = next(d for d in k.details if d is not None)\n"
for field, rule, held, how in (
        ("axes", "optimal", "d['axes'][0]", "details[s]['axes'][k] is {axis: exponent mod q}; the axes are sdim's gates, "
         "which XdemModel.virtual_gates()[0] maps to the file's."),
        ("frame", "optimal", "d['frame']", "details[s]['frame'] is {readout: exponent of Z}; with no details it is minus "
         "predictions[s]."),
        ("pivots", "optimal", "sorted(d['weights'][0])", "The keys of details[s]['weights'][k]; details[s]['pivots'] "
         "is all pivots of the shot."),
        ("y", "optimal", "d['gamma']", "The diagonal entry of observable k in details[s]['gamma']."),
        ("late_tau", "r2b", "sorted(d['late'])", "The keys of details[s]['late'].")):
    add(f"xdem.XdemCorrection.{field}", DIFF,
        ref=XL + f"k = x.correction(st, lines=L, correction='{rule}')\nout = len(k.{field})\n",
        code=DETAIL.format(rule) + f"out = {held}\n", sdim=f"CliffordCorrection.details[s], from MagicLoop.correction",
        note="A dict for each shot, not CSR arrays. " + how, test="none")
add("xdem.XdemCorrection.late", MISSING,
    ref=XL + "k = x.correction(st, lines=L, correction='r2b')\nassert k.late is not None\nout = len(k.late)\n",
    code=SL + "k = x.correction(st, lines=L, correction='r2b')\nout = k.late\n", use=1, work="M",
    note="details[s]['late'] gives the shift, not the exponent.")

add("xdem.read_provenance", SAME,
    ref="text = '# provenance line 0: X_ERROR 0 X @3#2 p=0.25\\n# provenance none: M rec4 flip @7#5 p=0.125\\n'\n"
        "out = xtim.xdem.read_provenance(text)\n",
    code="text = '# provenance line 0: X_ERROR 0 X @3#2 p=0.25\\n# provenance none: M rec4 flip @7#5 p=0.125\\n'\n"
         "out = M.read_provenance(text)\n",
    sdim="sdim.magic.read_provenance", test="tests/test_magic_xdem_q2.py::test_read_provenance_is_xtims")
CIRC = "RX 0\\nT 0\\nX_ERROR(0.2) 0\\nT_DAG 0\\nMX 0\\nDETECTOR rec[-1]\\nOBSERVABLE_INCLUDE(0) rec[-1]"
add("xdem.canonical_report", SAME, ref=f"out = list(xtim.xdem.canonical_report('{CIRC}'))\n",
    code=f"out = list(M.canonical_report('{CIRC}'))\n", sdim="sdim.magic.canonical_report(text or circuit)",
    test="tests/test_magic_dem_lines.py::test_canonical_report_is_xtims", grid="build",
    q="Stim text is read at q = 2")
