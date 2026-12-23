"""`xtim.attempts`: repeat an attempt circuit until it is accepted."""

from . import DIFF, MISSING, SAME, UNWANTED, entry
from .xtim_common import SD, XT

PROBES = []

TEXT = "X_ERROR(0.25) 0\\nX_ERROR(0.25) 1\\nM 0 1\\nDETECTOR rec[-2]\\nDETECTOR rec[-1]\\n"
XA = XT + f"from xtim import attempts as A\nimport copy\nT = '{TEXT}'\np = A.compile(T, [1, 0])\n"
SA = SD + f"from sdim import attempts as A\nimport copy\nT = '{TEXT}'\np = A.compile_attempts(from_stim(T, q), [1, 0])\n"
TEST = "tests/test_attempts.py::{}"
ROWS = TEST.format("test_rows_read_the_stream_in_order")
FOLLOW = TEST.format("test_attempts_follow_the_exact_law")


def add(name, status, ref="", code="", grid="none", ref_head=XA, sd_head=SA, **kw):
    PROBES.append(entry(f"xtim.attempts{name}", status, ref=ref_head + ref if ref else "",
                        code=sd_head + code if code else "", grid=grid, **kw))


def made_by(name, maker):
    add(name, UNWANTED, ref=f"out = {name!r}\n",
        note=f"A constructor that only {maker} calls; a user never calls it.")


# The two streams differ, so the rows are compared by what must hold and by their mean (exactly 16/9).
RUN = ("r = A.sample_until_accept(p, 20000, seed=7)\n"
       "out = [r.attempts.shape, bool((r.aborts.sum(1) == r.attempts - 1).all()), bool(r.drawn == r.attempts.sum()), "
       "round(float(r.attempts.mean()), 1)]\n")

add(".sample_until_accept", DIFF,
    ref=RUN.replace("seed=7)", "seed=7, min_round='auto', threads=2)").replace("bool(r.drawn == r.attempts.sum())",
                                                                              "bool(r.drawn >= r.attempts.sum())"),
    code=RUN.replace("seed=7)", "seed=7, min_round='auto')").replace("bool(r.drawn == r.attempts.sum())",
                                                                     "bool(r.drawn >= r.attempts.sum())")
         + "try:\n    A.sample_until_accept(p, 10, seed=7, threads=2)\nexcept TypeError:\n    out.append('no threads')\n",
    sdim="sdim.attempts.sample_until_accept(program, rows, seed, min_round=)",
    note="The same round rule and result fields; no threads argument, and its own random stream.", test=FOLLOW,
    grid="one_shot")
add(".ACCEPT", SAME, ref="out = A.ACCEPT\n", code="out = A.ACCEPT\n", sdim="sdim.attempts.ACCEPT",
    test=TEST.format("test_classify_is_the_first_rejecting_stage"), q="the value 255 marks an accept")
add(".segment_seed", MISSING, ref="out = [A.segment_seed(7, 0), A.segment_seed(7, 1)]\n",
    code="out = A.segment_seed(7, 1)\n", use=1, work="S",
    note="sdim's stream is derived inside its sampler; no function gives the seed of a stream segment.")

add(".XtimAttemptRefusal", DIFF,
    ref="out = []\nfor f in (lambda: A.compile(T, [1]), lambda: A.compile('H 0\\nM 0\\nDETECTOR rec[-1]', [0]),\n"
        "          lambda: A.sample_until_accept(p, 5, seed=-1)):\n    try:\n        f()\n"
        "    except A.XtimAttemptRefusal as e:\n        out.append([e.code, isinstance(e, ValueError)])\n",
    code="out = []\nfor f in (lambda: A.compile_attempts(from_stim(T, q), [1]),\n"
         "          lambda: A.compile_attempts(from_stim('H 0\\nM 0\\nDETECTOR rec[-1]', q), [0]),\n"
         "          lambda: A.sample_until_accept(p, 5, seed=-1)):\n    try:\n        f()\n"
         "    except ValueError as e:\n        out.append([type(e).__name__, getattr(e, 'code', None)])\n",
    sdim="sdim.attempts.AttemptRefusal (.code)",
    note="Same codes for the stage map and the seed. A checked detector that is random without noise is not an "
         "AttemptRefusal in sdim: a plain ValueError from the DEM (MagicCircuitError for a magic circuit), as "
         "compile_attempts documents.", test=TEST.format("test_stage_map_refusals"))

add(".AttemptProgram", DIFF, ref="out = [type(p).__name__, p.stage_of_detector.tolist()]\n",
    code="out = [type(p).__name__, p.stage_of_detector.tolist(), hasattr(p, 'text_sha256')]\n",
    sdim="sdim.attempts.AttemptProgram",
    note="It holds the model (model, backend, num_stages, num_detectors, harmless, accept_lower_bound) instead of "
         "xtim's sampler, p_factor, decisions and text_sha256; samplers come from compile_sampler(seed).",
    test=ROWS, grid="frame_setup")
made_by(".AttemptProgram.__init__", "attempts.compile")
for name, f in ((".AttemptProgram.__copy__", "copy"), (".AttemptProgram.__deepcopy__", "deepcopy")):
    add(name, DIFF, ref=f"c = copy.{f}(p)\nout = [c is p, c.stage_of_detector.tolist()]\n",
        code=f"try:\n    c = copy.{f}(p)\n    out = [c is p, c.stage_of_detector.tolist()]\n"
             "except Exception as error:\n    out = type(error).__name__\n",
        sdim=f"copy.{f}(program)", test="none",
        note="xtim returns the program itself; an sdim AttemptProgram cannot be copied (TypeError, as for pickling).")
add(".AttemptProgram.__repr__", DIFF, ref="out = repr(p)\n", code="out = repr(p)[:80]\n", sdim="repr(program)",
    note="Other fields are printed (no p_factor, no text hash).", test="none")
add(".AttemptProgram.classify", DIFF,
    ref="out = p.classify(np.array([[0], [1], [2], [3]], np.uint8)).tolist()\n",
    code="rows = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])\nout = p.classify(rows).tolist()\n",
    sdim="AttemptProgram.classify(int[shots, num_detectors])",
    note="Same stages for the same rows; sdim takes one value per detector, xtim Stim b8-packed bytes.",
    test=TEST.format("test_classify_is_the_first_rejecting_stage"), grid="decode")
add(".AttemptProgram.decisions", MISSING, ref="out = p.decisions\n", code="out = p.decisions\n", use=1, work="M",
    note="No decisions flag and no DECISION bits in an attempt program.")
add(".AttemptProgram.n_stages", SAME, ref="out = p.n_stages\n", code="out = p.num_stages\n",
    sdim="AttemptProgram.num_stages", test=TEST.format("test_stage_map_refusals"), grid="frame_setup")
add(".AttemptProgram.p_factor", MISSING, ref="out = p.p_factor\n", code="out = p.p_factor\n", use=1, work="S",
    note="compile_attempts takes p_factor but the program does not keep it.")
add(".AttemptProgram.sampler", DIFF,
    ref="det = p.sampler.sample(200, seed=3)[0]\nout = [det.shape, int(det.max()) < 4]\n",
    code="det = p.compile_sampler(3).sample(200)[0]\nout = [det.shape, int(det.max()) < q]\n",
    sdim="AttemptProgram.compile_sampler(seed)",
    note="A method that compiles a sampler for a seed, not one reusable engine object; rows are unpacked.",
    test=ROWS, grid="frame_sample")
add(".AttemptProgram.stage_of_detector", SAME, ref="out = p.stage_of_detector.tolist()\n",
    code="out = p.stage_of_detector.tolist()\n", sdim="AttemptProgram.stage_of_detector",
    test=TEST.format("test_stage_map_refusals"), grid="frame_setup")
add(".AttemptProgram.text_sha256", MISSING, ref="out = p.text_sha256\n", code="out = p.text_sha256\n", use=1,
    work="S", note="The program keeps no hash of the circuit.")

UA = "r = A.sample_until_accept(p, 50, seed=7)\n"
add(".UntilAccept", SAME,
    ref=UA + "out = [type(r).__name__, r.attempts.dtype.kind, r.aborts.shape, r.drawn == int(r.attempts.sum()), r.calls >= 1]\n",
    code=UA + "out = [type(r).__name__, r.attempts.dtype.kind, r.aborts.shape, r.drawn == int(r.attempts.sum()), r.calls >= 1]\n",
    sdim="sdim.attempts.UntilAccept", test=ROWS, grid="one_shot")
made_by(".UntilAccept.__init__", "sample_until_accept")
add(".UntilAccept.__repr__", SAME, ref=UA + "out = repr(r).split('(')[0]\n", code=UA + "out = repr(r).split('(')[0]\n",
    sdim="repr(UntilAccept)", test="none")
for field, expr in (("attempts", "[r.attempts.shape, int(r.attempts.min())]"), ("aborts", "r.aborts.shape"),
                    ("drawn", "r.drawn == int(r.attempts.sum())"), ("calls", "[type(r.calls).__name__, r.calls >= 1]")):
    add(f".UntilAccept.{field}", SAME, ref=UA + f"out = {expr}\n", code=UA + f"out = {expr}\n",
        sdim=f"UntilAccept.{field}", test=ROWS, grid="one_shot")
