"""Tests of the benchmark grid's data, runner and results, which need no other simulator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

GRID = Path(__file__).resolve().parents[1] / "benchmarks" / "grid"
if not GRID.is_dir():
    pytest.skip("the benchmark grid is not part of this install", allow_module_level=True)
sys.path.append(str(GRID))
sys.path.append(str(GRID.parent / "compare"))

import cells  # noqa: E402
from circuits import Spec  # noqa: E402


@pytest.fixture(autouse=True)
def grid_first(monkeypatch):
    """benchmarks/compare has a run.py too, and other tests leave that folder first on the path."""
    monkeypatch.syspath_prepend(str(GRID))
    sys.modules.pop("run", None)
    yield
    sys.modules.pop("run", None)


def test_cells_cover_every_step_batch_and_output_once():
    got = cells.cells(["rot-d5"])
    assert len(got) == len(set(got))
    steps = [s for _, s, _, _ in got]
    assert set(steps) == set(cells.STEPS) - set(cells.LOOP_STEPS)
    for step in cells.SHOT_STEPS:
        sizes = {b for _, s, b, _ in got if s == step}
        assert sizes == set(cells.FIRST_BATCHES if step in cells.FIRST_STEPS else cells.BATCHES)
    for step in cells.FIRST_STEPS:
        assert {o for _, s, _, o in got if s == step} == {"packed"}
    for step in set(cells.OUTPUT_STEPS) - set(cells.FIRST_STEPS):
        assert [o for _, s, b, o in got if s == step and b == 1] == ["packed", "default"]
    every = cells.cells(["rot-d5"], outputs=("default", "packed", "int64"))
    assert [o for _, s, b, o in every if s == "dem_sample" and b == 1] == ["packed", "default", "int64"]


def test_loop_steps_are_on_loop_circuits_only():
    for name, circuit in cells.CIRCUITS.items():
        steps = {s for _, s, _, _ in cells.cells([name])}
        assert bool(steps & set(cells.LOOP_STEPS)) == ("loop" in circuit["sets"]), name
        Spec(**circuit["spec"])


def test_section1_names_cells_that_exist():
    for name, step, output, value, others in cells.SECTION1:
        assert name in cells.circuits_of("section1")
        assert step in cells.CIRCUITS[name]["steps"]
        assert (output is not None) == (step in cells.OUTPUT_STEPS)
        assert value > 0 and all(v > 0 for v in others.values())


def test_loop_text_is_the_flat_circuit():
    stim = pytest.importorskip("stim")
    from circuits import build, to_stim_text
    from loops import loop_text
    for spec in (Spec("surface", 3, rounds=100), Spec("surface", 3, rounds=4, noise="biased"),
                 Spec("surface", 5, rounds=7, noise="dep1"), Spec("repetition", 9)):
        text = loop_text(spec)
        assert "REPEAT" in text
        assert stim.Circuit(text).flattened() == stim.Circuit(to_stim_text(build(spec))).flattened()
    assert "REPEAT" not in loop_text(Spec("surface", 3, rounds=3))


FAKE_TOOL = '''
from api import Case, NotSupported
NAME, PYTHON_ENV, REFERENCE = "fake", ("GRID_PYTHON_FAKE",), False

def versions(args):
    return {"fake": "1"}

class Runner:
    def __init__(self, ir, spec, args):
        self.prepared = 0

    def build(self, batch, output):
        return Case(lambda: None)

    def dem(self, batch, output):
        seen = set()

        def prepare():
            self.prepared += 1
            return self.prepared

        def run(n):
            assert n not in seen, "an input was used twice"
            seen.add(n)

        return Case(run, prepare)

    def frame_sample(self, batch, output):
        if output != "default":
            raise NotSupported("one form only")
        return Case(lambda: b"x" * batch)

    def decode(self, batch, output):
        raise ValueError("broken")

    def one_shot(self, batch, output):
        import os
        os._exit(3)
'''


def _job(steps, **kw):
    spec = cells.CIRCUITS["quick-rot-d3"]["spec"]
    return {"spec": spec, "mode": "warm", "repeats": 3, "one_shot_calls": 3, "seed": 1, "threads": 1, "max_gb": 1.0,
            "repo": str(GRID.parents[1]), "cells": steps, **kw}


@pytest.fixture
def fake_tool(tmp_path):
    path = tmp_path / "fake.py"
    path.write_text(FAKE_TOOL)
    return path


def test_a_new_tool_is_one_file(fake_tool):
    import run
    steps = [("build", None, None), ("dem", None, None), ("frame_sample", 64, "default"),
             ("frame_sample", 64, "packed"), ("read", None, None), ("decode", 64, None),
             ("one_shot", None, None), ("build", None, None)]
    records, hello = run.run_worker(sys.executable, fake_tool, _job(steps), timeout=60)
    assert hello["versions"] == {"fake": "1"}
    status = [r["status"] for r in records]
    assert status == ["ok", "ok", "ok", "not supported", "not supported", "error", "crashed", "ok"]
    build, dem, sample = records[:3]
    assert build["unit"] == "s/call" and len(build["values"]) == 3 and build["calls"] > 1
    assert dem["calls"] > 1
    assert sample["unit"] == "s/shot" and sample["shots"] == 64


def test_first_mode_times_one_call_and_large_outputs_are_left_out(fake_tool):
    import run
    steps = [("frame_sample", 1024, "default")]
    records, _ = run.run_worker(sys.executable, fake_tool, _job(steps, mode="first"), timeout=60)
    assert records[0]["status"] == "ok" and len(records[0]["values"]) == 1
    records, _ = run.run_worker(sys.executable, fake_tool, _job(steps, max_gb=1e-9), timeout=60)
    assert records[0]["status"] == "too large"


def test_the_second_order_is_the_reverse():
    import run
    names = list(run.tools())
    assert names[0] == "sdim" and {"stim", "pymatching", "xtim", "quickqudits"} <= set(names)
    assert run.run_order(names, 0) == names
    assert run.run_order(names, 1) == names[::-1]


def _results(path, rows):
    """A results file of made-up timings: (tool, step, batch, output, order, values or a status)."""
    lines = [{"event": "versions", "tool": "sdim", "versions": {"sdim": "x"}}]
    for tool, step, batch, output, order, values in rows:
        cell = {"event": "cell", "tool": tool, "circuit": "rot-d5", "step": step, "batch": batch,
                "output": output, "mode": "warm", "order": order, "threads": 1}
        if isinstance(values, str):
            cell.update(status=values, reason="made up")
        else:
            cell.update(status="ok", values=values)
        lines.append(cell)
    path.write_text("".join(json.dumps(row) + "\n" for row in lines))
    return str(path)


def _both(tool, step, values, other_order=None, batch=None, output=None):
    return [(tool, step, batch, output, 0, values), (tool, step, batch, output, 1, other_order or values)]


def test_win_table_rule(tmp_path):
    import results
    import wins
    rows = (
        # A median 3 percent faster in both orders is a win; the outlier does not count.
        _both("sdim", "build", [0.97, 0.9, 0.97, 0.97, 9.0]) + _both("stim", "build", [1.0] * 5)
        # 2 percent faster is a tie.
        + _both("sdim", "dem", [0.98]) + _both("stim", "dem", [1.0])
        # Won in one order only: a tie.
        + _both("sdim", "frame_setup", [0.5], [1.5]) + _both("stim", "frame_setup", [1.0])
        # Slower in both orders.
        + _both("sdim", "dem_setup", [2.0]) + _both("stim", "dem_setup", [1.0])
        # sdim fails where the other tool has a time.
        + _both("sdim", "decoder_setup", "timeout") + _both("pymatching", "decoder_setup", [1.0])
        # Neither a tool that cannot run a cell nor one that failed makes a row.
        + _both("sdim", "one_shot", [1.0]) + _both("stim", "one_shot", "not supported")
        # One order only.
        + [("sdim", "read", None, None, 0, [1.0]), ("stim", "read", None, None, 0, [9.0])]
        # sdim's default output is held against the other's fastest form, its packed one against packed.
        + _both("sdim", "frame_sample", [3.0], batch=64, output="default")
        + _both("sdim", "frame_sample", [1.0], batch=64, output="packed")
        + _both("stim", "frame_sample", [4.0], batch=64, output="default")
        + _both("stim", "frame_sample", [2.0], batch=64, output="packed")
        + _both("xtim", "frame_sample", "not supported", batch=64, output="default")
        + _both("xtim", "frame_sample", [5.0], batch=64, output="packed")
    )
    data = results.load(_results(tmp_path / "r.jsonl", rows))
    got = {(r["step"], r["output"], r["tool"]): r["verdict"] for r in wins.table(data)}
    assert got == {
        ("build", None, "stim"): "win",
        ("dem", None, "stim"): "tie",
        ("frame_setup", None, "stim"): "tie",
        ("dem_setup", None, "stim"): "loss",
        ("decoder_setup", None, "pymatching"): "failed",
        ("read", None, "stim"): "one order",
        ("frame_sample", "default", "stim"): "loss",
        ("frame_sample", "default", "xtim"): "win",
        ("frame_sample", "packed", "stim"): "win",
        ("frame_sample", "packed", "xtim"): "win",
    }
    text = wins.report(data)
    assert "## Rows that are not won (6 of 10)" in text
    assert "timeout: made up" in text


def test_later_lines_replace_earlier_ones(tmp_path):
    import results
    rows = [("sdim", "build", None, None, 0, [1.0]), ("sdim", "build", None, None, 0, [2.0])]
    data = results.load(_results(tmp_path / "r.jsonl", rows))
    assert [results.median(c) for c in data["cells"].values()] == [2.0]


def test_memory_rows_and_thread_scaling(tmp_path):
    import results
    import wins
    lines = []
    for tool, mode, threads, seconds, peak in (
            ("sdim", "first", 1, 1.0, 200.0), ("stim", "first", 1, 2.0, 100.0),
            ("sdim", "warm", 1, 4.0, 900.0), ("sdim", "warm", 4, 1.0, 900.0)):
        for order in (0, 1):
            lines.append({"event": "cell", "tool": tool, "circuit": "rot-d5", "step": "dem", "batch": None,
                          "output": None, "mode": mode, "order": order, "threads": threads, "status": "ok",
                          "values": [seconds], "peaks": [peak]})
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in lines))
    data = results.load(str(path))
    got = {(r["mode"], r["tool"]): r["verdict"] for r in wins.table(data)}
    assert got == {("first", "stim"): "win", ("memory", "stim"): "loss"}
    assert [row[-2:] for row in wins.scaling(data)] == [(4, 4.0)]
    text = wins.report(data)
    assert "200 MiB" in text and "## Thread scaling" in text
    none = wins.report(results.load(str(_results(tmp_path / "n.jsonl", _both("sdim", "build", [1.0])))))
    assert "Peak memory: not measured" in none and "Thread scaling: not measured" in none


def test_peak_memory_is_recorded_on_linux(fake_tool):
    import run
    records, _ = run.run_worker(sys.executable, fake_tool, _job([("frame_sample", 1 << 25, "default")]),
                                timeout=60)
    if sys.platform != "linux":
        assert "peaks" not in records[0]
    else:
        assert records[0]["added"][0] > 25


def test_speed_check_flags_a_planted_slowdown():
    import speedcheck
    cell = ("rot-d11", "dem_sample", 1024, "packed", "stim")
    assert speedcheck.name_of(cell) == "rot-d11/dem_sample/1024/packed"
    data = {"cells": {}}
    for order in (0, 1):
        for tool, seconds in (("sdim", 1.5), ("stim", 4.0)):
            data["cells"][(tool, "rot-d11", "dem_sample", 1024, "packed", "warm", order, 1)] = {
                "status": "ok", "values": [seconds]}
    now = speedcheck.ratios(data, cell)
    assert now == [0.375, 0.375]
    # The baseline was 0.25: sdim is now 1.5 times slower against the same Stim.
    assert speedcheck.judge(now, 0.25) == "slow"
    assert speedcheck.judge(now, 0.35) == "ok"
    # One order alone is noise, a runner that slows both tools changes no ratio.
    assert speedcheck.judge([0.375, 0.26], 0.25) == "ok"
    assert speedcheck.judge([0.25, 0.25], 0.25) == "ok"
    assert speedcheck.judge([None, 0.375], 0.25) == "not measured"
    assert speedcheck.judge(now, None) == "new"


def test_speed_baseline_covers_the_checked_cells():
    import speedcheck
    ratios = json.loads(speedcheck.BASELINE.read_text())["ratios"]
    assert set(ratios) == {speedcheck.name_of(c) for c in speedcheck.CELLS}


def test_memory_is_compared_in_the_same_form_and_int64_is_listed_apart(tmp_path):
    import results
    import wins
    lines = []
    for tool, output, peak in (("sdim", "default", 80.0), ("sdim", "packed", 70.0), ("sdim", "int64", 150.0),
                               ("stim", "default", 100.0), ("stim", "packed", 50.0), ("xtim", "packed", 90.0)):
        for order in (0, 1):
            lines.append({"event": "cell", "tool": tool, "circuit": "rot-d5", "step": "dem_sample", "batch": 64,
                          "output": output, "mode": "first", "order": order, "threads": 1, "status": "ok",
                          "values": [1.0], "peaks": [peak], "added": [peak - 30.0]})
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in lines))
    data = results.load(str(path))
    got = {(r["output"], r["tool"]): r["verdict"] for r in wins.table(data) if r["mode"] == "memory"}
    # xtim has no unpacked output, so sdim's unpacked memory has no row against it.
    assert got == {("default", "stim"): "win", ("packed", "stim"): "loss", ("packed", "xtim"): "win"}
    text = wins.report(data)
    assert "| rot-d5 | dem_sample | 64 | 1 | sdim int64 | 150 MiB (+120) / 150 MiB (+120) |" in text
    assert "int64 by default" in text


def test_one_shot_is_judged_by_the_mean_and_marked_where_the_median_disagrees(tmp_path):
    import results
    import wins
    lines = []
    for tool, mean, middle in (("sdim", 2.0, 1.0), ("stim", 1.0, 3.0)):
        for order in (0, 1):
            lines.append({"event": "cell", "tool": tool, "circuit": "rot-d5", "step": "dem_sample", "batch": 1,
                          "output": "packed", "mode": "warm", "order": order, "threads": 1, "status": "ok",
                          "values": [mean], "call_median": middle})
    path = tmp_path / "r.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in lines))
    row, = wins.table(results.load(str(path)))
    assert (row["verdict"], row["by_median"]) == ("loss", "win")
    assert "loss, median says win" in wins.report(results.load(str(path)))


def test_an_option_of_sdim_has_a_table_of_its_own(tmp_path):
    import results
    import wins
    rows = _both("sdim", "one_shot", [2.0]) + _both("stim", "one_shot", [4.0])
    rows += _both("sdim_method_phase", "one_shot", [1.0])
    data = results.load(_results(tmp_path / "r.jsonl", rows))
    assert [(r["tool"], r["verdict"]) for r in wins.table(data)] == [("stim", "win")]
    got = [(r["tool"], r["verdict"]) for r in wins.table(data, "sdim_method_phase")]
    assert got == [("sdim", "win"), ("stim", "win")]


def test_two_files_only_pick_the_cells_to_time_again(tmp_path):
    import results
    import slower
    base = (_both("sdim", "build", [1.0]) + _both("sdim", "dem", [1.0]) + _both("sdim", "read", [1.0])
            + _both("sdim", "one_shot", [1.0]))
    new = (_both("sdim", "build", [1.05]) + _both("sdim", "dem", [2.0])
           # Slower in one order only.
           + _both("sdim", "read", [1.5], [1.0])
           # No time any more.
           + _both("sdim", "one_shot", "timeout"))
    old = results.load(_results(tmp_path / "base.jsonl", base))
    now = results.load(_results(tmp_path / "new.jsonl", new))
    found, compared = slower.candidates(old, now)
    assert [c[1][1] for c in found] == ["one_shot", "dem", "build"]
    assert compared == 4
    assert "not yet judged" in slower.report(found, compared)


def test_a_cell_is_slower_only_if_both_halves_of_the_turns_say_so():
    import slower

    def times(a, first_b, second_b):
        b = iter([first_b] * 3 + [second_b] * 3)
        return [a if t == "A" else next(b) for t in slower.TURNS]

    assert slower.judge(slower.TURNS, times(1.0, 1.04, 1.04))["slower"]
    assert not slower.judge(slower.TURNS, times(1.0, 1.2, 1.02))["slower"]
    assert slower.judge(slower.TURNS, times(1.0, None, None)) == {"slower": True, "failed": True}
    assert slower.judge(slower.TURNS, times(1.0, 2.0, None))["unjudged"]

    def run(key, what, tool, repo, python):
        return 2e-3 if repo == "new" else 1e-3

    key = ("rot-d3", "build", None, None, "warm", 1)
    judged = slower.repeat([(2.0, key, "time")], {"A": ("base", "py"), "B": ("new", "py")}, run=run)
    text = slower.report([], 4, judged)
    assert "(1 of 4; 1 timed again in turns)" in text and "| 1 ms | 2 ms | 1 ms | 2.000 |" in text


def test_decode_rows_with_different_detectors_are_marked(tmp_path):
    import results
    import wins
    path = _results(tmp_path / "r.jsonl", _both("sdim", "decode", [1.0], batch=64)
                    + _both("pymatching", "decode", [2.0], batch=64))
    lines = [json.loads(x) for x in Path(path).read_text().splitlines()]
    for row in lines:
        if row["event"] == "cell":
            row["fired_per_shot"] = 10.0 if row["tool"] == "sdim" else 10.5
    Path(path).write_text("".join(json.dumps(x) + "\n" for x in lines))
    row, = wins.table(results.load(str(path)))
    assert row["verdict"] == "win" and "differ: 10 and 10.5" in row["reason"]


def test_a_call_over_the_limit_keeps_its_time(fake_tool):
    import run
    steps = [("build", None, None), ("one_shot_again", None, None), ("build", None, None)]
    fake_tool.write_text(FAKE_TOOL + '''
    def one_shot_again(self, batch, output):
        import time
        return Case(lambda: time.sleep(0.3))
''')
    records, _ = run.run_worker(sys.executable, fake_tool, _job(steps, rep_limit=0.1), timeout=60)
    assert [r["status"] for r in records] == ["ok", "over the limit", "ok"]
    assert records[1]["last"] > 0.25
    records, _ = run.run_worker(sys.executable, fake_tool, _job(steps, rep_limit=10.0), timeout=1.0)
    assert [r["status"] for r in records] == ["ok", "over the limit", "ok"]
    assert records[1]["last"] > 0.25


def test_large_circuits_run_last():
    names = cells.circuits_of("full")
    assert [n in cells.LARGE for n in names] == sorted(n in cells.LARGE for n in names)
    assert set(cells.LARGE) <= set(names)


def test_decoder_setup_loads_pymatching_before_the_clock_and_the_script_runs():
    pytest.importorskip("stim")
    pytest.importorskip("pymatching")
    from api import Args
    from circuits import build
    from worker import load_tool
    spec = Spec("repetition", 3, noise="dep", p=0.001)
    args = Args(repo=str(GRID.parents[1]))
    shas = []
    for name in ("sdim", "pymatching"):
        runner = load_tool(GRID / "tools" / f"{name}.py").Runner(build(spec), spec, args)
        runner.decoder_setup(None, None)
        assert "pymatching" in sys.modules
        case = runner.script(None, None)
        case.run()
        assert not case.memory
        shas.append(case.info["shots_sha"])
    assert shas[0] == shas[1]


def test_both_decoders_are_handed_the_same_shots():
    pytest.importorskip("stim")
    import shots
    from circuits import build
    ir = build(Spec(**cells.CIRCUITS["quick-rot-d3"]["spec"]))
    a, b = shots.stim_rows(ir, 1, 5), shots.stim_rows(ir, 1, 5)
    assert len(a) == shots.POOL and shots.info(a, 1) == shots.info(b, 1)
    seen = []
    call = shots.each_in_turn(seen.append, [1, 2])
    call(), call(), call()
    assert seen == [1, 2, 1]


def test_a_row_too_large_in_bytes_says_whether_packed_runs(tmp_path):
    import results
    import wins
    path = _results(tmp_path / "r.jsonl", _both("sdim", "dem_sample", "too large", batch=64, output="default")
                    + _both("sdim", "dem_sample", [1.0], batch=64, output="packed")
                    + _both("stim", "dem_sample", [2.0], batch=64, output="packed"))
    row = next(r for r in wins.table(results.load(str(path))) if r["output"] == "default")
    assert row["verdict"] == "failed" and row["reason"].endswith("packed output runs here")


def test_the_page_cache_is_dropped_or_the_reason_is_given(tmp_path):
    import run
    control = tmp_path / "drop_caches"
    assert run.drop_page_cache(str(control)) == "dropped"
    assert control.read_text() == "3\n"
    assert run.drop_page_cache(str(tmp_path / "no" / "such")) == "kept: FileNotFoundError"


def test_the_equal_columns_tool_asks_for_no_reset_columns(monkeypatch):
    import inspect

    import sdim
    from circuits import build
    from worker import load_tool
    seen = []

    def sample_measurements(self, shots, *, dtype=None, bit_packed=False, method="frame", reset_columns=True):
        seen.append(reset_columns)

    monkeypatch.setattr(sdim.Program, "sample_measurements", sample_measurements)
    tool = load_tool(GRID / "tools" / "sdim_measured.py")
    from api import Args, NotSupported
    spec = Spec.from_dict(cells.CIRCUITS["quick-rot-d3"]["spec"])
    args = Args(repo=str(GRID.parents[1]))
    runner = tool.Runner(build(spec), spec, args)
    runner.measure_sample(4, "default").run()
    runner.one_shot_again(None, None).run()
    case = runner.one_shot(None, None)
    case.run(case.prepare())
    assert seen == [False, False, False]
    monkeypatch.setattr(sdim.Program, "sample_measurements", lambda self, shots, **kw: None)
    with pytest.raises(NotSupported):
        tool.Runner(build(spec), spec, args)


@pytest.mark.parametrize("name", ["sdim", "stim", "xtim"])
def test_compile_and_first_sample_run_for_the_circuit_and_the_model(name):
    if name != "sdim":
        pytest.importorskip(name)
    import run
    steps = [(step, batch, "packed") for step in cells.FIRST_STEPS for batch in (1, 1024)]
    for mode in ("warm", "first"):
        jobs = [steps] if mode == "warm" else [[cell] for cell in steps]
        for job in jobs:
            records, _ = run.run_worker(sys.executable, GRID / "tools" / f"{name}.py",
                                        _job(job, mode=mode, repeats=1), timeout=300)
            assert [r["status"] for r in records] == ["ok"] * len(job), records
            assert [r["shots"] for r in records] == [batch for _, batch, _ in job]
            if name == "xtim" and mode == "warm":
                assert [r["calls"] for r in records if r["shots"] == 1] == [3, 3]


def test_rows_stim_cannot_draw_are_drawn_once_and_kept(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    import shots
    monkeypatch.setenv("GRID_ROWS_DIR", str(tmp_path / "rows"))
    spec = Spec.from_dict(cells.CIRCUITS["rot-d11-q3"]["spec"])
    drawn = []

    def draw(n):
        drawn.append(n)
        return np.full((n, 3), len(drawn), dtype=np.uint8)

    first = shots.saved_rows(spec, 1, 7, draw)
    again = shots.saved_rows(spec, 1, 7, draw)
    assert drawn == [shots.POOL] and np.array_equal(first, again) and first.dtype == np.uint8
    # Another batch or seed has rows of its own.
    assert len(shots.saved_rows(spec, 64, 7, draw)) == 64
    shots.saved_rows(spec, 1, 8, draw)
    assert drawn == [shots.POOL, 64, shots.POOL]
    assert len(list((tmp_path / "rows").iterdir())) == 3


def test_every_lost_row_gets_a_group_or_the_list_fails(tmp_path, capsys):
    import lost
    rows = (_both("sdim", "build", [2.0]) + _both("stim", "build", [1.0])
            + _both("sdim", "frame_sample", [2.0]) + _both("stim", "frame_sample", [1.0])
            + _both("sdim", "read", [1.0]) + _both("stim", "read", [2.0]))
    path = _results(tmp_path / "r.jsonl", rows)
    assert lost.main([str(path), "--stages"]) == 0
    text = capsys.readouterr().out
    assert "2 of 3 rows are not won" in text
    assert "## W4: building a circuit (1)" in text and "## W5: " in text
    path = _results(tmp_path / "other.jsonl", _both("sdim", "dem", [2.0]) + _both("stim", "dem", [1.0]))
    assert lost.main([str(path), "--stages"]) == 1
    assert "no group: warm" in capsys.readouterr().err


def test_existing_sampler_comparisons_have_their_own_totals(tmp_path):
    import results
    import wins
    rows = []
    for step in ("measure_first", "frame_first", "measure_sample", "frame_sample"):
        cost = 0.5 if step.endswith("_first") else 2.0
        rows += _both("sdim", step, [cost], batch=64, output="packed")
        rows += _both("stim", step, [1.0], batch=64, output="packed")
    path = tmp_path / "records.jsonl"
    _results(path, rows)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for r in records:
        if r["event"] == "cell":
            r.update(mode="first", peaks=r["values"], added=[0])
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    data = results.load(str(path))
    text = wins.report(data, every_row=True)
    assert len(wins.table(data)) == 8
    first, prepared = text.split("## First call of an existing sampler")
    prepared, peaks = prepared.split("## Peak memory\n")
    peaks, held = peaks.split("## Peak memory of existing samplers")
    for group in (first, peaks):
        assert "| all | | | 2 | 0 | 0 | 0 | 0 |" in group
        assert "measure_first" in group and "measure_sample" not in group
    for group in (prepared, held):
        assert "| all | | | 0 | 0 | 2 | 0 | 0 |" in group
        assert "frame_sample" in group and "frame_first" not in group


def test_first_measurement_covers_every_existing_measurement():
    names = cells.circuits_of("full")
    job = cells.cells(names, outputs=("packed", "default", "int64"))
    first = [(name, batch, output) for name, step, batch, output in job if step == "measure_first"]
    sample = [(name, batch, output) for name, step, batch, output in job if step == "measure_sample"]
    assert first == sample and first


def test_first_measurement_builds_the_sampler_on_the_clock(monkeypatch):
    from types import SimpleNamespace
    from api import Args
    from circuits import build
    from worker import load_tool

    events = []

    class Circuit:
        def __init__(self, text):
            assert isinstance(text, str)
            events.append("circuit")

        def compile_sampler(self, *, seed):
            events.append(("compile", seed))
            return self

        def sample(self, shots, *, bit_packed):
            events.append(("sample", shots, bit_packed))

    monkeypatch.setitem(sys.modules, "stim", SimpleNamespace(Circuit=Circuit))
    tool = load_tool(GRID / "tools" / "stim.py")
    spec = Spec.from_dict(cells.CIRCUITS["quick-rot-d3"]["spec"])
    case = tool.Runner(build(spec), spec, Args(repo=str(GRID.parents[1]), seed=5)).measure_first(64, "packed")
    assert not events
    for _ in range(2):
        events.clear()
        circuit = case.prepare()
        assert events == ["circuit"]
        case.run(circuit)
        assert events == ["circuit", ("compile", 5), ("sample", 64, True)]


def test_version_query_does_not_import_the_tool_in_the_timed_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONSAFEPATH", "1")
    import run
    adapter = tmp_path / "probe.py"
    adapter.write_text("""
import sys
from api import Case
NAME = "probe"
queried = False

def versions(args):
    global queried
    queried = True
    return {"probe": "1"}

class Runner:
    def __init__(self, ir, spec, args):
        assert not queried and "numpy" in sys.modules
    def build(self, batch, output):
        return Case(lambda: None)
""")
    records, hello = run.run_worker(sys.executable, adapter, _job([("build", None, None)], mode="first"), 60)
    assert hello["versions"] == {"probe": "1"}
    assert [r["status"] for r in records] == ["ok"]
