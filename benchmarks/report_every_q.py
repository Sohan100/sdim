"""Render one complete bench_every_q run as a CSV table, including dispatch and limitations.

    python benchmarks/report_every_q.py run-*.json > every-q.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_every_q import COMPOSITES, PRIMES, STEPS, TIMINGS, timings  # noqa: E402

CALLS = {
    "build": "to_sdim(surface)",
    "read_flat": "from_stim(flat text)",
    "read_loop": "from_stim(REPEAT text)",
    "cli_sample": "sdim sample --shots 1",
    "cli_detect": "sdim detect --shots 1",
    "cli_analyze": "sdim analyze_errors",
    "simulate_text": "simulate(1) from text",
    "tableau_text": "sample_measurements(1, method='tableau') from text",
    "measure_text": "sample_measurements(1) from text",
    "simulate": "simulate(1)",
    "tableau": "sample_measurements(1, method='tableau')",
    "measure_one": "sample_measurements(1)",
    "measure_noisy": "sample_measurements(1) with noise",
    "measure_batch": "sample_measurements(1000)",
    "measure_auto": "sample_measurements(1000, dtype='auto')",
    "frame_one": "sample_detectors(1)",
    "frame_batch": "sample_detectors(1000)",
    "frame_large": "sample_detectors(16384)",
    "frame_packed": "sample_detectors(1000, bit_packed=True)",
    "frame_dem": "sample_detectors(1000, method='dem')",
    "dem_build": "DetectorErrorModel.from_circuit(circuit)",
    "dem_lines": "dem.to_lines() on surface code",
    "dem_shift_lines": "dem.to_lines() on shifts",
    "dem_generators": "dem.to_generator_lines()",
    "dem_compile": "dem.compile_sampler()",
    "dem_one": "sampler.sample(1)",
    "dem_sample": "sampler.sample(1000)",
    "dem_sparse": "sampler.sample_sparse(1000)",
    "dem_packed": "sampler.sample(1000, bit_packed=True)",
    "xdem_build": "magic.to_dem(circuit)",
    "xdem_compile": "magic.compile_sampler(model)",
    "xdem_sample": "sample(1000) from extended model",
    "xdem_circuit": "magic.compile_sampler(circuit)",
    "xdem_one": "sample(1) from extended circuit",
    "xdem_batch": "sample(1000) from extended circuit",
    "matching_setup": "matching.compile_decoder_for_dem(model)",
    "matching_decode": "matching.decode_shots(1000 rows)",
    "matching_study": "run_batch(1000) with matching",
    "union_find_setup": "union_find.compile_decoder_for_dem(model)",
    "union_find_decode": "union_find.decode_shots(1000 rows)",
    "union_find_study": "run_batch(1000) with union-find",
}


def _path(step, calls):
    # Report the most specific return seen. A native call alone does not prove it took the job.
    names = {name.rsplit(".", 1)[-1] for name in calls if not name.startswith("called_native.")}
    if step == "build":
        return "Circuit.add_gates"
    if step.startswith("read_"):
        return "_from_stim_native" if "_from_stim_native" in names else "_from_stim_python"
    if step == "cli_sample":
        return "direct text bytes" if "_first_sample.sample" in calls else "command parser"
    if step == "cli_analyze":
        return "line export" if "detector_error_model_text" in names else "compact model"
    if step in ("tableau_text", "tableau"):
        if "_one_shot_row_now" in names:
            return "tableau row from store"
        return "_one_shot_row" if "_one_shot_row" in names else "general tableau"
    if step in ("simulate_text", "simulate"):
        for method in ("_text_shot", "_symbol_shot", "_flat_shot"):
            if method in names:
                return method
        return "general simulation"
    if step.startswith("measure_"):
        for method in ("_text_row", "_core_plan", "first_plan", "few_records", "record_sampler", "_frame_array_sampler"):
            if method in names:
                return method
        if "_draw_measurements" not in names and "sample_measurements" in names:
            return "reused record plan"
        return "measurement API"
    if step == "frame_dem":
        if "_new_dem_cache" in names:
            return "build DEM"
        return "reuse DEM" if "program._DemCache.matches" in calls else "DEM sampling"
    if step.startswith("frame_") or step == "cli_detect":
        if "few_detectors" in names:
            return "short forward frame"
        return "forward frame" if "frame_sampler" in names else "general frame"
    if step == "dem_build":
        if "_store_compiled" in names:
            return "backward store sweep"
        if "_store_split" in names:
            return "split store sweep"
        if "_compile" in names:
            return "general compilation"
        if "_kept_model" in names or "_repeated_model" in names:
            return "repeated model"
        return "reused compilation" if "_shared_compile" in names else "no sweep observed"
    if step in ("dem_lines", "dem_shift_lines", "dem_generators"):
        return "generators" if step == "dem_generators" else "line expansion"
    if step == "dem_compile":
        return "compile sampler"
    if step.startswith("dem_"):
        if any(name.startswith("_dem_event_sampler.") for name in calls):
            return "event stream"
        return "DEM sampler"
    if step.startswith("xdem_"):
        for method in ("_native_compile", "_first_call", "_lane_call", "draw_walk", "draw_lanes",
                       "_draw_in_pieces", "_draw_blocks", "draw", "_draw_rows"):
            if method in names:
                return method
        if step == "xdem_compile":
            return "compile from extended model"
        return "extended sampler" if step != "xdem_build" else "extended model"
    if step.endswith("_setup"):
        return "compile decoder"
    for method in ("decode_shots_sparse", "_decode_few", "_lift_few", "_row_lift", "_decode_blocks", "_decode_batch"):
        if method in names:
            return method
    return "dense decoder" if "decode_shots" in names else "worker"


def _note(q, step, first, calls):
    if step in ("xdem_one", "xdem_batch", "xdem_sample") and q != 2:
        reasons = []
        if "declined.rotating_axes" in calls:
            reasons.append("First call cannot rotate axes above q = 2")
        if "declined.output_width" in calls:
            reasons.append("Direct rows require uint8 or int64")
        if not reasons and "_magic_sample.draw_walk" in calls:
            reasons.append("Bit lanes require q = 2")
        return ". ".join(reasons)
    if step == "cli_sample" and first == "command parser":
        if q in COMPOSITES or q >= 128:
            return "Direct byte writer requires prime q below 128"
    if q in COMPOSITES and step in ("tableau", "tableau_text", "simulate_text", "simulate"):
        return "One-shot prime path does not handle composite stabilizers"
    if step == "measure_one":
        return "Built circuit has no unread text store"
    if step == "cli_analyze" and q in COMPOSITES:
        return "Line conversion requires prime q"
    if step == "cli_detect" and q in COMPOSITES:
        return "Compact model checks fixed detectors"
    if step in ("matching_decode", "matching_study") and first == "_decode_blocks" and q != 2:
        return "Multi-valued syndromes require lifting after matching"
    return ""


def _read(files):
    rows, previous = {}, None
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        cells = data.pop("measurements")
        if previous is not None and data != previous:
            raise ValueError(f"{path} has different software, settings or repetition counts")
        previous = data
        if data["runs"] < 1 or data["later"] < 1:
            raise ValueError(f"{path} has invalid repetition counts")
        for dimension, steps in cells.items():
            q = int(dimension)
            for step, cell in steps.items():
                if (q, step) in rows:
                    raise ValueError(f"duplicate {q} {step}")
                if "unavailable" in cell:
                    if (not isinstance(cell["unavailable"], str) or not cell["unavailable"].strip()
                            or cell.keys() - {"unavailable", "detail"}):
                        raise ValueError(f"invalid unavailable cell {q} {step}")
                elif (len(cell["routes"]) != data["later"] + 1 or len(cell["samples"]) != data["runs"]
                      or any(len(s["later_ns"]) != data["later"] for s in cell["samples"])):
                    raise ValueError(f"incomplete {q} {step}")
                rows[q, step] = cell
    expected = {(q, step) for q in PRIMES + COMPOSITES for step in STEPS}
    if expected != set(rows):
        raise ValueError(f"expected the entire grid. Missing or unknown cells: {sorted(expected ^ set(rows))[:5]}")
    return rows


def table(files, stream):
    rows = _read(files)
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(("step", "call", "q", *TIMINGS, "first_path", "later_paths", "reason"))
    for step in STEPS:
        for q in PRIMES + COMPOSITES:
            cell = rows[q, step]
            call = CALLS[step]
            if step.startswith("frame_"):
                call = call[:-1] + ", dtype='auto')"
            if step == "dem_build" and q in COMPOSITES:
                call = call[:-1] + ", check_dimension_prime=False)"
            key = step, call, q
            if "unavailable" in cell:
                out.writerow((*key, *([""] * len(TIMINGS)), "", "", cell.get("detail", cell["unavailable"])))
                continue
            first, *later = [_path(step, calls) for calls in cell["routes"]]
            times = timings(cell["samples"])
            values = [f"{times[k]:.3f}" if times[k] is not None else "" for k in TIMINGS]
            out.writerow((*key, *values, first,
                          " / ".join(dict.fromkeys(later)), _note(q, step, first, cell["routes"][0])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    table(parser.parse_args().files, sys.stdout)
