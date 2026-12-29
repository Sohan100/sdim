"""Replay first DEM timing medians using the two timing-only CSV files.

Run with Python 3.11 or newer. The input files are adjacent to this script.
This script verifies the timing arithmetic, pairing, and subset. The files
contain no simulation outputs and cannot establish correctness on their own.
"""
import csv
from pathlib import Path
import statistics

CASES = (
    ("rep-d81", 1), ("rep-d81", 1024),
    ("rep-d9", 1), ("rep-d9", 1024), ("rep-d9", 65536),
    ("rot-d11", 1), ("rot-d11-biased", 1), ("rot-d11-biased", 1024),
    ("rot-d11-p0.01", 1),
    ("rot-d3", 1), ("rot-d3", 1024), ("rot-d3", 65536),
    ("rot-d5", 1), ("rot-d5", 1024), ("rot-d5", 65536),
)
MODULES = ("dem_event_sampler", "poisson_kernel", "poisson_rows")
SPANS = ("import", "exec", "code", "missing_pyc", "source", "compile")
PARTS = ("read", "compile", "body", "loader")
PHASES = ("import_total",) + PARTS + ("sampler_other", "draw", "residual")
NESTED = tuple(f"{module}_{span}_ns" for module in MODULES for span in SPANS)
PROFILE_ONLY = ("sampler_ns", "draw_ns") + NESTED
COLUMNS = ("case", "shots", "turn", "slot", "arm", "construct_ns", "grid_ns") + PROFILE_ONLY
MEDIANS = ("case", "shots", "control_construct_ns", "control_grid_ns", "profile_grid_ns",
           *(field + "_ns" for field in PHASES), "profile_over_control")
ROUNDS = 6


def require(ok, why):
    if not ok:
        raise ValueError(why)


def positive(text):
    require(text is not None and text.isascii() and text.isdecimal() and 0 < len(text) <= 16
            and text[0] != "0", "expected a positive nanosecond count")
    return int(text)


def read(path, fields):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        require(tuple(reader.fieldnames or ()) == fields, f"bad columns in {path.name}")
        result = list(reader)
    require(all(tuple(row) == fields and None not in row.values() for row in result), "bad CSV row")
    return result


def components(row):
    # Import, exec_module and get_code are inclusive. For these three modules
    # each child import occurs during execution of the preceding module body.
    m = [{span: positive(row[f"{mod}_{span}_ns"]) for span in SPANS} for mod in MODULES]
    ns = {field: 0 for field in PARTS}
    for i, item in enumerate(m):
        child = m[i + 1]["import"] if i + 1 < len(m) else 0
        non_body = item["code"] + child
        require(item["import"] > item["exec"] > non_body and
                item["code"] > item["missing_pyc"] + item["source"] + item["compile"],
                "inconsistent nested import durations")
        ns["read"] += item["source"]
        ns["compile"] += item["compile"]
        ns["body"] += item["exec"] - non_body
        # Includes the missing .pyc probe, file lookup and module setup.
        ns["loader"] += item["import"] - item["exec"] + item["code"] - item["source"] - item["compile"]
    ns["import_total"] = m[0]["import"]
    require(sum(ns[k] for k in PARTS) == ns["import_total"], "import split")
    ns["sampler_other"] = positive(row["sampler_ns"]) - ns["import_total"]
    ns["draw"] = positive(row["draw_ns"])
    ns["residual"] = positive(row["grid_ns"]) - positive(row["sampler_ns"]) - ns["draw"]
    require(min(ns.values()) > 0, "nonpositive phase")
    return ns


def expected():
    for i, (name, shots) in enumerate(CASES):
        for turn in range(ROUNDS):
            for slot in (0, 1):
                arm = ("control", "profile")[(turn + slot + i // 3) % 2]
                yield name, str(shots), str(turn), str(slot), arm


def collect(rows):
    pairs = {}
    for row, want in zip(rows, expected(), strict=True):
        require(tuple(row[k] for k in COLUMNS[:5]) == want, "unexpected call, role, or order")
        name, shots, turn, _, arm = want
        values = {"construct": positive(row["construct_ns"]), "grid": positive(row["grid_ns"])}
        if arm == "profile":
            values.update(components(row))
        else:
            require(all(row[k] == "" for k in PROFILE_ONLY), "control contains profile timings")
        pairs[(name, int(shots), int(turn), arm)] = values
    return pairs


def med_ns(values):
    value = statistics.median(values)
    return str(int(value)) if value.is_integer() else str(value)


def summaries(pairs):
    result = []
    for name, shots in CASES:
        control, profile = [[pairs[(name, shots, turn, arm)] for turn in range(ROUNDS)]
                            for arm in ("control", "profile")]
        stats = [med_ns(x[k] for x in control) for k in ("construct", "grid")]
        stats += [med_ns(x[k] for x in profile) for k in ("grid", *PHASES)]
        ratio = statistics.median(y["grid"] / x["grid"] for x, y in zip(control, profile, strict=True))
        result.append(dict(zip(MEDIANS, (name, str(shots), *stats, repr(ratio)), strict=True)))
    return result



def render(rows, profile, opponents):
    text = [
        "# Timing the first packed DEM draw", "",
        "The [methods](README.md) explain which costs the timer includes. All timings below are milliseconds per call.",
        "Each row summarizes six uninstrumented controls and six profiled calls from new interpreters.", "",
        "## Model creation and first call", "",
        "Model preparation is outside the first-call timer. The ratio takes the median of the six paired",
        "profiled times divided by their matching controls. The opponent column lists the original losses.", "",
        "| Circuit | Shots | Opponents | Prepare outside timer | Control first | Profile first | Profile/control |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        k = r["case"], int(r["shots"])
        times = " | ".join(f"{float(r[x + '_ns']) / 1e6:.5f}" for x in
                           ("control_construct", "control_grid", "profile_grid"))
        names = ", ".join(sorted(opponents[k]))
        text.append(f"| {k[0]} | {k[1]:,} | {names} | {times} | {float(r['profile_over_control']):.5f} |")
    text.extend([
        "", "## Profiled time inside the call", "",
        "The import total includes reading Python source, compiling bytecode, executing module bodies and",
        "other loader work. Each column has its own median. The component medians may not sum to the total.", "",
        "| Circuit | Shots | Import total | Source | Compile | Body | Loader | Other sampler setup | Draw | Residual |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        times = " | ".join(f"{float(r[k + '_ns']) / 1e6:.5f}" for k in PHASES)
        text.append(f"| {r['case']} | {int(r['shots']):,} | {times} |")
    text.extend([
        "", "## Share of each profiled call", "",
        "For each part, the fraction uses the same worker’s total first-call time.",
        "The denominator for these medians is 90 calls. The four import details are included in the total.", "",
        "| Part | Median fraction |",
        "|---|---:|",
    ])
    for k, name in zip(PHASES, ("All three imports", "Import detail, source reads", "Import detail, bytecode compilation",
                                "Import detail, module bodies", "Import detail, other loader work",
                                "Other sampler setup", "Draw", "Residual"), strict=True):
        share = statistics.median(r[k] / r["grid"] for r in profile)
        text.append(f"| {name} | {share:.3%} |")
    return "\n".join(text) + "\n"


def main():
    import argparse
    from hashlib import sha256

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    prior = root / "../2026-12-29-recheck/comparisons.csv"
    for path, digest in (
        (prior, "43cd88b60c1920d85a22d506625bf9570bd01f0f254249d6f27c9c2d6abd37cd"),
        (root / "calls.csv", "bfb4f9e33a1d607ced6adc210d8896569b20a2e3ab43373d9b1243ea5a5eede7"),
    ):
        require(sha256(path.read_bytes()).hexdigest() == digest, path.name)
    opponents = {k: set() for k in CASES}
    with prior.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (row["step"], row["mode"], row["verdict"]) != ("dem_first", "first", "loss"):
                continue
            k = row["circuit"], int(row["batch"])
            require(row["output"] == "packed" and row["threads"] == "1", k)
            require(row["tool"] not in opponents[k], k)
            opponents[k].add(row["tool"])
    require(all(opponents.values()), "missing original comparison")
    require(sum("stim" in a for a in opponents.values()) == 10 and
            sum("xtim" in a for a in opponents.values()) == 13 and
            sum(map(len, opponents.values())) == 23, "opponents")
    pairs = collect(read(root / "calls.csv", COLUMNS))
    rows = summaries(pairs)
    require(rows == read(root / "medians.csv", MEDIANS), "summary does not match raw durations")
    profile = [v for k, v in pairs.items() if k[-1] == "profile"]
    out = render(rows, profile, opponents).encode()
    target = root / "tables.md"
    if args.write:
        target.write_bytes(out)
    require(target.read_bytes() == out, "tables.md")
    ratio = statistics.median(pairs[(*k[:3], "profile")]["grid"] / v["grid"]
                              for k, v in pairs.items() if k[-1] == "control")
    print("23 comparisons, 15 cases and 90 pairs verified")
    print(f"Median paired profile/control ratio {ratio:.8f}")


if __name__ == "__main__":
    main()
