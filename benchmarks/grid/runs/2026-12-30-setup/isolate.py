"""Print the measured comparison-harness patch for a clean 3183f292 checkout.

Usage: python3.11 -IB isolate.py CHECKOUT > isolated.patch
This command reads source files and writes only to standard output. No simulator is imported.
"""
import argparse
import difflib
import sys
from hashlib import sha256
from pathlib import Path

BASE = "ccaa380d2f792d0977c9a3b36112d006107801fac3b5ecc94005bafccb81937f"
REVISED = "e04d75ed9e6f24b2305ccd49a50b68bd2d78d9c0f868a03e3c6cd124c3daf87f"
PATCH = "a8e85615874490a94e28020e922e1435651150171916b09915664eaef63b712f"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkout", type=Path, help="Root of the benchmark-grid checkout")
base = parser.parse_args().checkout
files = {}


def digest(changes):
    manifest = sha256()
    for folder in ("grid", "grid/tools", "compare", "compare/adapters"):
        directory = Path("benchmarks") / folder
        names = {p.relative_to(base).as_posix() for p in (base / directory).glob("*.py")}
        names.update(p for p in changes if Path(p).parent == directory)
        for name in sorted(names):
            raw = changes[name].encode() if name in changes else (base / name).read_bytes()
            manifest.update(f"{sha256(raw).hexdigest()}  {name}\n".encode())
    return manifest.hexdigest()


def read(name):
    return (base / name).read_text(encoding="utf-8")


def write(name, data):
    if name in files:
        raise ValueError(f"Repeated edit of {name}")
    files[name] = data


if digest({}) != BASE:
    raise SystemExit("Expected the unmodified grid and comparison files at revision 3183f292")


def change(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"Cannot locate a unique copy of {before[:52]!r}")
    return text.replace(before, after)


ad = "benchmarks/compare/adapters/sdim_adapter.py"
a = read(ad)
top = a[a.index("# The sdim gate"):a.index("def measurement_columns")]
reset = a[a.index("def _without_fresh_resets"):a.index("def _record_values")]
a = change(a, "MemoryCircuit, record_expression, to_stim_text", "MemoryCircuit, to_stim_text")
a = change(a, top, '''from adapters.sdim_circuit import GATE_NAMES as GATE_NAMES, _without_fresh_resets, to_sdim  # noqa: E402


''')
a = change(a, reset, "")
write(ad, a)
top = change(top, '                raise NotSupported("sdim numbers', '                from harness import NotSupported\n                raise NotSupported("sdim numbers')
write("benchmarks/compare/adapters/sdim_circuit.py", '''"""Translate the comparison circuit without loading the benchmark driver."""

from __future__ import annotations

from circuits import MemoryCircuit, record_expression


''' + top + reset.rstrip() + "\n")
for tool in ("sdim", "stim"):
    name = "benchmarks/grid/tools/" + tool + ".py"
    write(name, change(read(name), "from adapters.sdim_adapter import _without_fresh_resets",
                       "from adapters.sdim_circuit import _without_fresh_resets"))

name = "benchmarks/grid/run.py"
r = read(name)
r = change(r, 'def run_worker(python: str, tool_path: Path, job: dict, timeout: float):',
'''def version_probe(python: str, tool_path: Path, job: dict, timeout: float, env: dict) -> dict:
    """Get metadata in the tool environment before starting any timed workers."""
    request = {key: job[key] for key in ("repo", "threads", "seed")}
    try:
        probe = subprocess.run([python, str(HERE / "worker.py"), str(tool_path), "--versions"],
                               input=json.dumps(request), text=True, env=env, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"event": "hello", "versions": {}, "error": f"version query exceeded {timeout:g} s"}
    if probe.returncode:
        return {"event": "hello", "versions": {}, "error": f"version query exited {probe.returncode}"}
    result = json.loads(probe.stdout)
    if not isinstance(result, dict) or result.get("event") != "hello" or not isinstance(result.get("versions"), dict):
        raise ValueError("unexpected version response")
    detail = result.get("error") if "error" in result else result.get("python")
    if not isinstance(detail, str) or not detail.strip():
        raise ValueError("unexpected version response")
    return result


def run_worker(python: str, tool_path: Path, job: dict, timeout: float, *, metadata=None):''')
r = change(r, '    todo = [tuple(c) for c in job["cells"]]',
'''    if metadata is None:
        metadata = {}
    key = python, tool_path, job["repo"], job["threads"], job["seed"]
    if key not in metadata:
        metadata[key] = version_probe(python, tool_path, job, timeout, env)
    job = {**job, "version_event": metadata[key]}
    todo = [tuple(c) for c in job["cells"]]''')
r = change(r, "    hellos: dict = {}", "    hellos: dict = {}\n    metadata: dict = {}")
r = change(r, '"repo": repo, "cells": []}, args.timeout)', '"repo": repo, "cells": []}, args.timeout,\n                           metadata=metadata)')
r = change(r, '{**job, "cells": mine[name]},\n                                                    args.timeout)',
           '{**job, "cells": mine[name]},\n                                                    args.timeout, metadata=metadata)')
r = change(r, '{**job, "cells": [cell]}, args.timeout)', '{**job, "cells": [cell]}, args.timeout,\n                                                        metadata=metadata)')
r = change(r, 'the first one of its process.', 'the first one of its process. A separate process reads the versions before timing each tool.')
write(name, r)
name = "benchmarks/grid/worker.py"
w = change(read(name), "    python worker.py TOOL_FILE      (the job is JSON on stdin)",
'''    python worker.py TOOL_FILE               (the job is JSON on stdin)
    python worker.py TOOL_FILE --versions    (just the greeting, no cells)

The grid asks for versions in a separate interpreter and sends the greeting in version_event.
A standalone job without version_event still probes in this process.''')
start = w.index("    try:\n        versions = tool.versions(args)")
end = w.index("    from circuits import Spec, build", start)
w = w[:start] + '''    # The grid sends the result of a separate version probe. Direct callers
    # using the original single-process interface still get the same greeting.
    hello = job.get("version_event")
    if hello is None:
        try:
            hello = {"event": "hello", "versions": tool.versions(args), "python": platform.python_version()}
        except Exception as exc:
            hello = {"event": "hello", "versions": {}, "error": f"{type(exc).__name__}: {exc}"}
    emit(hello)
    if sys.argv[2:] == ["--versions"]:
        return
    if "error" in hello:
        for step, batch, output in job["cells"]:
            emit({"event": "result", "step": step, "batch": batch, "output": output, "status": "error",
                  "reason": hello["error"][:500]})
        emit({"event": "done"})
        return

''' + w[end:]
write(name, w)
patch = ""
for name, after in sorted(files.items()):
    p = base / name
    patch += "".join(difflib.unified_diff(p.read_text(encoding="utf-8").splitlines(True) if p.exists() else [],
              after.splitlines(True), fromfile="a/" + name if p.exists() else "/dev/null", tofile="b/" + name))
    compile(after, name, 'exec')
payload = patch.encode()
if len(files) != 6 or sha256(payload).hexdigest() != PATCH or digest(files) != REVISED:
    raise SystemExit("The patch or the revised file inventory differs from the measured harness")
sys.stdout.buffer.write(payload)
