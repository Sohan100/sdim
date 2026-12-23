"""
One probe for every entry of an inventory: what sdim has for it, and the two snippets that show it.

Each module here fills `PROBES` with `entry(...)` calls. A snippet is Python code that leaves a value
in `out`. The reference snippet runs with the tool's Python, the sdim snippet with sdim's, and the two
values are compared. The variable `q` holds the qudit dimension. It is 2 for the comparison, and the
sdim snippet runs again at larger primes to see whether the feature works there.
"""

from __future__ import annotations

SAME, DIFF, MISSING, UNWANTED = "same", "diff", "missing", "unwanted"


def entry(ident: str, status: str, *, sdim: str = "none", ref: str = "", code: str = "", note: str = "",
          test: str = "none", grid: str = "none", q: str = "", use: int = 0, work: str = "",
          task: str = "none", absent: tuple = ()) -> dict:
    """
    Args:
        ident: the inventory id, such as `stim.Circuit.append`.
        status: `SAME`, `DIFF`, `MISSING` or `UNWANTED`.
        sdim: the name a user writes for it in sdim.
        ref: snippet run with the tool.
        code: snippet run with sdim. It must use `q` as the dimension where the dimension matters.
        note: the difference, or the reason it is missing or not wanted.
        test: `tests/file.py::test_name` of sdim that covers it, or `none`.
        grid: the step of `benchmarks/grid/cells.py` that times it, or `none`.
        q: only for a snippet that does not use `q`: why the dimension does not matter.
        use: for a missing entry, 3 (a person who runs codes needs it often), 2 (sometimes), 1 (rarely).
        work: for a missing entry, S (hours), M (a day) or L (several days).
        task: the task that covers it, or `none`.
        absent: dotted names that sdim must not have, for a missing entry.
    """
    return {"id": ident, "status": status, "sdim": sdim, "ref": ref, "code": code, "note": note, "test": test,
            "grid": grid, "q": q, "use": use, "work": work, "task": task, "absent": list(absent)}
