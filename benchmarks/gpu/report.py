"""
The text file that a comparison leaves. People pass it on, so it has no paths and no names of the user, account or machine.

    python benchmarks/gpu/report.py FILE STATUS REASON LOG...

appends the last lines of some logs, the reason of a failure if it is not empty, and the exit status of a job. perlmutter.sh
ends the file with this, also after a failure. This module needs nothing but Python, so that it also works when sdim could not
be built.
"""

import getpass
import os
import platform
import re
import sys
from pathlib import Path

LINES = 40      # of each log


def names() -> set:
    """What the system says about the user, the account and the machine. SDIM_GPU_ACCOUNT comes from perlmutter.sh."""
    found = {os.environ.get(name) for name in ("USER", "LOGNAME", "SLURM_JOB_USER", "SLURM_JOB_ACCOUNT", "SDIM_GPU_ACCOUNT",
                                               "SLURMD_NODENAME", "SLURM_JOB_NODELIST", "HOSTNAME")}
    found |= {platform.node(), Path.home().name}
    try:
        found.add(getpass.getuser())
    except (OSError, KeyError):
        pass
    found |= {re.split(r"[.]|_g$", name)[0] for name in found if name}
    return {name for name in found if name}


def clean(text: str, hidden=None) -> str:
    """The text with only the last part of each absolute path, and with ... for the names."""
    text = re.sub(r"(?<![\w.])~?/(?:[^\s/'\":,;()]+/+)+", "", text)
    text = re.sub(r"\b(?:nid|login)\d+\b", "...", text)
    for name in sorted(names() if hidden is None else hidden, key=len, reverse=True):
        # A short name can be a part of other words.
        around = ("", "") if len(name) > 3 else (r"(?<![A-Za-z0-9])", r"(?![A-Za-z0-9])")
        text = re.sub(around[0] + re.escape(name) + around[1], "...", text)
    return text


class Report:
    """Writes clean lines to the screen and to the end of a file."""

    def __init__(self, path=None):
        self.file = open(path, "a", encoding="utf-8") if path else None
        self.hidden = names()
        self.failed = False

    def __call__(self, text=""):
        text = clean(str(text), self.hidden)
        print(text, flush=True)
        if self.file:
            self.file.write(text + "\n")
            self.file.flush()


def main(path, status, reason, *logs) -> None:
    say = Report(path)
    for log in logs:
        if os.path.exists(log):
            lines = Path(log).read_text(encoding="utf-8", errors="replace").splitlines()[-LINES:]
            if lines:
                say(f"\nThe end of {Path(log).name}:\n" + "\n".join(lines))
    if reason:
        say(f"\n{reason}")
    say(f"\nThe run ended with exit status {status}." + ("" if status == "0" else " It is not complete, or it found a failure."))


if __name__ == "__main__":
    main(*sys.argv[1:])
