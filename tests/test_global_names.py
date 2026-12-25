"""Every function of sdim finds the global names it reads. ruff cannot tell for a module with a star import."""
import os
import subprocess
import sys
from pathlib import Path

import sdim

CHECK = r'''
import builtins, dis, importlib, pkgutil, types
import sdim

def codes(code):
    yield code
    for constant in code.co_consts:
        if isinstance(constant, types.CodeType):
            yield from codes(constant)

checked = 0
for found in pkgutil.walk_packages(sdim.__path__, "sdim."):
    if found.name.endswith((".__main__", "._native")):
        continue
    module = importlib.import_module(found.name)
    with open(module.__file__, encoding="utf-8") as file:
        code = compile(file.read(), module.__file__, "exec")
    steps = [(c, step) for c in codes(code) for step in dis.get_instructions(c)]
    known = set(vars(module)) | set(dir(builtins)) | {s.argval for _, s in steps if s.opname == "STORE_GLOBAL"}
    checked += 1
    for c, step in steps:
        if step.opname == "LOAD_GLOBAL" and step.argval not in known:
            print(f"{found.name}: {c.co_name} (line {c.co_firstlineno}) reads {step.argval}")
print(checked)
'''


def test_every_global_name_exists(tmp_path):
    # In its own process, since importing every module changes which ways the samplers take. It reads the
    # sdim of this one, and not a checkout in the working directory.
    path = os.pathsep.join([str(Path(sdim.__file__).parents[1]), *filter(None, [os.environ.get("PYTHONPATH")])])
    run = subprocess.run([sys.executable, "-W", "ignore", "-c", CHECK], capture_output=True, text=True, timeout=600,
                         cwd=tmp_path, env={**os.environ, "PYTHONPATH": path})
    assert run.returncode == 0, run.stderr
    *missing, checked = run.stdout.splitlines()
    assert not missing and int(checked) > 50, "\n".join(missing)
