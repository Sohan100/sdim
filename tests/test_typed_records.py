"""
sdim ships py.typed, so type checkers must see its classes as the dataclasses they are, though sdim makes them
without `dataclasses` at run time (see sdim._records). Skipped where neither mypy nor pyright is installed.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

import sdim

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))

_USER = '''
import dataclasses

from sdim.program import SimulationOptions
from sdim.stim_io import StimInfo
from sdim.tableau.dataclasses import MeasurementResult

info = StimInfo(num_qubits=2, qubit_coords={})
dataclasses.replace(info, num_qubits=3)
dataclasses.asdict(info)
dataclasses.astuple(SimulationOptions(shots=2))
dataclasses.fields(MeasurementResult(0, True, 1))
match MeasurementResult(0, True, 1):
    case MeasurementResult(a, b, c):
        print(a, b, c)


@dataclasses.dataclass
class Info(StimInfo):
    extra: int = 0


@dataclasses.dataclass
class Result(MeasurementResult):
    extra: int = 0


Info(num_qubits=1, extra=2)
Result(0, True, 1, extra=2)
'''


# Each line must be an error. A name that the checker sees as Any would leave its line without one.
_FROM_THE_PACKAGE = '''
import sdim
from sdim import Circuit, Program, read_circuit

wrong: str = Circuit(1, 2).num_qudits
also_wrong: str = read_circuit
and_wrong: str = Program(Circuit(1, 2))
package: str = sdim.circuit.Circuit(1, 2)
'''


def _command(checker: str) -> list[str]:
    if importlib.util.find_spec(checker) is not None:
        return [sys.executable, "-m", checker]
    found = shutil.which(checker)
    if found is None:
        pytest.skip(f"{checker} is not installed")
    return [found]


@pytest.mark.parametrize("checker", ["mypy", "pyright"])
def test_a_type_checker_sees_dataclasses(checker, tmp_path):
    out = _check(checker, _USER, tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr


@pytest.mark.parametrize("checker", ["mypy", "pyright"])
def test_a_type_checker_sees_the_names_of_the_package(checker, tmp_path):
    out = _check(checker, _FROM_THE_PACKAGE, tmp_path)
    found = [line for line in out.stdout.splitlines() if "user.py:" in line and "error" in line]
    numbers = {int(line.split("user.py:")[1].split(":")[0]) for line in found}
    assert numbers == {5, 6, 7, 8}, out.stdout + out.stderr


def _check(checker: str, source: str, tmp_path):
    command = _command(checker)
    (tmp_path / "user.py").write_text(source)
    if checker == "mypy":
        command += ["--no-incremental", "--follow-imports=silent", "user.py"]
        env = dict(os.environ, MYPYPATH=_ROOT)
        if os.path.basename(_ROOT) == "site-packages":      # mypy refuses that in MYPYPATH and finds it itself
            del env["MYPYPATH"]
    else:
        (tmp_path / "pyrightconfig.json").write_text(json.dumps({"extraPaths": [_ROOT]}))
        command += ["user.py"]
        env = None
    return subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=600)
