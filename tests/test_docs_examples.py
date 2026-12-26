"""
The examples of the guide pages and of the docstrings run, and give what the text says.

The ```python blocks of a page, or of one docstring, run in order in one namespace, as a reader
would paste them, in an empty directory. Two things are checked against the text:

- a ```plaintext block that follows a ```python block is what that block prints;
- a comment `print(...)  # text` whose text starts like a value (a digit, a bracket, a minus
  sign, True or False) starts with a line that the block prints, in order.

A block that needs an optional package has the line `<!-- needs: name -->` right before its
fence, which the rendered page does not show. It is skipped when the package is missing.

docs/t-gates.md has its own test, tests/test_readme_magic.py.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import inspect
import io
import json
import re
import shlex
import textwrap
from pathlib import Path

import pytest

import sdim

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["README.md", "docs/dem.md", "docs/noise.md", "docs/phase-space.md", "docs/shepherd.md",
         "docs/proposed-analysis-names.md", "docs/stim-circuits.md"]
# Pages with no python block. A new block in one of them fails test_every_page_with_python_is_run.
OTHER_PAGES = ["shepherd/README.md", "docs/installation.md", "docs/shot-files.md",
               "docs/xtim-features.md", "docs/proposed-sweep-interface.md"]
SOURCES = [Path(sdim.__file__).parent, ROOT / "shepherd" / "src" / "shepherd"]
_FENCE = re.compile(r"^(?:[ \t]*<!-- needs: ([\w, ]+) -->\n)?([ \t]*)```(\w*)\n(.*?)^[ \t]*```",
                    re.S | re.M)


def fences(text):
    """(needed packages, language, code) of each fenced block."""
    return [([p.strip() for p in needs.split(",")] if needs else [], language,
             textwrap.dedent(code)) for needs, _, language, code in _FENCE.findall(text)]


def run_blocks(blocks, name, namespace=None):
    """Run the python blocks in one namespace and check what they print."""
    namespace = {"__name__": "__main__"} if namespace is None else namespace
    skipped, printed = [], None
    for i, (needs, language, code) in enumerate(blocks):
        if language == "plaintext" and printed is not None:
            assert printed.rstrip("\n") == code.rstrip("\n"), f"{name}, block {i}: other output than the text"
        printed = None
        if language != "python":
            continue
        missing = [p for p in needs if importlib.util.find_spec(p) is None]
        if missing:
            skipped.append(f"block {i} needs {', '.join(missing)}")
            continue
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, f"<{name} block {i}>", "exec"), namespace)
        printed = out.getvalue()
        lines = iter(printed.splitlines())
        for comment in re.findall(r"^print\(.*\)\s+# ((?:[-\d\[{(]|True\b|False\b).*)$", code,
                                  flags=re.M):
            assert any(comment == line or comment.startswith((line + ":", line + ","))
                       for line in lines if line), f"{name}, block {i}: nothing prints {comment!r}"
    if skipped:
        pytest.skip(f"{name}: {'; '.join(skipped)} (the other blocks ran)")
    return namespace


@pytest.mark.parametrize("page", PAGES)
def test_page_examples(page, tmp_path, monkeypatch):
    if page == "docs/shepherd.md" or page == "README.md":
        pytest.importorskip("shepherd.task")
    monkeypatch.chdir(tmp_path)
    blocks = fences((ROOT / page).read_text(encoding="utf-8"))
    assert any(language == "python" for _, language, _ in blocks)
    run_blocks(blocks, page)


def test_every_page_with_python_is_run():
    found = sorted([p.relative_to(ROOT).as_posix() for p in ROOT.glob("docs/*.md")]
                   + ["README.md", "shepherd/README.md"])
    assert found == sorted(PAGES + OTHER_PAGES + ["docs/t-gates.md"])
    for page in OTHER_PAGES:
        languages = [lang for _, lang, _ in fences((ROOT / page).read_text(encoding="utf-8"))]
        assert "python" not in languages, f"add {page} to PAGES"


# Docstrings --------------------------------------------------------------------------------------

def _docstrings():
    """(name, docstring) of every module, class and function of sdim and shepherd."""
    for root in SOURCES:
        for path in sorted(root.rglob("*.py")):
            module = f"{root.name}/{path.relative_to(root).as_posix()}"
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                                     ast.AsyncFunctionDef)):
                    doc = ast.get_docstring(node, clean=False)
                    if doc:
                        name = getattr(node, "name", None)
                        yield module + (f":{name}" if name else ""), inspect.cleandoc(doc)


DOCSTRINGS = dict(_docstrings())
FENCED = [name for name, doc in DOCSTRINGS.items()
          if any(lang == "python" for _, lang, _ in fences(doc))]

_MAGIC_CIRCUIT = """
from sdim import Circuit
circuit = Circuit(2, 3)
circuit.add_gate("H", [0, 1])
circuit.add_gate("T", 0)
circuit.add_gate("N1", 0, prob=0.01)
circuit.add_gate("T_INV", 0)
circuit.add_gate("CNOT", 1, 0)
circuit.add_gate("T", 0)
circuit.add_gate("M_X", 1)
circuit.add_gate("T_INV", 0)
circuit.add_gate("M_X", 0)
circuit.add_gate("DETECTOR", expr="rec[0]")
circuit.add_gate("DETECTOR", expr="rec[1]")
"""
# What a docstring's example takes as given.
SETUP = {"sdim/magic.py:exact_correction": _MAGIC_CIRCUIT}


@pytest.mark.parametrize("name", FENCED)
def test_docstring_examples(name, tmp_path, monkeypatch):
    if name in ("sdim/magic.py",):
        pytest.importorskip("shepherd.decoders.union_find")
    monkeypatch.chdir(tmp_path)
    namespace = {"__name__": "__main__"}
    exec(SETUP.get(name, ""), namespace)
    run_blocks(fences(DOCSTRINGS[name]), name, namespace)


def indented_example(name):
    """The indented blocks of a docstring that has its example without a fence."""
    blocks, block = [], []
    for line in DOCSTRINGS[name].split("\n") + ["end"]:
        if line.startswith("    ") or (block and not line.strip()):
            block.append(line)
        elif block:
            blocks.append(textwrap.dedent("\n".join(block)))
            block = []
    found = [b for b in blocks if re.search(r"^(from|import) \w|^\w[\w, ]* = [\w.]+\(", b, re.M)]
    assert len(found) == 1, name
    return found[0]


def test_building_example():
    from sdim import Circuit
    namespace = {"Circuit": Circuit}
    exec(indented_example("sdim/circuit.py:building"), namespace)
    assert len(namespace["circuit"].operations) == 2000


def test_dem_class_example():
    from sdim.dem import DetectorErrorModel, ErrorMechanism
    dem = DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.1, [{0: 1}], "flip")])
    namespace = {"dem": dem}
    exec(indented_example("sdim/dem.py:DetectorErrorModel"), namespace)
    assert namespace["detectors"].shape == (256, 1)


def test_solve_example():
    import doctest

    from sdim.diophantine import solve
    test = doctest.DocTestParser().get_doctest(inspect.cleandoc(solve.__doc__), {}, "solve", None, 0)
    assert test.examples

    class Checker(doctest.OutputChecker):
        """NumPy 1 on Windows prints the type of int64 arrays, since its default there is int32."""
        def check_output(self, want, got, optionflags):
            return super().check_output(want, got.replace(", dtype=int64", ""), optionflags)

    runner = doctest.DocTestRunner(Checker(), optionflags=doctest.NORMALIZE_WHITESPACE)
    runner.run(test)
    assert runner.failures == 0


def test_shepherd_docstring_examples(tmp_path, monkeypatch):
    pytest.importorskip("shepherd.task")
    from sdim import Circuit
    from shepherd.codes.css import surface_code
    from shepherd.study import Study
    monkeypatch.chdir(tmp_path)

    namespace = {}
    exec(indented_example("shepherd/__init__.py"), namespace)
    exec(indented_example("shepherd/benchmarking/ler.py"), {"code": surface_code(3, 3)})

    # The study of the docstring at a small budget, in this process.
    code = indented_example("shepherd/study.py")
    code = code.replace("num_workers=8", "num_workers=0").replace("(5, 7, 9)", "(3,)")
    code = code.replace("max_shots=100_000", "max_shots=512")
    exec(code, {})
    assert (tmp_path / "results" / "surface_cc.jsonl").exists()

    if importlib.util.find_spec("matplotlib") is not None:
        exec(indented_example("shepherd/analysis.py"), {})
        assert list((tmp_path / "plots").rglob("*.png"))

    circuit = Circuit(1, 3)
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.1)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[0]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[0]")
    from shepherd.task import Task
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(indented_example("shepherd/debug.py"), {"task": Task(circuit, "none")})
    assert out.getvalue()
    assert Study


# Shell commands and data ---------------------------------------------------------------------------

def shell_commands(page):
    """The command lines of a page's ```bash blocks, without comments."""
    lines = []
    for _, language, code in fences((ROOT / page).read_text(encoding="utf-8")):
        if language == "bash":
            lines += [shlex.split(line, comments=True) for line in code.splitlines()]
    return [line for line in lines if line]


def test_shepherd_commands(tmp_path, monkeypatch):
    """Each `shepherd` line of the two READMEs runs, with a budget of 256 shots per task."""
    pytest.importorskip("shepherd.task")
    from shepherd.__main__ import main
    monkeypatch.chdir(tmp_path)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    study = [code for _, lang, code in fences(readme) if code.startswith("# mystudy.py")]
    assert len(study) == 1
    (tmp_path / "mystudy.py").write_text(study[0], encoding="utf-8")
    commands = [c[1:] for page in ("README.md", "shepherd/README.md")
                for c in shell_commands(page) if c[0] == "shepherd"]
    assert len(commands) >= 7
    have_plot = importlib.util.find_spec("matplotlib") is not None
    for args in commands:
        if args[0] == "plot" and not have_plot:
            continue
        if args[0] == "run" and "--dry-run" not in args:
            budget = ["--workers", "0", "--max-shots", "256"]
            where = [] if args[1].startswith("mystudy") else ["--where", "n=13", "--where", "q=3"]
            args = args + budget + where
        with contextlib.redirect_stdout(io.StringIO()):
            main(args)


def test_command_line_of_sdim(tmp_path, monkeypatch):
    """The two commands of `python -m sdim`, as its docstring writes them."""
    from sdim.__main__ import main
    monkeypatch.chdir(tmp_path)
    (tmp_path / "c.chp").write_text("#\nd 3\nM 0\nDETECTOR expr=\"rec[-1]\"\n", encoding="utf-8")
    assert main(["detect", "--in", "c.chp", "--shots", "3", "--seed", "1", "--out", "d.txt"]) in (0, None)
    assert main(["analyze_errors", "--in", "c.chp", "--out", "model.qdem"]) in (0, None)


def test_noise_model_json_of_the_shepherd_page():
    pytest.importorskip("shepherd.noise_model")
    from shepherd.noise_model import NoiseModel
    text = (ROOT / "docs" / "shepherd.md").read_text(encoding="utf-8")
    (entries,) = [code for _, lang, code in fences(text) if lang == "json"]
    NoiseModel.from_dict({"name": "page", "dimension": 3, "gates": json.loads("{" + entries + "}")})
