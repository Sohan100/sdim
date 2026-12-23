"""
Lists every public name, signature, gate, noise channel, file format and command of an installed tool.

Run it with the Python of the environment that holds the tool's wheel:

    venv-stim/bin/python inventory.py stim --out inventory/stim.json
    venv-xtim/bin/python inventory.py xtim --out inventory/xtim.json
    venv-clifft/bin/python inventory.py clifft --out others/clifft.json

Everything comes from the installed wheel: the runtime objects, the type stubs, the command line help
and the strings of the compiled parser. Run it again for a new version.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import inspect
import json
import pkgutil
import re
import subprocess
import sys
from importlib.metadata import distribution
from pathlib import Path

# Dunders that give a class behaviour a user relies on. Each one a class defines is an entry.
OPERATORS = ("__init__", "__add__", "__iadd__", "__mul__", "__rmul__", "__imul__", "__truediv__",
             "__itruediv__", "__neg__", "__pow__", "__ipow__", "__eq__", "__len__", "__getitem__",
             "__setitem__", "__delitem__", "__iter__", "__next__", "__contains__", "__lt__",
             "__str__", "__repr__", "__copy__", "__deepcopy__", "__getstate__", "__call__",
             "__radd__", "__sub__", "__matmul__", "__bool__")


def params_of(node: ast.FunctionDef, skip_first: bool) -> list[str]:
    a = node.args
    positional = a.posonlyargs + a.args
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    out = []
    for arg, default in zip(positional, defaults):
        out.append(arg.arg if default is None else f"{arg.arg}={ast.unparse(default)}")
    if skip_first and out:
        out = out[1:]
    if a.vararg:
        out.append(f"*{a.vararg.arg}")
    for arg, default in zip(a.kwonlyargs, a.kw_defaults):
        out.append(arg.arg if default is None else f"{arg.arg}={ast.unparse(default)}")
    if a.kwarg:
        out.append(f"**{a.kwarg.arg}")
    return out


def runtime_params(obj, skip_first: bool) -> tuple[list[str], str]:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return [], (inspect.getdoc(obj) or "").split("\n")[0][:300]
    params = list(sig.parameters.values())
    if skip_first and params and params[0].name in ("self", "cls"):
        params = params[1:]
    out = []
    for p in params:
        star = {p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "")
        out.append(star + p.name + ("" if p.default is p.empty else f"={p.default!r}"))
    return out, str(sig)


def stub_tree(package) -> dict[str, list]:
    """Qualified name -> the FunctionDef overloads and ClassDefs of the package's .pyi files."""
    found: dict[str, list] = {}

    def walk(body, prefix):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                name = f"{prefix}.{node.name}"
                found.setdefault(name, []).append(node)
                if isinstance(node, ast.ClassDef):
                    walk(node.body, name)

    root = Path(package.__file__).parent
    stub = root / "__init__.pyi"
    if stub.exists():
        walk(ast.parse(stub.read_text()).body, package.__name__)
    return found


def first_sentence(text) -> str:
    """The first paragraph of a docstring or help text, cut after its first sentence."""
    lines = []
    for line in (text or "").strip().splitlines():
        line = line.strip()
        if not line and lines:
            break
        if line and not line.startswith("@signature"):
            lines.append(line)
    paragraph = " ".join(lines)
    return re.split(r"(?<=\.)\s+(?=[A-Z`])", paragraph)[0][:200]


def add(items: dict, ident: str, kind: str, signature: str = "", params=(), doc: str = ""):
    old = items.get(ident)
    if old is None:
        items[ident] = {"id": ident, "kind": kind, "signature": signature, "params": list(params),
                        "doc": first_sentence(doc)}
    else:
        old["doc"] = old["doc"] or first_sentence(doc)
        old["params"] += [p for p in params if p not in old["params"]]
        if signature and signature not in old["signature"]:
            old["signature"] += " | " + signature


def add_callable(items, ident, kind, obj, stubs, is_method):
    defs = [d for d in stubs.get(ident, []) if isinstance(d, ast.FunctionDef)]
    if defs:
        for d in defs:
            static = any(getattr(x, "id", "") == "staticmethod" for x in d.decorator_list)
            params = params_of(d, is_method and not static)
            returns = f" -> {ast.unparse(d.returns)}" if d.returns else ""
            add(items, ident, kind, f"({', '.join(params)}){returns}", params, ast.get_docstring(d))
    else:
        params, sig = runtime_params(obj, is_method)
        add(items, ident, kind, sig, params, inspect.getdoc(obj))


def add_class(items, ident, cls, stubs, package_name):
    add(items, ident, "class", doc=inspect.getdoc(cls))
    for name in sorted(vars(cls)):
        if name.startswith("_") and name not in OPERATORS:
            continue
        raw = vars(cls)[name]
        member = f"{ident}.{name}"
        if name in OPERATORS:
            # Only what the class defines itself, not what object or a base class gives it.
            if member in stubs or not stubs:
                if callable(raw) and getattr(object, name, None) is not raw:
                    if issubclass(cls, BaseException) and name in ("__init__", "__str__", "__repr__"):
                        continue
                    add_callable(items, member, "operator", raw, stubs, True)
            continue
        if isinstance(raw, property) or inspect.isgetsetdescriptor(raw) or inspect.ismemberdescriptor(raw):
            defs = stubs.get(member, [])
            add(items, member, "property", doc=ast.get_docstring(defs[0]) if defs else inspect.getdoc(raw))
        elif isinstance(raw, (staticmethod, classmethod)):
            add_callable(items, member, "method", getattr(cls, name), stubs, False)
        elif callable(raw):
            add_callable(items, member, "method", raw, stubs, True)
        elif not callable(raw):
            add(items, member, "attribute", type(raw).__name__)
    for name in getattr(cls, "__dataclass_fields__", {}):
        if not name.startswith("_"):
            add(items, f"{ident}.{name}", "property")
    for name in getattr(cls, "__slots__", ()) or ():
        if not name.startswith("_"):
            add(items, f"{ident}.{name}", "property")


def python_api(items: dict, root_name: str):
    """Public names of the package and of its public submodules, each once, at its shortest path."""
    root = importlib.import_module(root_name)
    stubs = stub_tree(root)
    modules = [root_name]
    for info in pkgutil.walk_packages(root.__path__, root_name + "."):
        if not any(part.startswith("_") for part in info.name.split(".")[1:]):
            modules.append(info.name)
    seen: set[int] = set()
    skipped = []
    for module_name in modules:
        try:
            module = importlib.import_module(module_name)
        except Exception as error:  # an optional part, such as a GPU backend without its driver
            skipped.append(f"{module_name}: {type(error).__name__}: {error}")
            continue
        exported = getattr(module, "__all__", None)
        names = exported or [n for n in dir(module) if not n.startswith("_")]
        for name in names:
            if name.startswith("_"):
                continue
            obj = getattr(module, name)
            if inspect.ismodule(obj) or id(obj) in seen:
                continue
            owner = getattr(obj, "__module__", None) or module_name
            if exported is None and not (owner == module_name or (module_name == root_name
                                         and owner.startswith(root_name))):
                continue
            if not (inspect.isclass(obj) or callable(obj)):
                if exported is None:
                    continue
                add(items, f"{module_name}.{name}", "constant", type(obj).__name__, doc=f"Constant {obj!r}"[:120])
                continue
            seen.add(id(obj))
            ident = f"{module_name}.{name}"
            if inspect.isclass(obj):
                add_class(items, ident, obj, stubs, root_name)
            else:
                add_callable(items, ident, "function", obj, stubs, False)
    return skipped


def stim_gates(items):
    import stim
    for name, data in stim.gate_data().items():
        kind = "noise" if data.is_noisy_gate and not data.produces_measurements else "gate"
        flags = [f for f in ("is_unitary", "is_reset", "produces_measurements", "is_noisy_gate",
                             "takes_measurement_record_targets", "takes_pauli_targets",
                             "is_single_qubit_gate", "is_two_qubit_gate")
                 if getattr(data, f, False)]
        add(items, f"stim-gate.{name}", kind,
            f"aliases={sorted(data.aliases)} args={list(data.num_parens_arguments_range)}", flags,
            _help_section(name, "DESCRIPTION"))


def _help(*args) -> str:
    exe = str(Path(sys.prefix) / "bin" / "stim")
    return subprocess.run([exe, "help", *args], capture_output=True, text=True).stdout


def _help_section(topic: str, heading: str) -> str:
    """The text of a section of `stim help <topic>`, or its first text after the headings."""
    text = _help(topic)
    found = re.search(rf"^{heading}$\n(.*?)(?=^\S|\Z)", text, re.M | re.S)
    if found:
        return found.group(1)
    body = [line for line in text.splitlines() if line.strip() and not line.startswith(("#", "Name", "Alias"))]
    return "\n".join(body[:4])


def target_kinds(items, root):
    for name, text in [("inverted-result", "M !0"), ("pauli-product", "MPP X0*Z1"),
                       ("record-target", "M 0\nCX rec[-1] 1"), ("sweep-target", "CX sweep[0] 0"),
                       ("inverted-pauli-product", "MPP !X0*Z1"), ("noisy-result", "M(0.1) 0"),
                       ("tag", "H[mytag] 0"), ("repeat-block", "REPEAT 2 {\n H 0\n}"),
                       ("coordinates", "M 0\nDETECTOR(1,2) rec[-1]\nSHIFT_COORDS(0,1)"),
                       ("pauli-observable", "OBSERVABLE_INCLUDE(0) X0"),
                       ("separator-in-correlated-error", "E(0.1) X0 Y1")]:
        add(items, f"{root}-syntax.{name}", "syntax", text, doc=f"Circuit text such as: {' '.join(text.split())}")


def stim_cli(items):
    exe = str(Path(sys.prefix) / "bin" / "stim")

    def run(*args):
        return subprocess.run([exe, *args], capture_output=True, text=True).stdout

    commands = re.findall(r"^\s+stim (\w+)\s+#", run("help", "commands"), re.M)
    for command in dict.fromkeys(commands):
        text = run("help", command)
        add(items, f"stim-command.{command}", "command", doc=_help_section(command, "DESCRIPTION"))
        # The command's own flags: its synopsis and option headings. Examples name other commands' flags.
        synopsis = re.search(r"^SYNOPSIS$(.*?)^DESCRIPTION$", text, re.M | re.S)
        flags = re.findall(r"(?<![\w-])--[a-z_0-9]+", synopsis.group(1) if synopsis else "")
        flags += re.findall(r"^ {4}(--[a-z_0-9]+)$", text, re.M)
        for flag in dict.fromkeys(flags):
            about = re.search(rf"^ {{4}}{flag}\n((?: {{8}}.*\n|\s*\n)+)", text, re.M)
            add(items, f"stim-command.{command}.{flag}", "option", doc=about.group(1) if about else "")
    formats = run("help", "formats").split("# Index", 1)[1].split("\n\n")[0]
    for name in re.findall(r"^\s*([0-9a-z]+)\s*$", formats, re.M):
        add(items, f"stim-format.{name}", "format", doc=f"Shot data format {name}")
    for name in ("circuit-text(.stim)", "detector-error-model-text(.dem)"):
        add(items, f"stim-format.{name}", "format", doc=f"Text format: {name}")
    for name in ("error", "detector", "logical_observable", "shift_detectors", "repeat", "separator"):
        add(items, f"stim-dem-instruction.{name}", "format", doc=f"Error model text instruction {name}")


def stim_choices(items):
    """String values that an argument takes, read from the signatures."""
    import stim
    doc = stim.Circuit.diagram.__doc__
    for name in dict.fromkeys(re.findall(r'"((?:timeline|detslice|matchgraph|timeslice|interactive)[\w-]*)"', doc)):
        about = re.search(rf'^ +"{name}"[^:]*: (.*(?:\n {{12}}.*)*)', doc, re.M)
        add(items, f"stim-diagram.{name}", "option", doc=about.group(1) if about else f"Diagram type {name}")
    for task in _generated_tasks():
        add(items, f"stim-generated.{task}", "option", doc=f"Generated example circuit {task}")


def _generated_tasks():
    import stim
    tasks = []
    for code, names in [("repetition_code", ["memory"]),
                        ("surface_code", ["rotated_memory_x", "rotated_memory_z",
                                          "unrotated_memory_x", "unrotated_memory_z"]),
                        ("color_code", ["memory_xyz"])]:
        for name in names:
            stim.Circuit.generated(f"{code}:{name}", distance=3, rounds=2)
            tasks.append(f"{code}:{name}")
    return tasks


# The wheel has no help text for the instructions that Stim lacks, so they are described here.
XTIM_GATES = {
    "T": "The T gate", "T_DAG": "Inverse of the T gate", "CS": "Controlled S", "CS_DAG": "Inverse of controlled S",
    "CCZ": "Doubly controlled Z", "CH": "Controlled Hadamard", "TPP": "T rotation about a Pauli product",
    "TPP_DAG": "Inverse of TPP", "IF": "Block that runs when a named decision bit is set",
    "DECISION": "Names a record as a decision bit", "INPUT_BITS": "Names the classical inputs of a segment",
    "INPUT_QUBITS": "Names the input qubits of a segment", "OUTPUT_QUBITS": "Names the output qubits",
    "PAULI_EXPECTATION": "Expectation value of a Pauli product",
}


def xtim_gates(items):
    """Every upper-case word of the compiled parser that the parser accepts as an instruction."""
    import xtim
    binary = next(Path(xtim.__file__).parent.glob("_xtim*.so")).read_bytes()
    words = {w.decode() for w in re.findall(rb"[A-Z][A-Z0-9_]*", binary) if len(w) < 40}
    try:  # Stim's names are candidates too: xtim states that it reads Stim's language.
        words |= set(json.loads(Path(__file__).with_name("stim_gate_names.json").read_text()))
    except FileNotFoundError:
        pass
    stim_docs = json.loads(Path(__file__).with_name("stim_gate_names.json").with_name("inventory").joinpath(
        "stim.json").read_text())["items"]
    stim_docs = {name: item["doc"] for item in stim_docs if item["id"].startswith("stim-gate.")
                 for name in (item["id"][10:], *ast.literal_eval(item["signature"].split("aliases=")[1].split(" args")[0]))}
    for word in sorted(words):
        message = _error(xtim, f"{word} 0")
        if "unknown instruction" not in message:
            add(items, f"xtim-gate.{word}", "gate", message.split("\n")[0][:200],
                doc=XTIM_GATES.get(word) or stim_docs.get(word, ""))


def _error(xtim, text):
    try:
        xtim.Circuit(text)
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return ""


def xtim_cli(items):
    def run(*args):
        return subprocess.run([sys.executable, "-m", "xtim", *args], capture_output=True, text=True).stdout

    commands = re.search(r"\{([\w,]+)\}", run("--help")).group(1).split(",")
    for command in commands:
        text = run(command, "--help")
        about = re.search(rf"^\s+{command}\s+(.*)$", run("--help"), re.M)
        add(items, f"xtim-command.{command}", "command", doc=about.group(1) if about else "")
        for flag in dict.fromkeys(re.findall(r"(?<![\w-])--[A-Za-z_0-9-]+", text)):
            if flag != "--help":
                about = re.search(rf"^\s+{flag}(?:[ =][^\s]+)?\s{{2,}}(.*(?:\n {{20,}}\S.*)*)", text, re.M)
                about = about or re.search(rf"^\s+{flag}\b.*\n((?: {{20,}}\S.*\n)+)", text, re.M)
                add(items, f"xtim-command.{command}.{flag}", "option", doc=about.group(1) if about else "")
        for choices in re.findall(r"--out_format \{([\w,]+)\}", text):
            for choice in choices.split(","):
                add(items, f"xtim-format.{choice}", "format", doc=f"Shot data format {choice}")
    add(items, "xtim-format.circuit-text(extended Stim)", "format", doc="Circuit text, Stim's with more instructions")
    add(items, "xtim-format.xdem", "format", doc="Extended detector error model file")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=("stim", "xtim", "pymatching", "quickqudits", "clifft", "tsim", "lagsim"),
                        help="the import name; for tools other than Stim and xtim, only the Python names are listed")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    items: dict = {}
    skipped = python_api(items, args.tool)
    out = Path(args.out)
    if args.tool == "stim":
        stim_gates(items)
        target_kinds(items, "stim")
        stim_cli(items)
        stim_choices(items)
        import stim
        names = sorted({n for d in stim.gate_data().values() for n in (d.name, *d.aliases)})
        Path(__file__).with_name("stim_gate_names.json").write_text(json.dumps(names) + "\n")
    elif args.tool == "xtim":
        xtim_gates(items)
        xtim_cli(items)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"tool": args.tool, "version": distribution({"tsim": "bloqade-tsim"}.get(args.tool, args.tool)).version,
              "python": sys.version.split()[0], "skipped_modules": skipped,
              "items": sorted(items.values(), key=lambda item: item["id"])}
    out.write_text(json.dumps(result, indent=1) + "\n")
    kinds: dict = {}
    for item in items.values():
        kinds[item["kind"]] = kinds.get(item["kind"], 0) + 1
    print(args.tool, result["version"], len(items), kinds, "skipped:", skipped)


if __name__ == "__main__":
    main()
