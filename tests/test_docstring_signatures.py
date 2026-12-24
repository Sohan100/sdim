"""
The `Args` sections of the public docstrings of sdim and shepherd name the arguments their
functions take, and the defaults they state are the ones in the signature.

A docstring without an `Args` section is not checked. Names that start with an underscore are
left out, as modules, functions and arguments.
"""
import importlib
import inspect
import pkgutil
import re

import pytest

_PACKAGES = ["sdim", "shepherd"]
_SECTION = re.compile(r"^(Args|Arguments|Keyword Args|Optional parameters|Attributes|Returns|Raises|Yields|Notes?|Examples?)\s*:\s*$")
_ENTRY = r"(\*{0,2}[A-Za-z_]\w*(?:\s*(?:,|/|and)\s*\*{0,2}[A-Za-z_]\w*)*)\s*(\([^:]*\))?\s*:(.*)$"
_DEFAULT = re.compile(
    r"(?:[Dd]efaults? (?:to|is)|\([Dd]efault:?|[Dd]efault:)\s+[`']{0,2}"
    r"(True|False|None|-?\d[\d_]*(?:\.\d+)?(?:e-?\d+)?)(?![\d*^])")


def _public_objects(package):
    modules = [importlib.import_module(package)]
    for info in pkgutil.walk_packages(modules[0].__path__, package + "."):
        if any(part.startswith("_") for part in info.name.split(".")):
            continue
        try:
            modules.append(importlib.import_module(info.name))
        except ImportError:  # an optional package is missing
            pass
    found = {}
    for module in modules:
        for name in set(dir(module)) | set(getattr(module, "__all__", ())):
            if name.startswith("_"):
                continue
            obj = getattr(module, name)
            if not str(getattr(obj, "__module__", "")).startswith(tuple(_PACKAGES)):
                continue
            full = f"{module.__name__}.{name}"
            if inspect.isclass(obj):
                found.setdefault(obj, full)
                for member_name, member in vars(obj).items():
                    if isinstance(member, (staticmethod, classmethod)):
                        member = member.__func__
                    if not member_name.startswith("_") and inspect.isfunction(member):
                        found.setdefault(member, f"{full}.{member_name}")
            elif callable(obj):
                found.setdefault(getattr(obj, "py_func", obj), full)
    return found


def _argument_entries(doc):
    """The entries of the Args sections: name -> the text of its entry."""
    sections, current = [], None
    for line in doc.split("\n"):
        header = _SECTION.match(line)
        if header:
            current = None
            if header.group(1) in ("Args", "Arguments", "Keyword Args", "Optional parameters"):
                current = []
                sections.append(current)
        elif current is not None:
            if line.strip() and not line.startswith(" "):
                current = None
            else:
                current.append(line)
    entries = {}
    for lines in sections:
        indent = min((len(x) - len(x.lstrip()) for x in lines if x.strip()), default=0)
        names = []
        for line in lines:
            entry = re.match(" " * indent + _ENTRY, line)
            if entry:
                names = [x.strip("*") for x in re.split(r"\s*(?:,|/|and)\s*", entry.group(1))]
                for name in names:
                    entries[name] = (entry.group(2) or "") + entry.group(3)
            else:
                for name in names:
                    entries[name] += " " + line.strip()
    return entries


def _differences(obj):
    doc = inspect.getdoc(obj) or ""
    if inspect.isclass(obj) and "__init__" in vars(obj) and vars(obj)["__init__"].__doc__:
        doc += "\n\n" + inspect.cleandoc(vars(obj)["__init__"].__doc__)
    entries = _argument_entries(doc)
    if not entries:
        return []
    try:
        parameters = inspect.signature(obj).parameters
    except (TypeError, ValueError):
        return []
    parameters = {k: v for k, v in parameters.items() if k not in ("self", "cls") and not k.startswith("_")}
    keywords = {k for k, v in parameters.items() if v.kind == v.VAR_KEYWORD}
    unknown = [a for a in entries if a not in parameters and not a.startswith("_")]
    differences = [] if keywords else [f"{a}: not an argument" for a in unknown]
    for name in parameters:
        # **kwargs may be described by the keywords it takes.
        if name not in entries and not (name in keywords and unknown):
            differences.append(f"{name}: not described")
    for name, text in entries.items():
        if name not in parameters or parameters[name].default is inspect.Parameter.empty:
            continue
        default = parameters[name].default
        for said in _DEFAULT.findall(text):
            value = {"True": True, "False": False, "None": None}.get(said, said)
            if isinstance(value, str):
                value = float(said) if "." in said or "e" in said else int(said)
            # A None default may stand for a value the text names.
            if default is not None and value != default:
                differences.append(f"{name}: the text says {said}, the default is {default!r}")
    return differences


@pytest.mark.parametrize("package", _PACKAGES)
def test_args_sections_match_the_signatures(package):
    pytest.importorskip(package)
    wrong = {name: found for obj, name in _public_objects(package).items() if (found := _differences(obj))}
    assert not wrong, "\n".join(f"{name}: {'; '.join(found)}" for name, found in sorted(wrong.items()))
