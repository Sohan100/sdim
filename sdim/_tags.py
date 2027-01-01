"""
Tags, the words in `X[my-tag] 0` of Stim's text. Internal for now.

A tag is the reserved word `tag` in an instruction's params, on instructions that have one only. It does
nothing in a simulator. `from_stim` puts the tag of a line on every instruction the line becomes, and
`to_stim` writes it back. Nothing is on while `sdim.gatedata._TAGS` is False.

Three things have no place for a tag. A REPEAT block is unrolled, so a tag on it is refused. All lines of one
OBSERVABLE_INCLUDE index, and all lines of an ELSE_CORRELATED_ERROR chain, become one instruction, so they
need one tag. QUBIT_COORDS and SHIFT_COORDS are no instructions of an sdim circuit, and their tags are lost.

`TaggedModel` is an error model whose mechanisms keep the tag of the noise they come from. Mechanisms with
different tags are never merged. It also holds the tags of detectors and observables. It reads and writes
its own text, and at q = 2 Stim's (`from_stim`, `to_stim`). A model from `DetectorErrorModel.from_circuit`
merges as always and has no tags.
"""
from __future__ import annotations

import re
from typing import NamedTuple

from .pauli_channel import _LazyPattern

_TAGGED = _LazyPattern(globals(), "_TAGGED", r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\[([^\]\r\n]*)\](?=[\s(#{]|$)", re.MULTILINE)
_ESCAPES = {"n": "\n", "r": "\r", "B": "\\", "C": "]"}


def _unescaped(text: str) -> str:
    def one(match):
        if match[1] not in _ESCAPES:
            raise ValueError(f"the tag {text!r} has a backslash that is no escape; write \\n, \\r, \\B or \\C")
        return _ESCAPES[match[1]]

    return re.sub(r"\\(.?)", one, text)


def escaped(tag: str) -> str:
    return tag.replace("\\", "\\B").replace("]", "\\C").replace("\n", "\\n").replace("\r", "\\r")


def split_tags(text: str) -> tuple:
    """
    Stim text without its tags, line by line as it was, and {line number: tag}.

    Raises:
        ValueError: For a tag on REPEAT, an unknown escape, and a tag that makes its gate another one,
            such as T on S.
    """
    from .stim_io import _without_tag

    lines, tags = text.splitlines(), {}
    for at, line in enumerate(lines):
        match = _TAGGED.match(line) if "[" in line else None
        if match is None:
            continue
        lines[at] = _without_tag(line, at + 1)      # with its checks
        tag = _unescaped(match[3])
        if tag and match[2].upper() == "REPEAT":
            raise ValueError(f"line {at + 1}: a tag on REPEAT is refused, since from_stim unrolls the block")
        if tag:
            tags[at + 1] = tag
    return "\n".join(lines), tags


def has_tags(circuit) -> bool:
    """Whether an instruction of the circuit has a tag, from its rows where the instructions have not been made."""
    from .circuit import _open_store

    store = _open_store(circuit)
    if store is not None:
        store = store.folded_store()
        if not store.odd:
            return (any("tag" in head[4] for head in store.heads)
                    or any(type(value) is dict and "tag" in value for value in store.params))
    return any("tag" in (op.params or ()) for op in circuit.operations)


def with_tags(lines: list, tags: list) -> str:
    """Stim text from lines without tags and the tag of each line, or None."""
    return "\n".join(line if tag is None else re.sub(r"^\w+", lambda m, tag=tag: f"{m[0]}[{escaped(tag)}]", line)
                     for line, tag in zip(lines, tags))


def stim_error_model_text(circuit, detector_coordinates=None) -> str:
    """
    The text that `analyze_errors` writes at q = 2 for a circuit without T gates, with its tags. The errors of
    each tag come from the same splitting of its noise into independent errors, so a Pauli channel that splits
    exactly does so here too. Errors of different tags are not merged.

    Raises:
        ValueError: As `sdim.magic.detector_error_model_text`.
    """
    from .circuit import Circuit
    from .magic import detector_error_model_text

    def text(c):
        return detector_error_model_text(c, detector_coordinates=detector_coordinates, format="stim").splitlines()

    noise = ("N1", "N2")
    operations = circuit.operations
    lines = text(circuit)
    tags = dict.fromkeys(op.tag for op in operations if op.name in noise)
    if any(tags):
        errors = []
        for tag in tags:
            part = Circuit(circuit.num_qudits, circuit.dimension)
            part.operations = [op for op in operations if op.name not in noise or op.tag == tag]
            errors += [f"error{_bracket(tag)}{line[5:]}" for line in text(part) if line.startswith("error(")]
        lines = errors + [line for line in lines if not line.startswith("error(")]
    for word, letter, name in (("detector", "D", "DETECTOR"), ("logical_observable", "L", "LOGICAL_OBSERVABLE")):
        found = {}
        for place, op in enumerate(op for op in operations if op.name == name):
            if op.tag:
                found[(op.params or {}).get("index", place)] = op.tag
        for index, tag in found.items():
            own = re.compile(rf"{word}(\([^)]*\))? {letter}{index}")
            at = next((i for i, line in enumerate(lines) if own.fullmatch(line)), None)
            if at is None:
                lines.append(f"{word}{_bracket(tag)} {letter}{index}")
            else:
                lines[at] = f"{word}{_bracket(tag)}{lines[at][len(word):]}"
    return "".join(line + "\n" for line in lines)


class TaggedModel(NamedTuple):
    """
    An error model with tags: {tag or None: DetectorErrorModel}, in the order of the circuit. The models have
    the same detectors and observables, and the error model of the circuit is all of their mechanisms together.
    detector_tags and observable_tags are {index: tag}, or None for none.
    """
    parts: dict
    detector_tags: dict | None = None
    observable_tags: dict | None = None

    @classmethod
    def from_circuit(cls, circuit, merge: bool = True) -> TaggedModel:
        """As `DetectorErrorModel.from_circuit`, merging mechanisms of one tag only."""
        from .circuit import operations_of
        from .dem import DetectorErrorModel

        whole = DetectorErrorModel.from_circuit(circuit, merge=False, check_dimension_prime=False)
        # A source names its gate by its place among the instructions without I.
        gates = [op for op in operations_of(circuit) if op.gate_id]
        detector_tags, observable_tags, detectors, observables = {}, {}, 0, 0
        for op in gates:
            params = op.params or {}
            if op.name == "DETECTOR":
                if params.get("tag"):
                    detector_tags[detectors] = params["tag"]
                detectors += 1
            elif op.name == "LOGICAL_OBSERVABLE":
                if params.get("tag"):
                    observable_tags[params.get("index", observables)] = params["tag"]
                observables += 1
        groups = {}
        for mechanism in whole.mechanisms:
            place = int(re.search(r"@(\d+):", mechanism.source)[1])
            groups.setdefault((gates[place].params or {}).get("tag"), []).append(mechanism)
        parts = {tag: _part(whole, mechanisms) for tag, mechanisms in (groups or {None: []}).items()}
        if merge:
            for part in parts.values():
                part.merge_lines()
        return cls(parts, detector_tags or None, observable_tags or None)

    @classmethod
    def from_stim(cls, text: str) -> TaggedModel:
        """
        Reads Stim's .dem text, tags included. repeat and shift_detectors are unrolled, ^ is ignored and
        coordinates are dropped. Mechanisms are not merged.

        Raises:
            ValueError: If the text is not an error model, or has an error with a probability above 1/2,
                which needs a constant flip that a model does not hold.
        """
        from ._dem_files import read_model

        read = read_model(text)
        if read.model.dimension != 2 or read.invert.any():
            raise ValueError("from_stim takes Stim's text with every error probability at most 1/2.")
        groups = {}
        for tag, mechanism in zip(read.tags, read.model.mechanisms, strict=True):
            groups.setdefault(tag or None, []).append(mechanism)
        return cls({tag: _part(read.model, m) for tag, m in (groups or {None: []}).items()},
                   read.detector_tags or None, read.observable_tags or None)

    def to_stim(self) -> str:
        """
        Stim's .dem text at q = 2, tags included. Every mechanism becomes its independent lines. Detectors
        and observables that have a tag or no error get a line of their own.

        Raises:
            ValueError: If q is not 2.
        """
        first = next(iter(self.parts.values()))
        if first.dimension != 2:
            raise ValueError(f"Stim's text holds qubits, and this model has q = {first.dimension}. Use str(model).")
        nd, lines, used = first.num_detectors, [], set()
        for tag, part in self.parts.items():
            for mechanism in part.to_lines().mechanisms:
                targets = sorted(t for t, v in mechanism.generators[0].items() if v % 2)
                used.update(targets)
                names = "".join(f" D{t}" if t < nd else f" L{t - nd}" for t in targets)
                lines.append(f"error{_bracket(tag)}({mechanism.probability / 2!r}){names}")
        for word, letter, count, offset, tags in (
                ("detector", "D", nd, 0, self.detector_tags or {}),
                ("logical_observable", "L", first.num_observables, nd, self.observable_tags or {})):
            lines += [f"{word}{_bracket(tags.get(i))} {letter}{i}" for i in range(count)
                      if i in tags or i + offset not in used]
        return "".join(line + "\n" for line in lines)

    def without_tags(self):
        """One `DetectorErrorModel` with all mechanisms, not merged across tags."""
        first = next(iter(self.parts.values()))
        return _part(first, [m for part in self.parts.values() for m in part.mechanisms])

    def _label_lines(self, lines: list):
        """Puts the tags of detectors and observables in front of their label lines, adding the lines missing."""
        import json

        missing = []
        for word, letter, tags in (("DETECTOR", "D", self.detector_tags or {}),
                                   ("LOGICAL_OBSERVABLE", "L", self.observable_tags or {})):
            at = {line.split()[1]: i for i, line in enumerate(lines) if line.startswith(word + " ")}
            for index, tag in sorted(tags.items()):
                i = at.get(f"{letter}{index}")
                if i is None:
                    missing.append(f'TAG {json.dumps(tag)} {word} {letter}{index} ""')
                else:
                    lines[i] = f"TAG {json.dumps(tag)} {lines[i]}"
        # Before the tables and the errors.
        end = next((i for i, line in enumerate(lines) if line.startswith(("TABLE", "ERROR"))), len(lines))
        lines[end:end] = missing

    def __str__(self) -> str:
        """The text of `without_tags`, with `TAG "a"` in front of the lines of tag a."""
        import json
        text = str(self.without_tags())
        tags = [tag for tag, part in self.parts.items() for _ in part.mechanisms]
        lines, at = text.split("\n"), 0
        for i, line in enumerate(lines):
            if line.startswith("ERROR"):
                if tags[at] is not None:
                    lines[i] = f"TAG {json.dumps(tags[at])} {line}"
                at += 1
        self._label_lines(lines)
        return "\n".join(lines)

    @classmethod
    def read_from_file(cls, path) -> TaggedModel:
        """Reads the text of a tagged model, or of any error model (UTF-8)."""
        import json
        import os
        import tempfile

        from .dem import DetectorErrorModel

        tags, lines, label_tags = [], [], {"DETECTOR": {}, "LOGICAL_OBSERVABLE": {}}
        with open(path, encoding="utf-8") as file:
            for line in file.read().split("\n"):
                tag = None
                if line.startswith("TAG "):
                    tag, end = json.JSONDecoder().raw_decode(line, 4)
                    line = line[end:].lstrip()
                    words = line.split()
                    if type(tag) is not str or not (line.startswith("ERROR") or words and words[0] in label_tags
                                                    and len(words) > 1 and words[1][1:].isdigit()):
                        raise ValueError(f"expected TAG \"...\" and an ERROR, DETECTOR or LOGICAL_OBSERVABLE line, "
                                         f"got {line!r}")
                    if words[0] in label_tags:
                        label_tags[words[0]][int(words[1][1:])] = tag
                if line.startswith("ERROR"):
                    tags.append(tag)
                lines.append(line)
        with tempfile.TemporaryDirectory() as folder:
            plain = os.path.join(folder, "model.txt")
            with open(plain, "w", encoding="utf-8", newline="\n") as file:
                file.write("\n".join(lines))
            whole = DetectorErrorModel.read_from_file(plain, check_dimension_prime=False)
        groups = {}
        for tag, mechanism in zip(tags, whole.mechanisms, strict=True):
            groups.setdefault(tag, []).append(mechanism)
        return cls({tag: _part(whole, mechanisms) for tag, mechanisms in (groups or {None: []}).items()},
                   label_tags["DETECTOR"] or None, label_tags["LOGICAL_OBSERVABLE"] or None)


def _bracket(tag) -> str:
    return "" if not tag else f"[{escaped(tag)}]"


def _part(whole, mechanisms: list):
    from .dem import DetectorErrorModel
    return DetectorErrorModel(whole.dimension, whole.num_detectors, whole.num_observables, mechanisms,
                              list(whole.detector_labels), list(whole.observable_labels), whole.approximate)
