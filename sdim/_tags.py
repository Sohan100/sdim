"""
Tags, the words in `X[my-tag] 0` of Stim's text. Internal for now.

A tag is the reserved word `tag` in an instruction's params, on instructions that have one only. It does
nothing in a simulator. `from_stim` puts the tag of a line on every instruction the line becomes, and
`to_stim` writes it back. Nothing is on while `sdim.gatedata._TAGS` is False.

Three things have no place for a tag. A REPEAT block is unrolled, so a tag on it is refused. All lines of one
OBSERVABLE_INCLUDE index, and all lines of an ELSE_CORRELATED_ERROR chain, become one instruction, so they
need one tag. QUBIT_COORDS and SHIFT_COORDS are no instructions of an sdim circuit, and their tags are lost.

`TaggedModel` is an error model whose mechanisms keep the tag of the noise they come from. Mechanisms with
different tags are never merged. A model from `DetectorErrorModel.from_circuit` merges as always and has no tags.
"""
from __future__ import annotations

import re
from typing import NamedTuple

from .pauli_channel import _LazyPattern

_TAGGED = _LazyPattern(globals(), "_TAGGED", r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\[([^\]\r\n]*)\](?=[\s(#{]|$)", re.MULTILINE)
_ESCAPES = {"n": "\n", "r": "\r", "B": "\\", "C": "]"}


def _unescaped(text: str) -> str:
    return re.sub(r"\\(.)", lambda m: _ESCAPES[m[1]], text)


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


def with_tags(lines: list, tags: list) -> str:
    """Stim text from lines without tags and the tag of each line, or None."""
    return "\n".join(line if tag is None else re.sub(r"^\w+", lambda m, tag=tag: f"{m[0]}[{escaped(tag)}]", line)
                     for line, tag in zip(lines, tags))


class TaggedModel(NamedTuple):
    """
    An error model with tags: {tag or None: DetectorErrorModel}, in the order of the circuit. The models have
    the same detectors and observables, and the error model of the circuit is all of their mechanisms together.
    """
    parts: dict

    @classmethod
    def from_circuit(cls, circuit, merge: bool = True) -> TaggedModel:
        """As `DetectorErrorModel.from_circuit`, merging mechanisms of one tag only."""
        from .dem import DetectorErrorModel

        whole = DetectorErrorModel.from_circuit(circuit, merge=False)
        # A source names its gate by its place among the instructions without I.
        gates = [op for op in circuit.operations if op.gate_id]
        groups = {}
        for mechanism in whole.mechanisms:
            place = int(re.search(r"@(\d+):", mechanism.source)[1])
            groups.setdefault((gates[place].params or {}).get("tag"), []).append(mechanism)
        parts = {tag: _part(whole, mechanisms) for tag, mechanisms in (groups or {None: []}).items()}
        if merge:
            for part in parts.values():
                part.merge_lines()
        return cls(parts)

    def without_tags(self):
        """One `DetectorErrorModel` with all mechanisms, not merged across tags."""
        first = next(iter(self.parts.values()))
        return _part(first, [m for part in self.parts.values() for m in part.mechanisms])

    def __str__(self) -> str:
        """The text of `without_tags`, with `TAG "a"` in front of the ERROR lines of tag a."""
        import json
        text = str(self.without_tags())
        tags = [tag for tag, part in self.parts.items() for _ in part.mechanisms]
        lines, at = text.split("\n"), 0
        for i, line in enumerate(lines):
            if line.startswith("ERROR"):
                if tags[at] is not None:
                    lines[i] = f"TAG {json.dumps(tags[at])} {line}"
                at += 1
        return "\n".join(lines)

    @classmethod
    def read_from_file(cls, path) -> TaggedModel:
        """Reads the text of a tagged model, or of any error model (UTF-8)."""
        import json
        import os
        import tempfile

        from .dem import DetectorErrorModel

        tags, lines = [], []
        with open(path, encoding="utf-8") as file:
            for line in file.read().split("\n"):
                tag = None
                if line.startswith("TAG "):
                    tag, end = json.JSONDecoder().raw_decode(line, 4)
                    line = line[end:].lstrip()
                    if type(tag) is not str or not line.startswith("ERROR"):
                        raise ValueError(f"expected TAG \"...\" ERROR..., got {line!r}")
                if line.startswith("ERROR"):
                    tags.append(tag)
                lines.append(line)
        with tempfile.TemporaryDirectory() as folder:
            plain = os.path.join(folder, "model.txt")
            with open(plain, "w", encoding="utf-8", newline="\n") as file:
                file.write("\n".join(lines))
            whole = DetectorErrorModel.read_from_file(plain)
        groups = {}
        for tag, mechanism in zip(tags, whole.mechanisms, strict=True):
            groups.setdefault(tag, []).append(mechanism)
        return cls({tag: _part(whole, mechanisms) for tag, mechanisms in (groups or {None: []}).items()})


def _part(whole, mechanisms: list):
    from .dem import DetectorErrorModel
    return DetectorErrorModel(whole.dimension, whole.num_detectors, whole.num_observables, mechanisms,
                              list(whole.detector_labels), list(whole.observable_labels), whole.approximate)
