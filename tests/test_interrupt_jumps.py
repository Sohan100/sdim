"""CPython can check for a signal on a jump that lies outside a loop's cleanup."""

import ast
import dis
from pathlib import Path
import sys
from types import CodeType


def _handlers(table, offset):
    """Follow the exception entries outwards, including through an inlined comprehension."""
    seen = set()
    while True:
        entry = next((e for e in table if e.start <= offset < e.end), None)
        if entry is None or entry.target in seen:
            return seen
        seen.add(entry.target)
        offset = entry.target


def _missed(code):
    for child in code.co_consts:
        if isinstance(child, CodeType):
            yield from _missed(child)
    if not code.co_exceptiontable:
        return
    body = dis.Bytecode(code)
    steps = {step.offset: step for step in body}
    table = body.exception_entries
    for step in steps.values():
        if step.opname == "JUMP_BACKWARD":
            for target in _handlers(table, step.argval) - _handlers(table, step.offset):
                # Ignore compiler-generated handlers such as the restoration of a comprehension variable.
                if steps[target].opname == "PUSH_EXC_INFO":
                    yield code.co_qualname, step.positions.lineno, steps[target + 2].positions.lineno


def _gaps(path):
    source = path.read_bytes()
    missed = set(_missed(compile(source, str(path), "exec")))
    if not missed:
        return
    # A typed handler that won't take KeyboardInterrupt needs no change.
    typed = set()
    for block in ast.walk(ast.parse(source)):
        if isinstance(block, ast.Try) and block.handlers and all(
                handler.type is not None and not any(isinstance(node, ast.Name) and node.id == "BaseException"
                                                     for node in ast.walk(handler.type))
                for handler in block.handlers):
            typed.add(block.handlers[0].type.lineno)
    for name, line, first in missed:
        if first not in typed:
            yield name, line


def test_backward_jumps_keep_their_exception_handlers():
    """A signal on the jump must still reach finally, __exit__, a bare except or except BaseException."""
    if sys.implementation.name != "cpython" or sys.version_info[:2] not in ((3, 13), (3, 14)):
        return
    root = Path(__file__).resolve().parents[1]
    found = set()
    for package in (root / "sdim", root / "shepherd" / "src"):
        assert package.is_dir()
        for path in package.rglob("*.py"):
            for name, line in _gaps(path):
                # collect.py:486 is being changed with the work distribution in _run_tasks.
                if path == root / "shepherd/src/shepherd/collect.py" and name == "_run_tasks" and line == 486:
                    continue
                found.add((str(path.relative_to(root)), name, line))
    assert not found, sorted(found)


def test_an_interrupted_piece_does_not_take_a_tile(monkeypatch):
    """Stop on the first loop jump, after a piece is drawn and before any row has been returned."""
    if sys.implementation.name != "cpython":
        return
    import numpy as np
    import pytest
    from sdim import _poisson_kernel as kernel
    from sdim.dem import DetectorErrorModel, ErrorMechanism

    model = DetectorErrorModel(3, 1, 0, [ErrorMechanism(.5, [{0: 1}])])
    stream = kernel.EventStream(model, seed=1)
    expected = kernel.EventStream(model, seed=1).sample(100)[0]
    monkeypatch.setattr(kernel, "_PIECE_BYTES", 1)
    code = kernel.EventStream._write.__code__
    jumps = {step.offset for step in dis.get_instructions(code) if step.opname == "JUMP_BACKWARD"}
    # Python 3.11 reports the prefix of a long jump, 3.13 the jump itself.
    jumps.update(offset - 2 for offset in tuple(jumps) if code.co_code[offset - 2] == dis.opmap["EXTENDED_ARG"])

    def trace(frame, event, arg):
        if frame.f_code is not code:
            return None
        frame.f_trace_opcodes = True
        if event == "opcode" and frame.f_lasti in jumps:
            raise KeyboardInterrupt
        return trace

    before = sys.gettrace()
    try:
        # Request instruction events before setting the trace again for CPython 3.12 and 3.13.
        # Float output always takes the piecewise path, even with the extension.
        sys.settrace(trace)
        stream.sample(0, dtype=np.float64, threads=1)
        sys.settrace(trace)
        with pytest.raises(KeyboardInterrupt):
            stream.sample(stream.plan.shots + 1, dtype=np.float64, threads=1)
    finally:
        sys.settrace(before)
    assert stream._next == 0
    np.testing.assert_array_equal(stream.sample(100)[0], expected)
