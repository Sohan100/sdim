"""
The native xdem reader against the Python reader, which is the reference.

Every text is read with and without the native route. The two must give the same model, down to
the types and the order of the dictionaries, or raise the same exception with the same text. The
texts are xtim's example files, small files at the edges of the format, and random edits of both.
"""

from __future__ import annotations

import copy
import pathlib
import pickle
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from sdim import _backend
from sdim import _magic_xdem as mx

FILES = sorted((pathlib.Path(__file__).parent / "testdata" / "xtim" / "xdem").glob("*.xdem"))
NATIVE = getattr(_backend._native(), "xdem_read", None)
pytestmark = pytest.mark.skipif(NATIVE is None, reason="needs sdim._native")

HEAD = "xdem 1 detectors 3 observables 2 gauge 2 hidden 1 tc 1\n"
AXES = "axis Q0 img D0 gauge g0\naxis Q1 sign - img D1 L0 gauge g1 hidden h0\naxis Q2 img D0 gauge g0\n"
CANONICAL = [
    HEAD + "error(0.125) D0 L1\n",
    HEAD + "# xdem absorbed faults=2 mass=0.5\n" + AXES + "error(0.25) D2 x Q1 rot +Q1 -Q2 late -Q0\nerror(0.5) D0\n",
    HEAD + AXES + "error(0.1) x Q1\nerror(0.1) rot -Q0\nerror(0.1) late +Q2\nerror(1)\n",
    HEAD + "error(0.1) D0 D0 D1\nerror(0.1) L1 D2 L1 D0\ndetector D1\ndetector(1, 2) D2\nlogical_observable L1\n",
    "error(0.125) D0 L0\nerror(0.25) L1 D4 D1\ndetector(1, -0.0, 1e999) D2\ndetector(.5,+3.) D2\n"
    "detector( 2 ) D7\ndetector() D1\ndetector D9\nlogical_observable L3\n",
    "# only a comment\n\n   \nlogical_observable L0\n",
    "# provenance line 0: DEPOLARIZE1 0 X @1#0 p=0.001\nerror(0.001) D0\n",
]
EDGES = [
    "", "\n", "# nothing\n", "DIMENSION 3\n", "error(0.1) D0 ^ D1\n", "error[tag](0.1) D0\n",
    "repeat 2 {\nerror(0.1) D0\nshift_detectors 1\n}\n", "error(1.5) D0\n", "error(-0.0) D0\n",
    "error(.5) D0\n", "error(+0.5) D0\n", "error(0.1)D0\n", "error(0.1) D01\n", "error(0.1) D2147483647\n",
    "error(0.1) D2147483646\n", "error(0.1) d0 l0\n", "error(0.1)  D0\n", "error(0.1) D0 \n",
    "error(0.1) D0 # c\n", "error(0.1) D0\r\n", "error(0.1)\tD0\n", " error(0.1) D0\n",
    "logical_observable L2147483646\ndetector D0\n", "xdem 2 detectors 1\n",
    HEAD, HEAD + "error(0.1) D3\n", HEAD + "error(0.1) L2\n", HEAD + "error(0.1) x Q0\n",
    HEAD.replace("tc 1", "tc 2") + "error(0.1) D0\n", HEAD + AXES + "error(0.1) x Q3\n",
    HEAD + AXES + "error(0.1) x Q0\n", HEAD + AXES + "error(0.1) x Q2\n",
    HEAD + AXES + "error(0.1) rot +Q0 x Q1\n", HEAD + AXES + "error(0.1) x Q1 Q1\n",
    HEAD + "axis Q0 img D0 gauge g0\naxis Q1 img D1 gauge g0\nerror(0.1) D0\n",
    HEAD + "axis Q1 img D0\nerror(0.1) D0\n", HEAD + "axis Q0\nerror(0.1) D0\n",
    HEAD + "error(0.1) D0\naxis Q0 img D0\n", HEAD + HEAD, "error(0.1) D0\n" + HEAD,
    "axis Q0 img D0\n", "error(0.1) D0 x Q0\n", HEAD + "# xdem absorbed faults=1 mass=bad\nerror(0.1) D0\n",
    "# xdem absorbed faults=1 mass=bad\nerror(0.1) D0\n", HEAD + "error(0.1) D0\n\x00",
    HEAD + "error(0.1) D0\n# é\n",
]


def _described(model: mx.XdemModel):
    """Everything a model holds, with its types and dictionary orders."""
    def line(x):
        return (type(x), type(x.p), x.p.hex(), type(x.targets), x.targets, type(x.x), x.x,
                type(x.rot), list(x.rot.items()), type(x.late), list(x.late.items()))

    def numbers(a):
        return type(a), a.dtype.str, a.flags.writeable, a.tolist()

    lines = model.lines
    if isinstance(lines, mx._LineTable):
        kept = (numbers(lines.p), numbers(lines.ptr), numbers(lines.idx),
                [(i, line(x)) for i, x in lines.special.items()])
    else:
        kept = [line(x) for x in lines]
    axes = [(type(a), list(vars(a)), type(a.sign), a.sign, type(a.img), a.img, a.gauge, a.hidden)
            for a in model.axes]
    return (type(model), sorted(k for k in vars(model) if k != "_flat"), model.num_detectors, model.num_observables, model.num_gauge,
            model.num_hidden, model.tc, axes, type(lines), kept, model.extended, model.absorbed,
            list(model.detector_coords.items()))


def _outcome(read):
    try:
        return "model", _described(read())
    except Exception as error:   # the two readers must agree on whatever is raised
        return "error", type(error), str(error)


def _compare(text: str, path: pathlib.Path, monkeypatch, *, lean=(False, True)):
    path.write_bytes(text.encode("utf-8"))
    reads = [lambda: mx.read_xdem(text)]
    reads += [lambda lean=flag: mx.XdemModel.from_file(path, sampler_only=lean) for flag in lean]
    native = [_outcome(read) for read in reads]
    with monkeypatch.context() as patch:
        patch.setattr(mx, "_native_read", lambda: None)
        python = [_outcome(read) for read in reads]
    assert native == python, text


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_example_files_are_read_natively_and_equally(path, tmp_path, monkeypatch):
    text = path.read_text()
    assert NATIVE(text.encode()) is not None   # none of them falls back
    _compare(text, tmp_path / "file.xdem", monkeypatch)


@pytest.mark.parametrize("text", CANONICAL)
def test_canonical_texts_are_read_natively_and_equally(text, tmp_path, monkeypatch):
    assert NATIVE(text.encode()) is not None
    _compare(text, tmp_path / "file.xdem", monkeypatch)


@pytest.mark.parametrize("text", EDGES)
def test_edges_of_the_format(text, tmp_path, monkeypatch):
    _compare(text, tmp_path / "file.xdem", monkeypatch)


_PIECES = ["", " ", "  ", "\n", "\t", "\r", "#", "0", "1", "9", "00", "-", "+", ".", "(", ")", "e", "^", "{", "}",
           "[", "]", "D", "L", "Q", "g", "h", "x", "rot", "late", " D0", " L1", " Q1", " g1", " h0", " img",
           "error(0.1)", "axis Q3", "detector", "shift_detectors 1", "repeat 2 {", "4294967296", "é"]


def _edit(text: str, rng: random.Random) -> str:
    for _ in range(rng.randint(1, 3)):
        kind = rng.randrange(6)
        lines = text.split("\n")
        if kind == 0 and len(lines) > 1:
            i = rng.randrange(len(lines))
            lines.insert(rng.randrange(len(lines)), lines[i] if rng.random() < 0.5 else lines.pop(i))
            text = "\n".join(lines)
        elif kind == 1 and len(lines) > 1:
            del lines[rng.randrange(len(lines))]
            text = "\n".join(lines)
        else:
            at = rng.randrange(len(text) + 1)
            text = text[:at] + rng.choice(_PIECES) + text[at + rng.choice((0, 0, 1, 1, 2)):]
    return text


@pytest.mark.parametrize("seed", range(4))
def test_edited_texts(seed, tmp_path, monkeypatch):
    rng = random.Random(seed)
    bases = CANONICAL + [p.read_text() for p in FILES if p.stat().st_size < 4000]
    for _ in range(600):
        _compare(_edit(rng.choice(bases), rng), tmp_path / "file.xdem", monkeypatch)


@pytest.mark.parametrize("seed", range(3))
def test_random_axes_pass_the_same_checks(seed, tmp_path, monkeypatch):
    """The rank check and the operator check of the whole file, on random axes and x fields."""
    rng = random.Random(seed)
    for _ in range(300):
        n = rng.choice((1, 3, 6, 70))
        r = rng.choice((1, 4, 8, 80))
        text = f"xdem 1 detectors 4 observables 0 gauge {r} hidden 3 tc 0\n"
        for a in range(n):
            fields = [("img D", sorted(rng.sample(range(4), rng.choice((0, 0, 0, 1))))),
                      ("gauge g", sorted(rng.sample(range(r), rng.randint(0, min(r, 3))))),
                      ("hidden h", sorted(rng.sample(range(3), rng.choice((0, 0, 1)))))]
            body = ""
            for head, values in fields:
                if values:
                    name, prefix = head.split()
                    body += f" {name} " + " ".join(f"{prefix}{v}" for v in values)
            text += f"axis Q{a}{body or ' gauge g0'}\n"
        for _ in range(3):
            x = sorted(rng.sample(range(n), min(n, rng.randint(1, 3))))
            text += "error(0.1) x " + " ".join(f"Q{a}" for a in x) + "\n"
        _compare(text, tmp_path / "file.xdem", monkeypatch)


def test_a_large_file_is_read_in_blocks(tmp_path, monkeypatch):
    path = tmp_path / "file.xdem"
    text = HEAD + "error(0.125) D0 L1\n" * 5000
    path.write_bytes(text.encode("utf-8"))
    monkeypatch.setattr(mx, "_WHOLE_FILE", 16)
    monkeypatch.setattr(mx, "_from_bytes", lambda *_: pytest.fail("read the whole file at once"))
    model = mx.XdemModel.from_file(path, sampler_only=True)
    assert model.sampler_only and model.num_lines == 5000 and np.array_equal(model.lines.idx[:2], [0, 4])


@pytest.mark.parametrize("lean", [False, True])
def test_path_errors_are_those_of_open(lean, tmp_path, monkeypatch):
    for path in (tmp_path / "missing", str(tmp_path / "missing"), tmp_path, bytes(tmp_path / "missing")):
        native = _outcome(lambda: mx.XdemModel.from_file(path, sampler_only=lean))
        with monkeypatch.context() as patch:
            patch.setattr(mx, "_native_read", lambda: None)
            assert _outcome(lambda: mx.XdemModel.from_file(path, sampler_only=lean)) == native


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_lines_are_made_when_looked_at(path, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(mx, "_native_read", lambda: None)
        eager = mx.XdemModel.from_file(path)
    full = mx.XdemModel.from_file(path)
    assert full.num_lines == eager.num_lines and full.num_axes == eager.num_axes
    assert "lines" not in vars(full) and ("axes" not in vars(full) or not eager.axes)
    for copied in (copy.copy(full), copy.deepcopy(mx.XdemModel.from_file(path)),
                   pickle.loads(pickle.dumps(mx.XdemModel.from_file(path)))):
        assert list(vars(copied)) == list(vars(eager)) and copied == eager
    lines = full.lines
    assert type(lines) is list and full.lines is lines and lines == eager.lines
    assert pickle.loads(pickle.dumps(mx.XdemModel.from_file(path))) == pickle.loads(pickle.dumps(eager))
    lean = mx.XdemModel.from_file(path, sampler_only=True)
    if lean.sampler_only:
        assert not hasattr(lean.lines, "nothing") and lean.lines.special == mx.XdemModel.from_file(
            path, sampler_only=True).lines.special
        assert list(lean.lines) == eager.lines


def test_edits_before_and_after_the_first_look(tmp_path):
    path = tmp_path / "file.xdem"
    path.write_bytes((HEAD + "error(0.125) D0\n").encode("utf-8"))
    model = mx.XdemModel.from_file(path)
    model.lines = []
    assert model.num_lines == 0 and model.lines == []
    assert pickle.loads(pickle.dumps(model)).lines == []
    model = mx.XdemModel.from_file(path)
    model.lines[0].p = 0.5
    assert model.lines[0].p == 0.5 and "error(0.5)" in model.to_text()
    with _backend._without_native():
        assert model == model
    model = mx.XdemModel.from_file(path)
    with _backend._without_native():   # the function was taken at the read
        assert model.lines == [mx.XdemLine(0.125, frozenset({0}))] and model.axes == []
    with pytest.raises(AttributeError):
        mx.XdemModel.lines


def test_threads_get_one_list():
    for _ in range(20):
        model = mx.XdemModel.from_file(FILES[4])
        with ThreadPoolExecutor(4) as pool:
            got = list(pool.map(lambda _: (model.axes, model.lines), range(4)))
        assert all(axes is model.axes and lines is model.lines for axes, lines in got)


def _texts(model: mx.XdemModel, monkeypatch) -> str:
    """to_text with the native writer and without it, which must agree."""
    native = _outcome_of_text(model)
    with monkeypatch.context() as patch:
        patch.setattr(mx.XdemModel, "_native_body", lambda *_: None)
        python = _outcome_of_text(model)
    assert native == python
    return native


def _outcome_of_text(model):
    try:
        return model.to_text()
    except Exception as error:
        return type(error), str(error)


@pytest.mark.parametrize("text", CANONICAL + [p.read_text() for p in FILES],
                         ids=[f"text{i}" for i in range(len(CANONICAL))] + [p.stem for p in FILES])
def test_native_text_is_the_python_text(text, tmp_path, monkeypatch):
    path = tmp_path / "file.xdem"
    path.write_bytes(text.encode("utf-8"))
    unmade = mx.XdemModel.from_file(path)
    lean = mx.XdemModel.from_file(path, sampler_only=True)
    first = _texts(unmade, monkeypatch)
    assert _texts(lean, monkeypatch) == first
    looked = mx.XdemModel.from_file(path)
    assert len(looked.lines) == looked.num_lines and _texts(looked, monkeypatch) == first
    if lean.sampler_only:
        assert len(lean.lines.special) >= 0 and getattr(lean.lines, "_unmade", None) is None
        assert _texts(lean, monkeypatch) == first
    assert mx.read_xdem(first).to_text() == first


def test_files_of_xtim_come_back_byte_for_byte():
    for path in FILES:
        text = path.read_text()
        kept = "".join(line for line in text.splitlines(True) if not line.startswith("#") or "absorbed" in line)
        if text.startswith("xdem 1 "):
            model = mx.read_xdem(text)
            assert getattr(_backend._native(), "xdem_write") is not None and model.to_text() == kept, path.stem


def test_unmade_models_are_written_without_making_objects(tmp_path):
    path = tmp_path / "file.xdem"
    path.write_bytes(CANONICAL[1].encode("utf-8"))
    model = mx.XdemModel.from_file(path)
    model.to_text()
    assert "lines" not in vars(model)


@pytest.mark.parametrize("edit", [
    lambda m: setattr(m.lines[0], "p", float("nan")),
    lambda m: setattr(m.lines[0], "p", -0.0),
    lambda m: setattr(m.lines[0], "p", 1),
    lambda m: setattr(m.lines[0], "p", np.float64(0.25)),
    lambda m: setattr(m.lines[0], "targets", {np.int64(1), 0}),
    lambda m: setattr(m.lines[0], "targets", [1, 1, 0]),
    lambda m: setattr(m.lines[0], "targets", frozenset({-3, 2**70})),
    lambda m: setattr(m.lines[0], "targets", {True}),
    lambda m: setattr(m.lines[0], "x", frozenset({5, -1})),
    lambda m: m.lines[0].rot.update({3: 0, 1: -7, 2: 2}),
    lambda m: m.lines[0].late.update({True: 1}),
    lambda m: setattr(m.lines[0], "late", None),
    lambda m: setattr(m, "lines", tuple(m.lines)),
    lambda m: setattr(m.axes[0], "sign", "no"),
    lambda m: setattr(m.axes[0], "img", [3, 0, 3]),
    lambda m: setattr(m.axes[0], "gauge", frozenset()),
    lambda m: setattr(m, "axes", tuple(m.axes)),
    lambda m: setattr(m, "num_observables", -9),
    lambda m: setattr(m, "extended", False),
    lambda m: m.lines.append("not a line"),
    lambda m: setattr(m, "lines", (m.lines * 2)[:4]),
])
def test_edited_models_are_written_as_before(edit, monkeypatch):
    model = mx.read_xdem(CANONICAL[1])
    edit(model)
    _texts(model, monkeypatch)


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_reading_the_arrays_gives_what_the_objects_give(path, monkeypatch):
    """Sampling, the law and the facts of a model whose lines are not made, against an eager model."""
    with monkeypatch.context() as patch:
        patch.setattr(mx, "_native_read", lambda: None)
        eager = mx.XdemModel.from_file(path)
    for lean in (False, True):
        def fresh():
            return mx.XdemModel.from_file(path, sampler_only=lean)

        rng = random.Random(1)
        model = fresh()
        for _ in range(20):
            ids = [rng.randrange(eager.num_lines) for _ in range(rng.randint(1, 5))]
            want, got = eager.law(ids), model.law(ids)
            assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip(want, got))
        assert model.num_rotating == eager.num_rotating and model.late_axes == eager.late_axes
        for shots in (1, 300, 20000):
            for packed in (False, True):
                want = eager.sample(shots, seed=3, bit_packed=packed)
                got = fresh().sample(shots, seed=3, bit_packed=packed)
                assert all(np.array_equal(a, b) for a, b in zip(want, got)), (lean, shots, packed)
        for a, b in zip(eager._kernel_tables(), fresh()._kernel_tables()):
            assert a.dtype == b.dtype and np.array_equal(a, b)
        model = fresh()
        model.sample(100, seed=1), model.law([0]), model.num_rotating
        if not model.sampler_only:
            assert "lines" not in vars(model)
        lines = model._line_view()
        if isinstance(lines, mx._LineTable) and any(x.x or x.rot or x.late for x in eager.lines):
            assert lines._fields() is not None   # no line with a field was made as an object
            assert [lines[i] for i in range(len(lines))] == eager.lines
        copied = pickle.loads(pickle.dumps(model))
        assert "_view" not in vars(copied) and list(copied.lines) == eager.lines and copied.axes == eager.axes


def test_threads_that_share_a_new_model_see_finished_axes_and_lines():
    path = next(p for p in FILES if p.stem == "cultivation_d5")
    want = mx.XdemModel.from_file(path).sample(2000, seed=5)
    n_lines = mx.XdemModel.from_file(path).num_lines
    for round_ in range(10):
        model = mx.XdemModel.from_file(path, sampler_only=bool(round_ % 2))
        uses = [lambda: len(model.axes), lambda: model.num_lines, lambda: len(list(model.lines)),
                lambda: model.sample(2000, seed=5), lambda: model.num_rotating]
        with ThreadPoolExecutor(len(uses)) as pool:
            axes, count, listed, drawn, rotating = pool.map(lambda use: use(), uses)
        assert (axes, count, listed) == (72, n_lines, n_lines) and rotating > 0
        assert all(np.array_equal(a, b) for a, b in zip(drawn, want))


def _read_only(read):
    """The refusal of a read, or None, without looking at what it gave."""
    try:
        read()
    except Exception as error:
        return type(error), str(error)
    return None


@pytest.mark.parametrize("seed", range(2))
def test_a_refused_file_is_refused_by_the_read(seed, tmp_path, monkeypatch):
    """Nothing is left to the first use: the same error, from the read itself."""
    rng = random.Random(100 + seed)
    bases = CANONICAL + [p.read_text() for p in FILES if p.stat().st_size < 4000]
    path = tmp_path / "file.xdem"
    refused = 0
    for text in EDGES + [_edit(rng.choice(bases), rng) for _ in range(500)]:
        path.write_bytes(text.encode("utf-8"))
        reads = [lambda: mx.read_xdem(text)]
        reads += [lambda lean=flag: mx.XdemModel.from_file(path, sampler_only=lean) for flag in (False, True)]
        native = [_read_only(read) for read in reads]
        with monkeypatch.context() as patch:
            patch.setattr(mx, "_native_read", lambda: None)
            assert native == [_read_only(read) for read in reads], text
        refused += native[0] is not None
    assert refused > 100


def _linear_file(rng) -> str:
    """
    A random file that the reader takes: the image and x bits of every axis are linear in its gauge
    row, so no relation of the gauge rows keeps an image or meets an x field oddly.
    """
    gauge, nd, no, n_axes = rng.randint(1, 5), rng.randint(1, 70), rng.randint(0, 3), rng.randint(1, 12)
    readout = [f"D{j}" for j in range(nd)] + [f"L{j}" for j in range(no)]

    def parity(a, b):
        return bin(a & b).count("1") & 1

    rows = [rng.randrange(1, 1 << gauge) for _ in range(n_axes)]
    functionals = [rng.randrange(1 << gauge) for _ in readout]
    shifts = [rng.randrange(1 << gauge) for _ in range(3)]
    text = [f"xdem 1 detectors {nd} observables {no} gauge {gauge} hidden 0 tc 0"]
    for a, row in enumerate(rows):
        img = [name for name, f in zip(readout, functionals) if parity(f, row)]
        kappa = [f"g{k}" for k in range(gauge) if (row >> k) & 1]
        sign = " sign -" if rng.random() < 0.5 else ""
        text.append(f"axis Q{a}{sign}" + (" img " + " ".join(img) if img else "") + (" gauge " + " ".join(kappa) if kappa else ""))
    for _ in range(rng.randint(1, 30)):
        p = rng.choice([0, 1, 0.5, 0.75, 0.999, 1e-3, rng.random(), rng.random() ** 4])
        line = " ".join([f"error({p!r})", *sorted(rng.sample(readout, rng.randint(0, min(3, len(readout)))),
                                                  key=readout.index)])
        v = rng.choice([0, *shifts])
        x = [f"Q{a}" for a, row in enumerate(rows) if parity(v, row)]
        if x:
            line += " x " + " ".join(x)
        for field in ("rot", "late"):
            chosen = sorted(rng.sample(range(n_axes), rng.randint(0, min(4, n_axes)))) if rng.random() < 0.6 else []
            if chosen:
                line += f" {field} " + " ".join(rng.choice("+-") + f"Q{a}" for a in chosen)
        text.append(line)
    return "\n".join(text) + "\n"


def _same(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def _first_answers_agree(path, rng, monkeypatch, seeds, subsets):
    """The native answers of a new model against the Python code on a model made the same way."""
    for lean in (False, True):
        fast = mx.XdemModel.from_file(path, sampler_only=lean)
        if fast._as_read("xdem_one") is None:
            pytest.skip("no native first answers here")
        with monkeypatch.context() as patch:
            patch.setattr(mx.XdemModel, "_as_read", lambda self, name: None)
            slow = mx.XdemModel.from_file(path, sampler_only=lean)
            n = slow.num_lines
            ids = [[rng.randrange(n) for _ in range(rng.choice([0, 1, 2, 3, 8, n]))] for _ in range(subsets)] if n else [[]]
            laws = [slow.law(chosen) for chosen in ids]
            drawn = [[slow.sample(1, seed=s, bit_packed=packed) for packed in (False, True)] for s in seeds]
            rotating = slow.num_rotating
        for chosen, want in zip(ids, laws):
            got = fast.law(chosen)
            assert type(got) is mx.XdemLaw and all(
                _same(a, b) if isinstance(a, np.ndarray) else (type(a), a) == (type(b), b)
                for a, b in zip(want, got)), (chosen, path.read_text())
        for seed, wants in zip(seeds, drawn):
            for packed, want in zip((False, True), wants):
                got = fast.sample(1, seed=seed, bit_packed=packed)
                assert all(_same(a, b) for a, b in zip(want, got)), (seed, packed, path.read_text())
        assert fast.num_rotating == rotating
        assert fast._as_read("xdem_one") is not None   # nothing was made


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_the_first_answers_of_a_file(path, monkeypatch):
    rng = random.Random(2)
    seeds = [0, 1, 2 ** 32, 2 ** 64 - 1] + [rng.randrange(2 ** 64) for _ in range(60)]
    _first_answers_agree(path, rng, monkeypatch, seeds, 30)


@pytest.mark.parametrize("seed", range(4))
def test_the_first_answers_of_random_files(seed, tmp_path, monkeypatch):
    rng = random.Random(seed)
    path = tmp_path / "file.xdem"
    for _ in range(150):
        path.write_bytes(_linear_file(rng).encode("utf-8"))
        _first_answers_agree(path, rng, monkeypatch, [rng.randrange(2 ** 64) for _ in range(20)], 12)


def test_an_edited_model_is_not_answered_from_the_file(tmp_path):
    path = tmp_path / "file.xdem"
    path.write_bytes(b"xdem 1 detectors 2 observables 0 gauge 1 hidden 0 tc 0\naxis Q0 img D1 gauge g0\nerror(1) D0\n")
    model = mx.XdemModel.from_file(path)
    model.lines[0] = mx.XdemLine(1.0, frozenset({1}))
    assert model.sample(1, seed=0)[0].tolist() == [[0, 1]] and model.law([0]).offset.tolist() == [0, 1]
    assert model.num_rotating == 0
    model = mx.XdemModel.from_file(path)
    model.num_detectors = 3
    assert model.sample(1, seed=0)[0].shape == (1, 3) and len(model.law([0]).offset) == 3


@pytest.mark.parametrize("length", [0, 3, 6, 8])
def test_special_arrays_of_another_count_are_refused(length):
    special = (np.zeros(2, np.int64),) * length
    with pytest.raises(ValueError, match="seven arrays"):
        _backend._native().xdem_rotating(special)
    none = np.zeros(1, np.int64)
    with pytest.raises(ValueError, match="seven arrays"):
        _backend._native().xdem_law([], np.zeros(0), none, none[:0], special, b"", 1, 0)


@pytest.mark.parametrize("length", [0, 6, 8])
def test_the_readers_and_the_writer_refuse_special_arrays_of_another_count(length):
    native = _backend._native()
    none, ptr = np.zeros(0, np.int64), np.zeros(1, np.int64)
    special = (none,) * length
    with pytest.raises(ValueError, match="seven arrays"):
        native.xdem_lines(np.zeros(0), ptr, none, special, mx.XdemLine, True)
    with pytest.raises(ValueError, match="seven arrays"):
        native.xdem_exponents(0, special)
    with pytest.raises(ValueError, match="seven arrays"):
        native.xdem_write(0, [], (np.zeros(0), ptr, none, special), mx.XdemLine, None)


@pytest.mark.parametrize("lean", [False, True])
@pytest.mark.parametrize("text", [CANONICAL[1], "error(0.5) D10 L8\n"])
def test_one_explicit_thread_draws_the_same_first_shot(tmp_path, monkeypatch, lean, text):
    path = tmp_path / "first.xdem"
    path.write_text(text)
    fast = mx.XdemModel.from_file(path, sampler_only=lean)
    found = fast._as_read("xdem_one")
    if found is None or (found[1][3] is not None and not hasattr(_backend._native(), "XdemShots")):
        pytest.skip("no native one-thread route here")
    slow = mx.XdemModel.from_file(path, sampler_only=lean)
    calls = []

    def draw(seed, *args):
        calls.append(seed)
        return found[0](seed, *args)

    monkeypatch.setattr(_backend._native(), "xdem_one", draw)
    monkeypatch.setattr(slow, "_as_read", lambda name: None)
    for seed in (0, 1, 2 ** 32, 2 ** 64 - 1):
        for packed in (False, True):
            got = fast.sample(1, seed=seed, bit_packed=packed, threads=1)
            want = slow.sample(1, seed=seed, bit_packed=packed, threads=1)
            assert len(got) == 2 and all(_same(a, b) for a, b in zip(want, got))
            assert calls == [seed]
            calls.clear()


def test_one_explicit_thread_preserves_validation_and_hooks(tmp_path, monkeypatch):
    path = tmp_path / "first.xdem"
    path.write_text("error(1) D0 L0\n")
    model = mx.XdemModel.from_file(path)
    if model._as_read("xdem_one") is None:
        pytest.skip("no native first shot here")
    monkeypatch.setattr(_backend._native(), "xdem_one", lambda *args: pytest.fail("unexpected first shot"))

    class One(int):
        def __eq__(self, other):
            raise AssertionError("use operator.index")

    class Subclass(mx.XdemModel):
        pass

    child = object.__new__(Subclass)
    child.__dict__.update(model.__dict__)
    assert child.sample(1, seed=0, threads=1)[0].tolist() == [[1]]
    for threads in (True, One(1), np.int64(1), 2):
        assert model.sample(1, seed=0, threads=threads)[0].tolist() == [[1]]
    for threads, error in [(False, ValueError), (0, ValueError), (1.0, TypeError)]:
        with pytest.raises(error, match="threads"):
            model.sample(1, seed=0, threads=threads)
    assert model.sample(1, seed=0, threads=1, postselect=[0])[2]["discarded"] == 1
    assert model.sample(1, seed=2 ** 64, threads=1)[0].tolist() == [[1]]

    def hook(*args):
        raise RuntimeError("reached hook")

    for owner, name in ((mx, "_check_threads"), (mx.XdemModel, "_native_shots"), (model, "_native_shots")):
        with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="reached hook"):
            patch.setattr(owner, name, hook)
            model.sample(1, seed=0, threads=1)


def test_one_explicit_thread_checks_isa_only_for_native_special_shots(tmp_path, monkeypatch):
    if not hasattr(_backend._native(), "XdemShots"):
        pytest.skip("no native special shots")
    path = tmp_path / "first.xdem"
    path.write_text(CANONICAL[1])
    special = mx.XdemModel.from_file(path)
    path.write_text("error(1) D0\n")
    plain = mx.XdemModel.from_file(path)
    monkeypatch.setattr(_backend, "_default_isa", None)
    monkeypatch.setenv("SDIM_NATIVE_ISA", "invalid-instruction-set")
    assert plain.sample(1, seed=0, threads=1)[0].tolist() == [[1]]
    with pytest.raises(ValueError, match="SDIM_NATIVE_ISA"):
        special.sample(1, seed=0, threads=1)


def test_first_draw_stock_pair_and_replaced_bindings(monkeypatch):
    native = _backend._native()
    quick = getattr(native, "_xdem_one_as_read", None)
    if quick is None:
        pytest.skip("no deferred native shot")
    eager = native.xdem_one
    model = mx.read_xdem(CANONICAL[1])
    assert mx._first_draw(eager) is quick
    calls = []

    def intercepted(*args):
        calls.append(args[0])
        return eager(*args)

    with monkeypatch.context() as patch:
        patch.setattr(native, "xdem_one", intercepted)
        model.sample(1, seed=17, threads=1)
        assert calls == [17]
    with monkeypatch.context() as patch:
        patch.setattr(native, "_xdem_one_as_read", lambda *args: pytest.fail("used replaced private draw"))
        assert mx._first_draw(eager) is eager
        model.sample(1, seed=18, threads=1)
        patch.delattr(native, "_xdem_one_as_read")
        assert mx._first_draw(eager) is eager


def test_first_draw_eager_input_checks_and_deferred_output_checks():
    native = _backend._native()
    p = np.zeros(1)
    ptr = np.zeros(2, np.int64)
    idx = np.empty(0, np.int64)
    row = np.zeros((1, 1), np.uint8)
    with pytest.raises(ValueError, match="inconsistent buffer sizes"):
        native.xdem_one(0, p, ptr[:1], idx, None, b"", 1, 0, row, None)
    with pytest.raises(ValueError, match="seven arrays"):
        native.xdem_one(0, p, ptr, idx, (), b"", 1, 0, row, None)
    for draw in (native.xdem_one, getattr(native, "_xdem_one_as_read", native.xdem_one)):
        with pytest.raises(ValueError, match="inconsistent output sizes"):
            draw(0, p, ptr, idx, None, b"", 1, 0, np.zeros((2, 1), np.uint8), None)
        with pytest.raises(ValueError, match="inconsistent buffer sizes"):
            draw(0, np.ones(1), ptr[:1], idx, None, b"", 1, 0, row, None)
    assert not row.any()


@pytest.mark.parametrize("rate", [0, .25, 1])
def test_first_draw_empty_partial_and_all_firing_rows(rate):
    native = _backend._native()
    if not hasattr(native, "_xdem_one_as_read"):
        pytest.skip("no deferred native shot")
    text = CANONICAL[1].replace("error(0.25)", f"error({rate})").replace("error(0.5)", f"error({rate})")
    model = mx.read_xdem(text)
    eager, flat = model._as_read("xdem_one")
    for seed in (0, 1, 9, 1 << 32, (1 << 64) - 1):
        for packed in (False, True):
            want = np.zeros((1, 1 if packed else 5), np.uint8)
            obs = np.zeros((1, 1), np.uint8) if packed else None
            eager(seed, *flat, want, obs)
            expected = (want, obs) if packed else (want[:, :3], want[:, 3:])
            got = model.sample(1, seed=seed, bit_packed=packed, threads=1)
            assert len(got) == 2 and all(_same(a, b) for a, b in zip(got, expected))
