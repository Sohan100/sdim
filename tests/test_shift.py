"""One entry point keeps both qubit and qudit models in their original representation."""
import os
from pathlib import Path

import numpy as np
import pytest

from sdim import _magic_xdem, _shift as shift
from sdim.dem import DetectorErrorModel
from sdim.magic import MagicDetectorErrorModel, XdemModel, read_xdem

_XDEM = ("xdem 1 detectors 2 observables 1 gauge 1 hidden 0 tc 1\n"
         "axis Q0 img D0 L0 gauge g0\nerror(0.4) D1 x Q0 rot +Q0\n")
_STIM = "error(0.4) D0 D1 L0\n"
_QDEM = "DIMENSION 5\nDETECTORS 2\nOBSERVABLES 1\nERROR(0.5) D0=1 D1=2 L0=3\n"
_QXDEM = ("DIMENSION 3\nDETECTORS 2\nOBSERVABLES 1\nAXES 1\nGAUGE 1\n"
          "AXIS A0 T 0 D0=1 L0=1 | K0=1\nERROR(0.6) D1=1 A0=1\n")
_FILES = Path(__file__).parent / "testdata" / "xtim" / "xdem"


def _direct(kind, path, compact):
    if kind is XdemModel:
        return XdemModel.from_file(path, sampler_only=compact)
    return kind.read_from_file(path)


@pytest.mark.parametrize("text,kind", [
    (_XDEM, XdemModel), (_STIM, XdemModel),
    (_QDEM, DetectorErrorModel), (_QXDEM, MagicDetectorErrorModel),
    (_QXDEM.replace("DIMENSION 3", "DIMENSION 2"), MagicDetectorErrorModel),
])
@pytest.mark.parametrize("compact", [False, True])
def test_same_model_and_seeded_rows_as_the_direct_reader(tmp_path, text, kind, compact):
    path = tmp_path / ("model.qxdem" if kind is XdemModel else "model.xdem")
    path.write_text(text, encoding="utf-8")
    ref = _direct(kind, path, compact)
    for model in (shift.load(path, sampler_only=compact), shift.loads(text, sampler_only=compact)):
        assert type(model) is kind
        for shots in (1, 257):
            want = ref.sample(shots, seed=7)
            got = model.sample(shots, seed=7)
            assert len(got) == len(want)
            for a, b in zip(got, want):
                assert a.dtype == b.dtype
                np.testing.assert_array_equal(a, b)
        if kind is XdemModel:
            assert model.sampler_only == (compact and text == _XDEM)
            assert model.to_text() == ref.to_text()
        else:
            assert str(model) == str(ref)


@pytest.mark.parametrize("text,kind", [
    ("", XdemModel), ("# DIMENSION 3\n# GAUGE 2\n", XdemModel),
    ("DIMENSION 2\n", DetectorErrorModel),
    ("DIMENSION 3\nDETECTORS 1\nDETECTOR D0 \"AXES # GAUGE\"\n", DetectorErrorModel),
    ("DIMENSION 2\nGAUGE 0\nOBSERVABLES 0\nDETECTORS 0\nAXES 0\n", MagicDetectorErrorModel),
    (_QXDEM.replace("AXES 1", "# " + "a" * 70000 + "\nAXES 1"), MagicDetectorErrorModel),
    (_QXDEM.replace("\n", "\u2028"), MagicDetectorErrorModel),
], ids=["empty", "comments", "dimension", "label", "reordered", "long", "separators"])
def test_content_decides_independently_of_name_and_comments(tmp_path, text, kind):
    path = tmp_path / "untitled"
    text = "\r\n# AXES ignored\r\n# DIMENSION 3\r\n" + text
    path.write_bytes(text.encode())
    assert type(shift.load(os.fsencode(path))) is kind
    assert type(shift.loads(text)) is kind


@pytest.mark.parametrize("compact", [True, False])
def test_keeps_lines_that_cannot_be_converted(tmp_path, compact):
    text = "xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 1\nerror(0.75) D0\n"
    path = tmp_path / "qubit"
    path.write_text(text, encoding="utf-8")
    for source in (path, _FILES / "ccz_toy.xdem"):
        model = shift.load(source, sampler_only=compact)
        ref = XdemModel.from_file(source, sampler_only=compact)
        assert type(model) is XdemModel
        with pytest.raises(ValueError):
            ref.to_model()
        assert model.to_text() == ref.to_text()
        for x, y in zip(model.sample(513, seed=9, bit_packed=True), ref.sample(513, seed=9, bit_packed=True)):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("kind,text", [
    (XdemModel, _XDEM.replace("xdem 1", "xdem 7")),
    (XdemModel, "error(-0.1) D0\n"),
    (DetectorErrorModel, _QDEM.replace("D0=1", "D5=1")),
    (MagicDetectorErrorModel, _QXDEM.replace("GAUGE 1", "")),
    (MagicDetectorErrorModel, _QXDEM.replace("DIMENSION 3", "DIMENSION 4")),
])
def test_malformed_input_keeps_the_original_error(tmp_path, kind, text):
    path = tmp_path / "bad"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError) as direct:
        _direct(kind, path, False)
    for read, arg in ((shift.loads, text), (shift.load, path)):
        with pytest.raises(type(direct.value)) as error:
            read(arg)
        assert str(error.value) == str(direct.value)


def test_existing_reader_stays_strict():
    with pytest.raises(ValueError, match="MagicDetectorErrorModel"):
        read_xdem(_QXDEM)


def test_fires_a_single_known_shift_at_q_three():
    model = shift.loads("DIMENSION 3\nDETECTORS 1\nOBSERVABLES 0\nAXES 0\nGAUGE 0\n"
                        "TABLE T0 2 1.0:1,0\nERROR[T0] D0=2 | 0\n")
    dets, obs = model.sample(17, seed=29)
    assert dets.shape == (17, 1) and obs.shape == (17, 0)
    assert np.all(dets == 2)


def test_large_compact_load_uses_one_open_stream(tmp_path, monkeypatch):
    path = tmp_path / "large"
    path.write_text(_XDEM + "# " + "a" * 70000, encoding="utf-8")
    seen = []
    original = os.open

    def opened(*args, **kwargs):
        assert not seen
        fd = original(*args, **kwargs)
        seen.append(fd)
        return fd

    with monkeypatch.context() as patch:
        patch.setattr(os, "open", opened)
        patch.setattr(_magic_xdem, "_WHOLE_FILE", 1)
        model = shift.load(path, sampler_only=True)
    assert model.sampler_only
    with pytest.raises(OSError):
        os.fstat(seen[0])
    assert model.to_text() == read_xdem(_XDEM).to_text()


@pytest.mark.parametrize("text", [_XDEM, _STIM, _QDEM, _QXDEM])
def test_nonseekable_input_is_replayed_once(monkeypatch, text):
    read_end, write_end = os.pipe()
    with os.fdopen(write_end, "wb") as stream:
        stream.write(text.encode("utf-8"))
    with monkeypatch.context() as patch:
        patch.setattr(os, "open", lambda *args: read_end)
        model = shift.load("stream", sampler_only=True)
    with pytest.raises(OSError):
        os.fstat(read_end)
    ref = shift.loads(text, sampler_only=True)
    assert type(model) is type(ref)
    if isinstance(ref, XdemModel):
        assert model.to_text() == ref.to_text()
    else:
        assert str(model) == str(ref)


def test_checks_before_opening(tmp_path):
    with pytest.raises(TypeError, match="sampler_only"):
        shift.load(tmp_path / "missing", sampler_only=1)
    with pytest.raises(TypeError, match="str"):
        shift.loads(b"error(1) D0")
    with pytest.raises(TypeError):
        shift.load(1)
    with pytest.raises(FileNotFoundError):
        shift.load(tmp_path / "missing")


@pytest.mark.parametrize("compact", [False, True])
def test_format_line_endings(tmp_path, compact):
    text = "error(1) D0\rerror(1) D1\r"
    path = tmp_path / "two"
    path.write_bytes(text.encode())
    for model in (shift.load(path, sampler_only=compact), shift.loads(text, sampler_only=compact)):
        assert model.num_detectors == 2 and model.num_lines == 2
        assert np.all(model.sample(2, seed=7)[0] == 1)


@pytest.mark.parametrize("separator", ["\u2028", "\v", "\f"])
@pytest.mark.parametrize("instruction", ["error(1) D0", "ERROR(1) D0", "DETECTOR D0\nERROR(1) D0"])
def test_format_inside_a_stim_comment(tmp_path, separator, instruction):
    text = "# comment" + separator + "DIMENSION 3\n" + instruction + "\n"
    path = tmp_path / "comment"
    path.write_text(text, encoding="utf-8")
    for model in (shift.load(path), shift.loads(text)):
        assert type(model) is XdemModel
        assert model.to_text() == read_xdem(text).to_text()


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("padding", [0, 1 << 20])
def test_format_reports_the_same_byte_offset_of_bad_utf8(tmp_path, compact, padding):
    path = tmp_path / "bad"
    path.write_bytes(b"#" + b" " * 13000 + b"\xff\nerror(1) D0\n#" + b"a" * padding)
    with pytest.raises(UnicodeDecodeError) as original:
        XdemModel.from_file(path, sampler_only=compact)
    with pytest.raises(UnicodeDecodeError) as through_shift:
        shift.load(path, sampler_only=compact)
    assert through_shift.value.start == original.value.start


def test_format_uses_native_compact_text_when_available(tmp_path):
    path = tmp_path / "compact"
    path.write_bytes(_XDEM.encode("utf-8"))
    expected = XdemModel.from_file(path, sampler_only=True)
    model = shift.loads(_XDEM, sampler_only=True)
    assert ("_flat" in vars(model)) == ("_flat" in vars(expected))
    assert model.to_text() == expected.to_text()


def test_format_does_not_call_a_subclass_helper(tmp_path):
    class Subclass(DetectorErrorModel):
        @classmethod
        def _from_text(cls, text):
            raise AssertionError

        _read_text = _from_text

    path = tmp_path / "subclass"
    path.write_text(_QDEM, encoding="utf-8")
    assert type(Subclass.read_from_file(path)) is Subclass


@pytest.mark.parametrize("text,kind", [(_QDEM, DetectorErrorModel), (_QXDEM, MagicDetectorErrorModel)])
@pytest.mark.parametrize("other", ["\n", "\u2028"])
def test_format_unicode_separator_can_end_a_leading_sdim_comment(tmp_path, text, kind, other):
    source = "# comment\u2028" + text.replace("\n", other)
    p = tmp_path / "unicode"
    p.write_text(source, encoding="utf-8")
    original = kind.read_from_file(p)
    assert type(original) is kind
    for model in (shift.loads(source), shift.load(p)):
        assert type(model) is kind
        assert str(model) == str(original)


@pytest.mark.parametrize("text,kind", [
    ("DIMENSION 3\nDETECTORS 1\nERROR(1) D0=1\nDETECTOR D0\n", DetectorErrorModel),
    (_QDEM + 'LOGICAL_OBSERVABLE L0 "data"\n', DetectorErrorModel),
    (_QXDEM, MagicDetectorErrorModel),
])
def test_mixed_line_endings_keep_sdim_faults(tmp_path, text, kind):
    header, tail = text.split("AXIS", 1) if kind is MagicDetectorErrorModel else text.rstrip().rsplit("\n", 1)
    if kind is MagicDetectorErrorModel:
        tail = "AXIS" + tail
    source = "# note\u2028" + header.strip().replace("\n", "\u2028") + "\n" + tail
    path = tmp_path / "ambiguous"
    path.write_bytes(source.encode())
    expected = kind.read_from_file(path)
    for model in (shift.loads(source), shift.load(path)):
        assert type(model) is kind
        assert str(model) == str(expected)
        np.testing.assert_array_equal(model.sample(50, seed=7)[0], expected.sample(50, seed=7)[0])


@pytest.mark.parametrize("compact", [False, True])
def test_commented_xdem_keeps_the_native_reader_above_one_mib(tmp_path, compact):
    path = tmp_path / "commented"
    path.write_bytes(("# initial comment\n" + _XDEM + "# " + "z" * (1 << 20)).encode())
    expected = XdemModel.from_file(path, sampler_only=compact)
    model = shift.load(path, sampler_only=compact)
    assert ("_flat" in vars(model)) == ("_flat" in vars(expected))
    assert model.to_text() == expected.to_text()
