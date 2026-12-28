"""One entry point keeps both qubit and qudit models in their original representation."""
import os
from pathlib import Path

import numpy as np
import pytest

from sdim import _magic_xdem, shift
from sdim.dem import DetectorErrorModel
from sdim.magic import MagicDetectorErrorModel, XdemModel, read_xdem

_XDEM = ("xdem 1 detectors 2 observables 1 gauge 1 hidden 0 tc 1\n"
         "axis Q0 img D0 L0 gauge g0\nerror(0.4) D1 x Q0 rot +Q0\n")
_STIM = "error(0.4) D0 D1 L0\n"
_STANDARD = "DIMENSION 5\nDETECTORS 2\nOBSERVABLES 1\nERROR(0.5) D0=1 D1=2 L0=3\n"
_EXTENDED = ("DIMENSION 3\nDETECTORS 2\nOBSERVABLES 1\nAXES 1\nGAUGE 1\n"
          "AXIS A0 T 0 D0=1 L0=1 | K0=1\nERROR(0.6) D1=1 A0=1\n")
_FILES = Path(__file__).parent / "testdata" / "xtim" / "xdem"


def _direct(kind, path, compact):
    if kind is XdemModel:
        return XdemModel.from_file(path, sampler_only=compact)
    return kind.read_from_file(path)


@pytest.mark.parametrize("text,kind", [
    (_XDEM, XdemModel), (_STIM, XdemModel),
    (_STANDARD, DetectorErrorModel), (_EXTENDED, MagicDetectorErrorModel),
    (_EXTENDED.replace("DIMENSION 3", "DIMENSION 2"), MagicDetectorErrorModel),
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
    (_EXTENDED.replace("AXES 1", "# " + "a" * 70000 + "\nAXES 1"), MagicDetectorErrorModel),
    (_EXTENDED.replace("\n", "\u2028"), MagicDetectorErrorModel),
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
    (DetectorErrorModel, _STANDARD.replace("D0=1", "D5=1")),
    (MagicDetectorErrorModel, _EXTENDED.replace("GAUGE 1", "")),
    (MagicDetectorErrorModel, _EXTENDED.replace("DIMENSION 3", "DIMENSION 4")),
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


def test_binary_reader_stays_strict_and_public_reader_accepts_both_encodings():
    with pytest.raises(ValueError, match="MagicDetectorErrorModel"):
        _magic_xdem.read_xdem(_EXTENDED)
    assert read_xdem(_EXTENDED) == MagicDetectorErrorModel.from_text(_EXTENDED)
    assert read_xdem(_STANDARD) == DetectorErrorModel._read_text(_STANDARD, True, DetectorErrorModel)
    assert read_xdem(_XDEM) == _magic_xdem.read_xdem(_XDEM)
    assert read_xdem(_STIM) == _magic_xdem.read_xdem(_STIM)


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


@pytest.mark.parametrize("text", [_XDEM, _STIM, _STANDARD, _EXTENDED])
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


@pytest.mark.parametrize("heading", ["", "# heading\n"])
@pytest.mark.parametrize("text", [
    "error(1) D0 # comment\rerror(1) D1\n",
    "xdem 1 detectors 2 observables 0 gauge 0 hidden 0 tc 2\r\n"
    "error(1) D0 # café\rerror(1) D1\n",
])
def test_public_reader_ends_comments_on_bare_cr(heading, text):
    model = read_xdem(heading + text)
    assert model.to_text() == shift.loads(text).to_text()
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
    path.write_text(_STANDARD, encoding="utf-8")
    assert type(Subclass.read_from_file(path)) is Subclass


@pytest.mark.parametrize("text,kind", [(_STANDARD, DetectorErrorModel), (_EXTENDED, MagicDetectorErrorModel)])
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
    (_STANDARD + 'LOGICAL_OBSERVABLE L0 "data"\n', DetectorErrorModel),
    (_EXTENDED, MagicDetectorErrorModel),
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


# Two model families, independent of dimension and the concrete reader.
_STANDARD_TWO = _STANDARD.replace("DIMENSION 5", "DIMENSION 2").replace("D1=2 L0=3", "D1=1 L0=1")
_EXTENDED_TWO = _EXTENDED.replace("DIMENSION 3", "DIMENSION 2")
_EMPTY_EXTENDED = "DIMENSION 2\nOBSERVABLES 0\nDETECTORS 0\nGAUGE 0\nAXES 0\n"


@pytest.mark.parametrize("text,family,q", [
    (_STIM, "dem", 2),
    (_STANDARD_TWO, "dem", 2),
    (_STANDARD, "dem", 5),
    (_XDEM, "xdem", 2),
    (_EXTENDED_TWO, "xdem", 2),
    (_EXTENDED, "xdem", 3),
    (_EMPTY_EXTENDED, "xdem", 2),
    ("xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 1\nerror(0.75) D0\n", "xdem", 2),
])
@pytest.mark.parametrize("compact", [False, True])
def test_family_and_dimension_survive_round_trip(tmp_path, text, family, q, compact):
    model = shift.loads(text, sampler_only=compact)
    assert (model.format, model.dimension) == (family, q)
    # Never force a conversion to fit the path.
    path = tmp_path / ("wrong.xdem" if family == "dem" else "wrong.dem")
    shift.dump(model, os.fsencode(path))
    assert path.read_bytes() == shift.dumps(model).encode("utf-8")
    expected = model.sample(271, seed=13)
    for copy in (shift.load(path, sampler_only=compact), shift.loads(shift.dumps(model))):
        assert type(copy) is type(model)
        assert (copy.format, copy.dimension) == (family, q)
        assert shift.dumps(copy) == shift.dumps(model)
        for a, b in zip(copy.sample(271, seed=13), expected, strict=True):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("text", [_STIM, _STANDARD_TWO, _XDEM, _EXTENDED_TWO])
def test_direct_qubit_packing_in_both_families(text):
    model = shift.loads(text, sampler_only=True)
    dense = model.sample(259, seed=42)
    packed = model.sample(259, seed=42, bit_packed=True)
    for a, b in zip(dense, packed, strict=True):
        assert b.dtype == np.uint8
        np.testing.assert_array_equal(np.packbits(a.astype(np.uint8), axis=1, bitorder="little"), b)


@pytest.mark.parametrize("text", [_STANDARD, _EXTENDED])
def test_higher_dimensions_reject_bit_packing(text):
    with pytest.raises(ValueError, match="q = 2|dimension 2"):
        shift.loads(text).sample(3, seed=42, bit_packed=True)


def test_extended_file_preserves_the_axes_of_a_binary_model(tmp_path):
    text = (_EXTENDED_TWO.replace("DETECTORS 2", "DETECTORS 9")
            .replace("D1=1", "D8=1"))
    model = shift.loads(text)
    assert model.format == "xdem" and model.dimension == 2
    packed = model.sample(537, seed=19, bit_packed=True, postselect=[0])
    stored = tmp_path / "stored.xdem"
    model.write_to_file(stored)
    assert stored.read_text().splitlines()[0].endswith("(format: xdem v1)")
    assert shift.load(stored) == model
    again = shift.load(stored).compile_sampler(seed=19).sample(537, postselect=[0], bit_packed=True)
    for a, b in zip(packed, again, strict=True):
        np.testing.assert_array_equal(a, b)


def test_legacy_comments_remain_readable_but_writers_use_two_names(tmp_path):
    # The old first-line v1 marker means label quotes are literal, not JSON.
    legacy = tmp_path / "old.qdem"
    legacy.write_text('# sdim compact qudit detector error model (format: qdem v1)\n'
                      'DIMENSION 5\nDETECTORS 1\nDETECTOR D0 "before"\nERROR(0.5) D0=2\n')
    model = shift.load(legacy)
    assert model.detector_labels == ['"before"'] and model.format == "dem"
    updated = tmp_path / "updated.dem"
    model.write_to_file(updated)
    assert updated.read_text().splitlines()[0].endswith("(format: dem v2)")
    assert shift.load(updated).detector_labels == model.detector_labels
    assert shift.loads(shift.dumps(model)).detector_labels == model.detector_labels
    for version in (1, 2, 3):
        legacy = tmp_path / "old.qxdem"
        legacy.write_text(f"# sdim extended qudit detector error model (format: qxdem v{version})\n" + _EXTENDED)
        assert shift.load(legacy) == shift.loads(_EXTENDED)


def test_invalid_model_does_not_truncate_an_existing_file(tmp_path):
    path = tmp_path / "existing.dem"
    path.write_bytes(b"saved")
    with pytest.raises(TypeError, match="DEM or xDEM"):
        shift.dump(object(), path)
    assert path.read_bytes() == b"saved"


def test_preview_names_still_point_to_the_same_readers():
    from sdim import _shift

    assert shift.load is _shift.load
    assert shift.loads is _shift.loads


@pytest.mark.parametrize("label", [True, False])
def test_unrepresentable_text_does_not_damage_existing_output(tmp_path, label):
    from sdim.dem import ErrorMechanism

    path = tmp_path / "prior.dem"
    path.write_bytes(b"original")
    model = DetectorErrorModel(3, 1, 0, [ErrorMechanism(0.1, [{0: 1}], "source")])
    if label:
        model.detector_labels[0] = chr(0xd800) + chr(0xdc00)
        with pytest.raises(ValueError, match="surrogate"):
            shift.dumps(model)
    else:
        model.mechanisms[0].source = chr(0xd800)
    with pytest.raises(ValueError):
        shift.dump(model, path)
    assert path.read_bytes() == b"original"


@pytest.mark.parametrize("size", [0, (1 << 20) + 1])
def test_tagged_dem_retains_sampling_order(tmp_path, size):
    text = 'DIMENSION 5\nDETECTORS 2\nOBSERVABLES 1\n' + '#' + 'x' * size + '\n'
    body = ['DETECTOR D0 "d"', 'ERROR(0.3) D0=1', 'ERROR(0.8) L0=1', 'ERROR(0.4) D1=2']
    plain = shift.loads(text + '\n'.join(body))
    tagged = text + '\n'.join('TAG "' + key + '" ' + row for key, row in zip('daba', body))
    path = tmp_path / "annotated.dem"
    path.write_text(tagged)
    for restored in (shift.load(path), shift.loads(tagged)):
        assert restored.format == 'dem'
        assert shift.dumps(restored) == shift.dumps(plain)
        for left, right in zip(restored.sample(260, seed=8), plain.sample(260, seed=8), strict=True):
            np.testing.assert_array_equal(left, right)
    with pytest.raises(ValueError):
        shift.loads(tagged.replace('TAG "d" DETECTOR', 'TAG 6 DETECTOR'))
