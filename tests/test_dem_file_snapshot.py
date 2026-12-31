"""A sampler and its fired lists retain the same DEM after the source model is edited."""
import contextlib
from pathlib import Path

import numpy as np
import pytest

from sdim import _backend, _streams, dem
from sdim import _dem_event_sampler as event
from sdim import _poisson_build as build
from sdim import _poisson_fired as fired
from sdim._model_store import ModelStore


def _example(q):
    return dem.DetectorErrorModel(q, 9, 3, [
        dem.ErrorMechanism(.04, [{0: 1, 8: q - 1, 10: 1}]),
        dem.ErrorMechanism(.13, [{2: q - 1, 11: 1}]),
        dem.ErrorMechanism(.01, [{5: 1, 7: 1}, {3: 1, 9: q - 1}]),
    ])


def _same(left, right):
    for a, b in zip(left, right, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("q", [4, 6, 8, 9, 10, 15, 16, 25, 2, 3, 5, 257])
@pytest.mark.parametrize("edit", ["clear", "reverse", "replace"])
def test_sampler_uses_original_file_for_rows_and_fired_lists(tmp_path, monkeypatch, q, edit):
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(_streams, "COMPOSITE", True)
    monkeypatch.setattr(dem, "_CHAIN_STREAM", False)
    path = tmp_path / "original.dem"
    _example(q).write_to_file(path)

    def load():
        return dem.DetectorErrorModel.read_from_file(path, check_dimension_prime=False)

    source = load()
    sampler = source.compile_sampler(42, dtype="auto")
    if _backend._native() is not None:
        assert type(vars(source)["mechanisms"]) is ModelStore
    reference = load().compile_sampler(42, dtype="auto")
    if edit == "clear":
        source.mechanisms.clear()
    elif edit == "reverse":
        source.mechanisms.reverse()
    else:
        source.mechanisms[0] = dem.ErrorMechanism(.68, [{8: 1}])
    changed = source.mechanisms
    for draw in (
        lambda s: s.sample(257, return_fired=True),
        lambda s: s.sample_with_fault_count(1, 43, return_fired=True),
        lambda s: s.sample(799, return_fired=True),
    ):
        expected = draw(reference)
        result = draw(sampler)
        _same(result[:2], expected[:2])
        _same(result[2], expected[2])
        _same(sampler.apply_fired(result[2]), result[:2])
        _same(_example(q).apply_fired(result[2], dtype="auto"), result[:2])
    assert source.mechanisms is changed
    if edit == "clear":
        assert not changed
    elif edit == "reverse":
        assert changed[0].probability == .01
    else:
        assert changed[0].probability == .68


@pytest.mark.parametrize("probability", [.1, 1.0])
def test_fired_builder_rejects_a_missing_origin_even_in_one_block(probability):
    # Direct the mismatch only to the Python builder. A malformed origin must
    # never reach either draw kernel, even if np.diff([0, 0]) is nonnegative.
    model = dem.DetectorErrorModel(4, 1, 0, [dem.ErrorMechanism(probability, [{0: 1}])])
    plan = build.build_plan(model)
    assert len(plan.blocks) == 1
    model.mechanisms.clear()
    with pytest.raises(ValueError, match="sources do not match"):
        fired.build_fired_plan(model, plan)


@pytest.mark.parametrize("path", ["composite_fallback", "during_native_call"])
def test_early_public_list_stays_out_of_sampler(tmp_path, monkeypatch, path):
    if _backend._native() is None:
        pytest.skip("starts from a model read into native columns")
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(_streams, "COMPOSITE", True)
    monkeypatch.setattr(dem, "_CHAIN_STREAM", False)
    filename = tmp_path / "stored.dem"
    _example(4).write_to_file(filename)

    def fresh():
        return dem.DetectorErrorModel.read_from_file(filename, check_dimension_prime=False)

    source = fresh()
    assert type(vars(source)["mechanisms"]) is ModelStore
    expected = fresh().compile_sampler(42, dtype="auto").sample(257, return_fired=True)

    def compile_inside_read():
        previous = event.native_rows

        def read(model, *args):
            made = previous(model, *args)
            assert made is not None and len(model.mechanisms) == 3
            return made

        with monkeypatch.context() as layer:
            layer.setattr(event, "native_rows", read)
            return source.compile_sampler(42, dtype="auto")

    fallback = path == "composite_fallback"
    with _backend._without_native() if fallback else contextlib.nullcontext():
        sampler = source.compile_sampler(42, dtype="auto") if fallback else compile_inside_read()
        assert type(vars(source)["mechanisms"]) is list
        assert sampler._model_ref() is source
        source.mechanisms.clear()
        # Inspect the private model before drawing. No inconsistent origin
        # should reach a native or JIT-compiled replay kernel on old builds.
        assert len(sampler._model().mechanisms) == 3
        result = sampler.sample(257, return_fired=True)
        for x, y in zip((*result[:2], *result[2]), (*expected[:2], *expected[2]), strict=True):
            assert x.dtype == y.dtype
            np.testing.assert_array_equal(x, y)
    assert not source.mechanisms


@pytest.mark.parametrize("where", ["before_copy", "after_copy", "before_rows", "key", "after_rows", "before_set"])
@pytest.mark.parametrize("edit", ["reverse", "clear"])
def test_materialized_before_final_setup(tmp_path, monkeypatch, where, edit):
    if _backend._native() is None:
        pytest.skip("starts from native stored mechanisms")
    monkeypatch.setattr(_streams, "EVENTS", True)
    monkeypatch.setattr(_streams, "COMPOSITE", True)
    monkeypatch.setattr(dem, "_CHAIN_STREAM", False)
    path = tmp_path / "input.dem"
    _example(4).write_to_file(path)

    def load():
        return dem.DetectorErrorModel.read_from_file(path, check_dimension_prime=False)

    expected = load().compile_sampler(42, dtype="auto").sample(257, return_fired=True)
    source = load()
    assert type(vars(source)["mechanisms"]) is ModelStore
    method = "_native_key" if where == "key" else "native_stream" if where.endswith("copy") else "native_rows"
    target = event
    if where == "before_set":
        method, target = "_set", event.EventDemSampler
    original = getattr(target, method)
    seen = []

    def expose(*args, **kwargs):
        if not where.startswith("after"):
            seen.append(source.mechanisms)
        result = original(*args, **kwargs)
        if where.startswith("after"):
            seen.append(source.mechanisms)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(target, method, expose)
        sampler = source.compile_sampler(42, dtype="auto")
    assert len(seen) == 1 and seen[0] is source.mechanisms
    assert sampler._model_ref() is source
    getattr(seen[0], edit)()
    before = sampler._model().mechanisms
    assert before is not source.mechanisms
    assert [m.probability for m in before] == [.04, .13, .01]
    actual = sampler.sample(257, return_fired=True)
    for x, y in zip((*actual[:2], *actual[2]), (*expected[:2], *expected[2]), strict=True):
        assert x.dtype == y.dtype
        np.testing.assert_array_equal(x, y)
    assert source.mechanisms is seen[0]


@pytest.mark.parametrize("path", ["m.dem", "./m.dem", "m.dem/", "s/../m.dem", "s//../m.dem", "s/", "s/.", ".", "/", "//", "///", "..", "", "none", "./none", "s", "none//x", " "])
def test_a_path_means_what_pathlib_says(path, tmp_path, monkeypatch):
    """A str that pathlib would leave as it is goes to `open` directly, and the others as pathlib writes them, without loading it."""
    monkeypatch.chdir(tmp_path)
    model = dem.DetectorErrorModel(3, 1, 1, [dem.ErrorMechanism(0.1, [{0: 1}], "")])
    (tmp_path / "s").mkdir()
    model.write_to_file("m.dem")

    def answer(call):
        try:
            return call()
        except OSError as error:
            return type(error), error.errno, str(error)

    text = answer(lambda: Path(path).read_text(encoding="utf-8"))
    read = answer(lambda: dem.DetectorErrorModel.read_from_file(path))
    assert read == (model if isinstance(text, str) else text)
    wanted = answer(lambda: Path(path).open("a").close())
    assert answer(lambda: model.write_to_file(path)) == wanted
    if wanted is None:
        assert Path(path).read_bytes() == Path("m.dem").read_bytes()


@pytest.mark.parametrize("path", ["", ".", "a", "a//b", "./a", "a/.", "a/./b/", "/a", "//a", "///a//b/.", "/", "//", "///", "/.", "//./a",
                                  "..", "a/../b", " ", "a/ ./b", "...", ".a/", "\udcff/./x"])
def test_a_str_is_written_as_pathlib_writes_it(path):
    assert str(dem._file_path(path)) == str(Path(path))


@pytest.mark.parametrize("path", [b"m.dem", 3, None])
def test_only_a_path_names_a_file(path):
    model = dem.DetectorErrorModel(3, 1, 1, [])
    with pytest.raises(TypeError) as wanted:
        Path(path)
    for call in (model.write_to_file, dem.DetectorErrorModel.read_from_file):
        with pytest.raises(TypeError) as got:
            call(path)
        assert str(got.value) == str(wanted.value)
