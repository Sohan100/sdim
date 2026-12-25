"""
What `sdim._dem_files.read_model` takes of Stim's error model text, and the words of every refusal.

- Lines end at \\n. Spaces, tabs and the \\r of a CR LF separate words, and # starts a comment outside a tag and
  outside the numbers. What follows a brace on its line is read on.
- The names error, detector, logical_observable, shift_detectors and repeat, and the letters D and L, are taken in
  any case.
- An instruction is a name, an optional [tag], optional (numbers) right after them, and targets separated by spacing.
  Spacing may stand between a tag and the numbers, which Stim refuses.
- A number is what float() takes. An error has one from 0 to 1, or none in its parentheses, which is 0. Coordinates
  can be any numbers and are dropped, also those of a repeat. logical_observable takes no parentheses.
- An error flips each target that it names an odd number of times. ^ stands between two targets and is dropped.
- The model has the detectors and observables up to the largest one named. A repeat 0 block names no detectors, and
  its observables count.
- A tag has the escapes \\n, \\r, \\B and \\C. An empty tag is none. Of two tags of a detector the last one stays.
- Written out, the repeat blocks hold at most _MAX_INSTRUCTIONS instructions, shift_detectors included, and no
  detector or observable index reaches that number.
"""
import numpy as np
import pytest

from sdim import _dem_files
from sdim._dem_files import read_model


def facts(read):
    """Everything a ModelText holds, as plain values. The bits of the probabilities are compared."""
    model = read.model
    mechanisms = model.mechanisms
    assert all(m.source == "" and m.table is None and type(m.probability) is float for m in mechanisms)
    assert read.invert.dtype == bool and len(read.invert) == len(read.tags) == len(mechanisms)
    return (model.dimension, model.num_detectors, model.num_observables, model.detector_labels,
            model.observable_labels, model.approximate, [m.probability.hex() for m in mechanisms],
            [[list(g.items()) for g in m.generators] for m in mechanisms], read.invert.tolist(), read.tags,
            list(read.detector_tags.items()), list(read.observable_tags.items()))


def _errors(text):
    """(p, targets) of each error, the targets as Stim writes them."""
    read = read_model(text)
    nd = read.model.num_detectors
    return [(1 - m.probability / 2 if flip else m.probability / 2,
             " ".join(f"D{t}" if t < nd else f"L{t - nd}" for t in m.generators[0]))
            for m, flip in zip(read.model.mechanisms, read.invert)]


@pytest.mark.parametrize("text, errors", [
    ("", []), ("\n\r\n \t\n# error(0.1) D0\n", []),
    ("error(0.25) D0", [(0.25, "D0")]),
    ("  error(0.25)\tD0 \t L1 # words {\r\n", [(0.25, "D0 L1")]),
    ("ERROR(0.25) d0 l0\nErRoR(0.25) D1", [(0.25, "D0 L0"), (0.25, "D1")]),
    ("error(0.25)", [(0.25, "")]), ("error() D0", [(0, "D0")]), ("error( ) D0", [(0, "D0")]),
    ("error( 0.25\t) D0#D1", [(0.25, "D0")]),
    ("error(.5) D0\nerror(1.) D0\nerror(+5e-1) D0\nerror(1E0) D0\nerror(0_1) D0\nerror(-0) D0",
     [(0.5, "D0"), (1, "D0"), (0.5, "D0"), (1, "D0"), (1, "D0"), (0, "D0")]),
    ("error(0.75) D0", [(0.75, "D0")]),
    ("error(0.25) L1 D2 D0", [(0.25, "D0 D2 L1")]),
    ("error(0.25) D1 D0 D1", [(0.25, "D0")]), ("error(0.25) D1 ^ D1 ^ D1", [(0.25, "D1")]),
    ("error(0.25) D007", [(0.25, "D7")]),
    ("shift_detectors 2\nerror(0.25) D1 L1\nshift_detectors(1, -2.5, inf, nan) 3\nerror(0.25) D1",
     [(0.25, "D3 L1"), (0.25, "D6")]),
    ("repeat 2 {\nerror(0.25) D0\nshift_detectors 1\nrepeat 2 {\nerror(0.25) D1 L0\n}\n}\nerror(0.25) D0",
     [(0.25, "D0"), (0.25, "D2 L0"), (0.25, "D2 L0"), (0.25, "D1"), (0.25, "D3 L0"), (0.25, "D3 L0"), (0.25, "D2")]),
    ("repeat 2{ error(0.25) D0\n} } error(0.25) D1".replace("} }", "}"),
     [(0.25, "D0"), (0.25, "D0"), (0.25, "D1")]),
    ("repeat[t] 2 { # words\nerror(0.25) D0\n}#", [(0.25, "D0")] * 2),
    ("repeat(1) 1 {\nerror(0.25) D0\n}", [(0.25, "D0")]),
    ("repeat 0 {\nshift_detectors 5\nerror(0.25) D9\n}\nerror(0.25) D0", [(0.25, "D0")]),
])
def test_what_a_text_holds(text, errors):
    assert _errors(text) == errors


@pytest.mark.parametrize("text, detectors, observables", [
    ("detector D4", 5, 0), ("detector(1, -2, 1e999, nan) D4\nlogical_observable L2", 5, 3),
    ("error(0.1) D3 D3 L1 L1", 4, 2), ("shift_detectors 9", 0, 0), ("shift_detectors 9\ndetector D0", 10, 0),
    ("repeat 0 {\nerror(0.1) L1 D5\n}", 0, 2), ("repeat 0 {\nrepeat 3 {\ndetector D5\n}\n}\ndetector D1", 2, 0),
    ("repeat 3 {\ndetector D1\nshift_detectors 4\n}", 10, 0),
])
def test_counts(text, detectors, observables):
    model = read_model(text).model
    assert (model.num_detectors, model.num_observables) == (detectors, observables)
    assert model.detector_labels == [""] * detectors and model.observable_labels == [""] * observables


def test_tags():
    read = read_model("error[a](0.1) D0\nerror(0.1) D0\nerror[](0.1) D0\nerror[ é#{ ]  (0.1) D0\n"
                      "detector[\\n\\r\\B\\C] D3\nrepeat 2 {\ndetector[x](1) D0\nlogical_observable[y] L1\n"
                      "error[b](0.1)\nshift_detectors[z] 1\n}\ndetector[w] D1\ndetector D1\n")
    assert read.tags == ["a", None, None, " é#{ ", "b", "b"]
    assert list(read.detector_tags.items()) == [(3, "w"), (0, "x"), (1, "x")]
    assert read.observable_tags == {1: "y"}


_TOO_MANY = "more than 16777216 instructions with the repeat blocks written out"
_ONE_NUMBER = "error takes one number"
_PROBABILITY = "error takes one probability from 0 to 1"


@pytest.mark.parametrize("text, words", [
    ("}", "line 1: '}' without a repeat block"),
    ("repeat 2 {\n}\n}", "line 3: '}' without a repeat block"),
    ("\nrepeat 2 {\nrepeat 3 {\n}", "line 2: the repeat block has no '}'"),
    ("7", "line 1: cannot read '7'"), ("nonsense", "line 1: cannot read 'nonsense'"),
    ("\n\nerror(0.1) D0 }", "line 3: cannot read 'error(0.1) D0 }'"),
    ("error(0.1) D0 {", "line 1: cannot read 'error(0.1) D0 {'"),
    ("error(0.1)D0", "line 1: targets must be separated by spacing"),
    ("error(0.1 D0", "line 1: targets must be separated by spacing"),
    ("error[a(0.1) D0", "line 1: targets must be separated by spacing"),
    ("error D0", f"line 1: {_ONE_NUMBER}"), ("error (0.1) D0", f"line 1: {_ONE_NUMBER}"),
    ("error(0.1, 0.2) D0", f"line 1: {_PROBABILITY}"), ("error(1.5) D0", f"line 1: {_PROBABILITY}"),
    ("error(-0.1) D0", f"line 1: {_PROBABILITY}"), ("error(nan) D0", f"line 1: {_PROBABILITY}"),
    ("error(inf) D0", f"line 1: {_PROBABILITY}"),
    ("error(0.1,) D0", "line 1: cannot read the numbers (0.1,)"),
    ("error(a) D0", "line 1: cannot read the numbers (a)"),
    ("detector(1 2) D0", "line 1: cannot read the numbers (1 2)"),
    ("error(0.1) ^", "line 1: ^ stands between two targets"),
    ("error(0.1) D0 ^ ^ D1", "line 1: ^ stands between two targets"),
    ("error(0.1) D0^D1", "line 1: bad target 'D0^D1'"), ("error(0.1) D", "line 1: bad target 'D'"),
    ("error(0.1) D-1", "line 1: bad target 'D-1'"), ("error(0.1) D\u0661", "line 1: bad target 'D\u0661'"),
    ("detector ^", "line 1: bad target '^'"), ("detector L0", "line 1: detector takes no L0"),
    ("logical_observable D0", "line 1: logical_observable takes no D0"),
    ("detector", "line 1: detector takes one target"), ("detector D0 D1", "line 1: detector takes one target"),
    ("logical_observable(1) L0", "line 1: logical_observable takes no numbers"),
    ("shift_detectors D1", "line 1: shift_detectors takes one number"),
    ("shift_detectors", "line 1: shift_detectors takes one target"),
    ("repeat 2", "line 1: expected repeat N {"), ("repeat {\n}", "line 1: expected repeat N {"),
    ("repeat -1 {\n}", "line 1: expected repeat N {"),
    ("error[a\\x](0.1) D0", r"line 1: the tag 'a\\x' has a backslash that is no escape; write \n, \r, \B or \C"),
    ("error(0.1) D16777216",
     "line 1: D16777216 is beyond the 16777216 detectors or observables that are read"),
    ("shift_detectors 16777215\nerror(0.1) D1",
     "line 2: D1 is beyond the 16777216 detectors or observables that are read"),
    ("repeat 0 {\nerror(0.1) L16777216\n}", "line 2: L16777216 is beyond the 16777216 observables that are read"),
    ("repeat 16777217 {\nerror(0.1) D0\n}", f"line 1: {_TOO_MANY}"),
    ("repeat 16777216 {\nshift_detectors 1\n}\ndetector D0", f"line 4: {_TOO_MANY}"),
    # The first wrong line is named, and what one line says is checked before what the written out model holds.
    ("error(0.1) X0\nerror(2) D0", f"line 2: {_PROBABILITY}"),
])
def test_every_refusal(text, words):
    with pytest.raises(ValueError) as raised:
        read_model(text)
    assert type(raised.value) is ValueError and str(raised.value) == words


def test_the_limit_counts_every_instruction_written_out(monkeypatch):
    monkeypatch.setattr(_dem_files, "_MAX_INSTRUCTIONS", 6)
    good = "repeat 2 {\nerror(0.1) D0\nshift_detectors 1\n}\ndetector D0\nlogical_observable L5\n"
    assert read_model(good).model.num_detectors == 3
    for text in (good + "shift_detectors 0", good.replace("2", "3"), "error(0.1) D6", "error(0.1) L6"):
        with pytest.raises(ValueError, match="6"):
            read_model(text)


@pytest.mark.parametrize("number", [
    "0.1", "1e-3", "0.0019984013321331627", "5e-324", "2.2250738585072011e-308", "1e-400", "0." + "3" * 90,
    "0." + "3" * 900, "0.1000000000000000055511151231257827021181583404541015625",
    "0.50000000000000005551115123125782702118158340454101562499999999", "0.49999999999999994", "00000.25", "1e-0003",
    "0.30000000000000004", "9007199254740993e-16",
])
def test_probabilities_are_the_doubles_of_float(number):
    read = read_model(f"error({number}) D0\nerror({number}) D1\n")
    p = float(number)
    assert [m.probability for m in read.model.mechanisms] == [2 * min(p, 1 - p)] * 2
    assert read.invert.tolist() == [p > 0.5] * 2


def test_samples_of_a_read_model():
    """The model compiles and samples as one made from a list of mechanisms."""
    text = "repeat 50 {\nerror(0.2) D0 D2 L0\nerror(0.7) D1\nerror(0) D0\nerror(0.1)\nshift_detectors 1\n}\n"
    model = read_model(text).model
    listed = _dem_files._read_stim(text).model
    for mine, theirs in zip(model.compile_sampler(seed=3).sample(500), listed.compile_sampler(seed=3).sample(500)):
        np.testing.assert_array_equal(mine, theirs)
    assert str(model) == str(listed) and model == listed
