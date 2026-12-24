"""The labels of a model that is given none are made when they are first read, and show what they always showed."""
import copy
import dataclasses
import pickle

import pytest

from sdim.dem import DetectorErrorModel, ErrorMechanism


def _model(**labels):
    return DetectorErrorModel(2, 3, 2, [ErrorMechanism(0.1, [{0: 1}], "a")], **labels)


def test_no_list_is_made_until_read():
    model = DetectorErrorModel(2, 2 ** 40, 2 ** 40)
    assert type(model.__dict__["detector_labels"]).__name__ == "_Unlabelled"
    assert type(model.__dict__["observable_labels"]).__name__ == "_Unlabelled"


def test_read_labels_are_the_lists():
    model = _model()
    labels = model.detector_labels
    assert labels == ["", "", ""] and model.observable_labels == ["", ""]
    labels[1] = "x"
    assert model.detector_labels is labels and model.detector_labels[1] == "x"


@pytest.mark.parametrize("copied", [copy.copy, copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m)),
                                    dataclasses.replace])
def test_copies_and_equality(copied):
    model = _model()
    other = copied(model)
    assert other.detector_labels == ["", "", ""] and other.observable_labels == ["", ""]
    assert other == _model() == _model(detector_labels=["", "", ""], observable_labels=["", ""])
    assert repr(other) == repr(_model(detector_labels=[""] * 3, observable_labels=[""] * 2))


def test_given_labels_are_padded_as_before():
    model = _model(detector_labels=["a"], observable_labels=None)
    assert model.detector_labels == ["a", "", ""] and model.observable_labels == ["", ""]
    none = DetectorErrorModel(2, 0, 0, [])
    assert none.detector_labels == [] and none.observable_labels == []
