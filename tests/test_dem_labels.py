"""The labels of a model that is given none are made when they are first read, and show what they always showed."""
import copy
import dataclasses
import pickle
import sys
import threading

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


def test_threads_that_read_first_get_one_list():
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(2000):
            model = DetectorErrorModel(2, 3, 0)
            start, found = threading.Barrier(2), []

            def read():
                start.wait()
                found.append(model.detector_labels)

            threads = [threading.Thread(target=read) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            assert found[0] is found[1]
    finally:
        sys.setswitchinterval(interval)


def test_a_number_that_grows_is_padded_again():
    model = DetectorErrorModel(2, 3, 0)
    model.num_detectors = 5
    model.__post_init__()
    assert model.detector_labels == [""] * 5
