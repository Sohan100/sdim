"""Draws that the extension replays, against the general sampler, which a SeedSequence as seed always takes."""
import pickle

import numpy as np
import pytest

from . import _xdem_text


def _model(rates):
    head = f"xdem 1 detectors 4 observables 1 gauge 0 hidden 0 tc {len(rates)}\n"
    return _xdem_text.read(head + "".join(f"error({p}) D{i % 4}{' L0' if i % 3 == 0 else ''}\n"
                                          for i, p in enumerate(rates)), sampler_only=True)


@pytest.mark.parametrize("shots, seeds", [(1, 200), (2, 50), (50, 50), (1024, 5)])
@pytest.mark.parametrize("odd", [0., .5, .9, 1.])
def test_a_likely_line_among_many_rare_ones(shots, seeds, odd):
    # 130 lines are enough for the table that a second batch of the same size reuses. It holds rates up to 1/2 alone.
    model = _model([.001] * 5 + [odd] + [.001] * 124)
    for seed in range(seeds):
        for packed in (False, True):
            found = model.sample(shots, seed=seed, bit_packed=packed)
            wanted = model.sample(shots, seed=np.random.SeedSequence(seed), bit_packed=packed)
            for a, b in zip(found, wanted, strict=True):
                np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("shots", [1, 100, 2000])
def test_a_model_pickles_after_its_axes_were_read_and_it_drew(shots):
    model = _model([.01] * 5)
    assert not model.axes
    for packed in (False, True):
        model.sample(shots, seed=1, bit_packed=packed)
    copy = pickle.loads(pickle.dumps(model))
    for a, b in zip(copy.sample(shots, seed=3), model.sample(shots, seed=3), strict=True):
        np.testing.assert_array_equal(a, b)
