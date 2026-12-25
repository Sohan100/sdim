"""
The surface code circuits of sdim._codes under circuit noise: the logical error rate falls with the
distance below threshold.

At q = 2 the decoder is "pymatching". At q > 2 it is "union_find": "pymatching" matches on which
detectors fired and not on their values, so it can join two detectors whose values do not cancel,
and on these circuits its logical error rate grows with d.
"""
import numpy as np
import pytest

codes = pytest.importorskip("sdim._codes")

from sdim.dem import DetectorErrorModel          # noqa: E402
from shepherd.decoder import Decoder             # noqa: E402


def _failures(task, q, d, p, shots, decoder):
    circuit = codes.generated(task, distance=d, rounds=d, dimension=q, after_clifford_depolarization=p,
                              before_round_data_depolarization=p, before_measure_flip_probability=p,
                              after_reset_flip_probability=p)
    model = DetectorErrorModel.from_circuit(circuit)
    detections, observables = model.sample(shots, seed=q * 100 + d)
    compiled = Decoder.create(decoder).compile_decoder_for_dem(model)
    predictions = compiled.decode_shots(np.asarray(detections, dtype=np.int64))
    return int((np.asarray(predictions) != np.asarray(observables)).any(axis=1).sum())


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_z", "surface_code:rotated_memory_x",
                                  "surface_code:unrotated_memory_z", "surface_code:unrotated_memory_x"])
@pytest.mark.parametrize("q", [2, 3, 5, 7])
def test_logical_error_rate_falls_with_distance(task, q):
    if q == 2:
        pytest.importorskip("pymatching")
    decoder = "pymatching" if q == 2 else "union_find"
    failures = [_failures(task, q, d, 0.002, 40_000, decoder) for d in (3, 5, 7)]
    assert failures[0] > 1.3 * failures[1] > 1.3 ** 2 * failures[2], failures
