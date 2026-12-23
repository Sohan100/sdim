"""All integer representations of a syndrome give the same decoder predictions."""
import numpy as np
import pytest

from sdim.dem import DetectorErrorModel
from shepherd.decoder import Decoder
from test_collect import repetition_circuit


@pytest.fixture(scope="module", params=["union_find", "pymatching"])
def decoder_name(request):
    if request.param == "pymatching":
        pytest.importorskip("pymatching")
    return request.param


@pytest.fixture(scope="module", params=[2, 3, 5, 7, 257, 65537])
def decoder(request, decoder_name):
    dem = DetectorErrorModel.from_circuit(repetition_circuit(d=request.param, p=0.08))
    return Decoder.create(decoder_name, edges="generators").compile_decoder_for_dem(dem)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16,
                                   np.int32, np.uint32, np.int64, np.uint64])
def test_integer_detector_values(decoder, dtype):
    q = decoder.dimension
    info = np.iinfo(dtype)
    values = [0, 1, info.min, info.max, info.max - 1]
    if dtype == np.uint64:
        values.extend([2**63 - 1, 2**63, 2**63 + 1, (2**64 - 1) // q * q])
    # Compute the residues with Python integers so the oracle cannot wrap.
    expected = np.zeros((len(values), decoder.num_detectors), dtype=np.int64)
    expected[:, 1] = [int(x) % q for x in values]
    prediction = decoder.decode_shots(expected)
    assert prediction.any()
    dense = np.zeros(expected.shape, dtype=dtype)
    dense[:, 1] = values
    dense.flags.writeable = False
    ptr = np.arange(len(values) + 1)
    idx = np.ones(len(values), dtype=np.int64)
    np.testing.assert_array_equal(decoder.decode_shots_sparse(ptr, idx, dense[:, 1]), prediction)
    np.testing.assert_array_equal(decoder.decode_shots(dense), prediction)


def test_strided_uint64_detector_values(decoder):
    q = int(decoder.dimension)
    multiple = (2**63 // q + 1) * q
    # Byte-swapped arrays also exercise the path without a native scanner.
    dtype = np.dtype(np.uint64).newbyteorder()
    dense = np.zeros((5, 2 * decoder.num_detectors), dtype=dtype)[:, ::2]
    dense[1, 1] = multiple
    dense[3, 1] = multiple + 1
    dense[4, :2] = [multiple + 2, multiple + 1]
    dense.flags.writeable = False
    reduced = np.zeros(dense.shape, dtype=np.int64)
    reduced[3, 1] = 1
    reduced[4, :2] = [2 % q, 1]
    expected = decoder.decode_shots(reduced)
    values = np.array([multiple, multiple + 1, multiple + 2, multiple + 1], dtype=dtype)
    sparse = decoder.decode_shots_sparse([0, 0, 1, 1, 2, 4], [1, 1, 0, 1], values)
    np.testing.assert_array_equal(sparse, expected)
    np.testing.assert_array_equal(decoder.decode_shots(dense), expected)
    for actual, target in zip(decoder.decode_shots_with_lines(dense), decoder.decode_shots_with_lines(reduced)):
        np.testing.assert_array_equal(actual, target)
    if hasattr(decoder, "decode_shots_reference"):
        np.testing.assert_array_equal(decoder.decode_shots_reference(dense), expected)
        for row, canonical in zip(dense, reduced):
            for actual, target in zip(decoder.decode_correction(row), decoder.decode_correction(canonical)):
                np.testing.assert_array_equal(actual, target)
