"""
The native DEM text reader gives the model of the Python loop of read_from_file, and the same
errors with the same line numbers, for text it takes and for text it hands back.
"""
import random

import numpy as np
import pytest

from sdim import Circuit, _backend
from sdim.dem import DetectorErrorModel

from .test_native_text import QS, _random_circuit

pytestmark = pytest.mark.skipif(_backend._native() is None, reason="needs sdim._native")


def _describe(model):
    """Everything read_from_file sets, with floats by their bits and the dict order kept."""
    def table(t):
        return None if t is None else (t.num_coords, t.coefficients.tolist(), t.probabilities.tobytes())

    return (model.dimension, type(model.dimension), model.num_detectors, model.num_observables, model.approximate,
            model.detector_labels, model.observable_labels,
            [(np.float64(m.probability).tobytes(), type(m.probability), [list(g.items()) for g in m.generators],
              m.source, table(m.table)) for m in model.mechanisms],
            # Mechanisms of one table share the object, as the writer's table names need.
            [None if m.table is None else [id(x.table) for x in model.mechanisms].index(id(m.table))
             for m in model.mechanisms])


def _read(path, **options):
    try:
        return "ok", _describe(DetectorErrorModel.read_from_file(path, **options))
    except Exception as error:
        return "raised", type(error), str(error)


def _same(tmp_path, text, **options):
    path = tmp_path / "model.qdem"
    path.write_bytes(text.encode("utf-8", "surrogatepass"))
    native = _read(path, **options)
    with _backend._without_native():
        python = _read(path, **options)
    assert native == python, repr(text)
    return native


def _taken(text):
    """Whether the native reader reads the text itself, rather than handing it back."""
    from sdim.dem import DetectorErrorModel, _read_dem_native

    return _read_dem_native(DetectorErrorModel, text, True) is not None


@pytest.mark.parametrize("q", QS)
def test_written_models(tmp_path, q):
    for seed in range(3):
        model = DetectorErrorModel.from_circuit(_random_circuit(q, seed))
        assert _same(tmp_path, str(model))[0] == "ok"
        assert _taken(str(model))
        model.write_to_file(tmp_path / "w.qdem", comment="é # x")
        assert _same(tmp_path, (tmp_path / "w.qdem").read_text(encoding="utf-8"))[0] == "ok"


def test_written_tables_labels_and_sources(tmp_path):
    c = Circuit(2, 3)
    c.add_gate("N1", 0, pauli_probs={"X": 0.01, "Z": 0.02})
    c.add_gate("N2", 0, 1, pauli_probs={"X,Z": 0.01, "XZ,I": 0.003})
    c.add_gate("N1", 1, noise_channel="f", prob=0.25)
    c.add_gate("M", 0)
    c.add_gate("M", 1)
    c.add_gate("DETECTOR", expr="rec[0]", label='a "b" # é \u2028')
    c.add_gate("DETECTOR", expr="rec[1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[1]", label=" spaced ")
    text = str(DetectorErrorModel.from_circuit(c))
    assert "TABLE" in text
    assert _same(tmp_path, text)[0] == "ok"
    assert _taken(text)


HEADER = "DIMENSION 3\nDETECTORS 3\nOBSERVABLES 1\n"
TABLE = "TABLE T0 2 0.1:1,0 0.2:0,2\n"


@pytest.mark.parametrize("body", [
    "", "ERROR(0.1) D0=1", "ERROR(0.1) D0=1 | D1=2 L0=1 # N1 q0", "ERROR( 0.5 )D0=1", "ERROR(1) D0=4",
    "ERROR(0) D0=-1", "ERROR(nan) D0=1", "ERROR(inf) D0=1", "ERROR(-0.0) D0=1", "ERROR(1e-400) D0=1",
    "ERROR(1_0e-2) D0=1", "ERROR(٠.١) D0=1", "ERROR(2) D0=1", "ERROR(-0.1) D0=1", "ERROR() D0=1",
    "ERROR(x) D0=1", "ERROR(0.1 D0=1", "ERROR(0.1) D3=1", "ERROR(0.1) L1=1", "ERROR(0.1) D0=", "ERROR(0.1) D0",
    "ERROR(0.1) X0=1", "ERROR(0.1) D=1", "ERROR(0.1) D0=--1", "ERROR(0.1) D0=+1", "ERROR(0.1) D0=1.0",
    "ERROR(0.1) D0=1 D0=2", "ERROR(0.1) D1=1 D0=2 D1=1", "ERROR(0.1) D0=1 D0=1 D0=1", "ERROR(0.1) D0=0",
    "ERROR(0.1)", "ERROR(0.1) |", "ERROR(0.1) D0=1 |  | D1=1", "ERROR(0.1)\tD0=1\t", "ERROR(0.1) D0=1\xa0D1=1",
    "ERROR(0.1) D0=1 # é", "ERROR(0.1) D0=1 # é\xa0", "ERROR(0.1) D0=1 #\xa0é", "ERROR(0.1) D0=1 # a # b ",
    "ERROR(0.1)# c", "\xa0ERROR(0.1) D0=1", "  # \xa0 comment", "ERROR(0.1) D0=1\x0cERROR(0.1) D1=1",
    "ERROR(0.1) D0=1\u2028ERROR(0.1) D1=1", "ERROR(0.1) D0=1\x00", "ERROR(0.1) D0=99999999999999999999999",
    "ERROR (0.1) D0=1", "ERRORS(0.1) D0=1", "FOO", "APPROXIMATE", "APPROXIMATE now", "APPROXIMATE\nAPPROXIMATE",
    "APPROXIMATE # why", "DIMENSION 3", "DETECTORS 4", "DETECTOR D0 name", "DETECTOR D0", 'DETECTOR D0 "a # b"',
    'DETECTOR D0 "broken', "DETECTOR D3 x", "DETECTOR L0 x", "DETECTOR D-1 x", "DETECTOR", "DETECTOR D0 a\nDETECTOR D0 b",
    "DETECTOR D0 é", "DETECTOR D0 \xa0x", "DETECTOR D0 x\xa0", "DETECTOR\xa0D0 x", "LOGICAL_OBSERVABLE L0 n",
    "LOGICAL_OBSERVABLE L1 n", "DETECTOR D0 a b  c ",
])
def test_lines_after_the_header(tmp_path, body):
    _same(tmp_path, HEADER + body + "\n")
    _same(tmp_path, HEADER + body)
    _same(tmp_path, HEADER + body + "\r\nERROR(0.2) D2=2\r")


@pytest.mark.parametrize("body", [
    TABLE + "ERROR[T0] D0=1 | D1=1", TABLE + "ERROR[T0] D0=1 | 0", TABLE + "ERROR[T0] |", TABLE + "ERROR[T0] 0 | 0",
    TABLE + "ERROR[T0]  0  |D1=1 # s", TABLE + "ERROR[T0] D0=1", TABLE + "ERROR[T0] D0=1 | D1=1 | D2=1",
    TABLE + "ERROR[T1] D0=1 | D1=1", TABLE + "ERROR[T0 D0=1 | D1=1", TABLE + TABLE, "ERROR(0.1) D0=1\n" + TABLE,
    "ERROR(0.1)\n" + TABLE, "TABLE T0 3 0.1:1,0,0", "TABLE T0 2 0.1:1", "TABLE T0 2 0.1:3,0", "TABLE T0 2 x:1,0",
    "TABLE T0 2 0.9:1,0 0.9:0,1", "TABLE X 2 0.1:1,0", "TABLE T0 2", "TABLE T0 2 0.1:1,0 # c",
])
def test_table_lines(tmp_path, body):
    _same(tmp_path, HEADER + body + "\n")


@pytest.mark.parametrize("text", [
    "", "\n\n# x\n", "DETECTORS 1", "ERROR(0.1) D0=1\n" + HEADER, "APPROXIMATE\n" + HEADER, "DIMENSION 4",
    "DIMENSION 1", "DIMENSION 0", "DIMENSION x", "DIMENSION 3 3", "DIMENSION -3", "DIMENSION 3 # q",
    "DIMENSION#3", "DIMENSION 03", "DIMENSION " + "7" * 30, "DIMENSION 2147483629", "DIMENSION 3\nDETECTORS x",
    "DIMENSION 3\nDETECTORS 2\nDETECTORS 2", "DIMENSION 3\nERROR(0.1) D0=1\nDETECTORS 2",
    "DIMENSION 3\nDETECTORS 2\nERROR(0.1) L0=1", "\ufeffDIMENSION 3",
    "# (format: qdem v1)\nDIMENSION 3\nDETECTORS 1\nDETECTOR D0 \"q\"",
])
def test_whole_files(tmp_path, text):
    _same(tmp_path, text)
    _same(tmp_path, text, check_dimension_prime=False)


def test_broken_files(tmp_path):
    """Random damage to a written model: both readers accept the same and refuse with the same words."""
    model = DetectorErrorModel.from_circuit(_random_circuit(3, 2))
    c = Circuit(2, 3)
    c.add_gate("N1", 0, pauli_probs={"X": 0.01, "Z": 0.02})
    c.add_gate("M", 0)
    c.add_gate("DETECTOR", expr="rec[0]", label="d")
    texts = [str(model)[:2000], str(DetectorErrorModel.from_circuit(c))]
    rng = random.Random(0)
    pieces = ["#", "|", "=", "-", " ", "\n", "0", "9", "D", "L", "(", ")", "[", "]", "T", ".", "e", ":", ",", "\t",
              "\r", "\x1f", "\x0b", "é", "\xa0", "\u2028", "\x00", "ERROR", "TABLE", "DETECTOR", "DIMENSION 5"]
    for _ in range(3000):
        text = rng.choice(texts)
        for _ in range(rng.randrange(1, 4)):
            at = rng.randrange(len(text) + 1)
            cut = rng.randrange(3)
            text = text[:at] + rng.choice(pieces + [""]) + text[at + cut:]
        _same(tmp_path, text)
