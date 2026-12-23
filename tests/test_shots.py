"""
sdim._shots: at q = 2 the bytes of Stim's writers and the answers of Stim's readers; at q > 2 round
trips; and in both, the same bytes and errors with and without sdim._native.
"""

import contextlib
import random

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _shots
from sdim._shots import (FORMATS, ShotFileError, ShotReader, ShotWriter, convert_shots, iter_shots, read_shots,
                         sample_to_file, write_shots)

QUDITS = (3, 5, 7, 257, 65537, 2147483629)
MODES = [True, False]


def mode(native):
    return contextlib.nullcontext() if native else _backend._without_native()


def table(seed, shots, columns, q=2, density=None):
    rng = np.random.default_rng(seed)
    density = rng.choice([0.0, 0.02, 0.5, 1.0]) if density is None else density
    values = rng.integers(1, q, (shots, columns)) * (rng.random((shots, columns)) < density)
    return values.astype(np.uint32)


def counts_of(columns, seed):
    """The columns as measurements, or as detectors and observables, as Stim's writer takes them."""
    if seed % 2:
        return dict(num_measurements=columns)
    observables = min(columns, seed % 5)
    return dict(num_detectors=columns - observables, num_observables=observables)


@pytest.mark.parametrize("native", MODES)
@pytest.mark.parametrize("format", FORMATS)
def test_stim_bytes(tmp_path, native, format):
    stim = pytest.importorskip("stim")
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    with mode(native):
        for seed, columns in enumerate([0, 1, 7, 8, 9, 63, 64, 65, 129, 254, 255, 256, 509, 510, 511, 1000]):
            for shots in (0, 1, 64, 65, 192):
                if format == "ptb64" and shots % 64:
                    continue
                data = table(seed * 1000 + shots, shots, columns).astype(bool)
                counts = counts_of(columns, seed)
                stim.write_shot_data_file(data=data, path=str(theirs), format=format, **counts)
                write_shots(ours, data, format, **counts)
                expected = theirs.read_bytes()
                assert ours.read_bytes() == expected, (columns, shots)
                if format in ("b8", "ptb64") and not columns:
                    shots_read = 0             # such a file holds no bytes, and so no shots
                else:
                    shots_read = shots
                got = read_shots(theirs, format, dtype=bool, **counts)
                np.testing.assert_array_equal(got, data[:shots_read])
                packed = read_shots(theirs, format, bit_packed=True, **counts)
                np.testing.assert_array_equal(packed, np.packbits(data[:shots_read], axis=1, bitorder="little"))
                if columns:
                    packed = np.packbits(data, axis=1, bitorder="little").reshape(shots, (columns + 7) // 8)
                    if columns % 8 and shots:
                        packed[:, -1] |= np.uint8((255 << columns % 8) & 255)
                    write_shots(ours, packed, format, bit_packed=True, **counts)
                    assert ours.read_bytes() == expected


def _outcome(function):
    try:
        return function(), None
    except (ValueError, ShotFileError) as error:
        return None, str(error)


def _damaged(rng, good):
    data = bytearray(good)
    for _ in range(rng.choice([1, 1, 2, 4])):
        kind = rng.randrange(5)
        at = rng.randrange(len(data) + 1)
        byte = rng.choice(b"0123456789,:shotMDL \t\r\n-q=" + bytes([0, 1, 254, 255, rng.randrange(256)]))
        if kind == 0:
            data.insert(at, byte)
        elif kind == 1 and data:
            del data[at % len(data)]
        elif kind == 2 and data:
            data[at % len(data)] = byte
        elif kind == 3:
            data = data[:at]
        else:
            data += data[:at]
    return bytes(data)


@pytest.mark.parametrize("format", FORMATS)
def test_readers_answer_as_stim_does(tmp_path, format):
    """Damaged and random files: both readers accept and give the same shots, or both refuse."""
    stim = pytest.importorskip("stim")
    path = tmp_path / "file"
    rng = random.Random(FORMATS.index(format))
    accepted = refused = 0
    for trial in range(2500):
        columns = rng.choice([1, 2, 3, 8, 9, 11, 65, 300])
        counts = counts_of(columns, rng.randrange(10))
        shots = 64 if format == "ptb64" else rng.choice([0, 1, 2, 5])
        if trial % 10 == 0:
            blob = bytes(rng.randrange(256) for _ in range(rng.randrange(40)))
        else:
            write_shots(path, table(trial, shots, columns).astype(bool), format, **counts)
            blob = _damaged(rng, path.read_bytes())
        path.write_bytes(blob)
        theirs, their_error = _outcome(lambda: stim.read_shot_data_file(path=str(path), format=format, **counts))
        results = []
        for native in MODES:
            with mode(native):
                results.append(_outcome(lambda: read_shots(path, format, dtype=bool, **counts)))
        assert results[0][1] == results[1][1], (format, columns, blob)
        ours, our_error = results[0]
        if their_error is None:
            assert our_error is None, (format, columns, counts, blob, our_error)
            np.testing.assert_array_equal(ours, theirs.reshape(-1, columns), err_msg=repr(blob))
            np.testing.assert_array_equal(results[1][0], ours)
            accepted += 1
        else:
            assert our_error is not None, (format, columns, counts, blob, their_error)
            assert ("line " in our_error) == (format in ("01", "hits", "dets")), our_error
            refused += 1
    assert accepted > 100 and refused > 100 or format == "dets" and accepted > 20


@pytest.mark.parametrize("format", FORMATS)
@pytest.mark.parametrize("q", QUDITS)
def test_round_trip_of_qudits(tmp_path, q, format):
    for seed, columns in enumerate([0, 1, 5, 63, 64, 65, 300, 600]):
        shots = 128 if format == "ptb64" else [0, 1, 3, 64, 65, 130, 7, 2][seed]
        data = table(seed, shots, columns, q)
        counts = counts_of(columns, seed)
        files = []
        for native in MODES:
            path = tmp_path / f"{native}"
            with mode(native):
                write_shots(path, data, format, q=q, **counts)
                expected = data[:0] if format in ("b8", "ptb64") and not columns else data
                for asked in (q, "file"):
                    got = read_shots(path, format, q=asked, **counts)
                    np.testing.assert_array_equal(got, expected)
                    assert got.dtype == (np.uint16 if 256 < q <= 65536 else np.uint32 if q > 65536 else np.uint8)
            files.append(path.read_bytes())
        assert files[0] == files[1] and files[0].startswith(b"q=%d\n" % q)


def test_the_qudit_layouts(tmp_path):
    path = tmp_path / "f"
    data = np.array([[0, 3, 0, 6], [0, 0, 0, 0]])
    counts = dict(num_measurements=1, num_detectors=2, num_observables=1)
    expected = {"01": b"q=7\n0,3,0,6\n0,0,0,0\n", "hits": b"q=7\n1:3,3:6\n\n",
                "dets": b"q=7\nshot D0:3 L0:6\nshot\n", "b8": b"q=7\n\0\3\0\6\0\0\0\0",
                "r8": b"q=7\n\1\3\1\6\0\4"}
    for format, blob in expected.items():
        write_shots(path, data, format, q=7, **counts)
        assert path.read_bytes() == blob
    write_shots(path, np.array([[5]] + [[0]] * 63), "ptb64", q=7)
    assert path.read_bytes() == b"q=7\n" + (1).to_bytes(8, "little") + bytes(8) + (1).to_bytes(8, "little")


@pytest.mark.parametrize("format", FORMATS)
@pytest.mark.parametrize("q", [2, 3, 65537])
def test_damaged_and_random_bytes_at_every_q(tmp_path, q, format):
    path = tmp_path / "file"
    rng = random.Random(q * 10 + FORMATS.index(format))
    for trial in range(600):
        columns = rng.choice([0, 1, 3, 9, 300])
        shots = 64 if format == "ptb64" else rng.choice([0, 1, 4])
        counts = counts_of(columns, rng.randrange(10))
        if trial % 5 == 0:
            blob = (b"" if q == 2 else b"q=%d\n" % q) + bytes(rng.randrange(256) for _ in range(rng.randrange(60)))
        else:
            write_shots(path, table(trial, shots, columns, q), format, q=q, **counts)
            blob = _damaged(rng, path.read_bytes())
        path.write_bytes(blob)
        results = []
        for native in MODES:
            with mode(native):
                results.append(_outcome(lambda: read_shots(path, format, q=q, **counts)))
        assert results[0][1] == results[1][1], blob
        if results[0][1] is None:
            np.testing.assert_array_equal(results[0][0], results[1][0])
            assert not results[0][0].size or int(results[0][0].max()) < q


@pytest.mark.parametrize("native", MODES)
def test_errors_name_the_line_or_byte(tmp_path, native):
    path = tmp_path / "f"

    def error(blob, format, q=2, columns=3):
        path.write_bytes(blob)
        with pytest.raises(ShotFileError) as caught:
            read_shots(path, format, q=q, num_measurements=columns)
        return str(caught.value).removeprefix(f"{path}: ")

    with mode(native):
        assert error(b"101\n1x1\n", "01").startswith("line 2: unexpected character b'x'")
        assert error(b"101\n10\n", "01") == "line 2: the line has 2 of 3 values."
        assert error(b"101\n1011\n", "01") == "line 2: the line has more than 3 values."
        assert error(b"q=5\n1,2,3\n1,2,5\n", "01", 5) == "line 3: 5 is not a value here, with q = 5."
        assert error(b"q=5\n1,2,3,4\n", "01", 5) == "line 2: the line has more than 3 values."
        assert error(b"0\n\n3\n", "hits") == "line 3: index 3 is past the last column."
        assert error(b"q=5\n0:1,0:2\n", "hits", 5) == "line 2: column 0 is named twice."
        assert error(b"shot\nshot M9\n", "dets") == "line 2: index 9 is past the last column."
        assert error(b"shot\nshot M1", "dets", 2, 1) == "line 2: index 1 is past the last column."
        assert error(b"q=5\nshot M1:", "dets", 5) == "line 2: the file ends inside a shot."
        assert error(b"\x07\x07\x07", "b8", columns=12) == "byte 2: the file ends inside a shot of 2 bytes."
        assert error(b"q=5\n\x00\x01\x05", "b8", 5) == "byte 6: 5 is not a value here, with q = 5."
        assert error(b"\x03\x01", "r8") == "byte 1: the file ends inside a shot."
        assert error(b"\x03\x09", "r8") == "byte 1: a run of zeros ends at column 9, past the 3 columns."
        assert error(bytes(25), "ptb64") == "byte 24: the file ends inside a group of 64 shots, 24 bytes."
        assert error(b"101\n", "01", 5).startswith("line 1: a file with q > 2 starts with a line q=...")
        assert error(b"q=7\n", "01", 5) == "line 1: the file has q=7, and q=5 was asked for."
        assert error(b"q=7\n1,2,3\n", "01").endswith("(a file with q > 2? pass q).")


@pytest.mark.parametrize("native", MODES)
@pytest.mark.parametrize("q", [2, 7])
def test_pieces(tmp_path, monkeypatch, native, q):
    """Blocks far shorter than a shot, and every size of piece, give the same shots and errors."""
    monkeypatch.setattr(_shots, "_BLOCK", 5)
    path, out = tmp_path / "f", tmp_path / "g"
    data = table(1, 192, 70, q, 0.4)
    counts = dict(num_detectors=60, num_observables=10)
    with mode(native):
        for format in FORMATS:
            with ShotWriter(path, format, q=q, **counts) as writer:
                for start in (0, 1, 2, 65, 100):
                    stop = {0: 1, 1: 2, 2: 65, 65: 100, 100: 192}[start]
                    writer.write(data[start:stop])
            blob = path.read_bytes()
            write_shots(out, data, format, q=q, **counts)
            assert out.read_bytes() == blob
            for size in (1, 63, 64, 65, 1000):
                chunks = list(iter_shots(path, format, q=q, chunk_shots=size, **counts))
                assert [c.shape[0] for c in chunks] == [size] * (192 // size) + [192 % size] * bool(192 % size)
                np.testing.assert_array_equal(np.concatenate(chunks), data)
            dets, logicals = read_shots(path, format, q=q, separate_observables=True, **counts)
            assert dets.shape == (192, 60) and logicals.shape == (192, 10)
            path.write_bytes(blob[:-3] + b"\xff\xfe\xfd\xfc")
            with pytest.raises(ShotFileError) as whole:
                read_shots(path, format, q=q, **counts)
            with pytest.raises(ShotFileError) as pieces:
                list(iter_shots(path, format, q=q, chunk_shots=1, **counts))
            assert str(pieces.value) == str(whole.value)


@pytest.mark.parametrize("q", [2, 5])
def test_conversion(tmp_path, q):
    data = table(3, 128, 77, q, 0.2)
    counts = dict(num_detectors=70, num_observables=7)
    first, second, third = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for one in FORMATS:
        write_shots(first, data, one, q=q, **counts)
        for two in FORMATS:
            assert convert_shots(first, one, second, two, q=q, chunk_shots=37, **counts) == 128
            write_shots(third, data, two, q=q, **counts)
            assert second.read_bytes() == third.read_bytes()
    write_shots(first, data[:65], "01", q=q, **counts)
    with pytest.raises(ValueError, match="multiple of 64"):
        convert_shots(first, "01", second, "ptb64", q=q, **counts)
    assert not second.exists()
    with pytest.raises(ValueError, match="over its input"):
        convert_shots(first, "01", first, "b8", q=q, **counts)


def test_writer_checks(tmp_path):
    path = tmp_path / "f"
    with pytest.raises(ValueError, match=r"data\[0, 1\] is 2, which is not a residue mod 2"):
        write_shots(path, [[0, 2]], "01")
    with pytest.raises(ValueError, match=r"data\[1, 0\] is -1"):
        write_shots(path, [[0, 0], [-1, 0]], "b8", q=5)
    with pytest.raises(ValueError, match="dets needs"):
        write_shots(path, [[0, 1]], "dets")
    with pytest.raises(ValueError, match="must have 3 columns"):
        write_shots(path, [[0, 1]], "01", num_measurements=3)
    with pytest.raises(ValueError, match="column counts"):
        write_shots(path, np.zeros((1, 1), np.uint8), "b8", bit_packed=True)
    with pytest.raises(ValueError, match="format must be"):
        write_shots(path, [[0]], "csv")
    with pytest.raises(ValueError, match="integer or bool"):
        write_shots(path, [[0.5]], "01")
    write_shots(path, [[2]], "01", q=3)
    with pytest.raises(ValueError, match="needs qubits"):
        read_shots(path, "01", num_measurements=1, q=3, bit_packed=True)


def _noisy(q):
    circuit = Circuit(3, q)
    for _ in range(3):
        circuit.add_gate("N1", [0, 1, 2], prob=0.2)
        circuit.add_gate("CNOT", 0, 2)
        circuit.add_gate("CNOT", 1, 2)
        circuit.add_gate("RESET", 1)
        circuit.add_gate("M", 2)
        circuit.add_gate("DETECTOR", expr="rec[-1]")
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + rec[-2]")
    return circuit


@pytest.mark.parametrize("q", [2, 3, 7])
def test_samples_to_files(tmp_path, q):
    circuit = _noisy(q)
    main, obs = tmp_path / "d", tmp_path / "o"

    def seeded(function):
        random.seed(5)
        np.random.seed(5)
        return function()

    for format in FORMATS:
        shots = 128 if format == "ptb64" else 301
        detectors, logicals = seeded(lambda: Program(circuit).sample_detectors(shots))
        records = seeded(lambda: Program(circuit).sample_measurements(shots))
        for chunk_size in (None, 64):
            seeded(lambda: sample_to_file(circuit, shots, main, format, chunk_size=chunk_size))
            np.testing.assert_array_equal(read_shots(main, format, q=q, num_detectors=3), detectors)
            seeded(lambda: sample_to_file(circuit, shots, main, format, obs_path=obs, obs_format=format,
                                          chunk_size=chunk_size))
            np.testing.assert_array_equal(read_shots(main, format, q=q, num_detectors=3), detectors)
            np.testing.assert_array_equal(read_shots(obs, format, q=q, num_observables=2), logicals)
            seeded(lambda: sample_to_file(Program(circuit), shots, main, format, append_observables=True))
            np.testing.assert_array_equal(read_shots(main, format, q=q, num_detectors=3, num_observables=2),
                                          np.concatenate((detectors, logicals), axis=1))
        seeded(lambda: sample_to_file(circuit, shots, main, format, measurements=True))
        # sample_measurements has a column per RESET too, the first of each round's two.
        kept = [1, 3, 5, 6, 7]
        np.testing.assert_array_equal(read_shots(main, format, q=q, num_measurements=5), records[:, kept])
    with pytest.raises(ValueError, match="multiple of 64"):
        sample_to_file(circuit, 65, main, "ptb64")
    sample_to_file(circuit, 0, main, "b8")
    assert read_shots(main, "b8", q=q, num_detectors=3).shape == (0, 3)


def test_samples_to_files_match_stim(tmp_path):
    """The dets and 01 layouts of a sampled file are those of Stim's sample_write."""
    stim = pytest.importorskip("stim")
    ours, theirs, ours_obs, theirs_obs = (tmp_path / name for name in "abcd")
    circuit = Circuit(2, 2)
    circuit.add_gate("M", [0, 1])
    circuit.add_gate("DETECTOR", expr="rec[-1] + 0")
    circuit.add_gate("DETECTOR", expr="rec[-2] + 1")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-2] + 1")
    noisy = stim.Circuit("R 0 1\nX_ERROR(1) 0\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n"
                         "OBSERVABLE_INCLUDE(0) rec[-2]").compile_detector_sampler()
    for format in FORMATS:
        noisy.sample_write(64, filepath=str(theirs), format=format, append_observables=True)
        sample_to_file(circuit, 64, ours, format, append_observables=True)
        assert ours.read_bytes() == theirs.read_bytes(), format
        noisy.sample_write(64, filepath=str(theirs), format=format, obs_out_filepath=str(theirs_obs),
                           obs_out_format=format)
        sample_to_file(circuit, 64, ours, format, obs_path=ours_obs, obs_format=format)
        assert ours.read_bytes() == theirs.read_bytes(), format
        assert ours_obs.read_bytes() == theirs_obs.read_bytes(), format
