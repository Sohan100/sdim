"""
sdim._shots: at q = 2 the bytes of Stim's writers and the answers of Stim's readers; at q > 2 round
trips; and in both, the same bytes and errors with and without sdim._native.
"""

import contextlib
import os
import random
import threading

import numpy as np
import pytest

from sdim import Circuit, Program, _backend, _shots
from sdim._shots import (FORMATS, ShotFileError, ShotReader, ShotWriter, convert_shots, iter_shots, read_shots,
                         sample_to_file, write_shots)

QUDITS = (3, 5, 7, 257, 65537, 2147483629)
MODES = [True, False]


def head(q, format, columns):
    return b"" if q == 2 else b"sdim-shots 1 q=%d format=%s columns=%d\n" % (q, format.encode(), columns)


def tail(q, shots):
    return b"" if q == 2 else b"sdim-end rows=%020d\n" % shots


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
                write_shots(path, data, format, dimension=q, **counts)
                expected = data            # with no columns too: the end marker counts the shots
                for asked in (q, None):
                    got = read_shots(path, format, dimension=asked, **counts)
                    np.testing.assert_array_equal(got, expected)
                    assert got.dtype == (np.uint16 if 256 < q <= 65536 else np.uint32 if q > 65536 else np.uint8)
            files.append(path.read_bytes())
        assert files[0] == files[1] and files[0].startswith(head(q, format, columns))


def test_the_qudit_layouts(tmp_path):
    path = tmp_path / "f"
    data = np.array([[0, 3, 0, 6], [0, 0, 0, 0]])
    counts = dict(num_measurements=1, num_detectors=2, num_observables=1)
    bodies = {"01": b"0,3,0,6\n0,0,0,0\n", "hits": b"1=3,3=6\n\n", "dets": b"shot D0=3 L0=6\nshot\n",
              "b8": b"\0\3\0\6\0\0\0\0", "r8": b"\1\3\1\6\0\4"}
    for format, body in bodies.items():
        write_shots(path, data, format, dimension=7, **counts)
        assert path.read_bytes() == head(7, format, 4) + body + tail(7, 2)
    write_shots(path, np.array([[5]] + [[0]] * 63), "ptb64", dimension=7)
    assert path.read_bytes() == (head(7, "ptb64", 1) + (1).to_bytes(8, "little") + bytes(8) + (1).to_bytes(8, "little")
                                 + tail(7, 64))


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
            blob = head(q, format, columns) + bytes(rng.randrange(256) for _ in range(rng.randrange(60)))
            blob += tail(q, rng.randrange(4))
        else:
            write_shots(path, table(trial, shots, columns, q), format, dimension=q, **counts)
            blob = path.read_bytes()
            if q != 2 and trial % 2:          # damage between the header and the end marker
                start, stop = len(head(q, format, columns)), len(blob) - len(tail(q, 0))
                blob = blob[:start] + _damaged(rng, blob[start:stop]) + blob[stop:]
            else:
                blob = _damaged(rng, blob)
        path.write_bytes(blob)
        results = []
        for native in MODES:
            with mode(native):
                results.append(_outcome(lambda: read_shots(path, format, dimension=q, **counts)))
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
            read_shots(path, format, dimension=q, num_measurements=columns)
        return str(caught.value).removeprefix(f"{path}: ")

    def at5(body, format):
        """The error of a q = 5 file with this body; a byte offset counts from the end of the header."""
        message = error(head(5, format, 3) + body + tail(5, 1), format, 5)
        if message.startswith("byte "):
            number, rest = message.removeprefix("byte ").split(":", 1)
            return f"byte {int(number) - len(head(5, format, 3))}:{rest}"
        return message

    with mode(native):
        assert error(b"101\n1x1\n", "01").startswith("line 2: unexpected character b'x'")
        assert error(b"101\n10\n", "01") == "line 2: the line has 2 of 3 values."
        assert error(b"101\n1011\n", "01") == "line 2: the line has more than 3 values."
        assert at5(b"1,2,3\n1,2,5\n", "01") == "line 3: 5 is not a value here, with q = 5."
        assert at5(b"1,2,3,4\n", "01") == "line 2: the line has more than 3 values."
        assert error(b"0\n\n3\n", "hits") == "line 3: index 3 is past the last column."
        assert at5(b"0=1,0=2\n", "hits") == "line 2: column 0 is named twice."
        assert error(b"shot\nshot M9\n", "dets") == "line 2: index 9 is past the last column."
        assert error(b"shot\nshot M1", "dets", 2, 1) == "line 2: index 1 is past the last column."
        assert at5(b"shot M1=", "dets") == "line 2: the file ends inside a shot."
        assert error(b"\x07\x07\x07", "b8", columns=12) == "byte 2: the file ends inside a shot of 2 bytes."
        assert at5(b"\x00\x01\x05", "b8") == "byte 2: 5 is not a value here, with q = 5."
        assert at5(b"\x00\x01\x04\x00", "b8") == "byte 3: the file ends inside a shot of 3 bytes."
        assert error(b"\x03\x01", "r8") == "byte 1: the file ends inside a shot."
        assert error(b"\x03\x09", "r8") == "byte 1: a run of zeros ends at column 9, past the 3 columns."
        assert error(bytes(25), "ptb64") == "byte 24: the file ends inside a group of 64 shots, 24 bytes."
        assert error(b"101\n", "01", 5).startswith('line 1: a file with q > 2 starts with a line "sdim-shots')
        good = head(7, "01", 3) + tail(7, 0)
        assert error(good, "01", 5) == "line 1: the file has q=7, and dimension=5 was asked for."
        assert error(good, "hits", 7) == "line 1: the file has format=01, and hits was asked for."
        assert error(good, "01", 7, 4) == "line 1: the file has columns=3, and 4 were asked for."
        assert error(good.replace(b"shots 1", b"shots 2"), "01", 7).startswith("line 1: the file is version 2")
        for format in ("01", "dets", "hits"):
            assert error(head(7, format, 3), format).startswith("line 1: the file starts with sdim-shots")
        marker = "the file does not end with its end marker"
        assert marker in error(head(7, "01", 3) + b"1,2,3\n", "01", 7)
        more = error(head(7, "01", 3) + b"1,2,3\n" + tail(7, 2), "01", 7)
        assert more == "the file holds 1 shots and its end marker says 2."


@pytest.mark.parametrize("native", MODES)
@pytest.mark.parametrize("format", FORMATS)
def test_two_files_put_together(tmp_path, native, format):
    """Also where the second header would read as data: q = 127, one column, one byte per value."""
    path = tmp_path / "f"
    with mode(native):
        for q, columns in ((7, 3), (127, 1), (127, 0), (65537, 2)):
            data = table(2, 64, columns, q, 1.0)
            write_shots(path, data, format, dimension=q, num_measurements=columns)
            one = path.read_bytes()
            for blob in (one + one, one + one[len(head(q, format, columns)):]):
                path.write_bytes(blob)
                with pytest.raises(ShotFileError):
                    read_shots(path, format, dimension=q, num_measurements=columns)
                with pytest.raises(ShotFileError):
                    list(iter_shots(path, format, dimension=q, num_measurements=columns, chunk_shots=7))


@pytest.mark.parametrize("native", MODES)
@pytest.mark.parametrize("format", FORMATS)
def test_a_file_cut_anywhere_fails(tmp_path, native, format):
    path = tmp_path / "f"
    with mode(native):
        for q, columns in ((3, 5), (127, 1), (3, 0), (65537, 2)):
            data = table(3, 64, columns, q, 0.5)
            write_shots(path, data, format, dimension=q, num_measurements=columns)
            whole = path.read_bytes()
            np.testing.assert_array_equal(read_shots(path, format, dimension=q, num_measurements=columns), data)
            for length in range(len(whole)):
                path.write_bytes(whole[:length])
                with pytest.raises(ShotFileError):
                    read_shots(path, format, dimension=q, num_measurements=columns)


def test_a_writer_that_fails_leaves_no_marker(tmp_path):
    path = tmp_path / "f"
    with pytest.raises(RuntimeError):
        with ShotWriter(path, "01", num_measurements=1, dimension=3) as writer:
            writer.write([[1]])
            raise RuntimeError
    with pytest.raises(ShotFileError, match="end marker"):
        read_shots(path, "01", num_measurements=1, dimension=3)


@pytest.mark.parametrize("format", FORMATS)
def test_reading_from_a_pipe(tmp_path, format):
    if not hasattr(os, "mkfifo"):
        pytest.skip("needs named pipes")
    path, pipe = tmp_path / "f", tmp_path / "pipe"
    os.mkfifo(pipe)
    for q, columns in ((2, 9), (7, 9), (7, 0)):
        data = table(4, 128, columns, q, 0.3)
        write_shots(path, data, format, dimension=q, num_measurements=columns)
        whole = path.read_bytes()
        expected = data[:0] if q == 2 and format in ("b8", "ptb64") and not columns else data
        for blob in (whole, whole[:-3]):
            thread = threading.Thread(target=lambda: pipe.write_bytes(blob))
            thread.start()
            if blob == whole:
                got = read_shots(pipe, format, dimension=q, num_measurements=columns)
                np.testing.assert_array_equal(got, expected)
            elif q != 2:
                with pytest.raises(ShotFileError):
                    read_shots(pipe, format, dimension=q, num_measurements=columns)
            else:
                pipe.read_bytes()
            thread.join()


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
            with ShotWriter(path, format, dimension=q, **counts) as writer:
                for start in (0, 1, 2, 65, 100):
                    stop = {0: 1, 1: 2, 2: 65, 65: 100, 100: 192}[start]
                    writer.write(data[start:stop])
            blob = path.read_bytes()
            write_shots(out, data, format, dimension=q, **counts)
            assert out.read_bytes() == blob
            for size in (1, 63, 64, 65, 1000):
                chunks = list(iter_shots(path, format, dimension=q, chunk_shots=size, **counts))
                assert [c.shape[0] for c in chunks] == [size] * (192 // size) + [192 % size] * bool(192 % size)
                np.testing.assert_array_equal(np.concatenate(chunks), data)
            dets, logicals = read_shots(path, format, dimension=q, separate_observables=True, **counts)
            assert dets.shape == (192, 60) and logicals.shape == (192, 10)
            path.write_bytes(blob[:-3] + b"\xff\xfe\xfd\xfc")
            with pytest.raises(ShotFileError) as whole:
                read_shots(path, format, dimension=q, **counts)
            with pytest.raises(ShotFileError) as pieces:
                list(iter_shots(path, format, dimension=q, chunk_shots=1, **counts))
            assert str(pieces.value) == str(whole.value)


@pytest.mark.parametrize("q", [2, 5])
def test_conversion(tmp_path, q):
    data = table(3, 128, 77, q, 0.2)
    counts = dict(num_detectors=70, num_observables=7)
    first, second, third = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for one in FORMATS:
        write_shots(first, data, one, dimension=q, **counts)
        for two in FORMATS:
            assert convert_shots(first, one, second, two, dimension=q, chunk_shots=37, **counts) == 128
            write_shots(third, data, two, dimension=q, **counts)
            assert second.read_bytes() == third.read_bytes()
    write_shots(first, data[:65], "01", dimension=q, **counts)
    before = second.read_bytes()
    with pytest.raises(ValueError, match="multiple of 64"):
        convert_shots(first, "01", second, "ptb64", dimension=q, **counts)
    assert second.read_bytes() == before and len(list(tmp_path.iterdir())) == 3
    with pytest.raises(ValueError, match="over its input"):
        convert_shots(first, "01", first, "b8", dimension=q, **counts)


def test_writer_checks(tmp_path):
    path = tmp_path / "f"
    with pytest.raises(ValueError, match=r"data\[0, 1\] is 2, which is not a residue mod 2"):
        write_shots(path, [[0, 2]], "01")
    with pytest.raises(ValueError, match=r"data\[1, 0\] is -1"):
        write_shots(path, [[0, 0], [-1, 0]], "b8", dimension=5)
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
    write_shots(path, [[2]], "01", dimension=3)
    with pytest.raises(ValueError, match="needs qubits"):
        read_shots(path, "01", num_measurements=1, dimension=3, bit_packed=True)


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
            np.testing.assert_array_equal(read_shots(main, format, dimension=q, num_detectors=3), detectors)
            seeded(lambda: sample_to_file(circuit, shots, main, format, obs_path=obs, obs_format=format,
                                          chunk_size=chunk_size))
            np.testing.assert_array_equal(read_shots(main, format, dimension=q, num_detectors=3), detectors)
            np.testing.assert_array_equal(read_shots(obs, format, dimension=q, num_observables=2), logicals)
            seeded(lambda: sample_to_file(Program(circuit), shots, main, format, append_observables=True))
            np.testing.assert_array_equal(read_shots(main, format, dimension=q, num_detectors=3, num_observables=2),
                                          np.concatenate((detectors, logicals), axis=1))
        seeded(lambda: sample_to_file(circuit, shots, main, format, measurements=True))
        # sample_measurements has a column per RESET too, the first of each round's two.
        kept = [1, 3, 5, 6, 7]
        np.testing.assert_array_equal(read_shots(main, format, dimension=q, num_measurements=5), records[:, kept])
    with pytest.raises(ValueError, match="multiple of 64"):
        sample_to_file(circuit, 65, main, "ptb64")
    sample_to_file(circuit, 0, main, "b8")
    assert read_shots(main, "b8", dimension=q, num_detectors=3).shape == (0, 3)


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


def _failing_program(monkeypatch, after):
    """iter_detectors gives `after` chunks and then raises."""
    real = Program.iter_detectors

    def broken(self, *args, **kwargs):
        for count, chunk in enumerate(real(self, *args, **kwargs)):
            if count == after:
                raise RuntimeError("stopped")
            yield chunk
    monkeypatch.setattr(Program, "iter_detectors", broken)


def test_a_failed_sample_leaves_no_complete_file(tmp_path, monkeypatch):
    main, obs = tmp_path / "d", tmp_path / "o"
    _failing_program(monkeypatch, 2)
    with pytest.raises(RuntimeError):
        sample_to_file(_noisy(3), 1000, main, obs_path=obs, chunk_size=100)
    for path, counts in ((main, dict(num_detectors=3)), (obs, dict(num_observables=2))):
        with pytest.raises(ShotFileError, match="end marker"):
            read_shots(path, "01", dimension=3, **counts)


def test_one_path_for_both_files_is_refused(tmp_path):
    main, link, hard = tmp_path / "d", tmp_path / "link", tmp_path / "hard"
    for obs in (main, str(tmp_path) + "/./d"):
        with pytest.raises(ValueError, match="same file"):
            sample_to_file(_noisy(2), 4, main, obs_path=obs)
    main.write_bytes(b"kept")
    link.symlink_to(main)
    os.link(main, hard)
    for obs in (link, hard):
        with pytest.raises(ValueError, match="same file"):
            sample_to_file(_noisy(2), 4, main, obs_path=obs)
    assert main.read_bytes() == b"kept"


def test_convert_leaves_the_target_as_it_was(tmp_path):
    source, target, link = tmp_path / "s", tmp_path / "t", tmp_path / "l"
    source.write_bytes(b"101\n1x1\n")
    target.write_bytes(b"kept")
    target.chmod(0o640)
    link.symlink_to(target)
    for out in (target, link, tmp_path / "new"):
        with pytest.raises(ShotFileError):
            convert_shots(source, "01", out, "b8", num_measurements=3)
    assert target.read_bytes() == b"kept" and link.is_symlink()
    assert sorted(path.name for path in tmp_path.iterdir()) == ["l", "s", "t"]
    source.write_bytes(b"101\n")
    assert convert_shots(source, "01", link, "b8", num_measurements=3) == 1
    assert link.is_symlink() and target.read_bytes() == b"\5"
    if os.name == "posix":
        assert target.stat().st_mode & 0o777 == 0o640


@pytest.mark.parametrize("good", [True, False])
def test_convert_to_a_pipe_keeps_the_pipe(tmp_path, good):
    if not hasattr(os, "mkfifo"):
        pytest.skip("needs named pipes")
    source, pipe = tmp_path / "s", tmp_path / "pipe"
    source.write_bytes(b"101\n" if good else b"101\n1x1\n")
    os.mkfifo(pipe)
    got = []
    thread = threading.Thread(target=lambda: got.append(pipe.read_bytes()))
    thread.start()
    if good:
        convert_shots(source, "01", pipe, "b8", num_measurements=3)
    else:
        with pytest.raises(ShotFileError):
            convert_shots(source, "01", pipe, "b8", num_measurements=3)
    thread.join()
    assert pipe.is_fifo() and (not good or got == [b"\5"])


@pytest.mark.parametrize("format", ["b8", "ptb64"])
def test_a_marker_that_counts_too_many_empty_shots(tmp_path, format):
    path = tmp_path / "f"
    path.write_bytes(head(3, format, 0) + b"sdim-end rows=" + b"9" * 20 + b"\n")
    for read in (lambda: read_shots(path, format, dimension=3), lambda: list(iter_shots(path, format, dimension=3)),
                 lambda: convert_shots(path, format, tmp_path / "g", "01", dimension=3)):
        with pytest.raises(ShotFileError, match="at most"):
            read()
    path.write_bytes(head(3, format, 0) + tail(3, 2 ** 32))
    assert read_shots(path, format, dimension=3).shape == (2 ** 32, 0)


@pytest.mark.parametrize("native", MODES)
@pytest.mark.parametrize("format, blob, what", [
    ("r8", b"\xff" * 4000, "byte 0: a run of zeros ends at column 255, past the 3 columns."),
    ("hits", b"1," * 4000, "line 1: a shot of more than"),
    ("dets", b"shot" + b" M1" * 4000, "line 1: a shot of more than"),
    ("dets", b"\n" * 8000, "line 1: a shot of more than"),
])
def test_one_shot_has_a_limit(tmp_path, monkeypatch, native, format, blob, what):
    monkeypatch.setattr(_shots, "_BLOCK", 64)
    monkeypatch.setattr(_shots, "_SHOT_BYTES", 1000)
    path = tmp_path / "f"
    path.write_bytes(blob)
    with mode(native), pytest.raises(ShotFileError, match=what.replace("(", "\\(")):
        read_shots(path, format, num_measurements=3)


@pytest.mark.parametrize("native", MODES)
@pytest.mark.parametrize("digits", [19, 20, 40])
def test_both_routes_name_the_same_long_number(tmp_path, native, digits):
    path = tmp_path / "f"
    path.write_bytes(b"9" * digits + b"\n")
    with mode(native), pytest.raises(ShotFileError, match=f"index {1 << 60} is past"):
        read_shots(path, "hits", num_measurements=3)


def test_convert_refuses_a_read_only_target(tmp_path, monkeypatch):
    source, target = tmp_path / "s", tmp_path / "t"
    source.write_bytes(b"101\n")
    target.write_bytes(b"kept")
    target.chmod(0o444)
    # os.access answers True to root whatever the mode, so answer here as for an ordinary user.
    monkeypatch.setattr(os, "access", lambda path, mode: bool(os.stat(path).st_mode & 0o200))
    with pytest.raises(PermissionError):
        convert_shots(source, "01", target, "b8", num_measurements=3)
    assert target.read_bytes() == b"kept" and sorted(p.name for p in tmp_path.iterdir()) == ["s", "t"]


@pytest.mark.skipif(os.name != "posix", reason="needs file modes")
def test_convert_keeps_a_private_target_private_while_it_writes(tmp_path, monkeypatch):
    source, target = tmp_path / "s", tmp_path / "t"
    source.write_bytes(b"101\n")
    target.write_bytes(b"old")
    target.chmod(0o600)
    modes = []
    real = ShotWriter.write

    def watched(self, data, **kwargs):
        modes.append(os.stat(self.path).st_mode & 0o777)
        real(self, data, **kwargs)
    monkeypatch.setattr(ShotWriter, "write", watched)
    previous = os.umask(0o022)
    try:
        convert_shots(source, "01", target, "b8", num_measurements=3)
        assert modes == [0o600] and target.stat().st_mode & 0o777 == 0o600
        convert_shots(source, "01", tmp_path / "new", "b8", num_measurements=3)
        assert (tmp_path / "new").stat().st_mode & 0o777 == 0o644
    finally:
        os.umask(previous)


def test_an_interrupt_leaves_no_temporary_file(tmp_path, monkeypatch):
    source = tmp_path / "s"
    source.write_bytes(b"101\n")

    def interrupted(self, *args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(ShotWriter, "__init__", interrupted)
    with pytest.raises(KeyboardInterrupt):
        convert_shots(source, "01", tmp_path / "t", "b8", num_measurements=3)
    assert [p.name for p in tmp_path.iterdir()] == ["s"]


def test_convert_to_a_long_name(tmp_path):
    source, target = tmp_path / "s", tmp_path / ("x" * 250)
    source.write_bytes(b"101\n")
    for _ in range(2):
        assert convert_shots(source, "01", target, "b8", num_measurements=3) == 1
    assert target.read_bytes() == b"\5"
