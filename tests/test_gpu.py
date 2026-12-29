"""
The GPU code without a GPU: the driver of tests/gpu/driver.cpp runs the kernels on the CPU.

Each test of rows runs twice, with the kernels compiled as C++ and with the PTX that sdim ships, which tests/gpu/ptx_to_c.py
turns into C. What is left for a real GPU is its own compiler and its memory. benchmarks/gpu/perlmutter.sh looks at those.
"""

import ctypes
import dis
import gc
import importlib.util
import json
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import threading
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from sdim import Circuit, Program, _gpu, _gpu_events, _gpu_results, _gpu_xdem
from sdim import _frame_forward as forward
from sdim import _measurement_records as measurement_records
from sdim import _poisson_plan as rules
from sdim._backend import _without_native
from sdim._frame_forward import ForwardShots, plan_of
from sdim._gpu_events import EventArgs, EventTiles, GpuEventStream
from sdim._gpu_frames import GpuFrameStream, frame_plan, with_rounds
from sdim._gpu_records import _MOVES, GpuDenseStream, GpuRecordStream, RecordArgs, dense_plan, fold, record_plan
from sdim._gpu_results import ResultArgs
from sdim._poisson_build import build_plan
from sdim._poisson_kernel import EventStream
from sdim._poisson_rates import ONCE
from sdim.dem import DetectorErrorModel, ErrorMechanism, _stream_key

from .gpu.ptx_to_c import translate
from .test_frame_draws import random_circuit
from .test_frame_forward import surface_like
from .test_event_sampler import _random_model
from .test_signals import SIGNAL, _at_line
from .testdata import make_event_vectors as vectors

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("events", "frames", "records", "results", "xdem")
CXX = shutil.which("g++") or shutil.which("clang++")
CASES = json.loads(vectors.PATH.read_text(encoding="utf-8"))
needs_compiler = pytest.mark.skipif(CXX is None or not sys.platform.startswith("linux"), reason="needs g++ or clang++ on Linux")


@pytest.fixture(scope="session")
def libraries(tmp_path_factory):
    """The stand-in driver with the kernels from both sources."""
    at = tmp_path_factory.mktemp("gpu")
    for module in MODULES:
        (at / f"{module}.c").write_text(translate((ROOT / f"sdim/_gpu_ptx/{module}.ptx").read_text(encoding="ascii")))
    flags = [*os.environ.get("SDIM_TEST_GPU_FLAGS", "-O1").split(), "-fPIC", "-pthread"]
    made = {}
    for name, sources in {"source": [ROOT / f"native/src/gpu/{m}.cpp" for m in MODULES], "ptx": [f"{m}.c" for m in MODULES]}.items():
        objects = []
        for source in (*sources, ROOT / "tests/gpu/driver.cpp"):
            objects.append(at / f"{name}-{Path(source).stem}.o")
            language = ["-x", "c", "-Wno-overflow"] if str(source).endswith(".c") else ["-x", "c++", "-std=c++20"]
            subprocess.run([CXX, *flags, *language, "-c", at / source, "-o", objects[-1]], check=True)
        made[name] = str(at / f"lib{name}.so")
        subprocess.run([CXX, *flags, "-shared", *objects, "-o", made[name], "-ldl"], check=True)
    return made


@pytest.fixture(params=["source", "ptx"])
def gpu(request, libraries, monkeypatch):
    """GPU 0 of the stand-in driver, which must have everything back at the end."""
    use(monkeypatch, libraries[request.param])
    device = _gpu.device()
    held = device.driver.library.sdim_test_held
    before = held()
    yield device
    assert held() == before


@pytest.fixture
def driver(libraries, monkeypatch):
    """The stand-in driver, not asked for anything yet."""
    use(monkeypatch, libraries["source"])
    return monkeypatch


def use(monkeypatch, library):
    for name in ("ORDER", "THREADS", "MEMORY", "COUNT", "FAIL"):
        monkeypatch.delenv(f"SDIM_TEST_GPU_{name}", raising=False)
    monkeypatch.setattr(_gpu, "_LIBRARIES", (library,))
    monkeypatch.setattr(_gpu, "_found", None)
    monkeypatch.setattr(_gpu, "_process", None)


def on_gpu(dem, seed, device, stream=rules.DEM_STREAM):
    return EventTiles(build_plan(dem), _stream_key(seed), stream, device)


@needs_compiler
@pytest.mark.parametrize("case", CASES, ids=lambda case: f"{case['model']}-{case['q']}")
@pytest.mark.parametrize("order", ["0", "5"])
def test_a_gpu_gives_the_stored_rows(gpu, case, order, monkeypatch):
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", order)
    model, seed, first, shots = vectors.MODELS[case["model"]]
    drawn = on_gpu(model(case["q"]), seed, gpu)
    size = drawn.plan.shots
    begin = first // size
    rows = drawn.tiles(begin, -(-(first + shots) // size) - begin)
    drawn.close()
    if case["q"] == 2:
        rows = np.unpackbits(rows, axis=1, count=drawn.plan.width, bitorder="little")
    first -= begin * size
    assert vectors.digest(rows[first:first + shots]) == case["sha256"]


@needs_compiler
@pytest.mark.parametrize("q", [2, 3, 4, 5, 6, 127, 131, 251, 256, 257, 65521, 65537, 2147483629])
def test_random_models_give_the_rows_of_the_cpu(gpu, q, monkeypatch):
    """Every size of a value, composite q, tables, and items in any order on several threads."""
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "3")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    for seed in range(3):
        dem = _random_model(q, 40, 60, seed, most=5, tables=True)
        drawn = on_gpu(dem, seed, gpu, seed)
        rows = drawn.tiles(5, 3)
        drawn.close()
        assert rows.any()
        assert np.array_equal(rows, EventStream(dem, seed, seed).tiles(5, 3))


@needs_compiler
def test_the_pieces_of_a_call_do_not_show(gpu, monkeypatch):
    dem = _random_model(3, 40, 60, 1, tables=True)
    expected = EventStream(dem, 9).tiles(2, 11)
    drawn = on_gpu(dem, 9, gpu)
    assert np.array_equal(drawn.tiles(2, 11), expected)
    # Fewer tiles, then more than there is room for, in pieces that end inside the call.
    monkeypatch.setattr("sdim._gpu_events._PIECE_BYTES", 1)
    assert np.array_equal(drawn.tiles(4, 1), expected[2 * drawn.plan.shots:3 * drawn.plan.shots])
    drawn.close()
    for tiles in (1, 2, 3, 4):
        drawn = on_gpu(dem, 9, gpu)
        drawn.piece_tiles = tiles
        assert np.array_equal(drawn.tiles(2, 11), expected)
        drawn.close()


@needs_compiler
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("q", [2, 3, 257, 65537])
def test_calls_of_any_size_go_on_in_one_stream(gpu, q, native):
    """Parts of tiles from the CPU and whole ones from the GPU, in every type, with and without the extension."""
    dem = _random_model(q, 40, 60, 2, tables=True)
    size = rules.tile_shots(40, q)
    types = [(np.int64, False), (np.uint32, False)] + [(np.uint8, True), (np.uint8, False), (bool, False)] * (q == 2)
    with nullcontext() if native else _without_native():
        for dtype, packed in types:
            ours, expected = GpuEventStream(dem, 6, gpu), EventStream(dem, 6)
            for shots in (3, size - 3, 2 * size, 5 * size + 7, 0, size - 8, 1, 3 * size):
                for a, b in zip(ours.sample(shots, dtype, packed), expected.sample(shots, dtype, packed), strict=True):
                    assert a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
            ours.close()


@needs_compiler
@pytest.mark.parametrize("q", [3, 257, 65537])
def test_private_qudit_stream_conversions(gpu, q):
    """Nonzero bits, narrow casts and packed residues have different meanings."""
    from sdim.dem import PauliTable

    # D0 is always 2. D8 and L0 are always q-1, including 256 and 65536.
    table = PauliTable(2, [(1, 0), (0, 1)], [0.5, 0.5])
    columns = [{0: 2, j: 1, 8: q - 1, 9: q - 1} for j in (1, 2)]
    model = DetectorErrorModel(q, 9, 1, [ErrorMechanism(1.0, columns, table=table)])
    with pytest.raises(ValueError, match="bit_packed"):
        model.sample(1, seed=6, bit_packed=True)
    if q > 256:
        with pytest.raises(ValueError, match="cannot hold"):
            model.sample(1, seed=6, dtype=np.uint8)

    stream = GpuEventStream(model, 6, gpu)
    size = stream.tiles.plan.shots
    stream.tiles.piece_tiles = 1
    # Every call spans both CPU and GPU rows. Keep every result through close.
    n = 2 * size + 3
    formats = [(np.uint8, True), (np.uint8, False), (bool, False), (np.float32, False), (">i4", False)]
    try:
        cpu = EventStream(model, 6)
        saved = [(cpu.sample(n, dtype, bits), stream.sample(n, dtype, bits)) for dtype, bits in formats]
        whole = stream.packed(n)
        assert stream._next == (len(formats) + 1) * n
    finally:
        stream.close()
    rows = EventStream(model, 6).packed((len(formats) + 1) * n)
    assert np.all(rows[:, 0] == 2) and np.all(rows[:, 8:] == q - 1)
    assert np.all(rows[:, 1] + rows[:, 2] == 1)
    assert whole.dtype == rows.dtype and np.array_equal(whole, rows[-n:])
    for i, ((dtype, bits), outputs) in enumerate(zip(formats, saved, strict=True)):
        raw = rows[i * n:(i + 1) * n]
        for output in outputs:
            for actual, part in zip(output, (raw[:, :9], raw[:, 9:]), strict=True):
                want = np.packbits(part != 0, axis=1, bitorder="little") if bits else part.astype(dtype)
                assert actual.dtype == want.dtype and np.array_equal(actual, want)


def _qxdem(q):
    """A chain, repeated axes, shared gauges and up to three alternative faults in a table."""
    from sdim.magic import MagicDetectorErrorModel

    return MagicDetectorErrorModel.from_text(f"""DIMENSION {q}
DETECTORS 3
OBSERVABLES 1
AXES 4
GAUGE 2
AXIS A0 T 1 D0=1 D2=-1 | K0=1 K1=1
AXIS A1 T_INV 0 parent=A0 L0=1 | K0=1
AXIS A2 T 0 D1=1 L0=1 | K1=1
AXIS A3 T 0 parent=A2 D1=1 L0=1 |
TABLE T0 2 0.0625:0,1 0.2:1,0 0.05:1,1
ERROR(0.25) D1=-1 A0=1 | L0=1 A2=1
ERROR(0.251) A1=1
ERROR(1.0) A2=1 D0=-1
ERROR(0.15) A3=-1
ERROR[T0] D1=-1 A1=1 | D0=1 A0=-1
""")


def _same_rows(ours, cpu):
    for a, b in zip(ours[:2], cpu[:2], strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    assert ours[2:] == cpu[2:]


@needs_compiler
@pytest.mark.parametrize("shots", (0, 1, 100000))
def test_xdem_rows(gpu, shots, monkeypatch):
    """File order, rotations, X frames, late exponents and pivot bits in two logical observables."""
    from sdim._magic_xdem import read_xdem

    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "27")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    model = read_xdem((ROOT / "tests/testdata/xtim/xdem/toy2obs.xdem").read_text(encoding="ascii"))
    _same_rows(_gpu_xdem._sample(model, shots, seed=44, gpu=gpu), model.sample(shots, seed=44))


@needs_compiler
@pytest.mark.parametrize("shots", (0, 1, 100000))
@pytest.mark.parametrize("q", (2, 3, 257, 65537))
def test_qxdem_rows(gpu, q, shots, monkeypatch):
    """Same shot order for all residue sizes, including the last partial block."""
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "41")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    model = _qxdem(q)
    options = dict(seed=91, dtype="auto")
    _same_rows(_gpu_xdem._sample(model, shots, gpu=gpu, **options), model.sample(shots, **options))


def test_gpu_xdem_pack_qubit_rows():
    """Strided slices include partial bytes, the short-row cutoff and a partial packing tile."""
    table = np.random.default_rng(209).integers(0, 2, (16385, 67), dtype=np.uint8)
    table.flags.writeable = False
    for shots in (0, 1, 1023, 1024, 1025, 16385):
        for width in (0, 1, 2, 3, 4, 5, 7, 8, 9, 24, 28, 64, 65):
            rows = table[:shots, 1:width + 1]
            expected = np.packbits(rows, axis=1, bitorder="little")
            got = _gpu_xdem._pack_qubit_rows(rows)
            assert got.dtype == np.uint8 and got.shape == expected.shape
            assert np.array_equal(got, expected) and not np.shares_memory(got, table)


@needs_compiler
@pytest.mark.parametrize("shots", (0, 1023, 1024, 4097))
def test_gpu_xdem_packed_postselection(gpu, shots):
    """Packing follows filtering, preserves discard counts and starts each output at bit zero."""
    model = _qxdem(2)
    for dtype, post in ((np.int64, None), ("auto", []), (np.uint32, [0])):
        options = dict(seed=91, dtype=dtype, postselect=post)
        dense = model.sample(shots, **options)
        expected = tuple(np.packbits(a, axis=1, bitorder="little") for a in dense[:2]) + dense[2:]
        _same_rows(_gpu_xdem._sample(model, shots, gpu=gpu, bit_packed=True, **options), expected)


@needs_compiler
def test_gpu_xdem_packed_validation(gpu):
    """The packed output dtype must not bypass the caller's dtype or mask validation."""
    model = _qxdem(2)
    for dtype in (bool, np.float64, np.dtype("u4").newbyteorder("S")):
        with pytest.raises(ValueError, match="dtype"):
            _gpu_xdem._sample(model, 1024, gpu=gpu, dtype=dtype, bit_packed=True)
    with pytest.raises(ValueError, match="postselect"):
        _gpu_xdem._sample(model, 1024, gpu=gpu, bit_packed=True, postselect=[0, 0])
    with pytest.raises(ValueError, match="bit_packed"):
        _gpu_xdem._sample(_qxdem(3), 1024, gpu=gpu, bit_packed=True)


@needs_compiler
@pytest.mark.parametrize("q", (None, 2, 3, 257, 2147483629))
def test_xdem_direct_pieces(gpu, q, monkeypatch):
    """One host download per piece, after all launches, even with nontrivial coins and a one-shot tail."""
    from sdim._magic_xdem import read_xdem

    model = (_qxdem(q) if q else read_xdem(
        "xdem 1 detectors 1 observables 1 gauge 1 hidden 0 tc 0\n"
        "axis Q0 img L0 gauge g0\nerror(0.5) D0 rot +Q0"))
    options = dict(seed=np.random.SeedSequence([17, 23], spawn_key=(7,)), bit_packed=q in (None, 2), postselect=[0])
    cpu = model.sample(513, **options)
    direct, launch = gpu.driver.cuMemcpyDtoH_v2, _gpu.launch
    transfers, work = [], []
    lib = gpu.driver.library

    def copied(to, at, size):
        assert not lib.sdim_test_queued()
        transfers.append(size)
        direct(to, at, size)

    def launched(device, fn, args, stream):
        work.append(args.items)
        launch(device, fn, args, stream)

    monkeypatch.setattr(_gpu_xdem, "_PIECE_BYTES", 1)
    monkeypatch.setattr(_gpu, "launch", launched)
    monkeypatch.setattr(gpu.driver, "cuMemcpyDtoH_v2", copied)
    with monkeypatch.context() as checked:
        checked.setenv("SDIM_TEST_GPU_FAIL", "cuMemAllocHost_v2")
        _same_rows(_gpu_xdem._sample(model, 513, gpu=gpu, **options), cpu)
    expected = [1, 1, 1] if q else [256, 1, 256, 1, 1, 1]
    assert work == expected and transfers == [n * (16 if q else 8) for n in (256, 256, 1)]
    work.clear()
    monkeypatch.setattr(gpu.driver, "cuMemcpyDtoH_v2", None)
    _same_rows(_gpu_xdem._sample(model, 513, gpu=gpu, **options), cpu)
    assert work == expected and not lib.sdim_test_queued()


@needs_compiler
def test_xdem_direct_download_retry(gpu, monkeypatch):
    model = _qxdem(3)
    cpu = model.sample(513, seed=37)
    direct = gpu.driver.cuMemcpyDtoH_v2
    for failure in (_gpu.GpuMemoryError, KeyboardInterrupt):
        attempts = []

        def copied(to, at, size):
            assert not gpu.driver.library.sdim_test_queued()
            attempts.append(size)
            direct(to, at, size)
            if len(attempts) == 1:
                raise failure()

        with monkeypatch.context() as changed:
            changed.setattr(gpu.driver, "cuMemcpyDtoH_v2", copied)
            if failure is KeyboardInterrupt:
                with pytest.raises(KeyboardInterrupt):
                    _gpu_xdem._sample(model, 513, gpu=gpu, seed=37)
                assert len(attempts) == 1
            else:
                _same_rows(_gpu_xdem._sample(model, 513, gpu=gpu, seed=37), cpu)
                assert attempts == [n * 16 for n in (513, 256, 256, 1)]
        assert not gpu.driver.library.sdim_test_queued()
        _same_rows(_gpu_xdem._sample(model, 513, gpu=gpu, seed=37), cpu)


@needs_compiler
def test_qxdem_scratch_layout(gpu):
    """A host with the old, shorter scratch layout must fail at lookup."""
    with gpu.current():
        assert gpu.kernel("xdem", "sdim_qxdem_sparse")
        with pytest.raises(_gpu.GpuError, match=r"cuModuleGetFunction failed: .*\(CUDA error 500\)"):
            gpu.kernel("xdem", "sdim_qxdem")


@needs_compiler
@pytest.mark.parametrize("q", (2, 3))
def test_qxdem_cancelled_position(gpu, q):
    """The two hits on A1 cancel but still split the run, so K0 is drawn before K1."""
    from sdim.magic import MagicDetectorErrorModel

    model = MagicDetectorErrorModel.from_text(f"""DIMENSION {q}
DETECTORS 2
OBSERVABLES 0
AXES 3
GAUGE 2
AXIS A0 T 0 D0=1 | K0=1
AXIS A1 T_INV 0 parent=A0 D0=1 |
AXIS A2 T 0 parent=A1 D1=1 | K1=1
TABLE T0 2 1:1,1
ERROR[T0] A0=1 A1=1 | A1=-1
""")
    _same_rows(_gpu_xdem._sample(model, 9, seed=29, gpu=gpu), model.sample(9, seed=29))


@needs_compiler
@pytest.mark.parametrize("q", (2, 1073741827, 2147483629))
def test_qxdem_pieces(gpu, q, monkeypatch):
    """Rejections from the 32-bit draws, large products, selection and packed bits across pieces."""
    model = _qxdem(q)
    monkeypatch.setattr(_gpu_xdem, "_PIECE_BYTES", 1)
    options = dict(bit_packed=q == 2, postselect=[1])
    seed = np.random.SeedSequence([17, 23], spawn_key=(7,))
    _same_rows(_gpu_xdem._sample(model, 513, seed=seed, gpu=gpu, **options),
               model.compile_sampler(seed).sample(513, **options))


@needs_compiler
def test_xdem_many_words(gpu):
    """The last gauge and image occur in the second word. Two odd terms share the first gauge."""
    from sdim._magic_xdem import read_xdem

    n = 68
    text = f"xdem 1 detectors {n} observables 1 gauge {n - 1} hidden 0 tc 0\n"
    text += "".join(f"axis Q{i} img D{i % (n - 1)} L0 gauge g{i % (n - 1)}\n" for i in range(n))
    text += "error(1) D0 rot " + " ".join(f"+Q{i}" for i in range(n))
    model = read_xdem(text)
    options = dict(seed=91, bit_packed=True, postselect=[0])
    _same_rows(_gpu_xdem._sample(model, 9, gpu=gpu, **options), model.sample(9, **options))


@needs_compiler
def test_qxdem_many_words(gpu):
    """A deterministic fault activates all odd terms, including a dependent pair across words."""
    from sdim.magic import MagicDetectorErrorModel

    n = 68
    text = f"DIMENSION 2\nDETECTORS {n}\nOBSERVABLES 1\nAXES {n}\nGAUGE {n - 1}\n"
    text += "".join(f"AXIS A{i} T 1 D{i}=1 L0=1 | K{i % (n - 1)}=1\n" for i in range(n))
    text += "TABLE T0 2 1:1,0\nERROR[T0] " + " ".join(f"A{i}=1" for i in range(n)) + " | D0=1"
    model = MagicDetectorErrorModel.from_text(text)
    _same_rows(_gpu_xdem._sample(model, 3, seed=7, gpu=gpu), model.sample(3, seed=7))


@needs_compiler
def test_xdem_plain_and_empty(gpu):
    from sdim._magic_xdem import read_xdem
    from sdim.magic import MagicDetectorErrorModel

    models = [read_xdem("error(0.3) D0 D8 L0\nerror(0.1) D1 L2"),
              read_xdem("xdem 1 detectors 0 observables 0 gauge 0 hidden 0 tc 0"),
              MagicDetectorErrorModel.from_text("DIMENSION 3\nDETECTORS 0\nOBSERVABLES 0\nAXES 0\nGAUGE 0")]
    for model in models:
        _same_rows(_gpu_xdem._sample(model, 7, seed=26, gpu=gpu), model.sample(7, seed=26))


def test_gpu_compact_file_firings(monkeypatch):
    """Compare the complete line ranges, shots, PCG64 state and hook behavior."""
    from sdim import _backend, _magic_xdem as core, shift

    factory = np.random.default_rng
    model = shift.loads("error(0.0007) D0 D24\n" * 4201, sampler_only=True)
    p = model._arrays()[0]
    assert len(p) == 4201
    for shots in (1, 2, 31, 1024, 12000, 12001):
        seed = np.random.SeedSequence([9, 4], spawn_key=(shots, 0))
        ours, reference = factory(seed), factory(seed)
        got = _gpu_xdem._plain_fired(model, factory, ours, shots, p)
        expected = core._fired(reference, shots, p, ranges=True)
        for left, right in zip(got, expected, strict=True):
            np.testing.assert_array_equal(left, right)
        assert ours.bit_generator.state == reference.bit_generator.state
    view = model._line_view()
    assert getattr(view, "_rate_index", None) is None
    calls = []

    def original_only(rng, n, rates, *, ranges):
        calls.append(ranges)
        return core._fired(rng, n, rates, ranges=ranges)

    with monkeypatch.context() as changed:
        changed.setattr(_gpu_xdem, "_fired", original_only)
        _gpu_xdem._plain_fired(model, factory, factory(5), 1024, p)
    assert calls == [True]

    def refuse(*args):
        raise AssertionError("replacement count helper was called")

    with monkeypatch.context() as changed:
        changed.setattr(core, "_try_count_offsets", refuse)
        _gpu_xdem._plain_fired(model, factory, factory(5), 1024, p)
    native = _backend._native()
    if hasattr(native, "xdem_count_offsets"):
        if type(view) in (core._FullView, core._LineTable):
            used = []
            trial = core._try_count_offsets

            def count(*args):
                used.append(True)
                return trial(*args)

            with monkeypatch.context() as checked:
                checked.setattr(core, "_try_count_offsets", count)
                checked.setattr(core, "_TRY_COUNT_OFFSETS", count)
                _gpu_xdem._plain_fired(model, factory, factory(5), 1024, p)
            assert used == [True] and view._rate_index is None
        monkeypatch.setattr(native, "xdem_count_offsets", refuse)
        _gpu_xdem._plain_fired(model, factory, factory(5), 1024, p)


@needs_compiler
def test_gpu_short_word_trimming(gpu, monkeypatch):
    from sdim import shift

    for width in (9, 16, 17, 24, 25, 31, 32, 33):
        model = shift.loads(f"error(0.3) D0 D{width-1}\nerror(0.4) D1\n", sampler_only=True)
        for n in (1023, 1024, 1025):
            options = dict(seed=width, bit_packed=True, postselect=[1] if n == 1025 else None)
            got = _gpu_xdem._sample(model, n, gpu=gpu, **options)
            assert got[0].flags.c_contiguous
            _same_rows(got, model.sample(n, **options))
            with monkeypatch.context() as old:
                old.setattr(gpu.driver, "cuMemcpyDtoH_v2", None)
                _same_rows(got, _gpu_xdem._sample(model, n, gpu=gpu, **options))


@pytest.mark.parametrize("shots,n", [(65535, 65535), (65536, 65536), (65536, 65537), (65537, 65536), (1024, 26203)])
def test_gpu_short_group_indices(shots, n):
    """Include all-ones labels, repeated shots, long empty ranges and both bounds."""
    from sdim import _backend

    group = getattr(_backend._native(), "_xdem_group_lines", None)
    if group is None:
        pytest.skip("needs native firing groups")
    rng = np.random.default_rng(813)
    count = 131071 if n == shots == 65536 else 8192
    ids = np.sort(np.r_[rng.integers(0, n, count, dtype=np.int64), n - 1, n - 1])
    # The last two labels are identical. One entry from line zero
    # checks the first slot of the same shot's bucket.
    ids[0] = 0
    hits = rng.integers(0, shots, len(ids), dtype=np.int64)
    hits[[0, -2, -1]] = shots - 1
    first = np.r_[0, np.bincount(ids, minlength=n).cumsum(dtype=np.int64)]
    cuts, lines = group(hits, first, shots)
    np.testing.assert_array_equal(cuts, np.r_[0, np.bincount(hits, minlength=shots).cumsum()])
    np.testing.assert_array_equal(lines, ids[np.argsort(hits, kind="stable")])
    # Check the vector block boundary and the last offset.
    for pos in (63, 64, 65, n):
        bad = first.copy()
        bad[pos] = len(hits) + 1
        with pytest.raises(ValueError):
            group(hits, bad, shots)
    for value in (shots, -1):
        bad = hits.copy()
        bad[-1] = value
        with pytest.raises(IndexError):
            group(bad, first, shots)


@pytest.mark.parametrize("count", [1 << 20, (1 << 20) + 1])
def test_gpu_group_storage_limit(count):
    from sdim import _backend

    group = getattr(_backend._native(), "_xdem_group_lines", None)
    if group is None:
        pytest.skip("needs native firing groups")
    hits = np.zeros(count, np.int64)
    middle = count // 2
    first = np.array([0, middle, middle, count], np.int64)
    cuts, lines = group(hits, first, 1)
    assert cuts.tolist() == [0, count] and len(lines) == count
    assert np.all(lines[:middle] == 0) and np.all(lines[middle:] == 2)


def test_plain_gpu_ranges_preserve_file_order():
    """Cross-check empty runs, repetitions, label sizes and independently owned outputs."""
    from sdim import _backend

    group = getattr(_backend._native(), "_xdem_group_lines", None)
    if group is None:
        pytest.skip("needs native firing groups")
    rng = np.random.default_rng(759)
    for n, shots in ((0, 0), (0, 1), (1, 17), (257, 63), (8191, 8193), (65537, 1024)):
        counts = rng.integers(0, 5, size=n, dtype=np.int64)
        if n:
            counts[-1] = 3
        first = np.concatenate((np.zeros(1, np.int64), counts.cumsum()))
        hits = rng.integers(0, max(1, shots), size=int(first[-1]), dtype=np.int64)
        hits[-3:] = 0
        first.flags.writeable = hits.flags.writeable = False
        cuts, lines = group(hits, first, shots)
        assert cuts.dtype == lines.dtype == np.int64
        assert cuts.flags.c_contiguous and lines.flags.c_contiguous
        order = np.argsort(hits, kind="stable")
        assert cuts.tolist() == [0, *np.bincount(hits, minlength=shots).cumsum().tolist()]
        assert np.array_equal(lines, np.repeat(np.arange(n), counts)[order])
        assert all(not np.shares_memory(part, source) for part in (cuts, lines) for source in (first, hits))
        assert not np.shares_memory(cuts, lines)


def test_plain_gpu_ranges_validate_and_decline(monkeypatch):
    from sdim import _backend

    native = _backend._native()
    group = getattr(native, "_xdem_group_lines", None)
    if group is None:
        pytest.skip("needs native firing groups")
    hits = np.array([1, 0], np.int64)
    first = np.array([0, 0, 2], np.int64)
    for wrong in ([], [1, 2], [0, 1], [0, -1, 2], [0, 2, 1, 2], [0, 3]):
        with pytest.raises(ValueError):
            group(hits, np.array(wrong, np.int64), 2)
    for bad in (-1, 2, 2**62):
        with pytest.raises(IndexError):
            group(np.array([0, bad], np.int64), first, 2)
    with pytest.raises(ValueError):
        group(hits, first, -1)
    assert group(hits, first, 1 << 40) is None
    unaligned = np.ndarray((2,), np.int64, buffer=bytearray(17), offset=1)
    unaligned[:] = hits
    with pytest.raises((TypeError, ValueError)):
        group(unaligned, first, 2)
    calls = []

    def counting(*args):
        calls.append(True)
        return group(*args)

    monkeypatch.setattr(native, "_xdem_group_lines", counting)
    expected = ([0, 1, 2], [1, 1])
    assert tuple(x.tolist() for x in _gpu_xdem._plain_groups(hits, first, 2)) == expected
    assert not calls
    monkeypatch.setattr(native, "_stock_xdem_group_lines", counting)
    assert tuple(x.tolist() for x in _gpu_xdem._plain_groups(hits, first, 2)) == expected
    assert calls == [True]
    with _without_native():
        assert tuple(x.tolist() for x in _gpu_xdem._plain_groups(hits, first, 2)) == expected
    assert calls == [True]
    monkeypatch.setattr(_gpu_xdem, "_group_lines", lambda *args: "replaced")
    assert _gpu_xdem._plain_groups(hits, first, 2) == "replaced"


def _packed_readout_model(nd, no):
    from sdim import shift

    # Two certain joint flips cancel. A final certain flip touches only
    # observables. Keep independent detector-only and observable-only noise.
    text = ("error(1) D0 L0\n" * 2 + "error(0.003) D0\n" * 14 + "error(0.002) L0\n" * 15
            + f"error(0.005) D{nd - 1} L{no - 1}\n" * 5 + f"error(1) L{no - 1}\n")
    return shift.loads(text, sampler_only=True)


@needs_compiler
def test_gpu_packed_detector_and_observable_rows(gpu, monkeypatch):
    """Independently packed rows, including a word straddling the two arrays."""
    if not np.little_endian:
        pytest.skip("little-endian packed output")
    events = []
    launch, sync, transfer = _gpu.launch, gpu.driver.cuStreamSynchronize, gpu.driver.cuMemcpyDtoH_v2

    def submit(device, kernel, args, stream):
        assert type(args) is _gpu_xdem.PackedReadoutArgs
        events.append(("launch", args.items, args.rows))
        launch(device, kernel, args, stream)

    def wait(stream):
        sync(stream)
        events.append(("sync",))

    def copy(to, at, size):
        assert not gpu.driver.library.sdim_test_queued()
        events.append(("copy", size, at))
        transfer(to, at, size)

    monkeypatch.setattr(_gpu, "launch", submit)
    monkeypatch.setattr(gpu.driver, "cuStreamSynchronize", wait)
    monkeypatch.setattr(gpu.driver, "cuMemcpyDtoH_v2", copy)
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "4")
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "79")
    for nd, no, n in ((1, 1, 1025), (7, 8, 1027), (8, 7, 1024), (9, 9, 1025), (17, 1, 1027),
                      (24, 1, 100000), (33, 17, 1025), (65, 65, 1025), (1320, 1, 1025), (1321, 33, 1027)):
        model = _packed_readout_model(nd, no)
        options = dict(seed=np.random.SeedSequence([nd, no], spawn_key=(n,)), bit_packed=True,
                       postselect=[0, nd-1] if nd == 33 else None)
        events.clear()
        got = _gpu_xdem._sample(model, n, gpu=gpu, **options)
        base = events[0][2]
        d, o = n * ((nd + 7) // 8), n * ((no + 7) // 8)
        assert events == [("launch", n, base), ("sync",), ("copy", d, base), ("copy", o, base + d)]
        _same_rows(got, model.sample(n, **options))
        assert not np.shares_memory(got[0], got[1])
        for row, size in zip(got[:2], (nd, no), strict=True):
            assert row.flags.c_contiguous and row.flags.owndata
            if size % 8:
                assert not (row[:, -1] >> (size % 8)).any()


@needs_compiler
def test_gpu_readout_retry_and_decline(gpu, monkeypatch):
    if not np.little_endian:
        pytest.skip("little-endian packed output")
    n, model = 1025, _packed_readout_model(17, 1)
    options = dict(seed=747, bit_packed=True, postselect=[0])
    expected = model.sample(n, **options)
    transfer = gpu.driver.cuMemcpyDtoH_v2
    for failure in (KeyboardInterrupt, _gpu.GpuMemoryError):
        for when in (1, 2):
            attempts = []

            def copy(to, at, size):
                transfer(to, at, size)
                attempts.append(size)
                if len(attempts) == when:
                    raise failure()

            with monkeypatch.context() as changed:
                changed.setattr(gpu.driver, "cuMemcpyDtoH_v2", copy)
                if failure is KeyboardInterrupt:
                    with pytest.raises(KeyboardInterrupt):
                        _gpu_xdem._sample(model, n, gpu=gpu, **options)
                    assert attempts == [3*n, n][:when]
                else:
                    _same_rows(_gpu_xdem._sample(model, n, gpu=gpu, **options), expected)
                    assert attempts == [3*n, n][:when] + [8*n]
            assert not gpu.driver.library.sdim_test_queued()
            _same_rows(_gpu_xdem._sample(model, n, gpu=gpu, **options), expected)
    with monkeypatch.context() as changed:
        changed.setattr(_gpu_xdem, "_PIECE_BYTES", 1)
        _same_rows(_gpu_xdem._sample(model, n, gpu=gpu, **options), expected)
    with monkeypatch.context() as changed:
        group = _gpu_xdem._group_lines
        seen = []

        def grouped(*args):
            seen.append(args[2])
            return group(*args)

        changed.setattr(_gpu_xdem, "_group_lines", grouped)
        _same_rows(_gpu_xdem._sample(model, n, gpu=gpu, **options), expected)
        assert seen == [n]


def test_invalid_packed_readout_upload():
    args = _gpu_xdem.PackedReadoutArgs(items=3, sources=1, lane_bits=2, detectors=7, observables=2)
    columns = dict(t_ptr=np.array([0, 1]), t_idx=np.array([9]), first=np.array([0, 1]), hits=np.array([0]))
    with pytest.raises(IndexError):
        _gpu_xdem._upload(None, args, columns, 8)


def _packed_line_model(width, lines=35):
    from sdim import shift

    # The first two lines always cancel. The rest visit opposite ends
    # of the row. Several adjacent shots can touch the same 32-bit word.
    edges = "D0" if width == 1 else f"D0 D{width-1}"
    return shift.loads("error(1) D0\n" * 2 + f"error(0.003) {edges}\n" * (lines - 2), sampler_only=True)


@needs_compiler
def test_gpu_packed_line_rows(gpu, monkeypatch):
    """Check the true byte stride and the final partial atomic word in both kernel builds."""
    launched, copied = [], []
    original, transfer = _gpu.launch, gpu.driver.cuMemcpyDtoH_v2

    def launch(device, kernel, args, stream):
        launched.append((type(args), args.items))
        original(device, kernel, args, stream)

    def copy(to, at, size):
        assert not gpu.driver.library.sdim_test_queued()
        copied.append(size)
        transfer(to, at, size)

    monkeypatch.setattr(_gpu, "launch", launch)
    monkeypatch.setattr(gpu.driver, "cuMemcpyDtoH_v2", copy)
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "17")
    for width, n in ((25, 0), (25, 1), (25, 16383), (1, 16384), (7, 16385), (17, 16385),
                     (25, 100000), (33, 16387), (65, 16385), (1321, 16385)):
        model = _packed_line_model(width)
        options = dict(seed=np.random.SeedSequence([7, 3], spawn_key=(n,)), bit_packed=True,
                       postselect=[0] if width == 33 else None)
        launched.clear()
        copied.clear()
        got = _gpu_xdem._sample(model, n, gpu=gpu, **options)
        _same_rows(got, model.sample(n, **options))
        assert got[0].flags.c_contiguous
        if width % 8:
            assert not (got[0][:, -1] >> (width % 8)).any()
        if n >= 16384 and np.little_endian:
            assert launched == [(_gpu_xdem.PackedLineArgs, n)]
            assert copied == [n * ((width + 7) // 8)]
        else:
            assert all(kind is not _gpu_xdem.PackedLineArgs for kind, _ in launched)


@needs_compiler
def test_gpu_packed_line_hooks_and_retry(gpu, monkeypatch):
    if not np.little_endian:
        pytest.skip("little-endian packed output")
    model, n = _packed_line_model(17), 16385
    kw = dict(seed=17, bit_packed=True)
    expected = model.sample(n, **kw)
    groups, launch = _gpu_xdem._plain_groups, _gpu.launch
    visits = []

    def group(*args):
        visits.append(args[2])
        return groups(*args)

    with monkeypatch.context() as changed:
        changed.setattr(_gpu_xdem, "_plain_groups", group)
        _same_rows(_gpu_xdem._sample(model, n, gpu=gpu, **kw), expected)
        assert visits == [n]
    for failure in (KeyboardInterrupt, _gpu.GpuMemoryError):
        attempts = []

        def fail(device, kernel, args, stream):
            launch(device, kernel, args, stream)
            attempts.append(type(args))
            if len(attempts) == 1:
                raise failure()

        with monkeypatch.context() as changed:
            changed.setattr(_gpu, "launch", fail)
            if failure is KeyboardInterrupt:
                with pytest.raises(KeyboardInterrupt):
                    _gpu_xdem._sample(model, n, gpu=gpu, **kw)
                assert attempts == [_gpu_xdem.PackedLineArgs]
            else:
                _same_rows(_gpu_xdem._sample(model, n, gpu=gpu, **kw), expected)
                assert attempts == [_gpu_xdem.PackedLineArgs, _gpu_xdem.XdemArgs]
        assert not gpu.driver.library.sdim_test_queued()
        _same_rows(_gpu_xdem._sample(model, n, gpu=gpu, **kw), expected)


def test_gpu_packed_line_invalid_upload():
    args = _gpu_xdem.PackedLineArgs(items=3, sources=2, lane_bits=1, detectors=7)
    valid = dict(first=[0, 1, 2], hits=[0, 2], t_ptr=[0, 0, 1], t_idx=[6])
    for field, bad, error in (("first", [1, 1, 2], ValueError), ("first", [0, 2], ValueError),
                              ("first", [0, -1, 2], ValueError), ("t_ptr", [0, 2, 1], ValueError),
                              ("t_ptr", [0, 0, 2], ValueError), ("hits", [-1, 0], IndexError),
                              ("hits", [0, 3], IndexError), ("t_idx", [7], IndexError)):
        arrays = {k: np.asarray(bad if k == field else v, np.int64) for k, v in valid.items()}
        with pytest.raises(error):
            _gpu_xdem._upload(None, args, arrays, 4)


def _workspace_file(obs=False):
    from sdim._magic_xdem import XdemModel, _LineTable

    n = 145
    p = np.full(n, 0.0005)
    p[0] = 1
    ptr = np.arange(0, 2*n+1, 2, dtype=np.int64)
    ids = np.tile(np.array([0, 25 if obs else 24], dtype=np.int64), n)
    return XdemModel(25, int(obs), tc=n, lines=_LineTable(p, ptr, ids, {}))


@needs_compiler
@pytest.mark.parametrize("shots,obs", [(1024, False), (16384, False), (1025, True)])
def test_gpu_workspace_owned_bytes_and_lifetime(gpu, shots, obs, monkeypatch):
    import copy
    import pickle
    import weakref

    held = gpu.driver.library.sdim_test_held
    before = held()
    model = _workspace_file(obs)
    kw = dict(bit_packed=True, seed=37)
    first = _gpu_xdem._sample(model, shots, gpu=gpu, **kw)
    _same_rows(first, model.sample(shots, **kw))
    assert held() == before
    second = _gpu_xdem._sample(model, shots, gpu=gpu, **kw)
    _same_rows(second, first)
    assert held() == before + 1
    addr = model._gpu_workspace.idle[0].base
    assert addr and model._gpu_workspace.idle[0].capacity <= 2 << 20
    # A retained alias can edit values in place. Reupload all inputs and
    # reset output bytes, including unaligned observable rows.
    model.lines._idx[0] = 1
    model.lines._p[3] = 0
    reference = _workspace_file(obs)
    reference.lines._idx[0] = 1
    reference.lines._p[3] = 0
    with monkeypatch.context() as changed:
        changed.setenv("SDIM_TEST_GPU_FAIL", "cuMemAlloc_v2")
        fresh = _gpu_xdem._sample(model, shots, gpu=gpu, **kw)
    assert model._gpu_workspace.idle[0].base == addr
    _same_rows(fresh, reference.sample(shots, **kw))
    _same_rows(first, _workspace_file(obs).sample(shots, **kw))
    assert not np.shares_memory(fresh[0], first[0])
    for duplicate in (copy.copy, copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m))):
        other = duplicate(model)
        assert "_gpu_workspace" not in vars(other) and held() == before
        for _ in range(2):
            _same_rows(_gpu_xdem._sample(model, shots, gpu=gpu, **kw), fresh)
        assert held() == before + 1
    weak = weakref.ref(model)
    del model
    gc.collect()
    assert weak() is None and held() == before


@needs_compiler
def test_gpu_workspace_concurrent_and_nested(gpu, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    model = _workspace_file()
    launch = _gpu.launch
    held = gpu.driver.library.sdim_test_held
    before = held()

    def sample(seed):
        return _gpu_xdem._sample(model, 1024, gpu=gpu, bit_packed=True, seed=seed)

    def verify(pair, seed):
        _same_rows(pair, model.sample(1024, bit_packed=True, seed=seed))

    for i in range(2):
        verify(sample(i), i)
    barrier = threading.Barrier(2, timeout=20)
    pointers = []

    def overlap(device, fn, args, stream):
        pointers.append(args.t_ptr)
        barrier.wait()
        launch(device, fn, args, stream)

    with monkeypatch.context() as changed, ThreadPoolExecutor(max_workers=2) as workers:
        changed.setattr(_gpu, "launch", overlap)
        for result, seed in zip(workers.map(sample, (17, 19)), (17, 19)):
            verify(result, seed)
    assert len(set(pointers)) == 2 and held() == before + 1
    pointers.clear()

    def recurse(device, fn, args, stream):
        pointers.append(args.t_ptr)
        if len(pointers) == 1:
            verify(sample(23), 23)
        launch(device, fn, args, stream)

    with monkeypatch.context() as changed:
        changed.setattr(_gpu, "launch", recurse)
        verify(sample(29), 29)
    assert len(set(pointers)) == 2 and held() == before + 1
    del model
    gc.collect()
    assert held() == before


@needs_compiler
def test_gpu_workspace_error_fork_and_budget(gpu, monkeypatch):
    model = _workspace_file()
    kw = dict(bit_packed=True, seed=17)
    expected = model.sample(1024, **kw)
    held = gpu.driver.library.sdim_test_held
    before = held()
    for _ in range(2):
        _same_rows(_gpu_xdem._sample(model, 1024, gpu=gpu, **kw), expected)
    assert held() == before + 1
    with monkeypatch.context() as changed:
        changed.setattr(_gpu, "_process", os.getpid()+1)
        with pytest.raises(_gpu.GpuError, match="forked"):
            _gpu_xdem._sample(model, 1024, gpu=gpu, **kw)
    assert held() == before + 1
    launch = _gpu.launch

    def fail(*args):
        launch(*args)
        raise KeyboardInterrupt

    with monkeypatch.context() as changed:
        changed.setattr(_gpu, "launch", fail)
        with pytest.raises(KeyboardInterrupt):
            _gpu_xdem._sample(model, 1024, gpu=gpu, **kw)
    assert not gpu.driver.library.sdim_test_queued() and not model._gpu_workspace.idle
    assert held() == before
    with monkeypatch.context() as changed:
        changed.setattr(_gpu_xdem, "_SCRATCH_LIMIT", 1)
        _same_rows(_gpu_xdem._sample(model, 1024, gpu=gpu, **kw), expected)
        assert held() == before
    _same_rows(_gpu_xdem._sample(model, 1024, gpu=gpu, **kw), expected)
    assert held() == before + 1
    model.__getstate__()
    assert held() == before


def test_gpu_workspace_index_matches_numpy_and_respects_hooks(monkeypatch):
    from sdim import _backend, _magic_xdem as core

    native = _backend._native()
    if not hasattr(native, "_stock_xdem_pcg_offsets") or not core._draws_as_binomial(native.xdem_count_offsets):
        pytest.skip("requires a compatible native NumPy count draw")

    class Device:
        _context = 1

    device = Device()
    p = np.resize(np.array([0.00015, 0.00082, 0.00028, 0.00031]), 4097)
    view = core._LineTable(p, np.arange(4098), np.zeros(4097, np.int64), {})
    model = core.XdemModel(1, 0, tc=len(p), lines=view)
    slot = model._gpu_workspace = _gpu_xdem._Slot(model, device)
    factory = np.random.default_rng

    def compare(n=1024, buffered=False):
        rng, control = factory(23), factory(23)
        if buffered:
            for g in (rng, control):
                g.integers(2**32, dtype=np.uint32)
        actual = _gpu_xdem._plain_fired(model, factory, rng, n, p)
        reference = core._fired(control, n, p, ranges=True)
        for a, b in zip(actual, reference, strict=True):
            np.testing.assert_array_equal(a, b)
        assert rng.bit_generator.state == control.bit_generator.state
        assert view._rate_index is None

    compare()
    assert type(slot.rates) is native._XdemRateIndex
    original = slot.rates
    compare()
    compare(buffered=True)
    for i in (0, 213, -1):
        p[i] = 0.00198
        compare()
    assert slot.rates is not original
    for n in (1, 2, 1023, 1025, 12000, 12001):
        compare(n)
    for rate in (0., 1., 0.45, 0.0001):
        p[-1] = rate
        compare()
    for obj, name in ((core, "_pcg_counts"), (core, "_pcg_compatible"), (core, "_try_count_offsets"),
                      (native, "_xdem_pcg_offsets"), (native, "xdem_indexed_count_offsets")):
        with monkeypatch.context() as change:
            change.setattr(obj, name, lambda *a: pytest.fail("called a replaced count helper"))
            compare()
    with _without_native():
        compare()


@needs_compiler
@pytest.mark.parametrize("obs", [False, True])
def test_gpu_workspace_refreshes_changed_targets(gpu, obs, monkeypatch):
    from sdim._magic_xdem import XdemModel, _LineTable

    n = 11001
    p = np.full(n, 0.0002)
    p[0] = 0.015
    ptr = np.arange(0, 2*n+1, 2, dtype=np.int64)
    idx = np.tile(np.array([0, 25 if obs else 24], dtype=np.int64), n)
    fixed = ptr.nbytes + idx.nbytes
    table = _LineTable(p.view(), ptr.view(), idx.view(), {})
    for a in (table._p, table._ptr, table._idx):
        a.flags.writeable = False
    model = XdemModel(25, int(obs), tc=n, lines=table)
    send = gpu.driver.cuMemcpyHtoD_v2
    options = dict(bit_packed=True, seed=51)

    def compare(full):
        sizes = []

        def copy(dst, src, size):
            sizes.append(size)
            send(dst, src, size)

        with monkeypatch.context() as watch:
            watch.setattr(gpu.driver, "cuMemcpyHtoD_v2", copy)
            got = _gpu_xdem._sample(model, 1024, gpu=gpu, **options)
        other = XdemModel(25, int(obs), tc=n, lines=_LineTable(p.copy(), ptr.copy(), idx.copy(), {}))
        _same_rows(got, other.sample(1024, **options))
        assert len(sizes) == 1 and (sizes[0] >= fixed) == full
        return got

    compare(True)  # first call retains no allocation
    compare(True)
    original = compare(False)
    idx[0] = 1
    changed = compare(True)
    assert not np.array_equal(original[0], changed[0])
    compare(False)
    ptr[1] = 1
    compare(True)
    p[0] = 0.007
    compare(False)
    # A full upload outside the shortcut overwrites the same block. Even
    # restoring the old arrays must not allow a stale prefix on the next draw.
    idx[0] = 2
    with monkeypatch.context() as change:
        change.setattr(_gpu_xdem, "_upload_columns", lambda *a: None)
        compare(True)
    idx[0] = 1
    compare(True)
    compare(False)
    ptr[1] = -1
    with pytest.raises(ValueError, match="invalid t_ptr"):
        _gpu_xdem._sample(model, 1024, gpu=gpu, **options)
    assert not model._gpu_workspace.idle
    ptr[1] = 2
    compare(True)

    def interrupted(dst, src, size):
        assert size < fixed
        send(dst, src, size)
        raise KeyboardInterrupt

    with monkeypatch.context() as change:
        change.setattr(gpu.driver, "cuMemcpyHtoD_v2", interrupted)
        with pytest.raises(KeyboardInterrupt):
            _gpu_xdem._sample(model, 1024, gpu=gpu, **options)
    assert not model._gpu_workspace.idle and not gpu.driver.library.sdim_test_queued()
    compare(True)
    model.__getstate__()


@needs_compiler
def test_gpu_packed_source_grid(gpu, monkeypatch):
    """An odd number of lines can cover many blocks even on a short draw."""
    from sdim._magic_xdem import XdemModel, _LineTable

    if not np.little_endian:
        pytest.skip("little-endian packed output")
    seen = []
    submit = _gpu.launch

    def capture(device, kernel, args, stream):
        seen.append((type(args), args.items))
        submit(device, kernel, args, stream)

    monkeypatch.setattr(_gpu, "launch", capture)
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "89")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    m = 8193
    p = np.full(m, .0001)
    p[:3] = 1
    ptr = np.arange(m+1, dtype=np.int64)
    one = _gpu_xdem.PackedLineArgs
    two = _gpu_xdem.PackedReadoutArgs
    old = _gpu_xdem.XdemArgs
    for nd, no, shots, kind, count in ((1, 0, 1024, one, m), (9, 0, 1025, one, m),
            (8, 1, 1024, one, m), (16, 7, 1025, one, m), (64, 8, 1027, one, m),
            (1320, 9, 1025, one, m), (1321, 1, 1024, two, 1024), (7, 9, 1027, two, 1027),
            (24, 0, 1023, old, 1023), (65, 0, 2048, one, m), (65, 0, 2049, old, 2049),
            (8192, 1, 1024, two, 1024)):
        idx = np.arange(m, dtype=np.int64) % (nd + no)
        idx[:3] = 0, 0, nd + no - 1
        model = XdemModel(nd, no, tc=m, lines=_LineTable(p, ptr, idx, {}))
        for i in range(3):
            if i == 2:
                idx[1] = (nd + no) // 2
            options = dict(seed=75+i, bit_packed=True, postselect=[0] if i == 1 else None)
            seen.clear()
            got = _gpu_xdem._sample(model, shots, gpu=gpu, **options)
            assert seen == [(kind, count)]
            other = XdemModel(nd, no, tc=m, lines=_LineTable(p, ptr, idx.copy(), {}))
            _same_rows(got, other.sample(shots, **options))
            assert not np.shares_memory(*got[:2])
            for row, width in zip(got[:2], (nd, no), strict=True):
                assert row.flags.c_contiguous and row.flags.owndata
                if width % 8:
                    assert not (row[:, -1] >> (width % 8)).any()
        model.__getstate__()


@needs_compiler
def test_gpu_source_grid_validates_real_shot_count_first(gpu):
    n, m = 1025, 8193
    args = _gpu_xdem.PackedLineArgs(items=n, sources=m, lane_bits=0, detectors=9)
    arrays = dict(t_ptr=np.arange(m+1, dtype=np.int64), t_idx=np.zeros(m, dtype=np.int64))
    first = np.ones(m+1, dtype=np.int64)
    first[0] = 0
    hits = np.array([n], dtype=np.int64)
    with pytest.raises(IndexError, match=f"hits outside its range of {n}"):
        _gpu_xdem._plain_piece(gpu, args, arrays, first, hits, np.empty((n, 2), np.uint8))
    assert not gpu.driver.library.sdim_test_queued()


@pytest.mark.parametrize("count", [0, 1, 32769])
def test_gpu_target_bytes_compare_entire_readonly_buffer(count):
    raw = np.zeros(8 * count + 1, np.uint8)
    column = raw[1:].view(np.int64)
    column.flags.writeable = False
    saved = column.tobytes()
    same = _gpu_xdem._same_target_bytes
    assert same(column, saved)
    assert not same(column, saved + b"\0")
    if count:
        assert not same(column, saved[:-8])
        for i in (1, 4 * count, 8 * count):
            raw[i] = 1
            assert not same(column, saved)
            raw[i] = 0
            assert same(column, saved)


def test_gpu_short_firing_stream_and_refusals(monkeypatch):
    from sdim import _backend, _magic_xdem as core

    native = _backend._native()
    draw = getattr(native, "_xdem_gpu_short_firings", None)
    if draw is None or not core._draws_as_binomial(native.xdem_count_offsets):
        pytest.skip("requires the native CPython short firing helper")

    def child(seed):
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(0,))))

    def compare(n, p, seed):
        a, b = child(seed), child(seed)
        # Preserve the stale upper word of an earlier draw even when
        # binomial produces zero hits on this draw.
        for rng in (a, b):
            rng.integers(2**32, dtype=np.uint32, size=2)
        got = _gpu_xdem._short_from_state(draw, a, n, p)
        assert got is not None
        hits, first = got
        counts = b.binomial(n, p)
        reference = b.integers(n, size=int(counts.sum()), dtype=np.int64)
        start = 0
        for count in counts.tolist():
            end = start + count
            if len(set(reference[start:end])) < count:
                reference[start:end] = b.choice(n, size=count, replace=False)
            start = end
        np.testing.assert_array_equal(first, np.r_[0, counts.cumsum()])
        np.testing.assert_array_equal(hits, reference)
        assert a.bit_generator.state == b.bit_generator.state
        assert hits.dtype == first.dtype == np.int64 and not np.shares_memory(hits, first)

    compare(1024, np.zeros(128), 0)
    for n, size in ((2, 128), (31, 219), (1023, 4095), (1024, 219)):
        p = np.full(size, .25 / n)
        p[:5] = [0., 1., 1., 1. - .7 / n, 3. / (n + 3)]
        p.flags.writeable = False
        compare(n, p, 2**64 - 1)
    p = np.zeros(128)
    p[:8] = [.125, .25, .5, .75, .875, .01, 0., 1.]
    # The startup probe compares a mixed inversion and BTPE draw.
    assert _gpu_xdem._short_draw_agrees(draw, np.__version__)
    for name in ("repeat", "cumsum", "multiply", "array_equal", "arange", "asarray", "r_"):
        with monkeypatch.context() as changed:
            changed.setattr(np, name, lambda *a, **kw: pytest.fail("private compatibility draw called a hook"))
            # Run the startup check directly, as though the binding
            # snapshot already contained this replacement at import.
            assert not _gpu_xdem._short_draw_agrees.__wrapped__(draw, np.__version__)

    rng = child(127)
    for n, a in ((1, p), (1025, p), (1024, p[:-1]), (31, np.zeros(4096)),
                 (512, np.zeros(1025, np.uint8)[1:].view(np.float64))):
        before = rng.bit_generator.state
        assert _gpu_xdem._short_from_state(draw, rng, n, a) is None
        assert rng.bit_generator.state == before
    for invalid in (30/1024, -0.1, 1.1, np.nan):
        p[-1] = invalid
        before = rng.bit_generator.state
        assert _gpu_xdem._short_from_state(draw, rng, 1024, p) is None
        assert rng.bit_generator.state == before
    p[-1] = .0004
    rng.integers(2**32, dtype=np.uint32)
    before = rng.bit_generator.state
    assert _gpu_xdem._short_from_state(draw, rng, 31, p) is None
    assert before == rng.bit_generator.state

    class Device:
        _context = 1

    model = _workspace_file()
    rates = model._line_view()._p
    device = Device()
    factory = np.random.default_rng

    def attempt():
        return _gpu_xdem._short_gpu_draw(model, factory, child(3), 1024, rates)

    assert attempt() is None
    model._gpu_workspace = _gpu_xdem._Slot(model, device)
    original = attempt()
    assert original is not None
    rates[-1] = 1
    assert attempt()[1][-1] != original[1][-1]
    for owner, name in ((native, "_xdem_gpu_short_firings"), (native, "xdem_redraw"),
                        (native, "xdem_repeats"), (core, "_index_by_shot"),
                        (core, "_native_redraw"), (np, "repeat"), (np, "cumsum"),
                        (_gpu_xdem, "_plain_fired"), (np.random, "default_rng")):
        with monkeypatch.context() as replace:
            replace.setattr(owner, name, lambda *a: pytest.fail("replacement called by private draw"))
            assert attempt() is None
    with _without_native():
        assert attempt() is None


@needs_compiler
def test_gpu_grid_different_lengths_and_cached_hit_limit(gpu, monkeypatch):
    """Warm a target prefix, then shorten the next draw by one shot."""
    from sdim._magic_xdem import XdemModel, _LineTable

    if not np.little_endian:
        pytest.skip("little-endian packed output")
    m = 11001
    ptr = np.arange(0, 2*m+1, 2, dtype=np.int64)
    idx = np.tile(np.array([0, 1], dtype=np.int64), m)
    p = np.full(m, 0.0002)
    model = XdemModel(9, 0, tc=m, lines=_LineTable(p, ptr, idx, {}))
    columns = dict(t_ptr=ptr, t_idx=idx)
    first = np.ones(m+1, dtype=np.int64)
    first[0] = 0
    hits = np.array([1024], dtype=np.int64)
    calls = []
    submit = _gpu.launch

    def capture(device, kernel, args, stream):
        calls.append((type(args), args.items))
        submit(device, kernel, args, stream)

    monkeypatch.setattr(_gpu, "launch", capture)

    def piece(n):
        args = _gpu_xdem.PackedLineArgs(items=n, sources=m, detectors=9)
        out = np.empty((n, 2), dtype=np.uint8)
        assert _gpu_xdem._plain_piece(gpu, args, columns, first, hits, out, model=model)
        expected = np.zeros_like(out)
        expected[hits[0], 0] = 3
        np.testing.assert_array_equal(out, expected)

    for _ in range(3):
        piece(1025)
    assert model._gpu_workspace.idle[0].targets is not None
    assert calls == [(_gpu_xdem.PackedLineArgs, m)] * 3
    with monkeypatch.context() as guard:
        guard.setattr(_gpu, "launch", lambda *a: pytest.fail("launched with out-of-range hit"))
        with pytest.raises(IndexError, match="hits outside its range of 1024"):
            piece(1024)
    assert not model._gpu_workspace.idle and not gpu.driver.library.sdim_test_queued()
    hits[0] = 1023
    piece(1024)

    class Count:
        def __init__(self, n):
            self.n = n

        def __index__(self):
            value, self.n = self.n, None
            return value

    for n in (1024, 1025, 2750, 2751, 1023, 1024):
        shots = Count(n)
        calls.clear()
        kw = dict(bit_packed=True, seed=81+n)
        got = _gpu_xdem._sample(model, shots, gpu=gpu, **kw)
        assert shots.n is None
        assert calls == ([(_gpu_xdem.PackedLineArgs, m)] if 1024 <= n <= 2750 else [(_gpu_xdem.XdemArgs, n)])
        _same_rows(got, model.sample(n, **kw))
    model.__getstate__()


@needs_compiler
def test_one_large_workspace_per_device(gpu, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from sdim._magic_xdem import XdemModel, _LineTable

    if not np.little_endian:
        pytest.skip("direct packed kernels require little endian")
    held = gpu.driver.library.sdim_test_held
    before = held()
    m = 11001

    def make(bit):
        p = np.zeros(m)
        p[0] = 1
        ptr = np.arange(0, 2*m + 1, 2, dtype=np.int64)
        idx = np.tile(np.array([bit, 1024], np.int64), m)
        return XdemModel(1025, 0, tc=m, lines=_LineTable(p, ptr, idx, {}))

    def sample(model, shots=16384):
        d, o = _gpu_xdem._sample(model, shots, gpu=gpu, bit_packed=True, seed=17)
        assert d.shape == (shots, 129) and o.shape == (shots, 0)
        assert (d[:, 0] == 1 << int(model.lines._idx[0])).all()
        assert not d[:, 1:-1].any() and (d[:, -1] == 1).all()

    a, b = make(1), make(2)
    for model in (a, b):
        sample(model)
        assert not model._gpu_workspace.idle
    assert held() == before
    submit = _gpu.launch
    fence = threading.Barrier(2, timeout=20)

    def overlap(*args):
        fence.wait()
        submit(*args)

    with monkeypatch.context() as change, ThreadPoolExecutor(max_workers=2) as workers:
        change.setattr(_gpu, "launch", overlap)
        list(workers.map(sample, (a, b)))
    owner, other = (a, b) if a._gpu_workspace.idle else (b, a)
    assert not other._gpu_workspace.idle and held() == before + 1
    assert _gpu_xdem._large_owner(gpu) is owner._gpu_workspace.idle[0]
    assert 2 << 20 < owner._gpu_workspace.idle[0].capacity <= 16 << 20
    owner.lines._idx[0] = 4
    sample(owner)
    sample(other)
    assert not other._gpu_workspace.idle and held() == before + 1

    # Shrinking the model's next draw must release its large reservation.
    sample(owner, 1024)
    assert owner._gpu_workspace.idle[0].capacity <= 2 << 20
    assert _gpu_xdem._large_owner(gpu) is None
    sample(other)
    assert _gpu_xdem._large_owner(gpu) is other._gpu_workspace.idle[0]
    assert held() == before + 2
    other.__getstate__()
    owner.__getstate__()
    assert held() == before and _gpu_xdem._large_owner(gpu) is None

    # Refuse a large reservation when total device memory is too low.
    with monkeypatch.context() as change:
        change.setattr(gpu, "memory", 128 << 20)
        sample(a)
        sample(a)
        assert held() == before
    sample(a)
    sample(b)
    offer = _gpu_xdem._Slot._offer_large

    def recurse(slot, block):
        sample(b)
        assert not b._gpu_workspace.idle
        return offer(slot, block)

    with monkeypatch.context() as change:
        change.setattr(_gpu_xdem._Slot, "_offer_large", recurse)
        sample(a)
    assert held() == before + 1

    def fail(*args):
        submit(*args)
        raise KeyboardInterrupt

    with monkeypatch.context() as change:
        change.setattr(_gpu, "launch", fail)
        with pytest.raises(KeyboardInterrupt):
            sample(a)
    assert not a._gpu_workspace.idle and held() == before
    assert not gpu.driver.library.sdim_test_queued()


def test_short_gpu_startup_rejects_every_changed_result():
    from sdim import _backend, _magic_xdem as core

    native = _backend._native()
    draw = getattr(native, "_xdem_gpu_short_firings", None)
    if draw is None or not core._draws_as_binomial(native.xdem_count_offsets):
        pytest.skip("requires compatible native GPU hit preparation")
    check = _gpu_xdem._short_draw_agrees.__wrapped__
    assert check(draw, np.__version__)
    for n in (3, 31, 256, 1024):
        for field in range(6):
            calls = []

            def changed(shots, *args):
                result = list(draw(shots, *args))
                if shots == n:
                    calls.append(shots)
                    if field == 0:
                        result[0][0] ^= 1
                    elif field == 1:
                        result[1][-1] -= 1
                    else:
                        result[field] ^= 1
                return tuple(result)

            assert not check(changed, np.__version__) and calls == [n]


@needs_compiler
@pytest.mark.parametrize("large", [False, True])
def test_gpu_existing_reservation_budget(gpu, monkeypatch, large):
    from sdim._magic_xdem import XdemModel, _LineTable

    if not np.little_endian:
        pytest.skip("direct packed kernels require little endian")
    shots = 16384 if large else 1024
    model = _workspace_file()
    if large:
        m = 4097
        p = np.zeros(m)
        p[0] = 1
        ptr = np.arange(0, 2*m+1, 2, dtype=np.int64)
        idx = np.tile(np.array([2, 1025], np.int64), m)
        model = XdemModel(1025, 1, tc=m, lines=_LineTable(p, ptr, idx, {}))
    kw = dict(bit_packed=True, seed=81)
    held = gpu.driver.library.sdim_test_held
    before = held()

    def sample(n=shots):
        return _gpu_xdem._sample(model, n, gpu=gpu, **kw)

    # All fresh allocations need a successful free-space query.
    with monkeypatch.context() as change:
        change.setenv("SDIM_TEST_GPU_FAIL", "cuMemGetInfo_v2")
        with pytest.raises(_gpu.GpuError, match="cuMemGetInfo_v2 failed"):
            sample()
    expected = model.sample(shots, **kw)
    _same_rows(sample(), expected)
    _same_rows(sample(), expected)
    slot = model._gpu_workspace
    address = slot.idle[0].base
    size = slot.idle[0].capacity
    assert (size > 2 << 20) == large and held() == before + 1
    with monkeypatch.context() as change:
        # Other customers now hold all remaining space. Existing draws
        # need no new device bytes, but an expansion still checks admission.
        change.setenv("SDIM_TEST_GPU_MEMORY", str(size))
        with gpu.current():
            assert gpu.free_memory() == 0
        change.setenv("SDIM_TEST_GPU_FAIL", "cuMemAlloc_v2")
        _same_rows(sample(), expected)
        change.setenv("SDIM_TEST_GPU_FAIL", "cuMemGetInfo_v2")
        _same_rows(sample(), expected)
        with pytest.raises(_gpu.GpuError, match="cuMemGetInfo_v2 failed"):
            sample(4*shots)
    assert slot.idle[0].base == address and held() == before + 1

    def blocked(*args):
        raise _gpu.GpuError("replaced memory query")

    for owner, name in ((gpu, "free_memory"), (_gpu.Device, "free_memory"), (gpu.driver, "cuMemGetInfo_v2")):
        with monkeypatch.context() as change:
            if owner is gpu:
                change.setitem(vars(gpu), name, blocked)
            else:
                change.setattr(owner, name, blocked)
            with pytest.raises(_gpu.GpuError, match="replaced memory query"):
                sample()
    for owner, name in ((_gpu_xdem, "_workspace"), (_gpu_xdem._Slot, "take"), (_gpu_xdem._Scratch, "room")):
        with monkeypatch.context() as change:
            change.setattr(owner, name, lambda *a, **kw: pytest.fail("budget check bypassed"))
            change.setenv("SDIM_TEST_GPU_FAIL", "cuMemGetInfo_v2")
            with pytest.raises(_gpu.GpuError, match="cuMemGetInfo_v2 failed"):
                sample()
    with monkeypatch.context() as change:
        change.setenv("SDIM_TEST_GPU_FAIL", "cuMemcpyDtoH_v2")
        with pytest.raises(_gpu.GpuError, match="cuMemcpyDtoH_v2 failed"):
            sample()
    assert not gpu.driver.library.sdim_test_queued() and not slot.idle and held() == before
    _same_rows(sample(), expected)
    assert held() == before + 1 and slot.idle[0].base
    del slot
    model.__getstate__()
    assert held() == before


@needs_compiler
def test_gpu_occupied_reservation_needs_new_admission(gpu, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    held = gpu.driver.library.sdim_test_held
    before = held()
    model = _workspace_file()
    active, resume = threading.Event(), threading.Event()
    submit = _gpu.launch

    def sample():
        return _gpu_xdem._sample(model, 1024, gpu=gpu, seed=41, bit_packed=True)

    def wait(*args):
        active.set()
        assert resume.wait(20)
        submit(*args)

    first = sample()
    _same_rows(sample(), first)
    address = model._gpu_workspace.idle[0].base
    with monkeypatch.context() as change, ThreadPoolExecutor(max_workers=1) as pool:
        change.setattr(_gpu, "launch", wait)
        future = pool.submit(sample)
        try:
            assert active.wait(20) and not model._gpu_workspace.idle
            with monkeypatch.context() as busy:
                busy.setenv("SDIM_TEST_GPU_FAIL", "cuMemGetInfo_v2")
                with pytest.raises(_gpu.GpuError, match="cuMemGetInfo_v2 failed"):
                    sample()
        finally:
            resume.set()
        _same_rows(future.result(), first)
    assert model._gpu_workspace.idle[0].base == address
    _same_rows(sample(), first)
    model.__getstate__()
    assert held() == before


@needs_compiler
def test_plain_gpu_one_allocation(gpu, monkeypatch):
    """Keep exact packed rows, postselection and the firing stream, including byte and word boundaries."""
    from sdim import shift

    calls = []
    allocate = gpu.driver.cuMemAlloc_v2
    copy = gpu.driver.cuMemcpyDtoH_v2

    def allocated(at, size):
        calls.append(("allocate", size))
        allocate(at, size)

    def copied(to, at, size):
        assert not gpu.driver.library.sdim_test_queued()
        calls.append(("copy", size))
        copy(to, at, size)

    monkeypatch.setattr(gpu.driver, "cuMemAlloc_v2", allocated)
    monkeypatch.setattr(gpu.driver, "cuMemcpyDtoH_v2", copied)
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "3")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "2")
    for width, shots in ((1, 1), (7, 255), (8, 256), (9, 257), (25, 513), (64, 512), (65, 511), (1321, 1024)):
        model = shift.loads(f"error(0.25) D{width - 1}\nerror(0.5) D0\n", sampler_only=True)
        options = dict(seed=17, bit_packed=True, postselect=[0] if shots == 257 else None)
        calls.clear()
        got = _gpu_xdem._sample(model, shots, gpu=gpu, **options)
        assert [name for name, _ in calls] == ["allocate", "copy"]
        assert calls[-1][1] == shots * ((width + 63) // 64) * 8
        assert all(row.flags.c_contiguous for row in got[:2])
        _same_rows(got, model.sample(shots, **options))
        with monkeypatch.context() as old:
            old.setattr(gpu.driver, "cuMemcpyDtoH_v2", None)
            old.setattr(_gpu_xdem, "_PIECE_BYTES", 1)
            _same_rows(got, _gpu_xdem._sample(model, shots, gpu=gpu, **options))


@needs_compiler
def test_plain_gpu_drains_after_error(gpu, monkeypatch):
    from sdim import shift

    model = shift.loads("error(0.25) D0 D63 D64\n", sampler_only=True)
    options = dict(seed=np.random.SeedSequence([7, 11], spawn_key=(3,)), bit_packed=True)
    launch, lib = _gpu.launch, gpu.driver.library
    expected = model.sample(513, **options)
    for failure in (KeyboardInterrupt, _gpu.GpuMemoryError):
        attempts = []

        def stopped(*args):
            launch(*args)
            attempts.append(args[2].items)
            if len(attempts) == 1:
                raise failure()

        with monkeypatch.context() as changed:
            changed.setattr(_gpu, "launch", stopped)
            if failure is KeyboardInterrupt:
                with pytest.raises(KeyboardInterrupt):
                    _gpu_xdem._sample(model, 513, gpu=gpu, **options)
            else:
                _same_rows(_gpu_xdem._sample(model, 513, gpu=gpu, **options), expected)
        assert not lib.sdim_test_queued()
    with monkeypatch.context() as changed:
        changed.setenv("SDIM_TEST_GPU_FAIL", "cuMemcpyDtoH_v2")
        with pytest.raises(_gpu.GpuError, match="cuMemcpyDtoH_v2 failed"):
            _gpu_xdem._sample(model, 513, gpu=gpu, **options)
    _same_rows(_gpu_xdem._sample(model, 513, gpu=gpu, **options), expected)


@needs_compiler
def test_xdem_retry(gpu, monkeypatch):
    """A failed second launch after the first was queued must give back all memory."""
    from sdim._magic_xdem import read_xdem

    model = read_xdem("xdem 1 detectors 1 observables 1 gauge 1 hidden 0 tc 0\n"
                      "axis Q0 img L0 gauge g0\nerror(0.5) D0 rot +Q0")
    calls = []
    launch = _gpu.launch

    def limited(device, kernel, arguments, stream):
        calls.append(arguments.items)
        if len(calls) == 2:
            raise _gpu.GpuMemoryError("allocation failed")
        launch(device, kernel, arguments, stream)

    monkeypatch.setattr(_gpu, "launch", limited)
    options = dict(seed=np.random.SeedSequence([19], spawn_key=(5, 3)), bit_packed=True, postselect=[0])
    _same_rows(_gpu_xdem._sample(model, 259, gpu=gpu, **options), model.sample(259, **options))
    assert calls == [259, 2, 256, 1, 3, 1]


@needs_compiler
def test_xdem_large_seeds(gpu, monkeypatch):
    """One shared pool up to four 32-bit words, then a complete NumPy state per block."""
    from sdim._magic_xdem import read_xdem

    monkeypatch.setattr(_gpu_xdem, "_PIECE_BYTES", 1)
    model = read_xdem("xdem 1 detectors 1 observables 1 gauge 1 hidden 0 tc 0\n"
                      "axis Q0 img L0 gauge g0\nerror(1) D0 rot +Q0")
    for seed in (0, (1 << 128) - 1, 1 << 128):
        _same_rows(_gpu_xdem._sample(model, 257, seed=seed, gpu=gpu), model.sample(257, seed=seed))


@needs_compiler
def test_qxdem_large_products(gpu):
    """Large negative residues throughout the chain and both sides of a table choice."""
    from sdim.magic import MagicDetectorErrorModel

    model = MagicDetectorErrorModel.from_text("""DIMENSION 2147483647
DETECTORS 2
OBSERVABLES 1
AXES 3
GAUGE 3
AXIS A0 T -1 D0=-1 D1=-2 | K0=-2 K1=-1
AXIS A1 T_INV -1 parent=A0 L0=-1 | K0=-1 K2=-2
AXIS A2 T_INV -2 parent=A1 D0=-1 | K1=-1
TABLE T0 2 0.125:0,1 0.25:1,0 0.625:1,1
ERROR(0.8) D1=-1 A0=-1 | L0=1 A2=-1
ERROR(0.3) A1=-1
ERROR[T0] D0=-1 A1=1 | L0=-1 A0=1
""")
    _same_rows(_gpu_xdem._sample(model, 73, seed=29, gpu=gpu), model.sample(73, seed=29))


def test_qxdem_boundaries():
    """The 53-bit cutoffs must straddle the exact CPU decision even at ties."""
    from sdim._geometric import _skip_unit, log_keep
    from sdim.dem import _open_unit

    def unit(x):
        return _open_unit(np.uint64(x) << np.uint64(11))

    for p in (1e-20, 1e-4, 0.25, 0.5, 0.999):
        lk = log_keep(p)
        for k, cut in enumerate(_gpu_xdem._skip_cuts(lk, 17)):
            x = int(cut)
            assert 0 < x < 1 << 53
            assert _skip_unit(unit(x - 1), lk, k + 1) >= k + 1
            assert _skip_unit(unit(x), lk, k + 1) < k + 1
    prob = np.array([0.17, 0.25, 0.49999999999999994, 0.5])
    thin = _gpu_xdem._thin_cuts(np.array([0, len(prob)]), np.array([0.5]), prob)
    assert thin[-1] == (1 << 64) - 1
    for p, cut in zip(prob[:-1], thin[:-1], strict=True):
        assert unit(int(cut) - 1) * 0.5 < p <= unit(int(cut)) * 0.5


def _fired(rows):
    """The detectors that are not zero by shot, as `fired` gives them."""
    shot, column = np.nonzero(rows)
    return np.concatenate([[0], np.cumsum(np.bincount(shot, minlength=len(rows)))]), column, rows[shot, column]


@needs_compiler
@pytest.mark.parametrize("q", [2, 3, 256, 257, 65537])
@pytest.mark.parametrize("observables", [1, 9])
def test_results_from_the_gpu_are_those_of_the_rows_of_the_cpu(gpu, q, observables, monkeypatch):
    """Totals, post-selected observables, fired detectors and rows, for calls that start and end inside tiles."""
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "5")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    # 31 columns take 4 bytes at q = 2, and 75 take 10, so rows start inside words.
    for width in (31, 75):
        dem = _random_model(q, width, 60, width, tables=True)
        dem = DetectorErrorModel(q, width - observables, observables, dem.mechanisms)
        ours, expected, drop = GpuEventStream(dem, 6, gpu), EventStream(dem, 6), np.zeros(width - observables, bool)
        drop[[2, 7, width - observables - 1]] = True
        size = ours.tiles.plan.shots
        ours.tiles.piece_tiles = 3
        for shots in (5, 7 * size + 100, 0, size - 9, 2 * size):
            det, obs = expected.sample(shots)
            totals = ours.totals(shots)
            assert np.array_equal(totals[0], np.count_nonzero(det, axis=0)) and np.array_equal(totals[1], np.count_nonzero(obs, axis=0))

            for chosen in (None, drop):
                det, obs = expected.sample(shots)
                stays = ~det[:, drop].any(axis=1) if chosen is not None else np.ones(shots, bool)
                got, kept = ours.observables(shots, chosen)
                assert kept == stays.sum() and len(got) == kept
                assert np.array_equal(got, np.packbits(obs[stays] != 0, axis=1, bitorder="little") if q == 2 else obs[stays])

            offsets, column, value = ours.fired(shots)
            wanted = _fired(expected.sample(shots)[0])
            assert np.array_equal(offsets, wanted[0]) and np.array_equal(column, wanted[1])
            assert value is None if q == 2 else np.array_equal(value, wanted[2])

            assert np.array_equal(ours.packed(shots), expected.packed(shots))
            rows = ours.on_gpu(shots)
            assert np.array_equal(rows.to_host(), expected.packed(shots))
            seen = rows.__cuda_array_interface__
            assert seen["shape"] == rows.shape and np.dtype(seen["typestr"]) == rows.dtype and seen["version"] == 3
            rows.close()
            with pytest.raises(ValueError, match="given back"):
                rows.to_host()
        with pytest.raises(ValueError, match="one truth value"):
            ours.observables(3, drop[1:])
        ours.close()


def _frames(circuit, n, q, seed, shots, dtype=np.int64, packed=False):
    """The first rows of the frame sampler on the CPU."""
    plan = plan_of([circuit], n, q)
    source = ForwardShots(plan, seed, shots)
    outs = [np.empty((shots, (w + 7) // 8 if packed else w), np.uint8 if packed else dtype) for w in plan.widths]
    source.fill(source.next(shots), outs, packed)
    return outs


def _with_constants(q, p):
    """A detector whose value is random without noise, and constants on detectors and observables."""
    circuit = Circuit(3, q)
    circuit.add_gate("H", 0)
    for r in range(4):
        circuit.add_gate("CNOT", 0, 1)
        if p:
            circuit.add_gate("N2", 1, 2, prob=p)
        circuit.add_gates("M", [1, 2])
        circuit.add_gate("DETECTOR", expr=f"rec[-1] + {1 + r % (q - 1)}")
        circuit.add_gate("DETECTOR", expr="rec[-2]")
    circuit.add_gate("LOGICAL_OBSERVABLE", expr=f"rec[-1] + {q - 1}")
    return circuit


@needs_compiler
def test_a_circuit_that_is_not_linear_is_refused(gpu):
    circuit = Circuit(1, 3)
    circuit.add_gate("M", 0)
    circuit.add_gate("DETECTOR", expr="rec[-1]*rec[-1]")
    with pytest.raises(ValueError, match="not linear"):
        GpuFrameStream([circuit], 1, 3, 0, gpu)


@needs_compiler
@pytest.mark.parametrize("q", [2, 3, 4, 5, 6, 257, 65537])
def test_circuits_give_the_rows_of_the_cpu(gpu, q, monkeypatch):
    """Every kind of noise, unequal rates, fills that reach a detector, and constants."""
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "7")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    circuits = [(random_circuit(q, seed), 4) for seed in range(8)]
    circuits += [(surface_like(q, 12, 3, own_rates=own), 24) for own in (False, True)]
    circuits += [(_with_constants(q, p), 3) for p in (0, 0.01)]
    fills = first_events = unequal = constants = 0
    for seed, (circuit, n) in enumerate(circuits):
        made = frame_plan([circuit], n, q)
        fills += len(made.fill_blocks)
        first_events += int((made.blocks[:, 0] == ONCE).sum())
        unequal += int((made.blocks[:, 5] >= 0).sum())
        constants += made.constants >= 0
        shots = 5 * made.shots + 70
        for dtype, packed in [(np.int64, False), (np.uint32, False)] + [(np.uint8, True)] * (q == 2):
            ours, wanted = GpuFrameStream([circuit], n, q, seed, gpu, made), _frames(circuit, n, q, seed, shots, dtype, packed)
            ours.tiles.piece_tiles = 2
            at = 0
            for some in (made.shots - 9, 3 * made.shots, 1, shots - 4 * made.shots + 8):
                for a, b in zip(ours.sample(some, dtype, packed), wanted, strict=True):
                    assert a.dtype == b.dtype and np.array_equal(a, b[at:at + some])
                at += some
            ours.close()
        det, obs = _frames(circuit, n, q, seed, shots)
        ours = GpuFrameStream([circuit], n, q, seed, gpu, made)
        totals = ours.totals(shots)
        assert np.array_equal(totals[0], np.count_nonzero(det, axis=0)) and np.array_equal(totals[1], np.count_nonzero(obs, axis=0))
        ours.close()
    assert fills and first_events and unequal and constants == 2


def test_packed_frame_writer_masks_the_last_byte():
    """Include deliberately dirty padding even though the kernels zero it."""
    from types import SimpleNamespace

    stream = object.__new__(GpuFrameStream)
    stream.tiles = SimpleNamespace(plan=SimpleNamespace(dimension=2))
    rng = np.random.default_rng(12)
    for width in (0, 1, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32, 33, 57, 63, 64, 65, 71, 72, 129, 1321):
        stream.columns = width, 0
        rows = rng.integers(0, 256, size=(19, (width + 7) // 8), dtype=np.uint8)
        rows[0] = 255
        want = rows.copy()
        if width % 8:
            want[:, -1] &= (1 << (width % 8)) - 1
        rows.flags.writeable = False
        det = np.empty_like(rows)
        stream._write(rows, det, np.empty((len(rows), 0), np.uint8), True, False)
        assert np.array_equal(det, want), width


def _packed_frame_circuit(separate):
    circuit = Circuit(1, 2)
    circuit.add_gate("N1", 0, noise_channel="f", prob=0.25)
    circuit.add_gate("M", 0)
    for i in range(25):
        circuit.add_gate("DETECTOR", expr="rec[-1]" if i % 2 == 0 else "rec[-1] + 1")
    if separate:
        circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1] + 1")
    return circuit


@needs_compiler
def test_packed_frame_invalid_isa_keeps_the_first_draw(gpu, monkeypatch):
    from sdim import _backend

    if _backend._native() is None:
        pytest.skip("needs the native extension")
    circuit = _packed_frame_circuit(False)
    want = _frames(circuit, 1, 2, 17, 12, np.uint8, True)
    stream = GpuFrameStream([circuit], 1, 2, 17, gpu)
    try:
        with monkeypatch.context() as change:
            change.setenv("SDIM_NATIVE_ISA", "sse9")
            change.setattr(_backend, "_default_isa", None)
            with pytest.raises(ValueError, match="SDIM_NATIVE_ISA='sse9' is not supported"):
                stream.sample(5, bit_packed=True)
            assert stream._next == 0
            with _without_native():
                first = stream.sample(5, bit_packed=True)
        second = stream.sample(7, bit_packed=True)
    finally:
        stream.close()
    for a, b, expected in zip(first, second, want, strict=True):
        assert np.array_equal(np.concatenate([a, b]), expected)


@needs_compiler
@pytest.mark.parametrize("separate", [False, True])
def test_packed_frame_calls_across_partial_tiles(gpu, separate):
    """A retained result must survive reuse of the pinned rows, then close."""
    circuit = _packed_frame_circuit(separate)
    stream = GpuFrameStream([circuit], 1, 2, 17, gpu)
    stream.tiles.piece_tiles = 1
    size = stream.tiles.plan.shots
    cells = ((3, False), (size - 1, True), (0, True), (11, None),
             (2 * size + 9, True), (7, False), (size + 1, True))
    saved = []
    try:
        for n, packed in cells:
            if packed is None:
                saved.append((stream.packed(n),))
            else:
                with _without_native() if n == size + 1 else nullcontext():
                    saved.append(stream.sample(n, np.uint8, packed))
    finally:
        stream.close()
    wanted = _frames(circuit, 1, 2, 17, sum(n for n, _ in cells), np.uint8)
    at = 0
    for (n, packed), actual in zip(cells, saved, strict=True):
        parts = [a[at:at+n] for a in wanted]
        if packed is None:
            parts = [np.concatenate(parts, axis=1)]
        for a, part in zip(actual, parts, strict=True):
            expect = np.packbits(part, axis=1, bitorder="little") if packed is not False else part
            assert a.flags.c_contiguous and a.dtype == np.uint8 and np.array_equal(a, expect)
        at += n


def _records(circuit, n, q, seed, shots, packed=False):
    plan = measurement_records.plan_of([circuit], n, q)
    plan.expect(shots)
    out = np.empty((shots, plan.packed_width if packed else plan.columns), np.uint8 if packed else np.int64)
    plan.fill(tuple(map(int, _stream_key(seed))), 0, out, packed)
    return out


def test_record_writer_padding_and_fallback(monkeypatch):
    from types import SimpleNamespace

    stream = object.__new__(GpuRecordStream)
    stream.tiles = SimpleNamespace(plan=SimpleNamespace(dimension=2))
    rng = np.random.default_rng(56)
    for width in (1, 7, 8, 9, 15, 16, 17, 24, 25, 31, 32, 33, 57, 64, 65, 71, 73, 121, 128, 511, 512):
        stream.columns = width, 0
        size = (width + 7) // 8
        src = rng.integers(0, 256, size=1+19*size, dtype=np.uint8)[1:].reshape(19, size)
        src[0] = 255
        src.flags.writeable = False
        out, empty = np.empty_like(src), np.empty((19, 0), np.uint8)
        stream._write(src, out, empty, True, False)
        want = np.unpackbits(src, axis=1, count=width, bitorder="little")
        assert np.array_equal(out, np.packbits(want, axis=1, bitorder="little")), width

    # Delegate unusual buffers before trying to copy or convert them.
    fallback = Mock()
    monkeypatch.setattr(_gpu_events.GpuStream, "_write", fallback)
    data = np.ones((13, 16), np.uint8)
    ro = data.copy()
    ro.flags.writeable = False
    empty = np.empty((13, 0), np.uint8)
    stream.columns = 121, 0

    class DeviceRows:
        def __array__(self, *args, **kw):
            pytest.fail("attempted host conversion")

    cases = [(DeviceRows(), data, empty), (data, DeviceRows(), empty), (data, data, DeviceRows()),
             (data[:, ::-1], data, empty), (data[:, :15].copy(), data[:, :15].copy(), empty),
             (data, ro, empty), (data, data, data), (data, data.astype(np.int32), empty)]
    for src, out, other in cases:
        stream._write(src, out, other, True, False)
    stream._write(data, data, empty, True, True)
    assert fallback.call_count == len(cases) + 1


@needs_compiler
def test_record_writer_invalid_isa_and_retry(gpu, monkeypatch):
    from sdim import _backend

    if _backend._native() is None:
        pytest.skip("needs the native extension")
    c = Circuit(1, 2)
    for _ in range(121):
        c.add_gate("H", 0)
        c.add_gate("M", 0)
    expected = _records(c, 1, 2, 91, 1057, packed=True)
    stream = GpuRecordStream([c], 1, 2, 91, gpu)
    try:
        with monkeypatch.context() as change:
            change.setenv("SDIM_NATIVE_ISA", "sse9")
            change.setattr(_backend, "_default_isa", None)
            with pytest.raises(ValueError, match="SDIM_NATIVE_ISA='sse9' is not supported"):
                stream.sample(23, bit_packed=True)
            assert stream._next == 0
            with _without_native():
                first = stream.sample(23, bit_packed=True)
        dense = stream.sample(17, np.uint8)
        tail = stream.sample(1017, bit_packed=True)
    finally:
        stream.close()
    assert np.array_equal(np.concatenate([first, np.packbits(dense, axis=1, bitorder="little"), tail]), expected)


def _coins(q, n, rounds):
    """Only random records, more of them than a block of fills has."""
    circuit = Circuit(n, q)
    for _ in range(rounds):
        circuit.add_gates("H", list(range(n)))
        circuit.add_gates("M", list(range(n)))
    return circuit


@needs_compiler
@pytest.mark.parametrize("q", (2, 3, 5, 7, 251, 257, 65537, 2147483629))
def test_records_are_those_of_the_cpu(gpu, q, monkeypatch):
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "7")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    circuits = [(random_circuit(q, seed), 4) for seed in range(8)]
    circuits += [(surface_like(q, 12, rounds), 24) for rounds in (3, 9)] + [(_with_constants(q, p), 3) for p in (0, 0.01)]
    circuits += [(_coins(q, 30, 40), 30)]
    folded = 0
    for seed, (circuit, n) in enumerate(circuits):
        made = record_plan([circuit], n, q)
        folded += made.many_relations > len(made.relations.own)
        # Few tiles, but parts of them at both ends.
        few = min(made.noise.shots, 256)
        shots = 4 * few + 3 * made.noise.shots + 70
        for dtype, packed in [(np.int64, False), (np.uint32, False)] + [(np.uint8, True)] * (q == 2):
            ours, wanted = GpuRecordStream([circuit], n, q, seed, gpu, made), _records(circuit, n, q, seed, shots, packed)
            ours.tiles.piece_tiles = 2
            at = 0
            for some in (few - 9, 3 * made.noise.shots, 1, shots - few - 3 * made.noise.shots + 8):
                a = ours.sample(some, dtype, packed)
                assert a.dtype == dtype and np.array_equal(a, wanted[at:at + some])
                at += some
            ours.close()
        ours = GpuRecordStream([circuit], n, q, seed, gpu, made)
        assert np.array_equal(ours.totals(shots)[0], np.count_nonzero(_records(circuit, n, q, seed, shots), axis=0))
        ours.close()
    assert folded and len(made.random) == 1200


@needs_compiler
@pytest.mark.parametrize("q", (2, 3, 257, 65537, 2147483629))
def test_record_measurements_only(gpu, q):
    """A discarded fixed RESET, an unseen random fill and a RESET that determines M on a second qudit."""
    c = Circuit(3, q)
    for _ in range(13):
        c.add_gate("RESET", 0)
        c.add_gate("H", 2)
        c.add_gate("RESET", 2)
        c.add_gate("H", 0)
        c.add_gate("CNOT", 0, 1)
        c.add_gate("RESET", 0)
        c.add_gate("N1", 1, noise_channel="f", prob=0.25)
        c.add_gate("M", 1)
        c.add_gate("M_X", 2)
        c.add_gate("RESET", 2)
        c.add_gate("RESET", 1)
        c.add_gate("N1", 0, noise_channel="f", prob=0.125)
        c.add_gate("M", 0)
    cpu = measurement_records.plan_of([c], 3, q, reset_columns=False)
    assert {-1, -2} <= set(cpu.slots.tolist()) and max(cpu.slots) >= cpu.columns
    normal = record_plan([c], 3, q)
    plan = record_plan([c], 3, q, reset_columns=False)
    assert normal.records == normal.noise.width == cpu.records
    assert plan.records == cpu.columns == 39
    assert plan.records < plan.noise.width < normal.records
    assert len(plan.random) == len(normal.random)
    seed = 987
    shots = 2 * plan.noise.shots + 19
    keep = np.flatnonzero((cpu.slots >= 0) & (cpu.slots < cpu.columns))
    dense = _records(c, 3, q, seed, shots)[:, keep]
    for packed in (False, True) if q == 2 else (False,):
        want = np.packbits(dense, axis=1, bitorder="little") if packed else dense
        dtype = np.uint8 if packed else np.int64
        stream = GpuRecordStream([c], 3, q, seed, gpu, plan)
        try:
            stream.tiles.piece_tiles = 1
            at = 0
            for some in (0, 7, plan.noise.shots, 1, shots - plan.noise.shots - 8):
                rows = stream.sample(some, dtype, packed)
                assert rows.dtype == dtype and rows.flags.c_contiguous and np.array_equal(rows, want[at:at + some])
                at += some
        finally:
            stream.close()
    stream = GpuRecordStream([c], 3, q, seed, gpu, plan)
    try:
        assert np.array_equal(stream.totals(shots)[0], np.count_nonzero(dense, axis=0))
    finally:
        stream.close()


@needs_compiler
def test_gpu_record_table_upload(gpu, monkeypatch):
    from sdim import _gpu_records as records

    fields = dict(a=np.arange(3, dtype=np.uint32), b=np.arange(4, dtype=np.int64).reshape(2, 2),
                  c=np.empty((0, 4), np.int64), d=np.array([17], np.int32))
    fields["b"].flags.writeable = False
    transfers = []
    original = gpu.driver.cuMemcpyHtoD_v2

    def copied(base, source, size):
        transfers.append((base, ctypes.string_at(source, size)))
        original(base, source, size)

    with gpu.current(), monkeypatch.context() as change:
        change.setattr(gpu.driver, "cuMemcpyHtoD_v2", copied)
        mem = _gpu.Memory(gpu)
        try:
            assert records._upload_table(mem, {"a": fields["a"][::2]}) is None
            assert records._upload_table(mem, {"a": fields["a"].view(np.uint8)}) is None
            with monkeypatch.context() as narrow:
                narrow.setattr(records, "_TABLE_LIMIT", 47)
                assert records._upload_table(mem, fields) is None
            assert not transfers
            table = records._upload_table(mem, fields)
            (base, packed), = transfers
            assert len(packed) == sum(max(8, a.nbytes) for a in fields.values())
            for name, a in fields.items():
                i = table[name] - base
                assert table[name] % a.itemsize == 0 and 0 <= i < len(packed)
                assert packed[i:i + a.nbytes] == a.tobytes()
            change.setenv("SDIM_TEST_GPU_FAIL", "cuMemcpyHtoD_v2")
            with pytest.raises(_gpu.GpuError, match="cuMemcpyHtoD_v2 failed"):
                records._upload_table(mem, fields)
            assert len(transfers) == 2
        finally:
            mem.close()


@needs_compiler
def test_gpu_record_table_admission(gpu, monkeypatch):
    c = Circuit(2, 2)
    c.add_gate("N1", 0, noise_channel="f", prob=0.25)
    c.add_gate("M", 0)
    c.add_gate("H", 1)
    c.add_gate("M", 1)
    plan = record_plan([c], 2, 2)
    expected = _records(c, 2, 2, 406, 1025, packed=True)
    allocate = gpu.driver.cuMemAlloc_v2
    original = _gpu.Memory.copy_of
    for mode in ("joined", "fragmented", "hook"):
        calls, copies = [], []

        def limited(dest, size):
            calls.append(size)
            if mode == "fragmented" and len(calls) == 1:
                raise _gpu.GpuMemoryError("no contiguous room")
            return allocate(dest, size)

        def traced(memory, array):
            copies.append(array.nbytes)
            return original(memory, array)

        with monkeypatch.context() as change:
            change.setattr(gpu.driver, "cuMemAlloc_v2", limited)
            if mode == "hook":
                change.setattr(_gpu.Memory, "copy_of", traced)
            stream = GpuRecordStream([c], 2, 2, 406, gpu, plan)
            try:
                groups = 9 + 2 * int(plan.noise.parts is not None)
                if mode == "hook":
                    assert len(copies) == len(calls) == groups + 7
                elif mode == "fragmented":
                    assert len(calls) == groups + 2 and calls[0] == sum(calls[1:-1])
                else:
                    assert len(calls) == 2
                assert np.array_equal(stream.sample(1025, np.uint8, True), expected)
            finally:
                stream.close()


@needs_compiler
@pytest.mark.parametrize("q", (2, 3))
def test_record_resets_only(gpu, q):
    for coin in (False, True):
        c = Circuit(1, q)
        if coin:
            c.add_gate("H", 0)
        c.add_gate("RESET", 0)
        plan = record_plan([c], 1, q, reset_columns=False)
        assert plan.records == 0
        sample = GpuRecordStream([c], 1, q, 134, gpu, plan)
        try:
            assert sample.sample(67).shape == (67, 0)
            if q == 2:
                assert sample.sample(13, np.uint8, True).shape == (13, 0)
        finally:
            sample.close()


def test_record_one_level_direct_sums():
    from sdim._gpu_records import _one_level

    # A chain of four has three outputs that need a sum. Read its
    # original middle columns only through their auxiliary slots.
    for chains in (1, 9, 64):
        width = 4 * chains
        given, want = [], []
        for i in range(chains):
            a = 4*i
            b = width + 2*i
            given.extend([[a], [a, a+1], [a+1, a+2], [a+2, a+3]])
            want.extend([[a, b, a+1], [a, b, b+1, a+2], [a, b, b+1, a+3]])

        def csr(eq):
            rows = np.array([r for row in eq for r in row], dtype=np.int64)
            return np.cumsum([0, *map(len, eq)]), rows, np.ones_like(rows)

        columns, size, sums = _one_level(*csr(given), np.array([0, 1, 1, 1] * chains), width)
        assert size == width + 2*chains and len(set(columns)) == width
        assert sums.parts.tolist() == [[0, 0, 3*chains, 0]]
        assert sums.levels.tolist() == [0, 3*chains]
        assert _written_out(sums) == _written_out(fold(*csr(want), np.array([1, 0, 1] * chains), 2))


def test_record_one_level():
    from sdim._gpu_records import _one_level

    # Non-monotone output slots, a shared constant, and duplicate
    # ancestors which cancel on two paths. Try every independent input.
    eq = [[2], [2, 0], [0, 3], [3, 2, 1], [1, 3, 4]]
    bit = [0, 1, 1, 0, 0]

    def build(equations, constants):
        rows = np.asarray([i for row in equations for i in row], dtype=np.int64)
        ends = np.cumsum([0, *map(len, equations)])
        return _one_level(ends, rows, np.ones_like(rows), np.asarray(constants), len(constants))

    columns, width, sums = build(eq, bit)
    assert width == 8 and sums.levels.tolist() == [0, 4]
    writes = _written_out(sums)
    for mask in range(32):
        want, got = [0] * 5, [0] * width
        for i, (row, col) in enumerate(zip(eq, columns)):
            value = (mask >> i) & 1
            got[col] = value
            want[row[-1]] = (value + bit[i] + sum(want[t] for t in row[:-1])) % 2
        # Simultaneous reads must be valid in either execution order.
        before = got.copy()
        for own, value, terms, _ in reversed(writes):
            got[own] = (before[own] + value + sum(before[t] for t in terms)) % 2
        assert got[:5] == want
    assert build([[0], [0, 1]], [0, 0]) is None
    assert build([[1, 0], [1]], [0, 0]) is None
    assert build([[0], [0]], [0, 0]) is None
    assert build([[0]] + [[i - 1, i] for i in range(1, 25)], [0] * 25) is None
    assert build([[i] for i in range(256)], [0] * 256)[2].levels.tolist() == [0]
    assert build([[i] for i in range(257)], [0] * 257) is None


@needs_compiler
@pytest.mark.parametrize("gates", (
    "X_ERROR(0.01) 0 1",
    "H 0 1\nZ_ERROR(0.01) 0 1\nH 0 1",
    "DEPOLARIZE1(0.01) 0 1",
    "DEPOLARIZE2(0.01) 0 1",
    "CX 0 1\nH 1\nDEPOLARIZE2(0.01) 0 1\nH 1",
    "X_ERROR(0.01) 0\nCX 0 1\nX_ERROR(0.01) 1",
))
def test_record_masks_native_and_fallback(gpu, gates, monkeypatch):
    from sdim import _gpu_records as records
    from sdim.stim_io import from_stim

    if forward._native_class() is None:
        pytest.skip("needs the native reader")
    c = from_stim("R 0 1\n" + gates + "\nCX 0 1\nM 0 1\n", dimension=2)
    cpu = measurement_records.plan_of([c], 2, 2, reset_columns=False)
    direct = records._record_masks(cpu)
    assert direct is not None and direct.shots == cpu.noise.shots
    make = records._record_masks
    activated = []

    def witness(plan):
        masks = make(plan)
        activated.append(masks is not None)
        return masks

    with monkeypatch.context() as m:
        m.setattr(records, "_record_masks", witness)
        native = record_plan([c], 2, 2, reset_columns=False)
    assert activated == [True]
    for owner, key in ((forward._Kinds, "__init__"), (forward, "operations_of"), (forward, "_can_change"),
                       (records.frames, "_packed"), (records.frames, "_limbs"), (records.frames, "_set_counts"),
                       (records.folds, "ranges"), (forward, "_fields"), (forward.ForwardPlan, "_make_table"),
                       (forward._OperationStore, "block_arrays"), (forward, "_TABLE_SIZE"), (forward, "_digits"),
                       (forward.rules, "tile_shots"), (forward.rules, "block_sources"),
                       (forward._Kinds, "add"), (forward._Kinds, "note"), (forward._Kinds, "factor"),
                       (forward.ForwardPlan, "__init__"), (forward, "refuse")):
        with monkeypatch.context() as m:
            m.setattr(owner, key, lambda *args, **kwargs: None)
            assert make(cpu) is None
    called = []
    read = forward._read_operations

    def hooked(*args):
        called.append(True)
        return read(*args)

    with monkeypatch.context() as m:
        m.setattr(forward, "_read_operations", hooked)
        assert records._record_masks(cpu) is None
        slow = record_plan([c], 2, 2, reset_columns=False)
        assert called
    for name, a, b in zip(native.noise._fields, native.noise, slow.noise):
        if type(a) is np.ndarray:
            assert a.dtype == b.dtype and np.array_equal(a, b), name
        else:
            assert a == b, name
    n, seed = native.noise.shots * 2 + 3, 899
    expected = np.empty((n, cpu.packed_width), np.uint8)
    cpu.expect(n)
    cpu.fill(tuple(map(int, _stream_key(seed))), 0, expected, True)
    stream = GpuRecordStream([c], 2, 2, seed, gpu, native)
    try:
        got = np.concatenate([stream.sample(k, bit_packed=True) for k in (1, 0, n-1)])
        assert np.array_equal(got, expected)
    finally:
        stream.close()


def test_record_mask_reader_hooks(monkeypatch):
    from sdim import _gpu_records as records
    from sdim.stim_io import from_stim

    if forward._native_class() is None:
        pytest.skip("needs the native reader")
    c = from_stim("R 0 1\nX_ERROR(0.01) 0 1\nCX 0 1\nM 0 1\n", dimension=2)
    cpu = measurement_records.plan_of([c], 2, 2, reset_columns=False)
    assert records._record_masks(cpu) is not None
    with monkeypatch.context() as m:
        m.setattr(records.frames, "_MOST_ENTRIES", 0)
        assert records._record_masks(cpu) is None
        with pytest.raises(ValueError, match="table is too large"):
            record_plan([c], 2, 2, reset_columns=False)
    for owner, key in ((forward._Kinds, "__init__"), (forward, "operations_of"), (forward, "_can_change"),
                       (forward._OperationStore, "block_arrays"), (forward, "_digits"),
                       (forward.rules, "tile_shots"), (forward.rules, "block_sources"), (forward.ForwardPlan, "_make_table")):
        read = getattr(owner, key)
        calls = []

        def changed(*args, **kwargs):
            if owner is not forward._Kinds or type(args[0]) is forward._Kinds:
                calls.append(True)
            return read(*args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(owner, key, changed)
            assert records._record_masks(cpu) is None
            assert record_plan([c], 2, 2, reset_columns=False).records == 2
            assert calls, key


def test_record_mask_declines():
    from sdim import _gpu_records as records
    from sdim.stim_io import from_stim

    cls = forward._native_class()
    if cls is None:
        pytest.skip("needs the native reader")
    assert cls(1, 2)._gpu_record_masks() is None
    for gates in ("X_ERROR(0.01) 0\nX_ERROR(0.02) 1", "X_ERROR(0.8) 1",
                  "X_ERROR(0.001) " + "0 " * 341):
        c = from_stim("R 0 1\n" + gates + "\nM 0 1\n", dimension=2)
        cpu = measurement_records.plan_of([c], 2, 2, reset_columns=False)
        assert records._record_masks(cpu) is None
        assert record_plan([c], 2, 2, reset_columns=False).records == 2


@needs_compiler
@pytest.mark.parametrize("q", (2, 3, 257, 65537))
def test_record_single_piece_copy(gpu, q, monkeypatch):
    c, seed = _coins(q, 3, 3), 274
    stream = GpuRecordStream([c], 3, q, seed, gpu)
    tiles = stream.tiles
    n = tiles.plan.shots
    size = n * tiles._stride
    packed = q == 2
    want = _records(c, 3, q, seed, 5*n, packed)
    calls = []
    copy, sync = gpu.driver.cuMemcpyDtoHAsync_v2, gpu.driver.cuStreamSynchronize

    def synchronized(s):
        sync(s)
        calls.append(("sync", s))

    def copied(dst, src, length, s):
        assert length == size
        calls.append(("copy", s))
        copy(dst, src, length, s)

    def take(count):
        return stream.sample(count, np.uint8 if packed else np.int64, packed)

    try:
        monkeypatch.setattr(tiles, "_SINGLE_COPY_BYTES", size)
        with monkeypatch.context() as checked:
            held = Mock(wraps=gpu.driver.cuMemAllocHost_v2)
            checked.setattr(gpu.driver, "cuMemAllocHost_v2", held)
            checked.setattr(gpu.driver, "cuMemcpyDtoHAsync_v2", copied)
            checked.setattr(gpu.driver, "cuStreamSynchronize", synchronized)
            assert not len(take(0)) and not calls
            first = take(n)
            assert np.array_equal(take(n), want[n:2*n])
        assert held.call_count == 1
        piece, = tiles._pieces[2]
        assert calls == [("copy", piece.stream), ("sync", piece.stream)] * 2
        assert piece.columns % 8 == piece.rows % 8 == piece.number % 8 == 0
        assert piece.rows == piece.columns + tiles._column_bytes and piece.number == piece.rows + size
        monkeypatch.setattr(tiles, "_SINGLE_COPY_BYTES", size - 1)
        assert np.array_equal(take(n), want[2*n:3*n])
        assert len(tiles._pieces[2]) == 2
        tiles.drop_pieces()
        monkeypatch.setattr(tiles, "_SINGLE_COPY_BYTES", 4 * size)
        tiles.piece_tiles = 1
        assert np.array_equal(take(2*n), want[3*n:])
        assert len(tiles._pieces[2]) == 2
    finally:
        stream.close()
    assert np.array_equal(first, want[:n])


@needs_compiler
def test_record_single_piece_interrupt(gpu, monkeypatch):
    c = _coins(2, 3, 3)
    stream = GpuRecordStream([c], 3, 2, 78, gpu)
    want = _records(c, 3, 2, 78, 67, True)
    copy = gpu.driver.cuMemcpyDtoHAsync_v2

    def interrupted(*args):
        copy(*args)
        raise KeyboardInterrupt

    try:
        with monkeypatch.context() as changed:
            changed.setattr(gpu.driver, "cuMemcpyDtoHAsync_v2", interrupted)
            with pytest.raises(KeyboardInterrupt):
                stream.sample(1, bit_packed=True)
        for fn in ("cuMemcpyDtoHAsync_v2", "cuStreamSynchronize"):
            with monkeypatch.context() as changed:
                changed.setenv("SDIM_TEST_GPU_FAIL", fn)
                with pytest.raises(_gpu.GpuError, match=fn):
                    stream.sample(1, bit_packed=True)
        assert stream._next == 0
        assert np.array_equal(stream.sample(67, bit_packed=True), want)
    finally:
        stream.close()


@needs_compiler
def test_record_single_piece_fallback(gpu, monkeypatch):
    c = _coins(2, 3, 3)
    stream = GpuRecordStream([c], 3, 2, 78, gpu)
    want = _records(c, 3, 2, 78, 77, True)
    reserve = gpu.driver.cuMemAlloc_v2
    failed = []

    def fragmented(at, size):
        if not failed:
            failed.append(size)
            raise _gpu.GpuMemoryError("fragmented")
        assert size < failed[0]
        reserve(at, size)

    try:
        with monkeypatch.context() as changed:
            changed.setattr(gpu.driver, "cuMemAlloc_v2", fragmented)
            assert np.array_equal(stream.sample(66, bit_packed=True), want[:66])
            assert failed and len(stream.tiles._pieces[2]) == 2
        stream.tiles.drop_pieces()
        with monkeypatch.context() as changed:
            changed.setattr(stream.tiles, "_slots", 1)
            assert np.array_equal(stream.sample(11, bit_packed=True), want[66:])
            assert len(stream.tiles._pieces[2]) == 2
    finally:
        stream.close()


@needs_compiler
@pytest.mark.parametrize("d", (3, 11))
def test_record_small_noise_boundary_and_hooks(gpu, monkeypatch, d):
    from sdim import _gpu_records as records
    from sdim.stim_io import from_stim

    data = " ".join(str(i) for i in range(0, 2*d-1, 2))
    check = " ".join(str(i) for i in range(1, 2*d-1, 2))
    left, right = [" ".join(f"{i+step} {i}" for i in range(1, 2*d-1, 2)) for step in (-1, 1)]
    cycle = f"X_ERROR(0.01) {data}\nCX {left}\nCX {right}\nMR {check}\n"
    c = from_stim(f"R {data} {check}\n" + d*cycle + f"M {data}\n", dimension=2)
    n = 2*d - 1
    plain = record_plan([c], n, 2, reset_columns=False)
    table = plain.noise
    size = sum(max(8, a.nbytes) for a in (table.entries, table.entry, table.choice))
    assert size <= records._ROUND_BYTES and table.parts is None
    assert records._small_noise(table) is table
    with monkeypatch.context() as limits:
        limits.setattr(records, "_ROUND_BYTES", size)
        assert records._small_noise(table) is table
        with pytest.raises(ValueError, match="without fills and constants"):
            records._small_noise(table._replace(constants=0))
        limits.setattr(records, "_ROUND_BYTES", size - 1)
        original = record_plan([c], n, 2, reset_columns=False)
    called = []

    def hooked(plan):
        called.append(True)
        return with_rounds(plan)

    with monkeypatch.context() as hooks:
        hooks.setattr(records, "with_rounds", hooked)
        records._small_noise(table)
        assert called == [True]

    seed = 979
    counts = [0, 1, table.shots + 11, 2 * table.shots - 5]
    oracle = measurement_records.plan_of([c], n, 2, reset_columns=False)
    oracle.expect(sum(counts))
    expected = np.empty((sum(counts), oracle.packed_width), np.uint8)
    oracle.fill(tuple(map(int, _stream_key(seed))), 0, expected, True)
    for plan in (plain, original):
        stream = GpuRecordStream([c], n, 2, seed, gpu, plan)
        try:
            rows = np.concatenate([stream.sample(k, bit_packed=True) for k in counts])
            assert np.array_equal(rows, expected)
        finally:
            stream.close()


@needs_compiler
@pytest.mark.parametrize("distance", [3, 11])
def test_record_parallel_measurements(gpu, distance):
    from sdim.stim_io import from_stim

    d = distance
    data = " ".join(str(2*i) for i in range(d))
    checks = " ".join(str(2*i + 1) for i in range(d - 1))
    lr = [" ".join(f"{j + step} {j}" for j in range(1, 2*d - 1, 2)) for step in (-1, 1)]
    cycle = f"X_ERROR(0.01) {data}\nCX {lr[0]}\nCX {lr[1]}\nMR {checks}\n"
    c = from_stim(f"R {data} {checks}\n" + d*cycle + f"M {data}\n", dimension=2)
    n = 2*d - 1
    plan = record_plan([c], n, 2, reset_columns=False)
    assert plan.records == d*d
    assert len(plan.relations.levels) == (1 if d == 3 else 2)
    assert (plan.noise.width > plan.records) == (d == 11)
    cpu = measurement_records.plan_of([c], n, 2, reset_columns=False)
    shots = 2 * plan.noise.shots + 3
    cpu.expect(shots)
    expected = np.empty((shots, cpu.packed_width), np.uint8)
    cpu.fill(tuple(map(int, _stream_key(231))), 0, expected, True)
    stream = GpuRecordStream([c], n, 2, 231, gpu, plan)
    try:
        stream.tiles.piece_tiles = 1
        lo = 0
        for count in (1, 0, plan.noise.shots, plan.noise.shots + 2):
            got = stream.sample(count, np.uint8, True)
            assert np.array_equal(got, expected[lo:lo + count])
            lo += count
    finally:
        stream.close()


def _written_out(made):
    """The relations as (record, constant, terms, factors), sorted by record, from the parts of `Relations`."""
    out, given = [], set()
    ends = [*made.parts[1:, 0].tolist(), int(made.levels[-1])]
    for (first, kept, size, step), end in zip(made.parts.tolist(), ends, strict=True):
        for number in range(first, end):
            time, i = divmod(number - first, size)
            i += kept
            at = slice(made.ends[i], made.ends[i + 1])
            terms = made.terms[at].astype(np.int64)
            terms = (terms & ~_MOVES) + (terms >= _MOVES) * time * step
            out.append((int(made.own[i]) + time * step, int(made.constants[i]), terms.tolist(), made.factors[at].tolist()))
    # A relation reads no record that its own level or a later one gives.
    given = {}
    for k, (begin, end) in enumerate(zip(made.levels[:-1].tolist(), made.levels[1:].tolist())):
        given |= {out[i][0]: k for i in range(begin, end)}
    for record, _, terms, _ in out:
        assert all(given.get(t, -1) < given[record] for t in terms)
    return sorted(out)


@pytest.mark.parametrize("q", (2, 7))
def test_relations_that_come_again_are_kept_once(q):
    sizes = []
    for rounds in (40, 400):
        ends, rows, coefs, constants = measurement_records.plan_of([surface_like(q, 12, rounds)], 24, q).relations
        made = fold(ends, rows, coefs, constants, q)
        assert _written_out(made) == _written_out(fold_nothing(ends, rows, coefs, constants, q))
        sizes.append(made.nbytes)
    assert sizes[0] == sizes[1]
    # Terms that stay, and one that moves only from some place on.
    for late in (90, 5):
        rng = np.random.default_rng(late)
        own = np.arange(10, 210)
        relations = [[3, o - 7 if k < late else 4, o] for k, o in enumerate(own)]
        factors = [[q - 1, 1, 1]] * 200
        constants = rng.integers(0, q, 4)[np.arange(200) % 4]
        arrays = np.arange(201) * 3, np.concatenate(relations), np.concatenate(factors), constants
        made = fold(*arrays, q)
        assert len(made.own) < 60
        assert _written_out(made) == _written_out(fold_nothing(*arrays, q))


def _rounds(q, rounds):
    """A repetition memory of 6 qudits with first events: an unequal table and a depolarizing error on every pair."""
    circuit, data, ancillas = Circuit(12, q), list(range(6)), list(range(6, 12))
    for r in range(rounds):
        circuit.add_gates("N1", data, pauli_probs={(1, 0): 0.01, (0, 1): 0.002, (q - 1, 1): 0.02})
        for step in (0, 1):
            targets = [(k + step) % 6 for k in data]
            circuit.add_gates("CNOT" if step == 0 else "CNOT_INV", targets, ancillas)
            circuit.add_gates("N2", targets, ancillas, prob=0.004)
        circuit.add_gates("M", ancillas)
        circuit.add_gates("RESET", ancillas)
        for k in data:
            circuit.add_gate("DETECTOR", expr=f"rec[{k - 6}]" + (f" - rec[{k - 12}]" if r else ""))
    return circuit


@needs_compiler
@pytest.mark.parametrize("q", (2, 3, 257))
def test_the_noise_of_rounds_is_kept_once(gpu, q):
    """With equal rates, with first events, and with rates of their own, which stay as they are."""
    folded = 0
    for make, n, equal in ((lambda r: _rounds(q, r), 12, True), (lambda r: surface_like(q, 12, r), 24, True),
                           (lambda r: surface_like(q, 12, r, own_rates=True), 24, False)):
        sizes = []
        for rounds in (40, 80):
            circuit = make(rounds)
            plan = record_plan([circuit], n, q)
            noise = plan.noise
            sizes.append(noise.entry.nbytes + noise.entries.nbytes + noise.choice.nbytes + (0 if noise.parts is None else noise.parts.nbytes))
            shots = 3 * noise.shots + 7
            ours = GpuRecordStream([circuit], n, q, 3, gpu, plan)
            assert np.array_equal(ours.sample(shots), _records(circuit, n, q, 3, shots))
            ours.close()
            whole = frame_plan([circuit], n, q)
            if whole.fill_rows.any() or whole.constants >= 0:
                continue
            made = with_rounds(whole)
            folded += made.parts is not None
            ours, wanted = (GpuFrameStream([circuit], n, q, 3, gpu, one) for one in (made, whole))
            for a, b in zip(ours.sample(shots), wanted.sample(shots), strict=True):
                assert np.array_equal(a, b)
            ours.close()
            wanted.close()
        assert not equal or sizes[1] < 1.2 * sizes[0]
    assert folded


def test_a_plan_with_constants_keeps_its_rounds():
    with pytest.raises(ValueError, match="without fills and constants"):
        with_rounds(frame_plan([_with_constants(3, 0.01)], 3, 3))


def _tangled(q, n, layers, rounds):
    """Random pairs of CNOT with noise between measurements of every qudit, so that relations have many records."""
    rng = np.random.default_rng(q)
    circuit = Circuit(n, q)
    circuit.add_gates("H", np.flatnonzero(rng.random(n) < 0.5).tolist())
    circuit.add_gate("X", 0)
    for _ in range(rounds):
        for _ in range(layers):
            order = rng.permutation(n).tolist()
            circuit.add_gates("CNOT", order[::2], order[1::2])
            circuit.add_gates("N2", order[::2], order[1::2], prob=0.002)
        for k in range(n - 1):
            circuit.add_gate("CNOT", k, k + 1)
        circuit.add_gates("M", list(range(n)))
    return circuit


@needs_compiler
@pytest.mark.skipif(not hasattr(forward, "_zero_records"), reason="the frames of the CPU have no fills of records")
@pytest.mark.parametrize("q", (2, 3, 257, 65537, 2147483629))
def test_records_of_dense_circuits_are_those_of_the_cpu(gpu, q, monkeypatch):
    monkeypatch.setenv("SDIM_TEST_GPU_ORDER", "7")
    monkeypatch.setenv("SDIM_TEST_GPU_THREADS", "3")
    n = {2: 300, 3: 200}.get(q, 150)
    circuit = _tangled(q, n, 10, 3 if q < 257 else 2)
    assert measurement_records.plan_of([circuit], n, q, tell=True) is measurement_records.STOPPED
    made = dense_plan([circuit], n, q)
    first, shots = made.records.noise.shots - 9, 3 * made.records.noise.shots + 70
    np.random.seed(5)
    wanted = Program(circuit).sample_measurements(shots)
    np.random.seed(5)
    seed = forward._draw_seed()
    for dtype, packed in [(np.int64, False)] + [(np.uint8, True)] * (q == 2):
        ours = GpuDenseStream([circuit], n, q, seed, gpu, made)
        rows = np.concatenate([ours.sample(some, dtype, packed) for some in (1, first, shots - first - 1)])
        assert np.array_equal(rows, np.packbits(wanted.astype(np.uint8), axis=1, bitorder="little") if packed else wanted)
        ours.close()
    ours = GpuDenseStream([circuit], n, q, seed, gpu, made)
    assert np.array_equal(ours.totals(shots)[0], np.count_nonzero(wanted, axis=0))
    ours.close()


def test_dense_circuits_that_the_gpu_refuses():
    with pytest.raises(ValueError, match="not a prime|no frames"):
        dense_plan([_coins(6, 2, 1)], 2, 6)


def fold_nothing(*arguments):
    with pytest.MonkeyPatch.context() as m:
        m.setattr("sdim._gpu_folds._FEWEST_SAVED", 1 << 60)
        return fold(*arguments)


@needs_compiler
def test_circuits_without_records_and_those_for_the_cpu(gpu):
    ours = GpuRecordStream([Circuit(2, 3)], 2, 3, 1, gpu)
    assert ours.sample(70).shape == (70, 0)
    ours.close()
    with pytest.raises(ValueError, match="not a prime"):
        record_plan([_coins(6, 2, 1)], 2, 6)


@needs_compiler
def test_results_of_a_model_without_errors(gpu):
    ours = GpuEventStream(DetectorErrorModel(3, 4, 1, []), 6, gpu)
    assert not ours.totals(9)[0].any() and ours.observables(9)[1] == 9 and not ours.fired(9)[0].any()
    assert not ours.packed(9).any() and not ours.on_gpu(9).to_host().any()
    ours.close()


@needs_compiler
def test_a_call_that_raises_leaves_the_stream(driver):
    dem = vectors.mixed_model(3)
    ours = GpuEventStream(dem, 6)
    ours.sample(100)
    driver.setenv("SDIM_TEST_GPU_FAIL", "cuLaunchKernel")
    with pytest.raises(_gpu.GpuError):
        ours.sample(5000)
    driver.delenv("SDIM_TEST_GPU_FAIL")
    expected = EventStream(dem, 6)
    expected.sample(100)
    assert np.array_equal(ours.sample(5000)[0], expected.sample(5000)[0])
    ours.close()


@pytest.fixture
def on_signal():
    """on_signal(what) makes what() the handler of the signal that tests/test_signals.py sends."""
    old = signal.getsignal(SIGNAL)
    yield lambda what: signal.signal(SIGNAL, lambda *_: what())
    signal.signal(SIGNAL, old)


@needs_compiler
@pytest.mark.parametrize("name", ["sample", "close"])
def test_a_signal_handler_that_uses_the_stream_it_stops_is_refused(driver, on_signal, name):
    """It must not wait for the call that it stops, nor free the memory that this one goes on with."""
    dem = vectors.mixed_model(3)
    ours, expected, refused = GpuEventStream(dem, 6), EventStream(dem, 6), []

    def handler():
        with pytest.raises(RuntimeError, match="in the middle of another call"):
            ours.sample(10) if name == "sample" else ours.close()
        refused.append(True)

    on_signal(handler)
    launch = _gpu_events._gpu.launch

    def stopped(*arguments):
        launch(*arguments)
        signal.raise_signal(SIGNAL)

    with driver.context() as inside:
        inside.setattr(_gpu, "launch", stopped)
        rows = ours.sample(20000)
    assert refused
    assert np.array_equal(rows[0], expected.sample(20000)[0])
    assert np.array_equal(ours.sample(5000)[0], expected.sample(5000)[0])
    ours.close()


@needs_compiler
def test_a_signal_handler_that_looks_for_gpus_during_the_first_look(driver, on_signal):
    """Its devices stay the devices of the process."""
    seen, init = [], _gpu._Driver.__init__

    def slow(self):
        init(self)
        if not seen:
            seen.append(None)
            signal.raise_signal(SIGNAL)

    driver.setattr(_gpu._Driver, "__init__", slow)
    on_signal(lambda: seen.append(_gpu.devices()[0]))
    assert _gpu.devices()[0] is seen[1]


def _place(name):
    """(the call that a signal stops, its lock, the same call afterwards) for a place that takes a lock of the GPU code."""
    if name == "look":
        _gpu._found = _gpu._process = None

        def look():
            assert (_gpu._found is None) == (_gpu._process is None)
            assert len(_gpu.devices()) == 1 and _gpu._process == os.getpid()
        return _gpu._look, _gpu._lock, look
    device = _gpu.device()
    if name in ("context", "kernel"):
        def use():
            with device.current():
                if name == "kernel":
                    assert device.kernel("events", "sdim_event_counts")
        device._context = None
        device._modules.clear()
        return use, device._lock, use
    dem = vectors.mixed_model(3)
    ours = GpuEventStream(dem, 6, device)
    if name == "close":
        ours.sample(5000)

        def closed():
            ours.close()
            with pytest.raises(ValueError):
                ours.sample(5000)
        return ours.close, ours._lock, closed

    def rows():
        assert np.array_equal(ours.sample(5000)[0], EventStream(dem, 6).sample(5000)[0])
        ours.close()
    return lambda: ours.sample(5000), ours._lock, rows


@needs_compiler
@pytest.mark.parametrize("name", ["look", "context", "kernel", "sample", "close"])
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")      # a signal in a finalizer
def test_no_lock_stays_held_after_a_signal(driver, on_signal, name):
    """A signal at up to 150 lines spread over a call. The same call then works."""
    class Stop(Exception):
        pass

    def stop():
        raise Stop

    on_signal(stop)
    _place(name)[0]()                               # what a process does once
    _, total = _at_line(_place(name)[0], 0)
    stopped = 0
    for k in sorted({1 + i * total // 150 for i in range(150)}):
        call, lock, again = _place(name)
        try:
            _at_line(call, k)
        except Stop:
            stopped += 1
        assert not lock._is_owned(), k
        again()
    assert stopped > 5


@needs_compiler
def test_an_empty_model_and_no_tiles(gpu):
    for dem in (DetectorErrorModel(3, 4, 1, []), DetectorErrorModel(2, 0, 0, [])):
        drawn = on_gpu(dem, 1, gpu)
        assert np.array_equal(drawn.tiles(0, 2), EventStream(dem, 1).tiles(0, 2))
        drawn.close()
    drawn = on_gpu(vectors.mixed_model(2), 1, gpu)
    assert drawn.tiles(3, 0).shape == (0, 2)
    for bad in ((-1, 1), (0, -1), (rules.MAX_PAIRS, 1)):
        with pytest.raises(ValueError, match="Cannot draw"):
            drawn.tiles(*bad)
    drawn.close()


@needs_compiler
def test_a_short_memory_takes_smaller_pieces(gpu, monkeypatch):
    dem = vectors.mixed_model(5)
    drawn = on_gpu(dem, 2, gpu)
    each = 1024 * drawn._stride
    monkeypatch.setattr("sdim._gpu_events._PIECE_PART", 1)
    monkeypatch.setenv("SDIM_TEST_GPU_MEMORY", str(40 * each))
    assert np.array_equal(drawn.tiles(0, 30), EventStream(dem, 2).tiles(0, 30))
    assert drawn._pieces[0] < 30
    drawn.close()
    monkeypatch.setenv("SDIM_TEST_GPU_MEMORY", str(1 << 30))
    drawn = on_gpu(dem, 2, gpu)
    monkeypatch.setenv("SDIM_TEST_GPU_MEMORY", str(each))
    with pytest.raises(_gpu.GpuMemoryError, match="does not fit in the memory of <GPU 0"):
        drawn.tiles(0, 3)
    with pytest.raises(MemoryError):
        drawn.tiles(0, 3)
    # The stream works again when there is room.
    monkeypatch.setenv("SDIM_TEST_GPU_MEMORY", str(1 << 30))
    assert np.array_equal(drawn.tiles(0, 3), EventStream(dem, 2).tiles(0, 3))
    drawn.close()


@needs_compiler
def test_an_interrupt_waits_for_the_gpu(gpu):
    """What a signal handler raises between two pieces leaves no work on the streams, and the next call is right."""
    dem = vectors.mixed_model(3)
    drawn = on_gpu(dem, 4, gpu)
    drawn.piece_tiles = 1

    def stop(at, rows):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        drawn.each(0, 6, stop)
    assert np.array_equal(drawn.tiles(0, 6), EventStream(dem, 4).tiles(0, 6))
    drawn.close()


def dense_model(q):
    """Lists of fired detectors that need far more room than the rows at q = 2."""
    return DetectorErrorModel(q, 2000, 1, [ErrorMechanism(0.4, [{i: 1}]) for i in range(2001)])


@needs_compiler
@pytest.mark.parametrize("q", (2, 3))
def test_results_that_do_not_fit_take_smaller_pieces(gpu, monkeypatch, q):
    dem = dense_model(q)
    shots = 40000
    with monkeypatch.context() as m:
        m.setenv("SDIM_TEST_GPU_MEMORY", str(16 << 20))
        ours, sizes = GpuEventStream(dem, 3, gpu), []
        make = ours.tiles._make_pieces
        m.setattr(ours.tiles, "_make_pieces", lambda n: sizes.append(make(n)) or sizes[-1])
        got = ours.fired(shots)
        assert len(sizes) > 1 or q > 2
        assert ours.tiles.piece_tiles == GpuEventStream(dem, 3, gpu).tiles.piece_tiles
        ours.close()
    ours = GpuEventStream(dem, 3, gpu)
    for a, b in zip(got, ours.fired(shots), strict=True):
        assert (a is b is None) or np.array_equal(a, b)
    ours.close()
    det = EventStream(dem, 3).sample(shots, np.uint32)[0]
    assert np.array_equal(got[1], np.nonzero(det)[1])
    # One tile that is too large still raises, and the stream has not moved.
    monkeypatch.setenv("SDIM_TEST_GPU_MEMORY", str(3 << 20))
    ours = GpuEventStream(dem, 3, gpu)
    if q == 2:
        with pytest.raises(_gpu.GpuMemoryError):
            ours.fired(shots)
        assert ours._next == 0
    ours.close()


@needs_compiler
@pytest.mark.parametrize("name", ("cuMemAlloc_v2", "cuMemAllocHost_v2", "cuStreamCreate"))
def test_an_interrupt_after_an_allocation_loses_nothing(gpu, monkeypatch, name):
    call = getattr(gpu.driver, name)

    def interrupted(*arguments):
        call(*arguments)
        raise KeyboardInterrupt

    drawn = on_gpu(vectors.mixed_model(3), 4, gpu)
    with monkeypatch.context() as m:
        m.setattr(gpu.driver, name, interrupted)
        with pytest.raises(KeyboardInterrupt):
            drawn.tiles(0, 3)
    drawn.close()       # the fixture sees whether something is still held


@needs_compiler
def test_an_interrupt_while_memory_is_given_back(gpu):
    """At every line of the code that does it: nothing is lost, and no later call uses what is gone."""
    dem, held = vectors.mixed_model(3), gpu.driver.library.sdim_test_held
    size, code = build_plan(dem).shots, {_gpu.__file__, _gpu_events.__file__, _gpu_results.__file__}

    def interrupted(call, line):
        """Whether `call` had so many lines."""
        left = [line]
        injected = KeyboardInterrupt()
        reported = []
        previous = sys.unraisablehook

        def unraisable(report):
            # A weakref finalizer reports a signal instead of propagating it.
            # A signal there still counts as a visit to this line.
            if report.exc_value is injected:
                reported.append(True)
            else:
                previous(report)

        def trace(frame, event, argument):
            if frame.f_code.co_filename not in code or frame.f_code.co_name == "current":
                return None
            if event == "line":
                left[0] -= 1
                if left[0] < 0:
                    sys.settrace(None)
                    raise injected
            return trace

        before = sys.gettrace()
        try:
            sys.unraisablehook = unraisable
            sys.settrace(trace)
            call()
        except KeyboardInterrupt as exc:
            if exc is not injected:
                raise
            assert not reported
            return True
        finally:
            sys.settrace(before)
            sys.unraisablehook = previous
        assert len(reported) == int(left[0] < 0)
        return bool(reported)

    wanted = EventStream(dem, 5).sample(size, np.uint32)
    for what in ("pieces", "results", "stream", "rows"):
        line, more = 0, True
        while more:
            start = held()
            ours = GpuEventStream(dem, 5, gpu)
            ours.sample(size)
            ours._next = 0
            ours.fired(size)
            rows = ours.on_gpu(size)
            more = interrupted({"pieces": ours.tiles.drop_pieces, "results": ours.results.close, "stream": ours.close, "rows": rows.close}[what], line)
            if not ours.tiles.closed:
                ours._next = 0
                for a, b in zip(ours.sample(size, np.uint32), wanted, strict=True):
                    assert np.array_equal(a, b)
                ours._next = 0
                assert np.array_equal(ours.fired(size)[1], np.nonzero(wanted[0])[1])
            ours.close()
            rows.close()
            del rows, ours
            gc.collect()
            assert held() == start, (what, line)
            line += 1
        assert line > 5


@needs_compiler
@pytest.mark.parametrize("how", ("close", "finalizer"))
@pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning")
def test_an_interrupt_between_two_frees_loses_nothing(gpu, monkeypatch, how):
    held, calls = gpu.driver.library.sdim_test_held, []
    start = held()
    memory = _gpu.Memory(gpu)

    def interrupted(name):
        call = gpu.driver.raw[name]

        def run(handle):
            calls.append(name)
            call(handle)
            if len(calls) == 2:
                raise KeyboardInterrupt
        return run

    for name in ("cuStreamSynchronize", "cuStreamDestroy_v2", "cuMemFree_v2", "cuMemFreeHost"):
        monkeypatch.setitem(gpu.driver.raw, name, interrupted(name))
    with gpu.current():
        memory.room(100)
        memory.pinned(100)
        memory.stream()
    if how == "close":
        with pytest.raises(KeyboardInterrupt):
            memory.close()
    else:
        del memory
        gc.collect()
    assert held() == start
    # Nothing waits for a stream that is gone.
    assert calls == ["cuStreamSynchronize", "cuStreamDestroy_v2", "cuMemFreeHost", "cuMemFree_v2"]


@needs_compiler
def test_an_interrupt_at_a_jump_waits_for_the_gpu(gpu):
    """Python looks for signals where a loop jumps back, and in 3.13 the exception table of a `try` can leave that out."""
    drawn, queued = on_gpu(vectors.mixed_model(3), 4, gpu), gpu.driver.library.sdim_test_queued
    wanted = EventStream(vectors.mixed_model(3), 4).tiles(0, 5)
    drawn.piece_tiles = 1
    names: dict = {}

    def interrupted(number):
        """Whether the call had so many places where Python looks for signals."""
        left = [number]

        def trace(frame, event, argument):
            code = frame.f_code
            if code.co_filename != _gpu_events.__file__ or code.co_name not in ("run", "_run_pieces"):
                return None
            frame.f_trace_opcodes = True
            if event == "opcode":
                if code not in names:
                    names[code] = {i.offset: i.opname for i in dis.get_instructions(code)}
                # Python 3.11 uses POP_JUMP_BACKWARD_IF_TRUE for the loops in _run_pieces.
                if names[code].get(frame.f_lasti, "").startswith(("JUMP_BACKWARD", "POP_JUMP_BACKWARD", "RESUME")):
                    left[0] -= 1
                    if left[0] < 0:
                        sys.settrace(None)
                        raise KeyboardInterrupt
            return trace

        # CPython 3.12 checks for a frame requesting opcodes when settrace starts.
        # Waiting for the first call event can leave the entire first run untraced.
        before, caller = sys.gettrace(), sys._getframe()
        opcodes = caller.f_trace_opcodes
        try:
            caller.f_trace_opcodes = True
            sys.settrace(trace)
            drawn.tiles(0, 5)
        except KeyboardInterrupt:
            return True
        finally:
            caller.f_trace_opcodes = opcodes
            sys.settrace(before)
            del caller
        return False

    number = 0
    while interrupted(number):
        assert queued() == 0, number
        assert np.array_equal(drawn.tiles(0, 5), wanted)
        number += 1
    assert number >= 5
    drawn.close()


@needs_compiler
def test_a_collection_can_give_memory_back_while_a_kernel_is_looked_up(gpu, monkeypatch):
    look = gpu.driver.cuModuleGetFunction

    def collected(*arguments):
        gc.collect()
        look(*arguments)

    monkeypatch.setattr(gpu.driver, "cuModuleGetFunction", collected)
    made = []

    def work():
        with gpu.current():
            memory = _gpu.Memory(gpu)
            memory.room(100)
            memory.itself = memory
            del memory
            made.append(gpu.kernel("events", "sdim_event_counts"))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(60)
    assert made


@needs_compiler
def test_a_few_short_tiles_of_odd_rows_stay_on_the_gpu(gpu):
    """The rows of one tile are no multiple of 4 bytes, and the call has fewer than four tiles."""
    dem = DetectorErrorModel(3, 300000, 1, [ErrorMechanism(0.3, [{i: 1}]) for i in range(0, 300001, 1000)])
    ours, cpu = GpuEventStream(dem, 3, gpu), EventStream(dem, 3)
    assert ours.tiles.plan.shots == 1 and ours.tiles._stride % 4
    for shots in (2, 3, 1, 5):
        rows = ours.on_gpu(shots)
        assert np.array_equal(rows.to_host(), cpu.packed(shots))
        rows.close()
    ours.close()


@needs_compiler
def test_a_closed_stream_raises(gpu):
    ours = GpuEventStream(vectors.mixed_model(3), 5, gpu)
    ours.sample(3000)
    rows = ours.on_gpu(3000)
    ours.close()
    ours.close()
    for call in (ours.sample, ours.packed, ours.totals, ours.observables, ours.fired, ours.on_gpu):
        with pytest.raises(ValueError, match="closed"):
            call(3000)
    with pytest.raises(ValueError, match="closed"):
        ours.sample(1)      # which the CPU would draw
    with pytest.raises(ValueError, match="closed"):
        ours.tiles.tiles(0, 1)
    assert rows.to_host().shape[0] == 3000
    rows.close()


@needs_compiler
def test_errors_of_the_driver_have_their_name(driver):
    dem = vectors.mixed_model(2)
    drawn = on_gpu(dem, 4, None)
    for name in ("cuLaunchKernel", "cuMemsetD8Async", "cuStreamSynchronize", "cuMemcpyDtoHAsync_v2"):
        driver.setenv("SDIM_TEST_GPU_FAIL", name)
        with pytest.raises(_gpu.GpuError, match=f"{name} failed: test error"):
            drawn.tiles(0, 2)
        driver.delenv("SDIM_TEST_GPU_FAIL")
        assert np.array_equal(drawn.tiles(0, 2), EventStream(dem, 4).tiles(0, 2))
    drawn.close()


def _refusing_device(monkeypatch):
    """Exercise the driver's error log even on hosts without a Linux C++ toolchain."""
    def count(out):
        ctypes.cast(out, ctypes.POINTER(ctypes.c_int))[0] = 1
        return 0

    def refuse(out, text, n, options, values):
        assert b".version" in text
        assert n == 2 and tuple(options) == (5, 6)
        log = b"line 7: a test error\0"
        assert values[0] and values[1] >= len(log)
        ctypes.memmove(values[0], log, len(log))
        return 999

    library = Mock()
    for name in _gpu._FUNCTIONS:
        getattr(library, name).return_value = 0
    library.cuDeviceGetCount.side_effect = count
    library.cuModuleLoadDataEx.side_effect = refuse
    use(monkeypatch, "refusing-driver")
    with patch.object(ctypes, "CDLL", return_value=library):
        return _gpu.device()


@pytest.mark.parametrize("backend", ["portable", "compiled"] if CXX is not None and sys.platform != "win32" else ["portable"])
def test_a_refused_module_gives_the_log_of_the_driver(backend, request, monkeypatch):
    if backend == "compiled":
        driver = request.getfixturevalue("driver")
        device = _gpu.device()
        device._modules.clear()
        driver.setenv("SDIM_TEST_GPU_FAIL", "cuModuleLoadDataEx")
    else:
        device = _refusing_device(monkeypatch)
    with device.current(), pytest.raises(_gpu.GpuError, match=r"for events\.ptx\. The driver says: line 7: a test error"):
        device.kernel("events", "sdim_event_counts")
    assert "events" not in device._modules


def test_the_result_file_has_no_paths_and_no_names():
    spec = importlib.util.spec_from_file_location("report", ROOT / "benchmarks/gpu/report.py")
    report = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(report)
    names = {"jdoe", "m9999_g", "m9999", "ab"}
    dirty = 'File "/pscratch/sd/j/jdoe/sdim-gpu/x/compare.py", line 3: ~/.nv/a.db /global/homes/a/ab nid001234 login07 m9999_g ab able'
    assert report.clean(dirty, names) == 'File "compare.py", line 3: a.db ... ... ... ... ... able'
    table = "  q=2 d=3, 262144 shots: cpu 0.00115 / 3.69, 3/4, https://example.org"
    assert report.clean(table, names) == table


def test_without_a_driver(monkeypatch):
    use(monkeypatch, "libsdim-has-no-such-driver.so")
    assert not _gpu.available() and _gpu.devices() == []
    assert "the CUDA driver was not found" in _gpu.why_not()
    with pytest.raises(_gpu.GpuError, match="sdim cannot use a GPU: the CUDA driver was not found"):
        _gpu.device()


@needs_compiler
def test_a_driver_without_a_gpu(driver):
    driver.setenv("SDIM_TEST_GPU_COUNT", "0")
    assert _gpu.why_not() == "the CUDA driver has no GPU" and _gpu.devices() == []
    driver.setattr(_gpu, "_found", None)
    driver.setenv("SDIM_TEST_GPU_FAIL", "cuInit")
    assert "cuInit failed" in _gpu.why_not()
    driver.setattr(_gpu, "_found", None)
    driver.delenv("SDIM_TEST_GPU_FAIL")
    driver.setenv("SDIM_TEST_GPU_COUNT", "2")
    assert [gpu.number for gpu in _gpu.devices()] == [0, 1] and _gpu.available()
    assert repr(_gpu.device(1)) == "<GPU 1: test, 1 GiB>"
    with pytest.raises(_gpu.GpuError, match="there is no GPU 2, only 2 of them"):
        _gpu.device(2)


def _child(pipe):
    try:
        _gpu.device()
        pipe.send("no error")
    except _gpu.GpuError as error:
        pipe.send(str(error))


@needs_compiler
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_forked_process(driver):
    """CUDA does not survive a fork. A process that was forked before the first use is fine."""
    context = multiprocessing.get_context("fork")

    def ask():
        ours, theirs = context.Pipe()
        process = context.Process(target=_child, args=(theirs,))
        process.start()
        text = ours.recv() if ours.poll(60) else "no answer"
        process.join()
        return text, process.exitcode

    assert ask() == ("no error", 0)
    _gpu.device()
    text, code = ask()
    assert "forked after its first use" in text and code == 0
    assert _gpu.available()


def test_the_ptx_is_made_from_the_sources():
    made = subprocess.run([sys.executable, ROOT / "native/src/gpu/build.py", "--check"], capture_output=True, text=True)
    assert made.returncode == 0, made.stdout


@pytest.mark.parametrize("file, arguments", [("events.hpp", EventArgs), ("records.cpp", RecordArgs),
                                             ("results.cpp", ResultArgs), ("xdem.cpp", _gpu_xdem.XdemArgs),
                                             ("xdem.cpp", _gpu_xdem.PackedLineArgs),
                                             ("xdem.cpp", _gpu_xdem.PackedReadoutArgs),
                                             ("xdem.cpp", _gpu_xdem.QxdemArgs)])
def test_the_arguments_have_the_same_fields_on_both_sides(file, arguments):
    text = (ROOT / "native/src/gpu" / file).read_text(encoding="utf-8")
    body = text.split(f"struct {arguments.__name__} {{")[1].split("};")[0]
    names = []
    for line in body.splitlines():
        for part in line.split("//")[0].strip().rstrip(";").split(","):
            if part.strip():
                names.append(part.split()[-1].lstrip("*"))
    assert names == [name for name, _ in arguments._fields_]


def test_importing_sdim_does_not_load_the_gpu():
    code = ("import sys, sdim, sdim.dem, sdim.magic; print('sdim._gpu' in sys.modules, "
            "'sdim._gpu_events' in sys.modules, 'sdim._gpu_xdem' in sys.modules)")
    made = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert made.stdout.split() == ["False", "False", "False"]


@needs_compiler
@pytest.mark.parametrize("packed", (False, True))
def test_compact_xdem_counts_match_the_gpu(gpu, packed, tmp_path):
    """Shift takes the compact repeated-rate path on the CPU. The GPU host uses the direct count draw."""
    from sdim import _shift

    path = tmp_path / "alternating.dat"
    path.write_text("xdem 1 detectors 73 observables 9 gauge 0 hidden 0 tc 65536\n"
                    + "error(0.0001) D0 D72 L0\nerror(0.0003) D7 L8\n" * 32768, encoding="ascii")
    model = _shift.load(path, sampler_only=True)
    for shots, seed in ((1024, 7), (1025, 7), (1025, 23)):
        options = dict(seed=seed, bit_packed=packed)
        cpu = model.sample(shots, **options)
        trial = _gpu_xdem._sample(model, shots, gpu=gpu, **options)
        _same_rows(trial, cpu)
        assert model.sampler_only


@needs_compiler
def test_workspace_serialization_during_reentrant_draw(gpu):
    """Releasing idle GPU memory can run a finalizer before the state is copied."""
    import pickle
    import weakref

    model = _workspace_file()
    expected = model.sample(1024, seed=91, bit_packed=True)

    def sample():
        return _gpu_xdem._sample(model, 1024, gpu=gpu, seed=91, bit_packed=True)

    for _ in range(2):
        _same_rows(sample(), expected)
    replay = []
    # Dropping the original slot triggers this draw exactly in the gap
    # between its removal from the model and constructing the state copy.
    cleanup = weakref.finalize(model._gpu_workspace, lambda: replay.append(sample()))
    cleanup.atexit = False
    try:
        other = pickle.loads(pickle.dumps(model))
        assert not cleanup.alive and len(replay) == 1
        _same_rows(replay[0], expected)
        assert "_gpu_workspace" not in vars(other)
        _same_rows(other.sample(1024, seed=91, bit_packed=True), expected)
    finally:
        cleanup.detach()
