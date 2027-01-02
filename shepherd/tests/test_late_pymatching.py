"""
The "pymatching" decoder loads the pymatching package, with networkx, scipy and matplotlib, only when a
shot needs one of its graphs. Each script here runs in a process of its own.
"""

import importlib.util
import subprocess
import sys

import pytest

from sdim import _backend

pytestmark = pytest.mark.skipif(importlib.util.find_spec("pymatching") is None, reason="needs PyMatching")
native = pytest.mark.skipif(_backend._native() is None, reason="needs the C++ extension")

_MODEL = """
import pickle, sys
import numpy as np
from sdim.dem import DetectorErrorModel, ErrorMechanism
from shepherd import Decoder

def model(q, weights=(0.01, 0.013, 0.017), n=12):
    chain = [ErrorMechanism(weights[i % len(weights)], [{i: 1, i + 1: q - 1}]) for i in range(n - 1)]
    return DetectorErrorModel(q, n, 1, chain + [ErrorMechanism(0.01, [{0: 1, n: 1}]), ErrorMechanism(0.01, [{n - 1: 1}])])

def compiled(dem):
    return Decoder.create("pymatching").compile_decoder_for_dem(dem)

def loaded():
    loader = sys.modules.get("shepherd.decoders._matching_core")
    return "pymatching" in sys.modules or getattr(loader, "_core", None) is not None

def sparse(decoder, shots):
    rows, columns = np.nonzero(shots)
    offsets = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=len(shots)))])
    return decoder.decode_shots_sparse(offsets, columns, shots[rows, columns])
"""


def _run(script):
    done = subprocess.run([sys.executable, "-P", "-c", _MODEL + script], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr


@native
def test_certain_shots_do_not_load_it():
    _run("""
decoder = compiled(model(2))
shots = np.zeros((4, 12), dtype=np.uint8)
shots[1, 0] = shots[2, 11] = shots[3, 4] = shots[3, 5] = 1
found = [decoder.decode_shots(shots), sparse(decoder, shots), np.concatenate([decoder.decode_shots(s[None]) for s in shots])]
again = pickle.loads(pickle.dumps(decoder))
found.append(again.decode_shots(shots))
assert not loaded() and not {"scipy", "networkx", "matplotlib"} & set(sys.modules)
import pymatching
want = compiled(model(2))
assert "_matching" in want.__dict__
assert all(np.array_equal(f, want.decode_shots(shots)) for f in found) and want.decode_shots(shots)[:, 0].tolist() == [0, 1, 0, 0]
""")


@native
def test_many_single_shots_do_not_load_it():
    # Also past the point where the decoder makes the full tables, and with equal weights.
    _run("""
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching
matching._SHORT_RUN_SECONDS = 0.0
matching.jit_enabled = lambda: True      # the full tables are for it alone
for weights, n in (((0.01, 0.013, 0.017), 12), ((0.01,), 12), ((0.01, 0.013, 0.017), 400)):
    decoder = compiled(model(2, weights, n))
    shot = np.zeros((1, n), dtype=np.uint8)
    for i in range(20000):
        shot[0, i % 5] = 1
        assert decoder.decode_shots(shot)[0, 0] == 1, i
        shot[0, i % 5] = 0
        if decoder._certified:
            break
    assert decoder._certified and not loaded()
    shots = np.zeros((300, n), dtype=np.uint8)
    shots[:, 0] = 1
    assert decoder.decode_shots(shots).all() and not loaded()
""")


@native
@pytest.mark.parametrize("q", (2, 3))
@pytest.mark.parametrize("call", ("lambda d, s: d.decode_shots(s)", "sparse",
                                  "lambda d, s: np.concatenate([d.decode_shots(r[None]) for r in s])"))
def test_a_shot_that_needs_it_loads_it(q, call):
    # With equal weights and a chain of 11 detectors, the middle one is as far from both ends.
    _run(f"""
call = {call}
dem = model({q}, (0.01,), 11)
shots = np.random.default_rng(1).integers(0, {q}, (3000, 11)) * (np.random.default_rng(2).random((3000, 11)) < 0.2)
shots[0] = 0
shots[0, 5] = 1
shots = shots.astype(np.uint8)
decoder = compiled(dem)
assert not loaded()
found = call(decoder, shots)
assert loaded()
graph = vars(decoder)["_matching"]._matching_graph
saved = pickle.dumps(decoder)
loader = sys.modules.get("shepherd.decoders._matching_core")
core = getattr(loader, "_core", None)
if core is not None:
    assert "pymatching" not in sys.modules
    assert not {{"scipy", "matplotlib", "networkx"}} & set(sys.modules)
import pymatching
if core is not None:
    assert pymatching._cpp_pymatching is core is sys.modules["pymatching._cpp_pymatching"]
assert type(decoder._matching) is pymatching.Matching
assert decoder._matching._matching_graph is graph
assert np.array_equal(found, call(pickle.loads(saved), shots))
assert np.array_equal(found, call(decoder, shots))
want = compiled(dem)
assert "_matching" in want.__dict__
assert np.array_equal(found, want.decode_shots(shots))
""")


@native
def test_a_long_call_does_not_load_it():
    _run("""
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching
matching.jit_enabled = lambda: True    # the native tables need no numba
shots = np.zeros((100000, 12), dtype=np.uint8)
shots[:, 0] = 1
decoder = compiled(model(2))
assert decoder.decode_shots(shots).all() and sparse(decoder, shots[:5000]).all()
assert decoder._certified and not loaded() and not {"scipy", "networkx", "numba"} & set(sys.modules)
""")


@native
def test_a_dense_first_call_does_not_load_it():
    _run("""
n = 1500
rng = np.random.default_rng(3)
shots = (rng.random((1024, n)) < 0.2).astype(np.uint8)      # more entries than a block, most shots dense
chances = rng.uniform(0.001, 0.2, (2, n))
dem = DetectorErrorModel(2, n, 1, [ErrorMechanism(chances[0, i], [{i: 1, i + 1: 1}]) for i in range(n - 1)]
                         + [ErrorMechanism(chances[1, i], [{i: 1, **({n: 1} if i % 3 else {})}]) for i in range(0, n, 4)])
decoder = compiled(dem)
found = decoder.decode_shots(shots)
assert not loaded() and found.any() and not found.all()
import pymatching
want = compiled(dem)
assert np.array_equal(found, want._matching.decode_batch(shots)[:, :1])
assert np.array_equal(found, decoder.decode_shots(shots.astype(np.int64)))
""")


@native
def test_weights_of_every_size_give_the_predictions_of_pymatching():
    _run("""
rng = np.random.default_rng(5)
solved = 0
for trial in range(60):
    n = int(rng.integers(8, 60))
    chance = lambda: float(1 / (1 + np.exp(10 ** rng.uniform(-3, 1.4))))     # weights a factor 25,000 apart
    pairs = {tuple(sorted(rng.choice(n, 2, replace=False).tolist())) for _ in range(4 * n)}
    pairs |= {(a, a + 1) for a in range(n - 1)}
    sides = rng.random(n) < 0.5     # the observable of an edge is a difference of its ends in every other graph
    flips = lambda a, b: sides[a] != sides[b] if trial % 2 else rng.random() < 0.3
    dem = DetectorErrorModel(2, n, 1, [ErrorMechanism(chance(), [{a: 1, b: 1, **({n: 1} if flips(a, b) else {})}])
                                       for a, b in sorted(pairs)]
                             + [ErrorMechanism(chance(), [{a: 1}]) for a in range(0, n, 5)])
    shots = (rng.random((200, n)) < rng.choice([0.05, 0.3])).astype(np.uint8)
    decoder = compiled(dem)
    found = np.concatenate([decoder.decode_shots(part) for part in np.split(shots, (1, 40, 90))])
    solved += decoder._local is not None and decoder._local is not False
    want = compiled(dem)._matching.decode_batch(shots)[:, :1]
    assert np.array_equal(found, want), trial
assert solved > 30
""")


@native
@pytest.mark.parametrize("share, leaves", ((0.001, False), (0.02, True)))
def test_a_long_call_with_many_ties_goes_on_by_blocks(share, leaves):
    """Where many shots are left to PyMatching, the call times it and goes on the way that weighs the two."""
    _run(f"share, leaves = {share}, {leaves}" + """
n = 1500
chance = lambda i: {0: 0.05, 1: 0.02}.get(i % 100, 0.1)     # three weights, but most are equal
rng = np.random.default_rng(4)
# Three neighbours that fired can be matched in two ways, which differ in the observable.
dem = DetectorErrorModel(2, n, 1, [ErrorMechanism(chance(i), [{i: 1, i + 1: 1}]) for i in range(n - 1)]
                         + [ErrorMechanism(chance(i), [{i: 1, **({n: 1} if i % 4 < 2 else {})}]) for i in range(n)])
shots = (rng.random((2000, n)) < share).astype(np.uint8)
decoder = compiled(dem)
# The decision to time both ways depends on the fraction of ties.
# Make building the tables pay immediately, independent of the time
# spent loading the package on this machine.
decoder._build_cost = lambda cob: 0.0
found = [decoder.decode_shots(shots) for _ in range(3)]
packed = decoder._packed[0]
assert decoder._local.weights == 3 and (packed.share > 0.02) == leaves
assert (decoder._costs[1] is not None) == leaves and bool(decoder._certified) == leaves
import pymatching
want = compiled(dem)._matching.decode_batch(shots)[:, :1]
assert all(np.array_equal(f, want) for f in found)
# An argument of the wrong width is refused as a whole, also when the call before left many shots.
for width in (n - 1, n + 1):
    decoder = compiled(dem)
    decoder.decode_shots(shots[:200])
    assert (decoder._packed[0].share > 0.02) == leaves
    try:
        decoder.decode_shots(np.zeros((2000, width), dtype=np.uint8))
        raise SystemExit("no error")
    except ValueError as error:
        assert str(error) == f"detections must have shape (shots, {n}), not (2000, {width})", error
""")


@native
def test_threads_that_come_together_find_the_same():
    _run("""
import threading
n = 900
rng = np.random.default_rng(8)
chances, sides = rng.uniform(0.001, 0.2, (3, n)), rng.random(n) < 0.5
edge = lambda a, b: {a: 1, b: 1, **({n: 1} if sides[a] != sides[b] else {})}
dem = DetectorErrorModel(2, n, 1, [ErrorMechanism(chances[0, i], [edge(i, i + 1)]) for i in range(n - 1)]
                         + [ErrorMechanism(chances[1, i], [edge(i, i + 30)]) for i in range(n - 30)]
                         + [ErrorMechanism(chances[2, i], [{i: 1}]) for i in range(0, n, 30)])
shots = (rng.random((8, 1300, n)) < 0.08).astype(np.uint8)
want = [compiled(dem)._matching.decode_batch(s)[:, :1] for s in shots]
for trial in range(4):
    decoder = pickle.loads(pickle.dumps(compiled(dem)))
    found, start = [None] * 8, threading.Barrier(8)
    def decode(i):
        start.wait()
        found[i] = np.concatenate([decoder.decode_shots(shots[i, :5]), decoder.decode_shots(shots[i, 5:])])
    threads = [threading.Thread(target=decode, args=(i,)) for i in range(8)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert all(np.array_equal(f, w) for f, w in zip(found, want))
""")


def test_without_the_package_the_decoder_is_refused():
    _run("""
sys.modules["pymatching"] = None
try:
    Decoder.create("pymatching")
except ImportError as e:
    assert "needs PyMatching. Install it with" in str(e)
else:
    raise AssertionError("no error")
""")


@native
@pytest.mark.parametrize("error", ("ImportError('libfoo.so is missing')", "ValueError('numpy.dtype size changed')"))
def test_a_broken_package_says_what_is_wrong(error, tmp_path):
    (tmp_path / "pymatching").mkdir()
    (tmp_path / "pymatching" / "__init__.py").write_text(f"raise {error}\n")
    _run(f"""
sys.path.insert(0, {str(tmp_path)!r})
decoder = compiled(model(2, (0.01,), 11))
sure, tie = np.zeros((2, 1, 11), dtype=np.uint8)
sure[0, 0] = tie[0, 5] = 1
assert decoder.decode_shots(sure)[0, 0] == 1
for _ in range(2):
    try:
        decoder.decode_shots(tie)
    except ImportError as e:
        cause = {error}
        assert "installed but failed to load: " + type(cause).__name__ + ": " + str(cause) in str(e), e
        assert type(e.__cause__) is type(cause) and str(e.__cause__) == str(cause)
    else:
        raise AssertionError("no error")
assert decoder.decode_shots(sure)[0, 0] == 1
""")


_COMPARED = """
import os, threading
from shepherd.decoders import _threads
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

# Long enough for pairs of events that are too far apart for the lists of `decode_match`.
dem = model(Q, WEIGHTS, 100)
rng = np.random.default_rng(3)
fired = rng.random((1200, 100)) < rng.choice([0.02, 0.1, 0.3], (1200, 1))
shots = (rng.integers(1, Q, (1200, 100)) * fired).astype(np.uint8)
late = [compiled(dem) for _ in range(8)]
packed = [pickle.dumps(d) for d in late[:2]]

def split(decoder, order, size, call=lambda d, s: d.decode_shots(s)):
    out = np.empty((len(shots), 1), dtype=np.int64)
    for at in range(0, len(order), size):
        rows = order[at:at + size]
        out[rows] = call(decoder, shots[rows])
    return out

def orders():
    forward = np.arange(len(shots))
    yield from (forward, forward[::-1], rng.permutation(len(shots)), np.argsort(fired.sum(axis=1), kind="stable"))

def fresh(f):
    # f() in a forked child that has not loaded PyMatching, as bytes.
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        try:
            assert not loaded()
            data = f().tobytes()
            assert loaded()
            with os.fdopen(w, "wb") as to:
                to.write(data)
        except BaseException:
            import traceback
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    os.close(w)
    with os.fdopen(r, "rb") as out:
        data = out.read()
    assert os.waitpid(pid, 0)[1] == 0
    return np.frombuffer(data, dtype=np.int64).reshape(-1, 1)

def on_threads():
    decoder = late[2]
    out = np.empty((len(shots), 1), dtype=np.int64)
    errors = []
    def run(k):
        try:
            for at in range(k * 7, len(shots), 42):
                out[at:at + 7] = decoder.decode_shots(shots[at:at + 7])
        except BaseException as e:
            errors.append(e)
    workers = [threading.Thread(target=run, args=(k,)) for k in range(6)]
    sys.setswitchinterval(1e-5)
    [t.start() for t in workers]
    [t.join() for t in workers]
    assert not errors, errors
    return out

def own_threads():
    _threads._SECONDS_PER_THREAD = 0
    return late[3]._decode_shots_threads(shots, 3)

found = []
for order in orders():
    for size in (1, 7, 300, 1200):
        found.append(fresh(lambda: split(late[4], order, size)))
    found.append(fresh(lambda: split(late[4], order, 300, sparse)))
found.append(fresh(on_threads))
found.append(fresh(own_threads))
found.append(fresh(lambda: split(pickle.loads(packed[0]), np.arange(len(shots)), 50)))

def after_a_few():
    # A decoder that is pickled between its first shots and PyMatching's.
    decoder = late[5]
    few = np.argsort(fired.sum(axis=1), kind="stable")[:20]
    decoder.decode_shots(shots[few])
    return split(pickle.loads(pickle.dumps(decoder)), np.arange(len(shots)), 50)
found.append(fresh(after_a_few))

assert not loaded()
import pymatching
start = compiled(dem)
assert "_matching" in start.__dict__
want = start.decode_shots(shots)
assert 0 < want.astype(bool).mean() < 1
assert np.array_equal(split(start, np.arange(len(shots)), 1), want)
for k, f in enumerate(found):
    assert np.array_equal(f, want), k
# A decoder that was made before the package was loaded and used after.
assert np.array_equal(late[6].decode_shots(shots), want)
"""


@native
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="forks")
@pytest.mark.parametrize("q, weights", ((2, "(0.01, 0.013, 0.017)"), (2, "(0.01,)"), (3, "(0.01, 0.013)")))
def test_a_late_package_changes_no_prediction(q, weights):
    _run(_COMPARED.replace("Q", str(q)).replace("WEIGHTS", weights))


@native
@pytest.mark.skipif(not sys.platform.startswith("linux") or sys.implementation.name != "cpython", reason="CPython fork")
def test_fork_during_the_first_graph():
    # Keep the import open longer than the fork handler's one-second wait.
    # The other thread will be gone in the child. Its module lock must not
    # be needed to finish the child's decode.
    _run("""
import _imp, os, signal, threading, warnings
from concurrent.futures import ThreadPoolExecutor
d = compiled(model(3, (0.01,), 11))
tie = np.zeros((1, 11), dtype=np.int64)
tie[0, 5] = 1
entered, release = threading.Event(), threading.Event()
owner = os.getpid()
original = _imp.create_dynamic
created = []

def delayed(spec, *args, **kwargs):
    if spec.name != "pymatching._cpp_pymatching":
        return original(spec, *args, **kwargs)
    if os.getpid() == owner:
        entered.set()
        release.wait(1.5)
    created.append(original(spec, *args, **kwargs))
    return created[-1]

_imp.create_dynamic = delayed
with ThreadPoolExecutor(max_workers=1) as pool:
    work = pool.submit(d.decode_shots, tie)
    try:
        assert entered.wait(30)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            signal.alarm(20)
            try:
                result = d.decode_shots(tie)
                assert result.shape == (1, 1) and result[0, 0] in range(3)
            except BaseException:
                os._exit(9)
            os._exit(0)
    finally:
        release.set()
    assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
    first = work.result()
import pymatching
assert len(created) == 1 and created[0] is pymatching._cpp_pymatching
assert type(d._matching) is pymatching.Matching
assert np.array_equal(first, d.decode_shots(tie))
""")


@pytest.mark.skipif(not sys.platform.startswith("linux") or sys.implementation.name != "cpython", reason="CPython signals")
@pytest.mark.parametrize("stage", ["acquire", "cleanup", "publish"])
def test_signal_during_the_first_import(stage):
    _run(f"stage = {stage!r}\n" + """
import _imp, signal
from shepherd.decoders import _matching_core as loader

def interrupt(signum, frame):
    raise TimeoutError("test signal")

def after(frame, event, call):
    if event != "c_return":
        return
    if stage == "acquire":
        hit = frame.f_code is loader._load.__code__ and call is _imp.acquire_lock
    elif stage == "cleanup":
        hit = (frame.f_code is loader._load.__code__ and loader._NAME in sys.modules
               and getattr(call, "__self__", None) is sys.modules and getattr(call, "__name__", None) == "get")
    else:
        hit = frame.f_code is loader._Reuse.exec_module.__code__ and getattr(call, "__name__", "") == "remove"
    if hit:
        sys.setprofile(None)
        signal.raise_signal(signal.SIGUSR1)

signal.signal(signal.SIGUSR1, interrupt)
if stage == "publish":
    first = loader.graph_module()
    assert first is not None
assert not _imp.lock_held()
sys.setprofile(after)
try:
    if stage != "publish":
        loader.graph_module()
    else:
        import pymatching
except TimeoutError as error:
    assert str(error) == "test signal"
else:
    raise AssertionError("signal did not run")
finally:
    sys.setprofile(None)
assert not _imp.lock_held()
if stage != "publish":
    first = loader.graph_module()
import pymatching
assert first is pymatching._cpp_pymatching is sys.modules["pymatching._cpp_pymatching"]
""")


@pytest.mark.parametrize("q", [3, 2147483647])
def test_copy_has_no_access_to_private_edge_arrays(q):
    _run(f"q = {q}\n" + """
import copy
from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder

u = np.arange(6, dtype=np.int64)
v = u - 1
d = CompiledMatchingDecoder(
    dimension=q, num_detectors=6, num_observables=1, edge_u=u, edge_v=v,
    edge_cu=np.ones_like(u), edge_cv=np.where(v < 0, 0, q - 1),
    edge_obs=np.eye(6, 1, dtype=np.int64), edge_weight=np.ones(6))
shot = np.eye(1, 6, 3, dtype=np.int64)
assert d.decode_shots(shot).item() == 1
saved = pickle.dumps(d)
d.edge_obs[:] = 0
other = copy.copy(d)
assert other.decode_shots(shot).item() == 0
for name in ("edge_cu", "edge_cv", "edge_obs"):
    getattr(other, name)[:] = 0
for name in ("edge_u", "edge_v", "edge_weight"):
    getattr(other, name)[:] = 0
assert d.decode_shots(shot).item() == 1
assert pickle.loads(pickle.dumps(d)).decode_shots(shot).item() == 0
# A warm solver may use the raw endpoints directly, without a snapshot.
again = pickle.loads(saved)
assert again.decode_shots(shot).item() == 1
other = copy.copy(again)
for name in ("edge_u", "edge_v", "edge_weight", "edge_cu", "edge_cv", "edge_obs"):
    assert not np.shares_memory(getattr(again, name), getattr(other, name))
other.edge_u[[0, 1]] = other.edge_u[[1, 0]]
assert again.decode_shots(shot).item() == 1
again.edge_u[0] = 5
again.edge_weight[:] = 9
again._forget_graphs()
assert again.decode_shots(shot).item() == 1
restored = pickle.loads(pickle.dumps(again))
assert np.array_equal(restored.edge_u, again.edge_u)
assert np.array_equal(restored.edge_weight, again.edge_weight)
# Copying a decoder built from a model also fills its line numbers and powers.
source = compiled(model(q))
other = copy.copy(source)
for name in ("edge_line", "edge_line_scale"):
    assert np.array_equal(getattr(source, name), getattr(other, name))
    assert not np.shares_memory(getattr(source, name), getattr(other, name))
""")


@native
@pytest.mark.skipif(sys.implementation.name != "cpython", reason="CPython extension loader")
@pytest.mark.parametrize("q", [2, 3, 2147483647])
def test_later_graphs_use_the_columns_when_available(q):
    _run(f"q = {q}\n" + """
from shepherd.decoders import _matching_core as loader
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

tie = np.eye(1, 11, 5, dtype=np.int64)
compiled(model(3, (0.01,), 11)).decode_shots(tie)
assert loader._core is not None and "pymatching" not in sys.modules
dem = model(q, (0.01,), 81)
rows = np.random.default_rng(938).integers(0, q, size=(20, 81))
rows[0] = 0
rows[0, 40] = 1
# Without SciPy even a second graph can be built one edge at a time.
sys.modules["scipy.sparse"] = None
fallback = compiled(dem)
expected = fallback.decode_shots(rows)
del sys.modules["scipy.sparse"]
assert "pymatching" not in sys.modules
d = compiled(dem)
graph = vars(d)["_matching"]._matching_graph
assert matching._CSC_MATRIX is not None
np.testing.assert_array_equal(d.decode_shots(rows), expected)
assert "pymatching" not in sys.modules
import pymatching
assert type(d._matching) is pymatching.Matching
assert d._matching._matching_graph is graph
np.testing.assert_array_equal(compiled(dem).decode_shots(rows), expected)
""")


@pytest.mark.skipif(sys.implementation.name != "cpython", reason="CPython import lock")
def test_loader_leaves_the_callers_import_lock_alone():
    _run("""
import _imp
from shepherd.decoders import _matching_core as loader
_imp.acquire_lock()
try:
    assert loader.graph_module() is None
    assert _imp.lock_held()
finally:
    _imp.release_lock()
assert not _imp.lock_held()
assert loader.graph_module() is not None
""")


@pytest.mark.skipif(sys.implementation.name != "cpython", reason="CPython import lock")
@pytest.mark.parametrize("stage", ["find", "create"])
def test_two_first_loads_share_the_private_graph(stage):
    # Both getting the package spec and creating the extension can take
    # longer than the fork handler's wait, e.g. on a shared filesystem.
    _run(f"stage = {stage!r}\n" + """
import _imp, threading, time
from concurrent.futures import ThreadPoolExecutor
from shepherd.decoders import _matching_core as loader

inside, second_started = threading.Event(), threading.Event()
original = loader._package_spec if stage == "find" else _imp.create_dynamic

def delayed(*args, **kwargs):
    if stage == "find" or args[0].name == loader._NAME:
        inside.set()
        assert second_started.wait(10)
        time.sleep(1.1)
    return original(*args, **kwargs)

def other():
    assert inside.wait(10)
    second_started.set()
    return loader.graph_module()

if stage == "find":
    loader._package_spec = delayed
else:
    _imp.create_dynamic = delayed
with ThreadPoolExecutor(max_workers=1) as pool:
    pending = pool.submit(other)
    first = loader.graph_module()
    second = pending.result()
assert first is not None and first is second
assert not _imp.lock_held() and loader._owner is None and "pymatching" not in sys.modules
if stage == "find":
    loader._package_spec = original
else:
    _imp.create_dynamic = original
import pymatching
assert first is pymatching._cpp_pymatching
""")


@pytest.mark.parametrize("tick, public", [(0.0000001, False), (0.05, False), (0.05, True)])
def test_binary_solvers_keep_the_same_observables(tick, public):
    _run(f"tick, public = {tick!r}, {public!r}\n" + """
import copy, itertools
from types import SimpleNamespace
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

u = np.arange(6, dtype=np.int64)
v = u - 1
obs = np.eye(6, 1, dtype=np.int64)
d = matching.CompiledMatchingDecoder(
    dimension=2, num_detectors=6, num_observables=1, edge_u=u, edge_v=v,
    edge_cu=np.ones_like(u), edge_cv=np.where(v < 0, 0, 1),
    edge_obs=obs, edge_weight=np.ones(6))
matching.time = SimpleNamespace(perf_counter=itertools.count(1., tick).__next__)
shot = np.eye(1, 6, 3, dtype=np.int64)
if public:
    import pymatching
    assert type(d._matching) is pymatching.Matching
else:
    assert d.decode_shots(shot).item() == 1
obs[:] = 0
assert [d.decode_shots(shot).item() for _ in range(6)] == [1] * 6
other = copy.copy(d)
assert other.decode_shots(shot).item() == 0
other.edge_obs[:] = 1
assert not d.edge_obs.any()
d._forget_graphs()
assert sparse(d, shot).item() == 1
assert d.decode_shots(np.repeat(shot, 128, axis=0)).all()
assert pickle.loads(pickle.dumps(d)).decode_shots(shot).item() == 0
""")


def test_no_matching_graph_for_a_model_without_edges():
    _run("""
import copy
for q in (2, 3, 65537, 2147483647):
    for nd, no in ((0, 1), (11, 1), (8, 0)):
        d = compiled(DetectorErrorModel(q, nd, no, []))
        for other in (d, copy.copy(d), pickle.loads(pickle.dumps(d))):
            rows = np.ones((3, nd), dtype=np.int64)
            want = np.zeros((3, no), dtype=np.int64)
            assert np.array_equal(other.decode_shots(rows), want)
            assert np.array_equal(sparse(other, rows), want)
            assert np.array_equal(other.decode_shots_with_lines(rows)[0], want)
            try:
                other.decode_shots(np.zeros((1, nd + 1), dtype=np.uint8))
            except ValueError:
                pass
            else:
                raise AssertionError("wrong number of detectors was accepted")
            assert not loaded()
import pymatching
assert isinstance(d._matching, pymatching.Matching)
assert d._matching.num_detectors == 0
""")


@pytest.mark.parametrize("public", [False, True])
def test_a_copy_builds_its_graph_with_the_edited_weights(public):
    _run(f"public = {public!r}\n" + """
import copy
from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder

if public:
    import pymatching
for q in (2, 3, 6, 2147483646, 2147483647):
    for replace in (False, True):
        d = CompiledMatchingDecoder(
            dimension=q, num_detectors=2, num_observables=2,
            edge_u=np.array([0, 0, 1]), edge_v=np.array([-1, 1, -1]),
            edge_cu=np.ones(3, dtype=np.int64), edge_cv=np.array([0, q - 1, 0]),
            edge_obs=np.array([[1, 0], [0, 0], [0, 1]]), edge_weight=np.array([1., 2., 8.]))
        shot = np.array([[1, 0]], dtype=np.int64)
        if replace:
            # Access to the graph, even before the first shot, fixes the
            # weights the lift and any graph recovery must also use.
            _ = d._matching
            d.edge_weight = np.array([8., 2., 1.])
        else:
            assert d.decode_shots(shot).tolist() == [[1, 0]]
            d.edge_weight[:] = [8., 2., 1.]
        for other in (copy.copy(d), copy.deepcopy(d), pickle.loads(pickle.dumps(d))):
            assert not np.shares_memory(d.edge_weight, other.edge_weight)
            assert other.decode_shots(shot).tolist() == [[0, 1]]
        assert d.decode_shots(shot).tolist() == [[1, 0]]
        d._forget_graphs()
        assert d.decode_shots(shot).tolist() == [[1, 0]]
    # The graph and the labels at both ends must stay in step.
    d = CompiledMatchingDecoder(
        dimension=q, num_detectors=3, num_observables=4,
        edge_u=np.array([0, 0, 1, 2]), edge_v=np.array([-1, 1, 2, -1]),
        edge_cu=np.ones(4, dtype=np.int64), edge_cv=np.array([0, q - 1, q - 1, 0]),
        edge_obs=np.eye(4, dtype=np.int64), edge_weight=np.array([1., 2., 4., 16.]))
    rows = np.eye(3, dtype=np.int64)
    first = d.decode_shots(rows)
    d.edge_u[[0, 3]] = [2, 0]
    d.edge_obs[:] = np.roll(d.edge_obs, 1, axis=1)
    if q == 3:
        d.edge_cu[0] = 2
    fresh = CompiledMatchingDecoder(
        dimension=q, num_detectors=3, num_observables=4, edge_u=d.edge_u, edge_v=d.edge_v,
        edge_cu=d.edge_cu, edge_cv=d.edge_cv, edge_obs=d.edge_obs, edge_weight=d.edge_weight)
    want = fresh.decode_shots(rows)
    assert not np.array_equal(want, first)
    d._forget_graphs()
    assert np.array_equal(sparse(d, rows), first)
    assert np.array_equal(d.decode_shots(rows), first)
    for other in (copy.copy(d), copy.deepcopy(d), pickle.loads(pickle.dumps(d))):
        assert np.array_equal(other.decode_shots(rows), want)

    # Reordering all six arrays leaves the same graph. A single stale
    # column in a copy would change all six answers.
    d = CompiledMatchingDecoder(
        dimension=q, num_detectors=6, num_observables=1,
        edge_u=np.array([0, 0, 1, 2, 3, 4, 5]), edge_v=np.array([-1, 1, 2, 3, 4, 5, -1]),
        edge_cu=np.ones(7, dtype=np.int64), edge_cv=np.array([0, *([q - 1] * 5), 0]),
        edge_obs=np.eye(7, 1, dtype=np.int64), edge_weight=np.array([1., 1., 1., 1., 1., 1., 16.]))
    rows = np.eye(6, dtype=np.int64)
    want = d.decode_shots(rows)
    assert want.all()
    for a in (d.edge_u, d.edge_v, d.edge_weight, d.edge_cu, d.edge_cv, d.edge_obs):
        a[:] = a[::-1]
    for other in (copy.copy(d), copy.deepcopy(d), pickle.loads(pickle.dumps(d))):
        assert np.array_equal(other.decode_shots(rows), want)
    d._forget_graphs()
    assert np.array_equal(d.decode_shots(rows), want)
""")


@native
@pytest.mark.parametrize("large", [False, True])
def test_quiet_binary_row_without_usable_local_tables(large):
    _run(f"large = {large!r}\n" + """
import copy
from shepherd.decoders.pymatching_binarized_qudit_syndromes import CompiledMatchingDecoder

n = 65 if large else 1
labels = np.zeros((2, n), dtype=np.int64)
labels[0, -1] = 1
d = CompiledMatchingDecoder(
    dimension=2, num_detectors=2, num_observables=n,
    edge_u=np.arange(2), edge_v=np.array([-1, -1]),
    edge_cu=np.ones(2, dtype=np.int64), edge_cv=np.zeros(2, dtype=np.int64),
    edge_obs=labels, edge_weight=np.array([1., 1. if large else 100000.]))
assert not d.decode_shots(np.zeros((1, 2), dtype=np.int64)).any()
assert d._local is None
d.edge_obs[:] = 0
row = np.array([[1, 0]])
assert d.decode_shots(row)[0, -1] == 1
assert not copy.copy(d).decode_shots(row).any()
""")


def test_recorded_lines_follow_the_edges_in_a_copy():
    _run("""
import copy
for q in (2, 3, 65537, 2147483647):
    dem = DetectorErrorModel(q, 2, 1, [ErrorMechanism(.01, [{0: 1, 2: 1}]), ErrorMechanism(.01, [{1: 1}])])
    rows = np.eye(2, dtype=np.int64)
    want = compiled(dem).decode_shots_with_lines(rows)
    for known in (False, True):
        d = compiled(dem)
        d.decode_shots(rows)
        if known:
            d.decode_shots_with_lines(rows)
        for a in (d.edge_u, d.edge_v, d.edge_weight, d.edge_cu, d.edge_cv, d.edge_obs):
            a[:] = a[::-1]
        for other in (copy.copy(d), copy.deepcopy(d), pickle.loads(pickle.dumps(d)), d):
            for actual, expected in zip(other.decode_shots_with_lines(rows), want):
                np.testing.assert_array_equal(actual, expected)
""")


@native
@pytest.mark.skipif(sys.implementation.name != "cpython", reason="CPython extension loader")
def test_deferred_graph_uses_loaded_columns_beside_a_worker():
    _run("""
import _thread, threading
from shepherd.decoders import _matching_core as loader
from shepherd.decoders import pymatching_binarized_qudit_syndromes as matching

assert loader.graph_module() is not None
dem = model(3, (.01,), 4100)
ready, stop, done = threading.Event(), threading.Event(), threading.Event()
def wait():
    ready.set()
    stop.wait()
    done.set()

_thread.start_new_thread(wait, ())
assert ready.wait(10)
try:
    d = compiled(dem)
    assert "_matching" not in vars(d)
    if hasattr(_thread, "_count"):
        assert not matching._use_columns(d.edge_u)
    assert "scipy.sparse" not in sys.modules
    import scipy.sparse
    assert matching._use_columns(d.edge_u)
    def refuse(*args):
        raise AssertionError("added edges one at a time")
    matching._add_edges = refuse
    graph = d._load_matching()
    assert graph._matching_graph.get_num_detectors() == 4100
    assert "pymatching" not in sys.modules
finally:
    stop.set()
    assert done.wait(10)
""")
