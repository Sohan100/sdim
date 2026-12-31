"""
`import sdim` and `import shepherd` load numba and importlib.metadata only when something needs
them, and every name of the packages resolves as before. Each check runs in a fresh interpreter,
since other tests import everything.
"""

import ast
import os
import subprocess
import sys

import pytest

import sdim
from sdim import _backend
from ._streams import switched

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(sdim.__file__)))
# The checkout these tests are in. It is not _ROOT when sdim is installed, as in the wheel job.
_CHECKOUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# `from sdim import *` and `from sdim.tableau import *` right after `import sdim`, before these
# packages loaded numba lazily.
_SDIM_STAR_NAMES = [
    "Circuit", "ExtendedTableau", "MeasurementResult", "Program", "Tableau", "WeylTableau", "circuit",
    "circuit_io", "circuit_to_cirq_circuit", "cirq_statevector_from_circuit", "gatedata",
    "generate_and_write_random_circuit", "generate_random_clifford_circuit", "pauli_channel", "program",
    "random_circuit", "read_circuit", "tableau", "unitary", "write_circuit",
]
_TABLEAU_STAR_NAMES = [
    "ExtendedTableau", "MeasurementResult", "Tableau", "WeylTableau", "dataclasses", "hadamard_inv_optimized",
    "hadamard_optimized", "phase_inv_optimized", "phase_optimized", "tableau_composite", "tableau_gates",
    "tableau_optimized", "tableau_prime",
]


def _run(code: str) -> list[str]:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [_ROOT, os.path.join(_CHECKOUT, "shepherd", "src")] + [p for p in [os.environ.get("PYTHONPATH")] if p]))
    out = subprocess.run([sys.executable, "-c", code, _ROOT], env=env, capture_output=True, text=True,
                         cwd=os.path.dirname(_ROOT), timeout=600)
    assert out.returncode == 0, out.stderr
    return out.stdout.splitlines()


def test_import_sdim_and_building_circuits_leave_numba_unimported():
    lines = _run("\n".join([
        "import sys",
        "numpy_loaded = 'numpy' in sys.modules",
        "import sdim",
        "assert numpy_loaded or 'numpy' not in sys.modules",
        "assert sdim.__file__.startswith(sys.argv[1]), sdim.__file__",
        "from sdim import Circuit, MeasurementResult, Tableau, WeylTableau, read_circuit, write_circuit",
        "c = Circuit(2, 3)",
        "c.add_gate('H', 0)",
        "c.add_gate('CNOT', 0, 1)",
        "c.add_gate('N1', 0, prob=0.1)",
        "c.add_gate('M', [0, 1])",
        "str(c)",
        "print('numba' in sys.modules)",
        "from sdim import Program",
        "print('numba' in sys.modules)",
        "print(sdim.program is sys.modules['sdim.program'], Program is sdim.program.Program)",
        "print(sdim.ExtendedTableau is sys.modules['sdim.tableau.tableau_prime'].ExtendedTableau)",
        "print(sdim.tableau.hadamard_optimized is sdim.tableau.tableau_optimized.hadamard_optimized)",
        "print(len(Program(c).simulate(shots=2)))",
    ]))
    assert lines == ["False", "False", "True True", "True", "True", "2"]


@pytest.mark.parametrize("compact, axes", [(True, True), (False, True), (False, False)])
def test_standalone_xdem_read_leaves_dem_unimported(tmp_path, compact, axes):
    # Exercise both native model_batch paths and eager plain-line expansion.
    path = tmp_path / "model.xdem"
    path.write_text(f"xdem 1 detectors 1 observables 0 gauge {int(axes)} hidden 0 tc 0\n"
                    + ("axis Q0 gauge g0\n" if axes else "")
                    + ("error(0.5) D0 x Q0\n" if axes else "error(0.5) D0\n") * 16)
    _run("\n".join([
        "import sys",
        "from sdim._magic_xdem import XdemModel",
        "assert 'sdim.dem' not in sys.modules",
        f"model = XdemModel.from_file({str(path)!r}, sampler_only={compact})",
        f"assert model.sampler_only is {compact} and len(model.lines) == 16",
        "assert 'sdim.dem' not in sys.modules, 'standalone read loaded dem'",
    ]))


def test_building_a_circuit_leaves_numpy_unimported_and_reads_numpy_values_loaded_later():
    lines = _run("\n".join([
        "import sys",
        "import sdim",
        "def build(i, many, key):",
        "    c = sdim.Circuit(3, 3)",
        "    c.add_gates('RESET', many([0, 1, 2]))",
        "    c.add_gates('H', many([0, 1]))",
        "    c.add_gate('H', i(2))",
        "    c.add_gate('CNOT', i(0), many([1, 2]))",
        "    c.add_gates('N1', many([0, 1]), noise_channel='d', prob=0.01)",
        "    c.add_gates('N1', [i(2)], pauli_probs={'X*': 0.01, 'Z*': 0.02})",
        "    c.add_gates('N1', [1], pauli_probs={key(1, 0): 0.01, key(1, 2): 0.02})",
        "    c.add_gates('N2', [i(0)], [1], prob=0.01)",
        "    c.add_gates('N2', [1], [2], pauli_probs={'X,Z': 0.01})",
        "    c.add_gates('M', many([0, 1, 2]))",
        "    c.add_gate('DETECTOR', expr='rec[-1] - rec[-2]')",
        "    c.add_gate('LOGICAL_OBSERVABLE', expr='rec[-3]')",
        "    c.add_gate('M', (0, 1))",
        "    c.add_gate('M', range(2))",
        "    return str(c)",
        "plain = build(int, list, lambda a, b: (a, b))",
        "print('numpy' in sys.modules)",
        "import numpy as np",
        "print(build(np.int64, lambda t: np.array(t, dtype=np.uint8), lambda a, b: (np.int32(a), np.int64(b))) == plain)",
        "c = sdim.Circuit(2, 3)",
        "for bad in ((np.bool_(True), 3), (np.int64(2), np.float64(3.0))):",
        "    try:",
        "        sdim.Circuit(*bad)",
        "    except TypeError as error:",
        "        print(error)",
        "for key in ((np.bool_(True), 0), (np.int64(1), np.bool_(False))):",
        "    try:",
        "        c.add_gate('N1', 0, pauli_probs={key: 0.1})",
        "    except ValueError as error:",
        "        print(str(error).split('. ')[0])",
    ]))
    # The messages hold the values' reprs, which differ between NumPy 1 (True) and 2 (np.True_).
    import numpy as np
    true, false = np.True_, np.False_
    assert lines == ["False", "True", f"num_qudits must be an integer, not {true!r}",
                     f"dimension must be an integer, not {np.float64(3.0)!r}",
                     f"N1 pauli_probs: Pauli key {(true, 0)!r} holds {true!r}",
                     f"N1 pauli_probs: Pauli key {(np.int64(1), false)!r} holds {false!r}"]


def test_each_entry_that_loads_numpy_after_a_circuit_build_loads_sdim_tls_after_it():
    # sdim._tls must run after NumPy loads (see there). A circuit's build loads sdim._native and not
    # NumPy, so whichever module loads NumPy next has to bring sdim._tls with it.
    entries = ["from sdim import Program", "import sdim.dem", "from sdim import ExtendedTableau",
               "from sdim import WeylTableau", "from sdim import Tableau, MeasurementResult",
               "from sdim import read_circuit", "import sdim.random_circuit", "from sdim import _backend",
               "sdim.Program(c).sample_detectors(2)"]
    for entry in entries:
        lines = _run("\n".join([
            "import sys",
            "import sdim",
            "c = sdim.Circuit(2, 3)",
            "c.add_gates('H', [0])",
            "c.add_gates('CNOT', [0], [1])",
            "c.add_gates('N1', [0], pauli_probs={'X*': 0.01})",
            "c.add_gates('M', [0, 1])",
            "c.add_gate('DETECTOR', expr='rec[-1]')",
            "assert 'numpy' not in sys.modules",
            entry,
            "print('numpy' in sys.modules, 'sdim._tls' in sys.modules)",
        ]))
        assert lines == ["True True"], entry


def test_an_outside_njit_can_inline_a_kernel_before_any_kernel_is_made():
    # Inlining dem_fast._log_unit makes it, which imports sdim._jit and registers its overloads
    # (_clz64), in the middle of this caller's compile.
    lines = _run("\n".join([
        "import sys",
        "import numba, numpy as np",
        "import sdim.dem_fast as fm",
        "print('sdim._jit' in sys.modules)",
        "python_log_unit = fm._log_unit.__wrapped__",
        "logs = numba.njit(lambda r: fm._log_unit(r))",
        "r = np.uint64(3 << 61)",
        "print(logs(r) == python_log_unit(r))",
    ]))
    assert lines == ["False", "True"]


def test_an_outside_njit_sees_overloads_each_new_kernel_registers():
    # As shepherd's first kernel registers _certify's overload: a kernel whose making registers an
    # overload, inlined into an outside @njit after another outside @njit already made a kernel.
    lines = _run("\n".join([
        "import numba, numpy as np",
        "from numba.extending import overload",
        "import sdim.dem_fast as fm",
        "from sdim import _lazy_jit",
        "r = np.uint64(3 << 61)",
        "print(numba.njit(lambda r: fm._log_unit(r))(r) == fm._log_unit.__wrapped__(r))",
        "def helper(x):",
        "    return x + 1",
        "class Kernel(_lazy_jit._Kernel):",
        "    def resolve(self):",
        "        if self._dispatcher is None:",
        "            overload(helper)(lambda x: lambda x: x + 1)",
        "        return super().resolve()",
        "def twice(x):",
        "    return 2 * helper(x)",
        "twice = Kernel(twice, {'inline': 'always'}, False)",
        "print(numba.njit(lambda x: twice(x))(3))",
    ]))
    assert lines == ["True", "8"]


def test_a_kernel_resolving_while_another_thread_makes_its_first_njit_does_not_deadlock():
    # numba makes its CPU contexts under their own lock, then takes the compiler lock; a kernel
    # resolving under the compiler lock must not be the first to ask for those contexts.
    lines = _run("\n".join([
        "import os, threading, time",
        "import numba",
        "from sdim import _jit",
        "from sdim.tableau import tableau_optimized as tableau",
        "original, inside = _jit._kernel, threading.Event()",
        "def slow(*args, **kwargs):",
        "    inside.set()",
        "    time.sleep(1.0)",
        "    return original(*args, **kwargs)",
        "_jit._kernel = slow",
        "worker = threading.Thread(target=tableau._canon.resolve, daemon=True)",
        "worker.start()",
        "assert inside.wait(60)",
        "other = threading.Thread(target=lambda: numba.njit(lambda: 0), daemon=True)",
        "other.start()",
        "other.join(60)",
        "worker.join(60)",
        "if other.is_alive() or worker.is_alive():",
        "    print('deadlock', flush=True)",
        "    os._exit(0)",
        "print(tableau._canon(1, 3))",
    ]))
    assert lines == ["1"]


def test_concurrent_first_import_and_first_kernel():
    _run("""
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, BrokenBarrierError

barrier = Barrier(8, timeout=120)

def first(i):
    try:
        barrier.wait()
        import sdim
        if i % 3 == 0:
            from sdim import Program
        elif i % 3 == 1:
            import sdim.dem
        else:
            import sdim.tableau.tableau_prime
        from sdim import _backend
        import numpy as np
        names = (sdim.Circuit, sdim.Program, sdim.ExtendedTableau, sdim.dem.DetectorErrorModel)
        pending = _backend._axpy_mod_numba
        assert 'numba' not in sys.modules and 'sdim._jit' not in sys.modules
        barrier.wait()
        y = np.array([1, 2], dtype=np.int64)
        _backend.axpy_mod(y, y, 1, 3, backend='numba')
        assert y.tolist() == [2, 1]
        assert 'numba' in sys.modules
        assert pending.resolve() is _backend._axpy_mod_numba
        return names, _backend._axpy_mod_numba
    except BaseException:
        barrier.abort()  # the other threads fail now, not when the barrier times out
        raise

with ThreadPoolExecutor(8) as pool:
    futures = [pool.submit(first, i) for i in range(8)]
    errors = [future.exception() for future in futures]
# Report the thread that failed, not the BrokenBarrierError it gives the others.
failed = [e for e in errors if e is not None and not isinstance(e, BrokenBarrierError)] or [e for e in errors if e]
assert not failed, "".join("".join(traceback.format_exception(e)) for e in failed)
assert len({future.result() for future in futures}) == 1
""")


def test_first_imports_of_two_submodules_in_two_threads_do_not_deadlock():
    # A package that imports its own submodules while another thread imports one of them first takes
    # the import locks in opposite orders: sdim.tableau imported tableau_composite and dataclasses, and
    # sdim.gatedata imports sdim.tableau.dataclasses, so one thread failed with a _DeadlockError. Here
    # the thread that imports the package stops after it took the package's lock, before the package is
    # in sys.modules, so that the other thread takes the lock of the submodule and waits for the package.
    _run("""
import importlib._bootstrap as bootstrap
import threading
import time
import traceback

import numpy
import sdim

stalled = threading.Event()
create = bootstrap.module_from_spec

def module_from_spec(spec):
    if spec.name == 'sdim.tableau' and not stalled.is_set():
        stalled.set()
        time.sleep(1)
    return create(spec)

bootstrap.module_from_spec = module_from_spec
errors = []

def run(import_it):
    try:
        import_it()
    except BaseException as error:
        errors.append("".join(traceback.format_exception(error)))

def package_first():
    import sdim.tableau.tableau_prime

def submodule_first():
    assert stalled.wait(60)
    import sdim.tableau.dataclasses

threads = [threading.Thread(target=run, args=(f,)) for f in (package_first, submodule_first)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join(120)
assert not any(thread.is_alive() for thread in threads), "an import is stuck"
assert not errors, "\\n".join(errors)
""")


def test_native_small_qubit_compile_does_not_initialize_numba():
    _run("""
import sys
from sdim import _backend, magic
from sdim.stim_io import from_stim
if _backend.native_available():
    circuit = from_stim('''H 0 1
T 0
DEPOLARIZE1(0.01) 0
T_DAG 0
CX 1 0
T 0
MX 1
T_DAG 0
MX 0
DETECTOR rec[-2]
DETECTOR rec[-1]
''')
    sampler = magic.compile_sampler(circuit, seed=1, dtype='auto')
    assert sampler.num_detectors == 2
    assert 'numba' not in sys.modules
""")


@pytest.mark.parametrize("q", (2, 3, 5))
def test_circuits_with_long_relations_do_not_initialize_numba(q):
    _run(f"""
import sys, sdim
from sdim import _backend, _streams
_streams.EVENTS = True
if _backend.native_available():
    circuit = sdim.Circuit(300, {q})
    for _ in range(5):
        for a in range(299):
            circuit.add_gate('CNOT', a, a + 1)
        for a in range(300):
            circuit.add_gate('N1', a, noise_channel='d', prob=0.01)
        circuit.add_gates('H', list(range(0, 300, 3)))
        circuit.add_gates('M', list(range(300)))
    for shots in (1, 20, 1000):
        assert sdim.Program(circuit.copy()).sample_measurements(shots).shape == (shots, 1500)
    assert not {{'numba', 'sdim._jit'}} & sys.modules.keys()
""")


def test_native_event_and_dem_sampling_do_not_initialize_numba():
    _run("""
import sys, pickle, numpy
ma_loaded = "numpy.ma" in sys.modules
import sdim
from sdim import _backend
if _backend.native_available():
    c = sdim.Circuit(3, 2)
    for _ in range(8):
        c.add_gate('RESET', [0, 1, 2])
        c.add_gate('N1', 0, prob=0.02)
        c.add_gate('CNOT', 0, 1)
        c.add_gate('M', [1, 2])
        c.add_gate('DETECTOR', expr='rec[-1] + rec[-2]')
    program = pickle.loads(pickle.dumps(sdim.Program(c)))
    assert type(program) is sdim.Program
    for n in (1, 16):
        rows, _ = program.sample_detectors(n, dtype='auto')
        assert rows.shape == (n, 8)
    assert 'sdim._frame_packed_kernel' not in sys.modules
    from sdim import frame_events
    assert '_event_run' not in vars(frame_events)
    assert 'sdim._frame_event_kernel' not in sys.modules
    from sdim import frame_chain
    assert 'packed_run' not in vars(frame_chain)
    assert 'sdim._frame_chain_kernel' not in sys.modules
    # Noisy tableau shots use fallback kernels. Use a native-eligible circuit here.
    clean = sdim.Circuit(3, 2)
    for _ in range(8):
        clean.add_gate('RESET', [0, 1, 2])
        clean.add_gate('H', 0)
        clean.add_gate('CNOT', 0, 1)
        clean.add_gate('M', [1, 2])
    packed = sdim.Program(clean).sample_measurements(1, method='tableau', bit_packed=True)
    assert packed.shape == (1, 5)
    from sdim.tableau import tableau_runner
    assert '_run_kernel' not in vars(tableau_runner)
    assert 'sdim.tableau._runner_kernel' not in sys.modules
    assert 'sdim.dem' not in sys.modules
    model = sdim.dem.DetectorErrorModel.from_circuit(c)
    assert model.compile_sampler(1).sample(16)[0].shape == (16, 8)
    for q in (4, 6, 9):
        model = sdim.dem.DetectorErrorModel(q, 3, 1, [
            sdim.dem.ErrorMechanism(0.3, [{0: 2, 3: 1}, {1: q - 1}]), sdim.dem.ErrorMechanism(0.1, [{2: 2}])])
        assert model.compile_sampler(1).sample(16)[0].shape == (16, 3)
    assert not {'numba', 'sdim._jit'} & sys.modules.keys()
    assert ma_loaded or 'numpy.ma' not in sys.modules
""")


def test_star_imports_and_dir_give_every_name_as_before():
    lines = _run("\n".join([
        "names = {}",
        "exec('from sdim import *', names)",
        "print(sorted(n for n in names if n != '__builtins__'))",
        "names = {}",
        "exec('from sdim.tableau import *', names)",
        "print(sorted(n for n in names if n != '__builtins__'))",
        "import sdim, sdim.tableau",
        "print(sorted(n for n in dir(sdim) if not n.startswith('_')))",
        "print(sorted(n for n in dir(sdim.tableau) if not n.startswith('_')))",
    ]))
    star_sdim, star_tableau, dir_sdim, dir_tableau = map(ast.literal_eval, lines)
    assert star_sdim == _SDIM_STAR_NAMES
    assert star_tableau == _TABLEAU_STAR_NAMES
    assert set(_SDIM_STAR_NAMES) <= set(dir_sdim)
    assert set(_TABLEAU_STAR_NAMES) <= set(dir_tableau)


def test_tableau_reload_reexports_current_class_definitions():
    _run("""
import importlib
import pickle
import sdim.tableau as pkg

old = (pkg.Tableau, pkg.MeasurementResult, pkg.WeylTableau)
importlib.reload(pkg.dataclasses)
importlib.reload(pkg.tableau_composite)
importlib.reload(pkg)
current = (pkg.Tableau, pkg.MeasurementResult, pkg.WeylTableau)
assert current == (pkg.dataclasses.Tableau, pkg.dataclasses.MeasurementResult, pkg.tableau_composite.WeylTableau)
assert all(a is not b for a, b in zip(old, current))
assert pickle.loads(pickle.dumps(current)) == current
""")


def test_missing_names_raise_attribute_error_as_before():
    lines = _run("\n".join([
        "import sdim, sdim.tableau",
        "for module in (sdim, sdim.tableau):",
        "    try:",
        "        module.no_such_name",
        "    except AttributeError as error:",
        "        print(error)",
    ]))
    assert lines == ["module 'sdim' has no attribute 'no_such_name'",
                     "module 'sdim.tableau' has no attribute 'no_such_name'"]


def test_native_pymatching_decoding_does_not_initialize_numba():
    """
    The shepherd kernels are made on first use, so a native PyMatching decode of a qubit DEM needs
    no numba, and neither does a qudit decode, whose matching passes sdim._native runs too.
    """
    lines = _run("""
import importlib.util, sys
import numpy as np
import sdim
from sdim import _backend
from sdim.dem import DetectorErrorModel
from shepherd.decoder import Decoder
import shepherd.decoders, shepherd.decoders._certify, shepherd.decoders.union_find
# These two raise ImportError without PyMatching, an optional extra the test jobs of tests.yml do not install.
if importlib.util.find_spec('pymatching'):
    import shepherd.decoders.pymatching_keppens, shepherd.decoders.pymatching_binarized_qudit_syndromes
assert not {'numba', 'sdim._jit'} & sys.modules.keys()

def decode(d):
    c = sdim.Circuit(5, d)
    for _ in range(3):
        c.add_gate('N1', [0, 2, 4], prob=0.05)
        c.add_gate('CNOT', 0, 1)
        c.add_gate('CNOT_INV', 2, 1)
        c.add_gate('CNOT', 2, 3)
        c.add_gate('CNOT_INV', 4, 3)
        c.add_gate('M', [1, 3])
        c.add_gate('DETECTOR', expr='rec[-2]')
        c.add_gate('DETECTOR', expr='rec[-1]')
        c.add_gate('RESET', [1, 3])
    c.add_gate('M', [0, 2, 4])
    c.add_gate('LOGICAL_OBSERVABLE', expr='rec[-3]')
    dem = DetectorErrorModel.from_circuit(c)
    detectors, _ = dem.compile_sampler(1).sample(64)
    decoder = Decoder.create('pymatching').compile_decoder_for_dem(dem)
    for shots in (detectors[:1], detectors):
        assert np.asarray(decoder.decode_shots(shots)).shape[0] == len(shots)

if _backend.native_available() and importlib.util.find_spec('pymatching'):
    decode(2)
    assert not {'numba', 'sdim._jit'} & sys.modules.keys()
    decode(3)
    print('checked', 'numba' in sys.modules)
else:
    print('no native decoder')
""")
    assert lines in (["checked False"], ["no native decoder"])


def test_jit_enabled_answers_as_numba_config_without_importing_numba():
    for value in ("0", "1"):
        lines = _run("\n".join([
            "import os, sys",
            f"os.environ['NUMBA_DISABLE_JIT'] = '{value}'",
            "from sdim._lazy_jit import jit_enabled",
            "before = [jit_enabled(), jit_enabled()]",
            "assert 'numba' not in sys.modules",
            "from numba import config",
            "print(before, jit_enabled(), not config.DISABLE_JIT)",
        ]))
        enabled = value == "0"
        assert lines == [f"[{enabled}, {enabled}] {enabled} {enabled}"]


def test_sdim_reads_its_version_on_first_access():
    lines = _run("\n".join([
        "import sdim",
        "print('__version__' in dir(sdim), '__version__' in vars(sdim))",
        "from importlib.metadata import PackageNotFoundError, version",
        "try:",
        "    expected = version('sdim')",
        "except PackageNotFoundError:",
        "    expected = '0.0.0+unknown'",
        "print(sdim.__version__ == expected, '__version__' in vars(sdim))",
    ]))
    assert lines == ["True False", "True True"]
def test_shepherd_reads_its_version_on_first_access():
    lines = _run("\n".join([
        "import sys",
        "before = 'importlib.metadata' in sys.modules",
        "import shepherd",
        "print(before or 'importlib.metadata' not in sys.modules)",
        "from importlib.metadata import PackageNotFoundError, version",
        # The root suite runs with shepherd importable but not installed, as in CI.
        "try:",
        "    expected = version('shepherd')",
        "except PackageNotFoundError:",
        "    expected = '0.0.0+unknown'",
        "print(shepherd.__version__ == expected, '__version__' in dir(shepherd))",
        "names = {}",
        "exec('from shepherd import *', names)",
        "print(names['__version__'] == shepherd.__version__)",
    ]))
    assert lines == ["True", "True True", "True"]


def test_common_paths_leave_the_optional_dependencies_unimported():
    """
    Sampling a circuit, building and sampling its DEM and decoding with union-find import neither
    matplotlib nor PyMatching (nor Cirq and SymPy). The PyMatching decoder imports PyMatching when it
    is created, and without it raises the same ImportError there as before.
    """
    lines = _run("\n".join([
        "import sys",
        "optional = ('matplotlib', 'pymatching', 'cirq', 'sympy', 'networkx')",
        "import sdim, shepherd, shepherd.analysis, shepherd.decoders",
        "from sdim import Circuit, Program",
        "from sdim.dem import DetectorErrorModel",
        "from shepherd.decoder import Decoder",
        "c = Circuit(3, 3)",
        "c.add_gate('N1', [0, 2], noise_channel='f', prob=0.1)",
        "c.add_gate('CNOT', 0, 1)",
        "c.add_gate('CNOT_INV', 2, 1)",
        "c.add_gate('M', [0, 1, 2])",
        "c.add_gate('DETECTOR', expr='rec[-2] - rec[-3] + rec[-1]')",
        "c.add_gate('LOGICAL_OBSERVABLE', expr='rec[-3]')",
        "Program(c).sample_detectors(4)",
        "dem = DetectorErrorModel.from_circuit(c)",
        "detectors, _ = dem.compile_sampler(1).sample(4)",
        "Decoder.create('union_find').compile_decoder_for_dem(dem).decode_shots(detectors)",
        "print([m for m in optional if m in sys.modules])",
        "sys.modules['pymatching'] = None",
        "try:",
        "    Decoder.create('pymatching')",
        "except ImportError as error:",
        "    print(type(error).__name__, error)",
    ]))
    assert lines == [
        "[]",
        "ImportError The 'pymatching' decoder needs PyMatching. Install it with: pip install -e \".[mwpm]\"",
    ]


def test_import_sdim_initializes_importlib():
    # Without site (-I -S) nothing has imported importlib yet. On CPython 3.11 and 3.12, a thread that
    # imports importlib.machinery (inspect does) while another thread runs importlib/__init__.py for the
    # first time loads an uninitialized source copy of importlib._bootstrap, and its next import fails with
    # NameError: name 'sys' is not defined. `import sdim` finishes that first import itself.
    paths = [_ROOT] + [p for p in sys.path if p]
    code = (f"import sys; sys.path[:0] = {paths!r}; import sdim; "
            "assert sys.modules.get('importlib._bootstrap') is sys.modules['_frozen_importlib'], "
            "sorted(m for m in sys.modules if m.startswith('importlib'))")
    out = subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr


# What `from sdim import Circuit, Program, read_circuit` may load on top of NumPy. A name that appears
# here or in the set below costs every new process its import, so load it where it is first used
# instead, unless a start really needs it. Every sampling call asks sdim._observable_sums whether joined circuits
# have an observable in common.
_START_SDIM = {
    "sdim", "sdim._ancilla", "sdim._arrays", "sdim._backend", "sdim._class_math", "sdim._composite_records", "sdim._extension",
    "sdim._form_shots", "sdim._frame_draws", "sdim._frame_forward", "sdim._gc", "sdim._geometric", "sdim._lazy_jit", "sdim._locks",
    "sdim._measurement_records", "sdim._observable_sums", "sdim._pauli_direct", "sdim._pauli_run", "sdim._poisson_plan",
    "sdim._poisson_rates", "sdim._prime_powers", "sdim._primes", "sdim._program_ir", "sdim._random", "sdim._records",
    "sdim._sampling", "sdim._symbol_run", "sdim._tls", "sdim.circuit", "sdim.circuit_io", "sdim.dem_fast", "sdim.gatedata",
    "sdim.pauli_channel", "sdim.program", "sdim.tableau", "sdim.tableau._draws", "sdim.tableau.dataclasses",
    "sdim.tableau.tableau_composite", "sdim.tableau.tableau_gates", "sdim.tableau.tableau_optimized",
    "sdim.tableau.tableau_prime", "sdim.tableau.tableau_runner", "sdim._signals", "sdim._streams"}
# Standard library modules that sdim itself asks for at the start. Which of the others NumPy has
# already loaded differs between its releases.
_START_STDLIB = {
    "__future__", "_bisect", "_collections", "_functools", "_operator", "_random", "_sre", "_struct",
    "_thread", "_typing", "_weakrefset", "array", "ast", "atexit", "bisect", "collections", "collections.abc",
    "contextlib", "copy", "copyreg", "enum", "functools", "gc", "importlib", "itertools", "keyword", "math",
    "numbers", "operator", "os", "random", "re", "re._casefix", "re._compiler", "re._constants", "re._parser",
    "reprlib", "shlex", "struct", "typing", "types", "warnings", "weakref",
    "typing.io", "typing.re",       # typing adds these two itself before Python 3.13
    "importlib._bootstrap", "importlib._bootstrap_external",        # and importlib these, where NumPy hasn't loaded it
}


# sdim.program and sdim.stim_io load the extension too, if there is one.
_EXTENSION = set() if _backend._native() is None else {"sdim._native"}


def _loaded_by(statements: str) -> list[str]:
    return _run("\n".join([
        "import sys",
        "import numpy, numpy.random",
        "before = set(sys.modules)",
        statements,
        "print(*sorted(set(sys.modules) - before))",
    ]))[-1].split()


def test_the_start_loads_only_these_modules():
    loaded = _loaded_by("from sdim import Circuit, Program, read_circuit")
    assert {m for m in loaded if m.split(".")[0] == "sdim"} == _START_SDIM | _EXTENSION
    assert {m for m in loaded if m.split(".")[0] not in ("sdim", "numpy")} <= _START_STDLIB


def test_import_sdim_and_a_circuit_class_leave_the_extension_unloaded():
    for statement in ("import sdim", "from sdim import Circuit, read_circuit"):
        assert "sdim._native" not in _loaded_by(statement)


@pytest.mark.parametrize("module", ("program", "stim_io"))
def test_the_import_that_loads_the_extension_decides_nothing(module):
    """A missing, broken or switched off extension is found by the first use, with the message of before."""
    ask = "from sdim import _backend; print(_backend._native() is None, _backend._native_error)"
    at_import = f"import sdim.{module}"
    for before, message in (
        ("sys.modules['sdim._native'] = None", "True ModuleNotFoundError: "),
        ("import sdim._extension as e, importlib; real = importlib.import_module\n"
         "def broken(name, package=None):\n"
         "    if name == '._native': raise ImportError('broken')\n"
         "    return real(name, package)\n"
         "importlib.import_module = broken", "True ImportError: broken"),
        ("import os; os.environ['SDIM_NO_NATIVE'] = '1'", "True SDIM_NO_NATIVE is set"),
    ):
        for order in ((before, at_import, ask), (at_import, before, ask)):
            if order[0] is at_import and "SDIM_NO_NATIVE" not in before:
                continue        # it is loaded by then
            # This test may itself run with SDIM_NO_NATIVE=1, which the child inherits.
            out = _run("\n".join(("import os, sys; os.environ.pop('SDIM_NO_NATIVE', None)", *order)))[-1]
            assert out.startswith(message), (before, out)
    if _EXTENSION:      # switched on again before the first use
        assert _run("\n".join(("import os; os.environ['SDIM_NO_NATIVE'] = '1'", at_import, "del os.environ['SDIM_NO_NATIVE']", ask))) == [
            "False None"]


def test_from_stim_adds_only_these_modules():
    loaded = _loaded_by("\n".join([
        "from sdim import Circuit, Program, read_circuit",
        "before = set(sys.modules)",
        "from sdim.stim_io import from_stim",
    ]))
    assert {m for m in loaded if m.split(".")[0] == "sdim"} == {
        "sdim.stim_io", "sdim._observables", "sdim._sweep", "sdim._tags"}
    assert {m for m in loaded if m.split(".")[0] != "sdim"} <= {"math", "warnings"} | _START_STDLIB


def test_the_modules_left_to_the_first_use_load_from_threads_at_once():
    _run("\n".join([
        "import sys, threading",
        "from sdim.stim_io import from_stim",
        "from sdim.circuit_io import _split_gate_line",
        "sys.setswitchinterval(1e-6)",
        "start = threading.Barrier(12)",
        "failed = []",
        "def use(k):",
        "    start.wait()",
        "    try:",
        "        if k % 2:",
        "            assert _split_gate_line(\"N1 0 noise_channel='f'\")[2] == ('noise_channel', 'f', True)",
        "        else:",
        "            from_stim('PAULI_CHANNEL_1(0.1, 0.2, 0.7) 0\\nM 0')",
        "    except BaseException as error:",
        "        failed.append(repr(error))",
        "threads = [threading.Thread(target=use, args=(k,)) for k in range(12)]",
        "for t in threads: t.start()",
        "for t in threads: t.join()",
        "assert not failed, failed",
    ]))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
def test_a_child_forked_right_after_the_import_runs():
    _run("\n".join([
        "import os, sys",
        "from sdim import Circuit, Program",
        "pid = os.fork()",
        "if pid == 0:",
        "    import dataclasses",
        "    from sdim.stim_io import from_stim",
        "    shots = Program(from_stim('R 0\\nX_ERROR(0.1) 0\\nM 0\\nDETECTOR rec[-1]')).sample_detectors(4)",
        "    assert len(dataclasses.fields(Circuit)) == 4",
        "    os._exit(0)",
        "assert os.waitpid(pid, 0)[1] == 0",
    ]))


# A first shot with no seed set draws its seed from the system and leaves numpy.random unloaded. Once it is
# loaded, every shot draws from NumPy's global generator, as it always did.
_SHOTS = "\n".join([
    "import os, sys",
    "from sdim import Program",
    "from sdim.stim_io import from_stim",
    "import numpy as np",
    "text = 'R 0 1\\nX_ERROR(0.3) 0\\nDEPOLARIZE2(0.2) 0 1\\nM 0 1\\nDETECTOR rec[-1]\\nDETECTOR rec[-2]\\n'",
    "program = Program(from_stim(text))",
    "def shot(method, shots):",
    "    return program.sample_detectors(shots, method=method)[0].tolist()",
])
_SWITCHES = [switched(False), switched(True)]


def _without_extension() -> bool:
    return _run("from sdim import _backend; print(_backend._native() is None)") == ["True"]


def _numpy_loads_random() -> bool:
    return _run("import numpy, sys; print('numpy.random' in sys.modules)") == ["True"]


@pytest.mark.skipif(_numpy_loads_random(), reason="this NumPy loads numpy.random with `import numpy`")
@pytest.mark.parametrize("switches", _SWITCHES)
@pytest.mark.parametrize("method", ["frame", "dem"])
def test_shots_without_a_seed_do_not_load_numpy_random(monkeypatch, switches, method):
    monkeypatch.setenv("NUMBA_DISABLE_JIT", "0")        # the samplers of 2.0 load it without the JIT
    lines = _run("\n".join([
        switches, _SHOTS,
        f"rows = [shot({method!r}, shots) for shots in (1, 64, 64)]",
        "print('numpy.random' in sys.modules)",
        "print(rows[1] != rows[2])",
        "from sdim import _backend",
        "print(_backend._native() is None)",
    ]))
    # sdim.dem loads numpy.random in a process that has Program, and without the extension the start loads it.
    assert lines[:2] == [str(method == "dem" or lines[2] == "True"), "True"]


@pytest.mark.parametrize("switches", _SWITCHES)
@pytest.mark.parametrize("method", ["frame", "dem"])
def test_a_numpy_seed_gives_the_same_rows_however_late_numpy_random_loads(switches, method):
    def rows(load_first: bool, shots_before: int) -> list[str]:
        return _run("\n".join([
            "import numpy.random" if load_first else "",
            switches, _SHOTS,
            *[f"shot({method!r}, 3)"] * shots_before,
            "np.random.seed(5)",
            f"print(shot({method!r}, 1), shot({method!r}, 100))",
            "print(np.random.randint(10 ** 9))",        # The shots left the generator where they did.
        ]))

    for shots_before in (0, 1, 2):
        assert rows(False, shots_before) == rows(True, shots_before), shots_before


def test_the_start_leaves_numpy_random_unloaded():
    if _numpy_loads_random():
        pytest.skip("this NumPy loads numpy.random with `import numpy`")
    if _without_extension():
        pytest.skip("without the extension the start loads numpy.random")
    assert _run("\n".join([
        "import sys",
        "from sdim import Circuit, Program, read_circuit",
        "from sdim.stim_io import from_stim",
        "print('numpy.random' in sys.modules)",
    ])) == ["False"]


# An error model needs numpy.random only for a seed that is no int, and none of the modules of a shot.
_SHOT_MODULES = ("sdim._composite_records", "sdim._form_shots", "sdim._frame_forward", "sdim._measurement_records",
                 "sdim._pauli_run", "sdim._symbol_run", "sdim.tableau.tableau_runner")
_MODEL = "\n".join([
    "import sys",
    "from sdim import Circuit",
    "from sdim.dem import DetectorErrorModel, _SAMPLE_CHUNK",
    "import numpy as np",
    f"shot_modules = {_SHOT_MODULES!r}",
    "c = Circuit(2, 3)",
    "c.add_gate('N1', [0, 1], prob=0.2, noise_channel='d')",
    "c.add_gate('M', [0, 1])",
    "c.add_gate('DETECTOR', expr='rec[-1]')",
    "c.add_gate('DETECTOR', expr='rec[-2]')",
    "model = DetectorErrorModel.from_circuit(c)",
])


@pytest.mark.skipif(_numpy_loads_random() or _without_extension(), reason="the start loads numpy.random")
@pytest.mark.parametrize("seed", ["None", "5", "1 << 100", "1 << 200"])
def test_an_error_model_and_its_first_rows_load_neither_numpy_random_nor_the_modules_of_a_shot(seed):
    assert _run("\n".join([
        _MODEL,
        f"model.sample(100, seed={seed})",
        f"sampler = model.compile_sampler(seed={seed})",
        "sampler.sample(100)",
        "sampler.sample_with_fault_count(1, 10)",
        "DetectorErrorModel.from_circuit(c)",
        "print([m for m in shot_modules if m in sys.modules], 'numpy.random' in sys.modules)",
    ])) == ["[] False"]


@pytest.mark.skipif(_without_extension(), reason="needs the extension")
def test_the_first_rows_of_an_error_model_load_only_the_modules_of_their_sampler():
    lines = _run("\n".join([_MODEL, "before = set(sys.modules)", "model.sample(1, seed=5)",
                            "print(*sorted(set(sys.modules) - before))"]))
    assert lines == ["sdim._dem_event_sampler sdim._poisson_kernel sdim._poisson_rows"]


@pytest.mark.parametrize("statement", [
    "from sdim import Program", "import sdim; sdim.Program", "import sdim.magic", "from sdim.program import Program",
    "import sdim.program; sdim.program.Program"])
def test_a_program_after_an_error_model_loads_the_modules_of_its_first_shot(statement):
    assert _run("\n".join([
        _MODEL, "print('sdim._pauli_run' in sys.modules)", statement,
        "print([m for m in (*shot_modules, 'numpy.random') if m not in sys.modules])",
        "import sdim.program as p; print(type(p) is type(sys), p.Program.__name__)"])) == ["False", "[]", "True Program"]


def test_the_program_of_a_module_that_an_error_model_loaded_can_be_replaced():
    assert _run("\n".join([
        _MODEL, "import sdim.program as p", "p.Program = 5", "print(p.Program, type(p) is type(sys))"])) == ["5 True"]


def test_the_program_of_a_module_that_an_error_model_loaded_can_be_deleted_and_read_from_anywhere():
    assert _run("\n".join([
        _MODEL, "import atexit, sdim.program as p", "exec('from sdim.program import Program', {'__name__': None})",
        "print(type(p) is type(sys)); del p.Program; print(hasattr(p, 'Program'))"])) == ["True", "False"]
    assert _run("\n".join([_MODEL, "import atexit, sdim.program as p", "del p.Program; print(hasattr(p, 'Program'))",
                            "print(type(p) is type(sys))"])) == ["False", "True"]
    # atexit calls getattr with no Python frame below it, and prints what it raises.
    assert _run("\n".join([
        _MODEL, "import atexit, sdim.program as p", "atexit.register(lambda: print(type(p) is type(sys)))",
        "atexit.register(getattr, p, 'Program')"])) == ["True"]


def test_an_error_model_after_a_program_leaves_the_modules_of_its_first_shot():
    assert _run("\n".join([
        "from sdim import Program", _MODEL,
        "print([m for m in (*shot_modules, 'numpy.random') if m not in sys.modules])"])) == ["[]"]


@pytest.mark.skipif(_without_extension(), reason="needs the extension")
def test_common_first_calls_of_an_error_model_leave_numpy_random_and_pathlib(tmp_path):
    """Loading them there would take milliseconds. Each of these calls once did."""
    assert _run("\n".join([
        _MODEL, f"path = {str(tmp_path / 'm.dem')!r}",
        "for seed in ([1, 2], (3,), range(3), np.int64(5), np.arange(3)):",
        "    model.sample(1, seed=seed); s = model.compile_sampler(seed); s.sample(1); s.sample_with_fault_count(1, 1)",
        "c.add_gate('N1', 0, pauli_probs={'X': 0.1, 'Z': 0.05}); c.add_gate('N1', 0, pauli_probs={'X*': 0.1})",
        "c.add_gate('N2', 0, 1, prob_dist=[1 - 80 / 8100] + [1 / 8100] * 80); c.add_gate('N2', 0, 1, prob=0.1)",
        "tables = DetectorErrorModel.from_circuit(c)",
        "model.write_to_file(path); print(DetectorErrorModel.read_from_file(path) == model); model.fault_count_distribution(3)",
        "print(*({'numpy.random', 'pathlib', 'dataclasses'} & set(sys.modules)))"])) == ["True", ""]


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("seed", ["7", "(1 << 64) + 3", "(1 << 128) + 3", "(1 << 256) - 1", "1 << 256", "1 << 3000"])
def test_the_rows_of_an_int_seed_do_not_depend_on_numpy_random(native, seed):
    """An int seed gives the rows of its SeedSequence, whether numpy.random is loaded or not."""
    def rows(first: str, given: str) -> list[str]:
        return _run("\n".join([
            "import os", "" if native else "os.environ['SDIM_NO_NATIVE'] = '1'", first, _MODEL,
            f"seed = {given}",
            "sampler = model.compile_sampler(seed=seed)",
            "print(model.sample(9, seed=seed)[0].tolist(), sampler.sample(9)[0].tolist())",
            "print(sampler.sample_with_fault_count(1, 9)[0].tolist())",
        ]))

    assert rows("", seed) == rows("import numpy.random", seed) == rows("import numpy.random", f"np.random.SeedSequence({seed})")

# Patterns that a short script needs for nothing, compiled at their first use.
_PATTERNS_NOT_COMPILED = {
    "circuit": ("_RECORD",), "circuit_io": ("_PROBABILITY", "_RECORD_WORD"), "gatedata": ("_FACTOR",),
    "program": ("_RECORD_REFERENCE", "_REC_INDEXING", "_PLAIN_SUM", "_PLAIN_SUM_TERM"), "_tags": ("_TAGGED",),
    "stim_io": ("_OBSERVABLE_PAULI", "_BAD_ESCAPE", "_QUBITS_IN_TARGETS"),
}


def test_patterns_are_compiled_at_their_first_use():
    lines = ["import importlib"]
    for module, names in _PATTERNS_NOT_COMPILED.items():
        lines.append(f"m = importlib.import_module('sdim.{module}')")
        for name in names:
            # The first use answers as the pattern does, also through a reference taken before it.
            lines.append(f"p = m.{name}; assert type(p).__name__ == '_LazyPattern', '{name}'")
            lines.append(f"p.search(''); assert type(m.{name}).__name__ == 'Pattern', '{name}'")
            lines.append(f"assert p.pattern == m.{name}.pattern and p.flags == m.{name}.flags, '{name}'")
    _run("\n".join(lines))


def test_a_first_frame_shot_needs_no_fractions():
    lines = _run("\n".join([
        switched(True),
        "import sys, numpy",
        "loaded = 'fractions' in sys.modules",
        "from sdim import Circuit, Program",
        "c = Circuit(2, 3)",
        "c.add_gate('N1', 0, prob=0.1)",
        "c.add_gate('N1', 0, prob=0.9)",       # above the share of a uniform Pauli: first events
        "c.add_gate('N2', 0, 1, prob=1.0)",
        "c.add_gate('M', [0, 1])",
        "c.add_gate('DETECTOR', [-1])",
        "Program(c).sample_detectors(3)",
        "print(loaded or 'fractions' not in sys.modules)",
    ]))
    assert lines == ["True"]


@pytest.mark.skipif(_numpy_loads_random(), reason="this NumPy loads numpy.random with `import numpy`")
@pytest.mark.parametrize("switches", _SWITCHES)
def test_a_handler_may_sample_while_numpy_random_is_loading(monkeypatch, switches):
    monkeypatch.setenv("NUMBA_DISABLE_JIT", "0")        # as above
    # numpy.random is in sys.modules from the start of its load, and an attribute of numpy only at the end.
    if _without_extension():
        assert _run("import sys; from sdim import Program; print('numpy.random' in sys.modules)") == ["True"]
        return
    assert _run("\n".join([
        switches, _SHOTS,
        "done = []",
        "class Handler:",
        "    def find_spec(self, name, path=None, target=None):",
        "        if name.startswith('numpy.random.') and not done:",
        "            done.append('in the load' if 'numpy.random' in sys.modules else name)",
        "            done.append(len(shot('frame', 2)))",
        "sys.meta_path.insert(0, Handler())",
        "np.random",
        "print(*done)",
    ])) == ["in the load 2"]


def test_type_checkers_get_every_lazy_name_from_the_module_that_has_it():
    with open(sdim.__file__, encoding="utf-8") as file:
        tree = ast.parse(file.read())
    block = next(n for n in tree.body if isinstance(n, ast.If) and getattr(n.test, "id", None) == "TYPE_CHECKING")
    found = {}
    for node in block.body:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                assert alias.asname == alias.name          # the form that checkers take as a re-export
                found[alias.name] = node.module            # None for `from . import x`
    public = {name: None for name in sdim._LAZY_SUBMODULES if not name.startswith("_")}
    assert found == {**public, **sdim._LAZY_NAMES}


def test_the_block_for_type_checkers_does_not_run():
    assert _run("import sys, sdim; print('TYPE_CHECKING' in dir(sdim), "
                "sorted(m for m in sys.modules if m.startswith('sdim.')))") == ["False []"]


@pytest.mark.skipif(_backend._native() is None, reason="Python makes the key of a stream without the extension")
@pytest.mark.parametrize("q", (2, 3))
def test_the_first_records_import_nothing_after_the_program(q):
    """The modules for threads take as long to import as the rest of a short first call."""
    assert _run(f"""
import sys
from sdim.program import Program
from sdim.stim_io import from_stim
c = from_stim("H 0\\nCNOT 0 1\\nDEPOLARIZE1(0.01) 0 1\\nM 0 1\\nDETECTOR rec[-1] rec[-2]\\n", {q})
before = set(sys.modules)
Program(c).sample_measurements(1)
Program(c).sample_measurements(300)
print(sorted(set(sys.modules) - before))
""") == ["[]"]


@pytest.mark.skipif(_backend._native() is None, reason="without the extension the samplers are numba kernels")
@pytest.mark.parametrize("call", ("records", "detectors", "model"))
@pytest.mark.parametrize("q", (2, 3, 4, 5, 7, 9))
def test_first_shots_on_events_do_not_import_numba(q, call):
    """Nor sdim.dem for the shots of a circuit, which takes longer to import than a few shots to draw."""
    code = switched(True) + f"""
import sys
from sdim.circuit import Circuit
from sdim.program import Program
c = Circuit(3, {q})
for _ in range(3):
    c.add_gate("H", 0)
    c.add_gate("CNOT", 0, 1)
    c.add_gate("N1", [0, 1, 2], prob=0.05, noise_channel="d")
    c.add_gate("M", [0, 1, 2])
    c.add_gate("RESET", [0, 1, 2])
    c.add_gate("DETECTOR", expr="rec[-3] - rec[-2]")
    c.add_gate("DETECTOR", expr="rec[-1]")
if {call!r} == "model":
    from sdim.dem import DetectorErrorModel
    DetectorErrorModel.from_circuit(c, check_dimension_prime=False).sample(SHOTS)
elif {call!r} == "records":
    Program(c).sample_measurements(SHOTS)
else:
    Program(c).sample_detectors(SHOTS)
print("numba" in sys.modules, "sdim.dem" in sys.modules)
"""
    for shots in (1, 1024, 100_000):
        assert _run(code.replace("SHOTS", str(shots))) == [f"False {call == 'model'}"], shots
