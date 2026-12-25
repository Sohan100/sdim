"""
The first call of a public function, made by many threads at once.

The other thread tests start with a warm process. Here every round is a new one: a child process imports
sdim only, and forks once per round, so that nothing has been used yet. Eight threads wait at a barrier and
each makes the first call of one public function, with the switch interval at its smallest. A later call
follows on the main thread. Every result is compared with that of a process that ran the call on one thread.

SDIM_FIRST_CALL_ROUNDS sets the rounds per case. As a script it takes case names and prints what differs.
"""

import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

ROUNDS = int(os.environ.get("SDIM_FIRST_CALL_ROUNDS", "3"))
THREADS = 8

# Runs in a new interpreter: argv is the case file and the rounds. It prints one line per round that differs.
CHILD = r'''
import os, pickle, signal, sys, threading
import numpy as np
import sdim
with open(sys.argv[1], "rb") as stream:
    setup, calls, folder = pickle.load(stream)
os.chdir(folder)


def plain(x):
    if isinstance(x, np.ndarray):
        return ("a", x.dtype.str, x.shape, x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (tuple, list)):
        return [plain(y) for y in x]
    if isinstance(x, dict):
        return sorted((repr(k), plain(v)) for k, v in x.items())
    if x is None or isinstance(x, (bool, int, float, str, bytes)):
        return x
    raise TypeError(f"a case must return plain values, not {type(x).__name__}")


def outcome(call, scope):
    try:
        return "ok", plain(eval(call, scope))
    except BaseException as error:
        return "raised", type(error).__name__, str(error)[:300]


def fresh_scope():
    scope = {"sdim": sdim, "np": np, "os": os, "pickle": pickle}
    exec(setup, scope)
    return scope


def in_child(work):
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r)
        signal.alarm(120)
        try:
            data = pickle.dumps(work())
        except BaseException as error:
            data = pickle.dumps(("broke", type(error).__name__, str(error)[:300]))
        with os.fdopen(w, "wb") as out:
            out.write(data)
        os._exit(0)
    os.close(w)
    with os.fdopen(r, "rb") as stream:
        data = stream.read()
    status = os.waitpid(pid, 0)[1]
    return pickle.loads(data) if data else ("died", status)


def alone():
    scope = fresh_scope()
    return [(outcome(call, scope), outcome(call, scope)) for call in calls]


def together():
    scope = fresh_scope()
    sys.setswitchinterval(1e-6)
    barrier = threading.Barrier(THREADS)
    found = [None] * THREADS

    def first(t):
        barrier.wait()
        found[t] = outcome(calls[t % len(calls)], scope)

    threads = [threading.Thread(target=first, args=(t,)) for t in range(THREADS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return found, [outcome(call, scope) for call in calls]


THREADS = int(sys.argv[3])
want = in_child(alone)
if not isinstance(want, list):
    print("ALONE", want)
    sys.exit(1)
if any(first[0] != "ok" or again != first for first, again in want):
    print("ALONE", str(want)[:600])
    sys.exit(1)
for r in range(int(sys.argv[2])):
    got = in_child(together)
    if len(got) != 2:
        print("ROUND", r, got)
        continue
    found, later = got
    wrong = [f"thread {t}: {x}" for t, x in enumerate(found) if x != want[t % len(calls)][0]]
    wrong += [f"later call {i}: {x}" for i, x in enumerate(later) if x != want[i][1]]
    if wrong:
        print("ROUND", r, len(wrong), "differ;", str(wrong[0])[:600], "| last:", str(wrong[-1])[:600])
print("DONE")
'''

# name -> (setup, calls). The setup runs before the threads start and should use as little of sdim as it can.
STIM = "'H 0\\nCX 0 1\\nX_ERROR(1) 0\\nREPEAT 3 {\\n M 0 1\\n DETECTOR rec[-1] rec[-2]\\n}\\nOBSERVABLE_INCLUDE(0) rec[-1]\\n'"
CIRCUIT = """
def circuit(q=3, noise=0.0):
    from sdim import Circuit
    c = Circuit(3, q)
    c.add_gate("X", 0)
    c.add_gate("CNOT", 0, 1)
    if noise:
        c.add_gate("N1", [0, 1, 2], noise_channel="d", prob=noise)
    for i in range(3):
        c.add_gate("M", i)
        c.add_gate("DETECTOR", expr="rec[-1]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    return c
"""
T_CIRCUIT = """
def circuit():
    from sdim import Circuit
    c = Circuit(3, 3)
    for i in range(3):
        c.add_gate("H", i)
    c.add_gate("T", 0)
    c.add_gate("N1", [0, 1, 2], noise_channel="d", prob=0.2)
    c.add_gate("CNOT", 0, 2)
    c.add_gate("T_INV", 0)
    for i in range(3):
        c.add_gate("H", i)
        c.add_gate("M", i)
        c.add_gate("DETECTOR", expr="rec[-1]")
    return c
"""
CHP = "open('in.chp', 'w').write('#\\nd 3\\n' + 'H 0\\nC 0 1\\nM 0\\nM 1\\n')"
XDEM = repr(str(Path(__file__).parent / "testdata" / "xtim" / "xdem" / "ccz_toy.xdem"))
READ_STIM = f"__import__('sdim.stim_io').stim_io.to_stim(__import__('sdim.stim_io').stim_io.from_stim({STIM}))"


def made(expr: str, extra: str = "") -> str:
    """Setup that leaves a pickle made by another process, so that loading it is the first use here."""
    code = CIRCUIT + T_CIRCUIT.replace("def circuit", "def t_circuit") + extra
    code += f"\nimport sys, pickle\nsys.stdout.buffer.write(pickle.dumps({expr}))"
    return code


PICKLES = {
    "unpickle_circuit": "circuit(noise=1.0)",
    "unpickle_dem": "__import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.1))",
    "unpickle_magic_model": "__import__('sdim.magic').magic.model(t_circuit())",
    "unpickle_program": "__import__('sdim').Program(circuit())",
}

CASES = {
    "from_stim": ("", [READ_STIM]),
    "from_stim_qutrit": ("", ["str(__import__('sdim.stim_io').stim_io.from_stim('X 0\\nM 0\\n', 3))"]),
    "read_stim_file": (f"open('a.stim', 'w').write({STIM})", ["__import__('sdim.stim_io').stim_io.to_stim(__import__('sdim.stim_io').stim_io.read_stim('a.stim'))"]),
    "from_stim_and_to_stim": (CIRCUIT + "c = circuit(q=2)", [READ_STIM, "__import__('sdim.stim_io').stim_io.to_stim(c)"]),
    "add_gate": (CIRCUIT, ["str(circuit(noise=0.5))", "str(circuit(q=5))"]),
    "read_circuit": (CHP, ["str(sdim.read_circuit('in.chp'))"]),
    "write_circuit": (CIRCUIT + "c = circuit()", [
        "(sdim.write_circuit(c, 'out%d.chp' % __import__('threading').get_ident(), directory='.'), "
        "open('out%d.chp' % __import__('threading').get_ident()).read())[1]"]),
    "simulate": (CIRCUIT, ["str(sdim.Program(circuit()).simulate())"]),
    "sample_detectors": (CIRCUIT, ["sdim.Program(circuit()).sample_detectors(5)"]),
    "sample_measurements": (CIRCUIT, ["sdim.Program(circuit()).sample_measurements(5)"]),
    "two_samplers": (CIRCUIT, ["sdim.Program(circuit()).sample_measurements(5)",
                               "sdim.Program(circuit(q=5)).sample_detectors(5)"]),
    "dem_from_circuit": (CIRCUIT, [
        "str(__import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.1)).mechanisms)"]),
    "dem_compile_sampler": (CIRCUIT, [
        "__import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.1)).compile_sampler(seed=3).sample(200)"]),
    "dem_sample_sparse": (CIRCUIT, [
        "tuple(__import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.1)).compile_sampler(seed=3)"
        ".sample_sparse(200)[0])"]),
    "dem_fault_count": (CIRCUIT, [
        "__import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.1)).compile_sampler(seed=3)"
        ".sample_with_fault_count(2, 100)"]),
    "dem_apply_fired": (CIRCUIT, [
        "(lambda m: m.apply_fired(m.compile_sampler(seed=3).sample(50, return_fired=True)[2]))"
        "(__import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.3)))"]),
    "dem_to_lines": (CIRCUIT, [
        "str(__import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.1)).to_lines().mechanisms)",
        "str(__import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.1)).to_generator_lines().mechanisms)"]),
    "dem_write_and_read": (CIRCUIT + "m = __import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.1))\n"
                           "m.write_to_file('m.dem')", [
                               "str(__import__('sdim.dem').dem.DetectorErrorModel.read_from_file('m.dem').mechanisms)"]),
    "magic_model": (T_CIRCUIT, ["str(__import__('sdim.magic').magic.model(circuit()).probability.tolist())"]),
    "magic_sampler": (T_CIRCUIT, ["__import__('sdim.magic').magic.compile_sampler(circuit(), seed=3).sample(100)"]),
    "magic_to_dem": (T_CIRCUIT, [
        "str(__import__('sdim.magic').magic.to_dem(circuit()).probability.tolist())"]),
    "magic_write_and_read": (T_CIRCUIT + "__import__('sdim.magic').magic.to_dem(circuit()).write_to_file('m.mdem')", [
        "str(__import__('sdim.magic').magic.MagicDetectorErrorModel.read_from_file('m.mdem').probability.tolist())"]),
    "magic_corrector": (T_CIRCUIT, ["type(__import__('sdim.magic').magic.compile_corrector(__import__('sdim.magic').magic.model(circuit()))).__name__"]),
    "wide_sampler": (CIRCUIT, ["__import__('sdim.wide').wide.compile_sampler(circuit(), dimension=3, seed=2).sample(20)"]),
    "xdem": ("", [
        f"__import__('sdim.magic').magic.XdemModel.from_file({XDEM}).sample(100, seed=5)"]),
    "xdem_law": ("", [f"(lambda law: (law.offset, law.coins))(__import__('sdim.magic').magic.XdemModel.from_file({XDEM}).law([0, 1]))"]),
    "diagram_text": (CIRCUIT + "c = circuit(q=2)", [
        "__import__('sdim._diagrams')._diagrams.circuit_text(c)",
        "__import__('sdim._diagrams')._diagrams.circuit_svg(c)"]),
    "cirq_circuit": (CIRCUIT + "c = circuit(q=2)\nc.operations = c.operations[:2]", [
        "str(sdim.circuit_to_cirq_circuit(c))"]),
    "codes": ("", [
        "__import__('shepherd').surface_code(3, 3).H_X",
        "__import__('shepherd').lacross_code(4, 2, 2).H_Z",
        "__import__('shepherd').repetition_code(3, 5).H_Z"]),
    **{f"decoder_{name}": (
        "from shepherd.benchmarking.ler import z_memory_circuit\nfrom shepherd.codes.css import repetition_code\n"
        "from sdim.dem import DetectorErrorModel\n"
        f"from shepherd.decoders.{module} import {cls}\n"
        "m = DetectorErrorModel.from_circuit(z_memory_circuit(repetition_code(3, 2), p=0.05, rounds=2))\n"
        "d = m.compile_sampler(seed=1).sample(40)[0]",
        [f"{cls}().compile_decoder_for_dem(m).decode_shots(d)"])
       for name, module, cls in (("union_find", "union_find", "QuditUnionFindDecoder"),
                                 ("matching", "pymatching_binarized_qudit_syndromes", "MatchingDecoder"),
                                 ("keppens", "pymatching_keppens", "KeppensMatchingDecoder"))},
    "hgp": ("", ["__import__('shepherd').hgp([[1, 2, 0], [0, 1, 2]], [[1, 2]], 3).H_X"]),
    "noise_model": (CIRCUIT + "c = circuit()", [
        "str(__import__('shepherd').NoiseModel.phenomenological(3, 0.1).apply(c))"]),
    "collect": (CIRCUIT, [
        "(lambda s, t: [(x.shots, x.errors) for x in s.collect(tasks=[s.Task(circuit=circuit(q=2), decoder=t)], "
        "num_workers=0, max_shots=64)])(__import__('shepherd'), 'union_find')"]),
    "collect_and_read_stats": (CIRCUIT, [
        "(lambda s, f: (s.collect(tasks=[s.Task(circuit=circuit(q=2), decoder='pymatching')], num_workers=0, "
        "max_shots=64, save_resume_filepath=f), [(x.shots, x.errors) for x in s.read_stats_file(f).values()])[1])"
        "(__import__('shepherd'), 'r%d.jsonl' % __import__('threading').get_ident())"]),
    "dem_and_magic": (CIRCUIT + T_CIRCUIT.replace("def circuit", "def t_circuit"), [
        "str(__import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.1)).mechanisms)",
        "__import__('sdim.magic').magic.compile_sampler(t_circuit(), seed=3).sample(100)"]),
    "frame_and_dem": (CIRCUIT, [
        "sdim.Program(circuit()).sample_detectors(5)",
        "__import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.1)).compile_sampler(seed=3).sample(200)"]),
    "stim_and_dem": (CIRCUIT, [
        READ_STIM,
        "str(__import__('sdim.dem').dem.DetectorErrorModel.from_circuit(circuit(noise=0.1)).mechanisms)"]),
}
LOADS = {
    "unpickle_circuit": "str(pickle.loads(blob))",
    "unpickle_dem": "str(pickle.loads(blob).mechanisms)",
    "unpickle_magic_model": "str(pickle.loads(blob).probability.tolist())",
    "unpickle_program": "pickle.loads(blob).sample_measurements(3)",
}
for _name, _call in LOADS.items():
    CASES[_name] = ("blob = open('blob', 'rb').read()", [_call])


def differences(name: str, rounds: int) -> str:
    setup, calls = CASES[name]
    with tempfile.TemporaryDirectory() as folder:
        env = dict(os.environ)
        env.setdefault("NUMBA_NUM_THREADS", "1")
        if name in PICKLES:
            blob = subprocess.run([sys.executable, "-P", "-c", made(PICKLES[name])], env=env, capture_output=True,
                                  check=True, cwd=folder).stdout
            (Path(folder) / "blob").write_bytes(blob)
        case = Path(folder) / "case"
        case.write_bytes(pickle.dumps((setup, calls, folder)))
        done = subprocess.run([sys.executable, "-P", "-W", "ignore", "-c", CHILD, str(case), str(rounds),
                               str(THREADS)], env=env, capture_output=True, text=True, timeout=1500, cwd=folder)
    out = done.stdout.strip()
    if done.returncode == 0 and out == "DONE":
        return ""
    return f"exit {done.returncode}\n{out[:3000]}\n{done.stderr[-1500:]}"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.parametrize("name", sorted(CASES))
def test_first_calls_in_threads_give_what_one_thread_gives(name):
    if name.startswith(("codes", "decoder_", "hgp", "noise_model", "collect")):
        pytest.importorskip("shepherd.decoder")
    if name == "cirq_circuit":
        pytest.importorskip("cirq")
    assert not differences(name, ROUNDS)


# Runs in a new interpreter. One thread starts with sdim.stim_io. Where that asks for sdim.circuit before it is
# loaded, another thread loads sdim.circuit, and the first goes on when the other is done or waits for it.
ORDER = r'''
import sys, threading, time
import _frozen_importlib as boot
import sdim, numpy
find, asked, failed = boot._find_and_load, threading.Event(), []


def held(name, import_):
    if name == "sdim.circuit" and threading.current_thread() is first and not asked.is_set():
        asked.set()
        second.join(2)
    return find(name, import_)


def load(name):
    if name == "sdim.circuit":
        asked.wait()
    try:
        __import__(name)
    except BaseException as error:
        failed.append((name, repr(error)))


boot._find_and_load = held
first, second = (threading.Thread(target=load, args=(name,)) for name in ("sdim.stim_io", "sdim.circuit"))
second.start(), first.start()
first.join(), second.join()
assert asked.is_set()
assert not failed, failed
'''


def test_stim_io_and_circuit_load_in_two_threads():
    done = subprocess.run([sys.executable, "-P", "-c", ORDER], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("first", [
    "import sdim._ancilla as ancilla",
    "from sdim import _ancilla as ancilla",
    "import sdim._ancilla as ancilla; from sdim.stim_io import from_stim",
    "import sdim.circuit; import sdim._ancilla as ancilla",
    "import importlib, sdim.circuit; import sdim._ancilla as ancilla; importlib.reload(ancilla)",
])
def test_the_ancilla_module_loads_in_any_order(first):
    code = "\n".join([
        first,
        "import sys",
        "from sdim.stim_io import from_stim",
        "assert ancilla._circuit is sys.modules['sdim.circuit']",
        "text = 'H 0\\nMXX 0 1\\nMZZ 0 1\\n'",
        "joined = from_stim(text)",
        "joined += from_stim('H 2\\n' + text)",
        "print(joined)",
    ])
    done = subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    from sdim.stim_io import from_stim
    text = "H 0\nMXX 0 1\nMZZ 0 1\n"
    joined = from_stim(text)
    joined += from_stim("H 2\n" + text)
    assert done.stdout.strip() == str(joined).strip()


if __name__ == "__main__":
    for case in sys.argv[1:] or sorted(CASES):
        print("==", case, differences(case, ROUNDS) or "same", flush=True)
