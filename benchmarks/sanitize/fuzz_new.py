"""Differential fuzz of the parts added in 2.1, for the sanitizer builds.

Usage: python -P fuzz_new.py <mode> <cases> <seed> [first]
  mode: text | model | magic | sparse | frame

  text    Stim circuit text, chp circuit files and error model text: written, read back, cut and
          broken. The exception type and message must match.
  model   error models held in flat arrays: edits of the mechanisms, copies, pickles, merges,
          line forms, sampling and fault counts, at 0, 1, 63, 64 and 65 detectors and observables.
  magic   small random circuits with T gates at q = 2, 3, 5 and 7: analysis, model, export,
          text of the export and sampling.
  sparse  the matching decoder of shepherd from sparse rows, against its dense rows.
  frame   the forward frame run (sdim._streams.EVENTS, which the mode sets) with random circuits.
          Circuits without operations are left out, see KNOWN below.

Each call prints one line: a digest of what it returned, or the type and message of its exception.
Run the same command with SDIM_NO_NATIVE=1 and compare the two outputs. They must be identical,
and under ASan and UBSan the native run must also give no report. Case i depends on the seed and on
i only, so `<mode> 1 <seed> <i>` repeats one case.
"""
import copy
import hashlib
import os
import pickle
import random
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# For the circuit generators of the tests. Appended, so that sdim comes from the installed wheel.
sys.path.append(os.path.dirname(os.path.dirname(HERE)))

from sdim import Circuit, Program, _streams  # noqa: E402
from sdim.dem import DetectorErrorModel, ErrorMechanism  # noqa: E402

if len(sys.argv) > 1 and sys.argv[1] == "frame":
    _streams.EVENTS = True

# KNOWN: an empty circuit in a new process crashes the forward frame run (frame_forward.cpp).
SHOTS = (0, 1, 2, 63, 64, 65, 127, 128, 129)
EDGE = (0, 1, 2, 63, 64, 65)
# The last prime that fits each integer type and the first that does not.
QS = (2, 3, 5, 7, 127, 131, 251, 257, 32749, 32771, 65521, 65537, 2147483629, 2147483647)
DTYPES = (np.int64, np.int32, np.uint32, np.int16, np.uint16, np.int8, np.uint8, np.uint64)


def feed(h, v, depth=0):
    if depth > 12:
        raise RuntimeError("too deep")
    if isinstance(v, np.ndarray):
        h.update(f"a{v.dtype.str}{v.shape}".encode())
        h.update(repr(v.tolist()).encode() if v.dtype == object else np.ascontiguousarray(v).tobytes())
    elif isinstance(v, (tuple, list)):
        h.update(f"s{len(v)}".encode())
        for x in v:
            feed(h, x, depth + 1)
    elif isinstance(v, dict):
        h.update(f"d{len(v)}".encode())
        for k, x in v.items():
            feed(h, k, depth + 1)
            feed(h, x, depth + 1)
    elif isinstance(v, (int, float, str, bytes, bool, type(None), np.generic)):
        h.update(f"{type(v).__name__}:{v!r};".encode("utf-8", "surrogatepass"))
    else:
        h.update(type(v).__name__.encode())
        fields = getattr(v, "__dict__", None) or {k: getattr(v, k) for k in getattr(v, "__slots__", ())}
        for k in sorted(fields):
            if not k.startswith("_"):
                h.update(k.encode())
                feed(h, fields[k], depth + 1)


def digest(value):
    h = hashlib.sha1()
    feed(h, value)
    return h.hexdigest()[:16]


def call(label, fn):
    """Prints the digest of fn() or its exception, and returns what fn returned (None after an exception)."""
    try:
        out = fn()
        line = digest(out)
    except Exception as e:  # noqa: BLE001 - the type and message are part of the result
        out, line = None, f"{type(e).__name__}: {str(e)!r}"
    print(f"{label} {line}", flush=True)
    return out


def circuit_state(c):
    return (c.num_qudits, c.dimension,
            [(o.name, o.qudit_index, o.target_index, sorted((k, repr(v)) for k, v in o.params.items()))
             for o in c.operations])


def model_state(m):
    def table(t):
        return None if t is None else (t.num_coords, t.coefficients.tolist(), t.probabilities.tobytes())

    return (type(m).__name__, m.dimension, m.num_detectors, m.num_observables, m.approximate, m.detector_labels,
            m.observable_labels,
            [(np.float64(x.probability).tobytes(), [list(g.items()) for g in x.generators], x.source, table(x.table))
             for x in m.mechanisms])


def shape(m):
    """A model's sizes. Unlike model_state, this leaves its flat arrays as they are."""
    return m.dimension, m.num_detectors, m.num_observables, m.approximate


# ------------------------------------------------------------------------------ circuits

def random_circuit(rng, q, n, ops=30, detectors=None):
    """Clifford gates, noise, measurements and resets, then `detectors` detector lines."""
    c = Circuit(n, q)
    records = 0
    for _ in range(ops):
        r = rng.random()
        a = rng.randrange(n)
        b = (a + rng.randrange(1, n)) % n if n > 1 else None
        if r < 0.25:
            c.add_gate(rng.choice(("H", "P", "X", "Z", "H_INV", "P_INV", "X_INV", "Z_INV")), a)
        elif r < 0.45 and b is not None:
            c.add_gate(rng.choice(("CNOT", "CNOT_INV", "CZ", "CZ_INV", "SWAP")), a, b)
        elif r < 0.55:
            c.add_gate("N1", a, prob=rng.choice((0.0, 0.01, 0.3, 0.999)), noise_channel=rng.choice("fpd"))
        elif r < 0.6 and b is not None:
            c.add_gate("N2", a, b, prob=rng.choice((0.01, 0.2)))
        elif r < 0.65:
            c.add_gate("N1", a, pauli_probs=rng.choice(({"X*": 0.05}, {"Z*": 0.1}, {"X*Z*": 0.02})))
        elif r < 0.85:
            c.add_gate(rng.choice(("M", "M", "M_X")), a)
            records += 1
        elif r < 0.92:
            c.add_gate("RESET", a)
        elif records:
            c.add_gate("DETECTOR", expr=expression(rng, q, records))
    c.add_gates("M", list(range(n)))
    records += n
    for _ in range(rng.randrange(4) if detectors is None else detectors):
        c.add_gate("DETECTOR", expr=expression(rng, q, records))
    for _ in range(rng.choice((0, 1, 2))):
        c.add_gate("LOGICAL_OBSERVABLE", expr=expression(rng, q, records))
    return c


def expression(rng, q, records):
    picks = rng.sample(range(1, records + 1), rng.randint(1, min(3, records)))
    return " + ".join(f"{rng.choice((1, 1, 2, q - 1))}*rec[-{p}]" for p in picks)


def sized_circuit(rng, q, detectors, observables):
    """A circuit with exactly this many detectors and observables, all deterministic without noise."""
    n = rng.choice((1, 2, 5))
    c = Circuit(n, q)
    for a in range(n):
        c.add_gate("N1", a, prob=rng.choice((0.01, 0.2)), noise_channel=rng.choice("fpd"))
    if n > 1:
        c.add_gate("N2", 0, 1, prob=0.05)
    c.add_gates("M", list(range(n)))
    for k in range(detectors + observables):
        expr = expression(rng, q, n)
        c.add_gate("DETECTOR" if k < detectors else "LOGICAL_OBSERVABLE", expr=expr)
    return c


# ------------------------------------------------------------------------------ text

PIECES = ["REPEAT 3 {", "}", "{", "(", ")", "!", "*", "rec[-1]", "rec[", "-1", "0.5", " ", "\n", "#", "X0", ",", "E",
          "CX", "\t", "1e9", "é", "\r", "\x00", "\u2028", "\U0001f600", "nan", "inf", "=", "|", "D0", "L64", "^",
          "[", "]", "T0", ":", "ERROR", "TABLE", "DETECTORS", "DIMENSION", "2147483647", "4294967296",
          "9223372036854775808", "1" * 40, '"', "'", "\\", ";", "+", "rec[-0]", "%"]


def damage(rng, text):
    text = list(text)
    kind = rng.randrange(5)
    if kind == 0:
        return "".join(text[:rng.randrange(len(text) + 1)])        # cut off
    if kind == 1:
        return "".join(text[rng.randrange(len(text) + 1):])        # cut at the front
    for _ in range(rng.randrange(1, 5)):
        at = rng.randrange(len(text) + 1)
        text[at:at + rng.randrange(3)] = rng.choice(PIECES)
    return "".join(text)


def heavy(text):
    """A text whose counts would run or allocate without end in the Python reader."""
    import re
    return any(int(x) > 10 ** 4 for x in re.findall(r"(?:REPEAT|DETECTORS|OBSERVABLES)\s+(\d+)", text)) \
        or any(int(x) > 10 ** 4 for x in re.findall(r"(?:OBSERVABLE_INCLUDE\(|\bL)(\d+)", text))


def text_case(rng, tag, tmp):
    from sdim import stim_io
    from sdim.circuit_io import read_circuit, write_circuit
    from tests.test_native_stim_read import EVERYTHING, _random_text

    def read_stim(text, d):
        circuit, info = stim_io.from_stim(text, d, return_info=True)
        return circuit_state(circuit), (info.coordinates if hasattr(info, "coordinates") else None), info

    # Stim text: as generated, then broken.
    d = rng.choice((2, 2, 3, 5, 65537, 2147483629))
    base = rng.choice((EVERYTHING if d == 2 else "M 0\n", _random_text(rng, 2 if d == 2 else d), "", "\n", "#"))
    texts = [base] + [damage(rng, base) for _ in range(8)]
    for k, text in enumerate(texts):
        if not heavy(text):
            call(f"{tag} stim q={d} {k}", lambda: read_stim(text, d))
    call(f"{tag} stim-write", lambda: stim_io.to_stim(stim_io.from_stim(base, d)))

    # Written circuits of every dimension, in both formats.
    q = rng.choice(QS)
    c = random_circuit(rng, q, rng.choice((1, 2, 5, 64, 65)), ops=rng.choice((0, 1, 20)))
    if q == 2:
        out = call(f"{tag} to_stim", lambda: stim_io.to_stim(c))
        if out:
            call(f"{tag} to_stim-read", lambda: read_stim(out, 2))

    def written():
        write_circuit(c, "c.chp", comment=rng.choice(("", "a\nb", "é")), directory=tmp)
        with open(os.path.join(tmp, "c.chp"), "rb") as f:
            return f.read()

    data = call(f"{tag} chp-write q={q}", written)
    if data is not None:
        text = data.decode("utf-8")
        for k, t in enumerate([text] + [damage(rng, text) for _ in range(6)]):
            path = os.path.join(tmp, "r.chp")
            with open(path, "wb") as f:
                f.write(t.encode("utf-8", "surrogatepass"))
            call(f"{tag} chp-read {k}", lambda: circuit_state(read_circuit(path)))

    # Error model text.
    q = rng.choice(QS)
    nd, no = rng.choice(EDGE), rng.choice(EDGE)
    model = call_quietly(f"{tag} dem q={q} nd={nd} no={no}",
                         lambda: DetectorErrorModel.from_circuit(sized_circuit(rng, q, nd, no),
                                                                 check_dimension_prime=False), shape)
    if model is None:
        return
    text = call(f"{tag} dem-str", lambda: str(model))
    hand = DetectorErrorModel(q)
    hand.num_detectors, hand.num_observables = 65, 1
    hand.mechanisms = [ErrorMechanism(rng.random() / 2, [{rng.randrange(66): rng.randrange(1, q)}],
                                      rng.choice(("", "a", "é # b", "\U0001f600", "x\ny", "\udc80", "z" * 300)))
                       for _ in range(rng.randrange(4))]
    call(f"{tag} dem-str-hand", lambda: str(hand))
    # The file has the header that str(model) lacks.
    def file_text():
        model.write_to_file(os.path.join(tmp, "m.dem"), comment=rng.choice(("", "c", "é\n#")))
        with open(os.path.join(tmp, "m.dem"), "rb") as f:
            return f.read().decode("utf-8")

    text = call_quietly(f"{tag} dem-file", file_text, lambda t: t)
    if text is None:
        return
    for k, t in enumerate([text] + [damage(rng, text) for _ in range(10)]):
        if heavy(t):
            continue
        path = os.path.join(tmp, "m.dem")
        with open(path, "wb") as f:
            f.write(t.encode("utf-8", "surrogatepass"))
        call(f"{tag} dem-read {k}",
             lambda: model_state(DetectorErrorModel.read_from_file(path, check_dimension_prime=False)))


# ------------------------------------------------------------------------------ models in flat arrays

def model_case(rng, tag, tmp):
    q = rng.choice(QS)
    nd, no = rng.choice(EDGE), rng.choice(EDGE)
    merge = rng.random() < 0.7
    seed = rng.randrange(1 << 30)
    if rng.random() < 0.6:
        circuit = sized_circuit(rng, q, nd, no)
    else:
        circuit = random_circuit(rng, q, rng.choice((1, 2, 5)), ops=rng.choice((0, 3, 30)))
    tag = f"{tag} q={q} nd={nd} no={no} merge={int(merge)}"
    model = call_quietly(f"{tag} build",
                         lambda: DetectorErrorModel.from_circuit(circuit, merge=merge, check_dimension_prime=False),
                         shape)
    if model is None:
        return
    models = [model]

    def pick():
        return rng.choice(models)

    def keep(m):
        if m is not None:
            models.append(m)
            del models[:-6]
        return m

    def edit(m, how):
        ms = m.mechanisms
        if how == "append":
            ms.append(ErrorMechanism(rng.random() / 3, [{rng.randrange(m.num_detectors + m.num_observables + 1):
                                                         rng.randrange(1, q)}], "added"))
        elif how == "empty":
            ms.append(ErrorMechanism(0.1, [{}], ""))
        elif how == "double" and ms:
            ms.append(ms[rng.randrange(len(ms))])
        elif how == "del" and ms:
            del ms[rng.randrange(len(ms))]
        elif how == "clear":
            ms.clear()
        elif how == "probability" and ms:
            ms[rng.randrange(len(ms))].probability = rng.choice((0.0, 0.5, 1.0, 1e-300, 1.5, -0.1, float("nan")))
        elif how == "entry" and ms:
            g = ms[rng.randrange(len(ms))].generators
            if g:
                g[0][rng.choice((0, 1, 63, 64, 65, -1, 2 ** 31, 2 ** 63))] = rng.choice((0, 1, q - 1, q, -1, 2 ** 64))
        elif how == "assign":
            m.mechanisms = list(ms)
        elif how == "counts":
            m.num_detectors = rng.choice(EDGE + (-1,))
        return model_state(m)

    def merged(m):
        m.merge_lines()
        return shape(m), str(m)

    def pickled(m):
        return keep(pickle.loads(pickle.dumps(m, rng.randrange(2, pickle.HIGHEST_PROTOCOL + 1))))

    def sample(m):
        shots = rng.choice(SHOTS)
        bp = q == 2 and rng.random() < 0.5
        return m.sample(shots, seed=seed, bit_packed=bp, fast=rng.random() < 0.3)

    def compiled(m):
        dtype = rng.choice(DTYPES)
        s = m.compile_sampler(seed=seed, dtype=dtype)
        shots = rng.choice(SHOTS)
        mask = None
        if m.num_detectors and rng.random() < 0.4:
            mask = np.zeros(m.num_detectors, dtype=bool)
            mask[rng.randrange(m.num_detectors)] = True
        k = rng.randrange(4)
        out = [s.sample(shots, postselect=mask), s.sample_sparse(shots, postselect=mask)]
        fired = s.sample(shots, True)
        out += [fired, s.apply_fired(fired[2]), s.sample_with_fault_count(k, shots)]
        return out

    ops = {
        "state": lambda m: model_state(m),
        "len": lambda m: len(m.mechanisms),
        "str": lambda m: str(m),
        "repr": lambda m: repr(m),
        "copy": lambda m: shape(keep(copy.copy(m))),
        "deepcopy": lambda m: shape(keep(copy.deepcopy(m))),
        "pickle": lambda m: shape(pickled(m)),
        "merge": merged,
        "equal": lambda m: (m == pick(), m != pick()),
        "to_lines": lambda m: model_state(keep(m.to_lines(2000, approximate=rng.random() < 0.3))),
        "generator_lines": lambda m: (lambda g: (keep(g), model_state(g), g.line_mechanism))(
            m.to_generator_lines(approximate=rng.random() < 0.3)),
        "sample": sample,
        "compiled": compiled,
        "fault_counts": lambda m: m.fault_count_distribution(kmax=rng.randrange(4)),
        "write_read": lambda m: (m.write_to_file(os.path.join(tmp, "w.dem")), shape(keep(
            DetectorErrorModel.read_from_file(os.path.join(tmp, "w.dem"), check_dimension_prime=False))))[1],
    }
    for how in ("append", "empty", "double", "del", "clear", "probability", "entry", "assign", "counts"):
        ops[f"edit-{how}"] = lambda m, how=how: edit(m, how)
    names = list(ops)
    for step in range(rng.randrange(2, 16)):
        name = rng.choice(names)
        m = pick()
        if name in ("to_lines", "generator_lines") and q > 300:
            continue                                        # q + 1 lines of each plane
        call(f"{tag} {step} {name}", lambda: ops[name](m))
    # Every mechanism of every model last, since reading them turns the flat arrays into a list.
    for k, m in enumerate(models):
        call(f"{tag} final {k}", lambda: model_state(m))


# ------------------------------------------------------------------------------ T gates

def t_circuit(rng, d):
    """A small circuit with T gates. About half have only deterministic detectors, which the sampler needs."""
    n = rng.choice((1, 2, 3, 4))
    c = Circuit(n, d)
    if rng.random() < 0.5:
        # Blocks that keep every Z measurement deterministic, with noise inside.
        records = 0
        for _ in range(rng.randrange(1, 8)):
            a = rng.randrange(n)
            b = (a + 1) % n
            kind = rng.randrange(4)
            if kind == 0:
                c.add_gate("H", a)
                c.add_gate("T", a)
                c.add_gate("N1", a, prob=0.1, noise_channel=rng.choice("fpd"))
                c.add_gate("T_INV", a)
                c.add_gate("H_INV", a)
            elif kind == 1:
                c.add_gate("T", a)
                c.add_gate("N1", a, prob=0.2, noise_channel=rng.choice("fpd"))
            elif kind == 2 and n > 1:
                c.add_gate("CNOT", a, b)
                c.add_gate("N2", a, b, prob=0.1)
                c.add_gate("T", b)
                c.add_gate("T_INV", b)
            else:
                c.add_gate("M", a)
                c.add_gate("M", a)
                records += 2
                c.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")
        c.add_gates("M", list(range(n)))
        records += n
        for _ in range(rng.randrange(3)):
            c.add_gate("LOGICAL_OBSERVABLE", expr=expression(rng, d, records))
        return c
    records = 0
    for _ in range(rng.randrange(0, 25)):
        r = rng.random()
        a = rng.randrange(n)
        b = (a + rng.randrange(1, n)) % n if n > 1 else None
        if r < 0.25:
            c.add_gate(rng.choice(("H", "H_INV", "P", "P_INV", "X", "Z")), a)
        elif r < 0.5:
            c.add_gate(rng.choice(("T", "T_INV")), a)
        elif r < 0.65 and b is not None:
            c.add_gate(rng.choice(("CNOT", "CNOT_INV", "CZ", "SWAP")), a, b)
        elif r < 0.75:
            c.add_gate("N1", a, prob=rng.choice((0.0, 0.05, 0.5)), noise_channel=rng.choice("fpd"))
        elif r < 0.85:
            c.add_gate(rng.choice(("M", "M_X")), a)
            records += 1
        elif r < 0.9:
            c.add_gate("RESET", a)
        elif records:
            c.add_gate("DETECTOR", expr=expression(rng, d, records))
    c.add_gates("M", list(range(n)))
    records += n
    for _ in range(rng.randrange(3)):
        c.add_gate("DETECTOR", expr=expression(rng, d, records))
    if rng.random() < 0.5:
        c.add_gate("LOGICAL_OBSERVABLE", expr=expression(rng, d, records))
    return c


def magic_case(rng, tag, tmp):
    from sdim import magic
    from sdim.stim_io import from_stim
    from tests.test_magic_model import noisy_memory
    from tests.test_magic_native_compile import random_qubit_text

    d = rng.choice((2, 3, 5, 7))
    seed = rng.randrange(1 << 30)
    r = rng.random()
    if d == 2 and r < 0.4:
        circuit = from_stim(random_qubit_text(np.random.default_rng(seed)))
    elif d > 2 and r < 0.15:
        circuit = noisy_memory(d, rng.choice((2, 3)), rng.choice((1, 2)))
    else:
        circuit = t_circuit(rng, d)
    tag = f"{tag} d={d}"
    merge = rng.random() < 0.7

    def analysed():
        a = magic.analyze(circuit, compress=rng.random() < 0.5)
        return [a.num_axes, a.num_targets, a.num_gauge_columns, a.axis_weight]

    call(f"{tag} analyze", analysed)
    model = call_quietly(f"{tag} model", lambda: magic.model(circuit, merge=merge),
                         lambda m: [m.num_mechanisms, [m.source(k) for k in range(m.num_mechanisms)]])
    if model is not None:
        dem = call_quietly(f"{tag} to_dem", model.to_dem, lambda e: str(e))
        if dem is not None:
            text = str(dem)
            for k, t in enumerate([text] + [damage(rng, text) for _ in range(5)]):
                if not heavy(t):
                    call(f"{tag} from_text {k}", lambda: str(magic.MagicDetectorErrorModel.from_text(t)))

    def sampled():
        dtype = rng.choice(("auto", np.int64, np.uint8))
        s = magic.compile_sampler(circuit, seed=seed, merge=merge, dtype=dtype)
        out = [s.sample(rng.choice(SHOTS)) for _ in range(3)]
        if s.num_detectors:
            mask = np.zeros(s.num_detectors, dtype=bool)
            mask[rng.randrange(s.num_detectors)] = True
            out += [s.sample(rng.choice(SHOTS), postselect=mask),
                    s.sample(65, postselect=np.ones(s.num_detectors, dtype=bool))]
        out.append(s.sample(rng.choice(SHOTS), return_fired=True))
        return out

    call(f"{tag} sample", sampled)


def call_quietly(label, make, view):
    """As call, but returns the object and prints the digest of view(object)."""
    made = []

    def run():
        made.append(make())
        return view(made[0])

    call(label, run)
    return made[0] if made else None


# ------------------------------------------------------------------------------ the decoder from sparse rows

def sparse_case(rng, tag, tmp):
    from sdim.dem import SparseDetectors
    from shepherd.decoder import Decoder

    nd = rng.choice(EDGE + (127, 128, 129, 200))
    no = rng.choice(EDGE)
    q = 2 if rng.random() < 0.8 else rng.choice((3, 5))
    model = DetectorErrorModel(q)
    model.num_detectors, model.num_observables = nd, no
    mechanisms = []

    def graphlike(detectors):
        target = {int(k): rng.randrange(1, q) for k in detectors}
        if no and rng.random() < 0.6:
            for o in rng.sample(range(no), min(no, rng.choice((1, 1, 2, no)))):
                target[nd + o] = rng.randrange(1, q)
        return target

    # A chain with boundaries, then random edges. Some detectors can stay without an edge.
    chain = rng.random() < 0.8
    for i in range(nd + 1 if chain and nd else 0):
        ends = [k for k in (i - 1, i) if 0 <= k < nd]
        mechanisms.append(ErrorMechanism(rng.choice((0.001, 0.01, 0.1)), [graphlike(ends)], f"c{i}"))
    for i in range(rng.randrange(0, 2 * nd + 2) if nd else 0):
        ends = rng.sample(range(nd), rng.choice((1, 2, 2, 2)) if nd > 1 else 1)
        mechanisms.append(ErrorMechanism(rng.choice((0.001, 0.05, 0.3)), [graphlike(ends)], f"r{i}"))
    model.mechanisms = mechanisms
    tag = f"{tag} q={q} nd={nd} no={no} m={len(mechanisms)}"
    name = "pymatching"
    decoder = call_quietly(f"{tag} compile", lambda: Decoder.create(name).compile_decoder_for_dem(model),
                           lambda x: type(x).__name__)
    if decoder is None:
        return
    # Small calls would never pay for the tables of the certified decoding, so it is forced here.
    # Its C++ (decode_match_sparse) takes at most 64 observables.
    certified = []

    def certifies(remaining=0, first=False, few=False):
        if not certified:
            if decoder.fast or not decoder._batch:
                return False
            type(decoder)._certifies(decoder, 10 ** 9, True)
            certified.append(bool(decoder._certified))
        return bool(decoder._certified)

    decoder._worth_building = lambda *a: True
    decoder._certifies = certifies
    for batch in range(rng.randrange(1, 4)):
        shots = rng.choice(SHOTS + (600,))
        density = rng.choice((0.0, 0.01, 0.05, 0.3, 1.0))
        g = np.random.default_rng(rng.randrange(1 << 30))
        rows = (g.random((shots, nd)) < density) * g.integers(1, q, (shots, nd))
        shot, index = np.nonzero(rows)
        ptr = np.zeros(shots + 1, dtype=np.int64)
        np.add.at(ptr, shot + 1, 1)
        np.cumsum(ptr, out=ptr)
        values = rows[shot, index]
        sparse = call(f"{tag} b{batch} sparse shots={shots} p={density}",
                      lambda: decoder.decode_shots_sparse(ptr, index, values))
        dense = call(f"{tag} b{batch} dense", lambda: decoder.decode_shots(rows.astype(np.int64)))
        if sparse is not None and dense is not None and not np.array_equal(sparse, dense):
            # Ties between equal corrections could differ, so this is printed for a look, not asserted.
            print(f"{tag} b{batch} NOTE sparse and dense differ in {int((sparse != dense).any(1).sum())} shots",
                  flush=True)
        # Rows that have to be refused.
        bad = [a.copy() for a in (ptr, index, values)]
        which = rng.randrange(3)
        if len(bad[which]):
            bad[which][rng.randrange(len(bad[which]))] = rng.choice((-1, nd, nd + 1, 2 ** 62, 0))
        call(f"{tag} b{batch} bad", lambda: decoder.decode_shots_sparse(*bad))
    print(f"{tag} certified={certified}", file=sys.stderr, flush=True)
    call(f"{tag} sampler", lambda: decoder.decode_shots_sparse(
        *model.compile_sampler(seed=1).sample_sparse(65)[0]) if nd else SparseDetectors)


# ------------------------------------------------------------------------------ the forward frame run

def frame_case(rng, tag, tmp):
    q = rng.choice(QS)
    n = rng.choice((1, 2, 3, 5, 31, 63, 64, 65, 128, 129))
    if rng.random() < 0.25:
        nd, no = rng.choice(EDGE), rng.choice(EDGE)
        c = sized_circuit(rng, q, nd, no)
    else:
        c = random_circuit(rng, q, n, ops=rng.choice((0, 1, 5, 40, 300)),
                           detectors=rng.choice((None, 0, 1, 63, 64, 65)))
    tag = f"{tag} q={q} n={c.num_qudits} gates={len(c.operations)}"
    if not c.operations:
        return
    seed = rng.randrange(1 << 30)
    p = Program(c)

    def seeded(s, fn):
        def run():
            random.seed(s)
            np.random.seed(s)
            return fn()
        return run

    for step in range(rng.randrange(2, 6)):
        shots = rng.choice(SHOTS + (513, 2000, 5000 if n <= 5 else 600))
        bp = rng.random() < (0.5 if q == 2 else 0.1)
        dtype = rng.choice(DTYPES)
        chunk = rng.choice((None, 1, 7, 63, 64, 65, 1000))
        if chunk is not None and shots > 100 * chunk:
            chunk = 1000
        kind = rng.choice(("det", "det", "det", "iter", "meas"))
        label = f"{tag} {step} {kind} shots={shots} bp={int(bp)} dt={np.dtype(dtype).name} ch={chunk}"
        if kind == "det":
            fn = lambda: p.sample_detectors(shots, chunk_size=chunk, dtype=dtype, bit_packed=bp)
        elif kind == "iter":
            fn = lambda: list(p.iter_detectors(shots, chunk_size=chunk or 100, dtype=dtype, bit_packed=bp))
        else:
            fn = lambda: p.sample_measurements(min(shots, 129), chunk_size=chunk, bit_packed=bp)
        call(label, seeded(seed + step, fn))
        if rng.random() < 0.2:
            c.add_gate(rng.choice(("H", "X", "M")), rng.randrange(c.num_qudits))
            print(f"{tag} {step} add_gate", flush=True)


MODES = {"text": text_case, "model": model_case, "magic": magic_case, "sparse": sparse_case, "frame": frame_case}


def main():
    mode, cases, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    run = MODES[mode]
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(first, first + cases):
            rng = random.Random(f"{mode} {seed} {i}")
            random.seed(i)
            np.random.seed(i)
            print(f"case {i}", flush=True)
            # The temporary directory's name differs between runs and can stand in a message.
            call_case(run, rng, f"case {i}", tmp)


def call_case(run, rng, tag, tmp):
    os.chdir(tmp)
    run(rng, tag, ".")


if __name__ == "__main__":
    main()
