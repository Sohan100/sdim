"""
The circuits of the non-Clifford comparison, as Stim circuit text.

Nothing here is a new circuit file. The cultivation and distillation circuits are the ones in
`tests/testdata/xtim/xdem`, with their licences in the NOTICE.md beside them. The rest is made
here: a surface-code memory with T gates in the middle round, random Clifford+T circuits, and
noisy memory circuits without T gates.
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
XDEM = ROOT / "tests" / "testdata" / "xtim" / "xdem"


def _file(name: str, p: float | None = None) -> str:
    text = (XDEM / f"{name}.stim").read_text()
    text = "\n".join(line for line in text.splitlines() if not line.strip().startswith("OUTPUT_QUBITS")) + "\n"
    if p is None:
        return text
    # The files are written at p = 0.001. Scale every noise argument.
    scale = p / 0.001

    def rescale(m):
        return f"{m[1]}({float(m[2]) * scale:.12g})"
    return re.sub(r"\b(DEPOLARIZE1|DEPOLARIZE2|X_ERROR|Z_ERROR)\(([^)]*)\)", rescale, text)


def memory(d: int, *, t_gates: int = 0, p: float = 0.001) -> str:
    """
    A rotated surface-code memory of d rounds. With `t_gates`, the middle round starts with T on
    that many data qubits, noise, and T_DAG on the same qubits, so every detector stays fixed.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location("sdim_compare_circuits", ROOT / "benchmarks/compare/circuits.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    text = module.to_stim_text(module.build(module.Spec("surface", d, noise="dep", p=p)))
    if not t_gates:
        return text
    lines = text.splitlines()
    head = "DEPOLARIZE1(%s) " % f"{p:g}" + " ".join(map(str, range(d * d)))
    starts = [i for i, line in enumerate(lines) if line == head]
    if len(starts) != d:
        raise RuntimeError(f"found {len(starts)} rounds in a memory of {d}")
    on = " ".join(map(str, range(t_gates)))
    lines[starts[d // 2] + 1:starts[d // 2] + 1] = [f"T {on}", f"DEPOLARIZE1({p:g}) {on}", f"T_DAG {on}"]
    return "\n".join(lines) + "\n"


def random_clifford_t(n: int, layers: int, t_gates: int, seed: int, *, p: float = 0.001,
                      mid_circuit: int = 0) -> str:
    """
    Layers of H, S and a matching of CX on n qubits with depolarizing noise, `t_gates` T gates
    spread over the layers, and every qubit measured at the end. Each measurement is a detector.
    `mid_circuit` of the layers also measure and reset one qubit.
    """
    rng = random.Random(seed)
    slots = [rng.randrange(layers) for _ in range(t_gates)]
    mids = set(rng.sample(range(layers), mid_circuit))
    out, records = ["R " + " ".join(map(str, range(n))), "H " + " ".join(map(str, range(n)))], 0
    for layer in range(layers):
        for q in range(n):
            gate = rng.choice(["H", "S", "I"])
            if gate != "I":
                out.append(f"{gate} {q}")
        order = list(range(n))
        rng.shuffle(order)
        for a, b in zip(order[::2], order[1::2]):
            out.append(f"CX {a} {b}")
            if p:
                out.append(f"DEPOLARIZE2({p:g}) {a} {b}")
        for slot in slots:
            if slot == layer:
                out.append(f"T {rng.randrange(n)}")
        if layer in mids:
            q = rng.randrange(n)
            out += [f"M {q}", f"R {q}", "DETECTOR rec[-1]"]
            records += 1
    out.append("M " + " ".join(map(str, range(n))))
    out += [f"DETECTOR rec[-{n - i}]" for i in range(n)]
    out.append("OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]")
    return "\n".join(out) + "\n"


def mirror_cnot_t(n: int, layers: int, t_gates: int, seed: int, *, p: float = 0.001) -> str:
    """
    A random circuit of CX, S and T on n qubits in |+>, with depolarizing noise, followed by its
    inverse, and every qubit measured in X. Its T rotations commute, and without noise every
    outcome is 0. Each measurement is a detector.
    """
    rng = random.Random(seed)
    slots = [rng.randrange(layers) for _ in range(t_gates)]
    forward = []
    for layer in range(layers):
        order = list(range(n))
        rng.shuffle(order)
        for a, b in zip(order[::2], order[1::2]):
            forward.append(("CX", f"{a} {b}"))
        forward += [("S", str(q)) for q in range(n) if rng.random() < 0.3]
        forward += [("T", str(rng.randrange(n))) for slot in slots if slot == layer]
    inverse = {"CX": "CX", "S": "S_DAG", "T": "T_DAG"}
    out = ["RX " + " ".join(map(str, range(n)))]
    for name, targets in forward + [(inverse[g], t) for g, t in reversed(forward)]:
        out.append(f"{name} {targets}")
        if name == "CX":
            out.append(f"DEPOLARIZE2({p:g}) {targets}")
    out.append("MX " + " ".join(map(str, range(n))))
    out += [f"DETECTOR rec[-{n - i}]" for i in range(n)]
    out.append("OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]")
    return "\n".join(out) + "\n"


# name -> (group, text maker). The group says what the circuit is for in the tables.
CIRCUITS = {
    "cultivation_d3": ("cultivation", lambda: _file("cultivation_d3_faithful")),
    "cultivation_d3_p0.0005": ("cultivation", lambda: _file("cultivation_d3_faithful", p=0.0005)),
    "cultivation_d5": ("cultivation", lambda: _file("cultivation_d5")),
    "cultivation_d5_p0.0005": ("cultivation", lambda: _file("cultivation_d5", p=0.0005)),
    "color5_cultivation": ("cultivation", lambda: _file("color5_cultivation")),
    "ch_cultivation": ("cultivation", lambda: _file("ch_cultivation")),
    "distillation_15_1_3": ("distillation", lambda: _file("distillation_15_1_3_gatenoise")),
    "memory_d3_t3": ("t in memory", lambda: memory(3, t_gates=3)),
    "memory_d5_t5": ("t in memory", lambda: memory(5, t_gates=5)),
    "random_n12_t8": ("random clifford+t", lambda: random_clifford_t(12, 20, 8, seed=1)),
    "random_n20_t12": ("random clifford+t", lambda: random_clifford_t(20, 30, 12, seed=2)),
    "mirror_n12_t8": ("random commuting t", lambda: mirror_cnot_t(12, 10, 8, seed=3)),
    "mirror_n20_t12": ("random commuting t", lambda: mirror_cnot_t(20, 15, 12, seed=4)),
    "surface_d5_no_t": ("no t", lambda: memory(5)),
    "surface_d11_no_t": ("no t", lambda: memory(11)),
    "cultivation_d3_no_t": ("no t", lambda: _file("cultivation_d3_rate")),
}
