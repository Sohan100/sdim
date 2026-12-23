"""
Code that the xtim snippets share. It has no probe of its own.

`XT` and `SD` are the first lines of the reference and sdim snippets. `STATE` defines
`state(circuit, qubits)`: the exact Pauli expectation values of the output register, computed from
the tool's `output_state` (stabilizers, Clifford Paulis and T rotations). Two tools may name one
state by different rotations, and the expectation values do not depend on that choice. `LAW` defines
`law(text)`: the exact distribution of the detector and observable bits of a DEM at q = 2.
"""

PROBES: list = []

XT = "import numpy as np\nimport xtim\n"
SD = "import numpy as np\nfrom sdim.stim_io import from_stim, to_stim\nimport sdim.magic as M\n"

STATE = r'''
import itertools

def pauli_matrix(factors, n):
    out = np.ones((1, 1))
    one = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
           "Z": np.diag([1, -1])}
    for k in range(n):
        out = np.kron(out, one[factors.get(k, "I")])
    return out

def state(circuit, qubits):
    s = output_state(circuit, list(qubits))
    if q != 2:
        return repr(s)
    n = len(qubits)
    at = {v: i for i, v in enumerate(qubits)}
    product = lambda text: pauli_matrix({at[int(f[1:])]: f[0] for f in text.split("*")}, n)
    one = np.eye(2 ** n)
    rho = one.astype(complex)
    for text, sign in list(s.pauli_stabilizers) + list(s.clifford_paulis):
        rho = rho @ (one + (-1 if MINUS(sign) else 1) * product(text)) / 2
    for text, sign in s.rotations:
        P = product(text)
        U = (one + P) / 2 + np.exp(1j * np.pi / 4 * sign) * (one - P) / 2
        rho = U @ rho @ U.conj().T
    rho = rho / np.trace(rho)
    out = {}
    for word in itertools.product("IXYZ", repeat=n):
        P = pauli_matrix({k: c for k, c in enumerate(word) if c != "I"}, n)
        value = round(float(np.real(np.sum(P * rho.T))), 6)
        if value:
            out["".join(word)] = value
    return out
'''
XT_STATE = XT + "from xtim import output_state\nMINUS = lambda v: v == -1\n" + STATE
SD_STATE = SD + "from sdim.magic import output_state\nMINUS = lambda v: v % 2 == 1\n" + STATE

LAW = r'''
import re

def law(text):
    dist = {(): 1.0}
    for line in str(text).splitlines():
        m = re.match(r"\s*error(?:\[.*?\])?\(([^)]*)\)\s*(.*)", line)
        if not m:
            continue
        p = float(m.group(1))
        flip = set()
        for target in m.group(2).split():
            if target != "^":
                flip ^= {target}
        new = {}
        for key, w in dist.items():
            other = tuple(sorted(set(key) ^ flip))
            new[key] = new.get(key, 0) + (1 - p) * w
            new[other] = new.get(other, 0) + p * w
        dist = new
    return sorted([list(k), round(v, 9)] for k, v in dist.items() if v > 1e-12)
'''

RAISED = r'''
def raised(f):
    try:
        f()
    except Exception as error:
        return type(error).__name__
    return "no error"
'''
