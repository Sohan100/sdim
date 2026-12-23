# The phase space engine

Part of the [sdim documentation](../README.md).

At an odd dimension $q$ we can simulate a shot of a stabilizer circuit without a tableau. The shot keeps one point of a classical phase space, which is two integers mod $q$ for each qudit. A gate changes at most two of them, and a measurement reads one and draws its partner again. The records have exactly the law of the tableau simulation, with noise and resets included. [`PHASE_SPACE.md`](../sdim/tableau/PHASE_SPACE.md) has the theory, the map of every gate with sdim's phase conventions, and the proof.

## When sdim uses it

We only use the engine when you ask for it. The defaults of `Program` do not change. There are two options.

1. `sample_measurements(shots, method="phase_space")` returns the raw records of independent noisy shots.
2. `reference="phase_space"` in `sample_measurements`, `sample_detectors`, `iter_measurements` and `iter_detectors` makes the noiseless reference shot of the frame simulator with the engine. The frame shots themselves are the usual ones.

```python
from sdim import Circuit, Program

circuit = Circuit(2, 3)
circuit.add_gate("H", 0)
circuit.add_gate("CNOT", 0, 1)
circuit.add_gate("N1", 1, noise_channel="f", prob=0.1)
circuit.add_gate("M", [0, 1])
circuit.add_gate("DETECTOR", expr="rec[-1] - rec[-2]")

program = Program(circuit)
records = program.sample_measurements(1000, method="phase_space", dtype="auto")
detectors, observables = program.sample_detectors(1000, reference="phase_space")
```

## What it takes

The dimension must be odd and below $2^{31}$. It can be prime or composite, and at composite $q$ the `P` gate is the one of the `WeylTableau`, as in the other methods. We refuse every even dimension, since no such method is exact there.

The circuit can hold the Clifford gates `I`, `X`, `X_INV`, `Z`, `Z_INV`, `H`, `H_INV`, `P`, `P_INV`, `CNOT`, `CNOT_INV`, `CZ`, `CZ_INV`, `SWAP` and `MUL`, the measurements `M` and `M_X`, `RESET`, every form of the [noise gates](noise.md) `N1` and `N2`, and the annotations such as `DETECTOR`.

The engine does not take non-Clifford gates or `SPP`. `Program` also refuses Paulis controlled by a measurement record (`CNOT rec[-1] q`) on every route, this engine's included. [`sdim.magic`](t-gates.md) runs all of these circuits.

At prime $q$ a shot can start from any `ExtendedTableau` with `method="phase_space"`. At composite $q$ it must start from $\lvert 0 \dots 0 \rangle$. With `reference="phase_space"` the start must be a computational basis state, as for the frame simulator.

`measurement_results` and `stabilizer_tableau` hold the last shot of `method="phase_space"`, or the reference shot. When one of them is first read we run one shot on the tableau to get the generators and the flags of the random measurements.

The engine cannot repeat the seeded values of the tableau, because it never learns which measurements are random. So a seed gives other values than the default route, with the same law. Both `random.seed` and `np.random.seed` change the shots of `method="phase_space"`.

## How fast it is

We measured on one core of a cloud machine (Intel Xeon at 2.3 GHz, AVX-512, Python 3.13) with the C++ extension. The circuits are rotated surface code memories with $d$ rounds, and depolarizing noise with $p = 0.001$ where a row says noisy. All numbers in this section come from the following command.

```
taskset -c 1 python benchmarks/bench_phase_space.py
```

One noiseless shot, on the engine and on the tableau:

| $d$ | $q$ | engine | tableau |
|---:|---:|---:|---:|
| 11 | 3 | 30 µs | 3.2 ms |
| 11 | 65537 | 29 µs | 3.8 ms |
| 21 | 3 | 187 µs | 114 ms |
| 21 | 65537 | 185 µs | 170 ms |

Raw records of 1,024 noisy shots at $d = 11$ with `dtype="auto"`, in ns per shot. The frame column is the default `sample_measurements`.

| $q$ | engine | frame |
|---:|---:|---:|
| 3 | 905 | 8,155 |
| 5 | 5,314 | 13,162 |
| 65537 | 4,976 | 12,892 |
| 2147483629 | 4,977 | 12,620 |

The engine is fastest at $q = 3$, where it packs a shot into bits. From $q = 5$ to $q = 2147483629$ its cost does not grow with $q$. It is linear in the number of rounds: at $q = 3$ a noisy shot costs 81, 84 and 83 ns per round at 11, 44 and 176 rounds.

A later call of `Program` on an unchanged circuit at $d = 21$ and $q = 3$ takes 0.45 ms for one noiseless shot with `method="phase_space"`, and 134 ms by default.

## Paulis controlled by records

Such a Pauli only shifts the point, so the engine's kernels can run these circuits, and we test them against the tableau. No method of `Program` reaches this yet. We timed it on the surface codes above, with every ancilla reset by feedback and one feedback correction for each Z check.

```
taskset -c 1 python benchmarks/bench_phase_feedback.py
```

At $d = 11$ a noisy shot of raw records takes 2.5 µs at $q = 3$ and 5.6 to 6.1 µs from $q = 11$ to $q = 2147483629$. One shot of the tableau takes 20 to 22 ms. The tableau refuses these gates, so its column leaves them out, and a shot with them in would cost at least as much. For detectors `sdim.magic` is 10 to 20 times faster than the engine, and it remains the tool to use.

## References

The method is known theory, and we take it from the following papers.

1. D. Gross, "Hudson's theorem for finite-dimensional quantum systems", J. Math. Phys. 47, 122107 (2006), [arXiv:quant-ph/0602001](https://arxiv.org/abs/quant-ph/0602001). It gives the discrete Wigner function at odd dimensions and shows which pure states have a nonnegative one.
2. V. Veitch, C. Ferrie, D. Gross and J. Emerson, "Negative quasi-probability as a resource for quantum computation", New J. Phys. 14, 113011 (2012), [arXiv:1201.1256](https://arxiv.org/abs/1201.1256). It uses that function to simulate Clifford circuits efficiently at odd dimensions.
3. A. Mari and J. Eisert, "Positive Wigner functions render classical simulation of quantum computation efficient", Phys. Rev. Lett. 109, 230503 (2012), [arXiv:1208.3660](https://arxiv.org/abs/1208.3660).
4. H. Pashayan, J. J. Wallman and S. D. Bartlett, "Estimating outcome probabilities of quantum circuits using quasiprobabilities", Phys. Rev. Lett. 115, 070501 (2015), [arXiv:1503.07525](https://arxiv.org/abs/1503.07525). It samples circuits by following points of a quasiprobability representation.

[lagsim](https://github.com/shaupthh/lagsim) is another simulator that follows one sample of a stabilizer state at odd prime dimensions.
