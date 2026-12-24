# The active width of circuits with T gates

The active width is the number k of qudits whose state vector a simulator keeps, q^k amplitudes. It depends on the
order of the T gates and measurements. `sdim.magic` keeps no state vector for the circuits it accepts, so its width
is 0 on them, and no order can lower that. This page has the widths that an engine with a state vector would need.

The first five columns come from `python benchmarks/bench_magic_order.py`. "Written" is the circuit order, "search"
the best order found, "exact" the best of all orders and of all measurements that change no law. "At least" bounds
every order. Clifft 0.15.0 is given before and
after its own scheduling, Tsim 1.1.0 after its own. The circuits named `built` and `random` are made by
`benchmarks/magic_order_circuits.py`. Those named `random` at the end of a `built` name read the outputs in the X
basis, so an observable is random without noise and `sdim.magic` refuses it.

| circuit | T | written | search | exact | at least | Clifft, before / after | Tsim | `sdim.magic` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `cultivation_d3_faithful` | 15 | 4 | 4 | 4 | 4 | 4 / 4 | 4 | 0 |
| `cultivation_d5` | 91 | 10 | 6 | - | 4 | 10 / 6 | 6 | 0 |
| `color5_cultivation` | 72 | 10 | 5 | - | 4 | 10 / 5 | 5 | 0 |
| `built_cultivation_d3_fixed` | 16 | 4 | 4 | 4 | 4 | 4 / 4 | 4 | 0 |
| `built_cultivation_d5_fixed` | 54 | 10 | 5 | - | 4 | 10 / 6 | 6 | 0 |
| `built_cultivation_d7_fixed` | 128 | 19 | 7 | - | 4 | 19 / 8 | 8 | 0 |
| `built_cultivation_d3_random` | 15 | 4 | 4 | 4 | 4 | 4 / 4 | 4 | refused |
| `built_cultivation_d5_random` | 53 | 10 | 5 | - | 4 | 10 / 5 | 6 | refused |
| `built_cultivation_d7_random` | 127 | 19 | 7 | - | 4 | 19 / 7 | 8 | refused |
| `distillation_15_1_3_gatenoise` | 15 | 4 | 4 | 4 | 4 | 5 / 4 | 4 | 0 |
| `built_distillation_15_to_1_fixed` | 16 | 5 | 4 | 4 | 4 | 5 / 0 | 4 | 0 |
| `built_distillation_14_to_2_fixed` | 16 | 5 | 4 | 4 | 4 | 5 / 0 | 4 | 0 |
| `built_distillation_20_to_4_fixed` | 24 | 7 | 4 | - | 4 | 7 / 0 | 5 | 0 |
| `built_distillation_15_to_1_random` | 15 | 4 | 4 | 4 | 4 | 5 / 1 | 4 | refused |
| `built_distillation_14_to_2_random` | 14 | 4 | 4 | 4 | 4 | 5 / 1 | 4 | refused |
| `built_distillation_20_to_4_random` | 20 | 6 | 4 | 4 | 4 | 7 / 1 | 5 | refused |
| `code_switching_faithful_noobs` | 15 | 4 | 4 | 4 | 4 | 5 / 4 | 4 | 0 |
| `rm15rep` | 36 | 5 | 4 | - | 4 | 6 / 4 | 4 | 0 |
| `ex422_obs` | 8 | 3 | 2 | 2 | 2 | 3 / 1 | 1 | 0 |
| `random_n6_t12_m12_0` | 12 | 2 | 2 | 2 | 2 | 4 / 2 | 2 | refused |
| `random_n6_t12_m12_1` | 12 | 2 | 2 | 2 | 2 | 4 / 2 | 2 | refused |
| `random_n6_t12_m12_2` | 12 | 0 | 0 | 0 | 0 | 3 / 0 | 0 | refused |
| `random_n8_t24_m24_0` | 24 | 3 | 3 | 3 | 3 | 6 / 4 | 5 | refused |
| `random_n8_t24_m24_1` | 24 | 3 | 3 | 3 | 3 | 5 / 4 | 3 | refused |
| `random_n8_t24_m24_2` | 24 | 4 | 4 | 4 | 4 | 7 / 4 | 4 | refused |
| `random_n12_t40_m60_0` | 40 | 5 | 5 | 5 | 5 | 9 / 6 | 13 | refused |
| `random_n12_t40_m60_1` | 40 | 6 | 6 | 5 | 5 | 8 / 7 | 9 | refused |
| `random_n12_t40_m60_2` | 40 | 5 | 5 | 5 | 5 | 10 / 6 | 6 | refused |

- The search is for one order of the T gates as written. It merges no T gates and simplifies no phases. The other
  tools do both, and where they report less than "exact" they must have done more than change the order.
- The d = 7 circuit is built from the published protocol. It has 127 T gates and 74 qubits, one more of each when the
  observable is fixed. The file that others have timed has 127 and 80, so it's another circuit and its published
  widths, 19 in circuit order and 8 for Tsim, don't carry over by themselves. The numbers above were all measured on
  the circuit built here.
- Every single fault of the built cultivation circuits with a fixed observable is seen by a detector or harmless,
  1,252 faults at d = 3, 5,429 at d = 5 and 14,312 at d = 7. The logical state is right without noise.
- The search is Python and takes 30 s at d = 7. It isn't used when a circuit is compiled.
- An earlier version of this page had larger widths for the random circuits, up to 6 where it is 5 now. It left out
  the measurements that replace a known stabilizer. They leave the width as it is, and a later T gate may then need
  no new qudit.
- `ex422_obs` is a loss. "Exact" is 2 for rotations by any angles. Clifft also needs 2 when every T gate gets an angle
  of its own, and it needs 1 when the angles are equal. So it uses the equal angles, and it keeps all five outputs.
- A lower width is worth something only for circuits that `sdim.magic` refuses. `sdim/_magic_engine.py` has an engine
  for them that keeps the state, behind a private switch.
- That engine lets shots share a state while they are equal, and from then on it runs them one after the other. From the
  level where states stop repeating, 4 or 8 shots could run side by side in the lanes of the vector registers. Each shot
  would keep its own random numbers and the same order of operations, so the rows would stay the same.

## Times on the circuits that `sdim.magic` accepts

One pinned core of a 4-core x86 cloud machine, p = 0.001, all shots, median of three calls of 20,000 to 200,000 shots.

| circuit | tool | compile, ms | microseconds per shot |
|---|---|---:|---:|
| `built_cultivation_d5_fixed` | sdim | 6.0 | 0.259 |
| | Clifft | 30.5 | 1.055 |
| | Tsim | 115 | 0.362 |
| `built_cultivation_d7_fixed` | sdim | 15.8 | 1.50 |
| | Clifft | 139 | 5.12 |
| | Tsim | 354 | 7.07 |

- The d = 7 circuit has more than 128 detectors. Before the native walk took models of that size, sdim needed 2.80
  microseconds per shot there, and 19 s for the first call on a machine without a numba cache. The first 1,000
  shots now take 8 ms.
- At d = 7 sdim and Clifft agree in the rates of all 219 detectors and the observable and of all 24,090 pairs of
  them, at 1,200,000 shots each. The largest difference is 3.9 standard errors. In 8,000,000 shots each, sdim accepts
  1,473,304 and has 67 wrong ones among them, Clifft 1,474,440 and 56.
