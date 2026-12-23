# The active width of circuits with T gates

The active width is the number k of qudits whose state vector a simulator keeps, q^k amplitudes. It depends on the
order of the T gates and measurements. `sdim.magic` keeps no state vector for the circuits it accepts, so its width
is 0 on them, and no order can lower that. This page has the widths that an engine with a state vector would need.

The first five columns come from `python benchmarks/bench_magic_order.py`. "Written" is the circuit order, "search"
the best order found, "exact" the best of all orders. "At least" bounds every order. Clifft 0.15.0 is given before and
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
| `rm15rep` | 36 | 5 | 4 | 4 | 4 | 6 / 4 | 4 | 0 |
| `ex422_obs` | 8 | 3 | 2 | 2 | 2 | 3 / 1 | 1 | 0 |
| `random_n6_t12_m12_0` | 12 | 3 | 3 | 2 | 2 | 4 / 2 | 2 | refused |
| `random_n6_t12_m12_1` | 12 | 3 | 3 | 2 | 2 | 4 / 2 | 2 | refused |
| `random_n6_t12_m12_2` | 12 | 1 | 1 | 1 | 1 | 3 / 0 | 0 | refused |
| `random_n8_t24_m24_0` | 24 | 3 | 3 | 3 | 3 | 6 / 4 | 5 | refused |
| `random_n8_t24_m24_1` | 24 | 4 | 3 | 3 | 3 | 5 / 4 | 3 | refused |
| `random_n8_t24_m24_2` | 24 | 5 | 5 | 5 | 5 | 7 / 4 | 4 | refused |
| `random_n12_t40_m60_0` | 40 | 6 | 6 | 6 | 6 | 9 / 6 | 13 | refused |
| `random_n12_t40_m60_1` | 40 | 7 | 6 | 6 | 6 | 8 / 7 | 9 | refused |
| `random_n12_t40_m60_2` | 40 | 6 | 6 | 6 | 6 | 10 / 6 | 6 | refused |

- The search is for one order of the T gates as written. It merges no T gates and simplifies no phases. The other
  tools do both, and where they report less than "exact" they must have done more than change the order.
- The d = 7 circuit is built from the published protocol. It isn't the file that others have timed, but it has the same
  widths, 19 in circuit order and 8 for Tsim.
- The search is Python and takes 30 s at d = 7. It isn't used when a circuit is compiled.
- A lower width is worth something only for circuits that `sdim.magic` refuses, and sdim has no engine for them.

## Times on the circuits that `sdim.magic` accepts

One pinned core of a 4-core x86 cloud machine, p = 0.001, all shots, median of three calls of 20,000 to 200,000 shots.

| circuit | tool | compile, ms | microseconds per shot |
|---|---|---:|---:|
| `built_cultivation_d5_fixed` | sdim | 4.4 | 0.192 |
| | Clifft | 22.8 | 0.779 |
| | Tsim | 103 | 0.349 |
| `built_cultivation_d7_fixed` | sdim | 14.1 | 2.83 |
| | Clifft | 126 | 5.19 |
| | Tsim | 373 | 7.75 |

- The d = 7 circuit has more than 128 detectors, so sdim used its numba walk there. Its first call took 19 s of
  numba compilation, which isn't in the table.
- At d = 7 sdim and Clifft agree in the rates of all 184 detectors and all 16,836 pairs of them, in two comparisons
  at 1,200,000 shots each. An earlier one at 500,000 shots had one pair at 6.0 standard errors. That pair was at
  0.6 and 0.9 in the later two.
