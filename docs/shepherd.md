# shepherd: more topics

Part of the [sdim documentation](../README.md), which covers installing shepherd, running a threshold study and writing your own.

## What the logical error rate means
The `"ler"` experiment is a **Z-basis memory**. The data starts in the product state `|0...0>` with no encoding circuit, Z checks are measured for the given number of rounds, and the data is read out in the Z basis. A shot fails if the predicted shift of *any* of the k Z logicals is wrong. So:

- Only logical shift (X-type) errors are counted. Label results "Z-basis memory".
- `experiment_params={"basis": "X"}` builds the **X-basis memory** instead, which counts logical phase (Z-type) errors. The data is prepared in `|+...+>` (`H` on each qudit), each round measures the X checks (H_X) with an ancilla prepared by `H`, SUM gates from the ancilla to the data, and `H_INV` before its `M`, and the data is read out in the X basis (`H` then `M`). The observables are a basis of the X logicals, the rows of `CSSCode.logical_x_rref()`, which span the same classes as L_X. The circuit is the Hadamard conjugate of the Z-basis memory of the code with H_X and H_Z exchanged: with any model whose channels the Hadamard maps to the conjugate model (depolarizing to depolarizing, a Z bias to an X bias), the two give the same detector error model, provided the model leaves `H` and `H_INV` noiseless (every built-in model but `standard`) or charges them alike. Under the X basis, a model that lists `H` and not `H_INV` gives `H_INV` the rule of `H`, so `standard` charges both. A shift on I does nothing to the X-basis memory, so `code_capacity` and `phenomenological` would leave its data noiseless: the X basis refuses a `"flip"` channel on I with a `ValueError`. `z_memory_circuit(code, p=..., basis="X")` puts a phase on I instead. Task metadata records the basis, `"Z"` as before for the default, so default task ids are unchanged. Any other basis raises a `ValueError`.
- Starting from `|0...0>` instead of an encoded `|0-bar>` is exact here, because only Z-type quantities are measured. This is the standard memory-experiment convention; the argument and references are in the docstring of [`benchmarking/ler.py`](https://github.com/events555/sdim/blob/main/shepherd/src/shepherd/benchmarking/ler.py).
- For k > 1 the rate is per shot ("any logical wrong") and tends to 1 - 1/q^k at high p.
- A check coefficient other than 1 or -1 needs more than one gate. With `experiment_params={"coefficient_layout": "repeat"}`, the default, a coefficient with representative s in (-q/2, q/2] is |s| SUM or SUM_INV gates, and a code with |s| above 256 is refused with a `ValueError` (every q below 512 builds). `"multiply"` puts one SUM between a `MUL` by the coefficient and a `MUL` by its inverse on the data qudit (the inverse first in the X-basis memory), so the gate count does not depend on q. The built-in families have only 1 and -1 in H_Z and get the same circuit from both. For other codes the two are different circuits under circuit-level noise: `"multiply"` has one two-qudit gate per coefficient, and its `MUL` gates are charged as single-qudit Cliffords. `NoiseModel.mul_rule` picks the rule: the model's own `MUL` entry, else the first of `H`, `P`, `X` and `Z` it lists, else `I` when the model puts noise on a two-qudit gate. So `circuit_level` and `standard` put depolarizing noise after each `MUL`, and `code_capacity` and `phenomenological`, whose gates are perfect, leave it noiseless. The charged model has its own fingerprint, so `"multiply"` tasks get their own ids and the default layout keeps its ids. Task metadata records `coefficient_layout` only when it is `"multiply"`.

## Sizes of codes and decoders
- The checks of a `CSSCode` are kept sparse (`H_X_sparse`, `H_Z_sparse`, see `gf_q_sparse.py`) and the logical operators come from sparse elimination, so a distance 51 surface code takes milliseconds.
- `pymatching_keppens` takes up to 2**20 matching nodes and 2**21 edges before merging.

## Per-Pauli and biased noise
A gate entry with `"channel": "pauli"` gives a per-Pauli channel in `"pauli_probs"`, which reaches sdim's `N1` or `N2` as its `pauli_probs` (see [Noise gates](noise.md)). The keys are written as sdim's circuit files write them, Paulis such as `"X2Z"` and `"Z,Z"` or classes such as `"Z*"` and `"Z*,Z*"`:

```json
"I":    {"channel": "pauli", "when": "after",
         "pauli_probs": {"Z*": 0.001, "X*": 3e-05, "X*Z*": 2e-05}},
"CNOT": {"channel": "pauli", "when": "after", "two_qudit_channel": true,
         "pauli_probs": {"I,Z*": 0.001, "Z*,I": 0.001, "Z*,Z*": 0.001}}
```

The model checks the keys against its dimension, and every gate given an equal table shares one stored dict. A table of class keys compiles to exact independent mechanisms when its split has no negative rate, so decoders read it exactly at any q. A table of Pauli keys compiles to a table mechanism, which decoders read to first order (`approximate_tables`).

`NoiseModel.biased_circuit_level(q, p, bias, axis="Z")` is `circuit_level` with Z-biased noise on I and SUM, built from class keys, so one call works at every q. Each channel applies a Pauli with probability p: a depolarizing part of p / bias and a Z part of p (1 - 1/bias) spread uniformly over the Paulis that are powers of Z only (`Z*` on one qudit, `Z*,I`, `I,Z*` and `Z*,Z*` on two). bias divides the probability outside the Z classes, so bias = 1 is `circuit_level` and the ratio of the Z classes to the rest is about bias - 1 at large q. A per-Pauli bias would not work at large q: the Z-only Paulis are about 1/q of the one-qudit Paulis and 1/q**2 of the two-qudit Paulis, so at q = 1000003 a channel with every Z-only Pauli 1000 times as likely as every other Pauli is still nearly depolarizing. The model refuses a bias below 1, a p at which a part is fully mixing, and a table whose rounded weights sdim's split refuses, which happens only within rounding of those limits. So `DetectorErrorModel.from_circuit` compiles the I and SUM channels of every model it builds. The shift before M and after RESET is `circuit_level`'s, which `from_circuit` refuses above 1 - 1/q, as it does for `circuit_level`. `axis="X"` puts the biased part on the X classes instead (`X*`; `X*,I`, `I,X*` and `X*,X*`) with the same weights. The `"ler"` memory is a Z-basis memory that counts shift errors, which Z errors never cause, so it sees an X bias and not a Z bias. The `surface_biased` study therefore runs `axis="X"` at bias 100. At q = 3 its crossings sit near p = 0.0065 to 0.007, and at the same p its logical error rate is higher than `circuit_level`'s, since nearly all of its gate noise is a shift. The `surface_biased_z_xmem` study runs the Z bias (`axis="Z"`) on the X-basis memory, which sees phase errors. It is the Hadamard conjugate of `surface_biased`, and the surface code is its own X/Z swap up to a relabeling of qudits, so the two studies run the same circuit up to a relabeling of qudits and detectors. A Z bias spares the Z-basis memory: on a small surface code at bias 100, the Z-basis memory fails far less often than the X-basis memory.

## Decoders at large q
`union_find` and `pymatching` read independent line mechanisms, and take an `edges` setting that says where those come from:

- `"lines"`: `dem.to_lines()`. Exact, with (q^k - 1)/(q - 1) lines for a mechanism with k generators, so it cannot be built at large q.
- `"generators"`: `dem.to_generator_lines()`, one line per basis vector of each mechanism. Its size does not depend on q. It is an approximation for mechanisms of rank 2 or more.
- `"auto"` (the default): for `union_find`, `"generators"` for every model at every q. For `pymatching`, decided per mechanism: `"lines"` when no single subgroup mechanism makes more than 8 lines, and `"generators"` otherwise. This depends on q and on the ranks the noise model produces, not on the size of the code, so a distance sweep at fixed q uses one edge model from end to end. Rank 2 at q up to 7 stays on `"lines"`, and rank 2 at q = 11 or rank 3 at q = 3 uses `"generators"`.

A model with table mechanisms (gates with Pauli keys in `pauli_probs`, or an `N2` with `prob_dist`, but not gates with class keys) is read through `to_lines(approximate=True)` or `to_generator_lines(approximate=True)` under every setting, and by `pymatching_keppens` too: each table becomes first-order lines, at most one per row, the same under both settings, and tables do not count for the `"auto"` of `pymatching`. The compiled decoder then has `approximate_tables = True`, and the task's results rows have `"approximate_tables": true` in `decoder_settings`. A model without tables decodes as before and its rows have no such key.

`"lines"` is never picked for `union_find` unless it is set explicitly, as in `QuditUnionFindDecoder(edges="lines")`. The reason is the following measurement. For union-find the generators span the same syndromes as the lines, so cluster validity over the whole model loses nothing. Clusters grow along basis vectors only, and a fault along a combination of two basis vectors costs two edges in the solution where it cost one. That would suggest lines decode better, but they do not. Measured at p = 0.006 on eight seeds of 40,000 shots, the same shots for both (d = 7 and 9, q = 3, 5, 7), `union_find` made 2.1 to 5.3 times fewer errors with generators than with lines, fewer on every seed, and decoded 2.3 to 5.1 times faster (`benchmarks/bench_sampling.py` times both), and at p = 0.003 it was equal or better on generators at every q in the table below. The full table is in the `QuditUnionFindDecoder` docstring. On a model whose mechanisms all have rank 1 the two edge models are the same lines. For `pymatching` an edge that is a basis vector keeps the weight it has with lines, and edges that exist only as combinations are missing from the graph, so its `"auto"` keeps the exact lines where they are small.

For q > 2 use `union_find`: `pymatching` sees only which detectors fired, so some pairs of faults fail at any distance. Matching pairs only two events at a time, and at q > 2 events also meet in groups of three or more, so it is less accurate at every distance, and from about d = 21 on it is slow too. On the comparison's rotated surface code memory at q = 3, d = 11 and p = 0.001 (`benchmarks/compare`), `pymatching` has a logical error rate of 0.066 and takes about 115 us per shot, where `union_find` makes no error on the same 20,000 shots and takes 7 us with sdim's native module. Use `union_find` at large q. `pymatching` matches on binarized syndromes (which detectors fired, not by how much), and that loses most of what a qudit syndrome says once q is large. It still compiles and decodes at any q, but from distance 7 on it is worse than not decoding at large q (numbers below the table). Measured logical error rates on circuit-level surface codes (`LogicalErrorRate(rounds="d")`, `NoiseModel.circuit_level(two_qudit="N2")`, p = 0.003, same shots for every column of a row):

| d | q | no decoding | `pymatching`, lines | `pymatching`, generators | `union_find`, lines | `union_find`, generators |
|---|---|---|---|---|---|---|
| 3 | 3 | 0.046 | 0.0149 | 0.0149 | 0.0037 | 0.0031 |
| 3 | 5 | 0.051 | 0.0289 | 0.0292 | 0.0038 | 0.0032 |
| 3 | 7 | 0.054 | 0.0352 | 0.0352 | 0.0043 | 0.0028 |
| 3 | 17 | 0.058 | 0.0461 | 0.0465 | 0.0045 | 0.0018 |
| 5 | 3 | 0.112 | 0.0371 | 0.0370 | 0.0004 | 0.0004 |
| 5 | 5 | 0.127 | 0.0722 | 0.0731 | 0.0013 | 0.0005 |
| 5 | 7 | 0.134 | 0.0920 | 0.0931 | 0.0002 | 0.0002 |
| 5 | 17 | 0.145 | 0.1211 | 0.1230 | 0.003 | 0 in 1000 |

The `pymatching` and no-decoding columns are from 200,000 shots. The `union_find` columns are from 40,000 shots at d = 3 (20,000 at q = 7, 4,000 at q = 17) and 10,000 down to 1,000 at d = 5, so their d = 5 entries are a handful of errors each. At q = 65537 and q = 2147483629, where only generators can be built, `pymatching` gives 0.146 and 0.147 at d = 5 against 0.155 and 0.151 without decoding (20,000 shots). `union_find` on generators at those large q (p = 0.003, 40,000 shots) makes 5 to 9 errors at d = 5 against about 6,140 without decoding, and 0 to 4 at d = 7 against about 10,800, at 4 and 10 microseconds per shot. The small gain of `pymatching` at d = 5 turns into a loss as the code grows. At large q `pymatching` measured 0.29 to 0.30 at d = 7 against 0.25 to 0.275 without decoding, and 0.69 to 0.77 at d = 11 against 0.49 to 0.54. At q = 257 and d = 7 it made 596 errors on lines and 577 on generators in 2,000 shots, against 547 without decoding.

The compiled decoder holds the resolved choice in its `edges` attribute, and every results row of a decoder with settings has a `decoder_settings` entry with the settings as they resolved for that task (`{"edges": "generators"}`, never `"auto"`). A task names its decoder by a string, which builds it with default settings. To pick a setting, pass an instance under its own name: `collect(..., custom_decoders={"uf_gen": QuditUnionFindDecoder(edges="generators")})`. No decoder setting is part of a task's id, so give decoders with different settings different names. Every results row records the settings it was decoded with, and rows of one id whose settings differ in a setting that changes predictions, such as `edges`, are refused when they are summed. A setting that changes no prediction, such as `max_cluster_cells`, may differ. When the process knows the decoder (it is registered, or passed to `collect`), only the settings that decoder declares count as such. The names a row carries count only for a decoder the process has not seen. `union_find` is at version 4 since its `"auto"` moved to generators, and `pymatching` at version 2 since the edge model left the id, so results written by earlier versions keep ids of their own. `collect` refuses to resume a results file whose rows for a task record other settings than the run would use.

## When union-find can predict from the cluster charge

For unweighted predictions of one observable, native `union_find` can sometimes read the shift directly from a grown cluster. All arithmetic below is modulo q.

Growth keeps a factor `y[i]` for each detector and the charge `C = sum(y[i] * s[i])` for detector values `s[i]`. For each fully grown internal edge with coefficients a and b at i and j, the decoder checks that `a*y[i] + b*y[j] = 0` and that the edge has zero observable shift. This includes edges that close a cycle. Summing the detector equations with these factors leaves only boundary edges in C. A boundary edge of power x and coefficient a at i contributes `a*y[i]*x`.

If every boundary shifts the observable by `w*a*y[i]` per unit power for the same w, every solution predicts `w*C`. With no boundary the shift is zero. At q = 2 the charge is the parity of the fired detectors. If a check fails, the usual solver chooses the correction, including how it breaks ties.

## Fast decoding at q = 2
`MatchingDecoder(fast=True)` lets PyMatching break ties its own way, which makes the `pymatching` decoder faster at q = 2. It is off by default. Pass it under its own name: `collect(..., custom_decoders={"pymatching_fast": MatchingDecoder(fast=True)})`.

At q = 2 the decoder decodes a block of shots with one call of PyMatching's `decode_batch`. By default the graph has 65 fault ids, so that `decode_batch` reads each observable off the same matched edges as the shot-by-shot lift, and a prediction does not depend on the path that computed it. With `fast=True` the graph has one fault id per observable, as stim's graphs have, and `decode_batch` reads the observables off 64-bit masks. On the comparison's rotated surface code memory at p = 0.001 (`benchmarks/compare`, one thread, the median of 15 timed calls in 3 interleaved rounds), `fast=True` decodes in 0.049, 0.35, 4.8 and 45 us per shot at d = 3, 5, 11 and 21. The default takes 0.067, 0.47, 7.1 and 76 us, and stim's PyMatching `decode_batch` on bit-packed shots takes 0.051, 0.34, 4.5 and 45 us, so the fast setting is within 0.95 to 1.08 times stim's time.

Those times are of 2.0.0. With sdim's native module the default now solves the matching of almost every shot itself and is faster than `fast=True` on these circuits: 0.019, 0.15, 2.3 and 20 us per shot at d = 3, 5, 11 and 21, where PyMatching takes 0.061, 0.41, 5.3 and 53 us on the same core and the same shots (`benchmarks/bench_decoder_stages.py`). Its predictions are those of 2.0.0.

The correction it picks has the same total weight. On a shot with two or more minimum-weight corrections that move the observables differently, PyMatching may pick another of them, so that shot's prediction may differ from the default's. Where the minimum-weight correction is unique, the predictions are equal. We measured this on the same shots for both settings as follows:
1. On 42,000,000 shots of the comparison's memory circuits (`benchmarks/compare`: rotated, unrotated and repetition codes, noise `dep` and `biased`, 10^6 shots each), no prediction differs. They ran at d = 3, 5, 11 and 21 at the noise rates of the comparison's logical-error-rate cells (p = 0.005 for the surface codes, 0.01 for the repetition code), and at d = 3, 5 and 11 at p = 0.01 and 0.03.
2. On shepherd's surface code memories at the even distances 4 and 6 (`NoiseModel.circuit_level`, p = 0.01 and 0.03, 10^6 shots each), where an even distance makes such ties common, 1,459 predictions differ. Each one is a tie: PyMatching reports the same matching weight for both settings, and a shortest-path search on PyMatching's integer edge weights finds both observables among the corrections of that weight.
3. The logical error rates agree within statistical error on every circuit (two-proportion |z| <= 0.35). On the same shots, ties can still lean one way: at d = 4 and p = 0.01, 205 shots fail only with `fast=True` and 127 only with the default, out of 25,628 failures.

The setting changes nothing at q >= 3, where every pass lifts the matched edges to powers in Z_q and only `decode_to_edges_array` returns them. It also changes nothing with more than 64 observables, for a graph with an edge weight that PyMatching rounds to 0, and with `correction="exact"`. Since q >= 3 and more than 64 observables structurally prevent the fast path, those models omit `"fast"` from their resolved `decoder_settings`, so this option does not make their settings conflict with the default. For other cases where decoding falls back to the default, such as a zero-weight edge or `correction="exact"`, the explicitly selected setting remains recorded. Its predictions are deterministic, and a shot's prediction does not depend on the other shots of its block.

## Calls with few shots
With sdim's native module, a call of `decode_shots` with one shot or a few is one call of that module. At q = 2 a new `pymatching` decoder solves its first shots with small tables that take one pass over the edges. It makes a node's list of near nodes when an event first touches the node. The full tables, which make later calls faster, follow when decoding has paid for them. Calls of up to 256 shots get them once decoding has taken twice their estimated cost, and larger calls once it has taken that cost. So a new decoder gets faster over its first calls. Every table gives the same predictions. Until the full tables are there, PyMatching decodes graphs without a boundary, and, on a graph with only one or two edge weights, the shots in which more than a fiftieth of the detectors fired.

The table is for q = 2 and p = 0.001 on one core of a 2.8 GHz Xeon, with one shot in each call. We made 15 new decoders for each circuit (5 for the surface code at distance 21) and took the median time of each call. The four numbers are microseconds per call for shot 1, shots 2 to 10, shots 11 to 100 and shots 101 to 1,000. PyMatching 2.4 is its `decode` on the same graph. Making the Python object of the graph is not in its times. `benchmarks/bench_single_decodes.py` times single calls.

| circuit | sdim | PyMatching | sdim calls that are slower, of the first 1,000 |
|---|---|---|---|
| surface, distance 3 | 27, 1.4, 1.2, 0.9 | 121, 4.9, 4.0, 3.9 | 1, by at most 5 us |
| surface, distance 5 | 54, 3.6, 2.5, 1.3 | 498, 6.6, 4.9, 4.7 | 12, by at most 7 us |
| surface, distance 11 | 267, 39, 23, 8.5 | 6,225, 45, 16, 14 | 175, by at most 129 us |
| surface, distance 11, biased noise | 379, 39, 21, 8.6 | 6,985, 46, 17, 16 | 138, by at most 78 us |
| surface, distance 21 | 2,212, 314, 180, 77 | 71,721, 184, 124, 118 | 184, by at most 225 us |
| repetition, distance 9 | 44, 1.2, 1.5, 1.0 | 256, 4.4, 4.2, 4.1 | 0 |
| repetition, distance 81 | 780, 40, 27, 9.5 | 31,851, 67, 38, 32 | 0 |

The sum of the times from the first shot on is below PyMatching's at 1, 10, 100, 1,000 and 4,000 shots for each of these circuits. Single early calls can still be slower, mostly at distance 11 and 21, because they make the lists of new nodes. sdim counts its own work on each shot. A shot that takes much more of it than the shots of a noise model do goes to PyMatching. Until PyMatching's graph is there, the first shots together may take as much more work as making it would. After three shots in a row that went there, the next ones go there at once and one shot of 32 is tried. The counts don't depend on the machine or the clock, and no prediction depends on them. This is for syndromes with fired detectors at random places, for example ones that don't come from the model. With 0.5 to 50 percent of the detectors fired at random on square grids of 30 to 70 by as many detectors and on cubic ones of 6 to 18 to a side, set-up and 200 single shots took at most 1.2 times as long as in sdim 2.0.2, and most took less time. The first 10 shots took up to 2.2 times as long. With shots sampled from the error model, at error probabilities up to 0.08, set-up and the first 1, 10 and 200 shots took less time than in 2.0.2 on every one of these grids, but only by a few percent on some of them. The one call that makes the full tables is slower too, by about 8 ms at distance 11 and 45 ms at distance 21.

## Very long graphs

PyMatching keeps its times in 32 bits. Up to 2.0.2 the decoders `pymatching` and `pymatching_keppens` could hang on a shot when a region had to grow over more than about 64 of the heaviest edges. This happened in memories of codes without a boundary, such as a toric code with d = 4, from about 95 rounds on, and for an event that far from the boundary of its graph.

Now the decoder checks its graph once. When no shot can come to this limit, nothing changes. On the other graphs it looks at each set of events first. An odd number of events in a part without a boundary has no matching, so PyMatching doesn't get it, and the shot gets the prediction that a refused shot always got. A shot that would pass the limit is matched on a graph with rounded weights, which are divided by the smallest power of two that keeps every time below the limit. So the decoder may choose another one of two corrections of nearly the same weight there. All other shots go to the same graph as before and keep their predictions. With weights divided by 2, 4 or 8, rounding moves each edge by at most 6e-8, 1.2e-7 or 2.4e-7 of the heaviest weight. sdim's own matching leaves every shot that could pass the limit to this check, so equal shots always get equal predictions, whatever was decoded before them or in the same call.

The check takes time on these long graphs, up to about as long as the matching itself. A shot past the limit ends, but it can be slow, since a region really has to grow that far. The slowest of 12 shots on a toric code with d = 4, q = 3, p = .001 and 10,000 rounds took about 30 s.

## Set-up of large decoders
With sdim's native module, `pymatching` and `union_find` merge the lines of an error model into edges in one pass over its flat arrays. At q = 2 the first shots of a `pymatching` decoder with more than 4,000 edges are solved without PyMatching's graph. The decoder makes that graph when a shot is left to PyMatching or when more than an eighth of a shot's detectors fired (a fiftieth on a graph with only one or two edge weights). A shot is also left to PyMatching when it takes much more work per event than the shots of a noise model do, for instance with a few events far apart on a wide grid. Graphs without a boundary, such as those of toric codes, use PyMatching from the first shot. A longer call, or many short ones, make sdim's own matching tables, which take about as long as PyMatching's graph and less memory. On the rotated surface codes of distance 11 to 71 and the repetition codes of distance 41 to 201 that we tried, with p from 0.0003 to 0.01, no shot needed PyMatching. The edges, their weights and order, and the predictions are the same as before.

While a process hasn't loaded PyMatching, a decoder of any size starts this way, since loading PyMatching with networkx, scipy and matplotlib takes about 0.3 s. A shot with corrections of the same least weight that move the observables differently loads it, and so does one that takes too much work.

One call on a new decoder, with its set-up from the error model, on rotated surface codes with d rounds at p = 0.001 and q = 2 (medians, one thread of the same machine, PyMatching already loaded):

| distance | shots | before | now |
|---|---|---|---|
| 21 | 1 | 91 ms | 9 ms |
| 21 | 1,000 | 185 ms | 106 ms |
| 21 | 10,000 | 504 ms | 391 ms |
| 51 | 1 | 1.82 s | 0.17 s |
| 51 | 1,000 | 3.72 s | 2.06 s |
| 51 | 10,000 | 12.7 s | 11.0 s |
| 71 | 1 | 5.84 s | 0.51 s |
| 71 | 1,000 | 11.9 s | 6.4 s |

At distance 101 the process holds 1.5 GB after set-up and 3.2 GB after 500 shots (before: 2.7 and 10.2 GB), without the shots themselves.

The table gives the time and the peak memory from an error model file (`DetectorErrorModel.read_from_file`) to the prediction of the first shot, on rotated surface code memories at p = 0.001. "Before" is sdim without the faster set-up. The last column is Stim 1.16.0 with PyMatching 2.4.0 on a circuit with the same distance and rounds: `detector_error_model(decompose_errors=True)`, the matching graph and the first shot. We used one thread of a 2.1 GHz Xeon with AVX-512, a fresh process for every run after a warm-up on a small code, and the median of three runs. The distance-11 row is a single run.

| distance, rounds, q | `pymatching` before | `pymatching` now | `union_find` before | `union_find` now | Stim and PyMatching |
|---|---|---|---|---|---|
| 5, 1,000, 2 | 322 ms, 114 MiB | 45 ms, 30 MiB | 152 ms, 53 MiB | 46 ms, 35 MiB | 244 ms, 58 MiB |
| 5, 10,000, 2 | 3,709 ms, 1,141 MiB | 469 ms, 297 MiB | 1,829 ms, 526 MiB | 485 ms, 354 MiB | 2,570 ms, 578 MiB |
| 21, 1,000, 2 | 8,069 ms, 2,544 MiB | 1,162 ms, 645 MiB | 3,935 ms, 1,125 MiB | 1,032 ms, 779 MiB | 5,670 ms, 1,275 MiB |
| 11, 10,000, 2 | 22,966 ms, 6,572 MiB | 2,952 ms, 1,681 MiB | 10,860 ms, 2,898 MiB | 2,773 ms, 2,022 MiB | 14,490 ms, 3,301 MiB |
| 5, 1,000, 3 | 330 ms, 115 MiB | 209 ms, 112 MiB | 155 ms, 53 MiB | 48 ms, 36 MiB | |

From a circuit, `DetectorErrorModel.from_circuit` takes most of the time and sets the peak memory:

| distance, rounds, q | `pymatching` before | `pymatching` now | `union_find` before | `union_find` now |
|---|---|---|---|---|
| 5, 1,000, 2 | 374 ms, 202 MiB | 156 ms, 146 MiB | 215 ms, 147 MiB | 167 ms, 147 MiB |
| 5, 10,000, 2 | 4,014 ms, 1,320 MiB | 1,746 ms, 1,116 MiB | 2,278 ms, 1,120 MiB | 1,728 ms, 1,119 MiB |
| 5, 1,000, 3 | 379 ms, 210 MiB | 320 ms, 207 MiB | 208 ms, 155 MiB | 162 ms, 155 MiB |

This is faster than Stim with PyMatching at q = 2, but it needs about two to two and a half times their memory.

At odd q the `pymatching` decoder still makes PyMatching's graphs for its first shot, so it gains time in the set-up only and hardly any memory. Many shots leave a residual after the first matching there, and the correction then depends on the pairs that PyMatching picks.

We compared the predictions of the new first-shot path with those of sdim without the faster set-up on 605,400 shots at q = 2, and none differs. It leaves a shot to PyMatching when corrections of the same least weight move the observables differently, or when it can't solve the shot:

| model | shots | left to PyMatching |
|---|---|---|
| surface codes, distances 3 to 5 | 162,000 | 1,605 |
| repetition codes, distances 3 to 7 | 162,000 | 516 |
| toric codes, distances 3 to 5 | 121,500 | 1,949 |
| random graphs with many ties | 159,900 | 63,567 |

## Circuits with T gates
A `Task` whose circuit has a `T` or `T_INV` gate, or any other gate that only `sdim.magic` runs (`CS`, `CS_INV`, `CCZ`, `CH`, `TPP`, `TPP_INV`, and the Clifford gates `SPP`, `SPP_INV` and `FEEDBACK`), is sampled exactly by `sdim.magic` (see [Non-Clifford circuits](t-gates.md)). Below, "T gates" means any of these. `NoiseModel.apply` reads the qudits of `TPP`, `SPP`, their inverses and `CCZ` from their parameters (the Pauli product, or the three qudits): a gate entry for one of them takes a single-qudit channel, which acts on each of its qudits, and those qudits do not idle in its layer. Its `dem()` is the circuit's `MagicDetectorErrorModel`, decoders are compiled from its first-order lines (`to_generator_lines(approximate=True)`), and `postselection` works as for a Clifford task. The lines are built once per model, in the collecting process, and not at all for a decoder with `reads_mechanisms = False` such as `"none"`, which is compiled from the exact model. The exact sampler has no sparse form, so such tasks are sampled in dense batches. A task without T gates gets the model and the id it had before, and a `Study` whose experiment emits T gates gets the same tasks. The exact sampler draws no shots of a fixed fault count, so for a task with T gates `collect` refuses `sampling="fault_count"` with a ValueError before anything is sampled, and `shepherd.debug.failed_shots` refuses the task. A decoder that sets `needs_fired` (the `genie`, below) gets the faults that fired in each shot (`MagicSampler.sample(return_fired=True)`). The genie then predicts the observables that the exact law of those faults gives with the detectors (`MagicSampler.predict_fired`), so it fails exactly where they leave the readout open.

`Task(circuit, decoder, correction="exact")` corrects each prediction after decoding with `sdim.magic.ExactCorrector`: the worker decodes with `decode_shots_with_lines`, reads the fired lines as faults and predicts the readout of largest probability given them and the syndrome. It needs a decoder that names its lines (`Decoder.names_lines`: `"union_find"` and `"pymatching"`; every other decoder is refused, see [What is refused](t-gates.md#what-is-refused)), and is refused for a circuit without T gates, whose first-order prediction is already exact. The default `correction="first_order"` keeps every id; an exact task has its own id, and its rows record `"correction": "exact"` in their decoder settings. On the memories and the T state verification circuit measured so far the exact prediction equals the first-order one on every shot, so it has not lowered a logical error rate yet (see [Exact correction after decoding](t-gates.md#exact-correction-after-decoding) and `benchmarks/README.md`).

`correction="r2b"` and `correction="optimal"` apply the Clifford corrections of [Clifford corrections](t-gates.md#clifford-corrections) before the readout. Such a task builds the operator model of its circuit once (`Task.operator_model()`, sent to the workers), samples it with the faults that fired in each shot through `sdim.magic.MagicLoop`, and decodes on that model's first-order lines. The hypothesis is the lines the decoder fired, or the fired faults for the genie. A kept shot fails with probability 1 - pass, where pass is the exact probability that the observables equal the prediction given the detectors, the faults and the correction (0 or q**-k), so each row is a sample of the corrected readout. `"r2b"` is refused for a circuit where it is not defined (a fault after the last detector record that shifts a detector or rotates a later T gate), and both need a decoder that names its lines or the genie. Their ids cover the word and the version of how fired lines are read, so `collect` starts rows of 2.0.1 again, and their rows record the word in their decoder settings.

## Rare events: fault-count sampling, the genie and failed shots
At low noise almost every shot has a fault count K near its mean and decodes correctly, so direct sampling needs about 100 / LER shots for 100 failures. `collect(..., sampling="fault_count")` samples each task by K instead. For each k of a window it draws shots in which exactly k mechanisms fire (`sample_with_fault_count`), decodes and post-selects them as the direct mode does, and estimates the logical error rate as sum_k P(K = k) f_k, with P(K = k) exact.

```python
from sdim import Circuit
from shepherd.task import Task
from shepherd.collect import FaultCountSampling, collect

circuit = Circuit(2, 3)
circuit.add_gate("N1", [0, 1], noise_channel="f", prob=0.01)
circuit.add_gate("M", [0, 1])
circuit.add_gate("DETECTOR", expr="rec[0] - rec[1]")
circuit.add_gate("LOGICAL_OBSERVABLE", expr="rec[0]")
tasks = [Task(circuit, "union_find")]
stats = collect(tasks=tasks, num_workers=0, max_shots=10_000, save_resume_filepath="fc.jsonl",
                sampling=FaultCountSampling(tail_tolerance=1e-12, allocation="neyman"))
e = stats[0].fault_count.estimate()      # estimate, standard_error, upper_bound, per-k rates
```

- The window. By default it runs from the largest kmin with P(K < kmin) <= `tail_tolerance` to the smallest kmax with P(K > kmax) <= `tail_tolerance` (default 1e-9), so it sits around the mean of K. `kmin` and `kmax` fix it by hand. The mass outside goes into the results as `below` and `tail` and into `upper_bound`, so set the tolerance well below the rate you expect.
- The shots per k. `max_shots` counts the shots of all strata of a task. `max_errors` counts effective errors, r**2 (1 - r) / s**2 for the estimate r and its standard error s, about 1 / (relative standard error)**2, as the errors of direct sampling are; the raw errors of the strata would stop a task early, since most come from strata of many faults. The first batch of a task in a run covers `start_batch_shots` shots per stratum, and later ones follow `max_batch_shots` and `target_batch_seconds`. `allocation="even"` (the default) gives every stratum the same number of shots. `"neyman"` gives shots in proportion to P(K = k) sqrt(g_k (1 - g_k)) with g_k = (errors + 1) / (kept + 2), which moves them to the strata that dominate the estimate as failures show up. Without always-on mechanisms, K = 0 gets one shot, which gives f_0 exactly.
- Post-selection. A discarded shot is neither a failure nor a kept shot. With a_k and b_k the fractions of stratum k that failed and that were kept, the estimate is the rate among kept shots, sum_k P(K = k) a_k / (1 - sum_k P(K = k) (1 - b_k)), with a delta-method standard error. Strata that were not sampled count as kept without failure. Without discards it is sum_k P(K = k) f_k. `sdim.fault_count.estimate_from_counts` has the details.
- The results file. Each row has a `fault_count` object with the window, `below`, `tail`, the per-k columns `k`, `probabilities`, `shots`, `errors`, `discards`, `rates` and `rate_errors`, and the `estimate`, `standard_error`, `zero_failure_bound` and `upper_bound` of the row's shots. Summing rows adds the counts per k and computes the rest again, so a run resumes as in the direct mode. A fault-count task has its own id (`task.strong_id("fault_count")`), so one file can hold both modes of a task, and `TaskStats.logical_error_rate` and `analysis.load_results` give the stratified estimate for it. The raw `shots`, `errors` and `discards` of such a row follow the split among strata, so `load_results` also gives `discard_rate`, `effective_shots` and `effective_errors` (`TaskStats.effective_counts`), and the threshold fit and crossings read those, so fault-count rows are fitted like direct ones.
- Speed. On the q = 3 surface code with p = 0.003 and union-find, one worker decodes about 26,000 fault-count shots per second at d = 7 (window 0 .. 30) and 2,000 at d = 21 (window 158 .. 345), against 131,000 and 2,900 direct shots. A fault-count shot costs more because the window reaches well above the mean of K, where shots have more defects. It still pays off at low rates, where each stratum near the failures gets its share of the shots.

The `genie` decoder predicts each shot's observables by replaying the mechanisms that fired in it (`CompiledDemSampler.apply_fired`), so its rate is exactly 0 on a Clifford task. On a task with T gates it predicts from the exact law of the fired faults, and fails only on lossy readouts. It sets `needs_fired = True`, so the worker draws the fired lists for its tasks and calls `decode_shots_fired(detections, fired, sampler)`. Other decoders do not get lists, and their path and speed are as before. By default the genie also checks that each list replays to its row's detectors, so a pipeline that mixes up shots fails loudly. Run it next to a real decoder on the same tasks to separate decoder failures from pipeline errors.

`shepherd.debug.failed_shots(task, shots, seed, limit=10, *, fault_count=None, custom_decoders=None)` replays a seeded batch of a task and returns the shots its decoder gets wrong, each with its non-zero detectors, the predicted and true observables, and the mechanisms that fired with their `source` (the noise gate), probability and coefficients. The seed fixes the batch, and `fault_count=k` draws shots with exactly k firings, where failures are common.
