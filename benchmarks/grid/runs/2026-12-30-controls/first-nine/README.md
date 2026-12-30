# First calls on nine circuits

An adaptive sweep measured five sustained draws per stage for 140 circuits. The warm median of the candidate with source tree `f95619ee` exceeded 1.05 times the median of `7cc27865` in nine of the resulting 420 cells. We followed up on exactly those nine cells. Each came from a different circuit.

Each trial produced 36 lane medians across four lanes and nine circuits. No warm median was over 5% slower in both trials. Three first-call medians exceeded it in the original trial. None did after precompilation.

| Trial | First-call medians faster | Largest first-call ratio | Warm medians faster | Largest warm ratio |
| --- | ---: | ---: | ---: | ---: |
| Original | 23 of 36 | 1.151 | 26 of 36 | 1.023 |
| Precompiled | 22 of 36 | 1.044 | 22 of 36 | 1.008 |

## First record call in a worker

The [earlier trial](../../2026-12-29-qudits/README.md) found a 19.24% increase on the first 16-shot record call in each uninstrumented worker. With precompiled Python bytecode that gap was 3.51%, or 110 µs. The other six record calls per worker were 1.21% faster in the median. The latter measurements use different circuits and can involve different amounts of work.

[Position results](position.csv) pool both batch choices. Each ratio divides candidate time by base time within a pair and takes the median across pairs. AB runs the base first and BA runs the candidate first. Each order accounts for half of the pairs.

| Measurement | Bytecode | First positions | First ratio | AB | BA | Later positions | Later ratio |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | Original | 12 | 1.19243 | 1.18907 | 1.19243 | 72 | 0.99344 |
| Control | Precompiled | 12 | 1.03512 | 1.03241 | 1.03602 | 72 | 0.98789 |
| Probe | Original | 24 | 1.08363 | 1.09768 | 1.02302 | 144 | 0.98555 |
| Probe | Precompiled | 24 | 0.88380 | 1.00438 | 0.75028 | 144 | 0.98952 |

The earlier gap narrowed substantially. Four of 12 precompiled control pairs still exceeded 1.05. Probes also showed a large dependence on which build ran first. The trials used separate allocations, so the difference between them cannot isolate the cost of any one import.

## A first-call example

The rotated size-nine circuit with dimension 1,000,003, biased noise and error probability 0.001 ran first in 12 pairs per mode. The following table uses only those matched pairs. The initial measurement call followed frame and DEM primers. Ratios divide candidate time by base time.

| Bytecode preparation | Candidate minus base, first call | First-call ratio | Second-call ratio | Warm ratio |
| --- | ---: | ---: | ---: | ---: |
| Original | +635.4 µs | 1.199 | 1.026 | 0.999 |
| Precompiled | +109.9 µs | 1.035 | 1.009 | 0.998 |

Eight of the 12 pairs ran the base first. The first-call ratio fell from 1.199 to 1.035 for these pairs and from 1.200 to 1.033 for the four pairs in the opposite order. These results concern the biased-noise circuit. The depolarizing case at this dimension was outside the nine-case selection.

## What was measured

In both follow-ups the base used `7cc27865` and the candidate used tree `f95619ee`. The native binaries were unchanged between follow-ups. Each pair used fresh, separate processes pinned to one core. The two processes saw the same nine circuits in the same shuffled order. The starting role alternated from pair to pair. AB starts the base and BA starts the candidate.

The lane names describe two decisions.

- Lower and upper chose the smaller and larger of the two batches recorded by the original adaptive sweep. Both roles always shared the chosen batch.
- The two probe lanes collected thread and memory counters outside the timed region and ran 12 pairs each. The two control lanes omitted the extra counters and ran six pairs each.

Within each circuit, earlier unselected stages received one 16-shot primer. The timer covered each selected sampling call. It excluded startup, creating the circuit, prior stages, result checks and releasing the arrays. The first and second calls drew 16 shots each. Later calls grew in factors of 16 up to the common batch, followed by one call at that batch and seven timed repeats. A final untimed draw of 17 shots checked stream continuation.

The original processes loaded the extracted Python source. The repeat ran Python's `compileall` before timing and checked bytecode headers for 188 base modules, 193 candidate modules and 8,633 shared files. This also compiled shared dependencies.

## Reading the data

- [summary.csv](summary.csv) combines 36 pairs for each circuit and mode. [lanes.csv](lanes.csv) retains the four separate lanes and their batch sizes.
- [context.csv](context.csv) separates calls by whether the process had already run a measured `measure_sample` call. A row marked `previous_measure=0` can still follow other circuits, imports and primer calls. Check the pair counts and order coverage when interpreting these subsets.
- The first and second columns report microseconds per 16-shot call. Warm times are nanoseconds per shot from the last seven repeats. Base and new values are separate medians. Delta is the median of paired candidate minus base times. Ratio is the median of paired candidate divided by base times. Values below one favor the candidate. The counts of wins and losses over 5% use individual pair ratios.
- `selection.csv` contains 420 rows from the original adaptive comparison. The first sweep, `qudits`, ran the candidate and the second, `before`, ran the baseline. The first call is measured in seconds. The five warm values per sweep are in seconds per shot.
- `paired-ns.csv` contains 648 paired observations. Each role has 13 durations in integer nanoseconds. The first five columns for each role correspond to batches of 16, 16, 256, 4,096 and 65,536 shots. The last eight use the batch in the `shots` column. The last seven supply the warm median. Pair and position numbers start at one.
- The study used Python 3.13.16, NumPy 2.5.5 and one thread with AVX2 enabled.

The paired controls use fixed batches, reuse a process for several circuits and select individual stages. The full adaptive gate scores each stage in its own circuit context and chooses batches dynamically. These controls help diagnose variation. The adaptive comparison remains a separate check.
