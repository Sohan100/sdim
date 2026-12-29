# Retesting the nine qudit sampling slowdowns

The original adaptive run flagged **9 of 420 warm sampling comparisons** above the 5% slowdown limit against the earlier SDIM build. With batch sizes matched, **0 of 36 case medians** exceeded the limit. There was still variation between runs. Of 324 individual pairs, 24 exceeded the limit and the largest slowdown was 21.76%. This diagnostic leaves the original gate open.

[All nine cases and order checks](tables.md) · [Per-case timings and ratios](summary.csv) · [Adaptive observations](adaptive.csv) · [Matched observations](paired-ns.csv)

## What changed in the measurement

The reference is `7cc2786520121e1f93e1bfab7aa5b87921217a70`. The integrated candidate is `3def83e362389202f3b4f41a23c0149e8bb8426f`, tree `f95619ee1125b01d49c772c0e88c15ad84f1354a`. These are two SDIM builds. All nine cases use the default output layout.

- The adaptive run timed 140 circuits at three sampling steps. The nine slowdowns covered two detector frame and seven measurement record comparisons. Each original time per shot is the median of five repeats at the batch selected independently for that build.
- The retest used the same two builds. Both sides used the smaller original batch in one run and the larger in another. Six cases had identical original sizes. Three had different sizes. Matching the batch by itself cannot explain all the changes.
- Each batch setting has six control pairs and twelve probe pairs per case. The probe also collects thread and memory counters outside the timed interval. Each of the four runs used its own pinned core in a separate last-level cache group. The two builds in each pair used the same core, in alternating order. Each build started a new worker per turn and visited the same shuffled circuit sequence as its partner.
- All ratios divide integrated time by reference time. The matched warm estimate first divides the two seven-call medians within each pair, then takes the median of those ratios. The separately reported median times per shot can have a different quotient. The order columns split pairs by which build ran first.
- The largest matched warm median was 1.0229. All 72 medians split by build order were within the 5% slowdown limit. In the controls, the integrated build was faster in eight of nine cases at each batch setting. The instrumented runs show a smaller advantage.

## First calls and repeatability

Each worker runs earlier unselected stages for 16 shots each before measuring the selected stage. A measurement case has two such primers. The selected calls use 16 shots for the first timing, followed by 16, 256, 4,096 and 65,536 shots, then the matched batch once and seven timed repeats at that size. Output checks and deletion are outside the interval. Other cases in the worker can already have loaded shared code. The first 16 shots are a separate measurement. For the biased distance-9 circuit at dimension 1,000,003 the controls took 15.06% and 12.50% longer on that first call. This circuit was the first record case in three of six control turns and three of twelve probe turns per batch. The same slowdown did not recur in the probes.

The median first record call across both control batch settings was 19.24% slower in the integrated build. Later record calls had a median ratio of 0.99344. The probes showed a smaller first record slowdown of 8.36%. These groups include different circuits, and their positions determine which imports and setup costs they can share. This is a reason to test first use separately.

The run used seed 12345. Across 324 comparisons, both builds agreed on all 4,536 checked draw pairs including a final 17-shot continuation per pair, on 504 earlier stage primers, and on recorded random state. These checks compare seeded trajectories on the tested inputs. The public files contain timings and schedule fields only. Replaying them verifies the timing tables. It cannot repeat the private output comparisons.

## Environment and replay

Linux x86-64, two AMD EPYC 7763 sockets with 64 cores each (128 cores, 256 logical CPUs), SSE2, SSE4.2, AVX, AVX2 and BMI2, native AVX2 selected, CPython 3.13.16, NumPy 2.5.5, one pinned thread per worker. The original and matched runs differ in process lifetime, call schedule, timer boundaries and checking work. These observations do not isolate the cause of the adaptive slowdowns.

Run in this directory with Python 3.11 or later.

```sh
sha256sum -c SHA256SUMS
python -IB replay.py
```

The replay checks the two timing inputs, complete turn and case coverage, alternating build order, batch sizes and both derived tables. Use `python -IB replay.py --write` to regenerate the derived files. The warm input columns in `adaptive.csv` contain seconds per shot. Each timed column in `paired-ns.csv` contains nanoseconds for a full call. The position counts from one in the shuffled turn. The first measurement flag marks the first record sampling case in that turn.
