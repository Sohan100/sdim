# Matched qudit comparisons

Times are integrated build divided by reference. A ratio of 0.98 means 2% less time.
The [methods](README.md) describe the two schedules and the [full table](summary.csv) gives both order medians.

## Warm trials

| Circuit | Step | Adaptive | Control low | Control high | Probe low | Probe high |
|---|---|---:|---:|---:|---:|---:|
| rotated-L5-r5-d3-dep-p0.001 | frame_sample | 1.0593 | 0.9898 | 0.9884 | 1.0014 | 0.9991 |
| repetition-L9-r9-d3-biased10-p0.01 | measure_sample | 1.1699 | 0.8941 | 0.8903 | 0.8922 | 0.8913 |
| rotated-L5-r5-d5-biased10-p0.01 | frame_sample | 1.0659 | 1.0070 | 1.0030 | 1.0015 | 1.0025 |
| repetition-L9-r9-d5-dep-p0.01 | measure_sample | 1.0735 | 0.8841 | 0.8770 | 0.8782 | 0.8790 |
| rotated-L9-r9-d65537-biased10-p0.001 | measure_sample | 1.0879 | 0.9972 | 0.9943 | 1.0210 | 1.0018 |
| rotated-L9-r9-d65537-dep-p0.001 | measure_sample | 1.0846 | 0.9931 | 0.9863 | 1.0229 | 1.0033 |
| repetition-L9-r9-d65537-dep-p0.001 | measure_sample | 1.1750 | 0.9978 | 0.9845 | 0.9957 | 0.9899 |
| rotated-L5-r5-d1000003-biased10-p0.001 | measure_sample | 1.0551 | 0.9561 | 0.9274 | 0.9663 | 0.9587 |
| rotated-L9-r9-d1000003-biased10-p0.001 | measure_sample | 1.1018 | 0.9934 | 0.9863 | 1.0182 | 0.9999 |

## Variation by order and batch

Low and high use the smaller and larger original batch sizes, respectively. The order columns count
case medians above 1.05 when the named build ran first. The final columns cover individual pairs.

| Run | Batch | Faster cases | Worst median | Reference leads | Integrated leads | Pairs over 1.05 | Worst pair |
|---|---|---:|---:|---:|---:|---:|---:|
| control | lower | 8/9 | 1.0070 | 0/9 | 0/9 | 6/54 | 1.2176 |
| control | upper | 8/9 | 1.0030 | 0/9 | 0/9 | 0/54 | 1.0206 |
| probe | lower | 4/9 | 1.0229 | 0/9 | 0/9 | 9/108 | 1.1974 |
| probe | upper | 6/9 | 1.0033 | 0/9 | 0/9 | 9/108 | 1.1923 |

## First 16 shots within the worker

The first call for each selected stage follows any earlier stage primers. Other circuits in the worker
may already have populated common caches. These ratios are separate from the warm gate.

| Circuit | Step | Control low | Control high | Probe low | Probe high |
|---|---|---:|---:|---:|---:|
| rotated-L5-r5-d3-dep-p0.001 | frame_sample | 0.8878 | 0.8961 | 0.9258 | 0.9045 |
| repetition-L9-r9-d3-biased10-p0.01 | measure_sample | 0.4719 | 0.4579 | 0.4662 | 0.4695 |
| rotated-L5-r5-d5-biased10-p0.01 | frame_sample | 0.8549 | 0.8728 | 0.8414 | 0.8388 |
| repetition-L9-r9-d5-dep-p0.01 | measure_sample | 1.0404 | 1.0786 | 1.0113 | 1.0295 |
| rotated-L9-r9-d65537-biased10-p0.001 | measure_sample | 0.9783 | 0.9944 | 0.9813 | 0.9888 |
| rotated-L9-r9-d65537-dep-p0.001 | measure_sample | 1.0264 | 0.9990 | 1.0095 | 1.0099 |
| repetition-L9-r9-d65537-dep-p0.001 | measure_sample | 1.0346 | 1.0324 | 0.9914 | 1.0089 |
| rotated-L5-r5-d1000003-biased10-p0.001 | measure_sample | 0.5323 | 0.5336 | 0.5384 | 0.5320 |
| rotated-L9-r9-d1000003-biased10-p0.001 | measure_sample | 1.1506 | 1.1250 | 0.9912 | 1.0041 |

## Where the record call occurs

Each build visits the circuits in the same shuffled order as its partner. This groups 16-shot
record calls by position in a worker. The two positions have different circuit mixes.

| Run | Position | Pairs | Median | Reference leads | Integrated leads | Pairs over 1.05 |
|---|---|---:|---:|---:|---:|---:|
| control | first record | 12 | 1.19243 | 1.18907 | 1.19243 | 8 |
| control | later record | 72 | 0.99344 | 0.98984 | 0.99714 | 14 |
| probe | first record | 24 | 1.08363 | 1.09768 | 1.02302 | 12 |
| probe | later record | 144 | 0.98555 | 0.97183 | 0.99987 | 14 |
