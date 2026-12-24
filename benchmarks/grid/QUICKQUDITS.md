# sdim against QuickQudits

## The cells QuickQudits won, measured again

QuickQudits won 59 cells of the first pass on sdim 495ad40c (warm times). 53 read a circuit file and 6 take one noiseless shot of the random 10 qudit circuit at composite q. All 59 are measured again on merged-upgrades 0a29098e, and the 6 shots also on 2f0a9d53 (composite-q-in-cpp), each against QuickQudits 1.0.1 in the same run. Both sdim builds use the native extension with AVX-512 and default settings. Cells are milliseconds, first call in a new process / second call / warm. Imports happen before the timer starts and are timed separately. First and second are medians of 7 processes. Each number is the median over the q listed.

| Circuit, step | q | sdim 0a29098e | QuickQudits | sdim 2f0a9d53 | QuickQudits, same run |
| --- | --- | --- | --- | --- | --- |
| rand-40, file read | 2, 3, 4, 5, 6, 7, 8, 9, 12, 36 | 0.6 / 0.519 / 0.433 | 2.73 / 1.88 / 1.72 | not measured | not measured |
| rand-100, file read | 3, 4, 5, 6, 7, 9 | 1.21 / 1.09 / 0.983 | 6.17 / 3.57 / 3.36 | not measured | not measured |
| rand-300, file read | 3, 4, 5, 6, 7, 9 | 3.15 / 3.23 / 3.11 | 13.1 / 55.2 / 11.6 | not measured | not measured |
| rep-11, file read | 3, 4, 5, 6, 7, 9 | 0.878 / 0.758 / 0.662 | 2.52 / 1.81 / 1.62 | not measured | not measured |
| rep-21, file read | 3, 4, 5, 6, 7, 9 | 2.63 / 2.57 / 2.36 | 7.1 / 5.25 / 5.04 | not measured | not measured |
| rot-3, file read | 6 | 0.383 / 0.32 / 0.234 | 1.7 / 1.13 / 0.894 | not measured | not measured |
| rot-5, file read | 2, 3, 4, 5, 6, 7, 8, 9, 12, 36 | 1.2 / 1.08 / 0.975 | 3.61 / 2.62 / 2.49 | not measured | not measured |
| rot-11, file read | 3, 4, 5, 6, 7, 9 | 11.4 / 11.8 / 11.4 | 34.1 / 31.8 / 33.3 | not measured | not measured |
| rot-21, file read | 3, 7 | 80.2 / 88.5 / 91.5 | 395 / 381 / 418 | not measured | not measured |
| rand-10, one noiseless shot | 4, 6, 8, 9, 12, 36 | 6.5 / 5.85 / 5.75 | 131 / 3.29 / 3.06 | 6.34 / 5.9 / 5.66 | 130 / 3.24 / 3.03 |

On 0a29098e sdim reads every file faster than QuickQudits, between 2.1 and 4.5 times warm. The 6 single shots are still lost on both commits. sdim takes 5.2 to 5.9 ms warm against 3.0 to 3.1 ms. Its first call is far faster (about 6 ms against 130 ms). On 2f0a9d53 the profile of this shot is still the Python tableau, with `_eliminate_row` and `numpy.delete` in `sdim/tableau/tableau_composite.py` taking most of the time, then `_nonzero` and `measure_z`.

The scripts are `quickqudits_compare.py` and the rows are in `runs/quickqudits-lost-*.jsonl`.
