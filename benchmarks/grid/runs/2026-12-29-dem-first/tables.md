# Timing the first packed DEM draw

The [methods](README.md) explain which costs the timer includes. All timings below are milliseconds per call.
Each row summarizes six uninstrumented controls and six profiled calls from new interpreters.

## Model creation and first call

Model preparation is outside the first-call timer. The ratio takes the median of the six paired
profiled times divided by their matching controls. The opponent column lists the original losses.

| Circuit | Shots | Opponents | Prepare outside timer | Control first | Profile first | Profile/control |
|---|---:|---|---:|---:|---:|---:|
| rep-d81 | 1 | stim, xtim | 295.46601 | 7.21954 | 7.33754 | 1.00200 |
| rep-d81 | 1,024 | xtim | 291.78200 | 8.28267 | 8.49918 | 1.02088 |
| rep-d9 | 1 | stim, xtim | 264.60683 | 6.02247 | 6.17938 | 1.02194 |
| rep-d9 | 1,024 | stim, xtim | 262.12255 | 6.20032 | 6.12161 | 0.98428 |
| rep-d9 | 65,536 | xtim | 263.43558 | 7.02347 | 7.16057 | 1.01936 |
| rot-d11 | 1 | stim | 270.96598 | 6.76036 | 6.65637 | 0.97556 |
| rot-d11-biased | 1 | stim, xtim | 277.65736 | 7.11095 | 6.95691 | 1.00327 |
| rot-d11-biased | 1,024 | xtim | 277.33635 | 7.54850 | 7.15926 | 0.93326 |
| rot-d11-p0.01 | 1 | stim | 272.25987 | 6.81007 | 7.01349 | 1.02965 |
| rot-d3 | 1 | stim, xtim | 259.34355 | 6.40263 | 6.05655 | 0.94594 |
| rot-d3 | 1,024 | stim, xtim | 261.61055 | 5.96990 | 6.03008 | 1.01304 |
| rot-d3 | 65,536 | xtim | 266.57944 | 6.63604 | 7.32801 | 1.08524 |
| rot-d5 | 1 | stim, xtim | 253.37453 | 6.04874 | 6.17260 | 1.02348 |
| rot-d5 | 1,024 | stim, xtim | 255.62669 | 6.06457 | 6.12613 | 1.01018 |
| rot-d5 | 65,536 | xtim | 255.27892 | 7.59841 | 7.65065 | 1.01599 |

## Profiled time inside the call

The import total includes reading Python source, compiling bytecode, executing module bodies and
other loader work. Each column has its own median. The component medians may not sum to the total.

| Circuit | Shots | Import total | Source | Compile | Body | Loader | Other sampler setup | Draw | Residual |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| rep-d81 | 1 | 6.31352 | 0.09207 | 5.56813 | 0.22221 | 0.40623 | 0.91256 | 0.07805 | 0.01699 |
| rep-d81 | 1,024 | 6.47885 | 0.09458 | 5.72565 | 0.22483 | 0.39206 | 0.89510 | 1.04675 | 0.01456 |
| rep-d9 | 1 | 5.99368 | 0.08720 | 5.37934 | 0.18781 | 0.33932 | 0.13683 | 0.03528 | 0.01500 |
| rep-d9 | 1,024 | 5.94927 | 0.08235 | 5.35509 | 0.18101 | 0.33173 | 0.11674 | 0.04919 | 0.01248 |
| rep-d9 | 65,536 | 6.00730 | 0.08544 | 5.38119 | 0.19561 | 0.34513 | 0.12299 | 1.01742 | 0.01351 |
| rot-d11 | 1 | 6.09288 | 0.08582 | 5.44263 | 0.19677 | 0.35539 | 0.48406 | 0.06677 | 0.01519 |
| rot-d11-biased | 1 | 6.25911 | 0.09220 | 5.54379 | 0.22690 | 0.37945 | 0.56250 | 0.07934 | 0.01616 |
| rot-d11-biased | 1,024 | 6.22704 | 0.09363 | 5.50580 | 0.21034 | 0.38234 | 0.52552 | 0.38655 | 0.01409 |
| rot-d11-p0.01 | 1 | 6.27127 | 0.10343 | 5.53561 | 0.22052 | 0.41171 | 0.51263 | 0.21332 | 0.01617 |
| rot-d3 | 1 | 5.89198 | 0.07850 | 5.32295 | 0.17944 | 0.31213 | 0.11896 | 0.03075 | 0.01248 |
| rot-d3 | 1,024 | 5.86057 | 0.07816 | 5.30369 | 0.17817 | 0.31083 | 0.11911 | 0.04645 | 0.01117 |
| rot-d3 | 65,536 | 6.50081 | 0.10142 | 5.68192 | 0.24554 | 0.44306 | 0.15155 | 0.65726 | 0.01715 |
| rot-d5 | 1 | 5.98434 | 0.08449 | 5.38755 | 0.17997 | 0.33045 | 0.14599 | 0.03657 | 0.01409 |
| rot-d5 | 1,024 | 5.91875 | 0.07953 | 5.33736 | 0.17554 | 0.32485 | 0.14015 | 0.05918 | 0.01126 |
| rot-d5 | 65,536 | 5.94079 | 0.08054 | 5.33664 | 0.22063 | 0.32323 | 0.15127 | 1.55058 | 0.01363 |

## Share of each profiled call

For each part, the fraction uses the same worker’s total first-call time.
The denominator for these medians is 90 calls. The four import details are included in the total.

| Part | Median fraction |
|---|---:|
| All three imports | 90.654% |
| Import detail, source reads | 1.293% |
| Import detail, bytecode compilation | 80.516% |
| Import detail, module bodies | 2.961% |
| Import detail, other loader work | 5.233% |
| Other sampler setup | 2.366% |
| Draw | 1.061% |
| Residual | 0.207% |
