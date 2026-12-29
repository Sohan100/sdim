# Wins, level results and losses by step

The order is **won / level / lost** for SDIM. The margin is 3% in both orders. Each cell counts comparisons, and a dash indicates no qualifying pair. The steps include different batch sizes and output formats. The [CSV](by-step.csv) includes missing values and one-order counts. The [method and build IDs](README.md) apply throughout.

## Archived grid rules

### First calls (551/25/307)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 9/0/1 | – |
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 8/0/4 | 10/0/2 | – | 4/0/0 |
| `frame_setup` | 0/0/12 | 9/1/2 | – | 4/0/0 |
| `frame_first` | 16/0/20 | 28/5/3 | – | – |
| `frame_sample` | 46/1/64 | 28/7/78 | – | 16/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 3/0/7 | 5/0/5 | – | – |
| `dem_first` | 19/1/10 | 17/0/13 | – | – |
| `dem_sample` | 91/0/0 | 73/7/13 | – | – |
| `measure_sample` | 55/0/56 | – | – | 16/0/0 |
| `one_shot` | 6/2/4 | – | – | 4/0/0 |
| `one_shot_again` | 7/1/4 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 39/0/5 | – |
| **All** | 261/5/185 | 184/20/116 | 58/0/6 | 48/0/0 |

Excluded 9 missing SDIM timings and 0 one-order results across Stim dem_sample (1), Stim frame_sample (1), Stim measure_sample (1), xtim dem_sample (3), xtim frame_sample (3).

### Warm calls (842/10/31)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 9/0/1 | – |
| `read` | 1/0/1 | 2/0/0 | – | – |
| `build` | 12/0/0 | 12/0/0 | – | 4/0/0 |
| `frame_setup` | 7/0/5 | 12/0/0 | – | 4/0/0 |
| `frame_first` | 30/0/6 | 36/0/0 | – | – |
| `frame_sample` | 99/6/6 | 108/2/3 | – | 16/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 8/0/2 | 10/0/0 | – | – |
| `dem_first` | 28/0/2 | 30/0/0 | – | – |
| `dem_sample` | 91/0/0 | 89/2/2 | – | – |
| `measure_sample` | 111/0/0 | – | – | 16/0/0 |
| `one_shot` | 11/0/1 | – | – | 4/0/0 |
| `one_shot_again` | 12/0/0 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 44/0/0 | – |
| **All** | 420/6/25 | 311/4/5 | 63/0/1 | 48/0/0 |

Excluded 9 missing SDIM timings and 0 one-order results across Stim dem_sample (1), Stim frame_sample (1), Stim measure_sample (1), xtim dem_sample (3), xtim frame_sample (3).

### Peak memory (245/26/502)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 0/1/11 | 3/1/8 | – | 4/0/0 |
| `frame_setup` | 0/0/12 | 6/0/6 | – | 4/0/0 |
| `frame_first` | 8/0/28 | 17/1/18 | – | – |
| `frame_sample` | 31/0/80 | 26/3/29 | – | 16/0/0 |
| `dem` | 0/0/10 | 3/0/7 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 0/2/8 | 3/0/7 | – | – |
| `dem_first` | 7/4/19 | 7/1/22 | – | – |
| `dem_sample` | 25/0/66 | 11/2/35 | – | – |
| `measure_sample` | 11/1/99 | – | – | 16/0/0 |
| `one_shot` | 0/0/12 | – | – | 4/0/0 |
| `one_shot_again` | 0/0/12 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 3/0/7 | – |
| `decode` | – | – | 32/10/2 | – |
| **All** | 82/8/361 | 80/8/132 | 35/10/9 | 48/0/0 |

## Five values per tool in each order

One-shot means and measurements stopped early stay in the preceding tables. The tables below require five values for each tool in each order. They overlap the preceding tables.

### First calls (551/25/307)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 9/0/1 | – |
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 8/0/4 | 10/0/2 | – | 4/0/0 |
| `frame_setup` | 0/0/12 | 9/1/2 | – | 4/0/0 |
| `frame_first` | 16/0/20 | 28/5/3 | – | – |
| `frame_sample` | 46/1/64 | 28/7/78 | – | 16/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 3/0/7 | 5/0/5 | – | – |
| `dem_first` | 19/1/10 | 17/0/13 | – | – |
| `dem_sample` | 91/0/0 | 73/7/13 | – | – |
| `measure_sample` | 55/0/56 | – | – | 16/0/0 |
| `one_shot` | 6/2/4 | – | – | 4/0/0 |
| `one_shot_again` | 7/1/4 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 39/0/5 | – |
| **All** | 261/5/185 | 184/20/116 | 58/0/6 | 48/0/0 |

### Warm calls (695/6/25)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 9/0/1 | – |
| `read` | 1/0/1 | 2/0/0 | – | – |
| `build` | 12/0/0 | 12/0/0 | – | 4/0/0 |
| `frame_setup` | 7/0/5 | 12/0/0 | – | 4/0/0 |
| `frame_first` | 30/0/6 | 24/0/0 | – | – |
| `frame_sample` | 85/2/0 | 84/2/3 | – | 10/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 8/0/2 | 10/0/0 | – | – |
| `dem_first` | 28/0/2 | 20/0/0 | – | – |
| `dem_sample` | 71/0/0 | 69/2/2 | – | – |
| `measure_sample` | 86/0/0 | – | – | 10/0/0 |
| `one_shot` | 11/0/1 | – | – | 4/0/0 |
| `one_shot_again` | 12/0/0 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 34/0/0 | – |
| **All** | 361/2/19 | 245/4/5 | 53/0/1 | 36/0/0 |

### Peak memory (245/26/502)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 0/1/11 | 3/1/8 | – | 4/0/0 |
| `frame_setup` | 0/0/12 | 6/0/6 | – | 4/0/0 |
| `frame_first` | 8/0/28 | 17/1/18 | – | – |
| `frame_sample` | 31/0/80 | 26/3/29 | – | 16/0/0 |
| `dem` | 0/0/10 | 3/0/7 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 0/2/8 | 3/0/7 | – | – |
| `dem_first` | 7/4/19 | 7/1/22 | – | – |
| `dem_sample` | 25/0/66 | 11/2/35 | – | – |
| `measure_sample` | 11/1/99 | – | – | 16/0/0 |
| `one_shot` | 0/0/12 | – | – | 4/0/0 |
| `one_shot_again` | 0/0/12 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 3/0/7 | – |
| `decode` | – | – | 32/10/2 | – |
| **All** | 82/8/361 | 80/8/132 | 35/10/9 | 48/0/0 |
