# Wins, level results and losses by step

The order is **won / level / lost** for SDIM. The margin is 3% in both orders. Each cell counts comparisons, and a dash indicates no qualifying pair. The steps include different batch sizes and output formats. The [CSV](by-step.csv) includes missing values and one-order counts. The [method and build IDs](README.md) apply throughout.

## Archived grid rules

### First calls (683/15/185)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 9/0/1 | – |
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 8/0/4 | 10/0/2 | – | 4/0/0 |
| `frame_setup` | 12/0/0 | 12/0/0 | – | 4/0/0 |
| `frame_first` | 28/0/8 | 32/4/0 | – | – |
| `frame_sample` | 93/1/17 | 69/4/40 | – | 16/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 3/0/7 | 5/0/5 | – | – |
| `dem_first` | 20/1/9 | 17/0/13 | – | – |
| `dem_sample` | 91/0/0 | 79/4/10 | – | – |
| `measure_sample` | 59/0/52 | – | – | 16/0/0 |
| `one_shot` | 7/1/4 | – | – | 4/0/0 |
| `one_shot_again` | 8/0/4 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 39/0/5 | – |
| **All** | 339/3/109 | 238/12/70 | 58/0/6 | 48/0/0 |

Excluded 9 missing SDIM timings and 0 one-order results across Stim dem_sample (1), Stim frame_sample (1), Stim measure_sample (1), xtim dem_sample (3), xtim frame_sample (3).

### Warm calls (855/8/20)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 8/1/1 | – |
| `read` | 1/0/1 | 2/0/0 | – | – |
| `build` | 12/0/0 | 12/0/0 | – | 4/0/0 |
| `frame_setup` | 7/1/4 | 12/0/0 | – | 4/0/0 |
| `frame_first` | 30/1/5 | 36/0/0 | – | – |
| `frame_sample` | 104/3/4 | 113/0/0 | – | 16/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 10/0/0 | 10/0/0 | – | – |
| `dem_first` | 30/0/0 | 30/0/0 | – | – |
| `dem_sample` | 91/0/0 | 89/2/2 | – | – |
| `measure_sample` | 111/0/0 | – | – | 16/0/0 |
| `one_shot` | 11/0/1 | – | – | 4/0/0 |
| `one_shot_again` | 12/0/0 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 44/0/0 | – |
| **All** | 429/5/17 | 316/2/2 | 62/1/1 | 48/0/0 |

Excluded 9 missing SDIM timings and 0 one-order results across Stim dem_sample (1), Stim frame_sample (1), Stim measure_sample (1), xtim dem_sample (3), xtim frame_sample (3).

### Peak memory (251/27/495)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 0/1/11 | 3/1/8 | – | 4/0/0 |
| `frame_setup` | 0/0/12 | 5/1/6 | – | 4/0/0 |
| `frame_first` | 8/0/28 | 15/1/20 | – | – |
| `frame_sample` | 31/0/80 | 22/4/32 | – | 16/0/0 |
| `dem` | 0/0/10 | 3/0/7 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 3/0/7 | 3/0/7 | – | – |
| `dem_first` | 13/0/17 | 7/2/21 | – | – |
| `dem_sample` | 26/5/60 | 11/3/34 | – | – |
| `measure_sample` | 10/2/99 | – | – | 16/0/0 |
| `one_shot` | 0/0/12 | – | – | 4/0/0 |
| `one_shot_again` | 0/0/12 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 3/0/7 | – |
| `decode` | – | – | 36/7/1 | – |
| **All** | 91/8/352 | 73/12/135 | 39/7/8 | 48/0/0 |

## Five values per tool in each order

One-shot means and measurements stopped early stay in the preceding tables. The tables below require five values for each tool in each order. They overlap the preceding tables.

### First calls (683/15/185)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 9/0/1 | – |
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 8/0/4 | 10/0/2 | – | 4/0/0 |
| `frame_setup` | 12/0/0 | 12/0/0 | – | 4/0/0 |
| `frame_first` | 28/0/8 | 32/4/0 | – | – |
| `frame_sample` | 93/1/17 | 69/4/40 | – | 16/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 3/0/7 | 5/0/5 | – | – |
| `dem_first` | 20/1/9 | 17/0/13 | – | – |
| `dem_sample` | 91/0/0 | 79/4/10 | – | – |
| `measure_sample` | 59/0/52 | – | – | 16/0/0 |
| `one_shot` | 7/1/4 | – | – | 4/0/0 |
| `one_shot_again` | 8/0/4 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 39/0/5 | – |
| **All** | 339/3/109 | 238/12/70 | 58/0/6 | 48/0/0 |

### Warm calls (704/5/16)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 8/1/1 | – |
| `read` | 1/0/1 | 2/0/0 | – | – |
| `build` | 12/0/0 | 12/0/0 | – | 4/0/0 |
| `frame_setup` | 7/1/4 | 12/0/0 | – | 4/0/0 |
| `frame_first` | 30/1/5 | 24/0/0 | – | – |
| `frame_sample` | 86/0/0 | 89/0/0 | – | 10/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 10/0/0 | 10/0/0 | – | – |
| `dem_first` | 30/0/0 | 20/0/0 | – | – |
| `dem_sample` | 71/0/0 | 69/2/2 | – | – |
| `measure_sample` | 86/0/0 | – | – | 10/0/0 |
| `one_shot` | 11/0/1 | – | – | 4/0/0 |
| `one_shot_again` | 12/0/0 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 34/0/0 | – |
| **All** | 366/2/13 | 250/2/2 | 52/1/1 | 36/0/0 |

### Peak memory (251/27/495)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 0/1/11 | 3/1/8 | – | 4/0/0 |
| `frame_setup` | 0/0/12 | 5/1/6 | – | 4/0/0 |
| `frame_first` | 8/0/28 | 15/1/20 | – | – |
| `frame_sample` | 31/0/80 | 22/4/32 | – | 16/0/0 |
| `dem` | 0/0/10 | 3/0/7 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 3/0/7 | 3/0/7 | – | – |
| `dem_first` | 13/0/17 | 7/2/21 | – | – |
| `dem_sample` | 26/5/60 | 11/3/34 | – | – |
| `measure_sample` | 10/2/99 | – | – | 16/0/0 |
| `one_shot` | 0/0/12 | – | – | 4/0/0 |
| `one_shot_again` | 0/0/12 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 3/0/7 | – |
| `decode` | – | – | 36/7/1 | – |
| **All** | 91/8/352 | 73/12/135 | 39/7/8 | 48/0/0 |
