# Wins, level results and losses by step

The order is **won / level / lost** for SDIM. The margin is 3% in both orders. Each cell counts comparisons, and a dash indicates no qualifying pair. The steps include different batch sizes and output formats. The [CSV](by-step.csv) includes missing values and one-order counts. The [method and build IDs](README.md) apply throughout.

## Archived grid rules

### First calls (716/16/151)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 9/0/1 | – |
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 8/0/4 | 10/1/1 | – | 4/0/0 |
| `frame_setup` | 12/0/0 | 12/0/0 | – | 4/0/0 |
| `frame_first` | 32/0/4 | 36/0/0 | – | – |
| `frame_sample` | 93/3/15 | 80/3/30 | – | 16/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 7/0/3 | 7/1/2 | – | – |
| `dem_first` | 25/0/5 | 22/0/8 | – | – |
| `dem_sample` | 91/0/0 | 79/4/10 | – | – |
| `measure_sample` | 58/2/51 | – | – | 16/0/0 |
| `one_shot` | 7/1/4 | – | – | 4/0/0 |
| `one_shot_again` | 7/1/4 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 39/0/5 | – |
| **All** | 350/7/94 | 260/9/51 | 58/0/6 | 48/0/0 |

Excluded 9 missing SDIM timings and 0 one-order results across Stim dem_sample (1), Stim frame_sample (1), Stim measure_sample (1), xtim dem_sample (3), xtim frame_sample (3).

### Peak memory (285/28/460)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 0/1/11 | 3/1/8 | – | 4/0/0 |
| `frame_setup` | 0/0/12 | 8/0/4 | – | 4/0/0 |
| `frame_first` | 8/0/28 | 24/0/12 | – | – |
| `frame_sample` | 31/0/80 | 36/2/20 | – | 16/0/0 |
| `dem` | 0/1/9 | 3/0/7 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 3/0/7 | 3/0/7 | – | – |
| `dem_first` | 13/1/16 | 9/0/21 | – | – |
| `dem_sample` | 31/9/51 | 10/4/34 | – | – |
| `measure_sample` | 11/1/99 | – | – | 16/0/0 |
| `one_shot` | 0/0/12 | – | – | 4/0/0 |
| `one_shot_again` | 0/0/12 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 3/2/5 | – |
| `decode` | – | – | 37/6/1 | – |
| **All** | 97/13/341 | 100/7/113 | 40/8/6 | 48/0/0 |

## Five values per tool in each order

One-shot means and measurements stopped early stay in the preceding tables. The tables below require five values for each tool in each order. They overlap the preceding tables.

### First calls (716/16/151)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 9/0/1 | – |
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 8/0/4 | 10/1/1 | – | 4/0/0 |
| `frame_setup` | 12/0/0 | 12/0/0 | – | 4/0/0 |
| `frame_first` | 32/0/4 | 36/0/0 | – | – |
| `frame_sample` | 93/3/15 | 80/3/30 | – | 16/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 7/0/3 | 7/1/2 | – | – |
| `dem_first` | 25/0/5 | 22/0/8 | – | – |
| `dem_sample` | 91/0/0 | 79/4/10 | – | – |
| `measure_sample` | 58/2/51 | – | – | 16/0/0 |
| `one_shot` | 7/1/4 | – | – | 4/0/0 |
| `one_shot_again` | 7/1/4 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 39/0/5 | – |
| **All** | 350/7/94 | 260/9/51 | 58/0/6 | 48/0/0 |

### Peak memory (285/28/460)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 0/1/11 | 3/1/8 | – | 4/0/0 |
| `frame_setup` | 0/0/12 | 8/0/4 | – | 4/0/0 |
| `frame_first` | 8/0/28 | 24/0/12 | – | – |
| `frame_sample` | 31/0/80 | 36/2/20 | – | 16/0/0 |
| `dem` | 0/1/9 | 3/0/7 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 3/0/7 | 3/0/7 | – | – |
| `dem_first` | 13/1/16 | 9/0/21 | – | – |
| `dem_sample` | 31/9/51 | 10/4/34 | – | – |
| `measure_sample` | 11/1/99 | – | – | 16/0/0 |
| `one_shot` | 0/0/12 | – | – | 4/0/0 |
| `one_shot_again` | 0/0/12 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 3/2/5 | – |
| `decode` | – | – | 37/6/1 | – |
| **All** | 97/13/341 | 100/7/113 | 40/8/6 | 48/0/0 |
