# Wins, level results and losses by step

The order is **won / level / lost** for SDIM. The margin is 3% in both orders. Each cell counts comparisons, and a dash indicates no qualifying pair. The steps include different batch sizes and output formats. The [CSV](by-step.csv) includes missing values and one-order counts. The [method and build IDs](README.md) apply throughout.

## Archived grid rules

### First calls (782/12/89)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 9/0/1 | – |
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 3/0/9 | 4/0/8 | – | 4/0/0 |
| `frame_setup` | 12/0/0 | 12/0/0 | – | 4/0/0 |
| `frame_first` | 36/0/0 | 36/0/0 | – | – |
| `frame_sample` | 111/0/0 | 79/1/33 | – | 16/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 10/0/0 | 7/0/3 | – | – |
| `dem_first` | 30/0/0 | 22/0/8 | – | – |
| `dem_sample` | 91/0/0 | 76/7/10 | – | – |
| `measure_sample` | 111/0/0 | – | – | 16/0/0 |
| `one_shot` | 6/2/4 | – | – | 4/0/0 |
| `one_shot_again` | 6/2/4 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 39/0/5 | – |
| **All** | 426/4/21 | 250/8/62 | 58/0/6 | 48/0/0 |

Excluded 9 missing SDIM timings and 0 one-order results across Stim dem_sample (1), Stim frame_sample (1), Stim measure_sample (1), xtim dem_sample (3), xtim frame_sample (3).

### Peak memory (302/21/450)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 0/0/12 | 4/0/8 | – | 4/0/0 |
| `frame_setup` | 0/0/12 | 8/0/4 | – | 4/0/0 |
| `frame_first` | 8/1/27 | 24/0/12 | – | – |
| `frame_sample` | 31/1/79 | 38/0/20 | – | 16/0/0 |
| `dem` | 0/1/9 | 4/0/6 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 3/0/7 | 4/0/6 | – | – |
| `dem_first` | 14/0/16 | 11/2/17 | – | – |
| `dem_sample` | 33/1/57 | 15/7/26 | – | – |
| `measure_sample` | 11/2/98 | – | – | 16/0/0 |
| `one_shot` | 0/0/12 | – | – | 4/0/0 |
| `one_shot_again` | 0/0/12 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 3/2/5 | – |
| `decode` | – | – | 39/4/1 | – |
| **All** | 100/6/345 | 112/9/99 | 42/6/6 | 48/0/0 |

## Five values per tool in each order

These tables require five fresh measurements from each tool in each order. Every successful first-call record met this condition. The scored rows coincide with those above. The separate warm check is excluded.

### First calls (782/12/89)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `script` | – | – | 9/0/1 | – |
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 3/0/9 | 4/0/8 | – | 4/0/0 |
| `frame_setup` | 12/0/0 | 12/0/0 | – | 4/0/0 |
| `frame_first` | 36/0/0 | 36/0/0 | – | – |
| `frame_sample` | 111/0/0 | 79/1/33 | – | 16/0/0 |
| `dem` | 10/0/0 | 10/0/0 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 10/0/0 | 7/0/3 | – | – |
| `dem_first` | 30/0/0 | 22/0/8 | – | – |
| `dem_sample` | 91/0/0 | 76/7/10 | – | – |
| `measure_sample` | 111/0/0 | – | – | 16/0/0 |
| `one_shot` | 6/2/4 | – | – | 4/0/0 |
| `one_shot_again` | 6/2/4 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 10/0/0 | – |
| `decode` | – | – | 39/0/5 | – |
| **All** | 426/4/21 | 250/8/62 | 58/0/6 | 48/0/0 |

### Peak memory (302/21/450)

| Step | Stim | xtim | PyMatching | QuickQudits |
|---|---:|---:|---:|---:|
| `read` | 0/0/2 | 2/0/0 | – | – |
| `build` | 0/0/12 | 4/0/8 | – | 4/0/0 |
| `frame_setup` | 0/0/12 | 8/0/4 | – | 4/0/0 |
| `frame_first` | 8/1/27 | 24/0/12 | – | – |
| `frame_sample` | 31/1/79 | 38/0/20 | – | 16/0/0 |
| `dem` | 0/1/9 | 4/0/6 | – | – |
| `loop_dem` | 0/0/2 | 2/0/0 | – | – |
| `dem_setup` | 3/0/7 | 4/0/6 | – | – |
| `dem_first` | 14/0/16 | 11/2/17 | – | – |
| `dem_sample` | 33/1/57 | 15/7/26 | – | – |
| `measure_sample` | 11/2/98 | – | – | 16/0/0 |
| `one_shot` | 0/0/12 | – | – | 4/0/0 |
| `one_shot_again` | 0/0/12 | – | – | 4/0/0 |
| `decoder_setup` | – | – | 3/2/5 | – |
| `decode` | – | – | 39/4/1 | – |
| **All** | 100/6/345 | 112/9/99 | 42/6/6 | 48/0/0 |
