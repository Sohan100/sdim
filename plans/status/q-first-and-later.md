# First and later calls compared with q = 2

These measurements use 51fc1caae9bfb9e7f4ea42cb53373dda2b027fe5 with the native extension and the benchmark in f99096847047ca0715055493579a1a2307c0aae8. CPython 3.13 ran on a pinned CPU with compiled bytecode. Each cell used five fresh processes. These are within-version comparisons across dimensions.

Each entry gives **first / later** in microseconds. The first value is the median first call across fresh interpreters. The later value is the median across interpreters of each interpreter’s median for calls 2–10. **Bold** marks a time more than 5% above q = 2. This threshold screens timing differences without establishing statistical significance.

A single route label covers both periods. An arrow separates the first route from later routes. A plus sign lists distinct later routes in order of appearance. Routes come from a separate untimed Python trace. A shared label can hide different internal work. A dash means that comparison falls outside the table.

## Different reported route

27 comparisons across 14 steps. The largest ratios are both in `tableau` at q = 2147483646, which took 22.60× as long on the first call and 32.93× as long later.

| Step | Route at q = 2 | Route at listed q | q = 2 | q = 3 | q = 2147483647 | q = 6 | q = 2147483646 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cli_sample` | direct text bytes | command parser | 3154.641 / 291.130 | — | **36522.511** / **8741.404** | — | — |
| `tableau_text` | `_one_shot_row` | `_one_shot_row` → tableau row from store | 158.005 / 13.185 | **172.532** / **44.025** | 163.144 / **45.177** | — | — |
| `measure_text` | `_text_row` → `_core_plan` + reused record plan | `_core_plan` → reused record plan | 202.881 / 6.362 | **368.128** / **8.346** | **401.353** / **15.470** | — | — |
| `simulate` | `_symbol_shot` | general simulation | 155.820 / 33.264 | — | — | **990.155** / **79.573** | **1182.045** / **176.620** |
| `tableau` | `_one_shot_row` | general tableau | 51.008 / 5.049 | — | — | **966.230** / **69.143** | **1153.008** / **166.240** |
| `measure_one` | `_core_plan` → reused record plan | `first_plan` → `few_records` | 410.801 / 5.591 | — | — | **1584.410** / **19.668** | **2136.131** / **20.770** |
| `measure_noisy` | `_core_plan` → reused record plan | `few_records` | 481.136 / 8.867 | — | — | **1681.747** / **32.883** | **2251.713** / **32.532** |
| `measure_batch` | `_core_plan` → `few_records` + reused record plan | `record_sampler` → `few_records` | 932.675 / 50.978 | — | — | **2209.091** / **186.219** | **3050.111** / **249.591** |
| `measure_auto` | `_core_plan` → `few_records` + reused record plan | `record_sampler` → `few_records` | 681.211 / 32.953 | — | — | **1886.912** / **96.786** | **2809.547** / **155.699** |
| `xdem_sample` | `_lane_call` | `draw_walk` | 214.052 / 13.356 | 204.824 / **25.690** | 206.377 / **26.300** | — | — |
| `xdem_one` | `_first_call` | `draw_walk` → `_draw_rows` | 139.448 / 6.042 | **359.752** / 3.056 | **359.883** / 3.076 | — | — |
| `xdem_batch` | `_first_call` → `_first_call` + `_lane_call` | `draw_walk` | 154.678 / 15.480 | **375.493** / **24.768** | **369.501** / **26.671** | — | — |
| `matching_decode` | `_decode_few` | `_decode_blocks` | 4723.881 / 731.588 | **11086.305** / **7633.290** | **11657.354** / **8243.995** | — | — |
| `matching_study` | `_decode_few` | `_decode_blocks` | 9251.153 / 2453.932 | **16052.953** / **8294.081** | **25413.847** / **13045.716** | — | — |

The direct CLI byte writer requires a prime below 128. Composite stabilizers bypass the one-shot prime path. The extended sampler’s bit lanes require q = 2. Its first call cannot rotate axes above q = 2, and direct rows require uint8 or int64. Multi-valued syndromes require lifting after matching.

## Same reported route, over 5% slower on at least one timing

59 comparisons across 25 steps. The largest first-call ratio is 3.72× for `dem_sample` at q = 2147483646. The largest later ratio is 4.39× for `measure_batch` at q = 2147483647.

| Step | Shared route | q = 2 | q = 3 | q = 2147483647 | q = 6 | q = 2147483646 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `build` | `Circuit.add_gates` | 271.352 / 138.546 | **301.721** / 145.299 | — | — | **285.740** / 142.595 |
| `read_flat` | `_from_stim_native` | 48.654 / 27.573 | — | **117.957** / 27.092 | — | — |
| `read_loop` | `_from_stim_native` | 27.493 / 10.310 | **28.945** / 10.731 | **95.414** / 10.380 | — | — |
| `simulate_text` | `_text_shot` → `_text_shot` + `_symbol_shot` | 172.603 / 54.636 | **261.944** / **60.055** | **264.118** / **70.306** | — | — |
| `simulate` | `_symbol_shot` | 155.820 / 33.264 | **172.422** / 29.065 | **174.766** / 30.338 | — | — |
| `tableau` | `_one_shot_row` | 51.008 / 5.049 | **69.895** / **7.985** | **73.692** / **7.995** | — | — |
| `measure_one` | `_core_plan` → reused record plan | 410.801 / 5.591 | 397.275 / **5.951** | 403.817 / **6.152** | — | — |
| `measure_noisy` | `_core_plan` → reused record plan | 481.136 / 8.867 | 497.949 / **12.474** | **528.517** / **11.522** | — | — |
| `measure_batch` | `_core_plan` → `few_records` + reused record plan | 932.675 / 50.978 | **1083.155** / **168.003** | **1366.720** / **223.650** | — | — |
| `measure_auto` | `_core_plan` → `few_records` + reused record plan | 681.211 / 32.953 | **767.067** / **67.861** | **1144.563** / **127.416** | — | — |
| `frame_one` | short forward frame | 244.861 / 15.139 | **274.398** / **18.826** | **444.435** / **42.231** | **297.723** / **21.041** | **434.757** / **45.167** |
| `frame_batch` | forward frame → forward frame + short forward frame | 1011.016 / 27.123 | 1032.157 / **36.911** | **1142.329** / **37.272** | 427.723 / **36.991** | 528.327 / **39.005** |
| `frame_large` | forward frame | 1314.569 / 158.144 | **1523.712** / **407.574** | **2162.211** / **372.016** | 949.869 / **384.550** | **1532.950** / **376.895** |
| `frame_dem` | build DEM → no rebuild seen | 3009.832 / 57.270 | 3066.331 / **65.415** | **3192.274** / **67.380** | — | — |
| `dem_build` | backward store sweep → backward store sweep + reused compilation | 408.196 / 29.537 | 413.165 / **35.488** | **481.026** / **93.119** | — | — |
| `dem_lines` | line expansion | 328458.682 / 368.729 | 331921.877 / **553.515** | — | — | — |
| `dem_shift_lines` | line expansion | 354766.891 / 120.451 | — | 344561.241 / **194.064** | — | — |
| `dem_generators` | generators | 331726.561 / 110.252 | **356398.772** / **116.404** | 344636.656 / **190.667** | — | — |
| `dem_compile` | compile sampler | 126.794 / 7.956 | **168.284** / **20.279** | **282.974** / **20.069** | **136.342** / **19.437** | **147.514** / **19.889** |
| `dem_one` | event stream | 40.808 / 2.535 | **43.373** / **2.696** | **53.303** / **2.776** | **44.556** / **2.745** | **50.838** / **2.745** |
| `dem_sample` | event stream | 62.090 / 11.963 | **87.117** / **17.504** | **214.352** / **18.966** | **87.649** / **18.356** | **230.684** / **18.145** |
| `dem_sparse` | event stream | 151.712 / 30.248 | **174.596** / **33.785** | **210.254** / **33.324** | **175.047** / **37.401** | **209.673** / **33.976** |
| `xdem_build` | `_native_compile` | 655.972 / 245.002 | — | **758.168** / **364.551** | — | — |
| `xdem_circuit` | `_native_compile` | 442.051 / 108.299 | — | **478.861** / **172.612** | — | — |
| `union_find_study` | `decode_shots_sparse` | 5392.287 / 989.975 | **6510.850** / **1309.891** | **10924.374** / **1260.134** | — | — |

Of 164 target cells, 107 have timings and 57 are unavailable. The 21 omitted timed comparisons share the baseline route. Neither time exceeds 105% of its q = 2 value.

## All 117 unavailable cells across the ten dimensions

The current definitions exclude 54 cells. Another 60 lack composite support in the current APIs or algorithms. Three prime cases hit an output cap. The benchmark skips the definition and Shepherd cases by design. The other rows reflect diagnostics from attempted calls.

Composite q covers 4, 6, 36 and 2147483646. Above 2 covers all nine other dimensions.

| Category | Steps | q | Cells | Reason |
| --- | --- | --- | ---: | --- |
| Definition | `frame_packed`, `dem_packed` | Above 2 | 18 | One bit per result can encode only two values. |
| Definition | `xdem_build`, `xdem_compile`, `xdem_sample`, `xdem_circuit`, `xdem_one`, `xdem_batch` | Composite | 24 | The T gate in this fixture is defined only at prime q. |
| Definition | `dem_lines`, `dem_shift_lines`, `dem_generators` | Composite | 12 | The independent line decomposition and generator basis assume a field. |
| Support | `read_flat`, `read_loop`, `simulate_text`, `tableau_text`, `measure_text` | Composite | 20 | The text reader rejects composite q, including during fixture setup. |
| Support | `cli_sample`, `cli_detect`, `cli_analyze` | Composite | 12 | The CLI rejects the dimension before work starts. Analysis also needs a suitable export format. |
| Support | `frame_dem` | Composite | 4 | The program rejects the DEM method. This is separate from constructing and drawing from a DEM directly. |
| Support | `matching_setup`, `matching_decode`, `matching_study`, `union_find_setup`, `union_find_decode`, `union_find_study` | Composite | 24 | Shepherd currently restricts tasks to primes. Both decoders use field arithmetic. Composite support requires more than removing the guard. |
| Output limit | `dem_lines` | 101, 65537, 2147483647 | 3 | One mechanism exceeds the default 1,000,000-line cap. Compact DEM construction succeeded. |
