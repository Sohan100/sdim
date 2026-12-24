# What is loaded before the call, MiB, sdim 23ef0c6a

One new process per tool and step, page cache dropped, median of 5. The call is on a three qubit repetition code, so little of this is the circuit's own data. The extension is the tool's own compiled file. Other libraries are the other compiled files the step maps (for sdim libstdc++, and Stim's extension in decode). Package modules is everything else the imports and the call add. PyMatching imports Matplotlib, so its package modules include it, and so do sdim's in decoder_setup. The grid harness column is the benchmark's own code and is the same for all.

| tool | step | Python | NumPy | grid harness | package modules | extension | other libraries | total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| sdim | build | 14.4 | 15.2 | 0.8 | 3.9 | 4.5 | 1.8 | 40.7 |
| stim | build | 14.2 | 14.6 | 0.8 | 1.5 | 3.2 | 0.0 | 34.2 |
| xtim | build | 14.4 | 14.4 | 0.8 | 4.6 | 1.6 | 0.1 | 35.9 |
| sdim | dem | 14.5 | 15.4 | 0.8 | 7.0 | 4.7 | 2.0 | 44.4 |
| stim | dem | 14.2 | 14.7 | 0.8 | 1.5 | 3.3 | 0.0 | 34.6 |
| xtim | dem | 14.4 | 14.5 | 0.8 | 4.6 | 3.7 | 0.2 | 38.2 |
| sdim | dem_setup | 14.4 | 15.3 | 0.8 | 7.0 | 5.2 | 2.0 | 44.9 |
| stim | dem_setup | 14.1 | 14.7 | 0.8 | 1.6 | 3.4 | 0.1 | 34.8 |
| xtim | dem_setup | 14.4 | 14.6 | 0.8 | 4.8 | 4.6 | 0.2 | 39.3 |
| sdim | decoder_setup | 14.5 | 15.4 | 0.8 | 38.8 | 4.8 | 7.2 | 81.5 |
| pymatching | decoder_setup | 14.4 | 15.4 | 0.8 | 33.9 | 4.1 | 6.2 | 74.9 |
| sdim | decode | 14.4 | 15.5 | 0.8 | 10.3 | 4.9 | 5.4 | 51.3 |
| pymatching | decode | 14.4 | 15.4 | 0.8 | 34.1 | 4.1 | 6.3 | 75.2 |
