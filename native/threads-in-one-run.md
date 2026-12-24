# Threads inside one run

Can one run of a large circuit use several threads? This page has the measurements that the split is based on.
They are from a machine with 4 cores (Xeon, 2.3 GHz, AVX-512, 2 MB of L2 per core and a shared L3), one shot from
arrays, before any kernel had threads.

## Where the time goes

"Random" is 30 layers of H, P and n/2 CNOT, then a measurement of all qudits. "Mid" is the same with 12 layers, and
each measures one qudit in ten. The surface codes have 5 rounds with resets. The last two columns say how much longer
a run takes when 2 or 4 copies of it run at once, each on its own core. That is the part that memory limits.

| circuit | q | ms | gates | passes | rest | 2 copies | 4 copies |
| --- | --- | --- | --- | --- | --- | --- | --- |
| random, n = 1,000 | 2 | 2.6 | 20 % | 50 % | 30 % | 1.00 | 1.5 |
| random, n = 1,000 | 5 | 39 | 18 % | 61 % | 21 % | 1.02 | 1.02 |
| surface code, d = 31 | 2 | 3.3 | 29 % | 26 % | 45 % | 1.04 | 1.2 |
| surface code, d = 31 | 5 | 53 | 16 % | 57 % | 27 % | 1.01 | 1.1 |
| random, n = 10,000 | 2 | 491 | 23 % | 67 % | 10 % | 1.24 | 1.9 |
| random, n = 10,000 | 3 | 16,400 | 5 % | 95 % | 1 % | 1.14 | 1.4 |
| random, n = 10,000 | 5 | 19,900 | 8 % | 88 % | 4 % | 1.17 | 1.3 |
| mid, n = 10,000 | 2 | 1,210 | 9 % | 85 % | 6 % | 1.11 | 1.7 |
| surface code, d = 71 | 2 | 39 | 41 % | 46 % | 13 % | 1.02 | 1.9 |
| surface code, d = 71 | 3 | 584 | 15 % | 77 % | 8 % | 1.16 | 1.4 |
| surface code, d = 71 | 5 | 1,670 | 21 % | 62 % | 17 % | 1.09 | 1.35 |
| random, n = 30,000, 20 layers | 2 | 20,500 | 5 % | 93 % | 2 % | 1.00 | 1.15 |

A pass takes 60 noted outcomes into all columns. "Rest" is the measurements themselves, which have to follow each
other. Gates and passes are 80 % or more of a large run, so that is what threads can share.

## Which split

A small program with the same memory pattern at q = 2 gave these times for one pass and for one CNOT, with 1, 2 and
4 threads. A meeting of 4 threads that wait actively costs about 0.6 us.

| n | pass by columns, ms | by rows, ms | CNOT by columns, ns | by rows, ns |
| --- | --- | --- | --- | --- |
| 1,000 | 0.04, 0.03, 0.02 | 0.04, 0.07, 0.07 | 17, 40, 31 | 17, 60, 52 |
| 3,000 | 0.36, 0.23, 0.15 | 0.36, 0.36, 0.39 | 120, 95, 87 | 119, 118, 92 |
| 10,000 | 7.6, 4.0, 2.6 | 8.0, 5.7, 3.3 | 467, 248, 222 | 440, 321, 261 |
| 30,000 | 136, 58, 37 | 133, 64, 38 | 2520, 1300, 870 | 2490, 1560, 1110 |

"By rows" gives each thread a block of rows of all columns. It needs no meeting between gates, but it is not faster
anywhere. Each thread reads all gates, and its part of a column is short. Smaller blocks that fit the cache don't
help either. "By columns" gives each thread some of the columns, or some of the gates of a layer in which no qudit
occurs twice. The kernels stay as they are, and it also works for columns that store only their filled lines, where
blocks of rows would share the words that say which lines are filled.

* **Passes** are split by columns. The threads take the next few columns as they finish.
* **Gates** between two measurements are sorted into layers, and the gates of a layer are split. A layer with little
  work stays on one thread.
* **Measurements** stay on one thread. The pivot is one column, and the work on many rows waits for the pass.
* **`CliffordTableau.from_circuit`** has tiles of strings that share nothing. The code for threads is there already
  and `from_circuit` does not ask for it.
* **One string through a circuit** (`PauliRun.run`) gets no threads. It takes 0.18 ms at q = 2 and 2.2 to 2.4 ms at
  q = 3 and 5 for 350,000 gates, 0.5 and 7 ns for each. Finding the layers would cost more than it saves.

## What to expect

From the shares above and the times of the small program.

| | 2 threads | 4 threads |
| --- | --- | --- |
| random, n = 1,000, q = 2 | no gain | no gain |
| random, n = 1,000, q = 5 | 1.5 | 2 |
| random, n = 10,000, q = 2 | 1.8 | 2.3 |
| random, n = 10,000, q = 5 | 1.8 | 2.8 |
| surface code, d = 71, q = 2 | 1.6 | 2 |
| random, n = 30,000, q = 2 | 1.9 | 3.5 |
| `from_circuit`, n = 10,000, measured, q = 2, 3, 5 | 1.9, 1.8, 1.7 | 1.9, 2.6, 2.3 |
