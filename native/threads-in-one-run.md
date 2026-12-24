# Threads inside one run

Can one run of a large circuit use several threads? This page has the measurements that the split is based on.
They are from a machine with 4 cores (Xeon, 2.3 GHz, AVX-512, 2 MB of L2 per core and a shared L3), one shot from
arrays, before any kernel had threads. The times with threads are at the end.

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
  work stays on one thread, and so do columns that fit the cache of one core.
* **Measurements** stay on one thread. The pivot is one column, and the work on many rows waits for the pass.
* **`CliffordTableau.from_circuit`** has tiles of strings that share nothing. The code for threads is there already,
  and `from_circuit` now asks for it when one thread would take 3 ms or more.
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

## How it works

`thread_count()` in `sdim/_lazy_jit.py` gives the number of threads, as for the samplers. `symbol_run.cpp` starts them
at the first pass or window of gates that has enough work, 120 us for a pass. A run that never has one starts none.

`run_team.hpp` keeps them for the whole run. A thread that waits looks for work for 200 us and then sleeps. A part
doesn't wait for a thread that has not woken up yet. If a thread does not start, the others do the work.

Each thread has a `Hand` with its own free lines for columns that store only their filled lines. When there are too few
left, it stops before the next column. The caller then gets more memory and the threads go on. So no thread but the
caller ever asks for memory. A new thread that runs out of it would end the process, since even its first exception
needs some.

The caller looks for signals about every 0.1 s, with one thread too, and never while the other threads have work. Ctrl+C
then ends the run. A Python signal handler can also call `os.fork()` there. The new process doesn't have the threads, so it
leaves the old team alone and starts its own.

Several callers can each have a run at once. The process counts the runs that share work, and each run takes the number
of threads divided by this count, at least 1. A run gives threads back when others come and gets no more when they end.
With 4 threads allowed, 4 callers at once take as long as with 1 thread each, and 2 callers take 0.6 to 0.9 of that.
`CliffordTableau.from_circuit` and the samplers are not in the count.

A column gets the same changes in the same order from whichever thread has it, and one thread draws all outcomes. So the
bytes are the same for any number of threads. `tests/test_threads_in_one_run.py` checks this for 1, 2, 3, 4 and 7
threads. `symbol_shared_work(0)` makes threads share everything there, so that small circuits go this way too.

## What came out

Least of 3 to 25 runs, in ms, with 1, 2 and 4 threads. The two rows with n = 10,000 are the least of several series.

| circuit | q | 1 thread | 2 | 4 | gain with 4 |
| --- | --- | --- | --- | --- | --- |
| random, n = 1,000 | 2 | 2.53 | 2.49 | 2.54 | 1.0 |
| random, n = 1,000 | 3 | 29.37 | 22.01 | 14.47 | 2.0 |
| random, n = 1,000 | 5 | 39.56 | 30.05 | 24.30 | 1.6 |
| random, n = 1,000 | 65537 | 168.62 | 110.40 | 82.23 | 2.1 |
| random, n = 2,000 | 2 | 8.26 | 8.22 | 8.28 | 1.0 |
| random, n = 3,000 | 2 | 22.79 | 19.80 | 17.65 | 1.3 |
| random, n = 3,000 | 3 | 562.79 | 317.64 | 172.27 | 3.3 |
| random, n = 3,000 | 5 | 680.38 | 422.00 | 262.32 | 2.6 |
| surface code, d = 31, 5 rounds | 2 | 2.81 | 2.82 | 2.80 | 1.0 |
| surface code, d = 31, 5 rounds | 3 | 30.57 | 25.98 | 19.68 | 1.6 |
| surface code, d = 31, 5 rounds | 5 | 54.70 | 43.23 | 34.67 | 1.6 |
| surface code, d = 45, 5 rounds | 2 | 8.51 | 8.48 | 8.46 | 1.0 |
| surface code, d = 71, 5 rounds | 2 | 39.14 | 31.67 | 25.88 | 1.5 |
| surface code, d = 71, 5 rounds | 3 | 682 | 411 | 297 | 2.3 |
| surface code, d = 71, 5 rounds | 5 | 1985 | 1305 | 861 | 2.3 |
| random, n = 10,000 | 2 | 459 | 314 | 190 | 2.4 |
| random, n = 10,000, 10 % measured per layer | 2 | 1136 | 612 | 315 | 3.6 |
| random, n = 30,000 | 2 | 23655 | 12592 | 6871 | 3.4 |

Other programs share the memory of this machine, and the rows with n = 10,000 depend on that. One thread took 459 to
899 ms for the first of them, before this change too. In rounds with busy neighbours 4 threads were 3 to 5 times as fast
as one. The table has the quiet times.

`from_circuit` for the same random circuits, in ms:

| n | q | 1 thread | 2 | 4 | gain with 4 |
| --- | --- | --- | --- | --- | --- |
| 3,000 | 2 | 4.7 | 3.4 | 2.6 | 1.8 |
| 3,000 | 5 | 35 | 19 | 11 | 3.2 |
| 3,000 | 65537 | 152 | 75 | 47 | 3.2 |
| 10,000 | 2 | 49 | 31 | 17 | 2.9 |
| 10,000 | 3 | 287 | 177 | 95 | 3.0 |
| 10,000 | 5 | 629 | 331 | 164 | 3.8 |

With one thread, runs of 1 ms and more take the same time as before within the noise. A run of 2 to 10 us takes up to
0.1 us longer, 1.5 % in the middle.
