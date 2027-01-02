# A decoder graph that stores one period

This page began as a plan. Union-find and matching on the short graph are built since then, behind
internal names (`shepherd/src/shepherd/decoders/_folded.py`). A circuit with a `REPEAT` leads to them through
`_from_circuit.py` beside it (see [below](#from-a-circuit)). No public call uses either yet. The section
"What is built" has their measurements and what is missing. The section "What we expect" keeps the
estimates from before.

Setting up a decoder for a long memory experiment builds the graph of every round today. The rounds
in the middle are all the same, so we want to pay for one period only. The target is a d = 5 surface
code with 1,000,000 rounds, ready to decode in less than 10 ms, with set-up memory that does not
grow with the rounds. Here d is the code distance and q the qudit dimension.

The plan in short:

1. Keep the graph of a short experiment: the head, a few periods and the tail. We call it the piece.
   It is an ordinary flat graph of about 4d rounds.
2. Slide the events of a long shot through the piece by whole periods.
3. Finish a cluster when it can no longer meet anything outside the piece. Carry the others on.

For matching the promise is a solution of least weight, always, and the prediction of the flat graph
wherever the least weight belongs to one class of corrections. Ties take what PyMatching gives on the
piece. The same row always gets the same prediction, whatever rows come with it.

The kernels keep their lists. The flat path changes in one place only. Matching on a very long flat graph has a
guard now against shots that PyMatching never returned from (see [below](#very-long-flat-graphs)).

## What is built

`FoldedUnionFind` and `FoldedMatching` take a function that compiles the model with k passes. They
compile k and k + 1 passes and check bit for bit that the two differ by exactly one period, and that
enough detectors in the middle repeat. If not, they refuse, and the caller has to use the flat graph.
The kernels are `Slider` in `native/src/decode_growth.cpp` and `MatchSlider` in
`native/src/decode_match_folded.cpp`. The second one uses the matcher of `native/src/match_kernel.hpp`, which
the flat decoder uses too. Ctrl+C stops both.

One shot of 1,000,000 rounds at p = 0.001, on one thread, median of three runs. The set-up starts from the
texts of 12 and 13 passes in a warm process, and writing the texts is not in it. The memory is the
largest growth while the shot is decoded, without its events. The shot is one of 100,000 rounds repeated ten times.
The base commit of this table and of the others up to "Checks" is 4a68282d, with AVX-512.

| decoder | d | q | piece | set-up, ms | events | shot, s | MiB |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| union-find | 5 | 2 | 64 | 3.7 | 380,510 | 0.11 | 12 |
| union-find | 5 | 3 | 64 | 3.8 | 446,510 | 0.16 | 12 |
| union-find | 11 | 2 | 64 | 15 | 2,114,940 | 0.73 | 137 |
| union-find | 11 | 3 | 64 | 16 | 2,503,000 | 0.98 | 145 |
| matching | 5 | 2 | 80 | 19 | 380,510 | 0.07 | 17 |
| matching | 5 | 3 | 24 | 8.4 | 446,510 | 0.44 | 53 |
| matching | 11 | 2 | 80 | 99 | 2,114,940 | 0.52 | 120 |
| matching | 11 | 3 | 60 | 70 | 2,503,000 | 9.9 | 264 |

The target of 10 ms at d = 5 holds for union-find and for matching at q = 3. Matching at q = 2 takes 19 ms.
A piece of 20 passes took 8 ms, but on a d = 7 code with biased noise each event then took 95 % longer. The
set-up itself takes at most 31 MiB. The rest grows with the events of the shot, and for matching at q = 3
with a second graph of twice the length.

For the comparison below we drew 27 shots at q = 2 and 20 at q = 3, all of 1,000,000 rounds.
We cut them at stretches of 14 or more rounds without an event, and the flat graph of
2,000 rounds decoded the pieces. Union-find agreed on all 27 shots at q = 2 and all 20 at q = 3, and
matching on all 27 at q = 2. At q = 3 matching gave another prediction on 3 of 20 shots, each time in
one piece. The first matching pass weighed the same on both graphs there. Two of the three took other
edges, and one took the same edges and lifted them otherwise.

### The length of the piece

Four things set the length. All of them come from the model and not from the shots, so equal rows keep equal
predictions.

1. A window has a fixed cost, about that of decoding 16 passes. It is the passes that two windows share and
   the start of the kernel. So union-find gets at least 64 passes, where this is a quarter at most.
   Matching at q = 2 decodes a pass faster and gets at least 80.
2. When more detectors fire, the clusters reach further and more of them meet the end of a window. We
   compute the share of detectors of one period that fire from the probabilities of the model. On the circuits
   of the tests it is within 10 % of the measured share. The piece gets 1,000 passes times that share.
3. A small code has few events in a pass, and its tables fit in the cache at any length. So the piece has at
   least 5,000 edges.
4. No piece has more than 160 passes. Beyond that we saw little gain, and the set-up grows.

The next table shows how much slower the rule's piece is than the best one of 40, 56, 80, 112, 160 and 224
passes, with 10,000 rounds and one thread. The rule's length is in brackets. We found the numbers above
at p = 0.001 and 0.008. The rates 0.0003 and 0.004 and the toric code came after that and are a check.

| decoder | q | code | p = 0.0003 | 0.001 | 0.004 | 0.008 |
| :-- | --: | :-- | --: | --: | --: | --: |
| union-find | 2 | repetition d = 9 | 9 to 20 % (160) | 4 % (160) | 3 % (160) | 0 % (160) |
| union-find | 2 | surface d = 3 | 7 % (160) | 1 % (160) | 1 % (160) | 1 % (160) |
| union-find | 2 | surface d = 5 | 3 % (64) | 7 % (64) | 8 % (64) | 3 % (113) |
| union-find | 2 | surface d = 7, biased | 0 % (64) | 8 % (64) | 3 % (70) | 9 % (125) |
| union-find | 2 | surface d = 11 | 1 % (64) | 1 % (64) | 2 % (67) | 1 % (125) |
| union-find | 2 | toric d = 6 | 0 % (64) | 2 % (64) | 3 % (65) | 7 % (122) |
| union-find | 2 | toric d = 10 | 6 % (64) |  | 2 % (65) |  |
| union-find | 3 | repetition d = 9 | 10 % (160) |  | 1 % (160) |  |
| union-find | 3 | surface d = 3 | 1 % (160) |  | 1 % (160) |  |
| union-find | 3 | surface d = 5 | 2 % (64) |  | 4 % (71) |  |
| union-find | 3 | surface d = 7, biased | 2 % (64) |  | 4 % (72) |  |
| union-find | 3 | surface d = 11 | 3 % (64) |  | 2 % (80) |  |
| matching | 2 | repetition d = 9 | 3 % (160) | 5 % (160) | 1 % (160) | 2 % (160) |
| matching | 2 | surface d = 3 | 4 % (160) | 8 % (160) | 1 % (160) | 2 % (160) |
| matching | 2 | surface d = 5 | 10 % (80) | 6 % (80) | 4 % (80) | 5 % (113) |
| matching | 2 | surface d = 7, biased | 6 % (80) | 4 % (80) | 4 % (80) | 5 % (125) |
| matching | 2 | surface d = 11 | 3 % (80) | 0 % (80) | 7 % (80) | 6 % (125) |
| matching | 2 | toric d = 6 | 5 % (80) | 0 % (80) | 0 % (80) | 7 % (122) |
| matching | 2 | toric d = 10 | 3 % (80) |  | 8 % (80) |  |

An empty cell was not measured. One cell is more than 10 % off. The repetition code at p = 0.0003 takes 0.09 us for
each event, and three runs gave 20, 14 and 9 %. The cell of matching on the toric code at p = 0.008 is the median of
five repetitions, which gave 6.2 to 7.3 %. The grid had timed it once before that and gave 227 %.

Matching at q > 2 gets 400 passes times the share, and at least 12 passes for each edge between a
detector and the boundary. Its clusters need more room on both sides, and PyMatching is called for each. On
the surface codes with d = 5 and 7 it was at most 3 % off the best piece, but for 14 % at d = 7 with biased noise
and p = 0.0003.

### When the flat graph stays

For union-find a flat graph that fits in the cache of a core decodes as fast. So a flat model goes to the
short graph only from 100,000 edges on, which is 930 rounds at d = 5 and 160 at d = 11, and from ten times that
when more than 11 % of the detectors fire.

Matching decodes faster on the flat graph at most sizes that we timed. At q = 2 it has the exact kernel's
tables of the whole graph, and the piece is 4 to 39 % slower for each event, but for one cell where it is 4
% faster. So a flat model stays flat while its graph takes less than 1 GiB. We count 1,000 bytes for each
edge, which gives 9,900 rounds at d = 5. A model that is folded already gets the short graph at once.

**At q > 2 use union-find for long circuits.** Matching lifts its corrections there, and two errors that share a
detector leave three events. The third one is matched far away, so the clusters get large. The
table gives us per event at q = 3 and p = 0.001, for the second decoding of one shot.

| d | rounds | events | short graph | flat graph |
| --: | --: | --: | --: | --: |
| 15 | 1,000 | 4,787 | 23 | 24 |
| 17 | 1,000 | 6,126 | 211 | 27 |
| 21 | 500 | 4,616 | 326 | 32 |
| 25 | 300 | 3,861 | 419 | |
| 31 | 300 | 6,129 | 1,557 | |

So for these q a folded model goes to the flat graph
too while that takes less than 1 GiB. Beyond it matching uses the short graph up to 16 edges between a
detector and the boundary. A model with more of them is refused before any work, with an error
that names union-find. A repetition code with d = 81 and 10,000 rounds is such a model, and its flat graph would
need 2.3 GiB. On the short graph a shot of it took 11 s, and the time grew faster than the rounds.

Times on one thread in us per event. "Ready" is the set-up from the texts and the first shot.
All rows use the piece, also where the rule above would stay on the flat graph.

| decoder | d | q | p | rounds | piece | ready, ms | flat ready, ms | piece, us | flat, us |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| union-find | 5 | 2 | 0.001 | 1,000 | 64 | 3.7 | 34 | 0.26 | 0.31 |
| union-find | 5 | 2 | 0.003 | 1,000 | 64 | 4.6 | 38 | 0.47 | 0.48 |
| union-find | 5 | 2 | 0.005 | 1,000 | 74 | 5.2 | 40 | 0.66 | 0.67 |
| union-find | 5 | 3 | 0.005 | 1,000 | 88 | 6.5 | 39 | 0.79 | 0.72 |
| union-find | 5 | 2 | 0.001 | 10,000 | 64 | 5.1 | 404 | 0.26 | 0.72 |
| union-find | 5 | 2 | 0.005 | 10,000 | 74 | 16 | 432 | 0.64 | 1.01 |
| union-find | 11 | 2 | 0.001 | 1,000 | 64 | 15 | 236 | 0.30 | 0.51 |
| union-find | 11 | 2 | 0.005 | 1,000 | 82 | 25 | 245 | 0.79 | 1.06 |
| matching | 5 | 2 | 0.001 | 1,000 | 80 | 20 | 32 | 0.15 | 0.11 |
| matching | 5 | 2 | 0.005 | 1,000 | 80 | 20 | 39 | 0.23 | 0.17 |
| matching | 5 | 2 | 0.001 | 10,000 | 80 | 20 | 409 | 0.15 | 0.15 |
| matching | 5 | 2 | 0.005 | 10,000 | 80 | 25 | 436 | 0.24 | 0.25 |
| matching | 11 | 2 | 0.001 | 1,000 | 80 | 102 | 242 | 0.19 | 0.16 |
| matching | 11 | 2 | 0.005 | 2,000 | 82 | 128 | 530 | 0.39 | 0.30 |
| matching | 11 | 2 | 0.001 | 3,000 | 80 | 98 | 721 | 0.20 | 0.18 |

Two things made the kernels fast. An event near the right end of its window often has its partner in
the next one. Alone it grew over hundreds of detectors, all of which had to be taken back. Now growth
stops at the end of the window, and the cluster waits. After that less than 1 % of the clusters are
taken back in these cells. And matching remembers one dual per event, not the detectors around it.

An early version skipped a cluster that was decoded again when it had as many events as before and held
all of their detectors. That assumed that it also had the same events. It can instead have grown over
the detector of an event that belongs to another cluster, and one random model at q = 7 then gave a
wrong prediction. The shortcut saved no time and is gone, and the model is a test.

Checks:

- Union-find gave the predictions of the flat graph on 85,000 random shots at seven values of q from 2
  to 2147483629, with dense spots, edges over three passes and clusters longer than the piece.
- Matching at q = 2 gave them on 142,000 random shots with random weights, and on every shot with
  coarse weights that the exact kernel proves to have one class of least weight. Where a tied shot
  differed, slightly changed weights gave the prediction of the piece as well.
- At q > 2 the matched edges of the first pass had the weight of the flat matching in all of the 888
  shots of 67,000 that differed. In 687 of them PyMatching took other edges of the same weight. In the
  others the first pass had the same edges, and the order of peeling or a later pass differed.

Ties on rotated surface codes with 60 rounds, without any gap between the events:

| q | d | p | weights | shots | shots with a tie | different from the flat graph |
| --: | --: | --: | :-- | --: | --: | --: |
| 2 | 3 | 0.005 | real | 1,031,250 | 0 | 0 |
| 2 | 3 | 0.005 | all equal | 858,000 | 329,982 | 0 |
| 2 | 3 | 0.005 | 2 levels | 831,500 | 319,503 | 0 |
| 2 | 5 | 0.005 | real | 290,250 | 0 | 0 |
| 2 | 5 | 0.005 | all equal | 198,750 | 68,661 | 60 |
| 2 | 5 | 0.005 | 2 levels | 178,250 | 53,071 | 17 |
| 3 | 3 | 0.005 | real | 259,250 | not counted | 17 |
| 3 | 3 | 0.005 | all equal | 303,500 | not counted | 1 |
| 3 | 5 | 0.003 | real | 51,250 | not counted | 2 |
| 3 | 5 | 0.003 | all equal | 56,750 | not counted | 10 |

A shot counts as tied when the exact kernel can't prove one class, so a few of them may have no tie.

Shots of 60 rounds that differed are tests now, 17 at d = 3 and 2 at d = 5 for q = 3, and 60 at d = 5 for
q = 2 with equal weights. The first matching pass has the weight of the flat one in all of them.

### Who gets which prediction

- A model that is folded already gets the piece (`fitted(..., always=True)`), but for matching at q > 2 while
  the flat graph takes less than 1 GiB. A tie may then fall differently from the flat decoder. It depends on the
  model and the events only, and not on the batch or the number of threads.
- A flat model has to keep its predictions bit for bit (`as_whole=True`). Union-find does. Matching at
  q = 2 does when the kernel proves one class of least weight. A tie gets the answer of the flat graph
  ([mostly without that graph](#a-tie-without-the-whole-graph)). For events so far apart that either decoder may round its weights
  it builds the flat graph once ([below](#clusters-that-are-too-long-for-the-integers)). Matching at q > 2 refuses, and stays on the flat graph.

### Which detectors stand for the passes

A shot is decoded on the short graph moved by some passes, so we have to know which of its detectors are the same in
every pass. We take the longest stretch of detectors whose edges come again one pass later. An earlier version counted
detectors and not edges. Detectors without any edge all look the same, and a long block of them before or behind the
passes was taken for the passes. The events in the real passes were then lost without an error.

Now every choice is checked before a decoder uses it. The model of one more pass has to be the short one with one period
more, bit for bit. On that longer model, each detector before the end of the stretch must have the edges that it has on
the short graph, and each detector from its start on must have them again one pass later. From this the same follows for
any number of passes. If no stretch passes, there is no short graph and the caller gets `NotFolded`. The check looks at
each edge of the short graph a few times and does not depend on the number of rounds.

What it can't see is a model that changes only at some number of rounds that nobody built. The caller promises that all
passes are equal, as a `REPEAT` block does.

### Clusters that are too long for the integers

PyMatching scales the largest weight to 2^24 - 1, counts in halves, and keeps the time of its growth in 32
bits. Version 2.4.0 returned for an event 65 of the largest edges from the boundary and did not return for
one at 66, on the flat graph too. All events grow at once, and one without a partner stops at the boundary.
So the time is at most the longest way to the boundary of any event, and at most the weight of the matching.
Our kernel knows both, and we check them before every call of PyMatching:

- Up to 64 edges a part keeps its full weights. Our kernel reaches as far, so the prediction is that of the flat graph there.
- At q = 2 our kernel already has a matching of least weight for a heavier part. We take its observables.
- Everything else goes through the [guard](#very-long-flat-graphs) of the short graph. It finds out whether PyMatching would
  pass the limit with this part. If not, the part keeps its full weights too, however large our bound was. If so, the
  weights are divided by the smallest power of two for which no shot on this graph can pass it.
- A part can be too far apart even for the distances of our kernel. Then all weights are rounded to whole numbers up to
  2^18, 2^14 or 2^10, and no weight below 1. That is enough for 4,095 edges at 2^18. Beyond the last there is an error.

PyMatching itself scales the largest weight to 2^24 - 1 and rounds, so an edge is wrong by at most 3 parts in 10^8 of it.
Each halving of the weights doubles this. On rounded weights two matchings of nearly the same weight can swap.

A test has events up to 29,000 edges from the only boundary, at q = 2 and 3. With `as_whole` a tie gets the
answer of the flat graph, after the same check.

### Very long flat graphs

The flat graph has the same problem, and commit 511a4eba (version 2.0.2) has it too. A toric code with d = 4 can hang from
about 95 rounds on. We counted the shots there that did not return, 5 s for each at 100 rounds and 20 s at 1,000.
Each row ended after 100,000 shots or 15 minutes. In the last two rows a shot that did return took up to 11.5 s, so a
few of the others may only have been slow:

| d | q | p | rounds | shots | did not return |
|---|---|---|---|---|---|
| 4 | 3 | 0.001 | 100 | 100,000 | 6 |
| 4 | 5 | 0.001 | 100 | 100,000 | 37 |
| 4 | 3 | 0.004 | 100 | 100,000 | 20 |
| 4 | 5 | 0.004 | 100 | 100,000 | 34 |
| 6 | 3 | 0.001 | 100 | 100,000 | 25 |
| 6 | 5 | 0.001 | 100 | 100,000 | 112 |
| 6 | 3 | 0.004 | 100 | 74,805 | 15 |
| 6 | 5 | 0.004 | 100 | 73,728 | 1 |
| 4 | 3 | 0.001 | 1,000 | 264 | 44 |
| 4 | 5 | 0.001 | 1,000 | 189 | 44 |
| 4 | 3 | 0.004 | 1,000 | 132 | 43 |
| 4 | 5 | 0.004 | 1,000 | 222 | 41 |
| 6 | 3 | 0.001 | 1,000 | 119 | 37 |
| 6 | 5 | 0.001 | 1,000 | 100 | 39 |
| 6 | 3 | 0.004 | 1,000 | 135 | 28 |
| 6 | 5 | 0.004 | 1,000 | 387 | 9 |

The time of a shot has a bound. An event without a partner grows until it is done, so it stops at the boundary at
the latest. Without a boundary two such events always lie in different regions, and these meet after half their distance.
Only an odd number of events, which has no matching, makes PyMatching grow over the whole graph.

`_clock.py` takes the bound for the whole graph first. When no shot can pass the limit, nothing changes. On the other
graphs a shot goes through these steps before every pass:

1. An odd number of events in a part without a boundary is refused at once.
2. A second graph has its weights divided by 64 and an additional boundary edge at every detector, as long as the limit.
   The first event that comes to the limit takes such an edge. A matching without one stays below the limit, and
   the shot goes to the flat graph as before.
3. The other shots go to a graph with weights divided by the smallest power of two for which no shot can pass the limit.

We checked this as follows:

- We compared the matchings of the third graph with an exact solver on 32,299 shots past the limit at q = 2. All of them
  had exactly the least weight.
- At q > 2 we compared 1,321 shots past the limit from which PyMatching does return. The predictions were equal.
- On ordinary shots of 13 toric and planar graphs with 300 and 3,000 rounds the third graph gave the matchings of
  the flat one, on every one of 4,744,543 shots.

A shot past the limit always ends, but it can take long. The slowest of 12 shots with d = 4, q = 3, p = 0.001 and 10,000
rounds took about 30 s.

The guard costs time only where it is needed. We decoded 1,000 shots with and without it, one thread, AVX-512, on this branch:

| graph | what the guard does | time |
|---|---|---|
| surface codes up to 100 rounds, toric codes with 10 rounds | nothing | the same within the noise of 2 % |
| toric d = 4 and 6, 100 rounds | step 1 | 0 to 10 % more |
| toric d = 4 and 6, q = 3, 1,000 rounds | all steps | 2.2 times as long for shots below the limit |

`pymatching_keppens` pays more on a ring or a chain, where PyMatching itself needs only 2 to 3 us for a shot. The
time for each shot below the limit, in us:

| graph | q | with the guard | without |
|---|---|---|---|
| ring of 200 detectors, p = 0.01 | 2 | 8.3 | 2.1 |
| ring of 200 detectors, p = 0.01 | 3 | 10.6 | 2.3 |
| chain of 300 detectors, p = 0.01 | 2 | 10.3 | 3.2 |
| chain of 300 detectors, p = 0.01 | 3 | 12.8 | 3.4 |
| toric d = 4, 1,000 rounds, p = 0.001 | 2 | 310 | 207 |
| toric d = 4, 1,000 rounds, p = 0.001 | 3 | 425 | 268 |

### Models with long ways

One shot can need a longer graph than the piece, up to the whole one. We count 1,000 bytes for each edge
first and refuse a graph above 4 GiB, with its size in the error.

### Codes without a boundary

On a toric code every event needs a partner. An event whose partner had another one already grew over the
whole window and then over longer graphs, up to the whole one. A shot of 10,000 rounds at d = 6 and p =
0.004 then took 4 GiB. Now such an event reaches out in steps, first over four of the largest edges, and it
takes in what is near before it reaches further. A cluster with an even number of events is not
always done either. Two of them can be left over when the step ends, and then it reaches further too.

The steps end where the lists of distances end, at 128 of the largest edges between two events. An event may still be
without a partner then. If others are too, the partner is one of them and too far away, and the shot goes to rounded
weights, which reach further. Only when no other event is left can a longer graph help, through an end of the model.
An earlier version began the steps again for an event that waited, and could run forever with two events some 150 rounds
apart. Now each round of the search adds events, puts some off, doubles the reach or starts again, once for the events
that wait and once for each longer graph. A count of the rounds stops it should these rules ever fail. The same shot takes 130 MiB and 0.7 us for each event.
Union-find did not have this problem.

The short graph can have a path to the boundary that the model does not have. When chains swap from pass to pass,
the number of passes decides which chain ends at the boundary. So a path counts only when it stays clear of the
passes that do not repeat, or ends at an end of the model.

We looked for heavier matchings with a search that places 2 to 10 events 3 to 14 steps apart. It covers rings of 4 to 31
checks, toric codes, and open strips and sheets with and without a boundary, at q = 2 and 3. An exact solver gave the
least weight of each shot. On 2,054,100 shots, 323,746 of them with an event that gets past the first radius,
no matching with full weights was heavier. 345 with rounded weights were, by at most 1.2 parts in a million. That was when every
part with a large bound got weights up to 2^18. Since the guard decides about these parts, 327,000 further shots had
no heavier matching, and none of them needed rounded weights. At q = 3, 15 of 242,000 shots on rings of 14 to 40 checks
had another prediction than on the flat graph before that. Now it is 0 of 328,800, which include the same shots.

On 2,800,000 random shots of 40 to 160 passes, on graphs without a boundary at q = 2, both decoders gave the
predictions of the flat graph.

### When a kernel gives up

Each kernel says why it left a shot, and only one reason asks for a longer graph.

- Union-find has a cluster that fits in no graph, or one with too many cells for any graph.
- Matching has a part that fits in no graph. Or a search takes too long, a distance is past the integers, a window
  has more than 1,048,576 events, or an event has no partner at all.

An earlier version took every failed solve of matching for a request for a longer graph and built
graphs up to the whole one in vain, at every q. Union-find told the two apart.

At q > 2 a code without a boundary can have a shot that no matching explains, since three events can add up
to 0. The flat decoder predicts no shift for it, and so does the short graph.

### Detectors that no observable can see

In a memory experiment of a surface code the checks of one basis are half of the detectors, and no edge between them moves the
observable. Their corrections add zero to a prediction. The flat decoders leave them out (`native/src/unread_parts.hpp`), and the
folded ones do so with `native/src/folded_unread.hpp`. The kernels skip these events where they read a shot.

**Which ones.** A part of the short graph may end there and go on in the whole one. It may come to an observable after many passes, or only
in the last one. So the marks are not made for parts of the short graph. Detectors of the passes that are a whole number of passes apart are
one class, and each detector before and behind them is a class of its own. Every edge of the whole graph is an edge of the short
one moved by whole passes, so it joins the same classes there. Joined classes hold whole parts, for any number of passes. If no edge
between them moves an observable, all of them can go. The joined classes can be larger than the real parts, and then a detector
stays that could go.

**What stays.** Everything stays in calls for lines and records, and where the memory of the decoder has a limit, as a cluster that
needs more is an error wherever it is. A part without a path to the boundary stays too, because its events can make a shot
unsolvable. Each detector needs such a path of its own, which we look for from the start, from one pass in the middle and from
the end. In union-find, a part with an edge whose two coefficients don't cancel stays.

**Large clusters.** The flat union-find decoder gives an error for a cluster whose elimination needs 2^31 entries or more, also if no
observable sees it. That takes more than 46,340 detectors. If the model has no more marked detectors than that, nothing has to be checked. Otherwise each shot has
to show that its clusters are smaller. A cluster goes no further from an event than that event is from the
boundary, so the events are cut where two of them are far apart. In a longer stretch we grow only the events of a window, as long as
the short graph, every few hundred passes. We take all detectors around the window for events of clusters that never stop. If the
clusters from before the window don't meet those from behind it, no cluster crosses the window. A stretch where
six windows fail is decoded with the other events.

**Matching.** At q = 2 a shot with very long ways gets rounded weights, so the marks are dropped if a marked detector can be so far
from the boundary that it causes this. Above two each region of a shot is matched alone, so whole regions go away.

### Threads, pickles and lines

Several threads share one decoder and its longer graphs. No lock is held while one is made, so a process
that is forked at that moment can decode. Two threads may then make the same graph twice, and one of the two
equal results stays. Union-find and matching at q = 2 take threads, matching at q > 2 stays on one like the
flat decoder. A pickle has the arrays of the piece and builds the native tables again.
`decode_shots_with_lines` names the lines of the whole model. A union-find shot gets the lines of the flat
decoder, in the order of the edges and not of the growth.

Times with more threads at d = 5, q = 2, p = 0.001, for 300 shots of 10,000 rounds, best of 14 calls, in us per event:

| decoder | 1 thread | 2 threads | 4 threads |
| :-- | --: | --: | --: |
| union-find | 0.26 | 0.14 | 0.071 |
| matching | 0.16 | 0.086 | 0.047 |

### From a circuit

`decoder_for_circuit(decoder, circuit)` takes an sdim circuit or a Stim text and gives a compiled decoder. sdim walks
the circuit and keeps its error model as one pass of each loop with a count ([The error model from the circuit
object](core-error-model.md)). From that we write out the models of K and K + 1 passes, and `_folded` makes its graph from
them. `decoder_for_folded` does the same for a folded error model.

The promise is the predictions of `compile_decoder_for_dem(DetectorErrorModel.from_circuit(circuit))`, bit for bit and with
ties. So the folded decoders run with `as_whole=True`. The way of the written-out model stays, without a message, for

- a circuit that the folded error model refuses, and one without a loop that repeats,
- matching above two where there is no finite bound on the search, or the loop has fewer than 4,096 detectors
  and the caller asks for the decoder alone,
- union-find with lines on more than two detectors, for which its kernel on the short graph has no edges,
- any other decoder, and options that change union-find,
- a loop that is too short to pay.

Of several loops the one with the most detectors is folded. The others are written out. A prediction never depends
on which way was taken.

**The period.** K is max(12, 4w + 4), where w is how many passes a noise gate reaches ahead. [Part 4](core-error-model.md#4-lines-across-the-border-of-a-pass)
of the other page has the reason. We don't rest on it alone. K and K + 1 passes still have to differ by exactly one period, bit
for bit. The tests change the noise of one round at the start, in the middle and at the end, and hand over a wrong period and a w that is too small.
Each time the predictions are those of the written-out model, or the short graph is refused.

The comparison can't replace the right w. In a model whose detectors reach 14 passes back, 12 and 13 passes can look alike
because every detector still compares with the records before the loop. A test hands over such a model with w = 1, and some
predictions are wrong. With w = 14 they are right. The w of a walked circuit is the farthest detector of the state, so it is exact, and the walk
writes out the first passes until they are alike. With 12 passes such a circuit is refused.

**Edges in two places.** `from_circuit` writes all lines of rank 1 first and those of higher rank behind them. Union-find
keeps the order of the lines, so the edges of a pass lie in two places. `find_periods` cuts the edges where the lowest
detector falls back by more than half of the model, and every stretch has to pass the checks alone. A wrong cut can
only lead to a refusal. The kernel breaks ties by detectors and never by edge numbers, so the predictions don't change.

**The border.** Union-find takes the short graph from 25,000 edges of the whole graph on, and from 3 times the passes of the
piece. At 12,000 to 15,000 edges its batches were up to 28 % slower there, from 24,000 edges on they were within -14 to
+8 % or faster. Matching at q = 2 takes it from 5 times the passes of the piece on, where making it takes as long as making the whole
graph. The whole graph with its tables can decode many shots up to 3 times as fast. So matching changes over to it after
15 events for each edge, while that graph takes less than 1 GiB. Events of
detectors that are left out (below) cost the short graph next to nothing, but each call takes about 30 us more there. So up to
600 of them count in each call and the others don't. We take their share from the number of detectors. Where half of them
are left out, large calls wait for 30 events of any kind and small ones for 15. Matching also changes over when more than half of the shots needed the
whole graph for a tie. At q > 2, a call of up to 64 shots with up to 64 events takes 20 to 60 us longer on the short graph. So the
decoder of a loop makes the whole one after 256 of them, and one more for each 64 detectors. Eight calls without an event count
as one. Then a call with fewer than 16 events goes straight to the whole graph, and larger ones first drop the events of
detectors that are left out. From 1 GiB on, which is about 9,900 rounds at d = 5, only rounded shots and ties with very many events around them can still ask for it.

**Dense shots without a boundary.** On a code without a boundary, a shot with many events can be one part from end to end. Each longer graph solved it
again, up to the whole one. One shot with events on half of the detectors of a ring of 4 checks took 22 s at 4,000 rounds. Now matching goes to the whole graph after one longer
graph, while the whole one takes less than 1 GiB, and such a shot takes 62 ms with the making of the graph. Above 1 GiB it is as before.

**No memory for the whole graph.** Where the whole graph only saves time and there is no memory for it, the decoder stays on the
short graph and does not ask again. A tie that still needs it raises the error for that call.

**Very long models.** The guard of the flat graph got no usable bound from 2^23 detectors on, and every
shot would have needed the whole graph. Now we look at the short graph once. If each detector has a path to the boundary
that is shorter than PyMatching's limit, no shot can be rounded, and the whole graph is not needed for that.

**What a tie costs.** Set-up never builds the whole graph. A tie at q = 2 is decoded on the short graph too
([below](#a-tie-without-the-whole-graph)), so it needs the whole one only where the events around it reach further than
half of a longer graph, or where a detector has no path to the boundary. Union-find never needs the whole graph for a tie.

**Where the short graph is not taken**, set-up still takes less than half of the time from before. The
walk is done already, and it writes the model of `from_circuit` out in less time.

<!-- circuit tables -->
Times in ms and set-up memory in MiB, one run for each cell in a fresh warm process, at p = 0.001. "Set-up" starts from a circuit
object and ends with a compiled decoder. "Batch" is 1,000 shots. In every row that has both ways the predictions of the batch were equal.
At d = 5 and 100,000 rounds the way before needs about 19 GiB, more than this machine has, so only the way after was timed. Its events are those
of 10,000 rounds ten times. Matching at q = 3 was left out there.

| decoder | code | q | rounds | set-up before | after | first shot before | after | batch before | after | MiB before | after |
| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| union-find | surface 3 | 2 | 100 | 7.5 | 1.5 | 0.2 | 0.3 | 2.0 | 2.0 | 6.0 | 0.0 |
| union-find | surface 3 | 3 | 100 | 11.0 | 1.6 | 0.3 | 0.2 | 5.0 | 3.0 | 7.0 | 1.0 |
| matching | surface 3 | 2 | 100 | 6.6 | 1.6 | 0.2 | 0.2 | 3.0 | 3.0 | 6.0 | 1.0 |
| matching | surface 3 | 3 | 100 | 14.1 | 1.9 | 4.2 | 2.5 | 18.0 | 14.0 | 6.0 | 0.0 |
| union-find | surface 5 | 2 | 100 | 24.0 | 5.6 | 0.6 | 0.5 | 11.0 | 7.0 | 21.0 | 5.0 |
| union-find | surface 5 | 3 | 100 | 23.6 | 6.0 | 1.1 | 0.6 | 13.0 | 11.0 | 22.0 | 6.0 |
| matching | surface 5 | 2 | 100 | 30.2 | 5.5 | 1.3 | 0.6 | 24.0 | 18.0 | 21.0 | 6.0 |
| matching | surface 5 | 3 | 100 | 24.5 | 4.2 | 20.5 | 9.7 | 97.0 | 64.0 | 22.0 | 0.0 |
| union-find | repetition 9 | 2 | 100 | 5.7 | 0.9 | 0.2 | 0.2 | 1.0 | 1.0 | 5.0 | 0.0 |
| union-find | repetition 9 | 3 | 100 | 7.8 | 0.8 | 0.3 | 0.2 | 1.0 | 1.0 | 5.0 | 0.0 |
| matching | repetition 9 | 2 | 100 | 6.1 | 1.3 | 0.3 | 0.2 | 4.0 | 3.0 | 5.0 | 1.0 |
| matching | repetition 9 | 3 | 100 | 7.3 | 1.6 | 3.0 | 1.9 | 18.0 | 14.0 | 5.0 | 0.0 |
| union-find | surface 3 | 2 | 1,000 | 84.1 | 5.3 | 1.8 | 0.3 | 31.0 | 22.0 | 72.0 | 0.0 |
| union-find | surface 3 | 3 | 1,000 | 70.9 | 5.5 | 1.6 | 0.3 | 46.0 | 36.0 | 74.0 | 0.0 |
| matching | surface 3 | 2 | 1,000 | 87.8 | 7.7 | 1.5 | 0.3 | 37.0 | 16.0 | 72.0 | 2.0 |
| matching | surface 3 | 3 | 1,000 | 96.1 | 11.1 | 73.6 | 29.1 | 223 | 133 | 74.0 | 0.0 |
| union-find | surface 5 | 2 | 1,000 | 241 | 7.5 | 6.6 | 0.4 | 174 | 85.0 | 225 | 2.0 |
| union-find | surface 5 | 3 | 1,000 | 235 | 7.8 | 6.7 | 0.5 | 221 | 130 | 231 | 2.0 |
| matching | surface 5 | 2 | 1,000 | 217 | 21.2 | 5.1 | 0.4 | 183 | 59.0 | 225 | 6.0 |
| matching | surface 5 | 3 | 1,000 | 240 | 45.8 | 167 | 150 | 1,265 | 967 | 232 | 16.0 |
| union-find | repetition 9 | 2 | 1,000 | 46.9 | 10.3 | 1.4 | 1.1 | 8.0 | 6.0 | 52.0 | 9.0 |
| union-find | repetition 9 | 3 | 1,000 | 49.7 | 11.4 | 1.7 | 1.2 | 13.0 | 9.0 | 53.0 | 9.0 |
| matching | repetition 9 | 2 | 1,000 | 48.8 | 7.8 | 1.3 | 0.2 | 26.0 | 8.0 | 52.0 | 4.0 |
| matching | repetition 9 | 3 | 1,000 | 51.4 | 10.6 | 34.4 | 29.4 | 186 | 160 | 53.0 | 1.0 |
| union-find | surface 3 | 2 | 10,000 | 754 | 5.9 | 15.5 | 0.7 | 565 | 233 | 614 | 1.0 |
| union-find | surface 3 | 3 | 10,000 | 776 | 5.8 | 14.4 | 0.9 | 720 | 374 | 618 | 1.0 |
| matching | surface 3 | 2 | 10,000 | 683 | 7.7 | 10.7 | 0.6 | 335 | 160 | 617 | 1.0 |
| matching | surface 3 | 3 | 10,000 | 773 | 232 | 469 | 498 | 2,621 | 2,978 | 618 | 207 |
| union-find | surface 5 | 2 | 10,000 | 2,421 | 8.2 | 55.9 | 1.8 | 3,734 | 988 | 1,874 | 3.0 |
| union-find | surface 5 | 3 | 10,000 | 2,289 | 8.8 | 59.8 | 2.1 | 4,202 | 1,460 | 1,884 | 3.0 |
| matching | surface 5 | 2 | 10,000 | 2,293 | 33.4 | 63.3 | 1.6 | 2,975 | 649 | 1,884 | 5.0 |
| matching | surface 5 | 3 | 10,000 | 2,440 | 789 | 1,717 | 1,962 | 19,014 | 22,413 | 1,878 | 651 |
| union-find | repetition 9 | 2 | 10,000 | 524 | 5.1 | 12.9 | 0.4 | 163 | 72.0 | 432 | 0.0 |
| union-find | repetition 9 | 3 | 10,000 | 563 | 5.2 | 15.4 | 0.5 | 245 | 113 | 432 | 0.0 |
| matching | repetition 9 | 2 | 10,000 | 577 | 8.7 | 14.1 | 0.5 | 321 | 84.0 | 433 | 4.0 |
| matching | repetition 9 | 3 | 10,000 | 608 | 207 | 436 | 439 | 2,601 | 2,806 | 432 | 141 |
| union-find | repetition 9 | 2 | 100,000 | 5,123 | 5.0 | 120 | 1.1 | 3,691 | 634 | 4,321 | 0.0 |
| union-find | repetition 9 | 3 | 100,000 | 5,279 | 5.2 | 124 | 1.4 | 4,098 | 878 | 4,325 | 0.0 |
| matching | repetition 9 | 2 | 100,000 | 5,161 | 8.1 | 171 | 1.4 | 4,122 | 756 | 4,325 | 4.0 |
| matching | repetition 9 | 3 | 100,000 | 6,029 | 2,407 | 4,925 | 4,932 | 35,366 | 35,989 | 4,321 | 1,311 |
| union-find | surface 3 | 2 | 100,000 | 7,022 | 5.7 | 153 | 2.8 | 10,235 | 2,219 | 6,089 | 1.0 |
| union-find | surface 3 | 3 | 100,000 | 7,267 | 5.5 | 168 | 4.0 | 12,719 | 3,582 | 6,089 | 1.0 |
| matching | surface 3 | 2 | 100,000 | 7,139 | 7.9 | 142 | 2.1 | 5,367 | 1,573 | 6,089 | 1.0 |
| matching | surface 3 | 3 | 100,000 | 7,299 | 2,165 | 5,054 | 4,996 | 38,609 | 39,009 | 6,089 | 1,990 |
| union-find | surface 5 | 2 | 100,000 | - | 8.1 | - | 9.5 | - | 8,902 | - | 3.0 |
| union-find | surface 5 | 3 | 100,000 | - | 8.0 | - | 14.4 | - | 13,285 | - | 3.0 |
| matching | surface 5 | 2 | 100,000 | - | 22.2 | - | 7.2 | - | 5,688 | - | 5.0 |

The same from the text of Stim's own memory circuits, q = 2. "Ready" is from the text to the decoder, "first" goes on to the
first prediction. MiB is the growth up to there, which misses memory that the process had free before. Stim with PyMatching gets packed bits and ours lists of events.

| code | rounds | Stim + PyMatching: ready | first | batch | MiB | matching: ready | first | batch | MiB | union-find: ready | first | batch | MiB |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| surface 3 | 100 | 6.0 | 7.5 | 3.0 | 0.0 | 4.4 | 12.9 | 8.0 | 2.0 | 2.0 | 2.2 | 2.0 | 2.0 |
| surface 5 | 100 | 22.7 | 29.3 | 11.0 | 0.0 | 6.5 | 7.3 | 21.0 | 6.0 | 7.7 | 8.2 | 8.0 | 6.0 |
| repetition 9 | 100 | 1.2 | 2.1 | 1.0 | 0.0 | 1.4 | 1.6 | 3.0 | 1.0 | 1.0 | 1.2 | 1.0 | 0.0 |
| surface 3 | 1,000 | 31.6 | 50.6 | 42.0 | 0.0 | 13.2 | 13.5 | 122 | 3.0 | 8.6 | 9.0 | 31.0 | 2.0 |
| surface 5 | 1,000 | 118 | 248 | 188 | 36.0 | 33.0 | 34.4 | 340 | 4.0 | 9.6 | 10.0 | 113 | 1.0 |
| repetition 9 | 1,000 | 8.5 | 35.6 | 27.0 | 8.0 | 10.1 | 10.4 | 8.0 | 4.0 | 13.0 | 14.1 | 7.0 | 10.0 |
| surface 3 | 10,000 | 286 | 598 | 734 | 140 | 15.5 | 883 | 736 | 192 | 9.5 | 10.2 | 305 | 0.0 |
| surface 5 | 10,000 | 1,185 | 2,627 | 5,036 | 554 | 37.9 | 39.1 | 3,329 | 0.0 | 8.1 | 9.7 | 1,039 | 0.0 |
| repetition 9 | 10,000 | 67.6 | 392 | 379 | 133 | 7.7 | 8.2 | 75.0 | 1.0 | 5.4 | 5.7 | 70.0 | 0.0 |
| surface 3 | 100,000 | 2,641 | 5,895 | 13,161 | 1,526 | 9.7 | 5,652 | 16,933 | 2,388 | 6.3 | 8.9 | 2,213 | 0.0 |
| surface 5 | 100,000 | 9,770 | 22,288 | 68,962 | 5,760 | 25.0 | 32.2 | 27,676 | 0.0 | 7.8 | 17.8 | 9,001 | 0.0 |
| repetition 9 | 100,000 | 594 | 3,695 | 7,305 | 1,363 | 7.8 | 8.9 | 769 | 1.0 | 5.3 | 6.2 | 629 | 0.0 |
<!-- end -->
Still missing:

- hyperedges for union-find, matching at q > 2 from a circuit, and a second long loop in one circuit,
- a union-find shot that starts again from a point near the far cluster and not from its beginning (a window now
  keeps the clusters of the 32 passes before it, and with that at most 1 shot in a cell began again),
- tables of the exact kernel that are made only around the events, which would shorten the set-up at q = 2.

### A tie without the whole graph

A shot with a tie has two corrections of least weight that move different observables. PyMatching takes one of them, and we
want the one that it takes on the whole graph. The edges around a detector have the same order and the same weights on the
short graph. So the question is which of the other events can change the choice.

All regions of PyMatching grow at the same speed, and a region that gets to the boundary is matched there. So a region
never gets further from an event than that event is away from the boundary. We call the detectors within that distance the reach
of the event. A region looks at the detectors that it covers and at the other ends of their edges. So two events have nothing to do
with each other when no detector is in both reaches and no edge goes from one reach to the other. We take the events of the tie, add
each event that has something to do with one of them, then those for these, and so on. What PyMatching does with this set does not
depend on the other events.

The length of the edge between two reaches does not matter. It is not enough that the regions can't meet on it, which was our first
rule. On a line with events at detectors 0 and 2, distances 3 and 5 to the boundary and 9 between them, the regions never meet. Still
PyMatching takes another correction for the event at 2 when the one at 0 is there. Such edges are common where rates differ by much from one
qudit to the next. With equal rates we did not find any.

`tie_events` in `native/src/tie_events.cpp` finds the set with one search on the short graph. It starts at the events of
the tie, each with its distance to the boundary as what it has left, and goes on while a detector could still be met. The search
gives up when it comes to a detector whose edges on the short graph may not be those of the whole one. Then a graph of twice the
passes is tried. PyMatching decodes the set on the graph where the search ended. sdim's kernel has already decoded the other
clusters. Where the set has more events than the tie, the kernel decodes the rest of the shot once more, without the set.

This needs a path to the boundary for every detector, and one that is shorter than the limit of PyMatching's clock. On other
models a tie takes the whole graph, as before.

We checked the predictions against those of the whole graph on sampled shots and on clumps of events at the start, at the end and between:

| circuits | shots with a tie | different |
| :-- | --: | --: |
| repetition codes with 2 or 3 rates that differ by a factor of 2 to 1,000, one per qudit | 346,900 | 0 |
| Stim's rotated, unrotated and repetition memory, d = 3 and 5, rates drawn for each kind of noise | 6,181 | 0 |
| surface and repetition codes with equal rates, and random looped circuits | 12,227 | 0 |

About 5 % of the ties of the first row still went to the whole graph. A test compares the search with the steps
written out, on random graphs, and another one has the line above in a code.

### From a task

`Task`, `collect` and `run_batch` take this way by themselves for `union_find` at every prime q and `pymatching` at prime q below 2³¹. The code is in
`shepherd/src/shepherd/_loop_task.py`, `sdim/_loop_model.py`, `native/src/loop_text.cpp` and `native/src/loop_rows.cpp`.

**The id.** `Task.strong_id` is a hash of a JSON text that has the whole model in it, and every id has to stay what it is. We write
the model with K and K + 1 passes and compare the two texts. What the second one has more is one pass of lines. The two passes before it
have to be the same lines with smaller numbers, and the lines behind it have to be those of the first text with larger ones. Then
each pass is written into the hash from this one, with its numbers of detectors and of operations raised. Where the
texts do not go on like that, the model is written out for its id.

**The sampler.** The lines come in sections: those before the loop, one pass of it, those behind it. Each section has a random
stream of its own, and pass p of shot s is one more shot of the stream of the pass. An event goes straight to the row of its shot, with its
detectors moved by the pass, and is added up there mod q. A pass without an event is never looked at, so the time goes with the events. Lines are drawn
independently in the written-out model too, so the law is the same. A task never had a seed, so no rows change that somebody could have asked for again.
The stream has tiles of 4,096 shots, four times those of other samplers, because one pass has few events.

**The loop.** Each thread takes a piece of the batch of some 20,000 events, draws it, decodes it, counts its errors and forgets it.
A detector takes up to 4 bytes at large q while rows are drawn, so a long piece is drawn in parts of 7 MiB. One call decodes them together. So a batch
holds a few MiB whatever its number of shots is, plus the events of one shot where a single one has more. At q = 2 the matching decoder
makes the whole graph after 15 events for each of its edges, without most of those it leaves out, if that graph is not too large, because it decodes faster from there on.
Then the task goes on as one without loops, with the sampler of the written-out model. `collect` knows the most shots that it
will ask for. The first batch goes by passes and says how many events a shot has. If the shots that are left will be enough for the
switch, the task goes over after that batch. A batch that is large enough by itself goes over after its first piece, which is a small one in
the first batch. A task that gets its shots from many smaller calls of `run_batch` can't know how many will follow, so it
goes over late. It then pays for both graphs once, 10 to 50 ms for the cells that we tried.

**Matching above two.** A study can keep drawing sparse rows by passes even when it has to decode some
of them on the whole graph. In both cases the lift takes the offsets, detector numbers and values directly.
A direct call to `decoder_for_circuit` or `decoder_for_folded` starts with a graph of 96 passes when the loop
has at least five times as many passes and at least 4,096 detectors. A study has many batches ahead of it
and starts with at least 128 passes. When a caller gives dense rows, the decoder reads at most 2²² detector
values at a time, or a single row if that row is longer.

For a request to name each edge of a correction, the whole graph gives the edges in the order in which
it peeled them. A pickle keeps the repeated line numbers and scales, or both full columns if there is
no single offset for a pass. This gives the same order and powers after the decoder is loaded again.

The short graph must give the same answer even in a tie. Let L be the least rounded edge length, B an upper
bound on the distance to the boundary and R the greatest change of detector number along an edge. If L is
positive and B is finite and fits the matching clock, a search from an event can take at most floor(B / L)
steps before it reaches the boundary. On a path between two events, count the steps from the nearer end.
A lift may leave another event on that path. For P matching passes we therefore allow R times
(1 + P times floor(B / L)) detector numbers on either side of each event. The extra edge keeps the neighbours
that PyMatching can see at the edge of a search.

Only a gap wider than twice this distance separates two regions. Each region moves by a whole number of
passes into the part of the short graph with the same edges, keeping detector order and either end of the
circuit when needed. We add the predictions of the regions of each shot mod q.

When a region first outgrows the short graph, the decoder tries one larger graph. Each extra pass adds
one period of detectors at the right or brings the real end of the circuit into view. Take the smaller
number of extra passes for each region, then the largest of those counts for the batch. Allow up to twice
the required length for later shots, capped at eight times the initial length and a third of the whole
graph. If memory is tight, try just the required length. Check the placement again on the actual graph.

If any region still falls outside, that piece and later calls use the whole graph with the same loop
sampler. The decoder drops the extra graph when it switches. A pickle keeps only the initial graph.

Before loading PyMatching we can sometimes prove the first pass already solves the row. Try disjoint edges
between events that are each other's only adjacent event, and edges to the boundary for single events at least
four steps from any other event. Each edge must cost less than 2L. Charge each end of a pair half the cost
and a single event its full cost. Any other pairing of paired events costs at least 2L, a path between a single
and another event costs at least 4L, and a path from a paired event to the boundary costs at least L. Each
cost exceeds the shares of its ends. A longer route for one chosen edge costs at least 2L too. We take the
prediction only when the powers agree at both ends of every pair and leave no residual.

Before adding the larger window we checked 1,560,000 shots of distance 9 repetition and distance 5 surface codes at 2,048 rounds, q = 3, 101
and 2147483647. The predictions agreed shot for shot with those of the whole graph on the same events.
The short graph handled 1,150,432 of them. The tests in `shepherd/tests/test_loop_matching.py` also put
equal-cost alternatives on either side of a gap, at the cutoff and one detector beyond it.

**What still writes the model out.** `Task.dem()` and `Task.detector_error_model` for whoever asks, a model that the user gave,
postselection, corrections, T gates, sampling by fault count, other decoders, decoders with options, a decoder that is kept in the
decoder cache, loops of fewer than about 48 passes, and circuits of fewer than 100,000 operations. So do circuits that sdim does not keep as an object, such as those
with labels at their detectors, or with rates that are NumPy numbers and not Python floats. Only one loop is kept. Where the others
would leave more than 30 % of the detectors, the model is written out too, from the walk that is there already, which takes as long
as before. The predictions, the ids and the messages are the same on both ways.

<!-- task table -->
Times in ms from `Task(circuit, decoder)` to the end of the first `run_batch` of 1,000 shots, and the growth of the peak memory in MiB. Each
number is the median of new processes, at least five of them and three at 100,000 rounds, with the order of the tools turned round each time, at p = 0.001 on 4
cores. NumPy was loaded before the clock, and PyMatching too wherever it decodes. The circuits at q = 2 are Stim's own memory circuits.
Stim makes its error model and its samples from the same circuit there, and PyMatching decodes bit-packed rows. "Set-up" is without the id. At
d = 5 and 100,000 rounds matching needed more memory before than this machine has, and Stim and the way before ran once. The columns of Stim, and
those of the way before from 10,000 rounds on, are from an earlier run on the same machine.

| code | q | rounds | decoder | before | after | Stim + PyMatching | id after | set-up after | batch after | MiB before | after | Stim + PyMatching |
| :-- | --: | --: | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| surface 3 | 2 | 100 | union-find | 6.0 | 5.8 | 11.0 | 3.0 | 0.9 | 1.9 | 5.5 | 5.9 | 2.2 |
| surface 3 | 2 | 100 | matching | 9.2 | 8.8 | 11.0 | 3.5 | 2.0 | 3.2 | 7.8 | 8.2 | 2.2 |
| surface 3 | 3 | 100 | union-find | 6.4 | 6.7 | - | 2.9 | 1.0 | 2.8 | 5.8 | 6.2 | - |
| surface 5 | 2 | 100 | union-find | 16.9 | 16.6 | 39.7 | 9.6 | 2.0 | 5.0 | 11.6 | 11.9 | 7.6 |
| surface 5 | 2 | 100 | matching | 22.4 | 25.5 | 39.7 | 11.0 | 2.6 | 9.9 | 17.9 | 18.1 | 7.6 |
| surface 5 | 3 | 100 | union-find | 18.6 | 18.2 | - | 9.1 | 2.3 | 7.0 | 12.0 | 12.7 | - |
| repetition 9 | 2 | 100 | union-find | 3.6 | 3.8 | 5.7 | 2.1 | 0.6 | 1.1 | 4.4 | 4.8 | 2.0 |
| repetition 9 | 2 | 100 | matching | 7.0 | 6.8 | 5.7 | 2.3 | 1.5 | 3.0 | 6.8 | 7.3 | 2.0 |
| repetition 9 | 3 | 100 | union-find | 4.0 | 4.0 | - | 2.0 | 0.7 | 1.3 | 4.9 | 5.3 | - |
| surface 3 | 2 | 1,000 | union-find | 47.2 | 29.5 | 92.2 | 11.6 | 11.2 | 7.5 | 24.6 | 11.5 | 18.8 |
| surface 3 | 2 | 1,000 | matching | 94.8 | 49.0 | 92.2 | 11.4 | 10.6 | 27.6 | 55.5 | 16.4 | 18.8 |
| surface 3 | 3 | 1,000 | union-find | 59.8 | 55.8 | - | 24.1 | 5.3 | 26.4 | 22.4 | 23.0 | - |
| surface 5 | 2 | 1,000 | union-find | 203 | 57.5 | 431 | 24.6 | 12.8 | 19.9 | 71.1 | 16.8 | 69.3 |
| surface 5 | 2 | 1,000 | matching | 327 | 93.0 | 431 | 25.7 | 26.4 | 40.3 | 155 | 23.8 | 69.3 |
| surface 5 | 3 | 1,000 | union-find | 206 | 66.2 | - | 23.4 | 13.1 | 29.6 | 75.7 | 29.0 | - |
| repetition 9 | 2 | 1,000 | union-find | 27.0 | 24.4 | 57.5 | 16.4 | 2.5 | 5.5 | 15.7 | 15.9 | 17.5 |
| repetition 9 | 2 | 1,000 | matching | 42.2 | 41.9 | 57.5 | 18.4 | 3.1 | 20.2 | 41.4 | 41.7 | 17.5 |
| repetition 9 | 3 | 1,000 | union-find | 27.0 | 27.7 | - | 15.4 | 3.3 | 7.6 | 16.2 | 17.0 | - |
| surface 3 | 2 | 10,000 | union-find | 882 | 119 | 1,728 | 60.0 | 12.1 | 47.9 | 214 | 14.2 | 197 |
| surface 3 | 2 | 10,000 | matching | 1,513 | 162 | 1,728 | 62.3 | 12.4 | 82.7 | 522 | 19.4 | 197 |
| surface 3 | 3 | 10,000 | union-find | 960 | 133 | - | 51.2 | 13.0 | 70.5 | 211 | 25.3 | - |
| surface 5 | 2 | 10,000 | union-find | 3,745 | 372 | 7,525 | 179 | 15.3 | 187 | 537 | 17.3 | 671 |
| surface 5 | 2 | 10,000 | matching | 5,702 | 397 | 7,525 | 178 | 23.4 | 196 | 1,680 | 28.2 | 671 |
| surface 5 | 3 | 10,000 | union-find | 3,844 | 445 | - | 163 | 15.3 | 273 | 503 | 30.0 | - |
| repetition 9 | 2 | 10,000 | union-find | 404 | 64.9 | 1,178 | 34.4 | 12.4 | 19.8 | 128 | 14.3 | 184 |
| repetition 9 | 2 | 10,000 | matching | 712 | 91.5 | 1,178 | 37.2 | 14.9 | 40.7 | 420 | 16.9 | 184 |
| repetition 9 | 3 | 10,000 | union-find | 397 | 69.2 | - | 33.5 | 11.2 | 26.6 | 140 | 23.5 | - |
| surface 3 | 2 | 100,000 | union-find | 13,247 | 927 | 35,868 | 515 | 13.7 | 393 | 1,596 | 14.2 | 1,902 |
| surface 3 | 2 | 100,000 | matching | 25,649 | 1,066 | 35,868 | 538 | 9.9 | 536 | 4,882 | 20.0 | 1,902 |
| surface 3 | 3 | 100,000 | union-find | 12,937 | 1,130 | - | 446 | 11.8 | 685 | 1,443 | 23.0 | - |
| surface 5 | 2 | 100,000 | union-find | 56,116 | 3,376 | 173,790 | 1,798 | 13.9 | 1,565 | 5,473 | 22.9 | 7,095 |
| surface 5 | 2 | 100,000 | matching | - | 3,132 | 173,790 | 1,730 | 23.2 | 1,380 | - | 40.8 | 7,095 |
| surface 5 | 3 | 100,000 | union-find | 57,254 | 3,661 | - | 1,543 | 13.2 | 2,173 | 5,082 | 28.8 | - |
| repetition 9 | 2 | 100,000 | union-find | 5,290 | 406 | 26,020 | 260 | 12.3 | 131 | 960 | 15.3 | 1,776 |
| repetition 9 | 2 | 100,000 | matching | 8,865 | 515 | 26,020 | 278 | 10.0 | 227 | 3,532 | 17.3 | 1,776 |
| repetition 9 | 3 | 100,000 | union-find | 5,680 | 499 | - | 273 | 11.4 | 229 | 888 | 20.6 | - |

Stim with PyMatching is still faster than matching at 100 rounds on the repetition code. There the first calls of Python
code take most of the time. Circuits of fewer than 100,000 operations are written out, as the way by passes has more to load than it saves.

Whole runs of `collect` at q = 2 and p = 0.001, with the circuit made before the clock. Each number is the mean of two runs or medians, one for each order
of the two versions. With workers the time has the start of their processes in it, and the memory is that of the largest process.
The rows of matching were timed later than those of union-find, when the machine was faster, so compare before with after and not the two decoders.

| code | rounds | decoder | shots | workers | before, s | after, s | shots a second after | MiB before | after |
| :-- | --: | :-- | --: | --: | --: | --: | --: | --: | --: |
| repetition 9 | 2,000 | union-find | 1,000 | 0 | 0.06 | 0.03 | 29,851 | 30 | 13 |
| repetition 9 | 2,000 | union-find | 20,000 | 0 | 0.11 | 0.09 | 230,681 | 33 | 15 |
| repetition 9 | 2,000 | union-find | 100,000 | 0 | 0.37 | 0.35 | 281,215 | 34 | 15 |
| repetition 9 | 2,000 | union-find | 20,000 | 4 | 1.56 | 0.54 | 37,279 | 112 | 59 |
| repetition 9 | 2,000 | union-find | 100,000 | 4 | 2.05 | 1.35 | 71,235 | 112 | 59 |
| repetition 9 | 2,000 | matching | 1,000 | 0 | 0.10 | 0.04 | 22,272 | 80 | 14 |
| repetition 9 | 2,000 | matching | 20,000 | 0 | 0.14 | 0.13 | 152,323 | 58 | 58 |
| repetition 9 | 2,000 | matching | 100,000 | 0 | 0.26 | 0.27 | 372,301 | 58 | 59 |
| repetition 9 | 2,000 | matching | 20,000 | 4 | 1.39 | 0.56 | 36,437 | 154 | 105 |
| repetition 9 | 2,000 | matching | 100,000 | 4 | 1.75 | 0.93 | 110,865 | 154 | 105 |
| repetition 9 | 20,000 | union-find | 1,000 | 0 | 0.79 | 0.11 | 9,074 | 291 | 16 |
| repetition 9 | 20,000 | union-find | 20,000 | 0 | 2.29 | 0.68 | 29,040 | 291 | 16 |
| repetition 9 | 20,000 | union-find | 100,000 | 0 | 9.10 | 2.97 | 34,797 | 291 | 16 |
| repetition 9 | 20,000 | union-find | 20,000 | 4 | 13.9 | 1.92 | 10,788 | 659 | 59 |
| repetition 9 | 20,000 | union-find | 100,000 | 4 | 23.4 | 4.23 | 23,577 | 659 | 59 |
| repetition 9 | 20,000 | matching | 1,000 | 0 | 1.17 | 0.13 | 8,032 | 686 | 18 |
| repetition 9 | 20,000 | matching | 20,000 | 0 | 1.56 | 1.21 | 16,767 | 483 | 490 |
| repetition 9 | 20,000 | matching | 100,000 | 0 | 3.23 | 2.93 | 34,863 | 482 | 490 |
| repetition 9 | 20,000 | matching | 20,000 | 4 | 10.6 | 2.21 | 8,032 | 918 | 512 |
| repetition 9 | 20,000 | matching | 100,000 | 4 | 12.4 | 4.52 | 20,543 | 918 | 511 |
| surface 3 | 2,000 | union-find | 1,000 | 0 | 0.10 | 0.05 | 22,523 | 48 | 14 |
| surface 3 | 2,000 | union-find | 20,000 | 0 | 0.28 | 0.23 | 85,251 | 59 | 15 |
| surface 3 | 2,000 | union-find | 100,000 | 0 | 1.31 | 1.09 | 94,554 | 60 | 16 |
| surface 3 | 2,000 | union-find | 20,000 | 4 | 2.82 | 0.94 | 20,477 | 160 | 58 |
| surface 3 | 2,000 | union-find | 100,000 | 4 | 3.86 | 1.95 | 51,862 | 160 | 58 |
| surface 3 | 2,000 | matching | 1,000 | 0 | 0.26 | 0.07 | 13,966 | 133 | 21 |
| surface 3 | 2,000 | matching | 20,000 | 0 | 0.42 | 0.29 | 68,705 | 339 | 110 |
| surface 3 | 2,000 | matching | 100,000 | 0 | 0.73 | 0.62 | 158,932 | 339 | 110 |
| surface 3 | 2,000 | matching | 20,000 | 4 | 2.68 | 1.26 | 18,938 | 266 | 317 |
| surface 3 | 2,000 | matching | 100,000 | 4 | 2.88 | 1.59 | 60,245 | 372 | 355 |
| surface 3 | 20,000 | union-find | 1,000 | 0 | 2.00 | 0.21 | 4,733 | 432 | 16 |
| surface 3 | 20,000 | union-find | 20,000 | 0 | 5.83 | 1.95 | 9,620 | 432 | 16 |
| surface 3 | 20,000 | union-find | 100,000 | 0 | 28.8 | 8.81 | 10,537 | 432 | 16 |
| surface 3 | 20,000 | union-find | 20,000 | 4 | 25.4 | 3.10 | 6,586 | 1103 | 59 |
| surface 3 | 20,000 | union-find | 100,000 | 4 | 54.6 | 10.9 | 9,044 | 1107 | 58 |
| surface 3 | 20,000 | matching | 1,000 | 0 | 3.47 | 0.20 | 5,005 | 1017 | 21 |
| surface 3 | 20,000 | matching | 20,000 | 0 | 12.0 | 6.99 | 3,241 | 1676 | 1182 |
| surface 3 | 20,000 | matching | 100,000 | 0 | 31.4 | 25.2 | 3,957 | 1633 | 903 |
| surface 3 | 20,000 | matching | 20,000 | 4 | 24.8 | 8.20 | 2,554 | 2507 | 1799 |
| surface 3 | 20,000 | matching | 100,000 | 4 | 32.4 | 16.7 | 6,061 | 2616 | 1795 |
| surface 5 | 1,000 | union-find | 1,000 | 0 | 0.23 | 0.07 | 14,225 | 72 | 17 |
| surface 5 | 1,000 | union-find | 20,000 | 0 | 0.53 | 0.39 | 48,333 | 83 | 18 |
| surface 5 | 1,000 | union-find | 100,000 | 0 | 2.38 | 1.71 | 53,897 | 84 | 18 |
| surface 5 | 1,000 | union-find | 20,000 | 4 | 4.63 | 1.39 | 14,103 | 235 | 60 |
| surface 5 | 1,000 | union-find | 100,000 | 4 | 6.30 | 2.23 | 43,812 | 235 | 60 |
| surface 5 | 1,000 | matching | 1,000 | 0 | 0.28 | 0.09 | 11,723 | 138 | 23 |
| surface 5 | 1,000 | matching | 20,000 | 0 | 0.60 | 0.56 | 35,926 | 183 | 180 |
| surface 5 | 1,000 | matching | 100,000 | 0 | 1.12 | 1.12 | 87,758 | 190 | 186 |
| surface 5 | 1,000 | matching | 20,000 | 4 | 3.42 | 1.57 | 12,536 | 362 | 258 |
| surface 5 | 1,000 | matching | 100,000 | 4 | 4.63 | 1.94 | 53,220 | 539 | 434 |

### From a study

`LogicalErrorRate.build` makes the first round, then one more as the body of a loop, and the final readout. From the second round
on the text of a round is always the same, as its detectors count their records from the end. `NoiseModel.apply` puts the noise on
the body once. That is right for a closed loop, one with a TICK or the start of the circuit right before it and a TICK at the end of
its body. Three things go from one instruction to the next while the noise is put on: the gates that are copied together, the qudits
touched in the layer, and whether the layer measures. A TICK ends all three, so every pass starts with nothing carried over and gets
the same noise. Loops inside loops follow the same rule. For all other loops, for fewer than 8 passes, for circuits read from Stim
text with observables, for loops with a table of Pauli rates of their own, and for a subclass of `NoiseModel` the circuit is written out as before.

Written out, which reading `circuit.operations` does, the circuit has the instructions of before. The gates of a round that shared
one params dict share it still, and no two rounds do. `sdim._repeat.of_lists` takes care of that.

The study below has surface codes with d = 3 and 5, 10,000 rounds, `circuit_level` noise at p = 0.0005, 0.001 and 0.002, q = 2, and
union-find and matching with 1,000 shots each, in one process. It ran once on each side.

| | before | after |
| :-- | --: | --: |
| circuits, noise and error models (`Study.points`) | 40,178 ms | 42 ms |
| ids of the 12 tasks | 3,478 ms | 1,027 ms |
| the rest of `run_study` | 91.3 s | 5.8 s |
| growth of the peak memory | 10,270 MiB | 178 MiB |

Circuit, noise and id of one task at p = 0.001, medians in ms:

| d | rounds | before | after |
| --: | --: | --: | --: |
| 3 | 10 | 4.4 | 2.6 |
| 3 | 30 | 11.7 | 3.6 |
| 3 | 100 | 39.1 | 7.3 |
| 5 | 10 | 8.0 | 4.9 |
| 5 | 30 | 23.5 | 7.2 |
| 5 | 100 | 72.6 | 17.6 |

## Where the time goes today

Times are in milliseconds and memory is the peak above the start in MiB. Base commit 495ad40c, one
thread, AVX-512 kernels, Intel Xeon at 2.1 GHz, Python 3.13, NumPy 2.5.3, Numba 0.68.1. The model is a
rotated surface code memory with circuit noise at p = 0.001. Every cell ran in a fresh process with
loaded kernels, up to 5 times, and shows the median. The largest cells ran once or twice.

- "read" is `DetectorErrorModel.read_from_file`, and both decoders need it.
- "edges" merges the lines and splits hyperedges. "graph" builds the decoder object.
- "tables" are the lists of the exact kernel in `native/src/decode_match.cpp`. They exist at q = 2
  only and are built when a decoder has enough shots to pay for them, so they are not in "sum". An
  empty cell at q = 2 was not measured.
- "first" is the first shot. For matching most of it is PyMatching preparing its graph. For
  union-find it includes the growth tables and the decoder object.
- The last two columns are Stim 1.16 and PyMatching 2.4 on Stim's own rotated memory with the same d,
  rounds and p. They add up the calls `detector_error_model(decompose_errors=True)`,
  `Matching.from_detector_error_model` and the first `decode_batch`. That starts from a circuit with
  a `REPEAT` block, ours starts from the text of an error model, so the two are not the same job.

| d | rounds | q | lines | read | matching: edges | graph | tables | first | sum | MiB | union-find: edges | first | sum | MiB | Stim + PyMatching | MiB |
| --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| 3 | 3 | 2 | 128 | 0.20 | 0.13 | 0.09 | 0.33 | 0.17 | 0.59 | <5 | 0.10 | 0.08 | 0.37 | <5 | 1.65 | <5 |
| 3 | 3 | 3 | 128 | 0.19 | 0.13 | 0.08 |  | 0.05 | 0.45 | <5 | 0.10 | 0.07 | 0.36 |  |  |  |
| 5 | 5 | 2 | 662 | 0.42 | 0.39 | 0.19 | 1.24 | 0.53 | 1.53 | <5 | 0.32 | 0.10 | 0.82 | <5 | 11 | <5 |
| 5 | 5 | 3 | 662 | 0.42 | 0.40 | 0.18 |  | 0.64 | 1.64 | <5 | 0.31 | 0.10 | 0.82 |  |  |  |
| 11 | 11 | 2 | 7,592 | 3.13 | 3.34 | 0.77 | 10 | 4.92 | 12 | <5 | 2.54 | 0.41 | 5.96 | <5 | 65 | <5 |
| 11 | 11 | 3 | 7,592 | 3.07 | 3.33 | 0.69 |  | 5.20 | 12 | <5 | 2.57 | 0.41 | 6.06 |  |  |  |
| 21 | 21 | 2 | 54,182 | 23 | 26 | 3.70 | 56 | 43 | 95 | 42 | 20 | 2.43 | 46 | 11 | 291 | 30 |
| 21 | 21 | 3 | 54,182 | 24 | 26 | 3.68 |  | 47 | 101 | 22 | 20 | 2.38 | 46 |  |  |  |
| 3 | 100 | 2 | 4,105 | 1.59 | 1.54 | 0.36 | 2.62 | 1.98 | 5.46 | <5 | 1.30 | 0.17 | 3.02 | <5 | 7.05 | <5 |
| 3 | 100 | 3 | 4,105 | 1.63 | 1.45 | 0.33 |  | 2.06 | 5.47 | <5 | 1.23 | 0.17 | 3.01 |  |  |  |
| 5 | 100 | 2 | 12,917 | 5.26 | 5.33 | 0.99 | 17 | 7.26 | 19 | 13 | 4.23 | 0.50 | 9.84 | <5 | 27 | 6 |
| 5 | 100 | 3 | 12,917 | 5.32 | 5.29 | 0.93 |  | 7.79 | 19 | 10 | 4.25 | 0.50 | 9.95 |  |  |  |
| 11 | 100 | 2 | 68,201 | 28 | 32 | 4.68 | 99 | 55 | 119 | 80 | 27 | 2.88 | 59 | 24 | 158 | 34 |
| 11 | 100 | 3 | 68,201 | 29 | 33 | 4.62 |  | 59 | 126 | 57 | 25 | 3.00 | 56 |  |  |  |
| 21 | 100 | 2 | 256,501 | 112 | 140 | 17 | 279 | 246 | 515 | 309 | 112 | 11 | 236 | 86 | 650 | 130 |
| 21 | 100 | 3 | 256,501 | 115 | 146 | 17 |  | 270 | 547 | 221 | 117 | 12 | 247 |  |  |  |
| 3 | 1,000 | 2 | 41,005 | 16 | 15 | 2.20 | 25 | 23 | 55 | 42 | 12 | 1.04 | 29 | 13 | 45 | 15 |
| 3 | 1,000 | 3 | 41,005 | 16 | 14 | 2.15 |  | 23 | 56 | 30 | 12 | 1.15 | 28 |  |  |  |
| 5 | 1,000 | 2 | 129,017 | 55 | 60 | 7.35 | 173 | 92 | 214 | 153 | 51 | 4.64 | 110 | 47 | 180 | 57 |
| 5 | 1,000 | 3 | 129,017 | 56 | 61 | 7.55 |  | 95 | 219 | 112 | 51 | 4.98 | 112 |  |  |  |
| 11 | 1,000 | 2 | 681,101 | 342 | 404 | 46 | 1,080 | 749 | 1,541 | 865 | 314 | 31 | 663 | 240 | 1,114 | 325 |
| 11 | 1,000 | 3 | 681,101 | 331 | 385 | 44 |  | 759 | 1,519 | 635 | 315 | 32 | 653 |  |  |  |
| 21 | 1,000 | 2 | 2,561,401 | 1,483 | 1,772 | 235 |  | 3,091 | 6,581 | 2,454 | 1,282 | 129 | 2,640 | 932 | 4,521 | 1,257 |
| 21 | 1,000 | 3 | 2,561,401 | 1,548 | 1,805 | 225 |  | 3,413 | 6,991 | 2,462 | 1,314 | 134 | 2,720 |  |  |  |
| 3 | 10,000 | 2 | 410,005 | 174 | 183 | 22 | 323 | 379 | 758 | 427 | 157 | 13 | 344 | 140 | 536 | 149 |
| 3 | 10,000 | 3 | 410,005 | 178 | 179 | 21 |  | 377 | 755 | 308 | 158 | 13 | 348 |  |  |  |
| 5 | 10,000 | 2 | 1,290,017 | 730 | 764 | 83 | 1,980 | 1,342 | 2,919 | 1,545 | 574 | 56 | 1,232 | 432 | 2,086 | 568 |
| 5 | 10,000 | 3 | 1,290,017 | 683 | 745 | 82 |  | 1,333 | 2,843 | 1,128 | 584 | 58 | 1,249 |  |  |  |
| 11 | 10,000 | 2 | 6,810,101 | 4,466 | 4,643 | 630 |  | 8,877 | 18,616 | 6,412 | 3,335 | 330 | 7,054 |  | 12,030 | 3,233 |
| 11 | 10,000 | 3 | 6,810,101 | 4,355 | 4,703 | 647 |  | 9,216 | 18,921 | 6,416 | 3,421 | 350 | 7,486 |  |  |  |

d = 21 with 10,000 rounds was not run, since it needs more than the 15 GB of this machine. Union-find
memory is given at q = 2 only, and the empty cell at d = 11 ran out of memory next to other processes.

What we read from it:

- Everything is linear in the rounds from about 100 rounds on. At d = 5 and 10,000 rounds matching
  takes 2.9 s and 1.5 GiB, and 2.0 s more for the exact kernel's tables. Union-find takes 1.2 s.
- No single step is to blame. For matching at that size, reading is 25 %, edges 26 %, the graph 3 % and
  the first shot 46 %. A faster version of one step would not reach the target.
- q = 2 and q = 3 cost the same to set up.
- Stim keeps the loop in its error model (10 ms at any number of rounds). PyMatching then writes the
  graph out, which takes 2.1 s at d = 5 and 10,000 rounds.

## The input

There are three ways in. All of them give the same thing: lines before, a block of lines with a count
and a detector shift per pass, and lines behind.

1. Text with `repeat` blocks. `read_from_file` has no such blocks today, so the format is new. We
   propose `REPEAT n shift { ... }` with the indices of the first pass inside.
2. A class for error models with loops, which is being built on another branch. It does not exist yet.
   Its plan is lines before, blocks (count, lines, detector shift, inner blocks) and lines behind,
   with the indices of the first pass and a positive shift. We only need one method from it: a model
   with the same head and tail and fewer passes. `unroll()` of that model gives the piece.
3. A flat model whose period is found on reading. This saves the edges, the graph and the first
   shot, but reading stays linear, so at most about 75 % of the time goes away for matching and half
   for union-find. It cannot reach the target.

We must not assume that the lines of a block are those of its noise gates. Lines merge across passes,
and a line that moves only observables merges over all of them. So the piece comes from a complete
model with fewer passes, never from the block alone. A line without detectors changes no
edge, so its other probability does not matter.

Several loops one after the other give one piece each, with the neighbours of the loop as head and
tail. For nested loops we unroll the inner ones and fold the outermost. If the piece then has
more than half of the rounds, we build the flat graph.

## The graph

A node is (period, index). The question is whether the kernels should compute neighbours from that or
read a list. We measured one list of 10 neighbours, flat and folded, with a small test program:

| detectors per period | rounds | flat list, ns | index computed, ns |
| --: | --: | --: | --: |
| 24 | 1,000 | 11.3 | 16.1 |
| 24 | 1,000,000 | 188 | 16.0 |
| 440 | 1,000 | 20.9 | 16.1 |
| 440 | 40,000 | 166 | 16.1 |

A list that fits in the cache is 1.4 times faster than the computation. A list for all rounds of a
long experiment misses the cache at almost every step. (The test jumps around more than a decoder does,
so 188 ns is an upper bound.) The piece takes the better side of both. Its lists are flat and fit in
the cache, and the period of an event is one subtraction when the event enters the piece.

So we don't put the index computation in the kernels. This has three more advantages:

- The same piece serves the exact kernel, the growth kernel, the Numba kernels and PyMatching itself,
  which only takes a flat graph.
- The flat path runs the code of 495ad40c. It can't become slower, since we only add functions beside it.
- Large q needs nothing special. Edges, coefficients and hyperedges come from the code that makes
  them today.

The piece holds the head, W periods and the tail. W must be large enough that the middle does not
feel the ends. We check this when we build it: the middle periods must have equal lists, distances to
the boundary and weights after a shift. If they don't, we double W. We start with 4d rounds.

## Decoding a shot

1. Take the events of the first W periods and decode them in the piece.
2. A cluster is final when its region stays inside the middle of the piece. For union-find the region
   is every edge that grew, also by half. For matching it is the events joined by pairs with
   y(x) + y(z) >= dist(x, z), where y are the duals.
3. Add the observables of final clusters to the prediction. Carry the events of the others.
4. Move on by whole periods and decode the carried events together with the new ones.
5. If a carried cluster now meets the region of a final one, take the final one back and decode both
   together. If a cluster does not fit in the piece, use one with twice the passes, up to the whole
   graph.

A plain cut between two rounds is not enough. We grew union-find clusters at q = 2 and asked how often
a cut goes through a region:

| d | p | cuts that cross a region | rounds of a region, mean | 99.9 % | largest |
| --: | --: | --: | --: | --: | --: |
| 3 | 0.001 | 14 % | 3.6 | 6 | 7 |
| 3 | 0.005 | 51 % | 3.8 | 8 | 11 |
| 5 | 0.001 | 36 % | 3.6 | 7 | 8 |
| 5 | 0.005 | 89 % | 4.0 | 12 | 14 |
| 11 | 0.001 | 91 % | 3.7 | 7 | 9 |

At d = 11 almost every cut is crossed, but no cluster was longer than 9 rounds. So we finish single
clusters and not whole rounds. The numbers come from 40 to 200 shots of 60 to 200 rounds each. The
regions of matching are not measured yet.

The exact kernel alone takes at most 1,048,576 events per shot. In the piece the limit holds per
step, so it does not matter there.

The input can be sparse rows or an iterator of blocks. Then the decoder holds the piece, the carried
events and the last few final clusters. A step back in point 5 can need older events, so a caller who
throws events away must keep a few pieces of them.

## Equal predictions

Union-find is exact by construction. Growth adds the same step to every cluster, and two clusters
affect each other only through an edge that both touch. The order of detectors and edges decides ties.
A shift by whole periods keeps that order, provided the lines of the piece are in the order of the
flat model.

For matching at q = 2 the duals prove it. If the solutions of the parts leave every pair between two
parts with y(x) + y(z) < dist(x, z), they form an optimal solution of the whole shot, and no optimal
matching uses such a pair. When all optimal matchings of a cluster move the same observables, the
prediction is that of the flat graph.

What is left are clusters where optimal matchings disagree, and all of matching at q > 2, where the
edges themselves matter. There PyMatching decides, and we can't prove that its choice depends only on
what is near. We measured it. Two parts of a shot with four empty rounds between them were decoded
alone, together, five periods later and in a shorter graph:

| q | d | p | weights | shots | shots with a tie | different answers |
| --: | --: | --: | :-- | --: | --: | --: |
| 2 | 3 | 0.005 | all equal | 20,000 | 3,906 | 0 |
| 2 | 5 | 0.003 | all equal | 5,000 | 379 | 0 |
| 2 | 5 | 0.003 | 3 levels | 5,000 | 128 | 0 |
| 3 | 3 | 0.005 | all equal | 10,000 | not counted | 0 |
| 3 | 5 | 0.003 | all equal | 3,000 | not counted | 0 |
| 3 | 5 | 0.003 | 3 or 4 levels | 3,000 | not counted | 0 |

With the real weights of these codes there were no ties at all in 45,000 shots at q = 2, since 25 to
32 different weights break them. PyMatching rounds weights against the largest one, so the piece must
hold the largest edge of the whole model. It does, because it has the head, the tail and a period.

The tests we want, before any other code:

- the lines and edges of the piece against those of the flat model after a shift, bit for bit and in
  the same order,
- predictions against the flat decoder for q = 2, 3, 5, 7, a large prime, d = 3 and 5, repetition and
  surface codes, 1 to 200 rounds, dense and sparse input, and real shots without empty rounds,
- the same with all weights equal, so that ties are common, with a count of the ties that were hit,
- random periodic graphs with boundaries at the ends only, edges over two periods and hyperedges,
- shots built to break the rule: a chain of events through every round, an event on each cut, and a
  final cluster that must be taken back,
- every option: `hyperedges`, `matching_passes`, `edges`, `fast`, `max_cluster_cells`, threads, and
  `decode_shots_with_lines`, whose lines must have the same numbers in the same order.

Ties do differ in rare shots once other events are close, see "What is built". We accept this and don't
fall back to the flat graph for them.

## Weights

A noise gate has the same probability in every pass, bit for bit. For merged lines this is not settled,
since the order of a merge can change the last bit. We don't assume it. The piece takes its
probabilities from the model with fewer passes, and the check above compares the middle periods
bit for bit. A period that differs goes to the head or the tail. The first and last rounds have
their own rates and are in the piece as they are.

## Windows

The prototype on `decoding-in-windows` (b748da73) cuts the graph after a buffer and commits. It
already decodes with bounded memory, and its page gives 4 to 13 ms for the first call at d = 3 from 100 to 100,000
rounds. Its
predictions can differ from the whole graph. Its rule stays as it is: at most 3 % more errors than
whole decoding at the 95 % level, on the same shots.

Both can use the same piece. A window is a range of periods of it with a cut at the right end, and
the prototype's `Rounds` would read the piece in place of its own short experiment. The difference is
when a correction is given out. A window answers after a fixed delay. The method here answers when a
cluster is final, which has no fixed bound, but it gives the prediction of the flat graph.

## What we expect

The piece of 20 rounds at d = 5, measured with today's code:

| decoder | q | read | edges | graph | first shot | exact kernel's tables | sum |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| matching | 2 | 1.14 | 1.16 | 0.33 | 1.52 | 4.17 | 8.3 ms |
| matching | 3 | 1.15 | 1.18 | 0.34 | 1.69 | | 4.4 ms |
| union-find | 2 | 1.12 | 0.93 | 0.02 | 0.14 | | 2.2 ms |
| union-find | 3 | 1.14 | 0.94 | 0.02 | 0.15 | | 2.2 ms |

These are estimates:

- d = 5 with 1,000,000 rounds is ready in 2 to 9 ms. Today it would take about 290 s and 150 GiB for
  matching and 120 s and 42 GiB for union-find, going by the 10,000 rounds above. The checks of the
  piece are not in the 2 to 9 ms. Matching at q = 2 has little room, so its tables may have to wait
  until they pay, as today.
- Set-up memory is a few MiB at d = 5 at any number of rounds.
- d = 11 needs about 97 ms for matching with tables and 25 ms for union-find with a piece of 44 rounds.
  d = 21 needs about 710 ms and 210 ms with 84 rounds. The 10 ms hold up to about d = 5. A shorter
  piece would help, since clusters were at most 9 rounds long at d = 11.
- One shot stays linear in the rounds. Carried events are decoded twice. With 7 of 20 rounds carried
  that is up to 1.5 times the work, against fewer cache misses. A union-find shot at d = 5 costs
  1.1 us per event at 100 rounds and 2.0 us at 10,000 rounds today. We expect to be about even at
  10,000 rounds and slower below 1,000.

It isn't worth it in these cases, and the flat graph stays:

- fewer rounds than about three pieces,
- many shots of a few hundred to a thousand rounds, where decoding outweighs the set-up,
- noise near the threshold, where clusters span the piece,
- circuits without a period.

A model without loops keeps the flat graph by default, whatever its length. So no cell of today can
get slower.

## Order of the build

1. The tests above against the flat decoders.
2. The piece from a model with fewer passes, and its checks.
3. Union-find on it. It is the simplest, exact by construction, and covers every q.
4. The exact kernel for matching at q = 2, with a new function that returns clusters.
5. PyMatching on the piece for ties and for q > 2.
6. The `repeat` text, then the class with loops once it exists.

Steps 1 to 5 are done.

## Not tested yet

- The length rule above d = 11 at q = 2 and above d = 7 for matching at q > 2.
- Codes without a boundary at q > 2 on the short graph, but for 3,330 shots of toric codes with d = 4 and 6 at q = 3 and 5,
  which gave the predictions of the flat graph. It took 5 to 27 times as long, and `fitted` never chooses it there.
- Ties with `fast`, above q = 3 on real codes, and at distances above 5.
- Union-find at q > 2 and matching: how long their regions get.
- Hyperedges. Every edge of the surface codes above has at most two detectors. Union-find refuses the
  piece when an edge has more.
- What taking back a cluster costs on its own.
- The first call in a new process.
