# Noise events

Part of the [sdim documentation](../README.md).

This page has the theory and the random streams of a sampler that draws noise events directly. `sdim/_poisson_rates.py` holds the rates. No public sampler uses it yet, so seeded output is what it was.

Today's samplers ask of every mechanism in which shots it fires. The event sampler takes a block of many mechanisms and a tile of many shots together. It draws how many events fall into the block and tile, and then the mechanism and the shot of each event. The cost follows the number of events. It does not depend on q, or on how many different probabilities the model has.

## The law

Let $G$ be the group of detector and observable values, $\mathbb{Z}_q^n$, and $H$ a subgroup of it. A subgroup mechanism adds a uniform element of $H$ with probability $\pi$ and nothing otherwise.

**Lemma 1.** Let $N$ be Poisson with mean $\lambda$, and let each of $N$ events add its own independent uniform element of $H$. The sum has the law of the subgroup mechanism with $\pi = 1 - e^{-\lambda}$.

Proof. With $N = 0$, which has probability $e^{-\lambda}$, the sum is 0. With $N \ge 1$ the last event adds a uniform element of $H$ to an element of $H$, and the result is uniform on $H$ whatever the others were. $\square$

So the rate of a subgroup mechanism is $\lambda = -\ln(1 - \pi)$. An event that adds the zero element does nothing. Leaving those events out gives a Poisson number of events with mean $\lambda (1 - 1/|H|)$, each uniform on the non-zero elements.

**Lemma 2.** Take independent sources $i$ with rates $\lambda_i$ and a tile of $T$ shots. Draw $N$ from the Poisson law with mean $T \Lambda$, where $\Lambda = \sum_i \lambda_i$. Give each event, independently, the source $i$ with probability $\lambda_i / \Lambda$ and a uniform shot. Then the numbers of events $N_{i,s}$ of source $i$ in shot $s$ are independent Poisson numbers with means $\lambda_i$.

Proof. For counts $n_{i,s}$ with sum $n$, the probability is

$$e^{-T\Lambda} \frac{(T\Lambda)^n}{n!} \cdot \frac{n!}{\prod_{i,s} n_{i,s}!} \prod_{i,s} \left( \frac{\lambda_i}{T\Lambda} \right)^{n_{i,s}} = \prod_{i,s} e^{-\lambda_i} \frac{\lambda_i^{n_{i,s}}}{n_{i,s}!}. \qquad \square$$

The two lemmas give the whole model. All mechanisms and all shots are independent, as they have to be. Three more facts follow from Lemma 2.

- Sources that add the same thing can be merged, and their rates add.
- A source can be split into parts whose rates add up to its rate. At $q = 2$ a uniform element of a group with $2^k$ elements becomes $2^k - 1$ fixed rows with rate $\lambda / 2^k$ each.
- The blocks can be any partition of the sources, and the tiles any partition of the shots. This changes the numbers drawn, never the law.

## Which channels have a rate

Let $P$ be the law of what one channel adds, on a finite abelian group $A$, and $F(\chi) = \sum_a P(a) \chi(a)$ its Fourier transform. A Poisson number of events with rate $\nu(a) \ge 0$ for each $a \ne 0$ has the transform $\exp(\sum_a \nu(a) (\chi(a) - 1))$. So a channel has rates exactly when some choice of logarithms gives

$$\nu(a) = \frac{1}{|A|} \sum_\chi \ln F(\chi) \, \overline{\chi(a)} \ge 0 \quad \text{for all } a \ne 0.$$

This needs $F(\chi) \ne 0$ everywhere. It also needs the set of $a$ with $P(a) > 0$ to be a subgroup, because sums of events are possible outcomes too. At $q = 2$ every $F(\chi)$ is real, has to be positive, and the logarithm is the real one. To second order in the probabilities $\nu(a) = P(a)/P(0) - \frac12 \sum_{b + c = a} P(b) P(c) / P(0)^2$ with $b, c \ne 0$. A channel that makes $a$ rarer than two of its other events together would has a negative rate there.

| Channel | Rate | Each event adds |
|---|---|---|
| `N1` `'f'` or `'p'`, `prob=p` | $-\ln(1 - \frac{pq}{q-1})$ | a uniform multiple of X or Z, zero included |
| `N1` `'d'`, `prob=p` | $-\ln(1 - \frac{p q^2}{q^2-1})$ | a uniform Pauli, the identity included |
| `N2`, `prob=p` | $-\ln(1 - \frac{p q^4}{q^4-1})$ | a uniform two-qudit Pauli, the identity included |
| Class keys | $\lambda_T$ of each subgroup $T$, from the split in `sdim.dem` | a uniform Pauli supported on $T$ |
| Table at $q = 2$ (`pauli_probs`, `prob_dist`) | $\nu(a) = 2^{-r} \sum_c (-1)^{a \cdot c} \ln F(c)$ for each $a$ | the Pauli $a$ |
| Table at $q > 2$ | none is used, see below | |

Without the zero element the first rate is $\frac{q-1}{q}$ times as large. At $q = 2$ that is $-\frac12 \ln(1 - 2p)$, the known rate of a bit flip. No formula has a sum over residues, and the rates of a subgroup tend to $-\ln(1-p)$ at large $q$.

A detector error model keeps $\pi$ as a binary64 number. The rates here are those of that number, read exactly, and the law of the events is the law of the model. A table is first projected to what the detectors and observables see. Rows that shift nothing are dropped and rows with equal shifts are added, so a table without rates can still have visible ones.

### Channels without a rate

| Channel | Why | What to do |
|---|---|---|
| `N1` or `N2` with `prob` above $1 - 1/\lvert H \rvert$, which is $\frac{q-1}{q}$ for a flip | $F(\chi) < 0$ | The model refuses it already. The frame sampler keeps its present route |
| The same at exactly $1 - 1/\lvert H \rvert$, so $\pi = 1$ | $F(\chi) = 0$, the rate is infinite | One event in every shot |
| Class keys without a split | some $\lambda_T < 0$ | The model refuses it already. The frame sampler keeps its present route |
| Table at $q = 2$ with some $\nu(a) < 0$ or $F(c) \le 0$ | for example `{"X": 0.01, "Z": 0.1}` with no `XZ` | First events, below |
| Table at $q > 2$ | the listed Paulis are rarely a whole subgroup. A single Pauli with probability $p$ has $\nu(2a) \approx -p^2/2$ | First events, below |

Some tables at $q > 2$ do have rates, such as one that lists every Pauli with nearly equal weights. The sampler does not look for them. First events are exact for all tables, and their cost does not depend on q.

**Lemma 3 (first events).** Let a channel apply one of its rows with total probability $s < 1$, row $k$ with probability $p_k$. Give it events with rate $-\ln(1 - s)$, keep only the first event of the channel in each shot, and let that event choose row $k$ with probability $p_k / s$. This is the law of the channel.

Proof. A shot has at least one event with probability $1 - e^{\ln(1-s)} = s$, and the row of its first event is independent of the number of events. $\square$

"First" can be any order that does not look at the chosen rows. The order of the draws is one. With $s = 1$ every shot has exactly one event.

So every model that `sdim.dem` accepts can be sampled from events, and only gates that the model refuses need the present route.

## How exact the rates are

`event_sources` works in integers in units of $2^{-128}$. A logarithm is the floor of the exact value, decided by an enclosure that is refined until it is certain, so every platform finds the same integer. Merging adds these integers. The rate of a source with $m$ parts is therefore within $2m$ units of the exact one. In a table at $q = 2$ a rate within $2^{-128}$ of 0 counts as 0, and any rate below that makes the table use first events.

`tests/test_poisson_rates.py` compares the events with exact enumeration of the circuit and of the model at q = 2, 3 and 5. It also compares every Fourier component of the law with the exact one, to 35 digits.

## Tables

Every random choice is a comparison of 64-bit integers. This section fixes the tables that the draws below read. They are defined by exact integers and floors, so any correct program makes the same bytes. No step uses floating point or a math library.

Rates are integers in units of $2^{-128}$, as above. A block has sources $0 .. k-1$ with rates $\lambda_i$, and $\Lambda$ is their exact sum.

**Count table.** It belongs to a mean $M = T\Lambda$, an exact integer in the same units. Let $c_n = \lfloor 2^{64} \, \mathrm{Prob}(\mathrm{Poisson}(M) \le n) \rfloor$. Let $n_0$ be the first $n$ with $c_n > 0$, and $n_1$ the first with $c_n = 2^{64} - 1$. The table is $n_0$ and the list $c_{n_0}, \dots, c_{n_1}$. A word $u$ gives the count $n_0 + \#\{n : c_n \le u\}$. Every probability is within $2^{-64}$ of the Poisson one.

**Choice table.** It picks one of $k$ sources with weights $\lambda_i$. Let $S_i = \lambda_0 + \dots + \lambda_{i-1}$, $R_i = \lfloor 2^{64} S_i / \Lambda \rfloor$ and $W_i = R_{i+1} - R_i$. These add up to $2^{64}$, and $W_i / 2^{64}$ is within $2^{-64}$ of $\lambda_i / \Lambda$. The table has $2^b$ cells, with $2^b$ the smallest power of two that is at least $k$. Cells from $k$ on have weight 0. Every cell has room for $C = 2^{64-b}$, and the alias table is filled as follows.

1. Put the cells with weight below $C$ on the list "small" and the others on the list "large", both in increasing order.
2. While "small" is not empty, take its last cell $s$ and look at the last cell $g$ of "large". Set `threshold[s]` to the weight of $s$ and `alias[s] = g`, and take $C$ minus the weight of $s$ away from the weight of $g$. If the weight of $g$ is now below $C$, move $g$ from "large" to the end of "small".
3. The cells left on "large" have weight exactly $C$. They get `threshold = 0` and `alias` equal to the cell itself.

A word $u$ gives the cell $c = \lfloor u / 2^{64-b} \rfloor$ (0 when $b = 0$) and the rest $f = u \bmod 2^{64-b}$. The choice is $c$ if $f <$ `threshold[c]`, and `alias[c]` otherwise. Source $i$ has probability exactly $W_i / 2^{64}$.

**First-event sources** have a second choice table for their rows, made the same way from the row weights.

## Seeds and streams

These rules fix every random bit. A row depends on the model, the seed and the number of the shot in its stream. It does not depend on the thread count, on `chunk_size`, on the sizes of earlier calls, on the output type, on the instruction set, or on whether the kernel is compiled C++ or numba.

### 1. Tiles

Shots are numbered from 0 in each stream, and a call continues where the last one stopped. Tile $j$ is the shots $jT .. jT + T - 1$. $T$ is the largest power of two, at most 1024, with $T \cdot w \le 2^{19}$, and at least 1. Here $w$ is the size in bytes of a row of detectors and observables. It is $\lceil n/8 \rceil$ at $q = 2$, and $n$ times 1, 2 or 4 bytes for $q \le 2^8$, $q \le 2^{16}$ and larger $q$. The type that the caller asks for plays no part.

A tile is always drawn whole. A call that ends inside a tile returns the first part, and the next call returns the rest.

### 2. Blocks

The sources come from `event_sources`, merged and in order of first appearance in the model. They are sorted by the following keys, and ties keep their order.

1. Sources with a rate come before sources with one event in every shot.
2. The kind, in the order fixed row, line, span, first event.
3. The number of rows, for a span. It is 0 for the other kinds.
4. The size class of the source. It is the number of entries of all its rows, rounded up to 1, 2, 3, 4, 8, 16, 32 and so on.
5. The smallest target of the source.

A block is a run of sources that agree in keys 1 to 4. A new block starts when the block would pass $2^{20} / T$ sources, or when it would pass a mean of $2^{14}$ events in a tile. A source with one event in every shot is a block of its own. $B$ is the number of blocks.

### 3. The generator

Each pair of a tile $j$ and a block $b$ has its own generator. So tiles and blocks can run in any order and on any thread.

- `_stream_key(seed)` gives the 64-bit words `start` and `gamma`, as for today's samplers. Word $n$ of the seeding sequence is `mix(start + (n + 1) * gamma)` mod $2^{64}$, with the output function `mix` of SplitMix64. `gamma` is odd and `mix` is one to one, so all $2^{64}$ words differ.
- The generator of $(j, b)$ has eight lanes. Lane $l$ is a xoshiro256++ generator whose state is the four words from $2^{63} + 2^{61} D + 32 (jB + b) + 4l$ on. $D$ is 0 for the DEM sampler, 1 for the frame sampler, 2 for circuits with T gates, and 3 is free.
- $jB + b$ has to stay below $2^{56}$, and a call that would pass this raises an error.
- A step advances all eight lanes once. Step $r$ gives the words $8r + l$, $l = 0 .. 7$.

No two lanes of any tiles, blocks or samplers with one seed start from the same state, and none starts from the zero state. Today's DEM sampler takes the same words from 0 up, four for each 64 shots, so it would need $2^{67}$ shots to reach these.

### 4. The draws of one tile and block

Step 0 gives the count. Word 0 picks the number of events $N$ from the count table of the block. The other seven words are not used. A block with one event in every shot has $N = T$, and its step 0 is drawn and not used.

The events $i = 0 .. N - 1$ come in batches of 8, event $i$ in batch $g = \lfloor i/8 \rfloor$ and lane $l = i \bmod 8$. The batches come in groups of 4. Every group has the following steps.

1. One shot step. Batch $g$ takes the bits from $16 (g \bmod 4)$ on in the word of its lane, and the shot is their value mod $T$. In a block with one event in every shot, event $i$ lands on shot $i$ and this step is drawn and not used.
2. For each of the 4 batches, one source step and then $V$ value steps. The word of lane $l$ in the source step picks the source from the choice table of the block.

So the source step of batch $g$ is step $1 + \lfloor g/4 \rfloor (1 + 4(1 + V)) + 1 + (g \bmod 4)(1 + V)$. Lanes past the last event are drawn and not used.

### 5. The values

| Kind | $V$ | What the event adds |
|---|---|---|
| Fixed row | 0 | the row |
| Line | 1 | the row times $1 + \lfloor x (q-1) / 2^{64} \rfloor$ |
| Span of $r$ rows | $\lceil r/m \rceil$ | the sum of $a_t$ times row $t$ |
| First event | 1 | the row that $x$ picks from the row table of the source |

$x$ is the word of the lane in the value step. For a span, $m$ is the largest integer with $q^m \le 2^{32}$. Row $t$ takes its $a_t$ from value step $\lfloor t/m \rfloor$. The first row of a step gets $a = \lfloor xq / 2^{64} \rfloor$ and leaves $x' = xq \bmod 2^{64}$ for the next one. The $m$ values of a word are the first $m$ digits of $x / 2^{64}$ in base $q$. Every combination of them has its probability within $2^{-64}$ of $q^{-m}$, so the values of one word are within $2^{-33}$ of uniform in total variation.

In a first-event block, an event counts only if no event with a smaller $i$ in the same tile and block has the same source and shot.

The row of a shot is the sum mod $q$ of what its events add. Addition commutes, so the order of the work does not change it.

### 6. What is fixed when

The constants 1024, $2^{19}$, $2^{20}$ and $2^{14}$ and the sort keys can still change while no public sampler uses the engine. From the release that switches it on they are part of the seeded output.

## Credit

Writing Pauli noise as independent events goes back to the error models of Stim (C. Gidney, "Stim: a fast stabilizer circuit simulator", Quantum 5, 497, 2021). The laws on a group with rates are the compound Poisson laws of probability theory.
