# Noise events

Part of the [sdim documentation](../README.md).

This page has the theory and the random streams of a sampler that draws noise events directly. `sdim/_poisson_rates.py` holds the rates, `sdim/_poisson_tables.py` the tables and `sdim/_poisson_plan.py` every constant of the rules. `tests/_poisson_reference.py` is the whole sampler in plain Python. The DEM samplers draw from it with `SDIM_DEM_EVENTS=1` (`sdim/_dem_event_sampler.py`). Without the switch their seeded output is what it was. The option is experimental, and its seeded rows can change in any release.

Today's samplers ask of every mechanism in which shots it fires. The event sampler takes a block of many mechanisms and a tile of many shots together. It draws how many events fall into the block and tile, and then the mechanism and the shot of each event. The cost follows the number of events. It does not depend on q. The number of different probabilities in the model has little effect, since a block can hold sources of any rates.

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

**Lemma 7 (candidates).** Give each source $i$ a number $\mu_i \ge \lambda_i$. Draw $N$ candidates from the Poisson law with mean $T \sum_i \mu_i$. Give each a uniform shot, and source $i$ with probability $\mu_i / \sum_j \mu_j$, and keep it with probability $\lambda_i / \mu_i$, all independent. Then the numbers of kept candidates of source $i$ in shot $s$ are independent Poisson numbers with means $\lambda_i$.

Proof. We split source $i$ into two parts with rates $\lambda_i$ and $\mu_i - \lambda_i$. By Lemma 2 the numbers of candidates of all parts in all shots are independent Poisson numbers with these means. A candidate of source $i$ is in the first part with probability $\lambda_i / \mu_i$. $\square$

With this lemma the choice of a source needs no table with an entry for each of them. We give all sources with similar rates the largest rate among them, choose one of them uniformly, and drop a few candidates.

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
| The same at exactly $1 - 1/\lvert H \rvert$, so $\pi = 1$ | $F(\chi) = 0$, the rate is infinite | One event in every shot, uniform on all of $H$ |
| Class keys without a split | some $\lambda_T < 0$ | The model refuses it already. The frame sampler keeps its present route |
| Table at $q = 2$ with some $\nu(a) < 0$ or $F(c) \le 0$ | for example `{"X": 0.01, "Z": 0.1}` with no `XZ` | First events, below |
| Table at $q > 2$ | the listed Paulis are rarely a whole subgroup. A single Pauli with probability $p$ has $\nu(2a) \approx -p^2/2$ | First events, below |

Some tables at $q > 2$ do have rates, such as one that lists every Pauli with nearly equal weights. The sampler does not look for them. First events are exact for all tables, and their cost does not depend on q.

**Lemma 3 (first events).** Let a channel apply one of its rows with total probability $s < 1$, row $k$ with probability $p_k$. Give it events with rate $-\ln(1 - s)$, keep only the first event of the channel in each shot, and let that event choose row $k$ with probability $p_k / s$. This is the law of the channel.

Proof. A shot has at least one event with probability $1 - e^{\ln(1-s)} = s$, and the row of its first event is independent of the number of events. $\square$

"First" can be any order that does not look at the chosen rows. The order of the draws is one. With $s = 1$ every shot has exactly one event.

So every model that `sdim.dem` accepts can be sampled from events, and only gates that the model refuses need the present route.

### Rows with a star

A table may hold rows such as $X, X^*$, which fix some exponents and leave others open. This form is internal and off for now. Row $k$ with $m$ stars stands for $(q-1)^m$ Paulis, each with probability $p_k / (q-1)^m$. Every star draws a number of its own, so $X, X^* Z^*$ has two independent ones. A heralded erasure needs such rows, since its Paulis with the ancilla are not a class.

**Lemma 3a.** Let the first event of a channel choose row $k$ with probability $p_k / s$ as in Lemma 3, and let it then draw one number for each star of the row, independent and uniform on $1, \dots, q-1$. This is the law of the channel.

Proof. A Pauli $P$ of row $k$ is chosen with probability $(p_k / s) (q-1)^{-m}$ given an event, and rows add up for a Pauli that is in several. So this is Lemma 3 for the table with every Pauli written out. $\square$

The cost has no $q$ in it. For the events, the word that picks the row comes first, and the stars take the value words after it, in the order $x_1, z_1, x_2, z_2$ of the coordinates. A block reserves as many value words as its row with the most stars needs, so that the place of a word does not depend on the row.

The event samplers do not draw these rows yet. The chain walk and the event frame decline a model or circuit with one, and the default walk, the fast walk and the plain frame kernel draw it by Lemma 3a. In a list of fired mechanisms, a table with a star gives its row and then one number per coordinate, 0 where the row has no star.

## How exact the rates are

`event_sources` works in integers in units of $2^{-128}$. A logarithm is the floor of the exact value, decided by an enclosure that is refined until it is certain, so every platform finds the same integer. The native builder has its own logarithm with 192 bits after the point and a proven error, and it asks the Python code when that does not settle the floor. The rate of a source is within 2 units of the exact one. In a table at $q = 2$ a rate within $2^{-128}$ of 0 counts as 0, and any rate below that makes the table use first events.

`tests/test_poisson_rates.py` compares the events with exact enumeration of the circuit and of the model at q = 2, 3 and 5. It also compares every Fourier component of the law with the exact one, to 35 digits.

## Tables

Every random choice is a comparison of 64-bit integers. This section fixes the tables that the draws below read. They are defined by exact integers and floors, so any correct program makes the same bytes. No step needs floating point or a math library. A program can use doubles where it can prove that the result is the same, as in Lemma 1a.

Rates are integers in units of $2^{-128}$, as above. The sources of the blocks have no choice table. Section 2 of the rules below has what they need.

**Count table.** It belongs to a mean $M$, the exact number of candidates of a block in a tile, as an integer in the same units. Let $c_n = \lfloor 2^{64} \, \mathrm{Prob}(\mathrm{Poisson}(M) \le n) \rfloor$. Let $n_0$ be the first $n$ with $c_n > 0$, and $n_1$ the first with $c_n = 2^{64} - 1$. The table is $n_0$ and the list $c_{n_0}, \dots, c_{n_1}$. A word $u$ gives the count $n_0 + \#\{n : c_n \le u\}$. Every probability is within $2^{-64}$ of the Poisson one.

**A count without its table.** A call for a few shots, or for the first few tiles, can find $N$ from a sum in doubles. Let $m = \lfloor M \rfloor$ and $t_n = \mathrm{Prob}(N = n) / \mathrm{Prob}(N = m)$, so $t_m = 1$. The program makes $t_n$ from its neighbour on both sides of $m$, up to the first term below $2^{-60}$, and gives up if a side needs more than 2,500 steps. Let $S$ be the sum of all exact terms and $S_n$ that of the terms up to $n$, so $\mathrm{Prob}(N \le n) = S_n / S$. The program compares sums $\hat S_n$ with $\hat x$, its value of $u \hat S / 2^{64}$. It takes $n$ only if $\hat S_n - \hat x$ and, for $n > 0$, $\hat x - \hat S_{n-1}$ are both above $10^{-10} \hat S$. Otherwise the count table decides.

**Lemma 1a.** A number that the program takes is the one of the count table, for any rounding of the single operations, and with or without fused multiply-add.

Proof. Let $\eta = 2^{-52}$. An operation in doubles has a relative error of at most $\eta$ in every rounding mode, and nothing here underflows. A fused multiply-add leaves out the rounding of a product, which is an error of 0 and so allowed. We count errors to first order. The terms of second order are smaller by a factor of $10^{-11}$.

1. The mean is a sum of three limbs. Two of them are rounded, and there are two additions, so its error is at most $3\eta$. The products with powers of two are exact.
2. A step to the next term uses the mean once and has at most three roundings (the inverse of the mean and two products going down, a quotient and a product going up). So a step adds at most $6\eta$, and a term has a relative error of at most $6 \cdot 2500\,\eta = 15000\,\eta$.
3. The sum below $m$ has at most 2,500 additions of positive terms, so its error is at most $17500\,\eta S$. Going up from it adds the errors of other terms and 2,500 more additions, together at most $20000\,\eta S$. Going down takes the terms away again, with their errors and 2,500 more roundings, together at most $35000\,\eta S$. So $\hat S_n$ is within $35000\,\eta S$ of its exact value in each case.
4. $\hat S$ is within $17501\,\eta S$ of $S$, and $\hat x$ has two more roundings, so it is within $17503\,\eta S$ of $u S / 2^{64}$. The difference of the two sides has one more rounding.
5. The ratios $t_{n+1}/t_n$ fall with $n$. If the last of $K \le 2500$ steps on a side ends below $2^{-60}$, its ratio is at most $2^{-60/K} < 0.984$, so the terms left out on this side add up to less than $61 \cdot 2^{-60}$. Since $S \ge 1$, both sides together are below $2^{-52} S = \eta S$, up to the error of the last term.

The sum is below $53000\,\eta S < 1.2 \cdot 10^{-11} S$. A taken $n$ therefore has $\mathrm{Prob}(N \le n) - u/2^{64} > 8 \cdot 10^{-11} > 2^{-64}$, so $c_n \ge u + 1 > u$. For $n > 0$ it has $\mathrm{Prob}(N \le n-1) < u/2^{64}$, so $c_{n-1} \le u$. This is the definition of the number that the count table gives. $\square$

A block leaves the decision to the table with a probability of about $4 \cdot 10^{-10}$ or less.

**Choice table.** It picks the row of a first event, one of $k$ choices with weights $\lambda_i$ and the sum $\Lambda$. Let $S_i = \lambda_0 + \dots + \lambda_{i-1}$, $R_i = \lfloor 2^{64} S_i / \Lambda \rfloor$ and $W_i = R_{i+1} - R_i$. These add up to $2^{64}$, and $W_i / 2^{64}$ is within $2^{-64}$ of $\lambda_i / \Lambda$. The table has $2^b$ cells, with $b \ge 1$ and $2^b$ the smallest power of two that is at least $k$. Cells from $k$ on have weight 0. Every cell has room for $C = 2^{64-b}$, and the alias table is filled as follows.

1. Put the cells with weight below $C$ on the list "small" and the others on the list "large", both in increasing order.
2. While "small" is not empty, take its last cell $s$ and look at the last cell $g$ of "large". Set `threshold[s]` to the weight of $s$ and `alias[s] = g`, and take $C$ minus the weight of $s$ away from the weight of $g$. If the weight of $g$ is now below $C$, move $g$ from "large" to the end of "small".
3. The cells left on "large" have weight exactly $C$. They get `threshold = 0` and `alias` equal to the cell itself.

A word $u$ gives the cell $c = \lfloor u / 2^{64-b} \rfloor$ and the rest $f = u \bmod 2^{64-b}$. The choice is $c$ if $f <$ `threshold[c]`, and `alias[c]` otherwise. Choice $i$ has probability exactly $W_i / 2^{64}$.

A table with one choice has $W_0 = 2^{64}$, one more than 64 bits hold. This happens only when one choice has all of the weight, and only while the table is made. Its cell is "large" and gives $C$ away to every other cell. A program can keep the weights in 65 bits or more, or subtract the first $C$ before it stores the weight. No finished threshold is above $2^{63}$, because $b \ge 1$.

The weights are the probabilities of the visible rows of the channel. Rows with equal effect are one choice, and the choices are in order of first appearance.

## Seeds and streams

These rules fix every random bit. A row depends on the model, the seed and the number of the shot in its stream. It does not depend on anything else. In particular the rows of a seed are the same

- as dense, sparse and bit-packed rows, and in every `dtype`,
- for every `chunk_size`, every number of threads and every way to split the shots over calls,
- with and without post-selection, which only leaves rows out,
- on every instruction set, and in compiled C++, numba and plain Python.

Lists of fired mechanisms are the exception. [Below](#lists-of-fired-mechanisms) is how the events give them, but no public sampler does this yet. A call with `return_fired` for the shots $a$ to $b$ of a stream returns the rows and lists that the default sampler has for its shots $a$ to $b$, and the stream moves on by as many shots. So its rows differ from those of the same call without `return_fired`. They still do not depend on how the shots are split over calls.

### 1. Tiles

Shots are numbered from 0 in each stream, and a call continues where the last one stopped. Tile $j$ is the shots $jT .. jT + T - 1$. $T$ is the largest power of two, at most 1024, with $T \cdot w \le 2^{19}$, and at least 1. Here $w$ is the size in bytes of a row of detectors and observables. It is $\lceil n/8 \rceil$ at $q = 2$, and $n$ times 1, 2 or 4 bytes for $q \le 2^8$, $q \le 2^{16}$ and larger $q$. The type that the caller asks for plays no part.

A tile is always drawn whole. A call that ends inside a tile returns the first part, and the next call returns the rest.

### 2. Blocks

The sources come from `event_sources`, in the order of the model. They are the following.

- A mechanism of rank 1 without a table is a fixed row at $q = 2$ with rate $\lambda / 2$, and a line at $q > 2$ with rate $\lambda (q-1)/q$. The rank is that of its generators, and events that add zero are left out.
- A mechanism of higher rank without a table is a span with rate $\lambda$, zero included.
- A table with rates is one fixed row for each element with a rate above 0. Any other table is a first-event source.

A source without any entry, or with a rate that rounds to 0, is dropped. Sources that do the same are not merged, so a source belongs to one mechanism. Merging would save about 10 percent of the events at $q = 2$ for surface codes. But every span has to be written out as fixed rows first, and that made the set-up at distance 21 almost twice as long.

At $q = 2$ the rows of a mechanism without a table are its first independent generators, the ones that are not a sum of generators before them. At other prime $q$, and for tables, the rows are in reduced row echelon form.

Only a span or a first-event source can have one event in every shot. A mechanism with $\pi = 1$ is uniform on its group with the zero element, so it is a span also at rank 1, and also at $q = 2$.

The sources are sorted by the following keys. The order within equal keys is below.

1. Sources with a rate come before sources with one event in every shot.
2. The kind, in the order fixed row, line, span, first event.
3. The number of rows, for a span and for first events. It is 0 for the other kinds, and for a span of at most 4 rows at $q = 2$.
4. The size class of the source. It is the number of entries of all its rows, rounded up to 1, 2, 4, 6, 8, 16, 32 and so on. For a span of at most 4 rows at $q = 2$ it is the number of targets that are in some row, rounded in the same way.

Sources that agree in keys 1 to 4 are a group. A source with one event in every shot is a block of its own. The other sources of a group are divided as follows, with rates as integers in units of $2^{-128}$. All sizes below are exact integers and can have more than 64 bits.

1. The class of a source is the integer $e$ with $2^{e-1} < \lambda \le 2^e$. For a class $c$ let $n_c$ be its number of sources in the whole model and $\lambda_c$ its largest rate. Its sources are in the order of the model, which runs over all rounds.
2. A class is large if $T n_c \lambda_c > 2^{14} \cdot 2^{128}$ or $n_c > 2^{20} / T$. The large classes come first, from the largest rate down. Each is cut into blocks of $K = \max(1, \min(2^{20}/T, \lfloor 2^{14} \cdot 2^{128} / (T \lambda_c) \rfloor))$ sources, and its last block has the rest.
3. The other classes follow, from the largest rate down. Let $S$ be the sum of $n_{c'} \lambda_{c'}$ over the classes $c'$ that are already in the block of the class before. Class $c$ goes into this block if $T (S + n_c \lambda_c) \le 2^{14} \cdot 2^{128}$, the sum of the $n$ stays at most $2^{20} / T$, and $2^{32} \lambda_c \ge S$. Otherwise it starts a new block. The last condition keeps very rare sources away from frequent ones, see Lemma 9.

So a block has either $k$ sources of one class, or all sources of $C > 1$ classes. $B$ is the number of blocks.

**Cells of a block with several classes.** Let $W = \sum_c n_c \lambda_c$ over the classes of the block and $w = \max(1, \lfloor W / (16 C) \rfloor)$. Class $c$ gets $m_c = \lceil n_c \lambda_c / w \rceil$ cells, in the order of the classes, and $m = \sum_c m_c$.

**Lemma 8.** (a) $C \le 135$ and $m < 33 C$, so $m < 4455$. (b) The candidates of the block have a mean of at most $\frac{17}{16} T W$, and $W < 2 \sum_i \lambda_i$.

Proof. (a) A probability below 1 is at most $1 - 2^{-53}$, so a rate is at least 1 and below $37 \cdot 2^{128} < 2^{134}$. This leaves $e = 0, \dots, 134$. Each $m_c$ is below $n_c \lambda_c / w + 1$, so $m < W/w + C$. If $W \ge 16 C$ then $w > W / (32 C)$ and $m < 33 C$. Otherwise $w = 1$, nothing is rounded, and $m = W < 16 C$. (b) The mean is $T m w$. For $w = 1$ it is $T W$. Otherwise $m w < W + C w \le W + W/16$. In a class $\lambda_c \le 2^e < 2 \lambda_i$, which gives the second bound. $\square$

A class whose rates are far below $w$ has one cell, and nearly all of its candidates are dropped. By (b) all such candidates together are at most one in 17.

**The source of a candidate.** The count table of a block with one class belongs to the mean $T k \lambda_c$, and that of a block with several classes to $T m w$. The source word $x$ of a candidate gives the source and whether the candidate stays.

- With several classes let $y = x m \bmod 2^{64}$, and let $c$ be the class of cell $\lfloor x m / 2^{64} \rfloor$. With one class let $y = x$, and $n_c = k$.
- The source is number $\lfloor y n_c / 2^{64} \rfloor$ of its class, or of the block if it has one class. Let $z = y n_c \bmod 2^{64}$.
- The candidate stays if $z < b_i$. In a block of one class it also stays if $\lambda_i = \lambda_c$.

The bound $b_i$ comes from one division for each class. Let $h$ be the number of bits of $\lambda_c$, and $r_i = \lfloor 2^{64-h} \lambda_i \rfloor$. Let $g = \min(2^{64} - 1, \lfloor 2^{63 + h} / \lambda_c \rfloor)$ for a block of one class, and $g = \min(2^{64} - 1, \lfloor 2^{63 + h} n_c / (m_c w) \rfloor)$ otherwise. Then $b_i = \max(1, \min(2^{64} - 1, \lfloor r_i g / 2^{63} \rfloor))$.

**Lemma 9.** $b_i$ is within 5 of $2^{64} \lambda_i / \lambda_c$ for one class, and within 5 of $2^{64} \lambda_i n_c / (m_c w)$ otherwise.

Proof. Let $d$ be $\lambda_c$ or $m_c w / n_c$. It is at least $\lambda_c \ge 2^{h-1}$, so the exact value of $g$ is at most $2^{64}$, and $r_i < 2^{64}$. Rounding $r_i$ down changes the product by less than $g / 2^{63} \le 2$, rounding $g$ and the limit $2^{64} - 1$ change it by at most $r_i / 2^{63} < 2$, and the last floor changes it by less than 1. The limits of $b_i$ add no error, since $1 \le b_i$ matters only for exact values below 5. $\square$

The number of words $x$ that give a kept candidate of source $i$ is exact up to this bound and the rounding at the ends of an interval. `tests/test_event_blocks.py` counts these words exactly. The share of a source is within $2^{-30}$ of the exact one, relative to the share, also when the rates of a block differ by the full factor of $2^{32}$. In a block of one class it is within $2^{-42}$.

### 3. The generator

Each pair of a tile $j$ and a block $b$ has its own generator. So tiles and blocks can run in any order and on any thread.

- `_stream_key(seed)` gives the 64-bit words `start` and `gamma`, as for today's samplers. Word $n$ of the seeding sequence is `mix(start + (n + 1) * gamma)` mod $2^{64}$, with the output function `mix` of SplitMix64. `gamma` is odd and `mix` is one to one, so all $2^{64}$ words differ.
- The generator of $(j, b)$ has eight lanes. Lane $l$ is a xoshiro256++ generator whose state is the four words from $2^{63} + 2^{61} D + 32 (jB + b) + 4l$ on. $D$ is 0 for the DEM sampler, 1 for the frame sampler, 2 for circuits with T gates and for the fills of [measurement records](measurement-records.md), and 3 for the lists of fired mechanisms.
- $jB + b$ has to stay below $2^{56}$, and a call that would pass this raises an error.
- A step advances all eight lanes once. Step $r$ gives the words $8r + l$, $l = 0 .. 7$.

The words of the seeding sequence are divided as follows.

| Words | Used by |
|---|---|
| $0$ to $2^{62} - 1$ | today's DEM sampler, from 0 up, four for each block of 256 shots |
| $2^{62}$ to $2^{63} - 1$ | reserved for `Program._sample_row` with a seed, one tableau row, from $2^{62}$ up |
| $2^{63} + 2^{61} D$ to $2^{63} + 2^{61} (D + 1) - 1$ | the event stream $D = 0 .. 3$ |

The limit on $jB + b$ keeps each event stream in its own range, since $32 \cdot 2^{56} = 2^{61}$. Today's DEM sampler would need $2^{68}$ shots to reach word $2^{62}$. So no two lanes of any tiles, blocks or samplers with one seed start from the same state, and none starts from the zero state.

### 4. The draws of one tile and block

Step 0 gives the count. Word 0 picks the number of candidates $N$ from the count table of the block. The other seven words are not used. A block with one event in every shot has $N = T$, and its step 0 is drawn and not used.

The candidates $i = 0 .. N - 1$ come in batches of 8, candidate $i$ in batch $g = \lfloor i/8 \rfloor$ and lane $l = i \bmod 8$. The batches come in groups of 4. Every group has the following steps.

1. One shot step. Batch $g$ takes the bits from $16 (g \bmod 4)$ on in the word of its lane, and the shot is their value mod $T$. In a block with one event in every shot, candidate $i$ is an event of shot $i$ and these bits mean nothing. The 16 bits are the field of the candidate. Its bits 12 to 15 are the coefficients of a small span, below.
2. For each of the 4 batches, one source step and then $V$ value steps. The word of lane $l$ in the source step gives the source and says whether the candidate stays. One that does not stay is dropped, with its value words. The others are the events.

So the source step of batch $g$ is step $1 + \lfloor g/4 \rfloor (1 + 4(1 + V)) + 1 + (g \bmod 4)(1 + V)$. Lanes past the last candidate are drawn and not used. A program need not make words that nobody uses. With $N = 0$ only lane 0 is ever needed, and with $N < 8$ only the lanes below $N$.

### 5. The values

| Kind | $V$ | What the event adds |
|---|---|---|
| Fixed row | 0 | the row |
| Line | 1 | the row times $1 + \lfloor x (q-1) / 2^{64} \rfloor$ |
| Span of $r \le 4$ rows at $q = 2$ | 0 | the sum of the rows $t$ with bit $12 + t$ of the field set |
| Any other span of $r$ rows | $\lceil r/m \rceil$ | the sum of $a_t$ times row $t$ |
| First event | 1 | the choice that $x$ picks from the row table of the source |

The shot takes at most 10 bits of the field, because $T \le 1024$, so it is independent of the coefficients.

$x$ is the word of the lane in the value step. For a span with value steps, $m$ is the largest integer with $q^m \le 2^{32}$. Row $t$ takes its $a_t$ from value step $\lfloor t/m \rfloor$. The first row of a step gets $a = \lfloor xq / 2^{64} \rfloor$ and leaves $x' = xq \bmod 2^{64}$ for the next one. The $m$ values of a word are the first $m$ digits of $x / 2^{64}$ in base $q$. Every combination of them has its probability within $2^{-64}$ of $q^{-m}$, so the values of one word are within $2^{-33}$ of uniform in total variation.

In a first-event block, an event counts only if no other event with a smaller $i$ in the same tile and block has the same source and shot.

The row of a shot is the sum mod $q$ of what its events add. Addition commutes, so the order of the work does not change it.

### 6. What is fixed when

The constants 1024, $2^{19}$, $2^{20}$, $2^{14}$, $2^{32}$ and 16, the bits of the field and the sort keys can still change while no public sampler uses the engine. From the release that switches it on they are part of the seeded output.

## Lists of fired mechanisms

`return_fired` asks which mechanisms fired and what each of them drew. The events above do not say all of it. A mechanism of rank 1 leaves out the events that add nothing, but a mechanism that fires and draws the zero element belongs in the list. Generators that depend on each other can give one effect in several ways. A second draw adds what is missing. It reads the events of the first one and has its own words, $D = 3$. So it cannot change a row. `sdim._poisson_fired` draws the lists. It is internal, and no public sampler uses it.

### The law

Take a subgroup mechanism $m$ with probability $\pi_m$, rate $\lambda_m$ and $r$ generators. When it fires it draws coefficients $a$, uniform on $\mathbb{Z}_q^r$, and adds $\varphi(a) = \sum_t a_t g_t$. Let $H$ be the image of $\varphi$ and $K$ its kernel, so $|H| \, |K| = q^r$.

**Lemma 4.** Do the following for every shot.

1. An event that added $h$ gets coefficients that are uniform on $\varphi^{-1}(h)$.
2. Every mechanism whose sources leave out the zero element has more events, a Poisson number with mean $\lambda_m / |H|$. Each gets coefficients uniform on $K$.

A mechanism is fired if it got at least one event, and its coefficients are the sum mod $q$ over its events. Then the mechanisms are independent, $m$ is fired with probability $\pi_m$, the coefficients of a fired mechanism are uniform on $\mathbb{Z}_q^r$, and the row of the shot is the sum of $\varphi(a)$ over the fired mechanisms.

Proof. Give each pair $(m, a)$ its own source with rate $\lambda_m / q^r$. By Lemma 2 these are independent. A source of the first draw is the union of the pairs of one mechanism with an effect in one group (a span), or with an effect in it other than 0 (a fixed row or a line). Given an event of the source, and given $h$, the $|K|$ pairs with effect $h$ have equal rates, so the coefficients are uniform on $\varphi^{-1}(h)$, which is step 1. The pairs of $m$ with effect 0 have the total rate $|K| \lambda_m / q^r = \lambda_m / |H|$, and they are independent of all others, which is step 2. So all pairs have their right law, and $m$ has a Poisson number of events with mean $\lambda_m$, each uniform on $\mathbb{Z}_q^r$. Lemma 1 on the group $\mathbb{Z}_q^r$ gives $\pi_m$ and the uniform coefficients. The row is a sum of effects, and $\varphi$ is linear. $\square$

The number of fired mechanisms is then a sum of independent indicators with probabilities $\pi_m$, which is the law of `fault_count_distribution`.

**Lemma 5 (tables).** Let a table have visible rows with total probability $s'$ and rows without effect with total $z$. Let $h$ be the sum of what the events of the table added in a shot. If $h \ne 0$, the table is fired, and its row is one of those with effect $h$, in proportion to their probabilities. If $h = 0$, it is fired with probability $z / (1 - s')$, and its row is one of those without effect, in proportion to theirs. This is the law of the table.

Proof. The events give $h$ the law of the effect of the table, by Lemma 3 or by the rates of the table. So $h = 0$ has probability $1 - s'$, and the step above is the conditional law of the row given its effect. $\square$

The second case uses events too, with rate $-\ln(1 - z / (1 - s'))$. The first such event in a shot counts, and only if $h = 0$. With $z = 1 - s'$ there is one in every shot.

A mechanism without any entry in its generators is not in the lists, as today. A mechanism with $\pi = 1$ has exactly one event in every shot, a span or a first event, and only step 1 applies to it.

### The draws

The stream $D = 3$ has $B$ blocks of marks, one for each block of the first draw, and $B'$ blocks of zero events. In tile $j$ their pair numbers are $j(B + B') + b$ and $j(B + B') + B + b'$.

- **Generators and solutions.** Go through the generators of a mechanism in order. One that is a combination of the basic ones before it is free, and the others are basic. $\varphi^{-1}(h)$ is one solution that uses basic generators only, plus $\sum_f c_f k_f$ over the free generators in order. $k_f$ has 1 at $f$ and minus the combination that makes $g_f$ at the basic ones. The $c_f$ are the values of the event's value words, as for a span.
- **Marks of block $b$.** An event keeps the batch and lane of its candidate. Each batch has $V'$ value steps, and there is no part for the count or the shot. $V'$ is the largest need of a source of the block. A mechanism without a table needs the words for its $c_f$. A table needs 1 if some effect other than 0 has more than one row, and else 0. Without free generators there is one solution, $V' = 0$ and nothing is drawn. This is the usual case, and at $q = 2$ the coefficients in the field are then the answer.
- **Rows of tables with $h \ne 0$.** The value word of the table's first event in the shot picks the row, from a choice table of the rows with effect $h$. First means the smallest pair of block and candidate number. Candidates that are dropped do not count.
- **Zero events.** The sources are the mechanisms of step 2 with rate $\lfloor \lambda_m / |H| \rfloor$, and the tables with $z > 0$ and a generator entry. Step 2 is for rank 1 with a rate and for rank 0, where $|H| = 1$. A mechanism of rank 0 with $\pi = 1$, and a table with $z \ge 1 - s'$, have one event in every shot. Three keys make the groups: with a rate before one in every shot, mechanisms before tables, and the number of value steps. Each group is divided into classes and blocks as in rule 2, by the rates of the zero events. They are drawn as in rule 4 with $D = 3$, so a candidate can be dropped here too. Their value words give the $c_f$, or pick the row from the table's rows without effect. A table has a value step only if it has more than one such row.
- **Composite $q$.** The basic generators are the ones that aren't empty, and the empty ones are free. The rows of a table count as different effects if their coefficients on the generators that aren't empty differ.

### Kept lists

The lists of one shot need the events of its whole tile. So a stream that is read a few shots at a time draws ahead and keeps what is left for the next calls. The first call draws its own shots only. After it, a call that finds nothing kept draws 8 times as many shots as the last draw, up to the end of the tile. This is a rule for speed, and the lists of a shot do not depend on it. It keeps the lists of one tile at most.

## Weights of shots

A rare event of a model shows up more often in a model with larger probabilities $\pi'$. Draw the shots there, and give a shot the weight $w = P / P'$, the ratio of its probabilities in the two models. The mean of $w$ over the shots with the event is then its probability in the first model, without bias.

**Lemma 6.** Let the two models have the same generators and the same table rows. For the shot with the fired set $F$,

$$w = \prod_{m \in F} \frac{\pi_m}{\pi'_m} \prod_{m \notin F} \frac{1 - \pi_m}{1 - \pi'_m},$$

where a table in $F$ with the row $k$ has the factor $p_k / p'_k$ in place of $\pi_m / \pi'_m$.

Proof. The mechanisms are independent. The coefficients of a fired mechanism without a table are uniform on $\mathbb{Z}_q^r$ in both models, so they cancel. $\square$

So $\ln w$ is one number of the two models plus one term for each fired mechanism, and the lists are all it needs. `sdim._poisson_weights` does this. It refuses a pair of models where the first has an outcome that the second never gives, because no weight makes up for it. It also refuses $\pi_m = 1$ with $\pi'_m < 1$, where all shots without $m$ have the weight 0. $\pi_m = \pi'_m = 1$ is fine. Mechanisms without any entry in their generators change no row and have no part in the weight. This module is internal too.

The weight of a row alone would be a sum over all fired sets that give it, which is hard to compute. Given the row, the mean of the weight of the lists is the weight of the row. So the estimate has the same mean, and its variance is at least as large.

## Known limits

The set-up of a sampler takes longer than that of today's sampler in the following two cases. The times are in microseconds, with the native code on one Xeon at 2.1 GHz.

- **Tables.** The times are for one mechanism of a model with 300. A mechanism with a `PauliTable` needs the rates of its rows, and today's sampler needs only their probabilities.
- **Many different probabilities.** Each one has its own exact rate. The times are for a model with a plain list of 12,000 mechanisms, all with different probabilities. They are drawn log-uniformly from the range in the table.

| Set-up | Events | Today |
|---|---|---|
| A table at $q = 2$ with 4 rows | 61 | 13 |
| A table at $q = 2$ with 16 rows | 75 | 14 |
| A table at $q = 3$ with 5 rows | 39 | 13 |
| A table at $q = 3$ with 60 rows | 144 | 18 |
| 12,000 probabilities from $10^{-4}$ to $10^{-2}$ at $q = 2$ | 1351 | 1305 |
| 12,000 probabilities from $10^{-9}$ to 0.49 at $q = 2$ | 1528 | 1307 |
| 12,000 probabilities from $10^{-4}$ to $10^{-2}$ at $q = 3$ | 1663 | 1309 |
| 12,000 probabilities from $10^{-9}$ to 0.49 at $q = 3$ | 1919 | 1319 |

## Credit

Writing Pauli noise as independent events goes back to the error models of Stim (C. Gidney, "Stim: a fast stabilizer circuit simulator", Quantum 5, 497, 2021). The laws on a group with rates are the compound Poisson laws of probability theory.
