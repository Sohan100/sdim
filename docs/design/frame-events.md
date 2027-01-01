# Noise events of the frame sampler

Part of the [sdim documentation](../../README.md).

This page fixes the random draws of a frame sampler that draws noise events, as [noise-events.md](noise-events.md) does for a detector error model. Lemmas, tables and the generator are those of that page. The draws depend on the circuit, q and the seed only. They never depend on which detectors a fault reaches. So a run forwards through the gates and a table made backwards from the detectors use the same draws and give the same rows. The detector samplers of `Program` use these rules from sdim 2.1 on. `sdim._streams.EVENTS` turns this off for tests and for comparisons with 2.0.2, and `sdim._streams.COMPOSITE` at composite q. Without them seeded output is that of 2.0. Initial tableaus that are not a computational basis state keep the sampler of 2.0. A detector that is random without noise, linear or not, has other values in `sample_detectors` than in `simulate`, with the same law.

## What is drawn

The circuit has noise gates $g = 0 .. G-1$ in circuit order, one for each qudit or pair that an `N1` or `N2` acts on. The frame has two kinds of random input.

- Events, which add a Pauli $X^{x_1} Z^{z_1}$, or $X^{x_1} Z^{z_1} \otimes X^{x_2} Z^{z_2}$, at a noise gate.
- Fills, which set a part of the frame to uniform values where the state has a random phase.

The frame is linear over $\mathbb{Z}_q$. A record is a sum of its responses to the events and the fills, and a linear detector is a sum of records. A forward run and the transposed run evaluate the same sum, in another order. This holds for every q, prime or not.

**Lemma 6.** Let every input have a value that is fixed by the circuit, q, the seed and the number of the shot. Then every way to evaluate the sum gives the same row. If the inputs have the right joint law, so has the row. $\square$

An evaluation can leave out an input that reaches no detector. It must still read all other inputs at their own places in the stream, and rule 3 makes that possible.

## 1. Sources

Each noise gate is one source, or none if it never fires. $p$ is its `prob`, a binary64 number, and $r$ is 1 for `'f'` and `'p'`, 2 for `'d'` and 4 for `N2`. $\pi$ is the binary64 number nearest to $p / (1 - q^{-r})$, as in the model.

| Gate | Source | Rate |
|---|---|---|
| `'f'`, `'p'`, `'d'`, `N2`, with $\pi < 1$ | subgroup | $-\ln(1 - \pi)$ |
| The same with $\pi = 1$ | subgroup, one event in every shot | |
| The same with $\pi > 1$ and $p < 1$ | first event, uniform on the Paulis other than the identity | $-\ln(1 - p)$ |
| The same with $p \ge 1$ | the same, one event in every shot | |
| `pauli_probs`, `prob_dist`, with $s < 1$ | first event, one row of the table | $-\ln(1 - s)$ |
| The same with $s \ge 1$ | the same, one event in every shot | |

$s$ is the exact sum of the probabilities of the rows other than the identity. For `prob_dist` it is divided by the exact sum of all entries, which can miss 1 by rounding. All logarithms are the integers of `sdim/_poisson_rates.py`, so they are equal on every platform.

A subgroup source of rank 1 leaves out the events that add nothing. It is a fixed row with rate $\lambda/2$ at q = 2, and a line with rate $\lfloor \lambda (q-1)/q \rfloor$ otherwise. By Lemmas 1 and 3 every gate has its exact law, up to the rounding of $\pi$. No gate needs another route.

Tables always use first events here, also those that have rates. A forward run then needs no transform of the table, and a class key such as `X*` needs no split.

## 2. Tiles and blocks

A tile has $T$ shots, a power of two from 64 to 1024. It is the smallest one with $T \sum_g \lambda_g \ge 256$, and 1024 if there is none. A source with one event in every shot counts as $\lambda_g = 1$. So a large circuit has short tiles, and its first shot does not pay for 1024. The rule does not look at the number of blocks. Surface code circuits with 100 rates from $10^{-4}$ to $10^{-2}$ have 23 blocks, and longer tiles made 4,096 shots at most a fifth faster at d = 3 and 5 and no faster at d = 11. With the rates spread from $10^{-30}$ to $10^{-2}$ there were 282 blocks at d = 11, and doubling $T$ made 4,096 shots 15 % faster and the first shot 40 % slower.

The sources have a form (flip, phase, one-qudit uniform, two-qudit uniform, then the first events by the number of value words) and a rate class, the integer $e$ with $2^{e-1} < \lambda \le 2^e$. Sources with one event in every shot have a class of their own. $\lambda_{\max}$ is the largest rate of the form and class in the whole circuit. The sources of one form and class, in circuit order, are cut into blocks of $K$ sources, and the last block can have fewer. $K$ is the smaller of $2^{20}/T$ and $\lfloor 2^{14} / (T \lambda_{\max}) \rfloor$, and at least 1. A source with one event in every shot is a block of its own. The $B$ blocks are numbered by form, then class from the largest rate down with one event in every shot first, then circuit order.

This needs one pass over the noise gates, and no sort and no alias table.

In a circuit with loops each count grows by the same number in every round of a loop. So the number of a source in its form and class gives its round and its place in the loop body with one division, and so does the number of a record in rule 5. The limits of the blocks are multiples of $K$, and $K$ and $T$ follow from sums over the loop bodies. Nothing has to be written out.

**Lemma 7 (thinning).** Let a block have $k$ sources and $\lambda_{\max} \ge \lambda_i$. Draw $N$ candidates from the Poisson law with mean $T k \lambda_{\max}$. Give each a uniform shot and a uniform source $i$, and keep it with probability $\lambda_i / \lambda_{\max}$, all independent. Then the numbers of kept candidates of source $i$ in shot $s$ are independent Poisson numbers with means $\lambda_i$.

Proof. By Lemma 2 with equal rates, the candidates of the pairs $(i, s)$ are independent Poisson numbers with mean $\lambda_{\max}$. Split each source into two parts with the rates $\lambda_i$ and $\lambda_{\max} - \lambda_i$. By Lemma 2 again, the candidates of the first part have the stated law, and being in it has probability $\lambda_i / \lambda_{\max}$. $\square$

At least half of the candidates are kept, and all of them if the rates in the block are equal.

## 3. Streams

The generator is that of [noise-events.md](noise-events.md), with $D = 1$. A tile $j$ has $B$ blocks of events and $F$ blocks of fills. Their pair numbers are $j(B + F) + b$ and $j(B + F) + B + f$.

## 4. Events

The count, the groups of batches, the shot in the low bits of the 16-bit field and the coefficients in bits 12 to 15 are those of [noise-events.md](noise-events.md). The count has the mean $T k \lambda_{\max}$, an exact integer. The source word $x$ is used in another way.

- The source is $i = \lfloor x k / 2^{64} \rfloor$, in the order of the block.
- The candidate is kept if $xk \bmod 2^{64} < \lfloor 2^{64} \lambda_i / \lambda_{\max} \rfloor$, or if $\lambda_i = \lambda_{\max}$.

Each pair of a source and "kept" has its probability within $2^{-63}$ of the exact one. Here $k$ is the number of sources of the block.

| Form | Value words | Pauli of the event |
|---|---|---|
| Flip, phase | 0 at q = 2, else 1 | $a = 1 + \lfloor x (q-1) / 2^{64} \rfloor$ on X or Z |
| The same with one event in every shot | the same | uniform with zero included: bit 12 of the field at q = 2, else $\lfloor x q / 2^{64} \rfloor$ |
| Uniform, $r$ coefficients | 0 at q = 2, else $\lceil r/m \rceil$ | $(x_1, z_1, x_2, z_2)$ from the field at q = 2, else the digits of the words |
| First event, uniform | $1 + r$ | the first coefficient that is not 0, then the values, see below |
| First event, table | 1 plus the number of stars, at q = 2 only 1 | the row that $x$ picks from the choice table of the gate, then $1 + \lfloor x'(q-1)/2^{64} \rfloor$ for each star of a class key |

In a uniform first event the first word $x$ gives the place $t$ of the first coefficient that is not 0, the smallest $t$ with $x < \lfloor 2^{64} (q^r - q^{r-1-t}) / (q^r - 1) \rfloor$. The last bound is $2^{64}$. Coefficient $c$ has the word $x_c$. It is 0 for $c < t$, $1 + \lfloor x_t (q-1) / 2^{64} \rfloor$ for $c = t$ and $\lfloor x_c q / 2^{64} \rfloor$ after that. This is uniform on the $q^r - 1$ Paulis, because $(q-1) q^{r-1-t}$ of them have their first coefficient at $t$.

A first event counts only if no kept candidate with a smaller number in the same tile and block has the same source and shot. Equal tables share one choice table.

## 5. Fills

Fills are numbered in circuit order without looking at the gates between them. The n qudits have the fills 0 to n - 1 for their Z parts at the start. After them each `M`, `M_X` and `RESET` of a qudit has one fill, numbered in the order of the source circuits, before any pass joins or removes operations. A `RESET` counts here, although it leaves no record for `rec[k]`. This is the numbering of the columns of `Program.sample_measurements`. The fill replaces the Z part after `M` and `RESET`, and the X part after `M_X`. Every one of these operations has its fill, also where it can reach nothing. No other operation has one.

A fill block has 1024 fills. In it, fill $f$ has the values of the 64 shots $64u .. 64u + 63$ of the tile as follows.

- At q = 2 it is one word, that of step $128u + \lfloor f/8 \rfloor$ and lane $f \bmod 8$. Bit $s$ belongs to shot $64u + s$.
- Otherwise it has $W$ words, with $W = 8, 16, 32$ or 64 the smallest that has $64/W \le m$. These are the $W/8$ steps from $(1024 u + f) W/8$ on. Shot $64u + s$ takes digit $\lfloor s/W \rfloor$ of word $s \bmod W$.

$m$ and the digits are those of the spans in [noise-events.md](noise-events.md).

For the first shot alone at q > 2, the forward run can read just digit 0 of word 0. It still advances by $W/8$ steps per fill. Noise events keep their positions in the full tile, even when only shot 0 is requested. The first row therefore agrees with the same row of a longer run.

Only $H$, its inverse and `M_X` bring a Z part of the frame to an X part or a record. A run on the object of a circuit finds the last of them. After it the Z parts reach no record, so the run leaves them out of the gates and draws no more fills. In an encoder whose $H$ gates come first this is half of the work. The other fills keep their numbers, so the rows stay the same. The numba kernel does not do this, and the tests compare the two.

A block of fills has $128W$ generator steps for each run of 64 shots, whether its fills are used or not, at q > 2, where $W$ is the number of words of a fill. If at least 512 steps at the end are unused, we jump over them with a linear map over GF(2), which a plan makes once.

A run that asks for detectors can leave out all fills once it knows that none reaches a detector. A run that does not know draws them, and they cancel. If a fill does reach a detector, which happens for a detector that is random without noise, the table keeps that fill in the list of the detector and reads its word. So these circuits too have the same rows both ways.

## 6. What a call reads and leaves

- `shots` never plays a part in a rule above. The direction can therefore depend on it, and on nothing else but the circuit and q.
- A call takes its seed from NumPy's global generator, with the one draw that it made in 2.0.
- Detectors are shifts from the reference shot, so their values do not need it.
- The call takes one draw of 64 bits from `random`. The reference shot runs from that number when `measurement_results` or `stabilizer_tableau` is read, or at once if the call returns records. It is the shot of the circuits as they were at the call.

### Reading a large circuit

The first read can spend much of its time growing arrays. When the gate array has no reserved space, the plain reader can use the operand count to estimate how many noise sites to reserve. It waits for a group to reach 1,024 sites before using the estimate. For the last detector and observable terms it can allow one extra term per wire, up to 512. These estimates only affect storage.

Some flat circuits spell out each round in full. At every dimension a copy keeps the coefficients modulo q and changes only the record numbers of the terms. After the first group of detectors the reader can validate one round and reuse its data for four or more exact copies. Each copy gets its own gate positions and record numbers. A lookback into the previous round requires the same measurement spacing through resets. An absolute record index rules out this shortcut.

A long run of one kind of noise can keep one period of sites. A hit still has the same site number in the event stream. A later change of kind expands the sites in order. The reader handles the remaining rows individually, including any calls into Python. The draws and their order stay the same.

### First rows and backward propagation

The backward sweep records the end of each set of detector and observable indices. When every set is short, the difference between adjacent ends gives the cost of adding that set. During setup the sampler sums these lengths across a run of noise sites to estimate the work of using the table.

When no H, inverse H or X-basis measurement occurs, no Z component can reach a detector or observable. For any q, the forward pass on a flat circuit can then skip the initial and reset fills. At q above 2 the table then stores only the X entries of each source. A two-qudit draw still supplies all four components, and the sampler takes the first and third. A group whose nonempty sets all have scale one can omit the scale array. Neither optimization changes the draws.

For the first shot alone at q = 2, the sampler takes the low bit of each column and packs each output separately when requested. For longer calls a partial word contributes only the requested rows to the transpose buffer, also when the range starts inside a word. The remaining bits stay outside the output.

## Cost

Counted on rotated surface codes with depolarizing noise at p = 0.001, q = 2 and r = d. A tile of 64 shots at d = 21 has 5,230 events, where 1024 shots would have 83,700.

| Circuit | Noise gates | Gates that reach no detector | Events per shot | T | Events in a tile |
|---|---:|---:|---:|---:|---:|
| d = 3 | 189 | 0 | 0.21 | 1024 | 215 |
| d = 5 | 935 | 0 | 1.04 | 256 | 266 |
| d = 11 | 10,373 | 0 | 11.6 | 64 | 742 |
| d = 21 | 73,143 | 0 | 81.7 | 64 | 5,230 |
| d = 5, 1,000 rounds | 177,050 | 0 | 199 | 64 | 12,700 |

The table made backwards draws no more events than a sampler of the error model does, since every gate counts there too.
