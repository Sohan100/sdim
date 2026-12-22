# Noise events

Part of the [sdim documentation](../README.md).

This page has the theory of a sampler that draws noise events directly. `sdim/_poisson_rates.py` holds the rates. No public sampler uses it yet, so seeded output is what it was.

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

## Credit

Writing Pauli noise as independent events goes back to the error models of Stim (C. Gidney, "Stim: a fast stabilizer circuit simulator", Quantum 5, 497, 2021). The laws on a group with rates are the compound Poisson laws of probability theory.
