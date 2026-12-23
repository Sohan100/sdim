# Records of a noisy circuit from forms and frame flips

Status: the statement is proved here and tested in `tests/test_symbol_noise.py`. No sampler uses it yet.

## Statement

Let $C$ be a circuit of Clifford gates, `M`, `M_X`, `RESET` and `FEEDBACK` on qudits of prime dimension $q$. One run with symbols (see [SYMBOLIC.md](SYMBOLIC.md)) writes its records without noise as
$$r = c + A s, \qquad s \text{ uniform in } \mathbb{Z}_q^k,$$
with one symbol for each random outcome. Here $r$ also has the outcomes that the circuit does not record, which are those inside each `RESET`. Let $E$ be the Pauli faults of a shot, drawn independently of all outcomes. Let $\Delta(E)$ be the record flips of a Pauli frame that starts at zero, takes up the faults and goes through the circuit. Then the records of the noisy circuit have the law of
$$r + \Delta(E) = c + A s + \Delta(E), \qquad s \text{ and } E \text{ independent}.$$

## Proof

We fix $E$ and compare the run without noise and the run with these faults, operation by operation. We write $W(u)$ for the Weyl operator of a frame $u$, with exponents $x_a$ and $z_a$ on qudit $a$. We show that we can draw the outcomes of both runs together so that at each step the noisy state is $W(u)\,|\psi\rangle$ up to a phase, where $|\psi\rangle$ is the state without noise, and the noisy records are $r + \Delta$. This holds at the start with $u = 0$ and $\Delta = 0$. The steps are as follows:

1. **Clifford gate $U$.** We have $U W(u) \propto W(u')\,U$ with $u'$ linear in $u$. The frame becomes $u'$.
2. **Fault $W(e)$.** The frame becomes $u + e$.
3. **`M` on qudit $a$.** Let $P_m$ project qudit $a$ on $|m\rangle$. Then $P_{m + x_a} W(u) = W(u)\, P_m$. So the noisy run gives $m + x_a$ with the same probability as the run without noise gives $m$. We let both happen together. The state after it is $W(u) P_m |\psi\rangle$ up to its norm, and the new entry of $\Delta$ is $x_a$. `M_X` is the same with $z_a$ in place of $x_a$.
4. **`RESET` on qudit $a$.** This is an `M` with the outcome $m + x_a$ and then $X^{-(m + x_a)}$. The last factor $X^{-x_a}$ removes $x_a$ from the frame. What is left is $W$ of the other entries on a state with $|0\rangle$ on qudit $a$, where $Z^{z_a}$ does nothing. So we set $x_a = z_a = 0$. The entry of $\Delta$ for the outcome $m$ inside the `RESET` is $x_a$ from before, whether or not the circuit records it.
5. **`FEEDBACK` of a Pauli $W(v)$ to the power of record $j$.** The run without noise applies $W(v)^{r_j}$ and the noisy run $W(v)^{r_j + \Delta_j}$. The frame becomes $u + \Delta_j v$.

The flips $\Delta$ depend on $E$ alone, because no step used an outcome. The outcomes $r$, with those inside the resets, have the law of the run without noise for each $E$. So $s$ is uniform and independent of $E$. $\square$

## What it saves

The frame sampler starts from a random $Z$ frame and draws a new $Z$ value after each measurement, so that its records are random where they have to be. sdim leaves out the draws that no later `H` or `M_X` can move into the $X$ frame. Here the frame starts at zero and draws nothing but the faults. The symbols replace all other digits. For rotated surface code memories with $d$ rounds at $q=2$ we count as follows, for one shot and without the draws for the faults. The second column is what sdim draws today, one digit for each `M_X` and for each `M` or `RESET` whose new $Z$ value it keeps. The third column is how many of these flip at least one record. The others cancel or a `RESET` removes them.

| $d$ | digits that sdim draws | digits that flip a record | symbols |
|---|---|---|---|
| 5 | 143 | 85 | 24 |
| 11 | 1,436 | 781 | 120 |
| 21 | 9,671 | 5,061 | 440 |

A frame that starts at zero also stays sparse at low noise. In a shot without faults $\Delta = 0$ and there is nothing to run.

## How to join the two

1. We compile $c$ and $A$ once.
2. For a block of shots we make $c + A s$ from the symbols.
3. We walk the fault events of the block through frames that start at zero and add their record flips to it. Both parts can be made in the same layout, a row per record over the shots, before the transpose.

The rows have the same law as those of the frame sampler and other values under the same seeds. So this can only be a method that a user asks for.

## Limits

* The faults must not depend on outcomes. Noise that a circuit applies only after some outcome needs $s$ first.
* Faults must be Pauli operators.
* A detector that has a fixed value without noise does not change by this, since $A s$ cancels in it. A detector that is random without noise, such as `DETECTOR rec[-1]` after an `M_X` of $|0\rangle$, keeps its part of $A s$.
