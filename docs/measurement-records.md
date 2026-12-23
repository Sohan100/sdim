# Measurement records without a reference shot

Part of the [sdim documentation](../README.md).

This page is about the values of `Program.sample_measurements` and `iter_measurements`. The default sampler runs one reference shot on the tableau and adds the shifts of the Pauli frame to it. This page says why the reference can be the same for every call, and goes one step further to a sampler that draws one fill for each random outcome. Both hold for every prime q.

## Do the frames carry all of the randomness?

Yes, at q = 2 and at every other q. The frame of a shot starts with a uniform Z part on every qudit, `M` and `RESET` replace the Z part of their qudit by a new uniform value, and `M_X` replaces the X part. Let $u$ be the vector of these fills and $e$ the noise of the shot. The frame is linear, so the records are

$$m = m_0 + A u + N e \pmod q ,$$

where $m_0$ is the reference shot. A fill multiplies the state by a power of a stabilizer that it has at that moment. This changes no probability, and it maps the outcomes of one shot to those of another shot with the same probability. Every shot without noise is reached, all of them equally often. So $m_0$ can be any one possible shot, and a fixed one is as good as a new one.

## Random and fixed outcomes

Take the records in the order of the circuit. Given the earlier ones, an outcome is uniform on $\mathbb{Z}_q$, or it is a function of them. Which of the two depends on the gates alone. The noise does not change it, and neither do the outcomes.

- A random outcome is uniform whatever the noise and the earlier records are.
- For every other record $j$ there is a relation $m_j = c_j + \sum_{k<j} b_{jk} m_k$ in every shot without noise. With noise, $m_j - \sum_k b_{jk} m_k - c_j$ is a detector $D_j(e)$, which no fill reaches.

This gives the sampler as follows.

1. Draw the noise and compute the detectors $D_j$, with the draws of [frame-events.md](frame-events.md).
2. Draw one uniform value for each random outcome.
3. Go through the records in order. A random one is its fill, and the others are $c_j + \sum_k b_{jk} m_k + D_j$.

**Lemma 8.** The rows have the law of the circuit. Proof. The noise has its law by step 1. Given the noise, both the sampler and the circuit draw a uniform value at each random outcome, and compute each other record from the earlier ones by the same formula. $\square$

**Lemma 9.** A row depends on the noise and the fills only, and not on which relations are used. Proof. The difference of two relations for $m_j$ is a relation between earlier records. It holds in the row by induction. $\square$

So the search for relations can prefer short ones, and a detector $D_j$ that few faults reach. In a memory experiment it takes the last outcome of the same check.

At composite q an outcome can be uniform on a part of $\mathbb{Z}_q$. The default sampler runs these circuits.

## What it changes

- **Seeds.** `Program` has no argument for a seed. Its calls draw from the global generators of NumPy and `random`, and it cannot know whether somebody has seeded them. So the rows under a seed change for every caller, and the sampler needs a switch.
- **`measurement_results`.** They are still a possible shot without noise, drawn from `random` when they are read, but the rows are no longer shifts from it. Code that subtracts them from the rows gets another shot's difference.
- **`deterministic` flags.** They stay as they are. They come from the tableau, and say the same as the split above.
- **Detectors.** Their values are shifts and never needed the reference.
- **Feedback.** `RESET` is a measurement with a correction, and the frame has it. `Program` refuses `FEEDBACK` and T gates. `sdim.magic` runs them with its own samplers, which this page leaves alone.
- **Initial tableaus** that are not a computational basis state keep the shots on the tableau.
