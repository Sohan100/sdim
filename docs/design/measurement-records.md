# Measurement records without a reference shot

Part of the [sdim documentation](../../README.md).

This page is about the values of `Program.sample_measurements` and `iter_measurements`. The sampler of sdim 2.0 runs one reference shot on the tableau and adds the shifts of the Pauli frame to it. We call it the frame sampler here. This page says why the reference can be the same for every call, and goes one step further to a sampler that draws one fill for each random outcome. Both hold for every prime q, and the section on composite q extends them.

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

## The fills

The fills use the generators of [frame-events.md](frame-events.md) with the domain $D = 2$, and the events of the same call have $D = 1$. So no word of a call is used twice. $D = 2$ is also the domain of circuits with T gates, which `Program` refuses.

- The random records have the numbers $f = 0, 1, \ldots, F - 1$ in the order of the circuit. A fill block has 1024 of them, and $B = \lceil F / 1024 \rceil$.
- The values for the shots $64g .. 64g + 63$ come from the generator with the pair number $gB + \lfloor f / 1024 \rfloor$. The rest of the rule is the one for a fill block in section 5 of that page, with $u = 0$.
- At q = 2 a fill is one word for 64 shots, so a random outcome costs one random bit for each shot.
- At q > 2 a call of up to 8 shots computes 1 or 8 columns of the 64 of a group. The values in them do not depend on the others.

The forward run that gives the detectors of the relations takes 0 for all its own fills. A relation is a constant without noise, so these fills cancel in it. Their generators have no other use, so the events stay the same.

At q > 2 and above 4,096 records the kernel goes through the records in blocks of 1024 bytes a shot, with the detectors before and the output after each block. A record that a later block reads gets a place that is free again after its last reader. Calls of up to 8 shots do without the blocks.

In a circuit of equal rounds, neighbouring records have their terms at the same distances. At q > 2, where each relation fixes its record in full, the kernel can then stay in the row of a shot (`native/src/record_shifts.hpp`). A vector of records is the sum of a few vectors that begin at a distance from it, in the same row, in the row of the detectors and in that of the random values. Each has a mask for the records that take part. Terms inside the vector come after what they read, by their depth, and a term with a factor other than 1 and q - 1 is added alone. So neither the detectors nor the records are turned. Only the random values are, which have their columns in the generator.

At q = 2 the records are summed in columns, 64 shots in a word. From five shots on, the noise goes into columns too (`draw_columns` in `native/src/frame_forward.cpp`), a block of 512 shots at a time or of 1024 if a tile of the noise has so many. An event adds a bit to the column of each detector that it reaches, so only the records are turned into rows, once. The order of the draws is that of the rows, so the bits are the same. A table whose sets are rows of bits also lists their places for this, and if a set has many of them, the noise goes through rows as before.

This needs AVX2 or AVX-512, a column for each record, and at least 64 shots and 512 records. The plan takes it if the steps for each record are below a limit that was measured for each size of a value, 0.1 to 0.5. Short circuits stay above it, because their first and last rounds have few records with the same distances. The rows are the same both ways.

The key is that of the events, made from one 64-bit draw of NumPy's global generator. A row depends on the circuit, q, the seed and the number of the shot, and on nothing else.

## Two other ways

The same law comes out of two other forms, and both also need one reference only.

1. **Frames with fills.** Every fill goes through the gates to the records that it reaches. The frame sampler of [frame-events.md](frame-events.md) can do that for records. It draws a fill for each qudit and each measurement, though most of them reach no record.
2. **A product.** Give every random outcome a symbol. Then $m = S C^T + b + F$, with fresh random symbols $S$ for each shot, a fixed matrix $C$, and the flips $F$ that the noise makes in each record.

The relations are this product with the substitution left undone. A fixed record is written with earlier records and not with symbols, and so its noise part is a detector and not a flip. A fault flips every later record of a check but only one or two detectors, so the noise part stays short in a long memory. In the table, a term is one row of bits added to another.

| Circuit | Records | Random | Fills of the frames | Terms of the relations |
|---|---:|---:|---:|---:|
| d = 5 | 290 | 24 | 339 | 262 |
| d = 21 | 19,362 | 440 | 20,243 | 22,990 |
| d = 5, 1,000 rounds | 48,050 | 24 | 48,099 | 48,022 |
| 1,000 qubits, 200,000 random gates | 1,000 | 998 | 2,000 | 1,001 |

The circuits are rotated surface codes with r = d if nothing else is given, and the records include the resets. At d = 21 without noise the product needs fewer additions, since many checks repeat a symbol or are 0. All of this holds at odd q too, where a term is a multiplication and an addition.

## Finding the relations

The search goes backwards through the gates (`native/src/record_search.hpp`). It holds sums of records, and for each sum the factors with which the X and Z parts of the frame reach it. Where the frame gets a fill, one of the sums that the fill reaches is used up to clear the others. That is the sum with the earliest last record, so the last records of the sums stay different, and at the end they are the fixed records. Two sums with equal factors differ by a relation, which keeps the relations short in a memory. The rest is elimination at the end.

The rounds of a memory experiment soon leave the search in the state of the round before, with other numbers of records. So from 2,048 gates on it looks for stretches of equal gates (`native/src/gate_rounds.hpp`), from a REPEAT block or written out. Between two rounds it compares its sums, their phases and the parts of the frame that reach them with those of 1, 2, 4 or more rounds before. Each sum has to be the same, or the same with all records moved by those of the rounds in between, and the records that move have to come before those that stay. Then every further period gives the same relations with moved records, and the search writes them without going through the gates (`skip_rounds`). It leaves out only as many periods as fit under the limits, so it stops at the same limits as before. The way through arrays of Python and the numba kernel go through all gates, and the tests compare with them. At d = 21 with 21 rounds only the last three rounds and the first gates are searched. If the state never repeats, as when the sums keep growing, the search looks at most 64 times in a stretch.

The factors of a sum are also a product of Pauli operators. Its phase gives the constant $c_j$, so no shot has to run on the tableau. All sums commute, since each one was cleared at every later measurement.

With the extension a circuit gives its gates to the search from its object, without arrays of Python (`native/src/core_records.cpp`). It is the same search with the same limits, so the rows are the same too.

In a large random circuit a fill reaches about half of the sums, and each of them has many records. So the search in C++ keeps a long sum as a row with an entry for each record, which is one bit at q = 2, two at q = 3, and 8, 16 or 32 at larger q. At odd q the fills of measurements in a row wait for each other if they reach many sums, and up to 32 of them change the table at once. The elimination at the end takes 32 sums at once at every q. Both only save time, and the relations stay the same. The search for sums that more than one other sum clears stops after $2^{28}$ entries at q = 2 and $2^{22}$ at the other q. In the memory circuits above, relations do not get shorter with more.

A circuit with noise takes [frames with fills](#frames-with-fills) if its relations have too many terms. At q = 2 the limit is $2^{16}$ terms and 8 more for each record. At the other q it is 3 terms for each record, with 3 more for each gate that acts up to q = 31 and one more for each up to q = 257. Measurements count as gates here. A memory circuit has 1 to 2.2 terms for each record. A ladder of CNOT gates over 1,000 qudits with a measurement of all of them has about 300, since each record depends on most of the ones before it. A shot of the frame sampler is faster there than a sum over so many terms.

We took these numbers when such a circuit still had the frame sampler with a reference shot, from random encoders of 1 to 10 layers with 100, 300 and 600 qudits, on one thread with AVX2. A sum adds up the products in a type of twice the size and reduces it only when the next products might not fit. A term still takes longer for larger values, while the frame sampler takes the same time at every q. Near the limit the relations took 0.4 to 1.1 times as long as the frame sampler with 1,000 shots. With 10,000 shots, 100 qudits and q = 65,537 or more they took up to 1.3 times as long. Without AVX2 they took at most 0.95 times as long there. The rule looks at the circuit and q only, since it decides which rows a seed gives. So a random encoder with 300 qudits keeps its relations up to six layers at q = 31, and up to four at q = 257 and above. A program keeps that the search has stopped, or that the probe below said no, until its circuit changes, so only the first call pays for it. There is one other limit on the work, at q = 2, which the next section gives. The search in C++ and the one in numba take the same steps in the same order, so they find the same relations and count the same terms. A seed then gives the same rows with and without the extension, also for circuits near the limit.

The search of such a ladder does most of its work before the first relation is finished, so the limit alone comes late. From 64 qudits on we therefore probe the circuit first. The probe runs the same search on the last $n + 192 + n/16$ records only. It counts the sums that a measurement reaches, for those measurements whose fill reaches no sum. The circuit takes the frames if the count is above 1,024 and one more for each record. In a ladder a measurement reaches up to $n/2$ sums, and in a memory circuit fewer than one on average. In a random circuit it reaches many too, but its fill uses one of them up, so few relations are left and the count stays small. The probe takes 1.2 ms for a ladder of ten layers over 1,000 qubits, where the search takes 7.5 ms until it stops, and up to 0.3 ms for the memory circuits that we tried. It holds for circuits with and without noise. It reads the gates only, so it is the same for every call and every number of shots, and in both kernels.

## Relations with random records only

Without noise there is a second way to relations. One run through the circuit keeps each random outcome as a symbol ([SYMBOLIC.md](../../sdim/tableau/SYMBOLIC.md)), and gives every fixed record as a constant plus random records. We call this the form of the record. A form is a relation too, and it uses the same fills. A row depends on the fills only, so both ways give the same bytes. `tests/test_same_records.py` compares them.

We choose as follows, for circuits that the probe above does not leave to the frame sampler:

1. A circuit with noise takes the relations of the search above. At q = 2 we count the entries that the fills clear. For each fill this is the number of other sums that it reaches, times the number of X and Z parts that reach the sum it uses up. The search stops above $2^{22}$ entries and 64 more for each gate that acts, and the circuit takes its forms. A surface code memory clears about 0.2 entries for each gate, and a random circuit with 1,500 qubits and 90,000 gates about 6,000. The work until the stop is lost. In circuits just above the limit the forms do not win it back, which we expect to cost up to about 7 ms with 500 qubits and 20 rounds. If the forms are over a limit, the search starts again with the limit on terms only. At odd q the forms are not faster, so the search has no such limit there.
2. At q > 2 a circuit without noise takes the relations as well. The search took 0.2 to 1.8 times as long as the run of the forms on surface codes, repetition codes and random circuits, and less on nearly all of them. If the relations are over their limit, the frame sampler has the circuit.
3. At q = 2 a circuit without noise takes its forms, because the run is faster than the search on all but small circuits. A circuit with fewer than 4,096 gate statements and at most 256 qubits starts with the search.
4. The run stops when the forms have more than 4 terms for each record and 1,024 more. This happens in a running parity, where a form has all earlier outcomes. The circuit then takes the relations of the search.
5. If the relations are over their limit as well, the circuit takes its forms up to $2^{22}$ terms and 64 more for each gate that acts, where a measurement counts as a gate. The frame sampler has the rest.

A random circuit with noise takes the relations at every size. With 900 qudits, ten layers of gates and q = 3, a first shot takes 7 to 9 ms with them or without. A later one takes 0.1 ms with them and 6 ms without. With 1,500 qudits and four rounds of measurements the first shot takes 35 ms with them and 19 ms without.

The memory of a surface code keeps its relations, also where the search takes longer than a shot of the frame sampler. At q = 3 and distance 21 the search takes 28 ms, and a first shot of the frame sampler 13. That shot can't stand in for the first one here, because its row is another one. Every later shot is faster with the relations.

The run may keep $2^{28}$ bytes, counted as one number for each qudit and record. A larger circuit takes the search. The number of shots plays no part in these rules, so a seed gives the same rows in every call. `sdim/_form_shots.py` has them.

## The switch

`Program` uses the sampler from sdim 2.1 on. `sdim._streams.EVENTS` turns it off for tests and for comparisons with 2.0.2, and sdim reads it at every call. A call takes one 64-bit draw from NumPy's global generator and one from `random`, which `measurement_results` uses when it is read.

`simulate()` for one shot without noise uses the same rule. It draws a 64-bit seed from `random` and gives the row that shot 0 of the sampler has for this seed, with the flags and the tableau of that shot. So the shot depends on the circuit, its start, q and the seed only, and not on the extension or on earlier calls. Several circuits give the shot of the joined circuit. Below 256 qudits the first calls run the tableau by columns with these outcomes, which is faster there than the run with symbols and gives the same shot. The fourth call on a circuit keeps its forms if they are small, and at q = 2 a later call can keep a Pauli frame (`sdim/_symbol_run.py`). These shots keep the draws of sdim 2.0:

- shots with noise
- shots of a subclass that overrides a method that makes shots
- `record_tableau=True`, `force_tableau=True`, and `sample_measurements(method="tableau")`, so `sample_measurements(1, method="tableau")` equals `simulate(shots=1, force_tableau=True)` for the same state of `random`

At composite q there are no such forms, and `sdim._streams.COMPOSITE` decides.

A program keeps its plan until its circuits change. The first call for less than 256 shots takes the noise through the gates, and later calls look up what each noise gate reaches. The rows are the same.

## Times

These are microseconds for a call on one core of a 2.3 GHz Xeon with AVX-512, at q = 2, with noise of 0.1 percent and one byte for each record. The first three columns are for the first shot of a circuit that was just built, with the set-up but without the building. The others are for one shot from a program that has run before.

| Circuit | New, with fills | New, frame sampler | New, Stim | Again, with fills | Again, frame sampler | Again, Stim |
|---|---:|---:|---:|---:|---:|---:|
| d = 3 | 77 | 169 | 25 | 4.7 | 68 | 5.4 |
| d = 5 | 175 | 354 | 53 | 5.9 | 80 | 13 |
| d = 11 | 978 | 2,704 | 467 | 16 | 203 | 85 |
| d = 21 | 8,210 | 20,490 | 4,651 | 86 | 987 | 566 |

On a new circuit the first shot takes less than half the time of the frame sampler and 1.8 to 3.3 times that of Stim. The search takes about 0.4 ms of it at d = 11 and 4 ms at d = 21. A new `Program` of a circuit that was sampled before is a third case. The frame sampler keeps a cache for the circuit and takes 0.2 ms at d = 11. This one searches again and takes 0.7 ms.

Large random circuits are the hard case for the search. The next table has n qudits with 30n random H, P and CNOT gates and a measurement of all of them, and then the same once more, without noise. The times are milliseconds for a call for one shot. The first call has a new circuit, and the second and third ones are from the same program.

| Circuit | First, with fills | First, frame sampler | Second, with fills | Second, frame sampler | Third, with fills | Third, frame sampler |
|---|---:|---:|---:|---:|---:|---:|
| q = 2, n = 100 | 1.2 | 1.5 | 0.02 | 1.0 | 0.01 | 0.6 |
| q = 2, n = 400 | 5.0 | 6.2 | 0.02 | 2.7 | 0.01 | 2.2 |
| q = 2, n = 900 | 14 | 15 | 0.03 | 6.6 | 0.01 | 5.7 |
| q = 2, n = 1,500 | 27 | 30 | 0.04 | 15 | 0.02 | 14 |
| q = 2, n = 3,000 | 121 | 110 | 0.04 | 86 | 0.03 | 73 |
| q = 3, n = 100 | 1.8 | 1.5 | 0.02 | 1.0 | 0.01 | 0.7 |
| q = 3, n = 400 | 14 | 8.8 | 0.04 | 5.5 | 0.02 | 5.3 |
| q = 3, n = 900 | 48 | 32 | 0.05 | 24 | 0.03 | 24 |
| q = 3, n = 1,500 | 123 | 82 | 0.07 | 70 | 0.05 | 69 |
| q = 5, n = 100 | 2.7 | 1.6 | 0.02 | 1.1 | 0.01 | 0.9 |
| q = 5, n = 400 | 17 | 12 | 0.04 | 8.7 | 0.02 | 8.5 |
| q = 5, n = 900 | 70 | 76 | 0.05 | 68 | 0.03 | 69 |
| q = 5, n = 1,500 | 265 | 306 | 0.07 | 292 | 0.04 | 287 |

At q = 3 and q = 5 the first call searches for the relations, which takes 0.9 to 1.7 times as long as the frame sampler, and all later calls are faster. At q = 2 the first call makes the forms, which takes 1.1 times as long as the frame sampler at n = 3,000.

We also took random circuits with 3, 10 and 30 gates for each qudit, of which 1, 10, 30 and 50 percent are measurements. At q = 2, for 60 circuits of 30 to 1,500 qubits, the first call took 0.29 to 1.84 times as long as with the frame sampler, and 18 of them were slower. The slowest have 1,000 and 1,500 qubits and 30 gates for each. The first two calls together took 0.18 to 1.09 times as long. At q = 3 and q = 5, for 72 circuits of 30 to 200 qudits, the first call took 0.55 to 3.0 times as long, and 45 of them were slower. The first two calls together took 0.32 to 1.6 times as long.

Rotated surface code memories with noise of 0.1 percent, for one shot, in milliseconds. The two samplers come from two checkouts on the same machine, 0e79200a for the fills and 7d4cf1a4 for the frame sampler, which has a faster reference shot than the one in the first table. Other changes between the two can be part of the difference.

| Circuit | New, with fills | New, frame sampler | Again, with fills | Again, frame sampler |
|---|---:|---:|---:|---:|
| q = 2, d = 11 | 0.94 | 3.1 | 0.016 | 0.33 |
| q = 2, d = 21 | 7.4 | 25.5 | 0.10 | 3.7 |
| q = 3, d = 11 | 2.2 | 3.6 | 0.038 | 0.56 |
| q = 3, d = 21 | 31.6 | 23.5 | 0.30 | 4.9 |
| q = 5, d = 11 | 2.2 | 3.4 | 0.038 | 0.51 |
| q = 5, d = 21 | 31.3 | 23.7 | 0.33 | 5.0 |

So the fills help for calls on a program that has run before, and for new memory circuits at q = 2.

## Without the columns of RESET

A `RESET` is a record too, and `sample_measurements` gives it a column by default. The command line asks for rows without these columns, as Stim writes them. They are the same rows for a seed, with the columns left out.

The search runs over all records, since a later record can depend on a `RESET`. Then we drop what no column needs. A relation stays if its record has a column or if a relation that stays reads its record. We go through the relations from the last to the first, so one pass finds them. A random record that no relation reads and that has no column needs no fill in memory, but it keeps its place in the stream. So each record has the fill that it has in the full rows.

`native/src/record_columns.hpp` and `core_records.cpp` do this on the relations in C++ for both layouts. A program keeps one plan for each layout, and the second one starts from the relations of the first if that one has all of them.

## Composite q

At composite q an outcome can be uniform on a part of $\mathbb{Z}_q$. Take a uniform control at q = 4 and two CNOT gates from it. The target then has $m_1 = 2 j$ with j = 0 or 1, and the control has $2 m_0 = m_1$. So $m_0$ is $j$ or $j + 2$, each with probability 1/2.

Let $L_j$ be the set of all $t$ such that $t m_j$ is a function of the earlier records in every shot without noise. It is an ideal of $\mathbb{Z}_q$, so it has a smallest divisor $T_j$ of q as its generator, and there is a relation

$$T_j m_j = c_j + \sum_{k<j} b_{jk} m_k + D_j(e) \pmod q .$$

The right side $R_j$ is a multiple of $T_j$ in every shot, and $m_j = R_j / T_j + (q / T_j) f$ with a uniform $f$ in $0, \ldots, T_j - 1$. A fixed record has $T_j = 1$, a random one $T_j = q$. The other divisors come up at composite q only.

**Lemma 10.** Given the noise and the earlier records, $m_j$ is uniform on these $T_j$ values. Proof. A measurement of a stabilizer state gives a uniform value on a coset of a subgroup of $\mathbb{Z}_q$, and the records of all shots without noise are a coset of a subgroup too. So $m_j$ given the earlier records is uniform on a coset of $(q / T) \mathbb{Z}_q$ for some divisor $T$. Then $T m_j$ is fixed, and $t m_j$ is not fixed for a smaller divisor $t$. So $T = T_j$. Noise moves the records by a fixed vector. $\square$

Lemma 9 holds as before. Two relations with the same $T_j$ differ by one between earlier records.

The search runs once for each prime power $p^e$ of q, on the gates mod $p^e$. The Chinese remainder theorem joins the relations of a record to one mod q, and $T_j$ is the product of the powers of p. A record that is random in one part has the factor 0 there. For $e = 1$ it is the search above. For $e > 1$ (`native/src/power_relations.cpp`) not every factor has an inverse, so the sum that clears the others is the one whose factor has the fewest factors p, and a multiple of it by a power of p stays. This is the elimination that gives the Howell form (J. A. Howell, Linear and Multilinear Algebra 19, 293, 1986). A record has at most one sum, and a fill uses at most e sums to clear the others.

The constants come from the reference shot. The fills are those above, with values below $T_j$ in place of q. The rows cost a term each as at prime q, and a division for each record with $1 < T_j < q$.

The limit on the terms is the one of the primes near q. We timed random encoders of 1 to 10 layers with 100 and 300 qudits at q = 4, 6, 36, 32,772 and 2,147,483,646, on one thread with AVX2 or better. At q = 4, 6 and 36 the relations below the limit took at most 0.8 times as long as the frame sampler with 1,000 and 10,000 shots, at q = 32,772 at most 1.1 times, and at the largest q up to 1.7 times. We keep these circuits, since the memory of a code has up to 2.2 terms for each record and gives a single shot several times faster with its relations.

For n qudits and r records there are at most 2en sums at a time, each with at most r terms. A gate costs O(en) at most, and O(1) in a code with checks of bounded weight. A fill costs $O(e^2 n (n + r))$ at most. The dimension comes in through the prime powers only, and all arithmetic is on numbers below $q^2$.

`sdim._streams.COMPOSITE` turns this part off, and then the frame sampler runs these circuits.

## Frames with fills

If the relations of a circuit have too many terms, its records come from the forward run of [frame-events.md](frame-events.md). The private switch `sdim._streams.FRAMES` turns this off, and then the sampler with a reference shot takes these circuits. It is for the tests.

The run carries the fills $u$ in the frame, so a record comes out as $A_j u + N_j e$, and we add the record $m_{0,j}$ of one fixed shot without noise. We take the shot whose random outcomes are all 0, or at composite q the least allowed ones of each prime power. It depends on the circuit and its start alone, so the plan keeps it and a later call runs no tableau. A circuit with more than $2^{22}$ operations keeps a reference shot whose random outcomes are drawn instead, since the fixed shot would write out its loops.

**Lemma 11.** The rows have the law of the circuit. Proof. We take prime q first. By the first section the records of a shot are $m_0 + Au + Ne$ with uniform fills $u$, for any possible shot $m_0$ without noise. The shot with zeros is possible, since a random outcome is uniform given the earlier ones. The fills and the noise come from blocks of the stream that do not overlap, so they are independent. At composite q a random outcome is uniform on a coset of a subgroup $\eta \mathbb{Z}_q$, where $\eta$ generates the commutators of the measured operator with the stabilizer group. A uniform element of that group in the frame moves the outcome by a uniform element of $\eta \mathbb{Z}_q$. The frame starts with one, and each measurement adds a uniform multiple of the new stabilizer, so this holds for every measurement, and the same argument applies. $\square$

The rows for a seed do not depend on the instructions, the number of shots taken together or the chunks of a call. The run takes fewer shots together when the frame would leave the cache, and the generator of a block of fills then waits for the next part of its tile.

The search goes backwards, and the relations of an encoder with one round of measurements are only found in its last step, an elimination over all sums that are still open. For 1,000 qudits it took 115 ms at q = 32771, on one core of a Xeon at 2.1 GHz, and its result was then over the limit. So the search looks at the table of this step first. If the $m$ sums have entries in $R$ rows only, at least $m - R$ of them become relations, and full rows give these about $(m - R) R (1 - \frac{1}{q})$ terms. The search stops there if this is more than one and a half times the limit and the table has more than $16 m$ entries. With fewer entries it stops if the table has more entries than the limit has terms and the estimate is more than 32 times the limit. This is a guess about the result, but it depends on the circuit and q alone. Of 2,682 circuits that we tried, with random circuits, memory experiments, ladders and rings, it refused two whose relations are under the limit. Both are one random circuit over 600 qudits, with H on about nine of ten qudits, ten layers of CNOT gates, H on 75 more qudits after the sixth and a measurement of all, at q = 32771 and q = 2147483629. Its relations have 1,154 terms, and the limit is 1,800. Ladders of CNOT gates are refused more often. Of 1,500 random ones 264 were, and 121 of those have relations under the limit, for example 100 terms of 416 at q = 257 and 64 qudits. The records of all these circuits then come from the frames, which also have the right law. A memory experiment has no open sum in the last step. At a prime power $p^e$ with $e > 1$ and at least 64 qudits, the same search runs mod $p$ first, and if it refuses the circuit we do not search mod $p^e$. Of 1,000 circuits that it refused, 50 have relations under the limit mod $p^e$, all of them ladders. That search is slower by a factor of 4 to 26 for a dense circuit. The first call for 1,000 shots of a random encoder with 300 or 1,000 qudits and one or four rounds then takes .91 to 1.07 times as long as in 2.0 at q = 9, 36, 1000 and 32772, on one core of a Xeon at 2.1 GHz. Two cases are slower. At q = 6 it is .83 to 1.37 times, or up to 26 ms more, since the reference shot is fast there and the search mod 2 comes on top. At q = 4 with 300 qudits and one round it is 15 ms instead of 8, since the search mod 2 ends just under the limit and the one mod 4 has to run.

## The first row

This section is about prime q and circuits of up to $2^{22}$ operations. At composite q a dense circuit has its first row from the frames too, whatever the number of shots. So does a longer circuit, and its first row is not the one that the relations would give. The records and the detectors of a call still belong to the same shots.

`simulate()` for one shot gives the first row of the sampler, and it draws a fill for each random outcome. So the first row of a call has to be the one that the relations give, also for a dense circuit. The random records of that row are the fills $f_r$ of the relations, and a fixed record follows from the earlier ones and its detector. We make this row from the first row $y$ of the frames, which has the same noise.

**Lemma 12.** Let $\delta_r = f_r - y_r$ for each random record $r$, and $\delta_j = \sum_k b_{jk} \delta_k$ for each fixed record $j$ with the relation $m_j = c_j + \sum_k b_{jk} m_k + d_j$. Then $y + \delta$ is the row of the relations. Proof. The detectors $d_j$ depend on the noise alone, so $y_j = c_j + \sum_k b_{jk} y_k + d_j$. We add the equation for $\delta_j$ and see that $y + \delta$ satisfies the relation with the same detector. Its random records are the fills. The relations give only one such row. $\square$

There are two ways to $\delta$, and they give the same row.

1. **A replay of the phases.** The run that gives the fixed shot has random outcomes of 0. A shot with other outcomes has the same strings in its tableau and the same pivots, and only the phases differ. So at odd q the run leaves a log of what enters the phases, which are the products of strings, the coefficients with which a measured string enters the others, and the measurements. A replay starts with phases of 0 and sets the phase of random record $r$ to $\delta_r$. Then the phase that record $j$ reads is $\delta_j$. For a random encoder with 1,000 qudits and 4,000 records the log takes 4.5 to 7 MB and a replay 3 ms, on one core of a Xeon at 2.1 GHz.
2. **A shot on the tableau.** Let $z$ be the shot without noise whose random outcomes are $f_r - (y_r - m_{0,r})$, where $m_0$ is the fixed shot. Then $z + y - m_0$ has the noise of $y$ and the random records $f_r$, so it is the same row. We take this way at q = 2, for a log over 64 MB, for a start other than $|0\rangle$, for several circuits, for gates that the run with a log does not have, and without the extension. The shot runs at the call, so a circuit that changes before its rows are read does not change them.

The first call for one shot can give its row before the plan for many shots is ready. The search for the relations takes most of the time of a plan, and one pass over the records then gives the row (`related_records` in `native/src/noisy_shot.cpp`). One more pass takes the errors through the circuit. The fills and the noise events come from the same places of the stream as in the sampler, so the row is the same. Up to 4,096 operations the rest of the plan takes a few µs, and the first call makes it too. For a longer circuit the program keeps the relations, and the second call makes the plan from them.

The two passes read every operation, but the search leaves out rounds that repeat, and so does the first row of a plan. So for some circuits two calls take less time together if the first one makes the plan. These are the circuits that get a plan in the first call.

- Those with loops, with two exceptions on qubits. Small ones can take the shot described below. A text without noise can give its first row in one pass (`text_row` in `native/src/text_shot.cpp`), also with a `REPEAT`, and the second call then makes the plan.
- Those from a text, or with an object from an earlier call, that have noise, more than 4,096 operations and a q of at most 128. For a text on qubits, with the columns of `RESET`, more than 1,536 operations are enough. At larger q the values of a plan's row take longer than the two passes.
- The same without noise, if they have more than 512 operations at odd q, or at least 4,096 operations or more than 256 qudits at q = 2. At q = 2 and with the columns of `RESET` the first row of a text still comes first, and the second call makes the plan.
- Those that were made gate by gate. At odd q these are all of them. At q = 2 they are the ones that are too large or too wide for the shot described below, or have too many runs for it. With the columns of `RESET` they are also those with more than 1,024 operations and no noise. The ones that the shot may take have an object. The plan of the others comes from the arrays that hold the gates, in `planned_frame` of `native/src/core_records.cpp`. The object that the two passes need would read all gates once more.
- Those with a table of probabilities at a noise gate, or with a detector that is not a sum.

On qubits and without the columns of `RESET`, a tableau shot (`shot_row` in `native/src/text_shot.cpp`) gives the first row of small codes in less time than the search, 27 µs and not 38 for a d = 3 surface code. The second call then has to search, and for the smallest codes the two calls together take up to 1.5 times as long as with a plan from the start. So these circuits alone take the shot. They have at most 2,500 operations, or 1,536 if they were made gate by gate without noise, and fewer than 1,024 qubits, or at most 256 without noise. The tableau grows with the square of the qubits, and with 40,000 of them it took 48 MiB and more than six times as long as the search. A wider circuit without noise has its plan from the forms of its records, and a shot before it took 10 to 26 % more time over the first three calls. In at least 7 of 8 two-qubit gates a check meets a qubit of the code. A check has at most 6 of these gates between its records, and the other qubit has more than 6 or 1.5 times as many. The circuit has at most one run of equal gates for every three operations. Within these widths a circuit with at most 256 operations always takes the shot.

A circuit made gate by gate has its runs counted in the arrays that hold the gates (`store_fits_shot`), before it gets an object. Random gates and codes whose gates are ordered by check have a run for nearly each gate. They get a plan from the arrays at once, and two calls take 0.65 to 0.97 times as long as with the object, the search and a shot that gives up.

We timed two calls for one shot on one core, against a version that always makes the plan in the first call, or for a text in the second one. With these limits they took at most 5 % longer, apart from a few cases on qubits with the columns of `RESET`.

- A second `Program` on a circuit without noise that was made gate by gate and sampled before takes 1.05 to 1.13 times as long, 97 µs and not 86 for a d = 5 surface code with 10 rounds. Above 1,536 operations the plan reads the gates again, where an object of the first `Program` could be used.
- A small code without noise, whose object an earlier simulation made, takes 1.04 to 1.08 times as long, such as 62 µs and not 58 for d = 3 with 16 rounds.
- The text of a d = 3 code without noise and with new ancillas in each round takes 2 to 4 µs longer.
- A dense circuit with noise and the columns of `RESET` takes 1.05 to 1.12 times as long after three calls, up to 40 µs, if it has about 1,500 to 4,000 operations and an object from an earlier simulation, or if it is a text just below the limit of 1,536 operations. For circuits with an object a plan in the first call would cure this, but it makes codes of that size 1.06 to 1.08 times as slow.

At q = 6 later calls of dense circuits with 505 and 1,010 operations took 0.5 and 0.9 µs longer, without the columns of `RESET`.

The records and the detectors of a call have the same noise events. So the rows of `sample_detectors(n)` are the detectors of `sample_measurements(n)` for a dense circuit as well, apart from a detector that is random without noise.

## What it changes

- **Seeds.** `Program` has no argument for a seed. Its calls draw from the global generators of NumPy and `random`, and it cannot know whether somebody has seeded them. So the rows under a seed changed in 2.1 for every caller. sdim 2.0.2 gives the old ones.
- **`measurement_results`.** They are still a possible shot without noise, drawn from `random` when they are read, but the rows are no longer shifts from it. The difference of a row and `measurement_results` still satisfies every linear relation of the outcomes, so detectors computed from it are right.
- **`deterministic` flags.** They stay as they are. They come from the tableau, and say the same as the split above.
- **Detectors.** Their values are shifts and never needed the reference. An expression is evaluated on the shifts of its records, not on the records, in `simulate` and in `sample_detectors` alike, so with a record that is always 1 and a random one `rec[-1] * rec[-2]` is always 0, because the shift of the fixed record is 0. The records do not depend on them, so a circuit may have detectors of any form.
- **`simulate` with several shots.** Its records are the rows of `sample_measurements(n)` for the same seeds, after the reference shot. Its detectors are computed from these records. They are the values of `sample_detectors(n)`, except for a linear detector that is random without noise, whose values come from other fills there. Both are uniform.
- **Feedback.** `RESET` is a measurement with a correction, and the frame has it. `Program` refuses `FEEDBACK` and T gates. `FeedbackProgram` in `sdim/_feedback_rewrite.py` turns a circuit with `FEEDBACK` into one without it and samples that one as this page says, so a dense one takes the frames with fills. `sdim.magic` has its own samplers, which this page leaves alone.
- **Initial tableaus** that are not a computational basis state keep the shots on the tableau.
