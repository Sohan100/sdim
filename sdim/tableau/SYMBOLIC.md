## One run for every outcome: measurements as symbols

A stabilizer circuit without noise can be run once for all of its branches. Each random outcome becomes a symbol, and every later outcome is an affine function of the symbols. This note gives the rules at every prime $q$, with sdim's phase conventions. Keeping outcomes as symbols is known (it is in Nasrallah and Kholodov [1] for qubits, with the state read by columns). The rules below keep the symbols in $n$ forms only, so that no gate touches them.

Let $\omega = e^{2\pi i/q}$, $X\lvert k\rangle = \lvert k+1\rangle$ and $Z\lvert k\rangle = \omega^k\lvert k\rangle$. The phase unit is $\zeta = \omega$ at odd $q$ and $\zeta = i$ at $q = 2$. We write $\omega = \zeta^{u}$, so $u = 1$ at odd $q$ and $u = 2$ at $q = 2$.

### 1. The state

We write the state as $U\lvert f_1, \dots, f_n\rangle$ for a Clifford $U$ and keep two things.

1. **Columns.** For each qudit $a$ the operators $U^\dagger Z_a U$ and $U^\dagger X_a U$, each as $\zeta^{\kappa} X^{\alpha} Z^{\beta}$ with $\alpha, \beta \in \mathbb{F}_q^n$. The number $\kappa$ is mod $q$ at odd $q$ and mod $4$ at $q = 2$. Columns never contain a symbol.
2. **Sign forms.** $f_1, \dots, f_n$, each an affine form $c + \sum_j c_j s_j$ over the symbols, mod $q$ at every $q$, so mod $2$ at $q = 2$. The stabilizers are $U Z_i U^\dagger = \omega^{f_i}$.

The start has $U = 1$ and $f = 0$. Why mod $2$ is enough for the forms at $q = 2$: an outcome only enters through $\omega^{s} = (-1)^{s}$, and the factors of $i$ come from products of columns, which depend on no outcome.

### 2. Gates

A gate $G$ replaces the column of $W$ by that of $G^\dagger W G$. The forms do not change. Columns multiply by $(\kappa, \alpha, \beta)(\kappa', \alpha', \beta') = (\kappa + \kappa' + u\,\beta\cdot\alpha',\ \alpha + \alpha',\ \beta + \beta')$.

| Gate | New columns |
|---|---|
| `H` | $Z \to X$, $X \to Z^{-1}$ |
| `P` | $X \to X Z^{-1}$, times $-i$ at $q = 2$ |
| `CNOT` | $Z_b \to Z_b Z_a$, $X_a \to X_a X_b^{-1}$ |
| `CZ` | $X_a \to X_a Z_b^{-1}$, $X_b \to X_b Z_a^{-1}$ |
| `X`, `Z` | $Z \to \omega Z$, and $X \to \omega^{-1} X$ |

### 3. Measuring $Z_a$

Let $A = (\kappa_A, \alpha_A, \beta_A)$ be the column of $Z_a$.

**Fixed outcome**, when $\alpha_A = 0$. The outcome is the form $o = \kappa_A/u + \beta_A\cdot f$. At $q = 2$, $\kappa_A$ is even here. This is one read, and $s_j = o$ is a detector.

**Random outcome**, when some entry $g = (\alpha_A)_p$ is not zero. The outcome is a new symbol $s$. With $r_i = (\alpha_A)_i / g$ for $i \neq p$, the steps are as follows:

1. In every column, $\beta_p \mathrel{+}= r\cdot\beta$ and $\alpha_i \mathrel{-}= r_i \alpha_p$. In the forms, $f_i \mathrel{-}= r_i f_p$. This is the only place where forms are added to each other.
2. With $e_i = (\beta_A)_i / g$ for $i \neq p$, in every column $\kappa \mathrel{-}= u\,\alpha_p\, (e\cdot\alpha)$, $\beta_p \mathrel{-}= e\cdot\alpha$ and $\beta_i \mathrel{-}= e_i \alpha_p$.
3. With $t = (\beta_A)_p / g$, in every column $\kappa \mathrel{-}= t \alpha_p^2 / 2$ at odd $q$, or $\kappa \mathrel{+}= 3 t \alpha_p$ at $q = 2$. Then $\beta_p \mathrel{-}= t\alpha_p$.
4. In every column $\kappa \mathrel{-}= u\,\alpha_p\beta_p$, and then $(\alpha_p, \beta_p) \to (\beta_p, -\alpha_p)$.
5. $f_p = (\kappa_A/u - s)/g$, with the $\kappa_A$ after step 4.

A column with $\alpha_p = 0$ only changes in $p$, by $\beta_p \mathrel{+}= r\cdot\beta$ and the exchange of step 4. The steps are a product of `CNOT`, `CZ`, `P` and `H` gates applied to $U$ from the right, and it maps $A$ to a power of $Z_p$. Steps 2 and 3 only change the global phase of $\lvert f\rangle$. After step 1 qudit $p$ is a product state on which $A$ acts as a power of $X_p$, so the outcome is uniform and independent of all symbols before it. By induction the records have the uniform law on all values of the symbols, which is exact.

`M_X` is `H_INV`, `M`, `H`, as everywhere in sdim.

**The same in one step.** The columns keep their commutators. Afterwards $A$ is a power of $Z_p$, so the only column with $\alpha_p \neq 0$ is that of $X_a$. We therefore know row $p$ of every column in advance and can do the five steps at once. Let $A'$ be $A$ without its row $p$, $\ell = (\beta_A)_p$, $v = \sum_{i \neq p} (\alpha_A)_i (\beta_A)_i / g$ and $w = -1/g$ for the column of $X_a$, else $w = 0$. A column with the entry $\alpha_p$ in row $p$ changes as follows:

1. Outside row $p$, $\alpha \mathrel{-}= (\alpha_p/g)\,\alpha_{A'}$ and $\beta \mathrel{-}= (\alpha_p/g)\,\beta_{A'}$.
2. In row $p$, $(\alpha_p, \beta_p) \to (w, -\alpha_p)$.
3. At $q = 2$, $\kappa \mathrel{+}= \alpha_p\,(2\,(\beta_{A'}\cdot\alpha + v + w) + 3\,(\ell + v \bmod 2))$, with the $\alpha$ from before step 1.

At odd $q$ we keep the phase of the Weyl operator instead, $\kappa_W = \kappa - \alpha\cdot\beta/2$. Then step 3 is not needed, because a random outcome changes no $\kappa_W$. The gates get simpler too. The columns that `CNOT` and `CZ` multiply commute, so their $\kappa_W$ add up, an inverse negates it, `MUL` scales it, and `P` adds $1/2$. No phase needs a dot product at odd $q$.

### 4. Feedback and reset

A Pauli $X_b^{x m} Z_b^{z m}$ with $m$ an outcome form adds $m\,(x\,\alpha_{X_b} + z\,\alpha_{Z_b})$ to $f$, where $\alpha_{X_b}$ and $\alpha_{Z_b}$ belong to the two columns of $b$. Its global phase does not matter. A reset is a measurement with form $o$, then the same rule with $m = -o$, $x = 1$, $z = 0$.

The raw records of sdim have a column for `RESET`, so there its outcome is an ordinary symbol. The records $\mathtt{rec}[k]$ leave it out. A symbol $h$ that no record holds is then *hidden*. If a fixed outcome $o$ contains $h$ with a coefficient $c \neq 0$, that record is random after all. We give it a new symbol $s$ and put $h \to h + (s - o)/c$ in every $f_i$. No earlier record contains $h$, so none changes.

### 5. How large it gets

A prototype of these rules gave the following sizes. "Fixed" is a record that is not a symbol of its own. The scrambled circuits have $200n$ random gates, every qudit measured, one `CNOT` on each neighbouring pair and every qudit measured again. The last row has $n$ layers with $5$ percent of the qubits measured in each.

| Circuit | Records | Symbols | Symbols in a fixed record, mean / largest | Forms changed by a random outcome, mean | Entries in a column at the end, mean / largest |
|---|---:|---:|---:|---:|---:|
| surface $d = 11$, $q = 2$ | 1,441 | 120 | 0.83 / 19 | 3.9 | 5.5 / 33 |
| surface $d = 11$, $q = 3$ | 1,441 | 120 | 0.83 / 19 | 4.4 | 5.5 / 33 |
| surface $d = 21$, $q = 2$ | 9,681 | 440 | 0.83 / 39 | 7.2 | 9.8 / 88 |
| scrambled, 1,000 qubits | 2,000 | 999 | 500 / 999 | 250 | 502 / 999 |
| scrambled, 300 qutrits | 600 | 299 | 151 / 299 | 101 | 177 / 299 |
| random with measurements, 300 qubits | 4,800 | 4,660 | 17.7 / 2,313 | 97 | 64 / 166 |

So on codes both the forms and the columns are sparse, at any $q$. On scrambled states they are dense. There the $n$ forms over $k$ symbols take $nk$ bits at $q = 2$, 125 kB for the row with 1,000 qubits. The gates never touch them. Only fixed records need a stored form, since a random record is its own symbol.

### 6. Noiseless shots as a matrix product

Let $k$ be the number of symbols, $S$ an $N \times k$ matrix of uniform numbers mod $q$ and $C$ the records' matrix of coefficients. Then $N$ shots are $R = S C^{T} + b \pmod q$. For a random record the column of $R$ is a column of $S$, and for a fixed one it is a sum of the few columns in its form. At $q = 2$ a column is one bit per shot. For $d = 21$, 64 shots need 440 random words and about 7,700 word additions for all 9,681 records. The numbers in $S$ are the fills of [measurement-records.md](../../docs/design/measurement-records.md), where symbol $f$ is the fill of the random record number $f$. So a shot depends on the seed and its own number only. The relations of that page fix the other records from the random ones, and so do the forms here. Both therefore give the same rows, and `tests/test_same_records.py` compares them byte for byte.

### 7. The kernels

`sdim/_symbol_run.py` has the class `SymbolRun`, which finds the forms and draws shots from them. It uses the C++ extension or numba.

1. The forms of the records are the only ones in which each random record is a symbol of its own. So every correct run gives the same arrays, whatever pivots it takes. The two kernels are compared entry by entry.
2. The native kernel stores a column in lines of 64 bytes, with one bit per entry at $q = 2$, two at $q = 3$ and one, two or four bytes at larger $q$. It keeps only the lines that have an entry. On codes this is a small part of them, and on dense states a gate still handles 512 qubits per line.
3. Random outcomes wait in a list of at most 64. A column takes them when a gate or a measurement reads it, or when the list is full. A column with no entry in the pivot rows of the list needs one test for all of them.
4. The numba kernel keeps plain arrays of $4n^2$ entries and is meant for installs without the extension.

### 8. What is checked

`tests/test_symbol_run.py` compares the forms with all branches of random circuits on state vectors at $q = 2$, $3$ and $5$, with every gate, `MUL`, feedback and resets included, and with measurements of $Y$ at $q = 2$. The native and the numba kernel are compared at nine primes up to $2147483629$, for the forms and for the shots.

### References

1. A. Nasrallah and Y. Kholodov, "ultsim: an ultra-fast simulator of stabilizer circuits with measurement, built on canonical ZX rewriting", [arXiv:2612.28715](https://arxiv.org/abs/2612.28715).
