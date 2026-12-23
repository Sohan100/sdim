# Proposal: hold the shots of `simulate` as arrays

This is a proposal. No code of the package changes until the owner says so.

## The cost today

`Program.simulate(shots=n)` returns `results[qudit][round][shot]`, three nested lists with one `MeasurementResult` at
every leaf. For a rotated surface code with d = 11 and r = d at q = 2, 10,000 shots make 30 million objects. The call
takes 6.2 s and holds 3.5 GiB, and releasing the result takes another 0.65 s. On the same circuit
`sample_measurements` takes 94 ms and `sample_detectors` 21 ms, because neither builds an object.

## How the objects are made and used

| Route | Where the objects are made |
|---|---|
| Frame shots, `shots > 1` | `Program._combine_frame_run`, a `map` over `MeasurementResult` with the collector paused |
| One shot on the tableau | `fill_results` of the compiled part, or the Python loop of `_fill_results` |
| Reference shot kept as arrays | `_ReferenceRecords.results`, when `measurement_results` is first read |
| `force_tableau`, `record_tableau` | one per measurement per shot, as the gates run. `record_tableau` also sets `stabilizer_tableau` |

Inside sdim the objects are read in four places. `_results_to_array` reads the reference shot, `_print_shot` prints,
and `_sample_with_tableau` and `_TableauShots` read `measurement_value` for programs that don't start in a basis
state. Detectors come from the frame records and not from the objects. shepherd doesn't use them.

## Forms that were measured

The prototypes are in `benchmarks/result_objects`, outside of the package. The table is for 200 slots of 10,000 shots,
on one core of a 2.3 GHz Xeon with Python 3.13, median of 5 processes, per result. A slot is one qudit and round.

| Form | Build, ns | Bytes | Full collection, ns | Build at q = 65537, ns | Bytes at q = 65537 |
|---|---:|---:|---:|---:|---:|
| today | 125 | 121 | 118 | 142 | 153 |
| objects made in C | 208 | 121 | 142 | 235 | 153 |
| `__slots__` on the class | 102 | 73 | 73 | 120 | 105 |
| one shared object for each value | 28 | 9 | 7 | 591 | 153 |
| values held in an array | 1.6 | 2 | 2 | 2.1 | 4 |

- A constructor in C is slower than the specialised bytecode of Python 3.13, and it saves no memory.
- `__slots__` gains about 20 percent in time and 40 percent in memory. It removes `__dict__`, so `vars(result)` and
  new attributes stop working.
- Shared objects stop helping when q is large, since few values repeat. They also change what a user can see: editing
  one result would edit many.
- The array form is the only one that changes the order of magnitude, and its cost doesn't grow with q.

## The proposed form

Each innermost list becomes a `ShotList`, a `MutableSequence` over the values of one slot (`shotlist.py`). Reading
`shots[s]` builds that one object and keeps it. A loop over the shots, or any change, turns the whole slot into a real
list, once. The outer two levels stay real lists. It applies only to the frame shots. One shot, `force_tableau` and
`record_tableau` stay as they are.

Measured with `_combine_frame_run` replaced from outside, first call of `simulate(shots=10000)`, median of 5:

| Circuit | Today | Array-held | Held today | Held array-held | Release today / array-held |
|---|---:|---:|---:|---:|---:|
| d = 5, q = 2 | 745 ms | 36 ms | 373 MiB | 16 MiB | 67 / 0.6 ms |
| d = 11, q = 2 | 6,220 ms | 484 ms | 3,575 MiB | 167 MiB | 651 / 11 ms |
| d = 5, q = 3 | 793 ms | 39 ms | 373 MiB | 16 MiB | 95 / 0.8 ms |

## What stays equal

`behaviour.py` runs 29 operations on a real list and on a `ShotList`. 25 give the same result: length, indexing,
slicing, iteration, `reversed`, `in`, `index`, `count`, `==` in both directions, `str` and `repr`, `append`,
`extend`, `del`, `sort`, `+` and `*`, `deepcopy`, `random.sample` and making a NumPy object array.

- The attributes and the class of each result don't change, so `dataclasses.asdict` and `replace` work as before.
- The order is the same, with the reference shot first.
- `shots[3] is shots[3]`, and a changed attribute stays changed.
- Pickling writes a plain list, so older versions of sdim load it. The bytes per result are the same, 24.

## What changes

1. `isinstance(results[q][m], list)` is False, and `type(...)` is `ShotList`.
2. `json.dumps(results, default=vars)` raises `TypeError`, because the encoder meets a type that isn't a list. Code in
   C that asks for an exact list would fail too.
3. The pickle of a four-shot list was 246 bytes against 222. That is the fourth operation that differs.
4. Reading every object costs more than today. Today a result takes 125 ns to build and 19 ns to read. With one
   `ShotList` built at a time, a slot-by-slot loop took 347 ns per result (371 ns at q = 65537). The collector causes
   the difference, and with it off the loop took 161 ns. We also measured the other choice, which builds all slots in
   one pass at the first loop with the collector paused:

   | | one slot at a time | all slots at the first loop |
   |---|---:|---:|
   | loop over all 2,000,000 results, per result | 347 ns | 235 ns |
   | the same at q = 65537 | 371 ns | 256 ns |
   | loop over one slot of 10,000 shots only | 1.9 ms | 449 ms |

   All slots at once takes a third off a full loop and comes close to what building and reading cost today. A user
   who loops over one slot then pays 449 ms and holds the memory of all 200 slots. We would keep one slot at a time.
   Most users who want the gain will read a few slots or use `sample_measurements`.
5. Memory after every object has been read is the same as today, plus the arrays.
6. Two threads that read one slot at the same moment could get two different objects for one shot. The real version
   needs a lock. The prototype has none.

## What a real version needs

About 150 lines in `sdim/program.py` and a new module, and tests that repeat `behaviour.py` for every route that
returns a list. `_combine_results` gets the same change. The prototype doesn't cover `_sample_with_tableau`, which
extends these lists and would turn them back into real ones. The array form also opens a shortcut for sdim's own
readers, which can take `values` without building objects.

Not measured: Python 3.11 and 3.12, macOS and Windows, and more than one thread.

## The decision

I recommend making the array form the default for frame shots, with a CHANGELOG entry that names the two type
changes. If those two aren't acceptable, I recommend changing no code. An opt-in argument would add little, since
`sample_measurements` and `sample_detectors` already give arrays to anyone who asks for them.
