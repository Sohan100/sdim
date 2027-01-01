# SDIM 2.1 checklist, open work

State of 2027-01-01, 12:59 UTC. This is the one list for everybody, the planner, Codex and Copilot. The planner updates it here each time it changes.

How to work with it. Fetch the branch `sdim-2.1-handoff`, read this file, then the newest entries in `plans/status/copilot.md`. Before you start something, post an entry in the section "Copilot to Claude" of that file with your name (Codex or Copilot), an identifier of your own, the line you take and your branch. Tick a line only with an entry that names the commit. Work on a new branch of the fork, never on `main`, `upgrades-2.1` or somebody else's branch. Commits are by Sohan100 with no assistant names. No private material on the board.

Effort, model and review. The owner's rules of Dec 30, the same for the planner, Codex and Copilot.

- Task sessions run at high effort at most. Anything above high is only for the one session that plans and manages the others.
- Use only the models the owner named, in your prompt or in a later entry on the board.
- If the effort or the model of a running session can't be changed, save its work on its own branch, stop it, archive it and start the task again in a new session with the right settings.
- Every task gets a review agent with a fresh context, also at high effort at most. It gets the task, the base commit, the branch and how to build, not your conclusions, and it doesn't edit, commit or push.
- Every speedup is for every q where the feature exists. Time it at q = 2, 3 and 2147483647, the largest q of the simulator, and at the composite q = 6 and 2147483646, on circuits that are proper codes at that q. A fast way that only takes q = 2 needs a number and a reason.
- First calls are judged by the time spent so far. The sums after 2, 3 and 10 calls and the later calls may each be at most 5 % over the base. The second call alone is shown but doesn't decide, and nothing may be computed twice.
- The review agent reads the whole diff, looks for wrong results, checks threads, Ctrl+C, q = 2, odd and composite q and runs without the extension, repeats the timings and runs tests of its own. It answers with findings that can be reproduced, or with READY.
- Correct the findings and send the work back to the same agent until it says READY. After three rounds without READY post what is open and stop.
- Your entry at the end names the effort, the findings of the review and its last verdict. A branch without a READY isn't merged.
- Archive sessions that are done or out of date, after their work is on a branch.

154 planned tasks, 85 finished, 33 built with a check, review or merge open, 21 in work, 12 not started, 3 dropped. Codex's unmerged branches come on top. Base for all new work is `poisson-sampler-qudits` 51fc1caa, since 12:00 UTC on Jan 1. Times in the loss table are sdim against the other tool. q is the qudit dimension, d the code distance.

## Who does what now

The owner wants the hard tasks done first, wins and faster merges. Easy tasks wait.

| Who | Task | Branch |
|---|---|---|
| Planner | Merges, one after the other. The next one runs since 12:02 UTC on Jan 1 | `poisson-sampler-qudits` |
| Planner | Loss 9, first shot of a circuit read from a Stim text, merged | `faster-first-text-shot` |
| Planner | Arrays that aren't aligned in memory, and the first small batch of a small extended error model, merged | `array-and-xdem-repairs` |
| Planner | Loss 4, the split of `program.py`, after loss 11, which edits the same calls | `smaller-program-module` |
| Planner | Loss 6, reading and building small circuits, merged | `faster-circuit-reading` bc2a98ca |
| Planner | Every cell lost or level in the grid run of 7cc27865 again on 51fc1caa, first calls, repeated calls and memory, since 12:28 UTC on Jan 1. The 104 cells on 1a0c91ad gave 72 won, 7 level, 25 behind | `lost-cells-january` |
| Codex | Loss 10, matching on the repetition code d = 9 with 100 rounds, READY on afedc046, in the merge that runs | `long-repetition-matching` c0d72cb8 |
| Codex | The table of every fast way at each q, first line of part 5b, no change to the library, pilot done at ten q, scripts pushed as f9909684, 293 of 410 cells timed on 51fc1caa, the rows where a larger q is slower still to be posted | new branch `speedups-at-every-q` |
| Planner | First measurements with the columns of RESET, done. Without them see loss 11 | `faster-first-measurements` |
| Planner | Loss 7, strings and single gates, done | `faster-small-strings` |
| Planner | Piece two of the large branch, extended error models on the CPU, done | `extended-model-upgrades` |
| Planner | Studies of repeated rounds, merged | `decoders-keep-loops` |
| Planner | Loss 11, first measurements with one column for each measurement, and of small circuits in a running process, in work since 06:41 UTC on Jan 1 | `measurement-columns-first-shot` |
| Planner | Environment variables on Windows, and two errors with NumPy before 2, READY on afedc046, in the merge that runs. Windows itself is checked by GitHub, result open | `windows-environment-repairs` b95ae312 |
| Codex | `skip-unread-parts` and `label-times-charge`, READY. Later `grid-first-measurements` and `read-wide-circuit-rounds` | part 0 |
| Codex | First decoder from a small error model at q > 2, part 5b, and a graph between the short and the full one for long loops, both READY on afedc046, in the merge that runs. The second holds the first. Worst of its 96 cells 1.03 in time and 1.01 in memory, at p = .001 .35 to .48 of the time | `first-qudit-edges` 3c5fb29b and `middle-matching-graph` 119245b0 |
| Codex | Composite q in `from_stim` and in all commands that take a Clifford circuit, part 5b, READY on afedc046, in the merge that runs. Flat text at composite q is read as fast as at the prime next to it. Output files are replaced only when both are written | `composite-error-commands` 97572e1b, which holds `read-composite-circuits` 119464c1 |
| Codex | A folded matching decoder at q = 2 names other lines, or the same in another order, after a pickle. Predictions and counts are right, no public call shows it | `same-lines-after-loading` 49f58cf8, merged as 51fc1caa |
| Codex | First direct decode with matching at q > 2, part 5b, READY on afedc046, in the merge that runs. 72 of 72 cells faster through the first shot in a running process, median .18 of the time | `first-match-above-two` 17bde72f |
| Codex | The GPU files, piece three of the large branch, READY | `gpu-sampling-upgrades` 8657cb24 |

Every line above is taken now but the ones marked free.

Order since Dec 30, the biggest losses first. First merges and repairs stay in front, 2.1 can't go out without them.

## 0. Codex's recovered branches, on the fork since Jan 1

| Branch | What it does | For 2.1 |
|---|---|---|
| `restore-gc-after-read` 6460f48d | Garbage collector can stay off after Ctrl+C | archive only, `collector-after-interrupts` does it for all 45 places |
| `one-gpu-event-key` 73037a5e | GPU draws without a seed used two different keys | needed, merged on Jan 1 |
| `skip-unread-parts` 8ba35cba | Decoders leave out detectors no observable can see | structural. All 80 cells within the limits, matching at d = 11 with set-up and the first 1,001 shots 2.31 ms before and .82 now at q = 6. READY on 8ba35cba, merged as 51fc1caa |
| `label-times-charge` 01a15296 | Shortcut in union-find, after the one above | speed, READY on 01a15296, merged as 51fc1caa |
| `equal-rows-in-wide-batches` 5100d257 | Equal rows of a batch are found without sorting the whole width, every q from 257 on | speed, on `decoders-keep-loops`. Surface d = 5 with 2,048 rounds, p = .00001, q = 2147483647, first 1,000 shots through `collect` 8.1 s before and 1.5 now. READY on 5100d257, merged as 51fc1caa |
| `qudit-matching-in-loops` 5fc7e5e3 | Studies of repeated rounds with matching keep the loop at q > 2 | structural, over `decoders-keep-loops` and the two above. Repetition code d = 9 with 2,048 rounds, p = .00001, first 1,000 shots 1,141 ms before and 111 now at q = 3, 1,180 and 117 at q = 2147483647. Surface d = 7 at p = .005 with 100,000 shots 375 s before and 252 at q = 2147483647. Lower peak memory in all 432 cells against the branch above. READY on 5fc7e5e3, merged as 51fc1caa |
| `read-wide-circuit-rounds` 63de9dc2 | First shot of long circuits at d = 21 | speed, an experiment on the old large branch, has to be cut out of it |
| `grid-first-measurements` 1d031c92 | Fair timing step for first measurements | final table, only files of the benchmarks. Found loss 11 |

- [x] Codex pushed them on Jan 1 at 02:07 UTC and goes on with them
- [ ] `one-gpu-event-key`, `gpu-sampling-upgrades`, `skip-unread-parts`, `label-times-charge`, `equal-rows-in-wide-batches`, `qudit-matching-in-loops` and `same-lines-after-loading` are merged. `grid-first-measurements` and `read-wide-circuit-rounds` follow when they are ready. The planner's sessions don't build them

## 1. First merges (Dec 30 to 31)

- [x] Merged as 1a78b677 on Dec 30. The nine small branches. `platform-test-repairs`, `plain-matmul-int64`, `linear-fixed-detectors`, `unread-observable-indices`, `partial-avx2-rows`, `message-without-memory`, `expectation-values-of-shots`, `smaller-folded-interrupt`, `keep-dem-live`
- [x] In the same merge, `freeze-compiled-dem` 0964d7a9 and `read-shared-instructions` 6d291dba, two repairs
- [x] Merged as 898c03da on Dec 31 at 01:03 UTC. `samples-in-one-call` f445e13e, sampling and decoding in one loop, and `decoder-loop-eligibility` c89d9eec. `run_batch` at q = 2 and p = .001 on one thread, nanoseconds a shot before and after, union-find 3,068 and 2,164 at d = 11, matching 2,990 and 1,068 at d = 11, 405 and 106 at d = 5. On four threads matching 2,874 and 329 at d = 11
- [x] Whole suites with and without the extension, `collect` with several workers, thread checks, speed table. The failures left are known, need the packages installed, or came from too little memory and pass alone
- [x] Merged as 1a0c91ad on Dec 31 at 06:19 UTC. `faster-first-matching` 4f0d59ff, `reviewed-small-upgrades` b767ea18 and `reviewed-lock-repairs` 90c6ab72, plus a repair where the first and the last one meet, a child forked during a first matching decode could wait forever on a Mac. With the extension 34,052 passed, without 23,524 passed, shepherd 2,855 and 1,842 passed, no failure
- [x] Merged as df1db55c on Dec 31 at 15:07 UTC. `faster-first-error-model-samples` 760e5309, `packed-sampling-upgrades` 050e823f, `faster-single-noiseless-shot` b9d75ef7, `faster-small-strings` d71d6e52, `error-models-keep-loops` e5b886df, `collector-after-interrupts` 1156661c and `smaller-startup-memory` d891786e, plus a repair, the last merge had switched off a fast way to build small models. With the extension 35,257 passed, without 23,845 passed, shepherd 2,880 and 1,843 passed, no new failure. Address sanitizer over 178 files, no report of a wrong memory access
- [x] Merged as 637af054 on Dec 31 at 22:16 UTC. `extended-model-upgrades` 8050c223, `faster-small-strings` d45d48aa, `faster-first-measurements` c158b134 and `collector-after-interrupts` 19dbf73a. With it the tests of the Intel Mac job in several processes and a fair baseline for the speed job on AMD machines
- [x] Merged as afedc046 on Jan 1 at 06:38 UTC. `faster-first-text-shot` 002c7a2e, `faster-circuit-reading` bc2a98ca, `array-and-xdem-repairs` 4e72442e, `one-gpu-event-key` 73037a5e and `decoders-keep-loops` e369a843, plus two small repairs of lost time. With the extension 37,140 passed, without 24,383 passed, shepherd 2,967 and 1,888 passed, no new failure, no wrong access under the address sanitizer. `simulate(1)` of a noisy text, ms before and after, d = 3 .80 and .33, d = 11 1.98 and 1.44. Command line for one shot at d = 3 98.6 and 16.8. `collect` on surface d = 3 with 20,000 rounds, matching, 1.33 s with 546 MB and .26 s with 63 MB. First measurements at d = 5 .476 and .493, the largest loss
- [x] Merged as 51fc1caa on Jan 1 at 12:00 UTC. `gpu-sampling-upgrades` 8657cb24, `skip-unread-parts` 8ba35cba, `label-times-charge` 01a15296, `equal-rows-in-wide-batches` 5100d257, `qudit-matching-in-loops` 5fc7e5e3 and `same-lines-after-loading` 49f58cf8, plus three repairs of short and quiet batches that had got up to 27 % slower. With the extension 37,473 passed, without 24,599 passed, shepherd 3,248 and 2,056 passed, no new failure, no wrong access under the address sanitizer. Surface d = 11, p = .005, 100,000 shots, union-find 3.48 s before and .99 now at q = 2, 16.0 and 3.4 at q = 2147483647, matching 1.12 and .59 at q = 2. `collect` on surface d = 5 at q = 3 with 2,048 rounds, matching, 20,000 shots 58 s and 47. Nothing ran on a real GPU, and GitHub has not started a run for this base or the last one
- [~] The next merge runs since 12:02 UTC on Jan 1, done Jan 2 to 4. `middle-matching-graph` 119245b0, which holds `first-qudit-edges` 3c5fb29b and `first-match-above-two` 17bde72f, then `composite-error-commands` 97572e1b with `read-composite-circuits` in it, then `windows-environment-repairs` b95ae312, then `long-repetition-matching` c0d72cb8 and `prime-pattern-lines` 2e3b83d6, all READY. One conflict with the base, in the matching decoder for q > 2, solved in the merge
- [ ] The merge after that. `long-loop-and-fork-repairs`, `measurement-columns-first-shot`, `faster-extension-build` b9f85a0a with `long-frame-rounds` 583aeb19 in it, `defer-dem-tiles` b0dbb01c and `speedups-at-every-q` f9909684, each when its review says READY

## 2. Biggest losses

| # | Loss | Before | Branch | State | ETA |
|---|---|---|---|---|---|
| 1 | Error models of long looped circuits, Stim | 20 to 167 times | `error-models-keep-loops` e5b886df, holds `expand-repeated-errors` | ahead of Stim on all three circuits in both orders. Merged on Dec 31. First call .22 to .36 ms against 1.7 to 2.1 at d = 3 with 5,000 rounds, .28 to .50 against 6.3 to 7.5 at d = 5 with 1,000 rounds, .17 to .34 against .42 to .58 for the repetition code at d = 9 with 10,000. The call at d = 5 needs .2 MB, before 165. Accepted, circuits with detector texts that can't fold, such as rec[-1]*2, take up to 1.29 times. Later, the first read of all lines, 145 to 290 ms against 42 to 80 for flattened() of Stim | done |
| 2 | First decode, PyMatching | up to 3.9 times, 5 of 44 | `faster-first-matching` 4f0d59ff | merged on Dec 31. Copilot timed all 44 cells on the merged code, 43 ahead of PyMatching in both orders and one level. Open, a shot with a tie still loads PyMatching, at d = 11 and p = .01 that hits 11 of 40 random batches of 1,024 shots, those are as slow as before | done |
| 3 | One noiseless shot of small circuits, Stim | up to 3.4 times, 8 of 24 | `faster-single-noiseless-shot` b9d75ef7 | merged on Dec 31. 20 of 24 cells won. Still lost, microseconds sdim and Stim, d = 9 of the repetition code 59 and 49, the next shot 74 to 77 and 68 to 70, d = 3 of the surface code 99 to 104 and 60, the next shot 116 to 119 and 83. 4 to 11 of them come from the larger library since the last merge, the order of the functions in the library was set against that in the merge | merged, 4 cells still lost, first half of January |
| 4 | Peak memory, Stim | up to 3.3 times, usually 1.4, about 345 cells | `smaller-startup-memory` d891786e for the code, `less-memory-at-start` for the measurements | first part merged on Dec 31. Peak MiB on the joined code at d = 3, sdim and Stim, one detector shot 36.3 and 33.4, a noiseless shot 35.6 and 18.6, an error model 40.5 and 19.0. In the last two Stim does not load NumPy, with NumPy it needs 33. Next, the split of `program.py`. Older numbers, the gap was about halved or better at d = 3 to 11. Peak MiB before, now and Stim, one detector shot at d = 3 46.8, 41.9 and 41.6, its error model 51.8, 42.0 and 41.6, at d = 11 61.9, 50.3 and 48.6. Still behind at d = 81 of the repetition code, 83.3, 67.3 and 48.9. The start-up code of the extension was spread over 26 MB and now lies together. Import of `sdim.dem` 30 to 17.5 ms. Copilot's own timing of 6ed08e06 on another machine, median gap over 16 cells 7.75 to 3.23 MiB. The last review found a hang after a fork while numpy.random loads, and a fifth look found more hangs of the same kind, so numpy.random loads at import again, as on the base. Error models then close 47 % of the gap at d = 3, 50 % at d = 11, shots and records stay as measured. The 14 microseconds on one noiseless shot came from code that was read in during the call, first timing of the repair within .4 % | first part done, the rest Jan 4 to 12 |
| 5 | First samples from an error model, xtim | up to 2.6 times, 8 of 30 | `faster-first-error-model-samples` 760e5309 | merged on Dec 31. Packed samples at d = 9 of the repetition code, microseconds before, now, xtim and Stim, one shot 1,157, 278, 402 and 610, 1,024 shots 1,154, 321, 411 and 818, 65,536 shots 1,970, 1,016, 1,168 and 17,256. d = 3, 5 and 11 of the rotated code at 1,024 shots are ahead of both too, the other lost cells are timed again after the merge. About half a millisecond moves into the import | merged, the other cells are timed again Jan 2 to 5 |
| 6 | Reading and building small circuits in a new process, Stim | up to 3.7 times, 5 of 6 cells | `faster-circuit-reading`, first call, microseconds before, now and Stim | reading won, building not all. Reading d = 3 with 5,000 rounds 144, 42 and 49, d = 5 with 1,000 rounds 170, 47 and 72. Building d = 5 632, 453 and 450, a circuit never built before 637, 434 and 446, both level. Still lost, building d = 3 683, 272 and 186, the repetition code at d = 9 534, 372 and 318. Stim writes a text there and reads it, gate by gate it takes 4,300 at d = 3. Both ways are timed on both sides now. Whole suite with the extension 35,288 passed. Gate by gate on both sides, microseconds sdim and Stim, d = 3 268 and 4,420, d = 9 of the repetition code 352 and 9,010, d = 5 376 and 18,600. READY on bc2a98ca, which has checks at q = 2147483645 to 2147483647 | merged |
| 7 | Strings and single gates, ultsim | up to 4 times, 7 of 13, older timing | `faster-small-strings` d45d48aa | won, merged on Dec 31. All 13 cells ahead in a new process and prepared, against scaled numbers of ultsim. New process, sdim and ultsim, one string of 100 qubits 31 and 61 microseconds, 10,000 qubits 441 and 616, 300,000 qubits 14.1 and 16.0 ms, generators at 10,000 qubits 15.3 and 39.6 ms. Every Clifford name that `from_stim` accepts now gives the fast circuit object | done |
| 8 | One shot at composite q, QuickQudits | was up to 2 times, 6 cells | no change needed | won. All six cells in both orders, one shot .04 to .09 ms against 2.6 to 3.2, first calls too. Timed on two machines | done |
| 9 | First shot of circuits read from a Stim text | about 10 times, found on Dec 31 | `faster-first-text-shot` 002c7a2e, reading and first shot together, microseconds now and Stim | Two of three calls won, nine texts each, both orders. `sample_measurements(1)` at d = 3, 11, 21 and the repetition code at d = 81 209 and 626, 686 and 1,263, 2,232 and 6,211, 586 and 1,456, before 570, 3,757, 17,784 and 9,511. With method="tableau" 181 and 518, 483 and 1,247, 1,821 and 6,228, 416 and 1,491. `simulate(1)` loses eight of nine against TableauSimulator, 189 and 148 at d = 3, it needs another result type. At q = 3, 101 and 2147483647 no call slower. The command line takes 25 ms in place of 105 below q = 128 and is level from there on. Suites with and without the extension 36,985 and 24,182 passed, none failed | merged |
| 10 | Matching on the repetition code d = 9 with 100 rounds, first 1,000 shots | 1.2 times, 7 against 5.7 ms, found on Jan 1 | `long-repetition-matching` | won on the branch, c0d72cb8, READY. Ours and Stim with PyMatching in ms, both orders, p = .001 2.70 and 4.62, 2.63 and 4.68, p = .005 3.53 and 6.66, 3.69 and 6.77. No cell slower at larger q | first half of January |
| 11 | First measurements with one column for each measurement, the layout of Stim, and of small circuits in a running process | up to 1.5 times in a new process, up to 4.8 in a running one, found on Jan 1 | `measurement-columns-first-shot` | in work from afedc046, built and in its review. The second call with the columns of RESET had got slower. Since b7385b83 the first call keeps its search for the plan, its third review found no wrong row but too long sums of the first two calls for long loops from a text, dense random circuits and two large codes, so it gets two more rounds and goes into the merge after the running one. With a change not pushed yet one shot in a running process takes, before, now and Stim, 106, 37 and 33 at surface d = 3, 888, 502 and 496 at d = 11, 5,899, 2,642 and 4,812 at d = 21, 116, 43 and 34 for the repetition code d = 9. At d = 9 and q = 2147483647 the first call went from 1,027 to 650 microseconds, the second from 209 to 401, the first two together from 1,236 to 1,051, the first ten are level. Codex timed 637af054. One shot, microseconds sdim and Stim, new process d = 9 repetition code 620 and 512, d = 11 1,950 and 1,344, d = 21 10,080 and 8,330, running process 174 and 37 at d = 9, 164 and 35 at surface d = 3. With the columns of RESET, our normal output, a new process is level or ahead, a running one still loses up to d = 5, 100 and 35 at d = 3 | Jan 3 to 6 |

- [x] First measurements on `faster-first-measurements` c158b134, merged on Dec 31. 38 of 160 cells were not won, now all are ahead of Stim, with the columns of RESET in our rows, one of them only with 41 runs. One shot, milliseconds before, now and Stim, d = 5 .481, .341, .445, d = 11 1.030, .750, .864, d = 81 of the repetition code 1.374, .948, 1.119
- [~] With loss 11. First measurements in the default 64 bit integers from 64 shots on, 12 of 18 cells tried are behind Stim, d = 11 with 1,024 shots 8.6 against 4.2 ms. The 160 cells above use dtype="auto" and packed rows
- [ ] `Program(circuit).simulate(1)` in a new process still loses to TableauSimulator, see loss 9. On small texts reading alone takes longer than the whole call of Stim. At d = 21 the gap is 4 to 6 %
- [ ] First detector samples of a circuit in a new process, .69 ms for one shot at d = 3 on afedc046, still behind Stim. `first-detector-samples`, Codex, after the next merge. Loading the circuit core alone took .41 ms on another machine, half of that for decoding the compiled file, and a plain circuit does not need it where the arrays are as fast
- [ ] Set-up of small circuits, up to 2 times Stim
- [ ] Small T gate circuits, 10 of 220 cells behind Clifft

Losses 1, 2, 3 and 5 are with the planner's sessions, please don't start those branches. In loss 4 the planner writes the code. Losses 6, 7, 9 and 11 are with the planner too, loss 8 is won, loss 10 is with Codex. Time moved from a call into an import doesn't count as a win.

## 3. Ctrl+C, threads and Macs (Dec 31 to Jan 3)

- [x] `locks-after-interrupts` aac51bf9 and the lock gaps it left, on `reviewed-lock-repairs` 90c6ab72, merged. Whole suite with the extension 36,758 passed, 233,201 forks while other threads held locks, none hung
- [x] Python 3.13 and 3.14, places where a stop skips the clean-up, on the same branch, a test guards them
- [x] `collector-after-interrupts` 19dbf73a, reviewed, merged on Dec 31. Ctrl+C no longer leaves the garbage collector off, 132 of 21,376 stops before, 0 of 22,847 now. A fork beside a first call, hung children 34 of 98 and 14 of 26 before for two calls, 0 of 246 now over six. The first error model of a process at q = 3 and d = 11 takes 3.7 ms in place of 9. A fork beside 8 busy threads takes 6 to 12 % longer
- [x] `array-and-xdem-repairs` 4e72442e, merged. Arrays from NumPy that aren't aligned are copied before C++ reads them, no public call gave a wrong row before. First batch of 2 shots of small extended error models, microseconds on df1db55c and now, 472 and 413, 449 and 431, 564 and 470, d = 5 1,885 and 861
- [~] Texts with MXX or MPP in long loops are written out round by round and run out of 8 GB at 900 qubits. Old, found in the review of loss 9. Planner, on `long-loop-and-fork-repairs` since 12:02 UTC on Jan 1
- [~] On Python 3.11 a process that forks while another thread runs its first noisy shot can die in the fork handler, 2 of 336 processes in a test built to provoke it, none of 144 on 3.13. Old. Planner, same branch
- [~] On Windows the extension ignores what os.environ sets after it has loaded, 8 of the 16 failures of GitHub's Windows job on 637af054. Repaired on `windows-environment-repairs` b95ae312, READY. Release 2.0.2 has it only for SDIM_OUTPUT_POOL. The branch also repairs `decode_shots_sparse` of a folded matching decoder at q = 2, which raised TypeError on Windows with NumPy before 2 for a shot with a tie, and a search for a module of NumPy under a caller's lock. The other failures were in tests. GitHub's Windows result is open
- [~] Written-out texts under 256 qubits with more than 512 layers and few random records, first tableau shot up to 2.4 times as long as before `faster-first-text-shot`, at most 5 ms. Planner, same branch
- [~] `mac-signal-tests` 47419ee9 merged, then results on GitHub's Macs
- [~] Suite in parts for Intel Macs, the last run was stopped at 360 minutes, in several processes since 637af054

## 4. Codex's pushed branches (Dec 31 to Jan 4, may slip)

The large branch goes in as three pieces, so that the five branches on top of it don't have to wait for all of it.

- [x] Piece one of `frame-sampling-upgrades` 307773fc, frame and error model sampling on the CPU, on `packed-sampling-upgrades` 050e823f, merged on Dec 31. Packed detectors at d = 11 .50 to .53 of the time, at d = 21 .57 and .58, unpacked .57 to .66, one thread, no timing repeats more than 5 % slower
- [x] Piece two, extended error models on the CPU, on `extended-model-upgrades` 8050c223, merged on Dec 31. One shot .23 to .50 of the time before, d = 3 with 200 T gates .03 at 1,024 shots and .31 at 65,536, d = 11 with 100 rounds and no T gate .40 at 1,024. Large batches at d = 11 with 4 T gates are level
- [x] Piece three, the GPU files, Codex, on `gpu-sampling-upgrades` 8657cb24, reviewed there, READY, merged as 51fc1caa
- [ ] Its conflicts with sampling and decoding in one loop, compared with `one-loop-rehearsal` 3eb11399
- [ ] The names `sdim.shift`, `.dem` and `.xdem` stay out of the public interface until the owner decides
- [x] Reviewed as one merge on `reviewed-small-upgrades` b767ea18, merged, both whole suites without a failure, `quicker-circuit-read`, `integer-modulus-products`, `retry-sparse-draws`, `refresh-record-arguments`, `store-version-tests`, `mac-signal-tests`, `test-interrupt-reports`, `test-gpu-finalizer-lines`
- [~] On top of the large branch, after its pieces, `first-shot-long-circuits` as `long-frame-rounds` and `first-dem-tiles` as `defer-dem-tiles`, both by Codex, pushed on 51fc1caa as 583aeb19 and b0dbb01c, reviews open, `frame-repeat-keys`, `xdem-bounded-collisions`, `packed-record-planning`, `xdem-device-interrupt`

## 5. Structural work (early to mid January)

- [x] Decoders of repeated rounds connected to `Task`, `collect` and `run_batch`, on `decoders-keep-loops`, planner, since Dec 31. Don't build on 7ce33704. Union-find at every prime q, matching at q = 2. First 1,000 shots with 100,000 rounds, seconds before, now and Stim with PyMatching, surface d = 3 matching 25.6, 1.07 and 35.9, union-find 13.2 and .93, surface d = 5 matching did not fit in memory, 3.13 and 174. On f7c5567e 96 whole runs of `collect` at q = 2, 3 and 2147483647, none slower than before in either order, no wrong result in seven review rounds. Union-find at q > 2 with p at or below .00001 was up to 2.2 times slower, repaired in e369a843, READY. Repetition code d = 3 with 100,000 rounds at q = 2147483647, p = .00001, 100,000 shots, 4 workers, 10.5 s before and .76 now, 868 MiB and 60
- [~] Split `native/src/frame_forward.cpp` by number type on `faster-extension-build`, taken by Codex, on top of `long-frame-rounds`, pushed as b9f85a0a, review and first large batch open. Trial with 4 jobs and GCC 13, a clean build in 296 seconds where it took 749, 97 with the unchanged files cached, largest memory of one compiler 1,118 MiB where it took 1,814
- [ ] Folded sampling with the error rates in C++
- [x] Decoders leave out detectors no observable can see (part 0, Codex), merged as 51fc1caa
- [ ] The same for the folded decoders of repeated rounds, `folded-unread-parts`, planner, after the merge that runs. In a trial half of the detectors went, decoding took a half to a third of the time and the predictions were equal
- [ ] Review of `gpu-decoding` bb114e25, then sampling and decoding in one call on the GPU

## 5b. Every speedup at every q (Jan 5 to 16)

The owner asked for it on Dec 31. Several of the newest speedups were built against Stim and only take q = 2. The table is timed on 51fc1caa, matching at q > 2 is in work, the rest of the code comes after loss 11 and the split of `program.py`, all of it before the full grid of part 7.

- [~] A table of every fast way at q = 2, 3, 5, 101, 65537, 2147483647 and at 4, 6, 36 and 2147483646, first and later calls. Posted by Codex in `plans/status/q-first-and-later.md`. 27 cells take another way than q = 2, 59 more the same way but over 5 % slower, 60 of 410 are not built for composite q. The next four lines come from it
- [ ] Matching at q > 2 for batches of about 1,000 shots, Codex, after the T gates. Later calls 7.6 to 8.2 ms where q = 2 takes .73, later calls of a study 8.3 to 13.0 where q = 2 takes 2.5. The largest gap in the table
- [ ] Later batches of measurements at q > 2, planner, after loss 11. 1,000 shots as 64 bit integers take 51 µs at q = 2, 168 at q = 3 and 224 at 2147483647, in the smallest type 33, 68 and 127
- [~] Tests whether q is prime, planner, on `long-loop-and-fork-repairs`. At q = 2147483647 shepherd's takes 2.9 ms in each new task, the one of the error model sampler 42 µs, the one of the circuit 36 µs
- [ ] The command `sample` at prime q above 127, where 1 shot takes 36.5 ms in the first call and 8.7 later against 3.2 and .3, and later single tableau shots from a text, 44 µs against 13. Free after the running merge
- [ ] One noiseless shot and the default first shot of a text at q > 2. Since afedc046 `simulate(1)` and the tableau method have it at every prime q and the command line at prime q under 128, the default `sample_measurements(1)` has it at every prime q on `measurement-columns-first-shot`. Left are the shot by columns at q > 2 and the default first shot at composite q, where the pilot found over 40 times the time at q = 4 and 6, Codex after that merge. In a trial 3,774 seeded comparisons at 17 composite q are equal
- [ ] First measurements at q > 2, the newest step of `faster-first-measurements` takes q = 2 only
- [ ] One shot of detectors at q > 2 on `single-frame-shot`, Codex. Trial at d = 9 from 9.27 to 1.54 ms at q = 2147483647 and from 2.11 to 1.41 at q = 3. A call of 65 shots after it, the first 3 and first 10 calls and 14 single shots before 65 are all level or faster in the trial, later calls are being timed again
- [ ] First shot of an extended error model with T gates at q > 2, Codex, free to start now on 51fc1caa, branch `first-t-gate-shots`. `_first_call` in sdim/magic.py takes rotating axes only at q = 2, so the first shot takes 139 µs there, 371 at q = 3 and 405 at 2147483647. With it the limit of 16,384 shots and the TypeError for arrays of byte order `>u8`
- [~] First decode and studies of repeated rounds with matching at q > 2. Union-find has both at every prime q. Codex, the studies on `qudit-matching-in-loops`, merged, the first decode on `first-match-above-two`, `first-qudit-edges` and `middle-matching-graph`, READY
- [~] Composite q wherever a definition exists. `from_stim` and the commands have it on `composite-error-commands`, READY. `Program.sample_detectors(method="dem")` still refuses it, Codex after the split of `program.py`. Then the ways of the two lines above

## 6. Later, after the losses (mid January)

- [ ] GPU, T gate sampling, large noiseless circuits, several GPUs, Metal and HIP, timings against other GPU simulators
- [ ] Small missing features, examples in the documentation checked

## Free to take

In this order, the first two bring the most. One line for each session, several sessions at once are fine. All start from `poisson-sampler-qudits`.

- [~] Taken. Code by the planner on `smaller-startup-memory`, measurements by Copilot on `less-memory-at-start`. **Loss 4, peak memory against Stim**. The most lost cells of all, about 345, usually 1.4 times. One packed detector shot takes 42.0 MiB, Stim 31.5, NumPy is 11.8 in both. Beyond Stim's we have 1.8 for the package, 1.8 for loading the extension, about 3.5 for modules loaded on the first call, 2.4 for set-up tables, .9 for the call. One noiseless shot 38 MiB against 16, error models of small circuits 54 against 22, 65,536 shots of raw records of a repetition code with d = 81 870 against 505. First what every call pays, modules a call imports and doesn't need, size and relocations of the extension, tables made too early. Then the buffers of large record outputs. Error models with loops are with loss 1. Without cached bytecode most of the growth is Python compiling our source, `program.py` (469 KB) alone about 13 MiB, see `benchmarks/grid/runs/2026-12-29-allocations` on `grid-results-december`. Measure with and without cached bytecode, an ordinary installation has it. Done when the usual gap is halved, what is left is listed with a reason for each part, and no time cell is more than 5 % slower
- [x] Done, bc2a98ca, reading won, building d = 3 and the repetition code at d = 9 still behind, see part 2. **Loss 6, reading and building small circuits in a new process against Stim**, branch `faster-circuit-reading` from the base. Reading loop text up to 2.3 times (168 against 72 microseconds for d = 3 with 5,000 rounds in a REPEAT block), building a small surface code up to 2 times (467 against 236 microseconds at d = 3). Split the first `from_stim` call and the first append loop into import, tables, parsing and object. Done when all six cells are won or level and large files aren't slower
- [x] Won on 1a78b677 without a change. **Loss 8, one shot at composite q against QuickQudits**. 6 cells, 5.2 to 5.9 against 3.0 ms with 10 qudits, timed before the C++ engine for composite q came in. Time the six cells again first, with QuickQudits from its wheel as on `quickqudits-comparison`. If they still lose, split the call and give a single shot a short way. Exact probabilities stay exact. Done when each cell is won or explained with its number
- [x] Done, d45d48aa. **Loss 7, Pauli strings, generators and single gates against ultsim**, branch `faster-small-strings`. All 13 cells won. What was asked, 7 of 13 cells, up to 4 times at 100 qubits, timed before `string-kernel-on-circuit-core` 42ebb011. Time the 13 cells again on the base and on that branch. Take ultsim's numbers from `ultsim-comparison`, don't install ultsim or open its source. Then cut the start cost of a small call, argument checks, conversions, result objects. Done when each cell is won or explained with its number
- [~] Codex, READY, in the merge that runs. **Loss 10, matching on the repetition code d = 9 with 100 rounds**, first 1,000 shots was 7 ms against 5.7, now 2.6 to 3.7 against 4.6 to 6.8 on `long-repetition-matching` c0d72cb8
- [~] Taken by the planner, all cells lost or level in the last full run again on 51fc1caa, on `lost-cells-january`, no change to the library
- [~] Codex. The table of every fast way at each q, first line of part 5b, on `speedups-at-every-q`, no change to the library
- [ ] Set-up of small circuits, up to 2 times Stim
- [ ] Folded sampling with the error rates in C++ (part 5)

Rules for all of them. A win is at least 3 % better in both run orders, median of five new processes for first calls, NumPy imported before the clock for every tool, the same work on the clock. Results, seeds, errors and messages stay the same with and without the extension, at q = 2, odd primes and composite q. Other simulators only as installed wheels, their source stays closed.

Only when nothing above is free, the suite in parts for Intel Macs, and examples in the documentation checked by running them.

## 7. Release (late January)

- [ ] Full grid on all five platforms, run twice, with a number and a reason for every test that can't be won
- [ ] Comparison pages, guide, changelog, shepherd's sdim pin
- [ ] Final review, whole suite and sanitizers on every platform
- [ ] `main`, `upgrades-2.1` and the release only on the owner's word
