# SDIM 2.1 checklist, open work

State of 2026-12-30, 22:20 UTC. This is the one list for everybody, the planner, Codex and Copilot. The planner updates it here each time it changes.

How to work with it. Fetch the branch `sdim-2.1-handoff`, read this file, then the newest entries in `plans/status/copilot.md`. Before you start something, post an entry in the section "Copilot to Claude" of that file with your name (Codex or Copilot), an identifier of your own, the line you take and your branch. Tick a line only with an entry that names the commit. Work on a new branch of the fork, never on `main`, `upgrades-2.1` or somebody else's branch. Commits are by Sohan100 with no assistant names. No private material on the board.

Effort, model and review. The owner's rules of Dec 30, the same for the planner, Codex and Copilot.

- Task sessions run at high effort at most. Anything above high is only for the one session that plans and manages the others.
- Use only the models the owner named in your prompt.
- If the effort or the model of a running session can't be changed, save its work on its own branch, stop it, archive it and start the task again in a new session with the right settings.
- Every task gets a review agent with a fresh context, also at high effort at most. It gets the task, the base commit, the branch and how to build, not your conclusions, and it doesn't edit, commit or push.
- The review agent reads the whole diff, looks for wrong results, checks threads, Ctrl+C, q = 2, odd and composite q and runs without the extension, repeats the timings and runs tests of its own. It answers with findings that can be reproduced, or with READY.
- Correct the findings and send the work back to the same agent until it says READY. After three rounds without READY post what is open and stop.
- Your entry at the end names the effort, the findings of the review and its last verdict. A branch without a READY isn't merged.
- Archive sessions that are done or out of date, after their work is on a branch.

146 planned tasks, 77 finished, 34 built with a check, review or merge open, 18 in work, 14 not started, 3 dropped. Codex's unmerged branches come on top. Base for all new work is `poisson-sampler-qudits` 7cc27865. Times in the loss table are sdim against the other tool. q is the qudit dimension, d the code distance.

Order since Dec 30, the biggest losses first. First merges and repairs stay in front, 2.1 can't go out without them.

## 0. Not pushed yet, only Codex has them

| Branch | What it does | For 2.1 |
|---|---|---|
| `restore-gc-after-read` | Garbage collector can stay off after Ctrl+C | needed |
| `one-gpu-event-key` | GPU draws without a seed use two different keys | needed |
| `skip-unread-parts` | Decoders leave out detectors no observable can see | structural |
| `label-times-charge` | Shortcut in union-find, after the one above | speed |
| `read-wide-circuit-rounds` | First shot of long circuits at d = 21 | speed |
| `grid-first-measurements` | Fair timing step for first measurements | final table |

- [ ] Codex pushes them as they are when it is back, unfinished ones too, with a line on what is open
- [ ] From about Jan 2 on the planner's sessions build what is still missing, the first two first. A board entry comes before each start, so nothing is built twice

## 1. First merges (Dec 30 to 31)

- [~] In work since 22:05 UTC, merge made, tests running. The nine small branches, reviewed. `platform-test-repairs`, `plain-matmul-int64`, `linear-fixed-detectors`, `unread-observable-indices`, `partial-avx2-rows`, `message-without-memory`, `expectation-values-of-shots`, `smaller-folded-interrupt`, `keep-dem-live`
- [~] In the same merge, `freeze-compiled-dem` 0964d7a9 and `read-shared-instructions` 6d291dba, two repairs
- [ ] `samples-in-one-call` f445e13e, then `decoder-loop-eligibility` c89d9eec
- [ ] Whole suite, `collect` with several workers, thread checks, speed table
- [~] Trial merge of the first two lines with the three built branches of part 2, on the planner's machine only. Two small conflicts. Whole suite with the extension 33,955 passed and 18 failed, all with a known cause, 13 of them tests that watch steps the new first call skips. Shepherd tests all passed with and without the extension. Whole suite without the extension running

## 2. Biggest losses

| # | Loss | Before | Branch | State | ETA |
|---|---|---|---|---|---|
| 1 | Error models of long looped circuits, Stim | 20 to 167 times | `error-models-keep-loops` c7b31a39, holds `expand-repeated-errors` | built, ahead of Stim on all three circuits timed. First call .27 to .40 ms against 1.7 to 3.4 at d = 3 with 5,000 rounds. Last cases, whole suite and review in work | Dec 31 to Jan 2 |
| 2 | First decode, PyMatching | up to 3.9 times, 5 of 44 | `faster-first-matching` 4f85682b | built, ahead in all five lost cells, 72 ms against 115 at d = 11, p = .01, 1,024 shots. The next few calls at d = 11 got slower, being repaired, then review | Dec 31 to Jan 2 |
| 3 | One noiseless shot of small circuits, Stim | up to 3.4 times, 8 of 24 | `faster-single-noiseless-shot` f8009ef0 | time about halved, small circuits still 1.4 to 2.4 times behind, in work | Jan 2 to 4 |
| 4 | Peak memory, Stim | up to 3.3 times, usually 1.4, about 345 cells | `less-memory-at-start` | not started | Jan 4 to 12 |
| 5 | First samples from an error model, xtim | up to 2.6 times, 8 of 30 | `faster-first-error-model-samples` c36a7430 | built, 7 of 7 cells timed so far ahead. One gap when the model is edited in another thread during the call, being repaired. Import time, the grid's circuits and review open | Jan 2 to 5 |
| 6 | Reading and building small circuits in a new process, Stim | up to 2.3 times, 6 cells | `faster-small-circuit-build`, on top of `quicker-circuit-read` | not started | Jan 3 to 5 |
| 7 | Strings and single gates, ultsim | up to 4 times, 7 of 13, older timing | `faster-small-strings` | not started | Jan 5 to 8 |
| 8 | One shot at composite q, QuickQudits | up to 2 times, 6 cells, older timing | `faster-composite-shots` | not started | Jan 5 to 8 |

- [ ] First measurements at d = 5 and 11, up to 1.36 times Stim with the sampler on the clock
- [ ] Set-up of small circuits, up to 2 times Stim
- [ ] Small T gate circuits, 10 of 220 cells behind Clifft

Please don't start branches of these names, the planner's sessions have them. Time moved from a call into an import doesn't count as a win.

## 3. Ctrl+C, threads and Macs (Dec 31 to Jan 3)

- [ ] Review of `locks-after-interrupts` aac51bf9 and the lock gaps it leaves
- [ ] Python 3.13 and 3.14, places where a stop skips the clean-up
- [ ] `mac-signal-tests` 47419ee9, results on GitHub's Macs
- [ ] Suite in parts for Intel Macs, up to 345 of 360 minutes today

## 4. Codex's pushed branches (Dec 31 to Jan 4, may slip)

- [ ] `frame-sampling-upgrades`, review in the parts of `frame-review-parts` from part 10 on, then 33e1195e, 07beabda, 86cacd18, 307773fc
- [ ] Its conflicts with sampling and decoding in one loop, compared with `one-loop-rehearsal` 3eb11399
- [ ] The names `sdim.shift`, `.dem` and `.xdem` stay out of the public interface until the owner decides
- [ ] `first-shot-long-circuits`, `store-version-tests`, `integer-modulus-products`, `retry-sparse-draws`, `quicker-circuit-read`, `refresh-record-arguments`
- [ ] `first-dem-tiles`, `frame-repeat-keys`, `xdem-bounded-collisions`, `packed-record-planning`, `xdem-device-interrupt`
- [ ] `test-gpu-finalizer-lines`, `test-interrupt-reports`

## 5. Structural work (early to mid January)

- [ ] Decoders of repeated rounds connected to `collect` and `run_batch`
- [ ] Folded sampling with the error rates in C++
- [ ] Decoders leave out detectors no observable can see (part 0)
- [ ] Review of `gpu-decoding` bb114e25, then sampling and decoding in one call on the GPU

## 6. Later, after the losses (mid January)

- [ ] GPU, T gate sampling, large noiseless circuits, several GPUs, Metal and HIP, timings against other GPU simulators
- [ ] Small missing features, examples in the documentation checked

## Free to take

- [ ] Suite in parts for Intel Macs (part 3)
- [ ] Python 3.13 and 3.14, places where a stop skips the clean-up (part 3), after reading `locks-after-interrupts`
- [ ] Examples and statements in the documentation, checked by running them (part 6)
- [ ] First measurements at d = 5 and 11 (part 2)

## 7. Release (mid to late January)

- [ ] Full grid on all five platforms, run twice, with a number and a reason for every test that can't be won
- [ ] Comparison pages, guide, changelog, shepherd's sdim pin
- [ ] Final review, whole suite and sanitizers on every platform
- [ ] `main`, `upgrades-2.1` and the release only on the owner's word
