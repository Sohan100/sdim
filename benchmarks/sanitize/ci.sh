#!/bin/bash
# The weekly sanitizer job (.github/workflows/sanitize.yml), also run by hand: build sdim._native
# with ASan and UBSan, show that errors are reported here, run the test files
# and then the fuzzers against SDIM_NO_NATIVE=1. Every step runs, and the exit status is 1 when
# one of them failed.
# Usage: SAN_REQ=requirements.txt [SAN_DIR=dir] [JOBS=4] [P=4] ci.sh
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$here/../.." && pwd)
export SAN_DIR=${SAN_DIR:-/tmp/sdim-sanitize}
P=${P:-4}
failed=()

"$here/build.sh" asan "$src" || exit 1

echo "== canary"
san=address,undefined,pointer-overflow,alignment,float-cast-overflow
mkdir -p "$SAN_DIR/canary"
g++ -g -O1 -shared -fPIC -D_GLIBCXX_SANITIZE_VECTOR -fsanitize=$san -fsanitize-recover=$san "$here/canary/canary.cpp" -o "$SAN_DIR/canary/asan.so" || exit 1
for f in heap_oob signed_overflow misaligned pointer_wrap vector_capacity; do
  # UBSan's own check of the load would stop the process before ASan sees the overflow.
  halt=1; [ $f = heap_oob ] && halt=0
  out=$(SAN_HALT=$halt "$here/run.sh" asan python -P "$here/canary/run.py" "$SAN_DIR/canary/asan.so" $f 2>&1)
  case $f in
    heap_oob) want='ERROR: AddressSanitizer: heap-buffer-overflow' ;;
    vector_capacity) want='ERROR: AddressSanitizer: container-overflow' ;;
    *) want='runtime error:' ;;
  esac
  if grep -q "$want" <<< "$out"; then echo "reported: $f"; else echo "NOT reported: $f"; failed+=("canary $f"); fi
done

echo "== test files"
cd "$src"
# Every test file of sdim and shepherd, so that a new file cannot be missed. Left out, by name:
#   tests/test_dem_sampler.py             holds no tests.
#   shepherd/tests/test_benchmarks.py     limits the address space (RLIMIT_AS), under which ASan cannot
#                                         map its shadow memory.
left_out="tests/test_dem_sampler.py shepherd/tests/test_benchmarks.py"
for f in tests/test_*.py shepherd/tests/test_*.py; do
  case " $left_out " in *" $f "*) continue ;; esac
  case $f in shepherd/*) echo "shepherd ${f#shepherd/}" ;; *) echo "sdim $f" ;; esac
done > "$SAN_DIR/ci.list"
# Tests left out of this job only, by name. The normal test jobs run all of them. Each one fails under
# ASan because of ASan itself, not because of a report.
left_tests=(
  # ASan's redzones and quarantine count as resident memory.
  tests/test_dem_postselect.py::test_peak_memory_stays_at_one_call_of_rows
  # The same, over results that the test keeps.
  tests/test_dem_sparse.py::test_output_memory_follows_the_nonzero_count
  # ASan's operator new stops the process under RLIMIT_AS, where a release build raises MemoryError.
  tests/test_lift_kernels.py::test_a_failing_allocation_is_a_memory_error_and_writes_nothing
  # ASan cannot map its shadow memory under an RLIMIT_AS of 3 GiB.
  tests/test_correlated_matching.py::test_a_large_shot_takes_little_memory
  # ASan cannot map memory under the RLIMIT_AS that the test sets.
  tests/test_native_dem_file.py::test_too_little_memory_is_a_memory_error
  # ASan's operator new stops the process under RLIMIT_AS.
  tests/test_native_dem_text.py::test_too_little_memory_raises_memory_error
  # ASan cannot map memory under the RLIMIT_AS that the test sets.
  tests/test_threads_in_one_run.py::test_no_memory
  # The test sets LD_PRELOAD to its own allocator, which puts ASan's library out of first place.
  tests/test_folded_limits.py::test_later_shots_after_a_memory_error
  tests/test_folded_limits.py::test_later_shots_after_pymatching_ran_out_of_memory
  # ASan cannot map memory under the RLIMIT_AS that the test sets.
  tests/test_one_pass_edges.py::test_too_little_memory_is_a_memory_error
  tests/test_one_pass_edges.py::test_a_decoder_still_works_after_too_little_memory
  # The test sets LD_PRELOAD to its own allocator, which puts ASan's library out of first place.
  tests/test_one_pass_edges.py::test_every_failing_request_of_a_shot_leaves_the_tables_usable
  # ASan's redzones and quarantine count as resident memory.
  tests/test_joined_states.py::test_a_state_that_is_too_large_is_refused_before_it_is_made
  # ASan cannot map memory under the RLIMIT_AS that the test sets.
  tests/test_magic_small_calls.py::test_a_compile_without_memory_raises_and_the_next_one_is_right
  # It runs test_dem_sparse.py again in a process of its own, with the resident memory test above.
  tests/test_chain_streams.py::test_file_passes_on_the_chain_streams[test_dem_sparse.py]
  # nanobind does not check an allocation in nb_method_descr_get and nb_func_error_overload, so a child that runs out
  # of memory there crashes and leaves a report. These run only with a Python that has _testcapi.
  'tests/test_locks.py::test_a_dem_sampler_gives_its_lock_back_without_memory[one-events-1]'
  'tests/test_locks.py::test_a_dem_sampler_gives_its_lock_back_without_memory[one-events-12]'
  'tests/test_locks.py::test_a_dem_sampler_gives_its_lock_back_without_memory[few-events-1]'
  'tests/test_locks.py::test_a_dem_sampler_gives_its_lock_back_without_memory[few-events-12]'
  'tests/test_locks.py::test_a_dem_sampler_gives_its_lock_back_without_memory[blocks-events-1]'
  'tests/test_locks.py::test_a_dem_sampler_gives_its_lock_back_without_memory[blocks-events-12]'
  'tests/test_locks.py::test_a_dem_sampler_gives_its_lock_back_without_memory[sparse-events-1]'
  'tests/test_locks.py::test_a_dem_sampler_gives_its_lock_back_without_memory[sparse-events-12]'
  tests/test_magic_small_calls.py::test_a_call_without_memory_leaves_the_stream
  # ASan's allocator stops the process under the RLIMIT_AS that the test sets.
  tests/test_io_review.py::test_cli_reports_a_batch_that_does_not_fit_in_memory
  # It wants 20 signals to land in 30 s of calls, and under ASan the calls are too slow for that.
  tests/test_workers.py::test_interrupted_calls_of_a_sampler_that_keeps_a_block
  # It bounds a wait by 5 s, and under ASan the calls are too slow for that.
  tests/test_workers.py::test_signals_faster_than_the_clock_do_not_hold_the_last_wait
)
deselect=()
for t in "${left_tests[@]}"; do deselect+=(--deselect "$t"); done
left_message="NOT RUN under ASan: ${#left_tests[@]} test functions or cases and the files $left_out (see ci.sh)"
echo "$left_message"
SAN_HALT=0 LIST=$SAN_DIR/ci.list LOG_TAG=ci "$here/suite.sh" asan "$P" "${deselect[@]}"
L=$SAN_DIR/logs/ci
# rc 5: the whole file was skipped or deselected.
awk -F'\t' '$3 != 0 && $3 != 5 {print $2}' "$L/summary.tsv" | while read -r f; do
  echo "---- $f"; tail -40 "$L"/*__"$(basename "$f" .py)".log
done
[ "$(wc -l < "$L/summary.tsv")" -eq "$(wc -l < "$SAN_DIR/ci.list")" ] &&
  ! awk -F'\t' '$3 != 0 && $3 != 5' "$L/summary.tsv" | grep -q . || failed+=("test files")
if grep -lE "ERROR: AddressSanitizer|runtime error:" "$L"/report__* "$L"/*.log 2>/dev/null; then
  cat "$L"/report__* 2>/dev/null | head -200
  failed+=("sanitizer report in the test files")
fi

# run.sh turns the check for use of a returned frame off at the AVX-512 level, so where the CPU has that level
# the files that name an instruction set or a backend run a second time at AVX2 with the check on.
if grep -qw avx512f /proc/cpuinfo 2>/dev/null; then
  echo "== test files at AVX2"
  # These call the AVX-512 kernel of record_rows.cpp by name, which aborts under the check (see run.sh). They
  # ran above with the check off.
  avx512_by_name='tests/test_(form_shots|measurement_records|native_frame_kernel)\.py'
  grep -E 'native_supported_isas|BACKENDS|SDIM_NATIVE_ISA|_supported_isas' tests/test_*.py -l |
    grep -vxE "$avx512_by_name" | sed 's/^/sdim /' > "$SAN_DIR/avx2.list"
  SDIM_NATIVE_ISA=avx2 SAN_HALT=0 LIST=$SAN_DIR/avx2.list LOG_TAG=avx2 "$here/suite.sh" asan "$P" "${deselect[@]}"
  A=$SAN_DIR/logs/avx2
  [ "$(wc -l < "$A/summary.tsv")" -eq "$(wc -l < "$SAN_DIR/avx2.list")" ] &&
    ! awk -F'\t' '$3 != 0 && $3 != 5' "$A/summary.tsv" | grep -q . || failed+=("test files at AVX2")
  if grep -lE "ERROR: AddressSanitizer|runtime error:" "$A"/report__* "$A"/*.log 2>/dev/null; then
    failed+=("sanitizer report in the test files at AVX2")
  fi
fi

echo "== fuzzers"
# Fixed seeds, so that a failure repeats. Each job takes at most a few minutes on four cores.
# The hostile mode of fuzz_b17 builds states with huge sizes, and a few hundred cases run out of
# memory with either backend, so it gets the 3 cases per seed that fuzz_b17.sh gives it. Its bounds
# mode is left out: it asks for sizes that no allocator can give, and ASan's operator new stops the
# process there where a release build raises bad_alloc.
JOBS=${FUZZ_JOBS:-"fuzz_native:1500:5 fuzz_b11:all:400:1 fuzz_b17:dem:300:1 fuzz_b17:decode:150:1 fuzz_b17:hostile:3:1 \
fuzz_b17:reent:150:1 fuzz_new:text:400:1 \
fuzz_new:model:1500:1 fuzz_new:magic:1500:1 fuzz_new:sparse:1500:1 fuzz_new:frame:600:1"} P=$P "$here/fuzz_diff.sh" ||
  failed+=("fuzzers")

if [ ${#failed[@]} -ne 0 ]; then
  printf 'FAILED: %s\n' "${failed[@]}"
  exit 1
fi
echo "$left_message"
echo "passed"
