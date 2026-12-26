#!/bin/bash
# Run a command inside an instrumented venv with the matching sanitizer runtime preloaded.
# Usage: run.sh <variant> <cmd...>   (cwd: the checkout; python is the venv's)
set -uo pipefail
variant=$1; shift
here=$(cd "$(dirname "$0")" && pwd)
D=${SAN_DIR:-/tmp/sdim-sanitize}
export PATH=$D/$variant/bin:$PATH VIRTUAL_ENV=$D/$variant
# numba's thread count is also sdim's (dem._thread_count): SAN_NUMBA_THREADS=4 runs the samplers' worker
# threads. A caller's NUMBA_NUM_THREADS is deliberately not inherited, so stray environments stay single-threaded.
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=${SAN_NUMBA_THREADS:-1} OPENBLAS_NUM_THREADS=1 SDIM_REQUIRE_NATIVE=1
export PYTHONSAFEPATH=1   # child processes import the installed wheel too, not the source folder
export SDIM_TEST_SECONDS=${SDIM_TEST_SECONDS:-0}   # no limit for a test, which is slow here; suite.sh has one for a file
export PYTHONMALLOC=malloc   # route CPython's small objects through ASan/TSan's allocator too
case $variant in
  asan)
    export LD_PRELOAD="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libubsan.so)"
    # SAN_HALT=0 goes on after a report. SAN_LOG=prefix writes reports to <prefix>.<pid> in place of
    # stderr, which pytest captures and shows for failed tests only.
    # allocator_may_return_null: a test that asks numpy for more memory than there is expects MemoryError.
    log=${SAN_LOG:+:log_path=$SAN_LOG}
    # At the AVX-512 level GCC 13.3 makes aligned 64-byte stores to frames that ASan's fake stack puts 32 bytes
    # off, so the check for use of a returned frame is off there and stays on in a run at a narrower level.
    stack=
    if [ "${SDIM_NATIVE_ISA:-avx512}" = avx512 ] && grep -qw avx512f /proc/cpuinfo 2>/dev/null; then
      stack=:detect_stack_use_after_return=0
    fi
    export ASAN_OPTIONS=${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=${SAN_HALT:-1}:abort_on_error=0:symbolize=1:detect_odr_violation=0:allocator_may_return_null=1$stack$log}
    export UBSAN_OPTIONS=${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=${SAN_HALT:-1}$log} ;;
  tsan)
    export LD_PRELOAD="$(gcc -print-file-name=libtsan.so)"
    export TSAN_OPTIONS=${TSAN_OPTIONS:-halt_on_error=0:second_deadlock_stack=1:history_size=4:suppressions=$here/tsan.supp:log_path=$D/logs/tsan/tsan} ;;
esac
exec nice -n 19 "$@"
