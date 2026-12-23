#!/bin/bash
# The weekly sanitizer job (.github/workflows/sanitize.yml), also run by hand: build sdim._native
# with ASan and UBSan, show that errors are reported here, run the test files of the native code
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
files=$(ls tests/test_native*.py tests/test_frame*.py tests/test_magic*.py tests/test_dem*.py tests/test_xdem*.py \
  tests/test_poisson*.py tests/test_model_store.py tests/test_circuit_store.py tests/test_circuit_bulk.py \
  tests/test_circuit_io.py tests/test_stim_io.py tests/test_tableau*.py tests/test_event_sampler.py)
# test_dem_sampler.py holds no tests. test_matching_edges.py of shepherd is left out because it
# takes about 27 minutes under ASan on four cores, and the job is meant to fit in about an hour.
{ for f in $files; do [ "$f" = tests/test_dem_sampler.py ] || echo "sdim $f"; done
  for f in shepherd/tests/test_match*.py; do
    [ "$f" = shepherd/tests/test_matching_edges.py ] || echo "shepherd ${f#shepherd/}"
  done
} > "$SAN_DIR/ci.list"
# The deselected test measures resident memory, which ASan's redzones and quarantine inflate.
SAN_HALT=0 LIST=$SAN_DIR/ci.list LOG_TAG=ci "$here/suite.sh" asan "$P" \
  --deselect tests/test_dem_postselect.py::test_peak_memory_stays_at_one_call_of_rows
L=$SAN_DIR/logs/ci
# rc 5: the whole file was skipped or deselected.
awk -F'\t' '$3 != 0 && $3 != 5 {print $2}' "$L/summary.tsv" | while read -r f; do
  echo "---- $f"; tail -40 "$L"/*__"$(basename "$f" .py)".log
done
[ "$(wc -l < "$L/summary.tsv")" -eq "$(wc -l < "$SAN_DIR/ci.list")" ] &&
  ! awk -F'\t' '$3 != 0' "$L/summary.tsv" | grep -q . || failed+=("test files")
if grep -lE "ERROR: AddressSanitizer|runtime error:" "$L"/report__* "$L"/*.log 2>/dev/null; then
  cat "$L"/report__* 2>/dev/null | head -200
  failed+=("sanitizer report in the test files")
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
echo "passed"
