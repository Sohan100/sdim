#!/bin/bash
# Run differential fuzzers natively under ASan and UBSan and with SDIM_NO_NATIVE=1, and compare.
# Usage: [P=4] [JOBS="script:arg:arg... ..."] fuzz_diff.sh
# A job is a fuzzer of this folder, without .py, and its arguments, joined by colons.
# Needs SAN_DIR with the asan venv made by build.sh. SDIM_NATIVE_ISA applies to the native run.
# Outputs go to $SAN_DIR/fuzz_diff (FUZZ_OUT=dir to change it). Exit status 1 when a run fails or
# does not finish, the outputs differ, or a sanitizer reports.
set -u
here=$(cd "$(dirname "$0")" && pwd)
SAN_DIR=${SAN_DIR:-/tmp/sdim-sanitize}
out=${FUZZ_OUT:-$SAN_DIR/fuzz_diff}
rm -rf "$out"; mkdir -p "$out"
JOBS=${JOBS:-"fuzz_new:text:100:1 fuzz_new:model:200:1 fuzz_new:magic:200:1 fuzz_new:sparse:200:1 fuzz_new:frame:100:1"}

run() {
  IFS=: read -r -a job <<< "$1"
  script=$here/${job[0]}.py
  args=("${job[@]:1}")
  name=${1//:/-}
  start=$(date +%s)
  SDIM_NO_NATIVE=1 NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    "$SAN_DIR/asan/bin/python" -P "$script" "${args[@]}" > "$out/$name.pure" 2> "$out/$name.pure.err"
  pure=$?
  SAN_LOG=$out/report-$name "$here/run.sh" asan python -P "$script" "${args[@]}" \
    > "$out/$name.native" 2> "$out/$name.native.err"
  native=$?
  differ=$(diff "$out/$name.pure" "$out/$name.native" | grep -c '^[<>]')
  reports=$(cat "$out"/report-"$name".* 2>/dev/null | grep -cE 'ERROR: AddressSanitizer|runtime error:')
  printf '%s\tpure=%s\tnative=%s\tlines=%s\tdiffer=%s\treports=%s\t%ss\n' "$1" "$pure" "$native" \
    "$(wc -l < "$out/$name.native")" "$differ" "$reports" "$(( $(date +%s) - start ))" >> "$out/runs.tsv"
}
export -f run
export here out SAN_DIR

for j in $JOBS; do echo "$j"; done | xargs -P "${P:-4}" -L 1 bash -c 'run "$0"'
sort "$out/runs.tsv"
# The files of a failed job do not outlive a CI runner, so print what says why it failed.
grep -vP '\tpure=0\tnative=0\tlines=[1-9]\d*\tdiffer=0\treports=0\t' "$out/runs.tsv" | cut -f1 | while read -r j; do
  name=${j//:/-}
  echo "---- $j"
  cat "$out"/report-"$name".* 2>/dev/null | head -60
  diff "$out/$name.pure" "$out/$name.native" | head -10 | cut -c1-300
  tail -n 5 "$out/$name.pure.err" "$out/$name.native.err" | cut -c1-300
done
[ "$(wc -l < "$out/runs.tsv")" -eq "$(echo $JOBS | wc -w)" ] &&
  ! grep -qvP '\tpure=0\tnative=0\tlines=[1-9]\d*\tdiffer=0\treports=0\t' "$out/runs.tsv"
