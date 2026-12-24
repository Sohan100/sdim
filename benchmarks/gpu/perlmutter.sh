#!/bin/bash
# Compares sdim on a GPU of Perlmutter with sdim on the CPU, byte for byte, and times both. On a login node, from anywhere:
#
#     bash benchmarks/gpu/perlmutter.sh ACCOUNT [QOS [MINUTES]]
#
# ACCOUNT is the project that pays for one GPU node. NERSC's pages write the accounts for GPU nodes with _g at the end. QOS is
# interactive by default, and debug works too. The program starts no timing after MINUTES, 12 by default, and the node is
# asked for 10 minutes more than that.
#
# The script builds the commit that is checked out in an environment of its own, waits for the node, and leaves one text file
# whose path it prints at the end, also after a failure. The file has no paths and no names of the user, the account or the
# machine. A second run of the same commit uses the same build. SDIM_GPU_DIR is the directory for everything that this
# writes, $SCRATCH/sdim-gpu by default.
set -euo pipefail

why=""
fail() { why="perlmutter.sh: $*"; echo "$why" >&2; exit 1; }

[ $# -ge 1 ] && [ $# -le 3 ] && [ "${1#-}" = "$1" ] && [ -n "$1" ] \
    || fail "usage: bash $0 ACCOUNT [QOS [MINUTES]], with the account for GPU nodes, often one that ends with _g"
account=$1 qos=${2:-interactive} minutes=${3:-12}
[[ "$minutes" =~ ^[1-9][0-9]{0,2}$ ]] || fail "MINUTES is a whole number"
# With the 10 minutes on top, the limits of NERSC are 30 minutes for debug and 4 hours for interactive.
[ "$qos" != debug ] || [ "$minutes" -le 20 ] || fail "debug takes at most 20 MINUTES"
[ "$qos" != interactive ] || [ "$minutes" -le 230 ] || fail "interactive takes at most 230 MINUTES"
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
commit=$(git -C "$repo" rev-parse --short=12 HEAD) || fail "$repo is not a git checkout"
[ -z "$(git -C "$repo" status --porcelain --untracked-files=no)" ] || fail "commit or undo the changes in $repo first"
[ -n "${SDIM_GPU_DIR:-${SCRATCH:-}}" ] || fail "set SDIM_GPU_DIR to a directory with 2 GB of room"
command -v salloc > /dev/null || fail "no salloc here. Run this on a login node of Perlmutter."
base=${SDIM_GPU_DIR:-$SCRATCH/sdim-gpu}
build=$base/$commit

find_python() {
    local name
    for name in python3.13 python3.12 python3.11 python3.14 python3; do
        if "$name" -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 11))' 2> /dev/null; then
            command -v "$name"
            return
        fi
    done
    return 1
}
if ! python=$(find_python); then
    # The module function is not ours, and it may read variables that are not set.
    set +eu
    module load python
    set -eu
    python=$(find_python) || fail "no Python 3.11 or newer"
fi
unset PYTHONPATH PYTHONHOME
mkdir -p "$build" "$base/tmp"
base=$(cd "$base" && pwd) build=$base/$commit
export PIP_CACHE_DIR=$base/pip CUDA_CACHE_PATH=$base/cuda TMPDIR=$base/tmp SDIM_GPU_ACCOUNT=$account

# From here on every end of the script, also by Ctrl+C, closes the file with the reason.
result=$base/result-$commit-$(date -u +%Y%m%d-%H%M%S).txt
logs=()
finish() {
    local status=$?
    trap - EXIT
    "$python" "$repo/benchmarks/gpu/report.py" "$result" "$status" "$why" ${logs[@]+"${logs[@]}"} > /dev/null || true
    echo
    echo "Exit status $status. The result is in $result"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
echo "Comparison of sdim on a GPU and on the CPU, commit $commit, $minutes minutes, qos $qos" > "$result"

# Whether the environment works here, and with it the driver of the login node's own GPU if that one is free.
works() {
    local status=0
    timeout --foreground -k 10 300 "$build/env/bin/python" "$build/source/benchmarks/gpu/compare.py" --check \
        > "$build/check.log" 2>&1 || status=$?
    # The GPU of a login node can be busy, which says nothing about the build.
    [ "$status" != 124 ] && [ "$status" != 137 ] || { echo "No check of the kernels here: no answer in 300 s" >> "$build/check.log"; status=0; }
    return "$status"
}

if [ ! -e "$build/done" ] || ! works; then
    # CMake would take the old c++ of the system or the wrapper CC, and sdim needs C++20.
    cxx=${CXX:-$(command -v g++)} || fail "no g++. Load PrgEnv-gnu or set CXX."
    echo 'int main() { return 0; }' | "$cxx" -std=c++20 -x c++ -fsyntax-only - || fail "$cxx has no C++20. Load PrgEnv-gnu or set CXX."
    echo "Building commit $commit in $build. The largest file takes several minutes."
    rm -rf "$build/env" "$build/source" "$build/done"
    mkdir "$build/source"
    git -C "$repo" archive "$commit" | tar -x -C "$build/source"
    logs=("$build/build.log")
    "$python" -m venv "$build/env"
    CXX=$cxx CMAKE_BUILD_PARALLEL_LEVEL=8 SDIM_REQUIRE_NATIVE=1 \
        "$build/env/bin/python" -m pip install --disable-pip-version-check "$build/source" > "$build/build.log" 2>&1 \
        || { tail -n 30 "$build/build.log" >&2; fail "the build failed"; }
    logs=("$build/check.log")
    works || { cat "$build/check.log" >&2; fail "sdim does not work on this login node, so no GPU node was asked for"; }
    touch "$build/done"
fi
cat "$build/check.log"

echo "Waiting for a GPU node. Slurm gives up after about 6 minutes without one, which costs nothing. Then run this again."
logs=("$build/check.log" "$build/slurm.log")
{
    salloc --account "$account" --qos "$qos" --constraint gpu --nodes 1 --gpus 4 --time "$((minutes + 10))" \
        srun --nodes 1 --ntasks 1 --cpus-per-task 128 --cpu-bind none --gpus 4 \
        "$build/env/bin/python" "$build/source/benchmarks/gpu/compare.py" --commit "$commit" --minutes "$minutes" --out "$result" \
        2>&1 >&3 | tee -i "$build/slurm.log" >&2
} 3>&1
