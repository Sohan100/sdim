#!/bin/bash
# Compares sdim on a GPU of Perlmutter with sdim on the CPU, byte for byte, and times both. On a login node, from anywhere:
#
#     bash benchmarks/gpu/perlmutter.sh ACCOUNT [QOS [MINUTES]]
#
# ACCOUNT is the project that pays for one GPU node. QOS is interactive by default, and debug works too. The program starts no
# timing after MINUTES, 12 by default, and the node is asked for 10 minutes more than that.
#
# The script builds the commit that is checked out in an environment of its own, waits for the node, and leaves one text file
# whose path it prints at the end. The file has no paths and no names of the user, the account or the machine. A second run
# of the same commit uses the same build. SDIM_GPU_DIR is the directory for the build and the results, $SCRATCH/sdim-gpu by
# default.
set -euo pipefail

fail() { echo "perlmutter.sh: $*" >&2; exit 1; }

[ $# -ge 1 ] && [ $# -le 3 ] && [ "${1#-}" = "$1" ] || fail "usage: bash $0 ACCOUNT [QOS [MINUTES]]"
account=$1 qos=${2:-interactive} minutes=${3:-12}
[[ "$minutes" =~ ^[1-9][0-9]{0,2}$ ]] || fail "MINUTES is a whole number"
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

if [ ! -e "$build/done" ]; then
    if ! python=$(find_python); then
        module load python || fail "no module named python"
        python=$(find_python) || fail "no Python 3.11 or newer"
    fi
    # CMake would take the old c++ of the system or the wrapper CC, and sdim needs C++20.
    cxx=${CXX:-$(command -v g++)} || fail "no g++. Load PrgEnv-gnu or set CXX."
    echo 'int main() { return 0; }' | "$cxx" -std=c++20 -x c++ -fsyntax-only - || fail "$cxx has no C++20. Load PrgEnv-gnu or set CXX."
    echo "Building commit $commit in $build. The largest file takes several minutes."
    mkdir -p "$build"
    rm -rf "$build/env" "$build/source"
    mkdir "$build/source"
    git -C "$repo" archive "$commit" | tar -x -C "$build/source"
    unset PYTHONPATH PYTHONHOME
    "$python" -m venv "$build/env"
    CXX=$cxx CMAKE_BUILD_PARALLEL_LEVEL=8 SDIM_REQUIRE_NATIVE=1 \
        "$build/env/bin/python" -m pip install --disable-pip-version-check "$build/source" > "$build/build.log" 2>&1 \
        || { tail -n 30 "$build/build.log" >&2; fail "the build failed, see $build/build.log"; }
    touch "$build/done"
fi

unset PYTHONPATH PYTHONHOME
result=$base/result-$commit-$(date -u +%Y%m%d-%H%M%S).txt
echo "Waiting for a GPU node."
# The file holds every finished part, also if Slurm ends the job.
status=0
salloc --account "$account" --qos "$qos" --constraint gpu --nodes 1 --gpus 4 --time "$((minutes + 10))" \
    srun --nodes 1 --ntasks 1 --cpus-per-task 128 --cpu-bind none --gpus 4 \
    "$build/env/bin/python" -P "$build/source/benchmarks/gpu/compare.py" --commit "$commit" --minutes "$minutes" --out "$result" || status=$?
[ -s "$result" ] || fail "no result. Slurm's message is above."
echo
echo "The result is in $result"
exit "$status"
