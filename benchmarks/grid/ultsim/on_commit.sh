#!/bin/sh
# Checks and times the Pauli string, generator and large one-shot cells on one commit of sdim.
#
#     sh on_commit.sh COMMIT FOLDER
#
# FOLDER is outside the checkout and holds ultsim/ (the source, README.md has the commit), venv
# (its environment) and venv-stim (Stim only). COMMIT is built in FOLDER/COMMIT. Two columns time
# it: sdim (its Program), sdim-symbols (Pauli strings through the circuit) and, on commits that have
# sdim._pauli_direct, sdim-direct and sdim-direct-signs (see README.md). Nothing else should run on the machine meanwhile. The tables end up in FOLDER/COMMIT/tables.md.
set -e
commit=$1
folder=$(cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
out=$folder/$commit
[ -d "$out/source" ] || git -C "$here" worktree add --detach "$out/source" "$commit"
if [ ! -x "$out/venv/bin/python" ]; then
    python3 -m venv "$out/venv"
    "$out/venv/bin/pip" install -q -e "$out/source" stim==1.16.0
fi
run() {
    "$out/venv/bin/python" "$here/run.py" --python "sdim=$out/venv/bin/python" \
        --python "sdim-symbols=$out/venv/bin/python" --python "stim=$folder/venv-stim/bin/python" \
        --python "sdim-direct=$out/venv/bin/python" --python "sdim-direct-signs=$out/venv/bin/python" \
        --python "ultsim=$folder/venv/bin/python" --ultsim "$folder/ultsim" --work "$out/work" \
        --cells 'generators-*,pauli-*,measure-3000:oneshot,scrambled-3000:oneshot' "$@"
}
run --check --out "$out/checks.jsonl"
run --checks "$out/checks.jsonl" --out "$out/times.jsonl"
"$out/venv/bin/python" "$here/report.py" "$out/times.jsonl" > "$out/tables.md"
