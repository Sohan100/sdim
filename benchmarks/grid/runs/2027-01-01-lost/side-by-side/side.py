"""A few cells on the core given by taskset; prints one JSON line of medians. side.py ROUNDS"""
import json, os, statistics, sys
from pathlib import Path
GRID = Path('/root/work/grid/benchmarks/grid')
sys.path.insert(0, str(GRID)); sys.path.append(str(GRID.parent / 'compare'))
import run
from cells import CIRCUITS
CELLS = [('warm', 'rot-d11', 'frame_sample', 1024, 'default'), ('warm', 'rot-d11', 'dem', None, None),
         ('warm', 'rot-d21', 'dem_sample', 65536, 'packed'), ('warm', 'rot-d5', 'measure_sample', 1024, 'default'),
         ('first', 'rot-d11', 'frame_first', 65536, 'packed'), ('first', 'rot-d21', 'build', None, None),
         ('first', 'rot-d11', 'dem_first', 1024, 'packed'), ('first', 'rot-d21', 'dem', None, None)]
found = run.tools(); meta = {}; res = {}
for mode, c, s, b, o in CELLS:
    for tool in ('sdim', 'stim'):
        p, m = found[tool]
        job = {'spec': CIRCUITS[c]['spec'], 'mode': mode, 'repeats': 5, 'seed': 12345, 'threads': 1, 'max_gb': 2.0,
               'repo': '/root/work/sdim-base', 'one_shot_calls': 20000, 'rep_limit': 60.0, 'cell_limit': 300.0, 'cells': [(s, b, o)]}
        values = []
        for _ in range(1 if mode == 'warm' else 7):
            r = run.run_worker(run.python_of(m, {}), p, job, 300, metadata=meta)[0][0]
            assert r['status'] == 'ok', r
            values += r['values']
        res[f'{mode} {c} {s} {tool}'] = statistics.median(values)
print(json.dumps(res))
