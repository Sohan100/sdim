"""
Runs the work list through the grid's own workers, one file per (mode, step, circuit).

    taskset -c CORE python driver.py OUTDIR [--asis]

A file that ends in a "done" line is skipped, so a stopped run goes on where it was. Several drivers
on different cores share the pieces through lock files. --asis is the second memory pass: Stim only,
mode first, without NumPy preloaded in its process.
"""
import fcntl, json, os, sys, time
from pathlib import Path

GRID = Path(os.environ.get('GRID_DIR', '/root/work/grid/benchmarks/grid'))
sys.path.insert(0, str(GRID))
sys.path.append(str(GRID.parent / 'compare'))
import run  # noqa: E402
from cells import CIRCUITS, cells  # noqa: E402

REPO = os.environ.get('GRID_REPO', '/root/work/sdim-base')
# measure_first before the remaining measure_sample pieces, whose first calls do not compare equal work.
STEP_ORDER = ['loop_dem', 'frame_sample', 'dem_setup', 'frame_setup', 'dem_first', 'frame_first', 'measure_first',
              'decode', 'one_shot', 'one_shot_again', 'dem_sample', 'read', 'build', 'script', 'dem',
              'decoder_setup', 'measure_sample']
MEASURE = ('measure_sample', 'measure_first', 'one_shot', 'one_shot_again')
LARGE = ('rot-d21', 'rot-d5-r1000', 'rot-d3-r5000')


def pieces(asis):
    work = json.load(open(os.environ.get('WORKLIST', '/root/work/run/worklist.json')))
    out = {}
    for e in work:
        c, step, output, mode = e['circuit'], e['step'], e['output'] or None, e['runmode']
        batch = int(e['batch']) if e['batch'] else None
        rivals = set(e['rivals'])
        if asis:
            if mode != 'first' or 'stim' not in rivals or step == 'script':
                continue
            tools = {'stim'}
        else:
            tools = {'sdim'} | rivals
            if step in MEASURE and CIRCUITS[c]['spec'].get('d', 2) == 2:
                tools.add('sdim_measured')
        mine = out.setdefault((mode, step, c), {})
        mine.setdefault((step, batch, output), set()).update(tools)
        # The default output of sdim is held against the rival's fastest form, so time its packed rows too.
        if not asis and output == 'default' and CIRCUITS[c]['spec'].get('d', 2) == 2:
            if (c, step, batch, 'packed') in {(n, s, b, o) for n, s, b, o in cells([c], steps=[step], batches=[batch] if batch else None)}:
                mine.setdefault((step, batch, 'packed'), set()).update(rivals)
    return sorted(out.items(), key=lambda kv: (STEP_ORDER.index(kv[0][1]), kv[0][0] != 'warm', kv[0][2] in LARGE, kv[0][2]))


def run_piece(key, todo, path, found, given):
    mode, step, circuit = key
    order_of = [c[1:] for c in cells([circuit], steps=[step], batches=sorted({b for _, b, _ in todo if b}) or None)]
    ordered = sorted(todo, key=lambda c: order_of.index(c) if c in order_of else len(order_of))
    names = [n for n in found if any(n in t for t in todo.values())]
    job = {'spec': CIRCUITS[circuit]['spec'], 'mode': mode, 'repeats': 5, 'seed': 12345, 'threads': 1,
           'max_gb': 2.0, 'repo': REPO, 'one_shot_calls': 20000, 'rep_limit': 60.0, 'cell_limit': 300.0}
    metadata, hellos = {}, set()
    with open(path, 'w') as out:
        def write(o):
            out.write(json.dumps(o) + '\n')
            out.flush()

        write({'event': 'header', 'protocol': run.PROTOCOL, 'machine': run.machine(), 'mode': mode,
               'argv': ['driver', mode, step, circuit], 'cpus': sorted(os.sched_getaffinity(0)),
               'no_numpy': bool(os.environ.get('GRID_NO_NUMPY')), 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})

        def store(name, order, records, hello):
            if hello and name not in hellos:
                hellos.add(name)
                write({'event': 'versions', 'tool': name, 'python': hello.get('python'), 'versions': hello.get('versions')})
            for r in records:
                r.pop('event', None)
                write({'event': 'cell', 'tool': name, 'circuit': circuit, 'order': order, 'threads': 1, 'mode': mode, **r})

        def worker(name, cs):
            p, module = found[name]
            return run.run_worker(run.python_of(module, given), p, {**job, 'cells': cs}, 300.0, metadata=metadata)

        for order in range(2):
            if mode == 'warm':
                for name in run.run_order(names, order):
                    store(name, order, *worker(name, [c for c in ordered if name in todo[c]]))
                continue
            for cell in ordered:
                mine = [n for n in names if n in todo[cell]]
                values = {n: {'values': [], 'peaks': [], 'added': []} for n in mine}
                last, hello_of = {}, {}
                for _ in range(5):
                    for name in run.run_order(mine, order):
                        if name in last and last[name]['status'] != 'ok':
                            continue
                        records, hello = worker(name, [cell])
                        last[name], hello_of[name] = records[0], hello
                        for field, sofar in values[name].items():
                            sofar += records[0].get(field, [])
                for name, record in last.items():
                    if record['status'] == 'ok':
                        record.update({k: v for k, v in values[name].items() if v})
                    store(name, order, [record], hello_of[name])
        write({'event': 'done', 'time': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})


def timed(outdir):
    out = set()
    for path in outdir.glob('*.jsonl'):
        lines = path.read_text().splitlines()
        if not lines or '"event": "done"' not in lines[-1]:
            continue
        for line in lines:
            r = json.loads(line)
            if r['event'] == 'cell':
                out.add((r['mode'], r['circuit'], r['step'], r['batch'], r['output'], r['tool']))
    return out


def main():
    outdir = Path(sys.argv[1])
    asis = '--asis' in sys.argv
    outdir.mkdir(parents=True, exist_ok=True)
    found = run.tools()
    given = {}
    locks = outdir / '.locks'
    locks.mkdir(exist_ok=True)
    held = []
    todo_list = pieces(asis)
    for i, (key, todo) in enumerate(todo_list):
        name = os.environ.get('PREFIX', '') + '-'.join(key)
        path = outdir / (name + '.jsonl')
        lock = open(locks / name, 'w')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            continue
        if path.exists() and '"event": "done"' in path.read_text()[-200:]:
            continue
        # Cells that a complete file already holds with every tool they need are not timed again.
        have = timed(outdir)
        todo = {c: tools for c, tools in todo.items()
                if not all((key[0], key[2]) + c + (n,) in have for n in tools)}
        if not todo:
            continue
        t = time.time()
        run_piece(key, todo, path, found, given)
        held.append(lock)
        print(f'{i + 1}/{len(todo_list)} {name} {time.time() - t:.0f} s', flush=True)
    print('finished', flush=True)


if __name__ == '__main__':
    main()
