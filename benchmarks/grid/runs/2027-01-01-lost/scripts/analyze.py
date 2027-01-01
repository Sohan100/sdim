"""Reads the raw files of a results folder and writes comparisons.csv and the tables. analyze.py DIR [--brief]"""
import collections, csv, glob, json, math, os, statistics, sys
from pathlib import Path
GRID = Path(os.environ.get('GRID_DIR', '/root/work/grid/benchmarks/grid'))
sys.path.insert(0, str(GRID)); sys.path.append(str(GRID.parent / 'compare'))
import wins
from results import load

RUNS = Path(os.environ.get('GRID_RUNS', Path(__file__).resolve().parents[2]))
MEASURE = ('measure_sample', 'measure_first', 'one_shot', 'one_shot_again')
# First calls of these steps: the rival compiles its sampler before the clock, sdim's Program inside it.
UNEQUAL = ('frame_sample', 'measure_sample')
out_dir = Path(sys.argv[1])
V = {'win': 'won', 'tie': 'level', 'loss': 'lost', 'failed': 'no sdim time', 'one order': 'one order'}


def files(pattern):
    return sorted(glob.glob(str(out_dir / pattern)))


def key(circuit, step, batch, output, mode, tool):
    return (circuit, step, str(batch or ''), output or '', mode, tool)


def gmean(a):
    return math.exp(sum(map(math.log, a)) / len(a))


# Old verdicts: the December run, and for measure_first the records of 1 January.
old = {}
for r in csv.DictReader(open(RUNS / '2026-12-29/comparisons.csv')):
    if r['circuit'] != 'circuit' and r['threads'] == '1':
        old['sdim', key(r['circuit'], r['step'], r['batch'], r['output'], r['mode'], r['tool'])] = (
            r['verdict'], float(r['ratio']) if r['ratio'] else None, 'December run')
data_old = load([str(RUNS / '2026-12-29/first.jsonl'), str(RUNS / '2026-12-29/warm.jsonl')])
for r in wins.table(data_old, 'sdim_measured'):
    ratios = [a / b for a, b in zip(r['ours'], r['theirs']) if a and b]
    old['sdim_measured', key(r['circuit'], r['step'], r['batch'], r['output'], r['mode'], r['tool'])] = (
        r['verdict'], gmean(ratios) if ratios else None, 'December run')
for r in csv.DictReader(open(RUNS / '2027-01-01-records/comparisons.csv')):
    if r['step'] == 'measure_first':
        old[r['reference'], key(r['circuit'], r['step'], r['shots'], r['output'], r['mode'], r['rival'])] = (
            r['verdict'], 1 / float(r['rival_over_sdim']), '1 January records')

work = {}
for e in json.load(open(Path(__file__).with_name('worklist.json'))):
    for tool, why in e['rivals'].items():
        work[e['circuit'], e['step'], e['batch'], e['output'], e['runmode'], tool] = why

data = load(files('main/*.jsonl'))
asis = load(files('asis/*.jsonl'))
# A Stim process in which the step itself loaded NumPy has it either way.
asis_cells = {k: c for k, c in asis['cells'].items()}

rows = []
for reference in ('sdim', 'sdim_measured'):
    for r in wins.table(data, reference):
        if r['tool'] not in ('stim', 'xtim', 'pymatching'):
            continue
        if reference == 'sdim_measured' and r['step'] not in MEASURE:
            continue
        k = key(r['circuit'], r['step'], r['batch'], r['output'], r['mode'], r['tool'])
        ratios = [a / b for a, b in zip(r['ours'], r['theirs']) if a and b]
        was = old.get((reference, k), ('', None, ''))
        runmode = 'warm' if r['mode'] == 'warm' else 'first'
        why = work.get((k[0], k[1], k[2], k[3], runmode, k[5]), '')
        numpy = ('NumPy loaded' if r['mode'] == 'memory' and r['tool'] == 'stim' else '')
        rows.append(dict(reference=reference, circuit=k[0], step=k[1], batch=k[2], output=k[3], mode=k[4], tool=k[5],
                         stim_process=numpy, verdict=r['verdict'], ratio=gmean(ratios) if ratios else None,
                         ratio_0=r['ours'][0] / r['theirs'][0] if r['ours'][0] and r['theirs'][0] else None,
                         ratio_1=r['ours'][1] / r['theirs'][1] if r['ours'][1] and r['theirs'][1] else None,
                         sdim_0=r['ours'][0], other_0=r['theirs'][0], sdim_1=r['ours'][1], other_1=r['theirs'][1],
                         unit='MiB' if r['mode'] == 'memory' else ('s/shot' if k[2] else 's/call'),
                         work='unequal' if r['mode'] == 'first' and k[1] in UNEQUAL else 'equal',
                         old_verdict=was[0], old_ratio=was[1], old_source=was[2], why=why))

# Peak memory with Stim as it is: NumPy only where the step itself loads it.
for row in [r for r in rows if r['mode'] == 'memory' and r['tool'] == 'stim']:
    batch = int(row['batch']) if row['batch'] else None
    cells = [asis_cells.get(('stim', row['circuit'], row['step'], batch, row['output'] or None, 'first', o, 1)) for o in (0, 1)]
    if not all(c and c.get('status') == 'ok' and c.get('peaks') for c in cells):
        continue
    theirs = [statistics.median(c['peaks']) for c in cells]
    ours = [row['sdim_0'], row['sdim_1']]
    new = dict(row, stim_process='loads NumPy itself' if any(c.get('numpy_loaded') for c in cells) else 'no NumPy',
               verdict=wins.verdict(ours, theirs), ratio=gmean([a / b for a, b in zip(ours, theirs)]),
               ratio_0=ours[0] / theirs[0], ratio_1=ours[1] / theirs[1], other_0=theirs[0], other_1=theirs[1],
               old_verdict='', old_ratio=None, old_source='')
    rows.append(new)


def count(rs, field):
    c = collections.Counter(r[field] for r in rs)
    s = f"{c['win']} / {c['tie']} / {c['loss']}"
    other = c['failed'] + c['one order']
    return s + (f" (+{other} untimed)" if other else '')


MODES = (('first', 'First calls'), ('warm', 'Repeated calls'), ('memory', 'Peak memory'))


def main_rows(reference='sdim'):
    return [r for r in rows if r['reference'] == reference and r['work'] == 'equal'
            and r['stim_process'] not in ('no NumPy', 'loads NumPy itself')]


def step_table(rs, mode, with_old=True):
    rs = [r for r in rs if r['mode'] == mode]
    keys = sorted({(r['step'], r['tool']) for r in rs},
                  key=lambda k: (-sum(r['verdict'] == 'loss' for r in rs if (r['step'], r['tool']) == k), k))
    lines = ['| Step | Rival | Old won / level / lost | New won / level / lost |', '|---|---|---:|---:|']
    for k in keys:
        mine = [r for r in rs if (r['step'], r['tool']) == k]
        before = [r for r in mine if r['old_verdict']]
        lines.append(f"| {k[0]} | {k[1]} | {count(before, 'old_verdict') if with_old else ''} | {count(mine, 'verdict')} |")
    lines.append(f"| all | | {count([r for r in rs if r['old_verdict']], 'old_verdict')} | {count(rs, 'verdict')} |")
    return '\n'.join(lines)


def fmt(v, unit):
    if unit == 'MiB':
        return f"{v:.1f} MiB"
    if v < 1e-6:
        return f"{v * 1e9:.1f} ns"
    if v < 1e-3:
        return f"{v * 1e6:.3g} us"
    if v < 1:
        return f"{v * 1e3:.3g} ms"
    return f"{v:.3g} s"


def pair(r, side):
    return f"{fmt(r[side + '_0'], r['unit'])} / {fmt(r[side + '_1'], r['unit'])}"


def gap(r):
    """sdim minus the other, per call (all shots of the batch) or MiB, the mean of both orders."""
    d = (r['sdim_0'] - r['other_0'] + r['sdim_1'] - r['other_1']) / 2
    if r['unit'] == 'MiB':
        return f"{d:.1f} MiB"
    d *= int(r['batch']) if r['batch'] else 1
    return f"{d * 1e6:,.3g} us" if d * 1e6 < 100 else f"{d * 1e6:,.0f} us"


def equal_work():
    """One row per comparison with equal work: the measured columns for measurement steps."""
    return [r for r in main_rows('sdim') if r['step'] not in MEASURE] + main_rows('sdim_measured') + \
           [r for r in main_rows('sdim') if r['step'] in MEASURE and (r['circuit'], r['step']) not in
            {(x['circuit'], x['step']) for x in main_rows('sdim_measured')}]


def largest(n, modes=('first', 'warm', 'memory')):
    lost = [r for r in equal_work() if r['verdict'] == 'loss' and r['mode'] in modes]
    return sorted(lost, key=lambda r: -r['ratio'])[:n]


def asis_of(r):
    for x in rows:
        if (x['stim_process'] in ('no NumPy', 'loads NumPy itself') and x['reference'] == r['reference']
                and all(x[f] == r[f] for f in ('circuit', 'step', 'batch', 'output', 'mode', 'tool'))):
            return x


def as_it_is(r):
    if r['mode'] != 'memory' or r['tool'] != 'stim':
        return ''
    x = asis_of(r)
    if x is None:
        return 'not timed'
    note = ', Stim loads NumPy itself' if x['stim_process'] == 'loads NumPy itself' else ''
    return f"{pair(x, 'other')}, ratio {x['ratio']:.2f}{note}"


def default_columns(r):
    """The same comparison with sdim's default columns, for a row that leaves out the RESET columns."""
    if r['reference'] != 'sdim_measured':
        return ''
    for x in rows:
        if (x['reference'] == 'sdim' and x['stim_process'] not in ('no NumPy', 'loads NumPy itself')
                and all(x[f] == r[f] for f in ('circuit', 'step', 'batch', 'output', 'mode', 'tool', 'work'))):
            return f"{pair(x, 'sdim')}, ratio {x['ratio']:.2f}"
    return 'not timed'


def markdown(header, marks, body):
    """A table without the columns that are empty in every row."""
    keep = [i for i in range(len(header)) if i < 5 or not body or any(row[i] for row in body)]
    return '\n'.join('|' + '|'.join(f' {row[i]} ' if row[i] else '  ' for i in keep) + '|' for row in [header] + body).replace(
        '\n', '\n|' + '|'.join(marks[i] for i in keep) + '|\n', 1)


def loss_tables(rs):
    header = ['#', 'Circuit', 'Step', 'Batch', 'Output', 'Kind', 'Rival', 'Ratio', 'Old ratio', 'sdim, both orders',
              'Rival, both orders', 'sdim with RESET columns', 'Stim as it is']
    marks = ['---:', '---', '---', '---:', '---', '---', '---', '---:', '---:', '---:', '---:', '---:', '---']
    body, gaps = [], []
    for i, r in enumerate(rs, 1):
        out = ', '.join(x for x in (r['output'], 'measured columns' if r['reference'] == 'sdim_measured' else '') if x)
        head = [str(i), r['circuit'], r['step'], r['batch'], out, 'repeated' if r['mode'] == 'warm' else r['mode'], r['tool']]
        old_ratio = '' if r['old_ratio'] is None else f"{r['old_ratio']:.2f}"
        body.append(head + [f"{r['ratio']:.2f}", old_ratio, pair(r, 'sdim'), pair(r, 'other'), default_columns(r), as_it_is(r)])
        gaps.append(head + [gap(r)])
    return markdown(header, marks, body), markdown(header[:7] + ['Gap'], marks[:7] + ['---:'], gaps)


def old_all(reference, mode):
    """Every comparison of the old records, timed again or not."""
    out = collections.defaultdict(list)
    for (ref, k), (verdict, _, source) in old.items():
        circuit, step, batch, output, m, tool = k
        if ref != reference or m != mode or tool not in ('stim', 'xtim', 'pymatching'):
            continue
        if ref == 'sdim_measured' and step not in MEASURE:
            continue
        if m == 'first' and step in UNEQUAL:
            continue
        out[step, tool].append({'v': verdict})
    return out


def full_table(mode):
    lines = ['| Step | Rival | Old, all | Old, those timed again | New |', '|---|---|---:|---:|---:|']
    totals = []
    for reference, mark in (('sdim', ''), ('sdim_measured', ', measured columns')):
        everything = old_all(reference, mode)
        rs = [r for r in main_rows(reference) if r['mode'] == mode]
        keys = set(everything) | {(r['step'], r['tool']) for r in rs}
        by = lambda k: [r for r in rs if (r['step'], r['tool']) == k]
        for k in sorted(keys, key=lambda k: (-sum(r['verdict'] == 'loss' for r in by(k)), k)):
            mine = by(k)
            before = [r for r in mine if r['old_verdict']]
            lines.append(f"| {k[0]}{mark} | {k[1]} | {count(everything[k], 'v')} | {count(before, 'old_verdict')} | {count(mine, 'verdict')} |")
        totals.append(f"| all{mark} | | {count([r for v in everything.values() for r in v], 'v')} | "
                      f"{count([r for r in rs if r['old_verdict']], 'old_verdict')} | {count(rs, 'verdict')} |")
    return '\n'.join(lines + totals)


def asis_table():
    lines = ['| Step | Stim loads NumPy itself | Stim as it is | Same cells, NumPy loaded |', '|---|---|---:|---:|']
    totals = []
    cell = lambda r: tuple(r[f] for f in ('circuit', 'step', 'batch', 'output'))
    for reference, mark in (('sdim', ''), ('sdim_measured', ', measured columns')):
        rs = [r for r in rows if r['stim_process'] in ('no NumPy', 'loads NumPy itself') and r['reference'] == reference
              and r['work'] == 'equal']
        loaded = {cell(r): r for r in main_rows(reference) if r['mode'] == 'memory' and r['tool'] == 'stim'}
        for step in sorted({r['step'] for r in rs}):
            mine = [r for r in rs if r['step'] == step]
            kinds = {r['stim_process'] for r in mine}
            says = 'yes' if kinds == {'loads NumPy itself'} else 'no' if kinds == {'no NumPy'} else 'some cells'
            lines.append(f"| {step}{mark} | {says} | {count(mine, 'verdict')} | {count([loaded[cell(r)] for r in mine], 'verdict')} |")
        totals.append(f"| all{mark} | | {count(rs, 'verdict')} | {count([loaded[cell(r)] for r in rs], 'verdict')} |")
    return '\n'.join(lines + totals)


def no_result():
    """Comparisons that were lost, level or untimed in the old run and have no figure for both tools now."""
    have = {(x['reference'], x['circuit'], x['step'], x['batch'], x['output'], x['mode'], x['tool']) for x in rows}
    out = []
    for (reference, k), (verdict, ratio, source) in old.items():
        if (verdict in ('loss', 'tie', 'failed', 'one order') and k[5] in ('stim', 'xtim', 'pymatching')
                and (reference == 'sdim' or k[1] in MEASURE) and (reference,) + k not in have):
            out.append(dict(reference=reference, circuit=k[0], step=k[1], batch=k[2], output=k[3], mode=k[4], tool=k[5],
                            verdict='no result', work='unequal' if k[4] == 'first' and k[1] in UNEQUAL else 'equal',
                            old_verdict=verdict, old_ratio=ratio, old_source=source))
    return sorted(out, key=lambda r: (r['circuit'], r['step'], r['mode'], r['reference']))


def unequal_tables():
    rs = [r for r in rows if r['work'] == 'unequal' and r['stim_process'] not in ('no NumPy', 'loads NumPy itself')]
    a = ['| Step | Rival | sdim columns | New won / level / lost |', '|---|---|---|---:|']
    for ref, step, tool in sorted({(r['reference'], r['step'], r['tool']) for r in rs}):
        mine = [r for r in rs if (r['reference'], r['step'], r['tool']) == (ref, step, tool)]
        a.append(f"| {step} | {tool} | {'measured' if ref == 'sdim_measured' else 'default'} | {count(mine, 'verdict')} |")
    worst = sorted((r for r in rs if r['verdict'] == 'loss'), key=lambda r: -r['ratio'])[:10]
    return '\n'.join(a), loss_tables(worst)[0]


def memory_table(n):
    """The largest memory losses. Stim rows twice: NumPy loaded in its process, and as it is."""
    lines = ['| # | Circuit | Step | Batch | Output | Rival | sdim | Rival, NumPy loaded | Ratio | Gap | Rival as it is | Ratio as it is | Gap as it is |',
             '|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|']
    keyed = []
    for r in equal_work():
        if r['mode'] != 'memory':
            continue
        x = asis_of(r) if r['tool'] == 'stim' else None
        keyed.append((max(r['ratio'], x['ratio'] if x else 0), r, x))
    keyed = [k for k in keyed if k[1]['verdict'] == 'loss' or (k[2] and k[2]['verdict'] == 'loss')]
    for i, (_, r, x) in enumerate(sorted(keyed, key=lambda k: -k[0])[:n], 1):
        out = ', '.join(v for v in (r['output'], 'measured columns' if r['reference'] == 'sdim_measured' else '') if v)
        mean = lambda row, side: (row[side + '_0'] + row[side + '_1']) / 2
        if r['tool'] != 'stim':
            tail = ' | | |'
        elif x is None:
            tail = ' not timed | | |'
        else:
            tail = f" {mean(x, 'other'):.1f} MiB{', loads NumPy itself' if x['stim_process'] == 'loads NumPy itself' else ''} | {x['ratio']:.2f} | {gap(x)} |"
        lines.append(f"| {i} | {r['circuit']} | {r['step']} | {r['batch']} | {out} | {r['tool']} | {mean(r, 'sdim'):.1f} MiB | "
                     f"{mean(r, 'other'):.1f} MiB | {r['ratio']:.2f} | {gap(r)} |" + tail)
    return '\n'.join(lines)


def largest_memory_gaps(n):
    lost = [r for r in equal_work() if r['mode'] == 'memory' and r['verdict'] == 'loss']
    lost.sort(key=lambda r: -(r['sdim_0'] - r['other_0'] + r['sdim_1'] - r['other_1']))
    return loss_tables(lost[:n])[0]


def all_tables(n):
    parts = []
    for mode, title in MODES:
        parts += [f'## {title}', full_table(mode)]
    parts += ['## Stim memory as it is', asis_table()]
    a, b = unequal_tables()
    parts += ['## Unequal work', a, b]
    top = largest(n)
    a, b = loss_tables(top)
    parts += ['## Largest losses', a, '## Gaps', b]
    parts += ['## Largest memory losses', memory_table(20), '## Memory losses with the most MiB at stake', largest_memory_gaps(10)]
    return '\n\n'.join(parts) + '\n'


if __name__ == '__main__':
    fields = list(rows[0].keys())
    with open(out_dir / 'comparisons.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fields, lineterminator='\n')
        w.writeheader()
        order = ('reference', 'circuit', 'step', 'batch', 'output', 'mode', 'tool', 'stim_process')
        for r in sorted(rows + no_result(), key=lambda r: tuple(str(r.get(x, '')) for x in order)):
            w.writerow({k: ('' if v is None else v) for k, v in r.items()})
    for mode, title in MODES:
        rs = [r for r in main_rows() if r['mode'] == mode]
        print(title, 'old', count([r for r in rs if r['old_verdict']], 'old_verdict'), 'new', count(rs, 'verdict'))
    print('won before, lost now:')
    for r in rows:
        if r['old_verdict'] == 'win' and r['verdict'] == 'loss':
            print(' ', r['reference'], r['circuit'], r['step'], r['batch'], r['output'], r['mode'], r['tool'], f"{r['ratio']:.2f} was {r['old_ratio']:.2f}", pair(r, 'sdim'), 'vs', pair(r, 'other'))
    (out_dir / 'tables.md').write_text(all_tables(40))
    print('lost by kind', collections.Counter(r['mode'] for r in equal_work() if r['verdict'] == 'loss'))
    for r in largest(int(sys.argv[2]) if len(sys.argv) > 2 else 15):
        print(f"{r['ratio']:.2f} (old {r['old_ratio'] and round(r['old_ratio'], 2)}) {r['circuit']} {r['step']} {r['batch']} {r['output']} {r['mode']} {r['tool']}: {pair(r, 'sdim')} vs {pair(r, 'other')} gap {gap(r)}")
