"""Check the published large memory mappings and print anonymous resident changes in KiB."""

import csv
import hashlib
import itertools
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
KEY = ('commit', 'circuit', 'step', 'rep', 'phase')
PHASES = ('native', 'setup')
BUILDS = ('7cc27865', '3def83e3')
COLUMNS = ('size', 'rss', 'anon', 'private_clean', 'private_dirty', 'shared_clean', 'shared_dirty')
SIDES = ('before', 'after')


def check(condition, label):
    if not condition:
        raise ValueError(label)


def load(name, digest):
    path = ROOT / name
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, name)
    with path.open(encoding='ascii', newline='') as stream:
        return list(csv.DictReader(stream))


def group(row):
    return tuple(row[k] for k in KEY)


def values(row, side, prefix=''):
    v = {k: int(row[f'{prefix}{k}_{side}_kib']) for k in COLUMNS}
    check(all(z >= 0 and z % 4 == 0 for z in v.values()), 'page units')
    check(0 <= v['anon'] <= v['rss'] <= v['size'], 'size')
    check(v['rss'] == sum(v[k] for k in COLUMNS[3:]), 'resident counters')
    return v


def change(row, name='anon'):
    return int(row[name + '_after_kib']) - int(row[name + '_before_kib'])


def main():
    rows = load('maps.csv', '7f91001bf5336fe550e6cf8a40213f036be2ae1cd6bbe178645d58cc3023ba04')
    totals = load('map-totals.csv', '6ffd8af6947237e508cd0ef4461d2d791414e7749c8df5c768c398e50b09bda2')
    expected = set(itertools.product(BUILDS, ('rot-d3', 'rot-d11'),
                                     ('frame_sample', 'measure_sample'), ('0', '1', '2'), PHASES))
    records = defaultdict(list)
    events = Counter()
    for row in rows:
        before, after = [values(row, side) for side in SIDES]
        check(after['size'] > 64 and (before['size'] == 0 or before['size'] > 64), 'threshold')
        check(before['size'] <= after['size'], 'mapping shrank')
        if not before['size']:
            event = 'new'
        elif before['size'] != after['size']:
            event = 'growth'
        elif before == after:
            event = 'unchanged'
        else:
            event = 'counters'
        check(row['event'] == event and row['caller'] == 'unassigned', 'labels')
        records[group(row)].append(row)
        events[event] += 1
    check(set(records) == expected, 'map coverage')
    check(len(totals) == len(expected) and {group(t) for t in totals} == expected, 'total coverage')
    results = defaultdict(list)
    for total in totals:
        part = records[group(total)]
        check(total['threads'] == '1', 'threads')
        check([int(v['region']) for v in part] == list(range(1, 1 + len(part))), 'local region index')
        for side in SIDES:
            aggregate = values(total, side)
            small = values(total, side, 'small_')
            large = int(total['large_' + side])
            count = int(total['count_' + side])
            check(large == sum(int(row[f'size_{side}_kib']) > 64 for row in part), 'map count')
            check(4 * (count - large) <= small['size'] <= 64 * (count - large), 'small map size')
            check(0 <= int(total[f'small_extension_anon_{side}_kib']) <= small['anon'], 'extension')
            for k in COLUMNS:
                subtotal = sum(int(row[f'{k}_{side}_kib']) for row in part)
                check(aggregate[k] == small[k] + subtotal, 'component total')
        delta = Counter()
        for row in part:
            delta[row['backing']] += change(row)
        small = change(total, 'small_anon')
        check(small == change(total, 'small_extension_anon'), 'small residual')
        check(change(total) == delta['heap'] + delta['unnamed'] + small, 'anonymous total')
        results[total['commit'], total['phase']].append(
            (change(total), delta['heap'], delta['unnamed'], small, change(total, 'rss'))
        )
    print(len(rows), 'regions across', len(totals), 'transitions', dict(sorted(events.items())))
    print('commit phase median changes in KiB (anonymous, heap, unnamed, small, RSS)')
    for k in itertools.product(BUILDS, PHASES):
        check(len(results[k]) == 12, 'workers')
        print(*k, *(median(column) for column in zip(*results[k])))


if __name__ == '__main__':
    main()
