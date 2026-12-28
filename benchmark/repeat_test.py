"""Repeats the test on PHerc 0139: loads the public meshes and the public surface map, lays two sheets outward from
each of the twelve patches and counts them. Every number of the README's table comes out again.

  python benchmark/repeat_test.py FOLDER            all twelve: about 1.7 GB to load, about 10 s of computing a patch
  python benchmark/repeat_test.py FOLDER S03 S12    some of them, about 150 MB each

What is loaded stays in FOLDER/cache, the sheets in FOLDER/<patch>, the table in FOLDER/table.tsv."""
import json
import os
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '1')

import numpy as np                                                          # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from sheet_step import Settings, SurfaceMap, ZarrLevel, step_sheet, tifxyz  # noqa: E402
from sheet_step.compare import Known, compare                               # noqa: E402

with open(os.path.join(HERE, 'patches_0139.json')) as f:
    LIST = json.load(f)


def loop(number, folder):
    """a public mesh, kept in folder/cache/meshes"""
    path = os.path.join(folder, 'cache', 'meshes', f'loop_{number}.tifxyz')
    if not os.path.exists(os.path.join(path, 'meta.json')):
        segment = LIST['segments'][str(number)]
        got = tifxyz._fetch(LIST['mesh'].format(segment=segment, id=segment.split('-')[0]))
        os.makedirs(path, exist_ok=True)
        for name in ('x.tif', 'y.tif', 'z.tif', 'meta.json'):
            with open(os.path.join(got, name), 'rb') as a, open(os.path.join(path, name), 'wb') as b:
                b.write(a.read())
    return tifxyz.read(path)[:2]


def patch(p, folder):
    net, there = loop(p['start_loop'], folder)
    k = slice(*p['rows']), slice(*p['columns'])
    return net[k], there[k]


def main():
    folder = sys.argv[1]
    names = sys.argv[2:]
    level = ZarrLevel(LIST['map'], '0', os.path.join(folder, 'cache', 'map'))
    head = ['patch', 'start_loop', 'step', 'nodes', 'right', 'blind_copy', 'sure_area', 'right_where_sure',
            'right_elsewhere', 'right_in_the_test']
    rows = []
    for p in LIST['patches']:
        if names and p['name'] not in names:
            continue
        t = time.time()
        net, there = patch(p, folder)
        laid = step_sheet(net, there, 1., lambda: SurfaceMap(level), Settings(), 2)      # loop numbers rise outward
        for i, r in enumerate(laid, 1):
            tifxyz.write(os.path.join(folder, p['name'], f'outward_{i}.tifxyz'), r['net'], r['there'])
            q = compare(net, there, 1., r['net'], Known(*loop(p['start_loop'] + i, folder)), r['sure'])[0]
            rows.append([p['name'], p['start_loop'], i] + [q[h] for h in head[3:9]] + [p['tested'][f'step_{i}']])
            print('%s step %d: right %.3f (in the test %.3f), blind copy %.3f, where sure %.3f' % (
                p['name'], i, q['right'], p['tested'][f'step_{i}'], q['blind_copy'], q['right_where_sure'] or np.nan),
                flush=True)
        print('  %.0f s, %.0f MB loaded so far' % (time.time() - t, level.fetched / 1e6), flush=True)
    with open(os.path.join(folder, 'table.tsv'), 'w') as f:
        f.write('\t'.join(head) + '\n')
        for r in rows:
            f.write('\t'.join('%.4f' % v if isinstance(v, float) else str(v) for v in r) + '\n')


if __name__ == '__main__':
    main()
