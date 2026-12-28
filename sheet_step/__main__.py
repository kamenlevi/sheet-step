"""Command line:

  python -m sheet_step lay SHEET MAP --out FOLDER        lays the neighbouring sheets
  python -m sheet_step between SHEET SHEET2 MAP --out FOLDER    lays the sheet between two known ones
  python -m sheet_step compare SHEET NEW KNOWN           holds a new sheet against a traced one
"""
import argparse
import json
import os
import resource
import sys
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(name, '1')

import numpy as np                                                          # noqa: E402
import tifffile                                                             # noqa: E402

from . import tifxyz                                                        # noqa: E402
from .between import between                                            # noqa: E402
from .compare import Known, compare                                         # noqa: E402
from .geometry import outward_side                                          # noqa: E402
from .settings import Settings                                              # noqa: E402
from .step import step_sheet                                                # noqa: E402
from .surface_map import SurfaceMap, ZarrLevel                              # noqa: E402


def crop(net, there, box):
    if box:
        a, b, c, d = box
        net, there = net[a:b, c:d], there[a:b, c:d]
    if not there.any():
        raise SystemExit('no node of the sheet lies in this crop')
    return net, there


def lay(a):
    t = time.time()
    s = Settings()
    net, there, meta = tifxyz.read(a.sheet)
    net, there = crop(net, there, a.crop)
    level = ZarrLevel(a.map, a.level, a.cache)
    both = there[1:] & there[:-1]
    spacing = float(np.median(np.linalg.norm(net[1:] - net[:-1], axis=-1)[both]))
    if not 15 <= spacing <= 25:
        print(f'WARNING: the nodes lie {spacing:.1f} voxels apart. The settings were tested at about 20; are the '
              'sheet and the map in the same voxels?', file=sys.stderr)
    if (net[there].max(0) >= np.array(level.shape)).any():
        raise SystemExit('the sheet leaves the map: they are not in the same voxels')
    centre = a.centre or (level.shape[1] / 2, level.shape[2] / 2)
    out, clear = outward_side(net, there, centre)
    if clear < .9:
        print(f'WARNING: only {clear:.0%} of the nodes agree on which way is outward. Give the scroll axis with '
              '--centre Y X.', file=sys.stderr)
    summary = dict(sheet=os.path.basename(a.sheet.rstrip('/')), crop=a.crop, map=os.path.basename(a.map.rstrip('/')),
                   nodes=int(there.sum()), node_spacing=round(spacing, 1), new_sheets={})
    for way in ('outward', 'inward') if a.side == 'both' else (a.side,):
        side = out if way == 'outward' else -out
        got = step_sheet(net, there, side, lambda: SurfaceMap(level), s, a.steps, lambda x: print(way, x, flush=True))
        before = net
        for i, r in enumerate(got, 1):
            name = f'{way}_{i}'
            folder = os.path.join(a.out, name + '.tifxyz')
            tifxyz.write(folder, r['net'], r['there'], meta.get('scale', (.05, .05)), name)
            tifffile.imwrite(os.path.join(folder, 'sure.tif'), r['sure'].astype(np.uint8) * 255, compression='zlib')
            gap = np.linalg.norm(r['net'] - before, axis=-1)[r['there']]
            summary['new_sheets'][name] = dict(
                nodes=int(r['there'].sum()), sure=round(float(r['sure'][there].mean()), 3),
                gap_to_the_sheet_before=round(float(np.median(gap)), 1),
                narrow_12_or_less=round(float((gap <= 12).mean()), 3))
            before = r['net']
            print(f'{name}: {summary["new_sheets"][name]}', flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == 'darwin' else 1e6)
    summary.update(seconds=round(time.time() - t, 1), peak_memory_GB=round(peak, 2),
                   fetched_MB=round(level.fetched / 1e6, 1))
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'{summary["seconds"]} s, {summary["peak_memory_GB"]} GB, {summary["fetched_MB"]} MB fetched -> {a.out}')


def middle(a):
    net, there, meta = tifxyz.read(a.sheet)
    net, there = crop(net, there, a.crop)
    other, there2, _ = tifxyz.read(a.sheet2)
    level = ZarrLevel(a.map, a.level, a.cache)
    r = between(net, there, other, there2, lambda: SurfaceMap(level), Settings(), lambda x: print(x, flush=True))
    folder = os.path.join(a.out, 'between.tifxyz')
    tifxyz.write(folder, r['net'], r['there'], meta.get('scale', (.05, .05)), 'between')
    tifffile.imwrite(os.path.join(folder, 'safe.tif'), r['safe'].astype(np.uint8) * 255, compression='zlib')
    summary = dict(nodes=int(there.sum()), both_sides_agree=round(float(r['agree'][there].mean()), 3),
                   safe=round(float(r['safe'][there].mean()), 3))
    with open(os.path.join(a.out, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(summary, '->', a.out)


def hold(a):
    net, there = crop(*tifxyz.read(a.sheet)[:2], a.crop)
    new, have, _ = tifxyz.read(a.new)
    if new.shape != net.shape:
        raise SystemExit('SHEET (with --crop) and NEW must have the same rows and columns')
    new = np.where(have[..., None], new, np.nan)
    known, ok, _ = tifxyz.read(a.known)
    path = os.path.join(a.new, 'sure.tif')
    sure = tifffile.imread(path) > 0 if os.path.exists(path) else None
    n = np.nanmean((new - net)[there & have], 0)
    from .geometry import fill_holes, normals
    side = 1. if (normals(fill_holes(net, there), 3.)[there].mean(0) * n).sum() > 0 else -1.
    print(json.dumps(compare(net, there, side, new, Known(known, ok), sure)[0], indent=2))


def main():
    p = argparse.ArgumentParser(prog='python -m sheet_step', description='From one traced sheet to its neighbours.')
    sub = p.add_subparsers(dest='what', required=True)
    q = sub.add_parser('lay', help='lay the neighbouring sheets')
    q.add_argument('sheet', help='tifxyz folder or its web address')
    q.add_argument('map', help='surface map: OME-Zarr folder (version 2) or its web address, same voxels as the sheet')
    q.add_argument('--out', required=True)
    q.add_argument('--side', choices=('outward', 'inward', 'both'), default='outward')
    q.add_argument('--steps', type=int, choices=(1, 2), default=2, help='only one and two steps were tested')
    q.add_argument('--crop', type=int, nargs=4, metavar=('ROW0', 'ROW1', 'COL0', 'COL1'), help='part of the sheet')
    q.add_argument('--centre', type=float, nargs=2, metavar=('Y', 'X'), help='scroll axis; default: middle of the map')
    q.add_argument('--level', default='0', help='resolution level of the map (default 0, full size)')
    q.add_argument('--cache', help='folder in which fetched chunks are kept')
    q.set_defaults(run=lay)
    q = sub.add_parser('between', help='lay the sheet between two known ones')
    q.add_argument('sheet'), q.add_argument('sheet2'), q.add_argument('map')
    q.add_argument('--out', required=True)
    q.add_argument('--crop', type=int, nargs=4, metavar=('ROW0', 'ROW1', 'COL0', 'COL1'), help='part of SHEET')
    q.add_argument('--level', default='0')
    q.add_argument('--cache')
    q.set_defaults(run=middle)
    q = sub.add_parser('compare', help='hold a new sheet against a traced one')
    q.add_argument('sheet'), q.add_argument('new'), q.add_argument('known')
    q.add_argument('--crop', type=int, nargs=4, metavar=('ROW0', 'ROW1', 'COL0', 'COL1'))
    q.set_defaults(run=hold)
    a = p.parse_args()
    a.run(a)


if __name__ == '__main__':
    main()
