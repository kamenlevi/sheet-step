"""The plain way, for comparison: every node goes along its own normal to the next layer of the map.

  python benchmark/next_layer.py FOLDER             FOLDER as filled by repeat_test.py

The rule, written down before it was counted once: the same box as sheet-step's; the first depth 6 voxels or more
beyond the start sheet at which the map holds half a sheet or more and more than right before and after it; at most
45 voxels away; nodes without one are filled from their neighbours; a median over 5 x 5 nodes. The second step does
the same from the first one's answer. No search, nothing tuned."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np                                                          # noqa: E402
from scipy import ndimage                                                   # noqa: E402

from repeat_test import LIST, loop, patch                                   # noqa: E402
from sheet_step import Settings, SurfaceMap, ZarrLevel                      # noqa: E402
from sheet_step.compare import Known, compare                               # noqa: E402
from sheet_step.geometry import fill_holes                                  # noqa: E402
from sheet_step.step import make_box                                        # noqa: E402


def next_layer(net, side, surface, near, s=Settings()):
    fine, up, box, height, _ = make_box(net, side, surface, s, near)
    layer = np.minimum(ndimage.convolve1d(box, np.array([.5, 1, 1, 1, .5], np.float32) / 4, axis=2,
                                          mode='constant'), 1.)
    depth = s.first_depth + np.arange(box.shape[2]) - height[..., None]
    peak = (layer >= .5) & (depth >= 6) & (depth <= 45)
    peak[..., 1:-1] &= (layer[..., 1:-1] >= layer[..., :-2]) & (layer[..., 1:-1] >= layer[..., 2:])
    found = np.where(peak.any(-1), s.first_depth + peak.argmax(-1), np.nan)[::s.finer, ::s.finer]
    have = np.isfinite(found)
    found = fill_holes(np.repeat(found[..., None], 3, -1), have)[..., 0]
    found = ndimage.median_filter(found, 5, mode='nearest')
    return fine[::s.finer, ::s.finer] + up[::s.finer, ::s.finer] * found[..., None]


def main():
    folder = sys.argv[1]
    level = ZarrLevel(LIST['map'], '0', os.path.join(folder, 'cache', 'map'))
    rows = []
    for p in LIST['patches']:
        net, there = patch(p, folder)
        near, now, surface = ndimage.binary_dilation(there, iterations=3), fill_holes(net, there), SurfaceMap(level)
        row = [p['name']]
        for i in (1, 2):
            now = next_layer(now, 1., surface, near)
            q = compare(net, there, 1., np.where(near[..., None], now, np.nan), Known(*loop(p['start_loop'] + i, folder)))[0]
            row += [q['right'], p['tested'][f'step_{i}'], q['blind_copy']]
        rows.append(row)
        print('%s  step 1: next layer %.3f, sheet-step %.3f, blind copy %.3f | step 2: %.3f, %.3f, %.3f' % tuple(row), flush=True)
    mean = np.mean([r[1:] for r in rows], 0)
    print('mean step 1: next layer %.3f, sheet-step %.3f, blind copy %.3f | step 2: %.3f, %.3f, %.3f' % tuple(mean))
    print('patches right after two steps (.65 or more): next layer %d, sheet-step %d, blind copy %d of %d' % (
        *(sum(r[k] >= .65 for r in rows) for k in (4, 5, 6)), len(rows)))
    with open(os.path.join(folder, 'next_layer.tsv'), 'w') as f:
        f.write('patch\tnext_layer_1\tsheet_step_1\tblind_1\tnext_layer_2\tsheet_step_2\tblind_2\n')
        for r in rows:
            f.write('\t'.join('%.4f' % v if isinstance(v, float) else v for v in r) + '\n')


if __name__ == '__main__':
    main()
