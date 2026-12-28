"""Draws the README's pictures of the test from a folder filled by repeat_test.py.

  python benchmark/figures.py FOLDER OUT            the error map of all patches and the cuts of S02, S03 and S12
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import matplotlib                                                           # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                             # noqa: E402
import numpy as np                                                          # noqa: E402
from matplotlib.colors import ListedColormap                                # noqa: E402
from matplotlib.patches import Patch                                        # noqa: E402

from repeat_test import LIST, loop, patch                                   # noqa: E402
from sheet_step import SurfaceMap, ZarrLevel, draw, tifxyz                  # noqa: E402
from sheet_step.compare import Known, compare                               # noqa: E402

COLOURS = ['#1c5cab', '#86b6ef', '#f4b183', '#b5400f']
CLASSES = ['within 4 voxels', '4 to 6 (still right)', '6 to 12', 'over 12, or not laid']
ROW = 57                                                    # the middle row, the same for every patch


def classes(miss):
    out = np.full(miss.shape, np.nan)
    ok = np.isfinite(miss)
    out[ok] = np.digitize(miss[ok], [4, 6, 12], right=True)
    return out


def laid(folder, name, i):
    net, ok, _ = tifxyz.read(os.path.join(folder, name, f'outward_{i}.tifxyz'))
    return np.where(ok[..., None], net, np.nan)


def error_map(folder, path, step=2):
    fig, axes = plt.subplots(4, 6, figsize=(13, 11.3), dpi=130)
    for j, p in enumerate(LIST['patches']):
        net, there = patch(p, folder)
        r, ours, blind = compare(net, there, 1., laid(folder, p['name'], step), Known(*loop(p['start_loop'] + step, folder)))
        top = j // 6 * 2
        for ax, miss, share, word in ((axes[top, j % 6], ours, r['right'], 'sheet-step'),
                                      (axes[top + 1, j % 6], blind, r['blind_copy'], 'blind copy')):
            ax.imshow(classes(miss), cmap=ListedColormap(COLOURS), vmin=-.5, vmax=3.5, interpolation='nearest')
            ax.set(xticks=[], yticks=[])
            for side in ax.spines.values():
                side.set_visible(False)
            verdict = '' if word == 'blind copy' else ', right' if share >= .65 else ', WRONG'
            ax.set_title(f'{p["name"]}  {word}\n{share:.3f}{verdict}', fontsize=9.5,
                         fontweight='bold' if 'WRONG' in verdict else 'normal')
    fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(COLOURS, CLASSES)]
               + [Patch(facecolor='white', edgecolor='#999999', label='no traced sheet there')], ncol=5, loc='lower center',
               frameon=False, fontsize=11)
    fig.suptitle('Second new sheet, distance from the traced one. Every patch 2.2 x 2.2 cm; the number is the share '
                 'within 6 voxels (56 micrometres)', fontsize=11.5, y=.985)
    fig.tight_layout(rect=(0, .035, 1, .985), h_pad=1.2)
    fig.savefig(path)
    plt.close(fig)


def lines(folder, p, points, up, low, high):
    known = [loop(p['start_loop'] + i, folder)[0] for i in (1, 2)]
    known = [np.where((k > 0).all(-1, keepdims=True), k, np.nan) for k in known]
    start = patch(p, folder)[0]
    out = [('start sheet', start, '#111111', '-'), ('traced sheets', known[0], '#2a78d6', '-'), (None, known[1], '#2a78d6', '-'),
           ('sheet-step, first', laid(folder, p['name'], 1), '#eb6834', '--'),
           ('sheet-step, second', laid(folder, p['name'], 2), '#a3307a', '--')]
    return [(n, draw.sheet_line(a, points, up, low, high), c, s) for n, a, c, s in out]


def cut(folder, name, path, title, row=ROW):
    p = next(q for q in LIST['patches'] if q['name'] == name)
    net, there = patch(p, folder)
    points, up, _ = draw.row_columns(net, there, 1., row)
    drawn = lines(folder, p, points, up, -45, 130)
    top = int(np.nanmax(drawn[2][1])) + 40
    level = ZarrLevel(LIST['map'], '0', os.path.join(folder, 'cache', 'map'))
    draw.draw(path, draw.map_cut(SurfaceMap(level), points, up, -40, top), drawn, -40, title)


if __name__ == '__main__':
    folder, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    error_map(folder, os.path.join(out, 'error_map.png'))
    for name, word in (('S02', 'the best patch'), ('S03', 'a middling patch'), ('S12', 'the wrong one')):
        cut(folder, name, os.path.join(out, f'cut_{name}.png'), f'{name}, {word}: the public surface map (grey), cut along the middle row')
