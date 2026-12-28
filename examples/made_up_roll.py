"""A made-up piece of a scroll, so that the tool can be tried without a download (about half a minute).

Nine curved sheets are written as a surface map: uneven gaps of 9 to 30 voxels, bumps that neighbouring sheets
partly share, holes in the map, and places where two sheets touch. The tool gets the map and sheet 2, lays the two
sheets outward of it, and both are held against the true ones.

  python examples/made_up_roll.py [folder]

It shows that the program runs and what its output looks like. It says nothing about real papyrus."""
import json
import os
import subprocess
import sys

import numcodecs
import numpy as np
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from sheet_step import SurfaceMap, ZarrLevel, draw, tifxyz                                               # noqa: E402

SHEETS, RADIUS, STEP, CHUNK = 9, 1100., 20, 64


def noise(rng, shape, width):
    a = ndimage.gaussian_filter(rng.normal(size=shape), width, mode='nearest')
    return a / a.std()


def _weights(at, n):
    """[len(at), n]: straight-line weights that read a row of n nodes at the places `at`"""
    at = np.clip(at, 0, n - 1)
    i = np.minimum(at.astype(int), n - 2)
    w = np.zeros((len(at), n), np.float32)
    w[np.arange(len(at)), i] = 1 - (at - i)
    w[np.arange(len(at)), i + 1] = at - i
    return w


def make(folder, nodes=50, seed=3):
    """writes folder/map.zarr and folder/true_0.tifxyz .. -> angles, heights of the nodes"""
    rng = np.random.default_rng(seed)
    shape = (nodes, nodes)
    turn = STEP / RADIUS                                       # angle from node to node
    radius = [RADIUS + 5 * noise(rng, shape, 5)]
    for _ in range(SHEETS - 1):
        gap = np.clip(16.5 + 6 * noise(rng, shape, 7) + 1.5 * noise(rng, shape, 3), 9, 30)
        radius.append(radius[-1] + gap)
    radius = np.array(radius, np.float32)
    hole = np.array([noise(rng, shape, 3) > 1.7 for _ in range(SHEETS)], np.float32)
    touch = np.array([noise(rng, shape, 3) > 2.1 for _ in range(SHEETS)], np.float32)

    first = -nodes * turn / 2
    top, centre_y, centre_x = 60, RADIUS * np.sin(-first) + 160, -RADIUS * np.cos(first) + 110
    angle, height = first + np.arange(nodes) * turn, top + np.arange(nodes) * STEP
    for k in range(SHEETS):
        a = np.broadcast_to(angle, shape)
        net = np.stack([np.broadcast_to(height[:, None], shape), centre_y + radius[k] * np.sin(a),
                        centre_x + radius[k] * np.cos(a)], -1).astype(np.float32)
        tifxyz.write(os.path.join(folder, f'true_{k}.tifxyz'), net, np.ones(shape, bool))

    size = (top * 2 + nodes * STEP, int(2 * centre_y), int(centre_x + RADIUS + 360))
    level = os.path.join(folder, 'map.zarr', '0')
    os.makedirs(level, exist_ok=True)
    codec = numcodecs.Blosc('zstd', 3, numcodecs.Blosc.SHUFFLE)
    with open(os.path.join(level, '.zarray'), 'w') as f:
        json.dump(dict(zarr_format=2, shape=size, chunks=[CHUNK] * 3, dtype='|u1', order='C', fill_value=0,
                       filters=None, compressor=codec.get_config(), dimension_separator='/'), f)
    with open(os.path.join(folder, 'map.zarr', '.zattrs'), 'w') as f:
        json.dump(dict(multiscales=[dict(version='0.4', axes=[dict(name=a, type='space') for a in 'zyx'],
                                         datasets=[dict(path='0', coordinateTransformations=[
                                             dict(type='scale', scale=[1, 1, 1])])])]), f)
    low, high = radius.min() - 8, radius.max() + 8
    count = [-(-n // CHUNK) for n in size]
    fields = np.concatenate([radius, hole, touch]).reshape(3 * SHEETS, nodes, nodes)
    rows = _weights((np.arange(count[0] * CHUNK) - top) / STEP, nodes)
    for j in range(count[1]):
        for i in range(count[2]):
            y, x = np.meshgrid(j * CHUNK + np.arange(CHUNK), i * CHUNK + np.arange(CHUNK), indexing='ij')
            r = np.hypot(y - centre_y, x - centre_x).ravel().astype(np.float32)
            if r.max() < low or r.min() > high:
                continue
            columns = _weights((np.arctan2(y - centre_y, x - centre_x).ravel() - first) / turn, nodes)
            flat = fields @ columns.T                         # [fields, node rows, voxels of one slice]
            near = [k for k in range(SHEETS)
                    if flat[k].min() - 4 < r.max() and flat[k].max() + 4 > r.min()]
            for h in range(count[0]):
                w = rows[h * CHUNK:(h + 1) * CHUNK]
                block = np.zeros((CHUNK, CHUNK * CHUNK), bool)
                for k in near:
                    here = w @ flat[k]
                    block |= (np.abs(r - here) <= 2) & (w @ flat[SHEETS + k] < .5)
                    if k:
                        block |= (r > w @ flat[k - 1]) & (r < here) & (w @ flat[2 * SHEETS + k] > .5)
                if block.any():
                    path = os.path.join(level, str(h), str(j))
                    os.makedirs(path, exist_ok=True)
                    with open(os.path.join(path, str(i)), 'wb') as f:
                        f.write(codec.encode(block.astype(np.uint8).tobytes()))
    return centre_y, centre_x


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'examples', 'output')
    print('making the roll ..', flush=True)
    y, x = make(folder)
    tool = [sys.executable, '-m', 'sheet_step']
    start, out = os.path.join(folder, 'true_2.tifxyz'), os.path.join(folder, 'laid')
    subprocess.run(tool + ['lay', start, os.path.join(folder, 'map.zarr'), '--out', out,
                           '--centre', str(y), str(x)], check=True, cwd=ROOT)
    for i in (1, 2):
        print(f'new sheet {i} against the true sheet {2 + i}:', flush=True)
        subprocess.run(tool + ['compare', start, os.path.join(out, f'outward_{i}.tifxyz'),
                               os.path.join(folder, f'true_{2 + i}.tifxyz')], check=True, cwd=ROOT)
    picture(folder, y, x)


def picture(folder, y, x):
    """the cut across the sheets along the middle row"""
    from sheet_step.geometry import outward_side
    def sheet(name): return tifxyz.read(os.path.join(folder, name + '.tifxyz'))[:2]
    net, there = sheet('true_2')
    points, up, _ = draw.row_columns(net, there, outward_side(net, there, (y, x))[0], len(net) // 2)
    image = draw.map_cut(SurfaceMap(ZarrLevel(os.path.join(folder, 'map.zarr'))), points, up, -30, 90)
    lines = [(name, draw.sheet_line(sheet(f)[0], points, up, -30, 90), colour, style) for name, f, colour, style in (
        ('start sheet', 'true_2', '#111111', '-'), ('true sheets', 'true_3', '#2a78d6', '-'),
        (None, 'true_4', '#2a78d6', '-'), ('laid by the tool', 'laid/outward_1', '#eb6834', '--'),
        (None, 'laid/outward_2', '#eb6834', '--'))]
    path = os.path.join(folder, 'cut.png')
    draw.draw(path, image, lines, -30, 'A made-up roll: the surface map (grey), cut across the sheets')
    print('picture:', path)


if __name__ == '__main__':
    main()
