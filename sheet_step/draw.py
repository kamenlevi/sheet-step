"""A cut across the sheets: the surface map along one row of the start sheet's nodes, drawn straight, with the
sheets as lines. Left to right runs the row, upward runs the depth along the start sheet's normals."""
import numpy as np
from scipy.spatial import cKDTree

from .geometry import fill_holes, normals, refine


def row_columns(net, there, side, row, per_node=20):
    """points and directions along node row `row`, one column a voxel"""
    whole = fill_holes(net, there)
    direction = normals(whole, 3.) * side
    n = net.shape[1]
    at = np.linspace(0, n - 1, (n - 1) * per_node + 1)
    points = np.stack([np.interp(at, np.arange(n), whole[row, :, i]) for i in range(3)], -1)
    up = np.stack([np.interp(at, np.arange(n), direction[row, :, i]) for i in range(3)], -1)
    return points, up / np.linalg.norm(up, axis=1, keepdims=True), at


def map_cut(surface, points, up, low, high):
    """[depth, column]: 1 on a sheet of the map, 0 not, 2 no data"""
    surface.load(surface.blocks_along(points, up, low, high))
    return surface.along(points, up, low, high - low).T


def sheet_line(net, points, up, low, high, fine=8, beside=2.5):
    """depth at which each column meets a net (nan = nowhere)"""
    dense = refine(net.astype(float), fine).reshape(-1, 3)
    dense = dense[np.isfinite(dense).all(1)]
    close = cKDTree(points[::10]).query(dense, distance_upper_bound=high - low + 60)[0]
    tree = cKDTree(dense[np.isfinite(close)])
    best, line = np.full(len(points), beside), np.full(len(points), np.nan)
    for d in np.arange(low, high, 2.):
        gap, j = tree.query(points + up * d, distance_upper_bound=6.)
        f = np.flatnonzero(np.isfinite(gap))
        w = tree.data[j[f]] - points[f]
        k = (w * up[f]).sum(1)
        side = np.sqrt(np.maximum((w ** 2).sum(1) - k * k, 0))
        g = side < best[f]
        best[f[g]], line[f[g]] = side[g], k[g]
    return line


def smooth_line(line, width=15):
    """a running mean, for drawing only"""
    ok = np.isfinite(line)
    kernel = np.ones(width)
    out = np.convolve(np.where(ok, line, 0), kernel, 'same') / np.maximum(np.convolve(ok, kernel, 'same'), 1)
    return np.where(ok, out, np.nan)


def draw(path, picture, lines, low, title='', greys=False, stretch=3):
    """picture [depth, column]; lines = [(name, depths, colour, style)]"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    height, width = picture.shape
    fig, ax = plt.subplots(figsize=(14, 14 * height * stretch / width + 1.3), dpi=130)
    if greys:
        ax.imshow(picture, cmap='gray', origin='lower', aspect=stretch, extent=(0, width, low, low + height))
    else:
        shades = np.array([[250, 250, 248], [186, 186, 180], [225, 215, 235]], np.uint8)
        ax.imshow(shades[picture], origin='lower', aspect=stretch, extent=(0, width, low, low + height),
                  interpolation='nearest')
    for name, d, colour, style in lines:
        ax.plot(np.arange(len(d)) + .5, smooth_line(d), style, color=colour, lw=1.8, label=name)
    ax.set(xlim=(0, width), ylim=(low, low + height), xlabel='along the sheet, voxels',
           ylabel=f'depth, voxels ({stretch}x)')
    ax.set_title(title, loc='left', fontsize=11)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.32 if height * stretch < width / 4 else -.15), ncol=6,
              frameon=False, fontsize=10)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
