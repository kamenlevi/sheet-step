"""From a traced sheet to its neighbours.

The start sheet is laid flat along its own smoothed normals: the surface map becomes a box (row, column, depth).
In that box several ordered sheets are laid at once. Number 0 is held to the start sheet, number 1 is the answer,
the ones behind it only keep number 1 from skipping a layer. A set of sheets is cheap when

  * each sheet lies on a layer of the map,
  * no layer before the last sheet is left over,
  * two sheets keep a smallest distance,
  * depth changes little from column to column (less strictly where the start sheet itself is crumpled).

All sets of sheets are weighed against each other by message passing. A node's answer is the depth with most of
the weight within 5 voxels; the share of the weight that lies there says how sure the answer is.
The second step does the same from the first step's own answer. Shapes and the surface map are all it uses."""
import numpy as np
from scipy import ndimage

from . import solver
from .geometry import fill_holes, normals, refine, smooth_net
from .settings import Settings

QUARTERS = ((1, 1), (1, -1), (-1, 1), (-1, -1))


def make_box(net, side, surface, s, near):
    """the map along the normals -> finer net, its normals, share of set voxels [H, W, depth], height of the start
    sheet over the box's floor. near [rows, columns] = nodes close to papyrus the start sheet really has"""
    direction = normals(net, s.normal_smoothing) * side
    floor = net * (1 - s.frame_share) + s.frame_share * smooth_net(net, s.frame_smoothing)
    height = ((net - floor) * direction).sum(-1)

    fine = refine(floor, s.finer)
    up = refine(direction, s.finer)
    up /= np.linalg.norm(up, axis=-1, keepdims=True)
    H, W = fine.shape[:2]
    surface.load(surface.blocks_along(floor[near], direction[near], s.first_depth - 2, s.first_depth + s.depth + 1))
    use = (refine(near.astype(float)[..., None], s.finer)[..., 0] > .5).ravel()

    # each column is the mean of four thin ones, a quarter of a column's width to each side
    down, right = np.gradient(fine, axis=0) / 4, np.gradient(fine, axis=1) / 4
    box = np.zeros((H * W, s.depth), np.float32)
    empty = np.zeros((H * W, s.depth), np.uint8)
    for a, b in QUARTERS:
        got = surface.along((fine + a * down + b * right).reshape(-1, 3)[use], up.reshape(-1, 3)[use],
                            s.first_depth, s.depth)
        box[use] += got == 1
        empty[use] += got == 2
    box /= np.maximum(4 - empty, 1)
    no_data = float((empty[use] == 4).mean())
    return fine, up, box.reshape(H, W, s.depth), refine(height[..., None], s.finer)[..., 0], no_data


def crumpled(net, s):
    """crumple_size over the size of the net's own bumps, place by place: 1 = as usual, small = crumpled"""
    bumps = ((net - smooth_net(net, 2.)) * normals(net, 3.)).sum(-1)
    size = np.sqrt(ndimage.gaussian_filter(bumps ** 2, s.crumple_smoothing, mode='nearest'))
    return np.clip((s.crumple_size / np.maximum(size, .1)) ** s.crumple_bend, .2, 3.)


def make_costs(box, height, smooth_ground, s):
    """what each sheet pays at each depth [H, W, sheets, depth]. A sheet of the map is about 4 voxels thick, so
    its mass over 4 counts as one sheet"""
    layer = np.minimum(ndimage.convolve1d(box, np.array([.5, 1, 1, 1, .5], np.float32) / 4, axis=2,
                                          mode='constant'), 1.)
    skip = np.clip(s.skip_cost * smooth_ground ** s.crumple_skip, .1, .7).astype(np.float32)[..., None]
    cost = np.repeat(-(s.gain + skip)[:, :, None] * layer[:, :, None], s.sheets, 2)
    depths = s.first_depth + np.arange(box.shape[2])
    cost[:, :, 0] += np.minimum(s.anchor * (depths - height[..., None]) ** 2, s.overlap_cost)
    cost[:, :, -1] += skip * (np.cumsum(box, 2) / 4 + layer * .5)
    return cost


def search(cost, smooth_ground, s):
    """-> depth of every sheet, counted in voxels from the box's first one, and how sure [H, W, sheets]"""
    H, W, K, L = cost.shape
    q = s.depth_class
    if q > 1:
        L = L // q
        cost = cost[..., :L * q].reshape(H, W, K, L, q).mean(4)
    bend = smooth_ground * s.bend_cost * q * s.finer / 2 / s.temperature
    depth, share = solver.lay_sheets(cost / s.temperature, bend, gap=-(-s.min_gap // q), sweeps=s.sweeps,
                                     window=s.window // q, free=s.free_bend // q,
                                     overlap=s.overlap_cost / s.temperature, rho=s.tree_weight)
    return depth * q + (q - 1) / 2, share


def one_step(net, side, surface, s=Settings(), near=None):
    """net without holes -> the next sheet (same rows and columns), how sure, share of the box without data"""
    near = np.ones(net.shape[:2], bool) if near is None else near
    fine, up, box, height, no_data = make_box(net, side, surface, s, near)
    ground = refine(crumpled(net, s)[..., None], s.finer)[..., 0]
    found, share = search(make_costs(box, height, ground, s), ground, s)
    depth = (found + s.first_depth).astype(np.float64)[..., 1]
    if s.result_smoothing:
        depth = ndimage.gaussian_filter(depth, s.result_smoothing, mode='nearest')
    f = s.finer
    return (fine + up * depth[..., None])[::f, ::f], share[::f, ::f, 1], no_data


def steps(net, there, side, surface, s=Settings(), count=2):
    """`count` sheets one after another, each from the one before -> [(net, sureness, no_data), ..]"""
    near = ndimage.binary_dilation(there, iterations=3)
    net = fill_holes(net, there)
    out = []
    for _ in range(count):
        net, share, no_data = one_step(net, side, surface, s, near)
        out.append((np.where(near[..., None], net, np.nan), np.where(near, share, np.nan), no_data))
    return out


def smooth_sureness(share, there, s=Settings()):
    known = np.isfinite(share) & there
    weight = ndimage.gaussian_filter(there.astype(float), s.sure_smoothing)
    return ndimage.gaussian_filter(np.where(known, share, 0.), s.sure_smoothing) / np.maximum(weight, 1e-3)


def _tiles(n, size, overlap):
    if n <= size:
        return [(0, n)]
    k = int(np.ceil((n - overlap) / (size - overlap)))
    return [(int(a), int(a) + size) for a in np.round(np.linspace(0, n - size, k)).astype(int)]


def _depth_in_tile(a, b, n):
    i = np.arange(a, b)
    return np.minimum(i - a if a > 0 else np.full(b - a, 999), b - 1 - i if b < n else np.full(b - a, 999))


def step_sheet(net, there, side, open_surface, s=Settings(), count=2, say=lambda text: None):
    """A sheet of any size. Large ones are laid in overlapping tiles; every node is taken from the tile it lies
    deepest in. open_surface() -> a fresh SurfaceMap for each tile.
    -> [dict(net, sureness, sure), ..], one for each step"""
    H, W = there.shape
    best = np.full((H, W), -1.)
    nets = np.full((count, H, W, 3), np.nan)
    shares = np.full((count, H, W), np.nan)
    work = [(r, c) for r in _tiles(H, s.tile, s.tile_overlap) for c in _tiles(W, s.tile, s.tile_overlap)]
    work = [(r, c) for r, c in work if there[slice(*r), slice(*c)].sum() >= 300]
    if not work:
        raise ValueError('the start sheet has fewer than 300 nodes')
    for number, (r, c) in enumerate(work, 1):
        k = (slice(*r), slice(*c))
        say(f'tile {number} of {len(work)}: rows {r[0]} to {r[1]}, columns {c[0]} to {c[1]}')
        got = steps(net[k], there[k], side, open_surface(), s, count)
        inside = np.minimum(_depth_in_tile(*r, H)[:, None], _depth_in_tile(*c, W)[None]).astype(float)
        inside[~there[k]] = -1
        take = (inside > best[k]) & (inside >= 0)
        best[k] = np.where(take, inside, best[k])
        for i, (one, share, _) in enumerate(got):
            nets[i][k][take] = one[take]
            shares[i][k][take] = share[take]
    out = []
    for i in range(count):
        level = smooth_sureness(shares[i], there, s)
        ok = there & np.isfinite(nets[i]).all(-1)
        out.append(dict(net=nets[i], there=ok, sureness=level,
                        sure=ok & (level >= (s.sure_first if i == 0 else s.sure_second))))
    return out
