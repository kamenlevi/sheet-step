"""Holds a new sheet against a traced one, node by node.

A node of the start sheet counts if the known sheet stands over it. The new sheet is right there if the point it
gives for that node lies within 6 voxels of the known sheet, measured along the known sheet's own normal at its
nearest node, which may lie 16 voxels sideways at most. Not laid = wrong.

The blind copy is the start sheet pushed outward by ONE gap: the middle distance of the known sheet, which nobody
could know beforehand. A stepping program has to beat it."""
import numpy as np
from scipy.spatial import cKDTree

RIGHT = 6.0


def strict_normals(net, there):
    """unit normals where a node and its four neighbours exist"""
    net = net.astype(np.float32)
    n = np.zeros_like(net)
    g = np.cross(net[2:, 1:-1] - net[:-2, 1:-1], net[1:-1, 2:] - net[1:-1, :-2])
    ok = there[2:, 1:-1] & there[:-2, 1:-1] & there[1:-1, 2:] & there[1:-1, :-2] & there[1:-1, 1:-1]
    n[1:-1, 1:-1] = g / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-6) * ok[..., None]
    return n, np.pad(ok, 1)


class Known:
    """a traced sheet, ready to be asked for distances"""

    def __init__(self, net, there):
        n, ok = strict_normals(net, there)
        self.points, self.normals = net[ok].astype(np.float32), n[ok]
        self.tree = cKDTree(self.points)

    def gap(self, points, normals, reach=90.):
        """distance from start nodes to this sheet along the START's normals; nan where it doesn't stand over them"""
        d, j = self.tree.query(points, distance_upper_bound=reach)
        out = np.full(len(points), np.nan)
        f = np.isfinite(d)
        w = self.points[j[f]] - points[f]
        k = (w * self.normals[j[f]]).sum(1)
        c = np.abs((normals[f] * self.normals[j[f]]).sum(1))
        side = np.sqrt(np.maximum((w ** 2).sum(1) - k * k, 0))
        out[f] = np.where((side < 16) & (c > .8),
                          np.abs(k) / np.maximum(c, .5) * np.sign((w * normals[f]).sum(1)), np.nan)
        return out

    def miss(self, points):
        """how far points lie from this sheet along ITS normals; inf where there is none beside them"""
        out = np.full(len(points), np.inf)
        g = np.isfinite(points).all(1)
        d, j = self.tree.query(points[g])
        w = points[g] - self.points[j]
        k = (w * self.normals[j]).sum(1)
        side = np.sqrt(np.maximum((w ** 2).sum(1) - k * k, 0))
        out[g] = np.where(side <= 16, np.abs(k), np.inf)
        return out


def compare(start, there, side, new, known, sure=None):
    """start, new: nets with the same rows and columns; known: a Known -> maps on the start grid and shares"""
    n, ok = strict_normals(start, there)
    points, direction = start[ok].astype(np.float32), n[ok] * side
    gap = known.gap(points, direction)
    covered = np.isfinite(gap)
    if not covered.any():
        raise ValueError('the known sheet stands over no node of the start sheet')
    miss = known.miss(new[ok])[covered]
    blind = np.abs(gap[covered] - np.median(gap[covered]))

    def on_grid(values):
        out = np.full(there.shape, np.nan)
        flat = np.full(len(points), np.nan)
        flat[covered] = np.minimum(values, 99)
        out[ok] = flat
        return out

    result = dict(nodes=int(covered.sum()), right=float((miss <= RIGHT).mean()),
                  right_within_4=float((miss <= 4).mean()), blind_copy=float((blind <= RIGHT).mean()),
                  gap=float(np.median(gap[covered])))
    if sure is not None:
        s = sure[ok][covered]
        result.update(sure_area=float(s.mean()), right_where_sure=float((miss[s] <= RIGHT).mean()) if s.any() else None,
                      right_elsewhere=float((miss[~s] <= RIGHT).mean()) if (~s).any() else None,
                      sure_nodes=int(s.sum()), sure_right=int((miss[s] <= RIGHT).sum()))
    return result, on_grid(miss), on_grid(blind)
