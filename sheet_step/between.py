"""A sheet between two known ones.

One step is laid from each side towards the other, neither knowing of the other. Ground is called safe where both
answers lie within 4 voxels of each other and their middle keeps 10 voxels or more from both known sheets.
It doesn't tell whether ONE sheet or TWO lie between the known ones: that was tried and isn't noticed well enough."""
import numpy as np
from scipy.spatial import cKDTree

from .compare import Known
from .geometry import fill_holes, normals, refine
from .settings import Settings
from .step import step_sheet

AGREE, APART = 4., 10.


def beside(net, points, directions, reach=60.):
    """signed distance from points to a net along the directions; inf where it isn't there"""
    dense = refine(net, 4).reshape(-1, 3)
    dense = dense[np.isfinite(dense).all(1)]
    tree = cKDTree(dense)
    out = np.full(len(points), np.inf)
    for h in np.arange(-reach, reach + 1, 4.):             # walk along the direction, take the nearest crossing
        d, j = tree.query(points + directions * h, distance_upper_bound=7.)
        f = np.flatnonzero(np.isfinite(d))
        w = dense[j[f]] - points[f]
        k = (w * directions[f]).sum(1)
        side = np.sqrt(np.maximum((w ** 2).sum(1) - k * k, 0))
        near = side <= 5
        f, k = f[near], k[near]
        better = np.abs(k) < np.abs(out[f])
        out[f[better]] = k[better]
    return out


def towards(net, there, other):
    """+1 or -1: which way along the net's normals the other points lie"""
    n = normals(fill_holes(net, there), 3.)[there]
    d, j = cKDTree(other).query(net[there], distance_upper_bound=90.)
    f = np.isfinite(d)
    if not f.any():
        raise ValueError('the two sheets are nowhere within 90 voxels of each other')
    share = float((((other[j[f]] - net[there][f]) * n[f]).sum(1) > 0).mean())
    if .1 < share < .9:
        raise ValueError('the second sheet lies partly on one side of the first and partly on the other')
    return 1. if share > .5 else -1.


def join(from_a, from_b, side, a, b):
    """from_a, from_b: the nets laid from each side; a, b: the known sheets as Known. Rows and columns of A"""
    have = np.isfinite(from_a).all(-1)
    up = normals(fill_holes(from_a, have), 1.) * side
    k = np.full(have.shape, np.inf)
    k[have] = beside(from_b, from_a[have], up[have])
    met = np.isfinite(k)
    middle = np.where(met[..., None], from_a + up * (np.where(met, k, 0) / 2)[..., None], np.nan)
    agree = have & (np.abs(k) <= AGREE)
    far = np.ones(have.shape, bool)
    for known in (a, b):
        gap = known.miss(middle.reshape(-1, 3)).reshape(have.shape)
        far &= np.isfinite(gap) & (gap >= APART)
    return middle, agree, agree & far


def between(net_a, there_a, net_b, there_b, open_surface, s=Settings(), say=lambda text: None):
    """-> dict(net, there, agree, safe) on the rows and columns of sheet A"""
    side = towards(net_a, there_a, net_b[there_b])
    close = there_b & np.isfinite(_distance(net_b, there_b, net_a[there_a], 90.))
    r, c = np.flatnonzero(close.any(1)), np.flatnonzero(close.any(0))
    k = (slice(max(r[0] - 8, 0), r[-1] + 9), slice(max(c[0] - 8, 0), c[-1] + 9))
    net_b, there_b = net_b[k], there_b[k]
    back = towards(net_b, there_b, net_a[there_a])
    say('from the first sheet')
    a = step_sheet(net_a, there_a, side, open_surface, s, 1, say)[0]
    say('from the second sheet')
    b = step_sheet(net_b, there_b, back, open_surface, s, 1, say)[0]
    middle, agree, safe = join(a['net'], b['net'], side, Known(net_a, there_a), Known(net_b, there_b))
    ok = there_a & np.isfinite(middle).all(-1)
    return dict(net=middle, there=ok, agree=agree & there_a, safe=safe & there_a)


def _distance(net, there, points, reach):
    out = np.full(there.shape, np.inf)
    out[there] = cKDTree(points).query(net[there], distance_upper_bound=reach)[0]
    return out
