"""Small geometry on nets of nodes: arrays [rows, columns, 3] holding z, y, x in voxels."""
import numpy as np
from scipy import ndimage


def smooth_net(net, width):
    if not width:
        return net
    return np.stack([ndimage.gaussian_filter(net[..., i], width, mode='nearest') for i in range(3)], -1)


def normals(net, smoothing):
    """unit normals of the smoothed net"""
    e = np.pad(smooth_net(net, smoothing), ((1, 1), (1, 1), (0, 0)), mode='reflect', reflect_type='odd')
    n = np.cross(e[2:, 1:-1] - e[:-2, 1:-1], e[1:-1, 2:] - e[1:-1, :-2])
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def fill_holes(net, there):
    """a smooth continuation where nodes are missing: a curved plane plus the smoothed rest of the nodes nearby"""
    if there.all():
        return net.astype(np.float64)
    net = np.where(there[..., None], net, 0.).astype(np.float64)
    H, W = there.shape
    grid = np.stack(np.meshgrid(np.arange(H), np.arange(W), indexing='ij'), -1).astype(float)
    q = (grid - [H / 2, W / 2]) / max(H, W)
    r, c = q[..., 0], q[..., 1]
    terms = np.stack([np.ones_like(r), r, c, r ** 2, c ** 2, r * c], -1)
    trend = terms @ np.linalg.lstsq(terms[there], net[there], rcond=None)[0]
    rest = np.where(there[..., None], net - trend, 0.)
    out = rest.copy()
    for s in (16., 8., 4., 2., 1.):                      # the finest width that still reaches known nodes wins
        weight = ndimage.gaussian_filter(there.astype(float), s, mode='nearest')
        value = smooth_net(rest, s) / np.maximum(weight, 1e-6)[..., None]
        use = ~there & (weight > .05)
        out[use] = value[use]
    return out + trend


def refine(a, f):
    """f columns per node spacing, straight lines between the nodes; a is [H, W] or [H, W, n]"""
    H, W = a.shape[:2]
    r, c = np.linspace(0, H - 1, (H - 1) * f + 1), np.linspace(0, W - 1, (W - 1) * f + 1)
    i, j = np.minimum(r.astype(int), H - 2), np.minimum(c.astype(int), W - 2)
    u, v = (r - i)[:, None], (c - j)[None]
    if a.ndim == 3:
        u, v = u[..., None], v[..., None]
    return (a[i][:, j] * (1 - v) + a[i][:, j + 1] * v) * (1 - u) \
        + (a[i + 1][:, j] * (1 - v) + a[i + 1][:, j + 1] * v) * u


def outward_side(net, there, centre):
    """+1 if the net's normals point away from the scroll's axis (centre = y, x), else -1; and how clearly:
    the share of nodes that say so"""
    n = normals(fill_holes(net, there), 3.)[there][:, 1:]
    away = net[there][:, 1:] - np.asarray(centre, float)
    share = float(((n * away).sum(1) > 0).mean())
    return (1., share) if share >= .5 else (-1., 1 - share)
