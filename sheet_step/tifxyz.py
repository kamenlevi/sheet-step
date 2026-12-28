"""Reads and writes tifxyz folders: x.tif, y.tif, z.tif (one value a node, -1 = no papyrus) and meta.json."""
import json
import os

import numpy as np
import tifffile


def read(folder):
    """-> net [rows, columns, 3] as z, y, x; there [rows, columns]; meta"""
    if folder.startswith(('http://', 'https://')):
        folder = _fetch(folder)
    net = np.stack([tifffile.imread(os.path.join(folder, f'{a}.tif')).astype(np.float32) for a in 'zyx'], -1)
    path = os.path.join(folder, 'meta.json')
    meta = {}
    if os.path.exists(path):
        with open(path) as f:
            meta = json.load(f)
    return net, np.isfinite(net).all(-1) & (net > 0).all(-1), meta


def _fetch(address):
    import tempfile
    import requests
    folder = tempfile.mkdtemp(prefix='tifxyz_')
    for name in ('x.tif', 'y.tif', 'z.tif', 'meta.json'):
        r = requests.get(address.rstrip('/') + '/' + name, timeout=60)
        r.raise_for_status()
        with open(os.path.join(folder, name), 'wb') as f:
            f.write(r.content)
    return folder


def write(folder, net, there, scale=(.05, .05), name=None):
    os.makedirs(folder, exist_ok=True)
    out = np.where(there[..., None], net, -1).astype(np.float32)
    for i, a in enumerate('zyx'):
        tifffile.imwrite(os.path.join(folder, f'{a}.tif'), out[..., i], compression='zlib')
    points = net[there][:, ::-1].astype(float)
    meta = dict(bbox=[points.min(0).tolist(), points.max(0).tolist()], format='tifxyz', scale=list(scale),
                type='seg', uuid=name or os.path.basename(folder.rstrip('/')))
    with open(os.path.join(folder, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
