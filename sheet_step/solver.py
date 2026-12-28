"""Compiles solver.c once with the system's C compiler and calls it."""
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_library = None


def _build():
    source = os.path.join(_HERE, 'solver.c')
    with open(source, 'rb') as f:
        text = f.read()
    key = hashlib.sha256(text + platform.platform().encode() + platform.machine().encode()).hexdigest()[:16]
    folder = os.path.join(tempfile.gettempdir(), f'sheet_step_{os.getuid()}')
    os.makedirs(folder, mode=0o700, exist_ok=True)
    if os.stat(folder).st_uid != os.getuid():
        raise RuntimeError(f'{folder} belongs to somebody else')
    target = os.path.join(folder, f'solver_{key}.so')
    if os.path.exists(target):
        return target
    compiler = os.environ.get('CC') or shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')
    if not compiler:
        raise RuntimeError('sheet-step needs a C compiler (cc, gcc or clang). On a Mac: xcode-select --install')
    part = f'{target}.{os.getpid()}'
    base = [compiler, '-O3', '-ffast-math', '-fPIC', '-shared', '-o', part, source, '-lm']
    for extra in (['-march=native'], ['-mcpu=native'], []):       # the first one the compiler knows
        done = subprocess.run(base[:1] + extra + base[1:], capture_output=True, text=True)
        if done.returncode == 0:
            os.replace(part, target)
            return target
    raise RuntimeError('solver.c could not be compiled:\n' + done.stderr[-2000:])


def library():
    global _library
    if _library is None:
        _library = ctypes.CDLL(_build())
    return _library


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def sample_map(bits, table, first, count, points, normals, first_depth, depths):
    points = np.ascontiguousarray(points, np.float32)
    normals = np.ascontiguousarray(normals, np.float32)
    out = np.zeros((len(points), depths), np.uint8)
    library().sample_map(_p(bits), _p(table), _p(first), _p(count), _p(points), _p(normals),
                         ctypes.c_int64(len(points)), ctypes.c_float(first_depth), ctypes.c_int(depths), _p(out))
    return out


def lay_sheets(cost, bend, gap, sweeps, window, free, overlap, rho):
    """cost [H, W, K, L] and bend [H, W], both over the temperature -> depth class and share [H, W, K]"""
    H, W, K, L = cost.shape
    if L > 256:
        raise ValueError('at most 256 depth classes')
    cost = np.ascontiguousarray(cost, np.float32)
    bend = np.ascontiguousarray(bend, np.float32)
    messages = [np.zeros_like(cost) for _ in range(3)]
    depth = np.zeros((H, W, K), np.float32)
    share = np.zeros((H, W, K), np.float32)
    i, f = ctypes.c_int, ctypes.c_float
    library().lay_sheets(_p(cost), *(_p(m) for m in messages), i(H), i(W), i(K), i(L), _p(bend), i(gap),
                         i(sweeps), i(window), i(free), f(overlap), f(rho), _p(depth), _p(share))
    return depth, share
