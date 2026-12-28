"""Reads a surface map (1 = on a papyrus sheet, 0 = not) from an OME-Zarr folder or its web address.

Zarr version 2 with chunk files is read, the format of the maps on the Vesuvius Challenge's public bucket.
Only the chunks near the sheet are fetched. With a cache folder they are kept there as a small zarr of their own,
so a second run needs no network."""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np

from . import solver

BLOCK = 64
_local = threading.local()


class ZarrLevel:
    """one resolution level: chunk files from disk or over http(s), read only"""

    def __init__(self, place, level='0', cache=None, connections=24):
        self.web = place.startswith(('http://', 'https://'))
        self.place = place.rstrip('/') + '/' + str(level)
        self.cache = os.path.join(cache, str(level)) if cache else None
        self.pool = ThreadPoolExecutor(connections)
        self.fetched = 0
        self.lock = threading.Lock()
        text = self._read('.zarray')
        if text is None:
            raise FileNotFoundError(f'{self.place}/.zarray not found. A zarr of version 2 is needed: give the folder '
                                    'that holds the levels 0, 1, 2 ..')
        meta = json.loads(text)
        if meta.get('order', 'C') != 'C' or meta.get('filters'):
            raise ValueError('only C order without filters is supported')
        self.shape = tuple(meta['shape'])
        self.chunks = tuple(meta['chunks'])
        self.dtype = np.dtype(meta['dtype'])
        self.fill = meta.get('fill_value') or 0
        self.separator = meta.get('dimension_separator', '.')
        self.codec = numcodecs.get_codec(meta['compressor']) if meta.get('compressor') else None

    def _read(self, name):
        if self.cache:
            for path in (os.path.join(self.cache, name), os.path.join(self.cache, name + '.absent')):
                if os.path.exists(path):
                    with open(path, 'rb') as f:
                        return None if path.endswith('.absent') else f.read()
        if not self.web:
            path = os.path.join(self.place, name)
            if not os.path.exists(path):
                return None
            with open(path, 'rb') as f:
                return f.read()
        data = self._get(f'{self.place}/{name}')
        if self.cache:
            path = os.path.join(self.cache, name + ('.absent' if data is None else ''))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            part = f'{path}.{os.getpid()}.{threading.get_ident()}'
            with open(part, 'wb') as f:
                f.write(data or b'')
            os.replace(part, path)
        return data

    def _get(self, url):
        import requests
        if not hasattr(_local, 'session'):
            _local.session = requests.Session()
        trouble = None
        for attempt in range(6):
            try:
                r = _local.session.get(url, timeout=60)
                if r.status_code in (403, 404):
                    return None
                r.raise_for_status()
                with self.lock:
                    self.fetched += len(r.content)
                return r.content
            except requests.RequestException as e:
                trouble = e
                time.sleep(.5 * 2 ** attempt)
        raise ConnectionError(f'{url}: {trouble}')

    def chunk(self, index):
        """one chunk as an array, or None if it isn't stored (all fill value)"""
        raw = self._read(self.separator.join(map(str, index)))
        if raw is None:
            return None
        data = self.codec.decode(raw) if self.codec else raw
        return np.frombuffer(data, self.dtype).reshape(self.chunks)

    def read(self, low, high):
        """the box low .. high (z, y, x), fill value outside"""
        low, high = np.asarray(low), np.asarray(high)
        out = np.full(tuple(high - low), self.fill, self.dtype)
        a, b = np.maximum(low, 0), np.minimum(high, self.shape)
        if (b <= a).any():
            return out
        first, last = a // self.chunks, (b - 1) // self.chunks
        wanted = [tuple(int(v) for v in first + i) for i in np.ndindex(*(last - first + 1))]
        for index, data in zip(wanted, self.pool.map(self.chunk, wanted)):
            if data is None:
                continue
            start = np.array(index) * self.chunks
            u, v = np.maximum(a, start), np.minimum(b, start + self.chunks)
            out[tuple(slice(p, q) for p, q in zip(u - low, v - low))] = \
                data[tuple(slice(p, q) for p, q in zip(u - start, v - start))]
        return out


class SurfaceMap:
    """the blocks of the map near one tile, kept in memory as bits. level = a ZarrLevel"""

    def __init__(self, level):
        self.level = level
        self.number = {}                                  # block -> its number, -1 = empty, -2 = outside the scan
        self.bits = np.zeros((0, BLOCK ** 3 // 8), np.uint8)
        self.used = 0

    def blocks_along(self, points, directions, low, high):
        """all blocks touched by the columns points + directions * (low .. high), with 8 voxels to spare"""
        found = set()
        for d in np.arange(low, high + 16, 16.):
            z = np.floor(points + directions * min(d, high) + .5).astype(np.int64).reshape(-1, 3)
            for corner in np.ndindex(2, 2, 2):
                b = (z + (np.array(corner) * 2 - 1) * 8) >> 6
                found.update(map(tuple, _unique_rows(b)))
        return [b for b in found if min(b) >= 0]

    def _keep(self, block, data):
        if not data.any():
            self.number[block] = -1
            return
        if self.used == len(self.bits):
            more = np.zeros((max(512, len(self.bits) * 3 // 2), self.bits.shape[1]), np.uint8)
            more[:self.used] = self.bits
            self.bits = more
        self.bits[self.used] = np.packbits(data > 0)
        self.number[block] = self.used
        self.used += 1

    def load(self, blocks):
        """fetches what isn't there yet, chunk by chunk"""
        new, by_chunk = [], {}
        size = np.array(self.level.chunks)
        for b in blocks:
            if b in self.number:
                continue
            low = np.array(b) * BLOCK
            if (low >= self.level.shape).any():
                self.number[b] = -2
                continue
            new.append(b)
            high = np.minimum(low + BLOCK, self.level.shape)
            for i in np.ndindex(*((high - 1) // size - low // size + 1)):
                by_chunk.setdefault(tuple(int(v) for v in low // size + i), []).append(b)
        waiting = {b: 0 for b in new}
        for parts in by_chunk.values():
            for b in parts:
                waiting[b] += 1
        half = {}
        todo = sorted(by_chunk)
        for start in range(0, len(todo), 32):             # few chunks in memory at a time
            some = todo[start:start + 32]
            for index, data in zip(some, self.level.pool.map(self.level.chunk, some)):
                origin = np.array(index) * size
                for b in by_chunk[index]:
                    if data is not None:
                        low = np.array(b) * BLOCK
                        u, v = np.maximum(low, origin), np.minimum(low + BLOCK, origin + size)
                        block = half.setdefault(b, np.zeros((BLOCK,) * 3, np.uint8))
                        block[tuple(slice(p, q) for p, q in zip(u - low, v - low))] = \
                            data[tuple(slice(p, q) for p, q in zip(u - origin, v - origin))] > 0
                    waiting[b] -= 1
                    if waiting[b] == 0:
                        self._keep(b, half.pop(b, np.zeros(1, np.uint8)))

    def along(self, points, directions, first_depth, depths):
        """[points, depths]: 1 = on a sheet, 0 = not, 2 = no data"""
        keys = np.array(list(self.number))
        first = keys.min(0).astype(np.int32)
        count = (keys.max(0) - first + 1).astype(np.int32)
        table = np.full(tuple(count), -2, np.int32)
        table[tuple((keys - first).T)] = list(self.number.values())
        return solver.sample_map(self.bits, table, first, count, points, directions, first_depth, depths)


def _unique_rows(a):
    low = a.min(0)
    span = a.max(0) - low + 1
    code = np.unique(np.ravel_multi_index(tuple((a - low).T), tuple(span)))
    return (np.stack(np.unravel_index(code, tuple(span)), -1) + low).tolist()
