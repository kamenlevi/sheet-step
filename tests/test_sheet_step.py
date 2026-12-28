"""python -m unittest discover tests      (about 20 seconds, no download)"""
import json
import os
import sys
import tempfile
import unittest

import numcodecs
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'examples')]
import made_up_roll                                                         # noqa: E402
from sheet_step import Settings, SurfaceMap, ZarrLevel, step_sheet, tifxyz  # noqa: E402
from sheet_step.between import between                                      # noqa: E402
from sheet_step.compare import Known, compare                               # noqa: E402


class Files(unittest.TestCase):
    def test_tifxyz_comes_back(self):
        net = np.random.default_rng(1).uniform(10, 900, (7, 9, 3)).astype(np.float32)
        there = np.ones((7, 9), bool)
        there[2, 3:5] = False
        with tempfile.TemporaryDirectory() as d:
            tifxyz.write(d + '/a.tifxyz', net, there)
            got, ok, _ = tifxyz.read(d + '/a.tifxyz')
        self.assertTrue((ok == there).all())
        self.assertTrue((got[ok] == net[ok]).all())

    def test_map_is_read_at_any_chunk_size(self):
        rng = np.random.default_rng(2)
        size, chunk = (150, 170, 130), 48
        data = (rng.random(size) < .3).astype(np.uint8)
        codec = numcodecs.Blosc('zstd', 1)
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(d + '/0')
            with open(d + '/0/.zarray', 'w') as f:
                json.dump(dict(zarr_format=2, shape=size, chunks=[chunk] * 3, dtype='|u1', order='C', filters=None,
                               fill_value=0, compressor=codec.get_config(), dimension_separator='.'), f)
            for i in np.ndindex(4, 4, 3):
                part = np.zeros((chunk,) * 3, np.uint8)
                got = data[tuple(slice(a * chunk, (a + 1) * chunk) for a in i)]
                part[tuple(slice(0, n) for n in got.shape)] = got
                with open(d + '/0/' + '.'.join(map(str, i)), 'wb') as f:
                    f.write(codec.encode(part))
            level = ZarrLevel(d)
            self.assertTrue((level.read((5, 60, 0), (140, 170, 130)) == data[5:140, 60:170]).all())
            surface = SurfaceMap(level)
            at = rng.uniform(5, 120, (500, 3))
            ahead = np.tile([[1., 0, 0]], (500, 1))
            surface.load(surface.blocks_along(at, ahead, 0, 40))
            got = surface.along(at, ahead, 0, 40)
        z = np.floor(at[:, :1].astype(np.float32) + np.arange(40) + .5).astype(int)
        y, x = np.floor(at[:, 1:].astype(np.float32) + .5).astype(int).T
        inside = z < 150
        self.assertTrue((got[inside] == data[z, y[:, None], x[:, None]][inside]).all() if inside.all() else
                        (got[inside] == data[np.minimum(z, 149), y[:, None], x[:, None]][inside]).all())


class Roll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        made_up_roll.make(cls.folder.name, nodes=36, seed=5)
        cls.level = ZarrLevel(cls.folder.name + '/map.zarr')
        cls.true = [tifxyz.read(f'{cls.folder.name}/true_{k}.tifxyz')[:2] for k in range(9)]

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def lay(self, start, side, **changed):
        return step_sheet(*self.true[start], side, lambda: SurfaceMap(self.level), Settings(**changed))

    def test_two_steps_each_way(self):
        out = 1. if (np.cross(self.true[4][0][20, 10] - self.true[4][0][10, 10],
                              self.true[4][0][10, 20] - self.true[4][0][10, 10])
                     * (self.true[5][0][10, 10] - self.true[4][0][10, 10])).sum() > 0 else -1.
        for side, way in ((out, 1), (-out, -1)):
            for i, r in enumerate(self.lay(4, side), 1):
                q = compare(*self.true[4], side, r['net'], Known(*self.true[4 + way * i]), r['sure'])[0]
                self.assertGreater(q['right'], .95, (way, i))
        wrong = compare(*self.true[4], -out, r['net'], Known(*self.true[3]))[0]
        self.assertLess(wrong['right'], .3)                # the second sheet isn't mistaken for the first

    def test_between_two_known_sheets(self):
        r = between(*self.true[3], *self.true[5], lambda: SurfaceMap(self.level))
        miss = Known(*self.true[4]).miss(r['net'][r['safe']])
        self.assertGreater(r['safe'].mean(), .3)
        self.assertGreater((miss <= 6).mean(), .95)

    def test_tiles_give_the_same_sheet(self):
        whole, tiled = self.lay(2, 1.), self.lay(2, 1., tile=26, tile_overlap=16)
        gap = np.linalg.norm(whole[0]['net'] - tiled[0]['net'], axis=-1)
        self.assertLess(np.median(gap), .5)
        self.assertGreater((gap < 3).mean(), .95)

    def test_a_hole_in_the_sheet_stays_a_hole(self):
        net, there = self.true[2]
        there = there.copy()
        there[10:14, 10:14] = False
        r = step_sheet(net, there, 1., lambda: SurfaceMap(self.level))[0]
        self.assertFalse(r['there'][10:14, 10:14].any())
        self.assertFalse(r['sure'][10:14, 10:14].any())


if __name__ == '__main__':
    unittest.main()
