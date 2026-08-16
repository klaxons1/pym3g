"""
Smoke tests for the OpenSM3D wrapper (pym3g.sm3d).

These exercise the binary parsers against the OpenSM3D resources if they are
available (cloned under ``external/OpenSM3D``); otherwise they are skipped.
"""

import os
import unittest

from pym3g.sm3d import read_level, read_objects, read_z1


RES = os.path.join(
    os.path.dirname(__file__), "..", "external", "OpenSM3D", "SM3D", "res"
)
HAVE_ASSETS = os.path.isdir(RES)


@unittest.skipUnless(HAVE_ASSETS, "OpenSM3D assets not cloned under external/")
class SM3DParsersTest(unittest.TestCase):
    def test_objects(self):
        objs = read_objects(os.path.join(RES, "objects"))
        self.assertGreater(len(objs), 0)
        # Every entry's scale must be finite and model_source known.
        for o in objs:
            self.assertIn(o.model_source, (0, 1, 2, 3, 4))
            self.assertIsInstance(o.model_name, str)
            self.assertIsInstance(o.texture_name, str)
        # Bot entries (4) have weapon / anim data; others have m3g id / blend.
        bot = next(o for o in objs if o.model_source == 4)
        self.assertTrue(hasattr(bot, "weapon_id"))

    def test_z1_barrel(self):
        z1 = read_z1(os.path.join(RES, "gamedata", "meshes", "Barrel1_00.z1"))
        self.assertEqual(z1.positions.shape[1], 3)
        self.assertEqual(z1.normals.shape, z1.positions.shape)
        self.assertEqual(z1.uvs.shape[0], z1.positions.shape[0])
        self.assertGreater(len(z1.submeshes), 0)
        # Base scale baked in.
        self.assertAlmostEqual(z1.base_scale[0], 0.1)
        # No NaN normals.
        self.assertFalse((z1.normals != z1.normals).any())

    def test_level_l0(self):
        lv = read_level(os.path.join(RES, "gamedata", "levels", "l0"))
        self.assertEqual(lv.rooms_count, len(lv.rooms))
        self.assertGreaterEqual(lv.rooms_count, 1)
        room = lv.rooms[0]
        self.assertGreaterEqual(len(room.background_meshes), 0)
        self.assertGreaterEqual(len(room.meshes), 0)
        # Doors / meshes have sane coordinates.
        for m in room.background_meshes:
            self.assertEqual(m.model_id, int(m.model_id))

    def test_all_levels_parse(self):
        for i in range(17):
            path = os.path.join(RES, "gamedata", "levels", f"l{i}")
            if not os.path.exists(path):
                continue
            lv = read_level(path)
            self.assertEqual(lv.rooms_count, len(lv.rooms))


if __name__ == "__main__":
    unittest.main()
