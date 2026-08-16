"""
Tests for the runtime layer added from KEmulator: matrix/quaternion math,
keyframe sampling, the animation engine and scene-graph helpers.

Run with:  python tests/test_runtime.py
"""

import math
import os
import tempfile
import unittest

from pym3g.file import M3GFile
from pym3g.transform import Transform
from pym3g.quaternion import Quaternion
from pym3g.objects.header import Header
from pym3g.objects.node import Node
from pym3g.objects.group import Group
from pym3g.objects.world import World
from pym3g.objects.material import Material
from pym3g.objects.keyframe_sequence import KeyframeSequence
from pym3g.objects.animation_controller import AnimationController
from pym3g.objects.animation_track import AnimationTrack
from pym3g.objects.external_reference import ExternalReference


def make_track(ks, prop, controller=None):
    at = AnimationTrack()
    at.property_id = prop
    at.keyframe_sequence = ks
    at.animation_controller = controller or AnimationController()
    return at


class TestQuaternion(unittest.TestCase):
    def test_angle_axis_roundtrip(self):
        q = Quaternion().set_angle_axis(90, 0, 0, 1)
        aa = [0.0, 0.0, 0.0, 1.0]
        q.get_angle_axis(aa)
        self.assertAlmostEqual(aa[0], 90.0, places=3)
        self.assertAlmostEqual(aa[3], 1.0, places=3)

    def test_normalize(self):
        q = Quaternion(1, 2, 3, 4)
        q.normalize()
        self.assertAlmostEqual(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w, 1.0, places=6)

    def test_slerp_midpoint(self):
        a = Quaternion(0, 0, 0, 1)
        b = Quaternion().set_angle_axis(90, 0, 0, 1)
        r = Quaternion().slerp(0.5, a, b)
        aa = [0.0, 0.0, 0.0, 1.0]
        r.get_angle_axis(aa)
        self.assertAlmostEqual(aa[0], 45.0, places=3)

    def test_mul_identity(self):
        q = Quaternion().set_angle_axis(60, 1, 0, 0)
        r = Quaternion(q).mul(Quaternion(0, 0, 0, 1))  # multiply by identity
        self.assertAlmostEqual(r.x, q.x, places=5)
        self.assertAlmostEqual(r.w, q.w, places=5)


class TestTransform(unittest.TestCase):
    def test_identity_translate(self):
        t = Transform().set_identity()
        t.post_translate(1, 2, 3)
        self.assertEqual(t.transform_point(0, 0, 0), (1.0, 2.0, 3.0, 1.0))

    def test_invert_translate(self):
        t = Transform().set_identity()
        t.post_translate(5, 0, 0)
        t.invert()
        self.assertEqual(t.transform_point(5, 0, 0), (0.0, 0.0, 0.0, 1.0))

    def test_scale(self):
        t = Transform().set_identity()
        t.post_scale(2, 3, 4)
        self.assertEqual(t.transform_point(1, 1, 1), (2.0, 3.0, 4.0, 1.0))

    def test_invert_identity(self):
        t = Transform().set_identity()
        t.invert()
        self.assertEqual(t, Transform().set_identity())

    def test_rotate_z_90(self):
        # Mirrors KEmulator's matrix convention exactly.
        t = Transform().set_identity()
        t.post_rotate(90, 0, 0, 1)
        p = t.transform_point(1, 0, 0)
        self.assertAlmostEqual(p[0], 0.0, places=4)
        self.assertAlmostEqual(abs(p[1]), 1.0, places=4)


class TestKeyframeSequence(unittest.TestCase):
    def _linear(self):
        ks = KeyframeSequence()
        ks.interpolation = KeyframeSequence.LINEAR
        ks.repeat_mode = KeyframeSequence.CONSTANT
        ks.encoding = 0
        ks.duration = 1000
        ks.valid_range_first = 0
        ks.valid_range_last = 1
        ks.component_count = 1
        ks.keyframe_count = 2
        ks.time = [0, 1000]
        ks.vector_value = [(0.0,), (10.0,)]
        return ks

    def test_linear_mid(self):
        ks = self._linear()
        out = [0.0]
        self.assertEqual(ks.sample(500, out), 1)
        self.assertAlmostEqual(out[0], 5.0, places=4)

    def test_constant_clamp_before(self):
        ks = self._linear()
        out = [0.0]
        ks.sample(-100, out)
        self.assertAlmostEqual(out[0], 0.0, places=4)

    def test_step(self):
        ks = self._linear()
        ks.interpolation = KeyframeSequence.STEP
        out = [0.0]
        ks.sample(999, out)
        self.assertAlmostEqual(out[0], 0.0, places=4)

    def test_slerp(self):
        ks = KeyframeSequence()
        ks.interpolation = KeyframeSequence.SLERP
        ks.repeat_mode = KeyframeSequence.CONSTANT
        ks.encoding = 0
        ks.duration = 1000
        ks.valid_range_first = 0
        ks.valid_range_last = 1
        ks.component_count = 4
        ks.keyframe_count = 2
        ks.time = [0, 1000]
        ks.vector_value = [(0, 0, 0, 1), (0, 0, 0.7071, 0.7071)]
        out = [0.0, 0.0, 0.0, 0.0]
        ks.sample(500, out)
        self.assertAlmostEqual(out[2], 0.3827, places=3)
        self.assertAlmostEqual(out[3], 0.9239, places=3)

    def test_spline_squad_runs(self):
        for interp in (KeyframeSequence.SPLINE, KeyframeSequence.SQUAD):
            ks = KeyframeSequence()
            ks.interpolation = interp
            ks.repeat_mode = KeyframeSequence.LOOP
            ks.encoding = 0
            ks.duration = 1000
            ks.valid_range_first = 0
            ks.valid_range_last = 3
            ks.component_count = 4
            ks.keyframe_count = 4
            ks.time = [0, 333, 666, 999]
            ks.vector_value = [(0, 0, 0, 1), (0, 0, 0.5, 0.866),
                               (0, 0, 0.866, 0.5), (0, 0, 1, 0)]
            out = [0.0, 0.0, 0.0, 0.0]
            nxt = ks.sample(500, out)
            self.assertIsInstance(nxt, int)
            if interp == KeyframeSequence.SQUAD:
                # SQUAD (spherical) keeps the quaternion unit-length.
                mag = math.sqrt(sum(v * v for v in out))
                self.assertAlmostEqual(mag, 1.0, places=3)
            else:
                # SPLINE interpolates each component independently, so the
                # result is not generally unit-length.
                self.assertTrue(all(math.isfinite(v) for v in out))

    def test_loop_wrap(self):
        ks = self._linear()
        ks.repeat_mode = KeyframeSequence.LOOP
        out = [0.0]
        ks.sample(1500, out)  # 1500 % 1000 == 500
        self.assertAlmostEqual(out[0], 5.0, places=4)


class TestAnimationController(unittest.TestCase):
    def test_position_and_speed(self):
        c = AnimationController()
        c.set_active_interval(0, 1000)
        c.set_speed(2.0, 0)
        c.set_position(0.0, 0)
        self.assertAlmostEqual(c.get_position(250), 500.0, places=3)

    def test_is_active(self):
        c = AnimationController()
        c.set_active_interval(100, 200)
        self.assertFalse(c.is_active(50))
        self.assertTrue(c.is_active(150))
        self.assertFalse(c.is_active(200))

    def test_weight(self):
        c = AnimationController()
        c.set_weight(0.5)
        self.assertAlmostEqual(c.get_weight(), 0.5)


class TestAnimationTrack(unittest.TestCase):
    def test_check_compatible(self):
        node = Node()
        ks = KeyframeSequence()
        ks.component_count = 3
        at = AnimationTrack()
        at.keyframe_sequence = ks
        at.property_id = AnimationTrack.TRANSLATION
        self.assertTrue(at.check_compatible(node))
        mat = Material()
        at.property_id = AnimationTrack.DIFFUSE_COLOR
        ks.component_count = 3
        self.assertTrue(at.check_compatible(mat))
        self.assertFalse(at.check_compatible(node))

    def test_contribution(self):
        ks = KeyframeSequence()
        ks.interpolation = KeyframeSequence.LINEAR
        ks.repeat_mode = KeyframeSequence.CONSTANT
        ks.encoding = 0
        ks.duration = 1000
        ks.valid_range_first = 0
        ks.valid_range_last = 1
        ks.component_count = 1
        ks.keyframe_count = 2
        ks.time = [0, 1000]
        ks.vector_value = [(0.0,), (10.0,)]
        c = AnimationController()
        c.set_active_interval(0, 1000)
        c.set_speed(1.0, 0)
        c.set_position(0.0, 0)
        c.set_weight(1.0)
        at = make_track(ks, AnimationTrack.AMBIENT_COLOR, c)
        out = [0.0]
        wt = [0.0, 0.0]
        at.get_contribution(500, out, wt)
        self.assertAlmostEqual(out[0], 5.0, places=4)
        self.assertAlmostEqual(wt[0], 1.0)


class TestAnimate(unittest.TestCase):
    def test_node_translation(self):
        node = Node()
        node.has_component_transform = True
        node.translation = (0.0, 0.0, 0.0)
        ks = KeyframeSequence()
        ks.interpolation = KeyframeSequence.LINEAR
        ks.repeat_mode = KeyframeSequence.CONSTANT
        ks.encoding = 0
        ks.duration = 1000
        ks.valid_range_first = 0
        ks.valid_range_last = 1
        ks.component_count = 3
        ks.keyframe_count = 2
        ks.time = [0, 1000]
        ks.vector_value = [(0, 0, 0), (0, 10, 0)]
        c = AnimationController()
        c.set_active_interval(0, 1000)
        c.set_speed(1.0, 0)
        c.set_position(0.0, 0)
        node.add_animation_track(make_track(ks, AnimationTrack.TRANSLATION, c))
        node.animate(500)
        self.assertAlmostEqual(node.translation[1], 5.0, places=3)

    def test_node_alpha(self):
        node = Node()
        ks = KeyframeSequence()
        ks.interpolation = KeyframeSequence.LINEAR
        ks.repeat_mode = KeyframeSequence.CONSTANT
        ks.encoding = 0
        ks.duration = 1000
        ks.valid_range_first = 0
        ks.valid_range_last = 1
        ks.component_count = 1
        ks.keyframe_count = 2
        ks.time = [0, 1000]
        ks.vector_value = [(1.0,), (0.0,)]
        c = AnimationController()
        c.set_active_interval(0, 1000)
        c.set_speed(1.0, 0)
        c.set_position(0.0, 0)
        node.add_animation_track(make_track(ks, AnimationTrack.ALPHA, c))
        node.animate(500)
        self.assertAlmostEqual(node.alpha_factor, 0.5, places=3)


class TestSceneGraph(unittest.TestCase):
    def _world(self):
        grp = Group()
        child = Group()
        grp.children = [child]
        w = World()
        w.children = [grp]
        return w, grp, child

    def test_composite_transform(self):
        node = Node()
        node.has_component_transform = True
        node.translation = (1.0, 2.0, 3.0)
        t = node.get_composite_transform()
        self.assertEqual(t.transform_point(0, 0, 0), (1.0, 2.0, 3.0, 1.0))

    def test_transform_to(self):
        w, grp, child = self._world()
        for o in (w, grp, child):
            pass
        # build parents manually (read() would do this automatically)
        grp.parent = w
        child.parent = grp
        t = Transform()
        self.assertTrue(child.get_transform_to(w, t))
        # child is at the world origin here, so identity
        self.assertEqual(t.transform_point(1, 1, 1), (1.0, 1.0, 1.0, 1.0))

    def test_transform_to_different_roots(self):
        a = Node()
        b = Node()
        t = Transform()
        self.assertFalse(a.get_transform_to(b, t))


class TestRoundTrip(unittest.TestCase):
    def _build(self):
        from pym3g.objects.vertex_array import VertexArray
        from pym3g.objects.vertex_buffer import VertexBuffer
        from pym3g.objects.appearance import Appearance
        from pym3g.objects.mesh import Mesh
        from pym3g.objects.triangle_strip_array import TriangleStripArray

        va = VertexArray(numVertices=3, numComponents=3, componentSize=1)
        va.encoding = 0
        va.vertices = [0, 0, 0, 1, 0, 0, 0, 1, 0]
        vb = VertexBuffer()
        vb.positions = va
        app = Appearance()
        tsa = TriangleStripArray()
        tsa.encoding = 0
        tsa.start_index = 0
        tsa.indices = []
        tsa.strip_lengths = [3]
        mesh = Mesh()
        mesh.vertex_buffer = vb
        mesh.submesh_count = 1
        mesh.index_buffer = [tsa]
        mesh.appearance = [app]
        grp = Group()
        grp.children = [mesh]
        w = World()
        w.children = [grp]
        return [Header(), va, vb, tsa, app, mesh, grp, w]

    def test_roundtrip(self):
        objs = self._build()
        f = M3GFile()
        data = f.set_objects(objs, None)
        f2 = M3GFile()
        f2.read_bytes(data)
        self.assertEqual(len(f2.objects), len(objs))
        w2 = f2.objects[-1]
        self.assertEqual(type(w2.children[0]).__name__, "Group")
        mesh2 = f2.objects[5]
        self.assertEqual(type(mesh2.vertex_buffer).__name__, "VertexBuffer")
        # parents wired
        self.assertIs(w2.children[0].parent, w2)


class TestFileAnimate(unittest.TestCase):
    def _animated_file(self):
        from pym3g.objects.keyframe_sequence import KeyframeSequence
        from pym3g.objects.animation_controller import AnimationController
        from pym3g.objects.animation_track import AnimationTrack
        from pym3g.objects.group import Group

        ks = KeyframeSequence()
        ks.interpolation = KeyframeSequence.LINEAR
        ks.repeat_mode = KeyframeSequence.CONSTANT
        ks.encoding = 0
        ks.duration = 1000
        ks.valid_range_first = 0
        ks.valid_range_last = 1
        ks.component_count = 3
        ks.keyframe_count = 2
        ks.time = [0, 1000]
        ks.vector_value = [(0, 0, 0), (0, 10, 0)]
        c = AnimationController()
        c.set_active_interval(0, 1000)
        c.set_speed(1.0, 0)
        c.set_position(0.0, 0)
        grp = Group()
        grp.has_component_transform = True
        at = AnimationTrack()
        at.property_id = AnimationTrack.TRANSLATION
        at.keyframe_sequence = ks
        at.animation_controller = c
        grp.add_animation_track(at)
        f = M3GFile()
        return f.set_objects([Header(), ks, c, at, grp], None)

    def test_file_animate(self):
        data = self._animated_file()
        f2 = M3GFile()
        f2.read_bytes(data)
        grp2 = f2.objects[4]
        self.assertEqual(grp2.translation, (0.0, 0.0, 0.0))
        nxt = f2.animate(500)
        self.assertAlmostEqual(grp2.translation[1], 5.0, places=3)
        self.assertEqual(nxt, 1)


class TestExternalReference(unittest.TestCase):
    def test_resolve(self):
        from pym3g.objects.vertex_array import VertexArray
        va = VertexArray(numVertices=1, numComponents=3, componentSize=1)
        va.encoding = 0
        va.vertices = [0, 0, 0]
        child = M3GFile()
        child_data = child.set_objects([Header(), va], None)

        d = tempfile.mkdtemp()
        child_path = os.path.join(d, "child.m3g")
        with open(child_path, "wb") as fp:
            fp.write(child_data)

        er = ExternalReference()
        er.uri = child_path
        parent = M3GFile()
        parent_data = parent.set_objects([Header(), er], None)
        p = M3GFile()
        p.read_bytes(parent_data)
        resolved = p.resolve_external_references()
        self.assertEqual(len(resolved), 1)
        (ref,) = list(resolved)
        self.assertEqual(len(ref.resolved_objects), 2)
        os.remove(child_path)
        os.rmdir(d)


if __name__ == "__main__":
    unittest.main(verbosity=2)
