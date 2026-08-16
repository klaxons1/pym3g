"""Transformable Class"""

from struct import unpack, pack
from pym3g.objects.object3d import Object3D
from pym3g.util import obj2str
from pym3g.data.matrix import Matrix


class Transformable(Object3D):
    """
    An abstract base class for Node and Texture2D, defining common methods
    for manipulating node and texture transformations
    """

    HAS_REFS = False

    def __init__(self):
        super().__init__()
        self.has_component_transform = None
        self.translation = (0, 0, 0)
        self.scale = (1, 1, 1)
        self.orientation_angle = 0
        self.orientation_axis = (0,0,1)
        self.has_general_transform = None
        self.matrix = Matrix.identity()

    def __str__(self):
        return obj2str(
            "Transformable",
            [
                #("Has Component Transform", self.has_component_transform),
                ("Translation", self.translation),
                ("Scale", self.scale),
                ("Orientation Angle", self.orientation_angle),
                ("Orientation Axis", self.orientation_axis),
                #("Has General Transform", self.has_general_transform),
                ("Transform", self.matrix),
            ],
        ) + super().inherited_str()
    
    def inherited_str(self):
        if (self.has_component_transform != None
            or self.translation != (0, 0, 0)
            or self.scale != (1, 1, 1)
            or self.orientation_angle != 0
            or self.orientation_axis != None
            or self.has_general_transform != None
            or self.matrix != Matrix.identity()
            ):
                return "From " + Transformable.__str__(self)
        return "From Transformable: default values"    
    
    def read(self, reader, objects=None):
        super().read(reader, objects)
        self.has_component_transform = unpack("<?", reader.read(1))[0]
        if self.has_component_transform:
            self.translation = unpack("<3f", reader.read(12))
            self.scale = unpack("<3f", reader.read(12))
            self.orientation_angle = unpack("<f", reader.read(4))[0]
            self.orientation_axis = unpack("<3f", reader.read(12))
        self.has_general_transform = unpack("<?", reader.read(1))[0]
        if self.has_general_transform:
            self.matrix = Matrix(unpack("<16f", reader.read(64)))

    def update_ref(self, objects):
        super().update_ref(objects)

    def write(self, writer):
        super().write(writer)
        writer.write(pack("<?", self.has_component_transform))
        if (self.has_component_transform and self.translation is not None 
            and self.scale is not None and self.orientation_axis is not None):
            writer.write(pack("<3f", *self.translation))
            writer.write(pack("<3f", *self.scale))
            writer.write(pack("<f", self.orientation_angle))
            writer.write(pack("<3f", *self.orientation_axis))
        writer.write(pack("<?", self.has_general_transform))
        if self.has_general_transform and self.matrix:
            writer.write(pack("<16f", *self.matrix.elements))

    # -- transform convenience (mirrors javax.microedition.m3g.Transformable) -
    def get_composite_transform(self, out=None):
        """
        Build the full local transform (T * R * S * general) into *out* and
        return it. Mirrors ``Transformable.getCompositeTransform``.
        """
        from pym3g.quaternion import Quaternion
        from pym3g.transform import Transform
        from pym3g.data.matrix import Matrix
        t = out if out is not None else Transform()
        t.set_identity()
        t.post_translate(*self.translation)
        q = Quaternion().set_angle_axis(self.orientation_angle, *self.orientation_axis)
        t.post_rotate_quat(q.x, q.y, q.z, q.w)
        t.post_scale(*self.scale)
        if self.has_general_transform and self.matrix is not None:
            t.post_multiply(Transform(self.matrix.elements))
        return t

    def get_transform(self, out=None):
        from pym3g.transform import Transform
        t = out if out is not None else Transform()
        if self.has_general_transform and self.matrix is not None:
            t.set(self.matrix.elements)
        else:
            t.set_identity()
        return t

    def set_transform(self, transform):
        from pym3g.data.matrix import Matrix
        self.has_general_transform = True
        self.matrix = Matrix(list(transform.m))

    def update_property(self, property_id, values):
        from pym3g.objects.animation_track import AnimationTrack
        from pym3g.quaternion import Quaternion
        if property_id == AnimationTrack.ORIENTATION:
            q = Quaternion(values[0], values[1], values[2], values[3]).normalize()
            aa = [0.0, 0.0, 0.0, 1.0]
            q.get_angle_axis(aa)
            self.orientation_angle = aa[0]
            self.orientation_axis = (aa[1], aa[2], aa[3])
        elif property_id == AnimationTrack.SCALE:
            if len(values) == 1:
                self.scale = (values[0], values[0], values[0])
            else:
                self.scale = (values[0], values[1], values[2])
        elif property_id == AnimationTrack.TRANSLATION:
            self.translation = (values[0], values[1], values[2])
        else:
            super().update_property(property_id, values)