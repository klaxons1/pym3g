"""Material Class"""

from struct import unpack, pack
from pym3g.util import obj2str
from pym3g.data.color import Color
from pym3g.objects.object3d import Object3D


class Material(Object3D):
    """
    An Appearance component encapsulating material attributes for lighting computations
    """

    HAS_REFS = False

    def __init__(self):
        super().__init__()
        self.ambient_color = Color([0.2, 0.2, 0.2, 0.0])
        self.diffuse_color = Color([0.8, 0.8, 0.8, 1.0])
        self.emissive_color = Color([0.0, 0.0, 0.0, 0.0])
        self.specular_color = Color([0.0, 0.0, 0.0, 0.0])
        self.shininess = 0.0
        self.vertex_color_tracking_enabled = False

    def __str__(self):
        return obj2str(
            "Material",
            [
                ("Ambient Color", self.ambient_color),
                ("Diffuse Color", self.diffuse_color),
                ("Emissive Color", self.emissive_color),
                ("Specular Color", self.specular_color),
                ("Shininess", self.shininess),
                ("Vertex Color Tracking Enabled", self.vertex_color_tracking_enabled),
            ],
        ) + super().inherited_str()

    def read(self, reader, objects=None):
        super().read(reader, objects)
        self.ambient_color = Color(unpack("<3B", reader.read(3)))
        self.diffuse_color = Color(unpack("<4B", reader.read(4)))
        self.emissive_color = Color(unpack("<3B", reader.read(3)))
        self.specular_color = Color(unpack("<3B", reader.read(3)))
        (self.shininess, self.vertex_color_tracking_enabled) = unpack(
            "<f?", reader.read(5)
        )

    def update_ref(self, objects):
        super().update_ref(objects)

    def write(self, writer):
        super().write(writer)
        writer.write(pack("<3B", *self.ambient_color.to_list(3)))
        writer.write(pack("<4B", *self.diffuse_color.to_list(4)))
        writer.write(pack("<3B", *self.emissive_color.to_list(3)))
        writer.write(pack("<3B", *self.specular_color.to_list(3)))
        writer.write(pack("<f?", self.shininess, self.vertex_color_tracking_enabled))

    # -- animation (mirrors javax.microedition.m3g.Material) ----------------
    def update_property(self, property_id, values):
        from pym3g.objects.animation_track import AnimationTrack
        if property_id == AnimationTrack.AMBIENT_COLOR:
            self.ambient_color.rgb = [max(0, min(255, round(v * 255))) for v in values[:3]]
        elif property_id == AnimationTrack.DIFFUSE_COLOR:
            rgb = [max(0, min(255, round(v * 255))) for v in values[:3]]
            a = round(values[3] * 255) if len(values) >= 4 else self.diffuse_color.a
            self.diffuse_color = Color(rgb + [max(0, min(255, a))])
        elif property_id == AnimationTrack.EMISSIVE_COLOR:
            self.emissive_color.rgb = [max(0, min(255, round(v * 255))) for v in values[:3]]
        elif property_id == AnimationTrack.SPECULAR_COLOR:
            self.specular_color.rgb = [max(0, min(255, round(v * 255))) for v in values[:3]]
        elif property_id == AnimationTrack.SHININESS:
            self.shininess = values[0]
        else:
            super().update_property(property_id, values)