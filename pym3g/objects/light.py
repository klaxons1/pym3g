"""Light Class"""

from struct import unpack, pack
from pym3g.util import obj2str, const2str
from pym3g.data.color import Color
from pym3g.objects.node import Node


class Light(Node):
    """
    A scene graph node that represents different kinds of light sources
    """
    AMBIENT = 128
    DIRECTIONAL = 129
    OMNI = 130
    SPOT = 131

    HAS_REFS = False

    def __init__(self):
        super().__init__()
        self.attenuation_constant = 1.0
        self.attenuation_linear = 1.0
        self.attenuation_quadratic = 1.0
        self.color = Color([0, 0, 0, 0])
        self.mode = Light.DIRECTIONAL
        self.intensity = 1.0
        self.spot_angle = 45
        self.spot_exponent = 0.0

    def __str__(self):
        return obj2str(
            "Light",
            [
                ("Attenuation Constant", self.attenuation_constant),
                ("Attenuation Linear", self.attenuation_linear),
                ("Attenuation Quadratic", self.attenuation_quadratic),
                ("Color", self.color),
                ("Mode", const2str(self.mode) + " (%d)" % self.mode),
                ("Intensity", self.intensity),
                ("Spot Angle", self.spot_angle),
                ("Spot Exponent", self.spot_exponent),
            ],
        ) + super().inherited_str()

    def read(self, reader, objects=None):
        super().read(reader, objects)
        (
            self.attenuation_constant,
            self.attenuation_linear,
            self.attenuation_quadratic,
        ) = unpack("<3f", reader.read(12))
        self.color = Color(unpack("<4B", reader.read(4)))
        (self.intensity, self.spot_angle, self.spot_exponent) = unpack(
            "<3f", reader.read(12)
        )

    def update_ref(self, objects):
        super().update_ref(objects)

    def write(self, writer):
        super().write(writer)
        writer.write(pack(
            "<3f",
            self.attenuation_constant,
            self.attenuation_linear,
            self.attenuation_quadratic,
        ))
        writer.write(pack("<4B", *self.color.to_list(4)))
        writer.write(pack(
            "<3f",
            self.intensity,
            self.spot_angle,
            self.spot_exponent
        ))

    # -- animation (mirrors javax.microedition.m3g.Light) -------------------
    def update_property(self, property_id, values):
        from pym3g.objects.animation_track import AnimationTrack
        if property_id == AnimationTrack.COLOR:
            self.color.rgb = [max(0, min(255, round(v * 255))) for v in values[:3]]
        elif property_id == AnimationTrack.INTENSITY:
            self.intensity = values[0]
        elif property_id == AnimationTrack.SPOT_ANGLE:
            self.spot_angle = values[0]
        elif property_id == AnimationTrack.SPOT_EXPONENT:
            self.spot_exponent = values[0]
        else:
            super().update_property(property_id, values)

