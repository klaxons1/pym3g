"""Animation Track Class"""

from struct import unpack, pack
from pym3g.util import obj2str, const2str, deref_from_file, verify_ref
from pym3g.objects.object3d import Object3D
from pym3g.objects.keyframe_sequence import KeyframeSequence
from pym3g.objects.animation_controller import AnimationController


class AnimationTrack(Object3D):
    """
    Associates a KeyframeSequence with an AnimationController and an animatable
    property
    """
    # Properties (page 32 in documentation)
    ALPHA = 256
    AMBIENT_COLOR = 257
    COLOR = 258
    CROP = 259
    DENSITY = 260
    DIFFUSE_COLOR = 261
    EMISSIVE_COLOR = 262
    FAR_DISTANCE = 263
    FIELD_OF_VIEW = 264
    INTENSITY = 265
    MORPH_WEIGHTS = 266
    NEAR_DISTANCE = 267
    ORIENTATION = 268
    PICKABILITY = 269
    SCALE = 270
    SHININESS = 271
    SPECULAR_COLOR = 272
    SPOT_ANGLE = 273
    SPOT_EXPONENT = 274
    TRANSLATION = 275
    VISIBILITY = 276

    HAS_REFS = True

    def __init__(self):
        super().__init__()
        self.keyframe_sequence_idx = None
        self.keyframe_sequence: KeyframeSequence = None
        self.animation_controller_idx = None
        self.animation_controller: AnimationController = None
        self.property_id = None

    def __str__(self):
        return obj2str(
            "AnimationTrack",
            [
                ("Keyframe Sequence", self.keyframe_sequence_idx),
                ("Animation Controller", self.animation_controller_idx),
                ("Property ID", const2str(self.property_id) + " (%d)" % self.property_id),
            ],
        ) + super().inherited_str()

    def read(self, reader, objects=None):
        super().read(reader, objects)
        (self.keyframe_sequence_idx, self.animation_controller_idx, self.property_id) = unpack(
            "<3I", reader.read(12)
        )
        
        deref_from_file(self, "keyframe_sequence", KeyframeSequence, self.keyframe_sequence_idx, objects)
        deref_from_file(self, "animation_controller", AnimationController, self.animation_controller_idx, objects)
  
    def update_ref(self, objects):
        super().update_ref(objects)
        self.keyframe_sequence_idx = 0
        self.animation_controller_idx = 0
        child_idx = []
        this_idx = 0
        for i, o in enumerate(objects):
            if o == self:
                this_idx = i+1
            if o == self.keyframe_sequence:
                self.keyframe_sequence_idx = i+1
                child_idx.append(i+1)
            if o == self.animation_controller:
                self.animation_controller_idx = i+1
                child_idx.append(i+1)

        verify_ref(self, this_idx, child_idx)

    # -- track API (mirrors javax.microedition.m3g.AnimationTrack) ----------
    def get_target_property(self):
        return self.property_id

    def get_animation_property(self):
        return self.property_id

    def get_keyframe_sequence(self):
        return self.keyframe_sequence

    def get_controller(self):
        return self.animation_controller

    def set_controller(self, controller):
        if self.animation_controller is not None:
            self.remove_reference(self.animation_controller)
        self.animation_controller = controller
        self.add_reference(controller)

    def get_contribution(self, world_time, out, weight_time):
        """
        Accumulate this track's contribution at *world_time* into *out*.

        *out* and *weight_time* are mutated in place (``weight_time[0]`` is the
        accumulated weight, ``weight_time[1]`` the time until the next sample).
        Mirrors ``AnimationTrack.getContribution`` from KEmulator.
        """
        if self.animation_controller is not None and self.animation_controller.is_active(world_time):
            components = [0.0] * self.keyframe_sequence.component_count
            keyframe_pos = self.animation_controller.get_position(world_time)
            time_to_end = self.keyframe_sequence.sample(keyframe_pos, components)
            weight = self.animation_controller.get_weight()
            for i in range(len(components)):
                out[i] += components[i] * weight
            weight_time[0] = weight
            weight_time[1] = min(time_to_end, self.animation_controller.time_to_deactivation(world_time))
        else:
            weight_time[0] = 0.0
            if self.animation_controller is None:
                weight_time[1] = 2 ** 31 - 1
            else:
                weight_time[1] = max(1, self.animation_controller.time_to_activation(world_time))

    @staticmethod
    def _is_valid_property_id(property_id):
        return 256 <= property_id <= 276

    @staticmethod
    def _is_valid_component_count(property_id, component_count):
        return {
            AnimationTrack.ALPHA: component_count == 1,
            AnimationTrack.AMBIENT_COLOR: component_count == 3,
            AnimationTrack.COLOR: component_count == 3,
            AnimationTrack.CROP: component_count in (2, 4),
            AnimationTrack.DENSITY: component_count == 1,
            AnimationTrack.DIFFUSE_COLOR: component_count == 3,
            AnimationTrack.EMISSIVE_COLOR: component_count == 3,
            AnimationTrack.FAR_DISTANCE: component_count == 1,
            AnimationTrack.FIELD_OF_VIEW: component_count == 1,
            AnimationTrack.INTENSITY: component_count == 1,
            AnimationTrack.MORPH_WEIGHTS: True,
            AnimationTrack.NEAR_DISTANCE: component_count == 1,
            AnimationTrack.ORIENTATION: component_count == 4,
            AnimationTrack.PICKABILITY: component_count == 1,
            AnimationTrack.SCALE: component_count in (1, 3),
            AnimationTrack.SHININESS: component_count == 1,
            AnimationTrack.SPECULAR_COLOR: component_count == 3,
            AnimationTrack.SPOT_ANGLE: component_count == 1,
            AnimationTrack.SPOT_EXPONENT: component_count == 1,
            AnimationTrack.TRANSLATION: component_count == 3,
            AnimationTrack.VISIBILITY: component_count == 1,
        }.get(property_id, False)

    def check_compatible(self, o):
        """Return True if this track's property can target object *o*."""
        from pym3g.objects.node import Node
        from pym3g.objects.background import Background
        from pym3g.objects.material import Material
        from pym3g.objects.vertex_buffer import VertexBuffer
        from pym3g.objects.light import Light
        from pym3g.objects.camera import Camera
        from pym3g.objects.fog import Fog
        from pym3g.objects.texture2d import Texture2D
        from pym3g.objects.sprite import Sprite
        from pym3g.objects.morphing_mesh import MorphingMesh
        from pym3g.objects.transformable import Transformable

        if not self._is_valid_property_id(self.property_id):
            return False
        if not self._is_valid_component_count(self.property_id, self.keyframe_sequence.component_count):
            return False
        return {
            AnimationTrack.ALPHA: isinstance(o, (Node, Background, Material, VertexBuffer)),
            AnimationTrack.AMBIENT_COLOR: isinstance(o, Material),
            AnimationTrack.COLOR: isinstance(o, (Light, Background, Fog, Texture2D, VertexBuffer)),
            AnimationTrack.CROP: isinstance(o, (Sprite, Background)),
            AnimationTrack.DENSITY: isinstance(o, Fog),
            AnimationTrack.DIFFUSE_COLOR: isinstance(o, Material),
            AnimationTrack.EMISSIVE_COLOR: isinstance(o, Material),
            AnimationTrack.FAR_DISTANCE: isinstance(o, (Camera, Fog)),
            AnimationTrack.FIELD_OF_VIEW: isinstance(o, Camera),
            AnimationTrack.INTENSITY: isinstance(o, Light),
            AnimationTrack.MORPH_WEIGHTS: isinstance(o, MorphingMesh),
            AnimationTrack.NEAR_DISTANCE: isinstance(o, (Camera, Fog)),
            AnimationTrack.ORIENTATION: isinstance(o, Transformable),
            AnimationTrack.PICKABILITY: isinstance(o, Node),
            AnimationTrack.SCALE: isinstance(o, Transformable),
            AnimationTrack.SHININESS: isinstance(o, Material),
            AnimationTrack.SPECULAR_COLOR: isinstance(o, Material),
            AnimationTrack.SPOT_ANGLE: isinstance(o, Light),
            AnimationTrack.SPOT_EXPONENT: isinstance(o, Light),
            AnimationTrack.TRANSLATION: isinstance(o, Transformable),
            AnimationTrack.VISIBILITY: isinstance(o, Node),
        }.get(self.property_id, False)

    def write(self, writer):
        super().write(writer)
        writer.write(
            pack("<3I", 
                self.keyframe_sequence_idx, 
                self.animation_controller_idx, 
                self.property_id
            )
        )