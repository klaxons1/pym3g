"""Node Class"""

from struct import unpack, pack
from pym3g.objects.transformable import Transformable
from pym3g.util import obj2str



class Node(Transformable):
    """
    An abstract base class for all scene graph nodes
    """

    # Alignment targets (mirrors javax.microedition.m3g.Node)
    NONE = 144
    ORIGIN = 145
    X_AXIS = 146
    Y_AXIS = 147
    Z_AXIS = 148

    HAS_REFS = False

    def __init__(self):
        super().__init__()
        self.parent = None
        self.enable_rendering = True
        self.enable_picking = True
        self.alpha_factor = 1.0
        self.scope = 0xffffffff
        self.has_alignment = None
        self.z_target = None
        self.y_target = None
        self.z_reference = None
        self.y_reference = None

    def __str__(self):
        return obj2str(
            "Node",
            [
                ("Enable Rendering", self.enable_rendering),
                ("Enable Picking", self.enable_picking),
                ("Alpha Factor", self.alpha_factor),
                ("Scope", hex(self.scope)),
                ("Has Alignment", self.has_alignment),
                ("Z Target", self.z_target),
                ("Y Target", self.y_target),
                ("Z Reference", self.z_reference),
                ("Y Reference", self.y_reference),
            ],
        ) + super().inherited_str()
    
    def inherited_str(self):
        if (self.enable_rendering != True
            or self.enable_picking != True
            or self.alpha_factor != 1.0
            or self.scope != -1
            or self.has_alignment != None
            or self.z_target != None
            or self.y_target != None
            or self.z_reference != None
            or self.y_reference != None):
                return "From " + Node.__str__(self)
        return "From Node:\n\tdefault values"

    def read(self, reader, objects=None):
        super().read(reader, objects)
        (
            self.enable_rendering,
            self.enable_picking,
            self.alpha_factor,
            self.scope,
            self.has_alignment,
        ) = unpack("<??BI?", reader.read(8))
        if self.has_alignment:
            (
                self.z_target,
                self.y_target, 
                self.z_reference, 
                self.y_reference
                ) = unpack("<BBII", reader.read(10)
            )
        self.alpha_factor = self.alpha_factor / 255.0

    def update_ref(self, objects):
        super().update_ref(objects)

    def write(self, writer):
        super().write(writer)
        writer.write(pack( # line 79
                "<??BI?", 
                self.enable_rendering,
                self.enable_picking,
                int(self.alpha_factor * 255 + 0.5),
                self.scope,
                self.has_alignment,    
                ))
        if self.has_alignment:
            writer.write(pack(
                "<BBII",
                self.z_target, 
                self.y_target, 
                self.z_reference, 
                self.y_reference
                ))

    # -- scene graph helpers (mirrors javax.microedition.m3g.Node) ----------
    def get_root(self):
        node = self
        while node.parent is not None:
            node = node.parent
        return node

    def get_depth(self):
        node = self
        depth = 0
        while node.parent is not None:
            node = node.parent
            depth += 1
        return depth

    def set_alignment(self, z_ref, z_target, y_ref, y_target):
        if not (Node.NONE <= z_target <= Node.Z_AXIS and Node.NONE <= y_target <= Node.Z_AXIS):
            raise ValueError("Alignment target must be NONE..Z_AXIS")
        if z_ref is y_ref and z_target == y_target and y_target != Node.NONE:
            raise ValueError("(zRef == yRef) && (zTarget == yTarget != NONE)")
        if z_ref is self or y_ref is self:
            raise ValueError("zRef or yRef is this Node")
        self.z_target = z_target
        self.y_target = y_target
        self.z_reference = z_ref
        self.y_reference = y_ref
        self.has_alignment = True

    def get_alignment_target(self, axis):
        if axis not in (Node.Z_AXIS, Node.Y_AXIS):
            raise ValueError("axis must be Y_AXIS or Z_AXIS")
        return self.z_target if axis == Node.Z_AXIS else self.y_target

    def get_alignment_reference(self, axis):
        if axis not in (Node.Z_AXIS, Node.Y_AXIS):
            raise ValueError("axis must be Y_AXIS or Z_AXIS")
        return self.z_reference if axis == Node.Z_AXIS else self.y_reference

    def get_transform_to(self, target, transform):
        """
        Compute the transform mapping this node's coordinate system to
        *target*'s and store it in *transform* (a ``Transform``). Returns True
        on success (same root) or False otherwise. Mirrors ``Node.getTransformTo``.
        """
        from pym3g.transform import Transform
        if target is None or transform is None:
            raise ValueError("get_transform_to() needs a target and a Transform")
        tmp = Transform()
        trans_this = Transform()
        trans_target = Transform()
        if self.get_root() is not target.get_root():
            return False
        root_this = self
        root_target = target
        depth_this = self.get_depth()
        depth_target = target.get_depth()
        while depth_this > depth_target:
            root_this.get_composite_transform(tmp)
            trans_this.pre_multiply(tmp)
            depth_this -= 1
            root_this = root_this.parent
        while depth_target > depth_this:
            root_target.get_composite_transform(tmp)
            trans_target.pre_multiply(tmp)
            depth_target -= 1
            root_target = root_target.parent
        while root_this is not root_target:
            root_this.get_composite_transform(tmp)
            trans_this.pre_multiply(tmp)
            root_this = root_this.parent
            root_target.get_composite_transform(tmp)
            trans_target.pre_multiply(tmp)
            root_target = root_target.parent
        trans_target.invert()
        trans_target.post_multiply(trans_this)
        transform.set(trans_target)
        return True

    def update_property(self, property_id, values):
        from pym3g.objects.animation_track import AnimationTrack
        if property_id == AnimationTrack.ALPHA:
            self.alpha_factor = max(0.0, min(1.0, values[0]))
        elif property_id == AnimationTrack.PICKABILITY:
            self.enable_picking = values[0] >= 0.5
        elif property_id == AnimationTrack.VISIBILITY:
            self.enable_rendering = values[0] >= 0.5
        else:
            super().update_property(property_id, values)