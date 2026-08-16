"""Object3D Class"""

from struct import unpack, pack
from pym3g.util import obj2str, deref_from_file, verify_ref
from pym3g.objects.object import ObjectM3G

class Object3D(ObjectM3G):
    """
    An abstract base class for all objects that can be part of a 3D world
    """

    HAS_REFS = True

    def __init__(self):
        self.user_id = 0
        self.animation_tracks_idx = []
        self.animation_tracks = []
        self.user_parameters = {}
        # Back references to objects that animate this one (see KEmulator
        # Object3D.references); populated lazily by add_animation_track.
        self.references = []

    def __str__(self):
        return obj2str(
            "Object3D",
            [
                ("User ID", self.user_id),
                ("Animation Tracks", self.animation_tracks_idx),
                ("User Parameters", self.user_parameters),
            ],
        )
    
    def inherited_str(self):
        if (self.user_id != 0
            or self.animation_tracks_idx != []
            or self.user_parameters != {}):
            return "From " + Object3D.__str__(self)
        return "From Object3D: default values\n"

    def read(self, reader, objects=None):
        """Read object data from an input stream"""
        self.user_id, at_count = unpack("<II", reader.read(8))
        if at_count > 0:
            for _ in range(at_count):
                self.animation_tracks_idx.append(unpack("<I", reader.read(4))[0])
        up_count = unpack("<I", reader.read(4))[0]
        if up_count > 0:
            for _ in range(up_count):
                pid, psz = unpack("<II", reader.read(8))
                self.user_parameters[pid] = reader.read(psz)
        
        # importing here to evade import loop
        from pym3g.objects.animation_track import AnimationTrack 
        deref_from_file(self, "animation_tracks", AnimationTrack, self.animation_tracks_idx, objects)

    def update_ref(self, objects):
        self.animation_tracks_idx = []
        child_idx = []
        this_idx = 0
        for i, o in enumerate(objects):
            if o == self:
                this_idx = i+1
            for at in self.animation_tracks:
                if o == at:
                    self.animation_tracks_idx.append(i+1)
                    child_idx.append(i+1)
        verify_ref(self, this_idx, child_idx)

    # -- animation track management ------------------------------------------
    def add_reference(self, obj):
        """Record that *obj* references this object (mirrors KEmulator)."""
        if obj is not None and obj not in self.references:
            self.references.append(obj)

    def remove_reference(self, obj):
        if obj is not None and obj in self.references:
            self.references.remove(obj)

    def add_animation_track(self, track):
        """Attach an AnimationTrack to this object (raises if incompatible)."""
        from pym3g.objects.animation_track import AnimationTrack
        if not isinstance(track, AnimationTrack):
            raise TypeError("Expected AnimationTrack, got %s" % type(track).__name__)
        if track not in self.animation_tracks and track.check_compatible(self):
            # Keep tracks ordered by target property id (matches KEmulator).
            for i, existing in enumerate(self.animation_tracks):
                if existing.property_id > track.property_id:
                    self.animation_tracks.insert(i, track)
                    break
            else:
                self.animation_tracks.append(track)
            self.add_reference(track)
        else:
            raise ValueError("Incompatible or duplicate AnimationTrack")

    def get_animation_track(self, index):
        return self.animation_tracks[index]

    def get_animation_track_count(self):
        return len(self.animation_tracks)

    def remove_animation_track(self, track):
        if track in self.animation_tracks:
            self.animation_tracks.remove(track)
            self.remove_reference(track)

    # -- animation evaluation ------------------------------------------------
    def animate(self, world_time):
        """
        Evaluate every animation track attached to this object (and recursively
        to objects that reference it) at the given world time.

        Returns the time (in sequence-time units) until the next sample of any
        contributing track must be re-evaluated, or ``2**31 - 1`` if the object
        is fully static. Mirrors ``Object3D.animate`` in KEmulator.
        """
        next_sample = self.animation(world_time)
        for ref in self.references:
            next_sample = min(next_sample, ref.animate(world_time))
        return next_sample

    def animation(self, world_time):
        """Evaluate only this object's own tracks (no recursion)."""
        next_sample = 2 ** 31 - 1
        i = 0
        n = len(self.animation_tracks)
        while i < n:
            track = self.animation_tracks[i]
            property_id = track.property_id
            values = [0.0] * track.keyframe_sequence.component_count
            weight_time = [0.0, 0.0]
            total_weight = 0.0
            while True:
                track.get_contribution(world_time, values, weight_time)
                total_weight += weight_time[0]
                next_sample = min(next_sample, int(weight_time[1]))
                i += 1
                if i == n or self.animation_tracks[i].property_id != property_id:
                    break
            if total_weight > 0.0:
                self.update_property(property_id, values)
        return next_sample

    def update_property(self, property_id, values):
        """
        Apply animated *values* to the property identified by *property_id*.

        Sub classes override this to react to animation. The base
        implementation raises, mirroring KEmulator's "Invalid animation target
        property!" error.
        """
        raise NotImplementedError(
            "Object type %s does not support animation property %d"
            % (type(self).__name__, property_id)
        )

    def write(self, writer):
        """Write object data to an output stream"""
        writer.write(pack(
            "<II",
            self.user_id, 
            len(self.animation_tracks_idx)
            ))
        if len(self.animation_tracks_idx) > 0:
            for track in self.animation_tracks_idx:
                writer.write(pack("<I", track))
        writer.write(pack("<I", len(self.user_parameters)))
        if len(self.user_parameters) > 0:
            for pid, pval in self.user_parameters.items():
                writer.write(pack("<II", pid, len(pval)))
                writer.write(pval)
