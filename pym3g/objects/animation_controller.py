"""Animation Controller Class"""

from struct import unpack, pack
from pym3g.util import obj2str
from pym3g.objects.object3d import Object3D


class AnimationController(Object3D):
    """
    Controls the position, speed and weight of an animation sequence
    """

    def __init__(self):
        super().__init__()
        self.speed = 1.0
        self.weight = 1.0
        self.active_interval_start = 0
        self.active_interval_end = 0
        self.reference_sequence_time = 0
        self.reference_world_time = 0

    def __str__(self):
        return obj2str(
            "AnimationController",
            [
                ("Speed", self.speed),
                ("Weight", self.weight),
                ("Active Interval Start", self.active_interval_start),
                ("Active Interval End", self.active_interval_end),
                ("Reference Sequence Time", self.reference_sequence_time),
                ("Reference World Time", self.reference_world_time),
            ],
        ) + super().inherited_str()

    def read(self, reader, objects=None):
        super().read(reader, objects)
        (
            self.speed,
            self.weight,
            self.active_interval_start,
            self.active_interval_end,
            self.reference_sequence_time,
            self.reference_world_time,
        ) = unpack("<ffIIfI", reader.read(24))
        
    def update_ref(self, objects):
        super().update_ref(objects)

    # -- controller API (mirrors javax.microedition.m3g.AnimationController) --
    def set_active_interval(self, start, end):
        if start > end:
            raise ValueError("Active interval start must be <= end")
        self.active_interval_start = start
        self.active_interval_end = end

    def get_active_interval_start(self):
        return self.active_interval_start

    def get_active_interval_end(self):
        return self.active_interval_end

    def set_speed(self, speed, world_time):
        self.reference_sequence_time = self.get_position(world_time)
        self.reference_world_time = world_time
        self.speed = speed

    def get_speed(self):
        return self.speed

    def set_position(self, sequence_time, world_time):
        self.reference_sequence_time = sequence_time
        self.reference_world_time = world_time

    def get_position(self, world_time):
        return self.reference_sequence_time + self.speed * (world_time - self.reference_world_time)

    def get_ref_world_time(self):
        return self.reference_world_time

    def set_weight(self, weight):
        if weight < 0.0:
            raise ValueError("Weight must be non-negative")
        self.weight = weight

    def get_weight(self):
        return self.weight

    def is_active(self, world_time):
        return (self.active_interval_start == self.active_interval_end
                or self.active_interval_start <= world_time < self.active_interval_end)

    def time_to_activation(self, world_time):
        if world_time < self.active_interval_start:
            return self.active_interval_start - world_time
        if world_time >= self.active_interval_end:
            return 2 ** 31 - 1
        return 0

    def time_to_deactivation(self, world_time):
        if world_time < self.active_interval_end:
            return self.active_interval_end - world_time
        return 2 ** 31 - 1

    def write(self, writer):
        super().write(writer)
        writer.write(
            pack(
                "<ffIIfI",
                self.speed,
                self.weight,
                self.active_interval_start,
                self.active_interval_end,
                self.reference_sequence_time,
                self.reference_world_time,
            )
        )