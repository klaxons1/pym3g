"""
Parser for OpenSM3D level files (``gamedata/levels/lN``).

Mirrors ``GameScene.loadLocationData`` / ``mirrorLocationByZ`` from OpenSM3D.
All coordinate fields are stored as big-endian values scaled by 100 and are
divided on load; the game then mirrors the whole location on the Z axis, which
is reproduced by :func:`read_level` when ``mirror_z=True``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Optional


def _s8(f) -> int:
    return struct.unpack(">b", f.read(1))[0]


def _u8(f) -> int:
    return struct.unpack(">B", f.read(1))[0]


def _i32f(f) -> float:
    """big-endian int32 / 100 -> float world unit."""
    return struct.unpack(">i", f.read(4))[0] / 100.0


@dataclass
class Door:
    x: float
    y: float
    z: float
    next_room: int       # 0 = unusable, otherwise 1-based -> converted to 0-based
    next_door: int
    max_rot_left: int
    max_rot_right: int
    locked: bool
    key_item: Optional[int] = None


@dataclass
class WalkPoint:
    door1: int
    door2: int
    x: float
    z: float
    time_to_door2: int
    time_to_door1: int


@dataclass
class PlacedMesh:
    x: float
    y: float
    z: float
    rot_y: float
    model_id: int
    scale: float


@dataclass
class Light:
    x: float
    y: float
    z: float
    rot_y: float
    light_id: int


@dataclass
class RoomMesh:
    x: float
    y: float
    z: float
    rot_x: float
    rot_y: float
    rot_z: float
    model_id: int
    scale: float


@dataclass
class ActivableObject:
    x: float
    y: float
    z: float
    rot_x: float
    rot_y: float
    rot_z: float
    model_id: int
    activable_id: int


@dataclass
class Bot:
    x0: float
    z0: float
    x1: float
    z1: float
    x2: float
    z2: float
    y: float
    rot_y: float
    door_id: int
    state_selectable: List[bool] = field(default_factory=list)
    bot_type: int = 0


@dataclass
class Room:
    center_x: float
    center_y: float          # unused by the engine
    center_z: float
    unused_3: float
    unused_4: int
    ambient_color: int       # packed 0xRRGGBB
    ambient_intensity: int
    background_color: int    # packed 0xRRGGBB
    doors: List[Door] = field(default_factory=list)
    walk_points: List[WalkPoint] = field(default_factory=list)
    background_meshes: List[PlacedMesh] = field(default_factory=list)
    lights: List[Light] = field(default_factory=list)
    meshes: List[RoomMesh] = field(default_factory=list)
    activable_objects: List[ActivableObject] = field(default_factory=list)
    bots: List[Bot] = field(default_factory=list)
    kill_all_items: List[int] = field(default_factory=list)
    damage_zone_type: int = -1


@dataclass
class Level:
    start_room: int
    start_door: int
    rooms_count: int
    rooms: List[Room] = field(default_factory=list)

    # Convenience: every renderable object flattened across rooms, tagged with
    # the room it came from.
    def iter_placements(self):
        for room_idx, room in enumerate(self.rooms):
            for m in room.background_meshes:
                yield ("background", room_idx, m)
            for m in room.meshes:
                yield ("mesh", room_idx, m)
            for m in room.activable_objects:
                yield ("activable", room_idx, m)
            for b in room.bots:
                yield ("bot", room_idx, b)
            for lt in room.lights:
                yield ("light", room_idx, lt)


def read_level(filename, mirror_z: bool = True) -> Level:
    """Parse a level file. Matches ``GameScene.loadLocationData``."""
    with open(filename, "rb") as f:
        f.read(2)            # header skipped
        f.read(1)            # first byte skipped
        current_room = _s8(f) - 1
        current_door = _s8(f) - 1
        rooms_count = _s8(f)

        level = Level(
            start_room=current_room,
            start_door=current_door,
            rooms_count=rooms_count,
        )

        for _ in range(rooms_count):
            room = Room(
                center_x=_i32f(f),
                center_y=_i32f(f),
                center_z=_i32f(f),
                unused_3=_i32f(f),
                unused_4=_s8(f),
                ambient_color=struct.unpack(">I", f.read(4))[0],
                ambient_intensity=struct.unpack(">I", f.read(4))[0],
                background_color=struct.unpack(">I", f.read(4))[0],
            )

            # --- doors -------------------------------------------------
            doors_count = _s8(f)
            for _ in range(doors_count):
                door = Door(
                    x=_i32f(f), y=_i32f(f), z=_i32f(f),
                    next_room=_s8(f) - 1,
                    next_door=_s8(f) - 1,
                    max_rot_left=_u8(f),
                    max_rot_right=_u8(f),
                    locked=bool(_s8(f)),
                )
                if door.locked:
                    door.key_item = _u8(f)
                room.doors.append(door)

            # --- walk points ------------------------------------------
            wp_count = _s8(f)
            for _ in range(wp_count):
                room.walk_points.append(
                    WalkPoint(
                        door1=_s8(f), door2=_s8(f),
                        x=_i32f(f), z=_i32f(f),
                        time_to_door2=_s8(f),
                        time_to_door1=_s8(f),
                    )
                )

            # --- background meshes ------------------------------------
            bck_count = _s8(f)
            for _ in range(bck_count):
                room.background_meshes.append(
                    PlacedMesh(
                        x=_i32f(f), y=_i32f(f), z=_i32f(f),
                        rot_y=_i32f(f),
                        model_id=_s8(f),
                        scale=_i32f(f),
                    )
                )

            # --- lights -----------------------------------------------
            light_count = _s8(f)
            for _ in range(light_count):
                room.lights.append(
                    Light(
                        x=_i32f(f), y=_i32f(f), z=_i32f(f),
                        rot_y=_i32f(f),
                        light_id=_s8(f),
                    )
                )

            # --- room meshes ------------------------------------------
            mesh_count = _s8(f)
            for _ in range(mesh_count):
                room.meshes.append(
                    RoomMesh(
                        x=_i32f(f), y=_i32f(f), z=_i32f(f),
                        rot_x=_i32f(f), rot_y=_i32f(f), rot_z=_i32f(f),
                        model_id=_s8(f),
                        scale=_i32f(f),
                    )
                )

            # --- activable objects ------------------------------------
            act_count = _s8(f)
            for _ in range(act_count):
                room.activable_objects.append(
                    ActivableObject(
                        x=_i32f(f), y=_i32f(f), z=_i32f(f),
                        rot_x=_i32f(f), rot_y=_i32f(f), rot_z=_i32f(f),
                        model_id=_u8(f),
                        activable_id=_u8(f),
                    )
                )

            # --- bots -------------------------------------------------
            bot_count = _s8(f)
            for _ in range(bot_count):
                bot = Bot(
                    x0=_i32f(f), z0=_i32f(f),
                    x1=_i32f(f), z1=_i32f(f),
                    x2=_i32f(f), z2=_i32f(f),
                    y=_i32f(f),
                    rot_y=_i32f(f),
                    door_id=_s8(f),
                    state_selectable=[
                        bool(_s8(f)), bool(_s8(f)),
                        bool(_s8(f)), bool(_s8(f)),
                        bool(_s8(f)),
                    ],
                    bot_type=_s8(f),
                )
                room.bots.append(bot)

            # --- items for killing everyone ---------------------------
            kill_count = _s8(f)
            for _ in range(kill_count):
                room.kill_all_items.append(_u8(f))

            # --- damage zone ------------------------------------------
            is_damage = _s8(f)
            if is_damage != 0:
                room.damage_zone_type = _s8(f)
                _s8(f)  # unused byte
            else:
                room.damage_zone_type = -1

            level.rooms.append(room)

    if mirror_z:
        _mirror_z(level)
    return level


def _mirror_z(level: Level) -> None:
    """Reproduce GameScene.mirrorLocationByZ()."""
    for room in level.rooms:
        room.center_z = -room.center_z
        for m in room.background_meshes:
            m.z = -m.z
            m.rot_y = -m.rot_y
        for lt in room.lights:
            lt.z = -lt.z
            lt.rot_y = -lt.rot_y
        for m in room.meshes:
            m.z = -m.z
            m.rot_y = -m.rot_y
        for m in room.activable_objects:
            m.z = -m.z
            m.rot_y = -m.rot_y
        for d in room.doors:
            d.z = -d.z
        for wp in room.walk_points:
            wp.z = -wp.z
        for bot in room.bots:
            bot.z0 = -bot.z0
            bot.z1 = -bot.z1
            bot.z2 = -bot.z2
            bot.rot_y = -bot.rot_y
