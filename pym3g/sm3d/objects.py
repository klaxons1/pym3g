"""
Parser for the OpenSM3D ``objects`` catalog.

Binary layout (big-endian), mirroring
``GameScene.loadObjectsData`` / ``Converters/objects_parser.py``::

    header      2 bytes  (0x0A 0xB1)
    count       1 byte
    for each object:
        model_source   1 byte   (0 z1, 1 sprite, 2 m3g light, 3 m3g mesh, 4 bot)
        unused         1 byte
        model_name     length-prefixed UTF-8 string (1 byte length)
        texture_name   length-prefixed UTF-8 string
        if model_source == 4:
            weapon_id    1 byte
            anim_time    1 byte
        else:
            sprite_blend_mode 1 byte
            m3g_id            1 byte
        scale           int32   (stored as scale * 100)
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List


@dataclass
class ObjectDef:
    """One entry of the ``objects`` table."""

    object_id: int
    model_source: int
    unused_field: int
    model_name: str
    texture_name: str
    scale: float
    # only for model_source == 4 (bots)
    weapon_id: int = 0
    anim_time: int = 0
    # only for model_source != 4 (m3g / sprite)
    sprite_blend_mode: int = 0
    m3g_id: int = 0

    @property
    def is_bot(self) -> bool:
        return self.model_source == 4

    @property
    def is_sprite(self) -> bool:
        return self.model_source == 1

    @property
    def is_z1(self) -> bool:
        return self.model_source in (0, 4)

    @property
    def is_m3g(self) -> bool:
        return self.model_source in (2, 3)

    @property
    def kind(self) -> str:
        return {
            0: "z1",
            1: "sprite",
            2: "m3g_light",
            3: "m3g_mesh",
            4: "bot",
        }.get(self.model_source, f"unknown({self.model_source})")


def _read_str(f) -> str:
    (length,) = struct.unpack(">B", f.read(1))
    return f.read(length).decode("utf-8")


def read_objects(filename) -> List[ObjectDef]:
    """Parse an ``objects`` file and return a list of :class:`ObjectDef`."""
    with open(filename, "rb") as f:
        magic = f.read(2)
        if magic != b"\x0a\xb1":
            raise ValueError(
                f"Invalid objects file magic {magic!r} (expected 0x0A 0xB1)"
            )
        (count,) = struct.unpack(">B", f.read(1))
        out: List[ObjectDef] = []
        for obj_id in range(count):
            model_source, unused = struct.unpack(">BB", f.read(2))
            model_name = _read_str(f)
            texture_name = _read_str(f)
            if model_source == 4:
                weapon_id, anim_time = struct.unpack(">BB", f.read(2))
                sprite_blend_mode = 0
                m3g_id = 0
            else:
                sprite_blend_mode, m3g_id = struct.unpack(">BB", f.read(2))
                weapon_id = 0
                anim_time = 0
            (scale100,) = struct.unpack(">i", f.read(4))
            out.append(
                ObjectDef(
                    object_id=obj_id,
                    model_source=model_source,
                    unused_field=unused,
                    model_name=model_name,
                    texture_name=texture_name,
                    scale=scale100 / 100.0,
                    weapon_id=weapon_id,
                    anim_time=anim_time,
                    sprite_blend_mode=sprite_blend_mode,
                    m3g_id=m3g_id,
                )
            )
    return out
