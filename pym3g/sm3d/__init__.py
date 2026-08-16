"""
OpenSM3D (Stalker Mobile 3D) level / resource wrapper.

This subpackage wraps the binary formats used by
https://github.com/aldekotan/OpenSM3D on top of :mod:`pym3g`:

* :mod:`pym3g.sm3d.objects`  - the ``objects`` catalog (model-source table).
* :mod:`pym3g.sm3d.z1`       - the custom ``.z1`` static-mesh format.
* :mod:`pym3g.sm3d.level`    - the ``gamedata/levels/lN`` room/object layout.
* :mod:`pym3g.sm3d.scene`    - high-level loader that assembles a level and its
  meshes (``.z1`` + ``.m3g``) / sprites / lights into renderable data.

The parsing mirrors ``GameScene.loadLocationData`` / ``ResourceLoader.loadZ1Model``
from OpenSM3D exactly, including the ``mirrorLocationByZ()`` coordinate flip that
the game applies after loading every level.
"""

from pym3g.sm3d.objects import ObjectDef, read_objects
from pym3g.sm3d.z1 import Z1Mesh, read_z1
from pym3g.sm3d.level import Level, read_level
from pym3g.sm3d.scene import Scene, load_scene

__all__ = [
    "ObjectDef",
    "read_objects",
    "Z1Mesh",
    "read_z1",
    "Level",
    "read_level",
    "Scene",
    "load_scene",
]
