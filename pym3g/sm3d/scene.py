"""
High-level scene assembly for OpenSM3D levels.

:func:`load_scene` combines an ``objects`` catalog, a level file, the ``.z1``
meshes, the bundled ``.m3g`` files (lights, forest decor, characters) and the
texture folder into a single :class:`Scene` that the OpenGL viewer renders.

Coordinate conventions are kept identical to the game (Y up, Z mirrored by the
level loader), and each placement stores a 4x4 model matrix so the renderer
does not have to understand any of the game-specific formats.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from pym3g import M3GFile
from pym3g.objects import (
    Appearance,
    Group,
    Light,
    Material,
    Mesh,
    Texture2D,
    World,
)
from pym3g.transform import Transform

from pym3g.sm3d.level import Level, read_level
from pym3g.sm3d.objects import ObjectDef, read_objects
from pym3g.sm3d.z1 import Z1Mesh, read_z1

log = logging.getLogger("sm3d.scene")


# ---------------------------------------------------------------------------
# Renderable data containers
# ---------------------------------------------------------------------------

@dataclass
class MaterialInfo:
    texture: Optional[str] = None
    diffuse: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    emissive: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ambient: Tuple[float, float, float] = (0.2, 0.2, 0.2)
    specular: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    shininess: float = 0.0
    alpha_test: float = 0.0      # 0..1 threshold, 0 disables
    blending: int = 0            # 0 opaque, otherwise M3G CompositingMode id
    double_sided: bool = False
    unlit: bool = False          # emissive-only, no lighting
    depth_write: bool = True
    layer: int = 0


@dataclass
class RenderSubmesh:
    start: int
    count: int
    material: MaterialInfo


@dataclass
class RenderMesh:
    positions: np.ndarray
    normals: np.ndarray
    uvs: np.ndarray
    submeshes: List[RenderSubmesh]
    source: str = ""             # "z1:<file>" or "m3g:<file>"
    # For animated M3G meshes (e.g. pers.m3g characters): the original pym3g
    # Mesh object whose animation tracks can be sampled each frame.
    source_node: object = None
    bind_positions: np.ndarray = None
    bind_normals: np.ndarray = None
    # The skinned bone palette for the parent Group, if any (pers body parts
    # are skinned to bones inside the same World).
    bones: list = field(default_factory=list)


@dataclass
class Placement:
    mesh_key: str
    matrix: np.ndarray           # 4x4 float64
    category: str                # background / mesh / activable / bot / m3g_mesh
    object_id: int = -1
    room: int = -1
    name: str = ""
    layer: int = 0               # M3G Appearance layer for ordering
    # Animation: either an M3GFile whose .animate(time) should be called, or a
    # sprite frame driver ("fire"). ``anim_time_offset`` lets different sprite
    # instances stagger their loops (the game adds i*300 ms).
    anim_kind: str = ""          # "m3g" | "sprite_fire" | ""
    anim_m3g: object = None
    anim_mesh_key_prefix: str = ""
    anim_time_offset: int = 0
    # Outer level transform (T * Ry * scale) for animated M3G placements.
    outer_matrix: np.ndarray = field(default_factory=lambda: np.eye(4))
    # Sprite billboard size in world units (filled for sprite placements).
    sprite_size: Tuple[float, float] = (0.0, 0.0)


@dataclass
class SceneLight:
    matrix: np.ndarray
    color: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    intensity: float = 1.0
    mode: int = 128              # AMBIENT/DIRECTIONAL/OMNI/SPOT
    spot_angle: float = 45.0
    spot_exponent: float = 0.0
    constant_attenuation: float = 1.0
    linear_attenuation: float = 0.0
    quadratic_attenuation: float = 0.0
    category: str = "light"


@dataclass
class Scene:
    objects: List[ObjectDef]
    level: Level
    meshes: Dict[str, RenderMesh] = field(default_factory=dict)
    placements: List[Placement] = field(default_factory=list)
    lights: List[SceneLight] = field(default_factory=list)
    ambient_color: Tuple[float, float, float] = (0.3, 0.3, 0.3)
    background_color: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    assets_dir: str = ""

    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounding box of every placement, in world space."""
        mins = []
        maxs = []
        for p in self.placements:
            m = self.meshes.get(p.mesh_key)
            if m is None or m.positions.size == 0:
                continue
            pts = m.positions.reshape(-1, 3)
            pts = np.hstack([pts, np.ones((pts.shape[0], 1))])
            w = (p.matrix @ pts.T).T[:, :3]
            mins.append(w.min(axis=0))
            maxs.append(w.max(axis=0))
        if not mins:
            return np.zeros(3), np.ones(3)
        return np.min(mins, axis=0), np.max(maxs, axis=0)


# ---------------------------------------------------------------------------
# Matrix helpers
# ---------------------------------------------------------------------------

def _y_rotation(angle_deg: float) -> np.ndarray:
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([
        [c, 0, s, 0],
        [0, 1, 0, 0],
        [-s, 0, c, 0],
        [0, 0, 0, 1],
    ], dtype=np.float64)


def _euler_rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    ax, ay, az = math.radians(rx), math.radians(ry), math.radians(rz)
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    rxm = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rym = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rzm = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    r = rzm @ rxm @ rym
    m = np.eye(4)
    m[:3, :3] = r
    return m


def _translation(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4)
    m[0, 3] = x
    m[1, 3] = y
    m[2, 3] = z
    return m


def _scale(sx: float, sy: float, sz: float) -> np.ndarray:
    return np.diag([sx, sy, sz, 1.0])


def _node_matrix(node) -> np.ndarray:
    """Composite transform of an M3G node as a 4x4 numpy matrix."""
    t = Transform()
    node.get_composite_transform(t)
    return np.array(t.m, dtype=np.float64).reshape(4, 4).T


# ---------------------------------------------------------------------------
# Texture / material helpers
# ---------------------------------------------------------------------------

def _color_to_rgb(c) -> Tuple[float, float, float]:
    r, g, b = c.rgb[:3]
    return (r / 255.0, g / 255.0, b / 255.0)


def _color_to_rgba(c) -> Tuple[float, float, float, float]:
    r, g, b = c.rgb[:3]
    a = c.a / 255.0 if getattr(c, "a", None) is not None else 1.0
    return (r / 255.0, g / 255.0, b / 255.0, a)


def _texture_name_of(appearance) -> Optional[str]:
    tex = None
    if appearance is not None and getattr(appearance, "textures", None):
        tex = appearance.textures[0]
    if tex is None or not isinstance(tex, Texture2D):
        return None
    img = tex.image
    if img is None:
        # External reference that wasn't resolved - try to use its URI.
        idx = tex.image_idx
        return f"__external_{idx}__"
    # Pixels aren't kept as a file path; callers that want the raw pixels use
    # the Image2D directly. Here we just signal "textured".
    return "__image2d__"


# ---------------------------------------------------------------------------
# Z1 -> RenderMesh
# ---------------------------------------------------------------------------

def _z1_to_render_mesh(z1: Z1Mesh, obj: ObjectDef) -> RenderMesh:
    submeshes = []
    for sm in z1.submeshes:
        blending = sm.blending
        # In the Java code, alpha_test == 0 means "no alpha test and emissive
        # white material"; anything > 0 gets a threshold. A texture may still
        # be present in both cases.
        unlit = sm.alpha_test == 0
        mat = MaterialInfo(
            texture=sm.texture if sm.texture else None,
            emissive=(1, 1, 1) if unlit else (0, 0, 0),
            alpha_test=(sm.alpha_test / 100.0) if sm.alpha_test else 0.0,
            blending=blending,
            double_sided=sm.double_sided,
            unlit=unlit,
        )
        submeshes.append(RenderSubmesh(sm.start, sm.count, mat))
    return RenderMesh(
        positions=z1.positions,
        normals=z1.normals,
        uvs=z1.uvs,
        submeshes=submeshes,
        source="z1",
    )


# ---------------------------------------------------------------------------
# M3G geometry extraction
# ---------------------------------------------------------------------------

def _m3g_mesh_geometry(mesh: Mesh):
    vb = mesh.vertex_buffer
    if vb is None:
        return None
    pos_va = vb.positions
    if pos_va is None:
        return None
    comp = pos_va.component_count
    verts = np.asarray(pos_va.vertices, dtype=np.float32).reshape(-1, comp)
    positions = verts[:, :3].astype(np.float32) * vb.position_scale
    positions += np.asarray(vb.position_bias[:3], dtype=np.float32)

    if vb.normals is not None:
        n = np.asarray(vb.normals.vertices, dtype=np.float32).reshape(-1, 3)
        norms = np.linalg.norm(n, axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            normals = np.divide(n, norms, out=np.zeros_like(n), where=norms > 0)
        normals = normals.astype(np.float32)
    else:
        normals = np.zeros_like(positions)

    uvs = np.zeros((positions.shape[0], 2), dtype=np.float32)
    if vb.tex_coords:
        tc = vb.tex_coords[0]
        t = np.asarray(tc.vertices, dtype=np.float32).reshape(-1, tc.component_count)
        bias = vb.tex_coord_bias[0] if vb.tex_coord_bias else (0, 0, 0)
        scale = vb.tex_coord_scale[0] if vb.tex_coord_scale else 1.0
        uvs[:, 0] = t[:, 0] * scale + bias[0]
        uvs[:, 1] = 1.0 - (t[:, 1] * scale + bias[1])

    return positions, normals, uvs


def _expand_triangles(indices, strip_lengths, vcount):
    """Turn M3G TriangleStripArray data into a flat triangle index list."""
    out = []
    if indices:
        # Explicit indices (encodings 128/129/130).
        pos = 0
        for length in strip_lengths:
            strip = indices[pos:pos + length]
            pos += length
            for i in range(len(strip) - 2):
                a, b, c = strip[i], strip[i + 1], strip[i + 2]
                if i % 2 == 0:
                    out.extend([a, b, c])
                else:
                    out.extend([a, c, b])
        return out
    # Implicit indices start at start_index.
    return None  # handled per submesh below


def _m3g_material_for(appearance, texture_name: Optional[str] = None) -> MaterialInfo:
    mat = MaterialInfo()
    if appearance is None:
        return mat
    m = appearance.material
    if isinstance(m, Material):
        mat.diffuse = _color_to_rgba(m.diffuse_color)
        mat.emissive = _color_to_rgb(m.emissive_color)
        mat.ambient = _color_to_rgb(m.ambient_color)
        mat.specular = _color_to_rgb(m.specular_color)
        mat.shininess = m.shininess
        if sum(mat.emissive) > 0 and sum(mat.diffuse[:3]) == 0:
            mat.unlit = True
    # Texture present? The M3G file may embed an Image2D or reference an
    # external image; ``texture_name`` lets the caller (ModChanges) override it.
    if texture_name:
        mat.texture = texture_name
    elif appearance.textures and isinstance(appearance.textures[0], Texture2D):
        img = appearance.textures[0].image
        # External references are resolved by name below.
        from pym3g.objects.external_reference import ExternalReference
        if isinstance(img, ExternalReference):
            mat.texture = img.uri
        else:
            mat.texture = "__image2d__"
    # Layer ordering comes from the Appearance itself.
    if getattr(appearance, "layer", 0):
        mat.layer = appearance.layer
    cm = appearance.compositing_mode
    if cm is not None:
        if cm.alpha_threshold:
            mat.alpha_test = cm.alpha_threshold
        if cm.blending and cm.blending != 0:
            mat.blending = cm.blending
        if cm.depth_write_enabled is False:
            mat.depth_write = False
    pm = appearance.polygon_mode
    if pm is not None and pm.culling == 162:  # CULL_NONE
        mat.double_sided = True
    return mat


def _make_sprite_mesh(texture_name: str) -> RenderMesh:
    """Build a unit camera-facing quad for a Sprite3D."""
    # Quad in XY plane, centered, size 1x1. Billboarding aligns +Z to camera.
    positions = np.array([
        [-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0],
        [-0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0],
    ], dtype=np.float32)
    normals = np.zeros_like(positions)
    normals[:, 2] = 1.0
    uvs = np.array([
        [0, 0], [1, 0], [1, 1],
        [0, 0], [1, 1], [0, 1],
    ], dtype=np.float32)
    mat = MaterialInfo(
        texture=texture_name,
        unlit=True,
        alpha_test=0.5,
        blending=64,   # ALPHA
        double_sided=True,
    )
    return RenderMesh(
        positions=positions, normals=normals, uvs=uvs,
        submeshes=[RenderSubmesh(0, 6, mat)], source=f"sprite:{texture_name}",
    )


def _collect_world_meshes(world: World, m3g_label: str):
    """Return ``[(RenderMesh, matrix, layer), ...]`` for every Mesh child.

    Mirrors ``ModChanges.meshSearch``: meshes are numbered by their order among
    the World's Mesh children, and a handful of name-based ModChanges overrides
    (texture replacement, layer, alpha test) are applied here.
    """
    entries = []
    mesh_index = 0
    for child in world.children:
        if not isinstance(child, Mesh):
            continue
        entry = _collect_one_mesh(child, _node_matrix(child), m3g_label, mesh_index)
        if entry is not None:
            entries.append(entry)
        mesh_index += 1
    return entries


def update_m3g_animations(scene: "Scene", time_ms: int) -> None:
    """Sample M3G keyframe animations and refresh affected RenderMeshes.

    ``time_ms`` is the M3G "world time" in milliseconds; the game feeds it to
    ``World.animate`` / ``Group.animate``. We animate each M3G file at most
    once per frame. For character groups (pers.m3g) we rebuild the merged
    vertex buffer by transforming each body part's bind-pose vertices by its
    animated node matrix - this is the non-skinned equivalent of
    ``SkinnedMesh.getSkinnedVertices`` and matches how the parts are parented.
    """
    files = {}
    for p in scene.placements:
        if p.anim_kind == "m3g" and p.anim_m3g is not None:
            files.setdefault(id(p.anim_m3g), p.anim_m3g)
    for m3g in files.values():
        m3g.animate(time_ms)

    for key, rm in scene.meshes.items():
        if rm.source_node is None or rm.bind_positions is None:
            continue
        node = rm.source_node
        # A Group source means a merged character: rebuild positions by
        # transforming each part's slice with its current node matrix.
        if isinstance(node, Group):
            parts = [c for c in node.children if isinstance(c, Mesh)]
            if parts and len(rm.submeshes) >= len(parts):
                cursor = 0
                out = rm.positions
                for part in parts:
                    entry = _collect_one_mesh(
                        part, _node_matrix(part), rm.source, 0
                    )
                    if entry is None:
                        continue
                    part_verts = entry[0].positions
                    m = _node_matrix(part)
                    rot = m[:3, :3]
                    trans = m[:3, 3]
                    transformed = part_verts @ rot.T + trans
                    end = cursor + transformed.shape[0]
                    out[cursor:end] = transformed
                    cursor = end
            continue
        # A single animated Mesh node - refresh its bind vertices by the
        # animated local transform.
        m = _node_matrix(node)
        rot = m[:3, :3]
        trans = m[:3, 3]
        rm.positions = rm.bind_positions @ rot.T + trans


def placement_world_matrix(p: Placement, rm: RenderMesh) -> np.ndarray:
    """Return the placement's current world matrix.

    The placement already bakes the M3G node's *bind* transform into
    ``p.matrix``; per-frame animation only changes that local transform, so we
    recompute the node matrix and multiply by the outer placement transform
    (the level's T * Ry * scale part that stays fixed).
    """
    if rm is not None and rm.source_node is not None:
        return p.outer_matrix @ _node_matrix(rm.source_node)
    return p.matrix


def _collect_one_mesh(node: Mesh, world_mat, m3g_label: str, mesh_index: int):
    """Build one RenderMesh for an M3G Mesh node."""
    geom = _m3g_mesh_geometry(node)
    if geom is None:
        return None
    positions, normals, uvs = geom
    submeshes = []
    for i in range(node.submesh_count):
        ib = node.index_buffer[i] if i < len(node.index_buffer) else None
        app = node.appearance[i] if i < len(node.appearance) else None
        # ModChanges texture overrides for the bundled M3Gs.
        tex_override = None
        if "forestdecors" in m3g_label.lower():
            if mesh_index in (1, 4, 5, 6):
                tex_override = "texforest1.png"
            elif mesh_index in (0, 2, 3):
                tex_override = "texobj2.png"
        elif "pers" in m3g_label.lower() and mesh_index in (12, 13, 14, 15):
            tex_override = "texobj2.png"
        mat = _m3g_material_for(app, tex_override)
        if "forestdecors" in m3g_label.lower():
            if mesh_index in (1, 4, 5, 6):
                mat.layer = 1
                mat.alpha_test = 0.5
                mat.blending = 68  # REPLACE
            elif mesh_index in (0, 2, 3):
                mat.layer = 2
        layer = max(mat.layer, app.layer if app is not None else 0)
        indices = None
        start = ib.start_index if ib is not None else 0
        if ib is not None and ib.indices:
            indices = _expand_triangles(ib.indices, ib.strip_lengths, len(positions))
        elif ib is not None:
            indices = []
            pos = start
            for length in ib.strip_lengths:
                for k in range(length - 2):
                    a, b, c = pos + k, pos + k + 1, pos + k + 2
                    if k % 2 == 0:
                        indices.extend([a, b, c])
                    else:
                        indices.extend([a, c, b])
                pos += length
        if indices:
            submeshes.append((np.asarray(indices, dtype=np.int64), mat, layer))
    if not submeshes:
        return None
    all_pos, all_nrm, all_uv = [], [], []
    render_subs = []
    offset = 0
    for arr, mat, layer in submeshes:
        all_pos.append(positions[arr])
        all_nrm.append(normals[arr])
        all_uv.append(uvs[arr])
        render_subs.append((offset, len(arr), mat, layer))
        offset += len(arr)
    rm = RenderMesh(
        positions=np.concatenate(all_pos).astype(np.float32),
        normals=np.concatenate(all_nrm).astype(np.float32),
        uvs=np.concatenate(all_uv).astype(np.float32),
        submeshes=[RenderSubmesh(s, c, m) for (s, c, m, _layer) in render_subs],
        source=m3g_label,
        source_node=node,
        bind_positions=np.concatenate(all_pos).astype(np.float32).copy(),
        bind_normals=np.concatenate(all_nrm).astype(np.float32).copy(),
    )
    return rm, world_mat, render_subs[0][3] if render_subs else 0


# ---------------------------------------------------------------------------
# Scene loader
# ---------------------------------------------------------------------------

def load_scene(
    res_dir: str,
    level_id: int,
    *,
    include_background: bool = True,
    include_meshes: bool = True,
    include_activable: bool = True,
    include_bots: bool = True,
    include_lights: bool = True,
) -> Scene:
    """Load a complete SM3D level from an extracted ``res`` folder."""
    res_dir = os.path.abspath(res_dir)
    objects = read_objects(os.path.join(res_dir, "objects"))
    level = read_level(os.path.join(res_dir, "gamedata", "levels", f"l{level_id}"))

    scene = Scene(objects=objects, level=level, assets_dir=res_dir)

    # Room environment (use the start room for ambient/background; rooms can
    # differ during gameplay but a level viewer needs only one).
    if level.rooms:
        r = level.rooms[max(0, level.start_room)]
        scene.ambient_color = _packed_to_rgb(r.ambient_color)
        scene.background_color = _packed_to_rgb(r.background_color)

    # Cache loaded M3G worlds.
    m3g_cache: Dict[str, M3GFile] = {}

    def get_m3g(name: str) -> Optional[M3GFile]:
        path = os.path.join(res_dir, "gamedata", "meshes", "m3g", name)
        if name in m3g_cache:
            return m3g_cache[name]
        if not os.path.exists(path):
            log.warning("M3G file not found: %s", path)
            m3g_cache[name] = None
            return None
        try:
            m = M3GFile(path, log_level=logging.ERROR)
            m3g_cache[name] = m
            return m
        except Exception as e:  # noqa: BLE001
            log.warning("Failed to load M3G %s: %s", path, e)
            m3g_cache[name] = None
            return None

    # Cache .z1 models.
    z1_cache: Dict[str, Optional[RenderMesh]] = {}

    def get_z1(name: str, obj: ObjectDef) -> Optional[RenderMesh]:
        if name in z1_cache:
            return z1_cache[name]
        path = os.path.join(res_dir, "gamedata", "meshes", name)
        if not os.path.exists(path):
            log.warning("Z1 mesh not found: %s", path)
            z1_cache[name] = None
            return None
        z1 = read_z1(path)
        rm = _z1_to_render_mesh(z1, obj)
        rm.source = f"z1:{name}"
        z1_cache[name] = rm
        return rm

    # Preload M3G bundles so we can resolve external image references (the
    # ForestDecors / pers files reference textures by relative path).
    lights_m3g = get_m3g("Lights.m3g")
    forest_m3g = get_m3g("ForestDecors.m3g")
    pers_m3g = get_m3g("pers.m3g")

    # Lights.m3g stores light nodes as World children; the objects catalog's
    # m3g_id for a light is a 1-based index among Light nodes (matching the
    # M3G user id the game looks up with ``world.find(m3g_id)``).
    light_nodes: Dict[int, Light] = {}
    if lights_m3g is not None:
        lid = 1
        for o in lights_m3g.objects:
            if isinstance(o, Light):
                light_nodes[lid] = o
                lid += 1

    # Cache fully-assembled pers characters (12 body parts + optional weapon)
    # keyed by (bot_type, weapon_id) so we don't rebuild them for every bot.
    def build_pers_character(bot_type: int, weapon_id: int, texture_name: str):
        """Assemble a character mesh from pers.m3g like Bot.loadBot does.

        Returns a RenderMesh whose source_node is the pers Group and whose
        geometry is the concatenation of all 12 body parts (the game's
        ``persWorld.find(i+1)`` for i in 0..11), each carrying its own
        animated transform.
        """
        from pym3g.objects import Group as M3GGroup
        m = get_m3g("pers.m3g")
        if m is None:
            return None
        # Find the pers World and collect its Mesh children in order.
        pers_world = None
        for o in m.objects:
            if isinstance(o, World):
                pers_world = o
                break
        if pers_world is None:
            return None
        meshes = [c for c in pers_world.children if isinstance(c, Mesh)]
        # Body parts are user ids 1..12; meshes list follows World child order.
        body = meshes[:12]
        all_pos = []
        all_nrm = []
        all_uv = []
        render_subs = []
        offset = 0
        for part in body:
            entry = _collect_one_mesh(part, _node_matrix(part), "m3g:pers.m3g", 0)
            if entry is None:
                continue
            rm_part, _wmat, _layer = entry
            # Override the material with the character texture.
            for sm in rm_part.submeshes:
                sm.material.texture = texture_name
                sm.material.alpha_test = 0.0
                sm.material.blending = 68  # REPLACE
                sm.material.unlit = False
            all_pos.append(rm_part.positions)
            all_nrm.append(rm_part.normals)
            all_uv.append(rm_part.uvs)
            for sm in rm_part.submeshes:
                render_subs.append(RenderSubmesh(offset + sm.start, sm.count, sm.material))
            offset += rm_part.positions.shape[0]
        if not all_pos:
            return None
        group = M3GGroup()
        group.children = list(body)
        for part in body:
            part.parent = group
        return RenderMesh(
            positions=np.concatenate(all_pos).astype(np.float32),
            normals=np.concatenate(all_nrm).astype(np.float32),
            uvs=np.concatenate(all_uv).astype(np.float32),
            submeshes=render_subs,
            source="m3g:pers.m3g",
            source_node=group,
            bind_positions=np.concatenate(all_pos).astype(np.float32).copy(),
            bind_normals=np.concatenate(all_nrm).astype(np.float32).copy(),
        )

    def add_placement(category, room_idx, model_id, x, y, z, rot_y, scale,
                      rot_x=0.0, rot_z=0.0, extra_ry=0.0, name="",
                      anim_kind="", anim_m3g=None, anim_time_offset=0,
                      sprite_size=(0.0, 0.0)):
        if model_id < 0 or model_id >= len(objects):
            return
        obj = objects[model_id]
        mesh_key = None
        if obj.is_sprite:
            # Sprite3D - rendered as a camera-facing quad. The sprite's
            # texture is objectTextureName and the catalog entry carries the
            # blend mode (used for alpha/additive sprites). For "sfire1.png"
            # the game animates a horizontal 5-frame strip (256x32 -> 5
            # 32x32 frames at 5 fps, staggered per instance).
            tex = obj.texture_name
            mesh_key = f"sprite:{tex}"
            if mesh_key not in scene.meshes:
                scene.meshes[mesh_key] = _make_sprite_mesh(tex)
            outer = (
                _translation(x, y, z)
                @ _y_rotation(rot_y)
                @ _scale(scale, scale, scale)
            )
            p = Placement(
                mesh_key=mesh_key, matrix=outer, category=category,
                object_id=model_id, room=room_idx,
                name=name or tex, layer=63,
                anim_kind="sprite_fire" if tex.lower() == "sfire1.png" else "",
                anim_time_offset=(len(scene.placements) * 300) % 1000,
                sprite_size=(1.0, 1.0),
            )
            p.outer_matrix = outer
            scene.placements.append(p)
            return
        if obj.is_bot and obj.model_name == "*":
            # Wildcard bot entry - assemble a full pers.m3g character with the
            # catalog's texture (pbandit/pkiller/pstalker/psoldier) and a
            # starting pose derived from objectStaticBotAnimTime.
            tex = obj.texture_name or "pstalker.png"
            rm = build_pers_character(obj.bot_type if hasattr(obj, "bot_type") else 0,
                                      obj.weapon_id, tex)
            if rm is not None:
                mesh_key = f"m3g:pers.m3g#bot#{tex}#{obj.weapon_id}"
                scene.meshes[mesh_key] = rm
                outer = (
                    _translation(x, y, z)
                    @ _y_rotation(rot_y)
                    @ _scale(scale, scale, scale)
                )
                # For groups, wmat4 is identity; each body part carries its own
                # local transform via source_node children.
                place = outer.copy()
                p = Placement(
                    mesh_key=mesh_key, matrix=place, category=category,
                    object_id=model_id, room=room_idx,
                    name=name or tex.split(".")[0], layer=0,
                    anim_kind="m3g", anim_m3g=pers_m3g,
                    anim_time_offset=obj.anim_time * 100,
                )
                p.outer_matrix = outer
                scene.placements.append(p)
                return
        elif obj.is_z1 and obj.model_name and obj.model_name != "*":
            rm = get_z1(obj.model_name, obj)
            if rm is not None:
                mesh_key = f"z1:{obj.model_name}"
                scene.meshes[mesh_key] = rm
        elif obj.is_m3g and obj.model_name:
            # model_name like "ForestDecors.m3g" / "pers.m3g"
            m = get_m3g(obj.model_name)
            if m is not None:
                entries = []
                for o in m.objects:
                    if isinstance(o, World):
                        entries = _collect_world_meshes(o, f"m3g:{obj.model_name}")
                        break
                if entries:
                    # m3g_id is a 1-based index among Mesh children, matching
                    # ModChanges.meshSearch / world.find in OpenSM3D.
                    idx = max(0, obj.m3g_id - 1)
                    picked = entries[idx] if idx < len(entries) else entries[0]
                    rm, wmat4, layer = picked
                    mesh_key = f"m3g:{obj.model_name}#{idx}"
                    scene.meshes[mesh_key] = rm
                    outer = (
                        _translation(x, y, z)
                        @ _y_rotation(rot_y + extra_ry)
                        @ _scale(scale, scale, scale)
                    )
                    place = outer @ wmat4
                    p = Placement(
                        mesh_key=mesh_key, matrix=place, category=category,
                        object_id=model_id, room=room_idx,
                        name=name or obj.model_name, layer=layer,
                    )
                    if getattr(rm.source_node, "animation_tracks", None):
                        p.anim_kind = "m3g"
                        p.anim_m3g = m
                    p.outer_matrix = outer
                    scene.placements.append(p)
                    return
        if mesh_key is None:
            return

        total_scale = scale * obj.scale
        if rot_x or rot_z:
            rot = _euler_rotation(rot_x, rot_y, rot_z)
        else:
            rot = _y_rotation(rot_y)
        mat = (
            _translation(x, y, z)
            @ rot
            @ _scale(total_scale, total_scale, total_scale)
        )
        # Determine a render layer from the model name (ModChanges.updateZ1Models).
        layer = 0
        low = obj.model_name.lower()
        if "sky" in low:
            layer = 3
        elif "forest" in low:
            layer = 1
        elif "asphalt" in low:
            layer = 2
        scene.placements.append(Placement(
            mesh_key=mesh_key, matrix=mat, category=category,
            object_id=model_id, room=room_idx,
            name=name or obj.model_name, layer=layer,
        ))

        # ModChanges.updateZ1Models / updateM3DModels: a handful of name-based
        # texture replacements and render-state tweaks. Apply them by patching
        # the RenderMesh materials after first load via a small post-process.
    def apply_mod_overrides():
        for key, rm in scene.meshes.items():
            low = key.lower()
            for sm in rm.submeshes:
                if "sky" in low:
                    sm.material.depth_write = False
                    sm.material.layer = 3
                elif "forest" in low and low.endswith(".z1"):
                    sm.material.alpha_test = 0.5
                    sm.material.layer = 1
                elif "asphalt" in low:
                    sm.material.layer = 2

    for room_idx, room in enumerate(level.rooms):
        if include_background:
            for m in room.background_meshes:
                add_placement("background", room_idx, m.model_id,
                              m.x, m.y, m.z, m.rot_y, m.scale)
        if include_meshes:
            for m in room.meshes:
                add_placement("mesh", room_idx, m.model_id,
                              m.x, m.y, m.z, m.rot_y, m.scale, m.rot_x, m.rot_z)
        if include_activable:
            for a in room.activable_objects:
                add_placement("activable", room_idx, a.model_id,
                              a.x, a.y, a.z, a.rot_y, 1.0,
                              a.rot_x, a.rot_z)
            if include_bots:
                for b in room.bots:
                    tex = {
                        0: "pbandit.png", 1: "pbandit.png", 2: "pbandit.png",
                        3: "pbandit.png", 4: "pkiller.png", 5: "pkiller.png",
                        6: "pkiller.png", 7: "pstalker.png", 8: "pstalker.png",
                        9: "pstalker.png", 10: "psoldier.png",
                        11: "psoldier.png", 12: "psoldier.png",
                    }.get(b.bot_type, "pstalker.png")
                    model_id = _bot_model_id(objects, b.bot_type)
                    if model_id is not None:
                        # Override the catalog texture with the bot-type texture.
                        orig_tex = objects[model_id].texture_name
                        objects[model_id].texture_name = tex
                        add_placement(
                            "bot", room_idx, model_id,
                            b.x0, b.y, b.z0, b.rot_y, 1.0,
                            name=f"bot_type_{b.bot_type}",
                        )
                        objects[model_id].texture_name = orig_tex
            if include_lights:
                for lt in room.lights:
                    obj = objects[lt.light_id] if lt.light_id < len(objects) else None
                    node = None
                    if obj is not None and obj.is_m3g:
                        node = light_nodes.get(obj.m3g_id)
                    if node is None:
                        continue
                    local = _node_matrix(node)
                    wmat = _translation(lt.x, lt.y, lt.z) @ _y_rotation(lt.rot_y) @ local
                    color = _color_to_rgb(node.color) if node.color else (1, 1, 1)
                    scene.lights.append(SceneLight(
                        matrix=wmat, color=color, intensity=node.intensity,
                        mode=node.mode, spot_angle=node.spot_angle,
                        spot_exponent=node.spot_exponent,
                    ))

    apply_mod_overrides()

    # Guarantee at least a headlight if the level defined no lights.
    if not scene.lights:
        scene.lights.append(SceneLight(
            matrix=np.eye(4), color=(1, 1, 1), intensity=0.8, mode=129,
        ))

    return scene


def _bot_model_id(objects, bot_type):
    """Find the catalog object for a bot type.

    The shipped ``objects`` table marks character meshes with
    ``model_source == 4`` and ``model_name == '*'`` (a wildcard meaning "use
    pers.m3g"). Bot types map to a character appearance via weapon/animation
    data; for a level viewer we just need a valid character mesh so we pick
    the first wildcard bot entry which carries the stalker texture.
    """
    for i, o in enumerate(objects):
        if o.is_bot and o.model_name == "*":
            return i
    for i, o in enumerate(objects):
        if o.is_bot:
            return i
    return None


def _packed_to_rgb(packed: int):
    return (
        ((packed >> 16) & 0xFF) / 255.0,
        ((packed >> 8) & 0xFF) / 255.0,
        (packed & 0xFF) / 255.0,
    )
