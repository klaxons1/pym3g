"""
Parser for OpenSM3D's custom ``.z1`` static-mesh format.

This is a byte-for-byte re-implementation of
``ResourceLoader.loadZ1Model`` from OpenSM3D, producing plain Python / numpy
geometry that is easy to upload to OpenGL:

* positions / normals are 8-bit signed, expanded per-triangle (the format
  stores indices, but M3G's ``TriangleStripArray`` is filled with flat
  ``i*3+0/1/2`` indices so every triangle has its own 3 vertices).
* UVs are 8-bit unsigned with an additive bias ``uvXAdd / uvYAdd`` and a
  global ``uvScale`` applied as ``uvScale / 1_000_000``.
* triangles are grouped into *submeshes*, each with its own texture name,
  alpha-test threshold, blending mode and double-sided flag.

The mesh comes out of the file with an implicit scale of ``0.1`` on every
axis (this is what the engine applies via ``mesh.setScale(0.1, 0.1, 0.1)``);
:class:`Z1Mesh` exposes it on :pyattr:`base_scale`.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


@dataclass
class Z1Submesh:
    texture: str
    alpha_test: int          # 0..100 (percent); 0 = untextured / emissive
    blending: int            # CompositingMode blending constant (0 = none)
    double_sided: bool
    # Filled by Z1Mesh.build(): vertex indices [start:start+count] into the
    # parent mesh arrays.
    start: int = 0
    count: int = 0


@dataclass
class Z1Mesh:
    positions: np.ndarray = None    # (N, 3) float32, already scaled by 0.1
    normals: np.ndarray = None      # (N, 3) float32
    uvs: np.ndarray = None          # (N, 2) float32, in GL texture coordinates
    submeshes: List[Z1Submesh] = field(default_factory=list)
    uv_scale: float = 1.0
    base_scale: Tuple[float, float, float] = (0.1, 0.1, 0.1)

    @property
    def vertex_count(self) -> int:
        return 0 if self.positions is None else self.positions.shape[0]


def _read_str8(f) -> str:
    (length,) = struct.unpack(">B", f.read(1))
    return f.read(length).decode("utf-8", errors="replace")


def read_z1(filename) -> Z1Mesh:
    """Parse a ``.z1`` model file."""
    with open(filename, "rb") as f:
        # 16 bytes of header/unused data (two longs in the Java code).
        f.read(16)

        (submesh_count,) = struct.unpack(">b", f.read(1))
        submeshes: List[Z1Submesh] = []
        for _ in range(submesh_count):
            texture = _read_str8(f)
            alpha_test, blending, double_sided = struct.unpack(">BBB", f.read(3))
            submeshes.append(
                Z1Submesh(
                    texture=texture,
                    alpha_test=alpha_test,
                    blending=blending,
                    double_sided=bool(double_sided),
                )
            )

        # --- positions -------------------------------------------------
        (pos_count,) = struct.unpack(">h", f.read(2))
        all_positions = np.frombuffer(f.read(pos_count * 3), dtype=np.int8)
        all_positions = all_positions.astype(np.float32).reshape(-1, 3)

        # --- normals ---------------------------------------------------
        (nrm_count,) = struct.unpack(">h", f.read(2))
        all_normals = np.frombuffer(f.read(nrm_count * 3), dtype=np.int8)
        all_normals = all_normals.astype(np.float32).reshape(-1, 3)

        # --- uvs -------------------------------------------------------
        uv_x_add, uv_y_add, uv_scale = struct.unpack(">iii", f.read(12))
        (uv_count,) = struct.unpack(">h", f.read(2))
        uv_bytes = np.frombuffer(f.read(uv_count * 2), dtype=np.uint8).astype(np.int16)
        uv_bytes = uv_bytes.reshape(-1, 2).copy()
        uv_bytes[:, 0] += uv_x_add
        uv_bytes[:, 1] += uv_y_add
        all_uvs = uv_bytes.astype(np.float32)

        # --- per-triangle submesh / strip id ---------------------------
        (poly_count,) = struct.unpack(">h", f.read(2))
        poly_submesh = np.zeros(poly_count, dtype=np.int32)
        strip_massive = np.zeros(poly_count, dtype=np.int32)
        for i in range(poly_count):
            sm, st = struct.unpack(">bb", f.read(2))
            poly_submesh[i] = sm
            strip_massive[i] = st

        # --- index tables ---------------------------------------------
        pos_ids = np.frombuffer(f.read(poly_count * 3 * 2), dtype=">i2").astype(np.int64)
        nrm_ids = np.frombuffer(f.read(poly_count * 3 * 2), dtype=">i2").astype(np.int64)
        uv_ids = np.frombuffer(f.read(poly_count * 3 * 2), dtype=">i2").astype(np.int64)

    # Expand indexed data into per-vertex arrays (one vertex per corner).
    positions = all_positions[pos_ids] * 0.1
    normals = all_normals[nrm_ids]
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        normals = np.divide(normals, nlen, out=np.zeros_like(normals), where=nlen > 0)
    normals = normals.astype(np.float32)

    uvs = all_uvs[uv_ids]
    # M3G's texcoord scale biases the origin; OpenGL V convention is flipped
    # relative to the J2ME image origin.
    uvs[:, 0] *= (uv_scale / 1_000_000.0)
    uvs[:, 1] = 1.0 - (uvs[:, 1] * (uv_scale / 1_000_000.0))

    mesh = Z1Mesh(
        positions=positions,
        normals=normals,
        uvs=uvs,
        submeshes=submeshes,
        uv_scale=uv_scale / 1_000_000.0,
    )

    # Record vertex ranges for each submesh (3 vertices per triangle, in the
    # order triangles were written).
    for sm_idx, sm in enumerate(submeshes):
        (tri_idx,) = np.where(poly_submesh == sm_idx)
        if tri_idx.size:
            sm.start = int(tri_idx[0] * 3)
            sm.count = int(tri_idx.size * 3)
        else:
            sm.start = 0
            sm.count = 0

    return mesh
