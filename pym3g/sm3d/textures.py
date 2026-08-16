"""
Texture loading for OpenSM3D assets.

Supports:
* regular PNG files (loaded with Pillow, nearest-neighbour filtered like the
  J2ME engine),
* the custom indexed ``.data`` / ``.data.pal`` format used for ``texobj1`` /
  ``texobj2`` (see ``ModChanges.loadIndexedImage``).

Returned images are always ``RGBA`` :class:`PIL.Image.Image` objects ready to be
uploaded to OpenGL.
"""

from __future__ import annotations

import os
from typing import Optional

from PIL import Image


def _load_indexed(data_path: str) -> Image.Image:
    """Load a ``.data`` + ``.data.pal`` indexed texture.

    Mirrors ``ModChanges.loadIndexedImage``. The header gives width/height as
    ``byte + 1``; indices follow row-major; the palette is 256 RGBA entries
    with the special rule that palette entry 0 is transparent when its RGB is
    ``0x00ff00``.
    """
    with open(data_path, "rb") as is_data:
        w = is_data.read(1)[0] + 1
        h = is_data.read(1)[0] + 1
        indexes = is_data.read(w * h)

    pal_path = data_path + ".pal"
    palette = bytearray(256 * 4)
    with open(pal_path, "rb") as is_pal:
        for i in range(256):
            r = is_pal.read(1)[0]
            g = is_pal.read(1)[0]
            b = is_pal.read(1)[0]
            rgb = (r << 16) | (g << 8) | b
            if i != 0 or rgb != 0x00FF00:
                rgb |= 0xFF000000
            a = (rgb >> 24) & 0xFF
            palette[i * 4 + 0] = (rgb >> 16) & 0xFF
            palette[i * 4 + 1] = (rgb >> 8) & 0xFF
            palette[i * 4 + 2] = rgb & 0xFF
            palette[i * 4 + 3] = a

    img = Image.frombytes("P", (w, h), bytes(indexes))
    img.putpalette(bytes(palette[i * 4 + j] for i in range(256) for j in range(3)))
    img.info["transparency"] = 0
    rgba = img.convert("RGBA")
    # Apply palette alpha channel (Pillow only reads RGB from putpalette).
    src = rgba.load()
    for y in range(h):
        for x in range(w):
            idx = indexes[y * w + x]
            r0, g0, b0, _ = src[x, y]
            src[x, y] = (r0, g0, b0, palette[idx * 4 + 3])
    return rgba


def load_texture(res_dir: str, name: str) -> Optional[Image.Image]:
    """Resolve *name* against the SM3D resource folders and return RGBA image."""
    if not name:
        return None

    # The m3g bundles may reference textures that live next to them (e.g.
    # texforest1.png exists both in meshes/m3g and textures/). Prefer the
    # canonical textures directory but fall back to the m3g folder.
    candidates = [
        os.path.join(res_dir, "gamedata", "textures", name),
        os.path.join(res_dir, "gamedata", "meshes", "m3g", name),
    ]
    for path in candidates:
        if os.path.exists(path):
            stem = path[:-4] if path.lower().endswith(".png") else path
            if os.path.exists(stem + ".data"):
                return _load_indexed(stem + ".data")
            try:
                img = Image.open(path).convert("RGBA")
                img.load()
                return img
            except Exception:  # noqa: BLE001
                pass
        # Also try the indexed ``.data`` companion when *name* was given
        # without an extension (e.g. "texobj1" / "texobj1.data").
        base, ext = os.path.splitext(path)
        if ext.lower() in (".data", "") and os.path.exists(base + ".data"):
            return _load_indexed(base + ".data")
    return None
