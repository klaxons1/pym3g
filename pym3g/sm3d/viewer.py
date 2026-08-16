"""
OpenGL viewer for OpenSM3D levels, modelled after KEmulator's fixed-function
M3G look but with a Blender-style fly / orbit camera.

Run with::

    python -m pym3g.sm3d.viewer <res_dir> <level_id>

Controls (Blender-ish):
  * Left mouse drag     - orbit around the focus point
  * Middle mouse drag   - pan the view
  * Right mouse drag    - zoom
  * Wheel               - zoom
  * W/A/S/D             - fly forward/left/back/right
  * Space / Shift       - fly up / down
  * F                   - frame the whole scene
  * G                   - toggle grid
  * B                   - toggle bounding boxes of placements
  * L                   - toggle light widgets
  * Wired 1 / 2 / 3     - solid / wireframe / textured-wireframe overlay
  * Esc / Q             - quit
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pygame

from PIL import Image

# ``OpenGL.GL`` is imported lazily inside Viewer so that importing this module
# (for example to reuse FlyCamera from tests) does not require a working GL
# library at import time.
GL = None


def _require_gl():
    global GL
    if GL is None:
        from OpenGL import GL as _GL  # noqa: WPS433
        GL = _GL
    return GL

from pym3g.sm3d.scene import (
    MaterialInfo,
    Placement,
    RenderMesh,
    Scene,
    SceneLight,
    load_scene,
    placement_world_matrix,
    update_m3g_animations,
)
from pym3g.sm3d.textures import load_texture


# ---------------------------------------------------------------------------
# Shaders
# ---------------------------------------------------------------------------

VS = """#version 120
varying vec3 v_normal;
varying vec2 v_uv;
varying vec3 v_world;
uniform vec2 u_uv_offset = vec2(0.0, 0.0);
void main() {
    v_normal = normalize(gl_NormalMatrix * gl_Normal);
    v_uv = gl_MultiTexCoord0.xy + u_uv_offset;
    vec4 wp = gl_ModelViewMatrix * gl_Vertex;
    v_world = wp.xyz;
    gl_Position = ftransform();
    gl_FrontColor = gl_Color;
}
"""

FS = """#version 120
uniform sampler2D u_tex;
uniform int u_has_tex;
uniform int u_unlit;
uniform int u_alpha_test;
uniform float u_alpha_threshold;
uniform vec3 u_emissive;
uniform vec4 u_diffuse;
uniform vec3 u_ambient;
uniform int u_num_lights;
uniform vec3 u_light_pos[8];
uniform vec3 u_light_color[8];
uniform float u_light_intensity[8];
uniform int u_light_mode[8];
varying vec3 v_normal;
varying vec2 v_uv;
varying vec3 v_world;

void main() {
    vec4 base = u_diffuse;
    if (u_has_tex == 1) {
        vec4 t = texture2D(u_tex, v_uv);
        base *= t;
    }
    if (u_alpha_test == 1 && base.a < u_alpha_threshold) {
        discard;
    }

    vec3 n = normalize(v_normal);
    vec3 color = u_emissive;
    if (u_unlit == 0) {
        color += u_ambient * base.rgb;
        for (int i = 0; i < 8; i++) {
            if (i >= u_num_lights) break;
            vec3 ldir;
            float atten = 1.0;
            if (u_light_mode[i] == 129) {
                // Directional: light_pos stores direction in world space.
                ldir = normalize(-u_light_pos[i]);
            } else {
                vec3 d = u_light_pos[i] - v_world;
                float dist = length(d);
                ldir = d / max(dist, 0.0001);
                atten = 1.0 / (1.0 + 0.05 * dist + 0.005 * dist * dist);
            }
            float ndl = max(dot(n, ldir), 0.0);
            color += base.rgb * u_light_color[i] * u_light_intensity[i] * ndl * atten;
        }
    } else {
        color = base.rgb;
        if (u_emissive != vec3(0.0)) color *= u_emissive;
    }
    gl_FragColor = vec4(color, base.a);
}
"""


# ---------------------------------------------------------------------------
# GPU resources
# ---------------------------------------------------------------------------

class GPUMesh:
    def __init__(self, mesh: RenderMesh, dynamic: bool = False):
        _require_gl()
        self.positions = mesh.positions.astype(np.float32)
        self.normals = mesh.normals.astype(np.float32)
        self.uvs = mesh.uvs.astype(np.float32)
        self.submeshes = mesh.submeshes
        self.vao = 0
        self.vbo_pos = 0
        self.vbo_nrm = 0
        self.vbo_uv = 0
        self._dynamic = dynamic
        self._upload(GL.GL_DYNAMIC_DRAW if dynamic else GL.GL_STATIC_DRAW)

    def _upload(self, usage=None):
        if usage is None:
            usage = GL.GL_STATIC_DRAW
        self._usage = usage
        self.vbo_pos = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_pos)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self.positions.nbytes, self.positions, usage)
        self.vbo_nrm = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_nrm)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self.normals.nbytes, self.normals, usage)
        self.vbo_uv = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_uv)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self.uvs.nbytes, self.uvs, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    def update_positions(self, positions):
        """Replace the position VBO data (used for animated meshes)."""
        if positions.shape != self.positions.shape:
            self.positions = positions.astype(np.float32)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_pos)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, self.positions.nbytes, self.positions, self._usage)
        else:
            np.copyto(self.positions, positions)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_pos)
            GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, self.positions.nbytes, self.positions)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    def draw(self, program, sub):
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glEnableClientState(GL.GL_NORMAL_ARRAY)
        GL.glEnableClientState(GL.GL_TEXTURE_COORD_ARRAY)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_pos)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, None)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_nrm)
        GL.glNormalPointer(GL.GL_FLOAT, 0, None)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo_uv)
        GL.glTexCoordPointer(2, GL.GL_FLOAT, 0, None)
        GL.glDrawArrays(GL.GL_TRIANGLES, sub.start, sub.count)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
        GL.glDisableClientState(GL.GL_NORMAL_ARRAY)
        GL.glDisableClientState(GL.GL_TEXTURE_COORD_ARRAY)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)


class TextureCache:
    def __init__(self, res_dir: str):
        self.res_dir = res_dir
        self._cache: Dict[str, int] = {}

    def get(self, name: str, image2d=None) -> int:
        if name is None:
            return 0
        key = name
        if key in self._cache:
            return self._cache[key]
        img: Optional[Image.Image] = None
        if name == "__image2d__" and image2d is not None:
            img = self._image2d_to_pil(image2d)
        elif name and name != "__image2d__":
            img = load_texture(self.res_dir, name)
        if img is None:
            self._cache[key] = 0
            return 0
        tex = self._upload(img)
        self._cache[key] = tex
        return tex

    def _image2d_to_pil(self, image2d) -> Image.Image:
        w, h = image2d.width, image2d.height
        pixels = bytes(image2d.pixels)
        palette = bytes(image2d.palette) if image2d.palette else b""
        if image2d.format == 100:  # RGBA
            return Image.frombytes("RGBA", (w, h), pixels)
        if image2d.format == 99:  # RGB
            return Image.frombytes("RGB", (w, h), pixels).convert("RGBA")
        if palette:
            img = Image.frombytes("P", (w, h), pixels)
            img.putpalette(palette[:768])
            return img.convert("RGBA")
        return Image.frombytes("L", (w, h), pixels).convert("RGBA")

    @staticmethod
    def _upload(img: Image.Image) -> int:
        _require_gl()
        img = img.convert("RGBA")
        # M3G uses NEAREST filtering by default.
        tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
        data = img.tobytes("raw", "RGBA", 0, -1)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, img.width, img.height, 0,
            GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, data,
        )
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        return tex


# ---------------------------------------------------------------------------
# Blender-style camera
# ---------------------------------------------------------------------------

class FlyCamera:
    def __init__(self):
        self.eye = np.array([0.0, 5.0, 20.0])
        self.target = np.array([0.0, 0.0, 0.0])
        self.up = np.array([0.0, 1.0, 0.0])
        self.fov = 60.0
        self.near = 0.1
        self.far = 5000.0
        self.fly_speed = 10.0
        self._keys = set()

    def frame(self, mins, maxs):
        center = (mins + maxs) * 0.5
        size = float(np.linalg.norm(maxs - mins))
        dist = max(size * 0.9, 5.0)
        self.target = center.astype(np.float64)
        self.eye = self.target + np.array([dist * 0.6, dist * 0.45, dist * 0.8])

    def view_matrix(self):
        f = self.target - self.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, self.up)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        m = np.eye(4)
        m[0, :3] = r
        m[1, :3] = u
        m[2, :3] = -f
        m[0, 3] = -np.dot(r, self.eye)
        m[1, 3] = -np.dot(u, self.eye)
        m[2, 3] = np.dot(f, self.eye)
        return m

    def projection(self, aspect):
        return _perspective(self.fov, aspect, self.near, self.far)

    def basis(self):
        f = self.target - self.eye
        f /= np.linalg.norm(f)
        r = np.cross(f, self.up)
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        return f, r, u

    def orbit(self, dx, dy):
        f, r, u = self.basis()
        offset = self.eye - self.target
        # Rotate offset around world up (yaw) and right (pitch).
        yaw = math.atan2(offset[0], offset[2]) - dx * 0.005
        dist = math.sqrt(offset[0] ** 2 + offset[2] ** 2)
        pitch = max(-1.55, min(1.55, math.asin(max(-1, min(1, offset[1] / np.linalg.norm(offset))))) + dy * 0.005)
        rad = np.linalg.norm(offset)
        offset[0] = rad * math.cos(pitch) * math.sin(yaw)
        offset[1] = rad * math.sin(pitch)
        offset[2] = rad * math.cos(pitch) * math.cos(yaw)
        self.eye = self.target + offset

    def pan(self, dx, dy):
        f, r, u = self.basis()
        dist = np.linalg.norm(self.target - self.eye)
        scale = dist * 0.0015
        move = -r * dx * scale + u * dy * scale
        self.eye += move
        self.target += move

    def zoom(self, delta):
        f = self.target - self.eye
        dist = np.linalg.norm(f)
        factor = math.exp(-delta * 0.0015)
        new_dist = max(0.1, dist * factor)
        self.eye = self.target - f / dist * new_dist

    def fly(self, dt):
        f, r, u = self.basis()
        move = np.zeros(3)
        if pygame.K_w in self._keys:
            move += f
        if pygame.K_s in self._keys:
            move -= f
        if pygame.K_a in self._keys:
            move -= r
        if pygame.K_d in self._keys:
            move += r
        if pygame.K_SPACE in self._keys:
            move += self.up
        if pygame.K_LSHIFT in self._keys or pygame.K_RSHIFT in self._keys:
            move -= self.up
        if np.linalg.norm(move) > 0:
            move /= np.linalg.norm(move)
            dist = np.linalg.norm(self.target - self.eye)
            speed = self.fly_speed * (1.0 + dist * 0.05)
            self.eye += move * speed * dt
            self.target += move * speed * dt


def _perspective(fov, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov) / 2.0)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2 * far * near) / (near - far)
    m[3, 2] = -1
    return m


# ---------------------------------------------------------------------------
# Renderer / app
# ---------------------------------------------------------------------------

class Viewer:
    def __init__(self, scene: Scene, title: str = "pym3g SM3D viewer",
                 res_dir: str = "", level_id: int = 0, load_flags=None):
        self.scene = scene
        self.res_dir = res_dir
        self.level_id = level_id
        self.load_flags = load_flags or {}
        _require_gl()
        pygame.init()
        pygame.display.set_mode((1280, 800), pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.program = self._compile_program(VS, FS)
        self.gpu_meshes: Dict[str, GPUMesh] = {}
        for key, rm in scene.meshes.items():
            animated = rm.source_node is not None
            self.gpu_meshes[key] = GPUMesh(rm, dynamic=animated)
        self.textures = TextureCache(scene.assets_dir)
        self.camera = FlyCamera()
        mins, maxs = scene.bounds()
        self.camera.frame(mins, maxs)
        self.show_grid = True
        self.show_bounds = False
        self.show_lights = True
        self.wireframe = False
        self.textured_wire = False
        self.animate = True
        self.anim_time = 0
        self.font = pygame.font.SysFont("monospace", 14)
        self._compile_line_resources()

    # -- GL setup --------------------------------------------------------
    def _compile_program(self, vs, fs):
        _require_gl()

        def shader(kind, src):
            s = GL.glCreateShader(kind)
            GL.glShaderSource(s, src)
            GL.glCompileShader(s)
            if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
                log = GL.glGetShaderInfoLog(s)
                raise RuntimeError(log)
            return s
        prog = GL.glCreateProgram()
        GL.glAttachShader(prog, shader(GL.GL_VERTEX_SHADER, vs))
        GL.glAttachShader(prog, shader(GL.GL_FRAGMENT_SHADER, fs))
        GL.glBindAttribLocation(prog, 0, "a_pos")
        GL.glBindAttribLocation(prog, 1, "a_nrm")
        GL.glBindAttribLocation(prog, 2, "a_uv")
        GL.glLinkProgram(prog)
        if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
            raise RuntimeError(GL.glGetProgramInfoLog(prog))
        return prog

    def _compile_line_resources(self):
        self.line_vbo = GL.glGenBuffers(1)
        self.line_program = self._compile_program(LINE_VS, LINE_FS)

    # -- per-frame -------------------------------------------------------
    def run(self):
        running = True
        while running:
            dt = self.clock.tick(60) / 1000.0
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    self.camera._keys.add(event.key)
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_g:
                        self.show_grid = not self.show_grid
                    elif event.key == pygame.K_b:
                        self.show_bounds = not self.show_bounds
                    elif event.key == pygame.K_l:
                        self.show_lights = not self.show_lights
                    elif event.key == pygame.K_f:
                        mins, maxs = self.scene.bounds()
                        self.camera.frame(mins, maxs)
                    elif event.key == pygame.K_1:
                        self.wireframe = False
                        self.textured_wire = False
                    elif event.key == pygame.K_2:
                        self.wireframe = True
                        self.textured_wire = False
                    elif event.key == pygame.K_3:
                        self.wireframe = False
                        self.textured_wire = True
                    elif event.key == pygame.K_p:
                        self.animate = not self.animate
                    elif event.key == pygame.K_r:
                        self.anim_time = 0
                    elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                        self._switch_level(
                            self.level_id + (1 if event.key == pygame.K_RIGHT else -1)
                        )
                elif event.type == pygame.KEYUP:
                    self.camera._keys.discard(event.key)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        self._dragging = "orbit"
                    elif event.button == 2:
                        self._dragging = "pan"
                    elif event.button == 3:
                        self._dragging = "zoom"
                    elif event.button == 4:
                        self.camera.zoom(120)
                    elif event.button == 5:
                        self.camera.zoom(-120)
                elif event.type == pygame.MOUSEBUTTONUP:
                    self._dragging = None
                elif event.type == pygame.MOUSEMOTION and getattr(self, "_dragging", None):
                    dx, dy = event.rel
                    if self._dragging == "orbit":
                        self.camera.orbit(dx, dy)
                    elif self._dragging == "pan":
                        self.camera.pan(dx, dy)
                    elif self._dragging == "zoom":
                        self.camera.zoom(dy)
                elif event.type == pygame.VIDEORESIZE:
                    GL.glViewport(0, 0, event.w, event.h)
            self.camera.fly(dt)
            if self.animate:
                self.anim_time += int(dt * 1000)
                self.update_animations()
            self.render()
            self._draw_hud()
            pygame.display.flip()
        pygame.quit()

    def render(self):
        _require_gl()
        w, h = pygame.display.get_surface().get_size()
        GL.glViewport(0, 0, w, h)
        bg = self.scene.background_color
        GL.glClearColor(bg[0] * 0.4, bg[1] * 0.4, bg[2] * 0.4, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_CULL_FACE)
        GL.glCullFace(GL.GL_BACK)

        proj = self.camera.projection(w / max(h, 1))
        view = self.camera.view_matrix()
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadMatrixf(proj.T.astype(np.float32))
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadMatrixf(view.T.astype(np.float32))

        if self.show_grid:
            self._draw_grid()
        if self.show_lights:
            self._draw_lights(view, proj)
        if self.show_bounds:
            self._draw_bounds()

        self._draw_scene(view, proj)

    def _switch_level(self, new_level: int):
        if not self.res_dir:
            return
        path = os.path.join(self.res_dir, "gamedata", "levels", f"l{new_level}")
        if not os.path.exists(path):
            return
        self.level_id = new_level
        new_scene = load_scene(self.res_dir, new_level, **self.load_flags)
        self.scene = new_scene
        self.gpu_meshes.clear()
        for key, rm in new_scene.meshes.items():
            self.gpu_meshes[key] = GPUMesh(
                rm, dynamic=rm.source_node is not None,
            )
        self.textures = TextureCache(new_scene.assets_dir)
        mins, maxs = new_scene.bounds()
        self.camera.frame(mins, maxs)
        self.anim_time = 0
        pygame.display.set_caption(f"pym3g SM3D - l{new_level}")

    def update_animations(self):
        update_m3g_animations(self.scene, self.anim_time)
        for key, rm in self.scene.meshes.items():
            if rm.source_node is not None:
                gpu = self.gpu_meshes.get(key)
                if gpu is not None:
                    gpu.update_positions(rm.positions)

    def _draw_hud(self):
        w, h = pygame.display.get_surface().get_size()
        lines = [
            f"pym3g SM3D viewer   [F]rame [G]rid [B]ounds [L]ights "
            f"[P]lay/Pause [R]eset anim",
            f"placements: {len(self.scene.placements)}   "
            f"meshes: {len(self.scene.meshes)}   "
            f"lights: {len(self.scene.lights)}   "
            f"anim: {'on' if self.animate else 'off'} t={self.anim_time}",
            "WASD fly, LMB orbit, MMB pan, RMB/wheel zoom",
        ]
        y = 8
        GL.glUseProgram(0)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        GL.glOrtho(0, w, h, 0, -1, 1)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPushMatrix()
        GL.glLoadIdentity()
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        for line in lines:
            surf = self.font.render(line, True, (230, 230, 230), (10, 10, 14, 200))
            data = pygame.image.tobytes(surf, "RGBA", True)
            tex = self._hud_texture(data, surf.get_width(), surf.get_height())
            self._blit_hud_texture(tex, 8, y, surf.get_width(), surf.get_height())
            GL.glDeleteTextures(1, [tex])
            y += surf.get_height() + 2
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glPopMatrix()
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glPopMatrix()

    def _hud_texture(self, data, w, h):
        tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, w, h, 0,
            GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, data,
        )
        return tex

    def _blit_hud_texture(self, tex, x, y, w, h):
        GL.glEnable(GL.GL_TEXTURE_2D)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
        GL.glColor4f(1, 1, 1, 1)
        GL.glBegin(GL.GL_TRIANGLE_STRIP)
        for (u, v, px, py) in (
            (0, 1, x, y),
            (1, 1, x + w, y),
            (0, 0, x, y + h),
            (1, 0, x + w, y + h),
        ):
            GL.glTexCoord2f(u, v)
            GL.glVertex2f(px, py)
        GL.glEnd()
        GL.glDisable(GL.GL_TEXTURE_2D)

    def _texture_alias(self, name):
        if name in ("texobj1.png", "texobj2.png"):
            return name[:-4] + ".data"
        return name

    def _uv_offset(self, u, v):
        loc = GL.glGetUniformLocation(self.program, "u_uv_offset")
        if loc >= 0:
            GL.glUniform2f(loc, u, v)

    def _set_lights(self, view):
        lights = self.scene.lights[:8]
        GL.glUniform1i(GL.glGetUniformLocation(self.program, "u_num_lights"), len(lights))
        pos = np.zeros((8, 3), dtype=np.float32)
        col = np.zeros((8, 3), dtype=np.float32)
        inten = np.zeros(8, dtype=np.float32)
        modes = np.zeros(8, dtype=np.int32)
        for i, lt in enumerate(lights):
            if lt.mode == 129:  # directional: store direction (negated forward)
                d = (view @ lt.matrix)[:3, 2]
                pos[i] = d
            else:
                wp = (lt.matrix @ np.array([0, 0, 0, 1.0]))[:3]
                ep = (view @ np.append(wp, 1.0))[:3]
                pos[i] = ep
            col[i] = lt.color
            inten[i] = lt.intensity
            modes[i] = lt.mode
        GL.glUniform3fv(GL.glGetUniformLocation(self.program, "u_light_pos"), 8, pos)
        GL.glUniform3fv(GL.glGetUniformLocation(self.program, "u_light_color"), 8, col)
        GL.glUniform1fv(GL.glGetUniformLocation(self.program, "u_light_intensity"), 8, inten)
        GL.glUniform1iv(GL.glGetUniformLocation(self.program, "u_light_mode"), 8, modes)

    def _draw_scene(self, view, proj):
        GL.glUseProgram(self.program)
        amb = self.scene.ambient_color
        GL.glUniform3f(GL.glGetUniformLocation(self.program, "u_ambient"), amb[0], amb[1], amb[2])
        self._set_lights(view)

        loc_tex = GL.glGetUniformLocation(self.program, "u_tex")
        loc_has = GL.glGetUniformLocation(self.program, "u_has_tex")
        loc_unlit = GL.glGetUniformLocation(self.program, "u_unlit")
        loc_atest = GL.glGetUniformLocation(self.program, "u_alpha_test")
        loc_athresh = GL.glGetUniformLocation(self.program, "u_alpha_threshold")
        loc_emi = GL.glGetUniformLocation(self.program, "u_emissive")
        loc_diff = GL.glGetUniformLocation(self.program, "u_diffuse")

        # Sort opaque first, then transparent by layer.
        placements = sorted(
            self.scene.placements,
            key=lambda p: (self._is_transparent(p), p.layer),
        )
        for p in placements:
            gpu = self.gpu_meshes.get(p.mesh_key)
            rm = self.scene.meshes.get(p.mesh_key)
            if gpu is None or rm is None:
                continue
            # Billboard sprites: replace rotation with camera-facing basis.
            world = placement_world_matrix(p, rm).copy()
            if p.mesh_key.startswith("sprite:"):
                # Camera right/up in world space.
                right = view[0, :3]
                up = view[1, :3]
                fwd = view[2, :3]
                pos = world[:3, 3]
                size = max(p.sprite_size[0], 0.25)
                world[:3, 0] = right * size
                world[:3, 1] = up * size
                world[:3, 2] = -fwd * size
                world[:3, 3] = pos
            GL.glPushMatrix()
            GL.glMultMatrixf(world.T.astype(np.float32))
            mat = view @ world
            for sub in gpu.submeshes:
                m = sub.material
                trans = self._material_transparent(m)
                # M3G CompositingMode blending constants:
                #   64 ALPHA, 65 ALPHA_ADD, 66 MODULATE, 67 MODULATE_X2, 68 REPLACE
                if trans:
                    GL.glEnable(GL.GL_BLEND)
                    if m.blending in (65, 67):  # ALPHA_ADD / MODULATE_X2
                        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
                    else:
                        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
                    GL.glDepthMask(GL.GL_FALSE)
                else:
                    GL.glDisable(GL.GL_BLEND)
                    GL.glDepthMask(GL.GL_TRUE)
                if m.double_sided:
                    GL.glDisable(GL.GL_CULL_FACE)
                else:
                    GL.glEnable(GL.GL_CULL_FACE)
                if not m.depth_write:
                    GL.glDepthMask(GL.GL_FALSE)

                tex = 0
                if m.texture:
                    # The z1 submeshes reference "texobj1/2.png"; OpenSM3D
                    # ships them as indexed .data/.pal pairs. Transparently
                    # map the .png name to its .data sibling when present.
                    tex = self.textures.get(self._texture_alias(m.texture))
                if tex:
                    GL.glActiveTexture(GL.GL_TEXTURE0)
                    GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
                    GL.glUniform1i(loc_tex, 0)
                    GL.glUniform1i(loc_has, 1)
                    # Sprite frame animation (sfire1.png strip): the game uses
                    # 5 frames at 200ms each, staggered by p.anim_time_offset.
                    if p.anim_kind == "sprite_fire":
                        period = (self.anim_time + p.anim_time_offset) % 1000
                        frame = min(4, period // 200)
                        self._uv_offset(frame / 5.0, 0.0)
                    else:
                        self._uv_offset(0.0, 0.0)
                else:
                    GL.glUniform1i(loc_has, 0)
                GL.glUniform1i(loc_unlit, 1 if m.unlit else 0)
                GL.glUniform1i(loc_atest, 1 if m.alpha_test > 0 else 0)
                GL.glUniform1f(loc_athresh, m.alpha_test)
                GL.glUniform3f(loc_emi, *m.emissive)
                GL.glUniform4f(loc_diff, *m.diffuse)
                if self.wireframe:
                    GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
                else:
                    GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
                gpu.draw(self.program, sub)
                if self.textured_wire:
                    GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
                    GL.glUniform1i(loc_has, 0)
                    GL.glUniform3f(loc_emi, 0.2, 0.8, 1.0)
                    gpu.draw(self.program, sub)
                    GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
                GL.glDepthMask(GL.GL_TRUE)
            GL.glPopMatrix()
        GL.glUseProgram(0)

    def _is_transparent(self, p: Placement) -> bool:
        rm = self.scene.meshes.get(p.mesh_key)
        if rm is None:
            return False
        return any(self._material_transparent(s.material) for s in rm.submeshes)

    @staticmethod
    def _material_transparent(m: MaterialInfo) -> bool:
        # Alpha-tested foliage is still opaque (REPLACE blending + discard),
        # so only true blend modes or a translucent diffuse matter here.
        if m.blending in (64, 65, 66, 67):  # ALPHA / ALPHA_ADD / MODULATE / MODULATE_X2
            return True
        if m.diffuse[3] < 1.0:
            return True
        return False

    # -- debug drawing ---------------------------------------------------
    def _draw_grid(self):
        GL.glUseProgram(0)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        size = 500
        step = 10
        lines = []
        for i in range(-size, size + 1, step):
            lines.append((i, 0, -size, i, 0, size))
            lines.append((-size, 0, i, size, 0, i))
        arr = np.array(lines, dtype=np.float32)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.line_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr, GL.GL_DYNAMIC_DRAW)
        GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
        GL.glVertexPointer(3, GL.GL_FLOAT, 0, None)
        GL.glColor(0.35, 0.35, 0.4, 0.6)
        GL.glDrawArrays(GL.GL_LINES, 0, len(lines) * 2)
        GL.glDisableClientState(GL.GL_VERTEX_ARRAY)

    def _draw_lights(self, view, proj):
        GL.glUseProgram(0)
        GL.glDisable(GL.GL_LIGHTING)
        for lt in self.scene.lights:
            wp = (lt.matrix @ np.array([0, 0, 0, 1.0]))[:3]
            GL.glPushMatrix()
            GL.glTranslatef(wp[0], wp[1], wp[2])
            GL.glColor(1, 0.9, 0.3)
            self._draw_wire_cube(0.5)
            GL.glPopMatrix()

    def _draw_bounds(self):
        GL.glUseProgram(0)
        GL.glDisable(GL.GL_LIGHTING)
        GL.glEnable(GL.GL_BLEND)
        for p in self.scene.placements:
            rm = self.scene.meshes.get(p.mesh_key)
            if rm is None or rm.positions.size == 0:
                continue
            mins = rm.positions.min(axis=0)
            maxs = rm.positions.max(axis=0)
            v = np.array([
                [mins[0], mins[1], mins[2]],
                [maxs[0], mins[1], mins[2]],
                [maxs[0], maxs[1], mins[2]],
                [mins[0], maxs[1], mins[2]],
                [mins[0], mins[1], maxs[2]],
                [maxs[0], mins[1], maxs[2]],
                [maxs[0], maxs[1], maxs[2]],
                [mins[0], maxs[1], maxs[2]],
            ], dtype=np.float32)
            edges = [
                (0,1),(1,2),(2,3),(3,0),
                (4,5),(5,6),(6,7),(7,4),
                (0,4),(1,5),(2,6),(3,7),
            ]
            lines = []
            for a, b in edges:
                lines.append(v[a]); lines.append(v[b])
            arr = np.array(lines, dtype=np.float32)
            GL.glPushMatrix()
            GL.glMultMatrixf(p.matrix.T.astype(np.float32))
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.line_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr, GL.GL_DYNAMIC_DRAW)
            GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
            GL.glVertexPointer(3, GL.GL_FLOAT, 0, None)
            GL.glColor(1, 0.2, 0.4, 0.8)
            GL.glDrawArrays(GL.GL_LINES, 0, len(lines))
            GL.glDisableClientState(GL.GL_VERTEX_ARRAY)
            GL.glPopMatrix()

    @staticmethod
    def _draw_wire_cube(s):
        v = np.array([
            [-s,-s,-s],[s,-s,-s],[s,s,-s],[-s,s,-s],
            [-s,-s,s],[s,-s,s],[s,s,s],[-s,s,s],
        ], dtype=np.float32)
        edges = [
            (0,1),(1,2),(2,3),(3,0),
            (4,5),(5,6),(6,7),(7,4),
            (0,4),(1,5),(2,6),(3,7),
        ]
        lines = []
        for a, b in edges:
            lines.append(v[a]); lines.append(v[b])
        arr = np.array(lines, dtype=np.float32)
        # Use immediate mode for these tiny widgets to avoid VBO juggling.
        GL.glBegin(GL.GL_LINES)
        for x, y, z in lines:
            GL.glVertex3f(x, y, z)
        GL.glEnd()


LINE_VS = """#version 120
void main() { gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex; gl_FrontColor = gl_Color; }
"""
LINE_FS = """#version 120
void main() { gl_FragColor = gl_Color; }
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description="OpenSM3D level viewer")
    ap.add_argument(
        "res_dir", nargs="?", default=None,
        help="Path to the SM3D res/ folder. If omitted, a folder selection "
             "dialog opens (if tkinter is available), otherwise a bundled "
             "external/OpenSM3D checkout is used.",
    )
    ap.add_argument("level_id", nargs="?", type=int, default=0, help="Level number (lN)")
    ap.add_argument("--no-background", action="store_true")
    ap.add_argument("--no-meshes", action="store_true")
    ap.add_argument("--no-activable", action="store_true")
    ap.add_argument("--no-bots", action="store_true")
    ap.add_argument("--no-lights", action="store_true")
    args = ap.parse_args(argv)

    res_dir = args.res_dir
    if res_dir is None:
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            chosen = filedialog.askdirectory(
                title="Select OpenSM3D res/ folder",
            )
            root.destroy()
            if chosen:
                res_dir = chosen
        except Exception as exc:  # noqa: BLE001
            print(f"Folder dialog unavailable ({exc}); falling back to default.")

    if res_dir is None:
        here = os.path.dirname(os.path.abspath(__file__))
        res_dir = os.path.abspath(os.path.join(here, "..", "..", "external", "OpenSM3D", "SM3D", "res"))
        print(f"No res_dir provided, defaulting to {res_dir}")

    if not os.path.isdir(res_dir):
        print(
            f"res directory not found: {res_dir}\n"
            "Pass the path as the first argument or choose it in the dialog.",
            file=sys.stderr,
        )
        sys.exit(1)

    scene = load_scene(
        res_dir,
        args.level_id,
        include_background=not args.no_background,
        include_meshes=not args.no_meshes,
        include_activable=not args.no_activable,
        include_bots=not args.no_bots,
        include_lights=not args.no_lights,
    )
    viewer = Viewer(
        scene, title=f"pym3g SM3D - l{args.level_id} - {res_dir}",
        res_dir=res_dir, level_id=args.level_id,
        load_flags={
            "include_background": not args.no_background,
            "include_meshes": not args.no_meshes,
            "include_activable": not args.no_activable,
            "include_bots": not args.no_bots,
            "include_lights": not args.no_lights,
        },
    )
    viewer.run()


if __name__ == "__main__":
    main()
