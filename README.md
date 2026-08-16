# pym3g

A small library to parse **and** evaluate JSR 184 format `.m3g` files. These
files are mostly used in J2ME mobile games.

The parser/writer mirrors the binary layout of the M3G format; the runtime
layer (matrix / quaternion math, keyframe animation and scene-graph helpers)
is ported from [KEmulator](https://github.com/shinovon/KEmulator)'s
`javax.microedition.m3g` implementation so the behaviour matches the reference
emulator.


### Example usage
---
Included is a small demo utility to print out all the properties of a .m3g file
when the module is called directly:

```python
$ python -m pym3g testfiles/vrally/car_subaru.m3g
(0) Header:
        Version: 1.0
        Has external references: False
        Total file size: 6277
        Approximate content size: 6277
        Authoring field text: ''

(1) VertexArray:
        Component Size: 2
        Component Count: 3
        Encoding: 0
        Vertex Count: 339
        Vertices: Array of 339 items

(2) VertexArray:
        Component Size: 1
        Component Count: 3
        Encoding: 0
        Vertex Count: 339
        Vertices: Array of 339 items

(3) VertexArray:
        Component Size: 1
........
```

### Runtime / animation (ported from KEmulator)
---
Beyond reading and writing, pym3g can evaluate the scene graph the same way
KEmulator does:

```python
from pym3g.file import M3GFile
from pym3g.transform import Transform

m3g = M3GFile("scene.m3g")

# Build parent links so Node.getTransformTo / getRoot work (also done on read).
m3g.build_scene_graph()

# Sample a keyframe sequence at a given sequence time.
keyframes = m3g.get_object(...)          # some KeyframeSequence
out = [0.0] * keyframes.component_count
keyframes.sample(500, out)

# Evaluate every animation track in the whole file at world time t.
m3g.animate(1234)

# Compose a node's local transform (T * R * S * general).
t = Transform()
node.get_composite_transform(t)

# Follow ExternalReference URIs and load the referenced files.
resolved = m3g.resolve_external_references()
```

The animation engine supports all M3G interpolation modes (`STEP`, `LINEAR`,
`SLERP`, `SPLINE`, `SQUAD`) and repeat modes (`CONSTANT`, `LOOP`), full
`AnimationController` / `AnimationTrack` contribution accumulation, and
per-object `update_property` handlers for every animatable property
(`TRANSLATION`, `SCALE`, `ORIENTATION`, `ALPHA`, `PICKABILITY`, `VISIBILITY`,
`COLOR`, `CROP`, `MORPH_WEIGHTS`, …).

### Running the tests
---
```python
$ PYTHONPATH=. python pym3g/tests/test_runtime.py
```


### OpenSM3D level wrapper and viewer
---
`pym3g.sm3d` wraps the binary formats used by
[OpenSM3D](https://github.com/aldekotan/OpenSM3D) (Stalker Mobile 3D):

* `pym3g.sm3d.objects.read_objects` parses the `objects` catalog
  (model source, model/texture name, blend mode, m3g id, scale, ...).
* `pym3g.sm3d.z1.read_z1` parses the custom `.z1` static mesh format used by
  the game (`ResourceLoader.loadZ1Model`).
* `pym3g.sm3d.level.read_level` parses `gamedata/levels/lN` and reproduces the
  `mirrorLocationByZ()` coordinate flip the engine applies.
* `pym3g.sm3d.scene.load_scene` combines everything — level, `.z1` meshes,
  bundled `.m3g` files (`Lights.m3g`, `ForestDecors.m3g`, `pers.m3g`),
  textures and indexed `.data/.pal` images — into a list of placements with
  ready-to-upload geometry and 4×4 model matrices.

An OpenGL viewer modelled after KEmulator's M3G look but with a **Blender-style
fly / orbit camera** is included:

```
$ pip install -r requirements.txt
$ python -m pym3g.sm3d.viewer external/OpenSM3D/SM3D/res 0
```

Controls:

| Input | Action |
| --- | --- |
| Left mouse drag | orbit around focus |
| Middle mouse drag | pan |
| Right mouse drag / wheel | zoom |
| `W`/`A`/`S`/`D` | fly forward/left/back/right |
| `Space` / `Shift` | fly up / down |
| `F` | frame whole scene |
| `G` | toggle grid |
| `B` | toggle bounding boxes |
| `L` | toggle light widgets |
| `1`/`2`/`3` | solid / wireframe / textured-wire overlay |

Pass `--no-background`, `--no-meshes`, `--no-activable`, `--no-bots` or
`--no-lights` to hide individual object categories.
