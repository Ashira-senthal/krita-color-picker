# 3D Figure Pose (Krita plugin)

A Krita docker that loads a rigged `.glb` figure, lets you pose its joints with
on-canvas handles (or sliders), orbit/zoom the camera, change body proportions,
save and reload poses, and send the render to a layer.

No external dependencies: pure Python, runs on Krita 5 (PyQt5) and Krita 6
(PyQt6).

## Install
1. Copy `figure_pose/` and `figure_pose.desktop` into Krita's `pykrita` folder:
   - Linux: `~/.local/share/krita/pykrita/`
   - Windows: `%APPDATA%\\krita\\pykrita\\`
   - macOS: `~/Library/Application Support/krita/pykrita/`
2. Restart Krita, then enable **3D Figure Pose** under Settings > Dockers.
3. Choose a figure from the **Figure** list at the top of the docker, or press
   **Load .glb**.

## Loading a rig
Any rigged `.glb` or `.gltf` works (embedded or side-car buffers, one or more
skins). Two ways in:

- The **Figure** list holds every bundled figure followed by the models you
opened from elsewhere (newest first, up to eight), so switching between the two
or three you actually use is one click. It reopens the last figure you had when
Krita starts.
- **Load .glb** and pick the file. The dialog remembers the last folder.
- Drop it into `assets/` and it joins the bundled figures (anything that is not
one of the named ones is listed by file name).

### Bundled figures

| figure | joints | notes |
|---|---|---|
| **Female body** (`female_rigged.glb`) | 17 | auto-rigged base mesh; its weights are broken (thigh vertices follow the elbow), so a raised arm tears it |
| **Female doll - ball joints** (`doll_female.glb`) | 47 | the ball-jointed doll: real doll joints plus 30 finger bones. Every part is rigidly bound to one bone, so it cannot smear or stretch |
| **Mira rigged** (`mira_rigged.glb`) | 49 | smooth-skinned anime base body with finger bones; CC BY 4.0 by GreyWax, see `assets/README.md` |

The two female figures are placeholders so the docker has something to show;
use Mira or your own rigged file for real work.

Joint names do not need a particular convention: `hand.L`, `Hand_L`,
`mixamorig:LeftHand` and `J_Bip_L_Hand` are all understood, and are grouped,
mirrored and (for fingers) curled accordingly.

Deformation quality comes from the rig's own skin weights: a rig that deforms
cleanly in Blender or CSP will deform cleanly here too.

## Posing
- Drag a white dot to pose. The drag only turns bones inside the limb you
grabbed, and never the hips, so the figure cannot tip over while you pose it.
  Hover a dot to see which joint it is.
- Every joint has anatomical limits, applied as a swing-twist limit: the bone may
point anywhere inside a cone from its rest direction, and may twist about its own
length by a small amount. A knee stops at 150 degrees, a shoulder cone is 100,
wrists 70, fingers 100, spine 30. The X/Y/Z sliders obey the same limits.
- Dragging the hips does nothing; use the sliders for that, or lock a joint to
use it as a pivot.
- Drag empty space to orbit, right/middle drag to pan, wheel to zoom,
  double-click to reset the view.
- **Lock** a joint to make it the pivot for dragging other parts.
- Use the X/Y/Z sliders for precise edits; **Reset joint** / **Reset pose**.
- **Mirror L<->R** mirrors the pose across the body.

## Hands
Grip presets need a rig with finger bones. When the loaded figure has them
(the doll does, 3 bones x 5 digits x 2 hands), the Hands tab offers
Open / Relax / Fist / Point / Pinch presets and a curl slider. The finger bones
are built so that a positive curl closes the hand toward its palm.

## Performance
All the vertex maths and the rasteriser use numpy when Krita's Python has it,
and fall back to plain Python when it does not (no numpy: usable, but a dense
mesh will crawl). On top of that:

- a dense mesh is decimated for the preview only (vertex clustering down to
  ~11k triangles); the export always renders the full mesh;
- the preview resolution adapts: it drops while you drag a joint and climbs back
  when you let go, staying inside a ~30 ms frame budget;
- sub-pixel triangles are skipped while dragging, which is invisible at preview
  size but saves a lot on dense meshes;
- an idle frame is rendered at up to 400 px, an export at whatever size you pick.

Measured here:

Drag frames always use a coarse copy (~5k triangles) at ~240 px, so their
cost does not grow with the model: a 1M-triangle figure previews with the same
triangle budget as a 20k one. Releasing the joint re-renders with a finer copy
(~11-14k triangles) at up to 400 px; export always uses the full mesh.

| model | drag frame | settled frame |
|---|---|---|
| bundled body, 5.2k tris | ~13 ms | ~40 ms |
| bundled doll, 158k tris | ~12 ms | ~42 ms |
| 108k-triangle rig | ~10 ms | ~31 ms |

An export at 1024 px from the 108k mesh takes ~0.3 s, and the preview copies
cost about 0.6 s once per load.

## Camera and body
The camera is a real lens, the way a 3D drawing figure's camera is:

    FOV = 2 * arctan(d / 2f)      d = 36 mm sensor, f = focal length

- Camera tab: yaw, pitch, zoom and **Lens** in millimetres (12-200 mm, default
  50 mm, the reference lens). The angle is computed from the formula above, and
  the `Lens ... field of view` line under the slider shows the result.
- The orbit distance is solved so the figure fills the frame at any focal
  length, so a long lens flattens perspective and a wide lens exaggerates it
  instead of just cropping.
- Zoom moves the camera closer (a dolly). Wheel zooms, drag orbits, right drag
  pans. Camera settings are part of saved poses.
- Body tab: height and head-to-body ratio, reset to default. Framing follows
the body proportions.

## Canvas export
- Choose size and style (Shaded / Silhouette), layer name.
- **Send to layer** replaces or adds the named layer, centred on the canvas.
- **New document + send** creates an RGBA/U8 document first.

## Rebuilding the doll
`assets/doll_female.glb` is generated, not hand-made. The source (`DollF.glb`)
holds three copies of the doll - standing, posed and an exploded parts kit -
with every part as its own object and no skin at all. The tool keeps the
standing copy, drops the other two and every outline shell, rebuilds the
skeleton from the doll's ball joints, adds the finger chains, fixes the winding
(which the source gets wrong on whole patches of faces), and writes one mesh
rigidly bound to the bones:

    python3 tools/build_doll.py /path/to/DollF.glb -o assets/doll_female.glb

## Saving poses
Poses (including camera and body) are stored as JSON in
`~/.local/share/krita/figure_pose/poses.json`.

## Status
Core math, skinning, rasterizer and camera are exercised outside Krita.
The docker itself is written against the Krita Python API; please report any
API mismatch you hit while using it.
