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
3. Click **Sample** to load the bundled figure, or **Load .glb**.

## Posing
- Drag a white dot on the figure to pose the limb (CCD inverse kinematics).
- Drag empty space to orbit, right/middle drag to pan, wheel to zoom,
  double-click to reset the view.
- **Lock** a joint to make it the pivot for dragging other parts.
- Use the X/Y/Z sliders for precise edits; **Reset joint** / **Reset pose**.
- **Mirror L<->R** mirrors the pose across the body.

## Hands
The bundled figure has no finger bones, so grip presets need a rig that
includes fingers (see `has_fingers`). When present, the Hands tab offers
Open / Relax / Fist / Point / Pinch presets and a curl slider.

## Camera and body
- Camera tab: yaw, pitch, zoom, lens (field of view). Camera is part of saved
  poses.
- Body tab: height and head-to-body ratio, reset to default.

## Canvas export
- Choose size and style (Shaded / Silhouette), layer name.
- **Send to layer** replaces or adds the named layer, centred on the canvas.
- **New document + send** creates an RGBA/U8 document first.

## Saving poses
Poses (including camera and body) are stored as JSON in
`~/.local/share/krita/figure_pose/poses.json`.

## Status
Core math, skinning, rasterizer and camera are exercised outside Krita.
The docker itself is written against the Krita Python API; please report any
API mismatch you hit while using it.
