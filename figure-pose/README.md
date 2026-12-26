# Figure Pose Reference (Krita plugin)

A Krita docker that loads a rigged `.glb` figure, lets you pose its joints, orbit the
camera, and export the render as a new layer.

## Install
1. Copy `figure_pose/` and `figure_pose.desktop` into Krita's `pykrita` folder.
2. Restart Krita, then enable it under Settings > Dockers.
3. Click **Load .glb** and pick `assets/female_rigged.glb`.

## Rigging a new model
`python3 tools/rig_single.py <input.glb> <output_rigged.glb>` builds an automatic
17-joint rig for a single static figure. Joint placement is heuristic, so check the
pose after rigging and adjust if needed.

## Notes
- The Krita docker is untested inside Krita so far.
- Test: `python3 tests/run_pipeline.py` (needs numpy).
- Licence: personal use only (see the repo's LICENSE).
