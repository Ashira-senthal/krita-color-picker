# Figure Pose Reference (Krita plugin)

A Krita docker that loads a rigged `.glb` figure, pose its joints, orbit the camera,
and export the render as a new layer.

## Install
1. Copy `figure_pose/` and `figure_pose.desktop` into Krita's `pykrita` folder.
2. Restart Krita, then enable it under Settings > Dockers.

## Notes
- The Krita docker is untested inside Krita so far.
- Auto-rigging of static models is in `figure_pose/autorig.py`; the build
  script that targets a specific file is not included.
- Test: `python3 tests/run_pipeline.py` (needs numpy).
