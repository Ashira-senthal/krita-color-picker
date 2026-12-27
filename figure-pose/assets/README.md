# Assets

Every `.glb` / `.gltf` in this folder shows up in the figure list in the docker's
toolbar. The two named below get a proper label; anything else added here is
listed under its file name.

## What ships here

- `female_rigged.glb`: a female base mesh with an auto-generated 17-joint rig
  (hips, spine, chest, neck, head, arms, legs) and no finger bones. Its weights
  are wrong in a way that cannot be repaired from the outside (thigh vertices are
  bound to the elbow bone), so it tears when an arm is raised. It exists only so
  the docker has something to show on first run - use your own rigged file for
  real work.
- `doll_female.glb`: the ball-jointed doll, rebuilt from the Sketchfab export
  `DollF.glb` by `tools/build_doll.py`. 47 joints: the 17 body bones above plus
  30 finger bones (3 phalanges x 5 digits x 2 hands). Every part of the doll is
  its own rigid shell bound 100% to one bone - it deforms like a real ball-joint
  doll, which means it never stretches or smears. The source file had no rig at
  all, three copies of the doll and an outline shell per part; all of that apart
  from the standing copy is gone.

The doll came from a user-supplied `DollF.glb` download; check its own licence
before redistributing the rebuilt file.
