# Assets

Put a rigged model here (`.glb` or `.gltf`) and press **Sample** in the docker to
load it. `female_rigged.glb` is preferred if present, otherwise the first
`.glb` / `.gltf` in this folder is used. You can also just use **Load .glb**.

## What ships here

- `female_rigged.glb`: a female base mesh with an auto-generated 17-joint rig
  (hips, spine, chest, neck, head, arms, legs) and no finger bones. Its weights
  are wrong in a way that cannot be repaired from the outside (thigh vertices are
  bound to the elbow bone), so it tears when an arm is raised. It exists only so
  the docker has something to show on first run - use your own rigged file for
  real work.
