import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from figure_pose.autorig import load_source_meshes, joint_positions, skin_weights, write_rigged_glb

SRC = sys.argv[1]
OUT = sys.argv[2]
pos, nrm, tris = load_source_meshes(SRC, [0])
print("verts", len(pos), "tris", len(tris), "height", round(float(pos[:,1].max()-pos[:,1].min()), 3))
print("bounds min", pos.min(0).round(3).tolist(), "max", pos.max(0).round(3).tolist())
J = joint_positions(pos)
H = pos[:,1].max() - pos[:,1].min()
j_idx, w = skin_weights(pos, J, sigma=0.05 * H)
write_rigged_glb(OUT, pos, nrm, tris, J, j_idx, w)
for k in ("hips", "head", "wrist.L", "wrist.R", "ankle.L", "ankle.R", "knee.L", "elbow.L"):
    print(k, np.round(J[k], 3).tolist())
print("wrote", OUT)
