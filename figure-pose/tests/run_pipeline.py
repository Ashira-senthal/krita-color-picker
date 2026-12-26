import sys
sys.path.insert(0, ".")
import numpy as np
from figure_pose.glb import load_glb
from figure_pose.pose import joint_globals, skin_mesh, look_at, perspective, rasterize

m = load_glb("tests/test_rig.glb")
skin = m["skins"][0]
print("joints:", skin["names"])
mesh = m["meshes"][0]
tris = mesh["idx"]

def render(pose, name):
    jg = joint_globals(m, skin, pose)
    pos, nrm = skin_mesh(mesh, jg, skin["ibm"])
    view = look_at(eye=[2.5, 1.5, 4.0], target=[0, 1, 0])
    proj = perspective(40, 1.0, 0.1, 50)
    img = rasterize(pos, nrm, tris, view, proj, 256, light_dir=[0.4, 0.6, 1.0])
    print(name, "covered px:", int((img[..., 3] > 0).sum()))
    return img, pos

rest, p0 = render({}, "rest")
posed, p1 = render({"upper": (0, 0, 90)}, "upper bent 90deg about Z")
# rest pose must reproduce the mesh exactly (skinning sanity)
mesh_pos = mesh["pos"]
print("rest skin error:", float(np.abs(p0 - mesh_pos).max()).__round__(6))
assert np.abs(p0 - mesh_pos).max() < 1e-5
assert np.abs(p1 - mesh_pos).max() > 0.1
np.save("tests/rest.npy", rest); np.save("tests/posed.npy", posed)
print("ok")
