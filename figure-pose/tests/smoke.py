"""Run with:  python3 tests/smoke.py   (no Krita, no numpy needed)."""
import math
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# --- core (no Qt) ---------------------------------------------------------
from figure_pose import glb, linalg, pose, render, presets, skin

model = glb.load_glb(os.path.join(ROOT, "assets", "female_rigged.glb"))
rig = pose.Rig(model)
assert len(rig.joint_names) == 17, rig.joint_names
assert rig.has_fingers() is False

props = {"height": 1.1, "heads": 6.5}
center, radius = rig.frame(props)
assert radius > 0
lo, hi = rig.frame_bounds(props)
view = render.View(center, radius, 30, 6, 1.0, box=(lo, hi))
buf, covered, screens = render.render(rig, {}, props, view, 64, mode="shaded")
assert covered > 0 and len(buf) == 64 * 64 * 4
assert len(screens) == len(rig.joint_names)
assert abs(view.lens - render.DEFAULT_LENS_MM) < 1e-9

# camera: FOV = 2*arctan(d/2f), and the framing solves the distance from it
assert abs(math.degrees(render.lens_fov(50, 36)) - 39.5978) < 1e-3
assert abs(math.degrees(render.lens_fov(100, 36)) - 20.4079) < 1e-3


def silhouette_rows(view, size=128):
    buf, covered, _ = render.render(rig, {}, props, view, size, mode="silhouette")
    assert covered > 0, "nothing drawn"
    rows = [y for y in range(size)
            if any(buf[y * size * 4 + x * 4 + 3] for x in range(size))]
    return rows[0], rows[-1], size


# every lens frames the same figure: closer for wide angles, farther for long
prev_dist = 0.0
for lens in (12, 24, 50, 85, 200):
    v = render.View(center, radius, 30, 6, 1.0, lens, box=(lo, hi))
    assert abs(math.degrees(render.lens_fov(lens)) - v.fov_y) < 0.5
    assert v.dist > prev_dist, "a longer lens must stand farther back"
    prev_dist = v.dist
    top, bottom, size = silhouette_rows(v)
    assert top >= 1 and bottom <= size - 2, "figure left the frame at %d mm" % lens
    assert (bottom - top) >= 0.60 * size, "figure too small at %d mm" % lens

# zoom is a dolly: same lens, camera closer
z = render.View(center, radius, 30, 6, 2.0, box=(lo, hi))
assert z.dist < view.dist

# IK + lock + clamp
p = {}
touched = rig.solve_ik(p, props, "elbow.L", (0.2, 0.4, 0.1), max_bones=2)
assert touched, "IK should move something"
locked = rig.solve_ik({}, props, "elbow.L", (0.2, 0.4, 0.1), max_bones=2,
                     locked={"shoulder.L"})
# locking the direct parent stops the chain (pivot behaviour)
assert "shoulder.L" not in locked

pose.clamp_pose(p)
assert all(len(v) == 9 for v in p.values())

# a drag must never tip the figure: no body joints in a limb chain, and the
# root is not draggable at all
assert rig.drag_chain("wrist.L", 2, ()) == ["elbow.L", "shoulder.L"]
assert rig.drag_chain("ankle.R", 2, ()) == ["knee.R", "hip.R"]
assert rig.drag_chain("head", 2, ()) == ["neck"]
assert rig.drag_chain("spine", 2, ()) == []
assert rig.drag_chain("hips", 2, ()) == []
assert rig.solve_ik({}, props, "hips", (0.0, 1.0, 0.0)) == []

torso = {}
rig.solve_ik(torso, props, "wrist.L", (0.5, 1.5, 0.2), max_bones=2)
rig.clamp_pose(torso)
assert not set(torso) & {"chest", "spine", "hips"}, torso

# swing/twist limits: a knee bends 150 deg at most, not 200
knee = rig.clamp_rotation("knee.L", linalg.euler_xyz_to_mat3(200, 0, 0))
swing, twist = linalg.swing_twist(linalg.mat3_to_quat(knee), rig.twist_axis("knee.L"))
assert math.degrees(linalg.quat_angle_axis(swing)[0]) <= 150.0 + 1e-6
assert abs(math.degrees(linalg.quat_angle_about(twist, rig.twist_axis("knee.L")))) <= 15.0 + 1e-6
assert pose.limits_for("knee.L")[0] == 150.0
assert pose.limits_for("wrist.R")[0] == 70.0

# presets round-trip
import tempfile
d = tempfile.mkdtemp()
st = presets.PresetStore(os.path.join(d, "poses.json"))
st.put("t", {"pose": pose.pose_to_json(p), "camera": {"yaw": 1.0}, "body": props})
assert st.names() == ["t"]
assert st.get("t") is not None
st.set_last_model("/tmp/m.glb")
assert st.last_model() == "/tmp/m.glb"

print("core: OK  (%d joints, %d px covered)" % (len(rig.joint_names), covered))

# --- krita-facing module (stubbed krita, real Qt) -------------------------
m = types.ModuleType("krita")


class DockWidget(object):
    def __init__(self):
        pass

    def setWidget(self, *a):
        pass

    def setWindowTitle(self, *a):
        pass


class Krita:
    @staticmethod
    def instance():
        return None


m.DockWidget = DockWidget
m.Krita = Krita
m.ManagedColor = object
sys.modules["krita"] = m

from figure_pose import docker  # noqa: E402
from figure_pose import canvas  # noqa: E402
from figure_pose.qtcompat import QtCore  # noqa: E402

# canvas placement: image pixels -> canvas widget pixels, and back
tf = canvas.image_transform(QtCore.QPointF(200.0, 150.0), 2.0,
                            QtCore.QPointF(100.0, 100.0))
on_screen = tf.map(QtCore.QPointF(110.0, 120.0))
assert abs(on_screen.x() - 220.0) < 1e-6, on_screen
assert abs(on_screen.y() - 190.0) < 1e-6, on_screen
back, ok = tf.inverted()
assert ok
restored = back.map(on_screen)
assert abs(restored.x() - 110.0) < 1e-6 and abs(restored.y() - 120.0) < 1e-6
assert canvas.HANDLE_RADIUS > 0 and canvas.TICK_MS > 0

# Construction needs a QApplication; this environment can't create one
# (offscreen platform unavailable), so we only verify the module imports and
# exposes its constants here. In Krita the docker is constructed normally.
print("docker: import OK (construction not testable headless here)")

print("ALL SMOKE TESTS PASSED")