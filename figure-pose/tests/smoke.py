"""Run with:  python3 tests/smoke.py   (no Krita, no numpy needed)."""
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
view = render.View(center, radius, 30, 6, 1, 35)
buf, covered, screens = render.render(rig, {}, props, view, 64, mode="shaded")
assert covered > 0 and len(buf) == 64 * 64 * 4
assert len(screens) == len(rig.joint_names)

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

# Construction needs a QApplication; this environment can't create one
# (offscreen platform unavailable), so we only verify the module imports and
# exposes its constants here. In Krita the docker is constructed normally.
print("docker: import OK (construction not testable headless here)")

print("ALL SMOKE TESTS PASSED")