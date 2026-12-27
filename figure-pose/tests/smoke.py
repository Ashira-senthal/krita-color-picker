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

# --- the re-rigged doll (tools/build_doll.py output) ----------------------
doll_path = os.path.join(ROOT, "assets", "doll_female.glb")
if os.path.exists(doll_path):
    doll_model = glb.load_glb(doll_path)
    doll = pose.Rig(doll_model)
    assert len(doll.joint_names) == 47, len(doll.joint_names)
    assert len(doll.finger_names) == 30, doll.finger_names
    for side in ("L", "R"):
        for digit in ("thumb", "index", "middle", "ring", "pinky"):
            for phalanx in (1, 2, 3):
                assert "%s.%02d.%s" % (digit, phalanx, side) in doll.node_of
    # ball-jointed doll: every vertex belongs to exactly one bone
    skinned = 0
    for mn in doll_model["mesh_nodes"]:
        for prim_i in doll_model["meshes_by_index"][mn["mesh_index"]]:
            prim = doll_model["meshes"][prim_i]
            for jl, wl in zip(prim["joints"], prim["weights"]):
                assert abs(sum(wl) - 1.0) < 1e-5, wl
                assert sum(1 for w in wl if w > 0.0) == 1, wl
                assert 0 <= jl[0] < len(doll.joint_names)
                skinned += 1
    assert skinned == len(doll_model["meshes"][0]["pos"])

    dc, dr = doll.frame(None)
    dlo, dhi = doll.frame_bounds(None)
    dview = render.View(dc, dr, 0, 3, 1.0, box=(dlo, dhi))
    dbuf, dcovered, dscreens = render.render(doll, {}, None, dview, 96)
    assert dcovered > 0, "the doll rendered nothing"
    assert len(dscreens) == len(doll.joint_names)

    # a finger bone really moves the fingertip geometry
    rest, _, _ = skin.build_geometry(doll, {}, None)
    fist = {}
    doll.apply_grip(fist, "Fist")
    bent, _, _ = skin.build_geometry(doll, fist, None)
    if hasattr(rest, "tolist"):
        rest_pts, bent_pts = rest.tolist(), bent.tolist()
    else:
        rest_pts, bent_pts = rest, bent
    moved = sum(1 for a, b in zip(rest_pts, bent_pts)
                if abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2]) > 1e-4)
    assert moved > 200, moved
    # …and the curl goes toward the palm: the doll stands with the palms facing
    # its thighs, so a fingertip swings inward, toward the body, on both sides
    rest_w = doll.joint_worlds({}, None)
    fist_w = doll.joint_worlds(fist, None)
    assert fist_w["index.03.L"][0] < rest_w["index.03.L"][0] - 0.01, fist_w["index.03.L"]
    assert fist_w["index.03.R"][0] > rest_w["index.03.R"][0] + 0.01, fist_w["index.03.R"]
    # every finger closes, not just the index
    for digit in ("thumb", "index", "middle", "ring", "pinky"):
        for side in ("L", "R"):
            bone = "%s.03.%s" % (digit, side)
            inner = 1.0 if side == "L" else -1.0
            moved_in = (rest_w[bone][0] - fist_w[bone][0]) * inner
            assert moved_in > 0.005, (bone, rest_w[bone], fist_w[bone])

    # the doll's fingers stay inside their anatomical range
    curled = doll.clamp_rotation("index.02.L", linalg.euler_xyz_to_mat3(140, 0, 0))
    swing, twist = linalg.swing_twist(linalg.mat3_to_quat(curled),
                                     doll.twist_axis("index.02.L"))
    assert math.degrees(linalg.quat_angle_axis(swing)[0]) <= 100.0 + 1e-6
    print("doll: OK  (%d joints, %d finger bones, %d vertices moved by a fist)"
          % (len(doll.joint_names), len(doll.finger_names), moved))
else:
    print("doll: skipped (assets/doll_female.glb missing)")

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

figures = docker.bundled_figures()
assert figures, "the bundled figures are not found"
assert all(os.path.exists(path) for _label, path in figures)
print("figures: OK  (%s)" % ", ".join(label for label, _p in figures))

# the picker: bundled figures first, then the models opened from elsewhere
d = tempfile.mkdtemp()
pick_store = presets.PresetStore(os.path.join(d, "poses.json"))
assert pick_store.recents() == []
pick_store.add_recent("/nowhere/gone.glb")
pick_store.add_recent(figures[0][1])            # a bundled file, must not repeat
pick_store.add_recent("/nowhere/gone.glb")      # newest first, no duplicates
assert pick_store.recents()[:2] == ["/nowhere/gone.glb", figures[0][1]]
choices = docker.figure_choices(pick_store)
assert [p for _l, p in choices[:len(figures)]] == [p for _l, p in figures]
assert len(choices) == len(figures), "a missing recent file must be skipped"
assert len(set(os.path.abspath(p) for _l, p in choices)) == len(choices)


class FakeCombo(object):
    """Just enough QComboBox for the picker logic."""

    def __init__(self):
        self.items = []
        self.index = -1
        self.enabled = True

    def clear(self):
        self.items, self.index = [], -1

    def addItem(self, text):
        self.items.append(text)

    def setEnabled(self, on):
        self.enabled = on

    def blockSignals(self, on):
        return False

    def currentIndex(self):
        return self.index

    def setCurrentIndex(self, i):
        self.index = i

    def currentText(self):
        return self.items[self.index] if 0 <= self.index < len(self.items) else ""


class FakeDocker(object):
    _refresh_figures = docker.PoseDocker._refresh_figures
    _sync_figure_box = docker.PoseDocker._sync_figure_box
    _on_figure_chosen = docker.PoseDocker._on_figure_chosen

    def __init__(self, store):
        self.store = store
        self.figure_box = FakeCombo()
        self._figures = []
        self.said = []
        self.loaded = []

    def _say(self, text):
        self.said.append(text)

    def load_model(self, path, quiet=False):
        self.loaded.append(path)


other = os.path.join(d, "mira.glb")
open(other, "wb").write(open(figures[0][1], "rb").read()[:64])
fake = FakeDocker(pick_store)
fake.store.set_last_model(figures[1][1])
fake._refresh_figures()
assert fake.figure_box.items[:len(figures)] == [l for l, _p in figures]
assert fake.figure_box.index == 1, fake.figure_box.index
# choosing another figure loads it, re-choosing the loaded one does not
fake._on_figure_chosen(0)
assert fake.loaded == [figures[0][1]], fake.loaded
fake.store.set_last_model(figures[0][1])
fake._on_figure_chosen(0)
assert len(fake.loaded) == 1 and "already loaded" in fake.said[-1]
# a file the picker does not know leaves nothing selected
fake._sync_figure_box(other)
assert fake.figure_box.index == -1
print("picker: OK  (%d entries, remembers the last figure)" % len(fake._figures))

# Construction needs a QApplication; this environment can't create one
# (offscreen platform unavailable), so we only verify the module imports and
# exposes its constants here. In Krita the docker is constructed normally.
print("docker: import OK (construction not testable headless here)")

# The viewport declines to draw a finger dot that lands on its parent's dot.
# Exercise that rule on a real doll frame without constructing the widget.
if os.path.exists(doll_path):
    class _Owner(object):
        pass

    owner = _Owner()
    owner.rig = doll
    owner.current_joint = None
    owner.locked = set()
    port = docker.Viewport.__new__(docker.Viewport)
    port.owner = owner
    port._size = 400
    port.width = lambda: 400
    port.height = lambda: 400

    _b, _c, shots = render.render(doll, {}, None, dview, 400)
    port._screens = shots
    crowded = port._crowded_fingers()
    assert 0 < len(crowded) < 30, len(crowded)

    zoomed = render.View(dc, dr, 0, 3, 6.0, box=(dlo, dhi))
    _b, _c, shots = render.render(doll, {}, None, zoomed, 400)
    port._screens = shots
    assert port._crowded_fingers() == set(), "zoom must separate the fingers"
    print("hands: OK  (%d finger dots hidden at 1x, none when zoomed in)"
          % len(crowded))

print("ALL SMOKE TESTS PASSED")