"""Skeleton state for a loaded .glb: bind pose, proportions, pose deltas,
inverse-kinematics drag solving and hand/grip presets.

Terminology
-----------
pose        dict joint-name -> 3x3 rotation matrix (degrees are only the UI's
            business).  The rotation is applied about that joint's own origin,
            in its own local axes, on top of the rest pose.
props       {"height": float, "heads": float}.  These deform the *bind* pose,
            so a figure can be made taller or longer-legged without re-rigging.
locked      set of joint names that act as a pivot and never rotate by drag.
"""
import math
import re

from . import glb, linalg

FINGER_WORDS = ("thumb", "index", "middle", "ring", "pinky", "little")
SPINE = ("hips", "spine", "chest", "neck", "head")
_SPLIT = re.compile(r"[._\-:| ]+")

# Grip presets: curl multiplier per digit, 0 = straight, 1 = fully closed.
# Segment falloff makes the last phalanx curl a little less than the first.
GRIPS = {
    "Open":  {"thumb": 0.1, "index": 0.0, "middle": 0.0, "ring": 0.0, "little": 0.0},
    "Relax": {"thumb": 0.3, "index": 0.35, "middle": 0.4, "ring": 0.45, "little": 0.5},
    "Fist":  {"thumb": 0.6, "index": 1.0, "middle": 1.0, "ring": 1.0, "little": 1.0},
    "Point": {"thumb": 0.6, "index": 0.0, "middle": 1.0, "ring": 1.0, "little": 1.0},
    "Pinch": {"thumb": 0.9, "index": 0.85, "middle": 0.3, "ring": 0.25, "little": 0.2},
}
GRIP_CURL = 78.0          # degrees a fully curled phalanx travels
SEGMENT_FALLOFF = (1.0, 1.05, 0.75, 0.6, 0.6)


def _tokens(name):
    """Split a bone name into tokens, treating camelCase as word breaks."""
    out = []
    for part in _SPLIT.split(name):
        if not part:
            continue
        piece = ""
        for ch in part:
            if ch.isupper() and piece:
                out.append(piece)
                piece = ch
            else:
                piece += ch
        if piece:
            out.append(piece)
    return out


def side_of(name):
    """'L' / 'R' for any common rigger naming (Blender, Mixamo, VRM), else None."""
    low = name.lower()
    for word, side in (("left", "L"), ("right", "R")):
        if word in low:
            return side
    for tok in _tokens(name):
        low_tok = tok.lower()
        if low_tok in ("l", "left"):
            return "L"
        if low_tok in ("r", "right"):
            return "R"
    return None


def flip_side_name(name):
    """The mirrored bone name, when the name carries a side marker."""
    low = name.lower()
    for word, other in (("left", "right"), ("right", "left")):
        idx = low.find(word)
        if idx >= 0:
            src = name[idx:idx + len(word)]
            if src.isupper():
                dst = other.upper()
            elif src[0].isupper():
                dst = other.capitalize()
            else:
                dst = other
            return name[:idx] + dst + name[idx + len(word):]
    m = re.search(r"(^|[._\-:| ])([LlRr])($|[._\-:| ])", name)
    if m:
        ch = m.group(2)
        if ch.lower() == "l":
            new = "R" if ch.isupper() else "r"
        else:
            new = "L" if ch.isupper() else "l"
        return name[:m.start(2)] + new + name[m.end(2):]
    return None


def finger_of(name):
    """('L', 'index', 1) for 'index.L.01' style names, else None."""
    low = name.lower()
    digit = None
    for word in FINGER_WORDS:
        if word in low:
            digit = "little" if word in ("pinky", "little") else word
            break
    if digit is None:
        return None
    side = side_of(name) or "L"
    seg = 0
    digits = []
    for ch in low:
        if ch.isdigit():
            digits.append(ch)
        elif digits:
            break
    if digits:
        seg = int("".join(digits))
    return (side, digit, seg)


def joint_group(name):
    """Which bucket a joint belongs to in the UI list."""
    low = name.lower()
    info = finger_of(name)
    if info:
        return "Hands " + info[0]
    side = side_of(name) or "L"
    if any(k in low for k in ("wrist", "hand", "palm")):
        return "Hands " + side
    if any(k in low for k in ("shoulder", "elbow", "clavicle", "arm", "forearm")):
        return "Arm " + side
    if any(k in low for k in ("hip.", "knee", "ankle", "foot", "toe", "thigh",
                              "leg", "upleg", "shin")):
        return "Leg " + side
    if low in SPINE or any(k in low for k in ("pelvis", "torso", "spine", "chest",
                                              "neck", "head", "hips")):
        return "Body"
    return "Other"


GROUP_ORDER = ["Body", "Arm L", "Arm R", "Leg L", "Leg R", "Hands L", "Hands R", "Other"]


class Rig(object):
    """The posed skeleton of one loaded model."""

    def __init__(self, model):
        self.model = model
        self.parent = dict(model["parent"])
        self.names = list(model["names"])
        self.count = len(self.names)

        skin = model["skins"][0] if model["skins"] else None
        self.has_skin = skin is not None
        # A file can carry several skins; every joint gets one slot, while each
        # skin keeps its own inverse bind matrices in JOINTS_0 order.
        self.skins = list(model.get("skins") or [])
        self.joint_nodes = []
        self.joint_names = []
        self.node_of = {}
        self._skin_ibm = []
        seen_nodes = {}
        for skin in self.skins:
            ibms = []
            for node, ibm, name in zip(skin["joints"], skin["ibm"], skin["names"]):
                if node not in seen_nodes:
                    seen_nodes[node] = len(self.joint_nodes)
                    self.joint_nodes.append(node)
                    self.joint_names.append(name)
                    self.node_of.setdefault(name, node)
                ibms.append(ibm)
            self._skin_ibm.append(ibms)
        if not self.skins:
            self.joint_nodes = list(range(self.count))
            self.joint_names = list(self.names)
            self.node_of = dict((n, i) for i, n in enumerate(self.names))

        self.bind_local = [glb.node_matrix(n) for n in model["nodes"]]
        self.bind_global = self._globals(None, None)

        # --- measurement used by proportions and camera framing
        ys = []
        pts = []
        for mn in model["mesh_nodes"]:
            g = self.bind_global.get(mn["node"], linalg.IDENTITY4)
            for prim_i in model["meshes_by_index"][mn["mesh_index"]]:
                for p in model["meshes"][prim_i]["pos"]:
                    q = linalg.point4(g, p)
                    pts.append(q)
                    ys.append(q[1])
        if pts:
            lo = [min(p[i] for p in pts) for i in range(3)]
            hi = [max(p[i] for p in pts) for i in range(3)]
        else:
            lo, hi = [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]
        self.mesh_lo, self.mesh_hi = lo, hi
        self.mesh_center = [(lo[i] + hi[i]) * 0.5 for i in range(3)]
        self.mesh_radius = max(1e-3, linalg.length(linalg.sub(hi, lo)) * 0.5)
        self._frame_cache = {}

        self.neck_y = self.joint_world_rest("neck", 1.0)[1]
        crown = hi[1]
        head_h = max(crown - self.neck_y, 1e-3)
        self.head_height = head_h
        self.base_heads = max(1e-3, (hi[1] - lo[1]) / head_h)

        self.finger_names = [n for n in self.joint_names if finger_of(n)]
        self.side_names = {"L": [n for n in self.joint_names if side_of(n) == "L"],
                           "R": [n for n in self.joint_names if side_of(n) == "R"]}

    # ------------------------------------------------------------------
    # transforms
    # ------------------------------------------------------------------
    def _globals(self, pose, props):
        """node -> world matrix, with proportions and pose deltas applied."""
        cache = {}

        def walk(ni):
            got = cache.get(ni)
            if got is not None:
                return got
            m = self._adjusted_local(ni, props)
            if pose:
                name = self.names[ni]
                delta = pose.get(name)
                if delta is not None:
                    m = linalg.mul4(m, linalg.embed3(delta))
            p = self.parent.get(ni)
            if p is not None:
                m = linalg.mul4(walk(p), m)
            cache[ni] = m
            return m

        for ni in range(self.count):
            walk(ni)
        return cache

    def _adjusted_local(self, ni, props):
        m = self.bind_local[ni]
        if not props:
            return m
        h = float(props.get("height", 1.0))
        heads = float(props.get("heads", 0.0))
        if abs(h - 1.0) < 1e-9 and heads <= 0.0:
            return m
        k = 1.0
        if heads > 0.0 and self.neck_y is not None:
            k = heads / self.base_heads
            if self.bind_global.get(ni, linalg.IDENTITY4)[7] >= self.neck_y:
                k = 1.0
        if abs(h - 1.0) < 1e-9 and abs(k - 1.0) < 1e-9:
            return m
        return (m[0], m[1], m[2], m[3] * h,
                m[4], m[5], m[6], m[7] * h * k,
                m[8], m[9], m[10], m[11] * h,
                m[12], m[13], m[14], m[15])

    def joint_world_rest(self, name, height):
        ni = self.node_of.get(name)
        if ni is None:
            return (0.0, 0.0, 0.0)
        m = self._adjusted_local(ni, {"height": height} if height != 1.0 else None)
        p = self.parent.get(ni)
        if p is not None:
            m = linalg.mul4(self.bind_global.get(p, linalg.IDENTITY4), m)
        return (m[3] * height, m[7] * height, m[11] * height)

    def globals(self, pose=None, props=None):
        return self._globals(pose, props)

    def joint_worlds(self, pose=None, props=None):
        g = self._globals(pose, props)
        return dict((self.names[ni], linalg.translation_of(g[ni]))
                    for ni in self.joint_nodes)

    def skin_affines(self, pose=None, props=None, skin_index=0):
        """Per joint (in that skin's JOINTS_0 order) the affine for LBS."""
        return self.affines_from(self._globals(pose, props), skin_index)

    def affines_from(self, globals_, skin_index=0):
        """Same as skin_affines, reusing an already computed joint table."""
        if not self.skins:
            return []
        skin = self.skins[skin_index]
        ibms = self._skin_ibm[skin_index]
        return [linalg.affine12(linalg.mul4(globals_[node], ibm))
                for node, ibm in zip(skin["joints"], ibms)]

    def frame(self, props=None):
        """(center, radius) the camera should frame, honouring body proportions.

        Measured from the actual rest-pose geometry, so a taller or
        longer-legged figure stays inside the preview instead of walking out
        of frame.  Cached per proportion setting: posing never moves the camera.
        """
        props = props or {}
        key = (round(float(props.get("height", 1.0)), 3),
               round(float(props.get("heads", 0.0)), 3))
        got = self._frame_cache.get(key)
        if got is not None:
            return got
        try:
            from .skin import build_geometry
            pts, _, _ = build_geometry(self, None, props)
        except Exception:
            pts = []
        if pts:
            lo = [min(p[i] for p in pts) for i in range(3)]
            hi = [max(p[i] for p in pts) for i in range(3)]
            center = tuple((lo[i] + hi[i]) * 0.5 for i in range(3))
            radius = max(1e-3, linalg.length(linalg.sub(hi, lo)) * 0.5)
        else:
            h = float(props.get("height", 1.0))
            center = tuple(v * h for v in self.mesh_center)
            radius = self.mesh_radius * h
        out = (center, radius)
        self._frame_cache[key] = out
        return out

    # ------------------------------------------------------------------
    # posing
    # ------------------------------------------------------------------
    def set_euler(self, pose, name, rx, ry, rz):
        pose[name] = linalg.euler_xyz_to_mat3(rx, ry, rz)

    def euler_of(self, pose, name):
        return linalg.mat3_to_euler_xyz(pose.get(name, linalg.IDENTITY3))

    def joint_ancestors(self, name, limit=8):
        """Joint names above *name*, nearest first."""
        ni = self.node_of.get(name)
        out = []
        while ni is not None and len(out) < limit:
            ni = self.parent.get(ni)
            if ni is None:
                break
            if ni in self.joint_nodes:
                out.append(self.names[ni])
        return out

    def solve_ik(self, pose, props, name, target, max_bones=2, locked=()):
        """Rotate the bones above *name* so the joint lands on *target* (world).

        A gizmo-free CCD pass: it only ever rotates joints, never translates, so
        the figure stays standing on its own two feet.  Locked joints are pivots
        and are skipped, and the chain stops at the first locked ancestor.
        Returns the names whose pose actually changed.
        """
        if name not in self.node_of:
            return []
        chain = []
        for anc in self.joint_ancestors(name, limit=max_bones + 2):
            if anc in locked:
                break
            chain.append(anc)
            if len(chain) >= max_bones:
                break
        if not chain:
            return []

        touched = []
        for _ in range(6):
            moved = False
            for bone in chain:
                g = self._globals(pose, props)
                ni = self.node_of[bone]
                p = linalg.translation_of(g[ni])
                tip = linalg.translation_of(g[self.node_of[name]])
                v1 = linalg.sub(tip, p)
                v2 = linalg.sub(target, p)
                if linalg.length(v1) < 1e-6 or linalg.length(v2) < 1e-6:
                    continue
                world = linalg.rotation_between(v1, v2)
                # world rotation -> the joint's own local frame
                par = self.parent.get(ni)
                pre = self._adjusted_local(ni, props)
                if par is not None:
                    pre = linalg.mul4(g.get(par, linalg.IDENTITY4), pre)
                frame = linalg.mat3_of(pre)
                try:
                    inv_frame = linalg.inv3(frame)
                except Exception:
                    continue
                local_rot = linalg.mul3(linalg.mul3(inv_frame, world), frame)
                delta = linalg.mul3(local_rot, pose.get(bone, linalg.IDENTITY3))
                if _matrix_close(delta, pose.get(bone, linalg.IDENTITY3)):
                    continue
                pose[bone] = delta
                moved = True
                if bone not in touched:
                    touched.append(bone)
            if not moved:
                break
        return touched

    # ------------------------------------------------------------------
    # hands
    # ------------------------------------------------------------------
    def has_fingers(self):
        return bool(self.finger_names)

    def apply_grip(self, pose, grip, amount=1.0, side=None):
        """Write finger rotations for a named grip into *pose*."""
        spec = GRIPS.get(grip)
        if not spec:
            return []
        written = []
        for name in self.finger_names:
            info = finger_of(name)
            if info is None:
                continue
            s, digit, seg = info
            if side and s != side:
                continue
            mul = spec.get(digit, 0.0) * float(amount)
            if mul <= 0.0:
                pose.pop(name, None)
                continue
            falloff = SEGMENT_FALLOFF[min(seg, len(SEGMENT_FALLOFF) - 1)]
            angle = GRIP_CURL * mul * falloff
            pose[name] = linalg.euler_xyz_to_mat3(angle, 0.0, 0.0)
            written.append(name)
        return written

    def grip_pose(self, grip, amount=1.0, side=None):
        pose = {}
        self.apply_grip(pose, grip, amount, side)
        return pose

    # ------------------------------------------------------------------
    # helpers for the UI
    # ------------------------------------------------------------------
    def mirror_pose(self, pose, names=None):
        """Copy one side's rotations onto the other.  Bone axes differ per
        side, so this is the conventional shortcut (flip Y and Z) rather than
        an exact mirror.  Works with any naming that says Left/Right or L/R."""
        out = dict(pose)
        known = set(names or self.joint_names)
        for name in (names or self.joint_names):
            other = flip_side_name(name)
            if not other or other not in known or name not in pose:
                continue
            rx, ry, rz = linalg.mat3_to_euler_xyz(pose[name])
            out[other] = linalg.euler_xyz_to_mat3(rx, -ry, -rz)
        return out


def _matrix_close(a, b, eps=1e-6):
    for i in range(9):
        if abs(a[i] - b[i]) > eps:
            return False
    return True


def pose_to_json(pose):
    return dict((name, [round(v, 4) for v in linalg.mat3_to_euler_xyz(m)])
                for name, m in pose.items())


def pose_from_json(data):
    return dict((name, linalg.euler_xyz_to_mat3(*vals))
                for name, vals in (data or {}).items())


# --------------------------------------------------------------------------
# legacy rig naming: the shipped asset uses shoulder.L/elbow.L/wrist.L
# --------------------------------------------------------------------------
JOINT_PARENT_FALLBACK = {
    "spine": "hips", "chest": "spine", "neck": "chest", "head": "neck",
    "shoulder.L": "chest", "elbow.L": "shoulder.L", "wrist.L": "elbow.L",
    "shoulder.R": "chest", "elbow.R": "shoulder.R", "wrist.R": "elbow.R",
    "hip.L": "hips", "knee.L": "hip.L", "ankle.L": "knee.L",
    "hip.R": "hips", "knee.R": "hip.R", "ankle.R": "knee.R",
}


def joint_limits(name):
    """Sane drag clamps in degrees, so a drag cannot fold a limb inside out."""
    info = finger_of(name)
    if info:
        return (-95.0, 20.0, -25.0, 25.0, -15.0, 15.0)
    low = name.lower()
    if "elbow" in low or "knee" in low:
        return (-150.0, 0.0, -8.0, 8.0, -8.0, 8.0)
    if "neck" in low or "head" in low:
        return (-40.0, 40.0, -60.0, 60.0, -35.0, 35.0)
    if "shoulder" in low or "hip." in low:
        return (-95.0, 95.0, -95.0, 95.0, -95.0, 95.0)
    if "wrist" in low or "hand" in low:
        return (-70.0, 70.0, -30.0, 30.0, -40.0, 40.0)
    return (-45.0, 45.0, -45.0, 45.0, -45.0, 45.0)


def clamp_euler(name, rx, ry, rz):
    lim = joint_limits(name)
    return (max(lim[0], min(lim[1], rx)),
            max(lim[2], min(lim[3], ry)),
            max(lim[4], min(lim[5], rz)))


def clamp_pose(pose, names=None):
    """Clamp every joint to its anatomical-ish limits (fingers included)."""
    for name in list(pose.keys()):
        if names is not None and name not in names:
            continue
        rx, ry, rz = linalg.mat3_to_euler_xyz(pose[name])
        cx, cy, cz = clamp_euler(name, rx, ry, rz)
        if abs(cx - rx) > 1e-6 or abs(cy - ry) > 1e-6 or abs(cz - rz) > 1e-6:
            pose[name] = linalg.euler_xyz_to_mat3(cx, cy, cz)
    return pose


def radians(deg):
    return math.radians(deg)
