"""Re-rig a Sketchfab doll-joint figure (.glb) into a file the plugin can pose.

The source export (`DollF.glb`) ships no skin at all: every joint of the doll is
a separate object, and the file holds *three* copies of the doll - one standing,
one posed, one exploded into a parts kit - each object duplicated as a solid
`*_check_0` mesh plus an inverted-hull `*_outline_0` line shell.

What this tool does:

  * keeps the standing copy only (drops the posed copy, the parts kit and every
    outline shell),
  * rebuilds the skeleton from the doll's own ball joints: each ball becomes a
    bone pivot, and the five digits with three phalanges each become 30 finger
    bones (the source has none),
  * welds and re-orients each part, so the shading is clean and duplicate faces
    are gone,
  * writes one skinned mesh whose vertices are rigidly bound to their part's
    bone - which is what a ball-jointed doll actually does.

Usage:
    python3 tools/build_doll.py SOURCE.glb [-o assets/doll_female.glb]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from figure_pose import glb, linalg            # noqa: E402


# ---------------------------------------------------------------------------
# source structure
# ---------------------------------------------------------------------------
CENTER_PARTS = ("head", "chest", "waist", "hip")
PAIRED_PARTS = ("clavicleKnot", "shoulder", "upperArm", "elbow", "foreArm",
                "forearmKnot", "palm", "tight", "knee", "calf", "foot",
                "thumbRoot", "thumbMid", "thumbTip", "thunbKnot",
                "indexRoot", "inderMid", "indexTip", "indexKnot",
                "middleRoot", "middleMid", "middleTip", "middleKnot",
                "ringRoot", "ringMid", "ringTip", "ringKnot",
                "pinkyRoot", "pinkyMid", "pinkyTip", "pinkyKnot")

# part -> bone, for the parts that are the whole bone's geometry
SIMPLE_BONES = {
    "head": "head", "chest": "chest", "waist": "spine", "hip": "hips",
    "clavicleKnot": "chest",
    "shoulder": "shoulder.%s", "upperArm": "shoulder.%s",
    "elbow": "elbow.%s", "foreArm": "elbow.%s",
    "forearmKnot": "wrist.%s", "palm": "wrist.%s",
    "tight": "hip.%s", "knee": "knee.%s", "calf": "knee.%s",
    "foot": "ankle.%s",
}

# finger part -> (digit, phalanx); the knuckle ball travels with its phalanx
FINGER_PARTS = {
    "thunbKnot": ("thumb", 1), "thumbRoot": ("thumb", 1),
    "thumbMid": ("thumb", 2), "thumbTip": ("thumb", 3),
    "indexKnot": ("index", 1), "indexRoot": ("index", 1),
    "inderMid": ("index", 2), "indexTip": ("index", 3),
    "middleKnot": ("middle", 1), "middleRoot": ("middle", 1),
    "middleMid": ("middle", 2), "middleTip": ("middle", 3),
    "ringKnot": ("ring", 1), "ringRoot": ("ring", 1),
    "ringMid": ("ring", 2), "ringTip": ("ring", 3),
    "pinkyKnot": ("pinky", 1), "pinkyRoot": ("pinky", 1),
    "pinkyMid": ("pinky", 2), "pinkyTip": ("pinky", 3),
}

# The doll's five fingers, in a hand pose order, with the parts of each phalanx
DIGITS = {
    "thumb": (("thunbKnot", "thumbRoot"), ("thumbMid",), ("thumbTip",)),
    "index": (("indexKnot", "indexRoot"), ("inderMid",), ("indexTip",)),
    "middle": (("middleKnot", "middleRoot"), ("middleMid",), ("middleTip",)),
    "ring": (("ringKnot", "ringRoot"), ("ringMid",), ("ringTip",)),
    "pinky": (("pinkyKnot", "pinkyRoot"), ("pinkyMid",), ("pinkyTip",)),
}


def part_name(node_name):
    """'head.001_check_0' -> 'head'."""
    name = node_name
    for tail in ("_check_0", "_outline_0"):
        if name.endswith(tail):
            name = name[:-len(tail)]
            break
    for tail in (".001", ".002", ".003", ".004"):
        if name.endswith(tail):
            name = name[:-len(tail)]
            break
    return name


def world_matrix(nodes, parent, node):
    m = glb.node_matrix(nodes[node])
    up = parent.get(node)
    while up is not None:
        m = linalg.mul4(glb.node_matrix(nodes[up]), m)
        up = parent.get(up)
    return m


def pick_standing_copy(nodes):
    """The source holds three copies; the standing one is the chunk named *.001.

    Group order in the file is [standing, posed, kit] in practice, but go by the
    names so the choice survives an export that reorders them.
    """
    root = None
    for node in nodes:
        kids = node.get("children") or []
        if len(kids) >= 30:
            root = node
            break
    if root is None:
        raise SystemExit("This file does not look like the DollF export.")
    groups = root["children"]
    per_copy = len(groups) // 3
    best, score = None, -1
    for copy in range(3):
        chunk = groups[copy * per_copy:(copy + 1) * per_copy]
        names = [nodes[g].get("name", "") for g in chunk]
        # the standing copy is the one whose parts carry the ".001" suffix
        s = sum(1 for n in names if n.endswith(".001"))
        if s > score:
            best, score = chunk, s
    return best


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def weld(points, tris, eps=5):
    """Merge coincident vertices, drop duplicate and degenerate triangles."""
    lookup = {}
    index = []
    new_points = []
    for p in points:
        key = (round(p[0], eps), round(p[1], eps), round(p[2], eps))
        got = lookup.get(key)
        if got is None:
            got = len(new_points)
            lookup[key] = got
            new_points.append(p)
        index.append(got)

    seen = set()
    new_tris = []
    for a, b, c in tris:
        ia, ib, ic = index[a], index[b], index[c]
        if ia == ib or ib == ic or ia == ic:
            continue
        key = tuple(sorted((ia, ib, ic)))
        if key in seen:
            continue
        seen.add(key)
        new_tris.append((ia, ib, ic))
    return new_points, new_tris


def orient_triangles(points, tris):
    """Make every triangle wind the same way, then face outwards.

    The export has inconsistent winding (whole patches of faces inside out),
    which is what makes a flat-shaded render look speckled.  Two faces sharing
    an edge must traverse it in opposite directions, so walking the surface and
    flipping mismatches fixes it; the sign is then settled by the enclosed
    volume being positive.
    """
    edges = {}
    for fi, (a, b, c) in enumerate(tris):
        for e in ((a, b), (b, c), (c, a)):
            edges.setdefault(frozenset(e), []).append((fi, e))

    flipped = [False] * len(tris)
    seen = [False] * len(tris)
    for seed in range(len(tris)):
        if seen[seed]:
            continue
        seen[seed] = True
        stack = [seed]
        while stack:
            fi = stack.pop()
            a, b, c = tris[fi]
            for e in ((a, b), (b, c), (c, a)):
                for fj, other in edges[frozenset(e)]:
                    if fj == fi:
                        continue
                    same_dir = (e == other)
                    want = flipped[fi] ^ same_dir
                    if not seen[fj]:
                        seen[fj] = True
                        flipped[fj] = want
                        stack.append(fj)

    out = []
    for fi, (a, b, c) in enumerate(tris):
        out.append((a, c, b) if flipped[fi] else (a, b, c))

    volume = 0.0
    for a, b, c in out:
        pa, pb, pc = points[a], points[b], points[c]
        volume += linalg.dot(pa, linalg.cross(pb, pc))
    if volume < 0.0:
        out = [(a, c, b) for (a, b, c) in out]
    return out


def vertex_normals(points, tris):
    """Area weighted average of the adjacent face normals."""
    acc = [[0.0, 0.0, 0.0] for _ in points]
    for a, b, c in tris:
        pa, pb, pc = points[a], points[b], points[c]
        n = linalg.cross(linalg.sub(pb, pa), linalg.sub(pc, pa))
        for i in (a, b, c):
            v = acc[i]
            v[0] += n[0]
            v[1] += n[1]
            v[2] += n[2]
    out = []
    for v in acc:
        n = linalg.length(v)
        out.append((v[0] / n, v[1] / n, v[2] / n) if n > 1e-12 else (0.0, 1.0, 0.0))
    return out


def split_sides(points, tris):
    """Split a mirrored part into its +X and -X halves by triangle centroid."""
    sides = {"L": ([], [], []), "R": ([], [], [])}      # points, tris, remap
    for side in sides:
        sides[side] = ([], [], {})
    for tri in tris:
        cx = sum(points[i][0] for i in tri) / 3.0
        side = "L" if cx > 0.0 else "R"
        pts, trs, remap = sides[side]
        out = []
        for i in tri:
            got = remap.get(i)
            if got is None:
                got = len(pts)
                remap[i] = got
                pts.append(points[i])
            out.append(got)
        trs.append(tuple(out))
    return sides


def bounds(points):
    lo = [min(p[i] for p in points) for i in range(3)]
    hi = [max(p[i] for p in points) for i in range(3)]
    return lo, hi


def centroid(points):
    n = float(len(points))
    return (sum(p[0] for p in points) / n,
            sum(p[1] for p in points) / n,
            sum(p[2] for p in points) / n)


def slice_top(points, depth):
    hi = max(p[1] for p in points)
    picked = [p for p in points if p[1] >= hi - depth]
    return centroid(picked or points)


def along(points, axis):
    return [linalg.dot(p, axis) for p in points]


# ---------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------
def build(source):
    model = glb.load(source)
    nodes, parent = model["nodes"], model["parent"]
    copy = pick_standing_copy(nodes)

    # ---- read the standing copy, solid shells only ------------------------
    raw = {}                                   # part -> (points, tris)
    for group in copy:
        for child in nodes[group].get("children") or []:
            name = nodes[child].get("name", "")
            if "_check_" not in name:
                continue                       # drop the outline shells
            world = world_matrix(nodes, parent, child)
            pts, trs = [], []
            for prim_i in model["meshes_by_index"][nodes[child]["mesh"]]:
                prim = model["meshes"][prim_i]
                base = len(pts)
                pts.extend(linalg.point4(world, p) for p in prim["pos"])
                trs.extend((a + base, b + base, c + base) for a, b, c in prim["idx"])
            raw[part_name(name)] = (pts, trs)

    # ---- face the camera: the doll looks down -Z in the source -----------
    pts_all = [p for name in raw for p in raw[name][0]]
    lo, hi = bounds(pts_all)
    flip = (-1.0, 1.0, -1.0)
    lift = -lo[1]
    depth = (hi[2] + lo[2]) * 0.5             # body depth centre before the flip
    turn = lambda p: (p[0] * flip[0], p[1] * flip[1] + lift,
                      p[2] * flip[2] + depth)
    for name in raw:
        pts, trs = raw[name]
        raw[name] = ([turn(p) for p in pts], trs)

    # ---- clean every part -------------------------------------------------
    parts = {}
    for name, (pts, trs) in raw.items():
        pts, trs = weld(pts, trs)
        trs = orient_triangles(pts, trs)
        parts[name] = (pts, trs, vertex_normals(pts, trs))

    side_parts = {}
    for name in PAIRED_PARTS:
        if name in parts:
            pts, trs, _n = parts[name]
            side_parts[name] = split_sides(pts, trs)

    def side_points(name, side):
        return side_parts[name][side][0]

    # ---- skeleton ---------------------------------------------------------
    joints = {}                                # name -> dict(parent, pos, tip)

    def add(name, parent_name, pos, tip=None, ref=None):
        joints[name] = {"parent": parent_name, "pos": pos, "tip": tip,
                        "ref": ref}

    hip_pts = parts["hip"][0]
    hip_lo, hip_hi = bounds(hip_pts)
    waist_pts = parts["waist"][0]
    waist_lo, waist_hi = bounds(waist_pts)
    head_pts = parts["head"][0]
    head_lo, head_hi = bounds(head_pts)
    z_axis = (hip_lo[2] + hip_hi[2]) * 0.5

    add("hips", None, (0.0, (hip_lo[1] + hip_hi[1]) * 0.5, z_axis))
    add("spine", "hips", (0.0, waist_lo[1] + 0.01, z_axis))
    add("chest", "spine", (0.0, waist_hi[1] - 0.01, z_axis))
    add("neck", "chest", (0.0, head_lo[1] + 0.005, z_axis))
    add("head", "neck", (0.0, head_lo[1] + 0.035, z_axis))

    for side in ("L", "R"):
        add("shoulder." + side, "chest", centroid(side_points("shoulder", side)))
        add("elbow." + side, "shoulder." + side,
            centroid(side_points("elbow", side)))
        add("wrist." + side, "elbow." + side,
            centroid(side_points("forearmKnot", side)))
        add("hip." + side, "hips", slice_top(side_points("tight", side), 0.05))
        add("knee." + side, "hip." + side,
            centroid(side_points("knee", side)))
        add("ankle." + side, "knee." + side,
            slice_top(side_points("foot", side), 0.02))

    # fingers: knuckle ball, then the overlap between neighbouring phalanges
    for side in ("L", "R"):
        for digit, phalanges in DIGITS.items():
            knuckle = centroid(side_points(phalanges[0][0], side))
            tips = [p for p in side_points(phalanges[2][0], side)]
            axis = linalg.normalize(linalg.sub(centroid(tips), knuckle))
            origin = linalg.dot(knuckle, axis)          # distances from the knuckle
            spans = []
            for group in phalanges:
                pts = [p for part in group for p in side_points(part, side)]
                proj = [v - origin for v in along(pts, axis)]
                spans.append((min(proj), max(proj)))
            parent_name = "wrist." + side
            pos = knuckle
            for index in range(3):
                bone = "%s.%02d.%s" % (digit, index + 1, side)
                if index < 2:
                    far = spans[index][1]
                    near = spans[index + 1][0]
                    tip = linalg.add(knuckle, linalg.scale(axis, (far + near) * 0.5))
                else:
                    tip = linalg.add(knuckle, linalg.scale(axis, spans[index][1]))
                # fingers flex about their local X, so it has to be the palm's
                # side-to-side axis: +X rotation then closes the hand
                add(bone, parent_name, pos, tip,
                    ref=(0.0, 0.0, -1.0) if side == "L" else (0.0, 0.0, 1.0))
                parent_name = bone
                pos = tip

    # ---- bone frames: Y along the bone, X sideways (the bend axis) -------
    def frame(name):
        j = joints[name]
        pos = j["pos"]
        tip = j["tip"]
        if tip is None:
            kids = [c for c, v in joints.items() if v["parent"] == name]
            tip = joints[kids[0]]["pos"] if kids else linalg.add(pos, (0.0, 0.1, 0.0))
        d = linalg.normalize(linalg.sub(tip, pos))
        if linalg.length(d) < 1e-6:
            d = (0.0, 1.0, 0.0)
        ref = j.get("ref") or (1.0, 0.0, 0.0)
        if abs(linalg.dot(d, ref)) > 0.95:
            ref = (0.0, 0.0, 1.0) if ref[0] else (1.0, 0.0, 0.0)
        x = linalg.normalize(linalg.sub(ref, linalg.scale(d, linalg.dot(ref, d))))
        y = d
        z = linalg.cross(x, y)
        return (x[0], y[0], z[0], pos[0],
                x[1], y[1], z[1], pos[1],
                x[2], y[2], z[2], pos[2],
                0.0, 0.0, 0.0, 1.0)

    # every bone frame already sits in world space, so the hierarchy only
    # decides the parent/child *offsets*, not the accumulation
    world = dict((name, frame(name)) for name in joints)

    order = [n for n in joints]
    order.sort(key=lambda n: 0 if n == "hips" else 1)
    slot = dict((name, i) for i, name in enumerate(order))

    # ---- vertices, weighted rigidly to their part's bone -----------------
    positions, normals, indices, weights = [], [], [], []

    def emit(name, bone, pts, trs, nrm):
        base = len(positions)
        j = slot[bone]
        for i, p in enumerate(pts):
            positions.append(p)
            normals.append(nrm[i])
            weights.append((j, 0, 0, 0))
        for a, b, c in trs:
            indices.append((a + base, b + base, c + base))

    for name, (pts, trs, nrm) in parts.items():
        if name in CENTER_PARTS:
            bone = SIMPLE_BONES[name]
            emit(name, bone, pts, trs, nrm)
            continue
        if name in FINGER_PARTS:
            digit, phalanx = FINGER_PARTS[name]
            for side in ("L", "R"):
                spts, strs, _m = side_parts[name][side]
                snrm = vertex_normals(spts, orient_triangles(spts, strs))
                strs = orient_triangles(spts, strs)
                emit(name, "%s.%02d.%s" % (digit, phalanx, side),
                     spts, strs, snrm)
            continue
        bone_tpl = SIMPLE_BONES.get(name)
        if bone_tpl is None:
            continue
        for side in ("L", "R"):
            spts, strs, _m = side_parts[name][side]
            strs = orient_triangles(spts, strs)
            snrm = vertex_normals(spts, strs)
            bone = bone_tpl % side if "%s" in bone_tpl else bone_tpl
            emit(name, bone, spts, strs, snrm)

    return {"joints": joints, "order": order, "world": world,
            "positions": positions, "normals": normals,
            "indices": indices, "weights": weights}


# ---------------------------------------------------------------------------
# writing the glb
# ---------------------------------------------------------------------------
def column_major(m):
    return [m[0], m[4], m[8], m[12],
            m[1], m[5], m[9], m[13],
            m[2], m[6], m[10], m[14],
            m[3], m[7], m[11], m[15]]


def write(path, built):
    joints, order = built["joints"], built["order"]
    world = built["world"]

    blob = glb.BlobBuilder()
    acc_pos = blob.add(built["positions"], 5126, "VEC3",
                       len(built["positions"]), minmax=True)
    acc_nrm = blob.add(built["normals"], 5126, "VEC3", len(built["normals"]))
    acc_jnt = blob.add(built["weights"], 5121, "VEC4", len(built["weights"]))
    acc_wgt = blob.add([(1.0, 0.0, 0.0, 0.0)] * len(built["weights"]),
                       5126, "VEC4", len(built["weights"]))
    flat = [i for tri in built["indices"] for i in tri]
    acc_idx = blob.add([flat], 5125, "SCALAR", len(flat))

    ibm = []
    for name in order:
        inv = linalg.inv4(world[name])
        ibm.append(tuple(column_major(inv)))
    acc_ibm = blob.add(ibm, 5126, "MAT4", len(ibm))

    # ---- nodes: bones first, then the mesh --------------------------------
    nodes, index = [], {}
    base = 0
    for name in order:
        index[name] = base
        base += 1
    for name in order:
        j = joints[name]
        local = world[name]
        p = j["parent"]
        if p is not None:
            local = linalg.mul4(linalg.inv4(world[p]), world[name])
        node = {"name": name,
                "translation": [round(local[3], 6), round(local[7], 6),
                                round(local[11], 6)],
                "rotation": list(linalg.mat3_to_quat(linalg.mat3_of(local)))}
        kids = [c for c in order if joints[c]["parent"] == name]
        if kids:
            node["children"] = [index[c] for c in kids]
        nodes.append(node)

    mesh_node = len(nodes)
    nodes.append({"name": "figure", "mesh": 0, "skin": 0})
    root = len(nodes)
    nodes.append({"name": "doll", "children": [index["hips"], mesh_node]})

    gltf = {
        "asset": {"version": "2.0", "generator": "figure-pose build_doll"},
        "scene": 0,
        "scenes": [{"nodes": [root]}],
        "nodes": nodes,
        "meshes": [{"name": "doll", "primitives": [{
            "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm,
                           "JOINTS_0": acc_jnt, "WEIGHTS_0": acc_wgt},
            "indices": acc_idx,
            "material": 0}]}],
        "materials": [{"name": "doll", "doubleSided": False,
                       "pbrMetallicRoughness": {
                           "baseColorFactor": [0.78, 0.78, 0.84, 1.0],
                           "metallicFactor": 0.0, "roughnessFactor": 0.8}}],
        "skins": [{"name": "doll_rig",
                   "skeleton": index["hips"],
                   "joints": [index[n] for n in order],
                   "inverseBindMatrices": acc_ibm}],
        "buffers": [{"byteLength": len(blob.buf)}],
        "bufferViews": blob.views,
        "accessors": blob.accessors,
    }
    glb.write_glb(path, gltf, bytes(blob.buf))
    return len(built["positions"]), len(built["indices"]), len(order)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", help="the DollF.glb export")
    ap.add_argument("-o", "--output",
                    default=os.path.join(os.path.dirname(os.path.dirname(
                        os.path.abspath(__file__))), "assets", "doll_female.glb"))
    args = ap.parse_args(argv)

    built = build(args.source)
    verts, tris, bone_count = write(args.output, built)
    size = os.path.getsize(args.output) / (1024.0 * 1024.0)
    fingers = len([n for n in built["order"] if n.count(".") == 2])
    print("wrote %s" % args.output)
    print("  %d joints (%d of them finger bones), %d verts, %d tris, %.1f MB"
          % (bone_count, fingers, verts, tris, size))


if __name__ == "__main__":
    main()
