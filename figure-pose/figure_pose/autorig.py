"""Build a simple skeleton + skin weights for one static human figure.

Heuristic rig, not a hand-made one: joint positions come from the figure's
height and silhouette bands, and weights come from soft distance to bone segments.
Good enough to pose; expect rough elbows and knees until hand-tuned."""
import json
import struct

import numpy as np

from .glb import _read_chunks, _accessor, local_matrix


def load_source_meshes(path, mesh_ids):
    """World-space positions, normals and triangles for the nodes that use mesh_ids."""
    with open(path, "rb") as f:
        data = f.read()
    g, binary = _read_chunks(data)
    nodes = g["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}

    def world(ni):
        m = local_matrix(nodes[ni])
        return world(parent[ni]) @ m if ni in parent else m

    P, N, T, off = [], [], [], 0
    for ni, n in enumerate(nodes):
        if n.get("mesh") not in mesh_ids:
            continue
        W = world(ni)
        prim = g["meshes"][n["mesh"]]["primitives"][0]
        pos = _accessor(g, binary, prim["attributes"]["POSITION"]).astype(np.float64)
        nrm = _accessor(g, binary, prim["attributes"]["NORMAL"]).astype(np.float64)
        idx = _accessor(g, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
        pw = (np.c_[pos, np.ones(len(pos))] @ W.T)[:, :3]
        nw = nrm @ np.linalg.inv(W)[:3, :3]
        nw /= np.maximum(np.linalg.norm(nw, axis=1, keepdims=True), 1e-9)
        P.append(pw); N.append(nw); T.append(idx + off); off += len(pw)
    return np.concatenate(P), np.concatenate(N), np.concatenate(T)


def select_figure(pos, tris, x_center, half_width, all_centers=None):
    """Keep the triangles whose centroid lies nearest to x_center (ties go to the
    closer figure centre), within half_width. Arms that reach into the neighbour's
    space are kept with whichever figure they are nearest to. Returns (pos, tris)."""
    centroid_x = pos[tris, 0].mean(axis=1)
    if all_centers is None:
        nearest = np.full(len(tris), True)
    else:
        centers = np.asarray(all_centers)
        nearest = np.argmin(np.abs(centroid_x[:, None] - centers[None, :]), axis=1) == \
            int(np.argmin(np.abs(centers - x_center)))
    tri_keep = nearest & (np.abs(centroid_x - x_center) < half_width)
    used = np.unique(tris[tri_keep])
    remap = -np.ones(len(pos), np.int64)
    remap[used] = np.arange(len(used))
    return pos[used], remap[tris[tri_keep]]


def decimate(pos, tris, target_tris):
    import fast_simplification
    ratio = 1.0 - min(0.95, target_tris / max(len(tris), 1))
    p, t = fast_simplification.simplify(pos.astype(np.float32), tris.astype(np.uint32),
                                        target_reduction=ratio)
    return p.astype(np.float64), t.astype(np.int64)


JOINT_NAMES = [
    "hips", "spine", "chest", "neck", "head",
    "shoulder.L", "elbow.L", "wrist.L",
    "shoulder.R", "elbow.R", "wrist.R",
    "hip.L", "knee.L", "ankle.L",
    "hip.R", "knee.R", "ankle.R",
]
JOINT_PARENT = {
    "spine": "hips", "chest": "spine", "neck": "chest", "head": "neck",
    "shoulder.L": "chest", "elbow.L": "shoulder.L", "wrist.L": "elbow.L",
    "shoulder.R": "chest", "elbow.R": "shoulder.R", "wrist.R": "elbow.R",
    "hip.L": "hips", "knee.L": "hip.L", "ankle.L": "knee.L",
    "hip.R": "hips", "knee.R": "hip.R", "ankle.R": "knee.R",
}
# segments (owner joint, child joint or None for an end segment)
SEGMENTS = [
    ("hips", "spine"), ("spine", "chest"), ("chest", "neck"), ("neck", "head"),
    ("head", None),
    ("chest", "shoulder.L"), ("shoulder.L", "elbow.L"), ("elbow.L", "wrist.L"),
    ("wrist.L", None),
    ("chest", "shoulder.R"), ("shoulder.R", "elbow.R"), ("elbow.R", "wrist.R"),
    ("wrist.R", None),
    ("hips", "hip.L"), ("hip.L", "knee.L"), ("knee.L", "ankle.L"), ("ankle.L", None),
    ("hips", "hip.R"), ("hip.R", "knee.R"), ("knee.R", "ankle.R"), ("ankle.R", None),
]


def joint_positions(pos):
    """Estimate rest joint positions from the figure's silhouette (Y is up)."""
    y0, y1 = pos[:, 1].min(), pos[:, 1].max()
    H = y1 - y0
    cx = float(np.median(pos[(pos[:, 1] > y0 + 0.45 * H) & (pos[:, 1] < y0 + 0.7 * H), 0]))
    cz = float(np.median(pos[(pos[:, 1] > y0 + 0.45 * H) & (pos[:, 1] < y0 + 0.7 * H), 2]))

    def at(f):
        return y0 + f * H

    def halfwidth(f0, f1):
        m = (pos[:, 1] > at(f0)) & (pos[:, 1] < at(f1))
        return float(np.percentile(np.abs(pos[m, 0] - cx), 98)) if m.any() else 0.2 * H

    arm_w = halfwidth(0.44, 0.50)        # wrists sit at the widest arm band
    leg_w = halfwidth(0.22, 0.28)        # ankles / knees
    sh_w = halfwidth(0.77, 0.83) * 0.7   # shoulder joints sit inside the widest band
    leg_off = leg_w * 0.5

    J = {
        "hips": (cx, at(0.52), cz),
        "spine": (cx, at(0.60), cz),
        "chest": (cx, at(0.70), cz),
        "neck": (cx, at(0.84), cz),
        "head": (cx, at(0.88), cz),
    }
    for side, s in (("L", 1), ("R", -1)):
        J[f"shoulder.{side}"] = (cx + s * sh_w, at(0.79), cz)
        J[f"elbow.{side}"] = (cx + s * (sh_w + arm_w) * 0.55, at(0.62), cz)
        J[f"wrist.{side}"] = (cx + s * arm_w, at(0.47), cz)
        J[f"hip.{side}"] = (cx + s * leg_off, at(0.50), cz)
        J[f"knee.{side}"] = (cx + s * leg_off, at(0.27), cz)
        J[f"ankle.{side}"] = (cx + s * leg_off, at(0.04), cz)
    return J


def skin_weights(pos, J, sigma, max_influences=4):
    """Soft segment weights: each segment's owner gets the part near its start,
    its child gets the part near its end. Returns (joint_indices, weights) (V, 4)."""
    V = len(pos)
    jidx = {n: i for i, n in enumerate(JOINT_NAMES)}
    acc = np.zeros((V, len(JOINT_NAMES)))
    for owner, child in SEGMENTS:
        a = np.array(J[owner])
        b = np.array(J[child]) if child else a + (a - np.array(J[JOINT_PARENT[owner]])) * 0.6
        ab = b - a
        t = np.clip(((pos - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
        closest = a + t[:, None] * ab
        d2 = np.sum((pos - closest) ** 2, axis=1)
        g = np.exp(-d2 / (2 * sigma * sigma))
        acc[:, jidx[owner]] += g * (1 - t)
        if child:
            acc[:, jidx[child]] += g * t
    # keep the strongest few, normalise
    order = np.argsort(-acc, axis=1)[:, :max_influences]
    w = np.take_along_axis(acc, order, axis=1)
    total = w.sum(axis=1, keepdims=True)
    fallback = total[:, 0] <= 1e-12
    w[fallback] = 0
    w[fallback, 0] = 1
    total = np.where(total <= 1e-12, 1, total)
    w = w / total
    return order.astype(np.uint16), w.astype(np.float32)


def write_rigged_glb(out_path, pos, nrm, tris, J, joints_idx, weights):
    """Write one skinned mesh + skeleton as .glb (joints are scene-root children tree)."""
    V = len(pos)
    tri = tris.astype(np.uint32 if V > 65535 else np.uint16)
    ibm = np.zeros((len(JOINT_NAMES), 4, 4), np.float32)
    nodes = []
    for i, name in enumerate(JOINT_NAMES):
        p = np.array(J[name])
        node = {"name": name, "translation": (p - np.array(J[JOINT_PARENT[name]])).tolist()
                if name in JOINT_PARENT else p.tolist()}
        nodes.append(node)
        ibm[i] = np.eye(4)
        ibm[i][:3, 3] = -p
    children = {}
    for i, name in enumerate(JOINT_NAMES):
        if name in JOINT_PARENT:
            children.setdefault(JOINT_NAMES.index(JOINT_PARENT[name]), []).append(i)
    roots = [i for i, name in enumerate(JOINT_NAMES) if name not in JOINT_PARENT]
    for pi, cs in children.items():
        nodes[pi]["children"] = cs
    # Joints are only linked through the hierarchy; the root joint sits at the scene root
    skeleton_root = roots[0]
    mesh_node = len(nodes)
    nodes.append({"name": "figure", "mesh": 0, "skin": 0})
    scene_nodes = [skeleton_root, mesh_node]

    blobs = [
        ("pos", pos.astype(np.float32).tobytes(), 5126, "VEC3", V),
        ("nrm", nrm.astype(np.float32).tobytes(), 5126, "VEC3", V),
        ("jnt", joints_idx.astype(np.uint16).tobytes(), 5123, "VEC4", V),
        ("wgt", weights.astype(np.float32).tobytes(), 5126, "VEC4", V),
        ("idx", tri.tobytes(), 5125 if tri.dtype == np.uint32 else 5123, "SCALAR", tri.size),
        ("ibm", ibm.transpose(0, 2, 1).copy().tobytes(), 5126, "MAT4", len(JOINT_NAMES)),
    ]
    buf, views, accessors = b"", [], []
    for name, data, ctype, typ, count in blobs:
        buf += b"\0" * ((-len(buf)) % 4)
        views.append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(data)})
        buf += data
        acc = {"bufferView": len(views) - 1, "componentType": ctype, "count": count, "type": typ}
        if name == "pos":
            acc["min"], acc["max"] = pos.min(0).tolist(), pos.max(0).tolist()
        accessors.append(acc)
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0, "scenes": [{"nodes": scene_nodes}],
        "nodes": nodes,
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1,
                                                   "JOINTS_0": 2, "WEIGHTS_0": 3},
                                    "indices": 4}]}],
        "skins": [{"joints": list(range(len(JOINT_NAMES))), "skeleton": skeleton_root,
                   "inverseBindMatrices": 5}],
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": views, "accessors": accessors,
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    buf += b"\0" * ((-len(buf)) % 4)
    total = 12 + 8 + len(js) + 8 + len(buf)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(buf), 0x004E4942)); f.write(buf)


def mesh_components(pos, tris):
    """Split a mesh into connected pieces after merging vertices that share a position
    (UV-seam duplicates otherwise break connectivity). Returns a label per triangle."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    key = np.round(pos * 1e5).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    t = inv[tris]
    n = inv.max() + 1
    rows = np.r_[t[:, 0], t[:, 1], t[:, 2]]
    cols = np.r_[t[:, 1], t[:, 2], t[:, 0]]
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    _, vlabel = connected_components(g, directed=False)
    return vlabel[t[:, 0]]


def pick_figure(pos, tris, seed_xyz, min_height=1.2):
    """Return (pos, tris) for the connected piece nearest seed_xyz that is tall enough
    to be a whole figure (rejects hair strands, fragments and eyes)."""
    labels = mesh_components(pos, tris)
    best, best_d = None, np.inf
    for lab in np.unique(labels):
        ti = tris[labels == lab]
        used = np.unique(ti)
        p = pos[used]
        height = p[:, 1].max() - p[:, 1].min()
        if height < min_height:
            continue
        d = np.linalg.norm(p.mean(axis=0) - np.asarray(seed_xyz))
        if d < best_d:
            best, best_d = (ti, used), d
    if best is None:
        raise ValueError("no figure-sized connected piece found near the seed")
    ti, used = best
    remap = -np.ones(len(pos), np.int64)
    remap[used] = np.arange(len(used))
    return pos[used], remap[ti]


def grid_centers(x_start, x_step, n_cols, z_rows):
    """Figure centres for a grid of figures standing side by side (X) in rows (Z)."""
    return np.array([(x_start + i * x_step, z) for i in range(n_cols) for z in z_rows])


def select_grid_figure(pos, tris, centers, target_index, max_dist=0.3):
    """Keep triangles whose XZ centroid is nearest to centers[target_index] (within
    max_dist). Each figure keeps its own arms; a neighbour's arm stays with its owner."""
    cxz = pos[tris][:, :, [0, 2]].mean(axis=1)
    d = np.linalg.norm(cxz[:, None, :] - centers[None, :, :], axis=2)
    owner = np.argmin(d, axis=1)
    keep = (owner == target_index) & (d[np.arange(len(d)), owner] < max_dist)
    used = np.unique(tris[keep])
    remap = -np.ones(len(pos), np.int64)
    remap[used] = np.arange(len(used))
    return pos[used], remap[tris[keep]]
