"""Preview-only mesh decimation.

A production rig can carry a hundred thousand triangles.  The preview only ever
fills a few hundred pixels, so most of them are sub-pixel: clustering nearby
vertices into one makes dragging several times cheaper while the full mesh is
kept for the export.  The skeleton is untouched, so the same pose drives both.
"""
from . import accel, linalg


def _cluster_np(prim, cell, origin):
    np = accel.np
    P = accel.np.asarray(prim["pos"], dtype=np.float64)
    cells = np.floor((P - np.asarray(origin, dtype=np.float64)) / cell).astype(np.int64)
    _uniq, inv = np.unique(cells, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    k = int(inv.max()) + 1 if len(inv) else 0
    if k == 0:
        return None

    counts = np.bincount(inv, minlength=k).astype(np.float64)
    counts[counts == 0] = 1.0
    pos = np.empty((k, 3), dtype=np.float64)
    for i in range(3):
        pos[:, i] = np.bincount(inv, weights=P[:, i], minlength=k) / counts

    nrm = None
    if prim.get("normal"):
        N = np.asarray(prim["normal"], dtype=np.float64)
        nrm = np.empty((k, 3), dtype=np.float64)
        for i in range(3):
            nrm[:, i] = np.bincount(inv, weights=N[:, i], minlength=k)
        lens = np.linalg.norm(nrm, axis=1)
        lens[lens < 1e-12] = 1.0
        nrm = nrm / lens[:, None]

    joints = weights = None
    if prim.get("joints") and prim.get("weights"):
        J = np.asarray(prim["joints"], dtype=np.int64)
        W = np.asarray(prim["weights"], dtype=np.float64)
        n_joints = int(J.max()) + 1 if J.size else 1
        acc = np.zeros((k, n_joints), dtype=np.float64)
        for c in range(4):
            flat = inv * n_joints + J[:, c]
            acc += np.bincount(flat, weights=W[:, c],
                               minlength=k * n_joints).reshape(k, n_joints)
        order = np.argsort(-acc, axis=1)[:, :4]
        taken = np.take_along_axis(acc, order, axis=1)
        total = taken.sum(axis=1, keepdims=True)
        total[total <= 0.0] = 1.0
        weights = taken / total
        joints = order.astype(np.int32)
        if joints.shape[1] < 4:
            pad = 4 - joints.shape[1]
            joints = np.pad(joints, ((0, 0), (0, pad)))
            weights = np.pad(weights, ((0, 0), (0, pad)))

    T = np.asarray(prim["idx"], dtype=np.int64).reshape(-1, 3)
    C = inv[T]
    keep = (C[:, 0] != C[:, 1]) & (C[:, 1] != C[:, 2]) & (C[:, 0] != C[:, 2])
    C = C[keep]
    if len(C):
        order = np.sort(C, axis=1)
        _u, first = np.unique(order, axis=0, return_index=True)
        C = C[np.sort(first)]

    return (pos.tolist(), nrm.tolist() if nrm is not None else None,
            joints.tolist() if joints is not None else None,
            weights.tolist() if weights is not None else None,
            [tuple(int(v) for v in row) for row in C])


def _cluster_py(prim, cell, origin):
    """Fallback clustering for when numpy is missing."""
    bucket_of = {}
    sums = {}
    nsums = {}
    wsums = {}
    of_vertex = []
    has_n = prim.get("normal") is not None
    has_w = prim.get("joints") is not None and prim.get("weights") is not None

    for vi, p in enumerate(prim["pos"]):
        key = (int((p[0] - origin[0]) // cell),
               int((p[1] - origin[1]) // cell),
               int((p[2] - origin[2]) // cell))
        b = bucket_of.get(key)
        if b is None:
            b = len(bucket_of)
            bucket_of[key] = b
            sums[b] = [0.0, 0.0, 0.0, 0]
            nsums[b] = [0.0, 0.0, 0.0]
            wsums[b] = {}
        s = sums[b]
        s[0] += p[0]
        s[1] += p[1]
        s[2] += p[2]
        s[3] += 1
        if has_n:
            n = prim["normal"][vi]
            ns = nsums[b]
            ns[0] += n[0]
            ns[1] += n[1]
            ns[2] += n[2]
        if has_w:
            jl, wl = prim["joints"][vi], prim["weights"][vi]
            ws = wsums[b]
            for k in range(4):
                if wl[k] > 0.0:
                    ws[jl[k]] = ws.get(jl[k], 0.0) + wl[k]
        of_vertex.append(b)

    pos, nrm, joints, weights = [], [], [], []
    for b in range(len(bucket_of)):
        s = sums[b]
        n = float(s[3])
        pos.append((s[0] / n, s[1] / n, s[2] / n))
        if has_n:
            ns = nsums[b]
            v = linalg.normalize((ns[0], ns[1], ns[2]))
            nrm.append(v if v != (0.0, 0.0, 0.0) else (0.0, 1.0, 0.0))
        if has_w:
            top = sorted(wsums[b].items(), key=lambda kv: kv[1], reverse=True)[:4]
            total = sum(w for _, w in top) or 1.0
            jl = [0, 0, 0, 0]
            wl = [0.0, 0.0, 0.0, 0.0]
            for k, (j, w) in enumerate(top):
                jl[k] = j
                wl[k] = w / total
            joints.append(tuple(jl))
            weights.append(tuple(wl))

    idx, seen = [], set()
    for tri in prim["idx"]:
        a, b, c = of_vertex[tri[0]], of_vertex[tri[1]], of_vertex[tri[2]]
        if a == b or b == c or a == c:
            continue
        key = frozenset((a, b, c))
        if key in seen:
            continue
        seen.add(key)
        idx.append((a, b, c))
    return (pos, nrm if has_n else None, joints if has_w else None,
            weights if has_w else None, idx)


def _bounds(model):
    xs = [p[0] for prim in model["meshes"] for p in prim["pos"]]
    ys = [p[1] for prim in model["meshes"] for p in prim["pos"]]
    zs = [p[2] for prim in model["meshes"] for p in prim["pos"]]
    lo = (min(xs), min(ys), min(zs))
    diag = linalg.length((max(xs) - lo[0], max(ys) - lo[1], max(zs) - lo[2]))
    return lo, max(diag, 1e-6)


def build_preview(model, target_tris=11000, max_rounds=3):
    """A decimated copy of *model* for preview rendering, or None if it is light."""
    total = sum(len(p["idx"]) for p in model["meshes"])
    if total <= target_tris * 1.25:
        return None
    origin, diag = _bounds(model)
    cluster = _cluster_np if accel.available() else _cluster_py

    # start coarse: a dense mesh needs roughly a third of the detail it has
    cell = diag / 110.0
    meshes = by_index = None
    for _ in range(max_rounds):
        meshes, by_index = [], []
        for mn in model["mesh_nodes"]:
            ids = []
            for prim_i in model["meshes_by_index"][mn["mesh_index"]]:
                prim = model["meshes"][prim_i]
                out = cluster(prim, cell, origin)
                if out is None:
                    continue
                pos, nrm, joints, weights, idx = out
                meshes.append({"pos": pos, "normal": nrm, "joints": joints,
                               "weights": weights, "idx": idx})
                ids.append(len(meshes) - 1)
            by_index.append(ids)
        tris = sum(len(p["idx"]) for p in meshes)
        if tris <= target_tris:
            break
        # triangle count falls off with the square of the cell size, so jump
        # there in one step instead of creeping

        cell *= max(1.3, min(4.0, (float(tris) / target_tris) ** 0.5))

    if not meshes:
        return None
    out = dict(model)
    out["meshes"] = meshes
    out["meshes_by_index"] = by_index
    return out
