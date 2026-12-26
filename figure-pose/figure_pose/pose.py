"""Skeleton posing + linear-blend skinning + a small software rasterizer.
Pure numpy so it can be tested outside Krita."""
import numpy as np

from .glb import local_matrix


def euler_to_mat(rx, ry, rz):
    """Degrees -> 3x3 rotation, applied X then Y then Z."""
    rx, ry, rz = np.radians([rx, ry, rz])
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def joint_globals(model, skin, pose):
    """pose: dict joint_name -> (rx, ry, rz) degrees, applied on top of rest pose.
    Returns (n_joints, 4, 4) global matrices for the skin's joints."""
    nodes = model["nodes"]
    parent = {}
    for ni, node in enumerate(nodes):
        for c in node.get("children", []):
            parent[c] = ni

    cache = {}

    def global_of(ni):
        if ni in cache:
            return cache[ni]
        node = nodes[ni]
        m = local_matrix(node)
        name = node.get("name", f"joint{ni}")
        if name in pose:
            extra = np.eye(4)
            extra[:3, :3] = euler_to_mat(*pose[name])
            # rotate about the joint's rest position
            m = m @ extra
        if ni in parent:
            m = global_of(parent[ni]) @ m
        cache[ni] = m
        return m

    return np.stack([global_of(j) for j in skin["joints"]])


def skin_mesh(prim, joint_mats, ibm):
    """Linear-blend skinning. Returns (positions, normals) in world space."""
    if prim["joints"] is None or prim["weights"] is None:
        return prim["pos"], prim["normal"] if prim["normal"] is not None else None
    skin_mats = joint_mats @ ibm                   # (J, 4, 4)
    pos_h = np.concatenate([prim["pos"], np.ones((len(prim["pos"]), 1))], axis=1)
    out_p = np.zeros((len(pos_h), 3))
    out_n = np.zeros((len(pos_h), 3))
    nrm = prim["normal"] if prim["normal"] is not None else np.zeros((len(pos_h), 3))
    for k in range(prim["joints"].shape[1]):
        w = prim["weights"][:, k]
        if not np.any(w):
            continue
        mats = skin_mats[prim["joints"][:, k]]           # (V, 4, 4)
        p = np.einsum("vij,vj->vi", mats, pos_h)[:, :3]
        n = np.einsum("vij,vj->vi", mats[:, :3, :3], nrm)
        out_p += w[:, None] * p
        out_n += w[:, None] * n
    norm = np.linalg.norm(out_n, axis=1, keepdims=True)
    out_n = out_n / np.where(norm > 0, norm, 1)
    return out_p, out_n


def look_at(eye, target, up=(0, 1, 0)):
    eye, target, up = map(lambda v: np.asarray(v, float), (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / np.tan(np.radians(fovy_deg) / 2)
    m = np.zeros((4, 4))
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1
    return m


def rasterize(positions, normals, triangles, view, proj, size, light_dir,
              base_rgb=(0.8, 0.8, 0.85)):
    """Z-buffered flat-ish Lambert render. Returns RGBA float (size, size, 4).
    Alpha is 1 where geometry was drawn, 0 for background (transparent)."""
    h = np.concatenate([positions, np.ones((len(positions), 1))], axis=1)
    clip = h @ (proj @ view).T
    w = clip[:, 3:4]
    ndc = clip[:, :3] / np.where(np.abs(w) > 1e-9, w, 1e-9)
    sx = (ndc[:, 0] * 0.5 + 0.5) * (size - 1)
    sy = (1 - (ndc[:, 1] * 0.5 + 0.5)) * (size - 1)
    sz = ndc[:, 2]
    zbuf = np.full((size, size), np.inf)
    out = np.zeros((size, size, 4))
    L = np.asarray(light_dir, float)
    L = L / np.linalg.norm(L)
    base = np.asarray(base_rgb, float)

    for tri in triangles:
        i0, i1, i2 = tri
        if np.any(w[[i0, i1, i2], 0] <= 0):   # crude near-plane cull
            continue
        x0, y0, z0 = sx[i0], sy[i0], sz[i0]
        x1, y1, z1 = sx[i1], sy[i1], sz[i1]
        x2, y2, z2 = sx[i2], sy[i2], sz[i2]
        xmin = max(int(np.floor(min(x0, x1, x2))), 0)
        xmax = min(int(np.ceil(max(x0, x1, x2))), size - 1)
        ymin = max(int(np.floor(min(y0, y1, y2))), 0)
        ymax = min(int(np.ceil(max(y0, y1, y2))), size - 1)
        if xmin > xmax or ymin > ymax:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(xmin, xmax + 1), np.arange(ymin, ymax + 1))
        l0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / den
        l1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / den
        l2 = 1 - l0 - l1
        inside = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        if not inside.any():
            continue
        z = l0 * z0 + l1 * z1 + l2 * z2
        ys, xs = gy[inside], gx[inside]
        zs = z[inside]
        l0i, l1i, l2i = l0[inside], l1[inside], l2[inside]
        visible = zs < zbuf[ys, xs]
        if not visible.any():
            continue
        ys, xs, zs = ys[visible], xs[visible], zs[visible]
        l0i, l1i, l2i = l0i[visible], l1i[visible], l2i[visible]
        n = (l0i[:, None] * normals[i0] + l1i[:, None] * normals[i1]
             + l2i[:, None] * normals[i2])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        lam = np.clip(n @ L, 0, 1) * 0.85 + 0.15
        zbuf[ys, xs] = zs
        out[ys, xs, :3] = np.clip(lam[:, None] * base, 0, 1)
        out[ys, xs, 3] = 1.0
    return out


def scene_geometry(model, pose):
    """Build world-space geometry for every mesh node in the file.
    Returns (positions (V,3), normals (V,3), triangles (T,3)) with indices re-based."""
    nodes = model["nodes"]
    parent = {}
    for ni, node in enumerate(nodes):
        for c in node.get("children", []):
            parent[c] = ni
    skins = model["skins"]
    all_p, all_n, all_t, offset = [], [], [], 0

    # Joint global matrices per skin (computed once per pose)
    joint_cache = {}

    def node_global(ni):
        # Non-skinned mesh nodes: their own world transform, including pose tweaks
        node = nodes[ni]
        m = local_matrix(node)
        name = node.get("name", f"node{ni}")
        if name in pose:
            extra = np.eye(4)
            extra[:3, :3] = euler_to_mat(*pose[name])
            m = m @ extra
        if ni in parent:
            m = node_global(parent[ni]) @ m
        return m

    for mn in model["mesh_nodes"]:
        ni = mn["node"]
        skin_idx = mn["skin"]
        for prim_i in model["meshes_by_index"][mn["mesh_index"]]:
            prim = model["meshes"][prim_i]
            if skin_idx is not None:
                if skin_idx not in joint_cache:
                    joint_cache[skin_idx] = joint_globals(model, skins[skin_idx], pose)
                pos, nrm = skin_mesh(prim, joint_cache[skin_idx], skins[skin_idx]["ibm"])
            else:
                g = node_global(ni)
                pos = (np.concatenate([prim["pos"], np.ones((len(prim["pos"]), 1))], 1)
                       @ g.T)[:, :3]
                nrm = prim["normal"] @ g[:3, :3].T if prim["normal"] is not None \
                    else np.zeros_like(pos)
                nl = np.linalg.norm(nrm, axis=1, keepdims=True)
                nrm = nrm / np.where(nl > 0, nl, 1)
            all_p.append(pos)
            all_n.append(nrm if nrm is not None else np.zeros_like(pos))
            all_t.append(prim["idx"] + offset)
            offset += len(pos)
    if not all_p:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(all_p), np.concatenate(all_n), np.concatenate(all_t)
