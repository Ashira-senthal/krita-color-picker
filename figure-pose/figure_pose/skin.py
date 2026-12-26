"""Linear-blend skinning in pure Python.

Given a Rig and a pose, produce world-space triangles ready for the rasterizer.
Everything is flat lists of tuples so the per-vertex inner loop stays readable
and reasonably quick without numpy.
"""
from . import linalg


def prune_weights(model, max_hops=2, min_weight=0.02):
    """Drop skin weights that bind a vertex to a bone far away in the skeleton.

    Auto-rigs leave stray weights on unrelated bones, so raising an arm drags a
    few hip vertices with it and the surface tears into spikes.  Distance alone
    cannot tell them apart (a hanging hand sits right next to the thigh), so the
    test is topological: a vertex keeps only weights on joints within *max_hops*
    of its heaviest joint.  Real rigs never blend across more than a couple of
    bones, so this is a no-op on them.  Returns the number of changed vertices.
    """
    if not model.get("skins"):
        return 0
    parent = model["parent"]
    changed = 0

    for mn in model["mesh_nodes"]:
        skin_index = mn["skin"]
        if skin_index is None or skin_index >= len(model["skins"]):
            continue
        skin = model["skins"][skin_index]
        joint_nodes = list(skin["joints"])

        # tree distance between the joints of this skin, in hops
        hops = {}
        for a in joint_nodes:
            dist = {a: 0}
            frontier = [a]
            while frontier and len(dist) < len(joint_nodes):
                nxt = []
                for node in frontier:
                    for nb in (parent.get(node), ):
                        if nb is None or nb in dist:
                            continue
                        dist[nb] = dist[node] + 1
                        nxt.append(nb)
                    for child, par in parent.items():
                        if par == node and child not in dist:
                            dist[child] = dist[node] + 1
                            nxt.append(child)
                frontier = nxt
            hops[a] = dist

        for prim_i in model["meshes_by_index"][mn["mesh_index"]]:
            prim = model["meshes"][prim_i]
            joints = prim.get("joints")
            weights = prim.get("weights")
            if not joints or not weights:
                continue
            for vi, (jl, wl) in enumerate(zip(joints, weights)):
                best = max(range(4), key=lambda k: wl[k])
                if wl[best] <= 0.0 or jl[best] >= len(joint_nodes):
                    continue
                root = joint_nodes[jl[best]]
                reach = hops.get(root, {})
                keep = []
                for k in range(4):
                    j = jl[k]
                    ok = (wl[k] >= min_weight and j < len(joint_nodes)
                          and reach.get(joint_nodes[j], 99) <= max_hops)
                    keep.append(ok)
                keep[best] = True
                if all(keep[k] or wl[k] <= 0.0 for k in range(4)):
                    continue
                total = sum(wl[k] for k in range(4) if keep[k])
                if total <= 1e-6:
                    continue
                weights[vi] = tuple((wl[k] / total) if keep[k] else 0.0
                                    for k in range(4))
                changed += 1
    return changed


def _normal_matrices(affines):
    """Per joint: inverse-transpose of the rotation part (for normals)."""
    out = []
    for a in affines:
        m3 = (a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8])
        out.append(linalg.transpose3(linalg.inv3(m3)))
    return out


def build_geometry(rig, pose=None, props=None):
    model = rig.model
    globals_ = rig.globals(pose, props)
    skinned_cache = {}

    def per_skin(index):
        """(affines, normal matrices) for one skin, computed once per frame."""
        got = skinned_cache.get(index)
        if got is None:
            affines = rig.affines_from(globals_, index)
            got = (affines, _normal_matrices(affines) if affines else [])
            skinned_cache[index] = got
        return got

    positions = []
    normals = []
    tris = []
    offset = 0

    for mn in model["mesh_nodes"]:
        node = mn["node"]
        skin_index = mn["skin"]
        world = globals_.get(node, linalg.IDENTITY4)
        rigid = linalg.mul4(world, linalg.inv4(rig.bind_global.get(node, linalg.IDENTITY4)))
        rigid_n = linalg.transpose3(linalg.inv3(linalg.mat3_of(rigid)))

        for prim_i in model["meshes_by_index"][mn["mesh_index"]]:
            prim = model["meshes"][prim_i]
            pos = prim["pos"]
            nrm = prim["normal"]
            joints = prim["joints"]
            weights = prim["weights"]
            skinned = bool(skin_index is not None and joints and weights
                           and rig.has_skin
                           and 0 <= skin_index < len(rig.skins))
            if skinned:
                affines, nmats = per_skin(skin_index)

            if skinned:
                for vi in range(len(pos)):
                    px, py, pz = pos[vi]
                    jl = joints[vi]
                    wl = weights[vi]
                    ox = oy = oz = 0.0
                    nx = ny = nz = 0.0
                    wsum = 0.0
                    if nrm is not None:
                        vnx, vny, vnz = nrm[vi]
                    else:
                        vnx = vny = vnz = 0.0
                    for k in range(4):
                        w = wl[k]
                        if w <= 0.0:
                            continue
                        wsum += w
                        a = affines[jl[k]]
                        ox += w * (a[0] * px + a[1] * py + a[2] * pz + a[9])
                        oy += w * (a[3] * px + a[4] * py + a[5] * pz + a[10])
                        oz += w * (a[6] * px + a[7] * py + a[8] * pz + a[11])
                        nm = nmats[jl[k]]
                        nx += w * (nm[0] * vnx + nm[1] * vny + nm[2] * vnz)
                        ny += w * (nm[3] * vnx + nm[4] * vny + nm[5] * vnz)
                        nz += w * (nm[6] * vnx + nm[7] * vny + nm[8] * vnz)
                    if wsum < 1e-5:
                        # unweighted vertex: leave it on the mesh node's transform
                        # instead of letting it collapse toward the origin
                        positions.append(linalg.point4(rigid, pos[vi]))
                        normals.append(linalg.normalize(
                            linalg.mul3_vec(rigid_n, nrm[vi])) if nrm is not None
                            else (0.0, 1.0, 0.0))
                        continue
                    if abs(wsum - 1.0) > 1e-3:
                        inv = 1.0 / wsum
                        ox *= inv
                        oy *= inv
                        oz *= inv
                        nx *= inv
                        ny *= inv
                        nz *= inv
                    positions.append((ox, oy, oz))
                    normals.append(_norm3(nx, ny, nz))
            else:
                for vi in range(len(pos)):
                    positions.append(linalg.point4(rigid, pos[vi]))
                    if nrm is not None:
                        normals.append(linalg.normalize(linalg.mul3_vec(rigid_n, nrm[vi])))
                    else:
                        normals.append((0.0, 1.0, 0.0))

            for tri in prim["idx"]:
                tris.append((tri[0] + offset, tri[1] + offset, tri[2] + offset))
            offset += len(pos)

    return positions, normals, tris


def _norm3(x, y, z):
    n = (x * x + y * y + z * z) ** 0.5
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return (x / n, y / n, z / n)
