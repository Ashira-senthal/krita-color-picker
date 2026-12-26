"""Minimal glTF 2.0 binary (.glb) reader: meshes, skins, node hierarchy.
Only what posing needs: POSITION, NORMAL, JOINTS_0, WEIGHTS_0, indices, skins."""
import json
import struct

import numpy as np

_COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16,
              5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
          "MAT2": 4, "MAT3": 9, "MAT4": 16}


def _read_chunks(data):
    magic, version, _length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError("Not a glTF 2.0 binary (.glb) file")
    off, gltf, bin_chunk = 12, None, None
    while off < len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        body = data[off + 8: off + 8 + clen]
        if ctype == 0x4E4F534A:      # 'JSON'
            gltf = json.loads(body.decode("utf-8"))
        elif ctype == 0x004E4942:    # 'BIN\0'
            bin_chunk = body
        off += 8 + clen
    if gltf is None:
        raise ValueError("GLB has no JSON chunk")
    return gltf, bin_chunk or b""


def _accessor(gltf, binary, index):
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_COMPONENT[acc["componentType"]]).newbyteorder("<")
    ncomp = _NCOMP[acc["type"]]
    count = acc["count"]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride", dtype.itemsize * ncomp)
    raw = np.frombuffer(binary, dtype=np.uint8, count=stride * (count - 1) + ncomp * dtype.itemsize,
                        offset=start)
    rows = np.lib.stride_tricks.as_strided(
        raw, shape=(count, ncomp * dtype.itemsize), strides=(stride, 1)).copy()
    out = rows.view(dtype).reshape(count, ncomp)
    if acc.get("normalized") and dtype.kind in "ui":
        out = out.astype(np.float64) / np.iinfo(dtype).max
    return out


def load_glb(path):
    with open(path, "rb") as f:
        data = f.read()
    gltf, binary = _read_chunks(data)
    nodes = gltf.get("nodes", [])

    meshes = []
    meshes_by_index = []
    for mesh in gltf.get("meshes", []):
        prim_ids = []
        for prim in mesh["primitives"]:
            a = prim["attributes"]
            p = {"pos": _accessor(gltf, binary, a["POSITION"]).astype(np.float64)}
            p["normal"] = (_accessor(gltf, binary, a["NORMAL"]).astype(np.float64)
                           if "NORMAL" in a else None)
            p["joints"] = (_accessor(gltf, binary, a["JOINTS_0"]).astype(np.int64)
                           if "JOINTS_0" in a else None)
            p["weights"] = (_accessor(gltf, binary, a["WEIGHTS_0"]).astype(np.float64)
                            if "WEIGHTS_0" in a else None)
            if "indices" in prim:
                p["idx"] = _accessor(gltf, binary, prim["indices"]).reshape(-1).astype(np.int64)
            else:
                p["idx"] = np.arange(len(p["pos"]), dtype=np.int64)
            p["idx"] = p["idx"].reshape(-1, 3)
            p["skin"] = None
            meshes.append(p)
            prim_ids.append(len(meshes) - 1)
        meshes_by_index.append(prim_ids)
    # Attach skin index to each mesh-node primitive (one skin per node is typical)
    skins = []
    for skin in gltf.get("skins", []):
        ibm = (_accessor(gltf, binary, skin["inverseBindMatrices"]).astype(np.float64)
               .reshape(-1, 4, 4).transpose(0, 2, 1)) if "inverseBindMatrices" in skin \
              else np.tile(np.eye(4), (len(skin["joints"]), 1, 1))
        skins.append({"joints": skin["joints"], "ibm": ibm,
                      "names": [nodes[j].get("name", f"joint{j}") for j in skin["joints"]]})

    mesh_nodes = []
    for ni, node in enumerate(nodes):
        if "mesh" in node:
            mesh_nodes.append({"node": ni, "mesh_index": node["mesh"],
                               "skin": node.get("skin")})

    return {"gltf": gltf, "nodes": nodes, "meshes": meshes, "skins": skins,
            "mesh_nodes": mesh_nodes, "meshes_by_index": meshes_by_index}


def local_matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(node.get("translation", [0, 0, 0]), dtype=np.float64)
    r = np.array(node.get("rotation", [0, 0, 0, 1]), dtype=np.float64)  # xyzw
    s = np.array(node.get("scale", [1, 1, 1]), dtype=np.float64)
    m = np.eye(4)
    m[:3, :3] = quat_to_mat(r) @ np.diag(s)
    m[:3, 3] = t
    return m


def quat_to_mat(q):
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
