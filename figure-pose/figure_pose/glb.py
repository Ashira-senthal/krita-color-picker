"""Minimal glTF 2.0 binary (.glb) reader and writer, pure Python.

Only the parts posing needs: node transforms, POSITION / NORMAL / JOINTS_0 /
WEIGHTS_0, triangle indices and skins (joint list, joint names, inverse bind
matrices).  Everything else in the file is ignored.

Data shapes, deliberately simple (lists of tuples, no numpy):

    model["meshes"][i] = {"pos": [(x, y, z), ...],
                          "normal": [(x, y, z), ...] or None,
                          "joints": [(a, b, c, d), ...] or None,
                          "weights": [(w, x, y, z), ...] or None,
                          "idx": [(i0, i1, i2), ...]}
"""
import base64
import json
import os
import struct
from urllib.parse import unquote

from . import linalg

_COMPONENT = {5120: "b", 5121: "B", 5122: "h",
              5123: "H", 5125: "I", 5126: "f"}
_COMPONENT_SIZE = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4,
          "MAT2": 4, "MAT3": 9, "MAT4": 16}
_GLB_JSON = 0x4E4F534A
_GLB_BIN = 0x004E4942


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------
def read_chunks(data):
    magic, version, _length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError("Not a glTF 2.0 binary (.glb) file")
    off, gltf, binary = 12, None, b""
    while off + 8 <= len(data):
        clen, ctype = struct.unpack_from("<II", data, off)
        body = data[off + 8: off + 8 + clen]
        if ctype == _GLB_JSON:
            gltf = json.loads(body.decode("utf-8"))
        elif ctype == _GLB_BIN:
            binary = body
        off += 8 + clen
    if gltf is None:
        raise ValueError("GLB has no JSON chunk")
    return gltf, binary


def read_accessor(gltf, binary, index):
    """Accessor -> list of tuples of Python numbers."""
    acc = gltf["accessors"][index]
    view = gltf["bufferViews"][acc["bufferView"]]
    ctype = acc["componentType"]
    fmt = "<" + _COMPONENT[ctype] * _NCOMP[acc["type"]]
    item_size = _COMPONENT_SIZE[ctype] * _NCOMP[acc["type"]]
    count = acc["count"]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride") or item_size
    out = [struct.unpack_from(fmt, binary, start + i * stride)
           for i in range(count)]
    if acc.get("normalized") and ctype in (5121, 5123, 5120, 5122):
        scale = float({"B": 255.0, "H": 65535.0, "b": 127.0, "h": 32767.0}[_COMPONENT[ctype]])
        if ctype in (5120, 5122):
            out = [tuple(max(v / scale, -1.0) for v in row) for row in out]
        else:
            out = [tuple(v / scale for v in row) for row in out]
    return out


def node_matrix(node):
    """A glTF node's local transform as a row-major 4x4 tuple."""
    if "matrix" in node:
        m = node["matrix"]                      # column-major in the file
        return (m[0], m[4], m[8], m[12],
                m[1], m[5], m[9], m[13],
                m[2], m[6], m[10], m[14],
                m[3], m[7], m[11], m[15])
    r = node.get("rotation")
    r3 = linalg.quat_to_mat3(r) if r else linalg.IDENTITY3
    return linalg.trs(node.get("translation", (0.0, 0.0, 0.0)),
                      r3, node.get("scale", (1.0, 1.0, 1.0)))


def read_gltf(path):
    """Read a JSON .gltf, folding its buffers into one binary blob.

    Buffers may be embedded (data: URIs) or side-car files next to the .gltf.
    Their bufferViews are re-based onto the combined blob so the accessor code
    can stay identical to the .glb path.
    """
    with open(path, "r", encoding="utf-8") as f:
        gltf = json.load(f)
    base = os.path.dirname(os.path.abspath(path))
    blob = bytearray()
    offsets = []
    for buf in gltf.get("buffers", []):
        uri = buf.get("uri", "") or ""
        if uri.startswith("data:"):
            payload = base64.b64decode(uri.split(",", 1)[1])
        elif uri:
            with open(os.path.join(base, unquote(uri)), "rb") as f:
                payload = f.read()
        else:
            payload = b""
        offsets.append(len(blob))
        blob.extend(payload)
        blob.extend(b"\0" * ((-len(blob)) % 4))
    views = []
    for view in gltf.get("bufferViews", []):
        v = dict(view)
        v["byteOffset"] = view.get("byteOffset", 0) + offsets[view.get("buffer", 0)]
        views.append(v)
    gltf["bufferViews"] = views
    return gltf, bytes(blob)


def load(path):
    """Load either a .glb or a JSON .gltf; everything else is rejected."""
    low = path.lower()
    if low.endswith((".gltf", ".json")):
        gltf, binary = read_gltf(path)
        return build_rig(gltf, binary)
    if low.endswith(".glb"):
        return load_glb(path)
    raise ValueError("Unsupported model format: %s (need .glb or .gltf)"
                     % os.path.basename(path))


def load_glb(path):
    with open(path, "rb") as f:
        data = f.read()
    gltf, binary = read_chunks(data)
    return build_rig(gltf, binary)


def build_rig(gltf, binary):
    """glTF JSON + binary blob -> the dict shape the rest of the plugin uses."""
    nodes = gltf.get("nodes", [])

    # unique, human-readable names: the whole UI keys off them
    seen = {}
    names = []
    for i, node in enumerate(nodes):
        base = node.get("name") or "node%d" % i
        n = seen.get(base, 0)
        seen[base] = n + 1
        names.append(base if n == 0 else "%s.%d" % (base, n))

    parent = {}
    for ni, node in enumerate(nodes):
        for c in node.get("children", []):
            parent[c] = ni

    meshes, meshes_by_index = [], []
    for mesh in gltf.get("meshes", []):
        prim_ids = []
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            p = {"pos": read_accessor(gltf, binary, attrs["POSITION"])}
            p["normal"] = (read_accessor(gltf, binary, attrs["NORMAL"])
                           if "NORMAL" in attrs else None)
            p["joints"] = (read_accessor(gltf, binary, attrs["JOINTS_0"])
                           if "JOINTS_0" in attrs else None)
            p["weights"] = (read_accessor(gltf, binary, attrs["WEIGHTS_0"])
                            if "WEIGHTS_0" in attrs else None)
            if p["joints"] is not None:
                p["joints"] = [tuple(int(v) for v in row) for row in p["joints"]]
            if "indices" in prim:
                flat = [row[0] for row in read_accessor(gltf, binary, prim["indices"])]
            else:
                flat = list(range(len(p["pos"])))
            p["idx"] = [(flat[i], flat[i + 1], flat[i + 2])
                        for i in range(0, len(flat) - 2, 3)]
            meshes.append(p)
            prim_ids.append(len(meshes) - 1)
        meshes_by_index.append(prim_ids)

    skins = []
    for skin in gltf.get("skins", []):
        joints = list(skin.get("joints", []))
        if "inverseBindMatrices" in skin:
            raw = read_accessor(gltf, binary, skin["inverseBindMatrices"])
            ibm = [(m[0], m[4], m[8], m[12],
                    m[1], m[5], m[9], m[13],
                    m[2], m[6], m[10], m[14],
                    m[3], m[7], m[11], m[15]) for m in raw]   # column-major -> row
        else:
            ibm = [linalg.IDENTITY4 for _ in joints]
        if len(ibm) < len(joints):
            ibm = ibm + [linalg.IDENTITY4] * (len(joints) - len(ibm))
        skins.append({"joints": joints,
                      "names": [names[j] for j in joints],
                      "ibm": ibm})

    mesh_nodes = []
    for ni, node in enumerate(nodes):
        if "mesh" in node:
            mesh_nodes.append({"node": ni,
                               "mesh_index": node["mesh"],
                               "skin": node.get("skin")})

    if not meshes:
        raise ValueError("No triangle meshes in this file")

    return {"nodes": nodes,
            "names": names,
            "parent": parent,
            "meshes": meshes,
            "meshes_by_index": meshes_by_index,
            "mesh_nodes": mesh_nodes,
            "skins": skins}


# --------------------------------------------------------------------------
# writing (used by tools/ and the test fixtures)
# --------------------------------------------------------------------------
def write_glb(path, gltf, binary):
    """Write a JSON dict + binary blob as a .glb container."""
    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    binary = bytes(binary) + b"\0" * ((-len(binary)) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total))
        f.write(struct.pack("<II", len(js), _GLB_JSON))
        f.write(js)
        f.write(struct.pack("<II", len(binary), _GLB_BIN))
        f.write(binary)


class BlobBuilder(object):
    """Accumulates binary blobs and the bufferView/accessor entries for them."""

    def __init__(self):
        self.buf = bytearray()
        self.views = []
        self.accessors = []

    def add(self, rows, ctype, typ, count, minmax=False):
        fmt = "<" + _COMPONENT[ctype] * _NCOMP[typ]
        flat = []
        for row in rows:
            if isinstance(row, (int, float)):
                flat.append(row)
            else:
                flat.extend(row)
        data = struct.pack("<" + _COMPONENT[ctype] * len(flat), *flat)
        self.buf.extend(b"\0" * ((-len(self.buf)) % 4))
        self.views.append({"buffer": 0,
                           "byteOffset": len(self.buf),
                           "byteLength": len(data)})
        self.buf.extend(data)
        acc = {"bufferView": len(self.views) - 1,
               "componentType": ctype,
               "count": count,
               "type": typ}
        if minmax and rows:
            cols = list(zip(*[r if not isinstance(r, (int, float)) else (r,) for r in rows]))
            acc["min"] = [min(c) for c in cols]
            acc["max"] = [max(c) for c in cols]
        self.accessors.append(acc)
        return len(self.accessors) - 1
