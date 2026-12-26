"""Build a tiny rigged test model (a prism with two bones) as .glb, for testing only."""
import json, struct, sys
import numpy as np

out = sys.argv[1]
rings = np.linspace(0, 2, 9)            # y levels
sides = 8
verts, norms, jnts, wts = [], [], [], []
for y in rings:
    for k in range(sides):
        a = 2 * np.pi * k / sides
        x, z = 0.2 * np.cos(a), 0.2 * np.sin(a)
        verts.append([x, y, z]); norms.append([np.cos(a), 0, np.sin(a)])
        # bone weights: lower (joint 0) below y=0.9, upper (joint 1) above 1.1
        t = np.clip((y - 0.9) / 0.2, 0, 1)
        jnts.append([0, 1, 0, 0]); wts.append([1 - t, t, 0, 0])
idx = []
for r in range(len(rings) - 1):
    for k in range(sides):
        a = r * sides + k; b = r * sides + (k + 1) % sides
        c = a + sides; d = b + sides
        idx += [a, c, b, b, c, d]
V = np.array(verts, np.float32); N = np.array(norms, np.float32)
J = np.array(jnts, np.uint16); W = np.array(wts, np.float32); I = np.array(idx, np.uint16)
ibm = np.zeros((2, 4, 4), np.float32)
ibm[0] = np.eye(4); ibm[1] = np.eye(4); ibm[1][1, 3] = -1.0   # inverse of translate(0,1,0)
ibm_bytes = ibm.transpose(0, 2, 1).copy().tobytes()  # glTF column-major

blobs = [V.tobytes(), N.tobytes(), J.tobytes(), W.tobytes(), I.tobytes(), ibm_bytes]
offsets, buf = [], b""
for b in blobs:
    pad = (-len(buf)) % 4
    buf += b"\0" * pad
    offsets.append(len(buf)); buf += b
gltf = {
    "asset": {"version": "2.0"},
    "scene": 0, "scenes": [{"nodes": [0, 2]}],
    "nodes": [
        {"name": "hips", "children": [1]},
        {"name": "upper", "translation": [0, 1, 0]},
        {"name": "body", "mesh": 0, "skin": 0},
    ],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 3}, "indices": 4}]}],
    "skins": [{"joints": [0, 1], "inverseBindMatrices": 5}],
    "buffers": [{"byteLength": len(buf)}],
    "bufferViews": [
        {"buffer": 0, "byteOffset": offsets[0], "byteLength": V.nbytes},
        {"buffer": 0, "byteOffset": offsets[1], "byteLength": N.nbytes},
        {"buffer": 0, "byteOffset": offsets[2], "byteLength": J.nbytes},
        {"buffer": 0, "byteOffset": offsets[3], "byteLength": W.nbytes},
        {"buffer": 0, "byteOffset": offsets[4], "byteLength": I.nbytes},
        {"buffer": 0, "byteOffset": offsets[5], "byteLength": ibm_bytes.__len__()},
    ],
    "accessors": [
        {"bufferView": 0, "componentType": 5126, "count": len(V), "type": "VEC3",
         "min": V.min(0).tolist(), "max": V.max(0).tolist()},
        {"bufferView": 1, "componentType": 5126, "count": len(N), "type": "VEC3"},
        {"bufferView": 2, "componentType": 5123, "count": len(J), "type": "VEC4"},
        {"bufferView": 3, "componentType": 5126, "count": len(W), "type": "VEC4"},
        {"bufferView": 4, "componentType": 5123, "count": len(I), "type": "SCALAR"},
        {"bufferView": 5, "componentType": 5126, "count": 2, "type": "MAT4"},
    ],
}
js = json.dumps(gltf).encode()
js += b" " * ((-len(js)) % 4)
buf += b"\0" * ((-len(buf)) % 4)
total = 12 + 8 + len(js) + 8 + len(buf)
with open(out, "wb") as f:
    f.write(struct.pack("<4sII", b"glTF", 2, total))
    f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
    f.write(struct.pack("<II", len(buf), 0x004E4942)); f.write(buf)
print("wrote", out, "verts", len(V), "tris", len(I) // 3)
