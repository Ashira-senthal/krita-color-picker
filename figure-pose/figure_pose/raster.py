"""Tiny software rasterizer: z-buffered, flat-shaded triangles -> BGRA bytes.

Pure Python on purpose (no numpy, no OpenGL); the preview is small (a couple
hundred pixels) and gets re-rendered only when something actually changes.
"""
import math

from . import linalg

# Output is premultiplied BGRA, which is what QImage.Format_ARGB32 and Krita
# paint layers both expect on little-endian machines.
_BASE_RGB = (0.78, 0.78, 0.84)
_BASE_SILHOUETTE = (0.92, 0.92, 0.92)
_BG = (0, 0, 0, 0)


def rasterize(pos, nrm, tris, clip, size, eye, light=(0.35, 0.55, 0.75),
              mode="shaded", camera_forward=(0.0, 0.0, -1.0)):
    """Render world-space triangles.

    pos   world positions        nrm  world normals (same length)
    tris  (i0, i1, i2) tuples    clip 4x4 clip matrix (proj @ view)
    size  square edge in pixels  eye  camera position in world space
    Returns (bytearray of size*size*4 BGRA, covered_pixels).
    """
    buf = bytearray(size * size * 4)
    zbuf = [1e30] * (size * size)
    inv = 1.0 / (size - 1) if size > 1 else 1.0

    # ---- transform vertices once -----------------------------------------
    # clip is row-major: element (row, col) is clip[row * 4 + col]
    c0, c1, c2, c3 = clip[0], clip[1], clip[2], clip[3]
    c4, c5, c6, c7 = clip[4], clip[5], clip[6], clip[7]
    c8, c9, c10, c11 = clip[8], clip[9], clip[10], clip[11]
    c12, c13, c14, c15 = clip[12], clip[13], clip[14], clip[15]

    n_verts = len(pos)
    sx = [0.0] * n_verts
    sy = [0.0] * n_verts
    sz = [0.0] * n_verts
    ok = [False] * n_verts
    for i in range(n_verts):
        x, y, z = pos[i]
        w = c12 * x + c13 * y + c14 * z + c15
        if w <= 1e-7:
            continue
        iw = 1.0 / w
        ndcx = (c0 * x + c1 * y + c2 * z + c3) * iw
        ndcy = (c4 * x + c5 * y + c6 * z + c7) * iw
        ndcz = (c8 * x + c9 * y + c10 * z + c11) * iw
        sx[i] = (ndcx * 0.5 + 0.5) / inv
        sy[i] = (1.0 - (ndcy * 0.5 + 0.5)) / inv
        sz[i] = ndcz
        ok[i] = True

    # ---- light -------------------------------------------------------------
    lx, ly, lz = linalg.normalize(light)
    ex, ey, ez = eye
    shaded = mode != "silhouette"
    base = _BASE_SILHOUETTE if not shaded else _BASE_RGB
    br, bg_, bb = base

    covered = 0
    size_m1 = size - 1

    for tri in tris:
        i0, i1, i2 = tri
        if not (ok[i0] and ok[i1] and ok[i2]):
            continue

        # facing: cull triangles whose normal points away from the camera.
        # Winding-independent, so badly wound assets still render.
        if shaded:
            n0 = nrm[i0]
            n1 = nrm[i1]
            n2 = nrm[i2]
            nx = n0[0] + n1[0] + n2[0]
            ny = n0[1] + n1[1] + n2[1]
            nz = n0[2] + n1[2] + n2[2]
            p0 = pos[i0]
            vx = ex - p0[0]
            vy = ey - p0[1]
            vz = ez - p0[2]
            nn = nx * nx + ny * ny + nz * nz
            if nn > 1e-18:
                facing = nx * vx + ny * vy + nz * vz
                if facing <= 0.0:
                    continue
                il = 1.0 / math.sqrt(nn)
                nx *= il
                ny *= il
                nz *= il
            else:
                nx, ny, nz = 0.0, 0.0, 1.0
            lam = nx * lx + ny * ly + nz * lz
            if lam < 0.0:
                lam = 0.0
            shade = 0.20 + 0.78 * lam            # ambient + lambert
            # a touch of light from behind so limbs in shadow stay readable
            shade += 0.06 * (1.0 - lam)
            cr = int(min(1.0, br * shade) * 255.0 + 0.5)
            cg = int(min(1.0, bg_ * shade) * 255.0 + 0.5)
            cb = int(min(1.0, bb * shade) * 255.0 + 0.5)
        else:
            cr = cg = cb = 235

        x0, y0, z0 = sx[i0], sy[i0], sz[i0]
        x1, y1, z1 = sx[i1], sy[i1], sz[i1]
        x2, y2, z2 = sx[i2], sy[i2], sz[i2]

        xmin = int(min(x0, x1, x2))
        xmax = int(max(x0, x1, x2)) + 1
        ymin = int(min(y0, y1, y2))
        ymax = int(max(y0, y1, y2)) + 1
        if xmin < 0:
            xmin = 0
        if ymin < 0:
            ymin = 0
        if xmax > size_m1:
            xmax = size_m1
        if ymax > size_m1:
            ymax = size_m1
        if xmin > xmax or ymin > ymax:
            continue

        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if -1e-12 < den < 1e-12:
            continue
        inv_den = 1.0 / den
        a0 = (y1 - y2) * inv_den          # dl0/dx
        b0 = (x2 - x1) * inv_den          # dl0/dy
        a1 = (y2 - y0) * inv_den          # dl1/dx
        b1 = (x0 - x2) * inv_den          # dl1/dy
        # barycentric l0, l1 at the start of each row (x = xmin, y = ymin)
        row_l0 = ((y1 - y2) * (xmin - x2) + (x2 - x1) * (ymin - y2)) * inv_den
        row_l1 = ((y2 - y0) * (xmin - x2) + (x0 - x2) * (ymin - y2)) * inv_den

        pbuf = buf
        pzb = zbuf
        for yy in range(ymin, ymax + 1):
            l0 = row_l0
            l1 = row_l1
            base_idx = yy * size
            for xx in range(xmin, xmax + 1):
                l2 = 1.0 - l0 - l1
                if l0 >= 0.0 and l1 >= 0.0 and l2 >= 0.0:
                    z = l0 * z0 + l1 * z1 + l2 * z2
                    pi = base_idx + xx
                    if z < pzb[pi]:
                        pzb[pi] = z
                        q = pi * 4
                        pbuf[q] = cb
                        pbuf[q + 1] = cg
                        pbuf[q + 2] = cr
                        pbuf[q + 3] = 255
                        covered += 1
                l0 += a0
                l1 += a1
            row_l0 += b0
            row_l1 += b1

    return buf, covered
