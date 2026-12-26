"""Tiny software rasterizer: z-buffered, flat-shaded triangles -> BGRA bytes.

Pure Python on purpose (no OpenGL); the preview is small (a couple of hundred
pixels) and gets re-rendered only when something actually changes.  When numpy
is present the per-triangle work (projecting, facing, shading, culling) is done
in one vectorised pass, so only the handful of triangles that survive a
screen-area threshold are touched from Python.
"""
import math

from . import accel, linalg

# Output is premultiplied BGRA, which is what QImage.Format_ARGB32 and Krita
# paint layers both expect on little-endian machines.
_BASE_RGB = (0.78, 0.78, 0.84)
_BASE_SILHOUETTE = (0.92, 0.92, 0.92)


def _shade_color(nx, ny, nz, light, base):
    lam = nx * light[0] + ny * light[1] + nz * light[2]
    if lam < 0.0:
        lam = 0.0
    shade = 0.20 + 0.78 * lam            # ambient + lambert
    shade += 0.06 * (1.0 - lam)          # keep shadowed limbs readable
    br, bg, bb = base
    return (int(min(1.0, br * shade) * 255.0 + 0.5),
            int(min(1.0, bg * shade) * 255.0 + 0.5),
            int(min(1.0, bb * shade) * 255.0 + 0.5))


def rasterize(pos, nrm, tris, clip, size, eye, light=(0.35, 0.55, 0.75),
              mode="shaded", min_area=0.0):
    """Render world-space triangles.

    pos/nrm  world positions and normals (lists or numpy arrays)
    tris     (i0, i1, i2) tuples          clip  4x4 clip matrix (proj @ view)
    size     square edge in pixels        eye   camera position in world space
    min_area triangles smaller than this many pixels are skipped (drag LOD)
    Returns (bytearray of size*size*4 BGRA, covered_pixels).
    """
    shaded = mode != "silhouette"

    if accel.available():
        out = _rasterize_np(pos, nrm, tris, clip, size, eye, light, shaded,
                            min_area)
        if out is not None:
            return out

    buf = bytearray(size * size * 4)
    zbuf = [1e30] * (size * size)
    sx, sy, sz, surf = _prepare_py(pos, nrm, tris, clip, size, eye,
                                   light, shaded, min_area)

    covered = 0
    size_m1 = size - 1
    pzb = zbuf
    for i0, i1, i2, cr, cg, cb in surf:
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
        a1 = (y2 - y0) * inv_den          # dl1/dx
        b0 = (x2 - x1) * inv_den          # dl0/dy
        b1 = (x0 - x2) * inv_den          # dl1/dy
        row_l0 = ((y1 - y2) * (xmin - x2) + (x2 - x1) * (ymin - y2)) * inv_den
        row_l1 = ((y2 - y0) * (xmin - x2) + (x0 - x2) * (ymin - y2)) * inv_den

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
                        buf[q] = cb
                        buf[q + 1] = cg
                        buf[q + 2] = cr
                        buf[q + 3] = 255
                        covered += 1
                l0 += a0
                l1 += a1
            row_l0 += b0
            row_l1 += b1

    return buf, covered


def _rasterize_np(pos, nrm, tris, clip, size, eye, light, shaded, min_area):
    """Fully vectorised z-buffered fill.

    Every triangle is expanded into its bounding-box pixels, barycentrics are
    evaluated for all of them at once, and the winners are written nearest-last
    so a plain fancy-index assignment resolves the depth test.  Returns None
    when the geometry is too big for that (the caller falls back to the loop).
    """
    np = accel.np
    P = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    N = np.asarray(nrm, dtype=np.float64).reshape(-1, 3)
    T = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    c = np.asarray(clip, dtype=np.float64).reshape(4, 4)
    if len(T) == 0 or len(P) == 0:
        return bytes(size * size * 4), 0

    X = P @ c[:, :3].T + c[:, 3]
    w = X[:, 3]
    ok = w > 1e-7
    inv = np.where(ok, 1.0 / np.where(ok, w, 1.0), 0.0)
    edge = max(size - 1, 1)
    sx = (X[:, 0] * inv * 0.5 + 0.5) * edge
    sy = (1.0 - (X[:, 1] * inv * 0.5 + 0.5)) * edge
    sz = X[:, 2] * inv

    T = T[ok[T].all(axis=1)]
    if len(T) == 0:
        return bytes(size * size * 4), 0

    ax, ay, az = sx[T[:, 0]], sy[T[:, 0]], sz[T[:, 0]]
    bx, by, bz = sx[T[:, 1]], sy[T[:, 1]], sz[T[:, 1]]
    cx, cy, cz = sx[T[:, 2]], sy[T[:, 2]], sz[T[:, 2]]

    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    area = 0.5 * np.abs(den)
    good = area > 1e-9

    if shaded:
        n = N[T].sum(axis=1)
        lens = np.linalg.norm(n, axis=1)
        safe = lens > 1e-18
        unit = n / np.where(safe, lens, 1.0)[:, None]
        p0 = P[T[:, 0]]
        facing = (n * (np.asarray(eye, dtype=np.float64) - p0)).sum(axis=1)
        lam = np.clip(unit @ np.asarray(light, dtype=np.float64), 0.0, 1.0)
        shade = 0.26 + 0.72 * lam          # same curve as _shade_color
        br, bg, bb = _BASE_RGB
        cols = np.stack([np.minimum(1.0, bb * shade),
                         np.minimum(1.0, bg * shade),
                         np.minimum(1.0, br * shade)], axis=1)
        cols = np.round(cols * 255.0).astype(np.uint32)
        good &= safe & (facing > 0.0)
    else:
        cols = np.full((len(T), 3), 235, dtype=np.uint32)

    if min_area > 0.0:
        good &= area >= min_area
    if not good.any():
        return bytes(size * size * 4), 0

    idx = np.nonzero(good)[0]
    ax, ay, az = ax[idx], ay[idx], az[idx]
    bx, by, bz = bx[idx], by[idx], bz[idx]
    cx, cy, cz = cx[idx], cy[idx], cz[idx]
    den = den[idx]
    cols = cols[idx]

    x0 = np.floor(np.minimum(np.minimum(ax, bx), cx)).astype(np.int64)
    x1 = np.ceil(np.maximum(np.maximum(ax, bx), cx)).astype(np.int64)
    y0 = np.floor(np.minimum(np.minimum(ay, by), cy)).astype(np.int64)
    y1 = np.ceil(np.maximum(np.maximum(ay, by), cy)).astype(np.int64)
    np.clip(x0, 0, size - 1, out=x0)
    np.clip(x1, 0, size - 1, out=x1)
    np.clip(y0, 0, size - 1, out=y0)
    np.clip(y1, 0, size - 1, out=y1)
    bw = x1 - x0 + 1
    bh = y1 - y0 + 1
    valid = (bw > 0) & (bh > 0)
    if not valid.any():
        return bytes(size * size * 4), 0

    ax, ay, az = ax[valid], ay[valid], az[valid]
    bx, by, bz = bx[valid], by[valid], bz[valid]
    cx, cy, cz = cx[valid], cy[valid], cz[valid]
    den = den[valid]
    cols = cols[valid]
    x0, y0 = x0[valid], y0[valid]
    bw, bh = bw[valid], bh[valid]
    count = bw * bh
    total = int(count.sum())
    if total <= 0 or total > 12000000:            # too big: use the plain loop
        return None

    tri = np.repeat(np.arange(len(count)), count)
    starts = np.repeat(np.cumsum(count) - count, count)
    local = np.arange(total) - starts
    wid = bw[tri]
    px = x0[tri] + (local % wid)
    py = y0[tri] + (local // wid)

    ax_t, ay_t, az_t = ax[tri], ay[tri], az[tri]
    bx_t, by_t, bz_t = bx[tri], by[tri], bz[tri]
    cx_t, cy_t, cz_t = cx[tri], cy[tri], cz[tri]
    inv_den = 1.0 / den[tri]
    l0 = (((by_t - cy_t) * (px - cx_t) + (cx_t - bx_t) * (py - cy_t)) * inv_den)
    l1 = (((cy_t - ay_t) * (px - cx_t) + (ax_t - cx_t) * (py - cy_t)) * inv_den)
    l2 = 1.0 - l0 - l1
    inside = (l0 >= 0.0) & (l1 >= 0.0) & (l2 >= 0.0)
    if not inside.any():
        return bytes(size * size * 4), 0

    z = l0 * az_t + l1 * bz_t + l2 * cz_t
    pix = py * size + px
    order = np.argsort(-z[inside])              # farthest first, nearest last
    pix = pix[inside][order]
    col = cols[tri][inside][order]

    packed = (np.uint32(255) << np.uint32(24)) | (col[:, 2] << np.uint32(16)) \
        | (col[:, 1] << np.uint32(8)) | col[:, 0]
    image = np.zeros(size * size, dtype=np.uint32)
    image[pix] = packed
    covered = int(np.count_nonzero(image))
    return bytearray(image.astype(np.uint32).tobytes()), covered


def _prepare_py(pos, nrm, tris, clip, size, eye, light, shaded, min_area):
    """Pure-Python fallback: same result, one triangle at a time."""
    inv_w = 1.0 / (size - 1) if size > 1 else 1.0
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
        sx[i] = ((c0 * x + c1 * y + c2 * z + c3) * iw * 0.5 + 0.5) / inv_w
        sy[i] = (1.0 - ((c4 * x + c5 * y + c6 * z + c7) * iw * 0.5 + 0.5)) / inv_w
        sz[i] = (c8 * x + c9 * y + c10 * z + c11) * iw
        ok[i] = True

    lx, ly, lz = linalg.normalize(light)
    ex, ey, ez = eye
    base = _BASE_SILHOUETTE if not shaded else _BASE_RGB
    out = []
    for tri in tris:
        i0, i1, i2 = tri
        if not (ok[i0] and ok[i1] and ok[i2]):
            continue
        x0, y0 = sx[i0], sy[i0]
        x1, y1 = sx[i1], sy[i1]
        x2, y2 = sx[i2], sy[i2]
        if min_area > 0.0:
            if 0.5 * abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) < min_area:
                continue
        if shaded:
            n0, n1, n2 = nrm[i0], nrm[i1], nrm[i2]
            nx = n0[0] + n1[0] + n2[0]
            ny = n0[1] + n1[1] + n2[1]
            nz = n0[2] + n1[2] + n2[2]
            p0 = pos[i0]
            nn = nx * nx + ny * ny + nz * nz
            if nn < 1e-18:
                continue
            if nx * (ex - p0[0]) + ny * (ey - p0[1]) + nz * (ez - p0[2]) <= 0.0:
                continue
            il = 1.0 / math.sqrt(nn)
            cr, cg, cb = _shade_color(nx * il, ny * il, nz * il, (lx, ly, lz), base)
        else:
            cr = cg = cb = 235
        out.append((i0, i1, i2, cr, cg, cb))
    return sx, sy, sz, out
