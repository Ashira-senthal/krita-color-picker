"""Small fixed-size matrix maths in pure Python.

Krita's bundled Python does not guarantee numpy, so the whole plugin core is
plain Python.  Conventions used everywhere in this package:

* a 4x4 matrix is a flat tuple of 16 floats in **row-major** order;
* a 3x3 matrix is a flat tuple of 9 floats in row-major order;
* vectors are 3-tuples;
* glTF stores matrices column-major, so anything coming out of a .glb is
  transposed on the way in (and on the way out).
"""
import math

IDENTITY4 = (1.0, 0.0, 0.0, 0.0,
             0.0, 1.0, 0.0, 0.0,
             0.0, 0.0, 1.0, 0.0,
             0.0, 0.0, 0.0, 1.0)

IDENTITY3 = (1.0, 0.0, 0.0,
             0.0, 1.0, 0.0,
             0.0, 0.0, 1.0)


# --------------------------------------------------------------------------
# 4x4
# --------------------------------------------------------------------------
def mul4(a, b):
    """Row-major 4x4 product a @ b."""
    return (
        a[0] * b[0] + a[1] * b[4] + a[2] * b[8] + a[3] * b[12],
        a[0] * b[1] + a[1] * b[5] + a[2] * b[9] + a[3] * b[13],
        a[0] * b[2] + a[1] * b[6] + a[2] * b[10] + a[3] * b[14],
        a[0] * b[3] + a[1] * b[7] + a[2] * b[11] + a[3] * b[15],

        a[4] * b[0] + a[5] * b[4] + a[6] * b[8] + a[7] * b[12],
        a[4] * b[1] + a[5] * b[5] + a[6] * b[9] + a[7] * b[13],
        a[4] * b[2] + a[5] * b[6] + a[6] * b[10] + a[7] * b[14],
        a[4] * b[3] + a[5] * b[7] + a[6] * b[11] + a[7] * b[15],

        a[8] * b[0] + a[9] * b[4] + a[10] * b[8] + a[11] * b[12],
        a[8] * b[1] + a[9] * b[5] + a[10] * b[9] + a[11] * b[13],
        a[8] * b[2] + a[9] * b[6] + a[10] * b[10] + a[11] * b[14],
        a[8] * b[3] + a[9] * b[7] + a[10] * b[11] + a[11] * b[15],

        a[12] * b[0] + a[13] * b[4] + a[14] * b[8] + a[15] * b[12],
        a[12] * b[1] + a[13] * b[5] + a[14] * b[9] + a[15] * b[13],
        a[12] * b[2] + a[13] * b[6] + a[14] * b[10] + a[15] * b[14],
        a[12] * b[3] + a[13] * b[7] + a[14] * b[11] + a[15] * b[15],
    )


def trs(t, r3=None, s=None):
    """Compose translate(t) @ rot(r3) @ scale(s) into a 4x4."""
    if r3 is None:
        r3 = IDENTITY3
    if s is None:
        sx = sy = sz = 1.0
    else:
        sx, sy, sz = s
    return (
        r3[0] * sx, r3[1] * sy, r3[2] * sz, float(t[0]),
        r3[3] * sx, r3[4] * sy, r3[5] * sz, float(t[1]),
        r3[6] * sx, r3[7] * sy, r3[8] * sz, float(t[2]),
        0.0, 0.0, 0.0, 1.0,
    )


def mat3_of(m4):
    return (m4[0], m4[1], m4[2],
            m4[4], m4[5], m4[6],
            m4[8], m4[9], m4[10])


def translation_of(m4):
    return (m4[3], m4[7], m4[11])


def embed3(m3):
    """3x3 rotation -> homogeneous 4x4."""
    return (m3[0], m3[1], m3[2], 0.0,
            m3[3], m3[4], m3[5], 0.0,
            m3[6], m3[7], m3[8], 0.0,
            0.0, 0.0, 0.0, 1.0)


def point4(m4, p):
    x, y, z = p
    return (m4[0] * x + m4[1] * y + m4[2] * z + m4[3],
            m4[4] * x + m4[5] * y + m4[6] * z + m4[7],
            m4[8] * x + m4[9] * y + m4[10] * z + m4[11])


def inv4(m):
    """General 4x4 inverse (Gauss-Jordan). Only run a handful of times per
    frame, so clarity beats speed here."""
    a = [list(m[0:4]), list(m[4:8]), list(m[8:12]), list(m[12:16])]
    inv = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for col in range(4):
        pivot = max(range(col, 4), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            return IDENTITY4
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            inv[col], inv[pivot] = inv[pivot], inv[col]
        d = a[col][col]
        for k in range(4):
            a[col][k] /= d
            inv[col][k] /= d
        for r in range(4):
            if r == col:
                continue
            f = a[r][col]
            if f == 0.0:
                continue
            for k in range(4):
                a[r][k] -= f * a[col][k]
                inv[r][k] -= f * inv[col][k]
    return tuple(inv[0] + inv[1] + inv[2] + inv[3])


def affine12(m4):
    """4x4 -> (r0..r8, tx, ty, tz): the affine part in one flat tuple."""
    return (m4[0], m4[1], m4[2],
            m4[4], m4[5], m4[6],
            m4[8], m4[9], m4[10],
            m4[3], m4[7], m4[11])


# --------------------------------------------------------------------------
# 3x3
# --------------------------------------------------------------------------
def mul3(a, b):
    return (
        a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
        a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
        a[0] * b[2] + a[1] * b[5] + a[2] * b[8],

        a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
        a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
        a[3] * b[2] + a[4] * b[5] + a[5] * b[8],

        a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
        a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
        a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
    )


def mul3_vec(m, v):
    x, y, z = v
    return (m[0] * x + m[1] * y + m[2] * z,
            m[3] * x + m[4] * y + m[5] * z,
            m[6] * x + m[7] * y + m[8] * z)


def transpose3(m):
    return (m[0], m[3], m[6],
            m[1], m[4], m[7],
            m[2], m[5], m[8])


def inv3(m):
    det = (m[0] * (m[4] * m[8] - m[5] * m[7])
           - m[1] * (m[3] * m[8] - m[5] * m[6])
           + m[2] * (m[3] * m[7] - m[4] * m[6]))
    if abs(det) < 1e-12:
        return IDENTITY3
    d = 1.0 / det
    return (
        (m[4] * m[8] - m[5] * m[7]) * d,
        (m[2] * m[7] - m[1] * m[8]) * d,
        (m[1] * m[5] - m[2] * m[4]) * d,
        (m[5] * m[6] - m[3] * m[8]) * d,
        (m[0] * m[8] - m[2] * m[6]) * d,
        (m[2] * m[3] - m[0] * m[5]) * d,
        (m[3] * m[7] - m[4] * m[6]) * d,
        (m[1] * m[6] - m[0] * m[7]) * d,
        (m[0] * m[4] - m[1] * m[3]) * d,
    )


def quat_to_mat3(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n <= 1e-12:
        return IDENTITY3
    x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
            2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
            2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy))


def mat3_to_quat(m):
    """Row-major 3x3 -> quaternion (x, y, z, w), shortest form."""
    tr = m[0] + m[4] + m[8]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[7] - m[5]) / s
        y = (m[2] - m[6]) / s
        z = (m[3] - m[1]) / s
    elif m[0] > m[4] and m[0] > m[8]:
        s = math.sqrt(1.0 + m[0] - m[4] - m[8]) * 2.0
        w = (m[7] - m[5]) / s
        x = 0.25 * s
        y = (m[1] + m[3]) / s
        z = (m[2] + m[6]) / s
    elif m[4] > m[8]:
        s = math.sqrt(1.0 + m[4] - m[0] - m[8]) * 2.0
        w = (m[2] - m[6]) / s
        x = (m[1] + m[3]) / s
        y = 0.25 * s
        z = (m[5] + m[7]) / s
    else:
        s = math.sqrt(1.0 + m[8] - m[0] - m[4]) * 2.0
        w = (m[3] - m[1]) / s
        x = (m[2] + m[6]) / s
        y = (m[5] + m[7]) / s
        z = 0.25 * s
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    return (x, y, z, w)


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + bw * ax + (ay * bz - az * by),
            aw * by + bw * ay + (az * bx - ax * bz),
            aw * bz + bw * az + (ax * by - ay * bx),
            aw * bw - (ax * bx + ay * by + az * bz))


def quat_normalize(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / n, y / n, z / n, w / n)


def quat_conj(q):
    return (-q[0], -q[1], -q[2], q[3])


def quat_axis_angle(axis, angle):
    """Quaternion for a rotation of *angle* radians about *axis*."""
    x, y, z = axis
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    half = angle * 0.5
    s = math.sin(half) / n
    return (x * s, y * s, z * s, math.cos(half))


def quat_angle_axis(q):
    """(angle in radians, unit axis) of a quaternion; axis is None at zero."""
    x, y, z, w = quat_normalize(q)
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-9:
        return (0.0, None)
    angle = 2.0 * math.atan2(n, max(-1.0, min(1.0, w)))
    return (angle, (x / n, y / n, z / n))


def swing_twist(q, axis):
    """Split q into swing * twist about a local bone axis.

    The twist is the part of the rotation about the bone's own length, the swing
    is everything that points the bone somewhere else.  Limiting the two
    separately is what keeps a knee from splaying sideways and a shoulder from
    corkscrewing (see theorangeduck.com/page/joint-limits).
    """
    x, y, z, w = quat_normalize(q)
    ax, ay, az = linalg_norm(axis)
    along = x * ax + y * ay + z * az
    twist = quat_normalize((ax * along, ay * along, az * along, w))
    if twist[3] < 0.0:
        twist = (-twist[0], -twist[1], -twist[2], -twist[3])
    swing = quat_normalize(quat_mul(q, quat_conj(twist)))
    if swing[3] < 0.0:
        swing = (-swing[0], -swing[1], -swing[2], -swing[3])
    return swing, twist


def quat_angle_about(q, axis):
    """Signed twist angle (radians) of q about axis."""
    ax, ay, az = linalg_norm(axis)
    x, y, z, w = quat_normalize(q)
    return 2.0 * math.atan2(x * ax + y * ay + z * az, max(-1.0, min(1.0, w)))


def linalg_norm(v):
    n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return (v[0] / n, v[1] / n, v[2] / n)


def axis_angle3(axis, angle):
    x, y, z = axis
    n = math.sqrt(x * x + y * y + z * z)
    if n <= 1e-12 or abs(angle) < 1e-12:
        return IDENTITY3
    x, y, z = x / n, y / n, z / n
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return (t * x * x + c, t * x * y - s * z, t * x * z + s * y,
            t * x * y + s * z, t * y * y + c, t * y * z - s * x,
            t * x * z - s * y, t * y * z + s * x, t * z * z + c)


def rotation_between(a, b):
    """Smallest rotation taking unit-ish vector a onto unit-ish vector b."""
    ax, ay, az = a
    bx, by, bz = b
    na = math.sqrt(ax * ax + ay * ay + az * az)
    nb = math.sqrt(bx * bx + by * by + bz * bz)
    if na < 1e-9 or nb < 1e-9:
        return IDENTITY3
    ax, ay, az = ax / na, ay / na, az / na
    bx, by, bz = bx / nb, by / nb, bz / nb
    dot = max(-1.0, min(1.0, ax * bx + ay * by + az * bz))
    if dot > 0.999999:
        return IDENTITY3
    cx = ay * bz - az * by
    cy = az * bx - ax * bz
    cz = ax * by - ay * bx
    if dot < -0.999999:                      # opposite: any perpendicular axis
        axis = (1.0, 0.0, 0.0) if abs(ax) < 0.9 else (0.0, 1.0, 0.0)
        cross = (ay * axis[2] - az * axis[1],
                 az * axis[0] - ax * axis[2],
                 ax * axis[1] - ay * axis[0])
        return axis_angle3(cross, math.pi)
    return axis_angle3((cx, cy, cz), math.acos(dot))


def euler_xyz_to_mat3(rx, ry, rz):
    """Degrees around X, then Y, then Z. Matches the order the sliders use."""
    rx, ry, rz = math.radians(rx), math.radians(ry), math.radians(rz)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    # Rz @ Ry @ Rx, written out
    return (cy * cz, cz * sx * sy - cx * sz, cx * cz * sy + sx * sz,
            cy * sz, cx * cz + sx * sy * sz, -cz * sx + cx * sy * sz,
            -sy, cy * sx, cx * cy)


def mat3_to_euler_xyz(m):
    """Inverse of euler_xyz_to_mat3, returned in degrees."""
    sy = max(-1.0, min(1.0, -m[6]))
    ry = math.asin(sy)
    if abs(m[6]) < 0.99999:
        rx = math.atan2(m[7], m[8])
        rz = math.atan2(m[3], m[0])
    else:                                     # gimbal lock
        rx = math.atan2(-m[5], m[4])
        rz = 0.0
    return (math.degrees(rx), math.degrees(ry), math.degrees(rz))


# --------------------------------------------------------------------------
# misc helpers
# --------------------------------------------------------------------------
def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def scale(v, s):
    return (v[0] * s, v[1] * s, v[2] * s)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def length(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def normalize(v):
    n = length(v)
    if n < 1e-12:
        return (0.0, 0.0, 0.0)
    return (v[0] / n, v[1] / n, v[2] / n)
