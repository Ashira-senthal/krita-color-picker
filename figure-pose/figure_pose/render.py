"""Orbit camera + the one call that turns a Rig + pose into a picture."""
import math

from . import linalg
from .raster import rasterize
from .skin import build_geometry


def look_at(eye, target, up=(0.0, 1.0, 0.0)):
    f = linalg.normalize(linalg.sub(target, eye))
    s = linalg.normalize(linalg.cross(f, up))
    u = linalg.cross(s, f)
    return (s[0], s[1], s[2], -linalg.dot(s, eye),
            u[0], u[1], u[2], -linalg.dot(u, eye),
            -f[0], -f[1], -f[2], linalg.dot(f, eye),
            0.0, 0.0, 0.0, 1.0)


def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    return (f / aspect, 0.0, 0.0, 0.0,
            0.0, f, 0.0, 0.0,
            0.0, 0.0, (far + near) / (near - far), 2.0 * far * near / (near - far),
            0.0, 0.0, -1.0, 0.0)


class View(object):
    """Orbit camera state; also projects world points to the preview widget."""

    def __init__(self, center, radius, yaw=30.0, pitch=10.0, zoom=1.0, fov=35.0):
        self.center = tuple(center)
        self.radius = max(1e-3, radius)
        self.yaw = yaw
        self.pitch = max(-89.0, min(89.0, pitch))
        self.zoom = max(0.15, zoom)
        self.fov = fov
        self.dist = self.radius * 3.0 / max(self.zoom, 0.05)
        yr = math.radians(self.yaw)
        pr = math.radians(self.pitch)
        self.eye = (self.center[0] + self.dist * math.cos(pr) * math.sin(yr),
                    self.center[1] + self.dist * math.sin(pr),
                    self.center[2] + self.dist * math.cos(pr) * math.cos(yr))
        self.view = look_at(self.eye, self.center)
        self.proj = perspective(self.fov, 1.0, max(self.dist * 0.02, 1e-4),
                                self.dist * 12.0)
        self.clip = linalg.mul4(self.proj, self.view)

    # ------------------------------------------------------------------
    def project(self, p, size):
        """World point -> (x, y, depth) in the preview, or None if behind us."""
        c = self.clip                     # row-major
        x, y, z = p
        w = c[12] * x + c[13] * y + c[14] * z + c[15]
        if w <= 1e-7:
            return None
        iw = 1.0 / w
        ndcx = (c[0] * x + c[1] * y + c[2] * z + c[3]) * iw
        ndcy = (c[4] * x + c[5] * y + c[6] * z + c[7]) * iw
        ndcz = (c[8] * x + c[9] * y + c[10] * z + c[11]) * iw
        return ((ndcx * 0.5 + 0.5) * (size - 1),
                (1.0 - (ndcy * 0.5 + 0.5)) * (size - 1),
                ndcz)

    def ray_to_plane(self, x, y, size, plane_point, plane_normal=(0.0, 0.0, 1.0)):
        """Screen point -> world point on a plane facing the camera.

        Used when a drag starts so the cursor has a 3D target to chase.
        """
        # build a ray through the pixel in world space via the inverse clip matrix
        inv = linalg.inv4(self.clip)
        ndcx = (x / max(size - 1, 1)) * 2.0 - 1.0
        ndcy = 1.0 - (y / max(size - 1, 1)) * 2.0
        near = _unproject(inv, ndcx, ndcy, -1.0)
        far = _unproject(inv, ndcx, ndcy, 1.0)
        d = linalg.normalize(linalg.sub(far, near))
        denom = linalg.dot(d, plane_normal)
        if abs(denom) < 1e-9:
            return None
        t = linalg.dot(linalg.sub(plane_point, near), plane_normal) / denom
        return linalg.add(near, linalg.scale(d, t))


def _unproject(inv, ndcx, ndcy, ndcz):
    x, y, z, w = (inv[0] * ndcx + inv[1] * ndcy + inv[2] * ndcz + inv[3],
                  inv[4] * ndcx + inv[5] * ndcy + inv[6] * ndcz + inv[7],
                  inv[8] * ndcx + inv[9] * ndcy + inv[10] * ndcz + inv[11],
                  inv[12] * ndcx + inv[13] * ndcy + inv[14] * ndcz + inv[15])
    if abs(w) < 1e-12:
        return (0.0, 0.0, 0.0)
    return (x / w, y / w, z / w)


def render(rig, pose, props, view, size, mode="shaded",
           light=(0.35, 0.55, 0.75), min_area=0.0):
    """Render one frame.

    Returns (bgra_bytes, covered_pixels, screens) where screens maps joint name
    -> (x, y, depth) so the docker can draw grab handles on top.  min_area
    drops triangles smaller than that many pixels: a preview-only trick that
    keeps a dense mesh interactive while dragging.
    """
    positions, normals, tris = build_geometry(rig, pose, props)
    if len(positions) == 0 or len(tris) == 0:
        return bytes(size * size * 4), 0, {}
    buf, covered = rasterize(positions, normals, tris, view.clip, size,
                             view.eye, light=light, mode=mode,
                             min_area=min_area)
    worlds = rig.joint_worlds(pose, props)
    screens = {}
    for name, p in worlds.items():
        s = view.project(p, size)
        if s is not None and -1.0 <= s[2] <= 1.0:
            screens[name] = s
    return bytes(buf), covered, screens
