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


# Full-frame 35 mm film: the sensor the lens is measured against.  A frame is
# fitted to its long side, and the other side follows from the aspect ratio.
SENSOR_MM = 36.0
DEFAULT_LENS_MM = 50.0
FRAME_MARGIN = 1.04       # a little air around the figure, like a photo crop


def lens_fov(lens_mm, sensor_mm=SENSOR_MM):
    """Angle a lens of *lens_mm* covers across a sensor of *sensor_mm*.

        FOV = 2 * arctan(d / 2f)

    which is the picture: the sensor half-width over the focal length is the
    tangent of the half-angle, so doubling the lens halves the tangent, and a
    very long lens tends to a flat, orthographic view.
    """
    lens = max(1.0, float(lens_mm))
    sensor = max(1e-6, float(sensor_mm))
    return 2.0 * math.atan(sensor / (2.0 * lens))


def perspective(fovy_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    return (f / aspect, 0.0, 0.0, 0.0,
            0.0, f, 0.0, 0.0,
            0.0, 0.0, (far + near) / (near - far), 2.0 * far * near / (near - far),
            0.0, 0.0, -1.0, 0.0)


class View(object):
    """Orbit camera state; also projects world points to the preview widget.

    The camera is a real lens, not a bare field-of-view number: *lens* is its
    focal length in millimetres, and the angle comes from ``lens_fov``.  The
    orbit distance is then solved so the framed box fills the picture, which
    means changing the lens changes perspective (50 mm looks like a portrait
    lens, 18 mm like a wide angle) instead of just cropping.
    """

    def __init__(self, center, radius, yaw=30.0, pitch=10.0, zoom=1.0,
                 lens=DEFAULT_LENS_MM, aspect=1.0, box=None):
        self.center = tuple(center)
        self.radius = max(1e-3, radius)
        self.yaw = yaw
        self.pitch = max(-89.0, min(89.0, pitch))
        self.zoom = max(0.15, zoom)
        self.aspect = max(1e-3, float(aspect))
        self.lens = max(1.0, float(lens))

        # sensor fit: the long side of the frame is the 36 mm dimension
        long_fov = lens_fov(self.lens, SENSOR_MM)
        half_angle = math.tan(long_fov * 0.5)
        if self.aspect >= 1.0:
            self.fov_x = math.degrees(long_fov)
            self.fov_y = math.degrees(2.0 * math.atan(half_angle / self.aspect))
        else:
            self.fov_y = math.degrees(long_fov)
            self.fov_x = math.degrees(2.0 * math.atan(half_angle * self.aspect))
        self.fov = self.fov_y          # kept for callers that only want an angle

        yr = math.radians(self.yaw)
        pr = math.radians(self.pitch)
        self._dir = (math.cos(pr) * math.sin(yr), math.sin(pr),
                     math.cos(pr) * math.cos(yr))

        # stand far enough back that the figure fits, whatever the lens: a
        # sphere fit would be exact for a sphere, but the figure is a tall box,
        # so solve on its corners and the framing stays put from 12 to 200 mm
        dist = (FRAME_MARGIN * self.radius /
                max(1e-6, math.sin(math.radians(self.fov_y) * 0.5)))
        if box is not None:
            dist = self._fit_box(box, dist, 0.94)
        # zoom dollies the camera in, but never inside the figure's own box
        self.dist = max(dist / max(self.zoom, 0.05), self.radius * 0.25)

        self.eye = (self.center[0] + self.dist * self._dir[0],
                    self.center[1] + self.dist * self._dir[1],
                    self.center[2] + self.dist * self._dir[2])
        self.view = look_at(self.eye, self.center)
        near = max(1e-4, min(self.dist, self.radius) * 0.02)
        far = self.dist + self.radius * 4.0 + near
        self.proj = perspective(self.fov_y, self.aspect, near, far)
        self.clip = linalg.mul4(self.proj, self.view)

    def _fit_box(self, box, start, target):
        """Closest orbit distance at which the whole box fits the frame.

        *target* is how much of a half-frame the widest corner may reach.  Each
        corner's projected offset only shrinks as the camera backs away, so
        "does it fit" is monotone in distance and a bisection finds the exact
        answer without the oscillation a step-by-step solve has on a near, tall
        subject at a wide angle.
        """
        lo, hi = box
        corners = [(x, y, z) for x in (lo[0], hi[0])
                   for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
        half_y = math.tan(math.radians(self.fov_y) * 0.5)
        half_x = half_y * self.aspect

        def worst_at(dist):
            eye = (self.center[0] + dist * self._dir[0],
                   self.center[1] + dist * self._dir[1],
                   self.center[2] + dist * self._dir[2])
            view = look_at(eye, self.center)
            worst = 0.0
            for (x, y, z) in corners:
                vx = view[0] * x + view[1] * y + view[2] * z + view[3]
                vy = view[4] * x + view[5] * y + view[6] * z + view[7]
                depth = -(view[8] * x + view[9] * y + view[10] * z + view[11])
                if depth <= 1e-6:
                    return float("inf")      # corner behind the camera
                worst = max(worst, abs(vx) / (depth * half_x),
                            abs(vy) / (depth * half_y))
            return worst

        near = max(self.radius * 0.05, 1e-6)
        far = max(start * 4.0, near * 1.01)
        best = far
        for _ in range(30):
            mid = (near + far) * 0.5
            if worst_at(mid) <= target:
                best = mid
                far = mid
            else:
                near = mid
            if far - near <= best * 1e-3:
                break
        return best

    def world_per_pixel(self, size):
        """How much world space one preview pixel spans at the orbit centre."""
        return (2.0 * self.dist * math.tan(math.radians(self.fov_y) * 0.5)
                / max(size, 1))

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
