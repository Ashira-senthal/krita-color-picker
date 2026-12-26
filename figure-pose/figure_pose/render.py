"""Qt-free render entry point: model + pose + orbit camera -> RGBA image."""
import numpy as np

from .pose import look_at, perspective, rasterize, scene_geometry


def model_bounds(model):
    pos, _, _ = scene_geometry(model, {})
    if len(pos) == 0:
        return np.zeros(3), 1.0
    lo, hi = pos.min(0), pos.max(0)
    return (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2) or 1.0


def render_pose(model, pose, size, yaw=30.0, pitch=10.0, zoom=1.0,
                center=None, radius=None, light_dir=(0.4, 0.6, 1.0)):
    """Returns float RGBA (size, size, 4) in [0,1]. yaw/pitch in degrees."""
    if center is None or radius is None:
        center, radius = model_bounds(model)
    dist = radius * 3.2 / max(zoom, 0.05)
    yr, pr = np.radians(yaw), np.radians(pitch)
    eye = center + dist * np.array([np.cos(pr) * np.sin(yr),
                                    np.sin(pr),
                                    np.cos(pr) * np.cos(yr)])
    view = look_at(eye, center)
    proj = perspective(35.0, 1.0, dist * 0.05, dist * 10)
    pos, nrm, tris = scene_geometry(model, pose)
    if len(pos) == 0:
        return np.zeros((size, size, 4))
    return rasterize(pos, nrm, tris, view, proj, size, light_dir)


def to_premultiplied_bgra8(img):
    """RGBA float -> premultiplied BGRA uint8 (what Krita layer pixel data uses)."""
    a = img[..., 3:4]
    rgb = img[..., :3] * a
    h, w, _ = img.shape
    out = np.empty((h, w, 4), np.uint8)
    out[..., 0] = np.round(rgb[..., 2] * 255)
    out[..., 1] = np.round(rgb[..., 1] * 255)
    out[..., 2] = np.round(rgb[..., 0] * 255)
    out[..., 3] = np.round(a[..., 0] * 255)
    return out
