"""Pure-numpy shading for the sphere / planar preview. No Qt imports here,
so it can be unit-tested outside Krita."""
import numpy as np


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def light_direction(lx, ly):
    """Light position in the preview square, lx/ly in [-1, 1].
    Returns a unit vector pointing from the surface toward the light."""
    lx = float(np.clip(lx, -1, 1))
    ly = float(np.clip(ly, -1, 1))
    return _unit(np.array([lx, ly, 1.0]))


def render_preview(base_rgb, size=256, model="sphere", light_xy=(-0.5, 0.5),
                   intensity=1.0, spread=0.5, gloss=32.0, spec_rgb=(1, 1, 1)):
    """Render a shaded preview. Returns float array (size, size, 3) in [0, 1].

    model:      "sphere" (lit ball) or "planar" (flat disc, facing the viewer).
    intensity:  overall light strength, 0..2.
    spread:     diffuse wrap-around softness, 0 (hard) .. 1 (very soft).
    gloss:      specular exponent; higher = tighter highlight.
    """
    base = np.asarray(base_rgb, dtype=np.float64)
    spec = np.asarray(spec_rgb, dtype=np.float64)

    ys, xs = np.mgrid[0:size, 0:size]
    x = (xs + 0.5) / size * 2.0 - 1.0
    y = -((ys + 0.5) / size * 2.0 - 1.0)
    r2 = x * x + y * y
    mask = r2 <= 1.0

    if model == "planar":
        normals = np.zeros((size, size, 3))
        normals[..., 2] = 1.0
    else:
        z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
        normals = np.stack([x, y, z], axis=-1)

    L = light_direction(*light_xy)
    V = np.array([0.0, 0.0, 1.0])
    H = _unit(L + V)

    ndl = normals @ L
    wrap = float(np.clip(spread, 0.0, 1.0)) * 2.0
    diffuse = np.clip((ndl + wrap) / (1.0 + wrap), 0.0, 1.0)
    ndh = np.clip(normals @ H, 0.0, 1.0)
    specular = ndh ** max(float(gloss), 1.0)

    ambient = 0.08
    k = float(intensity)
    col = (ambient + diffuse[..., None] * k) * base
    col = col + specular[..., None] * spec * k
    col = np.clip(col, 0.0, 1.0) * mask[..., None]
    return col


def to_bgra8(img):
    """Convert a (h, w, 3) float RGB image to uint8 BGRA bytes for QImage.Format_RGB32."""
    h, w, _ = img.shape
    out = np.empty((h, w, 4), dtype=np.uint8)
    rgb8 = (img * 255.0 + 0.5).astype(np.uint8)
    out[..., 0] = rgb8[..., 2]
    out[..., 1] = rgb8[..., 1]
    out[..., 2] = rgb8[..., 0]
    out[..., 3] = 255
    return out
