"""
Immortal Blades Tournament - shared stage-production toolkit (v0.00.0.6)

The same 4-step environment pipeline is used by every stage builder:
  1. 3D base geometry      -> mesh helpers below (ellipsoid / tube / rock / lathe / petal / grid ...) rendered through
                              the C++ OpenMP renderer (engine3d.render_static_meshes) with a two-pass
                              beauty + emissive render (render_layer) so lava seams / lanterns glow physically.
  2. Vector details/fixes  -> `Vec` : resolution independent polygon / polyline / tapered-stroke canvas drawn at 2x
                              super-sampling and saved as an SVG next to the 3D base (cracks, lava falls, bunting ...).
  3. Digital brush painting-> `painterly()` / `accent_strokes()` : REAL brush strokes. Hertzmann-style layered
                              (big -> medium -> fine) stroke paths that follow the structure-tensor flow of the render,
                              every stroke is a multi-bristle polyline with its own colour picked from the underlying
                              image, bristle streaks, dry-brush gaps and an impasto height map that is lit.
  4. Post-production       -> `grade()`, `bloom_add()`, vignettes etc. (in each stage script).

No reference image is read or sampled anywhere in this toolkit.
"""
import math
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

os.environ.setdefault("IBT_NO_REFINE", "1")   # stage materials are authored final (no swatch merge pass)
sys.path.insert(0, os.path.dirname(__file__))
import engine3d as e3d  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCREEN_W, SCREEN_H = 1366, 768
STAGE_W = 2300
SCROLL_RNG = STAGE_W - SCREEN_W
CAM_POS = (0.0, 3.3, 18.0)
CAM_TGT = (0.0, 4.9, -18.0)
FOV = 43.0


def layer_width(par: float) -> int:
    return int(round(SCREEN_W + SCROLL_RNG * par)) + 2


def proj(p, layer_w, cam_pos=CAM_POS, cam_tgt=CAM_TGT, fov=FOV):
    """World point -> (pixel_x, pixel_y) on a layer canvas of the given width (same camera as render_layer)."""
    vp = e3d.mat4_perspective(fov, layer_w / float(SCREEN_H), 0.2, 160.0) @ e3d.mat4_look_at(cam_pos, cam_tgt)
    q = vp @ np.array([p[0], p[1], p[2], 1.0], np.float32)
    return float((q[0] / q[3] * 0.5 + 0.5) * layer_w), float((0.5 - q[1] / q[3] * 0.5) * SCREEN_H)


# ============================================================================ noise / textures
def fbm(h, w, octaves=5, seed=1, base=None, tile=True):
    rng = np.random.default_rng(seed)
    base = base or max(h, w) / 6.0
    acc = np.zeros((h, w), np.float32)
    amp = 1.0
    for o in range(octaves):
        n = rng.standard_normal((h, w)).astype(np.float32)
        n = ndi.gaussian_filter(n, max(0.6, base / (2 ** o)), mode="wrap" if tile else "reflect")
        acc += amp * n / (n.std() + 1e-6)
        amp *= 0.55
    acc -= acc.min()
    return acc / max(1e-6, acc.max())


def to_img(a, mode="RGB"):
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), mode)


def normal_from_height(hf, strength=3.0):
    return e3d.height_to_normal_map(hf.astype(np.float32), strength)


# ============================================================================ mesh helpers
# every helper returns (positions, uvs, tris, ao)
def mk(mesh, mat, vcol=None):
    v, u, t, a = mesh
    return (v, u, t, mat, vcol, a)


def _ao_by_height(v, y0, y1, lo=0.55, hi=1.0):
    return (lo + (hi - lo) * np.clip((v[:, 1] - y0) / max(1e-5, y1 - y0), 0, 1)).astype(np.float32)


def ellipsoid(c, r, n_u=22, n_v=14, deform=None, uv_scale=1.0, ao=(0.6, 1.0)):
    v, u, t = e3d.build_uv_sphere(c, r[0], r[1], r[2], n_u, n_v, deform)
    return v, (u * uv_scale).astype(np.float32), t, _ao_by_height(v, c[1] - r[1], c[1] + r[1], *ao)


def box(cx, cy, cz, sx, sy, sz, uv_scale=0.35, ao_bot=0.65, ao_top=1.0):
    from build_stage_v3 import _box_mesh
    return _box_mesh(cx, cy, cz, sx, sy, sz, uv_scale, ao_bot, ao_top)


def cyl(cx, y0, y1, cz, r0, r1, n_seg=14, uv_scale=0.5, ao=(0.65, 1.0)):
    from build_stage_v3 import _cyl_mesh
    return _cyl_mesh(cx, y0, y1, cz, r0, r1, n_seg, False, uv_scale, *ao)


def pagoda_roof(cx, y_base, cz, half_w, half_d, height, lift=0.6):
    from build_stage_v3 import build_curved_pagoda_roof
    return build_curved_pagoda_roof(cx, y_base, cz, half_w, half_d, height, eave_lift=lift)


def tube(path, radii, n_seg=10, uv_scale=0.5, ao=(0.6, 1.0), cap=True, profile=None):
    """Smooth tube along a 3D polyline (parallel-transport frames), per-point radius (scalar or array)."""
    P = np.asarray(path, np.float32)
    n = len(P)
    R = np.full(n, float(radii), np.float32) if np.isscalar(radii) else np.asarray(radii, np.float32)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-8
    ref = np.array([0, 1, 0], np.float32) if abs(T[0, 1]) < 0.9 else np.array([1, 0, 0], np.float32)
    nrm = np.cross(T[0], ref)
    nrm /= np.linalg.norm(nrm) + 1e-8
    verts, uvs = [], []
    dist = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    for i in range(n):
        if i:
            nrm = nrm - T[i] * np.dot(nrm, T[i])
            nrm /= np.linalg.norm(nrm) + 1e-8
        bn = np.cross(T[i], nrm)
        for s in range(n_seg + 1):
            th = s / n_seg * 2 * math.pi
            k = 1.0 if profile is None else profile(th, i, n)
            verts.append(P[i] + (nrm * math.cos(th) + bn * math.sin(th)) * R[i] * k)
            uvs.append([s / n_seg * max(1.0, R[i] * 2.2 * uv_scale * 2), dist[i] * uv_scale])
    st = n_seg + 1
    tris = []
    for i in range(n - 1):
        for s in range(n_seg):
            a, b = i * st + s, i * st + s + 1
            c, d = (i + 1) * st + s, (i + 1) * st + s + 1
            tris += [[a, c, b], [b, c, d]]
    if cap:
        for idx, flip in ((0, False), (n - 1, True)):
            ci = len(verts)
            verts.append(P[idx])
            uvs.append([0.5, dist[idx] * uv_scale])
            for s in range(n_seg):
                a, b = idx * st + s, idx * st + s + 1
                tris.append([ci, b, a] if flip else [ci, a, b])
    v = np.array(verts, np.float32)
    return v, np.array(uvs, np.float32), np.array(tris, np.int32), _ao_by_height(v, v[:, 1].min(), v[:, 1].max(), *ao)


def _noise3(seed, n=7):
    rng = np.random.default_rng(seed)
    k = rng.uniform(-2.2, 2.2, (n, 3))
    ph = rng.uniform(0, 6.283, n)
    am = 1.0 / (1.0 + np.arange(n) * 0.55)
    am /= am.sum()
    return lambda x, y, z: float(sum(am[i] * math.sin(k[i, 0] * x + k[i, 1] * y + k[i, 2] * z + ph[i]) for i in range(n)))


def rock(c, size, seed=1, jag=0.3, strata=0.0, n_u=26, n_v=16, uv_scale=0.18, flat_base=True):
    """Craggy basalt/limestone mass: noisy ellipsoid with optional horizontal strata steps and a flat base."""
    nz = _noise3(seed)
    sx, sy, sz = size

    def deform(x, y, z, u, v):
        k = 1.0 + jag * nz(x * 0.9 / max(sx, 1e-3) * 3, y * 0.9 / max(sy, 1e-3) * 3, z * 0.9 / max(sz, 1e-3) * 3)
        yy = y * k
        if strata > 0:
            q = 0.55
            yy = (math.floor(yy / q) + min(1.0, (yy / q) % 1.0 * 1.6)) * q * strata + yy * (1 - strata)
        if flat_base and yy < -sy * 0.55:
            yy = -sy * 0.55 - (yy + sy * 0.55) * 0.05
        return x * k, yy, z * k
    return ellipsoid(c, size, n_u, n_v, deform, uv_scale, ao=(0.45, 1.0))


def spike(base, tip, r, n_seg=7, uv_scale=0.4, bend=0.0, ao=(0.5, 1.0)):
    b, t = np.array(base, np.float32), np.array(tip, np.float32)
    pts = []
    for i in range(7):
        f = i / 6.0
        p = b * (1 - f) + t * f
        p[0] += bend * math.sin(f * math.pi * 0.9) * np.linalg.norm(t - b) * 0.25
        pts.append(p)
    rad = [r * (1 - (i / 6.0)) ** 0.85 + 0.004 for i in range(7)]
    return tube(pts, rad, n_seg, uv_scale, ao)


def lathe(c, profile, n_seg=20, uv_scale=0.5, ao=(0.6, 1.0)):
    """Surface of revolution from [(radius, y)...] around the vertical axis at c=(x,z)."""
    verts, uvs = [], []
    for i, (r, y) in enumerate(profile):
        for s in range(n_seg + 1):
            th = s / n_seg * 2 * math.pi
            verts.append([c[0] + math.cos(th) * r, y, c[1] + math.sin(th) * r])
            uvs.append([s / n_seg * uv_scale * 4, i / max(1, len(profile) - 1) * uv_scale * 4])
    st = n_seg + 1
    tris = []
    for i in range(len(profile) - 1):
        for s in range(n_seg):
            a, b, cc, d = i * st + s, i * st + s + 1, (i + 1) * st + s, (i + 1) * st + s + 1
            tris += [[a, cc, b], [b, cc, d]]
    v = np.array(verts, np.float32)
    return v, np.array(uvs, np.float32), np.array(tris, np.int32), _ao_by_height(v, v[:, 1].min(), v[:, 1].max(), *ao)


def petal(base, length, width, azimuth, open_deg, cup=0.25, curl=0.5, n_s=9, n_t=6, uv_scale=1.0):
    """Lotus petal: curved, cupped ribbon (double sided) opening `open_deg` from vertical."""
    verts, uvs, tris, aos = [], [], [], []
    f_h = np.array([math.cos(azimuth), 0, math.sin(azimuth)], np.float32)
    side = np.array([-math.sin(azimuth), 0, math.cos(azimuth)], np.float32)
    up = np.array([0, 1, 0], np.float32)
    pos = np.array(base, np.float32)
    ang = math.radians(open_deg)
    pts = []
    for i in range(n_s):
        s = i / (n_s - 1)
        a = ang + curl * s
        d = f_h * math.sin(a) + up * math.cos(a)
        pos = pos + d * length / (n_s - 1) if i else pos
        pts.append(pos.copy())
    for i in range(n_s):
        s = i / (n_s - 1)
        w = width * (math.sin(math.pi * min(1.0, s * 0.92 + 0.06)) ** 0.7) * (1 - 0.25 * s)
        for j in range(n_t):
            t = (j / (n_t - 1)) * 2 - 1
            lift = cup * w * t * t
            verts.append(pts[i] + side * t * w + up * lift * 0.9 + f_h * lift * -0.3)
            uvs.append([(t * 0.5 + 0.5) * uv_scale, s * uv_scale])
            aos.append(0.35 + 0.65 * s)
    for i in range(n_s - 1):
        for j in range(n_t - 1):
            a, b = i * n_t + j, i * n_t + j + 1
            c, d = (i + 1) * n_t + j, (i + 1) * n_t + j + 1
            tris += [[a, b, c], [b, d, c]]
    return np.array(verts, np.float32), np.array(uvs, np.float32), np.array(tris, np.int32), np.array(aos, np.float32)


def grid(x0, x1, z0, z1, nx, nz, y_fn=None, uv_scale=0.2, ao_fn=None):
    xs, zs = np.linspace(x0, x1, nx), np.linspace(z0, z1, nz)
    X, Z = np.meshgrid(xs, zs)
    Y = np.zeros_like(X) if y_fn is None else np.vectorize(y_fn)(X, Z)
    v = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
    uv = np.stack([X, Z], -1).reshape(-1, 2).astype(np.float32) * uv_scale
    tris = []
    for iz in range(nz - 1):
        for ix in range(nx - 1):
            a = iz * nx + ix
            tris += [[a, a + 1, a + nx], [a + 1, a + nx + 1, a + nx]]
    ao = np.ones(len(v), np.float32) if ao_fn is None else np.array([ao_fn(p[0], p[2]) for p in v], np.float32)
    return v, uv, np.array(tris, np.int32), ao


def catenary(p0, p1, sag, n=16):
    p0, p1 = np.array(p0, np.float32), np.array(p1, np.float32)
    out = []
    for i in range(n):
        f = i / (n - 1)
        p = p0 * (1 - f) + p1 * f
        p[1] -= sag * 4 * f * (1 - f)
        out.append(p)
    return out


def merge(meshes):
    """Merge same-material render tuples into one (fewer renderer records)."""
    out = {}
    for v, u, t, m, vc, a in meshes:
        out.setdefault(m, []).append((v, u, t, a))
    res = []
    for m, lst in out.items():
        off, V, U, T, A = 0, [], [], [], []
        for v, u, t, a in lst:
            V.append(v); U.append(u); T.append(t + off); A.append(a); off += len(v)
        res.append((np.concatenate(V), np.concatenate(U), np.concatenate(T), m, None, np.concatenate(A)))
    return res


# ============================================================================ render (beauty + emissive pass)
def render_layer(meshes, mats, w, emissive=None, ssaa=2, bloom=((6, 0.55), (20, 0.45)), emi_gain=1.0, **kw):
    """Beauty render + optional emissive pass.  emissive = {mat_name: (Image|None, (r,g,b) multiplier)}."""
    kw.setdefault("cam_pos", CAM_POS)
    kw.setdefault("cam_target", CAM_TGT)
    kw.setdefault("fov_deg", FOV)
    base = e3d.render_static_meshes(meshes, mats, width=w, height=SCREEN_H, ssaa=ssaa, **kw)
    if not emissive:
        return base
    emats = {}
    for n in mats:
        if n in emissive:
            img, col = emissive[n]
            emats[n] = e3d.MaterialSpec(name=n, shader_type=6, albedo_img=img, base_color=(*col, 1.0), outline_weight=0.0)
        else:
            emats[n] = e3d.MaterialSpec(name=n, shader_type=6, base_color=(0, 0, 0, 1.0), outline_weight=0.0)
    ekw = dict(kw)
    ekw["bg_rgba"] = (0, 0, 0, 0)
    emi = e3d.render_static_meshes(meshes, emats, width=w, height=SCREEN_H, ssaa=ssaa, **ekw)
    return bloom_add(base, emi, emi_gain, bloom)


def bloom_add(base, emi, gain=1.0, bloom=((6, 0.5), (20, 0.4))):
    b = np.asarray(base, np.float32)
    e = np.asarray(emi, np.float32)[..., :3] * gain
    ea = np.asarray(emi, np.float32)[..., 3:4] / 255.0
    e = e * ea
    add = e.copy()
    for sg, amt in bloom:
        add += ndi.gaussian_filter(e, (sg, sg, 0)) * amt
    rgb = np.clip(b[..., :3] + add, 0, 255)
    glow_a = np.clip(add.max(axis=-1) / 255.0 * 1.4, 0, 1) * 255.0
    a = np.maximum(b[..., 3], glow_a)
    return Image.fromarray(np.dstack([rgb, a]).astype(np.uint8), "RGBA")


# ============================================================================ STEP 2: vector canvas
class Vec:
    """Resolution-independent vector layer: polygons, polylines, tapered strokes -> SVG + 2x super-sampled raster."""

    def __init__(self, w, h, ss=2):
        self.w, self.h, self.ss, self.ops = w, h, ss, []

    def poly(self, pts, fill):
        self.ops.append(("poly", [tuple(map(float, p)) for p in pts], fill))

    def line(self, pts, color, width):
        self.ops.append(("line", [tuple(map(float, p)) for p in pts], color, float(width)))

    def taper(self, pts, w0, w1, color):
        P = np.asarray(pts, np.float32)
        T = np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-8
        N = np.stack([-T[:, 1], T[:, 0]], 1)
        ws = np.linspace(w0, w1, len(P))[:, None] * 0.5
        left, right = P + N * ws, P - N * ws
        self.poly(np.concatenate([left, right[::-1]]).tolist(), color)

    def render(self):
        s = self.ss
        canvas = Image.new("RGBA", (self.w * s, self.h * s), (0, 0, 0, 0))
        for op in self.ops:
            pts = op[1]
            xs, ys = [p[0] * s for p in pts], [p[1] * s for p in pts]
            pad = (op[3] * s if op[0] == "line" else 0) + 3
            x0, y0 = int(max(0, min(xs) - pad)), int(max(0, min(ys) - pad))
            x1, y1 = int(min(canvas.width, max(xs) + pad)), int(min(canvas.height, max(ys) + pad))
            if x1 <= x0 or y1 <= y0:
                continue
            col = op[2]
            alpha = col[3] if len(col) > 3 else 255
            mask = Image.new("L", (x1 - x0, y1 - y0), 0)
            d = ImageDraw.Draw(mask)
            loc = [(x - x0, y - y0) for x, y in zip(xs, ys)]
            if op[0] == "poly":
                d.polygon(loc, fill=alpha)
            else:
                wd = max(1, int(round(op[3] * s)))
                d.line(loc, fill=alpha, width=wd, joint="curve")
                r = wd / 2.0
                for (px, py) in (loc[0], loc[-1]):
                    d.ellipse([px - r, py - r, px + r, py + r], fill=alpha)
            tile = Image.new("RGBA", mask.size, tuple(col[:3]) + (0,))
            tile.putalpha(mask)
            canvas.alpha_composite(tile, (x0, y0))
        return canvas.resize((self.w, self.h), Image.Resampling.LANCZOS)

    def save_svg(self, path, bg=None):
        def c(col):
            return "#%02x%02x%02x" % tuple(int(v) for v in col[:3]), (col[3] / 255.0 if len(col) > 3 else 1.0)
        out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (self.w, self.h, self.w, self.h)]
        if bg:
            out.append('<rect width="100%%" height="100%%" fill="%s"/>' % bg)
        for op in self.ops:
            pts = " ".join("%.1f,%.1f" % p for p in op[1])
            col, op_a = c(op[2])
            if op[0] == "poly":
                out.append('<polygon points="%s" fill="%s" fill-opacity="%.2f"/>' % (pts, col, op_a))
            else:
                out.append('<polyline points="%s" fill="none" stroke="%s" stroke-opacity="%.2f" stroke-width="%.1f" stroke-linecap="round" stroke-linejoin="round"/>' % (pts, col, op_a, op[3]))
        out.append("</svg>")
        with open(path, "w") as f:
            f.write("\n".join(out))


# ============================================================================ STEP 3: real digital brush painting
class StrokeCanvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.rgb = Image.new("RGB", (w, h))
        self.cov = Image.new("L", (w, h), 0)
        self.hgt = Image.new("L", (w, h), 128)
        self.d_rgb, self.d_cov, self.d_hgt = ImageDraw.Draw(self.rgb), ImageDraw.Draw(self.cov), ImageDraw.Draw(self.hgt)

    def stroke(self, pts, color, width, alpha, rng, dry=0.08):
        """One brush stroke = several bristle polylines with individual tone + dry-brush gaps."""
        P = np.asarray(pts, np.float32)
        if len(P) < 2:
            return
        T = np.gradient(P, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-8
        N = np.stack([-T[:, 1], T[:, 0]], 1)
        nb = max(1, int(width // 2.0))
        lw = max(1, int(round(width / nb * 1.6)))
        for k in range(nb):
            if nb > 2 and rng.random() < dry:
                continue
            off = (k - (nb - 1) / 2.0) * width / nb + rng.uniform(-0.35, 0.35)
            shade = rng.uniform(0.88, 1.10)
            col = tuple(int(min(255, max(0, c * shade))) for c in color)
            q = [tuple(p) for p in (P + N * off).tolist()]
            self.d_rgb.line(q, fill=col, width=lw)
            self.d_cov.line(q, fill=alpha, width=lw)
            self.d_hgt.line(q, fill=int(128 + (shade - 1.0) * 700), width=lw)

    def relief(self, strength=0.5, light=(-0.7, -0.7)):
        hs = ndi.gaussian_filter(np.asarray(self.hgt, np.float32), 0.7)
        gx, gy = ndi.sobel(hs, axis=1), ndi.sobel(hs, axis=0)
        return np.clip((gx * light[0] + gy * light[1]) / 55.0, -0.4, 0.4) * strength


def painterly(im, seed=1, passes=None, strength=0.78, keep=0.5, relief=0.55, flow_sigma=5.0, base_angle=-18.0,
              grain=0.025, tone_jit=0.06, edge_follow=0.85):
    """Hertzmann-style layered brush painting driven by the structure-tensor flow of the render.
    passes: [(brush_width, stroke_length, density)] big -> small."""
    passes = passes or [(15, 46, 1.1), (8, 30, 1.35), (4, 16, 1.5)]
    im = im.convert("RGBA")
    arr = np.asarray(im, np.float32)
    a = arr[..., 3] / 255.0
    h, w = a.shape
    rng = random.Random(seed)
    lum = arr[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)

    def cblur(s):
        num = ndi.gaussian_filter(arr[..., :3] * a[..., None], (s, s, 0))
        den = ndi.gaussian_filter(a, s)[..., None]
        return num / np.maximum(den, 1e-3)

    L = ndi.gaussian_filter(lum, 1.6)
    gx, gy = ndi.sobel(L, axis=1), ndi.sobel(L, axis=0)
    jxx, jyy, jxy = (ndi.gaussian_filter(v, flow_sigma) for v in (gx * gx, gy * gy, gx * gy))
    th = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    coh = np.clip(np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-3), 0, 1) ** 0.6 * edge_follow
    ba = math.radians(base_angle)
    dx = (-np.sin(th)) * coh + math.cos(ba) * (1 - coh)
    dy = (np.cos(th)) * coh + math.sin(ba) * (1 - coh)
    dn = np.sqrt(dx * dx + dy * dy) + 1e-6
    dx, dy = (dx / dn).astype(np.float32), (dy / dn).astype(np.float32)
    sc = StrokeCanvas(w, h)
    for (bw, ln, dens) in passes:
        src = cblur(max(1.0, bw * 0.30))
        cell = max(2.0, bw * 0.95 / math.sqrt(dens))
        gxs = np.arange(0, w, cell)
        gys = np.arange(0, h, cell)
        pts = [(x + rng.uniform(-cell, cell) * 0.5, y + rng.uniform(-cell, cell) * 0.5) for y in gys for x in gxs]
        rng.shuffle(pts)
        step = max(2.0, bw * 0.55)
        nst = max(2, int(ln / step))
        for (x, y) in pts:
            xi, yi = int(x), int(y)
            if not (0 <= xi < w and 0 <= yi < h) or a[yi, xi] < 0.05:
                continue
            path = [(x, y)]
            pdx = pdy = 0.0
            cx, cy = x, y
            for _ in range(nst):
                xi, yi = int(cx), int(cy)
                if not (0 <= xi < w and 0 <= yi < h) or a[yi, xi] < 0.05:
                    break
                ddx, ddy = float(dx[yi, xi]), float(dy[yi, xi])
                if pdx * ddx + pdy * ddy < 0:
                    ddx, ddy = -ddx, -ddy
                if pdx or pdy:
                    ddx, ddy = 0.6 * ddx + 0.4 * pdx, 0.6 * ddy + 0.4 * pdy
                pdx, pdy = ddx, ddy
                cx += ddx * step
                cy += ddy * step
                path.append((cx, cy))
            if len(path) < 2:
                continue
            mx, my = path[len(path) // 2]
            mxi, myi = min(w - 1, max(0, int(mx))), min(h - 1, max(0, int(my)))
            col = src[myi, mxi] * (1.0 + rng.uniform(-tone_jit, tone_jit))
            col = col + np.array([rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-3, 3)])
            sc.stroke(path, col, bw * rng.uniform(0.85, 1.15), 255, rng)
    paint = np.asarray(sc.rgb, np.float32)
    cov = np.asarray(sc.cov, np.float32)[..., None] / 255.0
    paint = paint * (1.0 + sc.relief(relief)[..., None])
    wy, wx = np.mgrid[0:h, 0:w].astype(np.float32)
    canvas = 1.0 + grain * (np.sin(wx * 1.9) * np.sin(wy * 1.7) + 0.6 * np.sin(wx * 0.77 + wy * 0.41))
    out = arr[..., :3] * (1 - strength * cov) + paint * strength * cov
    out = out + keep * (arr[..., :3] - ndi.gaussian_filter(arr[..., :3], (1.6, 1.6, 0)))
    out = out * canvas[..., None]
    res = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    res.putalpha(im.split()[3])
    return res


def accent_strokes(im, mask, color, n=600, width=6, length=36, angle=-20.0, curve=0.35, alpha=0.5, seed=7,
                   jitter=0.4, tone=0.18):
    """Hand-placed style glaze/highlight strokes laid over an image only where `mask` (float 0..1) is strong
    (rim-light on ribs, moon halo, mist wisps, ember glow ...)."""
    rng = random.Random(seed)
    im = im.convert("RGBA")
    h, w = mask.shape
    ys, xs = np.nonzero(mask > 0.25)
    if len(xs) == 0:
        return im
    sc = StrokeCanvas(w, h)
    wts = mask[ys, xs]
    wts = wts / wts.sum()
    idx = np.random.default_rng(seed).choice(len(xs), size=min(n, len(xs) * 2), p=wts)
    for i in idx:
        x, y = float(xs[i]), float(ys[i])
        ang = math.radians(angle + rng.uniform(-jitter, jitter) * 90)
        pts = []
        steps = 7
        for s in range(steps):
            pts.append((x, y))
            ang += curve * rng.uniform(-0.25, 0.25)
            x += math.cos(ang) * length / steps
            y += math.sin(ang) * length / steps
        col = tuple(min(255, max(0, c * (1 + rng.uniform(-tone, tone)))) for c in color)
        sc.stroke(pts, col, width * rng.uniform(0.7, 1.3), int(255 * alpha * rng.uniform(0.6, 1.0)), rng, dry=0.15)
    cov = np.asarray(sc.cov, np.float32)[..., None] / 255.0
    paint = np.asarray(sc.rgb, np.float32) * (1.0 + sc.relief(0.4)[..., None])
    a = np.asarray(im, np.float32)
    out = a[..., :3] * (1 - cov) + paint * cov
    res = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    res.putalpha(im.split()[3])
    return res


# ============================================================================ post-production helpers
def grade(im, lift=(0, 0, 0), gain=(1, 1, 1), sat=1.0, contrast=1.0, gamma=1.0):
    a = np.asarray(im.convert("RGBA"), np.float32)
    rgb = a[..., :3] / 255.0
    lum = (rgb @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    rgb = lum + (rgb - lum) * sat
    rgb = (rgb - 0.5) * contrast + 0.5
    rgb = np.clip(rgb, 0, 1) ** (1.0 / gamma)
    rgb = rgb * np.array(gain, np.float32) + np.array(lift, np.float32)
    out = np.dstack([np.clip(rgb, 0, 1) * 255, a[..., 3]])
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def save_alpha_png(im, path, colors=256):
    """Lean palette PNG with alpha (Floyd-Steinberg quantisation keeps painterly gradients smooth)."""
    q = im.convert("RGBA").quantize(colors=colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
    q.save(path, optimize=True)


def save_opaque_jpg(im, path, q=90):
    im.convert("RGB").save(path, quality=q, optimize=True, subsampling=0)


def export_scene(dev_meshes, obj_path, glb_path, title):
    import trimesh
    scene = trimesh.Scene()
    lines = ["# " + title]
    off = 1
    for i, (pos, uvs, tris, m) in enumerate(dev_meshes):
        scene.add_geometry(trimesh.Trimesh(vertices=pos, faces=tris, process=False), node_name=f"{m}_{i}", geom_name=f"{m}_{i}")
        lines.append(f"o {m}_{i}\nusemtl {m}")
        lines += ["v %.3f %.3f %.3f" % tuple(p) for p in pos]
        lines += ["f %d %d %d" % (t[0] + off, t[1] + off, t[2] + off) for t in tris]
        off += len(pos)
    open(obj_path, "w").write("\n".join(lines) + "\n")
    scene.export(glb_path)
    return off - 1


def as_dev(meshes):
    return [(v, u, t, m) for (v, u, t, m, vc, a) in meshes]
