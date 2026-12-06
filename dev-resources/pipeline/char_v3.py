"""
Immortal Blades Tournament — Studio 3DCG Unified-Topology Anime Characters (v4.0)
Calibrated directly against:
  - concept/face-stylization-template.png (front, 3/4, profile & expression anatomy)
  - concept/characters.zip -> 1.png (Baek Yeon-hwa) & 2.jpg (Yoon Seol-rin)
  - Idolmaster (Xbox 360) / Persona 3-4 / Project Diva F / Koikatsu / Guilty Gear Xrd aesthetics
"""
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))
import engine3d as e3d

_orig_ellipse = ImageDraw.ImageDraw.ellipse


def _safe_ellipse(self, xy, *a, **k):
    x0, y0, x1, y1 = xy
    return _orig_ellipse(self, [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], *a, **k)


ImageDraw.ImageDraw.ellipse = _safe_ellipse


# ============================================================================
# 1. MATH, CURVE, SKINNING & TOPOLOGY UTILITIES
# ============================================================================

def _smoothstep(a: float, b: float, x):
    t = np.clip((x - a) / max(1e-7, b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _catmull_rom(pts: np.ndarray, samples_per_seg: int = 6) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    n = len(pts)
    if n <= 2:
        return pts
    ext = np.vstack([pts[0:1] * 2 - pts[1:2], pts, pts[-1:] * 2 - pts[-2:-1]])
    out = []
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        steps = samples_per_seg if i < n - 2 else samples_per_seg + 1
        for k in range(steps):
            t = k / float(samples_per_seg)
            t2, t3 = t * t, t * t * t
            p = 0.5 * (
                (2 * p1)
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
            )
            out.append(p)
    return np.array(out, dtype=np.float32)


def _single_weights(n: int, bone_idx: int):
    bi = np.zeros((n, 4), dtype=np.int32)
    bw = np.zeros((n, 4), dtype=np.float32)
    bi[:, 0] = bone_idx
    bw[:, 0] = 1.0
    return bi, bw


def _chain_weights_by_param(param: np.ndarray, stops: List[Tuple[float, int]]):
    n = len(param)
    bi = np.zeros((n, 4), dtype=np.int32)
    bw = np.zeros((n, 4), dtype=np.float32)
    stops = sorted(stops, key=lambda s: s[0])
    for i, val in enumerate(param):
        if val <= stops[0][0]:
            bi[i, 0], bw[i, 0] = stops[0][1], 1.0
        elif val >= stops[-1][0]:
            bi[i, 0], bw[i, 0] = stops[-1][1], 1.0
        else:
            for j in range(len(stops) - 1):
                p0, b0 = stops[j]
                p1, b1 = stops[j + 1]
                if p0 <= val <= p1:
                    t = (val - p0) / max(1e-6, p1 - p0)
                    t = t * t * (3.0 - 2.0 * t)
                    bi[i, 0], bw[i, 0] = b0, 1.0 - t
                    bi[i, 1], bw[i, 1] = b1, t
                    break
    return bi, bw


def _bone_weights_along_segments(pos: np.ndarray, skel: e3d.Skeleton, bone_names: List[str], sigma: float = 0.055):
    n = len(pos)
    segs, bidxs = [], []
    for bn in bone_names:
        bidx = skel.name_to_idx[bn]
        b = skel.bones[bidx]
        segs.append((np.array(b.head, dtype=np.float32), np.array(b.tail, dtype=np.float32)))
        bidxs.append(bidx)

    dists = np.zeros((n, len(segs)), dtype=np.float32)
    for si, (a, b) in enumerate(segs):
        ab = b - a
        ab2 = float(np.dot(ab, ab)) + 1e-8
        t = np.clip(np.sum((pos - a[None, :]) * ab[None, :], axis=1) / ab2, 0.0, 1.0)
        proj = a[None, :] + t[:, None] * ab[None, :]
        dists[:, si] = np.linalg.norm(pos - proj, axis=1)

    w_raw = np.exp(-((dists / sigma) ** 2))
    order = np.argsort(-w_raw, axis=1)[:, :min(4, len(segs))]
    bi = np.zeros((n, 4), dtype=np.int32)
    bw = np.zeros((n, 4), dtype=np.float32)
    for k in range(order.shape[1]):
        idx_k = order[:, k]
        bi[:, k] = np.array(bidxs, dtype=np.int32)[idx_k]
        bw[:, k] = w_raw[np.arange(n), idx_k]
    s = np.sum(bw, axis=1, keepdims=True)
    bw = np.where(s > 1e-8, bw / np.maximum(s, 1e-8), np.array([[1, 0, 0, 0]], dtype=np.float32))
    return bi, bw


def _build_grid_mesh(verts_grid: np.ndarray, uvs_grid: np.ndarray,
                     cap_bottom: bool = False, cap_top: bool = False, flip_winding: bool = False):
    R, C, _ = verts_grid.shape
    verts = verts_grid.reshape(-1, 3).astype(np.float32)
    uvs = uvs_grid.reshape(-1, 2).astype(np.float32)
    tris = []
    c_end = C - 1
    for r in range(R - 1):
        for c in range(c_end):
            a = r * C + c
            b = r * C + (c + 1)
            d = (r + 1) * C + c
            e = (r + 1) * C + (c + 1)
            if flip_winding:
                tris.append([a, b, d])
                tris.append([b, e, d])
            else:
                tris.append([a, d, b])
                tris.append([b, d, e])

    if cap_bottom:
        cpos = verts_grid[0, :C - 1].mean(axis=0)
        cuv = uvs_grid[0, :C - 1].mean(axis=0)
        ci = len(verts)
        verts = np.vstack([verts, cpos[None, :]])
        uvs = np.vstack([uvs, cuv[None, :]])
        for c in range(c_end):
            tris.append([ci, c + 1, c] if flip_winding else [ci, c, c + 1])

    if cap_top:
        cpos = verts_grid[-1, :C - 1].mean(axis=0)
        cuv = uvs_grid[-1, :C - 1].mean(axis=0)
        ci = len(verts)
        verts = np.vstack([verts, cpos[None, :]])
        uvs = np.vstack([uvs, cuv[None, :]])
        base = (R - 1) * C
        for c in range(c_end):
            tris.append([ci, base + c, base + c + 1] if flip_winding else [ci, base + c + 1, base + c])

    return verts.astype(np.float32), uvs.astype(np.float32), np.array(tris, dtype=np.int32)


def _compute_ao_gradient(pos: np.ndarray, y_lo: float, y_hi: float, lo_val: float = 0.82, hi_val: float = 1.0) -> np.ndarray:
    t = np.clip((pos[:, 1] - y_lo) / max(1e-5, y_hi - y_lo), 0.0, 1.0)
    return (lo_val + (hi_val - lo_val) * t).astype(np.float32)


def _build_sculpted_ribbon_bow(
    skel: e3d.Skeleton,
    prefix: str,
    center: Tuple[float, float, float],
    bone_name: str,
    mat_name: str,
    scale: float = 1.0,
    facing: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    tail_len: float = 0.075,
    sim_role: str = "",
) -> List[e3d.MeshPart]:
    """True 3D sculpted anime satin ribbon bow (knot + twin pinched butterfly loops + curved tails)."""
    b_idx = skel.name_to_idx[bone_name]
    c0 = np.asarray(center, dtype=np.float32)
    fwd = np.asarray(facing, dtype=np.float32)
    fwd /= (np.linalg.norm(fwd) + 1e-8)
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(up_ref, fwd)
    if np.linalg.norm(right) < 1e-4:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right /= (np.linalg.norm(right) + 1e-8)
    up = np.cross(fwd, right)
    up /= (np.linalg.norm(up) + 1e-8)

    parts = []
    kv, ku, kt = e3d.build_uv_sphere(tuple(c0), 0.0095 * scale, 0.0085 * scale, 0.0080 * scale, 12, 10)
    kbi, kbw = _single_weights(len(kv), b_idx)
    parts.append(e3d.MeshPart(f"{prefix}_knot", kv, ku, kt, mat_name, kbi, kbw, ao=np.full((len(kv),), 0.88, np.float32)))

    for s, sname in ((-1.0, "r"), (1.0, "l")):
        n_r, n_c = 12, 10
        gp = np.zeros((n_r, n_c + 1, 3), dtype=np.float32)
        gu = np.zeros((n_r, n_c + 1, 2), dtype=np.float32)
        for ri in range(n_r):
            t = ri / float(n_r - 1)
            ang = t * math.pi
            out_d = math.sin(ang) * 0.036 * scale
            y_d = (math.sin(ang) * 0.006 + (0.5 - t) * 0.008) * scale
            z_d = (math.sin(ang * 2.0) * 0.006 + (1.0 - math.cos(ang)) * 0.003) * scale
            ribbon_h = (0.0055 + 0.0145 * (math.sin(ang) ** 0.72)) * scale
            ribbon_t = (0.0024 + 0.0038 * math.sin(ang)) * scale
            pt_c = c0 + right * (s * out_d) + up * y_d + fwd * z_d
            for ci in range(n_c + 1):
                u = ci / float(n_c)
                th = u * 2.0 * math.pi
                gp[ri, ci] = pt_c + up * (math.sin(th) * ribbon_h) + fwd * (math.cos(th) * ribbon_t)
                gu[ri, ci] = [u, t]
        lv, lu, lt = _build_grid_mesh(gp, gu, cap_bottom=True, cap_top=True)
        lbi, lbw = _single_weights(len(lv), b_idx)
        parts.append(e3d.MeshPart(f"{prefix}_loop_{sname}", lv, lu, lt, mat_name, lbi, lbw,
                                  ao=np.full((len(lv),), 0.94, np.float32)))

    if tail_len > 1e-4:
        for ti, (sx, flare, depth_z, lmult) in enumerate([(-0.34, -0.022, 0.012, 1.00), (0.34, 0.024, 0.016, 0.86)]):
            L = tail_len * lmult
            pts = [
                c0 + right * (sx * 0.008 * scale) - up * (0.004 * scale) + fwd * (0.003 * scale),
                c0 + right * (flare * 0.55 * scale) - up * (L * 0.42) + fwd * (depth_z * 0.7 * scale),
                c0 + right * (flare * 0.92 * scale) - up * (L * 0.78) + fwd * (depth_z * scale),
                c0 + right * (flare * 1.15 * scale) - up * L + fwd * (depth_z * 1.15 * scale),
            ]
            w0 = 0.0085 * scale
            tv, tu, ttr = e3d.build_ribbon_strand(
                [tuple(p) for p in pts], [w0 * 0.85, w0 * 1.25, w0 * 1.35, w0 * 0.55],
                normal_dir=tuple(fwd), n_cross=5,
            )
            tbi, tbw = _single_weights(len(tv), b_idx)
            parts.append(e3d.MeshPart(f"{prefix}_tail_{ti}", tv, tu, ttr, mat_name, tbi, tbw,
                                      ao=np.full((len(tv),), 0.95, np.float32), sim_role=sim_role))
    return parts


# ============================================================================
# 2. CONFORMAL 1:1 ANIME HEAD TOPOLOGY & PIXIV FACE PAINTER
# ============================================================================

FACE_Y_MIN = 1.415
FACE_Y_MAX = 1.675
FACE_SPAN_Y = FACE_Y_MAX - FACE_Y_MIN  # 0.260 m
FACE_R_EFF = 0.118                     # Conformal projection radius (du/dx == dv/dy!)
FACE_ANG_LINEAR = math.radians(58.0)   # Exact 1:1 ratio across front & 3/4 face


def _face_xy_to_uv(x: float, y: float, z: float) -> Tuple[float, float]:
    ang = math.atan2(x, max(0.015, z + 0.028))
    if abs(ang) <= FACE_ANG_LINEAR:
        u = 0.5 + (ang * FACE_R_EFF) / FACE_SPAN_Y
    else:
        sign = 1.0 if ang >= 0 else -1.0
        u_edge = (FACE_ANG_LINEAR * FACE_R_EFF) / FACE_SPAN_Y
        rem = (abs(ang) - FACE_ANG_LINEAR) / max(1e-5, math.pi - FACE_ANG_LINEAR)
        u = 0.5 + sign * (u_edge + rem * (0.496 - u_edge))
    v = (y - FACE_Y_MIN) / FACE_SPAN_Y
    return float(np.clip(u, 0.002, 0.998)), float(np.clip(v, 0.002, 0.998))


def _uv_to_px(u: float, v: float, W: int) -> Tuple[float, float]:
    return (u * W, (1.0 - v) * W)


def _face_world_to_px(x: float, y: float, z_approx: float, W: int) -> Tuple[float, float]:
    u, v = _face_xy_to_uv(x, y, z_approx)
    return _uv_to_px(u, v, W)


EXPRESSIONS = {
    #           eye_open lid_drop brow_tilt brow_y  mouth     eye_mode  blush_str
    "neutral": (0.94,    0.09,    0.000,    0.000, "poised",  "open",   0.58),
    "attack":  (0.94,    0.08,   -0.012,   -0.004, "shout",   "open",   0.52),
    "hurt":    (0.00,    0.00,    0.012,    0.004, "grimace", "wince",  0.92),
    "victory": (0.86,    0.16,   -0.003,    0.003, "smile",   "open",   0.78),
    "smirk":   (0.92,    0.10,   -0.005,    0.001, "smirk",   "open",   0.64),
    "fierce":  (0.92,    0.14,   -0.014,   -0.004, "grin",    "open",   0.56),
    "blink":   (0.00,    0.00,    0.000,   -0.001, "poised",  "blink",  0.58),
}


def paint_pixiv_face(
    skin: Tuple[int, int, int],
    iris_dark: Tuple[int, int, int],
    iris_main: Tuple[int, int, int],
    iris_glow: Tuple[int, int, int],
    brow_rgb: Tuple[int, int, int],
    lip_rgb: Tuple[int, int, int],
    lash_rgb: Tuple[int, int, int] = (24, 10, 18),
    blush_rgb: Tuple[int, int, int] = (244, 126, 134),
    eye_style: str = "baek",
    expression: str = "neutral",
    size: int = 1024,
) -> Tuple[Image.Image, Image.Image]:
    """2048->1024 Pixiv/Danbooru anime face painter calibrated 1:1 to face-stylization-template.png."""
    eye_open, lid_drop, brow_tilt, brow_y, mouth_kind, eye_mode, blush_str = EXPRESSIONS[expression]
    W = size * 2
    img = Image.new("RGBA", (W, W), (*skin, 255))

    ilm_r = Image.new("L", (W, W), 0)
    ilm_g = Image.new("L", (W, W), 132)
    ilm_b = Image.new("L", (W, W), 0)

    def P(x, y, z=0.090):
        return _face_world_to_px(x, y, z, W)

    px_m = W / FACE_SPAN_Y

    # 1. Warm forehead bang cast-shadow + chin shadow + ILM shadow bias
    grad_layer = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad_layer)
    dg_ilm = ImageDraw.Draw(ilm_g)

    bang_sh = (int(skin[0] * 0.87), int(skin[1] * 0.74), int(skin[2] * 0.76), 115)
    x0, y0 = P(-0.098, 1.668, 0.055)
    x1, y1 = P(0.098, 1.548, 0.090)
    gd.rectangle([x0, y0, x1, y1], fill=bang_sh)
    dg_ilm.rectangle([x0, y0, x1, y1], fill=94)

    for k in range(-5, 6):
        bx, by = P(k * 0.0145, 1.550, 0.090)
        tip_len = (0.014 + 0.008 * ((k * 5 + 3) % 3)) * px_m
        hw = 0.0080 * px_m
        gd.polygon([(bx - hw, by), (bx + hw, by), (bx, by + tip_len)], fill=bang_sh)
        dg_ilm.polygon([(bx - hw, by), (bx + hw, by), (bx, by + tip_len)], fill=104)

    cx_b, cy_b = P(0.0, 1.500, 0.092)
    dg_ilm.ellipse([cx_b - 0.044 * px_m, cy_b - 0.048 * px_m, cx_b + 0.044 * px_m, cy_b + 0.048 * px_m], fill=142)

    nx0, ny0 = P(-0.092, 1.434, 0.055)
    nx1, ny1 = P(0.092, 1.415, 0.055)
    gd.rectangle([nx0, ny0, nx1, ny1], fill=(int(skin[0] * 0.84), int(skin[1] * 0.70), int(skin[2] * 0.73), 125))
    dg_ilm.rectangle([nx0, ny0, nx1, ny1], fill=82)

    grad_layer = grad_layer.filter(ImageFilter.GaussianBlur(radius=0.0046 * px_m))
    ilm_g = ilm_g.filter(ImageFilter.GaussianBlur(radius=0.0055 * px_m))
    img = Image.alpha_composite(img, grad_layer)

    # 2. Airbrushed coral-peach cheek blush + delicate template hatching
    blush = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    bd = ImageDraw.Draw(blush)
    for s in (-1, 1):
        bx, by = P(s * 0.044, 1.484, 0.082)
        rx, ry = 0.0235 * px_m, 0.0115 * px_m
        bd.ellipse([bx - rx, by - ry, bx + rx, by + ry], fill=(*blush_rgb, int(88 * blush_str)))
        bd.ellipse([bx - rx * 0.58, by - ry * 0.52, bx + rx * 0.58, by + ry * 0.52],
                   fill=(248, 114, 126, int(52 * blush_str)))
    if expression == "hurt":
        bx, by = P(0.0, 1.485, 0.092)
        bd.ellipse([bx - 0.032 * px_m, by - 0.009 * px_m, bx + 0.032 * px_m, by + 0.009 * px_m],
                   fill=(*blush_rgb, 84))
    blush = blush.filter(ImageFilter.GaussianBlur(radius=0.0072 * px_m))
    img = Image.alpha_composite(img, blush)

    hatch = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hatch)
    hatch_alpha = int(76 * blush_str)
    for s in (-1, 1):
        for k in range(5):
            hx, hy = P(s * (0.036 + 0.0044 * k), 1.485, 0.084)
            dx = 0.0020 * px_m
            dy = 0.0036 * px_m
            hd.line([(hx - dx, hy + dy), (hx + dx, hy - dy)],
                    fill=(232, 96, 112, hatch_alpha), width=max(2, int(0.00072 * px_m)))
    hatch = hatch.filter(ImageFilter.GaussianBlur(radius=0.6))
    img = Image.alpha_composite(img, hatch)

    # 3. Large, Soulful, Expressive Pixiv/Template Anime Eyes (exact face-stylization-template.png ratios!)
    ov = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    dr_ilm = ImageDraw.Draw(ilm_r)
    db_ilm = ImageDraw.Draw(ilm_b)

    # Exact template golden proportions: large wide-spanning luminous eyes sitting LOWER on face (yc=1.511)
    # so lower face (eye -> nose -> mouth -> chin) is compact, youthful, and unmistakably Pixiv anime!
    xi = 0.0138
    xo = 0.0655
    yc = 1.511
    ts = np.linspace(0.0, 1.0, 76)

    # Baek: alluring sharp crimson cat-almond (1.png); Yoon: cool composed noble golden-amber almond (2.jpg)
    eye_h_mult = 0.92 if eye_style == "baek" else 0.84
    outer_lift = 0.0056 if eye_style == "baek" else 0.0044

    for s in (-1, 1):
        xs = s * (xi + ts * (xo - xi))
        zs = 0.089 - 0.018 * (ts ** 1.50)
        tilt = outer_lift + (-brow_tilt * 0.26)
        base_y = yc - 0.0032 + tilt * ts

        open_up = eye_open * (1.0 - lid_drop * 0.42)
        h_up = 0.0222 * eye_h_mult * open_up
        h_lo = 0.0086 * eye_h_mult * max(eye_open, 0.0)
        # Iconic template upper arch: graceful curved inner rise -> long sleek upper crown -> cat-eye outer sweep!
        up_curve = np.sin(np.pi * (ts ** 0.66)) ** 0.50
        if lid_drop > 0.05:
            up_curve = np.minimum(up_curve, 0.84 - 0.14 * lid_drop)
        up_y = base_y + h_up * up_curve
        lo_y = base_y - h_lo * (np.sin(np.pi * (ts ** 0.85)) ** 0.80)

        up_pts = [P(x, y, z) for x, y, z in zip(xs, up_y, zs)]
        lo_pts = [P(x, y, z) for x, y, z in zip(xs, lo_y, zs)]

        if eye_mode == "open":
            eye_poly = up_pts + lo_pts[::-1]
            db_ilm.polygon(eye_poly, fill=255)

            eye_mask = Image.new("L", (W, W), 0)
            ImageDraw.Draw(eye_mask).polygon(eye_poly, fill=255)
            patch = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            pd = ImageDraw.Draw(patch)

            # Pearlescent sclera + soft violet-blue upper-lash cast shadow (authentic Pixiv depth!)
            pd.polygon(eye_poly, fill=(254, 253, 255, 255))
            sh_sclera = up_pts + [(p[0], p[1] + 0.0028 * px_m) for p in up_pts[::-1]]
            pd.polygon(sh_sclera, fill=(214, 210, 232, 92))

            # LARGE LUMINOUS 5-LAYER PIXIV JEWEL IRIS filling full vertical height (resting cleanly on lower rim!)
            icx = s * (xi + 0.48 * (xo - xi))
            icy = yc + 0.0068 * open_up
            irx = 0.0146
            iry = 0.0178
            cxp, cyp = P(icx, icy, 0.084)
            rxp = irx * px_m
            ryp = iry * px_m

            ir_mask = Image.new("L", (W, W), 0)
            ImageDraw.Draw(ir_mask).ellipse([cxp - rxp, cyp - ryp, cxp + rxp, cyp + ryp], fill=255)

            top_y = int(max(0, cyp - ryp - 2))
            bot_y = int(min(W - 1, cyp + ryp + 2))
            ys_arr = np.arange(W, dtype=np.float32)
            tv = np.clip((ys_arr - top_y) / max(1.0, bot_y - top_y), 0.0, 1.0)[:, None]
            t_lo = np.clip(tv / 0.48, 0.0, 1.0)
            t_hi = np.maximum(0.0, (tv - 0.48) / 0.52)
            c_dk = np.array(iris_dark, dtype=np.float32)
            c_mn = np.array(iris_main, dtype=np.float32)
            c_gl = np.array(iris_glow, dtype=np.float32)
            col_ramp = np.where(
                tv < 0.48,
                c_dk + (c_mn - c_dk) * (t_lo ** 0.76),
                c_mn + (c_gl - c_mn) * (t_hi ** 0.88),
            )
            grad_rgb = np.repeat(col_ramp[:, None, :], W, axis=1).astype(np.uint8)
            patch.paste(Image.fromarray(grad_rgb, "RGB").convert("RGBA"), (0, 0), ir_mask)

            # Radiant jewel U-crescent glow + fine radial crystalline iris fibers
            cres = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            cd = ImageDraw.Draw(cres)
            cd.ellipse(
                [cxp - rxp * 0.80, cyp + ryp * 0.14, cxp + rxp * 0.80, cyp + ryp * 0.92],
                fill=(*iris_glow, 240),
            )
            for ai in range(22):
                ang = (ai / 22.0) * 2.0 * math.pi
                x1r = cxp + math.cos(ang) * rxp * 0.32
                y1r = cyp + math.sin(ang) * ryp * 0.32
                x2r = cxp + math.cos(ang) * rxp * 0.88
                y2r = cyp + math.sin(ang) * ryp * 0.88
                spoke_col = (*iris_glow, 108) if math.sin(ang) > -0.1 else (*iris_dark, 95)
                cd.line([(x1r, y1r), (x2r, y2r)], fill=spoke_col, width=max(2, int(0.00080 * px_m)))
            cres = cres.filter(ImageFilter.GaussianBlur(radius=0.0018 * px_m))
            cres_masked = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            cres_masked.paste(cres, (0, 0), ir_mask)
            patch = Image.alpha_composite(patch, cres_masked)
            pd = ImageDraw.Draw(patch)

            # Crisp deep limbal ring
            pd.ellipse(
                [cxp - rxp, cyp - ryp, cxp + rxp, cyp + ryp],
                outline=(*iris_dark, 255),
                width=max(3, int(0.0020 * px_m)),
            )

            # Deep expressive pupil + glowing inner halo
            pr = 0.27 if expression in ("attack", "fierce") else 0.30
            py_off = ryp * 0.02
            pd.ellipse(
                [cxp - rxp * (pr + 0.10), cyp - ryp * (pr * 1.14 + 0.10) + py_off,
                 cxp + rxp * (pr + 0.10), cyp + ryp * (pr * 1.14 + 0.10) + py_off],
                fill=(*iris_dark, 215),
            )
            pd.ellipse(
                [cxp - rxp * pr, cyp - ryp * pr * 1.12 + py_off,
                 cxp + rxp * pr, cyp + ryp * pr * 1.12 + py_off],
                fill=(16, 6, 14, 255),
            )
            # Upper eyelid cast shadow MASKED STRICTLY TO THE IRIS (white sclera stays SPARKLING CLEAN!)
            ir_sh = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            top_sh = up_pts + [(p[0], p[1] + 0.0072 * px_m) for p in up_pts[::-1]]
            ImageDraw.Draw(ir_sh).polygon(top_sh, fill=(*iris_dark, 145))
            ir_sh_masked = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            ir_sh_masked.paste(ir_sh, (0, 0), ir_mask)
            patch = Image.alpha_composite(patch, ir_sh_masked)
            pd = ImageDraw.Draw(patch)

            # Crisp Asymmetric Pixiv Twin+Micro Catchlights (exact template sparkle!)
            hx1, hy1 = cxp - rxp * 0.36, cyp - ryp * 0.24
            pd.ellipse([hx1 - rxp * 0.26, hy1 - ryp * 0.21, hx1 + rxp * 0.26, hy1 + ryp * 0.21], fill=(255, 255, 255, 255))
            hx2, hy2 = cxp + rxp * 0.36, cyp + ryp * 0.36
            pd.ellipse([hx2 - rxp * 0.14, hy2 - ryp * 0.12, hx2 + rxp * 0.14, hy2 + ryp * 0.12], fill=(255, 255, 255, 252))
            hx3, hy3 = cxp + rxp * 0.24, cyp - ryp * 0.36
            pd.ellipse([hx3 - rxp * 0.08, hy3 - ryp * 0.07, hx3 + rxp * 0.08, hy3 + ryp * 0.07], fill=(255, 252, 255, 220))

            ov.paste(patch, (0, 0), eye_mask)

            # SLEEK CALLIGRAPHIC UPPER EYELASH ARCH + CRISP CAT-EYE WING (ZERO spider-leg lines!)
            lash_scale = 1.14 if eye_style == "baek" else 1.00
            thick_arr = np.interp(ts, [0.0, 0.16, 0.56, 0.88, 1.0],
                                  [0.0012, 0.0052, 0.0074, 0.0066, 0.0026]) * lash_scale
            outer_up = [P(x, y + th, z) for x, y, z, th in zip(xs, up_y, zs, thick_arr)]
            flick_pt = P(s * (xo + 0.0105), up_y[-1] + 0.0038 + max(0.0, -brow_tilt) * 0.20, zs[-1] - 0.003)
            lash_poly = up_pts + [flick_pt] + outer_up[::-1]
            d.polygon(lash_poly, fill=(*lash_rgb, 255))
            db_ilm.polygon(lash_poly, fill=255)

            # Subtle warm-crimson/amber eyeliner sheen right inside upper lash (signature Pixiv/1.png touch!)
            liner_pts = [P(x, y + th * 0.42, z) for x, y, z, th in zip(xs[14:-10], up_y[14:-10], zs[14:-10], thick_arr[14:-10])]
            d.line(liner_pts, fill=(*iris_dark, 155), width=max(2, int(0.0011 * px_m)))

            # Sleek tapered outer lower lash rim (bold outer third fading smoothly toward inner corner!)
            lo_outer = [P(x, y, z) for x, y, z in zip(xs[22:-1], lo_y[22:-1], zs[22:-1])]
            d.line(lo_outer, fill=(*lash_rgb, 240), width=max(2, int(0.0017 * px_m)))
            db_ilm.line(lo_outer, fill=245, width=max(2, int(0.0019 * px_m)))

            # Delicate double-eyelid fold line cleanly sweeping above upper lash arch!
            cr_ts = ts[6:-6]
            cr_xs = s * (xi + cr_ts * (xo - xi))
            cr_zs = 0.089 - 0.017 * (cr_ts ** 1.50)
            cr_ys = up_y[6:-6] + 0.0058 + 0.0020 * np.sin(np.pi * cr_ts)
            cr_pts = [P(x, y, z) for x, y, z in zip(cr_xs, cr_ys, cr_zs)]
            crease_col = (int(skin[0] * 0.46), int(skin[1] * 0.28), int(skin[2] * 0.32), 232)
            d.line(cr_pts, fill=crease_col, width=max(2, int(0.00095 * px_m)))
            db_ilm.line(cr_pts, fill=220, width=max(2, int(0.0012 * px_m)))

        elif eye_mode == "blink":
            cl_y = yc - 0.003 + 0.0026 * ts - 0.0055 * np.sin(np.pi * ts)
            cl_pts = [P(x, y, z) for x, y, z in zip(xs, cl_y, zs)]
            thick_c = np.interp(ts, [0, 0.5, 1.0], [0.0014, 0.0050, 0.0022])
            out_c = [P(x, y + th, z) for x, y, z, th in zip(xs, cl_y, zs, thick_c)]
            fl_c = P(s * (xo + 0.0085), cl_y[-1] + 0.0028, zs[-1] - 0.002)
            d.polygon(cl_pts + [fl_c] + out_c[::-1], fill=(*lash_rgb, 255))
            db_ilm.polygon(cl_pts + [fl_c] + out_c[::-1], fill=255)
            cr_pts = [P(x, y + 0.0072, z) for x, y, z in zip(xs[8:-6], cl_y[8:-6], zs[8:-6])]
            d.line(cr_pts, fill=(int(skin[0] * 0.52), int(skin[1] * 0.32), int(skin[2] * 0.36), 190),
                   width=max(2, int(0.0009 * px_m)))

        else:  # wince
            mid_x = s * (xi + 0.36 * (xo - xi))
            p_top = P(s * (xo - 0.002), yc + 0.012, 0.078)
            p_mid = P(mid_x, yc - 0.001, 0.087)
            p_bot = P(s * (xo - 0.002), yc - 0.012, 0.078)
            d.line([p_top, p_mid, p_bot], fill=(*lash_rgb, 255), width=max(3, int(0.0042 * px_m)))
            db_ilm.line([p_top, p_mid, p_bot], fill=255, width=max(3, int(0.0046 * px_m)))

        # Slender Expressive Anime Eyebrows cleanly above double-lid crease
        bt = np.linspace(0.0, 1.0, 32)
        bxs = s * ((xi - 0.002) + bt * (xo - xi + 0.004))
        bzs = 0.090 - 0.017 * (bt ** 1.50)
        bys = (
            yc + 0.0325 + brow_y
            + brow_tilt * (0.5 - bt) * 1.18
            + 0.0046 * np.sin(np.pi * (bt ** 0.70))
        )
        b_thick = np.interp(bt, [0.0, 0.18, 0.65, 1.0], [0.0012, 0.0024, 0.0018, 0.0007])
        b_lo = [P(x, y, z) for x, y, z in zip(bxs, bys, bzs)]
        b_hi = [P(x, y + th, z) for x, y, z, th in zip(bxs, bys, bzs, b_thick)]
        d.polygon(b_lo + b_hi[::-1], fill=(*brow_rgb, 248))
        db_ilm.polygon(b_lo + b_hi[::-1], fill=244)

    # 4. Template-Exact Dainty Anime Nose (soft warm peach-rose triangular side shadow + fine tip ink!)
    nose_soft = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    nd = ImageDraw.Draw(nose_soft)
    n_sh_soft = (int(skin[0] * 0.84), int(skin[1] * 0.64), int(skin[2] * 0.66), 165)
    p_nbridge = P(0.0012, 1.4985, 0.099)
    p_ntip = P(0.0002, 1.4865, 0.105)
    p_nwing = P(0.0056, 1.4860, 0.100)
    p_nbot = P(-0.0008, 1.4840, 0.100)
    nd.polygon([p_nbridge, p_nwing, p_nbot, p_ntip], fill=n_sh_soft)
    nose_soft = nose_soft.filter(ImageFilter.GaussianBlur(radius=0.0014 * px_m))
    ov = Image.alpha_composite(ov, nose_soft)
    d = ImageDraw.Draw(ov)
    n_ink_col = (int(skin[0] * 0.48), int(skin[1] * 0.28), int(skin[2] * 0.32), 205)
    d.line([P(0.0008, 1.4910, 0.103), p_ntip, p_nbot], fill=n_ink_col, width=max(2, int(0.00078 * px_m)))
    db_ilm.line([P(0.0008, 1.4910, 0.103), p_ntip, p_nbot], fill=185, width=max(2, int(0.00095 * px_m)))
    ntx, nty = P(-0.0010, 1.4882, 0.105)
    dr_ilm.ellipse([ntx - 0.0016 * px_m, nty - 0.0022 * px_m, ntx + 0.0016 * px_m, nty + 0.0022 * px_m], fill=175)

    # 5. Expressive Compact Anime Mouth & Glossy Soft Lips (y = 1.464 -> cute short chin!)
    my = 1.464
    lip_line = (int(lip_rgb[0] * 0.42), int(lip_rgb[1] * 0.24), int(lip_rgb[2] * 0.28), 248)

    if mouth_kind in ("poised", "smirk"):
        mt = np.linspace(-1.0, 1.0, 32)
        if mouth_kind == "poised":
            mxs = mt * 0.0138
            mys = my + 0.0014 * (mt ** 2) - 0.0006 * np.exp(-((mt * 3.2) ** 2))
            lp_c = P(0.0, my - 0.0032, 0.092)
            l_rx = 0.0102
        else:
            mxs = mt * 0.0156
            mys = my + 0.0014 * mt + 0.0030 * (mt ** 2) - 0.0005 * np.exp(-((mt * 3.0) ** 2))
            lp_c = P(0.001, my - 0.0030, 0.092)
            l_rx = 0.0110
        m_pts = [P(x, y, 0.091) for x, y in zip(mxs, mys)]
        lip_soft = Image.new("RGBA", (W, W), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lip_soft)
        ld.ellipse([lp_c[0] - l_rx * px_m, lp_c[1] - 0.0032 * px_m, lp_c[0] + l_rx * px_m, lp_c[1] + 0.0032 * px_m],
                   fill=(*lip_rgb, 142))
        ld.ellipse([lp_c[0] - l_rx * 0.8 * px_m, lp_c[1] - 0.0055 * px_m, lp_c[0] + l_rx * 0.8 * px_m, lp_c[1] - 0.0017 * px_m],
                   fill=(*lip_rgb, 88))
        lip_soft = lip_soft.filter(ImageFilter.GaussianBlur(radius=0.0016 * px_m))
        ov = Image.alpha_composite(ov, lip_soft)
        d = ImageDraw.Draw(ov)
        d.line(m_pts[:13], fill=lip_line, width=max(2, int(0.00125 * px_m)))
        d.line(m_pts[18:], fill=lip_line, width=max(2, int(0.00125 * px_m)))
        d.line(m_pts[12:19], fill=(*lip_line[:3], 148), width=max(1, int(0.0008 * px_m)))
        db_ilm.line(m_pts, fill=236, width=max(2, int(0.0014 * px_m)))
        d.ellipse([lp_c[0] - 0.0036 * px_m, lp_c[1] - 0.0009 * px_m, lp_c[0] + 0.0026 * px_m, lp_c[1] + 0.0009 * px_m],
                  fill=(255, 244, 246, 198))
        dr_ilm.ellipse([lp_c[0] - 0.0082 * px_m, lp_c[1] - 0.0024 * px_m, lp_c[0] + 0.0082 * px_m, lp_c[1] + 0.0024 * px_m], fill=222)
        d.line([P(-0.0036, my - 0.0068, 0.090), P(0.0036, my - 0.0068, 0.090)],
               fill=(int(skin[0] * 0.72), int(skin[1] * 0.52), int(skin[2] * 0.56), 142), width=max(2, int(0.0008 * px_m)))

    elif mouth_kind in ("smile", "grin"):
        mt = np.linspace(-1.0, 1.0, 30)
        w_m = 0.0168 if mouth_kind == "smile" else 0.0185
        up_m = [P(t * w_m, my + 0.0024 * (t ** 2) + (0.0014 if mouth_kind == "grin" else 0.0004), 0.091) for t in mt]
        lo_m = [P(t * w_m, my - 0.0068 * (1.0 - t ** 2) + 0.0016 * (t ** 2), 0.091) for t in mt]
        poly = up_m + lo_m[::-1]
        d.polygon(poly, fill=(184, 66, 84, 255))
        teeth_lo = [P(t * w_m * 0.88, my - 0.0020 * (1.0 - t ** 2) + 0.0016 * (t ** 2), 0.091) for t in mt]
        d.polygon(up_m + teeth_lo[::-1], fill=(252, 248, 250, 255))
        d.line(up_m, fill=lip_line, width=max(2, int(0.0014 * px_m)))
        d.line(lo_m[4:-4], fill=(*lip_line[:3], 215), width=max(2, int(0.00105 * px_m)))
        db_ilm.polygon(poly, fill=248)

    elif mouth_kind == "shout":
        mt = np.linspace(-1.0, 1.0, 32)
        w_m = 0.0160
        up_m = [P(t * w_m, my + 0.0044 * (1.0 - t ** 2), 0.091) for t in mt]
        lo_m = [P(t * w_m, my - 0.0118 * (1.0 - 0.88 * t ** 2), 0.091) for t in mt]
        poly = up_m + lo_m[::-1]
        d.polygon(poly, fill=(134, 34, 54, 255))
        t_up = [P(t * w_m * 0.72, my - 0.0044 - 0.0014 * (t ** 2), 0.091) for t in mt]
        t_lo = [P(t * w_m * 0.72, my - 0.0112 * (1.0 - 0.85 * t ** 2), 0.091) for t in mt]
        d.polygon(t_up + t_lo[::-1], fill=(228, 108, 120, 255))
        th_lo = [P(t * w_m * 0.82, my + 0.0014 * (1.0 - t ** 2), 0.091) for t in mt]
        d.polygon(up_m + th_lo[::-1], fill=(252, 248, 250, 255))
        d.line(up_m, fill=lip_line, width=max(2, int(0.0015 * px_m)))
        d.line(lo_m, fill=lip_line, width=max(2, int(0.00125 * px_m)))
        db_ilm.polygon(poly, fill=252)

    else:
        mt = np.linspace(-1.0, 1.0, 30)
        m_pts = [P(t * 0.0150, my - 0.0012 + 0.0022 * math.cos(t * math.pi * 1.5), 0.091) for t in mt]
        d.line(m_pts, fill=lip_line, width=max(2, int(0.0016 * px_m)))
        db_ilm.line(m_pts, fill=242, width=max(2, int(0.0019 * px_m)))

    img = Image.alpha_composite(img, ov)
    ilm = Image.merge("RGB", (ilm_r, ilm_g, ilm_b))
    return (
        img.resize((size, size), Image.Resampling.LANCZOS),
        ilm.resize((size, size), Image.Resampling.LANCZOS),
    )


def build_anime_head_topology(skel: e3d.Skeleton, mat_face: str, mat_skin: str) -> List[e3d.MeshPart]:
    """Bishoujo anime head mesh sculpted to face-stylization-template.png (front, 3/4, profile)."""
    b_hd = skel.name_to_idx["head"]
    b_nk = skel.name_to_idx["neck"]

    n_rings, n_seg = 76, 68
    y_stops = np.array([
        1.435, 1.439, 1.446, 1.456, 1.468, 1.484, 1.500, 1.518, 1.538,
        1.560, 1.584, 1.608, 1.632, 1.650, 1.661, 1.666
    ], dtype=np.float32)
    rx_stops = np.array([
        0.005, 0.019, 0.036, 0.052, 0.066, 0.077, 0.084, 0.087, 0.088,
        0.088, 0.087, 0.085, 0.077, 0.058, 0.034, 0.003
    ], dtype=np.float32)
    zf_stops = np.array([
        0.058, 0.078, 0.087, 0.089, 0.089, 0.090, 0.090, 0.089, 0.089,
        0.090, 0.091, 0.091, 0.084, 0.065, 0.038, 0.000
    ], dtype=np.float32)
    zb_stops = np.array([
        -0.016, -0.024, -0.036, -0.050, -0.064, -0.076, -0.086, -0.094, -0.100,
        -0.104, -0.106, -0.104, -0.094, -0.074, -0.044, -0.004
    ], dtype=np.float32)

    ys = np.linspace(1.435, 1.666, n_rings, dtype=np.float32)
    rxs = np.interp(ys, y_stops, rx_stops)
    zfs = np.interp(ys, y_stops, zf_stops)
    zbs = np.interp(ys, y_stops, zb_stops)

    grid_pos = np.zeros((n_rings, n_seg + 1, 3), dtype=np.float32)
    grid_uv = np.zeros((n_rings, n_seg + 1, 2), dtype=np.float32)
    grid_cn = np.zeros((n_rings, n_seg + 1, 3), dtype=np.float32)

    for ri, y in enumerate(ys):
        rx, zf, zb = float(rxs[ri]), float(zfs[ri]), float(zbs[ri])
        zc = 0.5 * (zf + zb)
        rz = 0.5 * (zf - zb)

        for ci in range(n_seg + 1):
            u_ang = ci / float(n_seg)
            th = (u_ang - 0.5) * 2.0 * math.pi
            st, ct = math.sin(th), math.cos(th)
            front_mask = max(0.0, ct)
            cheek_full = 1.0 + 0.055 * (front_mask ** 1.8) * math.exp(-((y - 1.494) / 0.032) ** 2)
            jaw_taper = 1.0 - 0.09 * max(0.0, -ct) * math.exp(-((y - 1.462) / 0.030) ** 2)

            x = st * rx * cheek_full * jaw_taper
            z = zc + ct * rz

            if ct > 0.08:
                brow_dip = -math.exp(-(((y - 1.526) / 0.011) ** 2)) * 0.0038 * math.exp(-((x / 0.016) ** 2))
                nose_x = math.exp(-((x / 0.0095) ** 2))
                nose_tip = math.exp(-(((y - 1.486) / 0.0074) ** 2)) * 0.0172
                nose_bridge = math.exp(-(((y - 1.502) / 0.0120) ** 2)) * 0.0046
                philtrum = -math.exp(-(((y - 1.474) / 0.0050) ** 2)) * 0.0030 * math.exp(-((x / 0.012) ** 2))
                lip_x = math.exp(-((x / 0.0155) ** 2))
                up_lip = math.exp(-(((y - 1.467) / 0.0035) ** 2)) * 0.0042 * lip_x
                mouth_cleft = -math.exp(-(((y - 1.463) / 0.0025) ** 2)) * 0.0024 * lip_x
                lo_lip = math.exp(-(((y - 1.458) / 0.0038) ** 2)) * 0.0035 * lip_x
                chin_dip = -math.exp(-(((y - 1.448) / 0.0046) ** 2)) * 0.0024 * math.exp(-((x / 0.018) ** 2))
                eye_rec = 0.0
                for s in (-1.0, 1.0):
                    ex = (x - s * 0.036) / 0.022
                    ey = (y - 1.512) / 0.018
                    eye_rec -= 0.0032 * math.exp(-(ex * ex + ey * ey))
                z += (brow_dip + nose_x * (nose_tip + nose_bridge) + philtrum + up_lip + mouth_cleft + lo_lip + chin_dip + eye_rec) * (ct ** 2)

            grid_pos[ri, ci] = [x, y, z]
            grid_uv[ri, ci] = list(_face_xy_to_uv(x, y, z))

            ny_bias = -0.35 if y < 1.442 else 0.0
            en = np.array([x / 0.095, (y - 1.535) / 0.140 + ny_bias, (z + 0.014) / 0.102], dtype=np.float32)
            en /= (np.linalg.norm(en) + 1e-8)
            grid_cn[ri, ci] = en

    verts, uvs, tris = _build_grid_mesh(grid_pos, grid_uv, cap_bottom=True, cap_top=True, flip_winding=True)
    cn_body = grid_cn.reshape(-1, 3)
    custom_n = np.vstack([cn_body, np.array([[0.0, -0.85, 0.52]], np.float32), np.array([[0.0, 1.0, 0.0]], np.float32)])
    geom_n, _ = e3d.compute_normals_and_tangents(verts, uvs, tris)
    front_w = _smoothstep(-0.025, 0.025, verts[:, 2])[:, None]
    final_cn = custom_n * (0.42 + 0.54 * front_w) + geom_n * (0.58 - 0.54 * front_w)
    final_cn /= (np.linalg.norm(final_cn, axis=1, keepdims=True) + 1e-8)

    bi, bw = _chain_weights_by_param(verts[:, 1], [(1.420, b_nk), (1.445, b_hd)])
    ao = np.where(verts[:, 1] < 1.444, 0.84, 1.0).astype(np.float32)

    parts = [e3d.MeshPart("anime_head", verts, uvs, tris, mat_face, bi, bw, ao=ao, custom_normals=final_cn)]

    for side, sname in ((-1.0, "r"), (1.0, "l")):
        ev, eu, et = e3d.build_uv_sphere(
            (side * 0.086, 1.504, -0.014), 0.010, 0.026, 0.017, n_u=16, n_v=14,
            deform_fn=lambda x, y, z, u, v, s=side: (
                x + s * (0.004 * (y / 0.026) - 0.005 * max(0.0, -z / 0.017)),
                y - 0.003 * (z / 0.017),
                z - 0.004 * abs(y / 0.026),
            ),
        )
        ebi, ebw = _single_weights(len(ev), b_hd)
        parts.append(e3d.MeshPart(f"ear_{sname}", ev, eu, et, mat_skin, ebi, ebw, ao=np.full((len(ev),), 0.88, np.float32)))

    return parts


# ============================================================================
# 3. UNIFIED CONTINUOUS FEMALE ANIME BODY TOPOLOGY
# ============================================================================

def build_unified_torso_neck(
    skel: e3d.Skeleton,
    mat_name: str,
    y_lo: float = 0.84,
    y_hi: float = 1.452,
    n_rings: int = 58,
    n_seg: int = 52,
    radial_offset: float = 0.0,
    bust_scale: float = 1.0,
    waist_cinch: float = 1.0,
    front_hem_v: float = 0.0,
    front_cut_v: float = 0.0,
    name: str = "unified_torso",
) -> e3d.MeshPart:
    y_k = np.array([
        0.820, 0.865, 0.910, 0.960, 1.015, 1.060, 1.115, 1.168,
        1.215, 1.258, 1.304, 1.334, 1.356, 1.376, 1.408, 1.442, 1.462
    ], dtype=np.float32)
    rx_k = np.array([
        0.130, 0.145, 0.148, 0.128, 0.097 * waist_cinch, 0.086 * waist_cinch, 0.098, 0.114,
        0.122, 0.128, 0.138, 0.138, 0.098, 0.036, 0.0305, 0.0305, 0.0300
    ], dtype=np.float32)
    rzf_k = np.array([
        0.086, 0.092, 0.092, 0.084, 0.070 * waist_cinch, 0.065 * waist_cinch, 0.072, 0.082,
        0.089, 0.086, 0.074, 0.060, 0.048, 0.034, 0.0310, 0.0310, 0.0300
    ], dtype=np.float32)
    rzb_k = np.array([
        0.096, 0.108, 0.106, 0.090, 0.070 * waist_cinch, 0.064 * waist_cinch, 0.070, 0.078,
        0.084, 0.084, 0.078, 0.066, 0.052, 0.036, 0.0320, 0.0320, 0.0310
    ], dtype=np.float32)
    zc_k = np.array([
        -0.008, -0.010, -0.006, 0.002, 0.008, 0.010, 0.006, 0.002,
        0.000, -0.002, -0.004, -0.006, -0.008, -0.010, -0.011, -0.012, -0.012
    ], dtype=np.float32)

    grid_p = np.zeros((n_rings, n_seg + 1, 3), dtype=np.float32)
    grid_uv = np.zeros((n_rings, n_seg + 1, 2), dtype=np.float32)
    grid_ao = np.ones((n_rings, n_seg + 1), dtype=np.float32)

    for ri in range(n_rings):
        t_v = ri / float(max(1, n_rings - 1))
        for ci in range(n_seg + 1):
            u = ci / float(n_seg)
            th = (u - 0.5) * 2.0 * math.pi
            st, ct = math.sin(th), math.cos(th)

            y_bot = y_lo
            if front_hem_v > 0.0 and ct > 0.0:
                y_bot -= front_hem_v * (ct ** 3.2)
            if front_cut_v > 0.0 and ct > 0.0:
                y_bot += front_cut_v * (ct ** 2.6)
            y = y_bot * (1.0 - t_v) + y_hi * t_v

            rx = float(np.interp(y, y_k, rx_k)) + radial_offset
            rzf = float(np.interp(y, y_k, rzf_k)) + radial_offset
            rzb = float(np.interp(y, y_k, rzb_k)) + radial_offset
            zc = float(np.interp(y, y_k, zc_k))
            rz = rzf if ct >= 0 else rzb

            x = st * rx
            z = zc + ct * rz
            ao_val = 0.90 + 0.10 * t_v

            if ct > 0.05 and 1.14 < y < 1.325 and bust_scale > 0.01:
                by = (y - 1.226) / 0.047
                lobe_l = math.exp(-(((x - 0.056) / 0.048) ** 2 + (by ** 2) * 1.18))
                lobe_r = math.exp(-(((x + 0.056) / 0.048) ** 2 + (by ** 2) * 1.18))
                drop = 1.0 + 0.26 * math.exp(-(((y - 1.202) / 0.024) ** 2))
                bust_push = (lobe_l + lobe_r) * 0.052 * bust_scale * drop * (ct ** 0.72)
                valley = -0.010 * bust_scale * math.exp(-((x / 0.017) ** 2 + ((y - 1.230) / 0.038) ** 2))
                z += bust_push + valley
                under_ao = math.exp(-(((y - 1.178) / 0.018) ** 2)) * (lobe_l + lobe_r) * 0.16 * bust_scale
                cleav_ao = math.exp(-((x / 0.014) ** 2 + ((y - 1.230) / 0.032) ** 2)) * 0.14 * bust_scale
                ao_val -= (under_ao + cleav_ao)

            if ct < -0.1 and 0.82 < y < 0.97:
                gy = (y - 0.900) / 0.050
                gl = math.exp(-(((x - 0.060) / 0.055) ** 2 + gy * gy))
                gr = math.exp(-(((x + 0.060) / 0.055) ** 2 + gy * gy))
                z -= (gl + gr) * 0.024 * ((-ct) ** 0.8)

            if ct > 0.2 and 1.31 < y < 1.36:
                clav = math.exp(-(((y - 1.338) / 0.0085) ** 2)) * math.exp(-(((abs(x) - 0.058) / 0.038) ** 2))
                notch = -math.exp(-((x / 0.014) ** 2 + ((y - 1.342) / 0.010) ** 2)) * 0.0038
                z += clav * 0.0052 + notch
                ao_val -= math.exp(-(((y - 1.331) / 0.007) ** 2)) * math.exp(-(((abs(x) - 0.055) / 0.035) ** 2)) * 0.08

            if 1.395 < y < 1.455:
                chin_sh = math.exp(-(((y - 1.428) / 0.024) ** 2)) * (0.45 + 0.55 * max(0.0, ct))
                ao_val -= chin_sh * 0.28

            grid_p[ri, ci] = [x, y, z]
            grid_uv[ri, ci] = [u, t_v]
            grid_ao[ri, ci] = max(0.62, min(1.0, ao_val))

    verts, uvs, tris = _build_grid_mesh(grid_p, grid_uv, cap_bottom=False, cap_top=False, flip_winding=True)
    b_pel = skel.name_to_idx["pelvis"]
    b_sp = skel.name_to_idx["spine_lower"]
    b_ch = skel.name_to_idx["chest"]
    b_nk = skel.name_to_idx["neck"]
    b_hd = skel.name_to_idx["head"]
    bi, bw = _chain_weights_by_param(
        verts[:, 1],
        [(0.90, b_pel), (1.05, b_sp), (1.22, b_ch), (1.360, b_nk), (1.440, b_hd)],
    )
    ao = grid_ao.reshape(-1).astype(np.float32)
    return e3d.MeshPart(name, verts, uvs, tris, mat_name, bi, bw, ao=ao)


def build_continuous_arm_and_hand(
    skel: e3d.Skeleton,
    side: float,
    mat_upper: str,
    mat_lower: str,
    mat_hand: str,
    glove_split_t: float = 0.55,
    sleeve_puff: bool = False,
    sleeve_full: bool = False,
    upper_fishnet_end_t: float = 0.0,
    grip_weapon: bool = False,
    white_cuff: bool = False,
) -> List[e3d.MeshPart]:
    sname = "r" if side < 0 else "l"
    b_ch = skel.name_to_idx["chest"]
    b_ua = skel.name_to_idx[f"upper_arm_{sname}"]
    b_fa = skel.name_to_idx[f"forearm_{sname}"]
    b_hd = skel.name_to_idx[f"hand_{sname}"]

    p_root = np.array([side * 0.104, 1.310, -0.005], dtype=np.float32)
    p_sh = np.array(skel.bones[b_ua].head, dtype=np.float32) + np.array([-side * 0.012, 0.002, -0.003], dtype=np.float32)
    p_el = np.array(skel.bones[b_fa].head, dtype=np.float32)
    p_wr = np.array(skel.bones[b_hd].head, dtype=np.float32)
    p_ha = np.array(skel.bones[b_hd].tail, dtype=np.float32)

    ctrl = np.array([
        p_root,
        p_sh,
        p_sh * 0.52 + p_el * 0.48,
        p_el,
        p_el * 0.52 + p_wr * 0.48,
        p_wr,
    ], dtype=np.float32)
    spine = _catmull_rom(ctrl, samples_per_seg=8)
    n_pts = len(spine)
    ts = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)

    t_stops = np.array([0.00, 0.14, 0.28, 0.46, 0.58, 0.74, 0.89, 1.00], dtype=np.float32)
    rad_a = np.array([0.044, 0.038, 0.033, 0.029, 0.026, 0.027, 0.021, 0.0175], dtype=np.float32)
    rad_b = np.array([0.043, 0.036, 0.032, 0.028, 0.025, 0.026, 0.0195, 0.0160], dtype=np.float32)
    if sleeve_full:
        rad_a = np.array([0.047, 0.043, 0.039, 0.035, 0.033, 0.033, 0.030, 0.028], dtype=np.float32)
        rad_b = np.array([0.046, 0.042, 0.038, 0.034, 0.032, 0.032, 0.029, 0.027], dtype=np.float32)

    ra = np.interp(ts, t_stops, rad_a)
    rb = np.interp(ts, t_stops, rad_b)
    split_i = max(2, min(n_pts - 2, int(round(glove_split_t * (n_pts - 1)))))
    n_seg = 28

    tangs = np.zeros_like(spine)
    tangs[0] = spine[1] - spine[0]
    tangs[-1] = spine[-1] - spine[-2]
    tangs[1:-1] = spine[2:] - spine[:-2]
    tangs /= (np.linalg.norm(tangs, axis=1, keepdims=True) + 1e-8)

    ref_f = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    n1 = np.zeros_like(spine)
    n2 = np.zeros_like(spine)
    for i in range(n_pts):
        t = tangs[i]
        u_vec = np.cross(ref_f, t)
        if np.linalg.norm(u_vec) < 1e-4:
            u_vec = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u_vec /= np.linalg.norm(u_vec) + 1e-8
        v_vec = np.cross(t, u_vec)
        v_vec /= np.linalg.norm(v_vec) + 1e-8
        n1[i], n2[i] = u_vec, v_vec

    def make_arm_segment(i0: int, i1: int, mat_n: str, part_name: str, rad_boost: float = 0.0,
                         puff: bool = False, ruched: bool = False, uv_v_scale: float = 1.0):
        nr = i1 - i0 + 1
        gp = np.zeros((nr, n_seg + 1, 3), dtype=np.float32)
        guv = np.zeros((nr, n_seg + 1, 2), dtype=np.float32)
        for ri in range(nr):
            gi = i0 + ri
            lt = ri / max(1.0, nr - 1.0)
            p = spine[gi]
            a_r = float(ra[gi]) + rad_boost
            b_r = float(rb[gi]) + rad_boost
            if puff:
                puff_env = (math.sin(math.pi * lt) ** 0.92) * (0.25 + 0.75 * math.sin(math.pi * lt))
                cuff_flare = 0.0045 * math.exp(-(((lt - 0.96) / 0.06) ** 2))
                a_r += 0.025 * puff_env + cuff_flare
                b_r += 0.025 * puff_env + cuff_flare
            elif ruched:
                gather = 0.0022 * math.sin(lt * 7.0 * math.pi) * (1.0 - 0.55 * lt)
                a_r += gather
                b_r += gather
            for ci in range(n_seg + 1):
                u = ci / float(n_seg)
                th = u * 2.0 * math.pi
                ruff = (1.0 + 0.062 * math.sin(th * 10.0) * math.sin(math.pi * lt)) if puff else 1.0
                off = (n1[gi] * math.cos(th) * a_r + n2[gi] * math.sin(th) * b_r) * ruff
                gp[ri, ci] = p + off
                guv[ri, ci] = [u, ts[gi] * uv_v_scale]
        v, u, tr = _build_grid_mesh(gp, guv, cap_bottom=(i0 == 0 and not puff), cap_top=(i1 == n_pts - 1))
        bi, bw = _bone_weights_along_segments(
            v, skel, ["chest", f"shoulder_{sname}", f"upper_arm_{sname}", f"forearm_{sname}", f"hand_{sname}"],
            sigma=0.056,
        )
        x_abs = np.abs(v[:, 0])
        root_blend = np.clip((0.145 - x_abs) / 0.042, 0.0, 1.0)
        for vi in np.where(root_blend > 0.05)[0]:
            t_c = float(root_blend[vi]) * 0.55
            bw[vi] *= (1.0 - t_c)
            if b_ch in bi[vi]:
                k = int(np.where(bi[vi] == b_ch)[0][0])
                bw[vi, k] += t_c
            else:
                bi[vi, 3] = b_ch
                bw[vi, 3] = t_c
            bw[vi] /= (np.sum(bw[vi]) + 1e-8)
        return e3d.MeshPart(part_name, v, u, tr, mat_n, bi, bw, ao=np.full((len(v),), 0.96, dtype=np.float32))

    parts = []
    if mat_upper == mat_lower and not sleeve_puff and upper_fishnet_end_t <= 0.0:
        parts.append(make_arm_segment(0, n_pts - 1, mat_upper, f"arm_{sname}"))
        if white_cuff:
            parts.append(make_arm_segment(n_pts - 4, n_pts - 1, "white_collar", f"shirt_cuff_{sname}", rad_boost=-0.0025))
    else:
        if sleeve_puff:
            parts.append(make_arm_segment(0, split_i, mat_upper, f"arm_upper_{sname}"))
            parts.append(make_arm_segment(split_i, n_pts - 1, mat_lower, f"arm_lower_{sname}", rad_boost=0.0018, ruched=True))
            puff_end = int(round(0.45 * (n_pts - 1)))
            parts.append(make_arm_segment(0, puff_end, "puff_sleeve", f"puff_sleeve_{sname}", rad_boost=0.0045, puff=True))
        elif upper_fishnet_end_t > 0.0:
            fn_i = max(2, int(round(upper_fishnet_end_t * (n_pts - 1))))
            parts.append(make_arm_segment(0, fn_i, "fishnet_skin", f"arm_fishnet_{sname}", rad_boost=0.0010, uv_v_scale=0.55))
            parts.append(make_arm_segment(fn_i, split_i, mat_upper, f"arm_upper_{sname}"))
            parts.append(make_arm_segment(split_i, n_pts - 1, mat_lower, f"arm_lower_{sname}", rad_boost=0.0020, ruched=True))
        else:
            parts.append(make_arm_segment(0, split_i, mat_upper, f"arm_upper_{sname}"))
            parts.append(make_arm_segment(split_i, n_pts - 1, mat_lower, f"arm_lower_{sname}", rad_boost=0.0018))

    # Sculpted Feminine Anime Hand
    h_dir = p_ha - p_wr
    h_len = float(np.linalg.norm(h_dir)) + 1e-6
    h_ax = h_dir / h_len
    h_fwd = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    h_lat = np.cross(h_fwd, h_ax)
    h_lat /= (np.linalg.norm(h_lat) + 1e-8)
    h_pal = np.cross(h_ax, h_lat)
    h_pal /= (np.linalg.norm(h_pal) + 1e-8)
    if np.dot(h_pal, np.array([-side, 0.0, 0.0])) < 0:
        h_pal = -h_pal
    h_lat = np.cross(h_pal, h_ax)
    h_lat /= (np.linalg.norm(h_lat) + 1e-8)
    if h_lat[2] < 0:
        h_lat = -h_lat

    palm_ts = [0.0, 0.18, 0.45, 0.72, 0.92]
    palm_w = [0.0175, 0.022, 0.028, 0.029, 0.025]
    palm_t = [0.0145, 0.0135, 0.0115, 0.010, 0.0075]
    n_pseg = 18
    gp = np.zeros((len(palm_ts), n_pseg + 1, 3), dtype=np.float32)
    guv = np.zeros((len(palm_ts), n_pseg + 1, 2), dtype=np.float32)
    for ri, (pt, pw, pth) in enumerate(zip(palm_ts, palm_w, palm_t)):
        c = p_wr + h_ax * (pt * h_len * 0.65)
        for ci in range(n_pseg + 1):
            u = ci / float(n_pseg)
            th = u * 2.0 * math.pi
            gp[ri, ci] = c + h_lat * (math.cos(th) * pw) + h_pal * (math.sin(th) * pth)
            guv[ri, ci] = [u, pt]
    pv, pu, ptr = _build_grid_mesh(gp, guv, cap_bottom=True, cap_top=True)
    pbi, pbw = _bone_weights_along_segments(pv, skel, [f"forearm_{sname}", f"hand_{sname}"], sigma=0.040)
    parts.append(e3d.MeshPart(f"palm_{sname}", pv, pu, ptr, mat_hand, pbi, pbw, ao=np.full((len(pv),), 0.96, dtype=np.float32)))

    finger_specs = [
        (0.019, 0.056, 0.0056, 1.38 if grip_weapon else 0.36),
        (0.006, 0.062, 0.0058, 1.48 if grip_weapon else 0.42),
        (-0.007, 0.057, 0.0055, 1.54 if grip_weapon else 0.52),
        (-0.018, 0.046, 0.0048, 1.58 if grip_weapon else 0.60),
    ]
    knuckle_base = p_wr + h_ax * (h_len * 0.58)
    for fi, (lat_off, flen, frad, curl) in enumerate(finger_specs):
        f_pts, f_rads = [], []
        for s_i in range(6):
            st = s_i / 5.0
            ang = curl * (st ** 1.25)
            along = flen * (st * math.cos(ang * 0.55))
            inward = flen * (st * math.sin(ang * 0.68)) * 0.62
            f_pts.append(knuckle_base + h_lat * lat_off + h_ax * along + h_pal * inward)
            f_rads.append(frad * (1.0 - 0.46 * st))
        fgp = np.zeros((6, 9, 3), dtype=np.float32)
        fgu = np.zeros((6, 9, 2), dtype=np.float32)
        for ri in range(6):
            tang = f_pts[min(5, ri + 1)] - f_pts[max(0, ri - 1)]
            tang /= (np.linalg.norm(tang) + 1e-8)
            u_f = np.cross(h_lat, tang)
            u_f /= (np.linalg.norm(u_f) + 1e-8)
            v_f = np.cross(tang, u_f)
            for ci in range(9):
                u = ci / 8.0
                th = u * 2.0 * math.pi
                fgp[ri, ci] = f_pts[ri] + (u_f * math.cos(th) + v_f * math.sin(th)) * f_rads[ri]
                fgu[ri, ci] = [u, ri / 5.0]
        fv, fu, ftr = _build_grid_mesh(fgp, fgu, cap_bottom=True, cap_top=True)
        fbi, fbw = _single_weights(len(fv), b_hd)
        parts.append(e3d.MeshPart(f"finger_{sname}_{fi}", fv, fu, ftr, mat_hand, fbi, fbw))

    th_base = p_wr + h_ax * (h_len * 0.24) + h_lat * 0.022 + h_pal * 0.007
    th_pts = [
        th_base,
        th_base + h_ax * 0.017 + h_lat * 0.011 + h_pal * 0.011,
        th_base + h_ax * 0.034 + h_lat * (0.004 if grip_weapon else 0.013) + h_pal * (0.020 if grip_weapon else 0.016),
        th_base + h_ax * 0.046 + h_lat * (-0.004 if grip_weapon else 0.013) + h_pal * (0.027 if grip_weapon else 0.019),
    ]
    th_rads = [0.0076, 0.0068, 0.0058, 0.0040]
    tgp = np.zeros((4, 9, 3), dtype=np.float32)
    tgu = np.zeros((4, 9, 2), dtype=np.float32)
    for ri in range(4):
        tang = th_pts[min(3, ri + 1)] - th_pts[max(0, ri - 1)]
        tang /= (np.linalg.norm(tang) + 1e-8)
        u_f = np.cross(h_ax, tang)
        if np.linalg.norm(u_f) < 1e-4:
            u_f = h_lat
        u_f /= (np.linalg.norm(u_f) + 1e-8)
        v_f = np.cross(tang, u_f)
        for ci in range(9):
            u = ci / 8.0
            th = u * 2.0 * math.pi
            tgp[ri, ci] = th_pts[ri] + (u_f * math.cos(th) + v_f * math.sin(th)) * th_rads[ri]
            tgu[ri, ci] = [u, ri / 3.0]
    tv, tu, ttr = _build_grid_mesh(tgp, tgu, cap_bottom=True, cap_top=True)
    tbi, tbw = _single_weights(len(tv), b_hd)
    parts.append(e3d.MeshPart(f"thumb_{sname}", tv, tu, ttr, mat_hand, tbi, tbw))
    return parts


def build_continuous_leg_and_footwear(
    skel: e3d.Skeleton,
    side: float,
    mat_thigh: str,
    mat_lower_leg: str,
    mat_shoe: str,
    split_y: float = 0.635,
    boot_style: str = "platform_boot",
) -> List[e3d.MeshPart]:
    sname = "r" if side < 0 else "l"
    b_pel = skel.name_to_idx["pelvis"]
    b_th = skel.name_to_idx[f"thigh_{sname}"]
    b_sh = skel.name_to_idx[f"shin_{sname}"]
    b_ft = skel.name_to_idx[f"foot_{sname}"]

    y_stops = np.array([
        0.088, 0.138, 0.210, 0.295, 0.370, 0.440, 0.490, 0.548, 0.625, 0.715, 0.805, 0.880, 0.918
    ], dtype=np.float32)
    cx_stops = side * np.array([
        0.094, 0.095, 0.097, 0.099, 0.100, 0.098, 0.098, 0.099, 0.096, 0.092, 0.086, 0.078, 0.068
    ], dtype=np.float32)
    cz_stops = np.array([
        -0.018, -0.018, -0.020, -0.022, -0.017, -0.005, 0.008, 0.008, 0.005, 0.001, -0.003, -0.005, -0.006
    ], dtype=np.float32)
    rx_stops = np.array([
        0.023, 0.027, 0.036, 0.044, 0.046, 0.041, 0.044, 0.052, 0.062, 0.069, 0.070, 0.067, 0.060
    ], dtype=np.float32)
    rz_stops = np.array([
        0.027, 0.031, 0.040, 0.048, 0.049, 0.044, 0.047, 0.055, 0.064, 0.071, 0.073, 0.071, 0.064
    ], dtype=np.float32)

    def make_leg_section(y0: float, y1: float, mat_n: str, part_name: str, rad_add: float = 0.0,
                         nr: int = 26, n_seg: int = 30, zettai_pinch: bool = False):
        ys = np.linspace(y0, y1, nr, dtype=np.float32)
        cxs = np.interp(ys, y_stops, cx_stops)
        czs = np.interp(ys, y_stops, cz_stops)
        rxs = np.interp(ys, y_stops, rx_stops) + rad_add
        rzs = np.interp(ys, y_stops, rz_stops) + rad_add

        gp = np.zeros((nr, n_seg + 1, 3), dtype=np.float32)
        guv = np.zeros((nr, n_seg + 1, 2), dtype=np.float32)
        for ri, y in enumerate(ys):
            cx, cz, rx, rz = float(cxs[ri]), float(czs[ri]), float(rxs[ri]), float(rzs[ri])
            if zettai_pinch:
                bulge = 0.0028 * math.exp(-(((y - (split_y + 0.016)) / 0.018) ** 2))
                pinch = -0.0018 * math.exp(-(((y - split_y) / 0.008) ** 2))
                rx += bulge + pinch
                rz += bulge + pinch
            v_c = (y - y0) / max(1e-5, y1 - y0)
            for ci in range(n_seg + 1):
                u = ci / float(n_seg)
                th = (u - 0.5) * 2.0 * math.pi
                st, ct = math.sin(th), math.cos(th)
                knee_bump = 0.0046 * max(0.0, ct) * math.exp(-(((y - 0.492) / 0.030) ** 2))
                calf_bump = 0.0072 * max(0.0, -ct) * math.exp(-(((y - 0.342) / 0.062) ** 2))
                outer_calf = 0.0028 * max(0.0, st * side) * math.exp(-(((y - 0.350) / 0.065) ** 2))
                gp[ri, ci] = [cx + st * rx + side * outer_calf, y, cz + ct * rz + knee_bump - calf_bump]
                guv[ri, ci] = [u, v_c]
        v, u, tr = _build_grid_mesh(gp, guv, cap_bottom=(y0 <= 0.095), cap_top=(y1 >= 0.90), flip_winding=True)
        bi, bw = _chain_weights_by_param(
            v[:, 1],
            [(0.095, b_ft), (0.165, b_sh), (0.445, b_sh), (0.535, b_th), (0.845, b_th), (0.915, b_pel)],
        )
        ao = _compute_ao_gradient(v, 0.08, 0.92, 0.86, 1.0)
        return e3d.MeshPart(part_name, v, u, tr, mat_n, bi, bw, ao=ao)

    parts = []
    if boot_style == "platform_boot":
        parts.append(make_leg_section(split_y - 0.012, 0.918, mat_thigh, f"thigh_upper_{sname}", rad_add=0.0, nr=18, zettai_pinch=True))
        parts.append(make_leg_section(0.088, split_y, mat_lower_leg, f"boot_shaft_{sname}", rad_add=0.0036, nr=30))
        parts.append(make_leg_section(split_y - 0.014, split_y + 0.006, mat_lower_leg, f"boot_cuff_{sname}", rad_add=0.0062, nr=6))
    else:
        parts.append(make_leg_section(split_y - 0.005, 0.918, mat_thigh, f"thigh_skin_{sname}", rad_add=0.0, nr=18, zettai_pinch=True))
        parts.append(make_leg_section(0.088, split_y, mat_lower_leg, f"stocking_{sname}", rad_add=0.0014, nr=30))
        parts.append(make_leg_section(split_y - 0.030, split_y + 0.002, "stocking_band", f"stocking_band_{sname}", rad_add=0.0024, nr=6))

    fx = side * 0.094
    n_seg_f = 24
    if boot_style == "platform_boot":
        foot_spine = np.array([
            [fx, 0.130, -0.018], [fx, 0.094, -0.014], [fx, 0.068, 0.006],
            [fx, 0.048, 0.038], [fx, 0.034, 0.074], [fx, 0.028, 0.110], [fx, 0.025, 0.136],
        ], dtype=np.float32)
        f_rx = np.array([0.028, 0.030, 0.033, 0.035, 0.036, 0.031, 0.013], dtype=np.float32)
        f_ry_top = np.array([0.028, 0.028, 0.027, 0.024, 0.022, 0.019, 0.009], dtype=np.float32)
        f_ry_bot = np.array([0.025, 0.026, 0.026, 0.025, 0.032, 0.027, 0.015], dtype=np.float32)
    else:
        foot_spine = np.array([
            [fx, 0.112, -0.018], [fx, 0.080, -0.011], [fx, 0.055, 0.014],
            [fx, 0.037, 0.048], [fx, 0.024, 0.086], [fx, 0.020, 0.118], [fx, 0.018, 0.138],
        ], dtype=np.float32)
        f_rx = np.array([0.026, 0.028, 0.031, 0.033, 0.034, 0.029, 0.013], dtype=np.float32)
        f_ry_top = np.array([0.025, 0.024, 0.022, 0.020, 0.018, 0.015, 0.007], dtype=np.float32)
        f_ry_bot = np.array([0.024, 0.023, 0.020, 0.020, 0.022, 0.019, 0.011], dtype=np.float32)

    nr_f = len(foot_spine)
    fgp = np.zeros((nr_f, n_seg_f + 1, 3), dtype=np.float32)
    fgu = np.zeros((nr_f, n_seg_f + 1, 2), dtype=np.float32)
    for ri in range(nr_f):
        c = foot_spine[ri]
        t_dir = np.array([0.0, -1.0, 0.0], np.float32) if ri == 0 else (
            np.array([0.0, 0.0, 1.0], np.float32) if ri == nr_f - 1 else (foot_spine[ri + 1] - foot_spine[ri - 1])
        )
        t_dir /= (np.linalg.norm(t_dir) + 1e-8)
        u_ax = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        v_ax = np.cross(t_dir, u_ax)
        v_ax /= (np.linalg.norm(v_ax) + 1e-8)
        if v_ax[1] < 0:
            v_ax = -v_ax
        for ci in range(n_seg_f + 1):
            u = ci / float(n_seg_f)
            th = u * 2.0 * math.pi
            ct, st = math.cos(th), math.sin(th)
            ry = float(f_ry_top[ri]) if st >= 0 else float(f_ry_bot[ri])
            pt = c + u_ax * (ct * float(f_rx[ri])) + v_ax * (st * ry)
            if ri >= 4 and pt[1] < 0.002:
                pt[1] = 0.002
            fgp[ri, ci] = pt
            fgu[ri, ci] = [u, ri / float(nr_f - 1)]

    fv, fu, ftr = _build_grid_mesh(fgp, fgu, cap_bottom=True, cap_top=True)
    fbi, fbw = _chain_weights_by_param(fv[:, 1], [(0.082, b_ft), (0.145, b_sh)])
    parts.append(e3d.MeshPart(f"shoe_upper_{sname}", fv, fu, ftr, mat_shoe, fbi, fbw, ao=np.full((len(fv),), 0.92, np.float32)))

    heel_h = 0.080 if boot_style == "platform_boot" else 0.056
    hv, hu, htr = e3d.build_lofted_tube([
        (np.array([fx, 0.000, -0.022], np.float32), 0.018, 0.022, 0.0, 0.0),
        (np.array([fx, heel_h * 0.45, -0.020], np.float32), 0.021, 0.025, 0.5, 0.0),
        (np.array([fx, heel_h, -0.016], np.float32), 0.026, 0.029, 1.0, 0.0),
    ], n_seg=16)
    hbi, hbw = _single_weights(len(hv), b_ft)
    parts.append(e3d.MeshPart(f"shoe_heel_{sname}", hv, hu, htr, mat_shoe, hbi, hbw, ao=np.full((len(hv),), 0.80, np.float32)))

    sole_h = 0.030 if boot_style == "platform_boot" else 0.012
    sv, su, str_ = e3d.build_lofted_tube([
        (np.array([fx, 0.000, 0.084], np.float32), 0.034, 0.052, 0.0, 0.0),
        (np.array([fx, sole_h, 0.084], np.float32), 0.035, 0.054, 1.0, 0.0),
    ], n_seg=18)
    sbi, sbw = _single_weights(len(sv), b_ft)
    parts.append(e3d.MeshPart(f"shoe_sole_{sname}", sv, su, str_, mat_shoe, sbi, sbw, ao=np.full((len(sv),), 0.78, np.float32)))

    if boot_style != "platform_boot":
        str_v, str_u, str_t = e3d.build_ribbon_strand(
            [(fx - 0.032, 0.042, 0.052), (fx, 0.058, 0.058), (fx + 0.032, 0.042, 0.052)],
            [0.010, 0.013, 0.010], normal_dir=(0, 0.8, 0.6), n_cross=4,
        )
        stbi, stbw = _single_weights(len(str_v), b_ft)
        parts.append(e3d.MeshPart(f"loafer_strap_{sname}", str_v, str_u, str_t, mat_shoe, stbi, stbw))

    return parts


# ============================================================================
# 4. STUDIO BROAD-CLUMP LAYERED ANIME HAIR
# ============================================================================

def _build_anime_hair_clump(
    skel: e3d.Skeleton,
    name: str,
    ctrl_pts: List[Tuple[float, float, float]],
    widths: List[float],
    mat_name: str,
    thickness_ratio: float = 0.34,
    normal_hint=(0.0, 0.0, 1.0),
    n_cross: int = 10,
    head_only: bool = True,
    sim_role: str = "",
) -> e3d.MeshPart:
    ctrl = np.asarray(ctrl_pts, dtype=np.float32)
    spine = _catmull_rom(ctrl, samples_per_seg=5)
    n_s = len(spine)
    t_orig = np.linspace(0.0, 1.0, len(widths), dtype=np.float32)
    t_new = np.linspace(0.0, 1.0, n_s, dtype=np.float32)
    ws = np.interp(t_new, t_orig, np.asarray(widths, dtype=np.float32))
    thks = ws * thickness_ratio

    nh = np.asarray(normal_hint, dtype=np.float32)
    nh /= (np.linalg.norm(nh) + 1e-8)

    gp = np.zeros((n_s, n_cross + 1, 3), dtype=np.float32)
    guv = np.zeros((n_s, n_cross + 1, 2), dtype=np.float32)

    for ri in range(n_s):
        tang = spine[1] - spine[0] if ri == 0 else (spine[-1] - spine[-2] if ri == n_s - 1 else spine[ri + 1] - spine[ri - 1])
        tang /= (np.linalg.norm(tang) + 1e-8)
        side = np.cross(nh, tang)
        if np.linalg.norm(side) < 1e-4:
            side = np.cross(np.array([1.0, 0.0, 0.0], np.float32), tang)
        side /= (np.linalg.norm(side) + 1e-8)
        out_n = np.cross(tang, side)
        out_n /= (np.linalg.norm(out_n) + 1e-8)
        if np.dot(out_n, nh) < 0:
            out_n = -out_n
            side = -side

        w, thk = float(ws[ri]), float(thks[ri])
        for ci in range(n_cross + 1):
            u = ci / float(n_cross)
            ang = u * 2.0 * math.pi
            cx = math.cos(ang) * w
            cy = math.sin(ang) * thk + 0.24 * thk * (1.0 - math.cos(ang) ** 2)
            gp[ri, ci] = spine[ri] + side * cx + out_n * cy
            guv[ri, ci] = [u, float(t_new[ri])]

    verts, uvs, tris = _build_grid_mesh(gp, guv, cap_bottom=True, cap_top=True)
    b_hd = skel.name_to_idx["head"]
    if head_only:
        bi, bw = _single_weights(len(verts), b_hd)
    else:
        bi, bw = _chain_weights_by_param(
            verts[:, 1],
            [(0.74, skel.name_to_idx["hair_b3"]), (1.02, skel.name_to_idx["hair_b2"]),
             (1.28, skel.name_to_idx["hair_b1"]), (1.50, b_hd)],
        )
    ao = (0.82 + 0.18 * np.sin(np.clip(uvs[:, 1], 0.0, 1.0) * math.pi * 0.85)).astype(np.float32)
    custom_n = None
    if sim_role == "hair_bang":
        # Transfer smooth continuous spherical-crown normals onto bangs (Project Diva F / Koikatsu trick!)
        # Eliminates plastic corrugated ribs so the Angel-Ring halo sweeps cleanly across ALL bangs!
        geom_n, _ = e3d.compute_normals_and_tangents(verts, uvs, tris)
        dn = np.stack([verts[:, 0] / 0.115, (verts[:, 1] - 1.560) / 0.130, (verts[:, 2] + 0.015) / 0.115], axis=1).astype(np.float32)
        dn /= (np.linalg.norm(dn, axis=1, keepdims=True) + 1e-8)
        tip_w = np.clip(uvs[:, 1], 0.0, 1.0)[:, None]
        # 88% smooth dome normal at crown/halo zone, blending gently to 55% near feathered tips
        blend = 0.56 - 0.24 * (tip_w ** 2.0)
        custom_n = dn * blend + geom_n * (1.0 - blend)
        custom_n /= (np.linalg.norm(custom_n, axis=1, keepdims=True) + 1e-8)
    return e3d.MeshPart(name, verts, uvs, tris, mat_name, bi, bw, ao=ao, custom_normals=custom_n, sim_role=sim_role)


def _build_sealed_hair_dome(skel: e3d.Skeleton, mat_right: str, mat_left: Optional[str] = None) -> List[e3d.MeshPart]:
    b_hd = skel.name_to_idx["head"]
    parts = []
    cy, cz = 1.568, -0.015
    rx_d, ry_d, rzf_d, rzb_d = 0.104, 0.124, 0.110, 0.122

    def build_half(part_name: str, mat_n: str, u_start: float, u_end: float):
        n_v, n_u = 30, 36
        gp = np.zeros((n_v, n_u + 1, 3), dtype=np.float32)
        guv = np.zeros((n_v, n_u + 1, 2), dtype=np.float32)
        for iv in range(n_v):
            v = iv / float(n_v - 1)
            for iu in range(n_u + 1):
                u = u_start + (u_end - u_start) * (iu / float(n_u))
                th = (u - 0.5) * 2.0 * math.pi
                st, ct = math.sin(th), math.cos(th)
                back_f = 0.5 * (1.0 - ct)
                phi_max = math.radians(60.0 + 82.0 * (back_f ** 0.85) + 28.0 * (abs(st) ** 2) * (1.0 - back_f))
                phi = v * phi_max
                sp, cp = math.sin(phi), math.cos(phi)
                rz = rzf_d if ct >= 0 else rzb_d
                gp[iv, iu] = [sp * st * rx_d, cy + cp * ry_d, cz + sp * ct * rz]
                guv[iv, iu] = [u, v * 0.62]
        verts, uvs, tris = _build_grid_mesh(gp, guv, cap_bottom=False, cap_top=False, flip_winding=True)
        bi, bw = _single_weights(len(verts), b_hd)
        return e3d.MeshPart(part_name, verts, uvs, tris, mat_n, bi, bw, ao=np.full((len(verts),), 0.94, np.float32))

    if mat_left is None or mat_left == mat_right:
        parts.append(build_half("hair_dome_full", mat_right, 0.0, 1.0))
    else:
        parts.append(build_half("hair_dome_black", mat_right, 0.0, 0.49))
        parts.append(build_half("hair_dome_crimson", mat_left, 0.49, 1.0))
    return parts


def build_baek_hair_v4(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    parts = _build_sealed_hair_dome(skel, "hair_black", "hair_crimson")

    # Sweeping asymmetrical Gothic bangs sweeping gracefully right-to-left across brow (1.png!)
    bang_specs = [
        (-0.050, -0.084, -0.082, 1.490, 0.076, 0.026, "hair_black"),
        (-0.034, -0.058, -0.038, 1.530, 0.093, 0.026, "hair_black"),
        (-0.016, -0.028, -0.004, 1.526, 0.099, 0.025, "hair_black"),
        ( 0.000, -0.002,  0.022, 1.534, 0.100, 0.023, "hair_crimson"),
        ( 0.016,  0.026,  0.044, 1.532, 0.096, 0.025, "hair_crimson"),
        ( 0.034,  0.054,  0.066, 1.524, 0.088, 0.026, "hair_crimson"),
        ( 0.048,  0.076,  0.082, 1.502, 0.074, 0.025, "hair_crimson"),
        ( 0.058,  0.088,  0.086, 1.472, 0.056, 0.024, "hair_crimson"),
    ]
    for i, (xc, xm, xt, yt, zm, wb, m) in enumerate(bang_specs):
        pts = [
            (xc * 0.34, 1.682, 0.020),
            (xc * 0.78, 1.648, zm - 0.022),
            (xm,        1.594, zm),
            (xt,        yt,    zm - 0.004),
        ]
        parts.append(_build_anime_hair_clump(
            skel, f"baek_bang_{i}", pts, [wb * 0.65, wb * 0.96, wb * 0.84, 0.0018],
            m, thickness_ratio=0.25, normal_hint=(xm * 2.8, 0.2, 1.0), head_only=True, sim_role="hair_bang",
        ))

    for side, m_side in ((-1.0, "hair_black"), (1.0, "hair_crimson")):
        for li, (z_off, flare, y_end, w_base) in enumerate([
            (0.044, 0.044, 1.35, 0.025),
            (0.012, 0.062, 1.27, 0.030),
            (-0.026, 0.076, 1.19, 0.032),
        ]):
            pts = [
                (side * 0.044, 1.652, z_off * 0.4),
                (side * 0.098, 1.592, z_off + 0.010),
                (side * 0.090, 1.482, z_off + 0.014),
                (side * (0.088 + flare * 0.35), (1.45 + y_end) * 0.5, z_off + 0.002),
                (side * (0.125 + flare * 1.15), y_end, z_off - 0.014),
            ]
            parts.append(_build_anime_hair_clump(
                skel, f"baek_side_{int(side)}_{li}", pts,
                [w_base * 0.72, w_base * 1.02, w_base * 0.92, w_base * 0.68, 0.003],
                m_side, thickness_ratio=0.38, normal_hint=(side, 0.1, 0.35),
                head_only=False, sim_role="hair_side",
            ))

    xs_back = np.linspace(-0.102, 0.102, 9)
    for i, bx in enumerate(xs_back):
        m_b = "hair_black" if bx < -0.005 else "hair_crimson"
        z_arch = -0.118 + 0.046 * ((bx / 0.102) ** 2)
        wave = 0.024 * math.sin(i * 1.55)
        y_tip = 1.10 + 0.07 * ((bx / 0.102) ** 2)
        pts = [
            (bx * 0.36, 1.652, -0.036),
            (bx * 0.92, 1.582, z_arch),
            (bx * 1.16 + wave * 0.4, 1.390, z_arch - 0.026),
            (bx * 1.36 + wave, 1.240, z_arch - 0.036),
            (bx * 1.54 + wave * 1.25, y_tip, z_arch - 0.048),
        ]
        parts.append(_build_anime_hair_clump(
            skel, f"baek_back_{i}", pts, [0.026, 0.042, 0.046, 0.036, 0.004],
            m_b, thickness_ratio=0.36, normal_hint=(bx * 2.5, 0.0, -1.0),
            head_only=False, sim_role="hair_back",
        ))

    parts.extend(_build_sculpted_ribbon_bow(
        skel, "neck_bow", (-0.050, 1.342, 0.064), "chest", "crimson_silk",
        scale=0.88, facing=(-0.16, 0.10, 0.98), tail_len=0.085, sim_role="ribbon",
    ))
    return parts


def build_yoon_hair_v4(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    parts = _build_sealed_hair_dome(skel, "hair_jet")

    # Sleek overlapping Hime-cut bangs sitting smoothly right above amber eyes (2.jpg!)
    bang_specs = [
        (-0.056, -0.074, -0.074, 1.528, 0.078, 0.025),
        (-0.038, -0.052, -0.052, 1.538, 0.092, 0.024),
        (-0.020, -0.028, -0.028, 1.540, 0.098, 0.022),
        ( 0.000,  0.000,  0.000, 1.538, 0.100, 0.023),
        ( 0.020,  0.028,  0.028, 1.540, 0.098, 0.022),
        ( 0.038,  0.052,  0.052, 1.538, 0.092, 0.024),
        ( 0.056,  0.074,  0.074, 1.528, 0.078, 0.025),
    ]
    for i, (xc, xm, xt, yt, zm, wb) in enumerate(bang_specs):
        pts = [
            (xc * 0.34, 1.682, 0.022),
            (xc * 0.78, 1.648, zm - 0.020),
            (xm,        1.592, zm),
            (xt,        yt,    zm - 0.005),
        ]
        parts.append(_build_anime_hair_clump(
            skel, f"yoon_bang_{i}", pts, [wb * 0.72, wb * 1.04, wb * 0.94, wb * 0.54],
            "hair_jet", thickness_ratio=0.18, normal_hint=(xm * 3.0, 0.15, 1.0),
            head_only=True, sim_role="hair_bang",
        ))

    for side in (-1.0, 1.0):
        pts_h1 = [
            (side * 0.044, 1.652, 0.018),
            (side * 0.092, 1.604, 0.054),
            (side * 0.088, 1.492, 0.056),
            (side * 0.080, 1.400, 0.050),
            (side * 0.074, 1.348, 0.044),
        ]
        parts.append(_build_anime_hair_clump(
            skel, f"yoon_hime_front_{int(side)}", pts_h1, [0.018, 0.024, 0.024, 0.020, 0.006],
            "hair_jet", thickness_ratio=0.30, normal_hint=(side * 0.65, 0.0, 0.75),
            head_only=True, sim_role="hair_side",
        ))
        pts_h2 = [
            (side * 0.050, 1.648, -0.008),
            (side * 0.104, 1.580, 0.006),
            (side * 0.110, 1.430, -0.010),
            (side * 0.122, 1.220, -0.040),
            (side * 0.136, 0.940, -0.068),
        ]
        parts.append(_build_anime_hair_clump(
            skel, f"yoon_hime_side_{int(side)}", pts_h2, [0.022, 0.032, 0.032, 0.028, 0.005],
            "hair_jet", thickness_ratio=0.32, normal_hint=(side, 0.0, 0.15),
            head_only=False, sim_role="hair_back",
        ))

    xs_back = np.linspace(-0.102, 0.102, 11)
    for i, bx in enumerate(xs_back):
        norm_x = abs(bx) / 0.102
        z_base = -0.120 + 0.044 * (norm_x ** 2)
        y_end = 0.78 + 0.09 * (norm_x ** 2)
        pts = [
            (bx * 0.36, 1.652, -0.038),
            (bx * 0.94, 1.578, z_base),
            (bx * 1.14, 1.320, z_base - 0.026),
            (bx * 1.26, 1.040, z_base - 0.044),
            (bx * 1.34, y_end, z_base - 0.058),
        ]
        parts.append(_build_anime_hair_clump(
            skel, f"yoon_back_{i}", pts, [0.024, 0.038, 0.040, 0.034, 0.004],
            "hair_jet", thickness_ratio=0.30, normal_hint=(bx * 2.5, 0.0, -1.0),
            head_only=False, sim_role="hair_back",
        ))

    parts.extend(_build_sculpted_ribbon_bow(
        skel, "hairpin", (0.100, 1.538, 0.024), "head", "crimson_tassel",
        scale=0.58, facing=(0.92, 0.05, 0.38), tail_len=0.072,
    ))
    return parts


# ============================================================================
# 5. SUPERSAMPLED HIGH-CRAFT ANIME MATERIAL TEXTURES & ORNATE WEAPONS
# ============================================================================

def make_smooth_hair_texture(base_rgb, highlight_rgb, shadow_rgb, w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    strand = 0.5 + 0.09 * np.sin(u * 6.0 * 2 * np.pi) + 0.04 * np.sin(u * 14.0 * 2 * np.pi + v * 1.2)
    v_grad = 0.86 + 0.20 * np.sin(v * np.pi * 0.85)
    b = np.array(base_rgb, dtype=np.float32)[None, None, :]
    s = np.array(shadow_rgb, dtype=np.float32)[None, None, :]
    hi = np.array(highlight_rgb, dtype=np.float32)[None, None, :]
    rgb = np.where(
        strand[..., None] < 0.5,
        s + (b - s) * (strand[..., None] / 0.5),
        b + (hi - b) * ((strand[..., None] - 0.5) * 0.42),
    ) * v_grad[..., None]
    albedo = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")

    halo_env = np.exp(-(((v - 0.40) / 0.17) ** 2)) * 0.86 + 0.14
    spec_r = np.clip(halo_env * (0.90 + 0.10 * np.sin(u * 6.0 * 2 * np.pi)), 0.12, 1.0)
    spec_g = np.full_like(spec_r, 0.24)
    spec_b = np.zeros_like(spec_r)
    spec = Image.fromarray((np.stack([spec_r, spec_g, spec_b], axis=-1) * 255).astype(np.uint8), "RGB")
    return albedo, spec


def make_fishnet_skin_texture(skin_rgb=(248, 224, 212), w=512, h=512, tiles=26) -> Image.Image:
    W, H = w * 2, h * 2
    arr = np.full((H, W, 3), skin_rgb, dtype=np.float32) * np.array([0.94, 0.92, 0.94], dtype=np.float32)
    img = Image.fromarray(arr.astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    step = W / float(tiles)
    lw = max(2, int(W / 260))
    for i in range(-tiles, tiles * 2 + 1):
        x0 = i * step
        d.line([(x0, 0), (x0 + W, H)], fill=(24, 16, 26), width=lw)
        d.line([(x0, H), (x0 + W, 0)], fill=(24, 16, 26), width=lw)
    return img.resize((w, h), Image.Resampling.LANCZOS)


def make_baek_corset_texture(w=1024, h=1024) -> Tuple[Image.Image, Image.Image, Image.Image]:
    img = Image.new("RGB", (w, h), (168, 20, 38))
    d = ImageDraw.Draw(img)
    n_panels = 12
    pw = w / n_panels
    for i in range(n_panels):
        x0 = int(i * pw)
        x1 = int((i + 1) * pw)
        for x in range(x0, min(w, x1)):
            t = (x - x0) / max(1.0, pw)
            shade = 0.72 + 0.34 * (math.sin(t * math.pi) ** 0.85)
            d.line([(x, 0), (x, h)], fill=(int(min(255, 184 * shade)), int(min(255, 22 * shade)), int(min(255, 42 * shade))))
        d.rectangle([x0 - 4, 0, x0 + 4, h], fill=(42, 6, 16))
        d.line([(x0 + 6, 0), (x0 + 6, h)], fill=(224, 58, 76), width=2)

    cx = w // 2
    d.rectangle([cx - 34, 0, cx + 34, h], fill=(54, 8, 18))
    d.line([(cx - 34, 0), (cx - 34, h)], fill=(22, 6, 12), width=5)
    d.line([(cx + 34, 0), (cx + 34, h)], fill=(22, 6, 12), width=5)
    d.line([(cx, 0), (cx, h)], fill=(18, 5, 10), width=4)
    for k in range(7):
        hy = int((0.12 + k * 0.125) * h)
        d.line([(cx - 18, hy - 10), (cx + 4, hy), (cx - 18, hy + 10)], fill=(236, 232, 240), width=5)
        d.ellipse([cx + 7, hy - 7, cx + 21, hy + 7], fill=(242, 238, 246), outline=(60, 46, 58), width=2)
    d.rectangle([0, 0, w, 24], fill=(20, 12, 20))
    d.rectangle([0, h - 24, w, h], fill=(20, 12, 20))

    _, norm = e3d.make_leather_maps(256, 256, seam_cols=12)
    spec_arr = np.zeros((256, 256, 3), dtype=np.uint8)
    spec_arr[..., 0] = 175
    spec_arr[..., 1] = 88
    return img, norm, Image.fromarray(spec_arr, "RGB")


def make_tattered_crimson_train_texture(w=512, h=512) -> Image.Image:
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    fold = 0.78 + 0.26 * np.sin(u * 14.0 * np.pi + np.sin(v * 3.5) * 0.7)
    depth = 1.0 - 0.24 * (v ** 1.3)
    r = np.clip(188 * fold * depth, 0, 255)
    g = np.clip(20 * fold * depth, 0, 255)
    b = np.clip(38 * fold * depth, 0, 255)
    tatter_cut = (
        0.84
        + 0.11 * np.sin(u * 11.0 * np.pi + 0.4)
        + 0.06 * np.cos(u * 23.0 * np.pi)
        + 0.04 * np.sin(u * 37.0 * np.pi + 1.2)
    )
    alpha = np.clip((tatter_cut - v) * 28.0, 0.0, 1.0) * 255.0
    edge_band = np.exp(-(((tatter_cut - v) / 0.028) ** 2))
    r *= (1.0 - 0.42 * edge_band)
    g *= (1.0 - 0.42 * edge_band)
    b *= (1.0 - 0.35 * edge_band)
    rgba = np.stack([r, g, b, alpha], axis=-1).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def make_yoon_blazer_texture(w=1024, h=1024) -> Tuple[Image.Image, Image.Image]:
    W, H = w * 2, h * 2
    img = Image.new("RGB", (W, H), (34, 34, 44))
    d = ImageDraw.Draw(img)

    for x in range(0, W, 12):
        d.line([(x, 0), (x, H)], fill=(41, 41, 53), width=2)

    cx = W // 2
    v_top_w = int(W * 0.066)
    v_bot_y = int(H * 0.46)
    d.polygon([(cx - v_top_w, 0), (cx + v_top_w, 0), (cx, v_bot_y)], fill=(244, 244, 250))
    d.polygon([(cx - v_top_w, 0), (cx - v_top_w + 18, 0), (cx, v_bot_y), (cx - 10, v_bot_y - 12)], fill=(214, 218, 234))
    d.polygon([(cx + v_top_w, 0), (cx + v_top_w - 18, 0), (cx, v_bot_y), (cx + 10, v_bot_y - 12)], fill=(214, 218, 234))

    d.line([(cx, v_bot_y), (cx, H)], fill=(18, 18, 26), width=5)
    for s in (-1, 1):
        d.line([(cx + s * 115, int(H * 0.16)), (cx + s * 96, int(H * 0.65)), (cx + s * 124, H)],
               fill=(24, 24, 32), width=3)
        px = cx + s * 126
        py = int(H * 0.74)
        d.rectangle([px - 52, py, px + 52, py + 24], fill=(40, 40, 52), outline=(18, 18, 26), width=4)

    emx, emy = cx + 132, int(H * 0.30)
    d.polygon([(emx, emy - 26), (emx + 22, emy), (emx, emy + 26), (emx - 22, emy)], fill=(192, 24, 44))
    d.polygon([(emx, emy - 16), (emx + 13, emy), (emx, emy + 16), (emx - 13, emy)], fill=(138, 14, 30))
    d.line([(emx - 28, emy - 10), (emx + 28, emy + 10)], fill=(238, 66, 84), width=5)
    d.line([(emx - 28, emy + 10), (emx + 28, emy - 10)], fill=(238, 66, 84), width=5)

    d.line([(0, H - 14), (W, H - 14)], fill=(20, 20, 28), width=4)

    img = img.resize((w, h), Image.Resampling.LANCZOS)
    _, norm = e3d.make_fabric_maps(256, 256, fold_freq=4.0, weave_amp=0.025, seed=7)
    return img, norm


def make_pleated_skirt_texture(w=1024, h=512, pleats=18) -> Image.Image:
    img = Image.new("RGB", (w, h), (236, 228, 218))
    d = ImageDraw.Draw(img)
    pw = w / float(pleats)
    for i in range(pleats):
        x0 = int(i * pw)
        for k in range(int(pw) + 1):
            t = k / max(1.0, pw)
            sh = 0.78 + 0.22 * (1.0 - math.exp(-((t / 0.20) ** 2)))
            if x0 + k < w:
                d.line([(x0 + k, 0), (x0 + k, h)], fill=(int(238 * sh), int(230 * sh), int(220 * sh)))
        d.line([(x0, 0), (x0, h)], fill=(154, 142, 138), width=3)
    d.line([(0, h - 18), (w, h - 18)], fill=(196, 184, 174), width=3)
    return img


def make_blade_texture(style: str = "scythe", w=512, h=512) -> Image.Image:
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    if style == "scythe":
        edge = _smoothstep(0.55, 0.61, v)
        dark = np.array([20, 22, 32], dtype=np.float32)
        silver = np.array([224, 232, 248], dtype=np.float32)
        col = dark * (1.0 - edge[..., None]) + silver * edge[..., None]
        glint = np.exp(-(((v - 0.60) / 0.020) ** 2)) * 46.0
        col = np.clip(col + glint[..., None], 0, 255)
    else:
        edge = _smoothstep(0.42, 0.52, u)
        spine = np.array([112, 122, 140], dtype=np.float32)
        steel = np.array([236, 242, 252], dtype=np.float32)
        col = spine * (1.0 - edge[..., None]) + steel * edge[..., None]
        col = np.clip(col + 14.0 * np.sin(v * 6.0 * math.pi)[..., None], 0, 255)
    return Image.fromarray(col.astype(np.uint8), "RGB")


def build_crescent_scythe_blade(wx: float, wy: float, wz: float, bone_idx: int) -> e3d.MeshPart:
    outer_arc = _catmull_rom(np.array([
        [wx + 0.02, wy + 0.87, wz],
        [wx + 0.24, wy + 0.90, wz],
        [wx + 0.46, wy + 0.76, wz],
        [wx + 0.59, wy + 0.50, wz],
        [wx + 0.61, wy + 0.24, wz],
        [wx + 0.53, wy + 0.04, wz],
    ], dtype=np.float32), samples_per_seg=7)
    inner_arc = _catmull_rom(np.array([
        [wx + 0.02, wy + 0.73, wz],
        [wx + 0.19, wy + 0.74, wz],
        [wx + 0.36, wy + 0.63, wz],
        [wx + 0.47, wy + 0.43, wz],
        [wx + 0.53, wy + 0.23, wz],
        [wx + 0.53, wy + 0.04, wz],
    ], dtype=np.float32), samples_per_seg=7)

    n_u = len(outer_arc)
    v_prof = np.array([0.0, 0.28, 0.62, 1.0, 0.62, 0.28, 0.0], dtype=np.float32)
    z_prof = np.array([0.005, 0.013, 0.007, 0.0, -0.007, -0.013, -0.005], dtype=np.float32)
    n_c = len(v_prof)

    gp = np.zeros((n_u, n_c, 3), dtype=np.float32)
    guv = np.zeros((n_u, n_c, 2), dtype=np.float32)
    for ri in range(n_u):
        u_t = ri / float(n_u - 1)
        taper = 1.0 - 0.88 * (u_t ** 2.2)
        p_out = outer_arc[ri]
        p_in = inner_arc[ri]
        for ci in range(n_c):
            vt = float(v_prof[ci])
            pt = p_out * (1.0 - vt) + p_in * vt
            pt[2] = wz + float(z_prof[ci]) * taper
            gp[ri, ci] = pt
            guv[ri, ci] = [u_t, 1.0 - vt]

    verts, uvs, tris = _build_grid_mesh(gp, guv, cap_bottom=True, cap_top=True)
    bi, bw = _single_weights(len(verts), bone_idx)
    return e3d.MeshPart("scythe_blade", verts, uvs, tris, "scythe_blade", bi, bw)


def _build_ornate_scythe_head(wx: float, wy: float, wz: float, b_wr: int, b_wt: int) -> List[e3d.MeshPart]:
    parts = []
    wing_2d = [
        (wx - 0.14, wy + 0.90), (wx - 0.06, wy + 0.96), (wx, wy + 1.02),
        (wx + 0.08, wy + 0.96), (wx + 0.16, wy + 0.88), (wx + 0.08, wy + 0.74),
        (wx, wy + 0.70), (wx - 0.08, wy + 0.76),
    ]
    wv, wu, wt = e3d.build_extruded_blade(wing_2d, spine_offset_z=wz, max_half_thick=0.015)
    wbi, wbw = _single_weights(len(wv), b_wr)
    parts.append(e3d.MeshPart("scythe_iron_mount", wv, wu, wt, "scythe_shaft", wbi, wbw))

    gold_2d = [
        (wx - 0.068, wy + 0.855), (wx, wy + 0.945), (wx + 0.072, wy + 0.855), (wx, wy + 0.765),
    ]
    gv, gu, gt = e3d.build_extruded_blade(gold_2d, spine_offset_z=wz, max_half_thick=0.022)
    gbi, gbw = _single_weights(len(gv), b_wr)
    parts.append(e3d.MeshPart("scythe_gold_crest", gv, gu, gt, "antique_gold", gbi, gbw))

    fin_v, fin_u, fin_t = e3d.build_lofted_tube([
        (np.array([wx, wy + 0.94, wz], np.float32), 0.022, 0.022, 0.0, 0.0),
        (np.array([wx, wy + 1.01, wz], np.float32), 0.026, 0.026, 0.4, 0.0),
        (np.array([wx, wy + 1.07, wz], np.float32), 0.014, 0.014, 0.8, 0.0),
        (np.array([wx, wy + 1.13, wz], np.float32), 0.002, 0.002, 1.0, 0.0),
    ], n_seg=16)
    fbi, fbw = _single_weights(len(fin_v), b_wr)
    parts.append(e3d.MeshPart("scythe_apex_finial", fin_v, fin_u, fin_t, "antique_gold", fbi, fbw))

    for cy, rx_, ry_ in [(wy - 0.72, 0.022, 0.036), (wy - 0.62, 0.024, 0.014), (wy + 0.71, 0.026, 0.018), (wy + 0.64, 0.022, 0.014)]:
        cv, cu, ct = e3d.build_uv_sphere((wx, cy, wz), rx_, ry_, rx_, 14, 10)
        cbi, cbw = _single_weights(len(cv), b_wr)
        parts.append(e3d.MeshPart(f"scythe_ring_{cy:.2f}", cv, cu, ct, "antique_gold", cbi, cbw))

    for bname, bx_, by_, b_bone in [("upper_bell", wx + 0.075, wy + 0.67, b_wt), ("lower_bell", wx + 0.042, wy - 0.67, b_wr)]:
        bell_v, bell_u, bell_t = e3d.build_lofted_tube([
            (np.array([bx_, by_ + 0.046, wz], np.float32), 0.006, 0.006, 0.0, 0.0),
            (np.array([bx_, by_ + 0.032, wz], np.float32), 0.018, 0.018, 0.3, 0.0),
            (np.array([bx_, by_ + 0.004, wz], np.float32), 0.025, 0.025, 0.7, 0.0),
            (np.array([bx_, by_ - 0.024, wz], np.float32), 0.036, 0.036, 1.0, 0.0),
        ], n_seg=18)
        blbi, blbw = _single_weights(len(bell_v), b_bone)
        parts.append(e3d.MeshPart(bname, bell_v, bell_u, bell_t, "antique_gold", blbi, blbw))

    for ti, (xoff, zoff, w_t, y_len) in enumerate([
        (0.118,  0.008, 0.018, 0.42),
        (0.136, -0.006, 0.022, 0.46),
        (0.152,  0.004, 0.016, 0.39),
    ]):
        tv, tu, ttr = e3d.build_ribbon_strand(
            [(wx + xoff * 0.84, wy + 0.76, wz + zoff * 0.5),
             (wx + xoff * 0.98, wy + 0.76 - y_len * 0.45, wz + zoff),
             (wx + xoff * 1.05, wy + 0.76 - y_len, wz + zoff * 1.3)],
            [w_t * 0.65, w_t, w_t * 0.45], normal_dir=(0, 0, 1), n_cross=5,
        )
        tbi, tbw = _single_weights(len(tv), b_wt)
        parts.append(e3d.MeshPart(f"scythe_tassel_{ti}", tv, tu, ttr, "crimson_silk", tbi, tbw))

    pv, pu, pt = e3d.build_ribbon_strand(
        [(wx - 0.01, wy - 0.55, wz), (wx - 0.045, wy - 0.72, wz + 0.012), (wx - 0.062, wy - 0.90, wz + 0.018)],
        [0.015, 0.020, 0.005], normal_dir=(0, 0, 1), n_cross=5,
    )
    pbi, pbw = _single_weights(len(pv), b_wr)
    parts.append(e3d.MeshPart("pommel_ribbon", pv, pu, pt, "crimson_silk", pbi, pbw))
    return parts


# ============================================================================
# 6. CHARACTER 1: BAEK YEON-HWA (Crimson Bell Reaper — concept 1.png)
# ============================================================================

def build_baek_yeonhwa_v3() -> e3d.RiggedCharacter3D:
    from char_models import create_humanoid_skeleton
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("baek_yeonhwa", "Baek Yeon-hwa", skel)

    skin_rgb = (250, 226, 214)

    for expr in EXPRESSIONS:
        albedo_f, ilm_f = paint_pixiv_face(
            skin=skin_rgb,
            iris_dark=(76, 6, 20),
            iris_main=(222, 24, 48),
            iris_glow=(255, 132, 142),
            brow_rgb=(42, 14, 22),
            lip_rgb=(218, 84, 98),
            lash_rgb=(22, 8, 16),
            blush_rgb=(244, 122, 134),
            eye_style="baek",
            expression=expr,
            size=1024,
        )
        mname = "face" if expr == "neutral" else f"face_{expr}"
        ch.add_material(e3d.MaterialSpec(
            name=mname, shader_type=7, albedo_img=albedo_f, spec_img=ilm_f,
            shadow_tint=(0.86, 0.70, 0.74), spec_color=(1.0, 0.97, 0.96),
            rim_color=(1.0, 0.78, 0.68), roughness=0.44, rim_strength=0.32,
            normal_strength=0.0, outline_weight=0.52, outline_color=(0.30, 0.13, 0.17), mat_group=1,
        ))

    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.84, 0.68, 0.73), spec_color=(1.0, 0.97, 0.95),
        rim_color=(1.0, 0.76, 0.64), roughness=0.46, rim_strength=0.36,
        normal_strength=0.0, outline_weight=0.54, outline_color=(0.31, 0.14, 0.18), mat_group=1,
    ))

    fishnet_img = make_fishnet_skin_texture(skin_rgb, 512, 512, tiles=26)
    ch.add_material(e3d.MaterialSpec(
        name="fishnet_skin", shader_type=0, albedo_img=fishnet_img,
        shadow_tint=(0.80, 0.66, 0.72), spec_color=(1.0, 0.95, 0.93),
        rim_color=(1.0, 0.72, 0.60), roughness=0.50, rim_strength=0.36,
        normal_strength=0.0, outline_weight=0.54, outline_color=(0.20, 0.10, 0.14), mat_group=2,
    ))

    hb_alb, hb_spec = make_smooth_hair_texture((26, 20, 34), (96, 76, 122), (10, 8, 16))
    hr_alb, hr_spec = make_smooth_hair_texture((142, 22, 40), (236, 76, 94), (62, 8, 20))
    ch.add_material(e3d.MaterialSpec(
        name="hair_black", shader_type=1, albedo_img=hb_alb, spec_img=hb_spec,
        shadow_tint=(0.48, 0.40, 0.64), spec_color=(0.88, 0.82, 1.0),
        rim_color=(0.98, 0.52, 0.58), roughness=0.24, rim_strength=0.48,
        normal_strength=0.0, outline_weight=0.62, outline_color=(0.07, 0.04, 0.10), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="hair_crimson", shader_type=1, albedo_img=hr_alb, spec_img=hr_spec,
        shadow_tint=(0.54, 0.26, 0.42), spec_color=(1.0, 0.80, 0.78),
        rim_color=(1.0, 0.68, 0.56), roughness=0.24, rim_strength=0.50,
        normal_strength=0.0, outline_weight=0.62, outline_color=(0.24, 0.05, 0.09), mat_group=3,
    ))

    corset_alb, corset_norm, corset_spec = make_baek_corset_texture()
    ch.add_material(e3d.MaterialSpec(
        name="crimson_corset", shader_type=2, albedo_img=corset_alb, normal_img=corset_norm, spec_img=corset_spec,
        shadow_tint=(0.54, 0.22, 0.36), spec_color=(1.0, 0.84, 0.82),
        rim_color=(1.0, 0.66, 0.50), roughness=0.34, rim_strength=0.46,
        normal_strength=0.20, outline_weight=0.62, outline_color=(0.20, 0.04, 0.08), mat_group=4,
    ))

    _, cloth_norm = e3d.make_fabric_maps(256, 256, fold_freq=5.0, weave_amp=0.025, seed=11)
    ch.add_material(e3d.MaterialSpec(
        name="black_velvet", shader_type=2, normal_img=cloth_norm,
        base_color=(0.10, 0.095, 0.135, 1.0), shadow_tint=(0.44, 0.38, 0.58),
        spec_color=(0.62, 0.58, 0.74), rim_color=(0.98, 0.56, 0.50),
        roughness=0.64, rim_strength=0.46, normal_strength=0.14,
        outline_weight=0.62, outline_color=(0.06, 0.04, 0.08), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="puff_sleeve", shader_type=2, normal_img=cloth_norm,
        base_color=(0.12, 0.11, 0.15, 1.0), shadow_tint=(0.44, 0.38, 0.58),
        spec_color=(0.82, 0.78, 0.94), rim_color=(1.0, 0.58, 0.52),
        roughness=0.42, rim_strength=0.48, normal_strength=0.16,
        outline_weight=0.62, outline_color=(0.06, 0.04, 0.08), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="crimson_silk", shader_type=2, normal_img=cloth_norm,
        base_color=(0.74, 0.09, 0.16, 1.0), shadow_tint=(0.50, 0.20, 0.36),
        spec_color=(1.0, 0.76, 0.76), rim_color=(1.0, 0.68, 0.48),
        roughness=0.32, rim_strength=0.50, normal_strength=0.14,
        outline_weight=0.60, outline_color=(0.22, 0.04, 0.08), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="crimson_train", shader_type=2, albedo_img=make_tattered_crimson_train_texture(), normal_img=cloth_norm,
        shadow_tint=(0.50, 0.20, 0.36), spec_color=(1.0, 0.76, 0.76),
        rim_color=(1.0, 0.68, 0.48), roughness=0.32, rim_strength=0.50, normal_strength=0.14,
        outline_weight=0.60, outline_color=(0.22, 0.04, 0.08), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="patent_leather", shader_type=3,
        base_color=(0.09, 0.08, 0.13, 1.0), shadow_tint=(0.42, 0.36, 0.58),
        spec_color=(0.96, 0.94, 1.0), rim_color=(0.96, 0.64, 0.60),
        roughness=0.12, rim_strength=0.58, normal_strength=0.0,
        outline_weight=0.64, outline_color=(0.05, 0.04, 0.08), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="scythe_shaft", shader_type=4,
        base_color=(0.15, 0.14, 0.19, 1.0), shadow_tint=(0.42, 0.36, 0.56),
        spec_color=(0.90, 0.88, 1.0), rim_color=(0.98, 0.62, 0.46),
        roughness=0.24, metallic=0.65, rim_strength=0.46, normal_strength=0.0,
        outline_weight=0.64, outline_color=(0.06, 0.04, 0.09), mat_group=8,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="scythe_blade", shader_type=4, albedo_img=make_blade_texture("scythe"),
        shadow_tint=(0.50, 0.48, 0.66), spec_color=(1.0, 0.98, 1.0),
        rim_color=(1.0, 0.72, 0.56), roughness=0.12, metallic=0.90, rim_strength=0.58,
        normal_strength=0.0, outline_weight=0.66, outline_color=(0.06, 0.05, 0.10), mat_group=8,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="antique_gold", shader_type=4,
        base_color=(0.86, 0.66, 0.26, 1.0), shadow_tint=(0.54, 0.34, 0.24),
        spec_color=(1.0, 0.96, 0.78), rim_color=(1.0, 0.84, 0.50),
        roughness=0.18, metallic=0.92, rim_strength=0.54, normal_strength=0.0,
        outline_weight=0.60, outline_color=(0.24, 0.14, 0.04), mat_group=8,
    ))

    for p in build_anime_head_topology(skel, "face", "skin"):
        ch.add_part(p)
    for p in build_baek_hair_v4(skel):
        ch.add_part(p)

    ch.add_part(build_unified_torso_neck(skel, "skin", y_lo=1.352, y_hi=1.452, n_rings=16, n_seg=44, bust_scale=0.0, name="neck_skin"))
    _fn_ch = build_unified_torso_neck(skel, "fishnet_skin", y_lo=1.242, y_hi=1.358, n_rings=18, n_seg=48, radial_offset=0.001, bust_scale=1.08, name="upper_chest_fishnet")
    _fn_ch.uvs[:, 1] *= 0.26
    ch.add_part(_fn_ch)
    ch.add_part(build_unified_torso_neck(skel, "black_velvet", y_lo=1.158, y_hi=1.258, n_rings=18, n_seg=52, radial_offset=0.0038, bust_scale=1.14, name="bustier_cups"))
    ch.add_part(build_unified_torso_neck(skel, "crimson_corset", y_lo=0.920, y_hi=1.170, n_rings=26, n_seg=52, radial_offset=0.0046, bust_scale=0.35, waist_cinch=0.96, front_hem_v=0.045, name="crimson_corset_body"))
    ch.add_part(build_unified_torso_neck(skel, "black_velvet", y_lo=0.820, y_hi=0.935, n_rings=12, n_seg=44, radial_offset=0.002, bust_scale=0.0, name="pelvis_shorts"))

    b_ch = skel.name_to_idx["chest"]
    for side in (-1.0, 1.0):
        sp_v, sp_u, sp_t = e3d.build_ribbon_strand(
            [(side * 0.082, 1.246, 0.089), (side * 0.086, 1.298, 0.078),
             (side * 0.088, 1.342, 0.044), (side * 0.086, 1.354, -0.006), (side * 0.082, 1.265, -0.074)],
            [0.0055, 0.0055, 0.0055, 0.0055, 0.0055], normal_dir=(0, 0.4, 0.9), n_cross=4,
        )
        spbi, spbw = _single_weights(len(sp_v), b_ch)
        ch.add_part(e3d.MeshPart(f"bustier_strap_{int(side)}", sp_v, sp_u, sp_t, "black_velvet", spbi, spbw))

    b_nk = skel.name_to_idx["neck"]
    chk_v, chk_u, chk_t = e3d.build_lofted_tube([
        (np.array([0.0, 1.374, -0.011], np.float32), 0.0355, 0.0355, 0.0, 0.0),
        (np.array([0.0, 1.393, -0.011], np.float32), 0.0355, 0.0355, 1.0, 0.0),
    ], n_seg=28)
    cbi, cbw = _single_weights(len(chk_v), b_nk)
    ch.add_part(e3d.MeshPart("choker", chk_v, chk_u, chk_t, "patent_leather", cbi, cbw))
    st_v, st_u, st_t = e3d.build_uv_sphere((0.0, 1.383, 0.026), 0.0040, 0.0040, 0.0038, 10, 8)
    sbi, sbw = _single_weights(len(st_v), b_nk)
    ch.add_part(e3d.MeshPart("choker_stud", st_v, st_u, st_t, "antique_gold", sbi, sbw))

    for p in build_continuous_arm_and_hand(skel, -1.0, "skin", "patent_leather", "patent_leather",
                                           glove_split_t=0.72, sleeve_puff=True, grip_weapon=True):
        ch.add_part(p)
    for p in build_continuous_arm_and_hand(skel, 1.0, "skin", "patent_leather", "patent_leather",
                                           glove_split_t=0.40, sleeve_puff=False, upper_fishnet_end_t=0.28, grip_weapon=False):
        ch.add_part(p)

    for p in _build_sculpted_ribbon_bow(
        skel, "sleeve_bow_r", (-0.214, 1.158, 0.034), "upper_arm_r", "crimson_silk",
        scale=0.88, facing=(-0.45, 0.0, 0.89), tail_len=0.068,
    ):
        ch.add_part(p)

    b_pel = skel.name_to_idx["pelvis"]
    b_sf, b_sb = skel.name_to_idx["skirt_f"], skel.name_to_idx["skirt_b"]
    b_thr, b_thl = skel.name_to_idx["thigh_r"], skel.name_to_idx["thigh_l"]
    b_cl1, b_cl2 = skel.name_to_idx["cloth_l1"], skel.name_to_idx["cloth_l2"]

    n_sr, n_sc = 16, 48
    sgp = np.zeros((n_sr, n_sc + 1, 3), dtype=np.float32)
    sgu = np.zeros((n_sr, n_sc + 1, 2), dtype=np.float32)
    for ri in range(n_sr):
        t = ri / float(n_sr - 1)
        for ci in range(n_sc + 1):
            u = ci / float(n_sc)
            th = (u - 0.5) * 2.0 * math.pi
            st, ct = math.sin(th), math.cos(th)
            hem_y = 0.675 + 0.072 * max(0.0, st) - 0.030 * max(0.0, -st)
            y = 0.942 * (1.0 - t) + hem_y * t
            rx = 0.158 + 0.072 * (t ** 0.85)
            rz = 0.116 + 0.058 * (t ** 0.85)
            fold = 1.0 + 0.044 * (t ** 1.15) * math.sin(th * 7.0)
            sgp[ri, ci] = [st * rx * fold, y, -0.005 + ct * rz * fold]
            sgu[ri, ci] = [u, t]
    sv, su, str_ = _build_grid_mesh(sgp, sgu, cap_bottom=False, cap_top=False)
    sbi = np.zeros((len(sv), 4), dtype=np.int32)
    sbw = np.zeros((len(sv), 4), dtype=np.float32)
    for i, p in enumerate(sv):
        t = float(su[i, 1])
        b_dir = b_sf if p[2] >= 0 else b_sb
        b_leg = b_thl if p[0] >= 0 else b_thr
        w_leg = (t ** 1.3) * 0.28 * min(1.0, abs(p[0]) / 0.08)
        w_dir = t * 0.52
        w_pel = max(0.05, 1.0 - w_leg - w_dir)
        s_tot = w_pel + w_dir + w_leg
        sbi[i, 0], sbw[i, 0] = b_pel, w_pel / s_tot
        sbi[i, 1], sbw[i, 1] = b_dir, w_dir / s_tot
        sbi[i, 2], sbw[i, 2] = b_leg, w_leg / s_tot
    ch.add_part(e3d.MeshPart("baek_skirt", sv, su, str_, "black_velvet", sbi, sbw,
                             sim_role="skirt", sim_grid_shape=(n_sr, n_sc + 1)))

    for layer_i, (r_off, y_hem, th0, th1, amp_ruff) in enumerate([
        (0.010, 0.21, math.radians(16.0), math.radians(176.0), 0.032),
        (0.026, 0.34, math.radians(24.0), math.radians(156.0), 0.042),
    ]):
        nr_t, nc_t = 18, 28
        tgp = np.zeros((nr_t, nc_t, 3), dtype=np.float32)
        tgu = np.zeros((nr_t, nc_t, 2), dtype=np.float32)
        for ri in range(nr_t):
            t = ri / float(nr_t - 1)
            for ci in range(nc_t):
                u = ci / float(nc_t - 1)
                ang = th0 + (th1 - th0) * u
                sa, ca = math.sin(ang), math.cos(ang)
                y_end = y_hem + 0.14 * (1.0 - math.sin(u * math.pi))
                y = 0.918 * (1.0 - t) + y_end * t
                rx = (0.158 + r_off) + (0.135 + r_off * 1.2) * (t ** 1.12)
                rz = (0.120 + r_off) + (0.118 + r_off * 1.2) * (t ** 1.12)
                ruff = 1.0 + amp_ruff * (t ** 0.95) * math.sin(u * 6.5 * math.pi + layer_i * 1.4)
                tgp[ri, ci] = [ca * rx * ruff, y, -0.015 - sa * rz * ruff]
                tgu[ri, ci] = [u, t]
        tv, tu, ttr = _build_grid_mesh(tgp, tgu, cap_bottom=False, cap_top=False)
        tbi, tbw = _chain_weights_by_param(tv[:, 1], [(0.24, b_cl2), (0.58, b_cl1), (0.90, b_pel)])
        ch.add_part(e3d.MeshPart(f"crimson_train_{layer_i}", tv, tu, ttr, "crimson_train", tbi, tbw,
                                 ao=_compute_ao_gradient(tv, 0.20, 0.92, 0.86, 1.0),
                                 sim_role="cloth_tail", sim_grid_shape=(nr_t, nc_t)))

    for p in _build_sculpted_ribbon_bow(
        skel, "hip_bow", (0.162, 0.902, 0.044), "pelvis", "crimson_silk",
        scale=1.35, facing=(0.76, 0.08, 0.64), tail_len=0.145, sim_role="cloth_tail",
    ):
        ch.add_part(p)

    for side in (-1.0, 1.0):
        for p in build_continuous_leg_and_footwear(
            skel, side, "fishnet_skin", "patent_leather", "patent_leather",
            split_y=0.635, boot_style="platform_boot",
        ):
            ch.add_part(p)
        sname = "r" if side < 0 else "l"
        b_th = skel.name_to_idx[f"thigh_{sname}"]
        for p in _build_sculpted_ribbon_bow(
            skel, f"boot_bow_{sname}", (side * 0.098, 0.638, 0.072), f"thigh_{sname}", "crimson_silk",
            scale=0.82, facing=(side * 0.14, 0.05, 0.98), tail_len=0.064,
        ):
            ch.add_part(p)
        gs_v, gs_u, gs_t = e3d.build_ribbon_strand(
            [(side * 0.098, 0.642, 0.070), (side * 0.096, 0.720, 0.076), (side * 0.092, 0.795, 0.078)],
            [0.007, 0.007, 0.007], normal_dir=(0, 0, 1), n_cross=4,
        )
        gsbi, gsbw = _single_weights(len(gs_v), b_th)
        ch.add_part(e3d.MeshPart(f"garter_strap_{sname}", gs_v, gs_u, gs_t, "patent_leather", gsbi, gsbw))

    wx, wy, wz = -0.28, 0.81, 0.05
    b_wr, b_wt = skel.name_to_idx["weapon_root"], skel.name_to_idx["weapon_tassel"]
    sh_v, sh_u, sh_t = e3d.build_lofted_tube([
        (np.array([wx, wy - 0.70, wz], np.float32), 0.014, 0.014, 0.0, 0.0),
        (np.array([wx, wy + 0.10, wz], np.float32), 0.0155, 0.0155, 0.5, 0.0),
        (np.array([wx, wy + 0.84, wz], np.float32), 0.0185, 0.0185, 1.0, 0.0),
    ], n_seg=16)
    sbi, sbw = _single_weights(len(sh_v), b_wr)
    ch.add_part(e3d.MeshPart("scythe_shaft", sh_v, sh_u, sh_t, "scythe_shaft", sbi, sbw))

    for p in _build_ornate_scythe_head(wx, wy, wz, b_wr, b_wt):
        ch.add_part(p)
    ch.add_part(build_crescent_scythe_blade(wx, wy, wz, b_wr))
    return ch


# ============================================================================
# 7. CHARACTER 2: YOON SEOL-RIN (Obsidian Glaive Arbiter — concept 2.jpg)
# ============================================================================

def _build_yoon_3d_collar_lapels_tie(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    parts = []
    b_ch = skel.name_to_idx["chest"]
    b_nk = skel.name_to_idx["neck"]
    b_sp = skel.name_to_idx["spine_lower"]

    nc_r, nc_c = 8, 36
    cgp = np.zeros((nc_r, nc_c + 1, 3), dtype=np.float32)
    cgu = np.zeros((nc_r, nc_c + 1, 2), dtype=np.float32)
    for ri in range(nc_r):
        t = ri / float(nc_r - 1)
        y = 1.354 + t * 0.038
        rad = 0.0352 + 0.0110 * ((1.0 - t) ** 1.2)
        for ci in range(nc_c + 1):
            u = ci / float(nc_c)
            th = (u - 0.5) * 2.0 * math.pi
            st, ct = math.sin(th), math.cos(th)
            y_d = y - 0.009 * max(0.0, ct) ** 2.2
            cgp[ri, ci] = [st * rad, y_d, -0.011 + ct * (rad + 0.003 * max(0.0, ct))]
            cgu[ri, ci] = [u, t]
    cv, cu, ct = _build_grid_mesh(cgp, cgu, cap_bottom=False, cap_top=False, flip_winding=True)
    cbi, cbw = _chain_weights_by_param(cv[:, 1], [(1.348, b_ch), (1.376, b_nk)])
    parts.append(e3d.MeshPart("shirt_collar_band", cv, cu, ct, "white_collar", cbi, cbw, ao=np.full((len(cv),), 0.96, np.float32)))

    for side in (-1.0, 1.0):
        pts_w = [
            (side * 0.010, 1.374, 0.033),
            (side * 0.038, 1.368, 0.030),
            (side * 0.044, 1.330, 0.050),
            (side * 0.018, 1.318, 0.062),
        ]
        wv = np.array([
            pts_w[0], pts_w[1], pts_w[2], pts_w[3],
            (pts_w[0][0], pts_w[0][1], pts_w[0][2] - 0.004),
            (pts_w[1][0], pts_w[1][1], pts_w[1][2] - 0.004),
            (pts_w[2][0], pts_w[2][1], pts_w[2][2] - 0.004),
            (pts_w[3][0], pts_w[3][1], pts_w[3][2] - 0.004),
        ], dtype=np.float32)
        wu = np.array([[0, 1], [1, 1], [1, 0], [0, 0]] * 2, dtype=np.float32)
        wt = np.array([[0, 3, 2], [0, 2, 1], [4, 6, 7], [4, 5, 6], [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6]], dtype=np.int32)
        wbi, wbw = _chain_weights_by_param(wv[:, 1], [(1.335, b_ch), (1.375, b_nk)])
        parts.append(e3d.MeshPart(f"shirt_collar_wing_{int(side)}", wv, wu, wt, "white_collar", wbi, wbw))

    kv, ku, kt = e3d.build_lofted_tube([
        (np.array([0.0, 1.364, 0.044], np.float32), 0.0115, 0.0075, 0.0, 0.0),
        (np.array([0.0, 1.348, 0.054], np.float32), 0.0095, 0.0075, 0.5, 0.0),
        (np.array([0.0, 1.334, 0.062], np.float32), 0.0070, 0.0065, 1.0, 0.0),
    ], n_seg=14)
    kbi, kbw = _chain_weights_by_param(kv[:, 1], [(1.340, b_ch), (1.372, b_nk)])
    parts.append(e3d.MeshPart("silk_tie_knot", kv, ku, kt, "silk_tie", kbi, kbw, ao=np.full((len(kv),), 0.90, np.float32)))

    # Exact bust-surface z helper matching build_unified_torso_neck(bust_scale=0.92, radial_offset=0.0055)!
    _yk = np.array([0.820, 0.865, 0.910, 0.960, 1.015, 1.060, 1.115, 1.168,
                    1.215, 1.258, 1.304, 1.334, 1.356, 1.376, 1.408, 1.442, 1.462], dtype=np.float32)
    _rxk = np.array([0.130, 0.145, 0.148, 0.128, 0.094, 0.083, 0.098, 0.114,
                     0.122, 0.128, 0.138, 0.138, 0.098, 0.036, 0.0305, 0.0305, 0.0300], dtype=np.float32) + 0.0055
    _rzfk = np.array([0.086, 0.092, 0.092, 0.084, 0.068, 0.063, 0.072, 0.082,
                      0.089, 0.086, 0.074, 0.060, 0.048, 0.034, 0.0310, 0.0310, 0.0300], dtype=np.float32) + 0.0055
    _zck = np.array([-0.008, -0.010, -0.006, 0.002, 0.008, 0.010, 0.006, 0.002,
                     0.000, -0.002, -0.004, -0.006, -0.008, -0.010, -0.011, -0.012, -0.012], dtype=np.float32)

    def _blazer_z(x: float, y: float) -> float:
        rx = float(np.interp(y, _yk, _rxk))
        rzf = float(np.interp(y, _yk, _rzfk))
        zc = float(np.interp(y, _yk, _zck))
        st = max(-0.98, min(0.98, x / max(1e-4, rx)))
        ct = math.sqrt(max(0.02, 1.0 - st * st))
        z = zc + ct * rzf
        if 1.14 < y < 1.325:
            by = (y - 1.226) / 0.047
            lobe_l = math.exp(-(((x - 0.056) / 0.048) ** 2 + (by ** 2) * 1.18))
            lobe_r = math.exp(-(((x + 0.056) / 0.048) ** 2 + (by ** 2) * 1.18))
            drop = 1.0 + 0.26 * math.exp(-(((y - 1.202) / 0.024) ** 2))
            bust_push = (lobe_l + lobe_r) * 0.052 * 0.92 * drop * (ct ** 0.72)
            valley = -0.010 * 0.92 * math.exp(-((x / 0.017) ** 2 + ((y - 1.230) / 0.038) ** 2))
            z += bust_push + valley
        return z

    tie_ys = [1.346, 1.308, 1.265, 1.225, 1.185, 1.142]
    tie_ctrl = [(0.0, y, _blazer_z(0.0, y) + 0.0105) for y in tie_ys]
    tie_ws = [0.0082, 0.0120, 0.0155, 0.0175, 0.0155, 0.004]
    tv, tu, ttr = e3d.build_ribbon_strand(tie_ctrl, tie_ws, normal_dir=(0, 0.12, 0.99), n_cross=6)
    tbi, tbw = _chain_weights_by_param(tv[:, 1], [(1.12, b_sp), (1.22, b_ch), (1.35, b_nk)])
    parts.append(e3d.MeshPart("silk_tie_blade", tv, tu, ttr, "silk_tie", tbi, tbw, ao=np.full((len(tv),), 0.92, np.float32)))

    # Crisp 3D tailored notched blazer lapels conformed flush to exact bust curvature (2.jpg!)
    for side in (-1.0, 1.0):
        in_xy = [(side * 0.036, 1.356), (side * 0.042, 1.318), (side * 0.034, 1.262), (side * 0.018, 1.198), (side * 0.003, 1.132)]
        out_xy = [(side * 0.056, 1.352), (side * 0.072, 1.312), (side * 0.068, 1.258), (side * 0.038, 1.196), (side * 0.010, 1.130)]
        inner_edge = _catmull_rom(np.array([[x, y, _blazer_z(x, y)] for x, y in in_xy], dtype=np.float32), samples_per_seg=4)
        outer_edge = _catmull_rom(np.array([[x, y, _blazer_z(x, y)] for x, y in out_xy], dtype=np.float32), samples_per_seg=4)
        n_l = len(inner_edge)
        lgp = np.zeros((n_l, 5, 3), dtype=np.float32)
        lgu = np.zeros((n_l, 5, 2), dtype=np.float32)
        for ri in range(n_l):
            pi_, po_ = inner_edge[ri], outer_edge[ri]
            pm_ = 0.5 * (pi_ + po_)
            n_fwd = np.array([side * 0.14, 0.06, 0.99], dtype=np.float32)
            lgp[ri, 0] = pi_ + n_fwd * 0.0015
            lgp[ri, 1] = pi_ + n_fwd * 0.0068
            lgp[ri, 2] = pm_ + n_fwd * 0.0075
            lgp[ri, 3] = po_ + n_fwd * 0.0062
            lgp[ri, 4] = po_ + n_fwd * 0.0010
            for ci in range(5):
                lgu[ri, ci] = [ci / 4.0, ri / float(n_l - 1)]
        lv, lu, lt = _build_grid_mesh(lgp, lgu, cap_bottom=True, cap_top=True, flip_winding=(side < 0))
        lbi, lbw = _chain_weights_by_param(lv[:, 1], [(1.12, b_sp), (1.24, b_ch), (1.36, b_nk)])
        parts.append(e3d.MeshPart(f"blazer_lapel_{int(side)}", lv, lu, lt, "blazer_sleeve", lbi, lbw,
                                  ao=np.full((len(lv),), 0.94, np.float32)))

    for bi_i, (by, bz) in enumerate([(1.115, 0.084), (1.048, 0.080)]):
        bv, bu, bt = e3d.build_uv_sphere((0.0, by, bz), 0.0068, 0.0068, 0.0038, 12, 10)
        bbi, bbw = _chain_weights_by_param(bv[:, 1], [(1.04, b_sp), (1.16, b_ch)])
        parts.append(e3d.MeshPart(f"blazer_btn_{bi_i}", bv, bu, bt, "naginata_blade", bbi, bbw))

    return parts


def build_yoon_seolrin_v3() -> e3d.RiggedCharacter3D:
    from char_models import create_humanoid_skeleton
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("yoon_seolrin", "Yoon Seol-rin", skel)

    skin_rgb = (252, 232, 220)

    for expr in EXPRESSIONS:
        albedo_f, ilm_f = paint_pixiv_face(
            skin=skin_rgb,
            iris_dark=(72, 34, 8),
            iris_main=(218, 144, 24),
            iris_glow=(255, 232, 124),
            brow_rgb=(22, 18, 30),
            lip_rgb=(212, 110, 118),
            lash_rgb=(18, 14, 26),
            blush_rgb=(242, 134, 142),
            eye_style="yoon",
            expression=expr,
            size=1024,
        )
        mname = "face" if expr == "neutral" else f"face_{expr}"
        ch.add_material(e3d.MaterialSpec(
            name=mname, shader_type=7, albedo_img=albedo_f, spec_img=ilm_f,
            shadow_tint=(0.86, 0.72, 0.77), spec_color=(1.0, 0.98, 0.96),
            rim_color=(0.82, 0.90, 1.0), roughness=0.44, rim_strength=0.32,
            normal_strength=0.0, outline_weight=0.52, outline_color=(0.28, 0.16, 0.22), mat_group=1,
        ))

    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.84, 0.70, 0.76), spec_color=(1.0, 0.98, 0.96),
        rim_color=(0.82, 0.90, 1.0), roughness=0.46, rim_strength=0.36,
        normal_strength=0.0, outline_weight=0.54, outline_color=(0.30, 0.16, 0.22), mat_group=1,
    ))

    hj_alb, hj_spec = make_smooth_hair_texture((22, 22, 36), (86, 98, 142), (9, 9, 18))
    ch.add_material(e3d.MaterialSpec(
        name="hair_jet", shader_type=1, albedo_img=hj_alb, spec_img=hj_spec,
        shadow_tint=(0.46, 0.44, 0.68), spec_color=(0.86, 0.92, 1.0),
        rim_color=(0.76, 0.88, 1.0), roughness=0.22, rim_strength=0.50,
        normal_strength=0.0, outline_weight=0.62, outline_color=(0.06, 0.06, 0.12), mat_group=2,
    ))

    blazer_alb, blazer_norm = make_yoon_blazer_texture()
    ch.add_material(e3d.MaterialSpec(
        name="gothic_blazer", shader_type=2, albedo_img=blazer_alb, normal_img=blazer_norm,
        shadow_tint=(0.48, 0.46, 0.66), spec_color=(0.82, 0.86, 0.98),
        rim_color=(0.78, 0.88, 1.0), roughness=0.62, rim_strength=0.44,
        normal_strength=0.10, outline_weight=0.62, outline_color=(0.06, 0.06, 0.12), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="blazer_sleeve", shader_type=2, normal_img=blazer_norm,
        base_color=(0.135, 0.135, 0.176, 1.0), shadow_tint=(0.46, 0.44, 0.64),
        spec_color=(0.82, 0.86, 0.98), rim_color=(0.78, 0.88, 1.0),
        roughness=0.48, rim_strength=0.44, normal_strength=0.10,
        outline_weight=0.62, outline_color=(0.06, 0.06, 0.12), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="silk_tie", shader_type=2,
        base_color=(0.08, 0.08, 0.12, 1.0), shadow_tint=(0.42, 0.40, 0.62),
        spec_color=(0.88, 0.90, 1.0), rim_color=(0.76, 0.86, 1.0),
        roughness=0.28, rim_strength=0.46, normal_strength=0.0,
        outline_weight=0.58, outline_color=(0.04, 0.04, 0.08), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="white_collar", shader_type=2,
        base_color=(0.95, 0.95, 0.98, 1.0), shadow_tint=(0.74, 0.74, 0.86),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.90, 0.94, 1.0),
        roughness=0.52, rim_strength=0.32, normal_strength=0.0,
        outline_weight=0.52, outline_color=(0.24, 0.24, 0.34), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="pleated_skirt", shader_type=2, albedo_img=make_pleated_skirt_texture(),
        shadow_tint=(0.74, 0.70, 0.82), spec_color=(1.0, 0.98, 0.96),
        rim_color=(0.90, 0.94, 1.0), roughness=0.50, rim_strength=0.38,
        normal_strength=0.0, outline_weight=0.56, outline_color=(0.24, 0.20, 0.26), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="sheer_stocking", shader_type=8,
        base_color=(0.13, 0.12, 0.17, 1.0), shadow_tint=(0.46, 0.42, 0.62),
        spec_color=(0.90, 0.90, 1.0), rim_color=(0.78, 0.88, 1.0),
        roughness=0.28, rim_strength=0.50, normal_strength=0.0,
        outline_weight=0.58, outline_color=(0.06, 0.06, 0.10), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="stocking_band", shader_type=2,
        base_color=(0.08, 0.08, 0.12, 1.0), shadow_tint=(0.42, 0.40, 0.58),
        spec_color=(0.80, 0.82, 0.94), rim_color=(0.76, 0.86, 1.0),
        roughness=0.38, rim_strength=0.44, normal_strength=0.0,
        outline_weight=0.56, outline_color=(0.05, 0.05, 0.09), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="leather_loafer", shader_type=3,
        base_color=(0.09, 0.09, 0.14, 1.0), shadow_tint=(0.42, 0.40, 0.58),
        spec_color=(0.96, 0.98, 1.0), rim_color=(0.82, 0.90, 1.0),
        roughness=0.14, rim_strength=0.56, normal_strength=0.0,
        outline_weight=0.62, outline_color=(0.05, 0.05, 0.09), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="crimson_tassel", shader_type=2,
        base_color=(0.76, 0.10, 0.16, 1.0), shadow_tint=(0.50, 0.20, 0.34),
        spec_color=(1.0, 0.78, 0.78), rim_color=(1.0, 0.68, 0.52),
        roughness=0.34, rim_strength=0.48, normal_strength=0.0,
        outline_weight=0.60, outline_color=(0.24, 0.05, 0.08), mat_group=8,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="naginata_shaft", shader_type=4,
        base_color=(0.14, 0.14, 0.19, 1.0), shadow_tint=(0.44, 0.42, 0.60),
        spec_color=(0.88, 0.92, 1.0), rim_color=(0.78, 0.88, 1.0),
        roughness=0.24, metallic=0.64, rim_strength=0.46, normal_strength=0.0,
        outline_weight=0.64, outline_color=(0.06, 0.06, 0.10), mat_group=9,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="naginata_blade", shader_type=4, albedo_img=make_blade_texture("naginata"),
        shadow_tint=(0.52, 0.56, 0.74), spec_color=(1.0, 1.0, 1.0),
        rim_color=(0.84, 0.94, 1.0), roughness=0.11, metallic=0.92, rim_strength=0.58,
        normal_strength=0.0, outline_weight=0.66, outline_color=(0.08, 0.09, 0.14), mat_group=9,
    ))

    for p in build_anime_head_topology(skel, "face", "skin"):
        ch.add_part(p)
    for p in build_yoon_hair_v4(skel):
        ch.add_part(p)

    ch.add_part(build_unified_torso_neck(skel, "skin", y_lo=1.368, y_hi=1.454, n_rings=16, n_seg=44, bust_scale=0.0, name="neck_skin"))
    ch.add_part(build_unified_torso_neck(skel, "gothic_blazer", y_lo=0.865, y_hi=1.374, n_rings=48, n_seg=56,
                                         radial_offset=0.0055, bust_scale=0.92, waist_cinch=0.97, front_cut_v=0.062, name="blazer_torso"))
    ch.add_part(build_unified_torso_neck(skel, "stocking_band", y_lo=0.815, y_hi=0.895, n_rings=10, n_seg=40, radial_offset=0.002, bust_scale=0.0, name="under_shorts"))
    for p in _build_yoon_3d_collar_lapels_tie(skel):
        ch.add_part(p)

    for p in build_continuous_arm_and_hand(skel, -1.0, "blazer_sleeve", "blazer_sleeve", "skin",
                                           glove_split_t=0.96, sleeve_full=True, grip_weapon=True, white_cuff=True):
        ch.add_part(p)
    for p in build_continuous_arm_and_hand(skel, 1.0, "blazer_sleeve", "blazer_sleeve", "skin",
                                           glove_split_t=0.96, sleeve_full=True, grip_weapon=False, white_cuff=True):
        ch.add_part(p)

    b_pel = skel.name_to_idx["pelvis"]
    b_sf, b_sb = skel.name_to_idx["skirt_f"], skel.name_to_idx["skirt_b"]
    b_thr, b_thl = skel.name_to_idx["thigh_r"], skel.name_to_idx["thigh_l"]
    n_sr, n_sc = 16, 72
    n_pleats = 18
    sgp = np.zeros((n_sr, n_sc + 1, 3), dtype=np.float32)
    sgu = np.zeros((n_sr, n_sc + 1, 2), dtype=np.float32)
    for ri in range(n_sr):
        t = ri / float(n_sr - 1)
        y = 0.905 * (1.0 - t) + 0.672 * t
        rx = 0.156 + 0.068 * (t ** 0.92)
        rz = 0.114 + 0.058 * (t ** 0.92)
        for ci in range(n_sc + 1):
            u = ci / float(n_sc)
            th = (u - 0.5) * 2.0 * math.pi
            st, ct = math.sin(th), math.cos(th)
            pleat = 1.0 + (0.044 * (0.25 + 0.75 * t)) * math.cos(u * n_pleats * 2.0 * math.pi)
            sgp[ri, ci] = [st * rx * pleat, y, -0.005 + ct * rz * pleat]
            sgu[ri, ci] = [u, t]
    sv, su, str_ = _build_grid_mesh(sgp, sgu, cap_bottom=False, cap_top=False)
    sbi = np.zeros((len(sv), 4), dtype=np.int32)
    sbw = np.zeros((len(sv), 4), dtype=np.float32)
    for i, p in enumerate(sv):
        t = float(su[i, 1])
        b_dir = b_sf if p[2] >= 0 else b_sb
        b_leg = b_thl if p[0] >= 0 else b_thr
        w_leg = (t ** 1.3) * 0.28 * min(1.0, abs(p[0]) / 0.08)
        w_dir = t * 0.50
        w_pel = max(0.05, 1.0 - w_leg - w_dir)
        s_tot = w_pel + w_dir + w_leg
        sbi[i, 0], sbw[i, 0] = b_pel, w_pel / s_tot
        sbi[i, 1], sbw[i, 1] = b_dir, w_dir / s_tot
        sbi[i, 2], sbw[i, 2] = b_leg, w_leg / s_tot
    ch.add_part(e3d.MeshPart("pleated_skirt", sv, su, str_, "pleated_skirt", sbi, sbw,
                             sim_role="skirt", sim_grid_shape=(n_sr, n_sc + 1)))

    b_cl1, b_cl2 = skel.name_to_idx["cloth_l1"], skel.name_to_idx["cloth_l2"]
    b_cr1, b_cr2 = skel.name_to_idx["cloth_r1"], skel.name_to_idx["cloth_r2"]
    for side, b1, b2 in ((-1.0, b_cr1, b_cr2), (1.0, b_cl1, b_cl2)):
        nr_c, nc_c = 16, 14
        cgp = np.zeros((nr_c, nc_c, 3), dtype=np.float32)
        cgu = np.zeros((nr_c, nc_c, 2), dtype=np.float32)
        for ri in range(nr_c):
            t = ri / float(nr_c - 1)
            for ci in range(nc_c):
                u = ci / float(nc_c - 1)
                y_end = 0.52 - 0.10 * (u ** 0.7) + 0.05 * ((u - 0.55) ** 2)
                y = 0.892 * (1.0 - t) + y_end * t
                ang = math.radians(8.0 + 76.0 * u)
                sa, ca = math.sin(ang), math.cos(ang)
                tip_taper = 1.0 - 0.22 * (t ** 1.6) * abs(u - 0.52)
                rx = (0.150 + 0.088 * (t ** 1.05)) * tip_taper
                rz = (0.112 + 0.092 * (t ** 1.05)) * tip_taper
                cgp[ri, ci] = [side * ca * rx, y, -0.014 - sa * rz]
                cgu[ri, ci] = [u, t]
        cv, cu, ct = _build_grid_mesh(cgp, cgu, cap_bottom=False, cap_top=False, flip_winding=(side < 0))
        cbi, cbw = _chain_weights_by_param(cv[:, 1], [(0.44, b2), (0.68, b1), (0.89, b_pel)])
        ch.add_part(e3d.MeshPart(f"coattail_{int(side)}", cv, cu, ct, "blazer_sleeve", cbi, cbw,
                                 ao=_compute_ao_gradient(cv, 0.42, 0.90, 0.86, 1.0),
                                 sim_role="cloth_tail", sim_grid_shape=(nr_c, nc_c)))

    for side in (-1.0, 1.0):
        for p in build_continuous_leg_and_footwear(
            skel, side, "skin", "sheer_stocking", "leather_loafer",
            split_y=0.635, boot_style="heeled_loafer",
        ):
            ch.add_part(p)

    wx, wy, wz = -0.28, 0.81, 0.05
    b_wr, b_wt = skel.name_to_idx["weapon_root"], skel.name_to_idx["weapon_tassel"]
    sh_v, sh_u, sh_t = e3d.build_lofted_tube([
        (np.array([wx, wy - 0.76, wz], np.float32), 0.0135, 0.0135, 0.0, 0.0),
        (np.array([wx, wy + 0.00, wz], np.float32), 0.0145, 0.0145, 0.5, 0.0),
        (np.array([wx, wy + 0.78, wz], np.float32), 0.0165, 0.0165, 1.0, 0.0),
    ], n_seg=14)
    sbi, sbw = _single_weights(len(sh_v), b_wr)
    ch.add_part(e3d.MeshPart("naginata_shaft", sh_v, sh_u, sh_t, "naginata_shaft", sbi, sbw))

    for cy, rx_, ry_ in [(wy - 0.77, 0.019, 0.022), (wy + 0.75, 0.024, 0.018), (wy + 0.81, 0.020, 0.024)]:
        cv, cu, ct = e3d.build_uv_sphere((wx, cy, wz), rx_, ry_, rx_, 14, 10)
        cbi, cbw = _single_weights(len(cv), b_wr)
        ch.add_part(e3d.MeshPart(f"naginata_collar_{cy:.2f}", cv, cu, ct, "naginata_shaft", cbi, cbw))

    blade_2d = [
        (wx - 0.012, wy + 0.80), (wx - 0.016, wy + 0.99), (wx - 0.010, wy + 1.18),
        (wx + 0.012, wy + 1.35), (wx + 0.056, wy + 1.50), (wx + 0.044, wy + 1.32),
        (wx + 0.032, wy + 1.12), (wx + 0.024, wy + 0.93), (wx + 0.014, wy + 0.80),
    ]
    bv, bu, bt = e3d.build_extruded_blade(blade_2d, spine_offset_z=wz, max_half_thick=0.0105)
    bbi, bbw = _single_weights(len(bv), b_wr)
    ch.add_part(e3d.MeshPart("naginata_blade", bv, bu, bt, "naginata_blade", bbi, bbw))

    for ti, (xoff, zoff, y_l) in enumerate([(-0.022, 0.012, 0.36), (-0.034, 0.002, 0.40), (-0.028, -0.008, 0.34)]):
        tv, tu, ttr = e3d.build_ribbon_strand(
            [(wx + xoff * 0.45, wy + 0.75, wz + zoff * 0.5),
             (wx + xoff * 1.10, wy + 0.75 - y_l * 0.48, wz + zoff * 1.1),
             (wx + xoff * 1.32, wy + 0.75 - y_l, wz + zoff * 1.4)],
            [0.011, 0.018, 0.006], normal_dir=(0, 0, 1), n_cross=5,
        )
        tbi, tbw = _single_weights(len(tv), b_wt)
        ch.add_part(e3d.MeshPart(f"naginata_tassel_{ti}", tv, tu, ttr, "crimson_tassel", tbi, tbw))

    return ch
