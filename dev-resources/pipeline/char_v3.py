"""
Immortal Blades Tournament — Professional 3DCG Unified-Topology Anime Characters (v3.1)
Studio NPR anime sculpting & texturing calibrated directly against:
  - concept/face-stylization-template.png (front, 3/4, profile anime anatomy)
  - concept/characters.zip -> 1.png (Baek Yeon-hwa) & 2.jpg (Yoon Seol-rin)
  - Idolmaster (Xbox 360) / Persona 4 / Project Diva F / Koikatsu / Guilty Gear Xrd aesthetics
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
# 1. MATH, CURVE & SKINNING UTILITIES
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
    segs = []
    bidxs = []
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


# ============================================================================
# 2. ANIME HEAD TOPOLOGY & PIXIV FACE PAINTER (concept/face-stylization-template.png)
# ============================================================================
# Compact, youthful, refined bishoujo proportions matching face-stylization-template.png:
#   Crown: 1.662 | Brow: 1.568 | Eye center: 1.534 | Nose tip: 1.500 | Mouth: 1.474 | Chin: 1.434
#   Neck height reduced gracefully (1.355 -> 1.445) so head sits organically on shoulders!

FACE_Y_MIN = 1.420
FACE_Y_MAX = 1.675
FACE_ANG_SPAN = math.radians(96.0)


def _face_xy_to_uv(x: float, y: float, z: float) -> Tuple[float, float]:
    ang = math.atan2(x, max(0.018, z + 0.036))
    u = 0.5 + (ang / (2.0 * FACE_ANG_SPAN))
    v = (y - FACE_Y_MIN) / (FACE_Y_MAX - FACE_Y_MIN)
    return float(np.clip(u, 0.002, 0.998)), float(np.clip(v, 0.002, 0.998))


def _uv_to_px(u: float, v: float, W: int) -> Tuple[float, float]:
    return (u * W, (1.0 - v) * W)


def _face_world_to_px(x: float, y: float, z_approx: float, W: int) -> Tuple[float, float]:
    u, v = _face_xy_to_uv(x, y, z_approx)
    return _uv_to_px(u, v, W)


EXPRESSIONS = {
    #           eye_open lid_drop brow_tilt brow_y  mouth     eye_mode  blush_str
    "neutral": (1.00,    0.00,    0.000,    0.000, "poised",  "open",   0.52),
    "attack":  (0.90,    0.10,   -0.010,   -0.003, "shout",   "open",   0.45),
    "hurt":    (0.00,    0.00,    0.011,    0.004, "grimace", "wince",  0.88),
    "victory": (0.86,    0.15,   -0.003,    0.004, "smile",   "open",   0.72),
    "smirk":   (0.88,    0.13,   -0.004,    0.002, "smirk",   "open",   0.58),
    "fierce":  (0.92,    0.11,   -0.012,   -0.003, "grin",    "open",   0.48),
    "blink":   (0.00,    0.00,    0.000,   -0.001, "poised",  "blink",  0.52),
}


def paint_pixiv_face(
    skin: Tuple[int, int, int],
    iris_dark: Tuple[int, int, int],
    iris_main: Tuple[int, int, int],
    iris_glow: Tuple[int, int, int],
    brow_rgb: Tuple[int, int, int],
    lip_rgb: Tuple[int, int, int],
    lash_rgb: Tuple[int, int, int] = (28, 12, 20),
    blush_rgb: Tuple[int, int, int] = (242, 134, 138),
    eye_style: str = "baek",
    expression: str = "neutral",
    size: int = 1024,
) -> Tuple[Image.Image, Image.Image]:
    """
    Faithful Pixiv / Danbooru / Project Diva F anime face painter calibrated directly to
    concept/face-stylization-template.png!
    """
    eye_open, lid_drop, brow_tilt, brow_y, mouth_kind, eye_mode, blush_str = EXPRESSIONS[expression]
    W = size * 2
    img = Image.new("RGBA", (W, W), (*skin, 255))

    ilm_r = Image.new("L", (W, W), 0)
    ilm_g = Image.new("L", (W, W), 128)
    ilm_b = Image.new("L", (W, W), 0)

    def P(x, y, z=0.088):
        return _face_world_to_px(x, y, z, W)

    px_m = W / (FACE_Y_MAX - FACE_Y_MIN)

    # --- 1. Delicate warm forehead bang-shadow & subtle under-lip tone (clean porcelain center!)
    grad_layer = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad_layer)
    bang_sh = (int(skin[0] * 0.89), int(skin[1] * 0.77), int(skin[2] * 0.77), 88)
    x0, y0 = P(-0.095, 1.665, 0.06)
    x1, y1 = P(0.095, 1.584, 0.088)
    gd.rectangle([x0, y0, x1, y1], fill=bang_sh)
    for k in range(-5, 6):
        bx, by = P(k * 0.0135, 1.585, 0.088)
        tip_len = (0.011 + 0.006 * ((k * 5 + 2) % 3)) * px_m
        hw = 0.0068 * px_m
        gd.polygon([(bx - hw, by), (bx + hw, by), (bx, by + tip_len)], fill=bang_sh)
    # Soft rosy warmth on temples/outer cheeks & under jaw
    nx0, ny0 = P(-0.085, 1.438, 0.06)
    nx1, ny1 = P(0.085, 1.420, 0.06)
    gd.rectangle([nx0, ny0, nx1, ny1], fill=(int(skin[0] * 0.88), int(skin[1] * 0.75), int(skin[2] * 0.76), 90))
    grad_layer = grad_layer.filter(ImageFilter.GaussianBlur(radius=0.0038 * px_m))
    img = Image.alpha_composite(img, grad_layer)

    # --- 2. Localized Soft Peach-Coral Cheek Blush (strictly on outer cheeks, NEVER muddying the nose bridge!)
    blush = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    bd = ImageDraw.Draw(blush)
    for s in (-1, 1):
        bx, by = P(s * 0.044, 1.504, 0.075)
        rx, ry = 0.0165 * px_m, 0.0085 * px_m
        alpha_b = int(78 * blush_str)
        bd.ellipse([bx - rx, by - ry, bx + rx, by + ry], fill=(*blush_rgb, alpha_b))
    if expression == "hurt":
        bx, by = P(0.0, 1.505, 0.092)
        bd.ellipse([bx - 0.025 * px_m, by - 0.006 * px_m, bx + 0.025 * px_m, by + 0.006 * px_m],
                   fill=(*blush_rgb, 68))
    blush = blush.filter(ImageFilter.GaussianBlur(radius=0.0052 * px_m))
    img = Image.alpha_composite(img, blush)

    # Delicate fine anime cheek blush hatch lines (strictly localized on cheeks, like template!)
    hatch = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hatch)
    hatch_alpha = int(74 * blush_str)
    for s in (-1, 1):
        for k in range(5):
            hx, hy = P(s * (0.036 + 0.0044 * k), 1.505, 0.078)
            dx = 0.0022 * px_m
            dy = 0.0038 * px_m
            hd.line([(hx - dx, hy + dy), (hx + dx, hy - dy)],
                    fill=(226, 102, 114, hatch_alpha), width=max(2, int(0.00075 * px_m)))
    img = Image.alpha_composite(img, hatch)

    # --- 3. Large Expressive Luminous Pixiv/Template Anime Eyes!
    ov = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    dr_ilm = ImageDraw.Draw(ilm_r)
    db_ilm = ImageDraw.Draw(ilm_b)

    # Exact face-stylization-template.png golden proportions: wider spacing, sleek almond aperture, FULL tall jewel iris!
    xi = 0.0178
    xo = 0.0628
    yc = 1.533
    ts = np.linspace(0.0, 1.0, 64)

    eye_h_mult = 0.94 if eye_style == "baek" else 0.90
    outer_lift = 0.0046 if eye_style == "baek" else 0.0034

    for s in (-1, 1):
        xs = s * (xi + ts * (xo - xi))
        zs = 0.087 - 0.017 * (ts ** 1.55)
        tilt = outer_lift + (-brow_tilt * 0.26)
        base_y = yc - 0.002 + tilt * ts
        # Sleek anime almond aperture: iris rises ALL THE WAY under upper lash (ZERO empty grey hood!)
        h_up = 0.0182 * eye_h_mult * eye_open
        h_lo = 0.0078 * eye_h_mult * max(eye_open, 0.0)
        up_y = base_y + h_up * (np.sin(np.pi * (ts ** 0.65)) ** 0.56)
        lo_y = base_y - h_lo * (np.sin(np.pi * (ts ** 0.88)) ** 0.88)

        up_pts = [P(x, y, z) for x, y, z in zip(xs, up_y, zs)]
        lo_pts = [P(x, y, z) for x, y, z in zip(xs, lo_y, zs)]

        if eye_mode == "open":
            eye_poly = up_pts + lo_pts[::-1]
            db_ilm.polygon(eye_poly, fill=250)

            eye_mask = Image.new("L", (W, W), 0)
            ImageDraw.Draw(eye_mask).polygon(eye_poly, fill=255)
            patch = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            pd = ImageDraw.Draw(patch)

            # Bright clean pearlescent sclera + ONLY a razor-thin translucent lilac lid shadow (2.5px)!
            pd.polygon(eye_poly, fill=(254, 252, 255, 255))
            sh_poly = up_pts + [(p[0], p[1] + 0.0028 * px_m) for p in up_pts[::-1]]
            pd.polygon(sh_poly, fill=(216, 208, 228, 110))

            # TALL LUMINOUS JEWEL IRIS filling full vertical eye height (top tucked cleanly behind upper lash!)
            icx = s * (xi + 0.49 * (xo - xi))
            icy = yc + 0.0044 * eye_open
            irx = 0.0108
            iry = 0.0176
            cxp, cyp = P(icx, icy, 0.083)
            rxp = irx * px_m * 0.94
            ryp = iry * px_m

            ir_mask = Image.new("L", (W, W), 0)
            ImageDraw.Draw(ir_mask).ellipse([cxp - rxp, cyp - ryp, cxp + rxp, cyp + ryp], fill=255)

            top_y = int(max(0, cyp - ryp - 2))
            bot_y = int(min(W - 1, cyp + ryp + 2))
            ys_arr = np.arange(W, dtype=np.float32)
            tv = np.clip((ys_arr - top_y) / max(1.0, bot_y - top_y), 0.0, 1.0)[:, None]
            t_hi = np.maximum(0.0, (tv - 0.44) / 0.56)
            t_lo = np.clip(tv / 0.44, 0.0, 1.0)
            c_dk = np.array(iris_dark, dtype=np.float32)
            c_mn = np.array(iris_main, dtype=np.float32)
            c_gl = np.array(iris_glow, dtype=np.float32)
            col_ramp = np.where(
                tv < 0.44,
                c_dk + (c_mn - c_dk) * (t_lo ** 0.85),
                c_mn + (c_gl - c_mn) * (t_hi ** 1.05),
            )
            grad_rgb = np.repeat(col_ramp[:, None, :], W, axis=1).astype(np.uint8)
            patch.paste(Image.fromarray(grad_rgb, "RGB").convert("RGBA"), (0, 0), ir_mask)

            # Radiant jewel lower U-crescent glow (iconic face-stylization-template.png sparkle!)
            cres = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            cd = ImageDraw.Draw(cres)
            cd.ellipse(
                [cxp - rxp * 0.72, cyp + ryp * 0.14, cxp + rxp * 0.72, cyp + ryp * 0.86],
                fill=(*iris_glow, 225),
            )
            cres = cres.filter(ImageFilter.GaussianBlur(radius=0.0022 * px_m))
            cres_masked = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            cres_masked.paste(cres, (0, 0), ir_mask)
            patch = Image.alpha_composite(patch, cres_masked)
            pd = ImageDraw.Draw(patch)

            # Crisp deep limbal ring
            pd.ellipse(
                [cxp - rxp, cyp - ryp, cxp + rxp, cyp + ryp],
                outline=(*iris_dark, 255),
                width=max(2, int(0.0020 * px_m)),
            )

            # Clean refined pupil (27% width -> rich jewel color shines vibrantly!)
            pr = 0.25 if expression in ("attack", "fierce") else 0.29
            py_off = ryp * 0.06
            pd.ellipse(
                [cxp - rxp * (pr + 0.07), cyp - ryp * (pr * 1.15 + 0.07) + py_off,
                 cxp + rxp * (pr + 0.07), cyp + ryp * (pr * 1.15 + 0.07) + py_off],
                fill=(*iris_dark, 200),
            )
            pd.ellipse(
                [cxp - rxp * pr, cyp - ryp * pr * 1.10 + py_off, cxp + rxp * pr, cyp + ryp * pr * 1.10 + py_off],
                fill=(22, 10, 18, 255),
            )

            # Subtle tinted shadow band right along upper lash border (NOT muddy grey!)
            top_sh = up_pts + [(p[0], p[1] + 0.0040 * px_m) for p in up_pts[::-1]]
            pd.polygon(top_sh, fill=(*iris_dark, 115))

            # TWIN CRISP ANIME CATCHLIGHTS (exact face-stylization-template.png!)
            hx1 = cxp - rxp * 0.38
            hy1 = cyp - ryp * 0.12
            pd.ellipse(
                [hx1 - rxp * 0.24, hy1 - ryp * 0.20, hx1 + rxp * 0.24, hy1 + ryp * 0.20],
                fill=(255, 255, 255, 255),
            )
            hx2 = cxp + rxp * 0.36
            hy2 = cyp + ryp * 0.38
            pd.ellipse(
                [hx2 - rxp * 0.12, hy2 - ryp * 0.11, hx2 + rxp * 0.12, hy2 + ryp * 0.11],
                fill=(255, 255, 255, 245),
            )

            ov.paste(patch, (0, 0), eye_mask)

            # Bold Sleek Tapered Upper Eyelash Arch + Winged Outer Flick!
            thick_arr = np.interp(ts, [0.0, 0.20, 0.62, 0.90, 1.0], [0.0014, 0.0044, 0.0062, 0.0050, 0.0026]) * (1.0 + lid_drop * 1.25)
            outer_up = [P(x, y + th, z) for x, y, z, th in zip(xs, up_y, zs, thick_arr)]
            flick_pt = P(s * (xo + 0.0085), up_y[-1] + 0.0034 + max(0.0, -brow_tilt) * 0.2, zs[-1] - 0.003)
            lash_poly = up_pts + [flick_pt] + outer_up[::-1]
            d.polygon(lash_poly, fill=(*lash_rgb, 255))
            db_ilm.polygon(lash_poly, fill=255)

            # Delicate outer lash wing accent
            f2_base = P(s * (xo - 0.002), up_y[-5] + 0.0025, zs[-5])
            f2_tip = P(s * (xo + 0.0075), up_y[-5] + 0.0062, zs[-5] - 0.002)
            d.line([f2_base, f2_tip], fill=(*lash_rgb, 245), width=max(2, int(0.0013 * px_m)))
            db_ilm.line([f2_base, f2_tip], fill=255, width=max(2, int(0.0015 * px_m)))

            # Delicate lower lash line (crisp outer 2/3, soft open inner corner — exact template!)
            lo_seg = [P(x, y, z) for x, y, z in zip(xs[16:-3], lo_y[16:-3], zs[16:-3])]
            d.line(lo_seg, fill=(*lash_rgb, 230), width=max(2, int(0.0015 * px_m)))
            db_ilm.line(lo_seg, fill=235, width=max(2, int(0.0018 * px_m)))

            # Iconic Crisp Double-Eyelid Crease Line cleanly above upper lash arch!
            cr_ts = ts[5:-4]
            cr_xs = s * (xi + cr_ts * (xo - xi))
            cr_zs = 0.087 - 0.016 * (cr_ts ** 1.55)
            cr_ys = up_y[5:-4] + 0.0062 + 0.0024 * np.sin(np.pi * cr_ts)
            cr_pts = [P(x, y, z) for x, y, z in zip(cr_xs, cr_ys, cr_zs)]
            crease_col = (int(skin[0] * 0.52), int(skin[1] * 0.34), int(skin[2] * 0.38), 220)
            d.line(cr_pts, fill=crease_col, width=max(2, int(0.00105 * px_m)))
            db_ilm.line(cr_pts, fill=210, width=max(2, int(0.0013 * px_m)))

        elif eye_mode == "blink":
            cl_y = yc - 0.002 + 0.0026 * ts - 0.0050 * np.sin(np.pi * ts)
            cl_pts = [P(x, y, z) for x, y, z in zip(xs, cl_y, zs)]
            thick_c = np.interp(ts, [0, 0.5, 1.0], [0.0016, 0.0048, 0.0022])
            out_c = [P(x, y + th, z) for x, y, z, th in zip(xs, cl_y, zs, thick_c)]
            fl_c = P(s * (xo + 0.0072), cl_y[-1] + 0.0026, zs[-1] - 0.002)
            d.polygon(cl_pts + [fl_c] + out_c[::-1], fill=(*lash_rgb, 255))
            db_ilm.polygon(cl_pts + [fl_c] + out_c[::-1], fill=255)
            cr_pts = [P(x, y + 0.0072, z) for x, y, z in zip(xs[8:-6], cl_y[8:-6], zs[8:-6])]
            d.line(cr_pts, fill=(int(skin[0] * 0.58), int(skin[1] * 0.38), int(skin[2] * 0.42), 185),
                   width=max(2, int(0.00095 * px_m)))

        else:  # wince
            mid_x = s * (xi + 0.35 * (xo - xi))
            p_top = P(s * (xo - 0.002), yc + 0.012, 0.076)
            p_mid = P(mid_x, yc - 0.001, 0.085)
            p_bot = P(s * (xo - 0.002), yc - 0.011, 0.076)
            d.line([p_top, p_mid, p_bot], fill=(*lash_rgb, 255), width=max(3, int(0.0040 * px_m)))
            db_ilm.line([p_top, p_mid, p_bot], fill=255, width=max(3, int(0.0045 * px_m)))

        # --- Graceful Arched Anime Eyebrows (visible cleanly above lid crease!)
        bt = np.linspace(0.0, 1.0, 28)
        bxs = s * ((xi - 0.003) + bt * (xo - xi + 0.006))
        bzs = 0.088 - 0.016 * (bt ** 1.5)
        bys = (
            yc + 0.0325 + brow_y
            + brow_tilt * (0.5 - bt) * 1.15
            + 0.0052 * np.sin(np.pi * (bt ** 0.72))
        )
        b_thick = np.interp(bt, [0.0, 0.20, 0.65, 1.0], [0.0015, 0.0026, 0.0020, 0.0008])
        b_lo = [P(x, y, z) for x, y, z in zip(bxs, bys, bzs)]
        b_hi = [P(x, y + th, z) for x, y, z, th in zip(bxs, bys, bzs, b_thick)]
        d.polygon(b_lo + b_hi[::-1], fill=(*brow_rgb, 245))
        db_ilm.polygon(b_lo + b_hi[::-1], fill=240)

    # --- 4. Minimalist Dainty Anime Nose (delicate soft comma shadow + tiny tip dot matching template!)
    n_sh_col = (int(skin[0] * 0.82), int(skin[1] * 0.64), int(skin[2] * 0.66), 140)
    n_ink_col = (int(skin[0] * 0.54), int(skin[1] * 0.35), int(skin[2] * 0.38), 195)
    p_ntop = P(0.0010, 1.5055, 0.096)
    p_ntip = P(0.0002, 1.5005, 0.100)
    p_nwing = P(0.0038, 1.4998, 0.096)
    p_nbot = P(-0.0006, 1.4982, 0.096)
    d.polygon([p_ntop, p_nwing, p_nbot, p_ntip], fill=n_sh_col)
    d.line([p_ntop, p_ntip, p_nbot], fill=n_ink_col, width=max(2, int(0.00080 * px_m)))
    db_ilm.line([p_ntop, p_ntip, p_nbot], fill=175, width=max(2, int(0.00095 * px_m)))
    ntx, nty = P(-0.0012, 1.502, 0.100)
    dr_ilm.ellipse([ntx - 0.002 * px_m, nty - 0.0026 * px_m, ntx + 0.002 * px_m, nty + 0.0026 * px_m], fill=170)

    # --- 5. Expressive Compact Anime Mouth & Glossy Lips (sitting naturally close beneath nose!)
    my = 1.474
    lip_line = (int(lip_rgb[0] * 0.44), int(lip_rgb[1] * 0.28), int(lip_rgb[2] * 0.32), 245)

    if mouth_kind == "poised":
        mt = np.linspace(-1.0, 1.0, 28)
        mxs = mt * 0.0148
        mys = my + 0.0015 * (mt ** 2) - 0.0005 * np.exp(-((mt * 3.0) ** 2))
        m_pts = [P(x, y, 0.089) for x, y in zip(mxs, mys)]
        lp_c = P(0.0, my - 0.0034, 0.090)
        d.ellipse([lp_c[0] - 0.0095 * px_m, lp_c[1] - 0.0026 * px_m, lp_c[0] + 0.0095 * px_m, lp_c[1] + 0.0026 * px_m],
                  fill=(*lip_rgb, 118))
        d.line(m_pts[:12], fill=lip_line, width=max(2, int(0.0013 * px_m)))
        d.line(m_pts[15:], fill=lip_line, width=max(2, int(0.0013 * px_m)))
        d.line(m_pts[11:16], fill=(*lip_line[:3], 150), width=max(1, int(0.0008 * px_m)))
        db_ilm.line(m_pts, fill=225, width=max(2, int(0.0015 * px_m)))
        d.ellipse([lp_c[0] - 0.0036 * px_m, lp_c[1] - 0.0009 * px_m, lp_c[0] + 0.0022 * px_m, lp_c[1] + 0.0008 * px_m],
                  fill=(255, 242, 244, 170))
        dr_ilm.ellipse([lp_c[0] - 0.008 * px_m, lp_c[1] - 0.0024 * px_m, lp_c[0] + 0.008 * px_m, lp_c[1] + 0.0024 * px_m], fill=205)
        d.line([P(-0.0040, my - 0.0066, 0.088), P(0.0040, my - 0.0066, 0.088)],
               fill=(int(skin[0] * 0.74), int(skin[1] * 0.56), int(skin[2] * 0.58), 135), width=max(2, int(0.00085 * px_m)))

    elif mouth_kind == "smirk":
        mt = np.linspace(-1.0, 1.0, 30)
        mxs = mt * 0.0162
        mys = my + 0.0010 * mt + 0.0032 * (mt ** 2)
        m_pts = [P(x, y, 0.089) for x, y in zip(mxs, mys)]
        lp_c = P(0.001, my - 0.0030, 0.090)
        d.ellipse([lp_c[0] - 0.0105 * px_m, lp_c[1] - 0.0026 * px_m, lp_c[0] + 0.0105 * px_m, lp_c[1] + 0.0026 * px_m],
                  fill=(*lip_rgb, 130))
        d.line(m_pts, fill=lip_line, width=max(2, int(0.0014 * px_m)))
        db_ilm.line(m_pts, fill=238, width=max(2, int(0.0016 * px_m)))
        d.ellipse([lp_c[0] - 0.0038 * px_m, lp_c[1] - 0.0009 * px_m, lp_c[0] + 0.0028 * px_m, lp_c[1] + 0.0009 * px_m],
                  fill=(255, 242, 245, 175))
        dr_ilm.ellipse([lp_c[0] - 0.0085 * px_m, lp_c[1] - 0.0024 * px_m, lp_c[0] + 0.0085 * px_m, lp_c[1] + 0.0024 * px_m], fill=210)

    elif mouth_kind in ("smile", "grin"):
        mt = np.linspace(-1.0, 1.0, 28)
        w_m = 0.0172 if mouth_kind == "smile" else 0.0190
        up_m = [P(t * w_m, my + 0.0024 * (t ** 2) + (0.0014 if mouth_kind == "grin" else 0.0004), 0.089) for t in mt]
        lo_m = [P(t * w_m, my - 0.0066 * (1.0 - t ** 2) + 0.0016 * (t ** 2), 0.089) for t in mt]
        poly = up_m + lo_m[::-1]
        d.polygon(poly, fill=(182, 68, 84, 255))
        teeth_lo = [P(t * w_m * 0.88, my - 0.0018 * (1.0 - t ** 2) + 0.0016 * (t ** 2), 0.089) for t in mt]
        d.polygon(up_m + teeth_lo[::-1], fill=(252, 248, 250, 255))
        d.line(up_m, fill=lip_line, width=max(2, int(0.0015 * px_m)))
        d.line(lo_m[4:-4], fill=(*lip_line[:3], 210), width=max(2, int(0.0011 * px_m)))
        db_ilm.polygon(poly, fill=245)

    elif mouth_kind == "shout":
        mt = np.linspace(-1.0, 1.0, 30)
        w_m = 0.0165
        up_m = [P(t * w_m, my + 0.0044 * (1.0 - t ** 2), 0.089) for t in mt]
        lo_m = [P(t * w_m, my - 0.0115 * (1.0 - 0.88 * t ** 2), 0.089) for t in mt]
        poly = up_m + lo_m[::-1]
        d.polygon(poly, fill=(136, 36, 56, 255))
        t_up = [P(t * w_m * 0.72, my - 0.0042 - 0.0014 * (t ** 2), 0.089) for t in mt]
        t_lo = [P(t * w_m * 0.72, my - 0.0110 * (1.0 - 0.85 * t ** 2), 0.089) for t in mt]
        d.polygon(t_up + t_lo[::-1], fill=(228, 110, 120, 255))
        th_lo = [P(t * w_m * 0.82, my + 0.0014 * (1.0 - t ** 2), 0.089) for t in mt]
        d.polygon(up_m + th_lo[::-1], fill=(252, 248, 250, 255))
        d.line(up_m, fill=lip_line, width=max(2, int(0.0016 * px_m)))
        d.line(lo_m, fill=lip_line, width=max(2, int(0.0013 * px_m)))
        db_ilm.polygon(poly, fill=250)

    else:  # grimace
        mt = np.linspace(-1.0, 1.0, 28)
        m_pts = [P(t * 0.0155, my - 0.0012 + 0.0022 * math.cos(t * math.pi * 1.5), 0.089) for t in mt]
        d.line(m_pts, fill=lip_line, width=max(2, int(0.0017 * px_m)))
        db_ilm.line(m_pts, fill=240, width=max(2, int(0.0020 * px_m)))

    img = Image.alpha_composite(img, ov)
    ilm = Image.merge("RGB", (ilm_r, ilm_g, ilm_b))
    return (
        img.resize((size, size), Image.Resampling.LANCZOS),
        ilm.resize((size, size), Image.Resampling.LANCZOS),
    )


def build_anime_head_topology(skel: e3d.Skeleton, mat_face: str, mat_skin: str) -> List[e3d.MeshPart]:
    """
    Compact, graceful anime bishoujo head matching concept/face-stylization-template.png
    in front, 3/4, and side profile! Chin at y=1.434, crown at y=1.662 (natural feminine neck length!).
    """
    b_hd = skel.name_to_idx["head"]
    b_nk = skel.name_to_idx["neck"]

    n_rings = 72
    n_seg = 64
    y_stops = np.array([
        1.434, 1.438, 1.445, 1.454, 1.466, 1.480, 1.495, 1.512, 1.530,
        1.550, 1.572, 1.596, 1.622, 1.644, 1.656, 1.662
    ], dtype=np.float32)
    # Soft wide bishoujo cheeks -> gentle tapered oval jawline -> dainty softly-rounded chin!
    rx_stops = np.array([
        0.005, 0.018, 0.033, 0.048, 0.061, 0.071, 0.077, 0.081, 0.083,
        0.084, 0.084, 0.083, 0.077, 0.059, 0.035, 0.003
    ], dtype=np.float32)
    zf_stops = np.array([
        0.054, 0.076, 0.085, 0.087, 0.086, 0.088, 0.089, 0.088, 0.087,
        0.086, 0.089, 0.090, 0.084, 0.066, 0.040, 0.000
    ], dtype=np.float32)
    zb_stops = np.array([
        -0.022, -0.028, -0.038, -0.052, -0.064, -0.075, -0.084, -0.092, -0.098,
        -0.102, -0.104, -0.102, -0.094, -0.075, -0.045, -0.004
    ], dtype=np.float32)

    ys = np.linspace(1.434, 1.662, n_rings, dtype=np.float32)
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
            cheek_full = 1.0 + 0.045 * (front_mask ** 2) * math.exp(-((y - 1.505) / 0.036) ** 2)
            jaw_taper = 1.0 - 0.07 * max(0.0, -ct) * math.exp(-((y - 1.468) / 0.030) ** 2)

            x = st * rx * cheek_full * jaw_taper
            z = zc + ct * rz

            if ct > 0.1:
                # 1. Dainty upturned anime nose (template top-right!)
                nose_x = math.exp(-((x / 0.011) ** 2))
                nose_tip = math.exp(-(((y - 1.501) / 0.0082) ** 2)) * 0.0140
                nose_bridge = math.exp(-(((y - 1.516) / 0.013) ** 2)) * 0.0045
                philtrum = -math.exp(-(((y - 1.486) / 0.0055) ** 2)) * 0.0028 * math.exp(-((x / 0.013) ** 2))
                # 2. Delicate anime lips in profile
                lip_x = math.exp(-((x / 0.016) ** 2))
                up_lip = math.exp(-(((y - 1.478) / 0.0038) ** 2)) * 0.0038 * lip_x
                mouth_cleft = -math.exp(-(((y - 1.473) / 0.0028) ** 2)) * 0.0022 * lip_x
                lo_lip = math.exp(-(((y - 1.467) / 0.0042) ** 2)) * 0.0032 * lip_x
                chin_dip = -math.exp(-(((y - 1.456) / 0.0055) ** 2)) * 0.0022 * math.exp(-((x / 0.020) ** 2))
                # 3. Gentle eye recess
                eye_rec = 0.0
                for s in (-1.0, 1.0):
                    ex = (x - s * 0.036) / 0.019
                    ey = (y - 1.535) / 0.015
                    eye_rec -= 0.0030 * math.exp(-(ex * ex + ey * ey))
                z += (nose_x * (nose_tip + nose_bridge) + philtrum + up_lip + mouth_cleft + lo_lip + chin_dip + eye_rec) * (ct ** 2)

            grid_pos[ri, ci] = [x, y, z]
            u_f, v_f = _face_xy_to_uv(x, y, z)
            grid_uv[ri, ci] = [u_f, v_f]

            en = np.array([x / 0.10, (y - 1.542) / 0.135, (z + 0.012) / 0.105], dtype=np.float32)
            en /= (np.linalg.norm(en) + 1e-8)
            grid_cn[ri, ci] = en

    verts, uvs, tris = _build_grid_mesh(grid_pos, grid_uv, cap_bottom=True, cap_top=True, flip_winding=True)
    cn_body = grid_cn.reshape(-1, 3)
    custom_n = np.vstack([cn_body, np.array([[0.0, -0.82, 0.57]], np.float32), np.array([[0.0, 1.0, 0.0]], np.float32)])
    geom_n, _ = e3d.compute_normals_and_tangents(verts, uvs, tris)
    front_w = _smoothstep(-0.02, 0.03, verts[:, 2])[:, None]
    final_cn = custom_n * (0.38 + 0.56 * front_w) + geom_n * (0.62 - 0.56 * front_w)
    final_cn /= (np.linalg.norm(final_cn, axis=1, keepdims=True) + 1e-8)

    bi, bw = _chain_weights_by_param(verts[:, 1], [(1.422, b_nk), (1.448, b_hd)])
    ao = np.where(verts[:, 1] < 1.446, 0.88, 1.0).astype(np.float32)

    parts = [e3d.MeshPart("anime_head", verts, uvs, tris, mat_face, bi, bw, ao=ao, custom_normals=final_cn)]

    for side, sname in ((-1.0, "r"), (1.0, "l")):
        ev, eu, et = e3d.build_uv_sphere(
            (side * 0.083, 1.512, -0.012), 0.011, 0.028, 0.018, n_u=16, n_v=14,
            deform_fn=lambda x, y, z, u, v, s=side: (
                x + s * (0.004 * (y / 0.028) - 0.005 * max(0.0, -z / 0.018)),
                y - 0.003 * (z / 0.018),
                z - 0.004 * abs(y / 0.028),
            ),
        )
        ebi, ebw = _single_weights(len(ev), b_hd)
        parts.append(e3d.MeshPart(f"ear_{sname}", ev, eu, et, mat_skin, ebi, ebw, ao=np.full((len(ev),), 0.90, np.float32)))

    return parts


# ============================================================================
# 3. UNIFIED CONTINUOUS FEMALE ANIME BODY TOPOLOGY
# ============================================================================

def build_unified_torso_neck(skel: e3d.Skeleton, mat_name: str, y_lo: float = 0.84, y_hi: float = 1.452,
                             n_rings: int = 56, n_seg: int = 48, radial_offset: float = 0.0,
                             bust_scale: float = 1.0, name: str = "unified_torso") -> e3d.MeshPart:
    ys = np.linspace(y_lo, y_hi, n_rings, dtype=np.float32)
    y_k = np.array([
        0.840, 0.875, 0.915, 0.960, 1.010, 1.060, 1.115, 1.165,
        1.215, 1.255, 1.295, 1.328, 1.352, 1.372, 1.405, 1.442, 1.458
    ], dtype=np.float32)
    rx_k = np.array([
        0.132, 0.146, 0.150, 0.134, 0.106, 0.095, 0.106, 0.118,
        0.125, 0.132, 0.148, 0.156, 0.112, 0.043, 0.038, 0.037, 0.036
    ], dtype=np.float32)
    rzf_k = np.array([
        0.088, 0.094, 0.094, 0.088, 0.076, 0.072, 0.078, 0.086,
        0.092, 0.090, 0.080, 0.068, 0.056, 0.041, 0.038, 0.037, 0.035
    ], dtype=np.float32)
    rzb_k = np.array([
        0.098, 0.110, 0.108, 0.094, 0.076, 0.068, 0.074, 0.082,
        0.088, 0.088, 0.084, 0.074, 0.060, 0.043, 0.040, 0.039, 0.037
    ], dtype=np.float32)
    zc_k = np.array([
        -0.008, -0.010, -0.006, 0.002, 0.008, 0.010, 0.006, 0.002,
        0.000, -0.002, -0.004, -0.006, -0.008, -0.010, -0.011, -0.012, -0.012
    ], dtype=np.float32)

    rxs = np.interp(ys, y_k, rx_k) + radial_offset
    rzfs = np.interp(ys, y_k, rzf_k) + radial_offset
    rzbs = np.interp(ys, y_k, rzb_k) + radial_offset
    zcs = np.interp(ys, y_k, zc_k)

    grid_p = np.zeros((n_rings, n_seg + 1, 3), dtype=np.float32)
    grid_uv = np.zeros((n_rings, n_seg + 1, 2), dtype=np.float32)

    for ri, y in enumerate(ys):
        rx, rzf, rzb, zc = float(rxs[ri]), float(rzfs[ri]), float(rzbs[ri]), float(zcs[ri])
        v_coord = (y - y_lo) / max(1e-5, y_hi - y_lo)
        for ci in range(n_seg + 1):
            u = ci / float(n_seg)
            th = (u - 0.5) * 2.0 * math.pi
            st, ct = math.sin(th), math.cos(th)
            rz = rzf if ct >= 0 else rzb
            x = st * rx
            z = zc + ct * rz

            if ct > 0.05 and 1.15 < y < 1.32:
                by = (y - 1.228) / 0.048
                lobe_l = math.exp(-(((x - 0.058) / 0.050) ** 2 + (by ** 2) * 1.15))
                lobe_r = math.exp(-(((x + 0.058) / 0.050) ** 2 + (by ** 2) * 1.15))
                drop = 1.0 + 0.22 * math.exp(-(((y - 1.205) / 0.025) ** 2))
                bust_push = (lobe_l + lobe_r) * 0.048 * bust_scale * drop * (ct ** 0.7)
                valley = -0.008 * bust_scale * math.exp(-((x / 0.018) ** 2 + ((y - 1.232) / 0.036) ** 2))
                z += bust_push + valley

            if ct < -0.1 and 0.84 < y < 0.98:
                gy = (y - 0.905) / 0.052
                gl = math.exp(-(((x - 0.062) / 0.056) ** 2 + gy * gy))
                gr = math.exp(-(((x + 0.062) / 0.056) ** 2 + gy * gy))
                z -= (gl + gr) * 0.022 * ((-ct) ** 0.8)

            if ct > 0.2 and 1.31 < y < 1.355:
                clav = math.exp(-(((y - 1.336) / 0.009) ** 2)) * math.exp(-(((abs(x) - 0.062) / 0.042) ** 2))
                z += clav * 0.005

            grid_p[ri, ci] = [x, y, z]
            grid_uv[ri, ci] = [u, v_coord]

    verts, uvs, tris = _build_grid_mesh(grid_p, grid_uv, cap_bottom=True, cap_top=True)
    b_pel = skel.name_to_idx["pelvis"]
    b_sp = skel.name_to_idx["spine_lower"]
    b_ch = skel.name_to_idx["chest"]
    b_nk = skel.name_to_idx["neck"]
    b_hd = skel.name_to_idx["head"]
    bi, bw = _chain_weights_by_param(
        verts[:, 1],
        [(0.91, b_pel), (1.05, b_sp), (1.22, b_ch), (1.362, b_nk), (1.442, b_hd)],
    )
    ao = _compute_ao_gradient(verts, y_lo, y_hi, 0.88, 1.0)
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
    grip_weapon: bool = False,
) -> List[e3d.MeshPart]:
    sname = "r" if side < 0 else "l"
    b_ua = skel.name_to_idx[f"upper_arm_{sname}"]
    b_fa = skel.name_to_idx[f"forearm_{sname}"]
    b_hd = skel.name_to_idx[f"hand_{sname}"]

    p_root = np.array([side * 0.118, 1.316, -0.004], dtype=np.float32)
    p_sh = np.array(skel.bones[b_ua].head, dtype=np.float32)
    p_el = np.array(skel.bones[b_fa].head, dtype=np.float32)
    p_wr = np.array(skel.bones[b_hd].head, dtype=np.float32)
    p_ha = np.array(skel.bones[b_hd].tail, dtype=np.float32)

    ctrl = np.array([
        p_root,
        p_sh + np.array([0.0, 0.005, 0.0], dtype=np.float32),
        p_sh * 0.52 + p_el * 0.48,
        p_el,
        p_el * 0.52 + p_wr * 0.48,
        p_wr,
    ], dtype=np.float32)
    spine = _catmull_rom(ctrl, samples_per_seg=7)
    n_pts = len(spine)
    ts = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)

    t_stops = np.array([0.00, 0.12, 0.24, 0.42, 0.56, 0.72, 0.88, 1.00], dtype=np.float32)
    rad_a = np.array([0.052, 0.048, 0.041, 0.036, 0.032, 0.033, 0.026, 0.021], dtype=np.float32)
    rad_b = np.array([0.050, 0.046, 0.040, 0.035, 0.032, 0.032, 0.024, 0.019], dtype=np.float32)
    if sleeve_full:
        rad_a = rad_a + np.array([-0.004, 0.001, 0.004, 0.005, 0.005, 0.005, 0.006, 0.007], dtype=np.float32)
        rad_b = rad_b + np.array([-0.004, 0.001, 0.004, 0.005, 0.005, 0.005, 0.006, 0.007], dtype=np.float32)

    ra = np.interp(ts, t_stops, rad_a)
    rb = np.interp(ts, t_stops, rad_b)
    split_i = max(2, min(n_pts - 2, int(round(glove_split_t * (n_pts - 1)))))
    n_seg = 24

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

    def make_arm_segment(i0: int, i1: int, mat_n: str, part_name: str, rad_boost: float = 0.0, puff: bool = False):
        nr = i1 - i0 + 1
        gp = np.zeros((nr, n_seg + 1, 3), dtype=np.float32)
        guv = np.zeros((nr, n_seg + 1, 2), dtype=np.float32)
        for ri in range(nr):
            gi = i0 + ri
            p = spine[gi]
            a_r = float(ra[gi]) + rad_boost
            b_r = float(rb[gi]) + rad_boost
            if puff:
                lt = ri / max(1.0, nr - 1.0)
                puff_env = math.sin(math.pi * (lt ** 0.85)) ** 0.75
                a_r += 0.025 * puff_env
                b_r += 0.025 * puff_env
            for ci in range(n_seg + 1):
                u = ci / float(n_seg)
                th = u * 2.0 * math.pi
                ruff = (1.0 + 0.055 * math.sin(th * 8.0) * math.sin(math.pi * ri / max(1, nr - 1))) if puff else 1.0
                off = (n1[gi] * math.cos(th) * a_r + n2[gi] * math.sin(th) * b_r) * ruff
                gp[ri, ci] = p + off
                guv[ri, ci] = [u, ts[gi]]
        v, u, tr = _build_grid_mesh(gp, guv, cap_bottom=(i0 == 0), cap_top=(i1 == n_pts - 1))
        # Clean shoulder-to-arm blending: only vertices inside chest blend with shoulder/chest; arm follows upper_arm/forearm!
        bi, bw = _bone_weights_along_segments(
            v, skel, [f"shoulder_{sname}", f"upper_arm_{sname}", f"forearm_{sname}", f"hand_{sname}"],
            sigma=0.055,
        )
        return e3d.MeshPart(part_name, v, u, tr, mat_n, bi, bw, ao=np.full((len(v),), 0.96, dtype=np.float32))

    parts = []
    if mat_upper == mat_lower and not sleeve_puff:
        parts.append(make_arm_segment(0, n_pts - 1, mat_upper, f"arm_{sname}"))
    else:
        if sleeve_puff:
            parts.append(make_arm_segment(0, split_i, mat_upper, f"arm_upper_{sname}"))
            parts.append(make_arm_segment(split_i, n_pts - 1, mat_lower, f"arm_lower_{sname}", rad_boost=0.0022))
            puff_end = int(round(0.45 * (n_pts - 1)))
            parts.append(make_arm_segment(2, puff_end, "puff_sleeve", f"puff_sleeve_{sname}", rad_boost=0.004, puff=True))
        else:
            parts.append(make_arm_segment(0, split_i, mat_upper, f"arm_upper_{sname}"))
            parts.append(make_arm_segment(split_i, n_pts - 1, mat_lower, f"arm_lower_{sname}", rad_boost=0.0022))

    # Sculpted Anime Hand (Palm + Opposable Thumb + 4 Curved Fingers)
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
    palm_w = [0.021, 0.025, 0.031, 0.032, 0.028]
    palm_t = [0.017, 0.016, 0.014, 0.012, 0.009]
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
    pbi, pbw = _bone_weights_along_segments(pv, skel, [f"forearm_{sname}", f"hand_{sname}"], sigma=0.042)
    parts.append(e3d.MeshPart(f"palm_{sname}", pv, pu, ptr, mat_hand, pbi, pbw, ao=np.full((len(pv),), 0.96, dtype=np.float32)))

    finger_specs = [
        (0.021, 0.055, 0.0066, 1.35 if grip_weapon else 0.34),
        (0.007, 0.060, 0.0068, 1.45 if grip_weapon else 0.40),
        (-0.008, 0.056, 0.0064, 1.50 if grip_weapon else 0.50),
        (-0.020, 0.045, 0.0056, 1.55 if grip_weapon else 0.58),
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
            f_rads.append(frad * (1.0 - 0.42 * st))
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

    th_base = p_wr + h_ax * (h_len * 0.24) + h_lat * 0.024 + h_pal * 0.008
    th_pts = [
        th_base,
        th_base + h_ax * 0.018 + h_lat * 0.012 + h_pal * 0.012,
        th_base + h_ax * 0.036 + h_lat * (0.004 if grip_weapon else 0.016) + h_pal * (0.025 if grip_weapon else 0.018),
        th_base + h_ax * 0.048 + h_lat * (-0.004 if grip_weapon else 0.014) + h_pal * (0.029 if grip_weapon else 0.020),
    ]
    th_rads = [0.0088, 0.0078, 0.0066, 0.0046]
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
        0.095, 0.145, 0.215, 0.300, 0.375, 0.440, 0.490, 0.545, 0.620, 0.710, 0.805, 0.880, 0.915
    ], dtype=np.float32)
    cx_stops = side * np.array([
        0.100, 0.100, 0.101, 0.102, 0.102, 0.100, 0.100, 0.100, 0.099, 0.098, 0.095, 0.088, 0.078
    ], dtype=np.float32)
    cz_stops = np.array([
        -0.018, -0.018, -0.020, -0.022, -0.018, -0.006, 0.008, 0.008, 0.004, 0.000, -0.003, -0.005, -0.006
    ], dtype=np.float32)
    rx_stops = np.array([
        0.027, 0.031, 0.038, 0.045, 0.047, 0.044, 0.046, 0.052, 0.062, 0.072, 0.076, 0.076, 0.068
    ], dtype=np.float32)
    rz_stops = np.array([
        0.031, 0.035, 0.042, 0.050, 0.051, 0.046, 0.049, 0.055, 0.064, 0.074, 0.079, 0.080, 0.070
    ], dtype=np.float32)

    def make_leg_section(y0: float, y1: float, mat_n: str, part_name: str, rad_add: float = 0.0, nr: int = 24, n_seg: int = 28):
        ys = np.linspace(y0, y1, nr, dtype=np.float32)
        cxs = np.interp(ys, y_stops, cx_stops)
        czs = np.interp(ys, y_stops, cz_stops)
        rxs = np.interp(ys, y_stops, rx_stops) + rad_add
        rzs = np.interp(ys, y_stops, rz_stops) + rad_add

        gp = np.zeros((nr, n_seg + 1, 3), dtype=np.float32)
        guv = np.zeros((nr, n_seg + 1, 2), dtype=np.float32)
        for ri, y in enumerate(ys):
            cx, cz, rx, rz = float(cxs[ri]), float(czs[ri]), float(rxs[ri]), float(rzs[ri])
            v_c = (y - y0) / max(1e-5, y1 - y0)
            for ci in range(n_seg + 1):
                u = ci / float(n_seg)
                th = (u - 0.5) * 2.0 * math.pi
                st, ct = math.sin(th), math.cos(th)
                knee_bump = 0.0045 * max(0.0, ct) * math.exp(-(((y - 0.495) / 0.032) ** 2))
                calf_bump = 0.0065 * max(0.0, -ct) * math.exp(-(((y - 0.340) / 0.065) ** 2))
                gp[ri, ci] = [cx + st * rx, y, cz + ct * rz + knee_bump - calf_bump]
                guv[ri, ci] = [u, v_c]
        v, u, tr = _build_grid_mesh(gp, guv, cap_bottom=(y0 <= 0.10), cap_top=(y1 >= 0.90))
        bi, bw = _chain_weights_by_param(
            v[:, 1],
            [(0.11, b_ft), (0.14, b_sh), (0.46, b_sh), (0.52, b_th), (0.85, b_th), (0.915, b_pel)],
        )
        ao = _compute_ao_gradient(v, 0.08, 0.92, 0.86, 1.0)
        return e3d.MeshPart(part_name, v, u, tr, mat_n, bi, bw, ao=ao)

    parts = []
    if boot_style == "platform_boot":
        parts.append(make_leg_section(split_y - 0.015, 0.915, mat_thigh, f"thigh_upper_{sname}", rad_add=0.0, nr=16))
        parts.append(make_leg_section(0.095, split_y, mat_lower_leg, f"boot_shaft_{sname}", rad_add=0.0038, nr=28))
        parts.append(make_leg_section(split_y - 0.012, split_y + 0.006, mat_lower_leg, f"boot_cuff_{sname}", rad_add=0.0065, nr=5))
    else:
        parts.append(make_leg_section(split_y - 0.005, 0.915, mat_thigh, f"thigh_skin_{sname}", rad_add=0.0, nr=16))
        parts.append(make_leg_section(0.095, split_y, mat_lower_leg, f"stocking_{sname}", rad_add=0.0018, nr=28))
        parts.append(make_leg_section(split_y - 0.028, split_y + 0.002, "stocking_band", f"stocking_band_{sname}", rad_add=0.0028, nr=6))

    fx = side * 0.100
    n_seg_f = 24
    if boot_style == "platform_boot":
        foot_spine = np.array([
            [fx, 0.125, -0.018], [fx, 0.092, -0.015], [fx, 0.068, 0.005],
            [fx, 0.048, 0.036], [fx, 0.034, 0.072], [fx, 0.028, 0.108], [fx, 0.025, 0.134],
        ], dtype=np.float32)
        f_rx = np.array([0.033, 0.034, 0.036, 0.037, 0.038, 0.033, 0.014], dtype=np.float32)
        f_ry_top = np.array([0.032, 0.032, 0.030, 0.026, 0.024, 0.021, 0.010], dtype=np.float32)
        f_ry_bot = np.array([0.028, 0.028, 0.028, 0.026, 0.034, 0.028, 0.016], dtype=np.float32)
    else:
        foot_spine = np.array([
            [fx, 0.115, -0.018], [fx, 0.082, -0.012], [fx, 0.056, 0.012],
            [fx, 0.038, 0.046], [fx, 0.025, 0.084], [fx, 0.021, 0.116], [fx, 0.019, 0.136],
        ], dtype=np.float32)
        f_rx = np.array([0.029, 0.031, 0.033, 0.035, 0.036, 0.031, 0.014], dtype=np.float32)
        f_ry_top = np.array([0.028, 0.026, 0.024, 0.022, 0.020, 0.017, 0.008], dtype=np.float32)
        f_ry_bot = np.array([0.026, 0.025, 0.022, 0.022, 0.024, 0.021, 0.012], dtype=np.float32)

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
    fbi, fbw = _chain_weights_by_param(fv[:, 1], [(0.085, b_ft), (0.122, b_sh)])
    parts.append(e3d.MeshPart(f"shoe_upper_{sname}", fv, fu, ftr, mat_shoe, fbi, fbw, ao=np.full((len(fv),), 0.92, np.float32)))

    heel_h = 0.078 if boot_style == "platform_boot" else 0.056
    hv, hu, htr = e3d.build_lofted_tube([
        (np.array([fx, 0.000, -0.022], np.float32), 0.020, 0.024, 0.0, 0.0),
        (np.array([fx, heel_h * 0.45, -0.020], np.float32), 0.024, 0.027, 0.5, 0.0),
        (np.array([fx, heel_h, -0.016], np.float32), 0.029, 0.032, 1.0, 0.0),
    ], n_seg=16)
    hbi, hbw = _single_weights(len(hv), b_ft)
    parts.append(e3d.MeshPart(f"shoe_heel_{sname}", hv, hu, htr, mat_shoe, hbi, hbw, ao=np.full((len(hv),), 0.80, np.float32)))

    sole_h = 0.028 if boot_style == "platform_boot" else 0.012
    sv, su, str_ = e3d.build_lofted_tube([
        (np.array([fx, 0.000, 0.082], np.float32), 0.036, 0.054, 0.0, 0.0),
        (np.array([fx, sole_h, 0.082], np.float32), 0.037, 0.056, 1.0, 0.0),
    ], n_seg=18)
    sbi, sbw = _single_weights(len(sv), b_ft)
    parts.append(e3d.MeshPart(f"shoe_sole_{sname}", sv, su, str_, mat_shoe, sbi, sbw, ao=np.full((len(sv),), 0.78, np.float32)))

    return parts


# ============================================================================
# 4. STUDIO VOLUMETRIC ANIME HAIR BUILDER (100% SEALED ROUNDED DOME, ZERO BALD SPOTS!)
# ============================================================================

def _build_volumetric_hair_strand(
    skel: e3d.Skeleton,
    name: str,
    ctrl_pts: List[Tuple[float, float, float]],
    widths: List[float],
    mat_name: str,
    thickness_ratio: float = 0.40,
    normal_hint=(0.0, 0.0, 1.0),
    n_cross: int = 8,
    head_only: bool = True,
) -> e3d.MeshPart:
    ctrl = np.asarray(ctrl_pts, dtype=np.float32)
    spine = _catmull_rom(ctrl, samples_per_seg=4)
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
            cy = math.sin(ang) * thk + 0.16 * thk * (math.cos(ang) ** 2)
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
    ao = (0.86 + 0.14 * np.sin(np.clip(uvs[:, 1], 0.0, 1.0) * math.pi * 0.85)).astype(np.float32)
    return e3d.MeshPart(name, verts, uvs, tris, mat_name, bi, bw, ao=ao)


def _build_sealed_hair_dome(skel: e3d.Skeleton, mat_right: str, mat_left: Optional[str] = None) -> List[e3d.MeshPart]:
    """
    True spherical-ellipsoidal anime hair volume dome enveloping the ENTIRE upper, temple,
    and back cranium smoothly (+0.012..0.018 m outside skull skin!).
    ZERO bald spots, ZERO boxy flat roof — silky round anime crown silhouette from EVERY angle!
    """
    b_hd = skel.name_to_idx["head"]
    parts = []
    # Ellipsoid center & generous hair-volume radii (head crown is y=1.662, so hair crown reaches y=1.688!)
    cy = 1.568
    cz = -0.014
    rx_d = 0.097
    ry_d = 0.120
    rzf_d = 0.106
    rzb_d = 0.118

    def build_half(part_name: str, mat_n: str, u_start: float, u_end: float):
        n_v = 30
        n_u = 36
        gp = np.zeros((n_v, n_u + 1, 3), dtype=np.float32)
        guv = np.zeros((n_v, n_u + 1, 2), dtype=np.float32)
        for iv in range(n_v):
            v = iv / float(n_v - 1)  # 0 = crown pole, 1 = hairline edge
            for iu in range(n_u + 1):
                u = u_start + (u_end - u_start) * (iu / float(n_u))
                th = (u - 0.5) * 2.0 * math.pi  # 0 = +Z front forehead, +-pi = -Z nape
                st, ct = math.sin(th), math.cos(th)
                back_f = 0.5 * (1.0 - ct)  # 0 front, 1 back
                # Front hairline stops cleanly around phi=58° (y=1.630 forehead);
                # temples dip to phi=95° (y=1.558); back nape sweeps down to phi=132° (y=1.488)!
                phi_max = math.radians(62.0 + 82.0 * (back_f ** 0.85) + 28.0 * (abs(st) ** 2) * (1.0 - back_f))
                phi = v * phi_max
                sp, cp = math.sin(phi), math.cos(phi)
                rz = rzf_d if ct >= 0 else rzb_d
                x = sp * st * rx_d
                y = cy + cp * ry_d
                z = cz + sp * ct * rz
                gp[iv, iu] = [x, y, z]
                guv[iv, iu] = [u, v * 0.65]
        verts, uvs, tris = _build_grid_mesh(gp, guv, cap_bottom=False, cap_top=False, flip_winding=True)
        bi, bw = _single_weights(len(verts), b_hd)
        return e3d.MeshPart(part_name, verts, uvs, tris, mat_n, bi, bw, ao=np.full((len(verts),), 0.95, np.float32))

    if mat_left is None or mat_left == mat_right:
        parts.append(build_half("hair_dome_full", mat_right, 0.0, 1.0))
    else:
        # Baek Yeon-hwa two-tone split: anatomical Right (-X, u < 0.49) black, Left (+X, u >= 0.49) crimson!
        parts.append(build_half("hair_dome_black", mat_right, 0.0, 0.49))
        parts.append(build_half("hair_dome_crimson", mat_left, 0.49, 1.0))
    return parts


def build_baek_hair_v3(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    parts = _build_sealed_hair_dome(skel, "hair_black", "hair_crimson")

    # 1. Silky feathered gothic-anime bangs curving seamlessly off the smooth rounded dome (ZERO shelf ridge!)
    bang_specs = [
        # (x_crown, x_mid, x_tip, y_tip, z_mid, w_base, mat)
        (-0.046, -0.074, -0.072, 1.540, 0.076, 0.022, "hair_black"),
        (-0.030, -0.052, -0.046, 1.552, 0.088, 0.020, "hair_black"),
        (-0.015, -0.026, -0.015, 1.548, 0.094, 0.019, "hair_black"),
        (-0.002, -0.004,  0.008, 1.538, 0.096, 0.018, "hair_black"),
        ( 0.012,  0.016,  0.026, 1.552, 0.094, 0.018, "hair_crimson"),
        ( 0.026,  0.040,  0.049, 1.550, 0.089, 0.020, "hair_crimson"),
        ( 0.044,  0.062,  0.069, 1.542, 0.080, 0.021, "hair_crimson"),
        ( 0.056,  0.078,  0.082, 1.518, 0.064, 0.020, "hair_crimson"),
    ]
    for i, (xc, xm, xt, yt, zm, wb, m) in enumerate(bang_specs):
        pts = [
            (xc * 0.35, 1.676, 0.022),
            (xc * 0.78, 1.646, zm - 0.022),
            (xm,        1.600, zm - 0.004),
            (xt,        yt,    zm - 0.004),
        ]
        parts.append(_build_volumetric_hair_strand(
            skel, f"baek_bang_{i}", pts, [wb * 0.65, wb * 0.92, wb * 0.80, 0.0020],
            m, thickness_ratio=0.28, normal_hint=(xm * 3.0, 0.2, 1.0), head_only=True,
        ))

    # 2. Flowing layered gothic face-framing side waves curving gently around jaw and flaring at shoulders
    for side, m_side in ((-1.0, "hair_black"), (1.0, "hair_crimson")):
        for li, (z_off, flare, y_end, w_base) in enumerate([
            (0.042, 0.036, 1.36, 0.022),
            (0.010, 0.052, 1.29, 0.026),
            (-0.025, 0.064, 1.22, 0.028),
        ]):
            pts = [
                (side * 0.042, 1.648, z_off * 0.4),
                (side * 0.092, 1.600, z_off + 0.006),
                (side * 0.098, 1.500, z_off + 0.004),
                (side * (0.104 + flare * 0.55), (1.46 + y_end) * 0.5, z_off - 0.008),
                (side * (0.115 + flare), y_end, z_off - 0.020),
            ]
            parts.append(_build_volumetric_hair_strand(
                skel, f"baek_side_{int(side)}_{li}", pts,
                [w_base * 0.72, w_base, w_base * 0.90, w_base * 0.62, 0.003],
                m_side, thickness_ratio=0.42, normal_hint=(side, 0.1, 0.35), head_only=False,
            ))

    # 3. Layered wavy mid-back gothic hair mass curving from crown down past shoulders
    xs_back = np.linspace(-0.096, 0.096, 11)
    for i, bx in enumerate(xs_back):
        m_b = "hair_black" if bx < -0.005 else "hair_crimson"
        z_arch = -0.114 + 0.046 * ((bx / 0.096) ** 2)
        wave = 0.020 * math.sin(i * 1.4)
        y_tip = 1.12 + 0.06 * ((bx / 0.096) ** 2)
        pts = [
            (bx * 0.36, 1.646, -0.036),
            (bx * 0.90, 1.580, z_arch),
            (bx * 1.12 + wave * 0.4, 1.400, z_arch - 0.024),
            (bx * 1.32 + wave, 1.250, z_arch - 0.032),
            (bx * 1.48 + wave * 1.2, y_tip, z_arch - 0.044),
        ]
        parts.append(_build_volumetric_hair_strand(
            skel, f"baek_back_{i}", pts, [0.022, 0.034, 0.038, 0.030, 0.004],
            m_b, thickness_ratio=0.44, normal_hint=(bx * 2.5, 0.0, -1.0), head_only=False,
        ))

    # 4. Signature Crimson Satin Neck/Collarbone Bow (concept 1.png)
    b_ch = skel.name_to_idx["chest"]
    bx0, by0, bz0 = -0.056, 1.352, 0.058
    kv, ku, kt = e3d.build_uv_sphere((bx0, by0, bz0), 0.011, 0.010, 0.009, 12, 10)
    kbi, kbw = _single_weights(len(kv), b_ch)
    parts.append(e3d.MeshPart("neck_bow_knot", kv, ku, kt, "crimson_silk", kbi, kbw))
    for s in (-1.0, 1.0):
        lv, lu, lt = e3d.build_uv_sphere((bx0 + s * 0.022, by0 + 0.004, bz0 - 0.002), 0.022, 0.014, 0.008, 14, 10)
        lbi, lbw = _single_weights(len(lv), b_ch)
        parts.append(e3d.MeshPart(f"neck_bow_loop_{int(s)}", lv, lu, lt, "crimson_silk", lbi, lbw))
    for ri, (dx1, dx2, y2) in enumerate([(-0.014, -0.024, 1.245), (0.012, 0.018, 1.260)]):
        rv, ru, rt = e3d.build_ribbon_strand(
            [(bx0, by0 - 0.004, bz0 + 0.002), (bx0 + dx1, by0 - 0.052, bz0 + 0.016), (bx0 + dx2, y2, bz0 + 0.024)],
            [0.011, 0.014, 0.006], normal_dir=(0, 0, 1), n_cross=4,
        )
        rbi, rbw = _single_weights(len(rv), b_ch)
        parts.append(e3d.MeshPart(f"neck_bow_tail_{ri}", rv, ru, rt, "crimson_silk", rbi, rbw))

    return parts


def build_yoon_hair_v3(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    parts = _build_sealed_hair_dome(skel, "hair_jet")

    # 1. Sleek silky Hime bangs hugging the smooth spherical dome arc cleanly (ZERO shelf overhang!)
    bang_xs = np.linspace(-0.068, 0.068, 13)
    for i, bx in enumerate(bang_xs):
        ang = bx / 0.095
        z_curve = 0.094 * math.cos(ang * 0.92)
        y_tip = 1.556 + 0.0024 * ((i % 3) - 1) - 0.005 * (abs(bx) / 0.068) ** 2
        pts = [
            (bx * 0.34, 1.676, 0.022 * math.cos(ang)),
            (bx * 0.78, 1.644, z_curve - 0.022),
            (bx * 0.98, 1.600, z_curve - 0.003),
            (bx * 1.00, y_tip, z_curve - 0.002),
        ]
        parts.append(_build_volumetric_hair_strand(
            skel, f"yoon_bang_{i}", pts, [0.010, 0.014, 0.0135, 0.0030],
            "hair_jet", thickness_ratio=0.25, normal_hint=(bx * 3.5, 0.15, 1.0), head_only=True,
        ))

    # 2. Iconic sleek cheek-to-clavicle Hime side locks curving cleanly from crown/temples!
    for side in (-1.0, 1.0):
        pts_h1 = [
            (side * 0.042, 1.648, 0.016),
            (side * 0.088, 1.604, 0.052),
            (side * 0.090, 1.500, 0.050),
            (side * 0.082, 1.405, 0.044),
            (side * 0.076, 1.345, 0.040),
        ]
        parts.append(_build_volumetric_hair_strand(
            skel, f"yoon_hime_front_{int(side)}", pts_h1, [0.016, 0.022, 0.022, 0.018, 0.006],
            "hair_jet", thickness_ratio=0.36, normal_hint=(side * 0.7, 0.0, 0.7), head_only=True,
        ))
        pts_h2 = [
            (side * 0.048, 1.644, -0.006),
            (side * 0.098, 1.580, 0.008),
            (side * 0.102, 1.440, -0.004),
            (side * 0.112, 1.240, -0.032),
            (side * 0.125, 0.960, -0.056),
        ]
        parts.append(_build_volumetric_hair_strand(
            skel, f"yoon_hime_side_{int(side)}", pts_h2, [0.018, 0.028, 0.028, 0.026, 0.005],
            "hair_jet", thickness_ratio=0.38, normal_hint=(side, 0.0, 0.2), head_only=False,
        ))

    # 3. Sleek silky long cascading back curtain flowing smoothly from crown past hips
    xs_back = np.linspace(-0.098, 0.098, 13)
    for i, bx in enumerate(xs_back):
        norm_x = abs(bx) / 0.098
        z_base = -0.116 + 0.044 * (norm_x ** 2)
        y_end = 0.76 + 0.08 * (norm_x ** 2)
        pts = [
            (bx * 0.38, 1.646, -0.038),
            (bx * 0.92, 1.575, z_base),
            (bx * 1.12, 1.320, z_base - 0.024),
            (bx * 1.24, 1.040, z_base - 0.040),
            (bx * 1.32, y_end, z_base - 0.050),
        ]
        parts.append(_build_volumetric_hair_strand(
            skel, f"yoon_back_{i}", pts, [0.020, 0.032, 0.034, 0.030, 0.004],
            "hair_jet", thickness_ratio=0.36, normal_hint=(bx * 2.5, 0.0, -1.0), head_only=False,
        ))

    # 4. Delicate small crimson hairpin ribbon on anatomical Left (+X) temple (matches 2.jpg!)
    b_hd = skel.name_to_idx["head"]
    px, py, pz = 0.095, 1.545, 0.024
    kv, ku, kt = e3d.build_uv_sphere((px, py, pz), 0.008, 0.007, 0.007, 10, 8)
    kbi, kbw = _single_weights(len(kv), b_hd)
    parts.append(e3d.MeshPart("hairpin_knot", kv, ku, kt, "crimson_tassel", kbi, kbw))
    for dy in (-0.011, 0.011):
        lv, lu, lt = e3d.build_uv_sphere((px + 0.004, py + dy, pz - 0.004), 0.006, 0.012, 0.010, 10, 8)
        lbi, lbw = _single_weights(len(lv), b_hd)
        parts.append(e3d.MeshPart(f"hairpin_loop_{dy:.3f}", lv, lu, lt, "crimson_tassel", lbi, lbw))
    rv, ru, rt = e3d.build_ribbon_strand(
        [(px + 0.003, py - 0.006, pz), (px + 0.009, py - 0.045, pz - 0.008), (px + 0.012, py - 0.088, pz - 0.015)],
        [0.006, 0.007, 0.003], normal_dir=(1, 0, 0), n_cross=4,
    )
    rbi, rbw = _single_weights(len(rv), b_hd)
    parts.append(e3d.MeshPart("hairpin_ribbon", rv, ru, rt, "crimson_tassel", rbi, rbw))

    return parts


# ============================================================================
# 5. HIGH-CRAFT PROCEDURAL ANIME MATERIAL TEXTURES & STRUCTURED CRESCENT BLADE
# ============================================================================

def make_smooth_hair_texture(base_rgb, highlight_rgb, shadow_rgb, w=256, h=256) -> Tuple[Image.Image, Image.Image]:
    """Smooth painterly anime hair albedo + clean subtle Angel-Ring sheen (NO noisy stripes!)."""
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    strand = 0.5 + 0.12 * np.sin(u * 6.0 * 2 * np.pi) + 0.06 * np.sin(u * 14.0 * 2 * np.pi + v * 1.5)
    v_grad = 0.88 + 0.18 * np.sin(v * np.pi * 0.85)
    b = np.array(base_rgb, dtype=np.float32)[None, None, :]
    s = np.array(shadow_rgb, dtype=np.float32)[None, None, :]
    hi = np.array(highlight_rgb, dtype=np.float32)[None, None, :]
    rgb = np.where(
        strand[..., None] < 0.5,
        s + (b - s) * (strand[..., None] / 0.5),
        b + (hi - b) * ((strand[..., None] - 0.5) * 0.45),
    ) * v_grad[..., None]
    albedo = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")

    # Clean smooth Angel-Ring highlight band across upper-mid hair (v ~ 0.34..0.52)
    halo_env = np.exp(-(((v - 0.42) / 0.16) ** 2)) * 0.82 + 0.15
    spec_r = np.clip(halo_env * (0.88 + 0.12 * np.sin(u * 6.0 * 2 * np.pi)), 0.12, 1.0)
    spec_g = np.full_like(spec_r, 0.26)
    spec_b = np.zeros_like(spec_r)
    spec = Image.fromarray((np.stack([spec_r, spec_g, spec_b], axis=-1) * 255).astype(np.uint8), "RGB")
    return albedo, spec


def make_fishnet_skin_texture(skin_rgb=(248, 224, 212), w=512, h=512, tiles=20) -> Image.Image:
    arr = np.full((h, w, 3), skin_rgb, dtype=np.float32) * np.array([0.93, 0.91, 0.93], dtype=np.float32)
    img = Image.fromarray(arr.astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    step = w / float(tiles)
    lw = max(2, int(w / 190))
    for i in range(-tiles, tiles * 2 + 1):
        x0 = i * step
        d.line([(x0, 0), (x0 + w, h)], fill=(22, 16, 24), width=lw)
        d.line([(x0, h), (x0 + w, 0)], fill=(22, 16, 24), width=lw)
    return img


def make_baek_corset_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image, Image.Image]:
    img = Image.new("RGB", (w, h), (168, 22, 40))
    d = ImageDraw.Draw(img)
    n_panels = 12
    pw = w / n_panels
    for i in range(n_panels):
        x0 = int(i * pw)
        x1 = int((i + 1) * pw)
        for x in range(x0, min(w, x1)):
            t = (x - x0) / max(1.0, pw)
            shade = 0.76 + 0.28 * math.sin(t * math.pi)
            d.line([(x, 0), (x, h)], fill=(int(min(255, 178 * shade)), int(min(255, 24 * shade)), int(min(255, 44 * shade))))
        d.rectangle([x0 - 2, 0, x0 + 2, h], fill=(54, 8, 18))
        d.line([(x0 + 3, 0), (x0 + 3, h)], fill=(214, 52, 70), width=1)

    cx = w // 2
    d.rectangle([cx - 18, 0, cx + 18, h], fill=(64, 10, 20))
    d.line([(cx - 18, 0), (cx - 18, h)], fill=(26, 8, 14), width=3)
    d.line([(cx + 18, 0), (cx + 18, h)], fill=(26, 8, 14), width=3)
    d.line([(cx, 0), (cx, h)], fill=(20, 6, 10), width=2)
    for k in range(7):
        hy = int((0.12 + k * 0.125) * h)
        d.line([(cx - 10, hy - 6), (cx + 2, hy), (cx - 10, hy + 6)], fill=(228, 224, 232), width=3)
        d.ellipse([cx + 4, hy - 4, cx + 11, hy + 4], fill=(235, 230, 238), outline=(70, 56, 68), width=1)
    d.rectangle([0, 0, w, 14], fill=(24, 14, 22))
    d.rectangle([0, h - 14, w, h], fill=(24, 14, 22))

    _, norm = e3d.make_leather_maps(256, 256, seam_cols=12)
    spec_arr = np.zeros((256, 256, 3), dtype=np.uint8)
    spec_arr[..., 0] = 165
    spec_arr[..., 1] = 95
    return img, norm, Image.fromarray(spec_arr, "RGB")


def make_yoon_blazer_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    img = Image.new("RGB", (w, h), (38, 38, 48))
    d = ImageDraw.Draw(img)
    for x in range(0, w, 4):
        c = 42 if (x // 4) % 2 == 0 else 35
        d.line([(x, 0), (x, h)], fill=(c, c, c + 9))

    cx = w // 2
    v_top_w = 54
    v_bot_y = int(h * 0.48)
    d.polygon([(cx - v_top_w, 0), (cx + v_top_w, 0), (cx, v_bot_y)], fill=(240, 238, 244))
    d.polygon([(cx - 42, 0), (cx - 6, 0), (cx - 12, 46), (cx - 34, 34)], fill=(248, 246, 252), outline=(192, 188, 204), width=2)
    d.polygon([(cx + 42, 0), (cx + 6, 0), (cx + 12, 46), (cx + 34, 34)], fill=(248, 246, 252), outline=(192, 188, 204), width=2)
    d.polygon([(cx - 10, 0), (cx + 10, 0), (cx + 8, 36), (cx - 8, 36)], fill=(18, 18, 24))
    d.polygon([(cx - 7, 36), (cx + 7, 36), (cx + 15, v_bot_y - 6), (cx, v_bot_y + 4), (cx - 15, v_bot_y - 6)],
              fill=(20, 20, 26), outline=(52, 52, 66), width=2)
    d.line([(cx - 2, 40), (cx - 3, v_bot_y - 16)], fill=(64, 66, 82), width=2)

    for s in (-1, 1):
        lap = [
            (cx + s * v_top_w, 0), (cx + s * (v_top_w + 30), 0),
            (cx + s * 62, int(h * 0.24)), (cx + s * 36, int(h * 0.30)),
            (cx + s * 10, v_bot_y + 10), (cx, v_bot_y),
        ]
        d.polygon(lap, fill=(46, 46, 58), outline=(22, 22, 30), width=3)

    d.line([(cx, v_bot_y), (cx, h)], fill=(18, 18, 26), width=3)
    for by in (int(h * 0.56), int(h * 0.70)):
        d.ellipse([cx - 8, by - 8, cx + 8, by + 8], fill=(176, 182, 198), outline=(28, 28, 36), width=2)
        d.ellipse([cx - 4, by - 4, cx + 2, by + 2], fill=(235, 238, 245))

    for s in (-1, 1):
        px = cx + s * 62
        py = int(h * 0.78)
        d.rectangle([px - 24, py, px + 24, py + 12], fill=(44, 44, 56), outline=(20, 20, 28), width=2)

    emx, emy = cx + 62, int(h * 0.32)
    d.polygon([(emx, emy - 14), (emx + 12, emy), (emx, emy + 14), (emx - 12, emy)], fill=(182, 24, 42))
    d.line([(emx - 14, emy - 5), (emx + 14, emy + 5)], fill=(232, 62, 78), width=3)
    d.line([(emx - 14, emy + 5), (emx + 14, emy - 5)], fill=(232, 62, 78), width=3)

    _, norm = e3d.make_fabric_maps(256, 256, fold_freq=4.0, weave_amp=0.04, seed=7)
    return img, norm


def make_pleated_skirt_texture(w=512, h=256, pleats=18) -> Image.Image:
    img = Image.new("RGB", (w, h), (232, 222, 210))
    d = ImageDraw.Draw(img)
    pw = w / float(pleats)
    for i in range(pleats):
        x0 = int(i * pw)
        for k in range(int(pw)):
            t = k / max(1.0, pw)
            sh = 0.80 + 0.20 * (1.0 - math.exp(-((t / 0.22) ** 2)))
            if x0 + k < w:
                d.line([(x0 + k, 0), (x0 + k, h)], fill=(int(232 * sh), int(222 * sh), int(210 * sh)))
        d.line([(x0, 0), (x0, h)], fill=(160, 144, 134), width=2)
    d.line([(0, h - 10), (w, h - 10)], fill=(192, 178, 166), width=2)
    return img


def make_blade_texture(style: str = "scythe", w=256, h=256) -> Image.Image:
    """Two-tone obsidian-spine + gleaming mirror-steel razor cutting edge (exact 1.png & 2.jpg!)."""
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    if style == "scythe":
        # v = 0 -> outer obsidian black spine; v = 1 -> inner gleaming razor-silver cutting edge!
        edge = _smoothstep(0.56, 0.62, v)
        dark = np.array([22, 24, 34], dtype=np.float32)
        silver = np.array([218, 228, 244], dtype=np.float32)
        col = dark * (1.0 - edge[..., None]) + silver * edge[..., None]
        glint = np.exp(-(((v - 0.61) / 0.022) ** 2)) * 42.0
        col = np.clip(col + glint[..., None], 0, 255)
    else:
        edge = _smoothstep(0.40, 0.52, u)
        spine = np.array([118, 128, 144], dtype=np.float32)
        steel = np.array([232, 238, 248], dtype=np.float32)
        col = spine * (1.0 - edge[..., None]) + steel * edge[..., None]
        col = np.clip(col + 14.0 * np.sin(v * 6.0 * math.pi)[..., None], 0, 255)
    return Image.fromarray(col.astype(np.uint8), "RGB")


def build_crescent_scythe_blade(wx: float, wy: float, wz: float, bone_idx: int) -> e3d.MeshPart:
    """
    Build a true structured curved 3D crescent scythe blade along Catmull-Rom outer/inner arcs
    so UV v=0 runs cleanly along the obsidian spine and v=1 runs cleanly along the razor-steel edge!
    """
    outer_arc = _catmull_rom(np.array([
        [wx + 0.02, wy + 0.87, wz],
        [wx + 0.22, wy + 0.90, wz],
        [wx + 0.42, wy + 0.78, wz],
        [wx + 0.56, wy + 0.54, wz],
        [wx + 0.60, wy + 0.28, wz],
        [wx + 0.54, wy + 0.06, wz],  # sweeping gothic scythe tip!
    ], dtype=np.float32), samples_per_seg=6)
    inner_arc = _catmull_rom(np.array([
        [wx + 0.02, wy + 0.72, wz],
        [wx + 0.18, wy + 0.73, wz],
        [wx + 0.34, wy + 0.64, wz],
        [wx + 0.45, wy + 0.46, wz],
        [wx + 0.52, wy + 0.26, wz],
        [wx + 0.54, wy + 0.06, wz],
    ], dtype=np.float32), samples_per_seg=6)

    n_u = len(outer_arc)
    # 7 cross-section samples: front spine -> front ridge -> razor edge -> back ridge -> back spine
    # Parameterize cross-section around blade thickness!
    v_prof = np.array([0.0, 0.28, 0.62, 1.0, 0.62, 0.28, 0.0], dtype=np.float32)
    z_prof = np.array([0.006, 0.015, 0.008, 0.0, -0.008, -0.015, -0.006], dtype=np.float32)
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
            # Note: in PIL v=1 is top (y=0), v=0 is bottom (y=H) — map obsidian spine to v=1 and silver edge to v=0!
            guv[ri, ci] = [u_t, 1.0 - vt]

    verts, uvs, tris = _build_grid_mesh(gp, guv, cap_bottom=True, cap_top=True)
    bi, bw = _single_weights(len(verts), bone_idx)
    return e3d.MeshPart("scythe_blade", verts, uvs, tris, "scythe_blade", bi, bw)


# ============================================================================
# 6. CHARACTER 1: BAEK YEON-HWA (Crimson Bell Reaper — concept 1.png)
# ============================================================================

def build_baek_yeonhwa_v3() -> e3d.RiggedCharacter3D:
    from char_models import create_humanoid_skeleton
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("baek_yeonhwa", "Baek Yeon-hwa", skel)

    skin_rgb = (248, 224, 212)

    for expr in EXPRESSIONS:
        albedo_f, ilm_f = paint_pixiv_face(
            skin=skin_rgb,
            iris_dark=(82, 8, 22),
            iris_main=(218, 28, 50),
            iris_glow=(255, 134, 140),
            brow_rgb=(46, 16, 24),
            lip_rgb=(214, 86, 98),
            lash_rgb=(24, 10, 18),
            blush_rgb=(242, 128, 136),
            eye_style="baek",
            expression=expr,
            size=1024,
        )
        mname = "face" if expr == "neutral" else f"face_{expr}"
        ch.add_material(e3d.MaterialSpec(
            name=mname, shader_type=7, albedo_img=albedo_f, spec_img=ilm_f,
            shadow_tint=(0.84, 0.69, 0.73), spec_color=(1.0, 0.96, 0.95),
            rim_color=(1.0, 0.76, 0.66), roughness=0.44, rim_strength=0.30,
            normal_strength=0.0, outline_weight=0.48, outline_color=(0.30, 0.14, 0.18), mat_group=1,
        ))

    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.82, 0.66, 0.71), spec_color=(1.0, 0.96, 0.94),
        rim_color=(1.0, 0.76, 0.64), roughness=0.46, rim_strength=0.34,
        normal_strength=0.0, outline_weight=0.52, outline_color=(0.32, 0.15, 0.19), mat_group=1,
    ))

    fishnet_img = make_fishnet_skin_texture(skin_rgb, 512, 512, tiles=20)
    ch.add_material(e3d.MaterialSpec(
        name="fishnet_skin", shader_type=0, albedo_img=fishnet_img,
        shadow_tint=(0.78, 0.64, 0.70), spec_color=(1.0, 0.94, 0.92),
        rim_color=(1.0, 0.72, 0.60), roughness=0.50, rim_strength=0.34,
        normal_strength=0.0, outline_weight=0.52, outline_color=(0.20, 0.10, 0.14), mat_group=2,
    ))

    hb_alb, hb_spec = make_smooth_hair_texture((28, 22, 34), (92, 74, 114), (12, 9, 18))
    hr_alb, hr_spec = make_smooth_hair_texture((138, 22, 38), (228, 72, 88), (62, 8, 20))
    ch.add_material(e3d.MaterialSpec(
        name="hair_black", shader_type=1, albedo_img=hb_alb, spec_img=hb_spec,
        shadow_tint=(0.48, 0.40, 0.62), spec_color=(0.88, 0.80, 1.0),
        rim_color=(0.98, 0.52, 0.56), roughness=0.26, rim_strength=0.45,
        normal_strength=0.0, outline_weight=0.60, outline_color=(0.08, 0.05, 0.11), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="hair_crimson", shader_type=1, albedo_img=hr_alb, spec_img=hr_spec,
        shadow_tint=(0.54, 0.28, 0.42), spec_color=(1.0, 0.78, 0.76),
        rim_color=(1.0, 0.68, 0.54), roughness=0.26, rim_strength=0.48,
        normal_strength=0.0, outline_weight=0.60, outline_color=(0.24, 0.05, 0.09), mat_group=3,
    ))

    corset_alb, corset_norm, corset_spec = make_baek_corset_texture()
    ch.add_material(e3d.MaterialSpec(
        name="crimson_corset", shader_type=2, albedo_img=corset_alb, normal_img=corset_norm, spec_img=corset_spec,
        shadow_tint=(0.54, 0.24, 0.36), spec_color=(1.0, 0.84, 0.82),
        rim_color=(1.0, 0.66, 0.48), roughness=0.36, rim_strength=0.44,
        normal_strength=0.25, outline_weight=0.60, outline_color=(0.20, 0.04, 0.08), mat_group=4,
    ))

    _, cloth_norm = e3d.make_fabric_maps(256, 256, fold_freq=6.0, weave_amp=0.04, seed=11)
    ch.add_material(e3d.MaterialSpec(
        name="black_velvet", shader_type=2, normal_img=cloth_norm,
        base_color=(0.11, 0.10, 0.14, 1.0), shadow_tint=(0.45, 0.38, 0.58),
        spec_color=(0.76, 0.72, 0.88), rim_color=(0.98, 0.56, 0.48),
        roughness=0.48, rim_strength=0.44, normal_strength=0.22,
        outline_weight=0.60, outline_color=(0.06, 0.04, 0.08), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="puff_sleeve", shader_type=2, normal_img=cloth_norm,
        base_color=(0.12, 0.11, 0.15, 1.0), shadow_tint=(0.45, 0.38, 0.58),
        spec_color=(0.82, 0.78, 0.94), rim_color=(1.0, 0.58, 0.50),
        roughness=0.42, rim_strength=0.45, normal_strength=0.26,
        outline_weight=0.60, outline_color=(0.06, 0.04, 0.08), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="crimson_silk", shader_type=2, normal_img=cloth_norm,
        base_color=(0.72, 0.09, 0.16, 1.0), shadow_tint=(0.50, 0.22, 0.36),
        spec_color=(1.0, 0.74, 0.74), rim_color=(1.0, 0.68, 0.46),
        roughness=0.34, rim_strength=0.48, normal_strength=0.22,
        outline_weight=0.58, outline_color=(0.22, 0.04, 0.08), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="patent_leather", shader_type=3,
        base_color=(0.09, 0.08, 0.12, 1.0), shadow_tint=(0.42, 0.36, 0.58),
        spec_color=(0.94, 0.92, 1.0), rim_color=(0.95, 0.62, 0.58),
        roughness=0.14, rim_strength=0.56, normal_strength=0.0,
        outline_weight=0.62, outline_color=(0.05, 0.04, 0.08), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="scythe_shaft", shader_type=4,
        base_color=(0.15, 0.14, 0.19, 1.0), shadow_tint=(0.42, 0.36, 0.56),
        spec_color=(0.90, 0.88, 1.0), rim_color=(0.98, 0.62, 0.46),
        roughness=0.26, metallic=0.65, rim_strength=0.44, normal_strength=0.0,
        outline_weight=0.62, outline_color=(0.06, 0.04, 0.09), mat_group=8,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="scythe_blade", shader_type=4, albedo_img=make_blade_texture("scythe"),
        shadow_tint=(0.50, 0.48, 0.66), spec_color=(1.0, 0.98, 1.0),
        rim_color=(1.0, 0.72, 0.56), roughness=0.14, metallic=0.88, rim_strength=0.56,
        normal_strength=0.0, outline_weight=0.66, outline_color=(0.06, 0.05, 0.10), mat_group=8,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="antique_gold", shader_type=4,
        base_color=(0.86, 0.66, 0.26, 1.0), shadow_tint=(0.54, 0.34, 0.24),
        spec_color=(1.0, 0.96, 0.78), rim_color=(1.0, 0.84, 0.50),
        roughness=0.20, metallic=0.92, rim_strength=0.54, normal_strength=0.0,
        outline_weight=0.60, outline_color=(0.24, 0.14, 0.04), mat_group=8,
    ))

    for p in build_anime_head_topology(skel, "face", "skin"):
        ch.add_part(p)
    for p in build_baek_hair_v3(skel):
        ch.add_part(p)

    ch.add_part(build_unified_torso_neck(skel, "skin", y_lo=1.345, y_hi=1.454, n_rings=14, n_seg=40, bust_scale=0.0, name="neck_skin"))
    _fn_ch = build_unified_torso_neck(skel, "fishnet_skin", y_lo=1.245, y_hi=1.355, n_rings=16, n_seg=44, radial_offset=0.001, bust_scale=1.0, name="upper_chest_fishnet")
    _fn_ch.uvs[:, 1] *= 0.28  # keep diamond proportions crisp & square on upper chest!
    ch.add_part(_fn_ch)
    ch.add_part(build_unified_torso_neck(skel, "black_velvet", y_lo=1.160, y_hi=1.262, n_rings=16, n_seg=48, radial_offset=0.0038, bust_scale=1.06, name="bustier_cups"))
    ch.add_part(build_unified_torso_neck(skel, "crimson_corset", y_lo=0.925, y_hi=1.172, n_rings=24, n_seg=48, radial_offset=0.0046, bust_scale=0.35, name="crimson_corset_body"))
    ch.add_part(build_unified_torso_neck(skel, "black_velvet", y_lo=0.825, y_hi=0.935, n_rings=12, n_seg=40, radial_offset=0.002, bust_scale=0.0, name="pelvis_shorts"))

    b_nk = skel.name_to_idx["neck"]
    chk_v, chk_u, chk_t = e3d.build_lofted_tube([
        (np.array([0.0, 1.376, -0.011], np.float32), 0.043, 0.043, 0.0, 0.0),
        (np.array([0.0, 1.395, -0.011], np.float32), 0.043, 0.043, 1.0, 0.0),
    ], n_seg=28)
    cbi, cbw = _single_weights(len(chk_v), b_nk)
    ch.add_part(e3d.MeshPart("choker", chk_v, chk_u, chk_t, "patent_leather", cbi, cbw))
    st_v, st_u, st_t = e3d.build_uv_sphere((0.0, 1.385, 0.033), 0.0042, 0.0042, 0.004, 10, 8)
    sbi, sbw = _single_weights(len(st_v), b_nk)
    ch.add_part(e3d.MeshPart("choker_stud", st_v, st_u, st_t, "antique_gold", sbi, sbw))

    for p in build_continuous_arm_and_hand(skel, -1.0, "skin", "patent_leather", "patent_leather",
                                           glove_split_t=0.72, sleeve_puff=True, grip_weapon=True):
        ch.add_part(p)
    for p in build_continuous_arm_and_hand(skel, 1.0, "skin", "patent_leather", "patent_leather",
                                           glove_split_t=0.40, sleeve_puff=False, grip_weapon=False):
        ch.add_part(p)

    b_uar = skel.name_to_idx["upper_arm_r"]
    rb_v, rb_u, rb_t = e3d.build_uv_sphere((-0.232, 1.178, 0.032), 0.015, 0.011, 0.010, 10, 8)
    rbi, rbw = _single_weights(len(rb_v), b_uar)
    ch.add_part(e3d.MeshPart("sleeve_bow_r", rb_v, rb_u, rb_t, "crimson_silk", rbi, rbw))

    # Zero-clipping generously draped asymmetrical black mini-skirt
    b_pel = skel.name_to_idx["pelvis"]
    b_sf, b_sb = skel.name_to_idx["skirt_f"], skel.name_to_idx["skirt_b"]
    b_cl1, b_cl2 = skel.name_to_idx["cloth_l1"], skel.name_to_idx["cloth_l2"]

    n_sr, n_sc = 14, 48
    sgp = np.zeros((n_sr, n_sc + 1, 3), dtype=np.float32)
    sgu = np.zeros((n_sr, n_sc + 1, 2), dtype=np.float32)
    for ri in range(n_sr):
        t = ri / float(n_sr - 1)
        for ci in range(n_sc + 1):
            u = ci / float(n_sc)
            th = (u - 0.5) * 2.0 * math.pi
            st, ct = math.sin(th), math.cos(th)
            hem_y = 0.680 + 0.068 * max(0.0, st) - 0.032 * max(0.0, -st)
            y = 0.945 * (1.0 - t) + hem_y * t
            # Generous hip flare so thigh NEVER pokes through skirt!
            rx = 0.156 + 0.072 * (t ** 0.85)
            rz = 0.114 + 0.058 * (t ** 0.85)
            fold = 1.0 + 0.042 * (t ** 1.2) * math.sin(th * 7.0)
            sgp[ri, ci] = [st * rx * fold, y, -0.005 + ct * rz * fold]
            sgu[ri, ci] = [u, t]
    sv, su, str_ = _build_grid_mesh(sgp, sgu, cap_bottom=False, cap_top=False)
    sbi = np.zeros((len(sv), 4), dtype=np.int32)
    sbw = np.zeros((len(sv), 4), dtype=np.float32)
    for i, p in enumerate(sv):
        t = np.clip((0.945 - p[1]) / 0.265, 0.0, 1.0)
        b_dir = b_sf if p[2] >= 0 else b_sb
        sbi[i, 0], sbw[i, 0] = b_pel, 1.0 - t * 0.72
        sbi[i, 1], sbw[i, 1] = b_dir, t * 0.72
    ch.add_part(e3d.MeshPart("baek_skirt", sv, su, str_, "black_velvet", sbi, sbw))

    for ti, (x_off, z_off, y_end, w_base) in enumerate([
        (0.155, 0.015, 0.36, 0.068), (0.142, -0.045, 0.24, 0.082),
        (0.095, -0.095, 0.18, 0.092), (0.028, -0.115, 0.26, 0.078),
    ]):
        pts = [
            (x_off, 0.920, z_off), (x_off * 1.22, 0.720, z_off - 0.032),
            (x_off * 1.42, 0.500, z_off - 0.072), (x_off * 1.56, y_end, z_off - 0.115),
        ]
        tv, tu, ttr = e3d.build_ribbon_strand(pts, [w_base * 0.7, w_base, w_base * 1.15, w_base * 0.28],
                                              normal_dir=(0.45, 0.15, 0.88), n_cross=6)
        tbi, tbw = _chain_weights_by_param(tv[:, 1], [(0.22, b_cl2), (0.56, b_cl1), (0.90, b_pel)])
        ch.add_part(e3d.MeshPart(f"crimson_train_{ti}", tv, tu, ttr, "crimson_silk", tbi, tbw))

    hb_v, hb_u, hb_t = e3d.build_uv_sphere((0.168, 0.895, 0.038), 0.030, 0.019, 0.015, 14, 10)
    hbi, hbw = _single_weights(len(hb_v), b_pel)
    ch.add_part(e3d.MeshPart("hip_bow", hb_v, hb_u, hb_t, "crimson_silk", hbi, hbw))

    for side in (-1.0, 1.0):
        for p in build_continuous_leg_and_footwear(
            skel, side, "fishnet_skin", "patent_leather", "patent_leather",
            split_y=0.635, boot_style="platform_boot",
        ):
            ch.add_part(p)
        sname = "r" if side < 0 else "l"
        b_th = skel.name_to_idx[f"thigh_{sname}"]
        gb_v, gb_u, gb_t = e3d.build_uv_sphere((side * 0.100, 0.638, 0.068), 0.019, 0.011, 0.010, 12, 8)
        gbi, gbw = _single_weights(len(gb_v), b_th)
        ch.add_part(e3d.MeshPart(f"boot_bow_{sname}", gb_v, gb_u, gb_t, "crimson_silk", gbi, gbw))
        gs_v, gs_u, gs_t = e3d.build_ribbon_strand(
            [(side * 0.100, 0.642, 0.067), (side * 0.098, 0.720, 0.075), (side * 0.094, 0.790, 0.078)],
            [0.008, 0.008, 0.008], normal_dir=(0, 0, 1), n_cross=4,
        )
        gsbi, gsbw = _single_weights(len(gs_v), b_th)
        ch.add_part(e3d.MeshPart(f"garter_strap_{sname}", gs_v, gs_u, gs_t, "patent_leather", gsbi, gsbw))

    # Signature Scythe (structured curved obsidian + mirror-steel crescent blade!)
    wx, wy, wz = -0.28, 0.81, 0.05
    b_wr, b_wt = skel.name_to_idx["weapon_root"], skel.name_to_idx["weapon_tassel"]
    sh_v, sh_u, sh_t = e3d.build_lofted_tube([
        (np.array([wx, wy - 0.68, wz], np.float32), 0.016, 0.016, 0.0, 0.0),
        (np.array([wx, wy + 0.10, wz], np.float32), 0.017, 0.017, 0.5, 0.0),
        (np.array([wx, wy + 0.82, wz], np.float32), 0.020, 0.020, 1.0, 0.0),
    ], n_seg=16)
    sbi, sbw = _single_weights(len(sh_v), b_wr)
    ch.add_part(e3d.MeshPart("scythe_shaft", sh_v, sh_u, sh_t, "scythe_shaft", sbi, sbw))

    for cy, rx_, ry_ in [(wy - 0.70, 0.026, 0.034), (wy - 0.60, 0.022, 0.016), (wy + 0.74, 0.028, 0.026), (wy + 0.85, 0.035, 0.040)]:
        fv, fu, ft = e3d.build_uv_sphere((wx, cy, wz), rx_, ry_, rx_, 14, 10)
        fbi, fbw = _single_weights(len(fv), b_wr)
        ch.add_part(e3d.MeshPart(f"scythe_gold_{cy:.2f}", fv, fu, ft, "antique_gold", fbi, fbw))

    guard_2d = [
        (wx - 0.10, wy + 0.85), (wx - 0.038, wy + 0.95), (wx, wy + 1.05),
        (wx + 0.055, wy + 0.95), (wx + 0.13, wy + 0.87), (wx + 0.055, wy + 0.77),
        (wx, wy + 0.73), (wx - 0.055, wy + 0.78),
    ]
    gv, gu, gt = e3d.build_extruded_blade(guard_2d, spine_offset_z=wz, max_half_thick=0.022)
    gbi, gbw = _single_weights(len(gv), b_wr)
    ch.add_part(e3d.MeshPart("scythe_guard", gv, gu, gt, "antique_gold", gbi, gbw))

    ch.add_part(build_crescent_scythe_blade(wx, wy, wz, b_wr))

    for bname, bx_, by_ in [("upper_bell", wx + 0.08, wy + 0.68), ("lower_bell", wx + 0.04, wy - 0.66)]:
        bell_v, bell_u, bell_t = e3d.build_lofted_tube([
            (np.array([bx_, by_ + 0.042, wz], np.float32), 0.009, 0.009, 0.0, 0.0),
            (np.array([bx_, by_ + 0.014, wz], np.float32), 0.024, 0.024, 0.5, 0.0),
            (np.array([bx_, by_ - 0.020, wz], np.float32), 0.034, 0.034, 1.0, 0.0),
        ], n_seg=16)
        blbi, blbw = _single_weights(len(bell_v), b_wt if "upper" in bname else b_wr)
        ch.add_part(e3d.MeshPart(bname, bell_v, bell_u, bell_t, "antique_gold", blbi, blbw))

    for ti, xoff in enumerate((0.125, 0.150)):
        tv, tu, ttr = e3d.build_ribbon_strand(
            [(wx + xoff * 0.85, wy + 0.75, wz), (wx + xoff, wy + 0.57, wz + 0.01), (wx + xoff * 1.05, wy + 0.35, wz + 0.015)],
            [0.014, 0.022, 0.008], normal_dir=(0, 0, 1), n_cross=6,
        )
        tbi, tbw = _single_weights(len(tv), b_wt)
        ch.add_part(e3d.MeshPart(f"scythe_tassel_{ti}", tv, tu, ttr, "crimson_silk", tbi, tbw))

    pv, pu, pt = e3d.build_ribbon_strand(
        [(wx - 0.01, wy - 0.56, wz), (wx - 0.04, wy - 0.72, wz + 0.01), (wx - 0.05, wy - 0.88, wz + 0.015)],
        [0.014, 0.018, 0.006], normal_dir=(0, 0, 1), n_cross=4,
    )
    pbi, pbw = _single_weights(len(pv), b_wr)
    ch.add_part(e3d.MeshPart("pommel_ribbon", pv, pu, pt, "crimson_silk", pbi, pbw))

    return ch


# ============================================================================
# 7. CHARACTER 2: YOON SEOL-RIN (Obsidian Glaive Arbiter — concept 2.jpg)
# ============================================================================

def build_yoon_seolrin_v3() -> e3d.RiggedCharacter3D:
    from char_models import create_humanoid_skeleton
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("yoon_seolrin", "Yoon Seol-rin", skel)

    skin_rgb = (250, 230, 218)

    for expr in EXPRESSIONS:
        albedo_f, ilm_f = paint_pixiv_face(
            skin=skin_rgb,
            iris_dark=(74, 38, 10),
            iris_main=(214, 140, 26),
            iris_glow=(255, 228, 118),
            brow_rgb=(24, 20, 32),
            lip_rgb=(208, 114, 118),
            lash_rgb=(20, 16, 26),
            blush_rgb=(240, 138, 142),
            eye_style="yoon",
            expression=expr,
            size=1024,
        )
        mname = "face" if expr == "neutral" else f"face_{expr}"
        ch.add_material(e3d.MaterialSpec(
            name=mname, shader_type=7, albedo_img=albedo_f, spec_img=ilm_f,
            shadow_tint=(0.84, 0.71, 0.75), spec_color=(1.0, 0.98, 0.96),
            rim_color=(0.82, 0.88, 1.0), roughness=0.44, rim_strength=0.30,
            normal_strength=0.0, outline_weight=0.48, outline_color=(0.28, 0.16, 0.22), mat_group=1,
        ))

    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.82, 0.68, 0.74), spec_color=(1.0, 0.98, 0.96),
        rim_color=(0.82, 0.88, 1.0), roughness=0.46, rim_strength=0.34,
        normal_strength=0.0, outline_weight=0.52, outline_color=(0.30, 0.17, 0.22), mat_group=1,
    ))

    hj_alb, hj_spec = make_smooth_hair_texture((24, 24, 36), (86, 94, 134), (10, 10, 18))
    ch.add_material(e3d.MaterialSpec(
        name="hair_jet", shader_type=1, albedo_img=hj_alb, spec_img=hj_spec,
        shadow_tint=(0.46, 0.44, 0.66), spec_color=(0.84, 0.90, 1.0),
        rim_color=(0.74, 0.86, 1.0), roughness=0.24, rim_strength=0.48,
        normal_strength=0.0, outline_weight=0.60, outline_color=(0.06, 0.06, 0.12), mat_group=2,
    ))

    blazer_alb, blazer_norm = make_yoon_blazer_texture()
    ch.add_material(e3d.MaterialSpec(
        name="gothic_blazer", shader_type=2, albedo_img=blazer_alb, normal_img=blazer_norm,
        shadow_tint=(0.50, 0.48, 0.66), spec_color=(0.80, 0.84, 0.96),
        rim_color=(0.76, 0.86, 1.0), roughness=0.46, rim_strength=0.42,
        normal_strength=0.20, outline_weight=0.60, outline_color=(0.07, 0.07, 0.12), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="blazer_sleeve", shader_type=2, normal_img=blazer_norm,
        base_color=(0.16, 0.16, 0.21, 1.0), shadow_tint=(0.48, 0.46, 0.64),
        spec_color=(0.80, 0.84, 0.96), rim_color=(0.76, 0.86, 1.0),
        roughness=0.46, rim_strength=0.42, normal_strength=0.18,
        outline_weight=0.60, outline_color=(0.07, 0.07, 0.12), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="white_collar", shader_type=2,
        base_color=(0.93, 0.92, 0.95, 1.0), shadow_tint=(0.74, 0.72, 0.84),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.88, 0.92, 1.0),
        roughness=0.52, rim_strength=0.30, normal_strength=0.0,
        outline_weight=0.50, outline_color=(0.24, 0.22, 0.30), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="pleated_skirt", shader_type=2, albedo_img=make_pleated_skirt_texture(),
        shadow_tint=(0.74, 0.68, 0.78), spec_color=(1.0, 0.98, 0.96),
        rim_color=(0.90, 0.94, 1.0), roughness=0.50, rim_strength=0.36,
        normal_strength=0.0, outline_weight=0.54, outline_color=(0.26, 0.22, 0.26), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="sheer_stocking", shader_type=8,
        base_color=(0.14, 0.13, 0.18, 1.0), shadow_tint=(0.48, 0.44, 0.62),
        spec_color=(0.88, 0.88, 0.98), rim_color=(0.78, 0.86, 1.0),
        roughness=0.30, rim_strength=0.48, normal_strength=0.0,
        outline_weight=0.56, outline_color=(0.06, 0.06, 0.10), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="stocking_band", shader_type=2,
        base_color=(0.09, 0.09, 0.13, 1.0), shadow_tint=(0.44, 0.42, 0.60),
        spec_color=(0.80, 0.82, 0.94), rim_color=(0.76, 0.86, 1.0),
        roughness=0.38, rim_strength=0.44, normal_strength=0.0,
        outline_weight=0.56, outline_color=(0.05, 0.05, 0.09), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="leather_loafer", shader_type=3,
        base_color=(0.10, 0.10, 0.14, 1.0), shadow_tint=(0.42, 0.40, 0.58),
        spec_color=(0.94, 0.96, 1.0), rim_color=(0.82, 0.90, 1.0),
        roughness=0.16, rim_strength=0.54, normal_strength=0.0,
        outline_weight=0.60, outline_color=(0.05, 0.05, 0.09), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="crimson_tassel", shader_type=2,
        base_color=(0.76, 0.10, 0.16, 1.0), shadow_tint=(0.50, 0.22, 0.34),
        spec_color=(1.0, 0.76, 0.76), rim_color=(1.0, 0.68, 0.52),
        roughness=0.36, rim_strength=0.46, normal_strength=0.0,
        outline_weight=0.58, outline_color=(0.24, 0.05, 0.08), mat_group=8,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="naginata_shaft", shader_type=4,
        base_color=(0.14, 0.14, 0.19, 1.0), shadow_tint=(0.44, 0.42, 0.60),
        spec_color=(0.88, 0.92, 1.0), rim_color=(0.78, 0.88, 1.0),
        roughness=0.26, metallic=0.60, rim_strength=0.44, normal_strength=0.0,
        outline_weight=0.62, outline_color=(0.06, 0.06, 0.10), mat_group=9,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="naginata_blade", shader_type=4, albedo_img=make_blade_texture("naginata"),
        shadow_tint=(0.54, 0.58, 0.74), spec_color=(1.0, 1.0, 1.0),
        rim_color=(0.84, 0.94, 1.0), roughness=0.12, metallic=0.92, rim_strength=0.58,
        normal_strength=0.0, outline_weight=0.64, outline_color=(0.08, 0.09, 0.14), mat_group=9,
    ))

    for p in build_anime_head_topology(skel, "face", "skin"):
        ch.add_part(p)
    for p in build_yoon_hair_v3(skel):
        ch.add_part(p)

    ch.add_part(build_unified_torso_neck(skel, "skin", y_lo=1.360, y_hi=1.454, n_rings=14, n_seg=40, bust_scale=0.0, name="neck_skin"))
    ch.add_part(build_unified_torso_neck(skel, "white_collar", y_lo=1.335, y_hi=1.378, n_rings=8, n_seg=40, radial_offset=0.004, bust_scale=0.0, name="shirt_collar"))
    ch.add_part(build_unified_torso_neck(skel, "gothic_blazer", y_lo=0.885, y_hi=1.352, n_rings=44, n_seg=48, radial_offset=0.006, bust_scale=0.90, name="blazer_torso"))
    ch.add_part(build_unified_torso_neck(skel, "stocking_band", y_lo=0.815, y_hi=0.900, n_rings=10, n_seg=36, radial_offset=0.002, bust_scale=0.0, name="under_shorts"))

    for p in build_continuous_arm_and_hand(skel, -1.0, "blazer_sleeve", "blazer_sleeve", "skin",
                                           glove_split_t=0.96, sleeve_full=True, grip_weapon=True):
        ch.add_part(p)
    for p in build_continuous_arm_and_hand(skel, 1.0, "blazer_sleeve", "blazer_sleeve", "skin",
                                           glove_split_t=0.96, sleeve_full=True, grip_weapon=False):
        ch.add_part(p)

    # Box-pleated ivory mini-skirt (generous flare, zero clipping)
    b_pel = skel.name_to_idx["pelvis"]
    b_sf, b_sb = skel.name_to_idx["skirt_f"], skel.name_to_idx["skirt_b"]
    n_sr, n_sc = 14, 72
    n_pleats = 18
    sgp = np.zeros((n_sr, n_sc + 1, 3), dtype=np.float32)
    sgu = np.zeros((n_sr, n_sc + 1, 2), dtype=np.float32)
    for ri in range(n_sr):
        t = ri / float(n_sr - 1)
        y = 0.905 * (1.0 - t) + 0.675 * t
        rx = 0.150 + 0.068 * (t ** 1.0)
        rz = 0.108 + 0.056 * (t ** 1.0)
        for ci in range(n_sc + 1):
            u = ci / float(n_sc)
            th = (u - 0.5) * 2.0 * math.pi
            st, ct = math.sin(th), math.cos(th)
            pleat = 1.0 + (0.045 * (0.25 + 0.75 * t)) * math.cos(u * n_pleats * 2.0 * math.pi)
            sgp[ri, ci] = [st * rx * pleat, y, -0.005 + ct * rz * pleat]
            sgu[ri, ci] = [u, t]
    sv, su, str_ = _build_grid_mesh(sgp, sgu, cap_bottom=False, cap_top=False)
    sbi = np.zeros((len(sv), 4), dtype=np.int32)
    sbw = np.zeros((len(sv), 4), dtype=np.float32)
    for i, p in enumerate(sv):
        t = np.clip((0.905 - p[1]) / 0.23, 0.0, 1.0)
        b_dir = b_sf if p[2] >= 0 else b_sb
        sbi[i, 0], sbw[i, 0] = b_pel, 1.0 - t * 0.70
        sbi[i, 1], sbw[i, 1] = b_dir, t * 0.70
    ch.add_part(e3d.MeshPart("pleated_skirt", sv, su, str_, "pleated_skirt", sbi, sbw))

    # Naturally draped tailored swallowtail coattails hugging hips smoothly (matches 2.jpg!)
    b_cl1, b_cl2 = skel.name_to_idx["cloth_l1"], skel.name_to_idx["cloth_l2"]
    b_cr1, b_cr2 = skel.name_to_idx["cloth_r1"], skel.name_to_idx["cloth_r2"]
    for side, b1, b2 in ((-1.0, b_cr1, b_cr2), (1.0, b_cl1, b_cl2)):
        for ti, (x_m, z_m, y_end, w_b) in enumerate([
            (0.146, -0.032, 0.48, 0.056),
            (0.088, -0.102, 0.42, 0.072),
        ]):
            pts = [
                (side * x_m,        0.895, z_m),
                (side * x_m * 1.16, 0.730, z_m - 0.034),
                (side * x_m * 1.24, 0.580, z_m - 0.062),
                (side * x_m * 1.28, y_end, z_m - 0.086),
            ]
            cv, cu, ct = e3d.build_ribbon_strand(
                pts, [w_b * 0.85, w_b, w_b * 0.88, w_b * 0.22],
                normal_dir=(side * 0.45, 0.0, -0.89), n_cross=6,
            )
            cbi, cbw = _chain_weights_by_param(cv[:, 1], [(y_end + 0.04, b2), (0.68, b1), (0.89, b_pel)])
            ch.add_part(e3d.MeshPart(f"coattail_{int(side)}_{ti}", cv, cu, ct, "blazer_sleeve", cbi, cbw))

    for side in (-1.0, 1.0):
        for p in build_continuous_leg_and_footwear(
            skel, side, "skin", "sheer_stocking", "leather_loafer",
            split_y=0.635, boot_style="heeled_loafer",
        ):
            ch.add_part(p)

    # Signature Seol-woldo Obsidian Glaive / Naginata
    wx, wy, wz = -0.28, 0.81, 0.05
    b_wr, b_wt = skel.name_to_idx["weapon_root"], skel.name_to_idx["weapon_tassel"]
    sh_v, sh_u, sh_t = e3d.build_lofted_tube([
        (np.array([wx, wy - 0.76, wz], np.float32), 0.014, 0.014, 0.0, 0.0),
        (np.array([wx, wy + 0.00, wz], np.float32), 0.015, 0.015, 0.5, 0.0),
        (np.array([wx, wy + 0.78, wz], np.float32), 0.017, 0.017, 1.0, 0.0),
    ], n_seg=14)
    sbi, sbw = _single_weights(len(sh_v), b_wr)
    ch.add_part(e3d.MeshPart("naginata_shaft", sh_v, sh_u, sh_t, "naginata_shaft", sbi, sbw))

    for cy, cr in [(wy - 0.77, 0.020), (wy + 0.76, 0.025), (wy + 0.82, 0.021)]:
        cv, cu, ct = e3d.build_uv_sphere((wx, cy, wz), cr, cr * 1.15, cr, 14, 10)
        cbi, cbw = _single_weights(len(cv), b_wr)
        ch.add_part(e3d.MeshPart(f"naginata_collar_{cy:.2f}", cv, cu, ct, "naginata_shaft", cbi, cbw))

    blade_2d = [
        (wx - 0.012, wy + 0.80), (wx - 0.016, wy + 0.99), (wx - 0.010, wy + 1.18),
        (wx + 0.012, wy + 1.35), (wx + 0.054, wy + 1.49), (wx + 0.042, wy + 1.31),
        (wx + 0.030, wy + 1.12), (wx + 0.024, wy + 0.93), (wx + 0.014, wy + 0.80),
    ]
    bv, bu, bt = e3d.build_extruded_blade(blade_2d, spine_offset_z=wz, max_half_thick=0.011)
    bbi, bbw = _single_weights(len(bv), b_wr)
    ch.add_part(e3d.MeshPart("naginata_blade", bv, bu, bt, "naginata_blade", bbi, bbw))

    for ti, xoff in enumerate((-0.024, -0.036)):
        tv, tu, ttr = e3d.build_ribbon_strand(
            [(wx + xoff * 0.5, wy + 0.74, wz + 0.01), (wx + xoff * 1.15, wy + 0.58, wz + 0.016), (wx + xoff * 1.35, wy + 0.40, wz + 0.020)],
            [0.012, 0.020, 0.008], normal_dir=(0, 0, 1), n_cross=6,
        )
        tbi, tbw = _single_weights(len(tv), b_wt)
        ch.add_part(e3d.MeshPart(f"naginata_tassel_{ti}", tv, tu, ttr, "crimson_tassel", tbi, tbw))

    return ch
