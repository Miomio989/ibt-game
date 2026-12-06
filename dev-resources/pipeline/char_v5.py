"""
Immortal Blades Tournament — AAA High-Poly Anime Characters (v5)
Built on:
  * Unified Watertight Catmull-Clark SubD Female Anime Body (mesh_subd.py) — ZERO detached limbs!
  * 1:1 face-stylization-template.png Sculpted Head (front, 3/4, AND upturned-nose side profile)
  * 2048px PaintTool SAI / Pixiv Face Painter (7-layer jewel irises, calligraphic winged lashes,
    delicate nose tick, refined gradient lips, warm airbrush blush, brow-through-bangs ILM channel)
  * 3-Tier Multi-Layered Silky Anime Hair with unified dome normals + wispy flyaway strands
  * High-detail tailored garments & weapons faithful to concept/1.png & concept/2.jpg
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import engine3d as e3d
import mesh_subd
import garment_kit as gk


# ============================================================================
# SHARED TOPOLOGY & MATH HELPERS
# ============================================================================

def _smoothstep(a: float, b: float, x):
    t = np.clip((x - a) / (b - a + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _catmull_rom(pts: np.ndarray, samples_per_seg: int = 6) -> np.ndarray:
    n = len(pts)
    if n < 2:
        return pts.copy()
    ext = np.vstack([pts[0] * 2 - pts[1], pts, pts[-1] * 2 - pts[-2]])
    out = []
    for i in range(n - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=(i == n - 2), dtype=np.float32)
        t2, t3 = ts * ts, ts * ts * ts
        seg = 0.5 * (
            (2.0 * p1)[None, :]
            + (-p0 + p2)[None, :] * ts[:, None]
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3)[None, :] * t2[:, None]
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3)[None, :] * t3[:, None]
        )
        out.append(seg)
    return np.vstack(out).astype(np.float32)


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
    st = sorted(stops, key=lambda x: x[0])
    for i in range(n):
        p = float(param[i])
        if p <= st[0][0]:
            bi[i, 0], bw[i, 0] = st[0][1], 1.0
        elif p >= st[-1][0]:
            bi[i, 0], bw[i, 0] = st[-1][1], 1.0
        else:
            for k in range(len(st) - 1):
                p0, b0 = st[k]
                p1, b1 = st[k + 1]
                if p0 <= p <= p1:
                    t = (p - p0) / max(1e-6, p1 - p0)
                    t = t * t * (3.0 - 2.0 * t)
                    bi[i, 0], bw[i, 0] = b0, 1.0 - t
                    bi[i, 1], bw[i, 1] = b1, t
                    break
    return bi, bw


def _build_grid_mesh(
    verts_grid: np.ndarray,
    uvs_grid: np.ndarray,
    cap_bottom: bool = False,
    cap_top: bool = False,
    flip_winding: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_r, n_c, _ = verts_grid.shape
    verts = verts_grid.reshape(-1, 3).astype(np.float32)
    uvs = uvs_grid.reshape(-1, 2).astype(np.float32)
    tris = []
    for r in range(n_r - 1):
        for c in range(n_c - 1):
            a = r * n_c + c
            b = a + 1
            d = (r + 1) * n_c + c
            e = d + 1
            if flip_winding:
                tris.append([a, d, e])
                tris.append([a, e, b])
            else:
                tris.append([a, b, e])
                tris.append([a, e, d])
    v_list = [verts]
    u_list = [uvs]
    base_idx = len(verts)
    if cap_bottom:
        cb = verts_grid[0].mean(axis=0, keepdims=True).astype(np.float32)
        v_list.append(cb)
        u_list.append(np.array([[0.5, 0.0]], dtype=np.float32))
        for c in range(n_c - 1):
            if flip_winding:
                tris.append([base_idx, c, c + 1])
            else:
                tris.append([base_idx, c + 1, c])
        base_idx += 1
    if cap_top:
        ct = verts_grid[-1].mean(axis=0, keepdims=True).astype(np.float32)
        v_list.append(ct)
        u_list.append(np.array([[0.5, 1.0]], dtype=np.float32))
        row0 = (n_r - 1) * n_c
        for c in range(n_c - 1):
            if flip_winding:
                tris.append([base_idx, row0 + c + 1, row0 + c])
            else:
                tris.append([base_idx, row0 + c, row0 + c + 1])
    return (
        np.vstack(v_list).astype(np.float32),
        np.vstack(u_list).astype(np.float32),
        np.asarray(tris, dtype=np.int32),
    )


def _compute_ao_gradient(pos: np.ndarray, y_lo: float, y_hi: float, lo_val: float = 0.84, hi_val: float = 1.0) -> np.ndarray:
    t = np.clip((pos[:, 1] - y_lo) / max(1e-5, y_hi - y_lo), 0.0, 1.0)
    return (lo_val + (hi_val - lo_val) * t).astype(np.float32)


def _build_sculpted_ribbon_bow(
    skel: e3d.Skeleton,
    name: str,
    center: Tuple[float, float, float],
    bone_name: str,
    mat_name: str,
    scale: float = 1.0,
    facing=(0.0, 0.0, 1.0),
    tail_len: float = 0.075,
    sim_role: str = "",
) -> List[e3d.MeshPart]:
    b_idx = skel.name_to_idx[bone_name]
    c = np.asarray(center, dtype=np.float32)
    fwd = np.asarray(facing, dtype=np.float32)
    fwd /= (np.linalg.norm(fwd) + 1e-8)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(up, fwd)
    if np.linalg.norm(right) < 1e-4:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right /= (np.linalg.norm(right) + 1e-8)
    up = np.cross(fwd, right)
    up /= (np.linalg.norm(up) + 1e-8)

    parts = []
    kv, ku, kt = e3d.build_uv_sphere((0.0, 0.0, 0.0), 0.009 * scale, 0.0085 * scale, 0.0075 * scale, 12, 10)
    kv_w = c[None, :] + right[None, :] * kv[:, 0:1] + up[None, :] * kv[:, 1:2] + fwd[None, :] * kv[:, 2:3]
    kbi, kbw = _single_weights(len(kv_w), b_idx)
    parts.append(e3d.MeshPart(f"{name}_knot", kv_w.astype(np.float32), ku, kt, mat_name, kbi, kbw,
                              ao=np.full((len(kv_w),), 0.90, np.float32)))

    n_s, n_w = 18, 6
    for s_sign, s_tag in ((-1.0, "r"), (1.0, "l")):
        gp = np.zeros((n_s, n_w, 3), dtype=np.float32)
        guv = np.zeros((n_s, n_w, 2), dtype=np.float32)
        for ri in range(n_s):
            t = ri / float(n_s - 1)
            th = t * 2.0 * math.pi
            lx = s_sign * (0.036 * scale * math.sin(th * 0.5))
            ly = 0.015 * scale * math.sin(th)
            lz = 0.014 * scale * (math.sin(th * 0.5) ** 1.3) + 0.004 * scale * math.cos(th)
            p_mid = c + right * lx + up * ly + fwd * lz
            w_h = (0.005 + 0.013 * math.sin(th * 0.5)) * scale
            for ci in range(n_w):
                u = (ci / float(n_w - 1)) - 0.5
                p_edge = p_mid + up * (u * 2.0 * w_h) + fwd * (0.003 * scale * (1.0 - 4.0 * u * u))
                gp[ri, ci] = p_edge
                guv[ri, ci] = [ci / float(n_w - 1), t]
        v, u, tr = _build_grid_mesh(gp, guv, cap_bottom=False, cap_top=False)
        bi, bw = _single_weights(len(v), b_idx)
        # Fold shading: dark pinched throat at the knot, lit crown of the loop, soft darker edges
        loop_ao = np.zeros((n_s, n_w), np.float32)
        for ri in range(n_s):
            crown = math.sin(ri / float(n_s - 1) * math.pi) ** 0.8
            for ci in range(n_w):
                edge = 1.0 - 0.14 * abs(ci / float(n_w - 1) - 0.5) * 2.0
                loop_ao[ri, ci] = (0.52 + 0.48 * crown) * edge
        parts.append(e3d.MeshPart(f"{name}_loop_{s_tag}", v, u, tr, mat_name, bi, bw,
                                  ao=loop_ao.reshape(-1)))

    for s_sign, s_tag, len_m in ((-1.0, "r", 0.92), (1.0, "l", 1.06)):
        L = tail_len * len_m * scale
        n_tr = 12
        gp = np.zeros((n_tr, 5, 3), dtype=np.float32)
        guv = np.zeros((n_tr, 5, 2), dtype=np.float32)
        for ri in range(n_tr):
            t = ri / float(n_tr - 1)
            px = s_sign * (0.006 + 0.024 * t) * scale + 0.005 * scale * math.sin(t * 4.0)
            py = -L * t
            pz = (0.008 + 0.006 * math.sin(t * 3.1)) * scale
            p_m = c + right * px + up * py + fwd * pz
            w_t = (0.006 + 0.006 * math.sin(t * math.pi * 0.72)) * scale * (1.0 - 0.65 * (t ** 3))
            for ci in range(5):
                u = (ci / 4.0) - 0.5
                notch = (0.008 * scale * (1.0 - 2.0 * abs(u))) if ri == n_tr - 1 else 0.0
                gp[ri, ci] = p_m + right * (u * 2.0 * w_t) + up * notch
                guv[ri, ci] = [ci / 4.0, t]
        v, u, tr = _build_grid_mesh(gp, guv, cap_bottom=False, cap_top=False)
        bi, bw = _single_weights(len(v), b_idx)
        tail_ao = np.zeros((n_tr, 5), np.float32)
        for ri in range(n_tr):
            tail_ao[ri, :] = 0.60 + 0.40 * (ri / float(n_tr - 1)) ** 0.7
        parts.append(e3d.MeshPart(f"{name}_tail_{s_tag}", v, u, tr, mat_name, bi, bw,
                                  ao=tail_ao.reshape(-1), sim_role=sim_role))
    return parts


# ============================================================================
# 1. CONFORMAL 1:1 FACE UV & 2048px PAINTTOOL SAI / PIXIV FACE PAINTER
#    Calibrated directly to concept/face-stylization-template.png + 1.png + 2.jpg
# ============================================================================

FACE_Y_MIN = 1.430
FACE_Y_MAX = 1.678
FACE_SPAN_Y = FACE_Y_MAX - FACE_Y_MIN
FACE_R_EFF = 0.095
FACE_ANG_LINEAR = math.radians(60.0)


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


def _face_world_to_px(x: float, y: float, z_approx: float, W: int) -> Tuple[float, float]:
    u, v = _face_xy_to_uv(x, y, z_approx)
    return (u * W, (1.0 - v) * W)


EXPRESSIONS = {
    #           eye_open lid_drop brow_tilt brow_y  mouth     eye_mode  blush_str
    "neutral": (0.94,    0.10,   -0.002,    0.000, "poised",  "open",   0.62),
    "attack":  (0.96,    0.10,   -0.013,   -0.004, "shout",   "open",   0.56),
    "hurt":    (0.00,    0.00,    0.014,    0.004, "grimace", "wince",  1.00),
    "victory": (0.86,    0.16,   -0.002,    0.003, "smile",   "open",   0.82),
    "smirk":   (0.92,    0.12,   -0.005,    0.001, "smirk",   "open",   0.66),
    "fierce":  (0.94,    0.15,   -0.015,   -0.004, "grin",    "open",   0.60),
    "blink":   (0.00,    0.00,    0.000,   -0.001, "poised",  "blink",  0.62),
}


def paint_sai_pixiv_face(
    skin: Tuple[int, int, int],
    iris_dark: Tuple[int, int, int],
    iris_main: Tuple[int, int, int],
    iris_glow: Tuple[int, int, int],
    brow_rgb: Tuple[int, int, int],
    lip_rgb: Tuple[int, int, int],
    lash_rgb: Tuple[int, int, int] = (28, 12, 18),
    blush_rgb: Tuple[int, int, int] = (246, 134, 142),
    eye_style: str = "baek",
    expression: str = "neutral",
    size: int = 1024,
) -> Tuple[Image.Image, Image.Image]:
    """
    2048->1024 PaintTool SAI / Pixiv 2D Anime Face Painter calibrated directly to
    concept/face-stylization-template.png, 1.png (Baek), and 2.jpg (Yoon).
    ILM Channels:
      R: 0..175 = delicate lower-lip/nose pinpoint gloss; 220..255 = eyebrow-through-bangs ghost mask!
      G: cel shadow threshold bias (128 = neutral, <128 = earlier soft shadow, >128 = brighter center)
      B: 0..255 = unlit preservation mask (keeps eyes, winged lashes, brows, nose tick & lip ink razor-crisp!)
    """
    eye_open, lid_drop, brow_tilt, brow_y, mouth_kind, eye_mode, blush_str = EXPRESSIONS[expression]
    W = size * 2
    img = Image.new("RGBA", (W, W), (*skin, 255))

    ilm_r = Image.new("L", (W, W), 0)
    ilm_g = Image.new("L", (W, W), 132)
    ilm_b = Image.new("L", (W, W), 0)

    def P(x, y, z=0.091):
        return _face_world_to_px(x, y, z, W)

    px_m = W / FACE_SPAN_Y

    # 1. Soft PaintTool SAI ambient warmth (delicate upper forehead transition + chin-underneath glow + temple softness)
    #    Note: Crisp bang cast shadows now come from our REAL directional C++ shadow map!
    #    Here we only paint subtle, natural PaintTool SAI skin temperature gradients.
    grad_layer = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    gd = ImageDraw.Draw(grad_layer)
    dg_ilm = ImageDraw.Draw(ilm_g)

    # Subtle warm rose-peach temple & upper-hairline tint
    fore_tint = (int(skin[0] * 0.94), int(skin[1] * 0.84), int(skin[2] * 0.86), 55)
    x0, y0 = P(-0.098, 1.675, 0.055)
    x1, y1 = P(0.098, 1.568, 0.090)
    gd.rectangle([x0, y0, x1, y1], fill=fore_tint)
    dg_ilm.rectangle([x0, y0, x1, y1], fill=116)

    # Bright clean T-zone ILM bias so center face stays luminous porcelain like PaintTool SAI!
    cx_b, cy_b = P(0.0, 1.504, 0.092)
    dg_ilm.ellipse([cx_b - 0.048 * px_m, cy_b - 0.052 * px_m, cx_b + 0.048 * px_m, cy_b + 0.052 * px_m], fill=148)

    # Soft chin-underside shadow transition
    nx0, ny0 = P(-0.092, 1.440, 0.055)
    nx1, ny1 = P(0.092, 1.425, 0.055)
    gd.rectangle([nx0, ny0, nx1, ny1], fill=(int(skin[0] * 0.88), int(skin[1] * 0.74), int(skin[2] * 0.78), 95))
    dg_ilm.rectangle([nx0, ny0, nx1, ny1], fill=92)

    # v8 sculpted facial planes: cheekbone light, hollow under the cheekbone, jaw shadow.
    # These are painted into the ILM shadow-bias channel so the cel terminator itself
    # wraps the face instead of sitting on it like a flat mask.
    for s_side in (-1, 1):
        # cheekbone catch-light
        cbx, cby = P(s_side * 0.040, 1.5085, 0.090)
        dg_ilm.ellipse([cbx - 0.020 * px_m, cby - 0.011 * px_m,
                        cbx + 0.020 * px_m, cby + 0.011 * px_m], fill=166)
        # cheek hollow (soft rose shadow)
        chx, chy = P(s_side * 0.052, 1.4870, 0.088)
        dg_ilm.ellipse([chx - 0.017 * px_m, chy - 0.009 * px_m,
                        chx + 0.017 * px_m, chy + 0.009 * px_m], fill=104)
        # jawline shadow band
        jx, jy = P(s_side * 0.060, 1.4630, 0.080)
        dg_ilm.ellipse([jx - 0.022 * px_m, jy - 0.008 * px_m,
                        jx + 0.022 * px_m, jy + 0.008 * px_m], fill=112)
    # temple shadow next to the hairline
    for s_side in (-1, 1):
        tx, ty = P(s_side * 0.070, 1.545, 0.070)
        dg_ilm.ellipse([tx - 0.016 * px_m, ty - 0.014 * px_m,
                        tx + 0.016 * px_m, ty + 0.014 * px_m], fill=110)

    grad_layer = grad_layer.filter(ImageFilter.GaussianBlur(radius=0.008 * px_m))
    ilm_g = ilm_g.filter(ImageFilter.GaussianBlur(radius=0.007 * px_m))
    img = Image.alpha_composite(img, grad_layer)

    # 2. Lush Airbrushed PaintTool SAI Cheek Blush + Warm Eyelid Wash (exact face-stylization-template.png warmth!)
    blush = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    bd = ImageDraw.Draw(blush)
    for s in (-1, 1):
        # Soft broad coral-peach cheek bloom sitting naturally right beneath outer eye
        bx, by = P(s * 0.044, 1.491, 0.084)
        rx, ry = 0.0265 * px_m, 0.0135 * px_m
        bd.ellipse([bx - rx, by - ry, bx + rx, by + ry], fill=(*blush_rgb, int(92 * blush_str)))
        bd.ellipse([bx - rx * 0.55, by - ry * 0.50, bx + rx * 0.55, by + ry * 0.50],
                   fill=(246, 118, 128, int(48 * blush_str)))
        # Delicate warm peach-rose eyeshadow wash right above upper lash arch!
        ex_w, ey_w = P(s * 0.039, 1.525, 0.086)
        bd.ellipse([ex_w - 0.022 * px_m, ey_w - 0.006 * px_m, ex_w + 0.022 * px_m, ey_w + 0.006 * px_m],
                   fill=(232, 146, 152, 52 if eye_style == "baek" else 34))
    if expression == "hurt":
        bx, by = P(0.0, 1.492, 0.092)
        bd.ellipse([bx - 0.038 * px_m, by - 0.011 * px_m, bx + 0.038 * px_m, by + 0.011 * px_m],
                   fill=(*blush_rgb, 108))
    blush = blush.filter(ImageFilter.GaussianBlur(radius=0.0085 * px_m))
    img = Image.alpha_composite(img, blush)

    # Ultra-delicate anime blush hatching ONLY on expressive hurt/victory (subtle & refined on neutral!)
    if blush_str >= 0.72:
        hatch = Image.new("RGBA", (W, W), (0, 0, 0, 0))
        hd = ImageDraw.Draw(hatch)
        ha = int(85 * blush_str)
        for s in (-1, 1):
            for k in range(5):
                hx, hy = P(s * (0.034 + 0.0044 * k), 1.491, 0.085)
                dx, dy = 0.0020 * px_m, 0.0038 * px_m
                hd.line([(hx - dx, hy + dy), (hx + dx, hy - dy)],
                        fill=(232, 92, 108, ha), width=max(2, int(0.00068 * px_m)))
        hatch = hatch.filter(ImageFilter.GaussianBlur(radius=0.8))
        img = Image.alpha_composite(img, hatch)

    # 3. EXACT face-stylization-template.png ANIME EYES (7-Layer PaintTool SAI Jewel Rendering!)
    ov = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    dr_ilm = ImageDraw.Draw(ilm_r)
    db_ilm = ImageDraw.Draw(ilm_b)

    # Exact template golden eye layout: expressive, soulful, balanced spacing, full iris coverage!
    xi = 0.0075
    xo = 0.0845
    yc = 1.5140
    ts = np.linspace(0.0, 1.0, 96)

    # Larger expressive face-stylization-template.png eye proportions (readable even at gameplay sprite scale!)
    eye_h_mult = 1.02 if eye_style in ("baek", "seolah", "yeseul") else (0.96 if eye_style in ("chae", "ahrin") else 0.94)
    outer_lift = 0.0070 if eye_style in ("baek", "ahrin") else (0.0048 if eye_style in ("seolah", "yeseul") else 0.0056)

    for s in (-1, 1):
        xs = s * (xi + ts * (xo - xi))
        zs = 0.090 - 0.017 * (ts ** 1.48)
        tilt = outer_lift + (-brow_tilt * 0.24)
        base_y = yc - 0.0032 + tilt * ts

        open_up = eye_open * (1.0 - lid_drop * 0.42)
        h_up = 0.0232 * eye_h_mult * open_up
        h_lo = 0.0084 * eye_h_mult * max(eye_open, 0.0)
        # Signature template upper arch: graceful inner rise -> sleek arched crown -> cat-eye sweep!
        up_curve = np.sin(np.pi * (ts ** 0.64)) ** 0.48
        if lid_drop > 0.06:
            up_curve = np.minimum(up_curve, 0.85 - 0.16 * lid_drop)
        up_y = base_y + h_up * up_curve
        lo_y = base_y - h_lo * (np.sin(np.pi * (ts ** 0.82)) ** 0.78)

        up_pts = [P(x, y, z) for x, y, z in zip(xs, up_y, zs)]
        lo_pts = [P(x, y, z) for x, y, z in zip(xs, lo_y, zs)]

        if eye_mode == "open":
            eye_poly = up_pts + lo_pts[::-1]
            db_ilm.polygon(eye_poly, fill=255)

            eye_mask = Image.new("L", (W, W), 0)
            ImageDraw.Draw(eye_mask).polygon(eye_poly, fill=255)
            patch = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            pd = ImageDraw.Draw(patch)

            # Layer 1: Luminous pearlescent sclera + soft cool lavender-blue upper-lid cast shadow!
            pd.polygon(eye_poly, fill=(254, 252, 254, 255))
            sc_sh = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            sc_band = up_pts + [(p[0], p[1] + 0.0052 * px_m) for p in up_pts[::-1]]
            ImageDraw.Draw(sc_sh).polygon(sc_band, fill=(196, 194, 224, 118))
            # Soft warm pink caruncle glow at inner eye corner
            ic_p = P(s * (xi + 0.002), base_y[0] + 0.001, 0.090)
            ImageDraw.Draw(sc_sh).ellipse([ic_p[0] - 0.005 * px_m, ic_p[1] - 0.004 * px_m,
                                           ic_p[0] + 0.005 * px_m, ic_p[1] + 0.004 * px_m],
                                          fill=(242, 178, 186, 82))
            sc_sh = sc_sh.filter(ImageFilter.GaussianBlur(radius=0.0018 * px_m))
            patch = Image.alpha_composite(patch, sc_sh)

            # Layer 2-7: LARGE, LUMINOUS PAINTTOOL SAI JEWEL IRIS (matching face-stylization-template.png!)
            icx = s * (xi + 0.485 * (xo - xi))
            icy = yc + 0.0088 * open_up
            irx = 0.0205
            iry = 0.0232
            cxp, cyp = P(icx, icy, 0.085)
            rxp = irx * px_m
            ryp = iry * px_m

            ir_mask = Image.new("L", (W, W), 0)
            ImageDraw.Draw(ir_mask).ellipse([cxp - rxp, cyp - ryp, cxp + rxp, cyp + ryp], fill=255)

            top_y = int(max(0, cyp - ryp - 2))
            bot_y = int(min(W - 1, cyp + ryp + 2))
            ys_arr = np.arange(W, dtype=np.float32)
            tv = np.clip((ys_arr - top_y) / max(1.0, bot_y - top_y), 0.0, 1.0)[:, None]
            t_lo = np.clip(tv / 0.46, 0.0, 1.0)
            t_hi = np.maximum(0.0, (tv - 0.46) / 0.54)
            c_dk = np.array(iris_dark, dtype=np.float32)
            c_mn = np.array(iris_main, dtype=np.float32)
            c_gl = np.array(iris_glow, dtype=np.float32)
            col_ramp = np.where(
                tv < 0.46,
                c_dk + (c_mn - c_dk) * (t_lo ** 0.72),
                c_mn + (c_gl - c_mn) * (t_hi ** 0.85),
            )
            grad_rgb = np.repeat(col_ramp[:, None, :], W, axis=1).astype(np.uint8)
            patch.paste(Image.fromarray(grad_rgb, "RGB").convert("RGBA"), (0, 0), ir_mask)

            # Luminous PaintTool SAI lower translucent crescent + fine crystalline radial fibers
            cres = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            cd = ImageDraw.Draw(cres)
            cd.ellipse([cxp - rxp * 0.82, cyp + ryp * 0.10, cxp + rxp * 0.82, cyp + ryp * 0.90],
                       fill=(*iris_glow, 245))
            # Bright luminous core crescent inside lower iris
            bright_core = (min(255, iris_glow[0] + 30), min(255, iris_glow[1] + 45), min(255, iris_glow[2] + 35), 175)
            cd.ellipse([cxp - rxp * 0.58, cyp + ryp * 0.32, cxp + rxp * 0.58, cyp + ryp * 0.78],
                       fill=bright_core)
            for ai in range(28):
                ang = (ai / 28.0) * 2.0 * math.pi
                x1r = cxp + math.cos(ang) * rxp * 0.28
                y1r = cyp + math.sin(ang) * ryp * 0.28
                x2r = cxp + math.cos(ang) * rxp * 0.90
                y2r = cyp + math.sin(ang) * ryp * 0.90
                spoke_col = (*iris_glow, 118) if math.sin(ang) > -0.15 else (*iris_dark, 110)
                cd.line([(x1r, y1r), (x2r, y2r)], fill=spoke_col, width=max(2, int(0.00072 * px_m)))
            cres = cres.filter(ImageFilter.GaussianBlur(radius=0.0016 * px_m))
            cres_m = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            cres_m.paste(cres, (0, 0), ir_mask)
            patch = Image.alpha_composite(patch, cres_m)

            # Soft-diffused deep limbal ring + upper-eyelid shadow band masked strictly to iris
            limbal = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            ld = ImageDraw.Draw(limbal)
            ld.ellipse([cxp - rxp, cyp - ryp, cxp + rxp, cyp + ryp],
                       outline=(*iris_dark, 250), width=max(3, int(0.0022 * px_m)))
            top_sh = up_pts + [(p[0], p[1] + 0.0085 * px_m) for p in up_pts[::-1]]
            ld.polygon(top_sh, fill=(*iris_dark, 165))
            limbal = limbal.filter(ImageFilter.GaussianBlur(radius=0.0010 * px_m))
            limbal_m = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            limbal_m.paste(limbal, (0, 0), ir_mask)
            patch = Image.alpha_composite(patch, limbal_m)
            pd = ImageDraw.Draw(patch)

            # Crisp deep pupil + subtle colored jewel ring
            pr = 0.26 if expression in ("attack", "fierce") else 0.29
            py_off = ryp * 0.01
            pd.ellipse([cxp - rxp * (pr + 0.11), cyp - ryp * (pr * 1.15 + 0.11) + py_off,
                        cxp + rxp * (pr + 0.11), cyp + ryp * (pr * 1.15 + 0.11) + py_off],
                       fill=(*iris_dark, 210))
            pd.ellipse([cxp - rxp * pr, cyp - ryp * pr * 1.14 + py_off,
                        cxp + rxp * pr, cyp + ryp * pr * 1.14 + py_off],
                       fill=(16, 6, 14, 255))

            # Crisp outer limbal edge polish
            pd.ellipse([cxp - rxp, cyp - ryp, cxp + rxp, cyp + ryp],
                       outline=(int(iris_dark[0] * 0.65), int(iris_dark[1] * 0.65), int(iris_dark[2] * 0.65), 255),
                       width=max(2, int(0.0013 * px_m)))

            # SIGNATURE PAINTTOOL SAI CATCHLIGHTS (crisp asymmetric twin ovals + jewel micro-sparkle!)
            hx1, hy1 = cxp - rxp * 0.42, cyp - ryp * 0.28
            pd.ellipse([hx1 - rxp * 0.27, hy1 - ryp * 0.22, hx1 + rxp * 0.27, hy1 + ryp * 0.22],
                       fill=(255, 255, 255, 255))
            hx2, hy2 = cxp + rxp * 0.40, cyp + ryp * 0.34
            pd.ellipse([hx2 - rxp * 0.13, hy2 - ryp * 0.11, hx2 + rxp * 0.13, hy2 + ryp * 0.11],
                       fill=(255, 255, 255, 252))
            hx3, hy3 = cxp + rxp * 0.28, cyp - ryp * 0.38
            pd.ellipse([hx3 - rxp * 0.08, hy3 - ryp * 0.07, hx3 + rxp * 0.08, hy3 + ryp * 0.07],
                       fill=(255, 252, 255, 225))

            ov.paste(patch, (0, 0), eye_mask)

            # CALLIGRAPHIC LAYERED UPPER EYELASH ARCH + DELICATE FEATHERED OUTER WING (exact template!)
            lash_scale = 1.30 if eye_style == "baek" else 1.14
            thick_arr = np.interp(ts, [0.0, 0.15, 0.52, 0.86, 1.0],
                                  [0.0012, 0.0052, 0.0078, 0.0068, 0.0024]) * lash_scale
            outer_up = [P(x, y + th, z) for x, y, z, th in zip(xs, up_y, zs, thick_arr)]
            flick_pt = P(s * (xo + 0.0095), up_y[-1] + 0.0042 + max(0.0, -brow_tilt) * 0.18, zs[-1] - 0.003)
            lash_poly = up_pts + [flick_pt] + outer_up[::-1]
            d.polygon(lash_poly, fill=(*lash_rgb, 255))
            db_ilm.polygon(lash_poly, fill=255)

            # Sleek horizontal-sweeping PaintTool SAI outer cat-eye flick (matches template bottom-left & 1.png!)
            bx_l, by_l, bz_l = xs[-6], up_y[-6] + thick_arr[-6] * 0.35, zs[-6]
            p_b1 = P(bx_l, by_l + 0.0016, bz_l)
            p_b2 = P(bx_l, by_l - 0.0014, bz_l)
            p_tip = P(bx_l + s * 0.0086, by_l + 0.0014, bz_l - 0.003)
            d.polygon([p_b1, p_b2, p_tip], fill=(*lash_rgb, 242))
            db_ilm.polygon([p_b1, p_b2, p_tip], fill=248)

            # Subtle warm reddish-brown / wine eyeliner accent hugging upper lash (signature template detail!)
            liner_col = (min(255, iris_dark[0] + 50), min(255, iris_dark[1] + 24), min(255, iris_dark[2] + 24), 165)
            liner_pts = [P(x, y + th * 0.62, z) for x, y, z, th in zip(xs[14:-8], up_y[14:-8], zs[14:-8], thick_arr[14:-8])]
            d.line(liner_pts, fill=liner_col, width=max(2, int(0.00105 * px_m)))

            # v7 SIGNATURE face-stylization-template.png DOUBLE-EYELID FOLD CREASE (instant 90s/00s anime VN depth!)
            fold_col = (int(skin[0] * 0.56), int(skin[1] * 0.34), int(skin[2] * 0.36), 192)
            fold_pts = [P(x, y + th + 0.0036 + 0.0014 * math.sin(math.pi * t), z)
                        for x, y, z, th, t in zip(xs[10:-10], up_y[10:-10], zs[10:-10], thick_arr[10:-10], ts[10:-10])]
            d.line(fold_pts, fill=fold_col, width=max(2, int(0.00072 * px_m)))
            db_ilm.line(fold_pts, fill=195, width=max(2, int(0.00080 * px_m)))

            # Delicate PaintTool SAI anime diagonal cheek blush hatch accents (template signature!)
            if expression not in ("fierce",):
                h_col = (blush_rgb[0], max(0, blush_rgb[1] - 24), max(0, blush_rgb[2] - 22), 78)
                for hi in range(4):
                    hx0 = s * (xi + 0.008 + hi * 0.0068)
                    hy0 = yc - 0.0155
                    d.line([P(hx0 - 0.0018, hy0 - 0.0032, 0.090), P(hx0 + 0.0018, hy0 + 0.0028, 0.090)],
                           fill=h_col, width=max(1, int(0.00058 * px_m)))

            # Airy open inner-lower edge + delicate sepia-tinted outer lower lash rim (NEVER heavy circled sticker!)
            lo_outer = [P(x, y, z) for x, y, z in zip(xs[48:-4], lo_y[48:-4], zs[48:-4])]
            lo_col = (int(lash_rgb[0] * 1.4 + 42), int(lash_rgb[1] * 1.4 + 22), int(lash_rgb[2] * 1.4 + 26), 195)
            d.line(lo_outer, fill=lo_col, width=max(2, int(0.0011 * px_m)))
            db_ilm.line(lo_outer, fill=215, width=max(2, int(0.0013 * px_m)))

            # Delicate calligraphic double-eyelid crease cleanly curving above upper lash arch!
            cr_ts = ts[8:-8]
            cr_xs = s * (xi + cr_ts * (xo - xi))
            cr_zs = 0.090 - 0.017 * (cr_ts ** 1.48)
            cr_ys = up_y[8:-8] + 0.0052 + 0.0020 * np.sin(np.pi * cr_ts)
            cr_pts = [P(x, y, z) for x, y, z in zip(cr_xs, cr_ys, cr_zs)]
            crease_col = (int(skin[0] * 0.50), int(skin[1] * 0.30), int(skin[2] * 0.34), 218)
            d.line(cr_pts, fill=crease_col, width=max(2, int(0.00082 * px_m)))
            db_ilm.line(cr_pts, fill=215, width=max(2, int(0.0010 * px_m)))

        elif eye_mode == "blink":
            cl_y = yc - 0.003 + 0.0028 * ts - 0.0052 * np.sin(np.pi * ts)
            cl_pts = [P(x, y, z) for x, y, z in zip(xs, cl_y, zs)]
            thick_c = np.interp(ts, [0, 0.5, 1.0], [0.0012, 0.0046, 0.0020])
            out_c = [P(x, y + th, z) for x, y, z, th in zip(xs, cl_y, zs, thick_c)]
            fl_c = P(s * (xo + 0.0080), cl_y[-1] + 0.0030, zs[-1] - 0.002)
            d.polygon(cl_pts + [fl_c] + out_c[::-1], fill=(*lash_rgb, 255))
            db_ilm.polygon(cl_pts + [fl_c] + out_c[::-1], fill=255)
            cr_pts = [P(x, y + 0.0068, z) for x, y, z in zip(xs[8:-6], cl_y[8:-6], zs[8:-6])]
            d.line(cr_pts, fill=(int(skin[0] * 0.52), int(skin[1] * 0.32), int(skin[2] * 0.36), 195),
                   width=max(2, int(0.00085 * px_m)))

        else:  # authentic expressive PaintTool SAI pained squint (inspired by template bottom-right!)
            sq_y = yc + 0.001 + 0.0045 * np.sin(np.pi * (ts ** 0.75)) - 0.003 * ts
            sq_pts = [P(x, y, z) for x, y, z in zip(xs, sq_y, zs)]
            th_sq = np.interp(ts, [0.0, 0.25, 0.72, 1.0], [0.0012, 0.0042, 0.0046, 0.0016])
            out_sq = [P(x, y + th, z) for x, y, z, th in zip(xs, sq_y, zs, th_sq)]
            d.polygon(sq_pts + out_sq[::-1], fill=(*lash_rgb, 255))
            db_ilm.polygon(sq_pts + out_sq[::-1], fill=255)
            # Subtle pained lower lid crease + delicate glistening tear rim
            lo_sq = [P(x, y - 0.0045 - 0.0020 * math.sin(math.pi * t), z) for x, y, z, t in zip(xs[16:-12], sq_y[16:-12], zs[16:-12], ts[16:-12])]
            d.line(lo_sq, fill=(int(skin[0] * 0.56), int(skin[1] * 0.34), int(skin[2] * 0.38), 210), width=max(2, int(0.00095 * px_m)))
            gl_p = P(s * (xi + 0.65 * (xo - xi)), yc - 0.0035, 0.086)
            d.ellipse([gl_p[0] - 0.0032 * px_m, gl_p[1] - 0.0016 * px_m, gl_p[0] + 0.0032 * px_m, gl_p[1] + 0.0016 * px_m],
                      fill=(255, 255, 255, 225))
            db_ilm.ellipse([gl_p[0] - 0.0032 * px_m, gl_p[1] - 0.0016 * px_m, gl_p[0] + 0.0032 * px_m, gl_p[1] + 0.0016 * px_m], fill=255)

        # Slender Tapered Calligraphic Eyebrows (also marked in ILM R=250 for authentic brows-through-bangs!)
        bt = np.linspace(0.0, 1.0, 36)
        bxs = s * ((xi - 0.001) + bt * (xo - xi + 0.004))
        bzs = 0.091 - 0.017 * (bt ** 1.48)
        bys = (
            yc + 0.0278 + brow_y
            + brow_tilt * (0.5 - bt) * 1.15
            + 0.0044 * np.sin(np.pi * (bt ** 0.68))
        )
        b_thick = np.interp(bt, [0.0, 0.16, 0.62, 1.0], [0.0013, 0.0031, 0.0022, 0.0007])
        b_lo = [P(x, y, z) for x, y, z in zip(bxs, bys, bzs)]
        b_hi = [P(x, y + th, z) for x, y, z, th in zip(bxs, bys, bzs, b_thick)]
        brow_poly = b_lo + b_hi[::-1]
        d.polygon(brow_poly, fill=(*brow_rgb, 245))
        db_ilm.polygon(brow_poly, fill=248)
        dr_ilm.polygon(brow_poly, fill=250)  # Activates subtle brows-through-bangs in anime_renderer v5!

    # 4. EXACT face-stylization-template.png DAINTY ANIME NOSE
    #    Whisper-soft warm coral-peach side shadow wedge + razor-crisp tiny angled nose-tip tick!
    nose_soft = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    nd = ImageDraw.Draw(nose_soft)
    n_sh_soft = (int(skin[0] * 0.86), int(skin[1] * 0.60), int(skin[2] * 0.62), 168)
    p_nbridge = P(0.0010, 1.5005, 0.098)
    p_ntip = P(0.0002, 1.4900, 0.106)
    p_nwing = P(0.0048, 1.4892, 0.100)
    p_nbot = P(-0.0006, 1.4875, 0.101)
    nd.polygon([p_nbridge, p_nwing, p_nbot, p_ntip], fill=n_sh_soft)
    nose_soft = nose_soft.filter(ImageFilter.GaussianBlur(radius=0.0018 * px_m))
    ov = Image.alpha_composite(ov, nose_soft)
    d = ImageDraw.Draw(ov)

    # Tiny crisp calligraphic nose-tip shadow tick (NEVER a heavy dark line!)
    n_ink_col = (int(skin[0] * 0.44), int(skin[1] * 0.23), int(skin[2] * 0.27), 240)
    d.line([P(0.0008, 1.4940, 0.104), p_ntip, p_nbot], fill=n_ink_col, width=max(2, int(0.00105 * px_m)))
    # Nose-bridge luminous highlight (the single most readable facial plane at sprite scale)
    nh_p = P(-0.0010, 1.5075, 0.104)
    d.ellipse([nh_p[0] - 0.0011 * px_m, nh_p[1] - 0.0038 * px_m,
               nh_p[0] + 0.0011 * px_m, nh_p[1] + 0.0038 * px_m], fill=(255, 246, 242, 120))
    db_ilm.line([P(0.0006, 1.4926, 0.104), p_ntip, p_nbot], fill=175, width=max(2, int(0.00080 * px_m)))

    # 5. REFINED PAINTTOOL SAI LIPS & MOUTH (ZERO shiny plastic sausage blob!)
    #    Delicate dark-rose calligraphic line + airbrushed soft coral-rose lower lip tint + whisper shadow beneath!
    my = 1.4675
    lip_line = (int(lip_rgb[0] * 0.44), int(lip_rgb[1] * 0.24), int(lip_rgb[2] * 0.28), 245)

    if mouth_kind in ("poised", "smirk", "smile"):
        mt = np.linspace(-1.0, 1.0, 40)
        if mouth_kind == "poised":
            mw = 0.0162 if eye_style == "yoon" else 0.0174
            # Refined cool poised anime mouth (gentle subtle contour, NOT stiff flat bar!)
            m_ys = my + 0.0005 * (mt ** 2) - 0.0007 * np.exp(-((mt / 0.32) ** 2))
        elif mouth_kind == "smirk":
            mw = 0.0186
            # Alluring cool subtle gothic half-smile (matching 1.png poised charm!)
            m_ys = my + 0.0014 * (mt ** 2) + 0.0012 * mt - 0.0006 * np.exp(-((mt / 0.34) ** 2))
        else:  # victory smile
            mw = 0.0210
            m_ys = my + 0.0030 * (mt ** 2) - 0.0008 * np.exp(-((mt / 0.38) ** 2))

        m_xs = mt * mw
        m_zs = 0.092 - 0.005 * (mt ** 2)

        # Airbrushed translucent rose lip tint (subtle, soft, 2D SAI watercolor wash!)
        lip_layer = Image.new("RGBA", (W, W), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lip_layer)
        lcx, lcy = P(0.0, my - 0.0038, 0.093)
        lrx = mw * 0.68 * px_m
        lry = 0.0036 * px_m
        lip_alpha = 132 if eye_style == "baek" else 104
        ld.ellipse([lcx - lrx, lcy - lry, lcx + lrx, lcy + lry], fill=(*lip_rgb, lip_alpha))
        # Subtle upper-lip tint
        ucx, ucy = P(0.0, my + 0.0016, 0.093)
        ld.ellipse([ucx - lrx * 0.72, ucy - lry * 0.52, ucx + lrx * 0.72, ucy + lry * 0.52],
                   fill=(*lip_rgb, int(lip_alpha * 0.55)))
        # Delicate lower-lip underside shadow crescent
        scx, scy = P(0.0, my - 0.0076, 0.091)
        ld.ellipse([scx - 0.0068 * px_m, scy - 0.0014 * px_m, scx + 0.0068 * px_m, scy + 0.0014 * px_m],
                   fill=(int(skin[0] * 0.80), int(skin[1] * 0.58), int(skin[2] * 0.62), 95))
        lip_layer = lip_layer.filter(ImageFilter.GaussianBlur(radius=0.0018 * px_m))
        ov = Image.alpha_composite(ov, lip_layer)
        d = ImageDraw.Draw(ov)

        # Crisp calligraphic mouth line with classic PaintTool SAI hairline break at center!
        m_pts = [P(x, y, z) for x, y, z in zip(m_xs, m_ys, m_zs)]
        lw = max(2, int(0.00095 * px_m))
        d.line(m_pts[:17], fill=lip_line, width=lw)
        d.line(m_pts[23:], fill=lip_line, width=lw)
        # Lighter translucent middle bridge so mouth looks delicate and illustrated!
        d.line(m_pts[16:24], fill=(lip_line[0], lip_line[1], lip_line[2], 125), width=max(1, int(0.00065 * px_m)))
        db_ilm.line(m_pts, fill=242, width=lw + 1)

        # Subtle delicate corner dots
        for ci_end in (0, -1):
            ep = m_pts[ci_end]
            r_dot = 0.00075 * px_m
            d.ellipse([ep[0] - r_dot, ep[1] - r_dot, ep[0] + r_dot, ep[1] + r_dot], fill=lip_line)

        # Subtle matte-cel PaintTool SAI lip sheen (razor-tiny fleck on Baek only; cool matte on Yoon like 2.jpg!)
        if eye_style == "baek":
            hlx, hly = P(0.0024, my - 0.0034, 0.094)
            d.ellipse([hlx - 0.0014 * px_m, hly - 0.00055 * px_m, hlx + 0.0014 * px_m, hly + 0.00055 * px_m],
                      fill=(255, 232, 234, 130))

    elif mouth_kind in ("shout", "grin"):
        mw = 0.0175 if mouth_kind == "shout" else 0.0195
        mh = 0.0105 if mouth_kind == "shout" else 0.0068
        mt = np.linspace(-1.0, 1.0, 32)
        m_xs = mt * mw
        m_zs = 0.092 - 0.005 * (mt ** 2)
        up_m = my + 0.0028 * np.cos(mt * math.pi * 0.5)
        lo_m = my - mh * (np.cos(mt * math.pi * 0.5) ** 0.72)
        up_p = [P(x, y, z) for x, y, z in zip(m_xs, up_m, m_zs)]
        lo_p = [P(x, y, z) for x, y, z in zip(m_xs, lo_m, m_zs)]
        poly_m = up_p + lo_p[::-1]
        d.polygon(poly_m, fill=(138, 36, 52, 255))
        db_ilm.polygon(poly_m, fill=255)
        # Soft pink tongue arc
        t_lo = [P(x, my - mh * 0.45 * (math.cos(t * math.pi * 0.5) ** 0.7), z)
                for x, t, z in zip(m_xs[6:-6], mt[6:-6], m_zs[6:-6])]
        d.polygon(t_lo + lo_p[6:-6][::-1], fill=(218, 96, 112, 255))
        # Crisp white upper teeth band
        th_lo = [P(x, y - 0.0024, z) for x, y, z in zip(m_xs[4:-4], up_m[4:-4], m_zs[4:-4])]
        d.polygon(up_p[4:-4] + th_lo[::-1], fill=(254, 252, 254, 255))
        d.line(up_p, fill=lip_line, width=max(2, int(0.0011 * px_m)))
        d.line(lo_p, fill=lip_line, width=max(2, int(0.00095 * px_m)))

    else:  # hurt grimace (matches bottom-right template quivering expression!)
        mt = np.linspace(-1.0, 1.0, 32)
        m_xs = mt * 0.0155
        m_ys = my - 0.0018 * (mt ** 2) + 0.0012 * np.sin(mt * math.pi * 1.5)
        m_zs = 0.092 - 0.005 * (mt ** 2)
        m_pts = [P(x, y, z) for x, y, z in zip(m_xs, m_ys, m_zs)]
        d.line(m_pts, fill=lip_line, width=max(2, int(0.00105 * px_m)))
        db_ilm.line(m_pts, fill=245, width=max(2, int(0.0012 * px_m)))

    img = Image.alpha_composite(img, ov)
    albedo_out = img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    ilm_rgb = Image.merge("RGB", (ilm_r, ilm_g, ilm_b)).resize((size, size), Image.Resampling.LANCZOS)
    return albedo_out, ilm_rgb


# ============================================================================
# 2. 1:1 face-stylization-template.png HIGH-POLY SCULPTED ANIME HEAD + EARS
#    Exact smooth egg-heart front/3/4 jaw AND exact upturned-nose side profile!
# ============================================================================

def make_face_normal_map(size: int = 512) -> Image.Image:
    """Delicate tangent-space anime face normal map calibrated to concept/face-stylization-template.png:
    sculpts subtle upturned nose bridge/tip, soft brow arch, upper eyelid fold, philtrum & lip cushion
    so 3D lighting reinforces the template's anime facial planes without harsh realistic bumps."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size)
    v = 1.0 - (yy / float(size))
    h = np.full((size, size), 0.5, dtype=np.float32)

    def _u_y_px(x_w, y_w, z_w=0.095):
        u0, v0 = _face_xy_to_uv(x_w, y_w, z_w)
        return u0, v0

    # Upturned anime nose bridge & petite nose tip
    nu, nv_tip = _u_y_px(0.0, 1.491, 0.102)
    _, nv_br = _u_y_px(0.0, 1.508, 0.099)
    h += 0.24 * np.exp(-(((u - nu) / 0.018) ** 2 + ((v - nv_tip) / 0.022) ** 2))
    h += 0.10 * np.exp(-(((u - nu) / 0.015) ** 2 + ((v - nv_br) / 0.036) ** 2))
    # Subtle philtrum & lip cushion
    _, nv_ul = _u_y_px(0.0, 1.471, 0.099)
    _, nv_ll = _u_y_px(0.0, 1.460, 0.099)
    h += 0.10 * np.exp(-(((u - nu) / 0.038) ** 2 + ((v - nv_ul) / 0.012) ** 2))
    h += 0.11 * np.exp(-(((u - nu) / 0.036) ** 2 + ((v - nv_ll) / 0.014) ** 2))
    # Soft youthful cheek apples & subtle brow ridges
    for s in (-1.0, 1.0):
        cu, cv = _u_y_px(s * 0.044, 1.488, 0.092)
        h += 0.08 * np.exp(-(((u - cu) / 0.058) ** 2 + ((v - cv) / 0.045) ** 2))
        bu, bv = _u_y_px(s * 0.038, 1.536, 0.094)
        h += 0.06 * np.exp(-(((u - bu) / 0.052) ** 2 + ((v - bv) / 0.016) ** 2))

    # v8: real orbital volume. A recessed eye socket with a raised upper-lid ridge and a
    # chin ball makes the key light wrap the eye instead of sliding over a flat mask,
    # which is what separates a sculpted anime head from a painted doll face.
    for s in (-1.0, 1.0):
        eu, ev = _u_y_px(s * 0.0455, 1.5145, 0.089)
        h -= 0.20 * np.exp(-(((u - eu) / 0.052) ** 2 + ((v - ev) / 0.028) ** 2))
        lu, lv = _u_y_px(s * 0.0455, 1.5300, 0.091)
        h += 0.12 * np.exp(-(((u - lu) / 0.056) ** 2 + ((v - lv) / 0.0095) ** 2))
        # lower-lid cushion
        llu, llv = _u_y_px(s * 0.0455, 1.5010, 0.090)
        h += 0.07 * np.exp(-(((u - llu) / 0.050) ** 2 + ((v - llv) / 0.0080) ** 2))
    # chin ball + jaw edge
    cu2, cv2 = _u_y_px(0.0, 1.4430, 0.096)
    h += 0.14 * np.exp(-(((u - cu2) / 0.042) ** 2 + ((v - cv2) / 0.020) ** 2))
    return e3d.height_to_normal_map(h, strength=2.2)


def build_pixiv_head_v5(skel: e3d.Skeleton, mat_face: str, mat_skin: str, mat_earring: Optional[str] = None, elf_ears: bool = False, earring_style: str = 'drop') -> List[e3d.MeshPart]:
    b_hd = skel.name_to_idx["head"]
    b_nk = skel.name_to_idx["neck"]
    n_rings, n_seg = 64, 72

    # Calibrated EXACTLY to concept/face-stylization-template.png + KoF 13 / BlazBlue heroine readability!
    # Fuller youthful egg-heart cheeks tapering gracefully to a soft delicate oval-heart chin (NO spiky V-chin!)
    y_stops = np.array([
        1.430, 1.437, 1.448, 1.464, 1.482, 1.502, 1.524, 1.548,
        1.574, 1.602, 1.630, 1.656, 1.676, 1.688, 1.694
    ], dtype=np.float32)
    rx_stops = np.array([
        0.008, 0.023, 0.043, 0.061, 0.074, 0.083, 0.089, 0.093,
        0.095, 0.097, 0.094, 0.085, 0.066, 0.039, 0.004
    ], dtype=np.float32)
    zf_stops = np.array([
        0.062, 0.084, 0.093, 0.097, 0.099, 0.100, 0.100, 0.101,
        0.102, 0.102, 0.099, 0.090, 0.072, 0.041, 0.000
    ], dtype=np.float32)
    zb_stops = np.array([
        -0.015, -0.025, -0.038, -0.053, -0.068, -0.083, -0.096, -0.106,
        -0.114, -0.118, -0.119, -0.114, -0.099, -0.071, -0.004
    ], dtype=np.float32)

    profile_ctrl = np.stack([y_stops, rx_stops, zf_stops, zb_stops], axis=1)
    profile_smooth = _catmull_rom(profile_ctrl, samples_per_seg=5)
    ys = np.linspace(1.430, 1.694, n_rings, dtype=np.float32)
    rxs = np.interp(ys, profile_smooth[:, 0], profile_smooth[:, 1])
    zfs = np.interp(ys, profile_smooth[:, 0], profile_smooth[:, 2])
    zbs = np.interp(ys, profile_smooth[:, 0], profile_smooth[:, 3])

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
            front_m = max(0.0, ct)

            # Refined template oval-heart cheek & graceful adult anime jawline (trims puffy lower cheeks!)
            cheek_f = 1.0 + 0.028 * (front_m ** 1.45) * math.exp(-(((y - 1.498) / 0.032) ** 2)) - 0.032 * math.exp(-(((y - 1.462) / 0.022) ** 2))
            jaw_taper = 1.0 - 0.10 * max(0.0, -ct) * math.exp(-(((y - 1.464) / 0.034) ** 2))

            x = st * rx * cheek_f * jaw_taper
            z = zc + ct * rz

            # Exact face-stylization-template.png Side Profile Sculpting:
            if ct > 0.06:
                glabella = -math.exp(-(((y - 1.524) / 0.012) ** 2)) * 0.0052 * math.exp(-((x / 0.020) ** 2))
                nose_x = math.exp(-((x / 0.0094) ** 2))
                nose_tip = math.exp(-(((y - 1.491) / 0.0072) ** 2)) * 0.0195
                nose_bridge = math.exp(-(((y - 1.505) / 0.0115) ** 2)) * 0.0042
                philtrum = -math.exp(-(((y - 1.479) / 0.0052) ** 2)) * 0.0038 * math.exp(-((x / 0.013) ** 2))
                lip_x = math.exp(-((x / 0.0170) ** 2))
                up_lip = math.exp(-(((y - 1.471) / 0.0040) ** 2)) * 0.0062 * lip_x
                mouth_cleft = -math.exp(-(((y - 1.466) / 0.0026) ** 2)) * 0.0030 * lip_x
                lo_lip = math.exp(-(((y - 1.460) / 0.0042) ** 2)) * 0.0052 * lip_x
                chin_dip = -math.exp(-(((y - 1.451) / 0.0046) ** 2)) * 0.0032 * math.exp(-((x / 0.019) ** 2))
                chin_pt = math.exp(-(((y - 1.442) / 0.0065) ** 2)) * 0.0036 * math.exp(-((x / 0.021) ** 2))
                eye_rec = 0.0
                for s in (-1.0, 1.0):
                    ex = (x - s * 0.042) / 0.024
                    ey = (y - 1.516) / 0.019
                    eye_rec -= 0.0032 * math.exp(-(ex * ex + ey * ey))
                z += (glabella + nose_x * (nose_tip + nose_bridge) + philtrum + up_lip + mouth_cleft + lo_lip + chin_dip + chin_pt + eye_rec) * (ct ** 2)

            grid_pos[ri, ci] = [x, y, z]
            # Map expanded head cleanly into face texture space so eyes/lips scale up slightly and read crisply!
            y_uv_src = 1.436 + (y - 1.430) * ((1.676 - 1.436) / (1.694 - 1.430))
            grid_uv[ri, ci] = list(_face_xy_to_uv(x * 0.91, y_uv_src, z * 0.91))

            ny_bias = -0.28 if y < 1.440 else 0.0
            en = np.array([x / 0.106, (y - 1.542) / 0.160 + ny_bias, (z + 0.016) / 0.114], dtype=np.float32)
            en /= (np.linalg.norm(en) + 1e-8)
            grid_cn[ri, ci] = en

    verts, uvs, tris = _build_grid_mesh(grid_pos, grid_uv, cap_bottom=True, cap_top=True, flip_winding=True)
    cn_body = grid_cn.reshape(-1, 3)
    custom_n = np.vstack([cn_body, np.array([[0.0, -0.82, 0.57]], np.float32), np.array([[0.0, 1.0, 0.0]], np.float32)])
    geom_n, _ = e3d.compute_normals_and_tangents(verts, uvs, tris)
    front_w = _smoothstep(-0.022, 0.022, verts[:, 2])[:, None]
    final_cn = custom_n * (0.48 + 0.48 * front_w) + geom_n * (0.52 - 0.48 * front_w)
    final_cn /= (np.linalg.norm(final_cn, axis=1, keepdims=True) + 1e-8)

    bi, bw = _chain_weights_by_param(verts[:, 1], [(1.420, b_nk), (1.446, b_hd)])
    ao = np.where(verts[:, 1] < 1.444, 0.88, 1.0).astype(np.float32)
    parts = [e3d.MeshPart("anime_head", verts, uvs, tris, mat_face, bi, bw, ao=ao, custom_normals=final_cn)]

    # Sculpted Anime Ears (human template OR graceful pointed anime elf ears for Kang Ye-seul 6.jpg!)
    for side, sname in ((-1.0, "r"), (1.0, "l")):
        if elf_ears:
            rings_e = [
                (np.array([side * 0.094, 1.508, -0.014], np.float32), 0.010, 0.016, 0.0, 0.0),
                (np.array([side * 0.122, 1.515, -0.020], np.float32), 0.0085, 0.014, 0.35, 0.0),
                (np.array([side * 0.154, 1.524, -0.026], np.float32), 0.0055, 0.0095, 0.72, 0.0),
                (np.array([side * 0.180, 1.533, -0.030], np.float32), 0.0018, 0.0024, 1.0, 0.0),
            ]
            # Build lofted tapered horizontal pointed ear
            n_er, n_ec = 10, 14
            egp = np.zeros((n_er, n_ec + 1, 3), np.float32)
            egu = np.zeros((n_er, n_ec + 1, 2), np.float32)
            for ri_e in range(n_er):
                te = ri_e / float(n_er - 1)
                cx_e = side * (0.092 + 0.090 * te)
                cy_e = 1.508 + 0.026 * (te ** 1.15)
                cz_e = -0.014 - 0.016 * te
                ry_e = 0.0175 * (1.0 - 0.90 * (te ** 1.15))
                rz_e = 0.0105 * (1.0 - 0.88 * (te ** 1.10))
                for ci_e in range(n_ec + 1):
                    ang = (ci_e / float(n_ec)) * 2.0 * math.pi
                    egp[ri_e, ci_e] = [cx_e, cy_e + math.sin(ang) * ry_e, cz_e + math.cos(ang) * rz_e]
                    egu[ri_e, ci_e] = [ci_e / float(n_ec), te]
            ev, eu, et = _build_grid_mesh(egp, egu, cap_bottom=True, cap_top=True, flip_winding=(side < 0))
            ear_ao = (0.94 - 0.10 * np.clip((ev[:, 2] + 0.012) * 30.0, 0.0, 1.0)).astype(np.float32)
            ebi, ebw = _single_weights(len(ev), b_hd)
            parts.append(e3d.MeshPart(f"ear_{sname}", ev, eu, et, mat_skin, ebi, ebw, ao=ear_ao))
        else:
            ev, eu, et = e3d.build_uv_sphere(
                (side * 0.098, 1.508, -0.015), 0.012, 0.028, 0.019, n_u=20, n_v=16,
                deform_fn=lambda x, y, z, u, v, s=side: (
                    x + s * (0.0055 * (y / 0.028) - 0.006 * max(0.0, -z / 0.019)
                             - 0.0042 * math.exp(-(((y + 0.002) / 0.012) ** 2 + ((z - 0.003) / 0.009) ** 2))),
                    y - 0.003 * (z / 0.019),
                    z - 0.004 * abs(y / 0.028),
                ),
            )
            ear_ao = np.full((len(ev),), 0.94, dtype=np.float32)
            d_bowl = ((ev[:, 1] - 1.506) / 0.013) ** 2 + ((ev[:, 2] + 0.012) / 0.010) ** 2
            ear_ao -= (0.22 * np.exp(-d_bowl) * (ev[:, 2] > -0.020)).astype(np.float32)
            ebi, ebw = _single_weights(len(ev), b_hd)
            parts.append(e3d.MeshPart(f"ear_{sname}", ev, eu, et, mat_skin, ebi, ebw, ao=ear_ao))

        if mat_earring:
            if earring_style == "hoop":
                # Sleek metallic hoop earring (Han Chae-ryeon, 3.png)
                pts_h = [(side * 0.104, 1.480 + 0.0085 * math.cos(a), -0.012 + 0.0085 * math.sin(a))
                         for a in np.linspace(0.0, 2.0 * math.pi, 15)]
                dv, du, dt = e3d.build_ribbon_strand(pts_h, [0.0022] * len(pts_h), normal_dir=(side, 0.0, 0.2), n_cross=4)
            elif earring_style == "crescent":
                # Golden crescent-moon drop earring (Kang Ye-seul, 6.jpg)
                pts_c = [(side * (0.106 + 0.011 * math.cos(a)), 1.482 + 0.011 * math.sin(a), -0.010)
                         for a in np.linspace(-0.85 * math.pi, 0.45 * math.pi, 13)]
                w_c = [0.0012 + 0.0042 * math.sin(t * math.pi) for t in np.linspace(0.0, 1.0, 13)]
                dv, du, dt = e3d.build_ribbon_strand(pts_c, w_c, normal_dir=(0.0, 0.0, 1.0), n_cross=4)
            else:
                dv, du, dt = e3d.build_uv_sphere((side * 0.102, 1.474, -0.014), 0.0034, 0.0074, 0.0034, 10, 8)
            dbi, dbw = _single_weights(len(dv), b_hd)
            parts.append(e3d.MeshPart(f"earring_{sname}", dv, du, dt, mat_earring, dbi, dbw))

    return parts


def _scale_hair_parts_for_head(parts: List[e3d.MeshPart], sx=1.11, sy=1.08, sz=1.10, pivot=(0.0, 1.545, -0.010)) -> List[e3d.MeshPart]:
    """Scale sculpted hair volume cleanly around head center to hug the v6 fuller anime head with lush KoF 13 volume!"""
    piv = np.array(pivot, dtype=np.float32)
    sc = np.array([sx, sy, sz], dtype=np.float32)
    for p in parts:
        p.positions = ((p.positions - piv) * sc + piv).astype(np.float32)
    return parts


# ============================================================================
# 3. 3-TIER SILKY PAINTTOOL SAI / PIXIV LAYERED ANIME HAIR SYSTEM
#    * Thin concave-crescent ribbons (ZERO chunky plastic sausages/Lego blocks!)
#    * Unified smooth crown dome normals for clean continuous Angel-Ring halos
#    * Tier 1 under-shadow sheet + Tier 2 sculpted clumps + Tier 3 fine wispy flyaways!
# ============================================================================

def make_sai_hair_texture(base_rgb, hi_rgb, dark_rgb, tip_rgb=None, w=1024, h=1024, seed=7) -> Tuple[Image.Image, Image.Image]:
    """PaintTool SAI silky strand-painted anime hair albedo + sharp comb-tooth specular fiber map.

    v8: brighter mid-tone body, stronger clump value separation and a dedicated
    angel-ring highlight band so hair reads as painted clumps instead of a dark helmet.
    """
    rng = np.random.RandomState(seed)
    v = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    u = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    base = np.array(base_rgb, dtype=np.float32)[None, None, :]
    dark = np.array(dark_rgb, dtype=np.float32)[None, None, :]
    hi = np.array(hi_rgb, dtype=np.float32)[None, None, :]
    tip = np.array(tip_rgb if tip_rgb else hi_rgb, dtype=np.float32)[None, None, :]

    # Root -> luminous mid-body -> slightly deeper tip
    root_sh = np.exp(-((v / 0.16) ** 2))
    tip_lit = np.clip((v - 0.72) / 0.28, 0.0, 1.0) ** 1.4
    col = base * (1.0 - 0.30 * root_sh[..., None]) + dark * (0.30 * root_sh[..., None])
    col = col * (1.0 - 0.10 * tip_lit[..., None]) + tip * (0.10 * tip_lit[..., None])

    # Broad hand-painted clumps: value separation is what reads as hair at sprite scale.
    fibers = np.zeros((h, w), dtype=np.float32)
    spec_f = np.full((h, w), 0.50, dtype=np.float32)
    for _ in range(20):
        ux = float(rng.uniform(0.0, 1.0))
        bw = float(rng.uniform(0.018, 0.055))
        amp = float(rng.uniform(-0.22, 0.20))
        du = np.abs(((u - ux + 0.5) % 1.0) - 0.5)
        st = np.exp(-((du / bw) ** 2))
        fibers += st * amp
        spec_f += st * (amp * 0.70)
    # Crisp painted lock separation at the UV seams
    edge_sep = np.exp(-((u / 0.06) ** 2)) + np.exp(-(((1.0 - u) / 0.06) ** 2))
    fibers = np.clip(fibers - 0.34 * edge_sep, -0.50, 0.34)
    col = np.where(
        fibers[..., None] >= 0.0,
        col + (hi - col) * (fibers[..., None] * 0.34),
        col + (dark - col) * (-fibers[..., None] * 0.62),
    )

    # Angel-ring highlight band: a broad luminous sweep across the upper third
    band = np.exp(-(((v - 0.30) / 0.085) ** 2))
    teeth = 0.80 + 0.20 * np.cos(u * 18.0 * math.pi)
    col = col + (hi - col) * (band * teeth * 0.22)[..., None]
    spec_f = spec_f + band * teeth * 0.55

    alb_img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB")

    # Comb-tooth specular mask + silky longitudinal hair-clump normal map
    env_v = np.clip(v / 0.10, 0.0, 1.0) * np.clip((1.0 - v) / 0.16, 0.0, 1.0)
    spec_val = np.clip(spec_f * env_v, 0.06, 1.0)
    sp_u8 = (spec_val * 255.0).astype(np.uint8)
    rough_u8 = np.full_like(sp_u8, 54)
    spec_img = Image.fromarray(np.stack([sp_u8, rough_u8, np.full_like(sp_u8, 128)], axis=2), "RGB")
    # Stronger longitudinal ridge heightfield -> sculpted lock relief
    hf_hair = 0.5 + 0.40 * np.sin(u * math.pi) * (0.55 + 0.45 * fibers) + 0.10 * band * teeth
    norm_img = e3d.height_to_normal_map(hf_hair.astype(np.float32), strength=3.4)
    return alb_img, spec_img, norm_img


def make_patent_leather_maps(w=512, h=512) -> Tuple[Image.Image, np.ndarray]:
    """Sculpted glossy leather normal + displacement heightfield: thigh-boot knee creases, ankle folds & top cuff bevel!"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / float(w)
    v = 1.0 - (yy / float(h))
    # Subtle knee/ankle tension folds + crisp vertical side-seam + top cuff welt lip
    folds = (
        0.16 * np.sin(v * 18.0 * math.pi + np.sin(u * 6.0 * math.pi) * 0.8) * np.exp(-(((v - 0.52) / 0.16) ** 2))
        + 0.18 * np.sin(v * 24.0 * math.pi + np.cos(u * 4.0 * math.pi) * 0.6) * np.exp(-(((v - 0.84) / 0.10) ** 2))
    )
    seam = -0.14 * np.exp(-(((u - 0.50) / 0.014) ** 2))
    cuff = 0.28 * np.exp(-(((v - 0.04) / 0.025) ** 2))
    hf = np.clip(0.5 + folds + seam + cuff, 0.0, 1.0).astype(np.float32)
    norm = e3d.height_to_normal_map(hf, strength=2.6)
    return norm, hf


def _build_sai_hair_ribbon(
    skel: e3d.Skeleton,
    name: str,
    ctrl_pts: List[Tuple[float, float, float]],
    widths: List[float],
    mat_name: str,
    thickness_ratio: float = 0.14,
    normal_hint=(0.0, 0.0, 1.0),
    n_cross: int = 8,
    head_only: bool = True,
    sim_role: str = "",
    dome_normal_blend: float = 0.80,
    ao_scale: float = 1.0,
    samples_per_seg: int = 6,
) -> e3d.MeshPart:
    """
    Build a thin, silky, crescent-arched PaintTool SAI anime hair lock with:
      * Smooth Catmull-Rom organic flow & sharp tapered tips
      * Concave-crescent cross-section (sleek & thin — NEVER chunky cylindrical sausages!)
      * Cohesive smooth crown-dome normals so the Angel-Ring halo wraps continuously!
    """
    ctrl = np.asarray(ctrl_pts, dtype=np.float32)
    spine = _catmull_rom(ctrl, samples_per_seg=samples_per_seg)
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
        side_v = np.cross(nh, tang)
        if np.linalg.norm(side_v) < 1e-4:
            side_v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        side_v /= (np.linalg.norm(side_v) + 1e-8)
        out_v = np.cross(tang, side_v)
        out_v /= (np.linalg.norm(out_v) + 1e-8)
        if np.dot(out_v, nh) < 0:
            out_v = -out_v
            side_v = -side_v

        w_r, th_r = float(ws[ri]), float(thks[ri])
        for ci in range(n_cross + 1):
            u = ci / float(n_cross)
            ang = u * 2.0 * math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            # Sleek crescent-diamond anime hair lock cross-section (sharp edges, soft arched outer face!)
            cx = ca * w_r
            arch = (1.0 - ca * ca) * th_r * 0.85
            if sa >= 0:
                cz = sa * th_r + arch * 0.45
            else:
                cz = sa * (th_r * 0.35) + arch * 0.25
            gp[ri, ci] = spine[ri] + side_v * cx + out_v * cz
            guv[ri, ci] = [u, t_new[ri]]

    verts, uvs, tris = _build_grid_mesh(gp, guv, cap_bottom=False, cap_top=True)
    b_hd = skel.name_to_idx["head"]
    if head_only:
        bi, bw = _single_weights(len(verts), b_hd)
    else:
        b_h1 = skel.name_to_idx["hair_b1"]
        b_h2 = skel.name_to_idx["hair_b2"]
        b_h3 = skel.name_to_idx["hair_b3"]
        bi, bw = _chain_weights_by_param(verts[:, 1], [(0.74, b_h3), (1.00, b_h2), (1.26, b_h1), (1.50, b_hd)])

    ao = ((0.88 + 0.12 * (1.0 - uvs[:, 1] * 0.40)) * ao_scale).astype(np.float32)

    # Cohesive smooth crown-dome custom normals (eliminates ugly per-strand sausage shading!)
    geom_n, _ = e3d.compute_normals_and_tangents(verts, uvs, tris)
    dome_c = np.array([0.0, 1.560, -0.014], dtype=np.float32)
    dn = verts - dome_c[None, :]
    dn[:, 0] /= 0.115
    dn[:, 1] /= 0.155
    dn[:, 2] /= 0.125
    dn /= (np.linalg.norm(dn, axis=1, keepdims=True) + 1e-8)
    tip_w = np.clip((uvs[:, 1] - 0.50) / 0.50, 0.0, 1.0)[:, None]
    blend = dome_normal_blend * (1.0 - 0.32 * (tip_w ** 1.6))
    custom_n = dn * blend + geom_n * (1.0 - blend)
    custom_n /= (np.linalg.norm(custom_n, axis=1, keepdims=True) + 1e-8)

    grid_sh = (n_s, n_cross + 1) if len(verts) == n_s * (n_cross + 1) else None
    return e3d.MeshPart(name, verts, uvs, tris, mat_name, bi, bw, ao=ao, custom_normals=custom_n,
                        sim_role=sim_role, sim_grid_shape=grid_sh)


def _build_sculpted_hair_crown(skel: e3d.Skeleton, mat_right: str, mat_left: Optional[str] = None, part_x: float = -0.010) -> List[e3d.MeshPart]:
    """High-poly smooth cranial hair volume cap with realistic subtle crown parting dip & seamless normals."""
    b_hd = skel.name_to_idx["head"]
    parts = []
    cy, cz = 1.570, -0.014
    rx_d, ry_d, rzf_d, rzb_d = 0.106, 0.126, 0.115, 0.123

    def build_half(part_name: str, mat_n: str, u_start: float, u_end: float):
        n_v, n_u = 32, 38
        gp = np.zeros((n_v, n_u + 1, 3), dtype=np.float32)
        guv = np.zeros((n_v, n_u + 1, 2), dtype=np.float32)
        for iv in range(n_v):
            v = iv / float(n_v - 1)
            for iu in range(n_u + 1):
                u = u_start + (u_end - u_start) * (iu / float(n_u))
                th = (u - 0.5) * 2.0 * math.pi
                st, ct = math.sin(th), math.cos(th)
                back_f = 0.5 * (1.0 - ct)
                phi_max = math.radians(66.0 + 78.0 * (back_f ** 0.82) + 34.0 * (abs(st) ** 1.6) * (1.0 - back_f))
                phi = v * phi_max
                sp, cp = math.sin(phi), math.cos(phi)
                rz = rzf_d if ct >= 0 else rzb_d
                px = sp * st * rx_d
                # Subtle organic hair-part indentation near crown top (ZERO bowling-ball silhouette!)
                part_dip = -0.0055 * math.exp(-(((px - part_x) / 0.018) ** 2)) * (cp ** 3.0)
                # Gentle voluminous lift on sides of crown
                crown_lift = 0.0045 * (1.0 - math.exp(-(((px - part_x) / 0.032) ** 2))) * (cp ** 2.0)
                py = cy + cp * ry_d + part_dip + crown_lift
                pz = cz + sp * ct * rz
                gp[iv, iu] = [px, py, pz]
                guv[iv, iu] = [u, v * 0.58]
        verts, uvs, tris = _build_grid_mesh(gp, guv, cap_bottom=False, cap_top=False, flip_winding=True)
        bi, bw = _single_weights(len(verts), b_hd)
        dome_c = np.array([0.0, 1.560, -0.014], dtype=np.float32)
        cn = verts - dome_c[None, :]
        cn[:, 0] /= 0.115; cn[:, 1] /= 0.155; cn[:, 2] /= 0.125
        cn /= (np.linalg.norm(cn, axis=1, keepdims=True) + 1e-8)
        return e3d.MeshPart(part_name, verts, uvs, tris, mat_n, bi, bw,
                            ao=np.full((len(verts),), 0.96, np.float32), custom_normals=cn)

    if mat_left is None or mat_left == mat_right:
        parts.append(build_half("hair_dome_full", mat_right, 0.0, 1.0))
    else:
        parts.append(build_half("hair_dome_black", mat_right, 0.0, 0.485))
        parts.append(build_half("hair_dome_crimson", mat_left, 0.485, 1.0))
    return parts


def build_baek_hair_v5(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """
    Baek Yeon-hwa Split-Dyed Gothic Layered Wolf-Cut (concept/1.png):
      * Asymmetric 60/40 crown part: glossy obsidian-black sweeping diagonally right-to-left across bangs
      * Lush wine-crimson flowing across left crown, left cheek & outward-flicking feathered wolf-cut waves
      * Smooth broad overlapping Pixiv hair ribbons (ZERO thin spiky comb-teeth or pale side panels!)
    """
    parts = _build_sculpted_hair_crown(skel, "hair_black", "hair_crimson", part_x=0.014)

    # TIER 1: Deep-shadowed inner hair volume tucked cleanly behind neck (NEVER sticks out pale behind ear!)
    for i, bx in enumerate(np.linspace(-0.072, 0.072, 5)):
        m_u = "hair_black" if bx < 0.008 else "hair_crimson"
        z_a = -0.104 + 0.026 * ((bx / 0.072) ** 2)
        pts = [
            (bx * 0.36, 1.625, -0.044),
            (bx * 0.84, 1.535, z_a),
            (bx * 0.96, 1.380, z_a - 0.014),
            (bx * 1.04, 1.240, z_a - 0.022),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"baek_under_{i}", pts, [0.032, 0.040, 0.038, 0.016], m_u,
            thickness_ratio=0.12, normal_hint=(0.0, -0.1, -1.0),
            head_only=False, sim_role="hair_back", ao_scale=0.52,
        ))

    # TIER 2A: Broad Silky Sweeping Gothic Bangs (overlapping diagonally right-to-left like 1.png!)
    bang_specs = [
        # (xc, xm, xt, yt, zm, w_base, mat) — v7 lifted cleanly off eyes so crimson jewel eyes & winged lashes shine!
        (-0.068, -0.090, -0.088, 1.462, 0.066, 0.025, "hair_black"),
        (-0.050, -0.072, -0.058, 1.524, 0.088, 0.025, "hair_black"),
        (-0.032, -0.046, -0.022, 1.533, 0.099, 0.023, "hair_black"),
        (-0.016, -0.022,  0.004, 1.526, 0.103, 0.022, "hair_black"),   # iconic sweeping black center bang!
        (-0.002,  0.005,  0.028, 1.535, 0.102, 0.022, "hair_black"),
        ( 0.014,  0.026,  0.046, 1.536, 0.097, 0.023, "hair_crimson"),
        ( 0.030,  0.048,  0.066, 1.528, 0.089, 0.024, "hair_crimson"),
        ( 0.048,  0.072,  0.084, 1.498, 0.076, 0.025, "hair_crimson"),
        ( 0.064,  0.088,  0.090, 1.456, 0.060, 0.024, "hair_crimson"),
    ]
    for i, (xc, xm, xt, yt, zm, wb, m) in enumerate(bang_specs):
        pts = [
            (xc * 0.34 + 0.006, 1.688, 0.018),
            (xc * 0.78,         1.652, zm - 0.022),
            (xm,                1.596, zm),
            (xt,                yt,    zm - 0.005),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"baek_bang_{i}", pts, [wb * 0.68, wb * 1.06, wb * 0.88, 0.0018], m,
            thickness_ratio=0.14, normal_hint=(xm * 2.2, 0.25, 1.0),
            head_only=True, sim_role="hair_bang", dome_normal_blend=0.88,
        ))

    # TIER 2B: Lush Layered Outward-Flicking Wolf-Cut Side Waves (signature 1.png silhouette!)
    for side, m_side in ((-1.0, "hair_black"), (1.0, "hair_crimson")):
        pts_tmp = [
            (side * 0.042, 1.672, 0.036),
            (side * 0.086, 1.608, 0.068),
            (side * 0.090, 1.542, 0.064),
            (side * 0.084, 1.464, 0.052),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"baek_temple_{int(side)}", pts_tmp, [0.022, 0.028, 0.026, 0.006], m_side,
            thickness_ratio=0.14, normal_hint=(side * 0.65, 0.1, 0.75),
            head_only=True, sim_role="hair_side", dome_normal_blend=0.88,
        ))
        for li, (z_off, x_hug, flare, y_end, w_base) in enumerate([
            ( 0.048, 0.084, 0.036, 1.425, 0.021),
            ( 0.028, 0.090, 0.060, 1.365, 0.026),
            ( 0.004, 0.096, 0.078, 1.300, 0.028),
            (-0.024, 0.102, 0.088, 1.230, 0.030),
            (-0.054, 0.108, 0.082, 1.155, 0.031),
        ]):
            pts = [
                (side * 0.044, 1.660, z_off * 0.45),
                (side * 0.098, 1.596, z_off + 0.008),
                (side * x_hug, 1.494, z_off + 0.012),
                (side * (x_hug + flare * 0.25), (1.46 + y_end) * 0.5, z_off + 0.002),
                (side * (x_hug + flare * 1.12), y_end, z_off - 0.014),
            ]
            parts.append(_build_sai_hair_ribbon(
                skel, f"baek_side_{int(side)}_{li}", pts,
                [w_base * 0.68, w_base * 1.04, w_base * 0.92, w_base * 0.66, 0.0020], m_side,
                thickness_ratio=0.16, normal_hint=(side, 0.12, 0.36),
                head_only=(li == 0), sim_role="hair_side", dome_normal_blend=0.80,
            ))

    # TIER 2C: 11 Layered Sweeping Back Waves
    xs_back = np.linspace(-0.100, 0.100, 11)
    for i, bx in enumerate(xs_back):
        m_b = "hair_black" if bx < 0.006 else "hair_crimson"
        z_arch = -0.118 + 0.042 * ((bx / 0.100) ** 2)
        wave = 0.026 * math.sin(i * 1.45)
        y_tip = 1.09 + 0.08 * ((bx / 0.100) ** 2) + 0.024 * math.cos(i * 2.1)
        pts = [
            (bx * 0.36, 1.660, -0.036),
            (bx * 0.92, 1.585, z_arch),
            (bx * 1.12 + wave * 0.4, 1.395, z_arch - 0.022),
            (bx * 1.32 + wave, 1.240, z_arch - 0.034),
            (bx * 1.52 + wave * 1.30, y_tip, z_arch - 0.048),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"baek_back_{i}", pts, [0.026, 0.038, 0.040, 0.030, 0.0024], m_b,
            thickness_ratio=0.16, normal_hint=(bx * 2.4, 0.0, -1.0),
            head_only=False, sim_role="hair_back", dome_normal_blend=0.78,
        ))

    # TIER 3: Signature Crown Ahoge Curl + Delicate Cheek Wisps (1.png!)
    ahoge_pts = [
        (0.010, 1.686, 0.002),
        (0.018, 1.716, 0.014),
        (0.044, 1.720, 0.020),
        (0.064, 1.698, 0.018),
    ]
    parts.append(_build_sai_hair_ribbon(
        skel, "baek_ahoge", ahoge_pts, [0.0062, 0.0082, 0.0050, 0.0008], "hair_crimson",
        thickness_ratio=0.22, normal_hint=(0.0, 0.4, 1.0), head_only=True, dome_normal_blend=0.55,
    ))
    for wi, (wpts, wm) in enumerate([
        ([(-0.062, 1.615, 0.056), (-0.082, 1.525, 0.078), (-0.070, 1.460, 0.074), (-0.056, 1.428, 0.068)], "hair_black"),
        ([( 0.062, 1.615, 0.056), ( 0.082, 1.525, 0.078), ( 0.070, 1.460, 0.074), ( 0.056, 1.428, 0.068)], "hair_crimson"),
        ([(-0.076, 1.575, 0.018), (-0.106, 1.475, 0.026), (-0.132, 1.398, 0.016), (-0.154, 1.374, 0.008)], "hair_black"),
        ([( 0.076, 1.575, 0.018), ( 0.106, 1.475, 0.026), ( 0.132, 1.398, 0.016), ( 0.154, 1.374, 0.008)], "hair_crimson"),
    ]):
        parts.append(_build_sai_hair_ribbon(
            skel, f"baek_wisp_{wi}", wpts, [0.0048, 0.0072, 0.0046, 0.0008], wm,
            thickness_ratio=0.16, normal_hint=(0.0, 0.1, 1.0), head_only=True, dome_normal_blend=0.82,
        ))

    # Sculpted Crimson Neck-Bow nestled cleanly at right throat/collar (exact 1.png placement!)
    parts.extend(_build_sculpted_ribbon_bow(
        skel, "neck_bow", (-0.044, 1.356, 0.048), "chest", "crimson_silk",
        scale=0.82, facing=(-0.22, 0.14, 0.96), tail_len=0.090, sim_role="ribbon",
    ))
    return parts


def build_yoon_hair_v5(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """
    Yoon Seol-rin Silky Aristocratic Hime-Cut (concept/2.jpg):
      * Smooth, wide, overlapping silky curtain bangs with 3 delicate natural partings (ZERO sawblade spikes!)
      * Razor-sleek cheek-framing hime sidelocks hugging jaw cleanly to collar
      * Deep shadowed under-cape tucked neatly behind silhouette + lush flowing waist-length obsidian hair!
    """
    parts = _build_sculpted_hair_crown(skel, "hair_jet", part_x=0.0)

    # TIER 1: Deep-shadowed inner obsidian cape tucked snugly behind back/neck (NEVER sticks out pale!)
    for i, bx in enumerate(np.linspace(-0.076, 0.076, 5)):
        z_a = -0.106 + 0.028 * ((bx / 0.076) ** 2)
        pts = [
            (bx * 0.36, 1.625, -0.044),
            (bx * 0.85, 1.535, z_a),
            (bx * 0.96, 1.240, z_a - 0.018),
            (bx * 1.04, 0.920, z_a - 0.036),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"yoon_under_{i}", pts, [0.030, 0.040, 0.040, 0.020], "hair_jet",
            thickness_ratio=0.12, normal_hint=(0.0, -0.1, -1.0),
            head_only=False, sim_role="hair_back", ao_scale=0.48,
        ))

    # TIER 2A: 7 Broad Overlapping Silky Curtain Hime-Bangs (forms ONE lush smooth curved fringe like 2.jpg!)
    bang_specs = [
        # (xc, xm, xt, yt, zm, w_base, tip_w) — v7 lifted cleanly above upper lash arch so golden eyes sparkle like 2.jpg!
        (-0.062, -0.078, -0.076, 1.529, 0.080, 0.024, 0.009),
        (-0.042, -0.054, -0.052, 1.539, 0.095, 0.023, 0.011),
        (-0.022, -0.028, -0.026, 1.541, 0.101, 0.022, 0.010),
        ( 0.000,  0.000,  0.002, 1.538, 0.103, 0.021, 0.009),
        ( 0.022,  0.028,  0.028, 1.541, 0.101, 0.022, 0.010),
        ( 0.042,  0.054,  0.054, 1.539, 0.095, 0.023, 0.011),
        ( 0.062,  0.078,  0.076, 1.529, 0.080, 0.024, 0.009),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [
            (xc * 0.34, 1.688, 0.020),
            (xc * 0.78, 1.652, zm - 0.020),
            (xm,        1.594, zm),
            (xt,        yt,    zm - 0.005),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"yoon_bang_{i}", pts, [wb * 0.72, wb * 1.06, wb * 0.96, tw], "hair_jet",
            thickness_ratio=0.11, normal_hint=(xm * 2.4, 0.22, 1.0),
            head_only=True, sim_role="hair_bang", dome_normal_blend=0.90,
        ))
    # 3 subtle delicate wispy accent tips sitting cleanly over the curtain fringe for organic PaintTool SAI feel!
    for wi, (xw, yt, zm) in enumerate([(-0.036, 1.532, 0.102), (0.008, 1.530, 0.106), (0.040, 1.533, 0.101)]):
        pts = [(xw * 0.4, 1.678, 0.030), (xw * 0.85, 1.610, zm), (xw + 0.004, yt, zm - 0.003)]
        parts.append(_build_sai_hair_ribbon(
            skel, f"yoon_bang_wisp_{wi}", pts, [0.006, 0.009, 0.0012], "hair_jet",
            thickness_ratio=0.12, normal_hint=(xw * 2.0, 0.2, 1.0),
            head_only=True, sim_role="hair_bang", dome_normal_blend=0.90,
        ))

    # TIER 2B: Sleek Tapered Hime Sidelocks hugging gracefully along cheeks & collar (2.jpg)
    for side in (-1.0, 1.0):
        # Temple bridge lock sealing front bangs smoothly to hime sidelocks in side profile!
        pts_tmp = [
            (side * 0.042, 1.672, 0.036),
            (side * 0.084, 1.610, 0.068),
            (side * 0.088, 1.545, 0.066),
            (side * 0.082, 1.468, 0.054),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"yoon_temple_{int(side)}", pts_tmp, [0.022, 0.028, 0.026, 0.008], "hair_jet",
            thickness_ratio=0.13, normal_hint=(side * 0.65, 0.1, 0.75),
            head_only=True, sim_role="hair_side", dome_normal_blend=0.88,
        ))
        pts_h1 = [
            (side * 0.046, 1.662, 0.022),
            (side * 0.090, 1.600, 0.048),
            (side * 0.082, 1.494, 0.054),
            (side * 0.072, 1.404, 0.048),
            (side * 0.064, 1.345, 0.042),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"yoon_hime_front_{int(side)}", pts_h1, [0.015, 0.020, 0.019, 0.014, 0.0022], "hair_jet",
            thickness_ratio=0.14, normal_hint=(side * 0.55, 0.0, 0.84),
            head_only=True, sim_role="hair_side", dome_normal_blend=0.86,
        ))
        pts_h2 = [
            (side * 0.050, 1.655, -0.004),
            (side * 0.096, 1.588,  0.018),
            (side * 0.094, 1.460,  0.014),
            (side * 0.096, 1.320, -0.002),
            (side * 0.104, 1.180, -0.024),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"yoon_hime_mid_{int(side)}", pts_h2, [0.016, 0.022, 0.022, 0.018, 0.0024], "hair_jet",
            thickness_ratio=0.14, normal_hint=(side * 0.85, 0.0, 0.45),
            head_only=False, sim_role="hair_side", dome_normal_blend=0.82,
        ))
        pts_h3 = [
            (side * 0.052, 1.652, -0.020),
            (side * 0.102, 1.580, -0.010),
            (side * 0.108, 1.410, -0.024),
            (side * 0.118, 1.180, -0.048),
            (side * 0.130, 0.900, -0.072),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"yoon_hime_long_{int(side)}", pts_h3, [0.020, 0.028, 0.028, 0.022, 0.0025], "hair_jet",
            thickness_ratio=0.14, normal_hint=(side, 0.0, 0.05),
            head_only=False, sim_role="hair_back", dome_normal_blend=0.80,
        ))

    # TIER 2C: 13 Flowing Layered Waist-Length Silky Back Sheets
    xs_back = np.linspace(-0.098, 0.098, 13)
    for i, bx in enumerate(xs_back):
        norm_x = abs(bx) / 0.098
        z_base = -0.118 + 0.042 * (norm_x ** 2)
        y_end = 0.78 + 0.10 * (norm_x ** 2) + 0.024 * math.sin(i * 1.9)
        sway = 0.010 * math.sin(i * 1.3)
        pts = [
            (bx * 0.36, 1.658, -0.038),
            (bx * 0.94, 1.580, z_base),
            (bx * 1.12 + sway * 0.4, 1.320, z_base - 0.024),
            (bx * 1.24 + sway,       1.040, z_base - 0.042),
            (bx * 1.32 + sway * 1.2, y_end, z_base - 0.058),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"yoon_back_{i}", pts, [0.022, 0.032, 0.034, 0.026, 0.0022], "hair_jet",
            thickness_ratio=0.14, normal_hint=(bx * 2.4, 0.0, -1.0),
            head_only=False, sim_role="hair_back", dome_normal_blend=0.80,
        ))

    parts.extend(_build_sculpted_ribbon_bow(
        skel, "hairpin", (0.096, 1.538, 0.022), "head", "crimson_tassel",
        scale=0.56, facing=(0.92, 0.06, 0.38), tail_len=0.072,
    ))
    return parts


# ============================================================================
# 4. STUDIO GARMENT & WEAPON TEXTURES (Crisp PaintTool SAI Illustrated Detail)
# ============================================================================

def make_fishnet_skin_texture(skin_rgb=(252, 232, 222), w=512, h=512, tiles=32) -> Image.Image:
    """Delicate fine lace diamond fishnet over warm porcelain skin (anti-aliased, non-chunky!)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w * tiles
    v = yy / h * tiles
    d1 = np.abs(((u + v) % 1.0) - 0.5)
    d2 = np.abs(((u - v) % 1.0) - 0.5)
    # Crisp thin dark lace mesh (0.048 width -> sleek refined 1.png fishnet!)
    net = np.clip((0.056 - np.minimum(d1, d2)) / 0.022, 0.0, 1.0)
    knot = np.clip((0.088 - (d1 + d2)) / 0.028, 0.0, 1.0)
    m = np.clip(net * 0.88 + knot * 0.35, 0.0, 0.94)[..., None]
    skin = np.array(skin_rgb, dtype=np.float32)[None, None, :]
    lace = np.array([22, 16, 28], dtype=np.float32)[None, None, :]
    return Image.fromarray(np.clip(skin * (1.0 - m) + lace * m, 0, 255).astype(np.uint8), "RGB")


def make_baek_corset_texture(w=1024, h=1024) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """Rich Gothic Crimson Boned Satin Corset with crisp boning seams, brocade sheen, and silver busk clasps (1.png)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h
    base = np.zeros((h, w, 3), dtype=np.float32)
    # Deep wine-to-ruby satin panel gradient
    base[..., 0] = 176 + 32 * np.sin(v * math.pi)
    base[..., 1] = 18 + 10 * np.sin(v * math.pi)
    base[..., 2] = 34 + 12 * np.sin(v * math.pi)
    # Subtle damask satin shimmer
    satin_pat = 0.5 + 0.5 * np.sin(u * 38.0 * math.pi) * np.sin(v * 24.0 * math.pi)
    base += (satin_pat[..., None] - 0.5) * np.array([16, 4, 7], np.float32)

    height = np.full((h, w), 0.5, dtype=np.float32)
    spec = np.full((h, w), 0.65, dtype=np.float32)

    # 10 crisp black velvet boning channels with subtle shading highlight on panel ribs
    for bu in np.linspace(0.06, 0.94, 11):
        if abs(bu - 0.5) < 0.035:
            continue
        dist = np.abs(u - bu)
        bone = np.exp(-((dist / 0.0055) ** 2))
        side_hi = np.exp(-(((dist - 0.011) / 0.008) ** 2))
        base = base * (1.0 - 0.78 * bone[..., None]) + np.array([26, 10, 18])[None, None, :] * (0.78 * bone[..., None])
        base += side_hi[..., None] * np.array([24, 6, 8], np.float32)
        height += 0.20 * bone

    # Center-front dark velvet busk placket
    placket = np.exp(-(((u - 0.5) / 0.022) ** 2))
    base = base * (1.0 - 0.72 * placket[..., None]) + np.array([34, 8, 16])[None, None, :] * (0.72 * placket[..., None])
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(im)

    # Top & bottom crisp black velvet trim piping
    d.rectangle([0, 0, w, int(h * 0.032)], fill=(22, 16, 26))
    d.rectangle([0, int(h * 0.968), w, h], fill=(22, 16, 26))

    # Crisp metallic silver gothic busk clasps & V-lacing hooks (1.png!)
    cx = w // 2
    for row_v in np.linspace(0.14, 0.86, 6):
        ry = int(row_v * h)
        d.line([(cx - 14, ry - 4), (cx + 12, ry), (cx - 14, ry + 4)], fill=(232, 236, 248), width=4)
        d.ellipse([cx + 7, ry - 5, cx + 17, ry + 5], fill=(246, 248, 255), outline=(92, 94, 114), width=2)
        d.ellipse([cx - 17, ry - 4, cx - 9, ry + 4], fill=(222, 226, 240), outline=(88, 90, 108), width=1)
        spec[max(0, ry - 8):min(h, ry + 8), max(0, cx - 20):min(w, cx + 22)] = 1.0

    # Add crisp piping & busk clasps into heightfield for real 3D displacement & normal cel ridges!
    height += 0.16 * np.exp(-(((v - 0.025) / 0.016) ** 2)) + 0.16 * np.exp(-(((v - 0.975) / 0.016) ** 2))
    height += 0.14 * placket
    height = np.clip(height, 0.0, 1.0).astype(np.float32)
    norm = e3d.height_to_normal_map(height, strength=3.4)
    sp_u8 = np.clip(spec * 255, 0, 255).astype(np.uint8)
    spec_img = Image.fromarray(np.stack([sp_u8, np.full_like(sp_u8, 88), np.full_like(sp_u8, 128)], axis=2), "RGB")
    return im, norm, spec_img, height


def make_tattered_crimson_train_texture(w=512, h=512) -> Image.Image:
    """Rich ruby-crimson Gothic satin train with organically frayed/tattered lace hem (1.png)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h  # v=0 top/waist, v=1 bottom/hem (in PIL y=0 is v=1!)
    # Note: sampleRGBA maps fy=(1-v)*(h-1), so PIL row y=0 is UV v=1 (hem!) and row y=h-1 is UV v=0 (waist!)
    v_hem = 1.0 - v  # 1 at PIL y=0 (hem), 0 at PIL y=h-1 (waist)
    col = np.zeros((h, w, 3), dtype=np.float32)
    fold = 0.5 + 0.5 * np.sin(u * 14.0 * math.pi + v_hem * 3.0)
    col[..., 0] = 172 + 44 * fold - 34 * (v_hem ** 1.6)
    col[..., 1] = 14 + 12 * fold
    col[..., 2] = 28 + 16 * fold + 14 * (v_hem ** 1.4)

    # Organic gothic tattered flames/notches along hem (v_hem near 1.0)
    edge = (
        0.74
        + 0.10 * np.sin(u * 18.0 * math.pi)
        + 0.07 * np.sin(u * 41.0 * math.pi + 1.1)
        + 0.05 * np.cos(u * 67.0 * math.pi + 0.4)
        + 0.03 * np.sin(u * 113.0 * math.pi)
    )
    alpha = np.clip((edge - v_hem) / 0.018, 0.0, 1.0)
    # Small gothic fray holes near lower tattered tips
    holes = np.sin(u * 29.0 * math.pi) * np.sin(v_hem * 34.0 * math.pi)
    hole_mask = np.where((v_hem > edge - 0.10) & (v_hem < edge - 0.025) & (holes > 0.72), 0.0, 1.0)
    alpha *= hole_mask
    # Darkened burgundy tattered rim edge
    rim_dark = np.clip(1.0 - np.abs(edge - v_hem) / 0.04, 0.0, 1.0) * 0.40
    col *= (1.0 - rim_dark[..., None])
    rgba = np.concatenate([np.clip(col, 0, 255), np.clip(alpha * 255, 0, 255)[..., None]], axis=2).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def make_yoon_blazer_texture(w=1024, h=1024) -> Tuple[Image.Image, Image.Image]:
    """Tailored Gothic Charcoal Wool Blazer with clean V-placket shadow, silver buttons, flap pockets & crimson emblem (2.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = 1.0 - (yy / h)  # UV v: 0=bottom hem, 1=collar
    base = np.zeros((h, w, 3), dtype=np.float32)
    weave = 0.5 + 0.5 * np.sin(u * 160.0 * math.pi) * np.cos(v * 90.0 * math.pi)
    base[..., 0] = 36 + 5 * weave
    base[..., 1] = 38 + 5 * weave
    base[..., 2] = 48 + 7 * weave

    # Crisp tailored princess seams down front & back
    for su in (0.39, 0.61, 0.14, 0.86):
        seam = np.exp(-(((u - su) / 0.0022) ** 2))
        base *= (1.0 - 0.25 * seam[..., None])

    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(im)

    # Note: 3D white shirt + 3D peak lapels + 3D silk tie sit cleanly on top of this V-zone!
    # Paint crisp recessed white shirt underlayer directly in V-opening so ZERO dark holes ever peek through!
    v_pts = [
        (int(w * 0.435), 0),
        (int(w * 0.565), 0),
        (int(w * 0.550), int(h * 0.18)),
        (int(w * 0.500), int(h * 0.46)),
        (int(w * 0.450), int(h * 0.18)),
    ]
    d.polygon(v_pts, fill=(244, 245, 250))

    # Crisp silver tailored blazer buttons cleanly down center front (below V-opening)
    cx = w // 2
    for bv in (0.50, 0.36):
        by = int((1.0 - bv) * h)
        d.ellipse([cx - 8, by - 8, cx + 8, by + 8], fill=(198, 204, 222), outline=(44, 46, 62), width=2)
        d.ellipse([cx - 4, by - 4, cx + 1, by + 1], fill=(248, 250, 255))

    # Sculpted hip pocket flaps (2.jpg)
    for px_f in (0.41, 0.59):
        px = int(px_f * w)
        py = int((1.0 - 0.25) * h)
        d.rectangle([px - 36, py, px + 36, py + 10], fill=(32, 34, 44), outline=(18, 19, 26), width=2)

    # Embroidered crimson Obsidian Order emblem on left chest (u ~ 0.575, v ~ 0.72)
    ex, ey = int(0.575 * w), int((1.0 - 0.72) * h)
    d.polygon([(ex, ey - 16), (ex + 13, ey), (ex, ey + 16), (ex - 13, ey)], outline=(206, 36, 56), width=3)
    d.line([(ex - 18, ey - 4), (ex + 18, ey - 4)], fill=(218, 42, 64), width=3)
    d.line([(ex - 14, ey + 6), (ex + 14, ey + 6)], fill=(218, 42, 64), width=2)

    # Clean sculptural anime princess seam darts, pocket flaps & broad waist folds (ZERO noisy micro-weave speckles!)
    height = np.full((h, w), 0.5, dtype=np.float32)
    for su in (0.39, 0.61, 0.14, 0.86):
        height -= 0.16 * np.exp(-(((u - su) / 0.010) ** 2))
    height += 0.10 * np.sin(u * 10.0 * math.pi) * np.exp(-(((v - 0.32) / 0.20) ** 2))
    for px_f in (0.41, 0.59):
        height += 0.18 * np.exp(-(((u - px_f) / 0.038) ** 2 + ((v - 0.25) / 0.015) ** 2))
    height = np.clip(height, 0.0, 1.0).astype(np.float32)
    norm = e3d.height_to_normal_map(height, strength=2.2)
    return im, norm, height


def make_pleated_skirt_texture(w=1024, h=512, pleats=20) -> Tuple[Image.Image, Image.Image]:
    """Crisp warm ivory-cream knife-pleated anime skirt + crisp knife-fold normal map (2.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = 1.0 - (yy / h)
    ph = (u * pleats) % 1.0
    trough = np.exp(-(((ph - 0.14) / 0.085) ** 2))
    crest = np.exp(-(((ph - 0.58) / 0.18) ** 2))
    base = np.array([240, 233, 222], dtype=np.float32)[None, None, :]
    col = base * (1.0 - 0.25 * trough[..., None]) + np.array([14, 13, 12], np.float32)[None, None, :] * crest[..., None]
    hem = np.exp(-(((v - 0.06) / 0.012) ** 2))
    col *= (1.0 - 0.09 * hem[..., None])
    hf = np.clip(0.5 + 0.34 * crest - 0.34 * trough - 0.10 * hem, 0.0, 1.0).astype(np.float32)
    norm = e3d.height_to_normal_map(hf, strength=3.0)
    return Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB"), norm


def make_blade_texture(style: str = "scythe", w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """Brushed anime weapon steel albedo + sculpted bevel/fuller normal map."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / w
    v = yy / h
    col = np.zeros((h, w, 3), dtype=np.float32)
    hf = np.full((h, w), 0.5, dtype=np.float32)
    if style == "scythe":
        # Obsidian-black spine with engraved gothic gold-trimmed fuller -> gleaming mirror-silver razor edge (1.png!)
        edge = np.clip((u - 0.54) / 0.06, 0.0, 1.0)
        fuller = np.exp(-(((u - 0.34) / 0.048) ** 2))
        bevel_ridge = np.exp(-(((u - 0.54) / 0.025) ** 2))
        dark_sp = np.array([34, 32, 46], np.float32)[None, None, :]
        steel = np.array([232, 238, 250], np.float32)[None, None, :] + 18 * np.sin(v * 10.0 * math.pi)[..., None]
        col = dark_sp * (1.0 - edge[..., None]) + steel * edge[..., None]
        col = col * (1.0 - 0.25 * fuller[..., None]) + np.array([218, 178, 86], np.float32)[None, None, :] * (0.28 * bevel_ridge[..., None])
        hf = np.clip(0.58 - 0.30 * fuller + 0.16 * bevel_ridge - 0.25 * edge, 0.0, 1.0)
    else:
        # Frost-moon steel naginata with crisp hamon temper wave & dorsal fuller
        hamon = 0.52 + 0.04 * np.sin(v * 26.0 * math.pi)
        edge = np.clip((u - hamon) / 0.05, 0.0, 1.0)
        fuller = np.exp(-(((u - 0.28) / 0.045) ** 2))
        spine = np.array([148, 158, 180], np.float32)[None, None, :]
        bevel = np.array([238, 244, 255], np.float32)[None, None, :]
        col = spine * (1.0 - edge[..., None]) + bevel * edge[..., None]
        col *= (1.0 - 0.18 * fuller[..., None])
        hf = np.clip(0.55 - 0.24 * fuller - 0.18 * edge, 0.0, 1.0)
    norm = e3d.height_to_normal_map(hf.astype(np.float32), strength=3.2)
    return Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB"), norm


# ============================================================================
# 5. SCULPTED GARMENT LAYERS & ORNATE WEAPONS
# ============================================================================

def _build_baek_puff_sleeve(skel: e3d.Skeleton) -> e3d.MeshPart:
    """Organic multi-pleated Victorian gothic puff sleeve hugging continuously around Baek's right upper arm (1.png)."""
    b_sh = skel.name_to_idx["shoulder_r"]
    b_ua = skel.name_to_idx["upper_arm_r"]
    p_sh = np.array(skel.bones[b_ua].head, dtype=np.float32)
    p_el = np.array(skel.bones[skel.name_to_idx["forearm_r"]].head, dtype=np.float32)

    p0 = p_sh + np.array([0.010, 0.000, -0.002], dtype=np.float32)
    p1 = p_sh * 0.52 + p_el * 0.48
    n_r, n_c = 22, 36
    gp = np.zeros((n_r, n_c + 1, 3), dtype=np.float32)
    guv = np.zeros((n_r, n_c + 1, 2), dtype=np.float32)

    ax = p1 - p0
    ax_len = float(np.linalg.norm(ax)) + 1e-6
    ax /= ax_len
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    u_ax = np.cross(ref, ax); u_ax /= (np.linalg.norm(u_ax) + 1e-8)
    v_ax = np.cross(ax, u_ax); v_ax /= (np.linalg.norm(v_ax) + 1e-8)

    for ri in range(n_r):
        t = ri / float(n_r - 1)
        c = p0 + ax * (t * ax_len)
        # v8 Crisp gathered Victorian gothic leg-of-mutton puff sleeve (sculpted shoulder cap -> cinched cuff ruffle!)
        base_r = 0.048 * (1.0 - t) + 0.040 * t
        puff = 0.032 * (math.sin(math.pi * (t ** 0.68)) ** 1.35)
        cinch = -0.006 * math.exp(-(((t - 0.86) / 0.065) ** 2))
        cuff_flare = 0.011 * math.exp(-(((t - 0.96) / 0.048) ** 2))
        rad = base_r + puff + cinch + cuff_flare
        for ci in range(n_c + 1):
            u = ci / float(n_c)
            th = u * 2.0 * math.pi
            pleat_amp = 0.085 * (math.sin(math.pi * t) ** 0.85) + 0.065 * max(0.0, (t - 0.88) / 0.12)
            pleat = 1.0 + pleat_amp * math.sin(th * 14.0)
            gp[ri, ci] = c + (u_ax * math.cos(th) + v_ax * math.sin(th)) * (rad * pleat)
            guv[ri, ci] = [u, t]

    v, u, tr = _build_grid_mesh(gp, guv, cap_bottom=False, cap_top=False)
    # Match shoulder-to-upper_arm chain weights cleanly so sleeve tracks unified arm with ZERO clipping!
    t_arr = np.clip(u[:, 1], 0.0, 1.0)
    bi, bw = _chain_weights_by_param(t_arr, [(0.00, b_sh), (0.28, b_ua), (1.00, b_ua)])
    return e3d.MeshPart("baek_puff_sleeve_r", v, u, tr, "puff_sleeve", bi, bw,
                        ao=_compute_ao_gradient(v, 1.15, 1.35, 0.88, 1.0))


def _build_ornate_scythe(wx: float, wy: float, wz: float, skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Hyeol-ryeong Crimson Temple-Bell Gothic War-Scythe (v6 Remake — authentic sweeping war-scythe matching concept/1.png!).
    Proper long outward reaping scythe arc (~56 deg total curve, NOT an over-curved C-hook!),
    baroque gilded diamond-lotus collar, reinforced dorsal spine + razor-beveled steel blade, temple bells & crimson tassels."""
    b_wr = skel.name_to_idx["weapon_root"]
    b_wt = skel.name_to_idx["weapon_tassel"]
    parts = []

    # Bold tapered obsidian-lacquered polearm shaft (readable thickness in-game!)
    sh_v, sh_u, sh_t = e3d.build_lofted_tube([
        (np.array([wx, wy - 0.78, wz], np.float32), 0.0165, 0.0165, 0.0, 0.0),
        (np.array([wx, wy + 0.04, wz], np.float32), 0.0180, 0.0180, 0.5, 0.0),
        (np.array([wx, wy + 0.84, wz], np.float32), 0.0220, 0.0220, 1.0, 0.0),
    ], n_seg=18)
    sbi, sbw = _single_weights(len(sh_v), b_wr)
    parts.append(e3d.MeshPart("scythe_shaft", sh_v, sh_u, sh_t, "scythe_shaft", sbi, sbw))

    # Sculpted ornate antique-gold stepped neck collars & butt-spike pommel (1.png!)
    for cy, rx_, ry_ in [(wy + 0.62, 0.029, 0.013), (wy + 0.72, 0.033, 0.016), (wy - 0.64, 0.028, 0.014)]:
        rv, ru, rt = e3d.build_uv_sphere((wx, cy, wz), rx_, ry_, rx_, 16, 10)
        rbi, rbw = _single_weights(len(rv), b_wr)
        parts.append(e3d.MeshPart(f"scythe_ring_{cy:.2f}", rv, ru, rt, "antique_gold", rbi, rbw))

    # Flared Gothic Pommel Finial (bottom butt cap matching 1.png)
    pfv, pfu, pft = e3d.build_lofted_tube([
        (np.array([wx, wy - 0.74, wz], np.float32), 0.018, 0.018, 0.0, 0.0),
        (np.array([wx, wy - 0.81, wz], np.float32), 0.032, 0.028, 0.4, 0.0),
        (np.array([wx, wy - 0.90, wz], np.float32), 0.003, 0.003, 1.0, 0.0),
    ], n_seg=16)
    pfbi, pfbw = _single_weights(len(pfv), b_wr)
    parts.append(e3d.MeshPart("scythe_pommel_finial", pfv, pfu, pft, "antique_gold", pfbi, pfbw))

    # Top Spear-Spire Finial (clean gothic point above the cross-socket)
    fv, fu, ft = e3d.build_lofted_tube([
        (np.array([wx, wy + 0.84, wz], np.float32), 0.022, 0.020, 0.0, 0.0),
        (np.array([wx, wy + 0.93, wz], np.float32), 0.034, 0.020, 0.30, 0.0),
        (np.array([wx, wy + 1.01, wz], np.float32), 0.018, 0.014, 0.62, 0.0),
        (np.array([wx, wy + 1.15, wz], np.float32), 0.002, 0.002, 1.0, 0.0),
    ], n_seg=16)
    fbi, fbw = _single_weights(len(fv), b_wr)
    parts.append(e3d.MeshPart("scythe_finial", fv, fu, ft, "antique_gold", fbi, fbw))

    # Baroque Winged Gothic Cross-Socket Housing (with sweeping counter-barb on back of shaft, matching 1.png!)
    sock_2d = [
        (wx - 0.19, wy + 0.93), (wx - 0.11, wy + 0.90), (wx - 0.05, wy + 0.94), (wx + 0.00, wy + 0.99),
        (wx + 0.08, wy + 0.93), (wx + 0.18, wy + 0.90), (wx + 0.12, wy + 0.80),
        (wx + 0.00, wy + 0.74), (wx - 0.09, wy + 0.81), (wx - 0.16, wy + 0.85),
    ]
    sv, su, st = e3d.build_extruded_blade(sock_2d, spine_offset_z=wz, max_half_thick=0.022)
    ssbi, ssbw = _single_weights(len(sv), b_wr)
    parts.append(e3d.MeshPart("scythe_socket", sv, su, st, "scythe_shaft", ssbi, ssbw))

    # Gilded Gothic Diamond Filigree Frame inlaid proudly on both sides of the socket
    gold_2d = [
        (wx - 0.075, wy + 0.865), (wx, wy + 0.948), (wx + 0.078, wy + 0.865), (wx, wy + 0.782),
    ]
    gv, gu, gt = e3d.build_extruded_blade(gold_2d, spine_offset_z=wz, max_half_thick=0.028)
    gbi, gbw = _single_weights(len(gv), b_wr)
    parts.append(e3d.MeshPart("scythe_socket_gold", gv, gu, gt, "antique_gold", gbi, gbw))

    # =========================================================================
    # AUTHENTIC GOTHIC WAR-SCYTHE BLADE (Real scythe angle & gentle reaping arc!)
    # Sweeps boldly OUTWARD from the shaft (~105° heel -> ~55° sweeping point)
    # extending cleanly to wx+0.96, wy+0.36 (NEVER curving backward like a giant hook!)
    # =========================================================================
    outer_pts = [
        (wx + 0.06, wy + 0.90),   # heel mounting into socket
        (wx + 0.24, wy + 0.96),   # slight proud gothic dorsal arch + heel spur
        (wx + 0.46, wy + 0.93),   # long sweeping horizontal-outward spine
        (wx + 0.68, wy + 0.81),   # gradual graceful reaping bend
        (wx + 0.85, wy + 0.61),   # tapering razor belly
        (wx + 0.96, wy + 0.36),   # lethal extended needle-sharp war-scythe tip!
    ]
    inner_pts = [
        (wx + 0.07, wy + 0.76),   # deep broad gothic heel throat
        (wx + 0.25, wy + 0.81),   # concave inner scythe sweep
        (wx + 0.45, wy + 0.78),   # broad gleaming silver cutting bevel
        (wx + 0.64, wy + 0.68),
        (wx + 0.80, wy + 0.52),
        (wx + 0.96, wy + 0.36),   # converges cleanly to razor point!
    ]
    o_s = _catmull_rom(np.array(outer_pts, np.float32), samples_per_seg=6)
    i_s = _catmull_rom(np.array(inner_pts, np.float32), samples_per_seg=6)
    n_b = len(o_s)
    # 7-station sculpted blade cross-section: dorsal ridge -> front spine -> front bevel -> razor edge -> back bevel -> back spine -> dorsal ridge
    gp = np.zeros((n_b, 7, 3), dtype=np.float32)
    guv = np.zeros((n_b, 7, 2), dtype=np.float32)
    for k in range(n_b):
        t = k / float(n_b - 1)
        thk_sp = 0.0165 * (1.0 - 0.82 * (t ** 1.35))
        thk_bv = 0.0110 * (1.0 - 0.85 * (t ** 1.35))
        op, ip = o_s[k], i_s[k]
        p_sp = op * 0.76 + ip * 0.24
        p_bv = op * 0.44 + ip * 0.56
        gp[k, 0] = [op[0], op[1], wz]
        gp[k, 1] = [p_sp[0], p_sp[1], wz + thk_sp]
        gp[k, 2] = [p_bv[0], p_bv[1], wz + thk_bv]
        gp[k, 3] = [ip[0], ip[1], wz]
        gp[k, 4] = [p_bv[0], p_bv[1], wz - thk_bv]
        gp[k, 5] = [p_sp[0], p_sp[1], wz - thk_sp]
        gp[k, 6] = [op[0], op[1], wz]
        for ci, uu in enumerate([0.0, 0.28, 0.56, 1.0, 0.56, 0.28, 0.0]):
            guv[k, ci] = [uu, t]
    bv, bu, bt = _build_grid_mesh(gp, guv, cap_bottom=False, cap_top=False)
    bbi, bbw = _single_weights(len(bv), b_wr)
    parts.append(e3d.MeshPart("scythe_blade", bv, bu, bt, "scythe_blade", bbi, bbw))

    # Decorative Dorsal Gothic Spur Crest near blade heel (signature silhouette accent from concept/1.png!)
    spur_2d = [
        (wx + 0.18, wy + 0.93), (wx + 0.26, wy + 1.03), (wx + 0.30, wy + 0.94),
        (wx + 0.22, wy + 0.91),
    ]
    spv, spu, spt = e3d.build_extruded_blade(spur_2d, spine_offset_z=wz, max_half_thick=0.012)
    spbi, spbw = _single_weights(len(spv), b_wr)
    parts.append(e3d.MeshPart("scythe_dorsal_spur", spv, spu, spt, "antique_gold", spbi, spbw))

    # Sculpted Bronze Temple Bells hanging cleanly beneath the blade throat & pommel (matching 1.png!)
    for tag, bx, by, sc in [("head_bell", wx + 0.115, wy + 0.64, 1.12), ("pommel_bell", wx + 0.068, wy - 0.65, 0.88)]:
        bell_v, bell_u, bell_t = e3d.build_lofted_tube([
            (np.array([bx, by + 0.064 * sc, wz], np.float32), 0.008 * sc, 0.008 * sc, 0.0, 0.0),
            (np.array([bx, by + 0.042 * sc, wz], np.float32), 0.024 * sc, 0.024 * sc, 0.3, 0.0),
            (np.array([bx, by + 0.012 * sc, wz], np.float32), 0.032 * sc, 0.032 * sc, 0.7, 0.0),
            (np.array([bx, by - 0.018 * sc, wz], np.float32), 0.045 * sc, 0.045 * sc, 1.0, 0.0),
        ], n_seg=20)
        bb_i, bb_w = _single_weights(len(bell_v), b_wt if "head" in tag else b_wr)
        parts.append(e3d.MeshPart(tag, bell_v, bell_u, bell_t, "antique_gold", bb_i, bb_w))

    # Flowing Crimson Silk Tassels (3 rich ribbons at head throat + 2 at pommel)
    for ti, (xo, zo, yl) in enumerate([(0.165, 0.014, 0.38), (0.185, -0.006, 0.45), (0.150, -0.018, 0.34)]):
        tv, tu, tt = e3d.build_ribbon_strand(
            [(wx + xo * 0.62, wy + 0.77, wz + zo * 0.4),
             (wx + xo * 1.02, wy + 0.77 - yl * 0.48, wz + zo * 1.1),
             (wx + xo * 1.14, wy + 0.77 - yl, wz + zo * 1.4)],
            [0.016, 0.026, 0.006], normal_dir=(0, 0, 1), n_cross=6,
        )
        tbi, tbw = _single_weights(len(tv), b_wt)
        parts.append(e3d.MeshPart(f"scythe_tassel_{ti}", tv, tu, tt, "crimson_silk", tbi, tbw))

    pv, pu, pt = e3d.build_ribbon_strand(
        [(wx - 0.028, wy - 0.60, wz + 0.010), (wx - 0.062, wy - 0.78, wz + 0.018), (wx - 0.082, wy - 0.98, wz + 0.022)],
        [0.017, 0.024, 0.006], normal_dir=(0, 0, 1), n_cross=5,
    )
    pbi, pbw = _single_weights(len(pv), b_wr)
    parts.append(e3d.MeshPart("pommel_ribbon", pv, pu, pt, "crimson_silk", pbi, pbw))
    return parts


def _yoon_chest_front_z(x: float, y: float) -> float:
    """Exact analytical match to v6 mesh_subd.py Yoon blazer torso front Z surface (zero clipping!)."""
    ty = np.array([0.838, 0.882, 0.930, 0.984, 1.050, 1.110, 1.162, 1.212, 1.258, 1.298, 1.338, 1.368, 1.412, 1.474], np.float32)
    rx_a = np.array([0.170, 0.183, 0.178, 0.141, 0.103, 0.121, 0.137, 0.147, 0.153, 0.157, 0.145, 0.056, 0.0325, 0.0315], np.float32)
    rz_a = np.array([0.109, 0.117, 0.116, 0.099, 0.080, 0.091, 0.101, 0.109, 0.104, 0.092, 0.071, 0.042, 0.0330, 0.0320], np.float32)
    zc_a = np.array([-0.012, -0.014, -0.008, 0.004, 0.013, 0.009, 0.004, 0.002, 0.000, -0.003, -0.006, -0.009, -0.013, -0.018], np.float32)
    rx = float(np.interp(y, ty, rx_a))
    rz = float(np.interp(y, ty, rz_a))
    zc = float(np.interp(y, ty, zc_a))
    st = max(-0.98, min(0.98, x / max(1e-4, rx)))
    ct = math.sqrt(max(0.0, 1.0 - st * st))
    z = zc + ct * rz
    if ct > 0.04 and 1.12 < y < 1.33:
        by = (y - 1.220) / 0.052
        lobe_l = math.exp(-(((x - 0.064) / 0.056) ** 2 + (by ** 2) * 1.06))
        lobe_r = math.exp(-(((x + 0.064) / 0.056) ** 2 + (by ** 2) * 1.06))
        drop = 1.0 + 0.30 * math.exp(-(((y - 1.196) / 0.028) ** 2))
        z += (lobe_l + lobe_r) * 0.062 * 1.24 * drop * (ct ** 0.65)
        z -= 0.014 * 1.24 * math.exp(-((x / 0.019) ** 2 + ((y - 1.222) / 0.042) ** 2))
    return z


def _build_yoon_collar_lapels_tie_v5(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """
    Precision ZERO-CLIPPING 3D tailored collar, white dress-shirt V-placket, sculpted silk tie & knot,
    and tailored charcoal peak lapels fitted cleanly to v6 Yoon's fuller SubD bust/chest/neck (concept/2.jpg!).
    """
    parts = []
    b_ch = skel.name_to_idx["chest"]
    b_nk = skel.name_to_idx["neck"]

    # 1. Crisp sculpted white standing shirt collar neatly encircling the v6 neck (+6mm proud -> ZERO jags!)
    nc_r, nc_c = 10, 36
    cgp = np.zeros((nc_r, nc_c + 1, 3), dtype=np.float32)
    cgu = np.zeros((nc_r, nc_c + 1, 2), dtype=np.float32)
    for ri in range(nc_r):
        t = ri / float(nc_r - 1)
        y = 1.356 + t * 0.046
        rad = 0.041 + 0.024 * ((1.0 - t) ** 1.35)
        for ci in range(nc_c + 1):
            u = ci / float(nc_c)
            th = (u - 0.5) * 2.0 * math.pi
            st, ct = math.sin(th), math.cos(th)
            y_d = y - 0.006 * max(0.0, ct) ** 2.0
            cgp[ri, ci] = [st * rad, y_d, -0.011 + ct * (rad + 0.004 * max(0.0, ct))]
            cgu[ri, ci] = [u, t]
    cv, cu, ct = _build_grid_mesh(cgp, cgu, cap_bottom=False, cap_top=False, flip_winding=True)
    cbi, cbw = _chain_weights_by_param(cv[:, 1], [(1.350, b_ch), (1.378, b_nk)])
    parts.append(e3d.MeshPart("shirt_collar_band", cv, cu, ct, "white_collar", cbi, cbw, ao=np.full((len(cv),), 0.98, np.float32)))

    # 2. Smooth curved front white shirt V-placket resting cleanly +4.5mm OUTSIDE torso bust contour!
    ns_r, ns_c = 16, 12
    sgp = np.zeros((ns_r, ns_c, 3), dtype=np.float32)
    sgu = np.zeros((ns_r, ns_c, 2), dtype=np.float32)
    for ri in range(ns_r):
        tv = ri / float(ns_r - 1)  # 0=bottom V-join (y=1.148), 1=collar base (y=1.366)
        y = 1.148 + tv * (1.366 - 1.148)
        half_w = 0.006 + 0.042 * (tv ** 0.78)
        for ci in range(ns_c):
            tu = (ci / float(ns_c - 1)) * 2.0 - 1.0
            x = tu * half_w
            z = _yoon_chest_front_z(x, y) + 0.0045
            sgp[ri, ci] = [x, y, z]
            sgu[ri, ci] = [ci / float(ns_c - 1), tv]
    sv, su, st = _build_grid_mesh(sgp, sgu, cap_bottom=False, cap_top=False)
    sbi, sbw = _chain_weights_by_param(sv[:, 1], [(1.28, b_ch), (1.375, b_nk)])
    parts.append(e3d.MeshPart("shirt_v_front", sv, su, st, "white_collar", sbi, sbw, ao=np.full((len(sv),), 0.97, np.float32)))

    # 3. Crisp 3D Turned-Down Shirt Collar Wings resting cleanly OUTSIDE collar & shirt
    for side in (-1.0, 1.0):
        wgp = np.zeros((5, 5, 3), dtype=np.float32)
        wgu = np.zeros((5, 5, 2), dtype=np.float32)
        for ri in range(5):
            tv = ri / 4.0
            for ci in range(5):
                tu = ci / 4.0
                x = side * ((0.006 + 0.028 * tu) * (1.0 - tv) + (0.015 + 0.032 * tu) * tv)
                y = (1.384 - 0.004 * tu) * (1.0 - tv) + (1.334 + 0.012 * tu) * tv
                z = _yoon_chest_front_z(x, y) + 0.009 + 0.004 * tv
                wgp[ri, ci] = [x, y, z]
                wgu[ri, ci] = [tu, tv]
        wv, wu, wt = _build_grid_mesh(wgp, wgu, cap_bottom=False, cap_top=False, flip_winding=(side < 0))
        wbi, wbw = _chain_weights_by_param(wv[:, 1], [(1.338, b_ch), (1.378, b_nk)])
        parts.append(e3d.MeshPart(f"collar_wing_{int(side)}", wv, wu, wt, "white_collar", wbi, wbw, ao=np.full((len(wv),), 0.92, np.float32)))

    # 4. Crisp 3D Sculpted Tailored Blazer Peak Lapels cleanly framing the white V-placket (+9mm proud of chest!)
    for side in (-1.0, 1.0):
        lgp = np.zeros((16, 5, 3), dtype=np.float32)
        lgu = np.zeros((16, 5, 2), dtype=np.float32)
        for ri in range(16):
            t = ri / 15.0  # 0=bottom button V-join (y=1.142), 1=collar top (y=1.372)
            y = 1.142 + t * (1.372 - 1.142)
            x_in = side * (0.005 + 0.038 * (t ** 0.82))
            lapel_w = 0.012 + 0.036 * math.sin(math.pi * (t ** 0.72)) * (0.58 + 0.42 * math.exp(-(((t - 0.64) / 0.22) ** 2)))
            for ci in range(5):
                u = ci / 4.0
                x = x_in + side * lapel_w * u
                z = _yoon_chest_front_z(x, y) + 0.0085 + 0.0045 * math.sin(u * math.pi)
                lgp[ri, ci] = [x, y, z]
                lgu[ri, ci] = [u, t]
        lv, lu, lt = _build_grid_mesh(lgp, lgu, cap_bottom=False, cap_top=False, flip_winding=(side < 0))
        lbi, lbw = _chain_weights_by_param(lv[:, 1], [(1.28, b_ch), (1.375, b_nk)])
        parts.append(e3d.MeshPart(f"blazer_lapel_{int(side)}", lv, lu, lt, "blazer_sleeve", lbi, lbw,
                                  ao=np.full((len(lv),), 0.96, np.float32)))

    # 5. Sculpted 3D Silk Necktie Knot + Continuous Tapered Tie Blade (+11mm proud of shirt -> ZERO clipping!)
    kn_y = 1.356
    kn_z = _yoon_chest_front_z(0.0, kn_y) + 0.012
    kn_v, kn_u, kn_t = e3d.build_uv_sphere((0.0, kn_y, kn_z), 0.0125, 0.0130, 0.0095, 14, 10)
    knbi, knbw = _single_weights(len(kn_v), b_ch)
    parts.append(e3d.MeshPart("necktie_knot", kn_v, kn_u, kn_t, "silk_tie", knbi, knbw, ao=np.full((len(kn_v),), 0.94, np.float32)))

    tie_r, tie_c = 16, 5
    tgp = np.zeros((tie_r, tie_c, 3), dtype=np.float32)
    tgu = np.zeros((tie_r, tie_c, 2), dtype=np.float32)
    for ri in range(tie_r):
        t = ri / float(tie_r - 1)  # 0=under knot (1.350), 1=tucked into blazer button (1.158)
        y = 1.350 * (1.0 - t) + 1.158 * t
        hw = 0.0085 + 0.0110 * math.sin(t * math.pi * 0.72) * (1.0 - 0.30 * (t ** 2))
        for ci in range(tie_c):
            u = (ci / float(tie_c - 1)) * 2.0 - 1.0
            x = u * hw
            z = _yoon_chest_front_z(x, y) + 0.0105 + 0.0032 * (1.0 - u * u)
            tgp[ri, ci] = [x, y, z]
            tgu[ri, ci] = [ci / float(tie_c - 1), t]
    tv, tu, tt = _build_grid_mesh(tgp, tgu, cap_bottom=False, cap_top=False)
    tbi, tbw = _single_weights(len(tv), b_ch)
    parts.append(e3d.MeshPart("necktie_blade", tv, tu, tt, "silk_tie", tbi, tbw, ao=np.full((len(tv),), 0.96, np.float32)))
    return parts


# ============================================================================
# 6. CHARACTER 1: BAEK YEON-HWA (Crimson Bell Reaper — concept/1.png)
# ============================================================================

def build_baek_yeonhwa_v5() -> e3d.RiggedCharacter3D:
    from char_models import create_humanoid_skeleton
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("baek_yeonhwa", "Baek Yeon-hwa", skel)

    skin_rgb = (252, 232, 222)

    face_norm = make_face_normal_map(512)
    for expr in EXPRESSIONS:
        albedo_f, ilm_f = paint_sai_pixiv_face(
            skin=skin_rgb,
            iris_dark=(78, 8, 22),
            iris_main=(228, 26, 52),
            iris_glow=(255, 146, 156),
            brow_rgb=(44, 14, 22),
            lip_rgb=(218, 76, 92),
            lash_rgb=(26, 10, 18),
            blush_rgb=(246, 128, 138),
            eye_style="baek",
            expression=expr,
            size=1024,
        )
        mname = "face" if expr == "neutral" else f"face_{expr}"
        ch.add_material(e3d.MaterialSpec(
            name=mname, shader_type=7, albedo_img=albedo_f, normal_img=face_norm, spec_img=ilm_f,
            shadow_tint=(0.89, 0.75, 0.78), spec_color=(1.0, 0.97, 0.96),
            rim_color=(1.0, 0.80, 0.72), roughness=0.46, rim_strength=0.30,
            normal_strength=0.22, outline_weight=0.36, outline_color=(0.38, 0.17, 0.20), mat_group=1,
        ))

    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.87, 0.73, 0.77), spec_color=(1.0, 0.97, 0.95),
        rim_color=(1.0, 0.78, 0.68), roughness=0.46, rim_strength=0.36,
        normal_strength=0.0, outline_weight=0.42, outline_color=(0.38, 0.17, 0.20), mat_group=1,
    ))

    fishnet_img = make_fishnet_skin_texture(skin_rgb, 512, 512, tiles=30)
    ch.add_material(e3d.MaterialSpec(
        name="fishnet_skin", shader_type=0, albedo_img=fishnet_img,
        shadow_tint=(0.84, 0.71, 0.75), spec_color=(1.0, 0.96, 0.94),
        rim_color=(1.0, 0.74, 0.64), roughness=0.50, rim_strength=0.36,
        normal_strength=0.0, outline_weight=0.44, outline_color=(0.24, 0.12, 0.16), mat_group=2,
    ))

    hb_alb, hb_spec, hb_norm = make_sai_hair_texture((38, 28, 52), (124, 102, 164), (16, 11, 26), tip_rgb=(72, 50, 94), seed=11)
    hr_alb, hr_spec, hr_norm = make_sai_hair_texture((158, 24, 44), (248, 96, 114), (68, 9, 22), tip_rgb=(212, 56, 76), seed=17)
    ch.add_material(e3d.MaterialSpec(
        name="hair_black", shader_type=1, albedo_img=hb_alb, normal_img=hb_norm, spec_img=hb_spec,
        shadow_tint=(0.52, 0.44, 0.70), spec_color=(0.90, 0.86, 1.0),
        rim_color=(0.82, 0.46, 0.68), roughness=0.22, rim_strength=0.48,
        normal_strength=0.42, outline_weight=0.52, outline_color=(0.08, 0.04, 0.12), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="hair_crimson", shader_type=1, albedo_img=hr_alb, normal_img=hr_norm, spec_img=hr_spec,
        shadow_tint=(0.56, 0.28, 0.44), spec_color=(1.0, 0.86, 0.84),
        rim_color=(1.0, 0.74, 0.62), roughness=0.22, rim_strength=0.54,
        normal_strength=0.42, outline_weight=0.52, outline_color=(0.26, 0.05, 0.09), mat_group=3,
    ))

    corset_alb, corset_norm, corset_spec, corset_disp = make_baek_corset_texture()
    ch.add_material(e3d.MaterialSpec(
        name="crimson_corset", shader_type=2, albedo_img=corset_alb, normal_img=corset_norm, spec_img=corset_spec,
        shadow_tint=(0.54, 0.22, 0.36), spec_color=(1.0, 0.88, 0.86),
        rim_color=(1.0, 0.72, 0.56), roughness=0.30, rim_strength=0.56,
        normal_strength=0.72, outline_weight=0.56, outline_color=(0.22, 0.04, 0.08), mat_group=4,
    ))

    _, cloth_norm = e3d.make_fabric_maps(256, 256, fold_freq=4.0, weave_amp=0.0, seed=11)
    pat_norm, pat_disp = make_patent_leather_maps(512, 512)
    ch.add_material(e3d.MaterialSpec(
        name="black_velvet", shader_type=2, normal_img=cloth_norm,
        base_color=(0.155, 0.145, 0.205, 1.0), shadow_tint=(0.48, 0.42, 0.64),
        spec_color=(0.76, 0.72, 0.90), rim_color=(1.0, 0.66, 0.58),
        roughness=0.54, rim_strength=0.60, normal_strength=0.34,
        outline_weight=0.56, outline_color=(0.06, 0.04, 0.09), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="puff_sleeve", shader_type=2, normal_img=cloth_norm,
        base_color=(0.175, 0.162, 0.225, 1.0), shadow_tint=(0.48, 0.42, 0.64),
        spec_color=(0.70, 0.66, 0.84), rim_color=(1.0, 0.68, 0.60),
        roughness=0.66, rim_strength=0.62, normal_strength=0.22,
        outline_weight=0.56, outline_color=(0.06, 0.04, 0.09), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="crimson_silk", shader_type=2, normal_img=cloth_norm,
        base_color=(0.80, 0.11, 0.18, 1.0), shadow_tint=(0.54, 0.22, 0.38),
        spec_color=(1.0, 0.84, 0.82), rim_color=(1.0, 0.72, 0.54),
        roughness=0.28, rim_strength=0.56, normal_strength=0.48,
        outline_weight=0.54, outline_color=(0.24, 0.04, 0.08), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="crimson_bow", shader_type=2, normal_img=cloth_norm,
        base_color=(0.58, 0.055, 0.12, 1.0), shadow_tint=(0.50, 0.18, 0.36),
        spec_color=(1.0, 0.80, 0.78), rim_color=(1.0, 0.66, 0.50),
        roughness=0.26, rim_strength=0.42, normal_strength=0.62,
        outline_weight=0.54, outline_color=(0.20, 0.03, 0.07), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="crimson_train", shader_type=2, albedo_img=make_tattered_crimson_train_texture(), normal_img=cloth_norm,
        shadow_tint=(0.54, 0.22, 0.38), spec_color=(1.0, 0.84, 0.82),
        rim_color=(1.0, 0.72, 0.54), roughness=0.28, rim_strength=0.56, normal_strength=0.54,
        outline_weight=0.54, outline_color=(0.24, 0.04, 0.08), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="patent_leather", shader_type=3, normal_img=pat_norm,
        base_color=(0.145, 0.135, 0.198, 1.0), shadow_tint=(0.46, 0.40, 0.64),
        spec_color=(0.98, 0.96, 1.0), rim_color=(1.0, 0.68, 0.64),
        roughness=0.10, rim_strength=0.72, normal_strength=0.30,
        outline_weight=0.58, outline_color=(0.05, 0.04, 0.08), mat_group=7,
    ))
    scythe_alb, scythe_norm = make_blade_texture("scythe")
    ch.add_material(e3d.MaterialSpec(
        name="scythe_shaft", shader_type=4, normal_img=cloth_norm,
        base_color=(0.19, 0.18, 0.25, 1.0), shadow_tint=(0.44, 0.38, 0.60),
        spec_color=(0.92, 0.90, 1.0), rim_color=(1.0, 0.68, 0.52),
        roughness=0.22, metallic=0.68, rim_strength=0.58, normal_strength=0.30,
        outline_weight=0.58, outline_color=(0.06, 0.04, 0.09), mat_group=8,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="scythe_blade", shader_type=4, albedo_img=scythe_alb, normal_img=scythe_norm,
        shadow_tint=(0.52, 0.50, 0.68), spec_color=(1.0, 0.98, 1.0),
        rim_color=(1.0, 0.76, 0.60), roughness=0.11, metallic=0.92, rim_strength=0.68,
        normal_strength=0.75, outline_weight=0.60, outline_color=(0.06, 0.05, 0.10), mat_group=8,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="antique_gold", shader_type=4, normal_img=scythe_norm,
        base_color=(0.90, 0.70, 0.28, 1.0), shadow_tint=(0.56, 0.36, 0.24),
        spec_color=(1.0, 0.96, 0.80), rim_color=(1.0, 0.86, 0.54),
        roughness=0.16, metallic=0.94, rim_strength=0.62, normal_strength=0.32,
        outline_weight=0.56, outline_color=(0.24, 0.14, 0.04), mat_group=8,
    ))

    # 1. Unified Watertight Catmull-Clark SubD Body WITH real 3D Vertex Displacement Maps!
    baek_disp = {"crimson_corset": (corset_disp, 0.0046), "patent_leather": (pat_disp, 0.0028)}
    for p in mesh_subd.build_unified_anime_body(skel, style="baek", subdiv_levels=2, disp_maps=baek_disp):
        ch.add_part(p)

    # 2. Exact face-stylization-template.png Head + Sculpted Ears + Lush Scaled Hair
    for p in build_pixiv_head_v5(skel, "face", "skin", mat_earring="crimson_silk"):
        ch.add_part(p)
    for p in _scale_hair_parts_for_head(build_baek_hair_v5(skel)):
        ch.add_part(p)

    # 3. Bustier Straps, Choker & Sculpted Right Victorian Puff Sleeve (fitted cleanly to v6 torso/neck/arm!)
    b_ch = skel.name_to_idx["chest"]
    for side in (-1.0, 1.0):
        sp_v, sp_u, sp_t = e3d.build_ribbon_strand(
            [(side * 0.090, 1.248, 0.106), (side * 0.094, 1.298, 0.092),
             (side * 0.096, 1.340, 0.054), (side * 0.094, 1.352, -0.006), (side * 0.090, 1.265, -0.084)],
            [0.0068, 0.0068, 0.0068, 0.0068, 0.0068], normal_dir=(0, 0.4, 0.9), n_cross=4,
        )
        spbi, spbw = _single_weights(len(sp_v), b_ch)
        ch.add_part(e3d.MeshPart(f"bustier_strap_{int(side)}", sp_v, sp_u, sp_t, "black_velvet", spbi, spbw))

    b_nk = skel.name_to_idx["neck"]
    chk_v, chk_u, chk_t = e3d.build_lofted_tube([
        (np.array([0.0, 1.389, -0.012], np.float32), 0.0358, 0.0370, 0.0, 0.0),
        (np.array([0.0, 1.409, -0.012], np.float32), 0.0352, 0.0365, 1.0, 0.0),
    ], n_seg=28)
    cbi, cbw = _single_weights(len(chk_v), b_nk)
    ch.add_part(e3d.MeshPart("choker", chk_v, chk_u, chk_t, "patent_leather", cbi, cbw))
    st_v, st_u, st_t = e3d.build_uv_sphere((0.0, 1.400, 0.026), 0.0048, 0.0048, 0.0042, 10, 8)
    sbi, sbw = _single_weights(len(st_v), b_nk)
    ch.add_part(e3d.MeshPart("choker_stud", st_v, st_u, st_t, "antique_gold", sbi, sbw))

    ch.add_part(_build_baek_puff_sleeve(skel))
    for p in _build_sculpted_ribbon_bow(
        skel, "sleeve_bow_r", (-0.228, 1.158, 0.044), "upper_arm_r", "crimson_bow",
        scale=1.02, facing=(-0.45, 0.0, 0.89), tail_len=0.074,
    ):
        ch.add_part(p)

    # 4. Softly Draped Asymmetric Black Skirt (full KoF 13 silhouette volume fitted over v6 hips!)
    b_pel = skel.name_to_idx["pelvis"]
    b_sf, b_sb = skel.name_to_idx["skirt_f"], skel.name_to_idx["skirt_b"]
    b_thr, b_thl = skel.name_to_idx["thigh_r"], skel.name_to_idx["thigh_l"]
    b_cl1, b_cl2 = skel.name_to_idx["cloth_l1"], skel.name_to_idx["cloth_l2"]

    # Garment Kit v1: body-hugging waist, belt hides the seam, double-layer rolled hem, godet folds with real AO
    ch.add_part(gk.build_waist_belt(skel, "baek", "waist_belt", "puff_sleeve", 0.936, 0.984))
    ch.add_part(gk.build_lined_skirt(
        skel, "baek", "baek_skirt", "black_velvet",
        y_top=0.962,
        hem_y=lambda th: 0.690 + 0.068 * np.maximum(0.0, np.sin(th)) ** 1.1 - 0.030 * np.maximum(0.0, -np.sin(th)) + 0.007 * np.cos(th * 9.0 + 0.6),
        flare=0.088, margin=0.004,
        fold=lambda u, th: 0.70 * np.cos(th * 7.0 + 0.4) + 0.30 * np.cos(th * 13.0 + 1.1),
        fold_amp=(0.003, 0.026), n_rows=22, n_cols=112,
        contact_y=0.940, contact_span=0.060, ao_valley=0.34,
    ))
    belt_ring_v, belt_ring_u, belt_ring_t = e3d.build_uv_sphere((0.0, 0.0, 0.0), 0.017, 0.017, 0.007, 20, 12)
    belt_ring_v = belt_ring_v + np.array([-0.040, 0.960, 0.110], np.float32)
    rbi, rbw = _single_weights(len(belt_ring_v), b_pel)
    ch.add_part(e3d.MeshPart("belt_buckle", belt_ring_v, belt_ring_u, belt_ring_t, "antique_gold", rbi, rbw))

    # 5. Tattered crimson satin train as 11 geometric shard panels in two staggered layers (concept/1.png)
    shards = []
    angs = [20, 36, 50, 64, 78, 90, 102, 116, 130, 144, 160]
    ends = [0.40, 0.31, 0.25, 0.20, 0.17, 0.15, 0.17, 0.21, 0.26, 0.33, 0.41]
    for i, (a_, e_) in enumerate(zip(angs, ends)):
        shards.append(dict(ang=a_, w=16.0 + (i % 3) * 2.0, y_end=e_, off=0.026 + 0.016 * (i % 2),
                           flare=0.105 + 0.025 * (i % 2), curl=0.018 + 0.010 * ((i + 1) % 3), ripple=0.010 + 0.004 * (i % 3),
                           ragged=0.040 + 0.012 * (i % 3), seed=0.9 * i, sway=math.radians(((i * 37) % 11 - 5) * 0.9)))
    for p in gk.build_shard_train(skel, "baek", "crimson_train", "crimson_train", shards, y_top=0.952):
        ch.add_part(p)

    for p in _build_sculpted_ribbon_bow(
        skel, "hip_bow", (0.184, 0.900, 0.056), "pelvis", "crimson_bow",
        scale=1.48, facing=(0.76, 0.08, 0.64), tail_len=0.165, sim_role="cloth_tail",
    ):
        ch.add_part(p)

    # Boot cuff bows & garter straps (fitted cleanly to fuller v6 thighs!)
    for side in (-1.0, 1.0):
        sname = "r" if side < 0 else "l"
        b_th = skel.name_to_idx[f"thigh_{sname}"]
        for p in _build_sculpted_ribbon_bow(
            skel, f"boot_bow_{sname}", (side * 0.092, 0.638, 0.084), f"thigh_{sname}", "crimson_bow",
            scale=0.94, facing=(side * 0.14, 0.05, 0.98), tail_len=0.072,
        ):
            ch.add_part(p)
        gs_v, gs_u, gs_t = e3d.build_ribbon_strand(
            [(side * 0.092, 0.642, 0.082), (side * 0.090, 0.720, 0.090), (side * 0.086, 0.795, 0.092)],
            [0.0082, 0.0082, 0.0082], normal_dir=(0, 0, 1), n_cross=4,
        )
        gsbi, gsbw = _single_weights(len(gs_v), b_th)
        ch.add_part(e3d.MeshPart(f"garter_strap_{sname}", gs_v, gs_u, gs_t, "patent_leather", gsbi, gsbw))

    # 6. Ornate Temple-Bell Scythe
    for p in _build_ornate_scythe(-0.28, 0.81, 0.05, skel):
        ch.add_part(p)

    return ch


# ============================================================================
# 7. CHARACTER 2: YOON SEOL-RIN (Obsidian Glaive Arbiter — concept/2.jpg)
# ============================================================================

def build_yoon_seolrin_v5() -> e3d.RiggedCharacter3D:
    from char_models import create_humanoid_skeleton
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("yoon_seolrin", "Yoon Seol-rin", skel)

    skin_rgb = (252, 234, 226)

    face_norm = make_face_normal_map(512)
    for expr in EXPRESSIONS:
        albedo_f, ilm_f = paint_sai_pixiv_face(
            skin=skin_rgb,
            iris_dark=(74, 34, 8),
            iris_main=(232, 154, 28),
            iris_glow=(255, 240, 142),
            brow_rgb=(24, 18, 32),
            lip_rgb=(210, 104, 114),
            lash_rgb=(20, 14, 26),
            blush_rgb=(244, 136, 144),
            eye_style="yoon",
            expression=expr,
            size=1024,
        )
        mname = "face" if expr == "neutral" else f"face_{expr}"
        ch.add_material(e3d.MaterialSpec(
            name=mname, shader_type=7, albedo_img=albedo_f, normal_img=face_norm, spec_img=ilm_f,
            shadow_tint=(0.89, 0.76, 0.81), spec_color=(1.0, 0.98, 0.96),
            rim_color=(0.84, 0.91, 1.0), roughness=0.46, rim_strength=0.30,
            normal_strength=0.22, outline_weight=0.36, outline_color=(0.34, 0.18, 0.24), mat_group=1,
        ))

    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.87, 0.74, 0.79), spec_color=(1.0, 0.98, 0.96),
        rim_color=(0.84, 0.91, 1.0), roughness=0.46, rim_strength=0.36,
        normal_strength=0.0, outline_weight=0.42, outline_color=(0.34, 0.18, 0.24), mat_group=1,
    ))

    hj_alb, hj_spec, hj_norm = make_sai_hair_texture((34, 36, 58), (114, 134, 192), (14, 14, 28), tip_rgb=(66, 74, 114), seed=29)
    ch.add_material(e3d.MaterialSpec(
        name="hair_jet", shader_type=1, albedo_img=hj_alb, normal_img=hj_norm, spec_img=hj_spec,
        shadow_tint=(0.50, 0.48, 0.74), spec_color=(0.90, 0.95, 1.0),
        rim_color=(0.64, 0.78, 1.0), roughness=0.22, rim_strength=0.48,
        normal_strength=0.42, outline_weight=0.52, outline_color=(0.06, 0.06, 0.12), mat_group=2,
    ))

    blazer_alb, blazer_norm, blazer_disp = make_yoon_blazer_texture()
    pat_norm, _ = make_patent_leather_maps(512, 512)
    ch.add_material(e3d.MaterialSpec(
        name="gothic_blazer", shader_type=2, albedo_img=blazer_alb, normal_img=blazer_norm,
        shadow_tint=(0.50, 0.48, 0.70), spec_color=(0.84, 0.88, 1.0),
        rim_color=(0.82, 0.90, 1.0), roughness=0.54, rim_strength=0.58,
        normal_strength=0.38, outline_weight=0.56, outline_color=(0.06, 0.06, 0.12), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="blazer_sleeve", shader_type=2, normal_img=blazer_norm,
        base_color=(0.195, 0.205, 0.265, 1.0), shadow_tint=(0.50, 0.48, 0.70),
        spec_color=(0.84, 0.88, 1.0), rim_color=(0.82, 0.90, 1.0),
        roughness=0.48, rim_strength=0.58, normal_strength=0.34,
        outline_weight=0.56, outline_color=(0.06, 0.06, 0.12), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="silk_tie", shader_type=2,
        base_color=(0.115, 0.120, 0.175, 1.0), shadow_tint=(0.44, 0.42, 0.66),
        spec_color=(0.90, 0.92, 1.0), rim_color=(0.80, 0.88, 1.0),
        roughness=0.26, rim_strength=0.52, normal_strength=0.0,
        outline_weight=0.52, outline_color=(0.04, 0.04, 0.08), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="white_collar", shader_type=2,
        base_color=(0.92, 0.93, 0.97, 1.0), shadow_tint=(0.74, 0.76, 0.88),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.90, 0.94, 1.0),
        roughness=0.58, rim_strength=0.26, normal_strength=0.0,
        outline_weight=0.56, outline_color=(0.14, 0.15, 0.24), mat_group=4,
    ))
    skirt_alb, skirt_norm = make_pleated_skirt_texture()
    ch.add_material(e3d.MaterialSpec(
        name="pleated_skirt", shader_type=2, albedo_img=skirt_alb, normal_img=skirt_norm,
        shadow_tint=(0.76, 0.72, 0.86), spec_color=(1.0, 0.98, 0.96),
        rim_color=(0.92, 0.96, 1.0), roughness=0.46, rim_strength=0.46,
        normal_strength=0.68, outline_weight=0.50, outline_color=(0.24, 0.20, 0.26), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="sheer_stocking", shader_type=8,
        base_color=(0.18, 0.17, 0.24, 1.0), shadow_tint=(0.48, 0.44, 0.66),
        spec_color=(0.92, 0.92, 1.0), rim_color=(0.84, 0.92, 1.0),
        roughness=0.26, rim_strength=0.60, normal_strength=0.0,
        outline_weight=0.50, outline_color=(0.06, 0.06, 0.10), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="stocking_band", shader_type=2,
        base_color=(0.13, 0.13, 0.19, 1.0), shadow_tint=(0.44, 0.42, 0.62),
        spec_color=(0.82, 0.84, 0.96), rim_color=(0.80, 0.88, 1.0),
        roughness=0.34, rim_strength=0.52, normal_strength=0.0,
        outline_weight=0.50, outline_color=(0.05, 0.05, 0.09), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="leather_loafer", shader_type=3, normal_img=pat_norm,
        base_color=(0.14, 0.14, 0.21, 1.0), shadow_tint=(0.46, 0.44, 0.64),
        spec_color=(0.98, 0.98, 1.0), rim_color=(0.86, 0.94, 1.0),
        roughness=0.12, rim_strength=0.68, normal_strength=0.42,
        outline_weight=0.56, outline_color=(0.05, 0.05, 0.09), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="crimson_tassel", shader_type=2,
        base_color=(0.80, 0.11, 0.18, 1.0), shadow_tint=(0.52, 0.20, 0.36),
        spec_color=(1.0, 0.82, 0.82), rim_color=(1.0, 0.72, 0.56),
        roughness=0.32, rim_strength=0.54, normal_strength=0.0,
        outline_weight=0.54, outline_color=(0.24, 0.05, 0.08), mat_group=8,
    ))
    nag_alb, nag_norm = make_blade_texture("naginata")
    ch.add_material(e3d.MaterialSpec(
        name="naginata_shaft", shader_type=4, normal_img=blazer_norm,
        base_color=(0.20, 0.20, 0.28, 1.0), shadow_tint=(0.46, 0.44, 0.64),
        spec_color=(0.90, 0.94, 1.0), rim_color=(0.82, 0.92, 1.0),
        roughness=0.22, metallic=0.68, rim_strength=0.56, normal_strength=0.26,
        outline_weight=0.58, outline_color=(0.06, 0.06, 0.10), mat_group=9,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="naginata_blade", shader_type=4, albedo_img=nag_alb, normal_img=nag_norm,
        shadow_tint=(0.54, 0.58, 0.78), spec_color=(1.0, 1.0, 1.0),
        rim_color=(0.88, 0.96, 1.0), roughness=0.10, metallic=0.94, rim_strength=0.68,
        normal_strength=0.72, outline_weight=0.60, outline_color=(0.08, 0.09, 0.14), mat_group=9,
    ))

    # 1. Unified Watertight Catmull-Clark SubD Body WITH real 3D Vertex Displacement Maps!
    yoon_disp = {"gothic_blazer": (blazer_disp, 0.0032)}
    for p in mesh_subd.build_unified_anime_body(skel, style="yoon", subdiv_levels=2, disp_maps=yoon_disp):
        ch.add_part(p)

    # 2. Exact face-stylization-template.png Head + Sculpted Ears + Lush Scaled Silky Hime-Cut Hair
    for p in build_pixiv_head_v5(skel, "face", "skin"):
        ch.add_part(p)
    for p in _scale_hair_parts_for_head(build_yoon_hair_v5(skel)):
        ch.add_part(p)

    # 3. Precision Zero-Z-Fight 3D Collar, White Shirt V-Placket, Peak Lapels & Silk Tie
    for p in _build_yoon_collar_lapels_tie_v5(skel):
        ch.add_part(p)

    # 4. High-Poly 20-Pleat Crisp Ivory Knife-Pleated Skirt fitted cleanly to v6 hips (2.jpg)
    b_pel = skel.name_to_idx["pelvis"]
    b_sf, b_sb = skel.name_to_idx["skirt_f"], skel.name_to_idx["skirt_b"]
    b_thr, b_thl = skel.name_to_idx["thigh_r"], skel.name_to_idx["thigh_l"]
    # Garment Kit v1: 20 real knife pleats (metres, not percent), tucked under the blazer hem with a contact shadow,
    # rolled double-layer hem with lining, pleat valleys carry AO so the cel bands read every fold.
    def _knife_pleat(u, th, n=20):
        ph = (u * n) % 1.0
        return 2.0 * np.where(ph < 0.78, ph / 0.78, (1.0 - ph) / 0.22) - 1.0
    ch.add_part(gk.build_lined_skirt(
        skel, "yoon", "pleated_skirt", "pleated_skirt",
        y_top=0.905,
        hem_y=lambda th: 0.672 - 0.005 * (_knife_pleat(th / (2 * math.pi) + 0.5, th) * 0.5 + 0.5),
        flare=0.086, margin=-0.014, flare_pow=0.85,
        fold=_knife_pleat, fold_amp=(0.002, 0.036), n_rows=24, n_cols=160, amp_pow=2.0,
        contact_y=0.846, contact_span=0.070, ao_valley=0.34,
    ))

    # 5. Sculpted Tailored Charcoal Swallowtail Coattails (2.jpg!)
    b_cl1, b_cl2 = skel.name_to_idx["cloth_l1"], skel.name_to_idx["cloth_l2"]
    b_cr1, b_cr2 = skel.name_to_idx["cloth_r1"], skel.name_to_idx["cloth_r2"]
    for side, b1, b2 in ((-1.0, b_cr1, b_cr2), (1.0, b_cl1, b_cl2)):
        nr_c, nc_c = 18, 16
        cgp = np.zeros((nr_c, nc_c, 3), dtype=np.float32)
        cgu = np.zeros((nr_c, nc_c, 2), dtype=np.float32)
        for ri in range(nr_c):
            t = ri / float(nr_c - 1)
            for ci in range(nc_c):
                u = ci / float(nc_c - 1)
                # Pointed gothic swallowtail hem sweeping gracefully down behind calves (2.jpg)
                y_end = 0.54 - 0.12 * (u ** 0.75) + 0.06 * ((u - 0.58) ** 2)
                y = 0.896 * (1.0 - t) + y_end * t
                ang = math.radians(10.0 + 78.0 * u)
                sa, ca = math.sin(ang), math.cos(ang)
                tip_taper = 1.0 - 0.24 * (t ** 1.55) * abs(u - 0.54)
                rx = (0.172 + 0.082 * (t ** 0.92)) * tip_taper
                rz = (0.138 + 0.095 * (t ** 0.92)) * tip_taper
                rip = 1.0 + 0.060 * (t ** 1.3) * math.cos(u * 3.4 * math.pi + (0.8 if side > 0 else 0.0))
                cgp[ri, ci] = [side * ca * rx * rip, y, -0.014 - sa * rz * rip]
                cgu[ri, ci] = [u, t]
        cv, cu, ct = _build_grid_mesh(cgp, cgu, cap_bottom=False, cap_top=False, flip_winding=(side < 0))
        cbi, cbw = _chain_weights_by_param(cv[:, 1], [(0.44, b2), (0.68, b1), (0.89, b_pel)])
        ch.add_part(e3d.MeshPart(f"coattail_{int(side)}", cv, cu, ct, "blazer_sleeve", cbi, cbw,
                                 ao=_compute_ao_gradient(cv, 0.42, 0.90, 0.86, 1.0),
                                 sim_role="cloth_tail", sim_grid_shape=(nr_c, nc_c)))

    # 6. Seol-woldo Frost-Moon Steel Naginata (2.jpg)
    wx, wy, wz = -0.28, 0.81, 0.05
    b_wr, b_wt = skel.name_to_idx["weapon_root"], skel.name_to_idx["weapon_tassel"]
    sh_v, sh_u, sh_t = e3d.build_lofted_tube([
        (np.array([wx, wy - 0.76, wz], np.float32), 0.0130, 0.0130, 0.0, 0.0),
        (np.array([wx, wy + 0.00, wz], np.float32), 0.0142, 0.0142, 0.5, 0.0),
        (np.array([wx, wy + 0.78, wz], np.float32), 0.0162, 0.0162, 1.0, 0.0),
    ], n_seg=16)
    sbi, sbw = _single_weights(len(sh_v), b_wr)
    ch.add_part(e3d.MeshPart("naginata_shaft", sh_v, sh_u, sh_t, "naginata_shaft", sbi, sbw))

    for cy, rx_, ry_ in [(wy - 0.77, 0.019, 0.022), (wy + 0.75, 0.024, 0.018), (wy + 0.81, 0.020, 0.024)]:
        cv, cu, ct = e3d.build_uv_sphere((wx, cy, wz), rx_, ry_, rx_, 16, 10)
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
            [0.011, 0.018, 0.005], normal_dir=(0, 0, 1), n_cross=5,
        )
        tbi, tbw = _single_weights(len(tv), b_wt)
        ch.add_part(e3d.MeshPart(f"naginata_tassel_{ti}", tv, tu, ttr, "crimson_tassel", tbi, tbw))

    return ch
