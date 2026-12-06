"""
Immortal Blades Tournament — Character Model Refinement Pass (v2).

  * Anime head re-sculpt: planar-projected face UVs, tapered V-jaw with a pointed chin, small nose bump,
    anime ears (follows concept/face-stylization-template.png: large almond eyes, flat face plane,
    small pointed nose, small mouth, narrow pointed chin in profile).
  * Face texture painter: big layered anime eyes (thick tapered upper lash line + flick, double lid crease,
    multi-ring gradient iris, twin catch-lights, lid shadow), thin angular brows, tiny nose, small mouth,
    blush with hatch lines, bang-shadow on forehead; one texture per expression.
  * Volumetric hair builder: tapered clumped locks that follow the skull (bangs, side locks, back mass).
"""
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))
import engine3d as e3d

_orig_ellipse = ImageDraw.ImageDraw.ellipse


def _safe_ellipse(self, xy, *a, **k):
    x0, y0, x1, y1 = xy
    return _orig_ellipse(self, [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], *a, **k)


ImageDraw.ImageDraw.ellipse = _safe_ellipse

# ---------------------------------------------------------------- face-space mapping
UW = 0.27          # metres covered by the face texture horizontally
YC = 1.555         # world Y at texture vertical centre
FACE_TEX = 1024
SS = 2             # paint supersampling


def _P(x, y, W):
    return ((0.5 + x / UW) * W, (0.5 - (y - YC) / UW) * W)


EXPRESSIONS = {
    #            open  lid   brow_tilt brow_lift mouth      eyes
    "neutral": (1.00, 0.00, 0.000, 0.000, "line", "open"),
    "attack": (0.86, 0.10, -0.011, -0.002, "shout", "open"),
    "hurt": (0.0, 0.0, 0.012, 0.004, "grimace", "wince"),
    "victory": (0.74, 0.22, -0.004, 0.004, "smirk", "open"),
    "smirk": (0.84, 0.16, -0.003, 0.003, "smirk", "open"),
    "fierce": (0.90, 0.10, -0.012, -0.002, "grin", "open"),
    "blink": (0.0, 0.0, 0.0, 0.0, "line", "blink"),
}


def paint_face_v2(skin, iris_main, iris_hi, iris_dark, brow_rgb, lip_rgb, lash_rgb=(26, 12, 20),
                  expression="neutral", blush=(244, 120, 128)) -> Image.Image:
    open_f, lid, brow_tilt, brow_lift, mouth_kind, eye_kind = EXPRESSIONS[expression]
    W = FACE_TEX * SS
    px_w = W / UW  # pixels per metre
    base = Image.new("RGBA", (W, W), (*skin, 255))

    # soft face modelling: forehead shadow under bangs + chin shade
    shade = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shade)
    sh_col = (int(skin[0] * 0.78), int(skin[1] * 0.62), int(skin[2] * 0.66), 150)
    x0, y0 = _P(-0.14, 1.700, W)
    x1, y1 = _P(0.14, 1.612, W)
    sd.rectangle([x0, y0, x1, y1], fill=sh_col)
    for k in range(-6, 7):
        bx, by = _P(k * 0.0125, 1.612, W)
        sd.polygon([(bx - 0.006 * px_w, by), (bx + 0.006 * px_w, by),
                    (bx, by + (0.012 + 0.006 * ((k * 7) % 3)) * px_w)], fill=sh_col)
    shade = shade.filter(ImageFilter.GaussianBlur(radius=0.0045 * px_w))
    img = Image.alpha_composite(base, shade)

    # blush with diagonal hatching (template: pink cheeks with fine hatch strokes)
    bl = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bl)
    for s in (-1, 1):
        bx, by = _P(s * 0.052, 1.520, W)
        rx, ry = 0.024 * px_w, 0.0125 * px_w
        a = 120 if expression in ("hurt", "victory", "smirk") else 92
        bd.ellipse([bx - rx, by - ry, bx + rx, by + ry], fill=(*blush, a))
    bl = bl.filter(ImageFilter.GaussianBlur(radius=0.006 * px_w))
    img = Image.alpha_composite(img, bl)
    hl = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hl)
    for s in (-1, 1):
        for k in range(7):
            hx, hy = _P(s * (0.040 + 0.0055 * k), 1.524, W)
            hd.line([(hx - 0.004 * px_w, hy + 0.0045 * px_w), (hx + 0.004 * px_w, hy - 0.0045 * px_w)],
                    fill=(222, 84, 104, 120), width=max(2, int(0.0009 * px_w)))
    img = Image.alpha_composite(img, hl)

    ov = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    xi, xo, yc = 0.0150, 0.0705, 1.565
    ts = np.linspace(0.0, 1.0, 48)

    for s in (-1, 1):
        xs = s * (xi + ts * (xo - xi))
        tilt = 0.0040 + (-brow_tilt * 0.25)
        base_y = yc - 0.0025 + tilt * ts
        H_up = 0.0245 * open_f
        up = base_y + H_up * np.sin(np.pi * ts ** 0.78) ** 0.85
        lo = base_y - 0.0095 * max(open_f, 0.0) * np.sin(np.pi * ts) ** 1.0
        up_pts = [_P(x, y, W) for x, y in zip(xs, up)]
        lo_pts = [_P(x, y, W) for x, y in zip(xs, lo)]

        if eye_kind == "open":
            eye_mask = Image.new("L", (W, W), 0)
            ImageDraw.Draw(eye_mask).polygon(up_pts + lo_pts[::-1], fill=255)
            patch = Image.new("RGBA", (W, W), (0, 0, 0, 0))
            pd = ImageDraw.Draw(patch)
            pd.polygon(up_pts + lo_pts[::-1], fill=(250, 246, 250, 255))
            sh_pts = up_pts + [(p[0], p[1] + 0.0085 * px_w) for p in up_pts[::-1]]
            pd.polygon(sh_pts, fill=(196, 184, 214, 170))
            icx = s * (xi + 0.52 * (xo - xi))
            icy = yc + 0.0030 * open_f - 0.0006
            irx, iry = 0.0158, 0.0205 * (0.55 + 0.45 * open_f)
            iry = max(iry, 0.0125)
            cxp, cyp = _P(icx, icy, W)
            rxp, ryp = irx * px_w, iry * px_w
            ir_mask = Image.new("L", (W, W), 0)
            ImageDraw.Draw(ir_mask).ellipse([cxp - rxp, cyp - ryp, cxp + rxp, cyp + ryp], fill=255)
            top, bot = int(cyp - ryp), int(cyp + ryp)
            t = np.clip((np.arange(W) - top) / max(1, bot - top), 0, 1)[:, None]
            c_dark = np.array(iris_dark, np.float32)
            c_main = np.array(iris_main, np.float32)
            c_hi = np.array(iris_hi, np.float32)
            col = np.where(t < 0.55, c_dark + (c_main - c_dark) * (t / 0.55), c_main + (c_hi - c_main) * ((t - 0.55) / 0.45))
            grad = np.repeat(col[:, None, :], W, axis=1).astype(np.uint8)
            gim = Image.fromarray(grad, "RGB").convert("RGBA")
            patch.paste(gim, (0, 0), ir_mask)
            pd = ImageDraw.Draw(patch)
            pd.ellipse([cxp - rxp, cyp - ryp, cxp + rxp, cyp + ryp], outline=(*iris_dark, 255), width=int(0.0016 * px_w))
            for k in range(26):
                a = k / 26.0 * 2 * math.pi
                r0, r1 = 0.34, 0.92
                pd.line([(cxp + math.cos(a) * rxp * r0, cyp + math.sin(a) * ryp * r0 * 0.9 + ryp * 0.08),
                         (cxp + math.cos(a) * rxp * r1, cyp + math.sin(a) * ryp * r1)],
                        fill=(*iris_hi, 70) if math.sin(a) > -0.2 else (*iris_dark, 90), width=max(1, int(0.0004 * px_w)))
            pr = (0.36 if expression != "attack" else 0.28)
            pd.ellipse([cxp - rxp * pr, cyp - ryp * 0.50 + ryp * 0.06, cxp + rxp * pr, cyp + ryp * 0.50 + ryp * 0.06], fill=(12, 6, 12, 255))
            pd.pieslice([cxp - rxp * 0.8, cyp - ryp * 0.35, cxp + rxp * 0.8, cyp + ryp * 0.92], 20, 160, fill=(*iris_hi, 150))
            pd.polygon(up_pts + [(p[0], p[1] + 0.0060 * px_w) for p in up_pts[::-1]], fill=(20, 8, 16, 150))
            hx_, hy_ = cxp - s * rxp * 0.32, cyp - ryp * 0.38
            pd.ellipse([hx_ - rxp * 0.34, hy_ - ryp * 0.30, hx_ + rxp * 0.34, hy_ + ryp * 0.30], fill=(255, 255, 255, 255))
            pd.ellipse([cxp + s * rxp * 0.30, cyp + ryp * 0.38, cxp + s * rxp * 0.56, cyp + ryp * 0.62], fill=(255, 255, 255, 235))
            pd.ellipse([cxp - s * rxp * 0.55, cyp + ryp * 0.20, cxp - s * rxp * 0.42, cyp + ryp * 0.32], fill=(255, 255, 255, 170))
            ov.paste(patch, (0, 0), eye_mask)

            thick = np.interp(ts, [0, 0.25, 0.6, 1.0], [0.0016, 0.0042, 0.0058, 0.0030]) * (1.0 + lid * 1.8)
            outer_pts = [_P(x, y + th, W) for x, y, th in zip(xs, up, thick)]
            fl_x, fl_y = s * (xo + 0.0105), up[-1] + 0.0055 + max(0.0, -brow_tilt) * 0.2
            d.polygon(up_pts + [_P(fl_x, fl_y, W)] + outer_pts[::-1], fill=(*lash_rgb, 255))
            d.line([_P(s * (xi - 0.0035), base_y[0] + 0.0005, W), _P(s * xi, base_y[0] + 0.0016, W)], fill=(*lash_rgb, 220), width=int(0.0012 * px_w))
            lw = [_P(x, y, W) for x, y in zip(xs[6:-6], lo[6:-6])]
            d.line(lw, fill=(74, 40, 52, 190), width=max(2, int(0.0010 * px_w)), joint="curve")
            d.line([_P(s * (xo - 0.0090), lo[-8], W), _P(s * (xo + 0.0030), lo[-4] - 0.0018, W)], fill=(*lash_rgb, 200), width=int(0.0009 * px_w))
            cr = [_P(x, y + 0.0070 + 0.0020 * math.sin(math.pi * t_), W) for x, y, t_ in zip(xs[8:-4], up[8:-4], ts[8:-4])]
            d.line(cr, fill=(128, 78, 78, 175), width=max(2, int(0.0009 * px_w)), joint="curve")
        else:
            if eye_kind == "blink":
                cl = base_y - 0.0030 * np.sin(np.pi * ts)
                pts = [_P(x, y, W) for x, y in zip(xs, cl)]
                d.line(pts, fill=(*lash_rgb, 255), width=int(0.0042 * px_w), joint="curve")
                d.line([_P(s * xo, cl[-1], W), _P(s * (xo + 0.010), cl[-1] + 0.004, W)], fill=(*lash_rgb, 255), width=int(0.0034 * px_w))
            else:
                a = _P(s * (xo + 0.004), yc + 0.014, W)
                b = _P(s * (xi + 0.030), yc - 0.001, W)
                c = _P(s * (xo + 0.004), yc - 0.014, W)
                d.line([a, b, c], fill=(*lash_rgb, 255), width=int(0.0048 * px_w), joint="curve")
                tx, ty = _P(s * (xi + 0.028), yc - 0.016, W)
                d.ellipse([tx - 0.004 * px_w, ty, tx + 0.004 * px_w, ty + 0.012 * px_w], fill=(190, 226, 250, 200))

        # eyebrow: thin, tapered, slightly angular (template)
        bxs = s * np.linspace(0.010, 0.078, 22)
        tb = np.linspace(0, 1, 22)
        by_base = yc + 0.0300 + brow_lift
        byv = by_base + brow_tilt * (1 - tb) + 0.0075 * np.sin(np.pi * tb ** 0.9) - 0.006 * tb ** 2
        wid = np.interp(tb, [0, 0.3, 0.8, 1.0], [0.0030, 0.0036, 0.0026, 0.0006])
        top_pts = [_P(x, y + w / 2, W) for x, y, w in zip(bxs, byv, wid)]
        bot_pts = [_P(x, y - w / 2, W) for x, y, w in zip(bxs, byv, wid)]
        d.polygon(top_pts + bot_pts[::-1], fill=(*brow_rgb, 235))

    # nose: tiny nostril hook + tip highlight
    nx, ny = _P(0.003, 1.5355, W)
    d.arc([nx - 0.0055 * px_w, ny - 0.0045 * px_w, nx + 0.0055 * px_w, ny + 0.0045 * px_w], 20, 200, fill=(176, 112, 108, 210), width=int(0.0010 * px_w))
    d.line([_P(-0.0012, 1.5445, W), _P(0.0030, 1.5365, W)], fill=(206, 150, 140, 150), width=int(0.0008 * px_w))
    d.ellipse([nx - 0.0012 * px_w, ny - 0.0125 * px_w, nx + 0.0012 * px_w, ny - 0.0090 * px_w], fill=(255, 255, 255, 140))

    # mouth
    mx, my = 0.0, 1.4975
    lipc = lip_rgb
    dark = (110, 40, 52)

    def Pm(dx, dy):
        return _P(mx + dx, my + dy, W)

    if mouth_kind == "line":
        pts = [Pm(t * 0.0145, 0.0018 * math.sin(abs(t) * 1.4) - 0.0006 * (1 - abs(t))) for t in np.linspace(-1, 1, 15)]
        d.line(pts, fill=(150, 68, 80, 255), width=int(0.0011 * px_w), joint="curve")
        a_, b_ = Pm(-0.0075, -0.0042), Pm(0.0075, -0.0075)
        d.ellipse([a_[0], b_[1], b_[0], a_[1]], fill=(*lipc, 150))
    elif mouth_kind == "shout":
        a_, b_ = Pm(-0.0150, 0.0058), Pm(0.0150, -0.0165)
        d.ellipse([a_[0], a_[1], b_[0], b_[1]], fill=(*dark, 255), outline=(60, 18, 30, 255), width=int(0.0012 * px_w))
        a_, b_ = Pm(-0.0095, -0.0075), Pm(0.0095, -0.0150)
        d.ellipse([a_[0], a_[1], b_[0], b_[1] + 0.004 * px_w], fill=(224, 100, 112, 255))
        a_, b_ = Pm(-0.0105, 0.0050), Pm(0.0105, 0.0024)
        d.rectangle([a_[0], a_[1], b_[0], b_[1]], fill=(250, 246, 246, 255))
    elif mouth_kind == "grimace":
        pts = [Pm(t * 0.0135, -0.0030 * math.cos(t * 1.57) + 0.0008 * math.sin(t * 9)) for t in np.linspace(-1, 1, 19)]
        d.line(pts, fill=(130, 54, 66, 255), width=int(0.0013 * px_w), joint="curve")
    elif mouth_kind == "grin":
        poly = [Pm(t * 0.0175, 0.0042 * t ** 2) for t in np.linspace(-1, 1, 16)]
        low = [Pm(t * 0.0175, -0.0105 * (1 - t ** 2) + 0.0042 * t ** 2 - 0.0005) for t in np.linspace(1, -1, 16)]
        d.polygon(poly + low, fill=(*dark, 255))
        d.polygon([Pm(t * 0.0165, 0.0040 * t ** 2 - 0.0008) for t in np.linspace(-1, 1, 12)] +
                  [Pm(t * 0.0160, -0.0030 * (1 - t ** 2) + 0.0040 * t ** 2 - 0.0008) for t in np.linspace(1, -1, 12)], fill=(250, 246, 246, 255))
        d.line(poly, fill=(70, 26, 36, 255), width=int(0.0011 * px_w))
    else:  # smirk
        pts = [Pm(t * 0.0165, 0.0050 * (t ** 2) + (0.0020 * t if t > 0 else 0.0)) for t in np.linspace(-1, 1, 17)]
        d.line(pts, fill=(150, 62, 78, 255), width=int(0.0012 * px_w), joint="curve")
        d.line([Pm(0.0165, 0.0070), Pm(0.0200, 0.0102)], fill=(150, 62, 78, 255), width=int(0.0010 * px_w))
        low = [Pm(t * 0.0120, -0.0030 - 0.0045 * (1 - t ** 2) + 0.0020 * t ** 2) for t in np.linspace(1, -1, 12)]
        up2 = [Pm(t * 0.0120, 0.0050 * t ** 2 - 0.0005) for t in np.linspace(-1, 1, 12)]
        d.polygon(up2 + low, fill=(*lipc, 255))
        d.polygon([Pm(t * 0.0100, 0.0050 * t ** 2 - 0.0012) for t in np.linspace(-1, 1, 10)] +
                  [Pm(t * 0.0095, -0.0018 + 0.0030 * t ** 2) for t in np.linspace(1, -1, 10)], fill=(250, 246, 246, 255))
    img = Image.alpha_composite(img, ov)
    return img.resize((FACE_TEX, FACE_TEX), Image.Resampling.LANCZOS)


# ---------------------------------------------------------------- head mesh
_T = [0.0, 0.05, 0.12, 0.22, 0.35, 0.50, 0.65, 0.78]
_HW = [0.011, 0.030, 0.048, 0.068, 0.085, 0.093, 0.0955, 0.0925]
_ZF = [0.060, 0.069, 0.078, 0.084, 0.089, 0.092, 0.092, 0.088]
_ZB = [0.050, 0.060, 0.075, 0.088, 0.098, 0.104, 0.107, 0.104]
Y_CHIN, Y_TOP = 1.424, 1.690


def head_ring(y):
    t = (y - Y_CHIN) / (Y_TOP - Y_CHIN)
    t = min(max(t, 0.0), 1.0)
    if t <= _T[-1]:
        return float(np.interp(t, _T, _HW)), float(np.interp(t, _T, _ZF)), float(np.interp(t, _T, _ZB))
    k = (t - _T[-1]) / (1.0 - _T[-1])
    s = math.sqrt(max(0.0, 1.0 - k ** 2.0))
    return _HW[-1] * s, _ZF[-1] * s, _ZB[-1] * s


def _single(n, bidx):
    bi = np.zeros((n, 4), np.int32)
    bw = np.zeros((n, 4), np.float32)
    bi[:, 0] = bidx
    bw[:, 0] = 1.0
    return bi, bw


def build_head_v2(skel: e3d.Skeleton, mat: str, n_seg=56, n_ring=90):
    verts, uvs, tris = [], [], []
    for r in range(n_ring + 1):
        k = r / n_ring
        y = Y_CHIN + (Y_TOP - Y_CHIN) * k
        hw, zf, zb = head_ring(y)
        for sgm in range(n_seg + 1):
            ph = sgm / n_seg * 2 * math.pi
            c, sn = math.cos(ph), math.sin(ph)
            x = hw * sn
            z = zf * (c ** 0.72) if c >= 0 else zb * c
            if c > 0:
                z += 0.0150 * math.exp(-((x / 0.0085) ** 2) - (((y - 1.5400) / 0.0100) ** 2)) * c
                z += 0.0040 * math.exp(-((x / 0.0160) ** 2) - (((y - 1.4980) / 0.0070) ** 2)) * c
                z += 0.0030 * math.exp(-((abs(x) - 0.052) ** 2) / 0.0006 - ((y - 1.520) / 0.020) ** 2) * c
            verts.append([x, y, z])
            uvs.append([0.03, 0.5] if z < -0.004 else [0.5 + x / UW, 0.5 + (y - YC) / UW])
    stride = n_seg + 1
    for r in range(n_ring):
        for sgm in range(n_seg):
            a = r * stride + sgm
            b = a + 1
            c_ = a + stride
            d_ = c_ + 1
            tris.append([a, c_, b])
            tris.append([b, c_, d_])
    v = np.array(verts, np.float32)
    bi, bw = _single(len(v), skel.name_to_idx["head"])
    ao = np.clip(0.88 + 0.12 * ((v[:, 1] - 1.42) / 0.26), 0.78, 1.0).astype(np.float32)
    parts = [e3d.MeshPart("head_anime", v, np.array(uvs, np.float32), np.array(tris, np.int32), mat, bi, bw, ao=ao)]
    for s in (-1, 1):
        ev, eu, et = e3d.build_uv_sphere((s * 0.0945, 1.548, -0.006), 0.0085, 0.0250, 0.0165, 14, 12)
        ebi, ebw = _single(len(ev), skel.name_to_idx["head"])
        parts.append(e3d.MeshPart(f"ear_{s}", ev, eu, et, "skin", ebi, ebw))
    return parts


def _skin_by_y(pos, chain):
    n = len(pos)
    bi = np.zeros((n, 4), np.int32)
    bw = np.zeros((n, 4), np.float32)
    ys = pos[:, 1]
    chain = sorted(chain)
    for i in range(n):
        y = ys[i]
        if y <= chain[0][0]:
            bi[i, 0], bw[i, 0] = chain[0][1], 1.0
        elif y >= chain[-1][0]:
            bi[i, 0], bw[i, 0] = chain[-1][1], 1.0
        else:
            for k in range(len(chain) - 1):
                y0, b0 = chain[k]
                y1, b1 = chain[k + 1]
                if y0 <= y <= y1:
                    t = (y - y0) / max(1e-6, y1 - y0)
                    t = t * t * (3 - 2 * t)
                    bi[i, 0], bw[i, 0] = b0, 1 - t
                    bi[i, 1], bw[i, 1] = b1, t
                    break
    return bi, bw


# ---------------------------------------------------------------- hair
def _smooth(a, b, x):
    t = min(max((x - a) / (b - a), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def _lock(skel, name, pts, widths, mat, radial=None, thick=0.55, n_cross=6, head_only=False):
    pts = np.array(pts, np.float32)
    if radial is None:
        r = np.array([pts[0][0], 0.0, pts[0][2]], np.float32)
        radial = r / (np.linalg.norm(r) + 1e-6)
    thicknesses = [w * thick for w in widths]
    v, u, t = e3d.build_ribbon_strand([tuple(p) for p in pts], widths, thicknesses, normal_dir=tuple(radial), n_cross=n_cross)
    if head_only:
        bi, bw = _single(len(v), skel.name_to_idx["head"])
    else:
        bi, bw = _skin_by_y(v, [(1.12, skel.name_to_idx["hair_b2"]), (1.36, skel.name_to_idx["hair_b1"]), (1.52, skel.name_to_idx["head"])])
    return e3d.MeshPart(name, v, u, t, mat, bi, bw)


def _cap(skel, mat, side=0):
    """Skull cap with front hairline cut away so the face is never occluded."""
    v, u, t = e3d.build_uv_sphere((0.0, 1.580, 0.0), 0.1100, 0.1250, 0.1080, 44, 30)
    cen = v[t].mean(axis=1)
    keep = []
    for ti, tri in enumerate(t):
        x, y, z = cen[ti]
        if side != 0 and x * side < -0.002:
            continue
        hl = 1.606 - (1.606 - 1.400) * _smooth(0.05, -0.045, z)
        if y > hl and not (z > 0.02 and y < 1.598):
            keep.append(tri)
    bi, bw = _single(len(v), skel.name_to_idx["head"])
    return e3d.MeshPart(f"hair_cap_{side}", v, u, np.array(keep, np.int32), mat, bi, bw)


def build_hair_v2(skel, style: str, mats: Dict[str, str]):
    """style 'hime' (Yoon: razor-straight hime cut) or 'reaper' (Baek: layered wavy asymmetric two-tone)."""
    parts = []
    if style == "hime":
        M = mats["main"]
        parts.append(_cap(skel, M, 0))
        for i, x in enumerate(np.linspace(-0.088, 0.088, 11)):
            zf = 0.106 - 0.012 * (abs(x) / 0.09) ** 2
            end_y = 1.604 + 0.004 * math.sin(i * 1.7)
            pts = [(x * 0.55, 1.678, 0.030), (x * 0.92, 1.650, zf - 0.010), (x, 1.620, zf), (x * 1.01, end_y, zf)]
            parts.append(_lock(skel, f"bang_{i}", pts, [0.0100, 0.0125, 0.0128, 0.0070], M, radial=(x * 2, 0.35, 1.0), head_only=True))
        for s in (-1, 1):
            for j, (dx, dz) in enumerate([(0.101, -0.006), (0.110, -0.016)]):
                pts = [(s * 0.084, 1.650, 0.030), (s * dx, 1.560, dz + 0.016), (s * (dx + 0.010), 1.470, dz + 0.022),
                       (s * (dx + 0.020), 1.360, dz + 0.030), (s * (dx + 0.030), 1.215, dz + 0.026)]
                parts.append(_lock(skel, f"side_{s}_{j}", pts, [0.010, 0.014, 0.015, 0.013, 0.005], M, radial=(s, 0, 0.2)))
        n = 17
        for i in range(n):
            ph = -62 + 124 * i / (n - 1)
            c, sn = math.cos(math.radians(ph)), math.sin(math.radians(ph))
            L = 0.80 + 0.07 * math.sin(i * 2.3)
            ys = [1.66, 1.56, 1.44, 1.30, 1.10, 0.95, L]
            rr = [0.113, 0.118, 0.122, 0.126, 0.128, 0.130, 0.132]
            pts = [(sn * r * 0.98, y, -c * r - (0.01 if y < 1.4 else 0.0)) for y, r in zip(ys, rr)]
            parts.append(_lock(skel, f"back_{i}", pts, [0.020, 0.024, 0.026, 0.026, 0.025, 0.020, 0.004], M, radial=(sn, 0, -c)))
    else:
        LM, RM = mats["left"], mats["right"]
        parts.append(_cap(skel, RM, -1))
        parts.append(_cap(skel, LM, +1))
        defs = [(-0.070, 1.585), (-0.050, 1.572), (-0.030, 1.598), (-0.012, 1.560), (0.008, 1.592), (0.030, 1.574), (0.052, 1.600), (0.074, 1.586)]
        for i, (x, ey) in enumerate(defs):
            mat = RM if x < 0 else LM
            zf = 0.108 - 0.014 * (abs(x) / 0.09) ** 2
            pts = [(x * 0.5, 1.680, 0.030), (x * 0.95 + 0.006, 1.646, zf - 0.012), (x + 0.012, (1.646 + ey) * 0.5, zf), (x + 0.020, ey, zf - 0.004)]
            parts.append(_lock(skel, f"bang_{i}", pts, [0.0100, 0.0140, 0.0130, 0.0016], mat, radial=(x * 2, 0.3, 1.0), head_only=True))
        for s, mat in ((-1, RM), (1, LM)):
            for j, (dx, dz, ln) in enumerate([(0.100, -0.004, 1.250), (0.111, -0.016, 1.180)]):
                pts = [(s * 0.084, 1.650, 0.030), (s * dx, 1.552, dz + 0.016), (s * (dx + 0.012), 1.455, dz + 0.024),
                       (s * (dx + 0.030), 1.340, dz + 0.030), (s * (dx + 0.044), ln, dz + 0.026)]
                parts.append(_lock(skel, f"side_{s}_{j}", pts, [0.010, 0.014, 0.015, 0.013, 0.0030], mat, radial=(s, 0, 0.2)))
        n = 15
        for i in range(n):
            ph = -66 + 132 * i / (n - 1)
            c, sn = math.cos(math.radians(ph)), math.sin(math.radians(ph))
            mat = RM if sn < 0 else LM
            L = 1.02 + 0.10 * math.sin(i * 1.9)
            ys = [1.66, 1.56, 1.44, 1.30, 1.16, L]
            rr = [0.113, 0.118, 0.123, 0.128, 0.132, 0.136]
            wav = [0.0, 0.004, -0.006, 0.009, -0.010, 0.012]
            pts = [(sn * r + w * (1 if i % 2 else -1), y, -c * r - (0.01 if y < 1.4 else 0.0)) for y, r, w in zip(ys, rr, wav)]
            parts.append(_lock(skel, f"back_{i}", pts, [0.022, 0.026, 0.028, 0.026, 0.020, 0.0035], mat, radial=(sn, 0, -c)))
    return parts


# ---------------------------------------------------------------- integration
import dataclasses

FACE_STYLES = {
    "baek_yeonhwa": dict(skin=(251, 226, 214), iris=((205, 24, 44), (255, 124, 118), (66, 6, 16)),
                         brow=(52, 18, 24), lip=(214, 92, 106), lash=(30, 10, 18), blush=(246, 112, 122)),
    "yoon_seolrin": dict(skin=(250, 228, 216), iris=((196, 128, 30), (255, 220, 104), (66, 38, 8)),
                         brow=(30, 26, 36), lip=(204, 116, 122), lash=(22, 16, 26), blush=(240, 126, 134)),
}
_OLD_PREFIX = ("head_anime", "hair_cap", "hair_strand", "hime_", "long_hair", "hair_crown")
_EXPR_MATS = {"face": "neutral", "face_attack": "attack", "face_hurt": "hurt", "face_victory": "victory",
              "face_smirk": "smirk", "face_fierce": "fierce", "face_blink": "blink"}


def upgrade_character(ch, style_key: str):
    st = FACE_STYLES[style_key]
    skel = ch.skeleton
    ch.parts = [p for p in ch.parts if not p.name.startswith(_OLD_PREFIX)]
    base_face = ch.materials["face"]
    for mname, expr in _EXPR_MATS.items():
        img = paint_face_v2(st["skin"], st["iris"][0], st["iris"][1], st["iris"][2], st["brow"], st["lip"],
                            st["lash"], expr, st["blush"])
        ch.materials[mname] = dataclasses.replace(base_face, name=mname, albedo_img=img)
    ch.parts.extend(build_head_v2(skel, "face"))
    if style_key == "baek_yeonhwa":
        ch.parts.extend(build_hair_v2(skel, "reaper", {"left": "hair_crimson", "right": "hair_black"}))
    else:
        ch.parts.extend(build_hair_v2(skel, "hime", {"main": "hair_jet"}))
    for hn in ("hair_black", "hair_crimson", "hair_jet"):
        if hn in ch.materials:
            ch.materials[hn] = dataclasses.replace(ch.materials[hn], normal_strength=0.28)
    if "scythe_blade" in ch.materials:
        ch.materials["scythe_blade"] = dataclasses.replace(ch.materials["scythe_blade"], base_color=(0.50, 0.54, 0.70, 1.0),
                                                           rim_color=(0.70, 0.78, 1.0), shadow_tint=(0.30, 0.30, 0.48))
    return ch
