"""
Immortal Blades Tournament - stage production kit v2 (shared by the stage builders 02..08)

One `Stage` object drives the same four-step pipeline for every environment:

  1. 3D base geometry       procedural meshes (stage_props.py) -> C++ OpenMP renderer, beauty + emissive pass,
                            one render per parallax layer (sky / far / mid / floor / row / foreground).
  2. Vector details / fixes `Vec` canvas (SVG saved next to the 3D base): leaded glass, rope & bunting, lava veins,
                            crisp edge-light, waterfalls, rune seams ... composited over the 3D render.
  3. Digital brush painting `painterly()` (structure-tensor driven, multi-bristle strokes, impasto relief) and
                            `accent_strokes()` glaze strokes - real stroke geometry, never a filter.
  4. Post-production        grade / haze / vignette / bloom, lean palette PNG (or JPG for opaque layers).

No concept image is ever read, sampled or traced.  Everything here is generated from numbers.
"""
import json
import math
import os
import random
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

from stage_common import *  # noqa: F401,F403  (mesh helpers, Vec, painterly, render_layer, proj, grade ...)
import stage_common as sc

PREVIEW_DIR = os.path.join(ROOT, "visual-preview")


# ----------------------------------------------------------------------------- procedural surfaces
def ramp(h, pal):
    pal = np.asarray(pal, np.float32)
    n = len(pal) - 1
    x = np.clip(h, 0, 1) * n
    i = np.minimum(x.astype(int), n - 1)
    f = (x - i)[..., None]
    return pal[i] * (1 - f) + pal[i + 1] * f


def contrast(h, k=1.7):
    return np.clip((h - 0.5) * k + 0.5, 0, 1)


def surface(seed, pal, size=256, cracks=0.0, stripes=0.0, veins=0.0, bump=3.0, crack_w=0.016, k=1.7, bricks=0.0):
    """Clean anime-readable tileable albedo + normal + crack mask.  pal = list of RGB (dark->light)."""
    # Smooth painterly multi-octave wash (suppress harsh high-frequency grit)
    h_raw = fbm(size, size, 4, seed, base=size / 5.0)
    h_raw = ndi.gaussian_filter(h_raw, 1.35, mode="wrap")
    h = contrast(h_raw, min(k, 1.25))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    if stripes:
        warp = ndi.gaussian_filter(fbm(size, size, 3, seed + 11, base=size / 4.2), 1.6, mode="wrap")
        s = 0.5 + 0.5 * np.sin((xx / size) * stripes * 2 * math.pi + warp * 5.2)
        h = 0.52 * h + 0.48 * s
    if bricks:
        n = int(bricks)
        row = np.floor(yy / size * n)
        off = (row % 2) * 0.5
        gx = ((xx / size * n * 0.5 + off) % 1.0)
        gy = (yy / size * n) % 1.0
        # Subtle per-block tonal variation for clean anime stonework
        bx = np.floor(xx / size * n * 0.5 + off)
        b_hash = np.sin(bx * 12.9898 + row * 78.233 + seed * 3.1) * 43758.5453
        b_var = (b_hash - np.floor(b_hash)) * 0.16 - 0.08
        mortar = (np.minimum(gx, 1 - gx) < 0.032) | (np.minimum(gy, 1 - gy) < 0.044)
        h = np.where(mortar, h * 0.42, np.clip(h * 0.78 + 0.18 + b_var, 0.0, 1.0))
    crack = np.zeros_like(h)
    if cracks:
        r = ndi.gaussian_filter(fbm(size, size, 4, seed + 3, base=size / 7.5), 0.9, mode="wrap")
        crack = np.exp(-(((r - 0.5) / crack_w) ** 2))
        r2 = ndi.gaussian_filter(fbm(size, size, 3, seed + 4, base=size / 4.5), 1.0, mode="wrap")
        crack = np.maximum(crack, np.exp(-(((r2 - 0.5) / (crack_w * 1.35)) ** 2)) * 0.75) * cracks
    if veins:
        v = ndi.gaussian_filter(fbm(size, size, 3, seed + 7, base=size / 3.8), 1.2, mode="wrap")
        vein = np.exp(-(((v - 0.5) / 0.024) ** 2)) * veins
        h = np.clip(h * (1 - vein * 0.45) + vein * 0.82, 0, 1)
    col = ramp(h, pal)
    col = col * (1.0 - 0.65 * crack)[..., None]
    nrm = e3d.height_to_normal_map(ndi.gaussian_filter((h - crack * 0.55).astype(np.float32), 0.7, mode="wrap"), bump * 0.55)
    return to_img(col), nrm, crack.astype(np.float32)


def shinkai_clouds(w, h, seed, y_base=430, height=260, sun_x=None,
                   lit=(255, 253, 248), mid=(218, 228, 245), shd=(122, 146, 192),
                   puffs=26, spread=1.0, rim_boost=0.45, thr=0.46):
    """Authentic Makoto Shinkai sculpted painterly cumulus clouds:
    Organic domain-warped FBM billows modulated by atmospheric cloud-bank silhouettes,
    with crisp sunlit silver-gold crests, layered billowing internal relief, and rich cool undersides.
    Zero noisy grit and zero geometric cartoon circles."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sun_x = w * 0.65 if sun_x is None else float(sun_x)
    # 1. Domain-warped organic multi-scale cloud density (smooth painterly scales, zero high-freq static)
    warp_x = (fbm(h, w, 3, seed + 101, base=95.0, tile=False) - 0.5) * 75.0
    warp_y = (fbm(h, w, 3, seed + 202, base=75.0, tile=False) - 0.5) * 48.0
    wx = np.clip(xx + warp_x, 0, w - 1)
    wy = np.clip(yy + warp_y, 0, h - 1)
    # Multi-scale billow field (large tower masses + medium cumulus ridges + crisp cauliflower crowns)
    f_big = fbm(h, w, 3, seed + 1, base=110.0 * spread, tile=False)
    f_med = fbm(h, w, 3, seed + 7, base=46.0 * spread, tile=False)
    f_fine = fbm(h, w, 2, seed + 19, base=18.0 * spread, tile=False)
    # Sample warped coordinates for organic windswept Shinkai billow contours
    coords = np.stack([wy, wx])
    f_big_w = ndi.map_coordinates(f_big, coords, order=1, mode="nearest")
    f_med_w = ndi.map_coordinates(f_med, coords, order=1, mode="nearest")
    f_fine_w = ndi.map_coordinates(f_fine, coords, order=1, mode="nearest")
    billow = 0.54 * f_big_w + 0.32 * f_med_w + 0.14 * f_fine_w

    # 2. Atmospheric cloud-bank altitude envelope (towering peaks around horizon/flanks, open sky zenith)
    y_top = y_base - height
    vert = np.clip((yy - y_top) / max(1.0, float(height)), 0.0, 1.0)
    # Gentle wave modulation of cloud deck tops across horizontal span
    deck_wave = 0.14 * np.sin(xx / w * math.pi * 2.7 + seed) + 0.09 * np.cos(xx / w * math.pi * 5.1 + seed * 1.7)
    env = np.clip(vert + deck_wave, 0.0, 1.0) ** 0.72
    base_fade = np.clip((y_base + 95.0 - yy) / 115.0, 0.0, 1.0)
    dens = billow * (0.28 + 0.88 * env) * (0.2 + 0.8 * base_fade)

    # 3. Crisp anti-aliased anime cloud silhouette contour
    alpha = np.clip((dens - thr) / 0.10, 0.0, 1.0)
    alpha = ndi.gaussian_filter(alpha, 0.8)

    # 4. Directional 3D cloud-billow shading (sample density shifted toward light source!)
    sx_dir = np.clip((sun_x - xx) / (w * 0.45), -1.0, 1.0)
    d_up = ndi.shift(dens, (11, 0), mode="nearest")
    d_sun_l = ndi.shift(dens, (7, 10), mode="nearest")
    d_sun_r = ndi.shift(dens, (7, -10), mode="nearest")
    d_sun = np.where(sx_dir >= 0, d_sun_r, d_sun_l)
    # Self-shadowing: upper/sun-facing ridges catch luminous warm light; deep lower bellies turn rich cool shadow
    ridge = (dens - d_up) * 3.8 + (dens - d_sun) * 2.2
    alt_lit = np.clip(1.0 - vert * 0.78, 0.0, 1.0) * 0.55
    illum = np.clip(0.32 + alt_lit + ridge, 0.0, 1.0)
    illum = ndi.gaussian_filter(illum, 2.2)

    # Crisp sunlit silver-lining rim along upper cloud silhouettes
    rim = np.clip((alpha - ndi.shift(alpha, (4, 0), mode="nearest")) * 1.9, 0.0, 1.0) * rim_boost
    t = np.clip(illum + rim, 0.0, 1.0)[..., None]

    c_shd = np.array(shd, np.float32)
    c_mid = np.array(mid, np.float32)
    c_lit = np.array(lit, np.float32)
    # Rich 3-stop painterly cloud color ramp (cool shadow -> atmospheric mid -> luminous sunlit crown)
    rgb = np.where(t < 0.48,
                   c_shd + (c_mid - c_shd) * (t / 0.48),
                   c_mid + (c_lit - c_mid) * ((t - 0.48) / 0.52))
    # Subtle warm silver glow near sun direction
    sun_prox = np.exp(-(((xx - sun_x) / (w * 0.30)) ** 2 + ((yy - (y_base - height * 0.45)) / (height * 1.0)) ** 2))
    rgb = np.clip(rgb + sun_prox[..., None] * c_lit * 0.16 * (0.35 + 0.65 * t), 0, 255)
    return rgb, alpha


def emit_map(mask, color, gain=1.0):
    m = np.clip(mask * gain, 0, 1)[..., None]
    return to_img(m * np.array(color, np.float32) * 255.0)


def M(name, surf=None, base=(1, 1, 1), shadow=(0.30, 0.26, 0.40), spec=(1, 0.85, 0.6), rim=(1, 0.6, 0.3),
      rough=0.6, metal=0.05, rim_s=0.4, n_s=0.6, shader=9):
    return e3d.MaterialSpec(
        name=name, shader_type=shader, albedo_img=surf[0] if surf else None, normal_img=surf[1] if surf else None,
        base_color=(*base, 1.0), shadow_tint=shadow, spec_color=spec, rim_color=rim, roughness=rough, metallic=metal,
        rim_strength=rim_s, normal_strength=n_s if surf else 0.0, outline_weight=0.0)


def E(name, color):
    return e3d.MaterialSpec(name=name, shader_type=6, base_color=(*color, 1.0), outline_weight=0.0)


def lights(key_dir, key, rim_dir, rim, sky, gnd):
    return dict(key_dir=key_dir, key_color=key, rim_dir=rim_dir, rim_color=rim, sky_fill=sky, ground_fill=gnd)


# ----------------------------------------------------------------------------- 2D painters (skies / fx)
def vgrad(w, h, stops):
    """stops = [(t, (r,g,b)), ...] t in 0..1 top->bottom."""
    t = np.linspace(0, 1, h)[:, None]
    ts = [s[0] for s in stops]
    cols = np.array([s[1] for s in stops], np.float32)
    out = np.stack([np.interp(t[:, 0], ts, cols[:, c]) for c in range(3)], -1)
    return np.repeat(out[:, None, :], w, axis=1).astype(np.float32)


def blob(w, h, cx, cy, rx, ry, power=2.0):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    return np.clip(1 - d, 0, 1) ** power


def add_glow(arr, cx, cy, rx, ry, color, amt=1.0, power=2.0):
    arr += blob(arr.shape[1], arr.shape[0], cx, cy, rx, ry, power)[..., None] * np.array(color, np.float32) * amt
    return arr


def cloud_field(w, h, seed, base=60.0, thr=0.52, soft=0.16, stretch=2.4):
    rng = np.random.default_rng(seed)
    acc = np.zeros((h, w), np.float32)
    amp = 1.0
    for o in range(6):
        n = rng.standard_normal((h, w)).astype(np.float32)
        n = ndi.gaussian_filter(n, (base / (2 ** o), base / (2 ** o) * stretch), mode="reflect")
        acc += amp * n / (n.std() + 1e-6)
        amp *= 0.58
    acc = (acc - acc.min()) / (acc.max() - acc.min() + 1e-6)
    return np.clip((acc - thr) / soft, 0, 1)


def to_rgba(arr, alpha=None):
    a = np.clip(arr, 0, 255)
    if alpha is None:
        alpha = np.full(a.shape[:2], 255, np.float32)
    return Image.fromarray(np.dstack([a, np.clip(alpha, 0, 255)]).astype(np.uint8), "RGBA")


def vignette(im, amt=0.35, power=2.2, tint=(0, 0, 0)):
    a = np.asarray(im.convert("RGBA"), np.float32)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((yy - h * 0.5) / (h * 0.5)) ** 2 * 0.9 + ((xx % 1366 - 683) / 683.0) ** 2 * 0.6)
    v = np.clip(d / 1.25, 0, 1) ** power * amt
    a[..., :3] = a[..., :3] * (1 - v[..., None]) + np.array(tint, np.float32) * v[..., None]
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def depth_haze(im, color, y0, y1, amt=0.6, power=1.0):
    """Atmospheric perspective: vertical haze ramp (0 at y0, `amt` at y1)."""
    a = np.asarray(im.convert("RGBA"), np.float32)
    h = a.shape[0]
    t = np.clip((np.arange(h, dtype=np.float32) - y0) / max(1.0, (y1 - y0)), 0, 1) ** power * amt
    a[..., :3] = a[..., :3] * (1 - t[:, None, None]) + np.array(color, np.float32) * t[:, None, None]
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def flat_haze(im, color, amt=0.3):
    a = np.asarray(im.convert("RGBA"), np.float32)
    a[..., :3] = a[..., :3] * (1 - amt) + np.array(color, np.float32) * amt
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def ground_haze(im, color, amt=0.5, y0=455, y1=560):
    """Mist that gathers near the horizon line (0 above y0, peak mid-band, 0 toward camera)."""
    a = np.asarray(im.convert("RGBA"), np.float32)
    h = a.shape[0]
    y = np.arange(h, dtype=np.float32)
    t = np.exp(-(((y - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 2)) * amt
    a[..., :3] = a[..., :3] * (1 - t[:, None, None]) + np.array(color, np.float32) * t[:, None, None]
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def rim_accent(im, color, n=420, width=5, length=30, thr=60, angle=-30, alpha=0.5, seed=5):
    """Clean Makoto Shinkai backlit rim-glow along bright architectural silhouettes (zero scratch noise)."""
    a = np.asarray(im.convert("RGBA"), np.float32)
    lum = a[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    edge = np.clip(lum - ndi.gaussian_filter(lum, 4.5), 0.0, None)
    m = np.clip((edge - thr * 0.22) / max(10.0, thr * 0.45), 0.0, 1.0) * (a[..., 3] > 180)
    return accent_strokes(im, m, color, n=n, width=width, length=length, angle=angle, alpha=alpha, seed=seed)


def mirror_composite(floor, refl, strength=(0.45, 0.12), horizon=470, ripple=3.0, seed=3, tint=(0, 0, 0), tint_amt=0.0):
    """Wet / liquid floor: warp + fade the mirrored scene render and blend it into the floor render."""
    f = np.asarray(floor.convert("RGBA"), np.float32)
    r = np.asarray(refl.convert("RGBA"), np.float32)
    h, w = f.shape[:2]
    rng = np.random.default_rng(seed)
    dx = ndi.gaussian_filter(rng.standard_normal((h, w)).astype(np.float32), (1.2, 14.0))
    dx = dx / (dx.std() + 1e-6) * ripple
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    coords = np.stack([yy, np.clip(xx + dx * (0.4 + (yy - horizon) / (h - horizon)), 0, w - 1)])
    rw = np.stack([ndi.map_coordinates(r[..., c], coords, order=1, mode="nearest") for c in range(4)], -1)
    t = np.clip((yy - horizon) / max(1.0, h - horizon), 0, 1)
    k = (strength[0] * (1 - t) + strength[1] * t)[..., None] * (rw[..., 3:4] / 255.0)
    out = f[..., :3] * (1 - k) + rw[..., :3] * k
    if tint_amt:
        out = out * (1 - tint_amt) + np.array(tint, np.float32) * tint_amt
    res = np.dstack([out, f[..., 3]])
    return Image.fromarray(np.clip(res, 0, 255).astype(np.uint8), "RGBA")


def mirrored(meshes):
    """Mirror a mesh list about y = 0 (reflection pass)."""
    out = []
    for (v, u, t, m, vc, a) in meshes:
        v2 = v.copy()
        v2[:, 1] *= -1.0
        out.append((v2, u, t[:, ::-1].copy(), m, vc, a))
    return out


# ----------------------------------------------------------------------------- animated frame sheets
def flame_sheet(path, fw=96, fh=170, frames=8, core=(255, 250, 215), mid=(255, 170, 60), outer=(190, 50, 20), seed=5,
                lean=0.18, width=0.58):
    """Procedural flame loop: every frame is a turbulent teardrop with a 3-tone cel-ish core ramp."""
    rng = np.random.default_rng(seed)
    ph0 = rng.uniform(0, 6.28, 5)
    sheet = Image.new("RGBA", (fw * frames, fh), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    ny = yy / fh
    nx = (xx - fw / 2) / (fw / 2)
    for f in range(frames):
        t = f / frames * 2 * math.pi
        off = lean * (np.sin(ny * 7 + t + ph0[0]) * 0.6 + np.sin(ny * 13 - 2 * t + ph0[1]) * 0.4) * (1 - ny) ** 1.2
        wid = width * (np.clip(ny, 0, 1) ** 0.75) * (1 - ny) ** 0.28 * (1 + 0.12 * np.sin(ny * 9 + t * 2 + ph0[2]))
        wid = np.maximum(wid, 1e-3)
        tipcut = np.clip((ny - 0.04) * 9, 0, 1)
        d = np.clip(1 - np.abs(nx - off) / wid, 0, 1) * tipcut
        dens = d ** 1.15
        c0, c1, c2 = (np.array(c, np.float32) for c in (outer, mid, core))
        s = np.clip(dens * 0.95 - 0.05, 0, 1)[..., None]
        col = np.where(s < 0.5, c0 + (c1 - c0) * (s / 0.5), c1 + (c2 - c1) * ((s - 0.5) / 0.5))
        a = np.clip(dens * 2.4, 0, 0.96) * 255
        sheet.alpha_composite(to_rgba(col, a), (f * fw, 0))
    sheet.save(path, optimize=True)


def mist_sheet(path, fw=384, fh=216, frames=6, cols=3, color=(150, 170, 190), seed=3, density=0.55, layers=2, add=False,
               soft=0.28, band=None):
    """Seamless drifting mist loop: a fbm field rolled horizontally one period over the loop."""
    fields = []
    for L in range(layers):
        fields.append(cloud_field(fw * 2, fh, seed + L * 17, base=34 + 18 * L, thr=0.44, soft=soft, stretch=2.8)[:, :fw])
    rows = int(math.ceil(frames / cols))
    sheet = Image.new("RGBA", (fw * cols, fh * rows), (0, 0, 0, 0))
    yy = np.linspace(0, 1, fh)[:, None]
    prof = np.ones((fh, 1), np.float32) if band is None else np.exp(-(((yy - band[0]) / band[1]) ** 2)).astype(np.float32)
    ramp_a = np.linspace(1, 0, fw)[None, :]
    for f in range(frames):
        acc = np.zeros((fh, fw), np.float32)
        for L, fld in enumerate(fields):
            wrapf = fld * ramp_a + np.roll(fld, fw // 2, axis=1) * (1 - ramp_a)
            wrapf = np.roll(wrapf, int(f / frames * fw), axis=1)
            acc += wrapf * (0.65 ** L)
        a = np.clip(acc * density, 0, 1) * prof
        col = np.ones((fh, fw, 3), np.float32) * np.array(color, np.float32)
        if add:
            im = to_rgba(col * a[..., None], a * 255)
        else:
            im = to_rgba(col, a * 255 * 0.8)
        r, c = divmod(f, cols)
        sheet.alpha_composite(im, (c * fw, r * fh))
    sheet.save(path, optimize=True)


def shaft_sheet(path, fw=384, fh=216, frames=6, cols=3, color=(255, 190, 120), seed=2, x0=0.5, spread=0.55, n=7):
    """God-ray fan from a point above the frame, shimmering per frame (additive)."""
    rng = np.random.default_rng(seed)
    ang = rng.uniform(-spread, spread, n)
    wid = rng.uniform(0.03, 0.09, n)
    amp = rng.uniform(0.5, 1.0, n)
    ph = rng.uniform(0, 6.28, n)
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    rows = int(math.ceil(frames / cols))
    sheet = Image.new("RGBA", (fw * cols, fh * rows), (0, 0, 0, 0))
    for f in range(frames):
        acc = np.zeros((fh, fw), np.float32)
        for i in range(n):
            t = f / frames * 2 * math.pi
            a = ang[i] + 0.02 * math.sin(t + ph[i])
            dxp = (xx / fw - x0) - (yy / fh + 0.05) * math.tan(a)
            beam = np.exp(-(dxp / (wid[i] * (0.6 + yy / fh))) ** 2)
            acc += beam * amp[i] * (0.75 + 0.25 * math.sin(t * 2 + ph[i])) * np.clip(1.15 - yy / fh, 0, 1)
        a = np.clip(acc * 0.5, 0, 1)
        col = np.array(color, np.float32) * a[..., None]
        r, c = divmod(f, cols)
        sheet.alpha_composite(to_rgba(col, a * 255), (c * fw, r * fh))
    sheet.save(path, optimize=True)


def pulse_sheet(path, fw=384, fh=216, frames=6, cols=3, color=(255, 90, 30), seed=2, band=0.82, thickness=0.22):
    """Low horizon glow with slow heat shimmer (lava / sunset reflections), additive."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    base = ndi.gaussian_filter(rng.standard_normal((fh, fw)).astype(np.float32), (6, 22), mode="wrap")
    base = (base - base.min()) / (base.max() - base.min())
    rows = int(math.ceil(frames / cols))
    sheet = Image.new("RGBA", (fw * cols, fh * rows), (0, 0, 0, 0))
    for f in range(frames):
        t = f / frames * 2 * math.pi
        sh = np.roll(base, int(f / frames * fw), axis=1)
        prof = np.exp(-(((yy / fh - band) / thickness) ** 2))
        a = np.clip(prof * (0.45 + 0.8 * sh) * (0.85 + 0.15 * math.sin(t)), 0, 1)
        col = np.array(color, np.float32) * a[..., None]
        r, c = divmod(f, cols)
        sheet.alpha_composite(to_rgba(col, a * 255), (c * fw, r * fh))
    sheet.save(path, optimize=True)


# ----------------------------------------------------------------------------- the stage object
class Stage:
    def __init__(self, sid, name, order, horizon_y=468, ground_y=670):
        self.sid, self.name, self.order = sid, name, order
        self.out = os.path.join(ROOT, "assets", "stages", sid)
        self.dev = os.path.join(ROOT, "dev-resources", "stages", sid)
        for d in (self.out, self.dev, os.path.join(self.dev, "textures"), PREVIEW_DIR):
            os.makedirs(d, exist_ok=True)
        self.meta = dict(id=sid, name=name, order=order, stage_width=STAGE_W, ground_y=ground_y, horizon_y=horizon_y,
                         layers=[], animated={}, emitters=[], particles=[], foreground=None)
        self.dev_meshes = []
        self.default_lights = {}
        self.images = {}
        self.t0 = time.time()

    def log(self, msg):
        print(f"[{self.sid}] {msg}  (+{time.time() - self.t0:.0f}s)", flush=True)

    def save_textures(self, mats):
        for n, m in mats.items():
            if m.albedo_img is not None:
                m.albedo_img.resize((128, 128)).save(os.path.join(self.dev, "textures", f"{n}_albedo.png"), optimize=True)
            if m.normal_img is not None:
                m.normal_img.resize((128, 128)).save(os.path.join(self.dev, "textures", f"{n}_normal.png"), optimize=True)

    def layer(self, lid, par, meshes=None, mats=None, base=None, lights_=None, emissive=None, vec=None, paint=True,
              paint_kw=None, accent=None, post=None, opaque=False, band=None, ssaa=2, bloom=((6, 0.55), (20, 0.45)),
              emi_gain=1.0, colors=224, refl=None, seed=1, keep_image=False, jpg_q=92, vec_bloom=0.0):
        w = layer_width(par)
        lt = dict(self.default_lights)
        lt.update(lights_ or {})
        im = base(w) if callable(base) else (base if base is not None else Image.new("RGBA", (w, SCREEN_H), (0, 0, 0, 0)))
        im = im.convert("RGBA")
        if meshes:
            r3 = render_layer(meshes, mats, w, emissive=emissive, ssaa=ssaa, bloom=bloom, emi_gain=emi_gain, **lt)
            if refl is not None:      # (reflection meshes, kwargs) for wet floors
                rm, rk = refl
                rr = render_layer(rm, mats, w, emissive=emissive, ssaa=1, bloom=bloom, emi_gain=emi_gain, **lt)
                r3 = mirror_composite(r3, rr, **rk)
            im = Image.alpha_composite(im, r3)
            self.dev_meshes += as_dev(meshes)
        # Step 3a: Clean Makoto Shinkai edge-preserving anime wash on 3D/base BEFORE razor-crisp vector overlay
        if paint:
            kw = dict(seed=seed * 17 + int(par * 100), is_sky=(lid == "sky"))
            kw.update(paint_kw or {})
            im = painterly(im, **kw)
        # Step 2/3b: Crisp vector artwork composited cleanly on top so stained glass / runes / flags stay razor-sharp
        if vec is not None:
            V = Vec(w, SCREEN_H)
            vec(V, dict(w=w, h=SCREEN_H, px=lambda p, w=w: sc.proj(p, w), img=im))
            vr = V.render()
            im = Image.alpha_composite(im, vr)
            if vec_bloom > 0.0:
                im = bloom_add(im, vr, gain=vec_bloom, bloom=((7, 0.45), (22, 0.35)))
            V.save_svg(os.path.join(self.dev, f"vector_{lid}.svg"))
        if accent is not None:
            im = accent(im)
        if post is not None:
            im = post(im)
        if band is not None:
            im = im.crop((0, band[0], w, band[1]))
        fn = f"layer_{lid}." + ("jpg" if opaque else "png")
        if opaque:
            save_opaque_jpg(im, os.path.join(self.out, fn), jpg_q)
        else:
            save_alpha_png(im, os.path.join(self.out, fn), colors)
        entry = dict(id=lid, file=fn, parallax=par, y=band[0] if band else 0)
        if opaque:
            entry["opaque"] = True
        self.meta["layers"].append(entry)
        if keep_image:
            self.images[lid] = im
        self.log(f"layer {lid} par={par} {im.size} -> {fn} ({os.path.getsize(os.path.join(self.out, fn)) // 1024} KB)")
        return im

    def foreground(self, par=1.38, **kw):
        kw.setdefault("colors", 128)
        kw.setdefault("paint_kw", dict(passes=[(14, 40, 1.0), (7, 22, 1.1)]))
        self.layer("fg", par, **kw)
        e = self.meta["layers"].pop()
        self.meta["foreground"] = e

    def overlay(self, oid, anim, par, blend="add", alpha=0.7, y=0, frame_w=384):
        scl = max(SCREEN_W + SCROLL_RNG * par, 1.0) / frame_w
        self.meta["layers"].append(dict(id=oid, anim=anim, parallax=par, blend=blend, x=0, y=y, premult=True,
                                        scale=round(max(scl, 768 / 216.0), 3), alpha=alpha))

    def anim(self, name, file, frames, cols, rows, fps):
        self.meta["animated"][name] = dict(file=file, frames=frames, cols=cols, rows=rows, fps=fps)

    def emitter(self, anim, par, world, scale, after="row"):
        """world=(x,y,z) 3D anchor -> normalized x on the parallax layer, y in px."""
        w = layer_width(par)
        x, y = sc.proj(world, w)
        self.meta["emitters"].append(dict(anim=anim, layer_parallax=par, x=round(x / w, 4), y=int(round(y)),
                                          scale=scale, after=after))

    def particles(self, **kw):
        self.meta["particles"].append(kw)

    def finish(self, **extra):
        self.meta.update(extra)
        with open(os.path.join(self.out, "stage.json"), "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=1)
        # dev 3D base: merge per material -> single GLB (keeps the repository lean)
        try:
            import trimesh
            groups = {}
            nv = 0
            for (v, u, t, m) in self.dev_meshes:
                groups.setdefault(m, []).append((v, t))
                nv += len(v)
            scene = trimesh.Scene()
            for m, lst in groups.items():
                off, V, T = 0, [], []
                for v, t in lst:
                    V.append(v)
                    T.append(t + off)
                    off += len(v)
                scene.add_geometry(trimesh.Trimesh(vertices=np.concatenate(V), faces=np.concatenate(T), process=False),
                                   node_name=m, geom_name=m)
            scene.export(os.path.join(self.dev, f"{self.sid}_base.glb"))
            self.log(f"3D base GLB exported ({nv} verts)")
        except Exception as ex:  # pragma: no cover
            self.log(f"GLB export skipped: {ex}")
        import stage_preview as sp
        prev = sp.compose(self.sid)
        prev.save(os.path.join(PREVIEW_DIR, f"stage_{self.sid}.png"), optimize=True)
        prev.resize((320, 180), Image.Resampling.LANCZOS).save(os.path.join(self.out, "thumb.jpg"), quality=86)
        self.log("preview + thumbnail written")


def floor_y_to_z(y_px=670, w=1366):
    """World z at which the y=0 plane projects to the given screen y (fighter line)."""
    lo, hi = -40.0, 17.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if sc.proj((0, 0, mid), w)[1] < y_px:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def floor_layer(st, meshes, mats, FZ, top_color, bot_color, post=None, emissive=None, refl_meshes=None, refl_kw=None,
                vec=None, paint_kw=None, seed=4, emi_gain=1.0, bloom=((5, 0.55), (18, 0.45)), lights_=None):
    """Opaque floor band (JPG): rows below the far edge of the playable slab, filled with a vertical colour ramp,
    3D floor mesh on top, optional mirrored-scene reflection, vector + brush + post."""
    w = layer_width(1.0)
    y_edge = int(sc.proj((0, 0, FZ), w)[1]) - 2

    def base(w_):
        t = np.linspace(0, 1, 768 - y_edge)[:, None, None]
        col = np.array(top_color, np.float32) * (1 - t) + np.array(bot_color, np.float32) * t
        a = np.zeros((768, w_, 4), np.float32)
        a[y_edge:, :, :3] = col
        a[y_edge:, :, 3] = 255
        return Image.fromarray(a.astype(np.uint8), "RGBA")
    refl = None
    if refl_meshes:
        kw = dict(horizon=y_edge)
        kw.update(refl_kw or {})
        refl = (mirrored(refl_meshes), kw)
    pk = dict(passes=[(14, 40, 1.1), (7, 22, 1.3), (3.5, 12, 0.9)], base_angle=-8.0)
    pk.update(paint_kw or {})
    st.layer("floor", 1.0, meshes, mats, base=base, emissive=emissive, post=post, opaque=True, band=(y_edge, 768),
             seed=seed, emi_gain=emi_gain, bloom=bloom, paint_kw=pk, refl=refl, vec=vec, lights_=lights_)
    return y_edge


def tone(im, gain=(1, 1, 1), sat=1.0, contrast_=1.05, vig=0.3, tint=(0, 0, 0)):
    return vignette(grade(im, gain=gain, sat=sat, contrast=contrast_), vig, tint=tint)


def bunting(V, p0, p1, sag, colors, n=14, flag=26, rope=(30, 24, 22, 230), w=3):
    """Vector prayer-flag line: catenary rope + triangular pennants (pixel space)."""
    pts = []
    for f in np.linspace(0, 1, 40):
        pts.append((p0[0] * (1 - f) + p1[0] * f, p0[1] * (1 - f) + p1[1] * f + sag * 4 * f * (1 - f)))
    V.line(pts, rope, w)
    for i in range(n):
        f = (i + 0.5) / n
        x = p0[0] * (1 - f) + p1[0] * f
        y = p0[1] * (1 - f) + p1[1] * f + sag * 4 * f * (1 - f)
        c = colors[i % len(colors)]
        V.poly([(x - flag * 0.35, y), (x + flag * 0.35, y), (x + flag * 0.1, y + flag)], c)
