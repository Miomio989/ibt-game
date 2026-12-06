"""
Immortal Blades Tournament — Stage 1 "Sanctum of the Crimson Lotus Rose" (v2, built from scratch).

Three-step pipeline, authored entirely in code — NO reference artwork is sampled or traced anywhere:
  1. 3D base geometry   : cathedral hall blockout (nave, colonnades, pagoda towers, plinths) exported as OBJ/GLB
                          (dev-resources/stages/lotus_rose_sanctum/) — drives layout / perspective / depth ordering.
  2. Vector shapes      : pointed arches, gothic-lotus rose window tracery (SVG exported), pagoda roofs, statues, lions.
  3. Digital painting   : procedural brushwork (noise-driven tonal variation, directional strokes, glazing, bloom)
                          + post-production (light grading, vignette, atmospheric perspective).

Output: separate parallax layers (moving at different speeds when the camera scrolls) + animated frame sheets.
"""
import json
import math
import os
import sys

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "assets", "stages", "lotus_rose_sanctum")
DEV = os.path.join(ROOT, "dev-resources", "stages", "lotus_rose_sanctum")
SW, SH = 1366, 768
STAGE_W = 2300
CAM_RANGE = STAGE_W - SW
HORIZON = 548          # floor horizon row
GROUND = 670           # fighters' feet row
SS = 2
rng = np.random.RandomState(1977)

PAR = {"sky": 0.04, "wall": 0.12, "mid": 0.34, "row": 0.68, "floor": 1.0, "fg": 1.38}


def lw(par):
    return int(SW + CAM_RANGE * par) + 2


def fbm(w, h, scale=64.0, octaves=4, seed=0):
    r = np.random.RandomState(seed)
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gw, gh = max(2, int(w / scale * (2 ** o)) + 2), max(2, int(h / scale * (2 ** o)) + 2)
        g = r.rand(gh, gw).astype(np.float32)
        im = Image.fromarray((g * 255).astype(np.uint8), "L").resize((w, h), Image.Resampling.BICUBIC)
        out += np.asarray(im, np.float32) / 255.0 * amp
        tot += amp
        amp *= 0.5
    return out / tot


class Cv:
    """Supersampled RGBA vector canvas."""

    def __init__(self, w, h, fill=(0, 0, 0, 0)):
        self.w, self.h = w, h
        self.im = Image.new("RGBA", (w * SS, h * SS), fill)
        self.d = ImageDraw.Draw(self.im)

    def _s(self, pts):
        return [(x * SS, y * SS) for x, y in pts]

    def poly(self, pts, fill):
        self.d.polygon(self._s(pts), fill=fill)

    def rect(self, x0, y0, x1, y1, fill):
        self.d.rectangle([x0 * SS, y0 * SS, x1 * SS, y1 * SS], fill=fill)

    def ell(self, x0, y0, x1, y1, fill, outline=None, width=1):
        self.d.ellipse([x0 * SS, y0 * SS, x1 * SS, y1 * SS], fill=fill, outline=outline, width=width * SS)

    def line(self, pts, fill, width=1):
        self.d.line(self._s(pts), fill=fill, width=max(1, int(width * SS)), joint="curve")

    def mask_poly(self, pts):
        m = Image.new("L", self.im.size, 0)
        ImageDraw.Draw(m).polygon(self._s(pts), fill=255)
        return m

    def paste_tex(self, tex_rgb: Image.Image, mask: Image.Image):
        self.im.paste(tex_rgb.convert("RGBA"), (0, 0), mask)

    def out(self):
        return self.im.resize((self.w, self.h), Image.Resampling.LANCZOS)


def pointed_arch(cx, base_y, w, h, r_mul=1.15, n=26):
    """Closed polygon of a gothic pointed arch opening of width w, total height h."""
    r = w * r_mul
    rise = math.sqrt(max(1.0, r * r - (r - w / 2) ** 2))
    spring = base_y - (h - rise)
    cL = (cx - w / 2 + r, spring)
    ta = 2 * math.pi - math.acos((w / 2 - r) / r)
    arc = [(cL[0] + r * math.cos(t), cL[1] + r * math.sin(t)) for t in np.linspace(math.pi, ta, n)]
    pts = [(cx - w / 2, base_y)] + arc
    mirror = [(2 * cx - x, y) for x, y in reversed(arc[:-1])]
    return pts + mirror + [(cx + w / 2, base_y)]


def masonry(w, h, base, seed, block_h=30, block_w=64, var=0.10, crack=0.55):
    r = np.random.RandomState(seed)
    img = np.zeros((h * SS, w * SS, 3), np.float32)
    bh, bw = block_h * SS, block_w * SS
    for row, y in enumerate(range(0, h * SS, bh)):
        off = (row % 2) * bw // 2 + int(r.rand() * 10)
        x = -off
        while x < w * SS:
            ww = int(bw * (0.8 + 0.5 * r.rand()))
            tone = 1.0 + (r.rand() - 0.5) * 2 * var
            tint = np.array([1.0 + (r.rand() - 0.5) * 0.08, 1.0, 1.0 + (r.rand() - 0.5) * 0.08], np.float32)
            img[y:y + bh, max(0, x):x + ww] = np.array(base, np.float32) * tone * tint
            # mortar
            img[y:y + 2 * SS, max(0, x):x + ww] *= 0.55
            img[y:y + bh, max(0, x):max(0, x) + 2 * SS] *= 0.6
            x += ww
    n = fbm(w * SS, h * SS, 40.0, 4, seed + 3)
    img *= (0.80 + 0.40 * n)[..., None]
    # directional brush strokes
    st = fbm(w * SS, h * SS, 18.0, 2, seed + 9)
    st_im = Image.fromarray((st * 255).astype(np.uint8), "L").filter(ImageFilter.BoxBlur(1))
    img *= (0.94 + 0.12 * np.asarray(st_im, np.float32) / 255.0)[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


def radial_light(w, h, cx, cy, rx, ry, strength=1.0, tint=(1.0, 0.72, 0.42)):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    g = np.clip(1.0 - r, 0, 1) ** 1.7 * strength
    return g[..., None] * np.array(tint, np.float32)[None, None, :]


def grade(img_rgba: Image.Image, lights=None, ambient=(0.62, 0.58, 0.78), vignette=0.0):
    a = np.asarray(img_rgba).astype(np.float32) / 255.0
    rgb = a[..., :3] * np.array(ambient, np.float32)
    if lights is not None:
        rgb = rgb * (1.0 + lights * 1.9) + lights * 0.10
    if vignette > 0:
        h, w = rgb.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        v = 1.0 - vignette * (((xx / w - 0.5) * 2) ** 2 * 0.6 + ((yy / h - 0.5) * 2) ** 2 * 0.4)
        rgb *= np.clip(v, 0, 1)[..., None]
    out = np.concatenate([np.clip(rgb, 0, 1), a[..., 3:]], axis=-1)
    return Image.fromarray((out * 255).astype(np.uint8), "RGBA")


def add_glow(im: Image.Image, src: Image.Image, radius, strength):
    g = src.filter(ImageFilter.GaussianBlur(radius))
    a = np.asarray(im).astype(np.float32)
    b = np.asarray(g).astype(np.float32)
    a[..., :3] = np.clip(a[..., :3] + b[..., :3] * strength * (b[..., 3:] / 255.0), 0, 255)
    return Image.fromarray(a.astype(np.uint8), "RGBA")


# ------------------------------------------------------------------------ layers
def layer_sky():
    w, h = lw(PAR["sky"]), SH
    yy = np.linspace(0, 1, h)[:, None]
    top = np.array([22, 16, 40], np.float32)
    mid = np.array([120, 58, 78], np.float32)
    hor = np.array([252, 184, 120], np.float32)
    t = np.clip((yy - 0.1) / 0.55, 0, 1)
    col = np.where(yy < 0.55, top + (mid - top) * t ** 1.3, mid + (hor - mid) * np.clip((yy - 0.55) / 0.2, 0, 1))
    img = np.repeat(col[:, None, :], w, axis=1).reshape(h, w, 3)
    # clouds
    for k, (sc, amp, sd) in enumerate([(160, 0.5, 5), (70, 0.25, 6)]):
        n = fbm(w, h, sc, 4, sd)
        m = np.clip((n - 0.5) * 3.0, 0, 1) * amp * np.clip(1.2 - yy * 1.1, 0, 1)
        img = img * (1 - m[..., None]) + np.array([246, 150, 120], np.float32) * m[..., None] * 0.9
    cv = Cv(w, h)
    # sun glow + distant mountains in 3 atmospheric ranges
    cx = w // 2
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    glow = radial_light(w, h, cx, 470, 420, 260, 1.0, (1.0, 0.8, 0.5))
    a = np.asarray(im).astype(np.float32)
    a[..., :3] = np.clip(a[..., :3] + glow * 140, 0, 255)
    im = Image.fromarray(a.astype(np.uint8), "RGBA")
    for rng_i, (base, amp, col_, sd) in enumerate([(470, 90, (96, 56, 92), 11), (505, 70, (70, 40, 74), 12), (540, 55, (44, 26, 56), 13)]):
        r = np.random.RandomState(sd)
        xs = np.arange(0, w, 4)
        prof = base - amp * (fbm(len(xs), 1, 8.0, 5, sd)[0] * 1.7 - 0.3) - amp * 0.4 * np.abs(np.sin(xs / (140.0 + 30 * rng_i)))
        pts = [(0, SH)] + [(float(x), float(p)) for x, p in zip(xs, prof)] + [(w, SH)]
        cv.poly(pts, (*col_, 255))
    mt = cv.out()
    im.alpha_composite(mt)
    # mist
    n = fbm(w, h, 120, 3, 21)
    mist = np.clip((n - 0.45) * 2, 0, 1) * np.clip(1 - np.abs(np.linspace(0, 1, h) - 0.72)[:, None] * 5, 0, 1)
    a = np.asarray(im).astype(np.float32)
    a[..., :3] = a[..., :3] * (1 - mist[..., None] * 0.5) + np.array([250, 200, 170], np.float32) * mist[..., None] * 0.5
    return Image.fromarray(a.astype(np.uint8), "RGBA").convert("RGB")


def rose_window(cv, cx, cy, R):
    """Gothic-lotus rose window tracery (also exported as SVG). Returns glass luminous mask."""
    glass = Cv(cv.w, cv.h)
    lead = (22, 12, 18, 255)
    rings = [(R * 0.97, R * 0.62, 16, 0.0), (R * 0.66, R * 0.34, 16, math.pi / 16), (R * 0.38, R * 0.12, 8, 0.0)]
    glass.ell(cx - R, cy - R, cx + R, cy + R, (150, 40, 28, 255))
    for ri, (ro, rin, n, ph) in enumerate(rings):
        for k in range(n):
            a = ph + k * 2 * math.pi / n
            half = math.pi / n * 0.86
            pts = []
            for t in np.linspace(-1, 1, 14):
                rad = rin + (ro - rin) * (1 - abs(t) ** 1.7)
                pts.append((cx + math.cos(a + t * half) * rad, cy + math.sin(a + t * half) * rad))
            tip = (cx + math.cos(a) * ro * 1.0, cy + math.sin(a) * ro * 1.0)
            pts = [(cx + math.cos(a - half) * rin, cy + math.sin(a - half) * rin)] + \
                  [(cx + math.cos(a + t * half * 0.9) * (rin + (ro - rin) * (1 - abs(t) ** 2.2)), cy + math.sin(a + t * half * 0.9) * (rin + (ro - rin) * (1 - abs(t) ** 2.2))) for t in np.linspace(-1, 1, 14)] + \
                  [(cx + math.cos(a + half) * rin, cy + math.sin(a + half) * rin)]
            tcol = [(255, 214, 110), (255, 150, 52), (226, 84, 40)][ri] if k % 2 == 0 else [(255, 186, 80), (238, 108, 44), (196, 52, 46)][ri]
            glass.poly(pts, (*tcol, 255))
            glass.line(pts + [pts[0]], lead, 2.2)
            # inner petal highlight
            inner = [(cx + (x - cx) * 0.62 + math.cos(a) * ro * 0.14, cy + (y - cy) * 0.62 + math.sin(a) * ro * 0.14) for x, y in pts]
            glass.poly(inner, (min(255, tcol[0] + 20), min(255, tcol[1] + 50), min(255, tcol[2] + 60), 150))
    glass.ell(cx - R * 0.14, cy - R * 0.14, cx + R * 0.14, cy + R * 0.14, (255, 244, 190, 255), outline=lead, width=2)
    for k in range(12):
        a = k * math.pi / 6
        glass.line([(cx + math.cos(a) * R * 0.14, cy + math.sin(a) * R * 0.14), (cx + math.cos(a) * R, cy + math.sin(a) * R)], lead, 2.0)
    for rr in (0.14, 0.38, 0.66, 0.97):
        glass.ell(cx - R * rr, cy - R * rr, cx + R * rr, cy + R * rr, None, outline=lead, width=3)
    return glass


def write_rose_svg(path, R=200):
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-R - 10} {-R - 10} {2 * R + 20} {2 * R + 20}">',
             '<rect x="-210" y="-210" width="420" height="420" fill="#120a10"/>']
    for ri, (ro, rin, n, ph) in enumerate([(R * 0.97, R * 0.62, 16, 0.0), (R * 0.66, R * 0.34, 16, math.pi / 16), (R * 0.38, R * 0.12, 8, 0.0)]):
        for k in range(n):
            a = ph + k * 2 * math.pi / n
            half = math.pi / n * 0.86
            pts = [(math.cos(a - half) * rin, math.sin(a - half) * rin)]
            for t in np.linspace(-1, 1, 14):
                rad = rin + (ro - rin) * (1 - abs(t) ** 2.2)
                pts.append((math.cos(a + t * half * 0.9) * rad, math.sin(a + t * half * 0.9) * rad))
            pts.append((math.cos(a + half) * rin, math.sin(a + half) * rin))
            col = ["#ffb347", "#f06a2c", "#c23a34"][ri]
            parts.append('<polygon points="%s" fill="%s" stroke="#160c12" stroke-width="2"/>' % (" ".join("%.1f,%.1f" % p for p in pts), col))
    parts.append('<circle r="28" fill="#fff3bc" stroke="#160c12" stroke-width="2"/></svg>')
    open(path, "w").write("\n".join(parts))


def layer_wall():
    w, h = lw(PAR["wall"]), SH
    cx = w // 2
    cv = Cv(w, h, (0, 0, 0, 0))
    tex = masonry(w, h, (74, 66, 86), 31, 34, 72)
    cv.paste_tex(tex, Image.new("L", cv.im.size, 255))
    # tall central pointed arch opening (sky / vista visible through)
    arch = pointed_arch(cx, 572, 360, 420, 1.2)
    opening = cv.mask_poly(arch)
    # shadowed arch reveal (jamb thickness) drawn first, then cut
    for k, (grow, tone) in enumerate([(54, 0.55), (36, 0.75), (20, 0.95)]):
        big = pointed_arch(cx, 580, 360 + grow * 2, 400 + grow, 1.2)
        m = cv.mask_poly(big)
        t2 = masonry(w, h, (int(88 * tone), int(78 * tone), int(100 * tone)), 40 + k, 26, 52)
        cv.paste_tex(t2, m)
    # rose window above the arch
    R = 196
    rcx, rcy = cx, 206
    frame = [(rcx + math.cos(a) * (R + 26), rcy + math.sin(a) * (R + 26)) for a in np.linspace(0, 2 * math.pi, 96)]
    ftex = masonry(w, h, (104, 92, 108), 55, 22, 40)
    cv.paste_tex(ftex, cv.mask_poly(frame))
    gl = rose_window(cv, rcx, rcy, R)
    cv.im.alpha_composite(gl.im)
    # gold beading ring
    cv.ell(rcx - R - 22, rcy - R - 22, rcx + R + 22, rcy + R + 22, None, outline=(214, 160, 64, 255), width=5)
    cv.ell(rcx - R - 4, rcy - R - 4, rcx + R + 4, rcy + R + 4, None, outline=(110, 74, 30, 255), width=3)
    # lancet windows & buttresses flanking
    for sgn in (-1, 1):
        for k, dx in enumerate((300, 470, 610)):
            x = cx + sgn * dx
            ar = pointed_arch(x, 480 - k * 20, 54 - k * 6, 230 - k * 30, 1.3)
            cv.poly(ar, (40, 22, 34, 255))
            inner = pointed_arch(x, 476 - k * 20, 38 - k * 5, 205 - k * 28, 1.3)
            cv.poly(inner, (230 - k * 30, 126 - k * 20, 54, 255) if k != 2 else (170, 60, 50, 255))
            cv.line([(x, 470 - k * 20), (x, 480 - k * 20 - 220 + k * 30)], (24, 12, 18, 255), 2)
        # buttress pilasters with gold capitals
        for dx in (240, 540):
            x = cx + sgn * dx
            cv.rect(x - 16, 130, x + 16, 600, (60, 52, 70, 255))
            cv.rect(x - 20, 120, x + 20, 138, (214, 160, 64, 255))
            cv.rect(x - 14, 138, x - 8, 600, (96, 86, 106, 255))
    # lotus finial above arch apex
    for a in np.linspace(-0.9, 0.9, 7):
        cv.poly([(cx, 604 - 460), (cx + math.sin(a) * 26 - 5, 604 - 460 - 34 * math.cos(a) * 0.9), (cx + math.sin(a) * 26 + 5, 604 - 460 - 34 * math.cos(a) * 0.9)], (214, 160, 64, 255))
    im = cv.out()
    # re-cut the opening so the sky layer is visible through it
    om = opening.resize((w, h), Image.Resampling.LANCZOS)
    al = ImageChops.multiply(im.split()[3], Image.eval(om, lambda v: 255 - v))
    im.putalpha(al)
    # glass glow: window luminance blooms into the wall
    glass_only = gl.out()
    lights = radial_light(w, h, rcx, rcy, 640, 560, 0.85, (1.0, 0.62, 0.30))
    lights += radial_light(w, h, cx, 560, 330, 280, 0.6, (1.0, 0.75, 0.5))
    img = grade(im, lights, ambient=(0.50, 0.46, 0.64), vignette=0.35)
    # window itself is emissive: restore its saturated colours
    g = np.asarray(glass_only).astype(np.float32)
    base = np.asarray(img).astype(np.float32)
    ga = g[..., 3:] / 255.0
    base[..., :3] = base[..., :3] * (1 - ga) + np.minimum(255, g[..., :3] * 1.08) * ga
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGBA")
    img = add_glow(img, glass_only, 26, 0.55)
    return img, (rcx, rcy)


def pagoda(cv, cx, base_y, w, tiers=3, wall=(86, 20, 28), roof=(34, 38, 52), trim=(220, 166, 64), seed=0):
    """Stacked multi-eave pagoda tower with up-swept gold-ridged roofs."""
    y = base_y
    tw = w
    for t in range(tiers):
        th = 82 - t * 8
        cv.rect(cx - tw * 0.40, y - th, cx + tw * 0.40, y, (*wall, 255))
        for k in range(5):
            x = cx - tw * 0.40 + tw * 0.80 * k / 4
            cv.rect(x - 4, y - th, x + 4, y, (*[int(c * 1.4) for c in wall], 255))
        cv.rect(cx - tw * 0.40, y - th, cx + tw * 0.40, y - th + 6, (*trim, 255))
        # window slits
        for k in range(3):
            x = cx - tw * 0.22 + tw * 0.22 * k
            cv.poly([(x - 6, y - 8), (x - 6, y - th * 0.56), (x, y - th * 0.72), (x + 6, y - th * 0.56), (x + 6, y - 8)], (250, 170, 70, 255))
        # roof (concave Chinese eave profile with up-swept tips)
        ry = y - th
        ew = tw * 0.72
        half_w = ew + 34
        prof = []
        for sv in np.linspace(0, 1, 18):
            yy_ = ry - 40 + 54 * (sv ** 1.9) - 16 * max(0.0, (sv - 0.80) / 0.20) ** 2
            prof.append((half_w * sv, yy_))
        left = [(cx - px_, py_) for px_, py_ in prof][::-1]
        right = [(cx + px_, py_) for px_, py_ in prof]
        cv.poly(left + right + [(cx + ew, ry + 14), (cx - ew, ry + 14)], (*roof, 255))
        cv.line(left + right, (*trim, 255), 3.5)
        cv.line([left[0], (cx - ew, ry + 14), (cx + ew, ry + 14), right[-1]], (*trim, 255), 3)
        for k in range(1, 5):
            f = k / 5
            cv.line([(cx - ew * (1 - f * 0.6), ry + 14 - 38 * f), (cx + ew * (1 - f * 0.6), ry + 14 - 38 * f)], (20, 22, 32, 200), 1.4)
        y = ry - 30
        tw *= 0.80
    # spire
    cv.rect(cx - 3, y - 60, cx + 3, y, (*trim, 255))
    for k, s in enumerate((16, 11, 7)):
        cv.ell(cx - s, y - 20 - k * 14 - s * 0.5, cx + s, y - 20 - k * 14 + s * 0.5, (*trim, 255))
    cv.poly([(cx, y - 96), (cx - 6, y - 62), (cx + 6, y - 62)], (*trim, 255))


def layer_mid():
    w, h = lw(PAR["mid"]), SH
    cv = Cv(w, h)
    cx = w // 2
    # gothic colonnade arcade across the hall (arches with ribs), pagoda towers rise behind side arcades
    base = 600
    for sgn, towers in ((-1, [(0.30, 3, 170), (0.12, 4, 140)]), (1, [(0.68, 3, 160), (0.88, 4, 150)])):
        for frac, tiers, tw in towers:
            pagoda(cv, int(w * frac), base - 130, tw, tiers, seed=int(frac * 100))
    # arcade
    for i in range(-6, 7):
        x = cx + 125 + i * 250
        ax = x + 125
        if abs(ax - cx) > 60:
            ar = pointed_arch(ax, base + 8, 200, 340, 1.25)
            cv.poly(ar, (96, 84, 108, 255))
            inner = pointed_arch(ax, base + 8, 160, 300, 1.25)
            cv.poly(inner, (44, 28, 54, 255))
            glow = pointed_arch(ax, base + 8, 110, 220, 1.25)
            cv.poly(glow, (74, 40, 62, 255))
        cv.rect(x - 22, base - 360, x + 22, base + 8, (84, 74, 94, 255))
        cv.rect(x - 28, base - 372, x + 28, base - 350, (214, 160, 64, 255))
        cv.rect(x - 28, base - 6, x + 28, base + 8, (60, 52, 70, 255))
    for fr in (0.30, 0.70):
        bx = int(w * fr)
        cv.poly([(bx - 22, base - 44), (bx + 22, base - 44), (bx + 14, base - 18), (bx - 14, base - 18)], (150, 110, 54, 255))
        cv.rect(bx - 24, base - 48, bx + 24, base - 42, (232, 184, 84, 255))
        cv.rect(bx - 6, base - 18, bx + 6, base + 8, (110, 82, 44, 255))
        cv.rect(bx - 20, base + 4, bx + 20, base + 12, (96, 70, 40, 255))
    # hanging crimson lanterns on chains
    for i in range(-6, 7):
        x = cx + i * 250 + 125
        cv.line([(x, 150), (x, 245 + 12 * (i % 2))], (200, 150, 60, 255), 2)
        ly = 245 + 12 * (i % 2)
        cv.ell(x - 14, ly, x + 14, ly + 44, (210, 44, 52, 255), outline=(240, 190, 84, 255), width=2)
        cv.rect(x - 8, ly - 4, x + 8, ly + 2, (240, 190, 84, 255))
        cv.line([(x, ly + 44), (x, ly + 74)], (230, 170, 70, 255), 3)
    im = cv.out()
    # use macro masonry texturing by multiplying a painterly noise
    n = fbm(w, h, 30, 4, 77)
    a = np.asarray(im).astype(np.float32)
    a[..., :3] *= (0.78 + 0.40 * n)[..., None]
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
    lights = radial_light(w, h, cx, 300, 760, 520, 0.7, (1.0, 0.62, 0.32))
    # lanterns self-lit
    return add_glow(grade(im, lights, ambient=(0.55, 0.50, 0.66), vignette=0.3), im, 14, 0.0), im


def draw_lion(cv, x, y, s, flip=1):
    """Stylised seated guardian lion on plinth (original silhouette), y = plinth top."""
    f = flip
    def P(px, py):
        return (x + f * px * s, y + py * s)
    stone = (112, 98, 84, 255)
    dark = (70, 60, 56, 255)
    # body
    cv.poly([P(-34, 0), P(-40, -34), P(-30, -66), P(-6, -86), P(18, -78), P(30, -50), P(34, -20), P(30, 0)], stone)
    # haunch
    cv.ell(x + f * (-34 * s) - 20 * s, y - 52 * s, x + f * (-34 * s) + 22 * s, y - 2 * s, dark)
    # chest + front legs
    cv.poly([P(18, -78), P(34, -50), P(40, -4), P(26, -2), P(20, -36)], dark)
    cv.poly([P(30, 0), P(30, -22), P(44, -22), P(48, 0)], stone)
    # head with mane (rosette curls)
    hx, hy = x + f * 22 * s, y - 96 * s
    for k in range(12):
        a = k / 12 * 2 * math.pi
        cv.ell(hx + math.cos(a) * 24 * s - 11 * s, hy + math.sin(a) * 22 * s - 11 * s, hx + math.cos(a) * 24 * s + 11 * s, hy + math.sin(a) * 22 * s + 11 * s, (128, 112, 90, 255), outline=(60, 50, 46, 255), width=1)
    cv.ell(hx - 20 * s, hy - 19 * s, hx + 20 * s, hy + 21 * s, stone, outline=(60, 50, 46, 255), width=1)
    # snout, brow, eyes, fangs
    cv.ell(hx + f * 4 * s - 10 * s, hy + 2 * s, hx + f * 4 * s + 10 * s, hy + 16 * s, (126, 110, 94, 255))
    for ex in (-8, 8):
        cv.ell(hx + ex * s - 3 * s, hy - 6 * s, hx + ex * s + 3 * s, hy - 1 * s, (255, 190, 80, 255))
    cv.line([(hx - 14 * s, hy - 10 * s), (hx - 3 * s, hy - 6 * s)], (40, 32, 32, 255), 2 * s)
    cv.line([(hx + 14 * s, hy - 10 * s), (hx + 3 * s, hy - 6 * s)], (40, 32, 32, 255), 2 * s)
    # plinth
    cv.rect(x - 52 * s, y, x + 52 * s, y + 18 * s, (96, 86, 98, 255))
    cv.rect(x - 60 * s, y + 18 * s, x + 60 * s, y + 40 * s, (78, 70, 82, 255))
    cv.rect(x - 60 * s, y + 18 * s, x + 60 * s, y + 22 * s, (214, 160, 64, 255))
    cv.rect(x - 66 * s, y + 40 * s, x + 66 * s, y + 52 * s, (60, 54, 66, 255))


def draw_guardian(cv, x, base, s):
    """Armoured warrior-guardian statue with lotus crest and tassets."""
    arm = (116, 104, 84, 255)
    dk = (66, 58, 52, 255)
    gold = (214, 160, 64, 255)
    cv.rect(x - 90 * s, base - 54 * s, x + 90 * s, base, (80, 72, 86, 255))
    cv.rect(x - 100 * s, base - 14 * s, x + 100 * s, base, (60, 54, 66, 255))
    cv.rect(x - 90 * s, base - 54 * s, x + 90 * s, base - 48 * s, gold)
    # legs, tassets, torso, shoulders
    cv.poly([(x - 40 * s, base - 54 * s), (x - 46 * s, base - 160 * s), (x + 46 * s, base - 160 * s), (x + 40 * s, base - 54 * s)], dk)
    cv.poly([(x - 56 * s, base - 160 * s), (x - 70 * s, base - 215 * s), (x + 70 * s, base - 215 * s), (x + 56 * s, base - 160 * s)], arm)
    cv.poly([(x - 56 * s, base - 215 * s), (x - 48 * s, base - 330 * s), (x + 48 * s, base - 330 * s), (x + 56 * s, base - 215 * s)], arm)
    for k in range(4):
        cv.line([(x - 50 * s, base - (232 + k * 24) * s), (x + 50 * s, base - (232 + k * 24) * s)], dk, 2 * s)
    cv.ell(x - 92 * s, base - 350 * s, x - 36 * s, base - 296 * s, arm, outline=dk, width=2)
    cv.ell(x + 36 * s, base - 350 * s, x + 92 * s, base - 296 * s, arm, outline=dk, width=2)
    cv.poly([(x - 92 * s, base - 316 * s), (x - 104 * s, base - 230 * s), (x - 70 * s, base - 226 * s), (x - 60 * s, base - 300 * s)], dk)
    cv.poly([(x + 92 * s, base - 316 * s), (x + 104 * s, base - 230 * s), (x + 70 * s, base - 226 * s), (x + 60 * s, base - 300 * s)], dk)
    # sword planted before body
    cv.rect(x - 4 * s, base - 360 * s, x + 4 * s, base - 60 * s, (150, 150, 168, 255))
    cv.rect(x - 24 * s, base - 270 * s, x + 24 * s, base - 260 * s, gold)
    # head + crowned lotus-flame helm
    cv.ell(x - 24 * s, base - 392 * s, x + 24 * s, base - 336 * s, (130, 116, 96, 255), outline=dk, width=2)
    cv.poly([(x - 28 * s, base - 372 * s), (x, base - 420 * s), (x + 28 * s, base - 372 * s), (x + 20 * s, base - 350 * s), (x - 20 * s, base - 350 * s)], arm)
    for k in range(5):
        a = (k - 2) * 0.42
        cv.poly([(x + math.sin(a) * 10 * s - 5 * s, base - 410 * s), (x + math.sin(a) * 36 * s, base - 440 * s - abs(k - 2) * -8 * s), (x + math.sin(a) * 10 * s + 5 * s, base - 410 * s)], gold)
    cv.rect(x - 10 * s, base - 372 * s, x + 10 * s, base - 366 * s, (30, 22, 24, 255))


def layer_row():
    w, h = lw(PAR["row"]), SH
    cv = Cv(w, h)
    base = 620
    # lions on plinths receding toward the centre (perspective scaling)
    cx = w // 2
    seq = [(-0.46, 1.25), (-0.33, 1.05), (-0.23, 0.86), (-0.15, 0.70), (-0.09, 0.56)]
    for fr, sc in seq:
        draw_lion(cv, cx + fr * w * 1.0, base - 52 * sc * 0.0 - 52 * sc - 30 * sc * 0, sc, 1)
        draw_lion(cv, cx - fr * w * 1.0, base - 52 * sc, sc, -1)
    for fr in (0.115, 0.885):
        bx = int(w * fr)
        cv.poly([(bx - 40, 540), (bx + 40, 540), (bx + 26, 590), (bx - 26, 590)], (150, 110, 54, 255))
        cv.rect(bx - 44, 534, bx + 44, 544, (232, 184, 84, 255))
        cv.rect(bx - 12, 590, bx + 12, 650, (112, 84, 46, 255))
        cv.rect(bx - 34, 640, bx + 34, 660, (84, 62, 40, 255))
        cv.rect(bx - 46, 654, bx + 46, 672, (60, 46, 36, 255))
    # guardian statues on the extreme flanks
    draw_guardian(cv, int(cx - 0.50 * w * 0.98), 640, 0.92)
    draw_guardian(cv, int(cx + 0.50 * w * 0.98), 640, 0.92)
    im = cv.out()
    n = fbm(w, h, 26, 4, 91)
    a = np.asarray(im).astype(np.float32)
    # painterly: stone tone variation + vertical weathering streaks
    streak = fbm(w, h, 8, 2, 92)
    a[..., :3] *= (0.72 + 0.50 * n)[..., None] * (0.92 + 0.14 * streak)[..., None]
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")
    lights = radial_light(w, h, cx, 340, 900, 560, 0.85, (1.0, 0.66, 0.34))
    img = grade(im, lights, ambient=(0.58, 0.52, 0.68), vignette=0.22)
    # warm rim light on the side facing the central window
    a = np.asarray(img).astype(np.float32)
    al = np.asarray(im.split()[3]).astype(np.float32) / 255.0
    for dirn in (-1, 1):
        shifted = np.roll(al, dirn * 3, axis=1)
        rim = np.clip(al - shifted, 0, 1) * (np.linspace(1, 0, w)[None, :] if dirn > 0 else np.linspace(0, 1, w)[None, :]) if False else np.clip(al - shifted, 0, 1)
        side = (np.arange(w)[None, :] < cx) if dirn < 0 else (np.arange(w)[None, :] >= cx)
        a[..., :3] += rim[..., None] * np.array([255, 170, 80], np.float32) * 0.55 * side[..., None] * 0.0
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")


def layer_floor():
    w, h = STAGE_W, SH
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    alpha = np.zeros((h, w), np.float32)
    below = yy > HORIZON
    dy = np.maximum(yy - HORIZON, 1.0)
    z = 1.0 / dy                       # perspective depth
    cxw = w / 2.0
    u = (xx - cxw) * z * 36.0           # world x
    v = z * 3400.0                      # world z
    tile = 1.0
    iu, iv = np.floor(u / tile), np.floor(v / tile)
    chk = ((iu + iv) % 2).astype(np.float32)
    fu, fv = u / tile - iu, v / tile - iv
    seam = np.minimum(np.minimum(fu, 1 - fu), np.minimum(fv, 1 - fv))
    fade = np.clip((dy - 10.0) / 70.0, 0, 1)
    grout = np.clip(1.0 - seam * 9.0, 0, 1) ** 1.5 * fade
    n = fbm(w, h, 70, 5, 123)
    marble = 0.55 + 0.45 * np.sin(n * 11.0 + 0.5)
    base_a = np.array([34, 30, 46], np.float32)
    base_b = np.array([52, 44, 64], np.float32)
    chk = 0.5 + (chk - 0.5) * fade
    col = base_a * (1 - chk[..., None]) + base_b * chk[..., None]
    col = col * (0.75 + 0.45 * marble[..., None])
    # gold inlay lines on seams
    col = col * (1 - grout[..., None] * 0.6) + np.array([196, 150, 70], np.float32) * grout[..., None] * 0.45
    # light pools: window light + brazier pools
    yn = np.clip((yy - HORIZON) / (SH - HORIZON), 0, 1)
    pool = np.exp(-((xx - cxw) / (w * 0.28)) ** 2) * np.exp(-((yn - 0.12) / 0.33) ** 2)
    col += pool[..., None] * np.array([255, 150, 70], np.float32) * 0.42
    for bx in (0.10, 0.90, 0.24, 0.76):
        p2 = np.exp(-((xx - bx * w) / 90.0) ** 2) * np.exp(-((yy - (HORIZON + 40 + (bx in (0.24, 0.76)) * -10)) / 22.0) ** 2)
        col += p2[..., None] * np.array([255, 130, 50], np.float32) * 0.5
    # glossy reflection streaks (specular on polished marble)
    refl = np.exp(-((xx - cxw) / (w * 0.07)) ** 2) * np.clip(1 - yn * 1.2, 0, 1) 
    col += refl[..., None] * np.array([255, 190, 120], np.float32) * 0.40
    # nearer = darker toward bottom, distance haze toward horizon
    col *= (0.55 + 0.45 * np.clip(1.3 - yn * 0.9, 0, 1))[..., None]
    haze = np.exp(-yn * 14.0)
    col = col * (1 - haze[..., None] * 0.6) + np.array([140, 90, 80], np.float32) * haze[..., None] * 0.6
    img[...] = col
    img = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), 'RGB').filter(ImageFilter.GaussianBlur(0.8)), np.float32)
    alpha[below] = 1.0
    out = np.concatenate([np.clip(img, 0, 255), (alpha * 255)[..., None]], axis=-1).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def layer_fg():
    w, h = lw(PAR["fg"]), SH
    cv = Cv(w, h)
    for px in (40, w - 70):
        cv.rect(px - 46, 0, px + 46, h, (26, 22, 34, 255))
        cv.rect(px - 30, 0, px - 20, h, (52, 44, 62, 255))
        cv.rect(px + 18, 0, px + 28, h, (14, 10, 20, 255))
        cv.rect(px - 60, 660, px + 60, h, (36, 30, 44, 255))
        cv.rect(px - 60, 660, px + 60, 668, (214, 160, 64, 255))
        for k in range(6):
            cv.rect(px - 52, 120 + k * 90, px + 52, 128 + k * 90, (170, 124, 52, 255))
        # crimson banner with gold fringe
        bx = px + (82 if px < w // 2 else -82)
        cv.poly([(bx - 26, 90), (bx + 26, 90), (bx + 22, 420), (bx, 456), (bx - 22, 420)], (150, 22, 40, 255))
        cv.line([(bx, 130), (bx, 380)], (230, 176, 70, 255), 3)
        cv.ell(bx - 14, 200, bx + 14, 228, None, outline=(230, 176, 70, 255), width=3)
        cv.rect(bx - 30, 84, bx + 30, 94, (214, 160, 64, 255))
    # drifting chains with lanterns at top
    for px in (260, 760, 1500, 2050):
        if px < w:
            cv.line([(px, 0), (px, 120)], (60, 50, 40, 255), 3)
            cv.ell(px - 18, 120, px + 18, 176, (190, 30, 44, 255), outline=(230, 176, 70, 255), width=2)
    im = cv.out()
    n = fbm(w, h, 24, 4, 140)
    a = np.asarray(im).astype(np.float32)
    a[..., :3] *= (0.55 + 0.6 * n)[..., None] * 0.75
    # rim light on the inner edge
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGBA")


# ------------------------------------------------------------------------ animated frame sheets
def anim_flames(n=8, fw=96, fh=170):
    sheet = Image.new("RGBA", (fw * n, fh), (0, 0, 0, 0))
    for f in range(n):
        ph = f / n * 2 * math.pi
        yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
        cx = fw / 2 + 5 * np.sin(yy / 26.0 + ph) * (1 - yy / fh)
        t = np.clip(1 - yy / fh, 0, 1)
        width = (fw * 0.34) * np.sin(np.clip(1 - t, 0, 1) * math.pi * 0.85 + 0.12) ** 0.9 * (1.0 + 0.10 * np.sin(yy / 9 + ph * 2))
        tip = np.clip(1 - np.abs(xx - cx) / np.maximum(width, 1.0), 0, 1)
        flick = 0.82 + 0.18 * np.sin(xx / 7.0 + yy / 11.0 - ph * 2)
        body = np.clip(tip * flick * (1 - (yy / fh) ** 3), 0, 1)
        core = np.clip((tip - 0.45) * 2.0, 0, 1) * body
        r = np.clip(255 * (0.7 + body), 0, 255)
        g = np.clip(70 + 190 * body ** 1.1 * (0.5 + core * 0.7), 0, 255)
        b = np.clip(20 + 220 * core ** 1.5, 0, 255)
        a = np.clip(body * 1.9, 0, 1) * 255
        sheet.paste(Image.fromarray(np.stack([r, g, b, a], -1).astype(np.uint8), "RGBA"), (f * fw, 0))
    return sheet


def anim_godrays(n=8, fw=683, fh=384):
    sheet = Image.new("RGBA", (fw * 4, fh * 2), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    cx, cy = fw * 0.5, fh * 0.20
    ang = np.arctan2(xx - cx, yy - cy + 1e-3)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    for f in range(n):
        ph = f / n * 2 * math.pi
        rays = 0.5 + 0.5 * np.sin(ang * 11 + ph) * np.sin(ang * 5.3 - ph * 2 + 1.0) * 1.0
        rays = np.clip(rays, 0, 1) ** 2.2
        rays *= 0.8 + 0.2 * np.sin(ang * 23 + ph * 3)
        fall = np.clip(1 - dist / (fh * 1.15), 0, 1) ** 1.3
        spread = np.clip(1 - np.abs(ang) / 1.15, 0, 1)
        a = np.clip(rays * fall * spread * 0.9, 0, 1)
        im = np.stack([np.full_like(a, 255), np.full_like(a, 176) - 40 * (1 - a), np.full_like(a, 96), a * 255], -1).astype(np.uint8)
        c, r = f % 4, f // 4
        sheet.paste(Image.fromarray(im, "RGBA").filter(ImageFilter.GaussianBlur(1.2)), (c * fw, r * fh))
    return sheet


def export_3d_base():
    import trimesh
    meshes = []
    floor = trimesh.creation.box(extents=(46, 0.4, 60)); floor.apply_translation((0, -0.2, 0)); meshes.append(floor)
    wall = trimesh.creation.box(extents=(46, 22, 1.5)); wall.apply_translation((0, 11, -30)); meshes.append(wall)
    for i in range(-5, 6):
        for z in (-8, -14, -20):
            col = trimesh.creation.cylinder(radius=0.7, height=14, sections=18); col.apply_translation((i * 4.2, 7, z)); meshes.append(col)
    for sx in (-1, 1):
        for z, hgt in ((-14, 16), (-22, 20)):
            for t in range(3):
                tier = trimesh.creation.box(extents=(5 - t * 1.0, 1.6, 5 - t * 1.0)); tier.apply_translation((sx * 12, hgt + t * 3.2, z)); meshes.append(tier)
        for k in range(5):
            plinth = trimesh.creation.box(extents=(2.2, 1.1, 2.2)); plinth.apply_translation((sx * (5 + k * 2.6), 0.55, -6 - k * 2.5)); meshes.append(plinth)
    scene = trimesh.util.concatenate(meshes)
    os.makedirs(DEV, exist_ok=True)
    scene.export(os.path.join(DEV, "lotus_rose_sanctum_base.obj"))
    scene.export(os.path.join(DEV, "lotus_rose_sanctum_base.glb"))


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(DEV, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    for f in os.listdir(DEV):
        if f.endswith((".png", ".mtl")) or f.endswith("rig.json"):
            os.remove(os.path.join(DEV, f))
    export_3d_base()
    write_rose_svg(os.path.join(DEV, "rose_window_vector.svg"))
    layers = {}
    layers["sky"] = layer_sky(); print("sky", flush=True)
    wall, rose = layer_wall(); layers["wall"] = wall; print("wall", flush=True)
    mid, _ = layer_mid(); layers["mid"] = mid; print("mid", flush=True)
    layers["row"] = layer_row(); print("row", flush=True)
    layers["floor"] = layer_floor(); print("floor", flush=True)
    layers["fg"] = layer_fg(); print("fg", flush=True)
    files = {}
    for k, im in layers.items():
        fn = f"layer_{k}.png"
        if im.mode == "RGB":
            im.save(os.path.join(OUT, fn), optimize=True)
        else:
            im.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).save(os.path.join(OUT, fn), optimize=True) if k in ("fg",) else im.save(os.path.join(OUT, fn), optimize=True)
        files[k] = fn
    anim_flames().save(os.path.join(OUT, "anim_flames.png"), optimize=True)
    anim_godrays().save(os.path.join(OUT, "anim_godrays.png"), optimize=True)
    meta = {
        "name": "Sanctum of the Crimson Lotus Rose", "stage_width": STAGE_W, "ground_y": GROUND, "horizon_y": HORIZON,
        "layers": [
            {"id": "sky", "file": files["sky"], "parallax": PAR["sky"], "y": 0},
            {"id": "wall", "file": files["wall"], "parallax": PAR["wall"], "y": 0},
            {"id": "godrays", "anim": "godrays", "parallax": 0.20, "blend": "add", "x": 0, "y": 20, "scale": 2.4, "alpha": 0.55},
            {"id": "floor", "file": files["floor"], "parallax": PAR["floor"], "y": 0},
            {"id": "mid", "file": files["mid"], "parallax": PAR["mid"], "y": 0},
            {"id": "row", "file": files["row"], "parallax": PAR["row"], "y": 0},
        ],
        "foreground": {"id": "fg", "file": files["fg"], "parallax": PAR["fg"]},
        "animated": {
            "flames": {"file": "anim_flames.png", "frames": 8, "cols": 8, "rows": 1, "fps": 12},
            "godrays": {"file": "anim_godrays.png", "frames": 8, "cols": 4, "rows": 2, "fps": 3},
        },
        "braziers": [
            {"layer_parallax": PAR["row"], "x": 0.115, "scale": 0.9, "y": 548}, {"layer_parallax": PAR["row"], "x": 0.885, "scale": 0.9, "y": 548},
            {"layer_parallax": PAR["mid"], "x": 0.30, "scale": 0.55, "y": 560}, {"layer_parallax": PAR["mid"], "x": 0.70, "scale": 0.55, "y": 560},
        ],
        "rose_window_center": [rose[0], rose[1]],
    }
    json.dump(meta, open(os.path.join(OUT, "stage.json"), "w"), indent=1)
    print("stage done")


if __name__ == "__main__":
    main()
