"""
Immortal Blades Tournament - Texture Refinement Pass (v0.00.0.5)

Production finishing for every procedural dev texture (characters + stages): vibrant, cinematic, painterly,
anime-illustration-grade material surfaces that stay 100 % UV-compatible with the existing meshes.

Source material
  dev-resources/texture-src/gen1_stage_stone.png   2x2: dark brick | deep obsidian brick | marble flagstone | carved sandstone
  dev-resources/texture-src/gen2_gold_silk.png     2x2: fluted gold | glazed gold roof tile | crimson satin | black velvet
  dev-resources/texture-src/gen3_hair.png          2x2: violet-black hair | crimson hair | blue-black hair | crimson corset satin
  dev-resources/texture-src/gen4_cloth.png         2x2: gothic wool | ivory pleat cloth | black patent leather | mirror steel
(AI-generated, hand-painted-style swatches; the image-generation tool has no image-input channel in this toolchain, so the
swatches are used as *material detail sources* and merged into the existing textures here instead of editing them directly.)

Rules (see ALBEDO_RULES / NORMAL_RULES):
  * texture size ratio is always preserved; 128..256 px maps are doubled (Lanczos) so the added detail has room;
  * original layout (panels, lacing, lapels, pleats, alpha masks, face painting) is kept: swatch detail is merged as
    multiplicative fine-detail / fold-shading / chroma-sheen layers, never replacing structure (except brick/marble/stone/tile
    surfaces, which are replaced by seamless mirror-tiled swatches with a luminance lock to the original exposure);
  * normal maps are rebuilt from the refined height detail and reoriented-blended onto the original tangent-space maps;
  * tiling is seamless (mirror tiling / half-offset cross-blend) and the pass is fully deterministic.

Used automatically through MaterialSpec.__post_init__ (engine3d.py); set IBT_NO_REFINE=1 to bypass.
`python3 texture_refine.py --legacy --since <epoch>` refines in place any textures in dev-resources that the v3 builders
no longer regenerate.
"""
import os
import re
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "dev-resources", "texture-src")

CELLS = {
    "dark_brick": ("gen1_stage_stone.png", 0, 0), "deep_brick": ("gen1_stage_stone.png", 0, 1),
    "marble": ("gen1_stage_stone.png", 1, 0), "statue": ("gen1_stage_stone.png", 1, 1),
    "gold_flute": ("gen2_gold_silk.png", 0, 0), "roof_tile": ("gen2_gold_silk.png", 0, 1),
    "red_silk": ("gen2_gold_silk.png", 1, 0), "velvet": ("gen2_gold_silk.png", 1, 1),
    "hair_violet": ("gen3_hair.png", 0, 0), "hair_crimson": ("gen3_hair.png", 0, 1),
    "hair_jet": ("gen3_hair.png", 1, 0), "corset_satin": ("gen3_hair.png", 1, 1),
    "wool": ("gen4_cloth.png", 0, 0), "ivory": ("gen4_cloth.png", 0, 1),
    "patent": ("gen4_cloth.png", 1, 0), "steel": ("gen4_cloth.png", 1, 1),
}
_cache = {}


# ----------------------------------------------------------------------------- helpers
def lum(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def blur(a, s):
    if a.ndim == 3:
        return ndi.gaussian_filter(a, (s, s, 0), mode="wrap")
    return ndi.gaussian_filter(a, s, mode="wrap")


def to_arr(im):
    return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def to_img(a, mode="RGB"):
    a = np.clip(a, 0, 1)
    return Image.fromarray((a * 255 + 0.5).astype(np.uint8), mode)


def resize_arr(a, w, h):
    if a.ndim == 2:
        return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((w, h), Image.LANCZOS), dtype=np.float32)
    return np.stack([resize_arr(a[..., i], w, h) for i in range(a.shape[2])], -1)


def _seam_axis(a, axis):
    n = a.shape[axis]
    t = (np.arange(n) + 0.5) / n
    w = np.sin(np.pi * t) ** 2
    shape = [1] * a.ndim
    shape[axis] = n
    w = w.reshape(shape).astype(np.float32)
    return a * w + np.roll(a, n // 2, axis=axis) * (1 - w)


def swatch(name, mx="mirror", my="mirror"):
    """Seamless-tileable float RGB swatch (mirror tiling or half-offset cross-blend per axis)."""
    key = (name, mx, my)
    if key in _cache:
        return _cache[key]
    f, r, c = CELLS[name]
    im = Image.open(os.path.join(SRC, f)).convert("RGB")
    m = 10
    cell = im.crop((c * 512 + m, r * 512 + m, (c + 1) * 512 - m, (r + 1) * 512 - m))
    a = np.asarray(cell, dtype=np.float32) / 255.0
    for axis, mode in ((1, mx), (0, my)):
        if mode == "mirror":
            a = np.concatenate([a, np.flip(a, axis)], axis=axis)
        elif mode == "blend":
            a = _seam_axis(a, axis)
    _cache[key] = a
    return a


def fit(a, w, h):
    """Fit a tileable swatch to w x h keeping the swatch aspect (crop to target aspect, never stretch)."""
    H, W = a.shape[:2]
    tw = W
    th = int(round(W * h / w))
    if th > H:
        th = H
        tw = int(round(H * w / h))
    return resize_arr(a[:th, :tw], w, h)


def grade(a, vib=0.20, contrast=0.0):
    """Vibrance: boosts low-saturation pixels more, protects already vivid ones; optional gentle S-curve."""
    L = lum(a)[..., None]
    mx, mn = a.max(-1, keepdims=True), a.min(-1, keepdims=True)
    s = (mx - mn) / (mx + 1e-3)
    out = L + (a - L) * (1 + vib * (1 - s))
    if contrast:
        out = out + contrast * (out - 0.5) * (1 - np.abs(out - 0.5) * 2)
    return np.clip(out, 0, 1)


def unsharp(a, s=1.0, amt=0.35):
    return np.clip(a + (a - blur(a, s)) * amt, 0, 1)


def color_match(S, O, c):
    """Reinhard-style per-channel transfer of swatch colours towards the original palette (c in 0..1)."""
    sm, ss = S.mean((0, 1)), S.std((0, 1)) + 1e-4
    om, os_ = O.mean((0, 1)), O.std((0, 1)) + 1e-4
    M = (S - sm) * np.clip(os_ / ss, 0.4, 2.5) + om
    return np.clip(S * (1 - c) + M * c, 0, 1)


def lum_lock(a, target_mean, lo=0.6, hi=1.6):
    cur = lum(a).mean() + 1e-4
    return np.clip(a * float(np.clip(target_mean / cur, lo, hi)), 0, 1)


def height_of(S, sigma=0.7):
    h = blur(lum(S), sigma)
    p1, p99 = np.percentile(h, 1), np.percentile(h, 99)
    return np.clip((h - p1) / (p99 - p1 + 1e-4), 0, 1)


def normal_from_height(h, strength):
    gy, gx = np.gradient(h)
    return -gx * strength, gy * strength


def decode_n(img):
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0 * 2 - 1


def encode_n(n):
    n = n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-8)
    return Image.fromarray(np.clip((n * 0.5 + 0.5) * 255 + 0.5, 0, 255).astype(np.uint8), "RGB")


def blend_normal(orig, H, strength, keep=1.0):
    """Reoriented blend: add height-derived slopes onto the original tangent-space normals."""
    w, h = orig.size
    n = decode_n(orig)
    dx, dy = normal_from_height(resize_arr(H, w, h), strength)
    xy = n[..., :2] * keep + np.stack([dx, dy], -1)
    z = np.sqrt(np.clip(1 - (xy ** 2).sum(-1), 0.05, 1))
    return encode_n(np.dstack([xy, z]))


# ----------------------------------------------------------------------------- albedo operators
def tile_replace(O, sw, c=0.25, lock=1.0, vib=0.18, mx="mirror", my="mirror"):
    """Brick / marble / stone / tile: replace by seamless swatch, locked to original exposure."""
    h, w = O.shape[:2]
    S = fit(swatch(sw, mx, my), w, h)
    S = lum_lock(color_match(S, O, c), lum(O).mean() * lock)
    return grade(S, vib)


def structure_merge(O, sw, fine=0.9, fold=0.3, chroma=0.35, fine_sigma=5.0, mx="blend", my="blend", protect_bright=False):
    """Keep original layout; merge swatch micro-detail, fold shading and chroma sheen multiplicatively."""
    h, w = O.shape[:2]
    S = fit(swatch(sw, mx, my), w, h)
    Ls = lum(S) + 1e-3
    fine_r = np.clip(Ls / (blur(Ls, fine_sigma * w / 512.0) + 1e-3), 0.5, 1.8)
    ml = blur(Ls, 1.5)
    fold_r = np.clip(ml / ml.mean(), 0.35, 2.0)
    chroma_r = np.clip(S / Ls[..., None], 0.3, 2.5)
    chroma_r = chroma_r / (chroma_r.mean((0, 1), keepdims=True) + 1e-4)
    out = O * (fine_r ** fine)[..., None] * (fold_r ** fold)[..., None]
    out = out * (1 - chroma + chroma * np.clip(chroma_r, 0.5, 1.8))
    if protect_bright:  # keep shirts / collars / pale trim clean: fade the weave out on bright areas
        k = (1 - np.clip((lum(O) - 0.28) / 0.25, 0, 1) * 0.92)[..., None]
        out = O * (1 - k) + out * k
    return grade(np.clip(out, 0, 1), 0.16)


def hair_merge(O, sw, gain=0.9):
    """Strand-flow detail without the baked ring (the shader owns the angel ring): rows are mean-normalised."""
    h, w = O.shape[:2]
    S = fit(swatch(sw, "mirror", "blend"), w, h)
    rowmean = ndi.gaussian_filter(S.mean(1, keepdims=True), (3, 0, 0))
    Sn = np.clip(S / (rowmean + 1e-3), 0.3, 2.4)
    Sn = Sn / Sn.mean((0, 1), keepdims=True)
    return grade(np.clip(O * (Sn ** gain), 0, 1), 0.28)


# ----------------------------------------------------------------------------- albedo rules
def A_face(O):
    # painted face maps are template-calibrated: only a gentle vibrance pass + micro-crisp (no structural change)
    return unsharp(grade(O, 0.12, 0.03), 1.1, 0.30)


ALBEDO_RULES = [
    (r"^dark_stone$", lambda O: tile_replace(O, "dark_brick", 0.22, 1.12)),
    (r"^deep_stone$", lambda O: tile_replace(O, "deep_brick", 0.22, 1.10)),
    (r"^floor_marble$", lambda O: tile_replace(O, "marble", 0.18, 1.10, mx="blend", my="blend")),
    (r"^statue_stone$", lambda O: tile_replace(O, "statue", 0.40, 1.0, 0.14, mx="blend", my="blend")),
    (r"^gilded_gold$", lambda O: tile_replace(O, "gold_flute", 0.0, 1.0, 0.12, mx="mirror", my="blend")),
    (r"^hair_black$", lambda O: hair_merge(O, "hair_violet")),
    (r"^hair_crimson$", lambda O: hair_merge(O, "hair_crimson")),
    (r"^hair_jet$", lambda O: hair_merge(O, "hair_jet")),
    (r"^crimson_corset$", lambda O: structure_merge(O, "corset_satin", 1.0, 0.55, 0.30)),
    (r"^crimson_train$", lambda O: structure_merge(O, "red_silk", 0.9, 0.55, 0.35)),
    (r"^(gothic_blazer|blazer_torso)$", lambda O: structure_merge(O, "wool", 1.0, 0.20, 0.30, protect_bright=True)),
    (r"^pleated_skirt$", lambda O: structure_merge(O, "ivory", 0.9, 0.25, 0.12)),
    (r"^naginata_blade$", lambda O: structure_merge(O, "steel", 0.7, 0.35, 0.25)),
    (r"^face(_\w+)?$", A_face),
]

# normal / displacement rules: (regex, swatch, strength, keep-original, mx, my)
NORMAL_RULES = [
    (r"^cathedral_stone$", "dark_brick", 3.0, 1.0, "mirror", "mirror"),
    (r"^pagoda_gold$", "gold_flute", 2.4, 1.0, "mirror", "blend"),
    (r"^(black_velvet|puff_sleeve)$", "velvet", 1.6, 1.0, "blend", "blend"),
    (r"^(crimson_silk|crimson_ribbon|crimson_tassel)$", "red_silk", 1.6, 1.0, "blend", "blend"),
    (r"^crimson_train$", "red_silk", 1.3, 1.0, "blend", "blend"),
    (r"^gothic_black_cloth$", "velvet", 1.4, 1.0, "blend", "blend"),
    (r"^(blazer_dark|blazer_sleeve|blazer_torso|gothic_blazer)$", "wool", 1.8, 1.0, "blend", "blend"),
    (r"^crimson_corset$", "corset_satin", 1.2, 1.0, "blend", "blend"),
    (r"^(patent_leather|loafer_leather)$", "patent", 1.0, 1.0, "blend", "blend"),
    (r"^hair_black$", "hair_violet", 1.3, 1.0, "mirror", "blend"),
    (r"^hair_crimson$", "hair_crimson", 1.3, 1.0, "mirror", "blend"),
    (r"^hair_jet$", "hair_jet", 1.3, 1.0, "mirror", "blend"),
    (r"^ivory_pleat_skirt$", "ivory", 1.4, 1.0, "blend", "blend"),
    (r"^(naginata_blade|scythe_blade)$", "steel", 0.7, 1.0, "blend", "blend"),
]
# surfaces whose normal map is rebuilt entirely from the matching refined swatch height (tile layout changed)
STONE_NORMAL = {"dark_stone": ("dark_brick", 4.5), "deep_stone": ("deep_brick", 4.5), "floor_marble": ("marble", 3.2),
                "statue_stone": ("statue", 3.6), "gilded_gold": ("gold_flute", 3.4)}
# per-surface tiling modes for the rebuilt-from-height normals (must match the albedo above)
STONE_TILING = {"dark_stone": ("mirror", "mirror"), "deep_stone": ("mirror", "mirror"), "floor_marble": ("blend", "blend"),
                "statue_stone": ("blend", "blend"), "gilded_gold": ("mirror", "blend")}


def refine(name, kind, img):
    """Refine one texture (PIL image) by material name + kind ('albedo'|'normal'|'displacement'|'roughspec')."""
    if img is None or os.environ.get("IBT_NO_REFINE"):
        return img
    base = re.sub(r"_(albedo|normal|displacement|roughspec)$", "", name)
    w0, h0 = img.size
    big = (w0 >= 128 and h0 >= 128 and max(w0, h0) <= 256)
    tw, th = (w0 * 2, h0 * 2) if big else (w0, h0)

    if kind == "albedo":
        if base == "scythe_blade" and w0 == 1:
            return _scythe_gradient(img)
        if min(w0, h0) < 16:
            return img
        alpha = img.getchannel("A") if img.mode == "RGBA" else None
        rgb = img.convert("RGB")
        if big:
            rgb = rgb.resize((tw, th), Image.LANCZOS)
            alpha = alpha.resize((tw, th), Image.LANCZOS) if alpha is not None else None
        fn = next((f for pat, f in ALBEDO_RULES if re.match(pat, base)), None)
        if fn is None:
            if alpha is not None or min(w0, h0) < 64:
                return img
            fn = lambda O: grade(O, 0.14)  # noqa: E731
        out = to_img(fn(to_arr(rgb)))
        if alpha is not None:
            out = out.convert("RGBA")
            out.putalpha(alpha)
        return out

    if kind == "normal":
        if min(w0, h0) < 16:
            return img
        if base in STONE_NORMAL:
            sw, st = STONE_NORMAL[base]
            H = height_of(fit(swatch(sw, *STONE_TILING[base]), tw, th), 1.3)
            nx, ny = normal_from_height(H, st)
            return encode_n(np.dstack([nx, ny, np.ones_like(nx)]))
        for pat, sw, st, keep, mx, my in NORMAL_RULES:
            if re.match(pat, base):
                src = img.convert("RGB").resize((tw, th), Image.LANCZOS) if big else img
                return blend_normal(src, height_of(fit(swatch(sw, mx, my), tw, th), 1.0), st, keep)
        return img

    if kind == "displacement":
        for pat, sw, st, keep, mx, my in NORMAL_RULES:
            if re.match(pat, base):
                a = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
                if big:
                    a = resize_arr(a, tw, th)
                H = height_of(fit(swatch(sw, mx, my), tw, th), 1.2)
                return to_img(0.88 * a + 0.12 * H, "L")
        return img

    if kind == "roughspec":
        sws = {"hair_black": "hair_violet", "hair_crimson": "hair_crimson", "hair_jet": "hair_jet",
               "crimson_corset": "corset_satin"}
        if base in sws and min(w0, h0) >= 128:
            a = resize_arr(to_arr(img), tw, th)
            L = blur(lum(fit(swatch(sws[base], "mirror", "blend"), tw, th)), 1.2)
            r = np.clip(L / (blur(L, 10) + 1e-3), 0.6, 1.5)
            a[..., 0] = np.clip(a[..., 0] * (0.86 + 0.28 * (r - 0.6) / 0.9), 0, 1)
            return to_img(a)
        return img
    return img


def _scythe_gradient(img):
    """1 x N cutting-edge gradient -> 32 x N brushed mirror-steel strip (same v mapping, tiny streak variation in u)."""
    a = np.repeat(to_arr(img), 32, axis=1)  # (N, 32, 3)
    L = lum(fit(swatch("steel", "blend", "blend"), 32, a.shape[0]))
    r = np.clip(L / (blur(L, 6) + 1e-3), 0.85, 1.15)
    return to_img(grade(a * r[..., None], 0.2))


# ----------------------------------------------------------------------------- MaterialSpec hook
def refine_material(m):
    if getattr(m, "_refined", False) or os.environ.get("IBT_NO_REFINE"):
        return
    n = m.name.replace(" ", "_")
    if m.albedo_img is not None:
        m.albedo_img = refine(n, "albedo", m.albedo_img)
    if m.normal_img is not None:
        m.normal_img = refine(n, "normal", m.normal_img)
    if m.disp_img is not None:
        m.disp_img = refine(n, "displacement", m.disp_img)
    if m.spec_img is not None:
        m.spec_img = refine(n, "roughspec", m.spec_img)
    m._refined = True


# ----------------------------------------------------------------------------- legacy in-place mode
def refine_legacy(dirs, since):
    """Refine textures not regenerated by the current builders (mtime < since) in place."""
    n = 0
    for d in dirs:
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            m = re.match(r"^(.*)_(albedo|normal|displacement|roughspec)\.png$", f)
            if not m or os.path.getmtime(p) >= since:
                continue
            img = Image.open(p)
            img.load()
            out = refine(m.group(1), m.group(2), img)
            if out is not img:
                out.save(p, optimize=True)
                n += 1
                print("  legacy refined", f, img.size, "->", out.size, flush=True)
    return n


if __name__ == "__main__":
    import glob
    import time
    if "--legacy" in sys.argv:
        since = float(sys.argv[sys.argv.index("--since") + 1]) if "--since" in sys.argv else time.time() - 3600
        dirs = glob.glob(os.path.join(ROOT, "dev-resources", "models", "*", "textures")) + \
            glob.glob(os.path.join(ROOT, "dev-resources", "stages", "*", "textures"))
        print("legacy textures refined:", refine_legacy(dirs, since))
