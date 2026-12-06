"""
Stage 2 - RIBCAGE OF THE EMBER COLOSSUS  (concept/stages.zip sheet-02: lava cavern, six-armed basalt deity, rib arches)

Layers (parallax):  sky 0.04 | far 0.12 (burnt temple, colossus, lava plain) | smoke/heat overlays | floor 1.0 (cracked
basalt over lava) | mid 0.34 (giant rib arches, crags, lava falls) | row 0.68 (black lotus, crags, fire jets) | fg 1.38.
Step 1 3D base  -> C++ renderer with emissive lava-seam pass.   Step 2 vector -> lava falls, halo ring, ember sparks.
Step 3 brush    -> painterly() + glaze strokes.                 Step 4 post -> grade, smoke haze, vignette.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from stage_kit import *          # noqa: E402,F401
from stage_props import *        # noqa: E402,F401

st = Stage("ember_rib_sanctum", "Ribcage of the Ember Colossus", 2)
st.default_lights = lights((-0.35, 0.55, 0.75), (0.95, 0.52, 0.40), (0.0, 0.25, -0.9), (1.6, 0.62, 0.20),
                           (0.10, 0.07, 0.12), (0.85, 0.30, 0.08))
FZ = -30.0                     # far edge of the playable floor slab
LAVA = (0.95, 0.34, 0.07)

# ---------------------------------------------------------------- materials / textures
mats, emis = {}, {}


def lava_mat(name, seed, pal, crack_w, gain, cracks=1.0, **kw):
    s = surface(seed, pal, 256, cracks=cracks, crack_w=crack_w, bump=4.0)
    mats[name] = M(name, s, **kw)
    emis[name] = (emit_map(s[2], LAVA, gain), (1.0, 1.0, 1.0))
    return s


lava_mat("lava_floor", 11, [(24, 18, 20), (52, 41, 40), (92, 72, 66)], 0.017, 1.15, base=(0.9, 0.82, 0.8),
         rough=0.55, rim_s=0.3, n_s=0.9)
lava_mat("lava_plain", 12, [(22, 12, 11), (44, 24, 20), (84, 46, 36)], 0.035, 1.3, base=(0.9, 0.7, 0.6), rough=0.5,
         rim_s=0.2)
lava_mat("basalt", 13, [(18, 13, 17), (44, 34, 38), (88, 70, 72), (130, 104, 100)], 0.010, 0.8, cracks=0.9,
         base=(0.95, 0.9, 0.9), rough=0.6, rim=(1, 0.5, 0.2), rim_s=0.6, n_s=0.9)
lava_mat("colossus_stone", 14, [(40, 34, 38), (88, 76, 76), (140, 120, 112), (186, 160, 140)], 0.010, 0.75, cracks=0.95,
         base=(1.0, 0.92, 0.88), rough=0.5, rim=(1, 0.55, 0.22), rim_s=0.75, n_s=0.9)
bone = surface(15, [(34, 30, 40), (82, 76, 90), (150, 140, 150), (210, 196, 190)], 256, bump=2.0, stripes=3)
mats["bone_black"] = M("bone_black", bone, base=(0.95, 0.92, 0.98), rough=0.3, metal=0.12, rim=(1, 0.5, 0.2), rim_s=0.9,
                       spec=(1, 0.8, 0.6), shadow=(0.22, 0.18, 0.30), n_s=0.5)
burnt = surface(16, [(14, 10, 10), (34, 24, 22), (70, 48, 40)], 256, stripes=6, bump=3.0)
mats["pagoda_wood"] = M("pagoda_wood", burnt, base=(0.85, 0.8, 0.8), rim=(1, 0.5, 0.2), rim_s=0.8)
mats["pagoda_roof"] = M("pagoda_roof", surface(17, [(10, 8, 10), (28, 22, 26), (58, 46, 48)], 256, bricks=14, bump=3.5),
                        base=(0.9, 0.85, 0.85), rim=(1, 0.55, 0.25), rim_s=0.8, metal=0.1)
mats["gold_trim"] = M("gold_trim", None, base=(0.55, 0.38, 0.16), metal=0.9, rough=0.3, rim_s=0.8)
mats["void"] = M("void", None, base=(0.01, 0.005, 0.01), rim_s=0.0, spec=(0, 0, 0))
mats["lotus_petal"] = M("lotus_petal", None, base=(0.10, 0.045, 0.07), shadow=(0.08, 0.03, 0.06), rough=0.25, metal=0.2,
                        rim=(1.0, 0.45, 0.15), rim_s=1.4, spec=(1, 0.6, 0.3))
mats["lotus_core"] = E("lotus_core", (1.0, 0.55, 0.15))
mats["lava_fall"] = E("lava_fall", (1.0, 0.5, 0.12))
mats["lava_pool"] = E("lava_pool", (1.0, 0.4, 0.08))
emis["lotus_core"] = (None, (1.4, 0.7, 0.2))
emis["lava_pool"] = (None, (0.5, 0.16, 0.04))
emis["lava_fall"] = (None, (1.0, 0.5, 0.1))
st.save_textures(mats)


def fbm1d(w, seed, sig, amp=1.0):
    r = np.random.default_rng(seed).standard_normal(w + 8 * int(sig)).astype(np.float32)
    r = ndi.gaussian_filter1d(r, sig)[4 * int(sig): 4 * int(sig) + w]
    return r / (np.abs(r).max() + 1e-6) * amp


# ---------------------------------------------------------------- sky : cavern backdrop (opaque)
def sky_base(w):
    a = vgrad(w, 768, [(0, (8, 5, 14)), (0.32, (28, 11, 20)), (0.62, (118, 36, 18)), (0.84, (205, 82, 24)), (1.0, (242, 128, 38))])
    a = add_glow(a, w * 0.5, 420, w * 0.42, 340, (255, 138, 44), 0.72, 1.55)
    # Soft volcanic ash clouds backlit by magma glow (smooth anime clouds, no noise)
    crgb, ca = shinkai_clouds(w, 768, 5, y_base=430, height=250, sun_x=w * 0.5,
                              lit=(225, 110, 46), mid=(96, 36, 32), shd=(26, 14, 22), puffs=18, spread=1.35, rim_boost=0.35)
    a = a * (1.0 - 0.58 * ca[..., None]) + crgb * (0.58 * ca[..., None])
    x = np.arange(w)
    edge = 98 + 52 * fbm1d(w, 3, 75) + 56 * np.abs(np.sin(x / 47.0)) ** 4 + 28 * np.abs(np.sin(x / 21.0 + 1.8)) ** 6
    yy = np.arange(768)[:, None]
    m = np.clip((edge[None, :] - yy) / 4.0, 0, 1)
    rimv = np.clip(1 - np.abs(edge[None, :] - yy) / 10.0, 0, 1) ** 2
    a = a * (1 - m[..., None]) + np.array((9, 6, 13), np.float32) * m[..., None]
    a += rimv[..., None] * np.array((195, 76, 26), np.float32) * 0.65
    return to_rgba(a)


def sky_post(im):
    return vignette(grade(im, gain=(1.02, 0.96, 0.96), sat=1.12, contrast=1.06), 0.30, tint=(8, 3, 8))


st.layer("sky", 0.04, base=sky_base, post=sky_post, opaque=True, seed=2)

# ---------------------------------------------------------------- far : burnt temple, colossus, lava plain, cavern walls
far = []
far += floor_plane(-190, 190, -150, FZ - 0.01, 0.07, "lava_plain")
far += place(p_pagoda(3, 9.0, "pagoda_wood", "pagoda_roof", "gold_trim", 1.6, 0.6), 0, 0, -78, 3.4)
for s in (-1, 1):
    for k, px in enumerate((10, 15)):
        far += place(p_column(9.5, 0.62, "basalt", broken=0.0 if k == 0 else 0.35), s * (px + 8), 0, -62)
far += place(p_colossus("colossus_stone", "colossus_stone"), 0, -0.5, -50, 3.7)
far += p_crag((0, 2, -56), (10, 3.5, 6), 71, "basalt", 0.6)       # lava-lit rubble at the colossus feet
for s in (-1, 1):
    far += p_crag((s * 62, 18, -75), (22, 38, 16), 81 + int(s), "basalt", 0.7, 0.34)
    far += p_crag((s * 40, 8, -68), (14, 16, 10), 85 + int(s), "basalt", 0.7, 0.34)
    far += p_crag((s * 27, 3, -58), (9, 6, 7), 91 + int(s), "basalt", 0.6, 0.3)
for k, x in enumerate(np.linspace(-95, 95, 13)):
    far += p_stalactite(x, 84 + 3 * math.sin(k), -85 + 6 * math.cos(k * 2), 50 + 12 * abs(math.sin(k * 1.7)), 4.2 + 1.2 * abs(math.cos(k)), "basalt")
far += [mk(box(0, 0.02, -82, 70, 0.04, 10), "lava_pool")]            # glowing lava lake behind the temple


def far_vec(V, c):
    px = c["px"]
    # lava falls (tapered stroke + halo) pouring from the cavern ceiling
    for k, (x, z, top) in enumerate([(-42, -66, 40), (-27, -72, 42), (27, -72, 42), (42, -66, 40)]):
        pts = []
        for f in np.linspace(0, 1, 18):
            pts.append(px((x + math.sin(f * 7 + k) * 0.5, top * (1 - f) + 1.0 * f, z)))
        V.taper(pts, 38, 22, (255, 70, 20, 40))
        V.taper(pts, 20, 12, (255, 120, 30, 110))
        V.taper(pts, 9, 5, (255, 200, 90, 235))
        for f in (0.2, 0.5, 0.8):                         # droplets
            q = px((x + 0.2, top * (1 - f), z))
            V.poly([(q[0] - 3, q[1]), (q[0], q[1] - 8), (q[0] + 3, q[1]), (q[0], q[1] + 6)], (255, 190, 80, 220))
    # halo ring behind the colossus
    cx, cy = px((0, 12.5, -52))
    ring = [(cx + math.cos(a) * 190, cy + math.sin(a) * 190) for a in np.linspace(0, 6.283, 90)]
    V.line(ring + ring[:1], (255, 150, 50, 70), 14)
    V.line(ring + ring[:1], (255, 210, 120, 150), 3)
    ring2 = [(cx + math.cos(a) * 214, cy + math.sin(a) * 214) for a in np.linspace(0, 6.283, 90)]
    V.line(ring2 + ring2[:1], (255, 120, 40, 90), 2)


def far_post(im):
    im = ground_haze(im, (150, 50, 20), 0.35, 440, 520)
    return vignette(grade(im, gain=(1.02, 0.96, 0.96), contrast=1.08), 0.25, tint=(8, 2, 4))


st.layer("far", 0.12, far, mats, emissive=emis, vec=far_vec, vec_bloom=0.45, post=far_post, seed=3, emi_gain=1.20,
         accent=lambda im: rim_accent(im, (255, 132, 54), 170, 3, 16, 40, -35, 0.34, 9))

st.overlay("heat_glow", "pulse", 0.12, "add", 0.8, y=60)
pulse_sheet(os.path.join(st.out, "anim_pulse.png"), color=(255, 100, 30), band=0.62, thickness=0.2)
st.anim("pulse", "anim_pulse.png", 6, 3, 2, 3)

# ---------------------------------------------------------------- floor : cracked basalt plates over lava
fl = floor_plane(-80, 80, FZ, 16, 0.075, "lava_floor", 2, 2)
fl += p_rubble(26, (-26, 26, -26, 8), 11, "basalt", (0.18, 0.5))
y_edge = int(sc.proj((0, 0, FZ), layer_width(1.0))[1]) - 2


def floor_base(w):
    a = np.zeros((768, w, 4), np.float32)
    a[y_edge:, :, :3] = (55, 20, 10)
    a[y_edge:, :, 3] = 255
    return Image.fromarray(a.astype(np.uint8), "RGBA")


def floor_post(im):
    im = ground_haze(im, (190, 60, 20), 0.28, y_edge, y_edge + 70)
    return vignette(grade(im, gain=(1.0, 0.95, 0.95), sat=1.1, contrast=1.1), 0.3, tint=(8, 2, 4))


st.layer("floor", 1.0, fl, mats, base=floor_base, emissive=emis, post=floor_post, opaque=True, band=(y_edge, 768),
         seed=4, emi_gain=1.25, bloom=((5, 0.6), (18, 0.55)),
         paint_kw=dict(passes=[(14, 40, 1.1), (7, 22, 1.3), (3.5, 12, 0.9)], base_angle=-8.0))

# ---------------------------------------------------------------- mid : giant rib arches, crags, lava falls
mid = []
for s in (-1, 1):
    arch = p_rib_arch(17.0, math.pi * 0.5 - 0.15, math.pi * 1.5 + 0.35, 13, "bone_black", 0.5, 2.6)
    mid += place(arch, s * 17, 2.2, -30, 1.0, 0.0, flip=(s > 0))
    mid += p_crag((s * 31, 3, -24), (6, 6, 5), 101 + int(s), "basalt", 0.6)
    mid += p_crag((s * 40, 8, -34), (8, 16, 7), 111 + int(s), "basalt", 0.6)
    mid += place(p_lotus(2.2, "lotus_petal", "lotus_core"), s * 9, 0.05, -22, 1.0)
for k, x in enumerate((-26, -14, 15, 28)):
    mid += p_stalactite(x * 1.2, 50, -24, 24 + 8 * (k % 2), 2.0, "basalt")


def mid_vec(V, c):
    px = c["px"]
    for k, (x, z, top) in enumerate([(-34, -38, 36), (34, -38, 36)]):
        pts = [px((x + math.sin(f * 6 + k) * 0.4, top * (1 - f), z)) for f in np.linspace(0, 1, 16)]
        V.taper(pts, 22, 11, (255, 70, 20, 50))
        V.taper(pts, 11, 6, (255, 130, 30, 140))
        V.taper(pts, 5, 2.5, (255, 215, 110, 240))
    # glowing vertebra highlights on the rib arches (crisp vector edge light)
    for s in (-1, 1):
        for a in np.linspace(math.pi * 0.52, math.pi * 1.45, 14):
            q = px((s * 21 + (-s) * 15 * math.cos(a) * -1 * -1, 3.2 + 15 * math.sin(a), -30))
            V.poly([(q[0] - 2, q[1] - 5), (q[0] + 2, q[1] - 5), (q[0] + 1, q[1] + 5), (q[0] - 1, q[1] + 5)], (255, 150, 60, 90))


def mid_post(im):
    im = ground_haze(im, (160, 55, 20), 0.2, 470, 560)
    return grade(im, gain=(1.0, 0.96, 0.96), contrast=1.07)


st.layer("mid", 0.34, mid, mats, emissive=emis, vec=mid_vec, vec_bloom=0.42, post=mid_post, seed=5, emi_gain=1.18,
         accent=lambda im: rim_accent(im, (255, 136, 56), 200, 3, 16, 40, -30, 0.32, 11))

# ---------------------------------------------------------------- row : black lotuses, crags, fire jets
zf = -40.0                      # row-layer depth anchor (kept at the reviewed layout)
row = []
for k, (x, z, s) in enumerate([(-11, zf - 6, 2.9), (-4.5, zf - 11, 2.2), (5, zf - 10, 2.4), (12, zf - 6, 3.1), (-17, zf - 12, 2.5), (18, zf - 12, 2.6)]):
    row += place(p_lotus(s, "lotus_petal", "lotus_core"), x, 0.04, z)
    row += [mk(ellipsoid((x, 0.03, z), (1.3 * s, 0.03, 1.3 * s), 14, 4), "lava_pool")]
for s in (-1, 1):
    row += p_crag((s * 19, 2.0, zf - 8), (4.5, 4, 4), 121 + int(s), "basalt", 0.5, 0.32)
    row += p_crag((s * 24, 5.0, zf - 12), (5, 10, 5), 131 + int(s), "basalt", 0.6, 0.32)


def row_vec(V, c):
    px = c["px"]
    for k in range(14):                                   # sparks / embers frozen in the air (vector facets)
        x, y = px((-18 + k * 2.7 + math.sin(k * 3.1) * 2, 2 + (k * 1.9) % 9, zf - 8 - (k % 3) * 3))
        V.poly([(x, y - 5), (x + 3, y), (x, y + 5), (x - 3, y)], (255, 170, 70, 210))


st.layer("row", 0.68, row, mats, emissive=emis, vec=row_vec, seed=6, emi_gain=1.2,
         post=lambda im: grade(im, gain=(1.02, 0.96, 0.96), contrast=1.08),
         accent=lambda im: rim_accent(im, (220, 120, 52), 160, 3, 16, 40, -25, 0.30, 13))
flame_sheet(os.path.join(st.out, "anim_flames.png"), 96, 170, 8, core=(255, 240, 170), mid=(255, 120, 30), outer=(170, 30, 10), seed=3, width=0.85, lean=0.25)
st.anim("flames", "anim_flames.png", 8, 8, 1, 12)
for (x, z) in [(-8, zf - 5), (8, zf - 5), (-15, zf - 13), (16, zf - 14)]:
    st.emitter("flames", 0.68, (x, 0.0, z), 1.25, after="row")
smoke = mist_sheet(os.path.join(st.out, "anim_smoke.png"), color=(40, 14, 12), seed=7, density=0.5, band=(0.4, 0.5))
st.anim("smoke", "anim_smoke.png", 6, 3, 2, 3)
st.overlay("smoke", "smoke", 0.5, "alpha", 0.55, y=0)

# ---------------------------------------------------------------- foreground : black crags + dripping stalactites
fg = []
for s in (-1, 1):
    fg += p_crag((s * 10.5, -1, 6), (3.2, 4.5, 3), 141 + int(s), "basalt", 0.5, 0.4)
    fg += p_crag((s * 12.5, 2, 4), (2.6, 8, 3), 151 + int(s), "basalt", 0.6, 0.4)
for k, x in enumerate((-12, -8, 8, 12)):
    fg += p_stalactite(x, 26, 2, 11 + 4 * (k % 3), 0.9, "basalt")
st.foreground(meshes=fg, mats=mats, emissive=emis, lights_=lights((0, 0.4, 0.9), (0.3, 0.16, 0.14), (0, 0.3, -0.9), (1.4, 0.5, 0.18),
                                                                     (0.07, 0.05, 0.08), (0.6, 0.2, 0.05)), seed=7,
              post=lambda im: grade(im, gain=(0.7, 0.66, 0.68)))

st.particles(kind="ember", count=80, colors=[[255, 168, 70], [255, 110, 60], [255, 70, 40]], speed=[25, 85], size=[1.0, 3.4], sway=34)
st.particles(kind="ash", count=36, colors=[[96, 80, 80], [70, 60, 62]], speed=[12, 30], size=[1.0, 2.4], sway=18)
st.finish(label="RIBCAGE OF THE EMBER COLOSSUS", accent=[255, 120, 40], shadow=[8, 3, 4], music_hint="black_lotus")
