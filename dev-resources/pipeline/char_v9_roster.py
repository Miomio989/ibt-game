"""
Immortal Blades Tournament — Characters v9 Roster Completion (Fighters 11..17 -> Full 17-Fighter Roster!):
  Batch A:
   11. Jo A-young    (조아영) — Prism Moth Star-Mage             (concept/characters.zip -> 9.png)
   12. Moon Ga-ram   (문가람) — Obsidian Flame Greatsword Knight  (concept/characters.zip -> 11.jpg)
   13. Jang So-yeon  (장소연) — Solar Talwar Temple Dancer        (concept/characters.zip -> 12.jpg)
   14. Yoo Eun-chae  (유은채) — Ivory Winged-Heel Recurve Archer  (concept/characters.zip -> 13.jpg)
  Batch B:
   15. Heo Ji-hye    (허지혜) — Starlight Sabre Cyber-Idol Duelist (concept/characters.zip -> 14.jpg)
   16. Cha Hye-jin   (차혜진) — Sapphire Veil Scimitar Dancer      (concept/characters.zip -> 15.jpg)
   17. Oh Se-ryeong  (오세령) — Celadon Talisman Trident Miko      (concept/characters.zip -> 16.jpg)

Built on Unified Catmull-Clark SubD anatomy (Base v9/v10 smooth shoulders/iliac curves, barefoot/sandal/geta
footwear, iso-contour smooth hems, PaintTool SAI multi-expression faces, dual-side Angel-Ring Pixiv hair,
Garment Kit v2 double-layer lined cloth, and full 30-bone mocap-v1 + DQS + PBD physics rig).
"""
import math
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import engine3d as e3d
import garment_kit as gk
import mesh_subd
from char_models import create_humanoid_skeleton
from char_v5 import (
    _build_grid_mesh,
    _build_sai_hair_ribbon,
    _build_sculpted_hair_crown,
    _scale_hair_parts_for_head,
    _single_weights,
    build_pixiv_head_v5,
    make_blade_texture,
    make_patent_leather_maps,
    make_sai_hair_texture,
)
from char_v7_roster import _add_face_expressions
from char_v8_roster import _hair_lock, make_silver_filigree_armor_texture


# ============================================================================
# SHARED GEOMETRY & TEXTURE HELPERS
# ============================================================================

def _build_5pt_star(cx: float, cy: float, cz: float, r_out: float, r_in: float, half_thick: float,
                    bone_idx: int, mat_name: str, name: str, yaw_deg: float = 0.0) -> e3d.MeshPart:
    """Crisp faceted 3D 5-pointed star (front & back pyramids sharing 10 perimeter points -> jewel bevel reads!)."""
    pts_2d = []
    for k in range(10):
        ang = math.radians(90.0 + k * 36.0)
        r = r_out if (k % 2 == 0) else r_in
        pts_2d.append((math.cos(ang) * r, math.sin(ang) * r))

    ry = math.radians(yaw_deg)
    cyw, syw = math.cos(ry), math.sin(ry)

    def xform(lx, ly, lz):
        return (cx + lx * cyw + lz * syw, cy + ly, cz - lx * syw + lz * cyw)

    verts = [xform(0.0, 0.0, half_thick), xform(0.0, 0.0, -half_thick)]
    uvs = [(0.5, 0.5), (0.5, 0.5)]
    for lx, ly in pts_2d:
        verts.append(xform(lx, ly, 0.0))
        uvs.append((0.5 + lx / (2.0 * r_out), 0.5 - ly / (2.0 * r_out)))

    tris = []
    for k in range(10):
        kn = (k + 1) % 10
        v0 = 2 + k
        v1 = 2 + kn
        tris.append([0, v0, v1])  # front face
        tris.append([1, v1, v0])  # back face

    va = np.asarray(verts, np.float32)
    ua = np.asarray(uvs, np.float32)
    ta = np.asarray(tris, np.int32)
    bi, bw = _single_weights(len(va), bone_idx)
    ao = np.full((len(va),), 0.96, np.float32)
    ao[2::2] = 1.0
    ao[3::2] = 0.84
    return e3d.MeshPart(name, va, ua, ta, mat_name, bi, bw, ao=ao)


def _add_bracer_tube(parts: List[e3d.MeshPart], skel: e3d.Skeleton, side: float, t0: float, t1: float,
                     rad_scale: float, mat_name: str, name: str, bands: int = 0, band_mat: str = ""):
    """Conformal sculpted forearm bracer/vambrace hugging upper forearm -> wrist."""
    sn = "l" if side > 0 else "r"
    b_fa = skel.name_to_idx[f"forearm_{sn}"]
    b_hd = skel.name_to_idx[f"hand_{sn}"]
    p_el = np.array(skel.bones[b_fa].head, np.float32)
    p_wr = np.array(skel.bones[b_hd].head, np.float32)
    pts = []
    for k in range(5):
        u = k / 4.0
        t = t0 + (t1 - t0) * u
        p = p_el * (1.0 - t) + p_wr * t
        r = (0.041 * (1.0 - t) + 0.030 * t) * rad_scale
        pts.append((p, r, r * 0.96, u, 0.0))
    bv, bu, bt = e3d.build_lofted_tube(pts, n_seg=18)
    bi, bw = _single_weights(len(bv), b_fa)
    parts.append(e3d.MeshPart(name, bv, bu, bt, mat_name, bi, bw))
    if bands > 0 and band_mat:
        for bi_i in range(bands):
            bt_u = t0 + (t1 - t0) * ((bi_i + 0.5) / float(bands))
            pb = p_el * (1.0 - bt_u) + p_wr * bt_u
            rb = (0.041 * (1.0 - bt_u) + 0.030 * bt_u) * (rad_scale + 0.09)
            rv, ru, rt = e3d.build_lofted_tube([
                (pb + np.array([0.0, 0.008, 0.0], np.float32), rb, rb * 0.98, 0.0, 0.0),
                (pb - np.array([0.0, 0.008, 0.0], np.float32), rb, rb * 0.98, 1.0, 0.0),
            ], n_seg=16)
            rbi, rbw = _single_weights(len(rv), b_fa)
            parts.append(e3d.MeshPart(f"{name}_band_{bi_i}", rv, ru, rt, band_mat, rbi, rbw))


# ============================================================================
# CHARACTER 11: JO A-YOUNG (조아영) — Prism Moth Star-Mage (concept/9.png)
# ============================================================================

def make_prism_wing_texture(w=512, h=512) -> Image.Image:
    """Iridescent pastel rainbow butterfly/moth wing with delicate glowing rune circuits (9.png!)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / (w - 1), yy / (h - 1)  # u=0 root -> u=1 wingtip, v=0 top -> v=1 bottom
    # Pastel iridescent gradient: warm cream-mint root -> pale aqua -> lilac-pink outer tips + golden lower glow
    c_root = np.array([224, 246, 232], np.float32)
    c_mid  = np.array([162, 224, 255], np.float32)
    c_pink = np.array([255, 146, 214], np.float32)
    c_gold = np.array([254, 236, 172], np.float32)

    t_out = np.clip(u, 0.0, 1.0)
    col = c_root * (1.0 - t_out[..., None]) + c_mid * t_out[..., None]
    pink_w = np.clip((u - 0.35) / 0.65, 0.0, 1.0) * np.clip(1.15 - v * 1.15, 0.0, 1.0)
    gold_w = np.clip((v - 0.40) / 0.60, 0.0, 1.0) * np.clip(u * 1.2, 0.0, 1.0)
    col = col * (1.0 - 0.72 * pink_w[..., None]) + c_pink * (0.72 * pink_w[..., None])
    col = col * (1.0 - 0.58 * gold_w[..., None]) + c_gold * (0.58 * gold_w[..., None])

    img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB")
    dr = ImageDraw.Draw(img)
    # Subtle glowing golden-white circuit/scroll vein markings along outer wing (exact 9.png!)
    for ky, y0 in enumerate([0.28, 0.44, 0.58, 0.72]):
        px0 = int(w * (0.48 + ky * 0.03))
        px1 = int(w * (0.86 - ky * 0.04))
        py0 = int(h * y0)
        py1 = int(h * (y0 - 0.06 if ky < 2 else y0 + 0.04))
        dr.line([(px0, py0), (px1, py1)], fill=(255, 246, 206), width=5)
        dr.ellipse([px0 - 11, py0 - 11, px0 + 11, py0 + 11], outline=(255, 246, 206), width=4)
        dr.ellipse([px1 - 9, py1 - 9, px1 + 9, py1 + 9], fill=(255, 252, 224))
    return img.filter(ImageFilter.GaussianBlur(0.8))


def make_sky_sarong_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """Luminous translucent-look pastel aquamarine silk wrap sarong with shimmering gradient hem."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / (w - 1), yy / (h - 1)
    top_c = np.array([138, 214, 246], np.float32)
    hem_c = np.array([186, 236, 254], np.float32)
    col = top_c * (1.0 - v[..., None]) + hem_c * v[..., None]
    # Soft diagonal silk fold shimmer
    fold = np.sin((u * 9.0 + v * 2.5) * math.pi) * 0.5 + 0.5
    col += fold[..., None] * 14.0
    # Crisp darker sky-blue piped border along top & bottom hems
    edge = np.exp(-((v / 0.045) ** 2)) + np.exp(-(((1.0 - v) / 0.035) ** 2))
    col = col * (1.0 - 0.24 * edge[..., None]) + np.array([76, 152, 206], np.float32) * (0.24 * edge[..., None])
    hf = 0.5 + 0.14 * fold
    return Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB"), e3d.height_to_normal_map(hf.astype(np.float32), 1.4)


def _build_jo_hair_and_antennae(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Turquoise-teal wavy long hair with mint highlights, dark crown band & twin golden moth antennae (9.png!)."""
    parts = _build_sculpted_hair_crown(skel, "hair_teal", part_x=0.0)
    b_hd = skel.name_to_idx["head"]

    # Delicate parted wispy forehead bangs (exposing brows & bright magenta-gold eyes, 9.png!)
    bang_specs = [
        (-0.072, -0.086, -0.082, 1.530, 0.084, 0.022, 0.008),
        (-0.046, -0.056, -0.050, 1.536, 0.098, 0.023, 0.008),
        (-0.020, -0.026, -0.020, 1.542, 0.105, 0.022, 0.007),
        ( 0.004,  0.005,  0.008, 1.538, 0.106, 0.020, 0.006),
        ( 0.028,  0.034,  0.030, 1.540, 0.103, 0.022, 0.007),
        ( 0.052,  0.062,  0.058, 1.534, 0.094, 0.023, 0.008),
        ( 0.076,  0.088,  0.084, 1.528, 0.082, 0.021, 0.008),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.25, 1.694, 0.012), (xc * 0.78, 1.656, zm - 0.018), (xm, 1.596, zm), (xt, yt, zm - 0.004)]
        parts.append(_hair_lock(f"jo_bang_{i}", pts, [wb * 0.85, wb * 1.06, wb * 0.96, tw],
                                "hair_teal", skel, head_only=True, sim_role="hair_bang"))

    # Cascading wavy turquoise shoulder-framing side locks (curling gently over clavicles/bust, 9.png!)
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        pts = [
            (side * 0.070, 1.656, 0.016),
            (side * 0.102, 1.568, 0.048),
            (side * 0.112, 1.460, 0.062),
            (side * 0.098, 1.340, 0.082),
            (side * 0.118, 1.245, 0.066),
        ]
        parts.append(_hair_lock(f"jo_side_{sn}", pts, [0.024, 0.030, 0.028, 0.020, 0.005],
                                "hair_teal", skel, head_only=False, sim_role="hair_side"))

    # Lush wavy turquoise-teal back hair fanning softly around shoulders & mid-back (9.png!)
    back_specs = [
        (-0.145, 1.185, -0.070, 0.048),
        (-0.100, 1.125, -0.108, 0.056),
        (-0.048, 1.095, -0.128, 0.060),
        ( 0.000, 1.085, -0.134, 0.062),
        ( 0.048, 1.095, -0.128, 0.060),
        ( 0.100, 1.125, -0.108, 0.056),
        ( 0.145, 1.185, -0.070, 0.048),
    ]
    for bi, (xo, yend, zend, wb) in enumerate(back_specs):
        wave = 0.026 * (1.0 if bi % 2 == 0 else -1.0)
        pts = [
            (xo * 0.35, 1.678, -0.032),
            (xo * 0.78, 1.560, zend * 0.85),
            (xo * 1.05 + wave * 0.4, 1.405, zend * 1.02),
            (xo * 1.18 - wave * 0.6, 1.255, zend * 1.06),
            (xo * 1.28 + wave * 0.5, yend, zend * 0.92),
        ]
        parts.append(_hair_lock(f"jo_back_{bi}", pts, [0.024, wb, wb * 0.96, wb * 0.72, 0.005],
                                "hair_teal", skel, head_only=False, sim_role="hair_back"))

    # Twin sculpted Golden Curled Moth/Fairy Antennae sprouting from crown with round golden bulb tips (9.png!)
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        a_pts = [
            (np.array([side * 0.034, 1.676, 0.004], np.float32), 0.0065, 0.0065, 0.0, 0.0),
            (np.array([side * 0.046, 1.720, 0.016], np.float32), 0.0055, 0.0055, 0.45, 0.0),
            (np.array([side * 0.064, 1.762, 0.024], np.float32), 0.0048, 0.0048, 0.85, 0.0),
            (np.array([side * 0.076, 1.780, 0.026], np.float32), 0.0045, 0.0045, 1.0, 0.0),
        ]
        av, au, at = e3d.build_lofted_tube(a_pts, n_seg=10)
        abi, abw = _single_weights(len(av), b_hd)
        parts.append(e3d.MeshPart(f"jo_antenna_{sn}", av, au, at, "star_gold", abi, abw))
        bv, bu, bt = e3d.build_uv_sphere((side * 0.080, 1.786, 0.027), 0.012, 0.012, 0.012, n_u=12, n_v=8)
        bbi, bbw = _single_weights(len(bv), b_hd)
        parts.append(e3d.MeshPart(f"jo_antenna_bulb_{sn}", bv, bu, bt, "star_gold", bbi, bbw))

    return parts


def _build_jo_wings(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Large dramatic iridescent pastel-rainbow Butterfly/Moth Wings behind upper back (9.png!)."""
    b_ch = skel.name_to_idx["chest"]
    parts = []
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        # Double-sided sculpted wing blade with graceful upper forewing & lower hindwing lobes!
        n_u, n_v = 18, 16
        grid_f = np.zeros((n_v, n_u, 3), np.float32)
        grid_b = np.zeros((n_v, n_u, 3), np.float32)
        uvg = np.zeros((n_v, n_u, 2), np.float32)
        for iv in range(n_v):
            v = iv / float(n_v - 1)  # 0=top rim .. 1=bottom rim
            for iu in range(n_u):
                u = iu / float(n_u - 1)  # 0=root .. 1=wingtip
                # Butterfly wing silhouette: wide high swept upper lobe + pinched waist + rounded lower lobe
                span = 0.60 * (1.0 - 0.12 * v)
                notch = 1.0 - 0.24 * math.exp(-(((v - 0.62) / 0.11) ** 2))
                tip_round = math.sin(max(0.01, min(0.99, v)) * math.pi) ** 0.34
                x_loc = (0.045 + u * span * notch * tip_round) * side
                # Upper lobe sweeps up to y=1.56, lower lobe hangs down to y=0.98
                y_top = 1.28 + 0.44 * (u ** 0.76) * (1.0 - 0.10 * u * u)
                y_bot = 1.12 - 0.24 * math.sin(u * math.pi * 0.88)
                y_loc = y_top * (1.0 - v) + y_bot * v
                z_loc = -0.105 - 0.155 * (u ** 1.1) - 0.022 * math.sin(v * math.pi)
                grid_f[iv, iu] = (x_loc, y_loc, z_loc + 0.003)
                grid_b[iv, iu] = (x_loc, y_loc, z_loc - 0.003)
                uvg[iv, iu] = (u, v)
        # Front surface
        vf, uf, tf = _build_grid_mesh(grid_f if side > 0 else grid_f[:, ::-1], uvg if side > 0 else uvg[:, ::-1])
        vb, ub, tb = _build_grid_mesh(grid_b[:, ::-1] if side > 0 else grid_b, uvg[:, ::-1] if side > 0 else uvg)
        verts = np.concatenate([vf, vb], axis=0)
        uvs = np.concatenate([uf, ub], axis=0)
        tris = np.concatenate([tf, tb + len(vf)], axis=0)
        bi, bw = _single_weights(len(verts), b_ch)
        ao = np.full((len(verts),), 0.98, np.float32)
        parts.append(e3d.MeshPart(f"jo_wing_{sn}", verts, uvs, tris, "prism_wing", bi, bw, ao=ao))
    return parts


def _build_jo_star_wand_and_ribbon(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Metallic silver Astral Wand crowned with 3D Golden 5-Point Star + flowing sky-blue wrist silk ribbon (9.png!)."""
    b_wr = skel.name_to_idx["weapon_root"]
    b_wt = skel.name_to_idx["weapon_tassel"]
    wx, wy, wz = -0.28, 0.81, 0.05
    parts: List[e3d.MeshPart] = []

    # Sleek silver wand shaft
    sv, su, st = e3d.build_lofted_tube([
        (np.array([wx, wy - 0.18, wz], np.float32), 0.011, 0.011, 0.0, 0.0),
        (np.array([wx, wy + 0.02, wz], np.float32), 0.013, 0.013, 0.3, 0.0),
        (np.array([wx, wy + 0.56, wz], np.float32), 0.014, 0.014, 1.0, 0.0),
    ], n_seg=14)
    sbi, sbw = _single_weights(len(sv), b_wr)
    parts.append(e3d.MeshPart("wand_shaft", sv, su, st, "star_silver", sbi, sbw))

    # Pommel & collar ring
    for yo, rad in [(-0.185, 0.017), (0.555, 0.022)]:
        cv, cu, ct = e3d.build_uv_sphere((wx, wy + yo, wz), rad, rad * 0.8, rad, n_u=12, n_v=8)
        cbi, cbw = _single_weights(len(cv), b_wr)
        parts.append(e3d.MeshPart(f"wand_cap_{int(yo*100)}", cv, cu, ct, "star_gold", cbi, cbw))

    # Iconic bold 3D faceted Golden 5-Point Star finial (9.png!)
    parts.append(_build_5pt_star(wx, wy + 0.675, wz, r_out=0.125, r_in=0.054, half_thick=0.028,
                                 bone_idx=b_wr, mat_name="star_gold", name="wand_star_head"))

    # Trailing Sky-Blue Silk Wrist Ribbon (bound to weapon_tassel -> billows dynamically in flight/attacks!)
    rb_pts = [
        (wx + 0.015, wy + 0.06, wz + 0.020),
        (wx - 0.060, wy - 0.12, wz + 0.050),
        (wx - 0.115, wy - 0.34, wz + 0.010),
        (wx - 0.065, wy - 0.56, wz - 0.030),
        (wx - 0.130, wy - 0.72, wz - 0.010),
    ]
    rv, ru, rt = e3d.build_ribbon_strand(rb_pts, [0.024, 0.028, 0.030, 0.026, 0.012], normal_dir=(0, 0.2, 1), n_cross=5)
    rbi, rbw = _single_weights(len(rv), b_wt)
    parts.append(e3d.MeshPart("jo_wrist_ribbon", rv, ru, rt, "sky_silk", rbi, rbw, sim_role="tassel"))
    return parts


def build_jo_ayoung() -> e3d.RiggedCharacter3D:
    """Character 11: Jo A-young (조아영) — Prism Moth Star-Mage (concept/9.png)."""
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("jo_ayoung", "Jo A-young", skel)
    skin_rgb = (254, 232, 220)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(142, 24, 96), iris_main=(228, 62, 146), iris_glow=(255, 224, 94),
        brow_rgb=(36, 134, 138), lip_rgb=(236, 128, 142), lash_rgb=(28, 22, 36),
        blush_rgb=(252, 144, 166), rim_color=(0.76, 0.96, 1.0), eye_style="yeonhwa",
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.88, 0.72, 0.78), spec_color=(1.0, 0.94, 0.90),
        rim_color=(0.78, 0.96, 1.0), roughness=0.52, rim_strength=0.42,
        outline_weight=0.38, outline_color=(0.44, 0.25, 0.24), mat_group=0,
    ))

    hair_alb, hair_norm, _ = make_sai_hair_texture((56, 192, 186), (176, 248, 206), (22, 86, 114), tip_rgb=(88, 178, 226), seed=91)
    ch.add_material(e3d.MaterialSpec(
        name="hair_teal", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm,
        shadow_tint=(0.36, 0.56, 0.76), spec_color=(0.86, 1.0, 0.92),
        rim_color=(0.76, 1.0, 0.96), roughness=0.20, rim_strength=0.62,
        normal_strength=0.50, outline_weight=0.42, outline_color=(0.08, 0.24, 0.30), mat_group=2,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="sky_top", shader_type=2,
        base_color=(0.44, 0.74, 0.94, 1.0), shadow_tint=(0.36, 0.52, 0.78),
        spec_color=(0.92, 0.98, 1.0), rim_color=(0.82, 0.96, 1.0),
        roughness=0.34, rim_strength=0.54, outline_weight=0.46, outline_color=(0.14, 0.28, 0.44), mat_group=3,
    ))
    sar_alb, sar_norm = make_sky_sarong_texture()
    ch.add_material(e3d.MaterialSpec(
        name="sky_silk", shader_type=2, albedo_img=sar_alb, normal_img=sar_norm,
        shadow_tint=(0.46, 0.64, 0.86), spec_color=(0.94, 0.99, 1.0),
        rim_color=(0.84, 0.96, 1.0), roughness=0.28, rim_strength=0.64,
        normal_strength=0.38, outline_weight=0.44, outline_color=(0.18, 0.34, 0.50), mat_group=4,
    ))
    pat_norm, pat_disp = make_patent_leather_maps()
    ch.add_material(e3d.MaterialSpec(
        name="sky_boots", shader_type=3, normal_img=pat_norm,
        base_color=(0.40, 0.72, 0.92, 1.0), shadow_tint=(0.28, 0.48, 0.74),
        spec_color=(0.96, 0.99, 1.0), rim_color=(0.82, 0.96, 1.0),
        roughness=0.10, rim_strength=0.80, normal_strength=0.40,
        outline_weight=0.50, outline_color=(0.12, 0.24, 0.40), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="star_gold", shader_type=4,
        base_color=(0.98, 0.80, 0.24, 1.0), shadow_tint=(0.64, 0.42, 0.16),
        spec_color=(1.0, 0.98, 0.82), rim_color=(1.0, 0.90, 0.54),
        roughness=0.14, metallic=0.92, rim_strength=0.76,
        outline_weight=0.52, outline_color=(0.34, 0.20, 0.04), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="star_silver", shader_type=4,
        base_color=(0.82, 0.86, 0.94, 1.0), shadow_tint=(0.48, 0.54, 0.72),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.86, 0.94, 1.0),
        roughness=0.10, metallic=0.95, rim_strength=0.78,
        outline_weight=0.50, outline_color=(0.18, 0.22, 0.34), mat_group=7,
    ))
    wing_alb = make_prism_wing_texture()
    ch.add_material(e3d.MaterialSpec(
        name="prism_wing", shader_type=2, albedo_img=wing_alb,
        shadow_tint=(0.74, 0.70, 0.88), spec_color=(1.0, 0.98, 1.0),
        rim_color=(1.0, 0.84, 0.98), roughness=0.22, rim_strength=0.72,
        outline_weight=0.32, outline_color=(0.42, 0.36, 0.54), mat_group=5,
    ))

    # Body: sky-blue butterfly bikini bust + sky-blue briefs + bare midriff/thighs + metallic sky-blue boots!
    def _jo_torso(ri, ci):
        if ri <= 1:
            return "sky_top"
        if ri in (6, 7):
            return "sky_top"
        return "skin"

    body_cfg = dict(
        waist_c=0.87, bust_s=1.36, hip_s=1.06,
        torso_mat_fn=_jo_torso,
        arm_mat_fn=lambda side, ri, n_ar, t_mid: "skin",
        hand_mat_fn=lambda side: "skin",
        leg_mat_fn=lambda side, y_mid: "skin" if y_mid > 0.545 else "sky_boots",
        thigh_bulge=True,
        foot_mat="sky_boots",
        is_platform=False,
        heel_h=0.082,
    )
    for p in mesh_subd.build_unified_anime_body(
        skel, style="jo", subdiv_levels=2,
        disp_maps={"sky_boots": (pat_disp, 0.0020)},
        body_cfg=body_cfg,
    ):
        ch.add_part(p)

    # Pointed anime elf ears (exact 9.png!)
    for p in build_pixiv_head_v5(skel, "face", "skin", elf_ears=True):
        ch.add_part(p)
    for p in _scale_hair_parts_for_head(_build_jo_hair_and_antennae(skel)):
        ch.add_part(p)

    # Sculpted Butterfly-Wing Bust Cups + Silver Star Halter Clasps (9.png!)
    b_ch = skel.name_to_idx["chest"]
    b_pel = skel.name_to_idx["pelvis"]
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        # Lower butterfly-wing flap tabs under bust
        tab_pts = [
            (side * 0.022, 1.182, 0.132),
            (side * 0.048, 1.132, 0.122),
            (side * 0.056, 1.096, 0.104),
        ]
        tv, tu, tt = e3d.build_ribbon_strand(tab_pts, [0.026, 0.032, 0.008], normal_dir=(0, 0, 1), n_cross=5)
        tbi, tbw = _single_weights(len(tv), b_ch)
        ch.add_part(e3d.MeshPart(f"jo_bfly_tab_{sn}", tv, tu, tt, "sky_top", tbi, tbw))
        # Halter neck strap + silver star clasp on upper strap
        hs_pts = [
            (side * 0.082, 1.268, 0.118),
            (side * 0.068, 1.334, 0.084),
            (side * 0.036, 1.396, 0.036),
        ]
        hv, hu, ht = e3d.build_ribbon_strand(hs_pts, [0.010, 0.009, 0.008], normal_dir=(0, 0.3, 1), n_cross=4)
        hbi, hbw = _single_weights(len(hv), b_ch)
        ch.add_part(e3d.MeshPart(f"jo_halter_{sn}", hv, hu, ht, "star_silver", hbi, hbw))
        ch.add_part(_build_5pt_star(side * 0.078, 1.280, 0.122, 0.022, 0.010, 0.007, b_ch, "star_silver", f"jo_top_star_{sn}"))

    # Asymmetric Wrap Aquamarine Hip-Sarong (open high in front, draping diagonally down left calf & back, 9.png!)
    sarong = gk.build_lined_skirt(
        skel, "jo", "jo_wrap_sarong", "sky_silk",
        y_top=0.935,
        hem_y=lambda th: np.where(
            np.cos(th) > 0.35,
            0.805 - 0.16 * np.clip(np.sin(th), 0.0, 1.0),
            0.500 - 0.14 * np.clip(np.sin(th), -0.4, 1.0) - 0.08 * np.clip(-np.cos(th), 0.0, 1.0),
        ),
        flare=0.14,
        fold=lambda u, th: np.sin(th * 7.0 + 0.5) * 0.65 + np.cos(th * 3.0) * 0.35,
        fold_amp=(0.003, 0.022),
        n_rows=20, n_cols=96,
        contact_y=0.935,
    )
    ch.add_part(sarong)
    ch.add_part(gk.build_waist_belt(skel, "jo", "jo_sarong_sash", "sky_silk", 0.905, 0.946, lift=0.011))

    # Twin prominent sculpted Silver 5-Point Star Clasps on both hips + Boot Cuff Stars (9.png!)
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        ch.add_part(_build_5pt_star(side * 0.168, 0.928, 0.048, 0.040, 0.018, 0.011,
                                    b_pel, "star_silver", f"jo_hip_star_{sn}", yaw_deg=side * 42.0))
        b_sh = skel.name_to_idx[f"shin_{sn}"]
        ch.add_part(_build_5pt_star(side * 0.092, 0.534, 0.060, 0.024, 0.011, 0.008,
                                    b_sh, "star_silver", f"jo_boot_star_{sn}"))

    # Pastel Iridescent Wings + Golden Star Wand & Wrist Silk Ribbon
    for p in _build_jo_wings(skel):
        ch.add_part(p)
    for p in _build_jo_star_wand_and_ribbon(skel):
        ch.add_part(p)

    return ch


# ============================================================================
# CHARACTER 12: MOON GA-RAM (문가람) — Obsidian Flame Greatsword Knight (11.jpg)
# ============================================================================

def make_moon_cuirass_texture(w=1024, h=1024) -> Tuple[Image.Image, Image.Image, np.ndarray]:
    """Engraved Obsidian-Steel Gothic Breastplate with crisp raised silver filigree scrolls & sapphire gem (11.jpg!)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = 34 + 14 * np.sin(v * math.pi)
    arr[..., 1] = 36 + 14 * np.sin(v * math.pi)
    arr[..., 2] = 44 + 18 * np.sin(v * math.pi)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    dr = ImageDraw.Draw(img)
    hf = np.full((h, w), 0.45, np.float32)

    # Silver border armor ribs & Gothic heart-plate seam lines
    for y_r in [0.16, 0.88]:
        py = int(y_r * h)
        dr.line([(0, py), (w, py)], fill=(214, 220, 236), width=9)
        hf[max(0, py - 5):min(h, py + 5), :] = 0.80

    # Iconic symmetrical raised Silver Baroque Scrollwork flanking front chest (11.jpg!)
    # Front chest sits near u=0.0/1.0 in mesh_subd torso UV
    for side_u in [0.07, 0.93]:
        cx = int(side_u * w)
        cy = int(0.34 * h)
        s = 1 if side_u < 0.5 else -1
        # Upper scroll C-curve
        dr.arc([cx - 56, cy - 84, cx + 56, cy + 12], start=20, end=270, fill=(224, 230, 242), width=9)
        dr.arc([cx - 34, cy - 62, cx + 34, cy - 6], start=40, end=290, fill=(214, 222, 236), width=6)
        # Lower sweeping gothic taper flourish
        dr.line([(cx, cy + 8), (cx - s * 22, cy + 128)], fill=(216, 222, 236), width=8)
        dr.line([(cx + s * 28, cy + 20), (cx + s * 4, cy + 150)], fill=(196, 204, 222), width=6)
        y0, y1 = max(0, cy - 88), min(h, cy + 156)
        x0, x1 = max(0, cx - 60), min(w, cx + 60)
        hf[y0:y1, x0:x1] = np.maximum(hf[y0:y1, x0:x1], 0.74)

    # Center sternum plate ridge + sapphire jewel at collar
    for cx in [0, w - 1]:
        dr.line([(cx, int(0.14 * h)), (cx, int(0.88 * h))], fill=(184, 192, 210), width=10)
    dr.ellipse([0, int(0.20 * h), 24, int(0.26 * h)], fill=(48, 108, 238))
    dr.ellipse([w - 24, int(0.20 * h), w, int(0.26 * h)], fill=(48, 108, 238))

    img = img.filter(ImageFilter.GaussianBlur(0.6))
    return img, e3d.height_to_normal_map(hf, strength=2.6), hf


def make_flame_blade_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """Molten Ember-Flame Flamberge Greatsword texture: dark gunmetal spine -> blazing crimson/orange/gold flame waves (11.jpg!)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / (w - 1), yy / (h - 1)  # u along blade width, v along blade length
    # Dark obsidian steel left side (u < 0.34), blazing flame gradient toward jagged edge (u > 0.34)
    wave = 0.06 * np.sin(v * 22.0) + 0.03 * np.cos(v * 38.0 + u * 6.0)
    t_fire = np.clip((u + wave - 0.28) / 0.64, 0.0, 1.0)
    c_steel = np.array([62, 66, 78], np.float32)
    c_crim  = np.array([186, 36, 22], np.float32)
    c_orng  = np.array([248, 112, 34], np.float32)
    c_gold  = np.array([255, 214, 118], np.float32)

    col = c_steel * (1.0 - np.clip(t_fire * 2.2, 0, 1)[..., None]) + c_crim * np.clip(t_fire * 2.2, 0, 1)[..., None]
    w2 = np.clip((t_fire - 0.32) / 0.44, 0.0, 1.0)
    col = col * (1.0 - w2[..., None]) + c_orng * w2[..., None]
    w3 = np.clip((t_fire - 0.72) / 0.28, 0.0, 1.0)
    col = col * (1.0 - w3[..., None]) + c_gold * w3[..., None]

    # Swirling magma veins carved into the steel core
    swirl = np.exp(-(((np.sin(v * 18.0 + u * 8.0)) / 0.22) ** 2)) * np.clip((0.55 - np.abs(u - 0.45)) * 2.5, 0, 1)
    col = col * (1.0 - 0.35 * swirl[..., None]) + np.array([255, 178, 76], np.float32) * (0.35 * swirl[..., None])

    hf = 0.5 + 0.22 * (1.0 - np.abs(u - 0.36) * 2.0) + 0.12 * swirl
    return Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB"), e3d.height_to_normal_map(np.clip(hf, 0, 1).astype(np.float32), 2.0)


def _build_moon_hair(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Fluffy windswept snow-white tousled bob with energetic side flares & signature curved ahoge cowlick (11.jpg!)."""
    parts = _build_sculpted_hair_crown(skel, "hair_snow", part_x=0.0)
    b_hd = skel.name_to_idx["head"]

    # Sweeping tousled white bangs framing brow
    bang_specs = [
        (-0.080, -0.100, -0.104, 1.535, 0.082, 0.028, 0.008),
        (-0.048, -0.062, -0.066, 1.542, 0.098, 0.028, 0.008),
        (-0.015, -0.020, -0.024, 1.546, 0.106, 0.026, 0.007),
        ( 0.018,  0.022,  0.028, 1.544, 1.04 * 0.100, 0.026, 0.007),
        ( 0.050,  0.064,  0.070, 1.538, 0.094, 0.028, 0.008),
        ( 0.080,  0.102,  0.108, 1.530, 0.080, 0.028, 0.008),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.28, 1.694, 0.010), (xc * 0.80, 1.656, zm - 0.016), (xm, 1.598, zm), (xt, yt, zm - 0.006)]
        parts.append(_hair_lock(f"moon_bang_{i}", pts, [wb * 0.85, wb * 1.08, wb * 0.96, tw],
                                "hair_snow", skel, head_only=True, sim_role="hair_bang"))

    # Fluffy windswept flaring cheek/bob tufts sticking energetically outward like 11.jpg!
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        for k, (y_end, x_out, z_off, w0) in enumerate([
            (1.505, 0.172,  0.018, 0.036),
            (1.450, 0.158, -0.015, 0.038),
            (1.418, 0.128,  0.040, 0.032),
            (1.425, 0.144, -0.056, 0.036),
        ]):
            pts = [
                (side * 0.068, 1.662, z_off * 0.3),
                (side * 0.108, 1.588, z_off * 0.7),
                (side * (x_out * 0.88), (1.588 + y_end) * 0.5, z_off),
                (side * x_out, y_end, z_off * 0.85),
            ]
            parts.append(_hair_lock(f"moon_tuft_{sn}_{k}", pts, [0.024, w0, w0 * 0.82, 0.005],
                                    "hair_snow", skel, head_only=True, sim_role="hair_side"))

    # Full fluffy back bob volume
    for bi, xo in enumerate([-0.090, -0.048, 0.0, 0.048, 0.090]):
        pts = [
            (xo * 0.4, 1.678, -0.030),
            (xo * 0.9, 1.572, -0.118),
            (xo * 1.15, 1.468, -0.128),
            (xo * 1.24, 1.396, -0.102),
        ]
        parts.append(_hair_lock(f"moon_back_{bi}", pts, [0.028, 0.048, 0.046, 0.007],
                                "hair_snow", skel, head_only=True, sim_role="hair_back"))

    # Signature bold curved snow-white Ahoge Cowlick arcing from top of head (11.jpg!)
    ah_pts = [
        (0.000, 1.684,  0.005),
        (-0.012, 1.748,  0.010),
        (-0.054, 1.790,  0.008),
        (-0.104, 1.786,  0.004),
        (-0.128, 1.762,  0.000),
    ]
    parts.append(_hair_lock("moon_ahoge", ah_pts, [0.016, 0.024, 0.022, 0.014, 0.003],
                            "hair_snow", skel, head_only=True, normal_hint=(0, 0, 1)))
    return parts


def _build_moon_flame_greatsword(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Massive Obsidian-Ember Flamberge / Flame-Waved Greatsword with sapphire crossguard (11.jpg!)."""
    b_wr = skel.name_to_idx["weapon_root"]
    wx, wy, wz = -0.28, 0.81, 0.05
    parts: List[e3d.MeshPart] = []

    # Silver-wrapped two-handed hilt & faceted sapphire pommel
    hv, hu, ht = e3d.build_lofted_tube([
        (np.array([wx, wy - 0.24, wz], np.float32), 0.016, 0.014, 0.0, 0.0),
        (np.array([wx, wy + 0.12, wz], np.float32), 0.017, 0.015, 1.0, 0.0),
    ], n_seg=12)
    hbi, hbw = _single_weights(len(hv), b_wr)
    parts.append(e3d.MeshPart("gs_grip", hv, hu, ht, "silver_trim", hbi, hbw))

    pv, pu, pt = e3d.build_uv_sphere((wx, wy - 0.265, wz), 0.030, 0.038, 0.022, n_u=12, n_v=8)
    pbi, pbw = _single_weights(len(pv), b_wr)
    parts.append(e3d.MeshPart("gs_pommel", pv, pu, pt, "obsidian_plate", pbi, pbw))
    gv, gu, gt = e3d.build_uv_sphere((wx, wy - 0.265, wz + 0.016), 0.013, 0.016, 0.010, n_u=10, n_v=8)
    gbi, gbw = _single_weights(len(gv), b_wr)
    parts.append(e3d.MeshPart("gs_pommel_gem", gv, gu, gt, "sapphire_gem", gbi, gbw))

    # Wide Gothic Obsidian Crossguard with central blue sapphire inset
    cg_pts = [
        (np.array([wx - 0.21, wy + 0.145, wz], np.float32), 0.012, 0.012, 0.0, 0.0),
        (np.array([wx - 0.10, wy + 0.125, wz], np.float32), 0.022, 0.018, 0.25, 0.0),
        (np.array([wx,        wy + 0.118, wz], np.float32), 0.032, 0.024, 0.50, 0.0),
        (np.array([wx + 0.10, wy + 0.125, wz], np.float32), 0.022, 0.018, 0.75, 0.0),
        (np.array([wx + 0.21, wy + 0.145, wz], np.float32), 0.012, 0.012, 1.0, 0.0),
    ]
    cgv, cgu, cgt = e3d.build_lofted_tube(cg_pts, n_seg=10)
    cgbi, cgbw = _single_weights(len(cgv), b_wr)
    parts.append(e3d.MeshPart("gs_crossguard", cgv, cgu, cgt, "obsidian_plate", cgbi, cgbw))

    cg_gem = e3d.build_uv_sphere((wx, wy + 0.120, wz + 0.022), 0.018, 0.022, 0.012, n_u=12, n_v=8)
    ggbi, ggbw = _single_weights(len(cg_gem[0]), b_wr)
    parts.append(e3d.MeshPart("gs_guard_gem", cg_gem[0], cg_gem[1], cg_gem[2], "sapphire_gem", ggbi, ggbw))

    # Dramatic Flame-Waved Flamberge Broad Blade (serrated steel back + jagged leaping flame edge, 1.30m long!)
    blade_2d = [
        (wx - 0.068, wy + 0.14),
        (wx - 0.095, wy + 0.30),
        (wx - 0.072, wy + 0.42),
        (wx - 0.108, wy + 0.58),
        (wx - 0.078, wy + 0.72),
        (wx - 0.102, wy + 0.90),
        (wx - 0.070, wy + 1.08),
        (wx - 0.044, wy + 1.24),
        (wx + 0.008, wy + 1.42),  # fierce piercing tip
        (wx + 0.068, wy + 1.24),
        (wx + 0.118, wy + 1.14),  # flame lick 4
        (wx + 0.074, wy + 1.02),
        (wx + 0.142, wy + 0.88),  # flame lick 3
        (wx + 0.082, wy + 0.76),
        (wx + 0.152, wy + 0.60),  # flame lick 2
        (wx + 0.088, wy + 0.48),
        (wx + 0.146, wy + 0.32),  # flame lick 1
        (wx + 0.080, wy + 0.22),
        (wx + 0.068, wy + 0.14),
    ]
    bv, bu, bt = e3d.build_extruded_blade(blade_2d, spine_offset_z=wz, max_half_thick=0.016)
    bbi, bbw = _single_weights(len(bv), b_wr)
    parts.append(e3d.MeshPart("gs_flame_blade", bv, bu, bt, "flame_blade", bbi, bbw))
    return parts


def build_moon_garam() -> e3d.RiggedCharacter3D:
    """Character 12: Moon Ga-ram (문가람) — Obsidian Flame Greatsword Knight (concept/11.jpg)."""
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("moon_garam", "Moon Ga-ram", skel)
    # Warm sun-kissed caramel-tan skin (exact 11.jpg!)
    skin_rgb = (224, 168, 126)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(38, 22, 16), iris_main=(96, 58, 36), iris_glow=(198, 134, 78),
        brow_rgb=(176, 178, 190), lip_rgb=(194, 96, 86), lash_rgb=(26, 18, 16),
        blush_rgb=(218, 114, 96), rim_color=(1.0, 0.68, 0.44), eye_style="yeonhwa",
        shadow_tint=(0.76, 0.56, 0.50),
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.74, 0.54, 0.48), spec_color=(1.0, 0.92, 0.84),
        rim_color=(1.0, 0.72, 0.48), roughness=0.50, rim_strength=0.46,
        outline_weight=0.40, outline_color=(0.34, 0.18, 0.14), mat_group=0,
    ))

    hair_alb, hair_norm, _ = make_sai_hair_texture((184, 190, 208), (236, 242, 255), (108, 118, 148), tip_rgb=(196, 204, 222), seed=111)
    ch.add_material(e3d.MaterialSpec(
        name="hair_snow", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm,
        shadow_tint=(0.56, 0.62, 0.78), spec_color=(0.96, 0.98, 1.0),
        rim_color=(0.82, 0.88, 1.0), roughness=0.28, rim_strength=0.46,
        normal_strength=0.46, outline_weight=0.42, outline_color=(0.24, 0.26, 0.36), mat_group=2,
    ))
    cui_alb, cui_norm, cui_disp = make_moon_cuirass_texture()
    ch.add_material(e3d.MaterialSpec(
        name="obsidian_cuirass", shader_type=4, albedo_img=cui_alb, normal_img=cui_norm,
        shadow_tint=(0.32, 0.34, 0.48), spec_color=(0.94, 0.96, 1.0),
        rim_color=(0.86, 0.74, 0.64), roughness=0.16, metallic=0.88, rim_strength=0.72,
        normal_strength=0.58, outline_weight=0.52, outline_color=(0.06, 0.06, 0.10), mat_group=7,
    ))
    pat_norm, pat_disp = make_patent_leather_maps()
    ch.add_material(e3d.MaterialSpec(
        name="obsidian_plate", shader_type=4, normal_img=pat_norm,
        base_color=(0.16, 0.17, 0.22, 1.0), shadow_tint=(0.24, 0.26, 0.38),
        spec_color=(0.96, 0.98, 1.0), rim_color=(1.0, 0.72, 0.48),
        roughness=0.14, metallic=0.92, rim_strength=0.78, normal_strength=0.40,
        outline_weight=0.54, outline_color=(0.04, 0.04, 0.08), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="navy_skirt", shader_type=2,
        base_color=(0.14, 0.15, 0.24, 1.0), shadow_tint=(0.24, 0.24, 0.40),
        spec_color=(0.76, 0.80, 0.92), rim_color=(0.86, 0.74, 0.64),
        roughness=0.56, rim_strength=0.44, outline_weight=0.48, outline_color=(0.04, 0.05, 0.10), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="ivory_cuff", shader_type=2,
        base_color=(0.90, 0.89, 0.86, 1.0), shadow_tint=(0.64, 0.64, 0.74),
        spec_color=(0.96, 0.96, 0.98), rim_color=(1.0, 0.88, 0.76),
        roughness=0.60, rim_strength=0.42, outline_weight=0.44, outline_color=(0.28, 0.28, 0.34), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="silver_trim", shader_type=4,
        base_color=(0.82, 0.85, 0.92, 1.0), shadow_tint=(0.48, 0.52, 0.68),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.92, 0.96, 1.0),
        roughness=0.12, metallic=0.95, rim_strength=0.80,
        outline_weight=0.50, outline_color=(0.16, 0.18, 0.28), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="sapphire_gem", shader_type=4,
        base_color=(0.18, 0.44, 0.96, 1.0), shadow_tint=(0.10, 0.20, 0.62),
        spec_color=(0.92, 0.98, 1.0), rim_color=(0.62, 0.84, 1.0),
        roughness=0.06, metallic=0.60, rim_strength=0.92,
        outline_weight=0.48, outline_color=(0.06, 0.12, 0.34), mat_group=7,
    ))
    fb_alb, fb_norm = make_flame_blade_texture()
    ch.add_material(e3d.MaterialSpec(
        name="flame_blade", shader_type=4, albedo_img=fb_alb, normal_img=fb_norm,
        shadow_tint=(0.56, 0.22, 0.18), spec_color=(1.0, 0.90, 0.68),
        rim_color=(1.0, 0.66, 0.30), roughness=0.14, metallic=0.86, rim_strength=0.90,
        normal_strength=0.56, outline_weight=0.56, outline_color=(0.22, 0.06, 0.04), mat_group=7,
    ))

    # Body: Engraved Obsidian Cuirass torso, armored RIGHT sword-arm vambrace/gauntlet, BARE left arm, bare thighs, knee-high steel greave boots!
    body_cfg = dict(
        waist_c=0.90, bust_s=1.34, hip_s=1.07,
        torso_mat_fn=lambda ri, ci: "skin" if ri >= 12 else "obsidian_cuirass",
        arm_mat_fn=lambda side, ri, n_ar, t_mid: ("obsidian_plate" if (side < 0 and t_mid > 0.45) else "skin"),
        hand_mat_fn=lambda side: "obsidian_plate" if side < 0 else "skin",
        leg_mat_fn=lambda side, y_mid: "skin" if y_mid > 0.565 else "obsidian_plate",
        thigh_bulge=True,
        foot_mat="obsidian_plate",
        is_platform=True,
        heel_h=0.062,
    )
    for p in mesh_subd.build_unified_anime_body(
        skel, style="moon", subdiv_levels=2,
        disp_maps={"obsidian_cuirass": (cui_disp, 0.0024), "obsidian_plate": (pat_disp, 0.0020)},
        body_cfg=body_cfg,
    ):
        ch.add_part(p)

    for p in build_pixiv_head_v5(skel, "face", "skin"):
        ch.add_part(p)
    for p in _scale_hair_parts_for_head(_build_moon_hair(skel)):
        ch.add_part(p)

    # Pleated Dark-Navy Mini Combat Skirt + Waist Belt
    skirt = gk.build_lined_skirt(
        skel, "moon", "moon_pleated_skirt", "navy_skirt",
        y_top=0.955,
        hem_y=lambda th: np.full_like(th, 0.725),
        flare=0.085,
        fold=lambda u, th: np.sin(th * 18.0),
        fold_amp=(0.002, 0.022),
        n_rows=18, n_cols=108,
        contact_y=0.955,
    )
    ch.add_part(skirt)
    ch.add_part(gk.build_waist_belt(skel, "moon", "moon_belt", "obsidian_plate", 0.932, 0.976, lift=0.012))

    # ASYMMETRIC ARMOR 1: Ornate Layered Obsidian Pauldron w/ Blue Sapphires on RIGHT (sword) shoulder (11.jpg!)
    b_ua_r = skel.name_to_idx["upper_arm_r"]
    p_sh_r = np.array(skel.bones[b_ua_r].head, np.float32)
    p_el_r = np.array(skel.bones[skel.name_to_idx["forearm_r"]].head, np.float32)
    for tier, (t0, t1, rad_m) in enumerate([(0.00, 0.34, 0.072), (0.20, 0.50, 0.062)]):
        pa_pts = [
            (p_sh_r * (1.0 - t0) + p_el_r * t0 + np.array([0.014, 0.020, 0.0], np.float32), rad_m * 0.78, rad_m * 0.88, 0.0, 0.0),
            (p_sh_r * (1.0 - 0.5*(t0+t1)) + p_el_r * (0.5*(t0+t1)) + np.array([0.000, 0.014, 0.0], np.float32), rad_m, rad_m * 1.06, 0.5, 0.0),
            (p_sh_r * (1.0 - t1) + p_el_r * t1 + np.array([-0.006, 0.004, 0.0], np.float32), rad_m * 0.86, rad_m * 0.92, 1.0, 0.0),
        ]
        pv, pu, pt = e3d.build_lofted_tube(pa_pts, n_seg=18)
        pbi, pbw = _single_weights(len(pv), b_ua_r)
        ch.add_part(e3d.MeshPart(f"moon_pauldron_{tier}", pv, pu, pt, "obsidian_plate", pbi, pbw))
    for gi, goff in enumerate([(-0.018, 0.018, 0.058), (-0.056, -0.022, 0.052)]):
        gv, gu, gt = e3d.build_uv_sphere(tuple((p_sh_r + np.array(goff, np.float32)).tolist()), 0.015, 0.015, 0.012, n_u=10, n_v=8)
        gbi, gbw = _single_weights(len(gv), b_ua_r)
        ch.add_part(e3d.MeshPart(f"moon_pauldron_gem_{gi}", gv, gu, gt, "sapphire_gem", gbi, gbw))

    # Armored right vambrace cuff
    extra_parts: List[e3d.MeshPart] = []
    _add_bracer_tube(extra_parts, skel, -1.0, 0.12, 0.96, 1.24, "obsidian_plate", "moon_vambrace_r", bands=2, band_mat="silver_trim")
    for p in extra_parts:
        ch.add_part(p)

    # ASYMMETRIC ARMOR 2: 3-Plate Articulated Obsidian Hip Tasset with Blue Sapphires on LEFT hip (11.jpg!)
    b_pel = skel.name_to_idx["pelvis"]
    for ti in range(3):
        y0 = 0.915 - ti * 0.082
        y1 = y0 - 0.078
        rad_t = 0.186 + ti * 0.014
        angs = np.linspace(math.radians(38.0), math.radians(142.0), 10)
        grid = np.zeros((3, len(angs), 3), np.float32)
        uvg = np.zeros((3, len(angs), 2), np.float32)
        for ri_g, yv in enumerate([y0, 0.5 * (y0 + y1), y1]):
            r_cur = rad_t + (0.008 if ri_g == 1 else 0.0)
            for ci_g, a in enumerate(angs):
                grid[ri_g, ci_g] = (math.sin(a) * r_cur, yv, math.cos(a) * (r_cur * 0.72) - 0.008)
                uvg[ri_g, ci_g] = (ci_g / (len(angs) - 1.0), ri_g / 2.0)
        tv, tu, tt = _build_grid_mesh(grid, uvg)
        tbi, tbw = _single_weights(len(tv), b_pel)
        ch.add_part(e3d.MeshPart(f"moon_tasset_{ti}", tv, tu, tt, "obsidian_plate", tbi, tbw))
        # Blue sapphire stud on each tasset plate
        gv, gu, gt = e3d.build_uv_sphere((rad_t + 0.012, 0.5 * (y0 + y1), 0.020), 0.013, 0.013, 0.013, n_u=10, n_v=8)
        gbi, gbw = _single_weights(len(gv), b_pel)
        ch.add_part(e3d.MeshPart(f"moon_tasset_gem_{ti}", gv, gu, gt, "sapphire_gem", gbi, gbw))

    # Hanging Silver Link Belt Chain & Hip Pouch on right side (11.jpg!)
    ch_pts = [
        ( 0.055, 0.940, 0.122),
        (-0.045, 0.895, 0.132),
        (-0.140, 0.820, 0.100),
        (-0.188, 0.890, 0.025),
    ]
    cv, cu, ct = e3d.build_ribbon_strand(ch_pts, [0.011, 0.012, 0.012, 0.011], normal_dir=(0, 0, 1), n_cross=4)
    cbi, cbw = _single_weights(len(cv), b_pel)
    ch.add_part(e3d.MeshPart("moon_belt_chain", cv, cu, ct, "silver_trim", cbi, cbw))

    pv, pu, pt = e3d.build_uv_sphere((-0.184, 0.855, 0.005), 0.036, 0.058, 0.044, n_u=14, n_v=10)
    pbi, pbw = _single_weights(len(pv), b_pel)
    ch.add_part(e3d.MeshPart("moon_hip_pouch", pv, pu, pt, "obsidian_plate", pbi, pbw))

    # Sculpted Pointed Steel Kneecaps + Folded Ivory-White Fur/Cloth Boot Cuffs (exact 11.jpg!)
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        b_sh = skel.name_to_idx[f"shin_{sn}"]
        fx = side * 0.094
        kv, ku, kt = e3d.build_uv_sphere((fx, 0.502, 0.056), 0.044, 0.054, 0.036, n_u=14, n_v=10)
        kbi, kbw = _single_weights(len(kv), b_sh)
        ch.add_part(e3d.MeshPart(f"moon_kneecap_{sn}", kv, ku, kt, "obsidian_plate", kbi, kbw))
        cfv, cfu, cft = e3d.build_lofted_tube([
            (np.array([fx, 0.408, -0.002], np.float32), 0.062, 0.064, 0.0, 0.0),
            (np.array([fx, 0.435,  0.002], np.float32), 0.067, 0.069, 0.5, 0.0),
            (np.array([fx, 0.464,  0.004], np.float32), 0.061, 0.064, 1.0, 0.0),
        ], n_seg=18)
        cfbi, cfbw = _single_weights(len(cfv), b_sh)
        ch.add_part(e3d.MeshPart(f"moon_fur_cuff_{sn}", cfv, cfu, cft, "ivory_cuff", cfbi, cfbw))

    # Sculpted 3D Silver Baroque Breastplate Filigree Scrolls + Chest Sapphire Gem (11.jpg!)
    b_ch = skel.name_to_idx["chest"]
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        sc_pts = [
            (side * 0.018, 1.248, 0.132),
            (side * 0.068, 1.278, 0.140),
            (side * 0.104, 1.242, 0.128),
            (side * 0.088, 1.196, 0.136),
            (side * 0.044, 1.148, 0.118),
            (side * 0.018, 1.068, 0.096),
        ]
        sv, su, st = e3d.build_ribbon_strand(sc_pts, [0.008, 0.011, 0.010, 0.009, 0.008, 0.006], normal_dir=(0, 0, 1), n_cross=4)
        sbi, sbw = _single_weights(len(sv), b_ch)
        ch.add_part(e3d.MeshPart(f"moon_chest_scroll_{sn}", sv, su, st, "silver_trim", sbi, sbw))
    cgv, cgu, cgt = e3d.build_uv_sphere((0.0, 1.318, 0.092), 0.013, 0.016, 0.010, n_u=10, n_v=8)
    cgbi, cgbw = _single_weights(len(cgv), b_ch)
    ch.add_part(e3d.MeshPart("moon_collar_gem", cgv, cgu, cgt, "sapphire_gem", cgbi, cgbw))

    # Flame-Wave Flamberge Greatsword
    for p in _build_moon_flame_greatsword(skel):
        ch.add_part(p)

    return ch


# ============================================================================
# CHARACTER 13: JANG SO-YEON (장소연) — Solar Talwar Temple Dancer (12.jpg)
# ============================================================================

def make_solar_cuirass_texture(w=1024, h=1024) -> Tuple[Image.Image, Image.Image, np.ndarray]:
    """Antique-Gold embossed Solar Breastplate Crop-Top with radiant Sunburst Emblem & trim (12.jpg!)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = 224 + 18 * np.sin(v * math.pi)
    arr[..., 1] = 192 + 16 * np.sin(v * math.pi)
    arr[..., 2] = 104 + 16 * np.sin(v * math.pi)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    dr = ImageDraw.Draw(img)
    hf = np.full((h, w), 0.48, np.float32)

    # Ornate dark-gold upper & lower embossed border rims
    for y_r in [0.18, 0.74]:
        py = int(y_r * h)
        dr.line([(0, py), (w, py)], fill=(154, 114, 42), width=10)
        dr.line([(0, py + 7), (w, py + 7)], fill=(252, 232, 152), width=4)
        hf[max(0, py - 6):min(h, py + 8), :] = 0.78

    # Bold Radiant 12-Ray Golden Sunburst centered on sternum (u=0 / u=1 seam!)
    cy = int(0.46 * h)
    for cx in [0, w]:
        for k in range(12):
            ang = math.radians(k * 30.0)
            p1 = (cx + int(math.cos(ang) * 42), cy + int(math.sin(ang) * 42))
            p2 = (cx + int(math.cos(ang) * 96), cy + int(math.sin(ang) * 96))
            dr.line([p1, p2], fill=(142, 98, 28), width=11)
            dr.line([p1, p2], fill=(255, 236, 134), width=5)
        dr.ellipse([cx - 46, cy - 46, cx + 46, cy + 46], fill=(255, 224, 102), outline=(142, 98, 28), width=8)
    # Emboss height on sunburst region
    dist = np.minimum(np.sqrt((xx - 0) ** 2 + (yy - cy) ** 2), np.sqrt((xx - w) ** 2 + (yy - cy) ** 2))
    hf += 0.34 * np.exp(-((dist / 52.0) ** 2))
    return img.filter(ImageFilter.GaussianBlur(0.6)), e3d.height_to_normal_map(np.clip(hf, 0, 1), 2.8), np.clip(hf, 0, 1)


def make_maroon_sash_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """Deep crimson-maroon silk waist sash with ornate golden lotus-scroll border embroidery (12.jpg!)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / (w - 1), yy / (h - 1)
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = 128 + 14 * np.sin(u * 12.0)
    arr[..., 1] = 26 + 6 * np.sin(u * 12.0)
    arr[..., 2] = 28 + 6 * np.sin(u * 12.0)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    dr = ImageDraw.Draw(img)
    # Intricate golden brocade hem border
    dr.rectangle([0, int(h * 0.80), w, int(h * 0.96)], fill=(196, 144, 48))
    dr.line([(0, int(h * 0.79)), (w, int(h * 0.79))], fill=(248, 214, 104), width=5)
    dr.line([(0, int(h * 0.96)), (w, int(h * 0.96))], fill=(248, 214, 104), width=4)
    for k in range(16):
        px = int((k + 0.5) * w / 16.0)
        py = int(h * 0.88)
        dr.polygon([(px, py - 24), (px + 14, py), (px, py + 24), (px - 14, py)], fill=(122, 24, 24), outline=(252, 224, 126))
    hf = np.full((h, w), 0.48, np.float32)
    hf[int(h * 0.78):int(h * 0.97), :] = 0.72
    return img, e3d.height_to_normal_map(hf, 1.8)


def _build_jang_hair_and_jewels(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Deep crimson-mahogany wavy hair + thick golden-banded back braid + forehead golden tilak + sunburst earrings (12.jpg!)."""
    parts = _build_sculpted_hair_crown(skel, "hair_mahogany", part_x=0.016)
    b_hd = skel.name_to_idx["head"]

    # Sweeping dramatic parted crimson-mahogany bangs (exposing golden tilak on forehead, 12.jpg!)
    bang_specs = [
        (-0.078, -0.094, -0.092, 1.520, 0.082, 0.028, 0.008),
        (-0.046, -0.064, -0.070, 1.546, 0.099, 0.030, 0.008),
        (-0.016, -0.034, -0.048, 1.584, 0.105, 0.026, 0.007),
        ( 0.016,  0.032,  0.046, 1.586, 0.105, 0.026, 0.007),
        ( 0.044,  0.060,  0.068, 1.548, 0.099, 0.029, 0.008),
        ( 0.074,  0.090,  0.094, 1.522, 0.084, 0.028, 0.008),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.30, 1.694, 0.012), (xc * 0.82, 1.656, zm - 0.016), (xm, 1.596, zm), (xt, yt, zm - 0.004)]
        parts.append(_hair_lock(f"jang_bang_{i}", pts, [wb * 0.85, wb * 1.06, wb * 0.94, tw],
                                "hair_mahogany", skel, head_only=True, sim_role="hair_bang"))

    # Lush wavy side locks
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        pts = [
            (side * 0.072, 1.654, 0.016),
            (side * 0.104, 1.564, 0.044),
            (side * 0.106, 1.462, 0.046),
            (side * 0.088, 1.372, 0.032),
        ]
        parts.append(_hair_lock(f"jang_side_{sn}", pts, [0.024, 0.028, 0.022, 0.006],
                                "hair_mahogany", skel, head_only=False, sim_role="hair_side"))

    # Thick sculpted Braided Back Plait with golden hair ties + flowing wavy rear mane (12.jpg!)
    braid_y = np.linspace(1.56, 1.04, 9)
    b_pts = []
    for k, yv in enumerate(braid_y):
        u = k / 8.0
        bulge = 0.034 - 0.014 * u + 0.006 * math.sin(k * math.pi)
        xo = 0.022 * math.sin(u * math.pi * 1.2)
        zo = -0.118 - 0.055 * math.sin(u * math.pi * 0.7)
        b_pts.append((np.array([xo, float(yv), zo], np.float32), bulge, bulge * 0.90, u, 0.0))
    bv, bu, bt = e3d.build_lofted_tube(b_pts, n_seg=14)
    # Chain-weight braid down spine/hair_b1/hair_b2
    b_h1 = skel.name_to_idx["hair_b1"]
    b_h2 = skel.name_to_idx["hair_b2"]
    bi = np.zeros((len(bv), 4), np.int32)
    bw = np.zeros((len(bv), 4), np.float32)
    for vi in range(len(bv)):
        t = float(np.clip((1.56 - bv[vi, 1]) / 0.52, 0.0, 1.0))
        if t < 0.45:
            w = t / 0.45
            bi[vi, 0], bi[vi, 1] = b_hd, b_h1
            bw[vi, 0], bw[vi, 1] = 1.0 - w, w
        else:
            w = (t - 0.45) / 0.55
            bi[vi, 0], bi[vi, 1] = b_h1, b_h2
            bw[vi, 0], bw[vi, 1] = 1.0 - w, w
    parts.append(e3d.MeshPart("jang_back_braid", bv, bu, bt, "hair_mahogany", bi, bw))

    # Golden tie cuff near braid end + tapered tail brush
    gv, gu, gt = e3d.build_uv_sphere((0.008, 1.052, -0.155), 0.026, 0.016, 0.024, n_u=12, n_v=8)
    gbi, gbw = _single_weights(len(gv), b_h2)
    parts.append(e3d.MeshPart("jang_braid_tie", gv, gu, gt, "solar_gold", gbi, gbw))
    parts.append(_hair_lock("jang_braid_tip", [(0.008, 1.055, -0.155), (0.016, 0.980, -0.168), (0.032, 0.915, -0.152)],
                            [0.028, 0.034, 0.005], "hair_mahogany", skel, head_only=False, sim_role="hair_back"))

    # Flowing rear side waves flanking the braid
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        pts = [(side * 0.06, 1.66, -0.04), (side * 0.11, 1.50, -0.10), (side * 0.14, 1.32, -0.12), (side * 0.16, 1.18, -0.10)]
        parts.append(_hair_lock(f"jang_wave_{sn}", pts, [0.026, 0.044, 0.040, 0.006],
                                "hair_mahogany", skel, head_only=False, sim_role="hair_back"))

    # Golden Forehead Tilak Diamond + Twin Ornate Golden Sunburst Earrings (exact 12.jpg!)
    tv, tu, tt = e3d.build_uv_sphere((0.0, 1.588, 0.105), 0.008, 0.014, 0.004, n_u=8, n_v=6)
    tbi, tbw = _single_weights(len(tv), b_hd)
    parts.append(e3d.MeshPart("jang_tilak", tv, tu, tt, "solar_gold", tbi, tbw))
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        parts.append(_build_5pt_star(side * 0.106, 1.512, 0.006, 0.026, 0.015, 0.007, b_hd, "solar_gold", f"jang_earring_{sn}", yaw_deg=side * 72.0))
    return parts


def _build_jang_talwar(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Surya-Talwar: Ornate Curved Solar Scimitar with Sunburst Knuckle-Guard & Gilded Tip (12.jpg!)."""
    b_wr = skel.name_to_idx["weapon_root"]
    wx, wy, wz = -0.28, 0.81, 0.05
    parts: List[e3d.MeshPart] = []

    # Sculpted golden Talwar grip & curved knuckle-bow guard
    hv, hu, ht = e3d.build_lofted_tube([
        (np.array([wx, wy - 0.14, wz], np.float32), 0.015, 0.014, 0.0, 0.0),
        (np.array([wx, wy + 0.06, wz], np.float32), 0.016, 0.014, 1.0, 0.0),
    ], n_seg=12)
    hbi, hbw = _single_weights(len(hv), b_wr)
    parts.append(e3d.MeshPart("talwar_grip", hv, hu, ht, "solar_gold", hbi, hbw))

    # Curved golden knuckle bow
    kb_pts = [
        (np.array([wx - 0.015, wy - 0.14, wz], np.float32), 0.009, 0.009, 0.0, 0.0),
        (np.array([wx - 0.088, wy - 0.08, wz], np.float32), 0.011, 0.011, 0.35, 0.0),
        (np.array([wx - 0.092, wy + 0.02, wz], np.float32), 0.011, 0.011, 0.70, 0.0),
        (np.array([wx - 0.015, wy + 0.08, wz], np.float32), 0.012, 0.012, 1.0, 0.0),
    ]
    kv, ku, kt = e3d.build_lofted_tube(kb_pts, n_seg=10)
    kbi, kbw = _single_weights(len(kv), b_wr)
    parts.append(e3d.MeshPart("talwar_knucklebow", kv, ku, kt, "solar_gold", kbi, kbw))

    # Radiant Sunburst Medallion mounted right at the blade bolster (exact 12.jpg!)
    parts.append(_build_5pt_star(wx, wy + 0.105, wz, 0.056, 0.032, 0.016, b_wr, "solar_gold", "talwar_sun_guard"))

    # Curved Burnished Dark-Steel & Gold Talwar Blade (0.98m sweeping arc!)
    blade_2d = [
        (wx - 0.022, wy + 0.11),
        (wx - 0.028, wy + 0.34),
        (wx - 0.024, wy + 0.58),
        (wx - 0.008, wy + 0.80),
        (wx + 0.028, wy + 0.98),
        (wx + 0.072, wy + 1.08),  # curved scimitar tip!
        (wx + 0.068, wy + 0.90),
        (wx + 0.048, wy + 0.66),
        (wx + 0.034, wy + 0.40),
        (wx + 0.026, wy + 0.11),
    ]
    bv, bu, bt = e3d.build_extruded_blade(blade_2d, spine_offset_z=wz, max_half_thick=0.011)
    bbi, bbw = _single_weights(len(bv), b_wr)
    parts.append(e3d.MeshPart("talwar_blade", bv, bu, bt, "talwar_steel", bbi, bbw))

    # Gilded ornate blade collar & tip inlay flange
    gv, gu, gt = e3d.build_lofted_tube([
        (np.array([wx + 0.016, wy + 0.82, wz], np.float32), 0.036, 0.015, 0.0, 0.0),
        (np.array([wx + 0.054, wy + 1.01, wz], np.float32), 0.026, 0.013, 1.0, 0.0),
    ], n_seg=8)
    gbi, gbw = _single_weights(len(gv), b_wr)
    parts.append(e3d.MeshPart("talwar_gold_tip", gv, gu, gt, "solar_gold", gbi, gbw))
    return parts


def build_jang_soyeon() -> e3d.RiggedCharacter3D:
    """Character 13: Jang So-yeon (장소연) — Solar Talwar Temple Dancer (concept/12.jpg)."""
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("jang_soyeon", "Jang So-yeon", skel)
    # Rich bronzed sun-kissed warm tan skin (exact 12.jpg!)
    skin_rgb = (204, 142, 98)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(118, 56, 12), iris_main=(228, 152, 28), iris_glow=(255, 228, 108),
        brow_rgb=(96, 24, 24), lip_rgb=(178, 82, 68), lash_rgb=(26, 14, 14),
        blush_rgb=(202, 102, 74), rim_color=(1.0, 0.80, 0.42), eye_style="yeonhwa",
        shadow_tint=(0.72, 0.50, 0.42),
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.70, 0.48, 0.40), spec_color=(1.0, 0.90, 0.78),
        rim_color=(1.0, 0.82, 0.44), roughness=0.46, rim_strength=0.48,
        outline_weight=0.40, outline_color=(0.30, 0.14, 0.10), mat_group=0,
    ))

    hair_alb, hair_norm, _ = make_sai_hair_texture((126, 30, 34), (218, 86, 74), (54, 12, 18), tip_rgb=(156, 44, 42), seed=121)
    ch.add_material(e3d.MaterialSpec(
        name="hair_mahogany", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm,
        shadow_tint=(0.56, 0.24, 0.30), spec_color=(1.0, 0.82, 0.74),
        rim_color=(1.0, 0.74, 0.50), roughness=0.22, rim_strength=0.60,
        normal_strength=0.52, outline_weight=0.42, outline_color=(0.20, 0.05, 0.06), mat_group=2,
    ))
    sc_alb, sc_norm, sc_disp = make_solar_cuirass_texture()
    ch.add_material(e3d.MaterialSpec(
        name="solar_cuirass", shader_type=4, albedo_img=sc_alb, normal_img=sc_norm,
        shadow_tint=(0.56, 0.36, 0.18), spec_color=(1.0, 0.96, 0.78),
        rim_color=(1.0, 0.88, 0.52), roughness=0.16, metallic=0.92, rim_strength=0.78,
        normal_strength=0.60, outline_weight=0.50, outline_color=(0.28, 0.16, 0.06), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="solar_gold", shader_type=4,
        base_color=(0.92, 0.78, 0.36, 1.0), shadow_tint=(0.56, 0.38, 0.18),
        spec_color=(1.0, 0.98, 0.80), rim_color=(1.0, 0.88, 0.54),
        roughness=0.14, metallic=0.94, rim_strength=0.80,
        outline_weight=0.50, outline_color=(0.28, 0.16, 0.06), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="saffron_silk", shader_type=2,
        base_color=(0.94, 0.58, 0.16, 1.0), shadow_tint=(0.64, 0.30, 0.16),
        spec_color=(1.0, 0.90, 0.68), rim_color=(1.0, 0.82, 0.44),
        roughness=0.46, rim_strength=0.52, outline_weight=0.46, outline_color=(0.36, 0.16, 0.04), mat_group=3,
    ))
    ms_alb, ms_norm = make_maroon_sash_texture()
    ch.add_material(e3d.MaterialSpec(
        name="maroon_sash", shader_type=2, albedo_img=ms_alb, normal_img=ms_norm,
        shadow_tint=(0.48, 0.16, 0.20), spec_color=(1.0, 0.86, 0.62),
        rim_color=(1.0, 0.76, 0.42), roughness=0.44, rim_strength=0.54,
        normal_strength=0.44, outline_weight=0.48, outline_color=(0.24, 0.06, 0.06), mat_group=4,
    ))
    bl_alb, bl_norm = make_blade_texture(512, 512)
    ch.add_material(e3d.MaterialSpec(
        name="talwar_steel", shader_type=4, albedo_img=bl_alb, normal_img=bl_norm,
        base_color=(0.44, 0.40, 0.38, 1.0), shadow_tint=(0.30, 0.26, 0.28),
        spec_color=(1.0, 0.96, 0.84), rim_color=(1.0, 0.86, 0.54),
        roughness=0.10, metallic=0.95, rim_strength=0.84,
        normal_strength=0.50, outline_weight=0.54, outline_color=(0.14, 0.10, 0.08), mat_group=7,
    ))

    # Body: Golden Solar Crop-Top cuirass (ri 5..9), bare midriff (ri 2..4), maroon hip base (ri 0..1), bare arms & legs, BAREFOOT!
    def _jang_torso(ri, ci):
        if ri <= 1:
            return "maroon_sash"
        if 5 <= ri <= 9:
            return "solar_cuirass"
        return "skin"

    body_cfg = dict(
        waist_c=0.86, bust_s=1.40, hip_s=1.09,
        torso_mat_fn=_jang_torso,
        arm_mat_fn=lambda side, ri, n_ar, t_mid: "skin",
        hand_mat_fn=lambda side: "skin",
        leg_mat_fn=lambda side, y_mid: "skin",
        thigh_bulge=False,
        footwear="barefoot",
        foot_mat="skin",
    )
    for p in mesh_subd.build_unified_anime_body(
        skel, style="jang", subdiv_levels=2,
        disp_maps={"solar_cuirass": (sc_disp, 0.0024)},
        body_cfg=body_cfg,
    ):
        ch.add_part(p)

    for p in build_pixiv_head_v5(skel, "face", "skin"):
        ch.add_part(p)
    for p in _scale_hair_parts_for_head(_build_jang_hair_and_jewels(skel)):
        ch.add_part(p)

    # Billowing Asymmetric Saffron-Orange Harem Dhoti Trouser (full billowing leg on RIGHT, dramatic open thigh slit on LEFT, 12.jpg!)
    b_th_r = skel.name_to_idx["thigh_r"]
    b_sh_r = skel.name_to_idx["shin_r"]
    b_pel = skel.name_to_idx["pelvis"]
    # Right billowing saffron harem leg
    harem_specs = [
        (-0.095, 0.880, 0.000, 0.125, 0.118, b_pel, b_th_r, 0.65),
        (-0.105, 0.720, 0.005, 0.148, 0.136, b_th_r, b_sh_r, 0.90),
        (-0.102, 0.520, 0.004, 0.128, 0.120, b_th_r, b_sh_r, 0.50),
        (-0.096, 0.310, 0.002, 0.104, 0.098, b_sh_r, b_th_r, 0.88),
        (-0.094, 0.165, 0.000, 0.056, 0.054, b_sh_r, b_th_r, 1.00),
    ]
    n_s = 24
    h_grid = np.zeros((len(harem_specs), n_s + 1, 3), np.float32)
    h_uv = np.zeros((len(harem_specs), n_s + 1, 2), np.float32)
    h_bi = np.zeros((len(harem_specs) * (n_s + 1), 4), np.int32)
    h_bw = np.zeros((len(harem_specs) * (n_s + 1), 4), np.float32)
    for ri, (cx, yv, cz, rx, rz, ba, bb, wa) in enumerate(harem_specs):
        for ci in range(n_s + 1):
            th = (ci / float(n_s)) * 2.0 * math.pi
            pleat = 1.0 + 0.09 * math.sin(th * 7.0 + ri * 0.7)
            h_grid[ri, ci] = (cx + math.sin(th) * rx * pleat, yv, cz + math.cos(th) * rz * pleat)
            h_uv[ri, ci] = (ci / float(n_s), ri / float(len(harem_specs) - 1))
            idx = ri * (n_s + 1) + ci
            h_bi[idx, 0], h_bi[idx, 1] = ba, bb
            h_bw[idx, 0], h_bw[idx, 1] = wa, 1.0 - wa
    hv, hu, ht = _build_grid_mesh(h_grid, h_uv)
    ch.add_part(e3d.MeshPart("jang_saffron_dhoti_r", hv, hu, ht, "saffron_silk", h_bi, h_bw))

    # Saffron flowing outer drape behind/side of left hip (leaves front left thigh dramatically bare like 12.jpg!)
    dhoti_drape = gk.build_lined_skirt(
        skel, "jang", "jang_saffron_drape", "saffron_silk",
        y_top=0.920,
        hem_y=lambda th: np.where(
            (np.cos(th) > 0.15) & (np.sin(th) > 0.05),
            0.840,
            0.420 + 0.08 * np.cos(th),
        ),
        flare=0.145,
        fold=lambda u, th: np.sin(th * 9.0) * 0.75 + np.cos(th * 4.0) * 0.25,
        fold_amp=(0.004, 0.026),
        n_rows=18, n_cols=96,
        contact_y=0.920,
    )
    ch.add_part(dhoti_drape)

    # Maroon Gold-Embroidered Waist Sash Belt + Flowing Front & Rear Apron Loincloth Panels + Golden Diamond Buckle!
    ch.add_part(gk.build_waist_belt(skel, "jang", "jang_waist_gold_belt", "solar_gold", 0.905, 0.955, lift=0.013))
    b_sf, b_sb = skel.name_to_idx["skirt_f"], skel.name_to_idx["skirt_b"]
    for pname, z_sign, b_sk in (("front", 1.0, b_sf), ("back", -1.0, b_sb)):
        ap_pts = [
            (0.0, 0.905, z_sign * 0.118),
            (0.0, 0.745, z_sign * 0.148),
            (0.0, 0.565, z_sign * 0.168),
            (0.0, 0.390, z_sign * 0.175),
        ]
        av, au, at = e3d.build_ribbon_strand(ap_pts, [0.068, 0.092, 0.118, 0.132], normal_dir=(0, 0, z_sign), n_cross=7)
        abi = np.zeros((len(av), 4), np.int32); abw = np.zeros((len(av), 4), np.float32)
        for vi in range(len(av)):
            t = float(np.clip((0.905 - av[vi, 1]) / 0.52, 0.0, 1.0))
            abi[vi, 0], abi[vi, 1] = b_pel, b_sk
            abw[vi, 0], abw[vi, 1] = 1.0 - 0.72 * t, 0.72 * t
        ch.add_part(e3d.MeshPart(f"jang_maroon_apron_{pname}", av, au, at, "maroon_sash", abi, abw, sim_role="skirt"))

    # Sculpted Golden Diamond Waist Buckle
    dv, du, dt = e3d.build_uv_sphere((0.0, 0.922, 0.132), 0.046, 0.056, 0.018, n_u=8, n_v=6)
    dbi, dbw = _single_weights(len(dv), b_pel)
    ch.add_part(e3d.MeshPart("jang_belt_buckle", dv, du, dt, "solar_gold", dbi, dbw))

    # ASYMMETRIC GOLDEN ARMOR: Right shoulder cap, twin upper armlets, twin long forearm bracers, LEFT shin greave & RIGHT anklet!
    b_ua_r = skel.name_to_idx["upper_arm_r"]
    p_sh_r = np.array(skel.bones[b_ua_r].head, np.float32)
    p_el_r = np.array(skel.bones[skel.name_to_idx["forearm_r"]].head, np.float32)
    sh_v, sh_u, sh_t = e3d.build_lofted_tube([
        (p_sh_r + np.array([0.016, 0.018, 0.0], np.float32), 0.056, 0.060, 0.0, 0.0),
        (p_sh_r * 0.72 + p_el_r * 0.28 + np.array([0.0, 0.010, 0.0], np.float32), 0.064, 0.066, 0.5, 0.0),
        (p_sh_r * 0.56 + p_el_r * 0.44, 0.052, 0.054, 1.0, 0.0),
    ], n_seg=18)
    shbi, shbw = _single_weights(len(sh_v), b_ua_r)
    ch.add_part(e3d.MeshPart("jang_shoulder_cap_r", sh_v, sh_u, sh_t, "solar_gold", shbi, shbw))

    bracers: List[e3d.MeshPart] = []
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        _add_bracer_tube(bracers, skel, side, 0.22, 0.94, 1.18, "solar_gold", f"jang_bracer_{sn}")
        # Sculpted Golden Upper Armlet
        b_ua = skel.name_to_idx[f"upper_arm_{sn}"]
        pu0 = np.array(skel.bones[b_ua].head, np.float32)
        pu1 = np.array(skel.bones[skel.name_to_idx[f"forearm_{sn}"]].head, np.float32)
        pm = pu0 * 0.46 + pu1 * 0.54
        av, au, at = e3d.build_lofted_tube([
            (pm + np.array([0.0, 0.014, 0.0], np.float32), 0.049, 0.049, 0.0, 0.0),
            (pm - np.array([0.0, 0.014, 0.0], np.float32), 0.047, 0.047, 1.0, 0.0),
        ], n_seg=16)
        abi, abw = _single_weights(len(av), b_ua)
        bracers.append(e3d.MeshPart(f"jang_armlet_{sn}", av, au, at, "solar_gold", abi, abw))
    for p in bracers:
        ch.add_part(p)

    # Asymmetric Golden Shin Greave on LEFT leg (12.jpg!)
    b_sh_l = skel.name_to_idx["shin_l"]
    glv, glu, glt = e3d.build_lofted_tube([
        (np.array([0.094, 0.135, 0.002], np.float32), 0.042, 0.044, 0.0, 0.0),
        (np.array([0.094, 0.305, 0.002], np.float32), 0.064, 0.068, 0.55, 0.0),
        (np.array([0.094, 0.475, 0.016], np.float32), 0.056, 0.062, 1.0, 0.0),
    ], n_seg=18)
    glbi, glbw = _single_weights(len(glv), b_sh_l)
    ch.add_part(e3d.MeshPart("jang_shin_greave_l", glv, glu, glt, "solar_gold", glbi, glbw))

    # Golden Anklet on RIGHT ankle + barefoot golden toe-straps on both feet
    b_ft_r = skel.name_to_idx["foot_r"]
    akv, aku, akt = e3d.build_lofted_tube([
        (np.array([-0.094, 0.115, 0.000], np.float32), 0.042, 0.044, 0.0, 0.0),
        (np.array([-0.094, 0.145, 0.000], np.float32), 0.043, 0.045, 1.0, 0.0),
    ], n_seg=16)
    akbi, akbw = _single_weights(len(akv), b_sh_r)
    ch.add_part(e3d.MeshPart("jang_anklet_r", akv, aku, akt, "solar_gold", akbi, akbw))
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        b_ft = skel.name_to_idx[f"foot_{sn}"]
        fx = side * 0.094
        tsv, tsu, tst = e3d.build_ribbon_strand(
            [(fx - 0.026, 0.044, 0.012), (fx, 0.036, 0.072), (fx, 0.022, 0.125)],
            [0.006, 0.008, 0.005], normal_dir=(0, 1, 0.2), n_cross=4,
        )
        tsbi, tsbw = _single_weights(len(tsv), b_ft)
        ch.add_part(e3d.MeshPart(f"jang_foot_strap_{sn}", tsv, tsu, tst, "solar_gold", tsbi, tsbw))

    # Prominent sculpted 3D Golden Sunburst Emblem centered on chest cuirass (12.jpg!)
    b_ch_j = skel.name_to_idx["chest"]
    ch.add_part(_build_5pt_star(0.0, 1.224, 0.136, 0.056, 0.030, 0.011, b_ch_j, "solar_gold", "jang_chest_sun_a"))
    ch.add_part(_build_5pt_star(0.0, 1.224, 0.138, 0.052, 0.028, 0.010, b_ch_j, "solar_gold", "jang_chest_sun_b", yaw_deg=0.0))
    sdv, sdu, sdt = e3d.build_uv_sphere((0.0, 1.224, 0.142), 0.028, 0.028, 0.012, n_u=14, n_v=10)
    sdbi, sdbw = _single_weights(len(sdv), b_ch_j)
    ch.add_part(e3d.MeshPart("jang_chest_sun_core", sdv, sdu, sdt, "solar_gold", sdbi, sdbw))

    for p in _build_jang_talwar(skel):
        ch.add_part(p)

    return ch


# ============================================================================
# CHARACTER 14: YOO EUN-CHAE (유은채) — Ivory Winged-Heel Recurve Archer (13.jpg)
# ============================================================================

def make_ivory_pleat_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """Soft matte alabaster-ivory Grecian draped silk with subtle vertical fine pleats (13.jpg!)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / (w - 1), yy / (h - 1)
    pleat = np.sin(u * 26.0 * math.pi) * 0.5 + 0.5
    col = np.zeros((h, w, 3), np.float32)
    col[..., 0] = 236 + 10 * pleat - 10 * v
    col[..., 1] = 230 + 10 * pleat - 12 * v
    col[..., 2] = 220 + 8 * pleat - 14 * v
    hf = 0.5 + 0.18 * pleat
    return Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB"), e3d.height_to_normal_map(hf.astype(np.float32), 1.6)


def _build_yoo_hair_and_clips(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Sleek platinum-ivory chin-length bob with twin golden crescent/ring temple clips (13.jpg!)."""
    parts = _build_sculpted_hair_crown(skel, "hair_ivory", part_x=-0.018)
    b_hd = skel.name_to_idx["head"]

    # Soft side-swept platinum-ivory bangs (exact 13.jpg!)
    bang_specs = [
        (-0.078, -0.092, -0.092, 1.500, 0.082, 0.024, 0.008),
        (-0.052, -0.064, -0.060, 1.536, 0.096, 0.024, 0.008),
        (-0.024, -0.032, -0.018, 1.544, 0.104, 0.025, 0.009),
        ( 0.008,  0.004,  0.022, 1.546, 0.105, 0.024, 0.008),
        ( 0.040,  0.048,  0.058, 1.538, 0.098, 0.024, 0.008),
        ( 0.072,  0.088,  0.092, 1.506, 0.084, 0.024, 0.008),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.25, 1.694, 0.012), (xc * 0.78, 1.656, zm - 0.016), (xm, 1.596, zm), (xt, yt, zm - 0.004)]
        parts.append(_hair_lock(f"yoo_bang_{i}", pts, [wb * 0.85, wb * 1.06, wb * 0.98, tw],
                                "hair_ivory", skel, head_only=True, sim_role="hair_bang"))

    # Sleek tucked chin-length bob curtains curving gently inward around jawline (13.jpg!)
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        for k, (zo, xo_m, xo_e, y_e) in enumerate([
            ( 0.042, 0.108, 0.082, 1.432),
            ( 0.002, 0.118, 0.096, 1.418),
            (-0.046, 0.114, 0.098, 1.410),
        ]):
            pts = [
                (side * 0.068, 1.662, zo * 0.35),
                (side * xo_m,  1.570, zo * 0.85),
                (side * (xo_m * 1.02), 1.490, zo),
                (side * xo_e,  y_e,   zo * 0.85),
            ]
            parts.append(_hair_lock(f"yoo_bob_{sn}_{k}", pts, [0.026, 0.036, 0.034, 0.008],
                                    "hair_ivory", skel, head_only=True, sim_role="hair_side"))

    for bi, xo in enumerate([-0.082, -0.042, 0.0, 0.042, 0.082]):
        pts = [(xo * 0.4, 1.678, -0.030), (xo * 0.92, 1.568, -0.116), (xo * 1.06, 1.472, -0.122), (xo * 0.96, 1.404, -0.094)]
        parts.append(_hair_lock(f"yoo_back_{bi}", pts, [0.026, 0.044, 0.042, 0.010],
                                "hair_ivory", skel, head_only=True, sim_role="hair_back"))

    # Twin sculpted Golden Ring / Crescent Temple Hair Clips (exact 13.jpg!)
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        c_pts = []
        for k in range(11):
            a = math.radians(-110.0 + 220.0 * (k / 10.0))
            c_pts.append((
                np.array([side * (0.098 + 0.008 * math.cos(a)), 1.608 + 0.022 * math.sin(a), 0.078 + 0.016 * math.cos(a)], np.float32),
                0.0060, 0.0060, k / 10.0, 0.0,
            ))
        cv, cu, ct = e3d.build_lofted_tube(c_pts, n_seg=8)
        cbi, cbw = _single_weights(len(cv), b_hd)
        parts.append(e3d.MeshPart(f"yoo_clip_{sn}", cv, cu, ct, "arch_gold", cbi, cbw))

    return parts


def _build_yoo_bow_quiver_wings(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """
    Iconic Archery Kit (13.jpg!):
      * LEFT HAND (`hand_l`): Graceful Ivory & Gold Recurve Bow + taut bowstring + fluffy feathered lower charm!
      * RIGHT HAND (`weapon_root`): Golden-Fletched Steel War-Arrow poised to draw & loose!
      * RIGHT HIP (`pelvis`): Diagonal brown leather belt + angled brown leather quiver stocked with 5 golden-fletched arrows!
      * ANKLES (`foot_r`, `foot_l`): Miniature sculpted Golden-Ivory Hermes Wings on strappy heels!
    """
    parts: List[e3d.MeshPart] = []
    b_wr = skel.name_to_idx["weapon_root"]
    b_hl = skel.name_to_idx["hand_l"]
    b_pel = skel.name_to_idx["pelvis"]

    # --- LEFT HAND: Graceful Carved Ivory & Gold Recurve Bow (1.28 m span!) ---
    # In bind pose hand_l is at (+0.28, 0.81, 0.05) pointing along -Y; in T-pose left arm rotates +88 deg Z
    # so +X in bind pose becomes +Y (vertical!) in T-pose! Let's orient bow limbs along X so in T-pose
    # the bow stands cleanly VERTICAL in her outstretched left hand just like a proud archer!
    lx, ly, lz = 0.28, 0.81, 0.05
    bow_s = np.linspace(-1.0, 1.0, 21)
    bow_pts = []
    for k, s in enumerate(bow_s):
        # Recurve S-limb profile: arches forward (+Y in bind / -X in T-pose) then tips sweep back gracefully!
        a_s = abs(float(s))
        bx = lx + float(s) * 0.60
        by = ly - 0.20 * (a_s ** 1.35) + 0.115 * (max(0.0, a_s - 0.62) / 0.38) ** 1.5
        rad = 0.026 - 0.011 * (a_s ** 1.15)
        bow_pts.append((np.array([bx, by, lz], np.float32), rad * 0.82, rad * 1.15, k / 20.0, 0.0))
    bv, bu, bt = e3d.build_lofted_tube(bow_pts, n_seg=10)
    bbi, bbw = _single_weights(len(bv), b_hl)
    parts.append(e3d.MeshPart("yoo_recurve_bow", bv, bu, bt, "ivory_bow", bbi, bbw))

    # Golden Riser Grip + Golden Limb Tips
    rv, ru, rt = e3d.build_lofted_tube([
        (np.array([lx - 0.11, ly + 0.002, lz], np.float32), 0.019, 0.022, 0.0, 0.0),
        (np.array([lx,        ly + 0.005, lz], np.float32), 0.022, 0.024, 0.5, 0.0),
        (np.array([lx + 0.11, ly + 0.002, lz], np.float32), 0.019, 0.022, 1.0, 0.0),
    ], n_seg=12)
    rbi, rbw = _single_weights(len(rv), b_hl)
    parts.append(e3d.MeshPart("yoo_bow_riser", rv, ru, rt, "arch_gold", rbi, rbw))

    # Taut Silver Bowstring connecting upper & lower nock tips
    tip_lo = bow_pts[0][0]
    tip_hi = bow_pts[-1][0]
    stv, stu, stt = e3d.build_lofted_tube([
        (tip_lo, 0.0048, 0.0048, 0.0, 0.0),
        (0.5 * (tip_lo + tip_hi), 0.0048, 0.0048, 0.5, 0.0),
        (tip_hi, 0.0048, 0.0048, 1.0, 0.0),
    ], n_seg=6)
    stbi, stbw = _single_weights(len(stv), b_hl)
    parts.append(e3d.MeshPart("yoo_bowstring", stv, stu, stt, "arch_gold", stbi, stbw))

    # Signature Peach-Cream Feathered Charm dangling from lower bow tip (exact 13.jpg!)
    ch_pts = [
        (lx - 0.24, ly - 0.08, lz),
        (lx - 0.34, ly - 0.16, lz + 0.01),
        (lx - 0.45, ly - 0.24, lz + 0.01),
    ]
    fv, fu, ft = e3d.build_ribbon_strand(ch_pts, [0.016, 0.036, 0.006], normal_dir=(0, 0, 1), n_cross=5)
    fbi, fbw = _single_weights(len(fv), b_hl)
    parts.append(e3d.MeshPart("yoo_bow_feather", fv, fu, ft, "feather_peach", fbi, fbw))

    # --- RIGHT HAND (`weapon_root`): Drawn Golden-Fletched Steel War-Arrow! ---
    wx, wy, wz = -0.28, 0.81, 0.05
    av, au, at = e3d.build_lofted_tube([
        (np.array([wx, wy - 0.18, wz], np.float32), 0.0055, 0.0055, 0.0, 0.0),
        (np.array([wx, wy + 0.62, wz], np.float32), 0.0060, 0.0060, 0.88, 0.0),
        (np.array([wx, wy + 0.72, wz], np.float32), 0.001, 0.001, 1.0, 0.0),
    ], n_seg=8)
    abi, abw = _single_weights(len(av), b_wr)
    parts.append(e3d.MeshPart("yoo_arrow_shaft", av, au, at, "arch_gold", abi, abw))

    ah_2d = [(wx - 0.004, wy + 0.59), (wx - 0.022, wy + 0.61), (wx, wy + 0.73), (wx + 0.022, wy + 0.61), (wx + 0.004, wy + 0.59)]
    ahv, ahu, aht = e3d.build_extruded_blade(ah_2d, spine_offset_z=wz, max_half_thick=0.006)
    ahbi, ahbw = _single_weights(len(ahv), b_wr)
    parts.append(e3d.MeshPart("yoo_arrow_head", ahv, ahu, aht, "arrow_steel", ahbi, ahbw))

    # Golden arrow fletching vanes
    for fside in (-1.0, 1.0):
        flv, flu, flt = e3d.build_ribbon_strand(
            [(wx, wy - 0.16, wz), (wx + fside * 0.026, wy - 0.08, wz), (wx + fside * 0.018, wy - 0.01, wz)],
            [0.008, 0.018, 0.006], normal_dir=(0, 0, 1), n_cross=4,
        )
        flbi, flbw = _single_weights(len(flv), b_wr)
        parts.append(e3d.MeshPart(f"yoo_arrow_fletch_{int(fside)}", flv, flu, flt, "feather_peach", flbi, flbw))

    # --- RIGHT HIP: Espresso-Brown Leather Quiver stocked with 5 Arrows + Diagonal Leather Belt (13.jpg!) ---
    q_top = np.array([-0.215, 0.960, -0.028], np.float32)
    q_bot = np.array([-0.175, 0.585, -0.048], np.float32)
    qv, qu, qt = e3d.build_lofted_tube([
        (q_bot, 0.022, 0.024, 0.0, 0.0),
        (q_bot * 0.65 + q_top * 0.35, 0.040, 0.044, 0.35, 0.0),
        (q_top, 0.050, 0.054, 1.0, 0.0),
    ], n_seg=14)
    qbi, qbw = _single_weights(len(qv), b_pel)
    parts.append(e3d.MeshPart("yoo_hip_quiver", qv, qu, qt, "arch_leather", qbi, qbw))

    q_dir = q_top - q_bot
    q_dir /= (np.linalg.norm(q_dir) + 1e-8)
    for qi, (ox, oz) in enumerate([(-0.020, -0.012), (0.0, -0.016), (0.020, -0.010), (-0.012, 0.014), (0.014, 0.014)]):
        p0 = q_top + np.array([ox, -0.04, oz], np.float32)
        p1 = p0 + q_dir * 0.19
        qa_v, qa_u, qa_t = e3d.build_lofted_tube([(p0, 0.005, 0.005, 0.0, 0.0), (p1, 0.005, 0.005, 1.0, 0.0)], n_seg=6)
        qabi, qabw = _single_weights(len(qa_v), b_pel)
        parts.append(e3d.MeshPart(f"yoo_qarrow_{qi}", qa_v, qa_u, qa_t, "arch_gold", qabi, qabw))
        qf_v, qf_u, qf_t = e3d.build_ribbon_strand(
            [tuple((p1 - q_dir * 0.07).tolist()), tuple((p1 - q_dir * 0.02).tolist()), tuple((p1 + q_dir * 0.02).tolist())],
            [0.014, 0.022, 0.008], normal_dir=(0, 0, 1), n_cross=4,
        )
        qfbi, qfbw = _single_weights(len(qf_v), b_pel)
        parts.append(e3d.MeshPart(f"yoo_qfletch_{qi}", qf_v, qf_u, qf_t, "feather_peach", qfbi, qfbw))

    # --- ANKLES: Iconic Sculpted Miniature Golden-Ivory Hermes Wings on Strappy Sandals (13.jpg!) ---
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        b_ft = skel.name_to_idx[f"foot_{sn}"]
        fx = side * 0.094
        # Ankle strap
        asv, asu, ast = e3d.build_lofted_tube([
            (np.array([fx, 0.100, 0.002], np.float32), 0.041, 0.043, 0.0, 0.0),
            (np.array([fx, 0.118, 0.002], np.float32), 0.041, 0.043, 1.0, 0.0),
        ], n_seg=14)
        asbi, asbw = _single_weights(len(asv), b_ft)
        parts.append(e3d.MeshPart(f"yoo_sandal_strap_{sn}", asv, asu, ast, "arch_gold", asbi, asbw))
        # Iconic miniature winged-heel feathers flaring outward from outer ankle!
        w_pts = [
            (fx + side * 0.032, 0.106, -0.012),
            (fx + side * 0.068, 0.146, -0.038),
            (fx + side * 0.092, 0.184, -0.056),
        ]
        wv, wu, wt = e3d.build_ribbon_strand(w_pts, [0.020, 0.034, 0.007], normal_dir=(0, 0.2, 1), n_cross=5)
        wbi, wbw = _single_weights(len(wv), b_ft)
        parts.append(e3d.MeshPart(f"yoo_ankle_wing_{sn}", wv, wu, wt, "arch_gold", wbi, wbw))

    return parts


def build_yoo_eunchae() -> e3d.RiggedCharacter3D:
    """Character 14: Yoo Eun-chae (유은채) — Ivory Winged-Heel Recurve Archer (concept/13.jpg)."""
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("yoo_eunchae", "Yoo Eun-chae", skel)
    skin_rgb = (254, 236, 226)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(84, 88, 102), iris_main=(164, 170, 184), iris_glow=(234, 238, 246),
        brow_rgb=(156, 148, 144), lip_rgb=(224, 134, 138), lash_rgb=(44, 40, 46),
        blush_rgb=(248, 162, 170), rim_color=(1.0, 0.94, 0.78), eye_style="seolrin",
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.88, 0.75, 0.80), spec_color=(1.0, 0.96, 0.92),
        rim_color=(1.0, 0.94, 0.80), roughness=0.52, rim_strength=0.42,
        outline_weight=0.38, outline_color=(0.44, 0.28, 0.28), mat_group=0,
    ))

    hair_alb, hair_norm, _ = make_sai_hair_texture((198, 190, 182), (244, 240, 232), (118, 112, 120), tip_rgb=(210, 202, 194), seed=131)
    ch.add_material(e3d.MaterialSpec(
        name="hair_ivory", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm,
        shadow_tint=(0.60, 0.56, 0.66), spec_color=(0.98, 0.96, 0.92),
        rim_color=(1.0, 0.92, 0.76), roughness=0.28, rim_strength=0.46,
        normal_strength=0.46, outline_weight=0.40, outline_color=(0.30, 0.26, 0.28), mat_group=2,
    ))
    iv_alb, iv_norm = make_ivory_pleat_texture()
    ch.add_material(e3d.MaterialSpec(
        name="ivory_dress", shader_type=2, albedo_img=iv_alb, normal_img=iv_norm,
        shadow_tint=(0.70, 0.66, 0.74), spec_color=(1.0, 0.98, 0.94),
        rim_color=(1.0, 0.94, 0.80), roughness=0.48, rim_strength=0.48,
        normal_strength=0.44, outline_weight=0.42, outline_color=(0.34, 0.30, 0.32), mat_group=3,
    ))
    pat_norm, _ = make_patent_leather_maps()
    ch.add_material(e3d.MaterialSpec(
        name="arch_leather", shader_type=2, normal_img=pat_norm,
        base_color=(0.34, 0.20, 0.14, 1.0), shadow_tint=(0.24, 0.14, 0.14),
        spec_color=(0.86, 0.74, 0.62), rim_color=(1.0, 0.88, 0.68),
        roughness=0.38, rim_strength=0.50, normal_strength=0.40,
        outline_weight=0.48, outline_color=(0.14, 0.08, 0.06), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="arch_gold", shader_type=4,
        base_color=(0.90, 0.74, 0.36, 1.0), shadow_tint=(0.56, 0.38, 0.20),
        spec_color=(1.0, 0.96, 0.80), rim_color=(1.0, 0.90, 0.62),
        roughness=0.16, metallic=0.90, rim_strength=0.76,
        outline_weight=0.48, outline_color=(0.28, 0.18, 0.08), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="ivory_bow", shader_type=3,
        base_color=(0.94, 0.91, 0.85, 1.0), shadow_tint=(0.66, 0.62, 0.70),
        spec_color=(1.0, 0.98, 0.92), rim_color=(1.0, 0.92, 0.72),
        roughness=0.22, rim_strength=0.62, outline_weight=0.46, outline_color=(0.30, 0.26, 0.24), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="feather_peach", shader_type=2,
        base_color=(0.98, 0.86, 0.76, 1.0), shadow_tint=(0.76, 0.56, 0.54),
        spec_color=(1.0, 0.96, 0.90), rim_color=(1.0, 0.88, 0.72),
        roughness=0.52, rim_strength=0.54, outline_weight=0.38, outline_color=(0.44, 0.28, 0.24), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="arrow_steel", shader_type=4,
        base_color=(0.82, 0.85, 0.92, 1.0), shadow_tint=(0.48, 0.52, 0.68),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.90, 0.94, 1.0),
        roughness=0.10, metallic=0.96, rim_strength=0.82,
        outline_weight=0.50, outline_color=(0.16, 0.18, 0.26), mat_group=7,
    ))

    # Body: Sleeveless Ivory Grecian Bodice (ri 0..9), bare arms & slender bare legs, sandal_heel footwear!
    body_cfg = dict(
        waist_c=0.89, bust_s=1.28, hip_s=1.06,
        torso_mat_fn=lambda ri, ci: "skin" if ri >= 10 else "ivory_dress",
        arm_mat_fn=lambda side, ri, n_ar, t_mid: "skin",
        hand_mat_fn=lambda side: "skin",
        leg_mat_fn=lambda side, y_mid: "skin",
        thigh_bulge=False,
        footwear="sandal_heel",
        foot_mat="skin",
        heel_mat="ivory_bow",
        heel_h=0.072,
    )
    for p in mesh_subd.build_unified_anime_body(skel, style="yoo", subdiv_levels=2, body_cfg=body_cfg):
        ch.add_part(p)

    for p in build_pixiv_head_v5(skel, "face", "skin"):
        ch.add_part(p)
    for p in _scale_hair_parts_for_head(_build_yoo_hair_and_clips(skel)):
        ch.add_part(p)

    # Signature Asymmetric Accordion-Pleated Ivory Skirt (short right thigh mini -> long sweeping left pleated drape, 13.jpg!)
    skirt = gk.build_lined_skirt(
        skel, "yoo", "yoo_asymmetric_skirt", "ivory_dress",
        y_top=0.985,
        hem_y=lambda th: np.where(
            np.sin(th) > -0.10,
            0.340 + 0.340 * np.clip(1.0 - np.sin(th), 0.0, 1.0),
            0.695 - 0.06 * np.clip(-np.cos(th), 0.0, 1.0),
        ),
        flare=0.175,
        fold=lambda u, th: np.sin(th * 24.0),
        fold_amp=(0.003, 0.032),
        n_rows=22, n_cols=120,
        contact_y=0.985,
    )
    ch.add_part(skirt)

    # Diagonal Brown Leather Quiver Waist Belt
    ch.add_part(gk.build_waist_belt(skel, "yoo", "yoo_leather_belt", "arch_leather", 0.945, 0.988, lift=0.012))

    # Espresso-Brown Multi-Buckled Leather Archery Bracers on BOTH forearms (13.jpg!)
    bracers: List[e3d.MeshPart] = []
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        _add_bracer_tube(bracers, skel, side, 0.16, 0.92, 1.18, "arch_leather", f"yoo_bracer_{sn}", bands=3, band_mat="arch_gold")
    for p in bracers:
        ch.add_part(p)

    # Sculpted Grecian Dress Shoulder Straps + Diagonal Brown Leather Quiver Chest Strap (13.jpg!)
    b_ch_y = skel.name_to_idx["chest"]
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        gs_pts = [
            (side * 0.092, 1.288,  0.092),
            (side * 0.096, 1.352,  0.044),
            (side * 0.090, 1.358, -0.024),
            (side * 0.082, 1.286, -0.088),
        ]
        gsv, gsu, gst = e3d.build_ribbon_strand(gs_pts, [0.022, 0.020, 0.020, 0.022], normal_dir=(0, 0.6, 0.5), n_cross=4)
        gsbi, gsbw = _single_weights(len(gsv), b_ch_y)
        ch.add_part(e3d.MeshPart(f"yoo_dress_strap_{sn}", gsv, gsu, gst, "ivory_dress", gsbi, gsbw))

    # Recurve Bow (hand_l) + Drawn Arrow (weapon_root) + Hip Quiver + Ankle Hermes Wings
    for p in _build_yoo_bow_quiver_wings(skel):
        ch.add_part(p)

    return ch
