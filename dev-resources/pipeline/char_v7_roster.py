"""
Immortal Blades Tournament — Characters v7 Roster Expansion (Unified Catmull-Clark SubD + Garment Kit v2):
  3. Han Chae-ryeon (한채련) — Jade Talon Arbiter (concept/characters.zip -> 3.png)
  4. Ryu Seol-ah    (류설아) — Porcelain Requiem Bell-Maiden (concept/characters.zip -> 4.jpg)
  5. Kang Ye-seul   (강예슬) — Crescent Talisman Exorcist (concept/characters.zip -> 6.jpg)
  6. Shin Ah-rin    (신아린) — Violet Bell-Moon Assassin (concept/characters.zip -> 7.jpg)

Every character shares the watertight Catmull-Clark SubD body topology, PaintTool SAI template-exact
multi-expression faces with face normal maps, 3-tier silky Pixiv hair, true asymmetrical attire/weapons,
and full 30-bone rig compatibility (zero-slide mocap-v1 + DQS + PBD cloth/hair).
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import engine3d as e3d
import garment_kit as gk
import mesh_subd
from char_models import create_humanoid_skeleton
from char_v5 import (
    EXPRESSIONS,
    _build_grid_mesh,
    _build_sai_hair_ribbon,
    _build_sculpted_hair_crown,
    _build_sculpted_ribbon_bow,
    _chain_weights_by_param,
    _compute_ao_gradient,
    _scale_hair_parts_for_head,
    _single_weights,
    build_pixiv_head_v5,
    make_blade_texture,
    make_face_normal_map,
    make_patent_leather_maps,
    make_sai_hair_texture,
    paint_sai_pixiv_face,
)


# ============================================================================
# SHARED TEXTURE PAINTERS FOR NEW ROSTER
# ============================================================================

def _add_face_expressions(
    ch: e3d.RiggedCharacter3D,
    skin_rgb: Tuple[int, int, int],
    iris_dark: Tuple[int, int, int],
    iris_main: Tuple[int, int, int],
    iris_glow: Tuple[int, int, int],
    brow_rgb: Tuple[int, int, int],
    lip_rgb: Tuple[int, int, int],
    lash_rgb: Tuple[int, int, int],
    blush_rgb: Tuple[int, int, int],
    rim_color: Tuple[float, float, float],
    eye_style: str,
    shadow_tint: Tuple[float, float, float] = (0.89, 0.76, 0.80),
):
    face_norm = make_face_normal_map(512)
    for expr in EXPRESSIONS:
        albedo_f, ilm_f = paint_sai_pixiv_face(
            skin=skin_rgb,
            iris_dark=iris_dark,
            iris_main=iris_main,
            iris_glow=iris_glow,
            brow_rgb=brow_rgb,
            lip_rgb=lip_rgb,
            lash_rgb=lash_rgb,
            blush_rgb=blush_rgb,
            eye_style=eye_style,
            expression=expr,
            size=1024,
        )
        mname = "face" if expr == "neutral" else f"face_{expr}"
        ch.add_material(e3d.MaterialSpec(
            name=mname, shader_type=7, albedo_img=albedo_f, normal_img=face_norm, spec_img=ilm_f,
            shadow_tint=shadow_tint, spec_color=(1.0, 0.98, 0.96),
            rim_color=rim_color, roughness=0.45, rim_strength=0.30,
            normal_strength=0.22, outline_weight=0.36, outline_color=(0.34, 0.18, 0.24), mat_group=1,
        ))


def make_runic_gauntlet_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """Brushed titanium vambrace with glowing emerald-jade Taoist/cyber circuit runes (Han Chae-ryeon, 3.png)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    # Brushed steel grain + subtle bevel sheen
    grain = np.sin(v * 210.0) * 6.0 + np.sin(u * 14.0) * 10.0
    base = np.zeros((h, w, 3), np.float32)
    base[..., 0] = 148 + grain
    base[..., 1] = 158 + grain
    base[..., 2] = 166 + grain
    # Dark inner strap band on sides (u < 0.18 or u > 0.82)
    strap = (u < 0.18) | (u > 0.82)
    base[strap] = np.array([26, 30, 34], np.float32)

    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    # Glowing emerald-jade runic filigree along outer vambrace spine (u ~ 0.5)
    cx = w // 2
    rune_col = (54, 242, 146)
    glow_col = (26, 152, 92)
    for k in range(6):
        yc = int((0.14 + k * 0.14) * h)
        # Glow stroke + sharp core rune
        for col, lw in ((glow_col, 7), (rune_col, 3)):
            d.line([(cx - 32, yc), (cx + 32, yc)], fill=col, width=lw)
            d.polygon([(cx, yc - 24), (cx + 22, yc), (cx, yc + 24), (cx - 22, yc)], outline=col, width=lw)
            d.line([(cx - 44, yc - 14), (cx - 18, yc + 18)], fill=col, width=lw)
            d.line([(cx + 44, yc - 14), (cx + 18, yc + 18)], fill=col, width=lw)
    # Emerald cross-lacing on inner black leather strap regions
    for sx in (int(0.09 * w), int(0.91 * w)):
        for k in range(7):
            y0 = int((0.12 + k * 0.12) * h)
            d.line([(sx - 22, y0), (sx + 22, y0 + 28)], fill=rune_col, width=4)
            d.line([(sx + 22, y0), (sx - 22, y0 + 28)], fill=rune_col, width=4)
    # Steel panel border trims
    d.line([(int(0.18 * w), 0), (int(0.18 * w), h)], fill=(76, 82, 90), width=5)
    d.line([(int(0.82 * w), 0), (int(0.82 * w), h)], fill=(76, 82, 90), width=5)

    # Height / normal map
    hf = 0.5 + 0.08 * np.sin(u * math.pi * 6.0) + 0.04 * np.sin(v * 90.0)
    hf = np.where(strap, hf - 0.14, hf)
    norm = e3d.height_to_normal_map(hf.astype(np.float32), strength=2.6)
    return img, norm


def make_white_blouse_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """Crisp tailored white dress blouse with subtle cool-lilac anime shadow fold weave & button placket (3.png)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    fold = 0.5 + 0.5 * np.sin(u * 14.0 * math.pi + np.sin(v * 6.0 * math.pi) * 0.8)
    weave = 0.5 + 0.5 * np.sin(xx * 0.9) * np.sin(yy * 0.9)
    # Tailored cotton poplin: cool lilac-grey body with soft vertical drape shading
    drape = 1.0 - 0.11 * np.abs(u - 0.5) * 2.0
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = (196 + 10 * fold - 4 * weave) * drape
    arr[..., 1] = (201 + 10 * fold - 4 * weave) * drape
    arr[..., 2] = (216 + 9 * fold - 3 * weave) * drape
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    # Crisp center button placket & mother-of-pearl buttons
    cx = w // 2
    d.line([(cx - 12, 0), (cx - 12, h)], fill=(166, 174, 198), width=3)
    d.line([(cx + 12, 0), (cx + 12, h)], fill=(166, 174, 198), width=3)
    for k in range(5):
        by = int((0.18 + k * 0.16) * h)
        d.ellipse([cx - 6, by - 6, cx + 6, by + 6], fill=(214, 220, 236), outline=(126, 134, 158), width=2)
    hf = (0.5 + 0.30 * fold + 0.06 * weave).astype(np.float32)
    return img, e3d.height_to_normal_map(hf, strength=3.2)


def make_ivory_lace_corset_texture(w=1024, h=1024) -> Tuple[Image.Image, Image.Image, np.ndarray]:
    """Opulent ivory-champagne Victorian Gothic boned lace corset & brocade texture (Ryu Seol-ah, 4.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    # Vertical boning seams + subtle satin luster + gothic floral brocade
    boning = np.exp(-(((np.sin(u * 8.0 * math.pi)) / 0.14) ** 2))
    brocade = (np.sin(u * 28.0 * math.pi) * np.sin(v * 28.0 * math.pi)) ** 2
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = 208 - 30 * boning - 16 * brocade
    arr[..., 1] = 208 - 30 * boning - 17 * brocade
    arr[..., 2] = 222 - 24 * boning - 14 * brocade
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    cx = w // 2
    # Center satin ribbon lacing & pearl grommets
    for k in range(9):
        y0 = int((0.12 + k * 0.088) * h)
        d.ellipse([cx - 28, y0 - 5, cx - 18, y0 + 5], fill=(176, 180, 196), outline=(88, 92, 112), width=2)
        d.ellipse([cx + 18, y0 - 5, cx + 28, y0 + 5], fill=(176, 180, 196), outline=(88, 92, 112), width=2)
        d.line([(cx - 22, y0), (cx + 22, y0 + 22)], fill=(92, 28, 52), width=5)
        d.line([(cx + 22, y0), (cx - 22, y0 + 22)], fill=(64, 18, 38), width=5)
    # Fine scalloped ivory lace border along top & bottom edges
    for edge_y in (22, h - 22):
        for i in range(0, w, 24):
            d.arc([i, edge_y - 16, i + 24, edge_y + 16], 0, 360, fill=(186, 188, 208), width=2)
    hf = (0.5 + 0.24 * boning + 0.09 * brocade).astype(np.float32)
    norm = e3d.height_to_normal_map(hf, strength=2.6)
    return img, norm, hf


def make_ivory_lace_skirt_texture(w=1024, h=512) -> Tuple[Image.Image, Image.Image]:
    """Multi-layered ivory Victorian lace skirt & embroidered scalloped hem texture (Ryu Seol-ah, 4.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    folds = 0.5 + 0.5 * np.sin(u * 22.0 * math.pi)
    lace_band = (v > 0.78).astype(np.float32)
    eyelets = ((np.sin(u * 72.0 * math.pi) * np.sin(v * 32.0 * math.pi)) ** 2) * lace_band
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = 212 - 26 * (1 - folds) * v - 34 * eyelets
    arr[..., 1] = 212 - 26 * (1 - folds) * v - 34 * eyelets
    arr[..., 2] = 226 - 22 * (1 - folds) * v - 26 * eyelets
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    # Delicate gold-champagne filigree trim ribbon above the lace border
    y_trim = int(0.76 * h)
    d.line([(0, y_trim), (w, y_trim)], fill=(150, 156, 184), width=5)
    d.line([(0, y_trim + 9), (w, y_trim + 9)], fill=(92, 28, 52), width=3)
    for i in range(0, w, 32):
        d.arc([i, int(0.84 * h), i + 32, int(0.98 * h)], 0, 180, fill=(168, 172, 198), width=3)
    hf = (0.5 + 0.16 * folds + 0.12 * eyelets).astype(np.float32)
    return img, e3d.height_to_normal_map(hf, strength=2.2)


def make_ivory_underrobe_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """Kang Ye-seul inner robe (6.jpg): cool silk-white gradient, faint indigo moon-vine embroidery and an indigo + gold hem band.
    UV: x = around the skirt, y = waist (0) -> hem (1)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    arr = np.zeros((h, w, 3), np.float32)
    base = np.array([226, 222, 224], np.float32)
    low = np.array([196, 196, 218], np.float32)
    t = np.clip((v - 0.35) / 0.65, 0, 1)[..., None]
    arr[:] = base * (1 - t * 0.5) + low * (t * 0.5)
    silk = 0.5 + 0.5 * np.sin(u * 40.0 * math.pi + np.sin(v * 9.0) * 1.4)
    arr *= (0.975 + 0.025 * silk)[..., None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    # embroidered crescent / vine motifs in muted indigo-gold above the hem
    for i in range(10):
        cx = int((i + 0.5) * w / 10)
        cy = int(0.80 * h)
        d.arc([cx - 14, cy - 14, cx + 14, cy + 14], 40, 320, fill=(84, 78, 150), width=3)
        d.line([(cx, cy + 14), (cx, cy + 56)], fill=(150, 140, 190), width=2)
        d.ellipse([cx - 3, cy + 54, cx + 3, cy + 60], fill=(206, 170, 86))
    d.rectangle([0, int(0.915 * h), w, h], fill=(40, 36, 96))
    d.rectangle([0, int(0.905 * h), w, int(0.915 * h)], fill=(214, 176, 88))
    d.rectangle([0, int(0.972 * h), w, int(0.984 * h)], fill=(214, 176, 88))
    hf = (0.5 + 0.10 * silk).astype(np.float32)
    return img, e3d.height_to_normal_map(hf, strength=1.4)


def make_priestess_brocade_texture(w=1024, h=512, gold_trim_bottom: bool = True) -> Tuple[Image.Image, Image.Image]:
    """Deep midnight-indigo Taoist/Buddhist silk brocade with luminous gold crescent & filigree trim (Kang Ye-seul, 6.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    silk = 0.5 + 0.5 * np.sin(u * 18.0 * math.pi + np.sin(v * 8.0 * math.pi) * 0.4)
    damask = (np.sin(u * 36.0 * math.pi) * np.sin(v * 20.0 * math.pi)) ** 2
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = 36 + 14 * silk + 10 * damask
    arr[..., 1] = 34 + 14 * silk + 8 * damask
    arr[..., 2] = 84 + 26 * silk + 18 * damask
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    gold = (232, 192, 102)
    gold_hi = (252, 224, 146)
    if gold_trim_bottom:
        d.rectangle([0, int(0.90 * h), w, h], fill=gold)
        d.line([(0, int(0.87 * h)), (w, int(0.87 * h))], fill=gold_hi, width=4)
    # Ornate celestial diamond & crescent embroidery motifs
    for k in range(8):
        cx = int((k + 0.5) * w / 8.0)
        cy = int(0.45 * h)
        d.polygon([(cx, cy - 36), (cx + 20, cy), (cx, cy + 36), (cx - 20, cy)], outline=gold, width=3)
        d.arc([cx - 12, cy - 12, cx + 12, cy + 12], 30, 290, fill=gold_hi, width=3)
    hf = (0.5 + 0.14 * silk + 0.08 * damask).astype(np.float32)
    return img, e3d.height_to_normal_map(hf, strength=2.2)


def make_ofuda_talisman_texture(w=256, h=512, seed=0) -> Image.Image:
    """Calligraphic parchment Taoist/Shinto Ofuda talisman paper with crimson & ink mystic seal script (6.jpg)."""
    img = Image.new("RGB", (w, h), (236, 224, 198))
    d = ImageDraw.Draw(img)
    # Border frame
    d.rectangle([14, 14, w - 14, h - 14], outline=(72, 46, 36), width=5)
    d.rectangle([24, 24, w - 24, h - 24], outline=(168, 42, 46), width=2)
    # Stylized mystical calligraphic brush strokes (pure graphic glyphs, no readable foreign text)
    cx = w // 2
    ink = (42, 28, 32)
    seal = (182, 38, 44)
    d.ellipse([cx - 32, 42, cx + 32, 106], outline=seal, width=6)
    d.line([(cx, 54), (cx, 456)], fill=ink, width=8)
    for k in range(6):
        yc = 134 + k * 52
        span = 46 + ((k + seed) % 3) * 14
        d.line([(cx - span, yc), (cx + span, yc - 8)], fill=ink, width=7)
        if k % 2 == 0:
            d.line([(cx - span + 10, yc + 18), (cx + span - 10, yc + 24)], fill=ink, width=5)
        else:
            d.polygon([(cx, yc - 14), (cx + 24, yc + 10), (cx, yc + 26), (cx - 24, yc + 10)], outline=ink, width=5)
    # Red mystic seal stamp at bottom
    d.rectangle([cx - 26, h - 84, cx + 26, h - 38], outline=seal, width=5)
    d.line([(cx - 16, h - 68), (cx + 16, h - 52)], fill=seal, width=4)
    return img


def make_plum_leotard_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image, np.ndarray]:
    """Deep royal-plum gothic assassin satin-leather bodysuit with sculpted vertical seam paneling (Shin Ah-rin, 7.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    seams = np.exp(-(((np.sin(u * 6.0 * math.pi)) / 0.11) ** 2))
    sheen = np.sin(v * math.pi) * 0.16
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = 66 + 18 * sheen - 20 * seams
    arr[..., 1] = 36 + 10 * sheen - 12 * seams
    arr[..., 2] = 88 + 24 * sheen - 22 * seams
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    hf = (0.5 + 0.22 * seams + 0.05 * np.sin(u * 32.0 * math.pi)).astype(np.float32)
    return img, e3d.height_to_normal_map(hf, strength=2.4), hf


def make_amethyst_blade_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """Mirror silver-steel crescent sickle blade transitioning into luminous violet-amethyst energized edge (7.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    edge = np.clip((u - 0.50) / 0.50, 0.0, 1.0) ** 1.5
    cut = np.clip((u - 0.90) / 0.10, 0.0, 1.0) ** 1.2          # razor cutting line
    brushed = np.sin(v * 140.0) * 5.0
    arr = np.zeros((h, w, 3), np.float32)
    # v8: dark violet-gunmetal body (the metal shader multiplies albedo by ~1.4 + env, so silver-grade albedo clipped to flat white)
    # -> saturated amethyst glow -> thin bright cutting line.
    body = np.array([78, 74, 112], np.float32)
    glow = np.array([150, 62, 226], np.float32)
    line = np.array([226, 178, 255], np.float32)
    arr[:] = body[None, None, :] * (1.0 - edge[..., None]) + glow[None, None, :] * edge[..., None]
    arr = arr * (1.0 - cut[..., None]) + line[None, None, :] * cut[..., None] + brushed[..., None] * (1.0 - edge[..., None])
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    hf = (0.5 + 0.25 * (1.0 - edge) + 0.04 * np.sin(v * 90.0)).astype(np.float32)
    return img, e3d.height_to_normal_map(hf, strength=2.8)


# ============================================================================
# CHARACTER 3: HAN CHAE-RYEON (한채련) — Jade Talon Arbiter (3.png)
# ============================================================================

def _build_han_hair(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Glossy obsidian-emerald bob with blunt bangs, chin-length inward cheek locks & back rat-tail braid (3.png)."""
    parts = _build_sculpted_hair_crown(skel, "hair_jade", part_x=0.0)

    # Inner shadow nape under-bob
    for i, bx in enumerate(np.linspace(-0.072, 0.072, 5)):
        z_a = -0.104 + 0.025 * ((bx / 0.072) ** 2)
        pts = [
            (bx * 0.36, 1.630, -0.042),
            (bx * 0.84, 1.540, z_a),
            (bx * 0.94, 1.440, z_a - 0.008),
            (bx * 0.90, 1.365, z_a + 0.004),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"han_under_{i}", pts, [0.028, 0.036, 0.034, 0.016], "hair_jade",
            thickness_ratio=0.12, normal_hint=(0.0, -0.1, -1.0), head_only=True, sim_role="hair_back", ao_scale=0.52,
        ))

    # Crisp slightly-parted straight emerald-black bob bangs (high enough for emerald jewel eyes to shine!)
    bang_specs = [
        (-0.062, -0.078, -0.078, 1.528, 0.080, 0.023, 0.010),
        (-0.042, -0.054, -0.052, 1.542, 0.095, 0.022, 0.011),
        (-0.021, -0.028, -0.026, 1.544, 0.101, 0.021, 0.010),
        ( 0.002,  0.002,  0.004, 1.540, 0.103, 0.020, 0.009),
        ( 0.024,  0.030,  0.030, 1.544, 0.101, 0.021, 0.010),
        ( 0.044,  0.056,  0.056, 1.541, 0.095, 0.022, 0.011),
        ( 0.062,  0.078,  0.078, 1.528, 0.080, 0.023, 0.010),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.34, 1.688, 0.020), (xc * 0.78, 1.652, zm - 0.020), (xm, 1.596, zm), (xt, yt, zm - 0.005)]
        parts.append(_build_sai_hair_ribbon(
            skel, f"han_bang_{i}", pts, [wb * 0.72, wb * 1.05, wb * 0.94, tw], "hair_jade",
            thickness_ratio=0.11, normal_hint=(xm * 2.3, 0.22, 1.0), head_only=True, sim_role="hair_bang", dome_normal_blend=0.90,
        ))

    # Chin-length sleek bob side curtains hugging jaw & curving delicately inward (3.png)
    for side in (-1.0, 1.0):
        for li, (z_off, x_out, y_end, w0) in enumerate([
            (0.062, 0.092, 1.402, 0.024),
            (0.020, 0.102, 1.388, 0.028),
            (-0.030, 0.104, 1.376, 0.030),
            (-0.076, 0.094, 1.368, 0.030),
        ]):
            pts = [
                (side * 0.044, 1.674, z_off * 0.55),
                (side * x_out, 1.592, z_off),
                (side * (x_out + 0.010), 1.488, z_off - 0.004),
                (side * (x_out - 0.008), y_end, z_off + 0.008),
            ]
            parts.append(_build_sai_hair_ribbon(
                skel, f"han_bob_{int(side)}_{li}", pts, [w0 * 0.72, w0 * 1.05, w0 * 0.96, w0 * 0.34], "hair_jade",
                thickness_ratio=0.13, normal_hint=(side * 0.85, 0.08, z_off * 6.0),
                head_only=True, sim_role="hair_side", dome_normal_blend=0.86,
            ))

    # Back bob shell + signature slender back rat-tail braid (3.png side profile!)
    for i, bx in enumerate(np.linspace(-0.072, 0.072, 7)):
        z_a = -0.108 + 0.026 * ((bx / 0.072) ** 2)
        pts = [
            (bx * 0.35, 1.678, -0.024),
            (bx * 0.90, 1.600, z_a),
            (bx * 1.06, 1.480, z_a - 0.014),
            (bx * 0.98, 1.372, z_a + 0.004),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"han_back_{i}", pts, [0.024, 0.034, 0.034, 0.014], "hair_jade",
            thickness_ratio=0.13, normal_hint=(bx * 4.0, 0.05, -1.0), head_only=True, sim_role="hair_back", dome_normal_blend=0.85,
        ))
    # Slender back nape braid tail hanging cleanly below bob
    b_pts = [(0.0, 1.425, -0.095), (0.004, 1.360, -0.118), (-0.004, 1.298, -0.128), (0.002, 1.245, -0.124)]
    parts.append(_build_sai_hair_ribbon(
        skel, "han_nape_braid", b_pts, [0.014, 0.012, 0.009, 0.0025], "hair_jade",
        thickness_ratio=0.45, normal_hint=(0.0, 0.0, -1.0), head_only=False, sim_role="hair_back",
    ))
    return parts


def _build_han_gauntlets_and_claws(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Articulated Runic Titanium Vambraces + 5 Razor Steel/Emerald Claw Talons on BOTH hands (3.png)."""
    parts = []
    for side in (-1.0, 1.0):
        sname = "r" if side < 0 else "l"
        b_fa = skel.name_to_idx[f"forearm_{sname}"]
        b_hd = skel.name_to_idx[f"hand_{sname}"]
        p_el = np.array(skel.bones[b_fa].head, np.float32)
        p_wr = np.array(skel.bones[b_hd].head, np.float32)
        p_ha = np.array(skel.bones[b_hd].tail, np.float32)
        ax = p_wr - p_el
        ax_len = float(np.linalg.norm(ax)) + 1e-6
        ax_u = ax / ax_len

        # Contoured armored forearm vambrace (from 12% below elbow to wrist!)
        v_rings = []
        for t, rx, rz in [(0.14, 0.044, 0.044), (0.38, 0.041, 0.042), (0.70, 0.036, 0.037), (0.98, 0.032, 0.033)]:
            c = p_el + ax * t
            v_rings.append((c, rx, rz, t, 0.0))
        # Build oriented tubular vambrace aligned to forearm axis
        n_r, n_c = 12, 20
        u_vec = np.cross(ax_u, np.array([0.0, 0.0, 1.0], np.float32))
        if np.linalg.norm(u_vec) < 1e-4:
            u_vec = np.array([1.0, 0.0, 0.0], np.float32)
        u_vec /= np.linalg.norm(u_vec)
        v_vec = np.cross(ax_u, u_vec)
        v_vec /= np.linalg.norm(v_vec)

        gp = np.zeros((n_r, n_c + 1, 3), np.float32)
        gu = np.zeros((n_r, n_c + 1, 2), np.float32)
        for ri in range(n_r):
            tf = 0.12 + 0.88 * (ri / float(n_r - 1))
            c = p_el + ax * tf
            rad = 0.044 * (1.0 - 0.27 * (ri / float(n_r - 1)))
            flare = 0.005 * math.exp(-((ri / 2.2) ** 2))  # flared armored cuff near elbow
            for ci in range(n_c + 1):
                ang = (ci / float(n_c)) * 2.0 * math.pi
                ridge = 0.004 * max(0.0, math.cos(ang))  # dorsal armored keel!
                r_cur = rad + flare + ridge
                gp[ri, ci] = c + u_vec * (math.cos(ang) * r_cur) + v_vec * (math.sin(ang) * r_cur)
                gu[ri, ci] = [ci / float(n_c), ri / float(n_r - 1)]
        vv, vu, vt = _build_grid_mesh(gp, gu, cap_bottom=True, cap_top=True, flip_winding=(side > 0))
        vbi = np.zeros((len(vv), 4), np.int32)
        vbw = np.zeros((len(vv), 4), np.float32)
        vbi[:, 0], vbw[:, 0] = b_fa, 1.0
        parts.append(e3d.MeshPart(f"gauntlet_vambrace_{sname}", vv, vu, vt, "runic_steel", vbi, vbw,
                                  ao=np.full((len(vv),), 0.96, np.float32)))

        # Armored dorsal hand plate + emerald rune core gem
        h_ax = p_ha - p_wr
        h_len = float(np.linalg.norm(h_ax)) + 1e-6
        h_u = h_ax / h_len
        hp_c = p_wr + h_u * (h_len * 0.42) + np.array([side * 0.008, 0.0, 0.004], np.float32)
        hv, hu, ht = e3d.build_uv_sphere(hp_c, 0.025, 0.036, 0.018, 14, 10)
        hbi, hbw = _single_weights(len(hv), b_hd)
        parts.append(e3d.MeshPart(f"gauntlet_handplate_{sname}", hv, hu, ht, "runic_steel", hbi, hbw))

        # v8: Three broad recurved talon blades + two shorter ones, each with an armored
        # root housing. Reads as a weapon (Wolverine/X-23 style) instead of a kitchen fork.
        h_fwd = np.array([0.0, 0.0, 1.0], np.float32)
        h_lat = h_fwd - h_u * float(np.dot(h_fwd, h_u))
        h_lat /= (np.linalg.norm(h_lat) + 1e-8)
        h_pal = np.cross(h_u, h_lat)
        if np.dot(h_pal, np.array([-side, 0.0, 0.0])) < 0:
            h_pal = -h_pal
        h_pal /= (np.linalg.norm(h_pal) + 1e-8)

        claw_specs = [
            (-0.0215, 0.082, 0.0088, 0.34, 0.030),  # index talon
            (-0.0050, 0.094, 0.0094, 0.30, 0.036),  # middle talon (longest)
            ( 0.0115, 0.086, 0.0086, 0.32, 0.033),  # ring talon
            ( 0.0255, 0.060, 0.0064, 0.38, 0.024),  # little-finger talon
            ( 0.0300, 0.054, 0.0068, 0.44, 0.020),  # thumb talon
        ]
        for ci_k, (lat_o, clen, crad, curve, droop) in enumerate(claw_specs):
            base = p_wr + h_u * (h_len * (0.40 if ci_k == 4 else 0.70)) + h_lat * lat_o
            # Recurved spine: forward, then arcing down toward the palm plane.
            c_pts = [
                base,
                base + h_u * (clen * 0.26) + h_pal * (clen * 0.10 * curve),
                base + h_u * (clen * 0.56) + h_pal * (clen * 0.26 * curve) - h_pal * (droop * 0.18),
                base + h_u * (clen * 0.82) + h_lat * (lat_o * 0.10) + h_pal * (clen * 0.42 * curve) - h_pal * (droop * 0.55),
                base + h_u * (clen * 1.00) + h_lat * (lat_o * 0.16) + h_pal * (clen * 0.54 * curve) - h_pal * (droop * 1.00),
            ]
            cv, cu, ct = e3d.build_ribbon_strand(
                c_pts,
                [crad * 1.55, crad * 1.30, crad * 0.92, crad * 0.46, 0.0009],
                normal_dir=tuple(h_lat.tolist()), n_cross=6,
            )
            cbi, cbw = _single_weights(len(cv), b_hd)
            parts.append(e3d.MeshPart(f"claw_{sname}_{ci_k}", cv, cu, ct, "claw_steel", cbi, cbw,
                                      ao=np.full((len(cv),), 0.98, np.float32)))

            # Armored root housing (a faceted socket the talon grows out of)
            hv, hu, ht = e3d.build_uv_sphere(base + h_u * (clen * 0.06), crad * 1.9, crad * 1.7, crad * 1.5, 10, 7)
            hbi, hbw = _single_weights(len(hv), b_hd)
            parts.append(e3d.MeshPart(f"claw_root_{sname}_{ci_k}", hv, hu, ht, "runic_steel", hbi, hbw))

        # Dorsal knuckle guard plate (keeps the hand reading as an armored gauntlet)
        for k_i, (kx, kw) in enumerate([(-0.014, 0.020), (0.008, 0.022), (0.026, 0.016)]):
            kp = p_wr + h_u * (h_len * 0.62) + h_lat * kx + h_pal * 0.012
            kv, ku, kt = e3d.build_uv_sphere(kp, kw, 0.007, 0.013, 10, 6)
            kbi, kbw = _single_weights(len(kv), b_hd)
            parts.append(e3d.MeshPart(f"knuckle_{sname}_{k_i}", kv, ku, kt, "runic_steel", kbi, kbw))

        # Glowing emerald-jade wrist energy-blade emitter ring
        ev, eu, et = e3d.build_uv_sphere(p_wr + np.array([side * 0.012, 0.0, 0.0], np.float32), 0.009, 0.016, 0.009, 10, 8)
        ebi, ebw = _single_weights(len(ev), b_fa)
        parts.append(e3d.MeshPart(f"gauntlet_gem_{sname}", ev, eu, et, "jade_glow", ebi, ebw))
    return parts


def build_han_chaeryeon() -> e3d.RiggedCharacter3D:
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("han_chaeryeon", "Han Chae-ryeon", skel)
    skin_rgb = (252, 234, 224)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(10, 62, 34), iris_main=(32, 196, 112), iris_glow=(158, 255, 206),
        brow_rgb=(20, 42, 28), lip_rgb=(218, 112, 120), lash_rgb=(16, 26, 20),
        blush_rgb=(246, 138, 146), rim_color=(0.64, 1.0, 0.80), eye_style="chaeryeon",
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.89, 0.75, 0.80), spec_color=(1.0, 0.96, 0.94),
        rim_color=(0.68, 1.0, 0.82), roughness=0.44, rim_strength=0.30,
        normal_strength=0.0, outline_weight=0.40, outline_color=(0.34, 0.18, 0.24), mat_group=1,
    ))
    hair_alb, hair_spec, hair_norm = make_sai_hair_texture((30, 92, 58), (138, 238, 172), (12, 40, 26), tip_rgb=(42, 148, 92), seed=31)
    ch.add_material(e3d.MaterialSpec(
        name="hair_jade", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm, spec_img=hair_spec,
        shadow_tint=(0.56, 0.70, 0.62), spec_color=(0.80, 1.0, 0.90),
        rim_color=(0.58, 1.0, 0.78), roughness=0.22, rim_strength=0.58,
        normal_strength=0.52, outline_weight=0.42, outline_color=(0.05, 0.12, 0.08), mat_group=2,
    ))
    blouse_alb, blouse_norm = make_white_blouse_texture()
    ch.add_material(e3d.MaterialSpec(
        name="white_blouse", shader_type=2, albedo_img=blouse_alb, normal_img=blouse_norm,
        shadow_tint=(0.74, 0.78, 0.90), spec_color=(1.0, 1.0, 1.0),
        rim_color=(0.82, 0.98, 0.92), roughness=0.50, rim_strength=0.32,
        normal_strength=0.45, outline_weight=0.52, outline_color=(0.14, 0.16, 0.26), mat_group=3,
    ))
    pat_norm, _ = make_patent_leather_maps()
    ch.add_material(e3d.MaterialSpec(
        name="pencil_skirt", shader_type=2, normal_img=pat_norm,
        base_color=(0.14, 0.15, 0.19, 1.0), shadow_tint=(0.42, 0.44, 0.58),
        spec_color=(0.82, 0.90, 0.94), rim_color=(0.62, 1.0, 0.80),
        roughness=0.36, rim_strength=0.52, normal_strength=0.28,
        outline_weight=0.52, outline_color=(0.04, 0.05, 0.08), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="sheer_tights", shader_type=8,
        base_color=(0.24, 0.23, 0.26, 1.0), shadow_tint=(0.50, 0.48, 0.58),
        spec_color=(0.90, 0.92, 0.96), rim_color=(0.68, 1.0, 0.84),
        roughness=0.28, rim_strength=0.56, normal_strength=0.0,
        outline_weight=0.48, outline_color=(0.08, 0.07, 0.10), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="black_pumps", shader_type=3, normal_img=pat_norm,
        base_color=(0.11, 0.11, 0.15, 1.0), shadow_tint=(0.42, 0.42, 0.56),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.70, 1.0, 0.86),
        roughness=0.10, rim_strength=0.72, normal_strength=0.38,
        outline_weight=0.54, outline_color=(0.04, 0.04, 0.08), mat_group=6,
    ))
    g_alb, g_norm = make_runic_gauntlet_texture()
    ch.add_material(e3d.MaterialSpec(
        name="runic_steel", shader_type=4, albedo_img=g_alb, normal_img=g_norm,
        shadow_tint=(0.46, 0.54, 0.62), spec_color=(0.94, 1.0, 0.98),
        rim_color=(0.56, 1.0, 0.78), roughness=0.14, metallic=0.88, rim_strength=0.66,
        normal_strength=0.68, outline_weight=0.56, outline_color=(0.06, 0.10, 0.10), mat_group=7,
    ))
    claw_alb, claw_norm = make_blade_texture("naginata")
    ch.add_material(e3d.MaterialSpec(
        name="claw_steel", shader_type=4, albedo_img=claw_alb, normal_img=claw_norm,
        shadow_tint=(0.48, 0.60, 0.64), spec_color=(1.0, 1.0, 1.0),
        rim_color=(0.58, 1.0, 0.80), roughness=0.08, metallic=0.96, rim_strength=0.74,
        normal_strength=0.65, outline_weight=0.58, outline_color=(0.06, 0.12, 0.10), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="silver_chain", shader_type=4,
        base_color=(0.46, 0.50, 0.58, 1.0), shadow_tint=(0.24, 0.28, 0.38),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.78, 1.0, 0.90),
        roughness=0.14, metallic=0.92, rim_strength=0.64, normal_strength=0.0,
        outline_weight=0.50, outline_color=(0.08, 0.10, 0.14), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="jade_glow", shader_type=4,
        base_color=(0.24, 0.96, 0.58, 1.0), shadow_tint=(0.20, 0.76, 0.48),
        spec_color=(0.88, 1.0, 0.94), rim_color=(0.68, 1.0, 0.86),
        roughness=0.12, metallic=0.45, rim_strength=0.80, normal_strength=0.0,
        outline_weight=0.44, outline_color=(0.06, 0.24, 0.14), mat_group=7,
    ))

    body_cfg = dict(
        waist_c=0.88, bust_s=1.24, hip_s=1.06,
        # v8 sleek tucked office-gothic blouse (hugging hourglass waist cleanly into pencil skirt, concept/3.png!)
        r_add_torso=[0.003, 0.004, 0.004, 0.003, 0.002, 0.004, 0.006, 0.007, 0.007, 0.006, 0.004, 0.001, 0.0, 0.0],
        arm_r_stops=[0.041, 0.040, 0.039, 0.038, 0.035, 0.030, 0.024],
        torso_mat_fn=lambda ri, ci: "skin" if ri >= 11 else ("white_blouse" if ri >= 4 else "pencil_skirt"),
        arm_mat_fn=lambda side, ri, n_ar, t_mid: "white_blouse" if t_mid < 0.56 else "runic_steel",
        hand_mat_fn=lambda side: "runic_steel",
        leg_mat_fn=lambda side, y_mid: "sheer_tights",
        thigh_bulge=False,
        foot_mat="black_pumps",
        is_platform=False,
        heel_h=0.072,
    )
    for p in mesh_subd.build_unified_anime_body(skel, style="han", subdiv_levels=2, body_cfg=body_cfg):
        ch.add_part(p)

    for p in build_pixiv_head_v5(skel, "face", "skin", mat_earring="silver_chain", earring_style="hoop"):
        ch.add_part(p)
    for p in _scale_hair_parts_for_head(_build_han_hair(skel)):
        ch.add_part(p)

    # Crisp 3D folded white shirt collar + rolled-up 3/4 sleeve cuffs + chunky Gothic Steel Chain Necklace (3.png!)
    b_ch = skel.name_to_idx["chest"]
    b_nk = skel.name_to_idx["neck"]
    col_v, col_u, col_t = e3d.build_lofted_tube([
        (np.array([0.0, 1.356, -0.011], np.float32), 0.060, 0.062, 0.0, 0.0),
        (np.array([0.0, 1.396, -0.012], np.float32), 0.040, 0.042, 1.0, 0.0),
    ], n_seg=30)
    cbi, cbw = _chain_weights_by_param(col_v[:, 1], [(1.352, b_ch), (1.384, b_nk)])
    ch.add_part(e3d.MeshPart("shirt_collar", col_v, col_u, col_t, "white_blouse", cbi, cbw))

    # Chunky gothic linked steel collar chain resting cleanly PROUD outside white blouse collar (3.png!)
    n_links = 18
    for li in range(n_links):
        ang = (li / float(n_links)) * 2.0 * math.pi
        st_l, ct_l = math.sin(ang), math.cos(ang)
        cx = st_l * 0.072
        cz = 0.002 + ct_l * (0.078 if ct_l > 0 else 0.058)
        cy = 1.348 - 0.036 * (max(0.0, ct_l) ** 1.35)
        lv, lu, lt = e3d.build_uv_sphere((cx, cy, cz), 0.0115, 0.0085, 0.0095, 10, 8)
        lbi, lbw = _single_weights(len(lv), b_ch)
        ch.add_part(e3d.MeshPart(f"collar_chain_{li}", lv, lu, lt, "silver_chain", lbi, lbw))

    # Rolled-up 3/4 white blouse sleeve cuffs aligned accurately to forearm axis (3.png!)
    for side in (-1.0, 1.0):
        sname = "r" if side < 0 else "l"
        b_fa = skel.name_to_idx[f"forearm_{sname}"]
        p_el = np.array(skel.bones[b_fa].head, np.float32)
        p_wr = np.array(skel.bones[skel.name_to_idx[f"hand_{sname}"]].head, np.float32)
        ax = p_wr - p_el
        ax_u = ax / (np.linalg.norm(ax) + 1e-6)
        u_v = np.cross(ax_u, np.array([0.0, 0.0, 1.0], np.float32))
        u_v /= (np.linalg.norm(u_v) + 1e-6)
        v_v = np.cross(ax_u, u_v)
        gp_c = np.zeros((5, 21, 3), np.float32)
        gu_c = np.zeros((5, 21, 2), np.float32)
        for ri_c in range(5):
            tf = -0.04 + 0.22 * (ri_c / 4.0)
            rad_c = 0.045 + 0.008 * math.sin((ri_c / 4.0) * math.pi)
            cc = p_el + ax * tf
            for ci_c in range(21):
                a_c = (ci_c / 20.0) * 2.0 * math.pi
                gp_c[ri_c, ci_c] = cc + u_v * (math.cos(a_c) * rad_c) + v_v * (math.sin(a_c) * rad_c)
                gu_c[ri_c, ci_c] = [ci_c / 20.0, ri_c / 4.0]
        cv, cu, ct = _build_grid_mesh(gp_c, gu_c, cap_bottom=True, cap_top=True, flip_winding=(side > 0))
        cfbi, cfbw = _single_weights(len(cv), b_fa)
        ch.add_part(e3d.MeshPart(f"rolled_cuff_{sname}", cv, cu, ct, "white_blouse", cfbi, cfbw))

    # High-waisted sleek tailored black pencil mini-skirt + waistband (zero thigh poke-through!)
    ch.add_part(gk.build_pencil_skirt(skel, "han", "pencil_skirt", "pencil_skirt", y_top=1.035, y_hem=0.648, margin=0.022, hem_taper=0.016))
    ch.add_part(gk.build_waist_belt(skel, "han", "skirt_waistband", "pencil_skirt", 1.008, 1.044, bone="spine_lower", lift=0.009, roll=0.005))

    # Twin Articulated Runic Titanium Claw Gauntlets!
    for p in _build_han_gauntlets_and_claws(skel):
        ch.add_part(p)

    return ch


# ============================================================================
# CHARACTER 4: RYU SEOL-AH (류설아) — Porcelain Requiem Bell-Maiden (4.jpg)
# ============================================================================

def _build_ryu_hair_and_tiara(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Warm champagne-platinum layered bob + opulent Victorian Gothic Ivory Lace Bridal Headdress (4.jpg)."""
    b_hd = skel.name_to_idx["head"]
    parts = _build_sculpted_hair_crown(skel, "hair_platinum", part_x=0.0)

    # Airy champagne-blonde layered bangs (lifted slightly so melancholic crimson-hazel eyes shine!)
    bang_specs = [
        (-0.064, -0.080, -0.078, 1.522, 0.080, 0.022, 0.007),
        (-0.044, -0.056, -0.052, 1.538, 0.095, 0.021, 0.008),
        (-0.022, -0.028, -0.024, 1.541, 0.102, 0.020, 0.007),
        ( 0.000,  0.002,  0.006, 1.536, 0.104, 0.019, 0.006),
        ( 0.022,  0.028,  0.026, 1.542, 0.102, 0.020, 0.007),
        ( 0.044,  0.056,  0.054, 1.538, 0.095, 0.021, 0.008),
        ( 0.064,  0.080,  0.078, 1.522, 0.080, 0.022, 0.007),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.34, 1.688, 0.020), (xc * 0.78, 1.652, zm - 0.020), (xm, 1.594, zm), (xt, yt, zm - 0.005)]
        parts.append(_build_sai_hair_ribbon(
            skel, f"ryu_bang_{i}", pts, [wb * 0.70, wb * 1.02, wb * 0.90, tw], "hair_platinum",
            thickness_ratio=0.11, normal_hint=(xm * 2.2, 0.22, 1.0), head_only=True, sim_role="hair_bang", dome_normal_blend=0.90,
        ))

    # Soft wavy cheek-framing champagne bob locks
    for side in (-1.0, 1.0):
        for li, (z_off, x_out, y_end, w0) in enumerate([
            (0.062, 0.094, 1.430, 0.024),
            (0.016, 0.106, 1.410, 0.028),
            (-0.038, 0.106, 1.402, 0.030),
            (-0.082, 0.092, 1.412, 0.028),
        ]):
            pts = [
                (side * 0.044, 1.674, z_off * 0.55),
                (side * x_out, 1.592, z_off),
                (side * (x_out + 0.012), 1.496, z_off - 0.004),
                (side * (x_out - 0.004), y_end, z_off + 0.006),
            ]
            parts.append(_build_sai_hair_ribbon(
                skel, f"ryu_bob_{int(side)}_{li}", pts, [w0 * 0.72, w0 * 1.05, w0 * 0.94, w0 * 0.28], "hair_platinum",
                thickness_ratio=0.14, normal_hint=(side * 0.85, 0.06, z_off * 6.0),
                head_only=True, sim_role="hair_side", dome_normal_blend=0.86,
            ))

    for i, bx in enumerate(np.linspace(-0.072, 0.072, 7)):
        z_a = -0.106 + 0.026 * ((bx / 0.072) ** 2)
        pts = [(bx * 0.36, 1.678, -0.022), (bx * 0.90, 1.602, z_a), (bx * 1.04, 1.488, z_a - 0.012), (bx * 0.94, 1.410, z_a + 0.004)]
        parts.append(_build_sai_hair_ribbon(
            skel, f"ryu_back_{i}", pts, [0.024, 0.034, 0.034, 0.014], "hair_platinum",
            thickness_ratio=0.13, normal_hint=(bx * 4.0, 0.05, -1.0), head_only=True, sim_role="hair_back", dome_normal_blend=0.85,
        ))

    parts = _scale_hair_parts_for_head(parts)

    # OPULENT 3D VICTORIAN GOTHIC IVORY LACE BRIDAL HEADDRESS / TIARA ARCH (signature silhouette of 4.jpg!)
    n_u, n_v = 36, 10
    gp = np.zeros((n_v, n_u + 1, 3), np.float32)
    gu = np.zeros((n_v, n_u + 1, 2), np.float32)
    for iu in range(n_u + 1):
        u = iu / float(n_u)
        ang = (u - 0.5) * math.pi * 1.18  # arches from ear to ear across crown!
        sa, ca = math.sin(ang), math.cos(ang)
        ruff = 0.0055 * math.sin(u * 30.0 * math.pi)
        for iv in range(n_v):
            tv = iv / float(n_v - 1)
            r_arch = 0.114 + 0.036 * tv + ruff * (tv ** 1.3)
            px = sa * r_arch
            py = 1.576 + ca * r_arch * 1.06
            pz = -0.008 + 0.032 * math.sin(tv * math.pi) - 0.026 * tv + 0.006 * math.cos(u * 26.0 * math.pi) * tv
            gp[iv, iu] = [px, py, pz]
            gu[iv, iu] = [u, tv]
    tv_m, tu_m, tt_m = _build_grid_mesh(gp, gu, cap_bottom=False, cap_top=False)
    tbi, tbw = _single_weights(len(tv_m), b_hd)
    parts.append(e3d.MeshPart("bridal_lace_headdress", tv_m, tu_m, tt_m, "ivory_lace", tbi, tbw,
                              ao=np.full((len(tv_m),), 0.96, np.float32)))

    # Sculpted side floral rosettes + hanging ivory lace veil-streamers behind ears
    for side in (-1.0, 1.0):
        for ri, dy in enumerate((0.0, -0.024)):
            rv, ru, rt = e3d.build_uv_sphere((side * 0.122, 1.580 + dy, -0.016), 0.022, 0.020, 0.018, 12, 10)
            rbi, rbw = _single_weights(len(rv), b_hd)
            parts.append(e3d.MeshPart(f"tiara_rosette_{int(side)}_{ri}", rv, ru, rt, "ivory_lace", rbi, rbw))
        s_pts = [
            (side * 0.122, 1.556, -0.024),
            (side * 0.132, 1.495, -0.032),
            (side * 0.136, 1.430, -0.036),
        ]
        sv, su, st = e3d.build_ribbon_strand(s_pts, [0.018, 0.024, 0.016], normal_dir=(side * 0.7, 0.0, 0.7), n_cross=5)
        sbi, sbw = _single_weights(len(sv), b_hd)
        parts.append(e3d.MeshPart(f"tiara_streamer_{int(side)}", sv, su, st, "ivory_lace", sbi, sbw))
    return parts


def _build_cathedral_censer_mace(wx: float, wy: float, wz: float, skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Massive Ornate Gothic Cathedral Rose-Window Censer-Mace (4.jpg) mounted on weapon_root (right hand)."""
    parts = []
    b_wr = skel.name_to_idx["weapon_root"]

    # Turned fluted antique-pewter shaft (~1.16m total with rose-window head at bottom/strike end or top!)
    # Oriented with strike head at +Y (weapon tip) so all swings/slams hit with the cathedral censer wheel!
    shaft_rings = [
        (np.array([wx, wy - 0.34, wz], np.float32), 0.020, 0.020, 0.00, 0.0),
        (np.array([wx, wy - 0.28, wz], np.float32), 0.014, 0.014, 0.08, 0.0),
        (np.array([wx, wy + 0.05, wz], np.float32), 0.015, 0.015, 0.45, 0.0),
        (np.array([wx, wy + 0.46, wz], np.float32), 0.018, 0.018, 0.80, 0.0),
        (np.array([wx, wy + 0.58, wz], np.float32), 0.028, 0.028, 0.92, 0.0),
        (np.array([wx, wy + 0.66, wz], np.float32), 0.038, 0.038, 1.00, 0.0),
    ]
    sv, su, st = e3d.build_lofted_tube(shaft_rings, n_seg=18)
    bi, bw = _single_weights(len(sv), b_wr)
    parts.append(e3d.MeshPart("censer_shaft", sv, su, st, "cathedral_silver", bi, bw))

    # Decorative gothic collars along shaft & pommel cap
    for cy, rx, ry in [(wy - 0.35, 0.026, 0.024), (wy + 0.48, 0.030, 0.018), (wy + 0.56, 0.038, 0.022), (wy + 0.64, 0.044, 0.022)]:
        cv, cu, ct = e3d.build_uv_sphere((wx, cy, wz), rx, ry, rx, 16, 10)
        cbi, cbw = _single_weights(len(cv), b_wr)
        parts.append(e3d.MeshPart(f"censer_collar_{cy:.2f}", cv, cu, ct, "cathedral_gold", cbi, cbw))

    # MASSIVE OCTAGONAL GOTHIC ROSE-WINDOW FILIGREE WHEEL HEAD (signature weapon of 4.jpg!)
    hc_y = wy + 0.84
    R_out = 0.182
    R_in = 0.146
    half_th = 0.042
    # Outer octagonal Gothic stone-steel ring frame (16-segment bevelled octagonal torus!)
    n_ring, n_tube = 16, 10
    gp = np.zeros((n_ring + 1, n_tube + 1, 3), np.float32)
    gu = np.zeros((n_ring + 1, n_tube + 1, 2), np.float32)
    for ir in range(n_ring + 1):
        ang = (ir / float(n_ring)) * 2.0 * math.pi
        # Octagonal facet modulation
        oct_f = 1.0 + 0.055 * math.cos(ang * 8.0)
        rc = 0.5 * (R_out + R_in) * oct_f
        cx = wx + math.cos(ang) * rc
        cy = hc_y + math.sin(ang) * rc
        nx, ny = math.cos(ang), math.sin(ang)
        for it in range(n_tube + 1):
            ta = (it / float(n_tube)) * 2.0 * math.pi
            rr = 0.022 * math.cos(ta)
            zz = half_th * math.sin(ta)
            gp[ir, it] = [cx + nx * rr, cy + ny * rr, wz + zz]
            gu[ir, it] = [ir / float(n_ring), it / float(n_tube)]
    rv, ru, rt = _build_grid_mesh(gp, gu, cap_bottom=False, cap_top=False)
    rbi, rbw = _single_weights(len(rv), b_wr)
    parts.append(e3d.MeshPart("censer_wheel_rim", rv, ru, rt, "cathedral_silver", rbi, rbw,
                              ao=np.full((len(rv),), 0.94, np.float32)))

    # 8 Radiating Gothic Rose-Window Tracery Petals / Ribs inside the wheel!
    for ki in range(8):
        ang = (ki / 8.0) * 2.0 * math.pi
        ang_n = ((ki + 0.5) / 8.0) * 2.0 * math.pi
        pts_rib = [
            (wx + math.cos(ang) * 0.036, hc_y + math.sin(ang) * 0.036, wz),
            (wx + math.cos(ang + 0.14) * 0.095, hc_y + math.sin(ang + 0.14) * 0.095, wz),
            (wx + math.cos(ang) * 0.156, hc_y + math.sin(ang) * 0.156, wz),
        ]
        pv, pu, pt = e3d.build_ribbon_strand(pts_rib, [0.014, 0.018, 0.012], normal_dir=(0, 0, 1), n_cross=4)
        pbi, pbw = _single_weights(len(pv), b_wr)
        parts.append(e3d.MeshPart(f"censer_tracery_{ki}", pv, pu, pt, "cathedral_gold", pbi, pbw))
        # Pointed gothic arch cusp connecting adjacent petals
        pts_arch = [
            (wx + math.cos(ang) * 0.106, hc_y + math.sin(ang) * 0.106, wz),
            (wx + math.cos(ang_n) * 0.142, hc_y + math.sin(ang_n) * 0.142, wz),
            (wx + math.cos(ang + math.pi * 0.25) * 0.106, hc_y + math.sin(ang + math.pi * 0.25) * 0.106, wz),
        ]
        av, au, at = e3d.build_ribbon_strand(pts_arch, [0.011, 0.014, 0.011], normal_dir=(0, 0, 1), n_cross=4)
        abi, abw = _single_weights(len(av), b_wr)
        parts.append(e3d.MeshPart(f"censer_arch_{ki}", av, au, at, "cathedral_silver", abi, abw))

    # Central Cathedral Boss + Glowing Consecrated Censer Core + Crown Finial
    bv, bu, bt = e3d.build_uv_sphere((wx, hc_y, wz), 0.048, 0.048, 0.044, 16, 12)
    bbi, bbw = _single_weights(len(bv), b_wr)
    parts.append(e3d.MeshPart("censer_central_boss", bv, bu, bt, "cathedral_gold", bbi, bbw))

    fv, fu, ft = e3d.build_lofted_tube([
        (np.array([wx, hc_y + R_out - 0.01, wz], np.float32), 0.028, 0.028, 0.0, 0.0),
        (np.array([wx, hc_y + R_out + 0.045, wz], np.float32), 0.016, 0.016, 0.6, 0.0),
        (np.array([wx, hc_y + R_out + 0.095, wz], np.float32), 0.003, 0.003, 1.0, 0.0),
    ], n_seg=14)
    fbi, fbw = _single_weights(len(fv), b_wr)
    parts.append(e3d.MeshPart("censer_crown_finial", fv, fu, ft, "cathedral_gold", fbi, fbw))
    return parts


def build_ryu_seolah() -> e3d.RiggedCharacter3D:
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("ryu_seolah", "Ryu Seol-ah", skel)
    skin_rgb = (254, 238, 232)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(68, 22, 26), iris_main=(172, 76, 72), iris_glow=(248, 184, 160),
        brow_rgb=(128, 106, 98), lip_rgb=(216, 114, 120), lash_rgb=(42, 24, 26),
        blush_rgb=(246, 146, 150), rim_color=(1.0, 0.90, 0.78), eye_style="seolah",
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.90, 0.78, 0.80), spec_color=(1.0, 0.97, 0.95),
        rim_color=(1.0, 0.92, 0.80), roughness=0.44, rim_strength=0.30,
        normal_strength=0.0, outline_weight=0.38, outline_color=(0.36, 0.22, 0.24), mat_group=1,
    ))
    hair_alb, hair_spec, hair_norm = make_sai_hair_texture((148, 118, 92), (214, 190, 150), (84, 64, 58), seed=44)
    ch.add_material(e3d.MaterialSpec(
        name="hair_platinum", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm, spec_img=hair_spec,
        shadow_tint=(0.58, 0.46, 0.58), spec_color=(1.0, 0.96, 0.84),
        rim_color=(1.0, 0.86, 0.60), roughness=0.22, rim_strength=0.52,
        normal_strength=0.48, outline_weight=0.40, outline_color=(0.30, 0.20, 0.18), mat_group=2,
    ))
    cor_alb, cor_norm, cor_disp = make_ivory_lace_corset_texture()
    ch.add_material(e3d.MaterialSpec(
        name="ivory_corset", shader_type=2, albedo_img=cor_alb, normal_img=cor_norm,
        shadow_tint=(0.62, 0.64, 0.82), spec_color=(1.0, 1.0, 1.0),
        rim_color=(0.70, 0.82, 1.0), roughness=0.42, rim_strength=0.44,
        normal_strength=0.68, outline_weight=0.48, outline_color=(0.30, 0.24, 0.24), mat_group=3,
    ))
    lace_alb, lace_norm = make_ivory_lace_skirt_texture()
    ch.add_material(e3d.MaterialSpec(
        name="ivory_lace", shader_type=2, albedo_img=lace_alb, normal_img=lace_norm,
        shadow_tint=(0.58, 0.60, 0.82), spec_color=(1.0, 1.0, 1.0),
        rim_color=(0.76, 0.86, 1.0), roughness=0.46, rim_strength=0.46,
        normal_strength=0.62, outline_weight=0.46, outline_color=(0.28, 0.23, 0.24), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="ivory_sleeve", shader_type=2,
        base_color=(0.78, 0.78, 0.86, 1.0), shadow_tint=(0.58, 0.60, 0.80),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.76, 0.86, 1.0),
        roughness=0.44, rim_strength=0.40, normal_strength=0.0,
        outline_weight=0.46, outline_color=(0.28, 0.23, 0.24), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="ivory_stocking", shader_type=2,
        base_color=(0.80, 0.80, 0.88, 1.0), shadow_tint=(0.60, 0.62, 0.82),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.78, 0.88, 1.0),
        roughness=0.30, rim_strength=0.42, normal_strength=0.0,
        outline_weight=0.44, outline_color=(0.30, 0.24, 0.26), mat_group=5,
    ))
    pat_norm, _ = make_patent_leather_maps()
    ch.add_material(e3d.MaterialSpec(
        name="ivory_boot", shader_type=2, normal_img=pat_norm,
        base_color=(0.78, 0.78, 0.86, 1.0), shadow_tint=(0.54, 0.56, 0.78),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.78, 0.88, 1.0),
        roughness=0.18, rim_strength=0.58, normal_strength=0.38,
        outline_weight=0.52, outline_color=(0.26, 0.21, 0.20), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="cathedral_silver", shader_type=4, normal_img=pat_norm,
        base_color=(0.42, 0.44, 0.52, 1.0), shadow_tint=(0.22, 0.24, 0.44),
        spec_color=(0.92, 0.96, 1.0), rim_color=(0.70, 0.84, 1.0),
        roughness=0.16, metallic=0.88, rim_strength=0.66, normal_strength=0.46,
        outline_weight=0.56, outline_color=(0.14, 0.12, 0.12), mat_group=8,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="cathedral_gold", shader_type=4, normal_img=pat_norm,
        base_color=(0.86, 0.76, 0.56, 1.0), shadow_tint=(0.52, 0.44, 0.36),
        spec_color=(1.0, 0.96, 0.84), rim_color=(1.0, 0.90, 0.68),
        roughness=0.14, metallic=0.92, rim_strength=0.68, normal_strength=0.38,
        outline_weight=0.54, outline_color=(0.20, 0.16, 0.10), mat_group=8,
    ))

    def _ryu_torso_mat(ri, ci):
        if ri >= 11:
            return "skin"
        if ri in (9, 10) and ci in (0, 1, 15):
            return "skin"  # Victorian keyhole neckline cutout (4.jpg!)
        return "ivory_corset"

    body_cfg = dict(
        waist_c=0.90, bust_s=1.34, hip_s=1.08,
        arm_r_stops=[0.044, 0.041, 0.037, 0.034, 0.034, 0.030, 0.025],
        torso_mat_fn=_ryu_torso_mat,
        arm_mat_fn=lambda side, ri, n_ar, t_mid: "ivory_sleeve",
        hand_mat_fn=lambda side: "skin",
        leg_mat_fn=lambda side, y_mid: "skin" if y_mid > 0.640 else ("ivory_boot" if y_mid < 0.220 else "ivory_stocking"),
        foot_mat="ivory_boot",
        is_platform=False,
        heel_h=0.076,
    )
    for p in mesh_subd.build_unified_anime_body(skel, style="ryu", subdiv_levels=2,
                                                disp_maps={"ivory_corset": (cor_disp, 0.0032)}, body_cfg=body_cfg):
        ch.add_part(p)

    for p in build_pixiv_head_v5(skel, "face", "skin", mat_earring="cathedral_gold", earring_style="drop"):
        ch.add_part(p)
    for p in _build_ryu_hair_and_tiara(skel):
        ch.add_part(p)

    # High ruffled Victorian bridal lace choker collar (4.jpg!)
    b_nk = skel.name_to_idx["neck"]
    b_ch = skel.name_to_idx["chest"]
    chk_v, chk_u, chk_t = e3d.build_lofted_tube([
        (np.array([0.0, 1.366, -0.012], np.float32), 0.044, 0.045, 0.0, 0.0),
        (np.array([0.0, 1.406, -0.012], np.float32), 0.038, 0.039, 0.7, 0.0),
        (np.array([0.0, 1.422, -0.012], np.float32), 0.043, 0.044, 1.0, 0.0),
    ], n_seg=28)
    cbi, cbw = _single_weights(len(chk_v), b_nk)
    ch.add_part(e3d.MeshPart("lace_choker", chk_v, chk_u, chk_t, "ivory_lace", cbi, cbw))

    # Dramatic Sculpted Victorian Ruffled Wing-Epaulette Puff Shoulders + Ruffled Wrist Cuffs on BOTH arms (4.jpg!)
    for side in (-1.0, 1.0):
        sname = "r" if side < 0 else "l"
        b_sh = skel.name_to_idx[f"shoulder_{sname}"]
        b_ua = skel.name_to_idx[f"upper_arm_{sname}"]
        b_fa = skel.name_to_idx[f"forearm_{sname}"]
        p_ua = np.array(skel.bones[b_ua].head, np.float32)
        p_el = np.array(skel.bones[b_fa].head, np.float32)
        p_wr = np.array(skel.bones[skel.name_to_idx[f"hand_{sname}"]].head, np.float32)

        # v8 Sculpted multi-pleat Victorian bridal puff sleeve hugging seamlessly along shoulder -> upper arm (concept/4.jpg!)
        p0_s = p_ua + np.array([-side * 0.010, 0.004, 0.0], np.float32)
        p1_s = p_ua * 0.48 + p_el * 0.52
        ax_s = p1_s - p0_s
        ax_l = float(np.linalg.norm(ax_s)) + 1e-6
        ax_s /= ax_l
        ref_s = np.array([0.0, 0.0, 1.0], np.float32)
        u_s = np.cross(ref_s, ax_s); u_s /= (np.linalg.norm(u_s) + 1e-8)
        v_s = np.cross(ax_s, u_s); v_s /= (np.linalg.norm(v_s) + 1e-8)
        n_rs, n_cs = 18, 32
        gp_s = np.zeros((n_rs, n_cs + 1, 3), np.float32)
        guv_s = np.zeros((n_rs, n_cs + 1, 2), np.float32)
        for ri_s in range(n_rs):
            ts = ri_s / float(n_rs - 1)
            cs = p0_s + ax_s * (ts * ax_l)
            br = 0.044 * (1.0 - ts) + 0.036 * ts
            pf = 0.034 * (math.sin(math.pi * (ts ** 0.72)) ** 1.25)
            cinch = -0.005 * math.exp(-(((ts - 0.88) / 0.06) ** 2))
            fl = 0.010 * math.exp(-(((ts - 0.97) / 0.045) ** 2))
            rr = br + pf + cinch + fl
            for ci_s in range(n_cs + 1):
                us = ci_s / float(n_cs)
                ths = us * 2.0 * math.pi
                pl = 1.0 + (0.095 * math.sin(math.pi * ts) + 0.06 * max(0.0, (ts - 0.88) / 0.12)) * math.sin(ths * 14.0)
                gp_s[ri_s, ci_s] = cs + (u_s * math.cos(ths) + v_s * math.sin(ths)) * (rr * pl)
                guv_s[ri_s, ci_s] = [us, ts]
        pv, pu, pt = _build_grid_mesh(gp_s, guv_s, cap_bottom=False, cap_top=False)
        b_sh_s = skel.name_to_idx[f"shoulder_{sname}"]
        pbi, pbw = _chain_weights_by_param(np.clip(pu[:, 1], 0.0, 1.0), [(0.0, b_sh_s), (0.28, b_ua), (1.0, b_ua)])
        pao = (0.86 + 0.14 * np.clip(np.sin(pu[:, 0] * 14.0 * math.pi) * 0.5 + 0.5, 0.0, 1.0)).astype(np.float32)
        ch.add_part(e3d.MeshPart(f"puff_sleeve_{sname}", pv, pu, pt, "ivory_lace", pbi, pbw, ao=pao))

        # Welded Victorian ruffled shoulder epaulette hugging smoothly onto puff sleeve (zero float!)
        w_pts = [
            (side * 0.104, 1.320, 0.064),
            (side * 0.152, 1.338, 0.014),
            (side * 0.136, 1.318, -0.054),
        ]
        wv, wu, wt = e3d.build_ribbon_strand(w_pts, [0.024, 0.034, 0.024], normal_dir=(side * 0.5, 0.85, 0.1), n_cross=5)
        wbi, wbw = _single_weights(len(wv), b_ua)
        ch.add_part(e3d.MeshPart(f"shoulder_frill_{sname}", wv, wu, wt, "ivory_lace", wbi, wbw))

        # Flared ruffled lace wrist cuff
        cv, cu, ct = e3d.build_lofted_tube([
            (p_wr + (p_el - p_wr) * 0.16, 0.032, 0.032, 0.0, 0.0),
            (p_wr + (p_el - p_wr) * 0.02, 0.048, 0.048, 1.0, 0.0),
        ], n_seg=22)
        cfbi, cfbw = _single_weights(len(cv), b_fa)
        ch.add_part(e3d.MeshPart(f"wrist_ruffle_{sname}", cv, cu, ct, "ivory_lace", cfbi, cfbw))

        # Scalloped ivory lace garter band + lace boot cuff on each leg!
        b_th = skel.name_to_idx[f"thigh_{sname}"]
        b_shin = skel.name_to_idx[f"shin_{sname}"]
        gx = side * 0.091
        gv, gu, gt = e3d.build_lofted_tube([
            (np.array([gx, 0.618, 0.006], np.float32), 0.079, 0.083, 0.0, 0.0),
            (np.array([gx, 0.650, 0.006], np.float32), 0.083, 0.086, 1.0, 0.0),
        ], n_seg=24)
        gbi, gbw = _single_weights(len(gv), b_th)
        ch.add_part(e3d.MeshPart(f"lace_garter_{sname}", gv, gu, gt, "ivory_lace", gbi, gbw))

        bv, bu, bt = e3d.build_lofted_tube([
            (np.array([side * 0.094, 0.205, -0.020], np.float32), 0.044, 0.048, 0.0, 0.0),
            (np.array([side * 0.094, 0.242, -0.020], np.float32), 0.052, 0.055, 1.0, 0.0),
        ], n_seg=22)
        bbi, bbw = _single_weights(len(bv), b_shin)
        ch.add_part(e3d.MeshPart(f"boot_cuff_{sname}", bv, bu, bt, "ivory_lace", bbi, bbw))

    # Multi-Tier High-Low Scalloped Victorian Gothic Cathedral Skirt & Cascading Bridal Train (4.jpg!)
    ch.add_part(gk.build_waist_belt(skel, "ryu", "corset_waist_trim", "ivory_lace", 0.935, 0.968, bone="pelvis", lift=0.011, roll=0.006))
    # Tier 1: upper scalloped bridal overskirt peplum
    ch.add_part(gk.build_ruffled_skirt_tier(
        skel, "ryu", "bridal_tier1", "ivory_lace",
        y_top=0.955, hem_front=0.735, hem_back=0.520, flare_front=0.140, flare_back=0.220,
        ruffles=16, ruffle_amp=0.028, scallop_amp=0.016, margin=0.014, contact_y=0.965,
    ))
    # Tier 2: lush mid scalloped lace cascade
    ch.add_part(gk.build_ruffled_skirt_tier(
        skel, "ryu", "bridal_tier2", "ivory_lace",
        y_top=0.945, hem_front=0.690, hem_back=0.310, flare_front=0.168, flare_back=0.315,
        ruffles=20, ruffle_amp=0.036, scallop_amp=0.018, margin=0.008, contact_y=0.955,
    ))
    # Tier 3: sweeping cathedral bridal train (cascading down to ankles behind her legs!)
    ch.add_part(gk.build_ruffled_skirt_tier(
        skel, "ryu", "bridal_train", "ivory_lace",
        y_top=0.935, hem_front=0.720, hem_back=0.105, flare_front=0.115, flare_back=0.415,
        ruffles=22, ruffle_amp=0.044, scallop_amp=0.020, margin=0.004, contact_y=0.945, sim_role="cloth_tail",
    ))

    # Ornate Gothic Cathedral Rose-Window Censer-Mace!
    for p in _build_cathedral_censer_mace(-0.28, 0.81, 0.05, skel):
        ch.add_part(p)

    return ch


# ============================================================================
# CHARACTER 5: KANG YE-SEUL (강예슬) — Crescent Talisman Exorcist (6.jpg)
# ============================================================================

def _build_kang_hair_and_moon(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Ultra-long midnight-plum hime-cut hair + long cheek sidelocks + Golden Crescent Hair Clip (6.jpg)."""
    b_hd = skel.name_to_idx["head"]
    parts = _build_sculpted_hair_crown(skel, "hair_plum", part_x=0.0)

    # Inner deep-shadowed waist-length under-curtain
    for i, bx in enumerate(np.linspace(-0.078, 0.078, 5)):
        z_a = -0.106 + 0.028 * ((bx / 0.078) ** 2)
        pts = [(bx * 0.36, 1.625, -0.044), (bx * 0.85, 1.535, z_a), (bx * 0.98, 1.180, z_a - 0.024), (bx * 1.10, 0.800, z_a - 0.046)]
        parts.append(_build_sai_hair_ribbon(
            skel, f"kang_under_{i}", pts, [0.030, 0.042, 0.044, 0.022], "hair_plum",
            thickness_ratio=0.12, normal_hint=(0.0, -0.1, -1.0), head_only=False, sim_role="hair_back", ao_scale=0.48,
        ))

    # Crisp blunt shrine-maiden hime bangs (lifted cleanly above luminous golden eyes!)
    bang_specs = [
        (-0.062, -0.078, -0.076, 1.530, 0.080, 0.024, 0.009),
        (-0.042, -0.054, -0.052, 1.540, 0.095, 0.023, 0.011),
        (-0.022, -0.028, -0.026, 1.542, 0.101, 0.022, 0.010),
        ( 0.000,  0.000,  0.002, 1.539, 0.103, 0.021, 0.009),
        ( 0.022,  0.028,  0.028, 1.542, 0.101, 0.022, 0.010),
        ( 0.042,  0.054,  0.054, 1.540, 0.095, 0.023, 0.011),
        ( 0.062,  0.078,  0.076, 1.530, 0.080, 0.024, 0.009),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.34, 1.688, 0.020), (xc * 0.78, 1.652, zm - 0.020), (xm, 1.594, zm), (xt, yt, zm - 0.005)]
        parts.append(_build_sai_hair_ribbon(
            skel, f"kang_bang_{i}", pts, [wb * 0.72, wb * 1.06, wb * 0.94, tw], "hair_plum",
            thickness_ratio=0.11, normal_hint=(xm * 2.4, 0.22, 1.0), head_only=True, sim_role="hair_bang", dome_normal_blend=0.90,
        ))

    # Signature extra-long slender cheek-framing hime sidelocks falling smoothly past bust (6.jpg!)
    for side in (-1.0, 1.0):
        pts_sl = [
            # v8: lock runs BESIDE the skull/ear (z ~ 0.02-0.04) and only swings in front of the shoulder below the chin,
            # so in the 3/4 + profile game views it no longer curtains the eye (QC: eye fully hidden in 72-degree frames)
            (side * 0.070, 1.668, 0.010),
            (side * 0.116, 1.585, 0.018),
            (side * 0.122, 1.470, 0.030),
            (side * 0.104, 1.350, 0.070),
            (side * 0.082, 1.215, 0.122),
            (side * 0.066, 1.105, 0.118),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"kang_sidelock_{int(side)}", pts_sl, [0.018, 0.024, 0.022, 0.018, 0.014, 0.003], "hair_plum",
            thickness_ratio=0.14, normal_hint=(side * 0.4, 0.1, 0.9), head_only=False, sim_role="hair_side", dome_normal_blend=0.86,
        ))

    # Lush waist-to-knee flowing midnight-plum back locks
    for i, bx in enumerate(np.linspace(-0.084, 0.084, 9)):
        z_a = -0.108 + 0.030 * ((bx / 0.084) ** 2)
        fl = 0.035 * math.sin(i * 1.1)
        pts = [
            (bx * 0.35, 1.678, -0.024),
            (bx * 0.92, 1.592, z_a),
            (bx * 1.16, 1.320, z_a - 0.020),
            (bx * 1.28 + fl, 1.020, z_a - 0.044),
            (bx * 1.34 + fl * 1.4, 0.760, z_a - 0.064),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"kang_back_{i}", pts, [0.024, 0.036, 0.040, 0.036, 0.010], "hair_plum",
            thickness_ratio=0.13, normal_hint=(bx * 3.8, 0.05, -1.0), head_only=False, sim_role="hair_back", dome_normal_blend=0.85,
        ))

    parts = _scale_hair_parts_for_head(parts)

    # Signature 3D Golden Crescent-Moon Hair Ornament on left crown (6.jpg!)
    pts_cm = [(0.058 + 0.022 * math.cos(a), 1.628 + 0.022 * math.sin(a), 0.096 - 0.008 * math.cos(a))
              for a in np.linspace(-0.75 * math.pi, 0.55 * math.pi, 15)]
    w_cm = [0.0018 + 0.0072 * math.sin(t * math.pi) for t in np.linspace(0.0, 1.0, 15)]
    cv, cu, ct = e3d.build_ribbon_strand(pts_cm, w_cm, normal_dir=(0.35, 0.25, 0.90), n_cross=4)
    cbi, cbw = _single_weights(len(cv), b_hd)
    parts.append(e3d.MeshPart("hair_crescent_clip", cv, cu, ct, "lunar_gold", cbi, cbw))
    return parts


def _build_moon_talisman_staff(wx: float, wy: float, wz: float, skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Carved Dark-Wood Crescent-Moon Priestess Staff with Glowing Runes & 3 Hanging Ofuda Talismans (6.jpg)."""
    parts = []
    b_wr = skel.name_to_idx["weapon_root"]
    b_wt = skel.name_to_idx["weapon_tassel"]

    # Organic gently-tapered dark sacred-wood staff (~1.76m total length!)
    sh_rings = [
        (np.array([wx, wy - 0.78, wz], np.float32), 0.013, 0.013, 0.00, 0.0),
        (np.array([wx, wy - 0.20, wz], np.float32), 0.016, 0.016, 0.35, 0.0),
        (np.array([wx, wy + 0.35, wz], np.float32), 0.018, 0.018, 0.65, 0.0),
        (np.array([wx - 0.014, wy + 0.72, wz], np.float32), 0.019, 0.019, 0.85, 0.0),
        (np.array([wx - 0.026, wy + 0.98, wz], np.float32), 0.012, 0.012, 1.00, 0.0),
    ]
    sv, su, st = e3d.build_lofted_tube(sh_rings, n_seg=16)
    bi, bw = _single_weights(len(sv), b_wr)
    parts.append(e3d.MeshPart("staff_wood", sv, su, st, "sacred_wood", bi, bw))

    # Glowing violet-silver etched rune collar rings near upper staff
    for ry in (wy + 0.68, wy + 0.76, wy + 0.84):
        gv, gu, gt = e3d.build_uv_sphere((wx - 0.016, ry, wz), 0.021, 0.008, 0.021, 14, 8)
        gbi, gbw = _single_weights(len(gv), b_wr)
        parts.append(e3d.MeshPart(f"staff_rune_band_{ry:.2f}", gv, gu, gt, "lunar_rune", gbi, gbw))

    # Prominent 3D Golden Crescent-Moon Finial Hook off side of upper staff (6.jpg!)
    mx, my_c = wx - 0.072, wy + 0.72
    pts_m = [(mx + 0.048 * math.cos(a), my_c + 0.048 * math.sin(a), wz)
             for a in np.linspace(-0.78 * math.pi, 0.78 * math.pi, 17)]
    w_m = [0.003 + 0.016 * math.sin(t * math.pi) for t in np.linspace(0.0, 1.0, 17)]
    mv, mu, mt = e3d.build_ribbon_strand(pts_m, w_m, normal_dir=(0.0, 0.0, 1.0), n_cross=5)
    mbi, mbw = _single_weights(len(mv), b_wr)
    parts.append(e3d.MeshPart("staff_crescent_moon", mv, mu, mt, "lunar_gold", mbi, mbw))

    # Three Fluttering Paper Ofuda Talismans suspended on silk cords from the crescent moon (weighted to weapon_tassel!)
    ofuda_specs = [
        (-0.078, wy + 0.44, wz + 0.016, 0.036, 0.145, 0.14),
        (-0.032, wy + 0.36, wz - 0.014, 0.034, 0.140, -0.10),
        (-0.118, wy + 0.28, wz + 0.004, 0.035, 0.142, 0.06),
    ]
    for oi, (ox, oy, oz, ow, oh, rot_y) in enumerate(ofuda_specs):
        # Silk cord from moon hook to talisman top
        cd_v, cd_u, cd_t = e3d.build_ribbon_strand(
            [(mx, my_c - 0.02, wz), (wx + ox, oy + oh * 0.52, oz)],
            [0.0035, 0.0035], normal_dir=(0, 0, 1), n_cross=3,
        )
        cdbi, cdbw = _single_weights(len(cd_v), b_wt)
        parts.append(e3d.MeshPart(f"ofuda_cord_{oi}", cd_v, cd_u, cd_t, "lunar_gold", cdbi, cdbw))

        # Gently fluttering parchment paper talisman card
        nr_o, nc_o = 8, 4
        gp = np.zeros((nr_o, nc_o, 3), np.float32)
        gu = np.zeros((nr_o, nc_o, 2), np.float32)
        ca, sa = math.cos(rot_y), math.sin(rot_y)
        for ri in range(nr_o):
            tv = ri / float(nr_o - 1)
            yy_o = (oy + oh * 0.5) * (1.0 - tv) + (oy - oh * 0.5) * tv
            flutter = 0.010 * math.sin(tv * math.pi * 1.4 + oi) * tv
            for ci in range(nc_o):
                tu = (ci / float(nc_o - 1)) * 2.0 - 1.0
                lx = tu * ow
                gp[ri, ci] = [wx + ox + lx * ca, yy_o, oz + lx * sa + flutter]
                gu[ri, ci] = [ci / float(nc_o - 1), tv]
        ov, ou, ot = _build_grid_mesh(gp, gu, cap_bottom=False, cap_top=False)
        obi, obw = _single_weights(len(ov), b_wt)
        parts.append(e3d.MeshPart(f"ofuda_card_{oi}", ov, ou, ot, f"ofuda_paper_{oi}", obi, obw,
                                  ao=np.full((len(ov),), 0.98, np.float32)))
    return parts


def build_kang_yeseul() -> e3d.RiggedCharacter3D:
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("kang_yeseul", "Kang Ye-seul", skel)
    skin_rgb = (254, 236, 226)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(82, 42, 8), iris_main=(244, 184, 42), iris_glow=(255, 248, 174),
        brow_rgb=(42, 22, 54), lip_rgb=(220, 114, 122), lash_rgb=(26, 14, 34),
        blush_rgb=(246, 138, 148), rim_color=(0.86, 0.74, 1.0), eye_style="yeseul",
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.89, 0.75, 0.82), spec_color=(1.0, 0.96, 0.94),
        rim_color=(0.88, 0.78, 1.0), roughness=0.44, rim_strength=0.30,
        normal_strength=0.0, outline_weight=0.38, outline_color=(0.34, 0.18, 0.26), mat_group=1,
    ))
    hair_alb, hair_spec, hair_norm = make_sai_hair_texture((38, 22, 52), (138, 96, 176), (18, 10, 28), seed=66)
    ch.add_material(e3d.MaterialSpec(
        name="hair_plum", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm, spec_img=hair_spec,
        shadow_tint=(0.38, 0.28, 0.56), spec_color=(0.94, 0.86, 1.0),
        rim_color=(0.86, 0.72, 1.0), roughness=0.22, rim_strength=0.58,
        normal_strength=0.52, outline_weight=0.42, outline_color=(0.08, 0.04, 0.14), mat_group=2,
    ))
    bro_alb, bro_norm = make_priestess_brocade_texture(gold_trim_bottom=True)
    ch.add_material(e3d.MaterialSpec(
        name="indigo_brocade", shader_type=2, albedo_img=bro_alb, normal_img=bro_norm,
        shadow_tint=(0.42, 0.38, 0.64), spec_color=(0.94, 0.90, 1.0),
        rim_color=(0.86, 0.74, 1.0), roughness=0.38, rim_strength=0.50,
        normal_strength=0.58, outline_weight=0.50, outline_color=(0.08, 0.06, 0.18), mat_group=3,
    ))
    und_alb, und_norm = make_ivory_underrobe_texture()
    ch.add_material(e3d.MaterialSpec(
        name="ivory_underrobe", shader_type=2, albedo_img=und_alb, normal_img=und_norm,
        shadow_tint=(0.58, 0.58, 0.80), spec_color=(1.0, 0.98, 0.98), rim_color=(0.90, 0.84, 1.0),
        roughness=0.40, rim_strength=0.40, normal_strength=0.30,
        outline_weight=0.48, outline_color=(0.20, 0.16, 0.30), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="ivory_robe", shader_type=2,
        base_color=(0.86, 0.83, 0.79, 1.0), shadow_tint=(0.64, 0.60, 0.74),
        spec_color=(1.0, 0.98, 0.96), rim_color=(0.94, 0.88, 1.0),
        roughness=0.46, rim_strength=0.38, normal_strength=0.0,
        outline_weight=0.48, outline_color=(0.24, 0.20, 0.30), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="lunar_gold", shader_type=4,
        base_color=(0.94, 0.78, 0.36, 1.0), shadow_tint=(0.58, 0.42, 0.24),
        spec_color=(1.0, 0.98, 0.84), rim_color=(1.0, 0.90, 0.64),
        roughness=0.14, metallic=0.94, rim_strength=0.68, normal_strength=0.0,
        outline_weight=0.52, outline_color=(0.24, 0.16, 0.06), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="plum_stocking", shader_type=8,
        base_color=(0.28, 0.18, 0.30, 1.0), shadow_tint=(0.50, 0.38, 0.56),
        spec_color=(0.96, 0.86, 0.98), rim_color=(0.88, 0.72, 1.0),
        roughness=0.24, rim_strength=0.62, normal_strength=0.0,
        outline_weight=0.46, outline_color=(0.12, 0.06, 0.14), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="sandal_sole", shader_type=2,
        base_color=(0.24, 0.20, 0.26, 1.0), shadow_tint=(0.46, 0.40, 0.54),
        spec_color=(0.92, 0.88, 0.96), rim_color=(0.88, 0.78, 1.0),
        roughness=0.34, rim_strength=0.46, normal_strength=0.0,
        outline_weight=0.48, outline_color=(0.10, 0.08, 0.14), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="sacred_wood", shader_type=2,
        base_color=(0.44, 0.30, 0.22, 1.0), shadow_tint=(0.50, 0.34, 0.30),
        spec_color=(0.92, 0.84, 0.74), rim_color=(0.86, 0.76, 1.0),
        roughness=0.46, rim_strength=0.42, normal_strength=0.0,
        outline_weight=0.54, outline_color=(0.14, 0.08, 0.06), mat_group=8,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="lunar_rune", shader_type=4,
        base_color=(0.76, 0.64, 1.0, 1.0), shadow_tint=(0.56, 0.46, 0.92),
        spec_color=(1.0, 0.96, 1.0), rim_color=(0.88, 0.78, 1.0),
        roughness=0.14, metallic=0.40, rim_strength=0.84, normal_strength=0.0,
        outline_weight=0.42, outline_color=(0.24, 0.16, 0.44), mat_group=8,
    ))
    for oi in range(3):
        ch.add_material(e3d.MaterialSpec(
            name=f"ofuda_paper_{oi}", shader_type=2, albedo_img=make_ofuda_talisman_texture(seed=oi),
            shadow_tint=(0.78, 0.70, 0.74), spec_color=(1.0, 0.98, 0.94),
            rim_color=(0.94, 0.86, 1.0), roughness=0.66, rim_strength=0.34,
            normal_strength=0.0, outline_weight=0.46, outline_color=(0.24, 0.16, 0.14), mat_group=9,
        ))

    def _kang_torso_mat(ri, ci):
        if ri >= 8:
            return "skin"  # Off-shoulder wide kimono neckline!
        if ri in (6, 7):
            return "ivory_robe"
        if ri in (3, 4, 5):
            return "indigo_brocade"  # Wide obi waist
        return "ivory_robe"

    body_cfg = dict(
        waist_c=0.92, bust_s=1.42, hip_s=1.07,
        torso_mat_fn=_kang_torso_mat,
        arm_mat_fn=lambda side, ri, n_ar, t_mid: "skin",
        hand_mat_fn=lambda side: "skin",
        # TRUE ASYMMETRY (6.jpg!): Left leg (+1) wears sheer dark-plum thigh-high stocking; Right leg (-1) is bare porcelain!
        leg_mat_fn=lambda side, y_mid: ("plum_stocking" if (side > 0 and y_mid < 0.680) else "skin"),
        thigh_bulge=lambda side: (side > 0),
        foot_mat_fn=lambda side: ("plum_stocking" if side > 0 else "skin"),
        heel_mat="sandal_sole",
        is_platform=False,
        heel_h=0.048,
    )
    for p in mesh_subd.build_unified_anime_body(skel, style="kang", subdiv_levels=2, body_cfg=body_cfg):
        ch.add_part(p)

    # Pointed anime Elf Ears + Golden Crescent Drop Earrings!
    for p in build_pixiv_head_v5(skel, "face", "skin", mat_earring="lunar_gold", elf_ears=True, earring_style="crescent"):
        ch.add_part(p)
    for p in _build_kang_hair_and_moon(skel):
        ch.add_part(p)

    # Dark-indigo & gold-edged gothic choker
    b_nk = skel.name_to_idx["neck"]
    b_ch = skel.name_to_idx["chest"]
    chk_v, chk_u, chk_t = e3d.build_lofted_tube([
        (np.array([0.0, 1.384, -0.012], np.float32), 0.0365, 0.0378, 0.0, 0.0),
        (np.array([0.0, 1.408, -0.012], np.float32), 0.0355, 0.0368, 1.0, 0.0),
    ], n_seg=26)
    cbi, cbw = _single_weights(len(chk_v), b_nk)
    ch.add_part(e3d.MeshPart("priestess_choker", chk_v, chk_u, chk_t, "indigo_brocade", cbi, cbw))

    # Wide Sculpted Off-Shoulder Ivory Kimono Collar Fold wrapping chest & upper shoulders (6.jpg!)
    nr_k, nc_k = 10, 44
    kgp = np.zeros((nr_k, nc_k + 1, 3), np.float32)
    kgu = np.zeros((nr_k, nc_k + 1, 2), np.float32)
    for ri in range(nr_k):
        tv = ri / float(nr_k - 1)
        y = 1.215 + tv * 0.095
        rx_b, rzf_b, rzb_b, zc = gk.torso_radii("kang", np.float32(y))
        for ci in range(nc_k + 1):
            u = ci / float(nc_k)
            th = (u - 0.5) * 2.0 * math.pi
            st, ct = math.sin(th), math.cos(th)
            # Plunging kimono V-dip in front (+Z) and flared winged upper collar rim at sides!
            y_v = y - 0.068 * (max(0.0, ct) ** 2.4) * (1.0 - 0.35 * tv) + 0.022 * (abs(st) ** 1.4) * tv
            rz_b = rzb_b + (rzf_b - rzb_b) * gk.smooth01((ct + 0.35) / 0.7)
            flare = 0.016 + 0.036 * (tv ** 1.3) * (0.45 + 0.55 * abs(st))
            bust_push = 0.042 * (max(0.0, ct) ** 1.4) * math.exp(-(((y_v - 1.225) / 0.055) ** 2))
            kgp[ri, ci] = [st * (rx_b + flare), y_v, zc * 0.6 - 0.002 + ct * (rz_b + 0.032 + bust_push + 0.018 * tv)]
            kgu[ri, ci] = [u, tv]
    kv, ku, kt = _build_grid_mesh(kgp, kgu, cap_bottom=False, cap_top=False)
    kbi, kbw = _single_weights(len(kv), b_ch)
    ch.add_part(e3d.MeshPart("kimono_offshoulder_collar", kv, ku, kt, "ivory_robe", kbi, kbw,
                              ao=np.full((len(kv),), 0.96, np.float32)))

    # Ornate Wide Indigo & Gold Obi Sash + Hanging Front Embroidered Tabard Panel (6.jpg!)
    ch.add_part(gk.build_waist_belt(skel, "kang", "priestess_obi", "indigo_brocade", 0.965, 1.078, bone="spine_lower", lift=0.015, roll=0.008))
    ch.add_part(gk.build_waist_belt(skel, "kang", "obi_gold_cord", "lunar_gold", 1.012, 1.032, bone="spine_lower", lift=0.023, roll=0.006))

    # Front embroidered indigo/gold tabard sash hanging down center front
    b_pel = skel.name_to_idx["pelvis"]
    b_sf = skel.name_to_idx["skirt_f"]
    tgp = np.zeros((14, 7, 3), np.float32)
    tgu = np.zeros((14, 7, 2), np.float32)
    for ri in range(14):
        tv = ri / 13.0
        y = 0.975 * (1.0 - tv) + 0.605 * tv
        hw = 0.056 * (1.0 - 0.68 * max(0.0, tv - 0.68) / 0.32)  # pointed diamond bottom tip!
        z_f = 0.120 + 0.036 * (tv ** 0.85)
        for ci in range(7):
            tu = (ci / 6.0) * 2.0 - 1.0
            tgp[ri, ci] = [tu * hw, y, z_f - 0.014 * (tu * tu)]
            tgu[ri, ci] = [ci / 6.0, tv]
    tv_t, tu_t, tt_t = _build_grid_mesh(tgp, tgu, cap_bottom=False, cap_top=False)
    tbi, tbw = _chain_weights_by_param(tv_t[:, 1], [(0.62, b_sf), (0.95, b_pel)])
    ch.add_part(e3d.MeshPart("obi_front_tabard", tv_t, tu_t, tt_t, "indigo_brocade", tbi, tbw,
                              ao=np.full((len(tv_t),), 0.96, np.float32)))

    # Flowing Long Midnight-Indigo Furisode Kimono Sleeves on BOTH arms (Garment Kit v2!)
    for side in (-1.0, 1.0):
        for p in gk.build_kimono_sleeve(skel, side, f"furisode_{'r' if side < 0 else 'l'}", "indigo_brocade", "ivory_robe", drop_len=0.52):
            ch.add_part(p)

    # High-Slit Ivory Under-Skirt Panels (open front revealing asymmetric legs!) + Sweeping Midnight-Indigo Train!
    def _slit_hem(th):
        # v8: smooth asymmetric diagonal hem like 6.jpg (mid-thigh at front centre, long on one side, ankle-length behind)
        front = gk.smooth01((np.cos(th) - 0.05) / 0.95)
        return 0.30 + 0.40 * front + 0.07 * np.sin(th) - 0.05 * (1.0 - front) * np.cos(th * 2.0)
    ch.add_part(gk.build_lined_skirt(
        skel, "kang", "ivory_slit_robe", "ivory_underrobe",
        y_top=0.970, hem_y=_slit_hem, flare=0.145, margin=0.008,
        fold=lambda u, th: np.sin(th * 8.0), fold_amp=(0.002, 0.022),
        n_rows=20, n_cols=112, contact_y=0.975, ao_valley=0.22,
    ))
    # Sweeping floor-length midnight-indigo & gold priestess train behind/sides
    def _train_hem(th):
        front = gk.smooth01((np.cos(th) - 0.15) / 0.75)
        return 0.105 + 0.84 * front
    ch.add_part(gk.build_lined_skirt(
        skel, "kang", "indigo_priestess_train", "indigo_brocade",
        y_top=0.965, hem_y=_train_hem, flare=0.245, margin=0.015,
        fold=lambda u, th: np.sin(th * 10.0), fold_amp=(0.004, 0.034),
        n_rows=22, n_cols=120, contact_y=0.970, ao_valley=0.28,
    ))

    # Strapped gold-dark ankle sandal straps on both ankles
    for side in (-1.0, 1.0):
        sname = "r" if side < 0 else "l"
        b_ft = skel.name_to_idx[f"foot_{sname}"]
        fx = side * 0.094
        for sy in (0.115, 0.145):
            sv, su, st = e3d.build_lofted_tube([
                (np.array([fx, sy, -0.018], np.float32), 0.035, 0.038, 0.0, 0.0),
                (np.array([fx, sy + 0.012, -0.018], np.float32), 0.035, 0.038, 1.0, 0.0),
            ], n_seg=18)
            sbi, sbw = _single_weights(len(sv), b_ft)
            ch.add_part(e3d.MeshPart(f"sandal_strap_{sname}_{sy:.2f}", sv, su, st, "lunar_gold", sbi, sbw))

    # Crescent-Moon Talisman Staff + 3 Hanging Ofuda Talismans!
    for p in _build_moon_talisman_staff(-0.28, 0.81, 0.05, skel):
        ch.add_part(p)

    return ch


# ============================================================================
# CHARACTER 6: SHIN AH-RIN (신아린) — Violet Bell-Moon Assassin (7.jpg)
# ============================================================================

def _build_shin_hair_ponytail(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Voluminous Ruby-Crimson High Ponytail tied with Glossy Black Gothic Bow + Arched Bangs (7.jpg)."""
    parts = _build_sculpted_hair_crown(skel, "hair_ruby", part_x=0.0)

    # Wispy tapered ruby bangs parting lightly over seductive feline eyes
    bang_specs = [
        (-0.064, -0.084, -0.082, 1.488, 0.072, 0.022, 0.005),
        (-0.044, -0.058, -0.054, 1.534, 0.092, 0.022, 0.006),
        (-0.022, -0.028, -0.018, 1.530, 0.101, 0.021, 0.004),
        ( 0.002,  0.006,  0.002, 1.522, 0.104, 0.020, 0.003),
        ( 0.024,  0.030,  0.034, 1.536, 0.101, 0.021, 0.005),
        ( 0.044,  0.058,  0.056, 1.534, 0.092, 0.022, 0.006),
        ( 0.064,  0.084,  0.082, 1.488, 0.072, 0.022, 0.005),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.34, 1.688, 0.020), (xc * 0.78, 1.652, zm - 0.020), (xm, 1.594, zm), (xt, yt, zm - 0.005)]
        parts.append(_build_sai_hair_ribbon(
            skel, f"shin_bang_{i}", pts, [wb * 0.68, wb * 1.02, wb * 0.88, tw], "hair_ruby",
            thickness_ratio=0.12, normal_hint=(xm * 2.2, 0.22, 1.0), head_only=True, sim_role="hair_bang", dome_normal_blend=0.90,
        ))

    # Cheek-framing wispy side locks
    for side in (-1.0, 1.0):
        pts_s = [(side * 0.046, 1.668, 0.042), (side * 0.090, 1.580, 0.068), (side * 0.086, 1.495, 0.062), (side * 0.074, 1.430, 0.044)]
        parts.append(_build_sai_hair_ribbon(
            skel, f"shin_side_{int(side)}", pts_s, [0.020, 0.026, 0.020, 0.004], "hair_ruby",
            thickness_ratio=0.13, normal_hint=(side * 0.75, 0.08, 0.65), head_only=True, sim_role="hair_side", dome_normal_blend=0.88,
        ))

    # VOLUMINOUS FLUFFY HIGH RUBY PONYTAIL cascading gracefully from high back crown (7.jpg!)
    knot = (0.0, 1.690, -0.088)
    for pi in range(11):
        ang = ((pi / 10.0) - 0.5) * math.pi * 0.88
        spread_x = math.sin(ang) * 0.096
        spread_z = -0.116 - 0.058 * math.cos(ang)
        y_end = 1.430 - 0.062 * math.cos(ang)
        pts_p = [
            knot,
            (spread_x * 0.42, 1.725 - 0.015 * abs(math.sin(ang)), knot[2] - 0.052),
            (spread_x * 0.86, 1.600, spread_z - 0.018),
            (spread_x * 0.98, y_end, spread_z - 0.006),
        ]
        parts.append(_build_sai_hair_ribbon(
            skel, f"shin_ponytail_{pi}", pts_p, [0.014, 0.030, 0.028, 0.0025], "hair_ruby",
            thickness_ratio=0.15, normal_hint=(math.sin(ang), 0.15, -1.0),
            head_only=False, sim_role="hair_back", dome_normal_blend=0.84,
        ))

    parts = _scale_hair_parts_for_head(parts)

    # Large Sculpted Glossy Black Gothic Ribbon Bow crowning the high ponytail (7.jpg!)
    for p in _build_sculpted_ribbon_bow(
        skel, "ponytail_gothic_bow", (0.0, 1.715, -0.082), "head", "patent_black",
        scale=1.65, facing=(0.0, 0.45, 0.89), tail_len=0.095,
    ):
        parts.append(p)
    return parts


def _build_crescent_bell_sickle(
    skel: e3d.Skeleton,
    prefix: str,
    bone_blade: str,
    bone_bell: str,
    grip_pos: Tuple[float, float, float],
    side_sign: float,
) -> List[e3d.MeshPart]:
    """Ornate Silver & Glowing Amethyst-Violet Crescent Moon Sickle with Hanging Silver Temple Bell on Chain (7.jpg!)."""
    parts = []
    b_bl = skel.name_to_idx[bone_blade]
    # v8 FIX (QC: bells floating metres away from the sickles in backstep / air frames): the bell + chain hang ~0.9 m BELOW the pivot of
    # `weapon_tassel` (a long-polearm tassel bone pivoting at y=1.48), so any tassel rotation swung them on a huge lever arm.
    # Hang them on the blade bone itself; the chain then stays attached in every frame.
    b_be = b_bl if bone_bell == "weapon_tassel" else skel.name_to_idx[bone_bell]
    gx, gy, gz = grip_pos

    # Leather-wrapped grip hilt + ornate silver guard
    hv, hu, ht = e3d.build_lofted_tube([
        (np.array([gx, gy - 0.10, gz], np.float32), 0.014, 0.014, 0.0, 0.0),
        (np.array([gx, gy + 0.10, gz], np.float32), 0.015, 0.015, 1.0, 0.0),
    ], n_seg=14)
    hbi, hbw = _single_weights(len(hv), b_bl)
    parts.append(e3d.MeshPart(f"{prefix}_hilt", hv, hu, ht, "patent_black", hbi, hbw))

    # Silver pommel ring & ornate winged sickle collar guard
    for cy, rad in [(gy - 0.11, 0.019), (gy + 0.105, 0.025)]:
        cv, cu, ct = e3d.build_uv_sphere((gx, cy, gz), rad, rad * 0.9, rad, 12, 10)
        cbi, cbw = _single_weights(len(cv), b_bl)
        parts.append(e3d.MeshPart(f"{prefix}_collar_{cy:.2f}", cv, cu, ct, "silver_blade", cbi, cbw))

    # TRUE HOLLOW RAZOR-EDGED CRESCENT MOON BLADE (swept 4-point diamond cross-section quad grid — ZERO Pac-Man fill!)
    n_seg = 22
    cx_arc = gx + side_sign * 0.042
    cy_arc = gy + 0.032
    gp_b = np.zeros((n_seg + 1, 5, 3), np.float32)
    gu_b = np.zeros((n_seg + 1, 5, 2), np.float32)
    for i in range(n_seg + 1):
        t = i / float(n_seg)
        ang = math.radians(-118.0 + 236.0 * t)
        w_taper = math.sin(t * math.pi) ** 0.72  # razor-sharp needle tips at both ends of crescent!
        r_mid = 0.186
        half_w = 0.044 * w_taper
        # Barb accents near middle of outer blade spine (7.jpg gothic moon-sickle teeth!)
        barb = 0.016 * math.exp(-(((t - 0.5) / 0.08) ** 2)) + 0.010 * math.exp(-(((abs(t - 0.5) - 0.22) / 0.05) ** 2))
        ro = r_mid + half_w + barb
        ri = r_mid - half_w * 0.78
        rm = 0.5 * (ro + ri)
        th_z = 0.0078 * w_taper
        dx_a, dy_a = side_sign * math.cos(ang), math.sin(ang)
        # 5-point closed diamond cross-section: outer razor edge -> front ridge -> inner concave edge -> back ridge -> outer razor edge
        ring = [
            (cx_arc + dx_a * ro, cy_arc + dy_a * ro, gz),
            (cx_arc + dx_a * rm, cy_arc + dy_a * rm, gz + th_z),
            (cx_arc + dx_a * ri, cy_arc + dy_a * ri, gz),
            (cx_arc + dx_a * rm, cy_arc + dy_a * rm, gz - th_z),
            (cx_arc + dx_a * ro, cy_arc + dy_a * ro, gz),
        ]
        u_vals = [1.0, 0.48, 0.08, 0.48, 1.0]  # u=1.0 -> glowing amethyst cutting edge!
        for j in range(5):
            gp_b[i, j] = ring[j]
            gu_b[i, j] = [u_vals[j], t]
    bv, bu, bt = _build_grid_mesh(gp_b, gu_b, cap_bottom=False, cap_top=False, flip_winding=(side_sign < 0))
    bbi, bbw = _single_weights(len(bv), b_bl)
    parts.append(e3d.MeshPart(f"{prefix}_crescent_blade", bv, bu, bt, "amethyst_blade", bbi, bbw,
                              ao=np.full((len(bv),), 0.98, np.float32)))

    # Ornate silver mounting tang connecting hilt guard cleanly to center of crescent blade
    tg_v, tg_u, tg_t = e3d.build_ribbon_strand(
        [(gx, gy + 0.04, gz), (cx_arc + side_sign * 0.148, cy_arc, gz)],
        [0.020, 0.014], normal_dir=(0, 0, 1), n_cross=4,
    )
    tgbi, tgbw = _single_weights(len(tg_v), b_bl)
    parts.append(e3d.MeshPart(f"{prefix}_blade_tang", tg_v, tg_u, tg_t, "patent_black", tgbi, tgbw))

    # Linked Silver Chain + Gleaming Silver Temple Bell dangling from pommel!
    for li in range(5):
        cy = gy - 0.135 - li * 0.024
        lv, lu, lt = e3d.build_uv_sphere((gx, cy, gz), 0.006, 0.011, 0.006, 8, 6)
        lbi, lbw = _single_weights(len(lv), b_be)
        parts.append(e3d.MeshPart(f"{prefix}_chain_{li}", lv, lu, lt, "silver_blade", lbi, lbw))
    bell_y = gy - 0.255
    bell_v, bell_u, bell_t = e3d.build_lofted_tube([
        (np.array([gx, bell_y + 0.032, gz], np.float32), 0.008, 0.008, 0.0, 0.0),
        (np.array([gx, bell_y + 0.016, gz], np.float32), 0.020, 0.020, 0.4, 0.0),
        (np.array([gx, bell_y - 0.016, gz], np.float32), 0.028, 0.028, 0.9, 0.0),
        (np.array([gx, bell_y - 0.024, gz], np.float32), 0.032, 0.032, 1.0, 0.0),
    ], n_seg=18)
    blbi, blbw = _single_weights(len(bell_v), b_be)
    parts.append(e3d.MeshPart(f"{prefix}_silver_bell", bell_v, bell_u, bell_t, "silver_blade", blbi, blbw))
    # Clapper bead beneath bell
    cl_v, cl_u, cl_t = e3d.build_uv_sphere((gx, bell_y - 0.030, gz), 0.008, 0.010, 0.008, 10, 8)
    clbi, clbw = _single_weights(len(cl_v), b_be)
    parts.append(e3d.MeshPart(f"{prefix}_bell_clapper", cl_v, cl_u, cl_t, "silver_blade", clbi, clbw))
    return parts


def build_shin_ahrin() -> e3d.RiggedCharacter3D:
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("shin_ahrin", "Shin Ah-rin", skel)
    skin_rgb = (252, 232, 222)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(74, 14, 28), iris_main=(214, 54, 76), iris_glow=(255, 168, 152),
        brow_rgb=(112, 22, 34), lip_rgb=(218, 92, 108), lash_rgb=(28, 10, 18),
        blush_rgb=(246, 132, 144), rim_color=(0.94, 0.66, 1.0), eye_style="ahrin",
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.89, 0.74, 0.80), spec_color=(1.0, 0.96, 0.94),
        rim_color=(0.94, 0.70, 1.0), roughness=0.43, rim_strength=0.32,
        normal_strength=0.0, outline_weight=0.38, outline_color=(0.34, 0.16, 0.24), mat_group=1,
    ))
    hair_alb, hair_spec, hair_norm = make_sai_hair_texture((162, 26, 44), (242, 86, 106), (78, 10, 22), seed=77)
    ch.add_material(e3d.MaterialSpec(
        name="hair_ruby", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm, spec_img=hair_spec,
        shadow_tint=(0.54, 0.22, 0.40), spec_color=(1.0, 0.80, 0.84),
        rim_color=(0.98, 0.66, 1.0), roughness=0.22, rim_strength=0.58,
        normal_strength=0.54, outline_weight=0.42, outline_color=(0.24, 0.05, 0.10), mat_group=2,
    ))
    leo_alb, leo_norm, leo_disp = make_plum_leotard_texture()
    ch.add_material(e3d.MaterialSpec(
        name="plum_leotard", shader_type=2, albedo_img=leo_alb, normal_img=leo_norm,
        shadow_tint=(0.44, 0.26, 0.56), spec_color=(0.86, 0.72, 0.94),
        rim_color=(0.92, 0.66, 1.0), roughness=0.40, rim_strength=0.50,
        normal_strength=0.54, outline_weight=0.50, outline_color=(0.14, 0.06, 0.20), mat_group=3,
    ))
    pat_norm, pat_disp = make_patent_leather_maps()
    ch.add_material(e3d.MaterialSpec(
        name="patent_black", shader_type=3, normal_img=pat_norm,
        base_color=(0.11, 0.10, 0.15, 1.0), shadow_tint=(0.42, 0.36, 0.58),
        spec_color=(1.0, 0.96, 1.0), rim_color=(0.94, 0.68, 1.0),
        roughness=0.10, rim_strength=0.72, normal_strength=0.42,
        outline_weight=0.54, outline_color=(0.04, 0.03, 0.08), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="sheer_stocking", shader_type=8,
        base_color=(0.17, 0.15, 0.22, 1.0), shadow_tint=(0.46, 0.40, 0.60),
        spec_color=(0.94, 0.88, 1.0), rim_color=(0.92, 0.68, 1.0),
        roughness=0.24, rim_strength=0.62, normal_strength=0.0,
        outline_weight=0.48, outline_color=(0.06, 0.05, 0.10), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="stocking_band", shader_type=2,
        base_color=(0.12, 0.11, 0.17, 1.0), shadow_tint=(0.42, 0.38, 0.58),
        spec_color=(0.90, 0.84, 0.98), rim_color=(0.92, 0.68, 1.0),
        roughness=0.30, rim_strength=0.54, normal_strength=0.0,
        outline_weight=0.48, outline_color=(0.05, 0.04, 0.09), mat_group=5,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="silver_blade", shader_type=4, normal_img=pat_norm,
        base_color=(0.82, 0.84, 0.92, 1.0), shadow_tint=(0.50, 0.48, 0.68),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.94, 0.72, 1.0),
        roughness=0.10, metallic=0.95, rim_strength=0.72, normal_strength=0.40,
        outline_weight=0.56, outline_color=(0.10, 0.08, 0.18), mat_group=8,
    ))
    am_alb, am_norm = make_amethyst_blade_texture()
    ch.add_material(e3d.MaterialSpec(
        name="amethyst_blade", shader_type=4, albedo_img=am_alb, normal_img=am_norm,
        shadow_tint=(0.46, 0.30, 0.74), spec_color=(1.0, 0.94, 1.0),
        rim_color=(0.92, 0.62, 1.0), roughness=0.09, metallic=0.90, rim_strength=0.82,
        normal_strength=0.68, outline_weight=0.58, outline_color=(0.18, 0.08, 0.32), mat_group=8,
    ))

    def _shin_torso_mat(ri, ci):
        if ri >= 11:
            return "skin"
        if ri in (8, 9, 10):
            return "skin"  # Bare shoulders & plunging halter neckline (7.jpg!)
        # v8 authentic sculpted high-cut V-hip gothic corset leotard (concept/7.jpg!)
        if ri == 0 and ci in (2, 3, 4, 5, 6, 10, 11, 12, 13, 14):
            return "skin"
        if ri == 1 and ci in (3, 4, 5, 11, 12, 13):
            return "skin"
        return "plum_leotard"

    body_cfg = dict(
        waist_c=0.89, bust_s=1.44, hip_s=1.10,
        grip_both=True,
        torso_mat_fn=_shin_torso_mat,
        arm_mat_fn=lambda side, ri, n_ar, t_mid: "skin" if t_mid < 0.36 else "patent_black",
        hand_mat_fn=lambda side: "patent_black",
        leg_mat_fn=lambda side, y_mid: ("skin" if y_mid > 0.640 else ("stocking_band" if y_mid > 0.602 else "sheer_stocking")),
        foot_mat="patent_black",
        is_platform=False,
        heel_h=0.078,
    )
    for p in mesh_subd.build_unified_anime_body(
        skel, style="shin", subdiv_levels=2,
        disp_maps={"plum_leotard": (leo_disp, 0.0028), "patent_black": (pat_disp, 0.0022)},
        body_cfg=body_cfg,
    ):
        ch.add_part(p)

    for p in build_pixiv_head_v5(skel, "face", "skin", mat_earring="silver_blade", earring_style="drop"):
        ch.add_part(p)
    for p in _build_shin_hair_ponytail(skel):
        ch.add_part(p)

    # High plum halter-neck collar + Glossy Black Leather Cross-Chest Harness + Silver-Buckled Waist Belt (7.jpg!)
    b_nk = skel.name_to_idx["neck"]
    b_ch = skel.name_to_idx["chest"]
    b_pel = skel.name_to_idx["pelvis"]
    b_thl = skel.name_to_idx["thigh_l"]

    chk_v, chk_u, chk_t = e3d.build_lofted_tube([
        (np.array([0.0, 1.376, -0.012], np.float32), 0.039, 0.040, 0.0, 0.0),
        (np.array([0.0, 1.418, -0.012], np.float32), 0.0355, 0.0368, 1.0, 0.0),
    ], n_seg=26)
    cbi, cbw = _single_weights(len(chk_v), b_nk)
    ch.add_part(e3d.MeshPart("halter_collar", chk_v, chk_u, chk_t, "plum_leotard", cbi, cbw))

    # Flush-fitted leather halter harness straps hugging collarbone & outer bust down to waist belt (7.jpg!)
    for side in (-1.0, 1.0):
        st_pts = [
            (side * 0.022, 1.376, 0.036),
            (side * 0.068, 1.314, 0.094),
            (side * 0.108, 1.242, 0.144),
            (side * 0.116, 1.186, 0.132),
            (side * 0.098, 1.095, 0.092),
        ]
        sv, su, st = e3d.build_ribbon_strand(st_pts, [0.0075, 0.0085, 0.0088, 0.0085, 0.0085], normal_dir=(side * 0.35, 0.18, 0.92), n_cross=4)
        sbi, sbw = _single_weights(len(sv), b_ch)
        ch.add_part(e3d.MeshPart(f"chest_harness_{int(side)}", sv, su, st, "patent_black", sbi, sbw))

    # Glossy black leather underbust/waist belt + polished silver buckle (7.jpg!)
    ch.add_part(gk.build_waist_belt(skel, "shin", "assassin_belt", "patent_black", 1.078, 1.116, bone="spine_lower", lift=0.012, roll=0.006))
    bkv, bku, bkt = e3d.build_box((0.0, 1.097, 0.104), (0.034, 0.034, 0.012))
    bkbi, bkbw = _single_weights(len(bkv), skel.name_to_idx["spine_lower"])
    ch.add_part(e3d.MeshPart("belt_silver_buckle", bkv, bku, bkt, "silver_blade", bkbi, bkbw))

    # ASYMMETRIC LEFT-LEG LEATHER GARTER HARNESS STRAP hugging hip & thigh cleanly (7.jpg!)
    gs_pts = [
        (0.096, 1.080, 0.072),
        (0.128, 0.945, 0.092),
        (0.122, 0.810, 0.094),
        (0.114, 0.635, 0.086),
    ]
    gsv, gsu, gst = e3d.build_ribbon_strand(gs_pts, [0.011, 0.012, 0.011, 0.011], normal_dir=(0.45, 0.0, 0.90), n_cross=4)
    gsbi, gsbw = _chain_weights_by_param(gsv[:, 1], [(0.66, b_thl), (0.94, b_pel)])
    ch.add_part(e3d.MeshPart("asym_garter_strap_l", gsv, gsu, gst, "patent_black", gsbi, gsbw))

    # Strapped stiletto ankle harness rings
    for side in (-1.0, 1.0):
        sname = "r" if side < 0 else "l"
        b_ft = skel.name_to_idx[f"foot_{sname}"]
        fx = side * 0.094
        av, au, at = e3d.build_lofted_tube([
            (np.array([fx, 0.118, -0.016], np.float32), 0.036, 0.039, 0.0, 0.0),
            (np.array([fx, 0.136, -0.016], np.float32), 0.036, 0.039, 1.0, 0.0),
        ], n_seg=18)
        abi, abw = _single_weights(len(av), b_ft)
        ch.add_part(e3d.MeshPart(f"ankle_strap_{sname}", av, au, at, "patent_black", abi, abw))

    # TRUE DUAL-WIELD: Twin Silver & Glowing Amethyst Crescent Bell Sickles in BOTH hands!
    for p in _build_crescent_bell_sickle(skel, "sickle_r", "weapon_root", "weapon_tassel", (-0.28, 0.81, 0.05), -1.0):
        ch.add_part(p)
    for p in _build_crescent_bell_sickle(skel, "sickle_l", "hand_l", "hand_l", (0.28, 0.81, 0.05), 1.0):
        ch.add_part(p)

    return ch
