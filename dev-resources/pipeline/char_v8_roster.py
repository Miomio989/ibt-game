"""
Immortal Blades Tournament — Characters v8 Roster Expansion (Unified Catmull-Clark SubD + Garment Kit v2):
  7. Seo Ji-yeon   (서지연) — Crescent Vanguard Halberdier   (concept/characters.zip -> 5.jpg)
  8. Song Ha-eun   (송하은) — Frost-Swan Fan & Jian Duelist  (concept/characters.zip -> 9.jpg)
  9. Kwon Yoo-jin  (권유진) — Venom Mantis Cyber-Assassin    (concept/characters.zip -> 10.jpg)
 10. Lim Do-hee    (임도희) — Crimson Lotus Spear Valkyrie   (concept/characters.zip -> 17.jpg)

Every character shares the watertight Catmull-Clark SubD body topology (v8 smooth shoulders,
sculpted anime hands/fingers, refined calf S-curve), PaintTool SAI template-exact multi-expression faces,
3-tier silky Pixiv hair with dual-side Angel-Ring shader, true asymmetrical attire/weapons, and full
30-bone rig compatibility (zero-slide mocap-v1 + DQS + PBD cloth/hair).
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
    _chain_weights_by_param,
    _compute_ao_gradient,
    _scale_hair_parts_for_head,
    _single_weights,
    build_pixiv_head_v5,
    make_blade_texture,
    make_patent_leather_maps,
    make_sai_hair_texture,
)
from char_v7_roster import _add_face_expressions


# ============================================================================
# SHARED TEXTURE PAINTERS FOR v8 ROSTER

def _hair_lock(
    name: str,
    pts: List[Tuple[float, float, float]],
    widths: List[float],
    mat_name: str,
    skel: e3d.Skeleton,
    head_only: bool = True,
    normal_hint=None,
    sim_role: str = "",
    thickness_ratio: float = 0.12,
    dome_normal_blend: float = 0.88,
    ao_scale: float = 1.0,
) -> e3d.MeshPart:
    if normal_hint is None:
        mx = sum(pt[0] for pt in pts) / len(pts)
        mz = sum(pt[2] for pt in pts) / len(pts)
        normal_hint = (mx * 2.4, 0.20, 1.0 if mz >= -0.02 else -1.0)
    return _build_sai_hair_ribbon(
        skel, name, pts, widths, mat_name,
        thickness_ratio=thickness_ratio,
        normal_hint=normal_hint,
        head_only=head_only,
        sim_role=sim_role,
        dome_normal_blend=dome_normal_blend,
        ao_scale=ao_scale,
    )

# ============================================================================

def make_seo_bodysuit_texture(w=1024, h=1024) -> Tuple[Image.Image, Image.Image, np.ndarray]:
    """Matte obsidian-slate tactical bodysuit with lavender-indigo piping & silver crescent chest crest (5.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = 36 + 10 * np.sin(v * math.pi)
    arr[..., 1] = 38 + 10 * np.sin(v * math.pi)
    arr[..., 2] = 52 + 14 * np.sin(v * math.pi)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(img)
    hf = np.full((h, w), 0.50, np.float32)

    # Sleek indigo-violet anatomical princess seam piping running vertically down front/sides (5.jpg)
    for bx in [0.09, 0.24, 0.76, 0.91]:
        px = int(bx * w)
        draw.line([(px, 0), (px, h)], fill=(104, 102, 162), width=4)
        draw.line([(px + 3, 0), (px + 3, h)], fill=(24, 24, 36), width=2)
        hf[:, max(0, px - 2):min(w, px + 4)] += 0.18

    # Subtle matte tactical weave micro-relief
    hf += 0.03 * np.sin(u * 48.0 * math.pi) * np.sin(v * 48.0 * math.pi)
    return img, e3d.height_to_normal_map(hf, strength=2.2), hf


def make_silver_filigree_armor_texture(w=512, h=512, base_rgb=(178, 186, 204)) -> Tuple[Image.Image, Image.Image]:
    """Brushed silver-steel engraved with lunar gothic scrollwork (Seo Ji-yeon halberd & armor, 5.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    brush = np.sin(u * 90.0) * 0.025 + np.cos(v * 18.0) * 0.04
    arr = np.zeros((h, w, 3), np.float32)
    for c in range(3):
        arr[..., c] = base_rgb[c] * (0.94 + brush)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(img)
    hf = np.full((h, w), 0.50, np.float32)
    # Dark engraved border + curling moon-vine scrolls
    draw.rectangle([10, 10, w - 11, h - 11], outline=(76, 84, 104), width=5)
    for sy in range(64, h - 40, 88):
        for sx in range(64, w - 40, 88):
            draw.arc([sx - 26, sy - 26, sx + 26, sy + 26], 20, 290, fill=(92, 100, 122), width=3)
            draw.ellipse([sx - 7, sy - 7, sx + 7, sy + 7], outline=(232, 238, 250), width=2)
    g = np.asarray(img.convert("L"), np.float32) / 255.0
    hf = 0.5 + (g - 0.68) * 0.65
    return img, e3d.height_to_normal_map(hf, strength=2.6)


def make_song_filigree_bodice_texture(w=1024, h=1024) -> Tuple[Image.Image, Image.Image]:
    """Midnight-navy gothic-oriental tunic with ornate silver-white floral scroll embroidery (Song Ha-eun, 9.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = 28 + 14 * np.sin(v * math.pi)
    arr[..., 1] = 36 + 18 * np.sin(v * math.pi)
    arr[..., 2] = 66 + 26 * np.sin(v * math.pi)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(img)

    # Ornate silver-ice corset lacing & filigree piping
    for bx in [0.0, 0.16, 0.34, 0.50, 0.66, 0.84]:
        px = int(bx * w)
        draw.line([(px, 0), (px, h)], fill=(194, 214, 240), width=4)
        draw.line([(px + 4, 0), (px + 4, h)], fill=(16, 22, 42), width=3)
    # Center corset diamond cross-lacing
    for iy in range(40, h - 40, 44):
        draw.line([(w // 2 - 22, iy), (w // 2 + 22, iy + 32)], fill=(210, 228, 248), width=3)
        draw.line([(w // 2 + 22, iy), (w // 2 - 22, iy + 32)], fill=(210, 228, 248), width=3)
    # Delicate silver floral vine scrollwork & filigree embroidery (9.jpg — no distracting circles!)
    for row_y in range(110, h - 80, 140):
        for col_x in range(85, w, 160):
            draw.line([(col_x, row_y - 36), (col_x + 18, row_y), (col_x, row_y + 36), (col_x - 18, row_y), (col_x, row_y - 36)],
                      fill=(172, 198, 234), width=2)
            draw.arc([col_x - 28, row_y - 16, col_x - 2, row_y + 16], 30, 300, fill=(150, 178, 218), width=2)
            draw.arc([col_x + 2, row_y - 16, col_x + 28, row_y + 16], 240, 150, fill=(150, 178, 218), width=2)
    draw.rectangle([0, h - 38, w, h - 22], fill=(208, 226, 248))
    draw.rectangle([0, h - 14, w, h - 6], fill=(164, 192, 230))
    lum = np.asarray(img.convert("L"), np.float32) / 255.0
    return img, e3d.height_to_normal_map(lum, strength=2.8)


def make_frost_tulle_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """Luminous icy-azure gossamer pleated overskirt fading from frost-white to pale sky-blue (Song Ha-eun, 9.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    # v10: the old tulle was painted at 196..244 RGB (already paper-white before lighting) and clipped to a flat
    # lavender-white sheet. Now: deeper icy-azure body, pleat valleys that drop ~28%, a luminous but NOT clipped
    # frost edge at the hem (v -> 1), and a fine lace-edge scallop line, so every pleat stays readable.
    pleat = 0.5 + 0.5 * np.sin(u * 36.0 * math.pi)
    pleat2 = 0.5 + 0.5 * np.sin(u * 72.0 * math.pi + 1.3)
    depth = 0.72 + 0.28 * pleat                                 # valley -> crest
    hem = np.clip((v - 0.80) / 0.20, 0.0, 1.0)                  # 0..1 over the lowest 20 % (hem band)
    body = np.array([142, 184, 232], np.float32)               # icy azure
    frost = np.array([214, 232, 250], np.float32)              # hem frost (kept < 255)
    arr = body[None, None, :] * (1.0 - 0.55 * hem[..., None]) + frost[None, None, :] * (0.55 * hem[..., None])
    arr = arr * (depth * (0.94 + 0.06 * pleat2))[..., None]
    scallop = np.exp(-(((v - (0.93 + 0.035 * np.abs(np.sin(u * 18.0 * math.pi)))) / 0.014) ** 2))
    arr = arr * (1.0 - 0.18 * scallop[..., None]) + np.array([236, 244, 255], np.float32)[None, None, :] * (0.18 * scallop[..., None])
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    hf = 0.5 + 0.30 * pleat + 0.05 * pleat2
    return img, e3d.height_to_normal_map(hf, strength=2.0)


def make_crane_warfan_texture(w=512, h=256) -> Tuple[Image.Image, Image.Image]:
    """Painted Oriental folding war-fan: ivory rice-paper, sky-blue cloud wash, flying crane & bamboo ribs (9.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    # Warm ivory paper transitioning to delicate cerulean sky & silver wave border
    arr = np.zeros((h, w, 3), np.float32)
    sky = np.clip((0.55 - v) * 2.1, 0.0, 1.0)
    arr[..., 0] = 244 - 66 * sky
    arr[..., 1] = 240 - 34 * sky
    arr[..., 2] = 232 + 12 * sky
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(img)

    # Painted Oriental ink-wash crane spreading wings in center of fan (9.jpg!)
    cx, cy = int(w * 0.52), int(h * 0.44)
    draw.polygon([(cx - 110, cy - 18), (cx - 12, cy - 6), (cx - 56, cy + 28)], fill=(42, 54, 78))
    draw.polygon([(cx + 12, cy - 12), (cx + 115, cy - 28), (cx + 68, cy + 24)], fill=(42, 54, 78))
    draw.ellipse([cx - 34, cy - 14, cx + 32, cy + 16], fill=(248, 248, 252), outline=(44, 54, 78), width=3)
    draw.line([(cx + 28, cy - 4), (cx + 76, cy - 18)], fill=(248, 248, 252), width=7)
    draw.ellipse([cx + 70, cy - 26, cx + 86, cy - 12], fill=(214, 46, 52))  # Red-crowned crane crest!
    draw.line([(cx + 84, cy - 18), (cx + 104, cy - 16)], fill=(54, 48, 42), width=3)

    # Dark wood/bamboo radial ribs & gold rim
    draw.rectangle([0, 0, w, 14], fill=(166, 134, 96))
    for rx in np.linspace(16, w - 16, 13):
        draw.line([(int(rx), 12), (int(rx), h)], fill=(122, 92, 66), width=3)
    hf = 0.5 + 0.35 * np.sin(u * 26.0 * math.pi)
    return img, e3d.height_to_normal_map(hf, strength=2.4)


def make_venom_bodysuit_texture(w=1024, h=1024) -> Tuple[Image.Image, Image.Image, np.ndarray]:
    """Matte obsidian cyber-gothic tactical bodysuit with glowing acid-lime circuit seams (Kwon Yoo-jin, 10.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = 24 + 8 * np.sin(v * math.pi)
    arr[..., 1] = 28 + 10 * np.sin(v * math.pi)
    arr[..., 2] = 28 + 8 * np.sin(v * math.pi)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(img)
    hf = np.full((h, w), 0.50, np.float32)

    # Crisp neon-lime cyber-circuit V-lines, waist belt bands & hip contours (10.jpg!)
    lime = (144, 246, 58)
    lime_dim = (68, 138, 34)
    for bx in [0.14, 0.34, 0.66, 0.86]:
        px = int(bx * w)
        draw.line([(px, 0), (px, h)], fill=lime, width=5)
        draw.line([(px - 4, 0), (px - 4, h)], fill=lime_dim, width=2)
        hf[:, max(0, px - 3):min(w, px + 4)] += 0.24
    for by in [0.28, 0.52, 0.72, 0.88]:
        py = int(by * h)
        draw.line([(0, py), (w, py)], fill=lime, width=5)
        hf[max(0, py - 3):min(h, py + 4), :] += 0.24
    # Center front zipper & emerald diamond node
    draw.line([(w // 2, 0), (w // 2, h)], fill=(78, 174, 48), width=4)
    draw.polygon([(w // 2, h // 2 - 28), (w // 2 + 24, h // 2), (w // 2, h // 2 + 28), (w // 2 - 24, h // 2)],
                 outline=lime, width=4)
    return img, e3d.height_to_normal_map(hf, strength=2.6), hf


def make_venom_blade_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """Obsidian mantis tonfa-blade etched with glowing neon-lime venom rune circuits (10.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    arr = np.zeros((h, w, 3), np.float32)
    edge = np.clip((u - 0.68) / 0.32, 0.0, 1.0)
    arr[..., 0] = 34 + 128 * edge
    arr[..., 1] = 42 + 206 * edge
    arr[..., 2] = 36 + 34 * edge
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(img)
    for y0 in range(44, h - 44, 62):
        draw.line([(48, y0), (190, y0 + 24), (290, y0 - 8)], fill=(154, 250, 62), width=5)
        draw.ellipse([180, y0 + 14, 200, y0 + 34], fill=(210, 255, 130))
    g = np.asarray(img.convert("L"), np.float32) / 255.0
    return img, e3d.height_to_normal_map(g, strength=3.0)


def make_crimson_valkyrie_suit_texture(w=1024, h=1024) -> Tuple[Image.Image, Image.Image, np.ndarray]:
    """Deep blood-crimson gothic valkyrie halter bodysuit with dark-wine princess seams (Lim Do-hee, 17.jpg)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    seams = np.exp(-(((np.sin(u * 6.0 * math.pi)) / 0.09) ** 2))
    sheen = np.sin(v * math.pi) * 0.14
    arr = np.zeros((h, w, 3), np.float32)
    arr[..., 0] = 166 + 26 * sheen - 48 * seams
    arr[..., 1] = 28 + 8 * sheen - 12 * seams
    arr[..., 2] = 38 + 10 * sheen - 14 * seams
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    hf = (0.5 + 0.20 * seams + 0.04 * np.sin(u * 28.0 * math.pi)).astype(np.float32)
    return img, e3d.height_to_normal_map(hf, strength=2.2), hf


# ============================================================================
# CHARACTER 7: SEO JI-YEON (서지연) — Crescent Vanguard Halberdier (5.jpg)
# ============================================================================

def _build_seo_hair_and_crescent(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Warm chestnut straight hime-bangs, sleek cheek locks, sweeping side-visible high ponytail & silver Crescent Moon clip (5.jpg)."""
    parts = _build_sculpted_hair_crown(skel, "hair_chestnut", part_x=0.0)
    b_hd = skel.name_to_idx["head"]

    # Seamless crown-sealed glossy straight forehead bangs (exact 5.jpg!)
    bang_specs = [
        (-0.072, -0.084, -0.082, 1.536, 0.086, 0.022, 0.012),
        (-0.050, -0.060, -0.058, 1.540, 0.098, 0.023, 0.014),
        (-0.027, -0.034, -0.032, 1.541, 0.104, 0.024, 0.015),
        (-0.005, -0.006, -0.005, 1.541, 0.106, 0.025, 0.015),
        ( 0.018,  0.022,  0.022, 1.541, 0.105, 0.024, 0.015),
        ( 0.042,  0.050,  0.050, 1.540, 0.099, 0.023, 0.014),
        ( 0.066,  0.078,  0.078, 1.536, 0.088, 0.022, 0.012),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.28, 1.694, 0.012), (xc * 0.78, 1.656, zm - 0.018), (xm, 1.598, zm), (xt, yt, zm - 0.004)]
        parts.append(_hair_lock(f"seo_bang_{i}", pts, [wb * 0.85, wb * 1.08, wb * 1.00, tw],
                                "hair_chestnut", skel, head_only=True, sim_role="hair_bang"))

    # Sleek chin-to-clavicle hime sidelocks
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        pts = [
            (side * 0.068, 1.658, 0.018),
            (side * 0.098, 1.578, 0.048),
            (side * 0.102, 1.482, 0.052),
            (side * 0.090, 1.385, 0.044),
        ]
        parts.append(_hair_lock(f"seo_side_{sn}", pts, [0.022, 0.026, 0.021, 0.007],
                                "hair_chestnut", skel, head_only=False, sim_role="hair_side"))

    # v9 Lush sweeping high ponytail with brush-painted finely tapered tips & layered inner volume (5.jpg!)
    tail_specs = [
        (-0.02, 0.01, 0.056, 0.046, 1.015, -0.20, -0.15),
        (-0.05, 0.02, 0.052, 0.042, 1.055, -0.19, -0.21),
        (-0.09, 0.01, 0.046, 0.036, 1.105, -0.17, -0.27),
        (-0.13, 0.00, 0.038, 0.028, 1.165, -0.15, -0.32),
        ( 0.03, 0.01, 0.050, 0.038, 1.045, -0.22, -0.07),
        ( 0.08, 0.00, 0.042, 0.032, 1.115, -0.20,  0.01),
        (-0.04,-0.01, 0.048, 0.038, 1.080, -0.23, -0.12),
    ]
    for ti, (xo, yo, w1, w2, yend, zend, xend) in enumerate(tail_specs):
        pts = [
            (xo * 0.25 - 0.015, 1.682 + yo, -0.072),
            (xo * 0.70 - 0.045, 1.708 + yo, -0.132),
            (xend * 0.62,       1.552 + yo, zend * 0.78),
            (xend * 0.92,       1.320 + yo, zend),
            (xend * 1.06,       0.5 * (1.320 + yend), zend * 0.92),
            (xend * 1.12,       yend,       zend * 0.82),
        ]
        parts.append(_hair_lock(f"seo_ponytail_{ti}", pts, [0.022, w1, w2, w2 * 0.76, w2 * 0.42, 0.0038],
                                "hair_chestnut", skel, head_only=False, sim_role="hair_back"))

    # v10: gilded hair-tie knot wrapping the ponytail root (the root was a crumpled crease of 5 ribbons converging)
    tv_, tu_, tt_ = e3d.build_uv_sphere((-0.046, 1.698, -0.118), 0.038, 0.022, 0.036, n_u=20, n_v=12)
    tbi_, tbw_ = _single_weights(len(tv_), b_hd)
    parts.append(e3d.MeshPart("seo_ponytail_tie", tv_, tu_, tt_, "lunar_gold", tbi_, tbw_))

    # Prominent sculpted Silver Crescent Moon hair clip embracing the high ponytail crown (5.jpg!)
    c_pts = []
    for k in range(13):
        a = math.radians(-118.0 + 236.0 * (k / 12.0))
        r = 0.052
        c_pts.append((-0.038 + math.sin(a) * r * 0.78, 1.702 + math.cos(a) * r, -0.056 + math.sin(a) * r * 0.35))
    c_w = [0.005 + 0.020 * math.sin(math.pi * (k / 12.0)) for k in range(13)]
    cv, cu, ct = e3d.build_ribbon_strand(c_pts, c_w, normal_dir=(0.0, 0.2, 1.0), n_cross=6)
    cbi, cbw = _single_weights(len(cv), b_hd)
    parts.append(e3d.MeshPart("seo_moon_clip", cv, cu, ct, "lunar_silver", cbi, cbw))

    return parts

def make_lunar_blade_texture(w=512, h=512) -> Tuple[Image.Image, Image.Image]:
    """v9 polished mirror-steel crescent blade (Seo Ji-yeon halberd). UV: u = along the arc, v = radial (inner->outer).
    The old tiled scroll texture was a high-frequency dither that read as lavender noise in-game; this is a clean
    hand-painted blade face: bright bevel planes on both rims, a recessed fuller with an engraved crescent-chain
    inlay (low-frequency, survives minification), cool-steel -> warm-silver gradient and a thin dark rim line."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / (w - 1), yy / (h - 1)
    sym = 1.0 - np.abs(v - 0.5) * 2.0                     # 0 at both rims, 1 at the centre line
    bevel = np.clip((0.20 - (1.0 - sym)) / 0.20, 0.0, 1.0) * 0 + np.clip((sym - 0.0) / 0.22, 0.0, 1.0)
    bevel = 1.0 - bevel                                   # 1 on the rim bevel, 0 on the face
    steel_face = np.array([150, 160, 184], np.float32)
    steel_edge = np.array([226, 232, 244], np.float32)
    grad = 0.88 + 0.12 * np.sin(u * math.pi)
    col = steel_face[None, None, :] * grad[..., None] * (1.0 - bevel[..., None]) + steel_edge[None, None, :] * bevel[..., None]
    fuller = np.exp(-(((v - 0.5) / 0.10) ** 2))
    col = col * (1.0 - 0.30 * fuller[..., None])
    # engraved crescent-chain inlay: a row of small moons along the fuller centre
    cell = (u * 7.0) % 1.0
    moon_o = np.exp(-((((cell - 0.5) ** 2 + ((v - 0.5) * 2.2) ** 2) ** 0.5 - 0.30) / 0.055) ** 2)
    moon_i = np.exp(-((((cell - 0.60) ** 2 + ((v - 0.5) * 2.2) ** 2) ** 0.5 - 0.26) / 0.055) ** 2)
    moon = np.clip(moon_o - 0.9 * moon_i, 0.0, 1.0) * (cell < 0.82)
    gold = np.array([214, 176, 96], np.float32)
    col = col * (1.0 - 0.55 * moon[..., None]) + gold[None, None, :] * (0.55 * moon[..., None])
    rim_line = np.exp(-((sym - 0.015) / 0.012) ** 2)
    col = col * (1.0 - 0.55 * rim_line[..., None])
    img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB").filter(ImageFilter.GaussianBlur(0.8))
    hf = 0.5 + 0.20 * (1.0 - bevel) * 0 - 0.22 * bevel + 0.07 * fuller - 0.06 * moon
    hf = np.clip(hf + 0.22 * (bevel * (v > 0.5)) * 0, 0, 1).astype(np.float32)
    return img, e3d.height_to_normal_map(hf, strength=1.3)


def _build_crescent_moon_halberd(wx: float, wy: float, wz: float, skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Wol-wolgeuk: Massive double-headed Silver Crescent Moon Great-Halberd (5.jpg)."""
    b_wr = skel.name_to_idx["weapon_root"]
    parts: List[e3d.MeshPart] = []

    # Forged dark-steel battle pole extending vertically in weapon_root bind space
    shaft_pts = [
        (np.array([wx, wy - 0.62, wz], np.float32), 0.014, 0.014, 0.0, 0.0),
        (np.array([wx, wy - 0.12, wz], np.float32), 0.017, 0.017, 0.3, 0.0),
        (np.array([wx, wy + 0.35, wz], np.float32), 0.018, 0.018, 0.6, 0.0),
        (np.array([wx, wy + 0.94, wz], np.float32), 0.019, 0.019, 1.0, 0.0),
    ]
    sv, su, st = e3d.build_lofted_tube(shaft_pts, n_seg=14)
    sbi, sbw = _single_weights(len(sv), b_wr)
    parts.append(e3d.MeshPart("halberd_shaft", sv, su, st, "dark_steel", sbi, sbw))

    # Decorative ringed grip collars + flared pommel spike
    for cy_o, cr in [(-0.63, 0.028), (-0.56, 0.024), (0.64, 0.026), (0.78, 0.032)]:
        cv, cu, ct = e3d.build_uv_sphere((wx, wy + cy_o, wz), cr, cr * 0.72, cr, n_u=14, n_v=8)
        cbi, cbw = _single_weights(len(cv), b_wr)
        parts.append(e3d.MeshPart(f"halberd_collar_{int(cy_o*100)}", cv, cu, ct, "lunar_silver", cbi, cbw))

    # Central spear-point finial above axe head
    sp_pts = [
        (np.array([wx, wy + 0.92, wz], np.float32), 0.028, 0.012, 0.0, 0.0),
        (np.array([wx, wy + 1.04, wz], np.float32), 0.036, 0.010, 0.4, 0.0),
        (np.array([wx, wy + 1.24, wz], np.float32), 0.002, 0.002, 1.0, 0.0),
    ]
    spv, spu, spt = e3d.build_lofted_tube(sp_pts, n_seg=8)
    spbi, spbw = _single_weights(len(spv), b_wr)
    parts.append(e3d.MeshPart("halberd_finial", spv, spu, spt, "lunar_blade", spbi, spbw))

    # v9 gilded wing-root crossbar + central lotus knuckle (reference: gold-banded mirror-steel halberd)
    xb_v, xb_u, xb_t = e3d.build_lofted_tube([
        (np.array([wx - 0.085, wy + 0.79, wz], np.float32), 0.010, 0.016, 0.0, 0.0),
        (np.array([wx, wy + 0.79, wz], np.float32), 0.016, 0.022, 0.5, 0.0),
        (np.array([wx + 0.085, wy + 0.79, wz], np.float32), 0.010, 0.016, 1.0, 0.0),
    ], n_seg=10)
    xb_bi, xb_bw = _single_weights(len(xb_v), b_wr)
    parts.append(e3d.MeshPart("halberd_crossbar", xb_v, xb_u, xb_t, "lunar_gold", xb_bi, xb_bw))
    for gy_, gr_ in [(0.79, 0.030), (0.43, 0.024), (-0.12, 0.024)]:
        gv_, gu_, gt_ = e3d.build_lofted_tube([
            (np.array([wx, wy + gy_ - 0.022, wz], np.float32), gr_ * 0.9, gr_ * 0.9, 0.0, 0.0),
            (np.array([wx, wy + gy_, wz], np.float32), gr_, gr_, 0.5, 0.0),
            (np.array([wx, wy + gy_ + 0.022, wz], np.float32), gr_ * 0.9, gr_ * 0.9, 1.0, 0.0),
        ], n_seg=14)
        gbi_, gbw_ = _single_weights(len(gv_), b_wr)
        parts.append(e3d.MeshPart(f"halberd_gold_band_{int(gy_*100)}", gv_, gu_, gt_, "lunar_gold", gbi_, gbw_))

    # Double-winged sculpted Crescent Battle-Axe heads (left & right symmetrical wide moons, 5.jpg!)
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        # Primary huge crescent axe wing + inner bevel ridge
        n_u, n_v = 20, 7
        gp = np.zeros((n_u, n_v, 3), np.float32)
        guv = np.zeros((n_u, n_v, 2), np.float32)
        for iu in range(n_u):
            t = iu / float(n_u - 1)
            ang = math.radians(-78.0 + 156.0 * t)
            ca, sa = math.cos(ang), math.sin(ang)
            # Sweeping crescent horn profile (sharp upper/lower hooks, deep sweeping outer edge!)
            r_in = 0.060 + 0.095 * (abs(t - 0.5) * 2.0) ** 1.35
            r_out = 0.255 + 0.055 * (abs(t - 0.5) * 2.0) ** 1.85
            # Slight cusp dip at outer center horn
            r_out += 0.024 * math.exp(-(((t - 0.5) / 0.14) ** 2))
            for iv in range(n_v):
                tv = iv / float(n_v - 1)
                rad = r_in * (1.0 - tv) + r_out * tv
                # Diamond cross-section thickness: thick metallic spine at mid, razor edge at outer rim!
                thk = 0.015 * math.sin(math.pi * (tv ** 0.72)) * (0.45 + 0.55 * math.sin(math.pi * t))
                z_off = thk if iv <= n_v // 2 else -thk
                # Build outer + inner smooth crescent shell
                px = wx + side * (rad * ca)
                py = wy + 0.79 + rad * sa * 1.12
                pz = wz + (0.014 * (1.0 - tv) * math.sin(math.pi * t)) * (1.0 if iv % 2 == 0 else -1.0)
                gp[iu, iv] = [px, py, wz + z_off]
                guv[iu, iv] = [t, tv]
        # Clean two-sided thick crescent blade (front + back surfaces welded cleanly)
        gp_f = np.zeros((n_u, n_v, 3), np.float32)
        gp_b = np.zeros((n_u, n_v, 3), np.float32)
        for iu in range(n_u):
            t = iu / float(n_u - 1)
            ang = math.radians(-76.0 + 152.0 * t)
            ca, sa = math.cos(ang), math.sin(ang)
            # v9: open CRESCENT (was a filled lens disc): deep inner notch, thin sweeping horn tips, fat mid-belly
            e_ = abs(t - 0.5) * 2.0
            r_in = 0.024 + 0.233 * e_ ** 1.55   # v10: root reaches the shaft collar (wings used to float ~4 cm off the pole)
            r_out = 0.250 + 0.062 * e_ ** 1.70 + 0.026 * math.exp(-(((t - 0.5) / 0.13) ** 2))
            for iv in range(n_v):
                tv = iv / float(n_v - 1)
                rad = r_in * (1.0 - tv) + r_out * tv
                thk = 0.014 * math.sin(math.pi * (tv ** 0.75)) * (0.35 + 0.65 * math.sin(math.pi * t))
                px = wx + side * (rad * ca)
                py = wy + 0.79 + rad * sa * 1.16
                gp_f[iu, iv] = [px, py, wz + thk]
                gp_b[iu, iv] = [px, py, wz - thk]
        vf, uf, tf = _build_grid_mesh(gp_f, guv, cap_bottom=False, cap_top=False)
        vb, ub, tb = _build_grid_mesh(gp_b, guv, cap_bottom=False, cap_top=False)
        tb = tb[:, ::-1]
        v_all = np.vstack([vf, vb])
        u_all = np.vstack([uf, ub])
        t_all = np.vstack([tf, tb + len(vf)])
        bbi, bbw = _single_weights(len(v_all), b_wr)
        parts.append(e3d.MeshPart(f"halberd_wing_{sn}", v_all, u_all, t_all, "lunar_blade", bbi, bbw))

    return parts


def build_seo_jiyeon() -> e3d.RiggedCharacter3D:
    """Character 7: Seo Ji-yeon (서지연) — Crescent Vanguard Halberdier (concept/5.jpg)."""
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("seo_jiyeon", "Seo Ji-yeon", skel)
    skin_rgb = (252, 232, 222)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(22, 46, 118), iris_main=(68, 124, 228), iris_glow=(178, 214, 255),
        brow_rgb=(116, 72, 48), lip_rgb=(216, 120, 126), lash_rgb=(42, 28, 26),
        blush_rgb=(248, 146, 152), rim_color=(0.76, 0.88, 1.0), eye_style="seolrin",
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.89, 0.76, 0.80), spec_color=(1.0, 0.96, 0.94),
        rim_color=(0.78, 0.90, 1.0), roughness=0.44, rim_strength=0.30,
        normal_strength=0.0, outline_weight=0.40, outline_color=(0.34, 0.18, 0.24), mat_group=1,
    ))
    hair_alb, hair_norm, _ = make_sai_hair_texture((156, 102, 68), (232, 184, 140), (88, 52, 34), tip_rgb=(196, 134, 92), seed=51)
    ch.add_material(e3d.MaterialSpec(
        name="hair_chestnut", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm,
        shadow_tint=(0.78, 0.52, 0.52), spec_color=(1.0, 0.92, 0.82),
        rim_color=(0.82, 0.90, 1.0), roughness=0.22, rim_strength=0.58,
        normal_strength=0.52, outline_weight=0.42, outline_color=(0.24, 0.14, 0.10), mat_group=2,
    ))
    suit_alb, suit_norm, suit_disp = make_seo_bodysuit_texture()
    ch.add_material(e3d.MaterialSpec(
        name="obsidian_bodysuit", shader_type=2, albedo_img=suit_alb, normal_img=suit_norm,
        shadow_tint=(0.44, 0.44, 0.62), spec_color=(0.86, 0.90, 1.0),
        rim_color=(0.74, 0.86, 1.0), roughness=0.34, rim_strength=0.56,
        normal_strength=0.46, outline_weight=0.52, outline_color=(0.06, 0.06, 0.12), mat_group=3,
    ))
    pat_norm, pat_disp = make_patent_leather_maps()
    ch.add_material(e3d.MaterialSpec(
        name="patent_boots", shader_type=3, normal_img=pat_norm,
        base_color=(0.10, 0.11, 0.16, 1.0), shadow_tint=(0.38, 0.40, 0.58),
        spec_color=(0.94, 0.96, 1.0), rim_color=(0.76, 0.88, 1.0),
        roughness=0.10, rim_strength=0.80, normal_strength=0.44,
        outline_weight=0.54, outline_color=(0.04, 0.04, 0.08), mat_group=6,
    ))
    arm_alb, arm_norm = make_silver_filigree_armor_texture(512, 512, (186, 194, 212))
    ch.add_material(e3d.MaterialSpec(
        name="lunar_silver", shader_type=4, albedo_img=arm_alb, normal_img=arm_norm,
        shadow_tint=(0.48, 0.52, 0.68), spec_color=(1.0, 1.0, 1.0),
        rim_color=(0.82, 0.92, 1.0), roughness=0.12, metallic=0.94, rim_strength=0.76,
        normal_strength=0.54, outline_weight=0.54, outline_color=(0.10, 0.12, 0.20), mat_group=7,
    ))
    bl_alb, bl_norm = make_lunar_blade_texture(512, 512)
    ch.add_material(e3d.MaterialSpec(
        name="lunar_blade", shader_type=4, albedo_img=bl_alb, normal_img=bl_norm,
        shadow_tint=(0.46, 0.52, 0.72), spec_color=(1.0, 1.0, 1.0),
        rim_color=(0.84, 0.94, 1.0), roughness=0.08, metallic=0.96, rim_strength=0.82,
        normal_strength=0.60, outline_weight=0.58, outline_color=(0.08, 0.10, 0.18), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="lunar_gold", shader_type=4,
        base_color=(0.80, 0.62, 0.28, 1.0), shadow_tint=(0.50, 0.32, 0.26),
        spec_color=(1.0, 0.92, 0.70), rim_color=(1.0, 0.78, 0.52), roughness=0.22, metallic=0.85,
        rim_strength=0.60, normal_strength=0.0, outline_weight=0.50, outline_color=(0.24, 0.14, 0.06), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="dark_steel", shader_type=4, normal_img=pat_norm,
        base_color=(0.30, 0.33, 0.42, 1.0), shadow_tint=(0.24, 0.26, 0.38),
        spec_color=(0.92, 0.96, 1.0), rim_color=(0.76, 0.88, 1.0),
        roughness=0.18, metallic=0.88, rim_strength=0.62, normal_strength=0.32,
        outline_weight=0.52, outline_color=(0.06, 0.06, 0.12), mat_group=7,
    ))

    body_cfg = dict(
        waist_c=0.88, bust_s=1.34, hip_s=1.08,
        torso_mat_fn=lambda ri, ci: "skin" if ri >= 12 else "obsidian_bodysuit",
        arm_mat_fn=lambda side, ri, n_ar, t_mid: "obsidian_bodysuit",
        hand_mat_fn=lambda side: "obsidian_bodysuit",
        leg_mat_fn=lambda side, y_mid: "obsidian_bodysuit" if y_mid > 0.655 else "patent_boots",
        thigh_bulge=True,
        foot_mat="patent_boots",
        is_platform=False,
        heel_h=0.076,
    )
    for p in mesh_subd.build_unified_anime_body(
        skel, style="seo", subdiv_levels=2,
        disp_maps={"obsidian_bodysuit": (suit_disp, 0.0020), "patent_boots": (pat_disp, 0.0020)},
        body_cfg=body_cfg,
    ):
        ch.add_part(p)

    for p in build_pixiv_head_v5(skel, "face", "skin"):
        ch.add_part(p)
    for p in _scale_hair_parts_for_head(_build_seo_hair_and_crescent(skel)):
        ch.add_part(p)

    # Signature glowing Silver Crescent Moon crest centered on chest (5.jpg!)
    b_ch = skel.name_to_idx["chest"]
    b_ua_r = skel.name_to_idx["upper_arm_r"]
    b_sh_r = skel.name_to_idx["shoulder_r"]
    b_fa_l = skel.name_to_idx["forearm_l"]
    b_th_l = skel.name_to_idx["thigh_l"]

    cm_pts = []
    for k in range(11):
        a = math.radians(-110.0 + 220.0 * (k / 10.0))
        cm_pts.append((math.sin(a) * 0.025, 1.318 + math.cos(a) * 0.024, 0.088 + math.cos(a) * 0.006))
    cm_w = [0.003 + 0.009 * math.sin(math.pi * (k / 10.0)) for k in range(11)]
    cmv, cmu, cmt = e3d.build_ribbon_strand(cm_pts, cm_w, normal_dir=(0, 0, 1), n_cross=5)
    cmbi, cmbw = _single_weights(len(cmv), b_ch)
    ch.add_part(e3d.MeshPart("chest_crescent", cmv, cmu, cmt, "lunar_silver", cmbi, cmbw))

    # ASYMMETRIC ARMOR 1: Sculpted layered silver Pauldron on RIGHT shoulder (5.jpg!)
    p_sh_r = np.array(skel.bones[b_ua_r].head, np.float32)
    p_el_r = np.array(skel.bones[skel.name_to_idx["forearm_r"]].head, np.float32)
    for tier, (t0, t1, rad_m, z_s) in enumerate([(0.00, 0.34, 0.064, 1.08), (0.22, 0.50, 0.056, 1.02)]):
        pa_pts = [
            (p_sh_r * (1.0 - t0) + p_el_r * t0 + np.array([0.012, 0.016, 0.0], np.float32), rad_m * 0.72, rad_m * 0.85, 0.0, 0.0),
            (p_sh_r * (1.0 - 0.5*(t0+t1)) + p_el_r * (0.5*(t0+t1)) + np.array([0.002, 0.012, 0.0], np.float32), rad_m, rad_m * z_s, 0.5, 0.0),
            (p_sh_r * (1.0 - t1) + p_el_r * t1 + np.array([-0.004, 0.004, 0.0], np.float32), rad_m * 0.84, rad_m * 0.90, 1.0, 0.0),
        ]
        pv, pu, pt = e3d.build_lofted_tube(pa_pts, n_seg=22)
        pbi, pbw = _chain_weights_by_param(np.clip(pu[:, 1], 0.0, 1.0), [(0.0, b_sh_r), (0.35, b_ua_r), (1.0, b_ua_r)])
        ch.add_part(e3d.MeshPart(f"seo_pauldron_r_{tier}", pv, pu, pt, "lunar_silver", pbi, pbw))

    # ASYMMETRIC ARMOR 2: Sculpted silver Vambrace Gauntlet on LEFT forearm (5.jpg!)
    p_el_l = np.array(skel.bones[b_fa_l].head, np.float32)
    p_wr_l = np.array(skel.bones[skel.name_to_idx["hand_l"]].head, np.float32)
    vb_pts = [
        (p_el_l * 0.94 + p_wr_l * 0.06, 0.044, 0.046, 0.0, 0.0),
        (p_el_l * 0.50 + p_wr_l * 0.50, 0.039, 0.040, 0.5, 0.0),
        (p_el_l * 0.04 + p_wr_l * 0.96, 0.031, 0.032, 1.0, 0.0),
    ]
    vv, vu, vt = e3d.build_lofted_tube(vb_pts, n_seg=20)
    vbi, vbw = _single_weights(len(vv), b_fa_l)
    ch.add_part(e3d.MeshPart("seo_vambrace_l", vv, vu, vt, "lunar_silver", vbi, vbw))

    # ASYMMETRIC ARMOR 3: Riveted silver Hip/Thigh Armor Shield on LEFT outer thigh (5.jpg!)
    n_ru, n_rv = 12, 14
    gp_t = np.zeros((n_ru, n_rv, 3), np.float32)
    guv_t = np.zeros((n_ru, n_rv, 2), np.float32)
    for ir in range(n_ru):
        ty = ir / float(n_ru - 1)
        y = 0.875 - ty * 0.225
        # Pointed gothic tasset silhouette tapering smoothly to lower thigh apex
        half_ang = math.radians(52.0 * (1.0 - 0.58 * (ty ** 1.35)))
        rx_b = 0.095 - 0.015 * ty
        rz_b = 0.098 - 0.016 * ty
        for ic in range(n_rv):
            tc = ic / float(n_rv - 1)
            ang = -half_ang + 2.0 * half_ang * tc
            px = 0.092 + math.cos(ang) * rx_b + 0.014 * (1.0 - abs(tc - 0.5) * 1.4)
            pz = -0.002 + math.sin(ang) * rz_b
            gp_t[ir, ic] = [px, y, pz]
            guv_t[ir, ic] = [tc, ty]
    tv, tu, tt = _build_grid_mesh(gp_t, guv_t, cap_bottom=False, cap_top=False)
    tbi, tbw = _chain_weights_by_param(np.clip(tu[:, 1], 0.0, 1.0), [(0.0, skel.name_to_idx["pelvis"]), (0.35, b_th_l), (1.0, b_th_l)])
    ch.add_part(e3d.MeshPart("seo_thigh_plate_l", tv, tu, tt, "lunar_silver", tbi, tbw))

    # Massive Crescent Moon Great-Halberd!
    for p in _build_crescent_moon_halberd(-0.28, 0.81, 0.05, skel):
        ch.add_part(p)

    return ch


# ============================================================================
# CHARACTER 8: SONG HA-EUN (송하은) — Frost-Swan Fan & Jian Duelist (9.jpg)
# ============================================================================

def _build_song_hair(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Deep midnight-indigo sleek wavy chin-length bob, crown-sealed side-swept bangs & mini braid (9.jpg)."""
    parts = _build_sculpted_hair_crown(skel, "hair_indigo", part_x=-0.012)
    b_hd = skel.name_to_idx["head"]

    # Crown-sealed wispy side-swept anime bangs (zero forehead gap!)
    bang_specs = [
        (-0.072, -0.082, -0.084, 1.530, 0.086, 0.022, 0.008),
        (-0.048, -0.058, -0.060, 1.536, 0.098, 0.024, 0.009),
        (-0.024, -0.030, -0.036, 1.544, 0.104, 0.023, 0.008),
        ( 0.004,  0.008,  0.002, 1.538, 0.106, 0.024, 0.008),
        ( 0.032,  0.040,  0.044, 1.534, 0.101, 0.024, 0.009),
        ( 0.062,  0.074,  0.078, 1.528, 0.088, 0.022, 0.008),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.25, 1.694, 0.012), (xc * 0.78, 1.656, zm - 0.018), (xm, 1.596, zm), (xt, yt, zm - 0.005)]
        parts.append(_hair_lock(f"song_bang_{i}", pts, [wb * 0.85, wb * 1.06, wb * 0.94, tw],
                                "hair_indigo", skel, head_only=True, sim_role="hair_bang"))

    # v10 bob rebuild. Old locks started at r=0.058 m INSIDE the cranial dome (r~0.12 m) so only their tips poked out
    # below the dome rim ("helmet + curtains" look, bare nape slits in the back view, tapered 1 cm tips). Now 18
    # overlapping locks start OUTSIDE the dome, flare to a soft bob volume and end in blunt, slightly staggered cuts.
    n_bob = 18
    for i in range(n_bob):
        u = i / float(n_bob - 1)
        ang = math.radians(-108.0 + 216.0 * u)
        sx = math.sin(ang)
        cz = -math.cos(ang)
        lay = 1.0 + 0.026 * (i % 3)                         # 3 interleaved shells -> no coplanar z-fighting
        end_y = 1.426 - 0.010 * math.sin(i * 1.9) - 0.010 * abs(sx)      # staggered, slightly shorter at the sides
        pts = [
            (sx * 0.050 * lay, 1.693, cz * 0.050 * lay),    # converge on the crown apex -> smooth cap, no spiky rim
            (sx * 0.107 * lay, 1.640, cz * 0.109 * lay),
            (sx * 0.124 * lay, 1.545, cz * 0.127 * lay),
            (sx * 0.110 * lay, end_y, cz * 0.113 * lay),
        ]
        parts.append(_hair_lock(f"song_bob_{i}", pts, [0.031, 0.043, 0.042, 0.032],
                                "hair_indigo", skel, head_only=True, sim_role="hair_back"))

    # Signature delicate side-braid + silver pearl bead on right cheek (9.jpg!)
    br_pts = [(-0.084, 1.592, 0.044), (-0.098, 1.524, 0.052), (-0.096, 1.454, 0.048), (-0.086, 1.396, 0.044)]
    parts.append(_hair_lock("song_braid_r", br_pts, [0.010, 0.011, 0.010, 0.005], "hair_indigo", skel, head_only=True))
    bv, bu, bt = e3d.build_uv_sphere((-0.090, 1.418, 0.046), 0.009, 0.009, 0.009, n_u=12, n_v=8)
    bbi, bbw = _single_weights(len(bv), b_hd)
    parts.append(e3d.MeshPart("song_braid_bead", bv, bu, bt, "frost_silver", bbi, bbw))
    return parts

def _build_song_jian_and_fan(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Asymmetric Dual Weapons: Right-hand Oriental Jian Sword w/ tassel (`weapon_root`) + Left-hand Painted War-Fan (`hand_l`) (9.jpg!)."""
    parts: List[e3d.MeshPart] = []
    b_wr = skel.name_to_idx["weapon_root"]
    b_wt = skel.name_to_idx["weapon_tassel"]
    b_hl = skel.name_to_idx["hand_l"]
    wx, wy, wz = -0.28, 0.81, 0.05

    # --- RIGHT HAND: Slender Cheong-geom Oriental Jian Straight Sword ---
    # Wrapped hilt + curved ornate pommel ring
    h_pts = [
        (np.array([wx, wy - 0.16, wz], np.float32), 0.011, 0.013, 0.0, 0.0),
        (np.array([wx, wy + 0.06, wz], np.float32), 0.012, 0.014, 1.0, 0.0),
    ]
    hv, hu, ht = e3d.build_lofted_tube(h_pts, n_seg=12)
    hbi, hbw = _single_weights(len(hv), b_wr)
    parts.append(e3d.MeshPart("jian_hilt", hv, hu, ht, "antique_bronze", hbi, hbw))

    # Winged lotus bronze-gold Jian crossguard
    g_pts = [
        (np.array([wx - 0.068, wy + 0.072, wz], np.float32), 0.007, 0.012, 0.0, 0.0),
        (np.array([wx,         wy + 0.056, wz], np.float32), 0.022, 0.018, 0.5, 0.0),
        (np.array([wx + 0.068, wy + 0.072, wz], np.float32), 0.007, 0.012, 1.0, 0.0),
    ]
    gv, gu, gt = e3d.build_lofted_tube(g_pts, n_seg=10)
    gbi, gbw = _single_weights(len(gv), b_wr)
    parts.append(e3d.MeshPart("jian_guard", gv, gu, gt, "antique_bronze", gbi, gbw))

    # Diamond-profile mirror-steel double-edged straight Jian blade (86 cm)
    b_pts = [
        (np.array([wx, wy + 0.065, wz], np.float32), 0.022, 0.006, 0.0, 0.0),
        (np.array([wx, wy + 0.520, wz], np.float32), 0.018, 0.005, 0.55, 0.0),
        (np.array([wx, wy + 0.840, wz], np.float32), 0.012, 0.004, 0.90, 0.0),
        (np.array([wx, wy + 0.935, wz], np.float32), 0.001, 0.001, 1.0, 0.0),
    ]
    bv, bu, bt = e3d.build_lofted_tube(b_pts, n_seg=6)
    bbi, bbw = _single_weights(len(bv), b_wr)
    parts.append(e3d.MeshPart("jian_blade", bv, bu, bt, "frost_silver", bbi, bbw))

    # v9 pommel tassel: knot bead + 5 short round silk cords, rigged to the weapon (the weapon_tassel pivot sits 0.7 m
    # away at the top of the weapon frame -> it would whip like a lasso) and given gravity/drag by the cloth solver.
    kv, ku, kt = e3d.build_uv_sphere((wx, wy - 0.185, wz), 0.011, 0.014, 0.011, n_u=10, n_v=8)
    kbi, kbw = _single_weights(len(kv), b_wr)
    parts.append(e3d.MeshPart("jian_tassel_knot", kv, ku, kt, "frost_silver", kbi, kbw))
    rng_s = np.random.RandomState(909)
    for ri in range(5):
        ang = ri / 5.0 * 2.0 * math.pi
        ox, oz = math.cos(ang) * 0.007, math.sin(ang) * 0.007
        ln = 0.20 + 0.09 * rng_s.rand()
        ts_pts = [
            (wx + ox * 0.3, wy - 0.195, wz + oz * 0.3),
            (wx + ox * 1.1, wy - 0.195 - ln * 0.35, wz + oz * 1.1),
            (wx + ox * 1.5 - 0.006, wy - 0.195 - ln * 0.70, wz + oz * 1.5),
            (wx + ox * 1.3 - 0.012, wy - 0.195 - ln, wz + oz * 1.3),
        ]
        wd = [0.0045, 0.0060, 0.0052, 0.0020]
        tsv, tsu, tst = e3d.build_ribbon_strand(ts_pts, wd, thicknesses=wd, normal_dir=(0, 0, 1), n_cross=5)
        tbi, tbw = _single_weights(len(tsv), b_wr)
        p_ts = e3d.MeshPart(f"jian_tassel_{ri}", tsv, tsu, tst, "frost_tulle", tbi, tbw)
        p_ts.sim_role = "cloth_tail"
        parts.append(p_ts)

    # --- LEFT HAND: Open Pleated Painted Oriental War-Fan (Bing-seon, 9.jpg!) ---
    # Parented strictly to hand_l at (0.29, 0.78, 0.05) extending outward in a crisp 130-deg fan arc!
    fx, fy, fz = 0.295, 0.775, 0.055
    n_u, n_v = 25, 6
    gp_f = np.zeros((n_u, n_v, 3), np.float32)
    guv_f = np.zeros((n_u, n_v, 2), np.float32)
    for iu in range(n_u):
        u = iu / float(n_u - 1)
        ang = math.radians(-68.0 + 136.0 * u)
        ca, sa = math.cos(ang), math.sin(ang)
        # Authentic zigzag accordion paper folding pleats!
        z_pleat = 0.008 * (1.0 if iu % 2 == 0 else -1.0)
        for iv in range(n_v):
            v = iv / float(n_v - 1)
            rad = 0.052 + 0.210 * v
            px = fx + rad * sa * 0.96
            py = fy - rad * ca * 0.96
            pz = fz + z_pleat * (0.25 + 0.75 * v) + 0.012 * v
            gp_f[iu, iv] = [px, py, pz]
            guv_f[iu, iv] = [u, 1.0 - v]
    fv1, fu1, ft1 = _build_grid_mesh(gp_f, guv_f, cap_bottom=False, cap_top=False)
    gp_b = gp_f.copy()
    gp_b[..., 2] -= 0.003
    fv2, fu2, ft2 = _build_grid_mesh(gp_b, guv_f, cap_bottom=False, cap_top=False)
    ft2 = ft2[:, ::-1]
    fv = np.vstack([fv1, fv2])
    fu = np.vstack([fu1, fu2])
    ft = np.vstack([ft1, ft2 + len(fv1)])
    fbi, fbw = _single_weights(len(fv), b_hl)
    parts.append(e3d.MeshPart("warfan_paper", fv, fu, ft, "crane_warfan", fbi, fbw))

    # Fan pivot guard sticks (left & right wooden end-ribs)
    for sgn in (-1.0, 1.0):
        ang = math.radians(sgn * 68.0)
        rp = [
            (np.array([fx, fy, fz], np.float32), 0.006, 0.004, 0.0, 0.0),
            (np.array([fx + 0.265 * math.sin(ang), fy - 0.265 * math.cos(ang), fz + 0.012], np.float32), 0.008, 0.004, 1.0, 0.0),
        ]
        rv, ru, rt = e3d.build_lofted_tube(rp, n_seg=8)
        rbi, rbw = _single_weights(len(rv), b_hl)
        parts.append(e3d.MeshPart(f"warfan_rib_{int(sgn)}", rv, ru, rt, "antique_bronze", rbi, rbw))

    return parts


def build_song_haeun() -> e3d.RiggedCharacter3D:
    """Character 8: Song Ha-eun (송하은) — Frost-Swan Fan & Jian Duelist (concept/9.jpg)."""
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("song_haeun", "Song Ha-eun", skel)
    skin_rgb = (252, 236, 228)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(24, 52, 102), iris_main=(84, 146, 222), iris_glow=(198, 234, 255),
        brow_rgb=(36, 48, 86), lip_rgb=(218, 122, 134), lash_rgb=(22, 28, 48),
        blush_rgb=(246, 146, 160), rim_color=(0.74, 0.90, 1.0), eye_style="seolrin",
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.88, 0.77, 0.84), spec_color=(1.0, 0.98, 0.96),
        rim_color=(0.76, 0.92, 1.0), roughness=0.44, rim_strength=0.30,
        normal_strength=0.0, outline_weight=0.40, outline_color=(0.30, 0.20, 0.28), mat_group=1,
    ))
    hair_alb, hair_norm, _ = make_sai_hair_texture((34, 48, 92), (108, 148, 224), (16, 22, 48), tip_rgb=(54, 82, 146), seed=91)
    ch.add_material(e3d.MaterialSpec(
        name="hair_indigo", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm,
        shadow_tint=(0.36, 0.42, 0.64), spec_color=(0.86, 0.94, 1.0),
        rim_color=(0.74, 0.90, 1.0), roughness=0.22, rim_strength=0.60,
        normal_strength=0.52, outline_weight=0.42, outline_color=(0.08, 0.10, 0.22), mat_group=2,
    ))
    bod_alb, bod_norm = make_song_filigree_bodice_texture()
    ch.add_material(e3d.MaterialSpec(
        name="indigo_filigree", shader_type=2, albedo_img=bod_alb, normal_img=bod_norm,
        shadow_tint=(0.40, 0.46, 0.68), spec_color=(0.90, 0.96, 1.0),
        rim_color=(0.76, 0.92, 1.0), roughness=0.34, rim_strength=0.60,
        normal_strength=0.58, outline_weight=0.52, outline_color=(0.08, 0.10, 0.22), mat_group=3,
    ))
    tul_alb, tul_norm = make_frost_tulle_texture()
    ch.add_material(e3d.MaterialSpec(
        name="frost_tulle", shader_type=2, albedo_img=tul_alb, normal_img=tul_norm,
        shadow_tint=(0.66, 0.76, 0.94), spec_color=(1.0, 1.0, 1.0),
        rim_color=(0.82, 0.94, 1.0), roughness=0.30, rim_strength=0.62,
        normal_strength=0.38, outline_weight=0.42, outline_color=(0.34, 0.46, 0.66), mat_group=4,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="pearl_tights", shader_type=8,
        base_color=(0.84, 0.86, 0.92, 1.0), shadow_tint=(0.66, 0.70, 0.84),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.82, 0.94, 1.0),
        roughness=0.26, rim_strength=0.54, normal_strength=0.0,
        outline_weight=0.44, outline_color=(0.34, 0.38, 0.52), mat_group=5,
    ))
    pat_norm, _ = make_patent_leather_maps()
    ch.add_material(e3d.MaterialSpec(
        name="frost_silver", shader_type=4, normal_img=pat_norm,
        base_color=(0.76, 0.86, 0.96, 1.0), shadow_tint=(0.44, 0.54, 0.74),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.84, 0.96, 1.0),
        roughness=0.10, metallic=0.92, rim_strength=0.80, normal_strength=0.44,
        outline_weight=0.54, outline_color=(0.14, 0.22, 0.36), mat_group=7,
    ))
    # v10: dedicated glacier-patent boot leather (boots used the metallic cuff material and read as flat tin)
    ch.add_material(e3d.MaterialSpec(
        name="frost_boot", shader_type=3, normal_img=pat_norm,
        base_color=(0.50, 0.66, 0.88, 1.0), shadow_tint=(0.34, 0.44, 0.70),
        spec_color=(0.94, 0.98, 1.0), rim_color=(0.78, 0.92, 1.0),
        roughness=0.22, rim_strength=0.46, normal_strength=0.30,
        outline_weight=0.54, outline_color=(0.10, 0.16, 0.34), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="antique_bronze", shader_type=4, normal_img=pat_norm,
        base_color=(0.76, 0.62, 0.44, 1.0), shadow_tint=(0.46, 0.36, 0.26),
        spec_color=(1.0, 0.94, 0.82), rim_color=(0.94, 0.88, 0.76),
        roughness=0.18, metallic=0.88, rim_strength=0.64, normal_strength=0.30,
        outline_weight=0.50, outline_color=(0.20, 0.14, 0.10), mat_group=7,
    ))
    fan_alb, fan_norm = make_crane_warfan_texture()
    ch.add_material(e3d.MaterialSpec(
        name="crane_warfan", shader_type=2, albedo_img=fan_alb, normal_img=fan_norm,
        shadow_tint=(0.72, 0.76, 0.86), spec_color=(1.0, 0.98, 0.96),
        rim_color=(0.82, 0.92, 1.0), roughness=0.48, rim_strength=0.44,
        normal_strength=0.46, outline_weight=0.48, outline_color=(0.24, 0.20, 0.18), mat_group=8,
    ))

    body_cfg = dict(
        waist_c=0.89, bust_s=1.22, hip_s=1.06,
        grip_both=True,
        torso_mat_fn=lambda ri, ci: "skin" if ri >= 12 else "indigo_filigree",
        arm_mat_fn=lambda side, ri, n_ar, t_mid: "indigo_filigree" if t_mid < 0.52 else "frost_silver",
        hand_mat_fn=lambda side: "skin",
        leg_mat_fn=lambda side, y_mid: "pearl_tights" if y_mid > 0.485 else "frost_boot",
        thigh_bulge=False,
        foot_mat="frost_boot",
        is_platform=False,
        heel_h=0.072,
    )
    for p in mesh_subd.build_unified_anime_body(skel, style="song", subdiv_levels=2, body_cfg=body_cfg):
        ch.add_part(p)

    for p in build_pixiv_head_v5(skel, "face", "skin"):
        ch.add_part(p)
    for p in _scale_hair_parts_for_head(_build_song_hair(skel)):
        ch.add_part(p)

    # Sculpted silver-ice shoulder pauldrons + flared elbow bracer cuffs + pointed V knee-guards (9.jpg!)
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        b_sh = skel.name_to_idx[f"shoulder_{sn}"]
        b_ua = skel.name_to_idx[f"upper_arm_{sn}"]
        b_fa = skel.name_to_idx[f"forearm_{sn}"]
        b_shin = skel.name_to_idx[f"shin_{sn}"]
        p_sh = np.array(skel.bones[b_ua].head, np.float32)
        p_el = np.array(skel.bones[b_fa].head, np.float32)
        p_wr = np.array(skel.bones[skel.name_to_idx[f"hand_{sn}"]].head, np.float32)

        # Pointed gothic silver shoulder cap
        pv, pu, pt = e3d.build_lofted_tube([
            (p_sh + np.array([-side * 0.012, 0.012, 0.0], np.float32), 0.044, 0.048, 0.0, 0.0),
            (p_sh * 0.72 + p_el * 0.28 + np.array([0.0, 0.008, 0.0], np.float32), 0.056, 0.058, 0.5, 0.0),
            (p_sh * 0.56 + p_el * 0.44, 0.044, 0.044, 1.0, 0.0),
        ], n_seg=20)
        pbi, pbw = _chain_weights_by_param(np.clip(pu[:, 1], 0.0, 1.0), [(0.0, b_sh), (0.35, b_ua), (1.0, b_ua)])
        ch.add_part(e3d.MeshPart(f"song_pauldron_{sn}", pv, pu, pt, "indigo_filigree", pbi, pbw))

        # Flared silver-ice winged forearm bracer cuff
        fv, fu, ft = e3d.build_lofted_tube([
            (p_el * 0.96 + p_wr * 0.04, 0.049, 0.052, 0.0, 0.0),
            (p_el * 0.65 + p_wr * 0.35, 0.040, 0.042, 0.4, 0.0),
            (p_el * 0.08 + p_wr * 0.92, 0.032, 0.032, 1.0, 0.0),
        ], n_seg=18)
        fbi, fbw = _single_weights(len(fv), b_fa)
        ch.add_part(e3d.MeshPart(f"song_bracer_{sn}", fv, fu, ft, "frost_silver", fbi, fbw))

        # Pointed V-shield silver-ice knee-greave cuff
        kv, ku, kt = e3d.build_lofted_tube([
            (np.array([side * 0.094, 0.465, 0.008], np.float32), 0.054, 0.058, 0.0, 0.0),
            (np.array([side * 0.094, 0.525, 0.016], np.float32), 0.058, 0.064, 1.0, 0.0),
        ], n_seg=20)
        kbi, kbw = _single_weights(len(kv), b_shin)
        ch.add_part(e3d.MeshPart(f"song_knee_cuff_{sn}", kv, ku, kt, "frost_silver", kbi, kbw))

    # Double-Layer Gothic Petal Skirt + Translucent Icy-Azure Pleated Tulle Overskirt (9.jpg!)
    ch.add_part(gk.build_waist_belt(skel, "song", "song_belt", "frost_silver", 0.955, 0.992, bone="pelvis", lift=0.010, roll=0.005))
    # Inner icy-azure flaring gossamer tulle skirt cascading further out & down behind/sides (9.jpg!)
    ch.add_part(gk.build_ruffled_skirt_tier(
        skel, "song", "frost_tulle_skirt", "frost_tulle",
        y_top=0.960, hem_front=0.660, hem_back=0.555, flare_front=0.145, flare_back=0.285,
        ruffles=22, ruffle_amp=0.028, scallop_amp=0.012, margin=0.004, contact_y=0.972,
    ))
    # Outer dark-indigo 8-petal gothic filigree skirt layered cleanly OVER the front tulle!
    ch.add_part(gk.build_lined_skirt(
        skel, "song", "indigo_petal_skirt", "indigo_filigree",
        y_top=0.972,
        hem_y=lambda th: 0.740 - 0.058 * np.abs(np.cos(th * 4.0)),
        flare=0.182,
        fold=lambda u, th: np.sin(th * 8.0),
        flare_pow=0.86, margin=0.018, fold_amp=(0.004, 0.022),
        thickness=0.0070, contact_y=0.986,
    ))

    # Asymmetric Dual Weapons: Straight Jian Sword (R) + Painted Crane War-Fan (L)!
    for p in _build_song_jian_and_fan(skel):
        ch.add_part(p)

    return ch


# ============================================================================
# CHARACTER 9: KWON YOO-JIN (권유진) — Venom Mantis Cyber-Assassin (10.jpg)
# ============================================================================

def _build_kwon_hair(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Razor-sharp vibrant acid-lime angled chin-length assassin bob with crown-sealed parted bangs (10.jpg)."""
    parts = _build_sculpted_hair_crown(skel, "hair_lime", part_x=0.0)

    # Crown-sealed center-parted diagonal razor bangs (exact 10.jpg!)
    bang_specs = [
        (-0.072, -0.084, -0.080, 1.488, 0.084, 0.023, 0.006),
        (-0.046, -0.056, -0.060, 1.512, 0.098, 0.024, 0.007),
        (-0.020, -0.026, -0.036, 1.538, 0.105, 0.023, 0.007),
        ( 0.020,  0.026,  0.036, 1.538, 0.105, 0.023, 0.007),
        ( 0.046,  0.056,  0.060, 1.512, 0.098, 0.024, 0.007),
        ( 0.072,  0.084,  0.080, 1.488, 0.084, 0.023, 0.006),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.22, 1.694, 0.012), (xc * 0.78, 1.656, zm - 0.018), (xm, 1.594, zm), (xt, yt, zm - 0.006)]
        parts.append(_hair_lock(f"kwon_bang_{i}", pts, [wb * 0.85, wb * 1.06, wb * 0.92, tw],
                                "hair_lime", skel, head_only=True, sim_role="hair_bang"))

    # Snug tapered chin-angled sleek bob hugging head & curving inward to sharp jawline tips (zero puffy balls!)
    for i in range(11):
        u = i / 10.0
        ang = math.radians(-110.0 + 220.0 * u)
        sx = math.sin(ang)
        cz = -math.cos(ang)
        tip_y = 1.498 - 0.068 * abs(sx)
        pts = [
            (sx * 0.056, 1.668, cz * 0.056),
            (sx * 0.100, 1.592, cz * 0.098),
            (sx * 0.102, 1.524 - 0.020 * abs(sx), cz * 0.098),
            (sx * 0.084, tip_y, cz * 0.082),
        ]
        parts.append(_hair_lock(f"kwon_bob_{i}", pts, [0.022, 0.025, 0.022, 0.007],
                                "hair_lime", skel, head_only=True, sim_role="hair_back"))
    return parts

def _build_mantis_tonfa_blades(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """True Dual-Wield Curved Obsidian-Emerald Mantis Forearm Tonfa-Blades (10.jpg!)."""
    parts: List[e3d.MeshPart] = []
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        b_fa = skel.name_to_idx[f"forearm_{sn}"]
        b_hd = skel.name_to_idx[f"hand_{sn}"]
        b_bind = skel.name_to_idx["weapon_root"] if side < 0 else b_fa
        p_el = np.array(skel.bones[b_fa].head, np.float32)
        p_wr = np.array(skel.bones[b_hd].head, np.float32)
        ax = p_wr - p_el
        ax_l = float(np.linalg.norm(ax)) + 1e-6
        ax /= ax_l
        # Outward blade plane perpendicular to forearm
        out_d = np.array([0.0, 0.0, 1.0], np.float32)
        side_d = np.cross(ax, out_d); side_d /= (np.linalg.norm(side_d) + 1e-8)

        # Cyber forearm mounting cuff
        c_pts = [
            (p_el * 0.72 + p_wr * 0.28, 0.042, 0.044, 0.0, 0.0),
            (p_el * 0.12 + p_wr * 0.88, 0.033, 0.035, 1.0, 0.0),
        ]
        cv, cu, ct = e3d.build_lofted_tube(c_pts, n_seg=16)
        cbi, cbw = _single_weights(len(cv), b_fa)
        parts.append(e3d.MeshPart(f"mantis_cuff_{sn}", cv, cu, ct, "patent_cyber", cbi, cbw))

        # Long curved forward-and-back scythe-like Mantis Blade mounted along outer forearm (10.jpg!)
        n_u, n_v = 20, 6
        gp_f = np.zeros((n_u, n_v, 3), np.float32)
        gp_b = np.zeros((n_u, n_v, 3), np.float32)
        guv = np.zeros((n_u, n_v, 2), np.float32)
        base_c = p_el * 0.45 + p_wr * 0.55 + out_d * 0.042
        for iu in range(n_u):
            t = iu / float(n_u - 1)
            # Runs from past elbow (-0.18 m) out far past fist (+0.34 m) with wicked upward mantis curve!
            along = -0.16 + 0.50 * t
            curve_out = 0.025 + 0.082 * ((t - 0.35) ** 2)
            # Taper to deadly tips at both ends, wide scalloped belly in middle
            width = 0.074 * (math.sin(math.pi * (t ** 0.78)) ** 0.82) + 0.004
            for iv in range(n_v):
                v = iv / float(n_v - 1)
                rad_o = curve_out + width * v
                thk = 0.009 * math.sin(math.pi * (v ** 0.72)) * (0.3 + 0.7 * math.sin(math.pi * t))
                pt = base_c + ax * along + out_d * rad_o
                gp_f[iu, iv] = pt + side_d * thk
                gp_b[iu, iv] = pt - side_d * thk
                guv[iu, iv] = [v, t]
        vf, uf, tf = _build_grid_mesh(gp_f, guv, cap_bottom=False, cap_top=False)
        vb, ub, tb = _build_grid_mesh(gp_b, guv, cap_bottom=False, cap_top=False)
        tb = tb[:, ::-1]
        v_all = np.vstack([vf, vb])
        u_all = np.vstack([uf, ub])
        t_all = np.vstack([tf, tb + len(vf)])
        bbi, bbw = _single_weights(len(v_all), b_fa)
        parts.append(e3d.MeshPart(f"mantis_blade_{sn}", v_all, u_all, t_all, "venom_blade", bbi, bbw))

    return parts


def build_kwon_yoojin() -> e3d.RiggedCharacter3D:
    """Character 9: Kwon Yoo-jin (권유진) — Venom Mantis Cyber-Assassin (concept/10.jpg)."""
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("kwon_yoojin", "Kwon Yoo-jin", skel)
    skin_rgb = (252, 236, 226)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(16, 78, 22), iris_main=(84, 228, 62), iris_glow=(198, 255, 136),
        brow_rgb=(76, 134, 34), lip_rgb=(218, 122, 128), lash_rgb=(18, 28, 16),
        blush_rgb=(246, 140, 146), rim_color=(0.64, 1.0, 0.44), eye_style="chaeryeon",
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.88, 0.76, 0.80), spec_color=(1.0, 0.96, 0.94),
        rim_color=(0.66, 1.0, 0.48), roughness=0.44, rim_strength=0.30,
        normal_strength=0.0, outline_weight=0.40, outline_color=(0.30, 0.18, 0.22), mat_group=1,
    ))
    hair_alb, hair_norm, _ = make_sai_hair_texture((122, 206, 44), (208, 255, 118), (54, 112, 24), tip_rgb=(146, 226, 56), seed=101)
    ch.add_material(e3d.MaterialSpec(
        name="hair_lime", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm,
        shadow_tint=(0.44, 0.62, 0.36), spec_color=(0.94, 1.0, 0.76),
        rim_color=(0.68, 1.0, 0.46), roughness=0.20, rim_strength=0.62,
        normal_strength=0.52, outline_weight=0.42, outline_color=(0.14, 0.26, 0.08), mat_group=2,
    ))
    vs_alb, vs_norm, vs_disp = make_venom_bodysuit_texture()
    ch.add_material(e3d.MaterialSpec(
        name="venom_bodysuit", shader_type=2, albedo_img=vs_alb, normal_img=vs_norm,
        shadow_tint=(0.38, 0.46, 0.42), spec_color=(0.84, 1.0, 0.72),
        rim_color=(0.62, 1.0, 0.42), roughness=0.30, rim_strength=0.60,
        normal_strength=0.54, outline_weight=0.52, outline_color=(0.05, 0.10, 0.06), mat_group=3,
    ))
    pat_norm, pat_disp = make_patent_leather_maps()
    ch.add_material(e3d.MaterialSpec(
        name="patent_cyber", shader_type=3, normal_img=pat_norm,
        base_color=(0.10, 0.12, 0.11, 1.0), shadow_tint=(0.34, 0.42, 0.38),
        spec_color=(0.92, 1.0, 0.86), rim_color=(0.62, 1.0, 0.44),
        roughness=0.10, rim_strength=0.82, normal_strength=0.42,
        outline_weight=0.54, outline_color=(0.04, 0.08, 0.05), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="neon_lime", shader_type=4,
        base_color=(0.56, 0.98, 0.24, 1.0), shadow_tint=(0.34, 0.74, 0.18),
        spec_color=(0.96, 1.0, 0.84), rim_color=(0.74, 1.0, 0.50),
        roughness=0.12, metallic=0.55, rim_strength=0.88, normal_strength=0.0,
        outline_weight=0.44, outline_color=(0.10, 0.24, 0.06), mat_group=7,
    ))
    vb_alb, vb_norm = make_venom_blade_texture()
    ch.add_material(e3d.MaterialSpec(
        name="venom_blade", shader_type=4, albedo_img=vb_alb, normal_img=vb_norm,
        shadow_tint=(0.34, 0.56, 0.30), spec_color=(0.92, 1.0, 0.78),
        rim_color=(0.66, 1.0, 0.42), roughness=0.09, metallic=0.92, rim_strength=0.86,
        normal_strength=0.68, outline_weight=0.58, outline_color=(0.06, 0.16, 0.06), mat_group=7,
    ))

    def _kwon_torso_mat(ri, ci):
        if ri >= 12:
            return "skin"
        if ri in (9, 10) and ci in (3, 4, 5, 11, 12, 13):
            return "skin"  # Sleeveless halter/shoulder cut (10.jpg!)
        if ri == 0 and ci in (3, 4, 5, 11, 12, 13):
            return "skin"  # High-cut tactical hip arch
        return "venom_bodysuit"

    body_cfg = dict(
        waist_c=0.88, bust_s=1.22, hip_s=1.07,
        grip_both=True,
        torso_mat_fn=_kwon_torso_mat,
        arm_mat_fn=lambda side, ri, n_ar, t_mid: "skin" if t_mid < 0.28 else "patent_cyber",
        hand_mat_fn=lambda side: "patent_cyber",
        leg_mat_fn=lambda side, y_mid: "skin" if y_mid > 0.648 else "patent_cyber",
        thigh_bulge=True,
        foot_mat="patent_cyber",
        is_platform=False,
        heel_h=0.080,
    )
    for p in mesh_subd.build_unified_anime_body(
        skel, style="kwon", subdiv_levels=2,
        disp_maps={"venom_bodysuit": (vs_disp, 0.0020), "patent_cyber": (pat_disp, 0.0020)},
        body_cfg=body_cfg,
    ):
        ch.add_part(p)

    for p in build_pixiv_head_v5(skel, "face", "skin"):
        ch.add_part(p)
    for p in _scale_hair_parts_for_head(_build_kwon_hair(skel)):
        ch.add_part(p)

    # Cyber-ninja swept gothic collar shawl (10.jpg!)
    b_ch = skel.name_to_idx["chest"]
    sh_pts = [
        (np.array([0.0, 1.374, -0.016], np.float32), 0.052, 0.044, 0.0, 0.0),
        (np.array([0.0, 1.326, -0.036], np.float32), 0.132, 0.082, 0.5, 0.0),
        (np.array([0.0, 1.248, -0.086], np.float32), 0.118, 0.058, 1.0, 0.0),
    ]
    shv, shu, sht = e3d.build_lofted_tube(sh_pts, n_seg=22)
    shbi, shbw = _single_weights(len(shv), b_ch)
    ch.add_part(e3d.MeshPart("kwon_shawl", shv, shu, sht, "patent_cyber", shbi, shbw))

    # Glowing neon-lime cyber boot accents + asymmetric dual neon calf straps on RIGHT leg (10.jpg!)
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        b_th = skel.name_to_idx[f"thigh_{sn}"]
        b_sh = skel.name_to_idx[f"shin_{sn}"]
        # High outer thigh armor boot flange with neon trim
        fv, fu, ft = e3d.build_lofted_tube([
            (np.array([side * 0.092, 0.628, 0.006], np.float32), 0.080, 0.084, 0.0, 0.0),
            (np.array([side * 0.092, 0.654, 0.006], np.float32), 0.084, 0.087, 1.0, 0.0),
        ], n_seg=22)
        fbi, fbw = _single_weights(len(fv), b_th)
        ch.add_part(e3d.MeshPart(f"kwon_boot_rim_{sn}", fv, fu, ft, "patent_cyber", fbi, fbw))

        # Glowing emerald knee/shin vertical tech stripe
        st_pts = [
            (side * 0.142, 0.625, 0.006),
            (side * 0.132, 0.495, 0.008),
            (side * 0.140, 0.340, -0.012),
            (side * 0.128, 0.180, -0.016),
        ]
        sv, su, st = e3d.build_ribbon_strand(st_pts, [0.012, 0.012, 0.014, 0.012], normal_dir=(side, 0, 0.2), n_cross=4)
        sbi, sbw = _chain_weights_by_param(np.clip(1.0 - su[:, 1], 0.0, 1.0), [(0.0, b_th), (0.38, b_sh), (1.0, b_sh)])  # v9: ribbon UV v runs 1->0 root->tip
        ch.add_part(e3d.MeshPart(f"kwon_leg_stripe_{sn}", sv, su, st, "neon_lime", sbi, sbw))

    # Signature dual bright neon-lime calf bands on RIGHT boot (side < 0, exact 10.jpg!)
    b_sh_r = skel.name_to_idx["shin_r"]
    for bi_i, by_s in enumerate([0.275, 0.222]):
        rv, ru, rt = e3d.build_lofted_tube([
            (np.array([-0.095, by_s - 0.012, -0.020], np.float32), 0.056 if bi_i == 0 else 0.047, 0.060 if bi_i == 0 else 0.051, 0.0, 0.0),
            (np.array([-0.095, by_s + 0.012, -0.020], np.float32), 0.058 if bi_i == 0 else 0.049, 0.062 if bi_i == 0 else 0.053, 1.0, 0.0),
        ], n_seg=20)
        rbi, rbw = _single_weights(len(rv), b_sh_r)
        ch.add_part(e3d.MeshPart(f"kwon_calf_band_{bi_i}", rv, ru, rt, "neon_lime", rbi, rbw))

    # Dual Forearm Mantis Tonfa-Blades!
    for p in _build_mantis_tonfa_blades(skel):
        ch.add_part(p)

    return ch


# ============================================================================
# CHARACTER 10: LIM DO-HEE (임도희) — Crimson Lotus Spear Valkyrie (17.jpg)
# ============================================================================

def _build_lim_hair_and_circlet(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Cascading fiery-crimson wavy waist-length hair, crown-sealed bangs & silver gothic forehead circlet (17.jpg)."""
    parts = _build_sculpted_hair_crown(skel, "hair_crimson", part_x=0.0)
    b_hd = skel.name_to_idx["head"]

    # Crown-sealed sweeping crimson bangs parting gracefully above the silver circlet (zero forehead bald gap!)
    bang_specs = [
        (-0.072, -0.086, -0.092, 1.462, 0.082, 0.024, 0.008),
        (-0.048, -0.060, -0.066, 1.518, 0.096, 0.024, 0.009),
        (-0.022, -0.028, -0.036, 1.548, 0.104, 0.023, 0.009),
        ( 0.000,  0.000,  0.000, 1.592, 0.105, 0.026, 0.012),  # center crown cover right down to circlet!
        ( 0.022,  0.028,  0.036, 1.548, 0.104, 0.023, 0.009),
        ( 0.048,  0.060,  0.066, 1.518, 0.096, 0.024, 0.009),
        ( 0.072,  0.086,  0.092, 1.462, 0.082, 0.024, 0.008),
    ]
    for i, (xc, xm, xt, yt, zm, wb, tw) in enumerate(bang_specs):
        pts = [(xc * 0.24, 1.696, 0.012), (xc * 0.78, 1.658, zm - 0.016), (xm, 1.602, zm), (xt, yt, zm - 0.006)]
        parts.append(_hair_lock(f"lim_bang_{i}", pts, [wb * 0.88, wb * 1.08, wb * 0.96, tw],
                                "hair_crimson", skel, head_only=True, sim_role="hair_bang"))

    # Lush wavy waist-length crimson hair curtain behind shoulders (17.jpg!)
    for i in range(9):
        u = i / 8.0
        ang = math.radians(-80.0 + 160.0 * u)
        sx = math.sin(ang)
        cz = -math.cos(ang)
        wave = 0.024 * math.sin(u * 3.0 * math.pi)
        pts = [
            (sx * 0.068, 1.656, cz * 0.068),
            (sx * 0.128 + wave, 1.495, cz * 0.122 - 0.018),
            (sx * 0.158 - wave, 1.330, cz * 0.144 - 0.032),
            (sx * 0.146 + wave, 1.155, cz * 0.132 - 0.028),
            (sx * 0.116, 1.030, cz * 0.108 - 0.020),
        ]
        parts.append(_hair_lock(f"lim_wave_{i}", pts, [0.028, 0.040, 0.044, 0.036, 0.012],
                                "hair_crimson", skel, head_only=False, sim_role="hair_back"))

    # Ornate Silver Gothic Valkyrie Forehead Circlet + Ice-Blue Central Jewel (17.jpg!)
    c_pts = []
    for k in range(13):
        a = math.radians(-70.0 + 140.0 * (k / 12.0))
        drop = -0.013 * math.exp(-(((k - 6) / 2.2) ** 2))
        c_pts.append((math.sin(a) * 0.095, 1.592 + drop, math.cos(a) * 0.107))
    c_w = [0.008 + 0.009 * math.exp(-(((k - 6) / 2.2) ** 2)) for k in range(13)]
    cv, cu, ct = e3d.build_ribbon_strand(c_pts, c_w, normal_dir=(0, 0.1, 1), n_cross=5)
    cbi, cbw = _single_weights(len(cv), b_hd)
    parts.append(e3d.MeshPart("lim_circlet", cv, cu, ct, "valkyrie_silver", cbi, cbw))

    jv, ju, jt = e3d.build_uv_sphere((0.0, 1.580, 0.113), 0.009, 0.013, 0.007, n_u=12, n_v=8)
    jbi, jbw = _single_weights(len(jv), b_hd)
    parts.append(e3d.MeshPart("lim_circlet_gem", jv, ju, jt, "ice_gem", jbi, jbw))
    return parts

def _damp_bone_influence(bi, bw, bone, other, k):
    """Scale the weight of `bone` by k and hand the remainder to `other` (re-normalised, max 4 influences)."""
    bi = bi.copy(); bw = bw.copy()
    for i in range(len(bi)):
        wt = float(sum(bw[i, j] for j in range(4) if bi[i, j] == bone and bw[i, j] > 0))
        if wt <= 0:
            continue
        acc = {}
        for j in range(4):
            if bw[i, j] > 0:
                t = int(bi[i, j]); acc[t] = acc.get(t, 0.0) + float(bw[i, j])
        moved = acc[bone] * (1.0 - k)
        acc[bone] *= k
        acc[other] = acc.get(other, 0.0) + moved
        items = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        bi[i] = 0; bw[i] = 0
        for j, (b_, w_) in enumerate(items):
            bi[i, j] = b_; bw[i, j] = w_
    return bi, bw


def _build_lim_spear_and_quiver(skel: e3d.Skeleton) -> List[e3d.MeshPart]:
    """Hyeol-chang Tall Crimson-Tasseled War-Spear (`weapon_root`) + Back Leather Quiver w/ 5 Feathered Javelins (`chest`) (17.jpg!)."""
    parts: List[e3d.MeshPart] = []
    b_wr = skel.name_to_idx["weapon_root"]
    b_wt = skel.name_to_idx["weapon_tassel"]
    b_ch = skel.name_to_idx["chest"]
    wx, wy, wz = -0.28, 0.81, 0.05

    # --- RIGHT HAND: Tall Crimson-Tasseled Valkyrie War-Spear (2.15 m total!) ---
    sh_pts = [
        (np.array([wx, wy - 0.72, wz], np.float32), 0.013, 0.013, 0.0, 0.0),
        (np.array([wx, wy + 0.00, wz], np.float32), 0.016, 0.016, 0.4, 0.0),
        (np.array([wx, wy + 1.02, wz], np.float32), 0.016, 0.016, 1.0, 0.0),
    ]
    sv, su, st = e3d.build_lofted_tube(sh_pts, n_seg=14)
    sbi, sbw = _single_weights(len(sv), b_wr)
    parts.append(e3d.MeshPart("spear_shaft", sv, su, st, "ash_wood", sbi, sbw))

    # Iron butt-spike + heavy diamond-faceted steel spearhead (17.jpg!)
    bs_pts = [
        (np.array([wx, wy - 0.71, wz], np.float32), 0.016, 0.016, 0.0, 0.0),
        (np.array([wx, wy - 0.86, wz], np.float32), 0.001, 0.001, 1.0, 0.0),
    ]
    bv, bu, bt = e3d.build_lofted_tube(bs_pts, n_seg=8)
    bbi, bbw = _single_weights(len(bv), b_wr)
    parts.append(e3d.MeshPart("spear_buttspike", bv, bu, bt, "valkyrie_silver", bbi, bbw))

    # v9 spearhead: diamond (4-sided) cross-section -> a real central ridge + two crisp bevel planes; brass socket collar.
    hd_pts = [
        (np.array([wx, wy + 1.00, wz], np.float32), 0.020, 0.020, 0.0, 0.0),
        (np.array([wx, wy + 1.07, wz], np.float32), 0.026, 0.014, 0.18, 0.0),
        (np.array([wx, wy + 1.17, wz], np.float32), 0.050, 0.012, 0.40, 0.0),
        (np.array([wx, wy + 1.31, wz], np.float32), 0.036, 0.010, 0.70, 0.0),
        (np.array([wx, wy + 1.47, wz], np.float32), 0.001, 0.001, 1.0, 0.0),
    ]
    hv, hu, ht = e3d.build_lofted_tube(hd_pts, n_seg=4)
    hbi, hbw = _single_weights(len(hv), b_wr)
    parts.append(e3d.MeshPart("spear_head", hv, hu, ht, "valkyrie_silver", hbi, hbw))
    for ci_, (cy_, cr_) in enumerate([(0.995, 0.023), (1.035, 0.020), (-0.60, 0.021), (-0.30, 0.019)]):
        cv, cu, ct = e3d.build_lofted_tube([
            (np.array([wx, wy + cy_ - 0.014, wz], np.float32), cr_ * 0.92, cr_ * 0.92, 0.0, 0.0),
            (np.array([wx, wy + cy_, wz], np.float32), cr_, cr_, 0.5, 0.0),
            (np.array([wx, wy + cy_ + 0.014, wz], np.float32), cr_ * 0.92, cr_ * 0.92, 1.0, 0.0),
        ], n_seg=14)
        cbi, cbw = _single_weights(len(cv), b_wr)
        parts.append(e3d.MeshPart(f"spear_brass_{ci_}", cv, cu, ct, "valkyrie_brass", cbi, cbw))

    # v9 silk tassel: knot bead + 9 round silk cords of different length (cloth_tail solver, tip-free chain weights)
    kv, ku, kt = e3d.build_uv_sphere((wx, wy + 0.965, wz), 0.020, 0.026, 0.020, n_u=12, n_v=8)
    kbi, kbw = _single_weights(len(kv), b_wr)
    parts.append(e3d.MeshPart("spear_tassel_knot", kv, ku, kt, "crimson_ribbon", kbi, kbw))
    rng_t = np.random.RandomState(1717)
    for ri in range(9):
        ang = ri / 9.0 * 2.0 * math.pi
        ox, oz = math.cos(ang) * 0.012, math.sin(ang) * 0.012
        ln = 0.40 + 0.17 * rng_t.rand()
        sway = 0.016 + 0.012 * rng_t.rand()
        r_pts = [
            (wx + ox * 0.4, wy + 0.955, wz + oz * 0.4),
            (wx + ox * 1.3, wy + 0.955 - ln * 0.25, wz + oz * 1.3),
            (wx + ox * 1.8 + sway * 0.5, wy + 0.955 - ln * 0.55, wz + oz * 1.8),
            (wx + ox * 1.9 + sway, wy + 0.955 - ln * 0.82, wz + oz * 1.9 + 0.006),
            (wx + ox * 1.6 + sway * 1.4, wy + 0.955 - ln, wz + oz * 1.6),
        ]
        wd = [0.006, 0.0085, 0.0090, 0.0070, 0.0025]
        rv, ru, rt = e3d.build_ribbon_strand(r_pts, wd, thicknesses=wd, normal_dir=(0, 0, 1), n_cross=6)
        rbi, rbw = _chain_weights_by_param(np.clip(1.0 - ru[:, 1], 0.0, 1.0), [(0.0, b_wr), (0.22, b_wt), (1.0, b_wt)])
        rbi, rbw = _damp_bone_influence(rbi, rbw, b_wt, b_wr, 0.45)  # v9: tassel hangs 0.3 m from its pivot -> keep the swing believable
        p_rib = e3d.MeshPart(f"spear_tassel_{ri}", rv, ru, rt, "crimson_ribbon", rbi, rbw)
        p_rib.sim_role = "cloth_tail"
        parts.append(p_rib)

    # --- BACK LEATHER QUIVER + 5 FEATHERED IRON THROWING JAVELINS (`chest` bone, 17.jpg!) ---
    q_bot = np.array([-0.06, 1.04, -0.145], np.float32)
    q_top = np.array([0.11, 1.37, -0.135], np.float32)
    qv, qu, qt = e3d.build_lofted_tube([
        (q_bot, 0.044, 0.044, 0.0, 0.0),
        (q_bot * 0.45 + q_top * 0.55, 0.056, 0.054, 0.55, 0.0),
        (q_top, 0.062, 0.058, 1.0, 0.0),
    ], n_seg=16)
    qbi, qbw = _single_weights(len(qv), b_ch)
    parts.append(e3d.MeshPart("back_quiver", qv, qu, qt, "quiver_leather", qbi, qbw))

    # 5 throwing javelins protruding cleanly out of upper quiver above left shoulder!
    q_dir = q_top - q_bot
    q_dir /= (np.linalg.norm(q_dir) + 1e-8)
    for ji, (ox, oz) in enumerate([(-0.022, -0.014), (0.0, -0.018), (0.022, -0.012), (-0.014, 0.014), (0.014, 0.016)]):
        p0 = q_top + np.array([ox, -0.06, oz], np.float32)
        p1 = p0 + q_dir * 0.24
        jv, ju, jt = e3d.build_lofted_tube([
            (p0, 0.006, 0.006, 0.0, 0.0),
            (p1, 0.006, 0.006, 0.85, 0.0),
            (p1 + q_dir * 0.055, 0.014, 0.004, 1.0, 0.0),
        ], n_seg=8)
        jbi, jbw = _single_weights(len(jv), b_ch)
        parts.append(e3d.MeshPart(f"quiver_jav_{ji}", jv, ju, jt, "valkyrie_silver", jbi, jbw))

    # Diagonal leather quiver harness strap hugging torso contour cleanly + crimson halter neck straps!
    st_pts = [
        (0.092, 1.335, 0.054),
        (0.025, 1.238, 0.116),
        (-0.048, 1.115, 0.104),
        (-0.098, 1.005, 0.052),
    ]
    stv, stu, stt = e3d.build_ribbon_strand(st_pts, [0.022, 0.024, 0.024, 0.022], normal_dir=(0, 0.1, 1), n_cross=5)
    stbi, stbw = _single_weights(len(stv), b_ch)
    parts.append(e3d.MeshPart("quiver_strap", stv, stu, stt, "dark_leather", stbi, stbw))

    return parts


def build_lim_dohee() -> e3d.RiggedCharacter3D:
    """Character 10: Lim Do-hee (임도희) — Crimson Lotus Spear Valkyrie (concept/17.jpg)."""
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("lim_dohee", "Lim Do-hee", skel)
    skin_rgb = (252, 232, 220)

    _add_face_expressions(
        ch, skin_rgb,
        iris_dark=(118, 22, 18), iris_main=(218, 66, 46), iris_glow=(255, 178, 128),
        brow_rgb=(146, 30, 26), lip_rgb=(218, 92, 96), lash_rgb=(36, 14, 16),
        blush_rgb=(248, 134, 142), rim_color=(1.0, 0.62, 0.52), eye_style="yeonhwa",
    )
    ch.add_material(e3d.MaterialSpec(
        name="skin", shader_type=0,
        base_color=(skin_rgb[0] / 255.0, skin_rgb[1] / 255.0, skin_rgb[2] / 255.0, 1.0),
        shadow_tint=(0.89, 0.75, 0.79), spec_color=(1.0, 0.96, 0.94),
        rim_color=(1.0, 0.66, 0.56), roughness=0.44, rim_strength=0.30,
        normal_strength=0.0, outline_weight=0.40, outline_color=(0.34, 0.18, 0.22), mat_group=1,
    ))
    hair_alb, hair_norm, _ = make_sai_hair_texture((184, 34, 34), (255, 118, 86), (92, 14, 20), tip_rgb=(218, 52, 42), seed=171)
    ch.add_material(e3d.MaterialSpec(
        name="hair_crimson", shader_type=1, albedo_img=hair_alb, normal_img=hair_norm,
        shadow_tint=(0.56, 0.24, 0.34), spec_color=(1.0, 0.86, 0.78),
        rim_color=(1.0, 0.66, 0.50), roughness=0.22, rim_strength=0.62,
        normal_strength=0.52, outline_weight=0.42, outline_color=(0.24, 0.06, 0.08), mat_group=2,
    ))
    cs_alb, cs_norm, cs_disp = make_crimson_valkyrie_suit_texture()
    ch.add_material(e3d.MaterialSpec(
        name="crimson_suit", shader_type=2, albedo_img=cs_alb, normal_img=cs_norm,
        shadow_tint=(0.52, 0.22, 0.34), spec_color=(1.0, 0.84, 0.84),
        rim_color=(1.0, 0.62, 0.52), roughness=0.32, rim_strength=0.58,
        normal_strength=0.46, outline_weight=0.52, outline_color=(0.22, 0.04, 0.08), mat_group=3,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="crimson_ribbon", shader_type=2,
        base_color=(0.74, 0.11, 0.16, 1.0), shadow_tint=(0.46, 0.14, 0.26),
        spec_color=(1.0, 0.76, 0.76), rim_color=(1.0, 0.56, 0.48),
        roughness=0.40, rim_strength=0.54, normal_strength=0.0,
        outline_weight=0.46, outline_color=(0.20, 0.04, 0.06), mat_group=4,
    ))
    pat_norm, pat_disp = make_patent_leather_maps()
    ch.add_material(e3d.MaterialSpec(
        name="dark_leather", shader_type=3, normal_img=pat_norm,
        base_color=(0.14, 0.11, 0.14, 1.0), shadow_tint=(0.38, 0.32, 0.46),
        spec_color=(0.94, 0.90, 0.96), rim_color=(1.0, 0.68, 0.58),
        roughness=0.14, rim_strength=0.72, normal_strength=0.42,
        outline_weight=0.54, outline_color=(0.06, 0.04, 0.08), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="quiver_leather", shader_type=2, normal_img=pat_norm,
        base_color=(0.36, 0.22, 0.16, 1.0), shadow_tint=(0.48, 0.34, 0.34),
        spec_color=(0.94, 0.84, 0.76), rim_color=(1.0, 0.74, 0.58),
        roughness=0.42, rim_strength=0.44, normal_strength=0.38,
        outline_weight=0.50, outline_color=(0.14, 0.08, 0.06), mat_group=6,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="ash_wood", shader_type=2,
        base_color=(0.23, 0.10, 0.09, 1.0), shadow_tint=(0.42, 0.24, 0.30),
        spec_color=(0.92, 0.82, 0.72), rim_color=(1.0, 0.76, 0.60),
        roughness=0.50, rim_strength=0.38, normal_strength=0.0,
        outline_weight=0.50, outline_color=(0.14, 0.08, 0.06), mat_group=7,
    ))
    bl_alb, bl_norm = make_blade_texture("naginata")
    ch.add_material(e3d.MaterialSpec(
        name="valkyrie_silver", shader_type=4, albedo_img=bl_alb, normal_img=bl_norm,
        shadow_tint=(0.48, 0.52, 0.66), spec_color=(1.0, 1.0, 1.0),
        rim_color=(1.0, 0.78, 0.68), roughness=0.10, metallic=0.94, rim_strength=0.78,
        normal_strength=0.54, outline_weight=0.56, outline_color=(0.10, 0.10, 0.18), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="valkyrie_brass", shader_type=4,
        base_color=(0.78, 0.58, 0.24, 1.0), shadow_tint=(0.50, 0.30, 0.22),
        spec_color=(1.0, 0.90, 0.66), rim_color=(1.0, 0.70, 0.46), roughness=0.22, metallic=0.85,
        rim_strength=0.60, normal_strength=0.0, outline_weight=0.50, outline_color=(0.24, 0.12, 0.06), mat_group=7,
    ))
    ch.add_material(e3d.MaterialSpec(
        name="ice_gem", shader_type=4,
        base_color=(0.42, 0.84, 1.0, 1.0), shadow_tint=(0.24, 0.52, 0.76),
        spec_color=(1.0, 1.0, 1.0), rim_color=(0.82, 0.96, 1.0),
        roughness=0.08, metallic=0.65, rim_strength=0.90, normal_strength=0.0,
        outline_weight=0.40, outline_color=(0.10, 0.22, 0.36), mat_group=8,
    ))

    def _lim_torso_mat(ri, ci):
        if ri >= 10:
            return "skin"  # Clean symmetric bare shoulders & collarbone neckline (17.jpg!)
        if ri == 9 and ci in (3, 4, 5, 11, 12, 13):
            return "skin"
        if ri == 0 and ci in (2, 3, 4, 5, 6, 10, 11, 12, 13, 14):
            return "skin"  # High-cut valkyrie hip arch!
        if ri == 1 and ci in (3, 4, 5, 11, 12, 13):
            return "skin"
        return "crimson_suit"

    body_cfg = dict(
        waist_c=0.89, bust_s=1.34, hip_s=1.09,
        torso_mat_fn=_lim_torso_mat,
        arm_mat_fn=lambda side, ri, n_ar, t_mid: "skin" if t_mid < 0.56 else "dark_leather",
        hand_mat_fn=lambda side: "skin",
        leg_mat_fn=lambda side, y_mid: "skin" if y_mid > 0.565 else "dark_leather",
        thigh_bulge=True,
        foot_mat="dark_leather",
        is_platform=False,
        heel_h=0.078,
    )
    for p in mesh_subd.build_unified_anime_body(
        skel, style="lim", subdiv_levels=2,
        disp_maps={"crimson_suit": (cs_disp, 0.0020), "dark_leather": (pat_disp, 0.0020)},
        body_cfg=body_cfg,
    ):
        ch.add_part(p)

    for p in build_pixiv_head_v5(skel, "face", "skin"):
        ch.add_part(p)
    for p in _scale_hair_parts_for_head(_build_lim_hair_and_circlet(skel)):
        ch.add_part(p)

    # Folded leather thigh-boot cuffs + 4 metallic silver side buckles along outer LEFT boot (17.jpg!)
    for side in (-1.0, 1.0):
        sn = "l" if side > 0 else "r"
        b_th = skel.name_to_idx[f"thigh_{sn}"]
        b_sh = skel.name_to_idx[f"shin_{sn}"]
        cv, cu, ct = e3d.build_lofted_tube([
            (np.array([side * 0.093, 0.542, 0.010], np.float32), 0.068, 0.072, 0.0, 0.0),
            (np.array([side * 0.093, 0.578, 0.012], np.float32), 0.076, 0.078, 1.0, 0.0),
        ], n_seg=22)
        cbi, cbw = _single_weights(len(cv), b_th)
        ch.add_part(e3d.MeshPart(f"lim_boot_cuff_{sn}", cv, cu, ct, "dark_leather", cbi, cbw))

    b_sh_l = skel.name_to_idx["shin_l"]
    for bi_i, by_b in enumerate([0.455, 0.375, 0.295, 0.215]):
        r_off = 0.146 if bi_i < 2 else (0.142 if bi_i == 2 else 0.130)
        bv, bu, bt = e3d.build_uv_sphere((r_off, by_b, -0.010), 0.012, 0.016, 0.018, n_u=10, n_v=8)
        bbi, bbw = _single_weights(len(bv), b_sh_l)
        ch.add_part(e3d.MeshPart(f"lim_buckle_l_{bi_i}", bv, bu, bt, "valkyrie_silver", bbi, bbw))

    # War-Spear + Back Leather Quiver w/ 5 Feathered Javelins!
    for p in _build_lim_spear_and_quiver(skel):
        ch.add_part(p)

    return ch
