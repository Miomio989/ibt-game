"""
Immortal Blades Tournament — Hi-Poly 3D Rigged Anime Character Models:
  1. Baek Yeon-hwa (백연화) — Crimson Bell Reaper (concept/characters.zip -> 1.png)
  2. Yoon Seol-rin (윤설린) — Obsidian Glaive Arbiter (concept/characters.zip -> 2.jpg)

Both models feature true asymmetrical anatomy/attire/weapons, sculpted anime heads with
multi-expression painted anime faces, tangent-space normal maps, displacement maps,
roughness/specular maps, and a 36-bone hierarchical skeletal rig with hair/cloth/weapon chains.
"""
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))
import engine3d as e3d


def create_humanoid_skeleton() -> e3d.Skeleton:
    """
    36-bone fighting-game humanoid rig (Y up, character faces +Z in bind pose).
    Anatomical Right = -X, Anatomical Left = +X.
    Total standing height ≈ 1.70 units (heels at y = 0.0, crown at y ≈ 1.68).
    """
    s = e3d.Skeleton()
    s.add_bone("pelvis", None, (0.0, 0.90, 0.0), (0.0, 0.98, 0.0))
    s.add_bone("spine_lower", "pelvis", (0.0, 0.98, 0.0), (0.0, 1.13, 0.0))
    s.add_bone("chest", "spine_lower", (0.0, 1.13, 0.0), (0.0, 1.35, 0.0))
    s.add_bone("neck", "chest", (0.0, 1.35, 0.0), (0.0, 1.43, 0.0))
    s.add_bone("head", "neck", (0.0, 1.43, 0.0), (0.0, 1.67, 0.0))

    # Hair dynamic secondary chains (attached to head)
    s.add_bone("hair_b1", "head", (0.0, 1.50, -0.09), (0.0, 1.24, -0.14))
    s.add_bone("hair_b2", "hair_b1", (0.0, 1.24, -0.14), (0.0, 0.98, -0.17))
    s.add_bone("hair_b3", "hair_b2", (0.0, 0.98, -0.17), (0.0, 0.72, -0.19))

    # Right Arm (Anatomical Right = -X)
    s.add_bone("shoulder_r", "chest", (-0.06, 1.32, 0.0), (-0.16, 1.31, 0.0))
    s.add_bone("upper_arm_r", "shoulder_r", (-0.16, 1.31, 0.0), (-0.24, 1.07, 0.0))
    s.add_bone("forearm_r", "upper_arm_r", (-0.24, 1.07, 0.0), (-0.28, 0.84, 0.04))
    s.add_bone("hand_r", "forearm_r", (-0.28, 0.84, 0.04), (-0.30, 0.75, 0.06))

    # Left Arm (Anatomical Left = +X)
    s.add_bone("shoulder_l", "chest", (0.06, 1.32, 0.0), (0.16, 1.31, 0.0))
    s.add_bone("upper_arm_l", "shoulder_l", (0.16, 1.31, 0.0), (0.24, 1.07, 0.0))
    s.add_bone("forearm_l", "upper_arm_l", (0.24, 1.07, 0.0), (0.28, 0.84, 0.04))
    s.add_bone("hand_l", "forearm_l", (0.28, 0.84, 0.04), (0.30, 0.75, 0.06))

    # Primary Weapon Socket (parented to right hand — NEVER swaps hands!)
    s.add_bone("weapon_root", "hand_r", (-0.28, 0.81, 0.05), (-0.28, 1.65, 0.05))
    s.add_bone("weapon_tassel", "weapon_root", (-0.28, 1.48, 0.05), (-0.28, 1.18, 0.05))

    # Right Leg (-X)
    s.add_bone("thigh_r", "pelvis", (-0.095, 0.88, 0.0), (-0.10, 0.49, 0.01))
    s.add_bone("shin_r", "thigh_r", (-0.10, 0.49, 0.01), (-0.10, 0.11, -0.02))
    s.add_bone("foot_r", "shin_r", (-0.10, 0.11, -0.02), (-0.10, 0.00, 0.12))

    # Left Leg (+X)
    s.add_bone("thigh_l", "pelvis", (0.095, 0.88, 0.0), (0.10, 0.49, 0.01))
    s.add_bone("shin_l", "thigh_l", (0.10, 0.49, 0.01), (0.10, 0.11, -0.02))
    s.add_bone("foot_l", "shin_l", (0.10, 0.11, -0.02), (0.10, 0.00, 0.12))

    # Skirt & Cloth Dynamic Chains (attached to pelvis)
    s.add_bone("skirt_f", "pelvis", (0.0, 0.87, 0.09), (0.0, 0.62, 0.14))
    s.add_bone("skirt_b", "pelvis", (0.0, 0.87, -0.09), (0.0, 0.62, -0.15))
    # Asymmetric left-hip crimson train (Yeon-hwa) / left coattail (Seol-rin)
    s.add_bone("cloth_l1", "pelvis", (0.13, 0.85, -0.04), (0.19, 0.54, -0.12))
    s.add_bone("cloth_l2", "cloth_l1", (0.19, 0.54, -0.12), (0.24, 0.22, -0.20))
    # Right coattail (Seol-rin)
    s.add_bone("cloth_r1", "pelvis", (-0.13, 0.85, -0.04), (-0.19, 0.54, -0.12))
    s.add_bone("cloth_r2", "cloth_r1", (-0.19, 0.54, -0.12), (-0.24, 0.22, -0.20))
    return s


# ---------- High-Craft Anime Face & Material Texture Painters ----------

def paint_anime_face_texture(
    skin_rgb=(250, 224, 210),
    iris_main=(210, 22, 42),
    iris_glow=(255, 118, 128),
    iris_dark=(72, 6, 16),
    brow_rgb=(45, 16, 22),
    lip_rgb=(218, 108, 116),
    expression="neutral",
) -> Image.Image:
    """
    Paint a 512x512 Pixiv/Danbooru-quality anime face UV texture.
    On our UV sphere, u=0.5 is dead center (+Z nose), v=0.5 is equator (eye line ~ v=0.47).
    Remember PIL y=0 is v=1 (top of head), y=512 is v=0 (chin).
    """
    S = 2
    W, H = 512 * S, 512 * S
    base = Image.new("RGBA", (W, H), (*skin_rgb, 255))
    cx = W // 2

    # 1. Soft translucent rosy anime cheek blush composited cleanly over opaque skin!
    blush_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(blush_layer)
    for side in (-1, 1):
        bx = cx + side * int(58 * S)
        by = int(288 * S)
        bd.ellipse([bx - 24 * S, by - 13 * S, bx + 24 * S, by + 13 * S], fill=(242, 118, 128, 74))
    blush_layer = blush_layer.filter(ImageFilter.GaussianBlur(radius=10 * S))
    img = Image.alpha_composite(base, blush_layer)

    # 2. Eyes, Lashes, Brows, Nose & Lips on a crisp alpha-composited overlay (never punches skin alpha!)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    eye_y = int(260 * S)
    eye_dx = int(42 * S)
    eye_w = int(29 * S)
    eye_h = int(21 * S)
    if expression == "attack":
        eye_h = int(17 * S)
    elif expression == "hurt":
        eye_h = int(14 * S)

    for side in (-1, 1):
        ex = cx + side * eye_dx
        # Smooth almond anime sclera
        pts_sclera = [
            (ex - side * eye_w, eye_y + int(3 * S)),
            (ex - side * int(eye_w * 0.50), eye_y - eye_h),
            (ex + side * int(eye_w * 0.45), eye_y - int(eye_h * 0.92)),
            (ex + side * eye_w, eye_y + int(1 * S)),
            (ex + side * int(eye_w * 0.42), eye_y + int(eye_h * 0.72)),
            (ex - side * int(eye_w * 0.50), eye_y + int(eye_h * 0.68)),
        ]
        # Build masked eye patch so sclera shadow & iris clip cleanly INSIDE the almond eye!
        eye_mask = Image.new("L", (W, H), 0)
        ImageDraw.Draw(eye_mask).polygon(pts_sclera, fill=255)
        eye_patch = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ed = ImageDraw.Draw(eye_patch)
        ed.polygon(pts_sclera, fill=(252, 248, 252, 255))
        # Subtle lavender-grey upper sclera shadow clipped strictly inside eye almond!
        ed.rectangle([ex - eye_w - 4, eye_y - eye_h - 4, ex + eye_w + 4, eye_y - int(eye_h * 0.30)], fill=(208, 198, 220, 145))

        # Detailed Multi-Ring Anime Jewel Iris
        ir_x = ex - side * int(2 * S)
        ir_y = eye_y + int(1 * S)
        ir_rx, ir_ry = int(15.5 * S), int(16.5 * S)
        ed.ellipse([ir_x - ir_rx, ir_y - ir_ry, ir_x + ir_rx, ir_y + ir_ry], fill=(*iris_dark, 255))
        ed.ellipse([ir_x - ir_rx + 3, ir_y - ir_ry + 3, ir_x + ir_rx - 3, ir_y + ir_ry - 3], fill=(*iris_main, 255))
        ed.ellipse([ir_x - int(ir_rx * 0.74), ir_y - int(ir_ry * 0.02), ir_x + int(ir_rx * 0.74), ir_y + int(ir_ry * 0.82)], fill=(*iris_glow, 235))
        ed.pieslice([ir_x - ir_rx + 2, ir_y - ir_ry + 2, ir_x + ir_rx - 2, ir_y + int(ir_ry * 0.32)], 180, 360, fill=(*iris_dark, 185))
        pr_x, pr_y = int(5.8 * S), int(7.2 * S)
        ed.ellipse([ir_x - pr_x, ir_y - pr_y, ir_x + pr_x, ir_y + pr_y], fill=(18, 10, 16, 255))
        # Twin luminous white anime catchlights
        ed.ellipse([ir_x - int(9.0 * S), ir_y - int(9.5 * S), ir_x - int(2.2 * S), ir_y - int(2.8 * S)], fill=(255, 255, 255, 255))
        ed.ellipse([ir_x + int(3.5 * S), ir_y + int(3.5 * S), ir_x + int(7.5 * S), ir_y + int(7.5 * S)], fill=(255, 248, 250, 235))

        ov.paste(eye_patch, (0, 0), eye_mask)

        # Lush arched anime upper eyelash with graceful winged corner
        lash_pts = [
            (ex - side * (eye_w + int(2 * S)), eye_y + int(3 * S)),
            (ex - side * int(eye_w * 0.52), eye_y - eye_h - int(3 * S)),
            (ex + side * int(eye_w * 0.48), eye_y - int(eye_h * 0.96) - int(3 * S)),
            (ex + side * (eye_w + int(9 * S)), eye_y - int(3 * S)),
            (ex + side * (eye_w + int(2 * S)), eye_y + int(3 * S)),
            (ex + side * int(eye_w * 0.44), eye_y - int(eye_h * 0.62)),
            (ex - side * int(eye_w * 0.48), eye_y - int(eye_h * 0.68)),
        ]
        d.polygon(lash_pts, fill=(20, 10, 16, 255))
        # Delicate double-eyelid crease line above eye
        d.line([
            (ex - side * int(eye_w * 0.70), eye_y - eye_h - int(6 * S)),
            (ex, eye_y - eye_h - int(9 * S)),
            (ex + side * int(eye_w * 0.78), eye_y - eye_h - int(4 * S)),
        ], fill=(138, 88, 84, 195), width=2 * S, joint="curve")
        # Subtle lower lash shadow accent
        d.line([
            (ex - side * int(eye_w * 0.45), eye_y + int(eye_h * 0.70)),
            (ex + side * int(eye_w * 0.56), eye_y + int(eye_h * 0.72)),
        ], fill=(76, 40, 46, 175), width=2 * S)

        # Expressive Anime Eyebrow
        brow_in_y = eye_y - eye_h - int(15 * S)
        brow_out_y = eye_y - eye_h - int(20 * S)
        if expression == "attack":
            brow_in_y += int(8 * S)
            brow_out_y -= int(3 * S)
        elif expression == "hurt":
            brow_in_y -= int(5 * S)
            brow_out_y += int(7 * S)
        elif expression == "victory":
            brow_out_y -= int(4 * S)
        d.line([
            (ex - side * int(eye_w * 0.80), brow_in_y),
            (ex + side * int(eye_w * 0.15), brow_out_y - int(2 * S)),
            (ex + side * int(eye_w * 1.02), brow_out_y + int(3 * S)),
        ], fill=(*brow_rgb, 245), width=int(4.0 * S), joint="curve")

    # Delicate anime nose shadow wedge
    ny = int(296 * S)
    d.polygon([
        (cx - 2 * S, ny - 6 * S),
        (cx + 3 * S, ny + 4 * S),
        (cx - 4 * S, ny + 3 * S),
    ], fill=(198, 148, 138, 175))

    # Refined anime lips / mouth per expression
    my = int(328 * S)
    if expression == "attack":
        d.polygon([
            (cx - 17 * S, my - 2 * S), (cx, my - 6 * S), (cx + 17 * S, my - 2 * S),
            (cx + 11 * S, my + 12 * S), (cx, my + 14 * S), (cx - 11 * S, my + 12 * S),
        ], fill=(142, 34, 52, 255), outline=(72, 20, 30, 255))
        d.rectangle([cx - 11 * S, my - 4 * S, cx + 11 * S, my], fill=(252, 248, 248, 255))
    elif expression == "hurt":
        d.rounded_rectangle([cx - 15 * S, my - 4 * S, cx + 15 * S, my + 7 * S], radius=4 * S, fill=(248, 242, 244, 255), outline=(92, 34, 42, 255), width=2 * S)
        d.line([(cx - 14 * S, my + 2 * S), (cx + 14 * S, my + 2 * S)], fill=(120, 68, 74, 210), width=2 * S)
    elif expression == "victory":
        d.line([
            (cx - 14 * S, my + 1 * S), (cx, my + 3 * S), (cx + 17 * S, my - 4 * S),
        ], fill=(118, 44, 54, 235), width=int(2.6 * S), joint="curve")
        d.ellipse([cx - 8 * S, my + 3 * S, cx + 8 * S, my + 7 * S], fill=(*lip_rgb, 175))
    else:
        d.polygon([
            (cx - 15 * S, my), (cx - 5 * S, my - 3 * S), (cx, my - 1 * S),
            (cx + 5 * S, my - 3 * S), (cx + 15 * S, my), (cx, my + 6 * S),
        ], fill=(*lip_rgb, 225))
        d.line([(cx - 14 * S, my), (cx, my + 1 * S), (cx + 14 * S, my)], fill=(108, 42, 50, 215), width=2 * S)
        d.ellipse([cx - 4 * S, my + 2 * S, cx + 4 * S, my + 5 * S], fill=(255, 226, 228, 175))

    final = Image.alpha_composite(img, ov).convert("RGB").convert("RGBA")
    return final.resize((512, 512), Image.Resampling.LANCZOS)


def make_fishnet_texture(w=256, h=256, skin_rgb=(250, 224, 210), line_alpha=215, tile_n=20) -> Tuple[Image.Image, Image.Image]:
    """Opaque skin base with crisp gothic black diamond fishnet mesh + normal map."""
    img = Image.new("RGBA", (w, h), (*skin_rgb, 255))
    d = ImageDraw.Draw(img, "RGBA")
    step = w / tile_n
    for i in range(-tile_n, tile_n * 2):
        x0 = i * step
        d.line([(x0, 0), (x0 + h, h)], fill=(18, 12, 16, line_alpha), width=2)
        d.line([(x0, 0), (x0 - h, h)], fill=(18, 12, 16, line_alpha), width=2)
    harr = 1.0 - (np.asarray(img.convert("L"), dtype=np.float32) / 255.0)
    norm = e3d.height_to_normal_map(harr, strength=2.6)
    return img, norm


def make_corset_texture(w=256, h=256) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """Crimson laced leather gothic corset with silver front eyelets, boning seams & normal/disp maps."""
    img = Image.new("RGBA", (w, h), (156, 18, 34, 255))
    d = ImageDraw.Draw(img, "RGBA")
    # Vertical dark boning seam panels around circumference (front is u=0.25 -> x=64 in lofted tube where +Z is theta=pi/2!)
    for bi in range(12):
        bx = int((bi / 12.0) * w)
        d.line([(bx, 0), (bx, h)], fill=(62, 8, 16, 220), width=4)
        d.line([(bx + 3, 0), (bx + 3, h)], fill=(198, 44, 62, 140), width=2)
    # Front placket & silver hook-and-eye clasps at u=0.25 (+Z front)
    fx = w // 4
    d.rectangle([fx - 14, 0, fx + 14, h], fill=(116, 12, 24, 255), outline=(42, 6, 12, 255), width=2)
    for yi in range(18, h - 14, 28):
        # Silver eyelets + crisscross crimson/silver lacing
        d.ellipse([fx - 10, yi - 4, fx - 2, yi + 4], fill=(224, 228, 236, 255), outline=(48, 48, 58, 255))
        d.ellipse([fx + 2, yi - 4, fx + 10, yi + 4], fill=(224, 228, 236, 255), outline=(48, 48, 58, 255))
        d.line([(fx - 6, yi), (fx + 6, yi + 14)], fill=(215, 220, 230, 220), width=2)
        d.line([(fx + 6, yi), (fx - 6, yi + 14)], fill=(215, 220, 230, 220), width=2)
    # Top and bottom black lace trim
    d.rectangle([0, 0, w, 12], fill=(24, 16, 20, 255))
    d.rectangle([0, h - 12, w, h], fill=(24, 16, 20, 255))
    disp, norm = e3d.make_leather_maps(w, h, seam_cols=12)
    return img, disp, norm


def make_blazer_texture(w=256, h=256) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """
    Yoon Seol-rin's tailored charcoal-obsidian Gothic officer blazer:
    White shirt + black tie V-opening at front (+Z -> u=0.25),
    peaked lapels, buttons, and ASYMMETRICAL crimson clan crest ONLY on her anatomical LEFT chest (+X -> u=0.14)!
    """
    img = Image.new("RGBA", (w, h), (44, 44, 54, 255))
    d = ImageDraw.Draw(img, "RGBA")
    # Subtle tailored vertical seam panels
    for si in range(8):
        sx = int(si * w / 8)
        d.line([(sx, 0), (sx, h)], fill=(28, 28, 36, 170), width=2)

    # Front center is u = 0.25 (theta = pi/2 -> +Z), left chest (+X, +Z) is u ≈ 0.15!
    fx = w // 4
    # Crisp white collared shirt V-panel + black tie down center front
    v_poly = [(fx - 26, 0), (fx + 26, 0), (fx, int(h * 0.50))]
    d.polygon(v_poly, fill=(242, 240, 238, 255))
    # Black necktie
    d.polygon([
        (fx - 7, 0), (fx + 7, 0), (fx + 4, 24),
        (fx + 9, int(h * 0.46)), (fx, int(h * 0.52)), (fx - 9, int(h * 0.46)), (fx - 4, 24)
    ], fill=(24, 24, 30, 255), outline=(64, 64, 78, 180))
    # Peaked dark blazer lapels
    d.polygon([(fx - 26, 0), (fx - 40, 12), (fx - 22, int(h * 0.30)), (fx, int(h * 0.52)), (fx - 6, int(h * 0.52))],
              fill=(34, 34, 44, 255), outline=(74, 74, 90, 200))
    d.polygon([(fx + 26, 0), (fx + 40, 12), (fx + 22, int(h * 0.30)), (fx, int(h * 0.52)), (fx + 6, int(h * 0.52))],
              fill=(34, 34, 44, 255), outline=(74, 74, 90, 200))
    # Double blazer buttons
    for by in (int(h * 0.58), int(h * 0.72)):
        d.ellipse([fx - 4, by - 4, fx + 4, by + 4], fill=(22, 22, 28, 255), outline=(140, 144, 160, 220))

    # ASYMMETRICAL CRIMSON CLAN CREST on anatomical LEFT breast (+X side -> theta ~ 0.25*pi -> u = 0.14)!
    cx_crest, cy_crest = int(w * 0.145), int(h * 0.32)
    d.polygon([
        (cx_crest, cy_crest - 12), (cx_crest + 10, cy_crest),
        (cx_crest, cy_crest + 12), (cx_crest - 10, cy_crest)
    ], fill=(176, 24, 44, 255), outline=(232, 82, 98, 255))
    d.line([(cx_crest - 8, cy_crest - 6), (cx_crest + 8, cy_crest + 6)], fill=(250, 165, 165, 220), width=2)
    d.line([(cx_crest + 8, cy_crest - 6), (cx_crest - 8, cy_crest + 6)], fill=(250, 165, 165, 220), width=2)

    # Lower pocket flap trims
    for px in (int(w * 0.15), int(w * 0.35)):
        d.rectangle([px - 14, int(h * 0.76), px + 14, int(h * 0.80)], fill=(30, 30, 38, 255), outline=(88, 88, 104, 200))

    disp, norm = e3d.make_fabric_maps(w, h, fold_freq=6.0, weave_amp=0.05, seed=21)
    return img, disp, norm


def make_pleated_skirt_texture(w=256, h=256) -> Tuple[Image.Image, Image.Image, Image.Image]:
    """Crisp ivory-cream box-pleated skirt with deep shadow folds & pleated normal/disp map."""
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    pleat = 0.5 + 0.5 * np.cos(u * 16.0 * 2.0 * np.pi)
    shade = 0.78 + 0.22 * (pleat ** 0.7)
    # Subtle warm ivory color + delicate dark horizontal trim near hem
    r = np.clip(236 * shade, 0, 255)
    g = np.clip(228 * shade, 0, 255)
    b = np.clip(218 * shade, 0, 255)
    rgb = np.stack([r, g, b, np.full_like(r, 255)], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, "RGBA")
    hfield = np.clip(0.35 + 0.65 * pleat * (0.4 + 0.6 * v), 0.0, 1.0)
    disp = Image.fromarray((hfield * 255).astype(np.uint8), "L")
    norm = e3d.height_to_normal_map(hfield, strength=5.0)
    return img, disp, norm


def make_tattered_crimson_train_texture(w=256, h=256) -> Tuple[Image.Image, Image.Image]:
    """Dramatic tattered Gothic crimson skirt train with jagged alpha hem (cutout) & silk folds."""
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]  # v=0 top, v=1 bottom hem
    # Rich crimson-to-dark-wine vertical gradient with velvet folds
    fold = 0.5 + 0.5 * np.sin(u * 9 * 2 * np.pi + 0.6 * np.sin(v * 3 * np.pi))
    r = np.clip((188 - 55 * v) * (0.75 + 0.30 * fold), 0, 255)
    g = np.clip((18 + 8 * (1 - v)) * (0.7 + 0.3 * fold), 0, 255)
    b = np.clip((36 + 12 * v) * (0.7 + 0.3 * fold), 0, 255)
    # Jagged gothic tattered silhouette along bottom edge
    tatter_line = 0.76 + 0.14 * np.sin(u * 11 * math.pi) + 0.08 * np.sin(u * 29 * math.pi + 1.2)
    alpha = np.where(v < tatter_line, 255, 0).astype(np.uint8)
    # Dark charred edge along tatters
    edge_band = np.clip(1.0 - np.abs(v - tatter_line) * 18.0, 0.0, 1.0)
    r = np.clip(r * (1.0 - 0.55 * edge_band), 0, 255)
    rgba = np.stack([r, g, b, alpha], axis=-1).astype(np.uint8)
    norm = e3d.height_to_normal_map(fold * (1.0 - 0.3 * v), strength=3.5)
    return Image.fromarray(rgba, "RGBA"), norm


def make_blade_texture(w=256, h=128, obsidian_spine=True) -> Tuple[Image.Image, Image.Image]:
    """Brushed mirror-steel blade bevel with optional dark obsidian spine & fuller normal map."""
    u = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    if obsidian_spine:
        # Baek Yeon-hwa's black-and-mirror-silver scythe blade (matching 1.png!)
        edge = np.clip((v - 0.42) / 0.18, 0.0, 1.0)
        r = 26 + 218 * edge
        g = 24 + 220 * edge
        b = 32 + 216 * edge
    else:
        # Yoon Seol-rin's gleaming Japanese/Korean folded-steel naginata blade
        edge = np.clip((v - 0.30) / 0.30, 0.0, 1.0)
        hamon = 0.04 * np.sin(u * 26 * np.pi)
        r = 152 + 98 * np.clip(edge + hamon, 0, 1)
        g = 158 + 94 * np.clip(edge + hamon, 0, 1)
        b = 172 + 82 * np.clip(edge + hamon, 0, 1)
    brush = 0.94 + 0.06 * np.sin(u * 90 * np.pi + v * 12)
    rb = np.clip(r * brush, 0, 255)
    gb = np.clip(g * brush, 0, 255)
    bb = np.clip(b * brush, 0, 255)
    rgba = np.stack([rb, gb, bb, np.full_like(rb, 255)], axis=-1).astype(np.uint8)
    hfield = np.broadcast_to(np.clip(0.5 + 0.4 * np.sin(v * math.pi), 0, 1), (h, w))
    norm = e3d.height_to_normal_map(hfield, strength=2.4)
    return Image.fromarray(rgba, "RGBA"), norm


# ---------- Shared Smooth Humanoid Sculpting Helpers ----------

def skin_weights_by_y(pos: np.ndarray, bone_chain: List[Tuple[float, int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth linear-blend skinning weights along Y height between ordered (y_coord, bone_idx) knots."""
    n = len(pos)
    bi = np.zeros((n, 4), dtype=np.int32)
    bw = np.zeros((n, 4), dtype=np.float32)
    ys = pos[:, 1]
    for i in range(n):
        y = ys[i]
        if y <= bone_chain[0][0]:
            bi[i, 0], bw[i, 0] = bone_chain[0][1], 1.0
        elif y >= bone_chain[-1][0]:
            bi[i, 0], bw[i, 0] = bone_chain[-1][1], 1.0
        else:
            for k in range(len(bone_chain) - 1):
                y0, b0 = bone_chain[k]
                y1, b1 = bone_chain[k + 1]
                if y0 <= y <= y1:
                    t = (y - y0) / max(1e-5, y1 - y0)
                    # Smoothstep transition around joints so limbs bend organically
                    t = t * t * (3.0 - 2.0 * t)
                    bi[i, 0], bw[i, 0] = b0, 1.0 - t
                    bi[i, 1], bw[i, 1] = b1, t
                    break
    return bi, bw


def single_bone_weights(n: int, bidx: int) -> Tuple[np.ndarray, np.ndarray]:
    bi = np.zeros((n, 4), dtype=np.int32)
    bw = np.zeros((n, 4), dtype=np.float32)
    bi[:, 0] = bidx
    bw[:, 0] = 1.0
    return bi, bw


def build_sculpted_anime_head(skel: e3d.Skeleton, head_mat: str) -> e3d.MeshPart:
    """Hi-poly sculpted anime female head with delicate tapered jaw, chin, and subtle nose bridge."""
    def head_deform(x, y, z, u, v):
        # Soft tapered anime V-jaw & pointed chin below equator (y < 0)
        if y < 0.0:
            t = min(1.0, abs(y) / 0.125)
            narrow = 1.0 - 0.34 * (t ** 1.35)
            x *= narrow
            # Chin gently protrudes slightly forward
            if z > 0.0:
                z *= (1.0 - 0.16 * (t ** 1.5))
                z += 0.008 * (t ** 2.0) * max(0.0, 1.0 - abs(x) / 0.06)
        # Subtle delicate anime nose bridge at front center
        if z > 0.04 and -0.045 < y < 0.025 and abs(x) < 0.024:
            nx_f = math.cos((x / 0.024) * math.pi * 0.5)
            ny_f = math.sin(((y + 0.045) / 0.070) * math.pi)
            z += 0.015 * (nx_f ** 1.5) * (ny_f ** 1.4)
        # Slight cheek fullness
        if z > 0.02 and -0.06 < y < 0.01:
            z += 0.005 * math.exp(-((abs(x) - 0.048) ** 2) / 0.0012)
        return x, y, z

    v, u, t = e3d.build_uv_sphere((0.0, 1.545, 0.010), 0.102, 0.122, 0.108, n_u=36, n_v=26, deform_fn=head_deform)
    bi, bw = single_bone_weights(len(v), skel.name_to_idx["head"])
    # Subtle soft AO under chin
    ao = np.clip(0.85 + 0.15 * ((v[:, 1] - 1.42) / 0.24), 0.72, 1.0).astype(np.float32)
    return e3d.MeshPart("head_anime", v, u, t, head_mat, bi, bw, ao=ao)


def build_feminine_torso(skel: e3d.Skeleton, mat_upper: str, mat_lower: str, bust_scale: float = 1.0):
    """Sculpted female neck + upper chest + hourglass waist/corset/blazer torso."""
    def torso_profile(th, ri, n_rings):
        # Feminine silhouette: wider shoulders/hips, subtle sculpted bust projection on +Z (st > 0)
        ct, st = math.cos(th), math.sin(th)
        sx, sz = 1.0, 1.0
        # Subtle spine hollow at back (st < 0)
        if st < -0.2:
            sz *= 0.90
        return sx, sz

    # Neck
    neck_rings = [
        (np.array([0.0, 1.33, -0.005]), 0.056, 0.052, 0.0, 0.0),
        (np.array([0.0, 1.39, 0.000]), 0.046, 0.046, 0.5, 0.0),
        (np.array([0.0, 1.45, 0.005]), 0.045, 0.046, 1.0, 0.0),
    ]
    vn, un, tn = e3d.build_lofted_tube(neck_rings, n_seg=20)
    bin_, bwn = skin_weights_by_y(vn, [
        (1.33, skel.name_to_idx["chest"]),
        (1.39, skel.name_to_idx["neck"]),
        (1.45, skel.name_to_idx["head"]),
    ])
    neck_part = e3d.MeshPart("neck", vn, un, tn, mat_upper, bin_, bwn)

    # Main Torso (pelvis y=0.86 to shoulders y=1.35)
    rings = [
        (np.array([0.0, 0.85, 0.000]), 0.148, 0.106, 0.00, 0.010),
        (np.array([0.0, 0.91, 0.000]), 0.152, 0.108, 0.12, 0.012),
        (np.array([0.0, 0.98, 0.002]), 0.118, 0.088, 0.28, 0.006),
        (np.array([0.0, 1.05, 0.004]), 0.100, 0.078, 0.44, 0.005),  # Hourglass cinched waist
        (np.array([0.0, 1.12, 0.006]), 0.116, 0.088, 0.60, 0.020 * bust_scale),
        (np.array([0.0, 1.19, 0.010]), 0.132, 0.096, 0.74, 0.056 * bust_scale),  # Sculpted bust apex
        (np.array([0.0, 1.26, 0.006]), 0.140, 0.092, 0.86, 0.028 * bust_scale),
        (np.array([0.0, 1.32, 0.000]), 0.156, 0.076, 0.94, 0.006),  # Collarbone / shoulder line
        (np.array([0.0, 1.35, -0.004]), 0.072, 0.056, 1.00, 0.000),
    ]
    vt, ut, tt = e3d.build_lofted_tube(rings, n_seg=32, profile_fn=torso_profile)
    # Sculpt subtle dual-cup anatomical bust cleavage contour on +Z chest area
    for i in range(len(vt)):
        x, y, z = vt[i]
        if 1.12 <= y <= 1.28 and z > 0.04:
            yf = math.sin(((y - 1.12) / 0.16) * math.pi)
            cup_l = math.exp(-((x - 0.062) ** 2) / 0.0022)
            cup_r = math.exp(-((x + 0.062) ** 2) / 0.0022)
            cleave = math.exp(-(x ** 2) / 0.0006)
            vt[i, 2] += (0.036 * bust_scale * (cup_l + cup_r) - 0.016 * cleave) * yf

    bit, bwt = skin_weights_by_y(vt, [
        (0.88, skel.name_to_idx["pelvis"]),
        (1.03, skel.name_to_idx["spine_lower"]),
        (1.22, skel.name_to_idx["chest"]),
    ])
    torso_part = e3d.MeshPart("torso_main", vt, ut, tt, mat_lower, bit, bwt, disp_scale=0.004)
    return neck_part, torso_part


def build_arm_mesh(
    skel: e3d.Skeleton,
    side: int,  # -1 = anatomical RIGHT (-X), +1 = anatomical LEFT (+X)
    mat_upper: str,
    mat_forearm: str,
    mat_hand: str,
    puff_sleeve: bool = False,
    blazer_sleeve: bool = False,
) -> List[e3d.MeshPart]:
    """Smoothly sculpted feminine arm with distinct upper sleeve, forearm/opera glove, and sculpted hand."""
    sx = float(side)
    suffix = "r" if side < 0 else "l"
    b_sh = skel.name_to_idx[f"shoulder_{suffix}"]
    b_ua = skel.name_to_idx[f"upper_arm_{suffix}"]
    b_fa = skel.name_to_idx[f"forearm_{suffix}"]
    b_ha = skel.name_to_idx[f"hand_{suffix}"]

    parts = []
    # Upper arm (shoulder -> elbow)
    if puff_sleeve:
        # Baek Yeon-hwa's Gothic Victorian puffy short right sleeve!
        ua_rings = [
            (np.array([sx * 0.155, 1.32, 0.00]), 0.056, 0.056, 0.00, 0.0),
            (np.array([sx * 0.185, 1.28, 0.00]), 0.082, 0.080, 0.25, 0.0),
            (np.array([sx * 0.205, 1.22, 0.00]), 0.076, 0.074, 0.55, 0.0),
            (np.array([sx * 0.215, 1.17, 0.00]), 0.044, 0.044, 0.78, 0.0),
            (np.array([sx * 0.238, 1.07, 0.00]), 0.036, 0.036, 1.00, 0.0),
        ]
        # Bare skin lower bicep below puff cuff -> separate part
        puff_v, puff_u, puff_t = e3d.build_lofted_tube(ua_rings[:4], n_seg=24)
        bi, bw = skin_weights_by_y(puff_v, [(1.17, b_ua), (1.32, b_sh)])
        parts.append(e3d.MeshPart(f"arm_puff_{suffix}", puff_v, puff_u, puff_t, mat_upper, bi, bw, disp_scale=0.004))

        # Exposed bare upper arm skin between puff cuff (y=1.18) and forearm glove (y=0.96)
        bare_rings = [
            (np.array([sx * 0.212, 1.19, 0.00]), 0.040, 0.040, 0.00, 0.0),
            (np.array([sx * 0.238, 1.07, 0.01]), 0.035, 0.035, 0.50, 0.0),
            (np.array([sx * 0.258, 0.96, 0.025]), 0.033, 0.033, 1.00, 0.0),
        ]
        bv, bu, bt = e3d.build_lofted_tube(bare_rings, n_seg=20)
        bi2, bw2 = skin_weights_by_y(bv, [(0.96, b_fa), (1.07, b_ua), (1.19, b_ua)])
        parts.append(e3d.MeshPart(f"arm_skin_{suffix}", bv, bu, bt, "skin", bi2, bw2))

        # Short glossy black wrist-to-mid-forearm glove
        gl_rings = [
            (np.array([sx * 0.256, 0.97, 0.024]), 0.036, 0.036, 0.0, 0.0),
            (np.array([sx * 0.276, 0.85, 0.040]), 0.028, 0.026, 1.0, 0.0),
        ]
        gv, gu, gt = e3d.build_lofted_tube(gl_rings, n_seg=20)
        bi3, bw3 = skin_weights_by_y(gv, [(0.85, b_ha), (0.97, b_fa)])
        parts.append(e3d.MeshPart(f"arm_glove_{suffix}", gv, gu, gt, mat_forearm, bi3, bw3))
    else:
        r_top = 0.056 if blazer_sleeve else 0.045
        r_mid = 0.046 if blazer_sleeve else 0.038
        r_elb = 0.041 if blazer_sleeve else 0.034
        r_wri = 0.035 if blazer_sleeve else 0.026
        ua_rings = [
            (np.array([sx * 0.155, 1.315, 0.00]), r_top, r_top, 0.00, 0.0),
            (np.array([sx * 0.195, 1.205, 0.00]), r_mid, r_mid, 0.45, 0.0),
            (np.array([sx * 0.238, 1.075, 0.005]), r_elb, r_elb, 1.00, 0.0),
        ]
        uv, uu, ut = e3d.build_lofted_tube(ua_rings, n_seg=20)
        bi, bw = skin_weights_by_y(uv, [(1.075, b_ua), (1.315, b_sh)])
        parts.append(e3d.MeshPart(f"upper_arm_{suffix}", uv, uu, ut, mat_upper, bi, bw))

        # Forearm (elbow -> wrist) — opera glove on Yeon-hwa's left arm extends above elbow!
        fa_top_y = 1.145 if (not blazer_sleeve and mat_forearm != "skin") else 1.080
        fa_rings = [
            (np.array([sx * (0.215 if fa_top_y > 1.1 else 0.236), fa_top_y, 0.005]), r_elb * 1.04, r_elb * 1.04, 0.0, 0.0),
            (np.array([sx * 0.258, 0.96, 0.022]), (r_elb + r_wri) * 0.52, (r_elb + r_wri) * 0.50, 0.5, 0.0),
            (np.array([sx * 0.278, 0.84, 0.040]), r_wri, r_wri * 0.92, 1.0, 0.0),
        ]
        fv, fu, ft = e3d.build_lofted_tube(fa_rings, n_seg=20)
        bi2, bw2 = skin_weights_by_y(fv, [(0.84, b_ha), (0.98, b_fa), (fa_top_y, b_ua)])
        parts.append(e3d.MeshPart(f"forearm_{suffix}", fv, fu, ft, mat_forearm, bi2, bw2))

    # Sculpted Hand (slender palm + curled fingers)
    hv, hu, ht = e3d.build_uv_sphere((sx * 0.288, 0.795, 0.048), 0.026, 0.046, 0.022, n_u=14, n_v=12)
    bi_h, bw_h = single_bone_weights(len(hv), b_ha)
    parts.append(e3d.MeshPart(f"hand_{suffix}", hv, hu, ht, mat_hand, bi_h, bw_h))
    return parts


def build_leg_mesh(
    skel: e3d.Skeleton,
    side: int,
    mat_upper_thigh: str,
    mat_stocking_or_boot: str,
    mat_shoe: str,
    boot_top_y: float = 0.65,
    platform_heel: bool = True,
) -> List[e3d.MeshPart]:
    """
    Long graceful anime female leg (hip y=0.88 -> knee y=0.49 -> ankle y=0.11 -> high-heeled foot y=0.0).
    Supports fishnet thighs + patent thigh-high boots (Yeon-hwa) OR bare upper thigh + sheer stockings + heeled loafers (Seol-rin).
    """
    sx = float(side)
    suffix = "r" if side < 0 else "l"
    b_pe = skel.name_to_idx["pelvis"]
    b_th = skel.name_to_idx[f"thigh_{suffix}"]
    b_sh = skel.name_to_idx[f"shin_{suffix}"]
    b_ft = skel.name_to_idx[f"foot_{suffix}"]

    parts = []
    # Upper thigh section (hip down to boot_top_y)
    ut_rings = [
        (np.array([sx * 0.095, 0.89, 0.000]), 0.088, 0.088, 0.00, 0.008),
        (np.array([sx * 0.098, 0.78, 0.004]), 0.082, 0.084, 0.45, 0.006),
        (np.array([sx * 0.100, boot_top_y - 0.01, 0.008]), 0.068, 0.070, 1.00, 0.004),
    ]
    v1, u1, t1 = e3d.build_lofted_tube(ut_rings, n_seg=24)
    bi1, bw1 = skin_weights_by_y(v1, [(boot_top_y, b_th), (0.89, b_pe)])
    parts.append(e3d.MeshPart(f"thigh_upper_{suffix}", v1, u1, t1, mat_upper_thigh, bi1, bw1))

    # Lower thigh -> knee -> graceful calf -> slender ankle (boot or sheer stocking)
    r_top = 0.072 if platform_heel else 0.069
    low_rings = [
        (np.array([sx * 0.100, boot_top_y + 0.005, 0.008]), r_top, r_top, 0.00, 0.004),
        (np.array([sx * 0.100, 0.56, 0.010]), 0.058, 0.060, 0.22, 0.004),
        (np.array([sx * 0.100, 0.49, 0.012]), 0.049, 0.051, 0.36, 0.005),  # Knee
        (np.array([sx * 0.100, 0.36, -0.006]), 0.054, 0.058, 0.60, -0.010),  # Sculpted calf curve
        (np.array([sx * 0.100, 0.21, -0.014]), 0.039, 0.042, 0.84, -0.004),
        (np.array([sx * 0.100, 0.11, -0.018]), 0.033, 0.036, 1.00, 0.000),  # Ankle
    ]
    v2, u2, t2 = e3d.build_lofted_tube(low_rings, n_seg=24)
    bi2, bw2 = skin_weights_by_y(v2, [(0.11, b_ft), (0.36, b_sh), (0.50, b_th), (boot_top_y, b_th)])
    parts.append(e3d.MeshPart(f"leg_lower_{suffix}", v2, u2, t2, mat_stocking_or_boot, bi2, bw2))

    # Sculpted High-Heeled Boot / Loafer Foot (resting cleanly at y = 0.000!)
    # Forefoot / toe box
    fv, fu, ft = e3d.build_uv_sphere((sx * 0.100, 0.036, 0.052), 0.036, 0.034, 0.088, n_u=18, n_v=14)
    fv[:, 1] = np.maximum(fv[:, 1], 0.002)
    bi_f, bw_f = single_bone_weights(len(fv), b_ft)
    parts.append(e3d.MeshPart(f"foot_shoe_{suffix}", fv, fu, ft, mat_shoe, bi_f, bw_f))

    # Sculpted heel block / stiletto heel touching y = 0.0
    heel_w = 0.032 if platform_heel else 0.026
    hv, hu, ht = e3d.build_box((sx * 0.100, 0.048, -0.026), (heel_w, 0.094, 0.032))
    bi_h, bw_h = single_bone_weights(len(hv), b_ft)
    parts.append(e3d.MeshPart(f"foot_heel_{suffix}", hv, hu, ht, mat_shoe, bi_h, bw_h))
    return parts


# ---------- CHARACTER 1: BAEK YEON-HWA (백연화 — 1.png) ----------

def _build_baek_base() -> e3d.RiggedCharacter3D:
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("baek_yeonhwa", "Baek Yeon-hwa", skel)

    skin_rgb = (250, 224, 212)
    # Multi-expression painted anime faces
    face_neutral = paint_anime_face_texture(skin_rgb, (212, 22, 42), (255, 118, 128), (74, 6, 16), (44, 14, 20), (218, 96, 108), "neutral")
    face_attack = paint_anime_face_texture(skin_rgb, (226, 18, 38), (255, 134, 134), (74, 6, 16), (44, 14, 20), (218, 96, 108), "attack")
    face_hurt = paint_anime_face_texture(skin_rgb, (198, 28, 46), (250, 120, 128), (74, 6, 16), (44, 14, 20), (218, 96, 108), "hurt")
    face_victory = paint_anime_face_texture(skin_rgb, (218, 24, 44), (255, 132, 138), (74, 6, 16), (44, 14, 20), (218, 96, 108), "victory")

    fishnet_img, fishnet_norm = make_fishnet_texture(256, 256, skin_rgb=skin_rgb, line_alpha=215, tile_n=22)
    corset_img, corset_disp, corset_norm = make_corset_texture(256, 256)
    train_img, train_norm = make_tattered_crimson_train_texture(256, 256)
    hair_disp, hair_norm = e3d.make_hair_normal_map(256, 256, strands=44)
    leather_disp, leather_norm = e3d.make_leather_maps(256, 256, seam_cols=6)
    cloth_disp, cloth_norm = e3d.make_fabric_maps(256, 256, fold_freq=7.0, weave_amp=0.05, seed=7)
    blade_img, blade_norm = make_blade_texture(256, 128, obsidian_spine=True)

    # Materials
    ch.add_material(e3d.MaterialSpec(
        "skin", shader_type=0, base_color=(0.98, 0.88, 0.83, 1.0),
        shadow_tint=(0.76, 0.56, 0.62), rim_color=(1.0, 0.78, 0.68), rim_strength=0.35,
        outline_weight=0.58, outline_color=(0.30, 0.14, 0.16), mat_group=1
    ))
    for expr_name, fimg in [("face", face_neutral), ("face_attack", face_attack), ("face_hurt", face_hurt), ("face_victory", face_victory)]:
        ch.add_material(e3d.MaterialSpec(
            expr_name, shader_type=0, albedo_img=fimg, base_color=(1.0, 1.0, 1.0, 1.0),
            shadow_tint=(0.82, 0.66, 0.72), rim_color=(1.0, 0.82, 0.76), rim_strength=0.26,
            outline_weight=0.42, outline_color=(0.28, 0.13, 0.16), mat_group=1
        ))
    ch.add_material(e3d.MaterialSpec(
        "fishnet_skin", shader_type=0, albedo_img=fishnet_img, normal_img=fishnet_norm,
        shadow_tint=(0.72, 0.54, 0.60), rim_color=(1.0, 0.74, 0.66), rim_strength=0.32,
        outline_weight=0.55, outline_color=(0.22, 0.10, 0.14), mat_group=2
    ))
    ch.add_material(e3d.MaterialSpec(
        "hair_black", shader_type=1, base_color=(0.11, 0.09, 0.14, 1.0),
        shadow_tint=(0.35, 0.28, 0.50), spec_color=(0.88, 0.76, 0.98),
        rim_color=(0.96, 0.52, 0.58), rim_strength=0.52, normal_img=hair_norm, disp_img=hair_disp,
        outline_weight=0.65, outline_color=(0.06, 0.04, 0.09), mat_group=3
    ))
    ch.add_material(e3d.MaterialSpec(
        "hair_crimson", shader_type=1, base_color=(0.56, 0.10, 0.17, 1.0),
        shadow_tint=(0.42, 0.14, 0.30), spec_color=(1.0, 0.66, 0.70),
        rim_color=(1.0, 0.58, 0.44), rim_strength=0.56, normal_img=hair_norm, disp_img=hair_disp,
        outline_weight=0.65, outline_color=(0.18, 0.04, 0.08), mat_group=4
    ))
    ch.add_material(e3d.MaterialSpec(
        "crimson_corset", shader_type=3, albedo_img=corset_img, normal_img=corset_norm, disp_img=corset_disp,
        shadow_tint=(0.45, 0.18, 0.32), spec_color=(1.0, 0.80, 0.82), roughness=0.32,
        rim_color=(1.0, 0.62, 0.42), rim_strength=0.48, outline_weight=0.68, outline_color=(0.16, 0.04, 0.07), mat_group=5
    ))
    ch.add_material(e3d.MaterialSpec(
        "gothic_black_cloth", shader_type=2, base_color=(0.12, 0.10, 0.14, 1.0),
        shadow_tint=(0.36, 0.30, 0.50), normal_img=cloth_norm, disp_img=cloth_disp,
        rim_color=(0.94, 0.56, 0.50), rim_strength=0.46, outline_weight=0.68, outline_color=(0.05, 0.04, 0.08), mat_group=6
    ))
    ch.add_material(e3d.MaterialSpec(
        "patent_leather", shader_type=3, base_color=(0.10, 0.09, 0.12, 1.0),
        shadow_tint=(0.36, 0.30, 0.52), spec_color=(0.96, 0.90, 1.0), roughness=0.14,
        normal_img=leather_norm, disp_img=leather_disp,
        rim_color=(0.94, 0.68, 0.76), rim_strength=0.65, outline_weight=0.72, outline_color=(0.04, 0.03, 0.07), mat_group=7
    ))
    ch.add_material(e3d.MaterialSpec(
        "crimson_ribbon", shader_type=2, base_color=(0.76, 0.11, 0.21, 1.0),
        shadow_tint=(0.44, 0.14, 0.28), spec_color=(1.0, 0.76, 0.78), roughness=0.36,
        normal_img=cloth_norm, rim_color=(1.0, 0.64, 0.46), rim_strength=0.45,
        outline_weight=0.65, outline_color=(0.20, 0.04, 0.08), mat_group=8
    ))
    ch.add_material(e3d.MaterialSpec(
        "crimson_train", shader_type=2, albedo_img=train_img, normal_img=train_norm,
        shadow_tint=(0.45, 0.15, 0.30), spec_color=(1.0, 0.72, 0.72), roughness=0.42,
        rim_color=(1.0, 0.58, 0.38), rim_strength=0.52, outline_weight=0.65, outline_color=(0.22, 0.04, 0.08), mat_group=9
    ))
    ch.add_material(e3d.MaterialSpec(
        "scythe_gold", shader_type=4, base_color=(0.88, 0.70, 0.30, 1.0),
        shadow_tint=(0.46, 0.28, 0.18), spec_color=(1.0, 0.95, 0.72), roughness=0.22, metallic=0.90,
        rim_color=(1.0, 0.80, 0.45), rim_strength=0.55, outline_weight=0.62, outline_color=(0.18, 0.10, 0.05), mat_group=10
    ))
    ch.add_material(e3d.MaterialSpec(
        "scythe_blade", shader_type=4, albedo_img=blade_img, normal_img=blade_norm,
        shadow_tint=(0.38, 0.34, 0.52), spec_color=(1.0, 0.98, 1.0), roughness=0.14, metallic=0.94,
        rim_color=(1.0, 0.72, 0.62), rim_strength=0.65, outline_weight=0.72, outline_color=(0.08, 0.06, 0.12), mat_group=11
    ))

    # 1. Head + Neck + Torso (fishnet upper bodice + crimson corset waist!)
    ch.add_part(build_sculpted_anime_head(skel, "face"))
    neck_p, torso_p = build_feminine_torso(skel, "skin", "fishnet_skin", bust_scale=1.08)
    ch.add_part(neck_p)
    ch.add_part(torso_p)

    # Black gothic choker around neck
    chok_v, chok_u, chok_t = e3d.build_lofted_tube([
        (np.array([0.0, 1.375, 0.002]), 0.051, 0.050, 0.0, 0.0),
        (np.array([0.0, 1.402, 0.003]), 0.049, 0.049, 1.0, 0.0),
    ], n_seg=20)
    bi, bw = single_bone_weights(len(chok_v), skel.name_to_idx["neck"])
    ch.add_part(e3d.MeshPart("choker", chok_v, chok_u, chok_t, "patent_leather", bi, bw))

    # Crimson ribbon bow on anatomical RIGHT collarbone (-X) — true asymmetry!
    rb_v, rb_u, rb_t = e3d.build_uv_sphere((-0.078, 1.335, 0.065), 0.042, 0.022, 0.020, 14, 10)
    bi, bw = single_bone_weights(len(rb_v), skel.name_to_idx["chest"])
    ch.add_part(e3d.MeshPart("collar_bow_r", rb_v, rb_u, rb_t, "crimson_ribbon", bi, bw))
    for rdx in (-0.014, 0.014):
        tv, tu, tt = e3d.build_ribbon_strand(
            [(-0.078 + rdx, 1.33, 0.072), (-0.085 + rdx * 1.4, 1.24, 0.095), (-0.090 + rdx * 1.8, 1.17, 0.088)],
            [0.014, 0.018, 0.006], normal_dir=(0, 0, 1), n_cross=4
        )
        bi, bw = single_bone_weights(len(tv), skel.name_to_idx["chest"])
        ch.add_part(e3d.MeshPart(f"collar_bow_tail_{rdx:.2f}", tv, tu, tt, "crimson_ribbon", bi, bw))

    # Fitted Crimson Laced Leather Corset overlay (y=0.92..1.18) + Black Bustier Cups (y=1.15..1.25)
    cor_rings = [
        (np.array([0.0, 0.91, 0.003]), 0.145, 0.105, 0.00, 0.012),
        (np.array([0.0, 0.98, 0.004]), 0.123, 0.094, 0.25, 0.008),
        (np.array([0.0, 1.05, 0.006]), 0.106, 0.084, 0.55, 0.008),
        (np.array([0.0, 1.12, 0.008]), 0.122, 0.094, 0.80, 0.022),
        (np.array([0.0, 1.17, 0.010]), 0.134, 0.098, 1.00, 0.044),
    ]
    cv, cu, ct = e3d.build_lofted_tube(cor_rings, n_seg=32, cap_start=False, cap_end=False)
    bi, bw = skin_weights_by_y(cv, [
        (0.91, skel.name_to_idx["pelvis"]),
        (1.04, skel.name_to_idx["spine_lower"]),
        (1.17, skel.name_to_idx["chest"]),
    ])
    ch.add_part(e3d.MeshPart("crimson_corset", cv, cu, ct, "crimson_corset", bi, bw, disp_scale=0.004))

    # Seamless sculpted black glossy sweetheart bustier band hugging chest cups
    for side in (-1, 1):
        bv, bu, bt = e3d.build_uv_sphere((side * 0.058, 1.192, 0.068), 0.064, 0.054, 0.058, 22, 16)
        bi, bw = single_bone_weights(len(bv), skel.name_to_idx["chest"])
        ch.add_part(e3d.MeshPart(f"bustier_cup_{side}", bv, bu, bt, "patent_leather", bi, bw))

    def add_ribbon_bow(bname, pos_xyz, bidx, scale=1.0, tilt_z=0.0):
        px, py, pz = pos_xyz
        # Center knot + twin flared satin bow wings + twin short trailing ribbons
        kv, ku, kt = e3d.build_uv_sphere((px, py, pz), 0.012 * scale, 0.012 * scale, 0.010 * scale, 10, 8)
        bi, bw = single_bone_weights(len(kv), bidx)
        ch.add_part(e3d.MeshPart(f"{bname}_knot", kv, ku, kt, "crimson_ribbon", bi, bw))
        for wside in (-1, 1):
            pts = [
                (px, py, pz),
                (px + wside * 0.022 * scale, py + 0.010 * scale, pz + 0.008 * scale),
                (px + wside * 0.038 * scale, py - 0.002 * scale, pz + 0.002 * scale),
            ]
            wv, wu, wt = e3d.build_ribbon_strand(pts, [0.008 * scale, 0.016 * scale, 0.010 * scale], normal_dir=(0, 0, 1), n_cross=4)
            bi, bw = single_bone_weights(len(wv), bidx)
            ch.add_part(e3d.MeshPart(f"{bname}_wing_{wside}", wv, wu, wt, "crimson_ribbon", bi, bw))

    # 2. ASYMMETRICAL ARMS (matching 1.png!)
    # RIGHT ARM (-1): Gothic Victorian black puff sleeve + crimson bow + bare arm + short black glove
    for p in build_arm_mesh(skel, -1, "gothic_black_cloth", "patent_leather", "patent_leather", puff_sleeve=True):
        ch.add_part(p)
    add_ribbon_bow("sleeve_bow_r", (-0.222, 1.175, 0.038), skel.name_to_idx["upper_arm_r"], scale=0.95)

    # LEFT ARM (+1): Bare off-shoulder skin upper arm + glossy black long above-elbow opera glove!
    for p in build_arm_mesh(skel, +1, "skin", "patent_leather", "patent_leather", puff_sleeve=False):
        ch.add_part(p)

    # 3. Asymmetric Black Mini-Skirt (flared generously over upper thighs) + Dramatic Left-Hip Tattered Crimson Train!
    sk_rings = [
        (np.array([0.0, 0.93, 0.002]), 0.168, 0.132, 0.0, 0.016),
        (np.array([0.0, 0.82, 0.002]), 0.204, 0.166, 0.5, 0.018),
        (np.array([0.0, 0.71, 0.000]), 0.236, 0.188, 1.0, 0.014),
    ]
    sv, su, st = e3d.build_lofted_tube(sk_rings, n_seg=36, cap_start=False, cap_end=False)
    sv[:, 1] -= np.where(sv[:, 1] < 0.78, 0.038 * np.clip(sv[:, 0] / 0.20, -1, 1), 0.0)
    bi, bw = skin_weights_by_y(sv, [(0.70, skel.name_to_idx["skirt_f"]), (0.92, skel.name_to_idx["pelvis"])])
    ch.add_part(e3d.MeshPart("gothic_miniskirt", sv, su, st, "gothic_black_cloth", bi, bw, disp_scale=0.005))

    # Sculpted Crimson Ribbon Waist Bow on anatomical LEFT hip (+X)
    add_ribbon_bow("hip_bow_l", (0.158, 0.875, 0.088), skel.name_to_idx["pelvis"], scale=1.35)

    # Multi-layered Tattered Crimson Skirt Train draping dramatically down LEFT & BACK (rigged to cloth_l1 -> cloth_l2!)
    for li, (ang_off, rad_off, len_mul) in enumerate([(0.0, 0.0, 1.0), (0.35, 0.025, 0.88), (-0.28, 0.018, 0.78)]):
        rows, cols = 12, 14
        tv, tu, tt = [], [], []
        for r in range(rows):
            vr = r / (rows - 1)
            y = 0.88 - vr * (0.68 * len_mul)
            flare = 0.165 + vr * 0.16 + rad_off
            for c in range(cols):
                uc = c / (cols - 1)
                # Spans anatomical left hip (+X) wrapping around rear (-Z)
                ang = -0.15 + uc * 2.05 + ang_off
                wave = 0.018 * math.sin(uc * 5.0 * math.pi + vr * 2.5) * vr
                x = math.cos(ang) * (flare + wave) + 0.04 * vr
                z = -math.sin(ang) * (flare + wave) - 0.06 * vr
                tv.append([x, y, z])
                tu.append([uc, vr])
        for r in range(rows - 1):
            for c in range(cols - 1):
                a = r * cols + c
                b = a + 1
                c0 = (r + 1) * cols + c
                d0 = c0 + 1
                tt.append([a, b, c0])
                tt.append([b, d0, c0])
        tv_arr = np.array(tv, dtype=np.float32)
        bi, bw = skin_weights_by_y(tv_arr, [
            (0.22, skel.name_to_idx["cloth_l2"]),
            (0.55, skel.name_to_idx["cloth_l1"]),
            (0.88, skel.name_to_idx["pelvis"]),
        ])
        ch.add_part(e3d.MeshPart(
            f"crimson_train_{li}", tv_arr, np.array(tu, dtype=np.float32), np.array(tt, dtype=np.int32),
            "crimson_train", bi, bw
        ))

    # 4. Legs: Fishnet Thighs + Crimson Garter Bows + Patent Glossy Thigh-High Platform Boots!
    for side in (-1, 1):
        for p in build_leg_mesh(skel, side, "fishnet_skin", "patent_leather", "patent_leather", boot_top_y=0.635, platform_heel=True):
            ch.add_part(p)
        add_ribbon_bow(f"boot_bow_{side}", (side * 0.100, 0.642, 0.076), skel.name_to_idx["thigh_r" if side < 0 else "thigh_l"], scale=0.82)

    # 5. ASYMMETRICAL TWO-TONE ANIME HAIR (Jet-Black on Right x<0, Deep Crimson-Burgundy on Left x>0!)
    for side, hmat in [(-1, "hair_black"), (+1, "hair_crimson")]:
        cap_v, cap_u, cap_t = e3d.build_uv_sphere((side * 0.012, 1.576, -0.010), 0.110, 0.120, 0.118, 24, 18)
        b_hd = skel.name_to_idx["head"]
        b_h1 = skel.name_to_idx["hair_b1"]
        b_h2 = skel.name_to_idx["hair_b2"]
        # Split cleanly at x=0 for asymmetrical right-black / left-crimson crown
        cap_v[:, 0] = np.where(cap_v[:, 0] * side < 0.0, 0.0, cap_v[:, 0])
        # Lift front face opening cleanly above eyebrows (y < 1.595 and z > 0.065) so anime eyes NEVER get occluded!
        face_cut = (cap_v[:, 2] > 0.058) & (cap_v[:, 1] < 1.600)
        cap_v[face_cut, 2] -= 0.032
        bi, bw = single_bone_weights(len(cap_v), b_hd)
        ch.add_part(e3d.MeshPart(f"hair_cap_{side}", cap_v, cap_u, cap_t, hmat, bi, bw))

        # Sweeping anime bangs cleanly framing forehead ABOVE eyes + wavy shoulder locks!
        strand_defs = [
            # Forehead bangs ending neatly above browline (y=1.572) so crimson eyes shine clearly!
            ([(side * 0.008, 1.675, 0.065), (side * 0.026, 1.622, 0.116), (side * 0.036, 1.568, 0.118)], [0.026, 0.022, 0.006]),
            ([(side * 0.044, 1.668, 0.062), (side * 0.072, 1.612, 0.108), (side * 0.088, 1.545, 0.105)], [0.028, 0.024, 0.007]),
            # Side cheek-framing layered locks curling outward at shoulders
            ([(side * 0.084, 1.630, 0.038), (side * 0.118, 1.515, 0.052), (side * 0.128, 1.390, 0.032), (side * 0.160, 1.315, 0.018)], [0.032, 0.034, 0.026, 0.007]),
            ([(side * 0.100, 1.600, 0.002), (side * 0.136, 1.470, 0.002), (side * 0.150, 1.335, -0.018), (side * 0.178, 1.240, -0.022)], [0.036, 0.038, 0.030, 0.008]),
            # Lush layered wavy back hair locks
            ([(side * 0.086, 1.585, -0.055), (side * 0.124, 1.445, -0.086), (side * 0.140, 1.285, -0.106), (side * 0.160, 1.155, -0.106)], [0.044, 0.050, 0.042, 0.012]),
            ([(side * 0.046, 1.595, -0.082), (side * 0.068, 1.445, -0.118), (side * 0.078, 1.275, -0.136), (side * 0.090, 1.125, -0.140)], [0.048, 0.054, 0.046, 0.012]),
            ([(side * 0.014, 1.605, -0.092), (side * 0.022, 1.445, -0.126), (side * 0.026, 1.255, -0.145), (side * 0.032, 1.095, -0.150)], [0.046, 0.052, 0.044, 0.012]),
        ]
        for si, (pts, widths) in enumerate(strand_defs):
            sv, su, st = e3d.build_ribbon_strand(pts, widths, normal_dir=(0, 0, 1), n_cross=6)
            bi, bw = skin_weights_by_y(sv, [(1.12, b_h2), (1.35, b_h1), (1.55, b_hd)])
            ch.add_part(e3d.MeshPart(f"hair_strand_{side}_{si}", sv, su, st, hmat, bi, bw))

    # 6. WEAPON: Hyeol-ryeong (혈령) — Ornate Oriental-Gothic Crescent Scythe with Bronze Temple Bells & Crimson Tassels!
    # Built in weapon_root bind space centered at hand_r (-0.28, 0.81, 0.05) extending along Y axis
    wx, wy, wz = -0.28, 0.81, 0.05
    b_wr = skel.name_to_idx["weapon_root"]
    b_wt = skel.name_to_idx["weapon_tassel"]

    # Long black-lacquered scythe polearm shaft (1.72 m long!)
    sh_rings = [
        (np.array([wx, wy - 0.62, wz]), 0.016, 0.016, 0.0, 0.0),
        (np.array([wx, wy + 0.00, wz]), 0.018, 0.018, 0.4, 0.0),
        (np.array([wx, wy + 0.96, wz]), 0.020, 0.020, 1.0, 0.0),
    ]
    sv, su, st = e3d.build_lofted_tube(sh_rings, n_seg=14)
    bi, bw = single_bone_weights(len(sv), b_wr)
    ch.add_part(e3d.MeshPart("scythe_shaft", sv, su, st, "patent_leather", bi, bw))

    # Ornate Gold-Filigree Scythe Socket Collar + Diamond Centerpiece + Top Finial Spire
    for gy, gr in [(wy + 0.92, 0.038), (wy + 1.02, 0.048), (wy + 1.14, 0.024), (wy - 0.62, 0.030)]:
        gv, gu, gt = e3d.build_uv_sphere((wx, gy, wz), gr, gr * 1.15, gr * 0.85, 16, 12)
        bi, bw = single_bone_weights(len(gv), b_wr)
        ch.add_part(e3d.MeshPart(f"scythe_gold_{gy:.2f}", gv, gu, gt, "scythe_gold", bi, bw))

    # Gold spear spire finial atop socket
    sp_rings = [
        (np.array([wx, wy + 1.08, wz]), 0.028, 0.022, 0.0, 0.0),
        (np.array([wx, wy + 1.24, wz]), 0.004, 0.004, 1.0, 0.0),
    ]
    spv, spu, spt = e3d.build_lofted_tube(sp_rings, n_seg=10)
    bi, bw = single_bone_weights(len(spv), b_wr)
    ch.add_part(e3d.MeshPart("scythe_finial", spv, spu, spt, "scythe_gold", bi, bw))

    # Massive Sweeping Razor-Sharp Crescent Scythe Blade (curves dramatically forward/outward in +Z / -X plane!)
    # Built in XY then rotated slightly so it reads boldly in both 3/4 and profile views!
    blade_2d = [
        (wx + 0.01, wy + 1.04),
        (wx + 0.16, wy + 1.12),
        (wx + 0.36, wy + 1.09),
        (wx + 0.56, wy + 0.96),
        (wx + 0.72, wy + 0.72),
        (wx + 0.78, wy + 0.42),  # Sweeping razor scythe tip!
        (wx + 0.68, wy + 0.62),
        (wx + 0.50, wy + 0.80),
        (wx + 0.30, wy + 0.90),
        (wx + 0.12, wy + 0.93),
        (wx + 0.00, wy + 0.92),
    ]
    bv, bu, bt = e3d.build_extruded_blade(blade_2d, spine_offset_z=wz, max_half_thick=0.016)
    # Rotate crescent scythe blade 40 deg around shaft Y axis so it sweeps dramatically into +Z
    # and reads boldly in BOTH Right-facing (+68 deg) AND Left-facing (-68 deg) combat sprites!
    ang_b = math.radians(40.0)
    cb, sb = math.cos(ang_b), math.sin(ang_b)
    dx_b = bv[:, 0] - wx
    dz_b = bv[:, 2] - wz
    bv[:, 0] = wx + dx_b * cb - dz_b * sb
    bv[:, 2] = wz + dx_b * sb + dz_b * cb
    bi, bw = single_bone_weights(len(bv), b_wr)
    ch.add_part(e3d.MeshPart("scythe_blade", bv, bu, bt, "scythe_blade", bi, bw))

    # Twin Sculpted Cast-Bronze Oriental Temple Bells + Crimson Silk Tassels (at blade collar AND pommel!)
    for b_idx, (bx, by, bsc) in enumerate([(wx + 0.10, wy + 0.82, 1.0), (wx + 0.04, wy - 0.66, 0.82)]):
        bell_rings = [
            (np.array([bx, by + 0.055 * bsc, wz]), 0.012 * bsc, 0.012 * bsc, 0.0, 0.0),
            (np.array([bx, by + 0.020 * bsc, wz]), 0.026 * bsc, 0.026 * bsc, 0.45, 0.0),
            (np.array([bx, by - 0.032 * bsc, wz]), 0.036 * bsc, 0.036 * bsc, 1.0, 0.0),
        ]
        blv, blu, blt = e3d.build_lofted_tube(bell_rings, n_seg=14)
        bi, bw = single_bone_weights(len(blv), b_wt if b_idx == 0 else b_wr)
        ch.add_part(e3d.MeshPart(f"temple_bell_{b_idx}", blv, blu, blt, "scythe_gold", bi, bw))

        # Flowing crimson silk tassel
        tas_pts = [
            (bx + 0.04 * (1 - b_idx), by + 0.06, wz),
            (bx + 0.06 * (1 - b_idx), by - 0.10, wz + 0.015),
            (bx + 0.07 * (1 - b_idx), by - 0.28, wz + 0.025),
        ]
        tv, tu, tt = e3d.build_ribbon_strand(tas_pts, [0.016, 0.024, 0.008], normal_dir=(0, 0, 1), n_cross=6)
        bi, bw = single_bone_weights(len(tv), b_wt if b_idx == 0 else b_wr)
        ch.add_part(e3d.MeshPart(f"scythe_tassel_{b_idx}", tv, tu, tt, "crimson_ribbon", bi, bw))

    return ch


# ---------- CHARACTER 2: YOON SEOL-RIN (윤설린 — 2.jpg) ----------

def _build_yoon_base() -> e3d.RiggedCharacter3D:
    skel = create_humanoid_skeleton()
    ch = e3d.RiggedCharacter3D("yoon_seolrin", "Yoon Seol-rin", skel)

    skin_rgb = (248, 224, 210)
    # Multi-expression painted anime faces with piercing AMBER-GOLD eyes (matching 2.jpg!)
    face_neutral = paint_anime_face_texture(skin_rgb, (208, 134, 24), (255, 220, 96), (76, 42, 8), (22, 20, 28), (206, 128, 128), "neutral")
    face_attack = paint_anime_face_texture(skin_rgb, (226, 148, 20), (255, 232, 112), (76, 42, 8), (22, 20, 28), (206, 128, 128), "attack")
    face_hurt = paint_anime_face_texture(skin_rgb, (192, 124, 28), (245, 205, 92), (76, 42, 8), (22, 20, 28), (206, 128, 128), "hurt")
    face_victory = paint_anime_face_texture(skin_rgb, (218, 142, 24), (255, 228, 108), (76, 42, 8), (22, 20, 28), (206, 128, 128), "victory")

    blazer_img, blazer_disp, blazer_norm = make_blazer_texture(256, 256)
    skirt_img, skirt_disp, skirt_norm = make_pleated_skirt_texture(256, 256)
    hair_disp, hair_norm = e3d.make_hair_normal_map(256, 256, strands=56)
    cloth_disp, cloth_norm = e3d.make_fabric_maps(256, 256, fold_freq=6.0, weave_amp=0.05, seed=33)
    leather_disp, leather_norm = e3d.make_leather_maps(256, 256, seam_cols=4)
    blade_img, blade_norm = make_blade_texture(256, 128, obsidian_spine=False)

    # Sheer charcoal thigh-high stocking texture with darker opaque welt band at top (v=0..0.12)
    sw, sh = 128, 256
    st_arr = np.zeros((sh, sw, 4), dtype=np.uint8)
    for y in range(sh):
        if y < 22:
            # Dark opaque top stocking band
            st_arr[y, :] = [24, 24, 30, 255]
        else:
            # Subtle sheer dark charcoal blending smoothly with porcelain thigh sheen
            sheer_v = 0.22 + 0.08 * math.sin((y / sh) * math.pi)
            st_arr[y, :] = [int(44 + 48 * sheer_v), int(40 + 44 * sheer_v), int(48 + 44 * sheer_v), 255]
    stocking_img = Image.fromarray(st_arr, "RGBA")

    # Materials
    ch.add_material(e3d.MaterialSpec(
        "skin", shader_type=0, base_color=(0.98, 0.88, 0.82, 1.0),
        shadow_tint=(0.76, 0.58, 0.64), rim_color=(0.96, 0.84, 0.78), rim_strength=0.34,
        outline_weight=0.58, outline_color=(0.28, 0.16, 0.18), mat_group=1
    ))
    for expr_name, fimg in [("face", face_neutral), ("face_attack", face_attack), ("face_hurt", face_hurt), ("face_victory", face_victory)]:
        ch.add_material(e3d.MaterialSpec(
            expr_name, shader_type=0, albedo_img=fimg, base_color=(1.0, 1.0, 1.0, 1.0),
            shadow_tint=(0.82, 0.68, 0.74), rim_color=(0.98, 0.86, 0.78), rim_strength=0.26,
            outline_weight=0.42, outline_color=(0.26, 0.15, 0.18), mat_group=1
        ))
    ch.add_material(e3d.MaterialSpec(
        "hair_jet", shader_type=1, base_color=(0.09, 0.09, 0.13, 1.0),
        shadow_tint=(0.30, 0.30, 0.54), spec_color=(0.76, 0.84, 1.0),
        rim_color=(0.82, 0.86, 1.0), rim_strength=0.58, normal_img=hair_norm, disp_img=hair_disp,
        outline_weight=0.65, outline_color=(0.04, 0.04, 0.09), mat_group=2
    ))
    ch.add_material(e3d.MaterialSpec(
        "blazer_torso", shader_type=2, albedo_img=blazer_img, normal_img=blazer_norm, disp_img=blazer_disp,
        shadow_tint=(0.34, 0.34, 0.52), spec_color=(0.78, 0.82, 0.94), roughness=0.48,
        rim_color=(0.86, 0.84, 0.98), rim_strength=0.48, outline_weight=0.68, outline_color=(0.06, 0.06, 0.10), mat_group=3
    ))
    ch.add_material(e3d.MaterialSpec(
        "blazer_dark", shader_type=2, base_color=(0.18, 0.18, 0.23, 1.0),
        shadow_tint=(0.34, 0.34, 0.52), normal_img=cloth_norm, disp_img=cloth_disp, roughness=0.48,
        rim_color=(0.86, 0.84, 0.98), rim_strength=0.48, outline_weight=0.68, outline_color=(0.06, 0.06, 0.10), mat_group=4
    ))
    ch.add_material(e3d.MaterialSpec(
        "ivory_pleat_skirt", shader_type=2, albedo_img=skirt_img, normal_img=skirt_norm, disp_img=skirt_disp,
        shadow_tint=(0.66, 0.62, 0.76), spec_color=(1.0, 0.98, 0.94), roughness=0.55,
        rim_color=(1.0, 0.90, 0.76), rim_strength=0.38, outline_weight=0.62, outline_color=(0.24, 0.20, 0.26), mat_group=5
    ))
    ch.add_material(e3d.MaterialSpec(
        "sheer_stockings", shader_type=3, albedo_img=stocking_img, roughness=0.30,
        shadow_tint=(0.38, 0.34, 0.50), spec_color=(0.94, 0.86, 0.88),
        rim_color=(0.96, 0.78, 0.72), rim_strength=0.45, outline_weight=0.64, outline_color=(0.08, 0.06, 0.11), mat_group=6
    ))
    ch.add_material(e3d.MaterialSpec(
        "loafer_leather", shader_type=3, base_color=(0.09, 0.09, 0.11, 1.0),
        shadow_tint=(0.34, 0.32, 0.50), spec_color=(0.95, 0.95, 1.0), roughness=0.14,
        normal_img=leather_norm, rim_color=(0.90, 0.88, 1.0), rim_strength=0.62,
        outline_weight=0.70, outline_color=(0.04, 0.04, 0.08), mat_group=7
    ))
    ch.add_material(e3d.MaterialSpec(
        "crimson_tassel", shader_type=2, base_color=(0.74, 0.11, 0.18, 1.0),
        shadow_tint=(0.44, 0.14, 0.28), spec_color=(1.0, 0.74, 0.74), roughness=0.38,
        normal_img=cloth_norm, rim_color=(1.0, 0.62, 0.44), rim_strength=0.45,
        outline_weight=0.65, outline_color=(0.20, 0.04, 0.07), mat_group=8
    ))
    ch.add_material(e3d.MaterialSpec(
        "naginata_shaft", shader_type=3, base_color=(0.12, 0.12, 0.16, 1.0),
        shadow_tint=(0.32, 0.30, 0.48), spec_color=(0.88, 0.90, 1.0), roughness=0.22,
        rim_color=(0.88, 0.92, 1.0), rim_strength=0.52, outline_weight=0.68, outline_color=(0.05, 0.05, 0.09), mat_group=9
    ))
    ch.add_material(e3d.MaterialSpec(
        "naginata_blade", shader_type=4, albedo_img=blade_img, normal_img=blade_norm,
        shadow_tint=(0.42, 0.44, 0.62), spec_color=(1.0, 1.0, 1.0), roughness=0.10, metallic=0.96,
        rim_color=(0.92, 0.96, 1.0), rim_strength=0.72, outline_weight=0.70, outline_color=(0.10, 0.11, 0.18), mat_group=10
    ))

    # 1. Head + Neck + Tailored Gothic Officer Blazer Torso
    ch.add_part(build_sculpted_anime_head(skel, "face"))
    neck_p, torso_p = build_feminine_torso(skel, "skin", "blazer_torso", bust_scale=0.96)
    ch.add_part(neck_p)
    ch.add_part(torso_p)

    # Crisp upturned white shirt collar around neck base
    col_v, col_u, col_t = e3d.build_lofted_tube([
        (np.array([0.0, 1.335, 0.002]), 0.068, 0.062, 0.0, 0.0),
        (np.array([0.0, 1.385, 0.004]), 0.054, 0.052, 1.0, 0.0),
    ], n_seg=20, cap_start=False, cap_end=False)
    bi, bw = single_bone_weights(len(col_v), skel.name_to_idx["neck"])
    ch.add_part(e3d.MeshPart("shirt_collar", col_v, col_u, col_t, "ivory_pleat_skirt", bi, bw))

    # 2. Both Arms in Tailored Gothic Blazer Sleeves + White Cuffs + Bare Hands
    for side in (-1, 1):
        for p in build_arm_mesh(skel, side, "blazer_dark", "blazer_dark", "skin", blazer_sleeve=True):
            ch.add_part(p)
        # Crisp white shirt cuff rim at each wrist
        sx = float(side)
        suffix = "r" if side < 0 else "l"
        cv, cu, ct = e3d.build_lofted_tube([
            (np.array([sx * 0.274, 0.855, 0.038]), 0.036, 0.034, 0.0, 0.0),
            (np.array([sx * 0.282, 0.830, 0.042]), 0.032, 0.030, 1.0, 0.0),
        ], n_seg=14, cap_start=False, cap_end=False)
        bi, bw = single_bone_weights(len(cv), skel.name_to_idx[f"hand_{suffix}"])
        ch.add_part(e3d.MeshPart(f"shirt_cuff_{suffix}", cv, cu, ct, "ivory_pleat_skirt", bi, bw))

    # 3. Crisp Ivory Box-Pleated Mini-Skirt + Long Split Obsidian Blazer Coattails!
    def pleat_profile(th, ri, n_rings):
        amp = 0.045 * (ri / max(1, n_rings - 1))
        wave = 1.0 + amp * math.cos(th * 16.0)
        return wave, wave

    # Generously flared ivory box-pleated mini-skirt clearing hips/thighs cleanly in all fighting poses!
    sk_rings = [
        (np.array([0.0, 0.91, 0.002]), 0.156, 0.126, 0.0, 0.014),
        (np.array([0.0, 0.81, 0.004]), 0.198, 0.164, 0.5, 0.018),
        (np.array([0.0, 0.70, 0.002]), 0.238, 0.194, 1.0, 0.016),
    ]
    sv, su, st = e3d.build_lofted_tube(sk_rings, n_seg=48, cap_start=False, cap_end=False, profile_fn=pleat_profile)
    bi, bw = skin_weights_by_y(sv, [(0.70, skel.name_to_idx["skirt_f"]), (0.91, skel.name_to_idx["pelvis"])])
    ch.add_part(e3d.MeshPart("pleated_skirt", sv, su, st, "ivory_pleat_skirt", bi, bw, disp_scale=0.005))

    # Tailored Split Gothic Coattails draping from hips down to mid-calf on left & right flanks!
    for side in (-1, 1):
        rows, cols = 10, 10
        tv, tu, tt = [], [], []
        for r in range(rows):
            vr = r / (rows - 1)
            y = 0.89 - vr * 0.52
            flare = 0.155 + vr * 0.145
            for c in range(cols):
                uc = c / (cols - 1)
                # Left or right rear flank panel (open in front to reveal ivory pleated skirt!)
                ang = (0.18 + uc * 1.25) if side > 0 else (math.pi - 0.18 - uc * 1.25)
                x = math.cos(ang) * flare + side * 0.03 * vr
                z = -math.sin(ang) * flare - 0.04 * vr
                # Pointed gothic tail hem
                y_hem = y - (0.045 * math.sin(uc * math.pi) * (vr ** 1.5))
                tv.append([x, y_hem, z])
                tu.append([uc, vr])
        for r in range(rows - 1):
            for c in range(cols - 1):
                a = r * cols + c
                b = a + 1
                c0 = (r + 1) * cols + c
                d0 = c0 + 1
                tt.append([a, b, c0])
                tt.append([b, d0, c0])
        tv_arr = np.array(tv, dtype=np.float32)
        c1 = skel.name_to_idx["cloth_l1" if side > 0 else "cloth_r1"]
        c2 = skel.name_to_idx["cloth_l2" if side > 0 else "cloth_r2"]
        bi, bw = skin_weights_by_y(tv_arr, [(0.36, c2), (0.64, c1), (0.89, skel.name_to_idx["pelvis"])])
        ch.add_part(e3d.MeshPart(
            f"blazer_coattail_{side}", tv_arr, np.array(tu, dtype=np.float32), np.array(tt, dtype=np.int32),
            "blazer_dark", bi, bw
        ))

    # 4. Legs: Bare Porcelain Upper Thighs (slimmer at hip socket so zero skirt clipping) + Sheer Stockings + Loafers!
    for side in (-1, 1):
        for p in build_leg_mesh(skel, side, "skin", "sheer_stockings", "loafer_leather", boot_top_y=0.645, platform_heel=False):
            if p.name.startswith("thigh_upper"):
                # Tuck top hip rim inside pleated skirt cleanly
                top_mask = p.positions[:, 1] > 0.78
                p.positions[top_mask, 0] *= 0.88
                p.positions[top_mask, 2] *= 0.84
            ch.add_part(p)

    # 5. Long Razor-Straight Jet-Black Hime-Cut Hair + ASYMMETRICAL Crimson Ribbon on LEFT Temple (+X)!
    b_hd = skel.name_to_idx["head"]
    b_h1 = skel.name_to_idx["hair_b1"]
    b_h2 = skel.name_to_idx["hair_b2"]
    b_h3 = skel.name_to_idx["hair_b3"]

    cap_v, cap_u, cap_t = e3d.build_uv_sphere((0.0, 1.578, -0.010), 0.112, 0.120, 0.118, 28, 20)
    face_cut = (cap_v[:, 2] > 0.056) & (cap_v[:, 1] < 1.602)
    cap_v[face_cut, 2] -= 0.034
    bi, bw = single_bone_weights(len(cap_v), b_hd)
    ch.add_part(e3d.MeshPart("hair_crown", cap_v, cap_u, cap_t, "hair_jet", bi, bw))

    # Crisp blunt hime bangs ending cleanly right above eyebrows (y=1.576)
    for bx in (-0.068, -0.034, 0.0, 0.034, 0.068):
        pts = [
            (bx * 0.72, 1.672, 0.068),
            (bx * 0.92, 1.625, 0.118 - abs(bx) * 0.18),
            (bx, 1.574, 0.120 - abs(bx) * 0.24),
        ]
        bv, bu, bt = e3d.build_ribbon_strand(pts, [0.024, 0.025, 0.016], normal_dir=(0, 0, 1), n_cross=6)
        bi, bw = single_bone_weights(len(bv), b_hd)
        ch.add_part(e3d.MeshPart(f"hime_bang_{bx:.2f}", bv, bu, bt, "hair_jet", bi, bw))

    # Twin razor-straight hime cheek sidelocks
    for side in (-1, 1):
        pts = [
            (side * 0.090, 1.625, 0.040),
            (side * 0.106, 1.515, 0.060),
            (side * 0.108, 1.385, 0.050),
            (side * 0.104, 1.285, 0.042),
        ]
        sv, su, st = e3d.build_ribbon_strand(pts, [0.026, 0.024, 0.020, 0.008], normal_dir=(0, 0, 1), n_cross=6)
        bi, bw = single_bone_weights(len(sv), b_hd)
        ch.add_part(e3d.MeshPart(f"hime_sidelock_{side}", sv, su, st, "hair_jet", bi, bw))

    # Solid silky cascading inner back-hair curtain (zero gaps when bending!) + overlapping outer strands
    rows, cols = 12, 14
    hv, hu, ht = [], [], []
    for r in range(rows):
        vr = r / (rows - 1)
        y = 1.59 - vr * 0.84
        w_half = 0.118 + vr * 0.048
        z_back = -0.098 - vr * 0.072
        for c in range(cols):
            uc = c / (cols - 1)
            ang = (uc - 0.5) * math.pi * 0.92
            x = math.sin(ang) * w_half
            z = z_back + (1.0 - math.cos(ang)) * 0.075
            hv.append([x, y, z])
            hu.append([uc, vr])
    for r in range(rows - 1):
        for c in range(cols - 1):
            a = r * cols + c
            b = a + 1
            c0 = (r + 1) * cols + c
            d0 = c0 + 1
            ht.append([a, b, c0])
            ht.append([b, d0, c0])
    hv_arr = np.array(hv, dtype=np.float32)
    bi, bw = skin_weights_by_y(hv_arr, [(0.75, b_h3), (1.02, b_h2), (1.30, b_h1), (1.56, b_hd)])
    ch.add_part(e3d.MeshPart("long_hair_sheet", hv_arr, np.array(hu, dtype=np.float32), np.array(ht, dtype=np.int32), "hair_jet", bi, bw))

    for ix, hx in enumerate(np.linspace(-0.120, 0.120, 7)):
        z_curve = -0.105 + 0.045 * (abs(hx) / 0.120)
        pts = [
            (hx * 0.78, 1.59, z_curve + 0.025),
            (hx * 1.04, 1.40, z_curve - 0.032),
            (hx * 1.16, 1.17, z_curve - 0.062),
            (hx * 1.24, 0.94, z_curve - 0.082),
            (hx * 1.28, 0.73, z_curve - 0.094),
        ]
        lv, lu, lt = e3d.build_ribbon_strand(pts, [0.034, 0.040, 0.038, 0.032, 0.012], normal_dir=(0, 0, 1), n_cross=6)
        bi, bw = skin_weights_by_y(lv, [(0.74, b_h3), (1.02, b_h2), (1.30, b_h1), (1.56, b_hd)])
        ch.add_part(e3d.MeshPart(f"long_hair_back_{ix}", lv, lu, lt, "hair_jet", bi, bw))

    # ASYMMETRICAL Crimson Hair Ribbon tied ONLY on anatomical LEFT temple (+X)!
    hr_v, hr_u, hr_t = e3d.build_uv_sphere((0.114, 1.575, 0.022), 0.028, 0.020, 0.018, 12, 10)
    bi, bw = single_bone_weights(len(hr_v), b_hd)
    ch.add_part(e3d.MeshPart("left_hair_ribbon", hr_v, hr_u, hr_t, "crimson_tassel", bi, bw))
    rt_v, rt_u, rt_t = e3d.build_ribbon_strand(
        [(0.118, 1.568, 0.016), (0.132, 1.505, 0.005), (0.140, 1.445, -0.006)],
        [0.012, 0.014, 0.005], normal_dir=(1, 0, 0), n_cross=4
    )
    bi, bw = single_bone_weights(len(rt_v), b_hd)
    ch.add_part(e3d.MeshPart("left_hair_ribbon_tail", rt_v, rt_u, rt_t, "crimson_tassel", bi, bw))

    # 6. WEAPON: Seol-woldo (설월도) — Long Razor-Sharp Steel Naginata / Glaive with Crimson Silk Tassel!
    # Parented to weapon_root (hand_r at -0.28, 0.81, 0.05) — NEVER swaps hands!
    wx, wy, wz = -0.28, 0.81, 0.05
    b_wr = skel.name_to_idx["weapon_root"]
    b_wt = skel.name_to_idx["weapon_tassel"]

    # Long sleek obsidian lacquered naginata polearm shaft (~1.65 m shaft + 0.56 m steel blade = 2.21 m!)
    sh_rings = [
        (np.array([wx, wy - 0.80, wz]), 0.015, 0.015, 0.0, 0.0),
        (np.array([wx, wy + 0.00, wz]), 0.016, 0.016, 0.5, 0.0),
        (np.array([wx, wy + 0.84, wz]), 0.018, 0.018, 1.0, 0.0),
    ]
    sv, su, st = e3d.build_lofted_tube(sh_rings, n_seg=14)
    bi, bw = single_bone_weights(len(sv), b_wr)
    ch.add_part(e3d.MeshPart("naginata_shaft", sv, su, st, "naginata_shaft", bi, bw))

    # Iron butt-cap & ornate collar guard
    for cy, cr in [(wy - 0.80, 0.022), (wy + 0.82, 0.028), (wy + 0.88, 0.024)]:
        cv, cu, ct = e3d.build_uv_sphere((wx, cy, wz), cr, cr * 1.1, cr, 14, 10)
        bi, bw = single_bone_weights(len(cv), b_wr)
        ch.add_part(e3d.MeshPart(f"naginata_collar_{cy:.2f}", cv, cu, ct, "naginata_shaft", bi, bw))

    # Graceful Curved Mirror-Steel Naginata / Woldo Blade!
    blade_2d = [
        (wx - 0.014, wy + 0.86),
        (wx - 0.018, wy + 1.04),
        (wx - 0.012, wy + 1.24),
        (wx + 0.010, wy + 1.42),
        (wx + 0.058, wy + 1.56),  # Sharp upswept razor tip!
        (wx + 0.048, wy + 1.38),
        (wx + 0.036, wy + 1.18),
        (wx + 0.030, wy + 0.98),
        (wx + 0.016, wy + 0.86),
    ]
    bv, bu, bt = e3d.build_extruded_blade(blade_2d, spine_offset_z=wz, max_half_thick=0.011)
    bi, bw = single_bone_weights(len(bv), b_wr)
    ch.add_part(e3d.MeshPart("naginata_blade", bv, bu, bt, "naginata_blade", bi, bw))

    # Flowing Vibrant Crimson Braided Silk Tassel below the blade collar (exact match to 2.jpg!)
    for ti, xoff in enumerate((-0.022, -0.032)):
        pts = [
            (wx + xoff * 0.5, wy + 0.80, wz + 0.01),
            (wx + xoff * 1.2, wy + 0.65, wz + 0.018),
            (wx + xoff * 1.5, wy + 0.48, wz + 0.022),
        ]
        tv, tu, tt = e3d.build_ribbon_strand(pts, [0.014, 0.022, 0.010], normal_dir=(0, 0, 1), n_cross=6)
        bi, bw = single_bone_weights(len(tv), b_wt)
        ch.add_part(e3d.MeshPart(f"naginata_tassel_{ti}", tv, tu, tt, "crimson_tassel", bi, bw))

    return ch


import char_v5 as _v5


def build_baek_yeonhwa() -> e3d.RiggedCharacter3D:
    return _v5.build_baek_yeonhwa_v5()


def build_yoon_seolrin() -> e3d.RiggedCharacter3D:
    return _v5.build_yoon_seolrin_v5()


import char_v7_roster as _v7r


def build_han_chaeryeon() -> e3d.RiggedCharacter3D:
    return _v7r.build_han_chaeryeon()


def build_ryu_seolah() -> e3d.RiggedCharacter3D:
    return _v7r.build_ryu_seolah()


def build_kang_yeseul() -> e3d.RiggedCharacter3D:
    return _v7r.build_kang_yeseul()


def build_shin_ahrin() -> e3d.RiggedCharacter3D:
    return _v7r.build_shin_ahrin()


import char_v8_roster as _v8r


def build_seo_jiyeon() -> e3d.RiggedCharacter3D:
    return _v8r.build_seo_jiyeon()


def build_song_haeun() -> e3d.RiggedCharacter3D:
    return _v8r.build_song_haeun()


def build_kwon_yoojin() -> e3d.RiggedCharacter3D:
    return _v8r.build_kwon_yoojin()


def build_lim_dohee() -> e3d.RiggedCharacter3D:
    return _v8r.build_lim_dohee()


import char_v9_roster as _v9r


def build_jo_ayoung() -> e3d.RiggedCharacter3D:
    return _v9r.build_jo_ayoung()


def build_moon_garam() -> e3d.RiggedCharacter3D:
    return _v9r.build_moon_garam()


def build_jang_soyeon() -> e3d.RiggedCharacter3D:
    return _v9r.build_jang_soyeon()


def build_yoo_eunchae() -> e3d.RiggedCharacter3D:
    return _v9r.build_yoo_eunchae()
