"""
Immortal Blades Tournament — AAA Sprite / Portrait / Preview Baker (v5, Mocap-v1 + SSF4 Scale).

  * Uses high-poly unified Catmull-Clark SubD characters (char_v5) + Dual-Quaternion Skinning + PBD cloth/hair physics.
  * Bakes all 17 animations directly from mocap-grade dev-resources/motion/<char>/<state>.json (up to 32 frames,
    0.0 mm foot-slide IK, spring-pendulum secondary dynamics, per-frame facial expression timelines).
  * Characters are rendered at PPM=236 px/m (standing height ~400 px at 1366x768, SSF4 scale) in both
    rightward and leftward orientations (strictly preserving asymmetric outfits & right-hand weapons!).
  * Tight-cropped frames packed into 4096-px-wide 256-color palette-PNG sheets (2 px padding, zero overlaps).
  * HUD / Versus / Cut-in portraits rendered at SSAA=3 with PaintTool SAI cel shading & dedicated poses.
  * Visual previews (T-pose per character, one view per stage) saved to ./visual-preview.

Usage: python3 bake_v2.py --char baek_yeonhwa|yoon_seolrin|all [--portraits-only] [--preview-only] [--no-export]
"""
import argparse
import dataclasses
import gc
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

RIM_COLORS = {
    "baek_yeonhwa": (0.98, 0.68, 0.52),
    "yoon_seolrin": (0.80, 0.88, 1.00),
    "han_chaeryeon": (0.58, 1.00, 0.78),
    "ryu_seolah": (0.74, 0.86, 1.00),
    "kang_yeseul": (0.86, 0.72, 1.00),
    "shin_ahrin": (0.94, 0.66, 1.00),
    "seo_jiyeon": (0.76, 0.88, 1.00),
    "song_haeun": (0.72, 0.90, 1.00),
    "kwon_yoojin": (0.64, 1.00, 0.44),
    "lim_dohee": (1.00, 0.62, 0.50),
    "jo_ayoung": (0.76, 0.96, 1.00),
    "moon_garam": (1.00, 0.68, 0.40),
    "jang_soyeon": (1.00, 0.84, 0.46),
    "yoo_eunchae": (1.00, 0.94, 0.78),
}

TPOSE_FRAMING = {
    "baek_yeonhwa": (2.92, 1.24, -0.02),
    "yoon_seolrin": (3.16, 1.32, -0.10),
    "han_chaeryeon": (2.22, 0.90, 0.00),
    "ryu_seolah": (2.84, 1.18, -0.08),
    "kang_yeseul": (2.98, 1.22, -0.08),
    "shin_ahrin": (2.28, 0.94, 0.00),
    "seo_jiyeon": (3.06, 1.28, -0.08),
    "song_haeun": (2.58, 1.08, -0.02),
    "kwon_yoojin": (2.28, 0.94, 0.00),
    "lim_dohee": (3.08, 1.28, -0.08),
    "jo_ayoung": (2.56, 1.06, -0.02),
    "moon_garam": (3.18, 1.34, -0.08),
    "jang_soyeon": (2.86, 1.18, -0.05),
    "yoo_eunchae": (2.68, 1.10, 0.04),
}

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))
import engine3d as e3d
import bake_characters as bc
import char_models as cm

ROOT = bc.ROOT
OUT = os.path.join(ROOT, "assets", "sprites")
MOT_DIR = os.path.join(ROOT, "dev-resources", "motion")
PREVIEW = os.path.join(ROOT, "visual-preview")

PPM = 236.0                       # px per metre  (1.68 m -> ~396 px, SSF4 scale)
CW, CH = 1140, 980                # generous render canvas (zero weapon/jump cutoff!)
GROUND_ROW = int(CH * 0.835)      # row of y = 0
CAM_Y = (GROUND_ROW - CH / 2.0) / PPM
ORTHO_H = CH / PPM
YAW_R, YAW_L = 72.0, -72.0
SHEET_W = 4096
PAD = 2

SHEET_GROUPS = {
    "sheet_core": ["idle", "walk_fwd", "walk_back", "dash_fwd", "backstep", "jump", "crouch", "guard", "hitstun", "knockdown", "victory"],
    "sheet_combat": ["attack_light", "attack_heavy", "attack_launcher", "attack_air", "special_1", "super_art"],
}


def expr_from_motion(doc: dict, fi: int, default: str = "neutral") -> str:
    """Resolve facial expression for frame fi from mocap JSON timeline."""
    for item in doc.get("expr", []):
        if len(item) >= 3 and item[0] <= fi <= item[1]:
            return str(item[2])
    return default


def shrink_faces(char, size):
    e3d.TEX_MAX = 512   # v9: sprite-density texture prefilter (moire fix); portraits reset it to None
    for n, m in list(char.materials.items()):
        if n.startswith("face") and m.albedo_img is not None and m.albedo_img.width != size:
            char.materials[n] = dataclasses.replace(m, albedo_img=m.albedo_img.resize((size, size), Image.Resampling.LANCZOS))


def render_canvas(char, pose, roff, yaw, expr, motion_vec=(0.0, 0.0, 0.0)):
    mat_ov = None
    if expr != "neutral" and f"face_{expr}" in char.materials:
        mat_ov = {"face": char.materials[f"face_{expr}"]}
    key_x = 0.66 if yaw >= 0 else -0.66
    return char.render(
        pose, width=CW, height=CH, ssaa=2, root_offset=roff, global_yaw_deg=yaw,
        cam_pos=(0.0, CAM_Y, 4.8), cam_target=(0.0, CAM_Y, 0.0), ortho_height=ORTHO_H,
        key_dir=(key_x, 0.56, 0.52), key_color=(1.01, 0.97, 0.94),
        rim_dir=(-key_x * 1.15, 0.44, -0.74),
        rim_color=RIM_COLORS.get(char.char_id, (0.86, 0.88, 1.0)),
        sky_fill=(0.34, 0.32, 0.48), ground_fill=(0.40, 0.26, 0.22),
        outline_scale=0.80, render_mode=0, mat_overrides=mat_ov, motion_vec=motion_vec,
    )


def finish(im: Image.Image) -> Image.Image:
    """PaintTool SAI / Pixiv illustration finish: rich vibrance, clean filmic balance, specular-only sheen (never blows porcelain skin!)."""
    a = im.split()[3]
    rgb = im.convert("RGB")
    arr = np.asarray(rgb).astype(np.float32) / 255.0
    lum = arr @ np.array([0.299, 0.587, 0.114], np.float32)
    arr = np.clip(lum[..., None] + (arr - lum[..., None]) * 1.09, 0, 1)
    arr = np.clip((arr - 0.5) * 1.03 + 0.5, 0, 1)
    base = Image.fromarray((arr * 255).astype(np.uint8), "RGB")
    # Selective bloom ONLY on crisp metallic/catchlight glints (lum > 0.955 -> skin stays matte porcelain!)
    hi = np.clip((lum - 0.955) * 14.0, 0, 1)
    hi_im = Image.fromarray((hi * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(2.8))
    bloom = np.asarray(hi_im).astype(np.float32)[..., None] / 255.0 * np.array([1.0, 0.97, 0.94], np.float32) * 0.13
    arr = np.clip(np.asarray(base).astype(np.float32) / 255.0 + bloom, 0, 1)
    out = Image.fromarray((arr * 255).astype(np.uint8), "RGB").filter(ImageFilter.UnsharpMask(radius=0.9, percent=34, threshold=4))
    out = out.convert("RGBA")
    out.putalpha(a)
    return out


def crop_frame(im: Image.Image):
    a = np.asarray(im.split()[3])
    ys, xs = np.where(a > 6)
    if len(xs) == 0:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0)), 0, 0
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return im.crop((x0, y0, x1, y1)), int(x0 - CW // 2), int(y0 - GROUND_ROW)


def shelf_pack(items):
    order = sorted(items, key=lambda t: (-t[2], -t[1]))
    sheets = []
    place = {}
    max_h = 4096
    for key, w, h in order:
        w2, h2 = w + PAD * 2, h + PAD * 2
        done = False
        for si, sh in enumerate(sheets):
            for shelf in sh["shelves"]:
                if h2 <= shelf[1] and shelf[2] + w2 <= SHEET_W:
                    place[key] = (si, shelf[2] + PAD, shelf[0] + PAD)
                    shelf[2] += w2
                    done = True
                    break
            if done:
                break
            if sh["used"] + h2 <= max_h:
                sh["shelves"].append([sh["used"], h2, w2])
                place[key] = (si, PAD, sh["used"] + PAD)
                sh["used"] += h2
                done = True
                break
        if not done:
            sheets.append({"shelves": [[0, h2, w2]], "used": h2})
            place[key] = (len(sheets) - 1, PAD, PAD)
    sizes = []
    for sh in sheets:
        wmax = max(s[2] for s in sh["shelves"])
        sizes.append((int(wmax), int(sh["used"])))
    return place, sizes


def save_sheet(img: Image.Image, path: str):
    q = img.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    q.save(path, optimize=True)


# ------------------------------------------------------------------ portraits
def portrait_bg(w, h, theme, accent, seed=0):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w * 0.52, h * 0.36
    r = np.sqrt(((xx - cx) / w) ** 2 + ((yy - cy) / h) ** 2)
    g = np.clip(1.0 - r * 1.42, 0, 1) ** 1.55
    base = np.array([13, 11, 20], np.float32)
    col = base[None, None, :] + g[..., None] * (np.array(theme, np.float32) * 0.62)[None, None, :]
    ang = np.arctan2(yy - cy, xx - cx)
    rays = (np.sin(ang * 8.0 + 0.4) * 0.5 + 0.5) ** 4 * np.clip(1.0 - r * 1.25, 0, 1)
    col += rays[..., None] * np.array(accent, np.float32)[None, None, :] * 0.09
    ring = np.exp(-(((r - 0.34) / 0.045) ** 2)) * 0.14
    col += ring[..., None] * np.array(accent, np.float32)[None, None, :]
    vig = np.clip(1.0 - r * 0.88, 0.32, 1.0)
    col *= vig[..., None]
    im = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    rng = np.random.RandomState(seed + 17)
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    for _ in range(18):
        px = float(rng.uniform(0.06, 0.94) * w)
        py = float(rng.uniform(0.06, 0.94) * h)
        rad = float(rng.uniform(1.8, 5.5) * (w / 640.0))
        al = int(rng.uniform(45, 130))
        od.ellipse([px - rad, py - rad, px + rad, py + rad], fill=(int(accent[0]), int(accent[1]), int(accent[2]), al))
    ov = ov.filter(ImageFilter.GaussianBlur(radius=max(1.2, 2.2 * w / 640.0)))
    im.alpha_composite(ov)
    return im


PORTRAIT_SPECS = {
    "baek_yeonhwa": dict(
        theme=(206, 26, 54), accent=(255, 190, 96),
        cut=dict(
            expr="smirk", yaw=22.0, cam=(0.08, 1.43, 1.38), tgt=(-0.01, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, -8.0, 0.0), "spine_lower": (2.0, 4.0, 1.5), "chest": (3.0, 6.0, -2.0),
                "neck": (-1.0, -3.0, 1.0), "head": (4.5, -14.0, 3.0),
                "shoulder_r": (0.0, 0.0, 4.0), "upper_arm_r": (14.0, -8.0, -4.0), "forearm_r": (-32.0, 10.0, 8.0),
                "weapon_root": (-10.0, 16.0, -20.0), "weapon_tassel": (8.0, 0.0, 14.0),
                "shoulder_l": (0.0, 0.0, -4.0), "upper_arm_l": (-26.0, 16.0, 8.0), "forearm_l": (-76.0, -14.0, -10.0),
                "hair_b1": (7.0, -6.0, 4.0), "hair_b2": (7.0, -5.0, 5.0),
            },
        ),
        hud=dict(
            expr="smirk", yaw=20.0, cam=(0.05, 1.540, 0.72), tgt=(0.0, 1.506, 0.0), fov=24.0,
            pose={
                "chest": (2.0, 5.0, -1.5), "head": (4.5, -12.0, 2.5),
                "upper_arm_r": (14.0, 0.0, -8.0), "weapon_root": (-10.0, 14.0, -22.0),
                "upper_arm_l": (-22.0, 12.0, 8.0), "forearm_l": (-60.0, -12.0, -8.0),
                "hair_b1": (6.0, -5.0, 3.0),
            },
        ),
    ),
    "yoon_seolrin": dict(
        theme=(74, 134, 228), accent=(245, 206, 110),
        cut=dict(
            expr="neutral", yaw=-22.0, cam=(-0.10, 1.43, 1.42), tgt=(-0.03, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, 8.0, 0.0), "spine_lower": (1.0, -4.0, -1.0), "chest": (2.0, -6.0, 1.5),
                "neck": (-1.0, 3.0, -1.0), "head": (4.5, 14.0, -2.5),
                "shoulder_r": (0.0, 2.0, 4.0), "upper_arm_r": (-16.0, 6.0, 10.0), "forearm_r": (-52.0, 14.0, 16.0), "hand_r": (4.0, 0.0, 0.0),
                "weapon_root": (32.0, -12.0, -18.0), "weapon_tassel": (-10.0, 0.0, -10.0),
                "shoulder_l": (0.0, -4.0, -6.0), "upper_arm_l": (6.0, 6.0, -6.0), "forearm_l": (-16.0, -6.0, 4.0),
                "hair_b1": (6.0, 5.0, -2.0), "hair_b2": (6.0, 4.0, -2.0), "hair_b3": (5.0, 3.0, -2.0),
            },
        ),
        hud=dict(
            expr="neutral", yaw=-20.0, cam=(-0.05, 1.540, 0.72), tgt=(0.0, 1.506, 0.0), fov=24.0,
            pose={
                "chest": (1.0, -5.0, 1.0), "head": (4.5, 12.0, -2.0),
                "upper_arm_r": (-16.0, 4.0, 8.0), "forearm_r": (-46.0, 10.0, 12.0), "weapon_root": (30.0, -10.0, -16.0),
                "upper_arm_l": (5.0, 4.0, -4.0),
                "hair_b1": (5.0, 4.0, -2.0),
            },
        ),
    ),
    "han_chaeryeon": dict(
        theme=(24, 152, 92), accent=(126, 255, 188),
        cut=dict(
            expr="neutral", yaw=20.0, cam=(0.06, 1.43, 1.38), tgt=(0.0, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, -8.0, 0.0), "spine_lower": (2.0, 4.0, 1.0), "chest": (3.0, 6.0, -1.5),
                "neck": (-1.0, -2.0, 0.5), "head": (4.0, -12.0, 2.0),
                "shoulder_r": (0.0, 0.0, 4.0), "upper_arm_r": (-34.0, -24.0, -18.0), "forearm_r": (-76.0, 22.0, 14.0),
                "shoulder_l": (0.0, 0.0, -4.0), "upper_arm_l": (-22.0, 16.0, 14.0), "forearm_l": (-62.0, -16.0, -10.0),
            },
        ),
        hud=dict(
            expr="neutral", yaw=18.0, cam=(0.04, 1.540, 0.72), tgt=(0.0, 1.506, 0.0), fov=24.0,
            pose={
                "chest": (2.0, 4.0, -1.0), "head": (4.0, -10.0, 1.5),
                "upper_arm_r": (-30.0, -18.0, -14.0), "forearm_r": (-68.0, 16.0, 10.0),
            },
        ),
    ),
    "ryu_seolah": dict(
        theme=(168, 138, 102), accent=(255, 232, 186),
        cut=dict(
            expr="neutral", yaw=-18.0, cam=(-0.08, 1.44, 1.44), tgt=(-0.02, 1.35, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, 6.0, 0.0), "spine_lower": (1.0, -3.0, -1.0), "chest": (2.0, -4.0, 1.0),
                "neck": (-1.0, 2.0, -0.5), "head": (3.5, 10.0, -2.0),
                "shoulder_r": (0.0, 0.0, 3.0), "upper_arm_r": (16.0, -8.0, -6.0), "forearm_r": (-38.0, 12.0, 6.0),
                "weapon_root": (-8.0, 10.0, -16.0),
                "shoulder_l": (0.0, 0.0, -3.0), "upper_arm_l": (-18.0, 12.0, 8.0), "forearm_l": (-48.0, -10.0, -6.0),
            },
        ),
        hud=dict(
            expr="neutral", yaw=-16.0, cam=(-0.04, 1.550, 0.76), tgt=(0.0, 1.515, 0.0), fov=25.0,
            pose={
                "chest": (2.0, -4.0, 1.0), "head": (3.5, 9.0, -1.5),
                "upper_arm_r": (14.0, -6.0, -6.0), "weapon_root": (-8.0, 10.0, -16.0),
            },
        ),
    ),
    "kang_yeseul": dict(
        theme=(96, 56, 178), accent=(255, 212, 114),
        cut=dict(
            expr="smirk", yaw=20.0, cam=(0.06, 1.44, 1.44), tgt=(0.0, 1.35, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, -8.0, 0.0), "spine_lower": (2.0, 4.0, 1.0), "chest": (2.0, 5.0, -1.5),
                "neck": (-1.0, -2.0, 1.0), "head": (4.0, -12.0, 3.0),
                "shoulder_r": (0.0, 0.0, 4.0), "upper_arm_r": (14.0, -8.0, -6.0), "forearm_r": (-44.0, 12.0, 8.0),
                "weapon_root": (-10.0, 12.0, -18.0), "weapon_tassel": (6.0, 0.0, 12.0),
                "shoulder_l": (0.0, 0.0, -4.0), "upper_arm_l": (-20.0, 14.0, 10.0), "forearm_l": (-54.0, -12.0, -8.0),
                "hair_b1": (6.0, -5.0, 4.0),
            },
        ),
        hud=dict(
            expr="smirk", yaw=18.0, cam=(0.04, 1.545, 0.76), tgt=(0.0, 1.510, 0.0), fov=25.0,
            pose={
                "chest": (2.0, 4.0, -1.0), "head": (4.0, -10.0, 2.5),
                "upper_arm_r": (12.0, -6.0, -6.0), "weapon_root": (-10.0, 12.0, -18.0),
                "hair_b1": (5.0, -4.0, 3.0),
            },
        ),
    ),
    "shin_ahrin": dict(
        theme=(158, 36, 134), accent=(232, 142, 255),
        cut=dict(
            expr="smirk", yaw=-22.0, cam=(-0.08, 1.43, 1.40), tgt=(-0.01, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, 8.0, 0.0), "spine_lower": (2.0, -4.0, -1.5), "chest": (3.0, -6.0, 2.0),
                "neck": (-1.0, 3.0, -1.0), "head": (4.5, 14.0, -3.0),
                "shoulder_r": (0.0, 0.0, 4.0), "upper_arm_r": (-26.0, -18.0, -16.0), "forearm_r": (-66.0, 18.0, 14.0),
                "weapon_root": (18.0, -14.0, 24.0), "weapon_tassel": (10.0, 0.0, 10.0),
                "shoulder_l": (0.0, 0.0, -4.0), "upper_arm_l": (-28.0, 18.0, 14.0), "forearm_l": (-72.0, -16.0, -12.0),
                "hair_b1": (8.0, 6.0, -5.0),
            },
        ),
        hud=dict(
            expr="smirk", yaw=-20.0, cam=(-0.05, 1.545, 0.74), tgt=(0.0, 1.512, 0.0), fov=25.0,
            pose={
                "chest": (2.0, -5.0, 1.5), "head": (4.5, 12.0, -2.5),
                "upper_arm_r": (-24.0, -14.0, -12.0), "forearm_r": (-62.0, 14.0, 10.0),
                "hair_b1": (7.0, 5.0, -4.0),
            },
        ),
    ),
    "seo_jiyeon": dict(
        theme=(58, 108, 212), accent=(196, 224, 255),
        cut=dict(
            expr="fierce", yaw=22.0, cam=(0.08, 1.43, 1.38), tgt=(-0.01, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, -8.0, 0.0), "spine_lower": (2.0, 5.0, 1.0), "chest": (3.0, 7.0, -2.0),
                "neck": (-1.0, -3.0, 1.0), "head": (4.0, -14.0, 2.5),
                "shoulder_r": (0.0, 0.0, 4.0), "upper_arm_r": (16.0, -10.0, -6.0), "forearm_r": (-34.0, 10.0, 8.0),
                "weapon_root": (-8.0, 16.0, -18.0),
                "shoulder_l": (0.0, 0.0, -4.0), "upper_arm_l": (-22.0, 14.0, 10.0), "forearm_l": (-68.0, -14.0, -10.0),
                "hair_b1": (8.0, -12.0, 8.0), "hair_b2": (10.0, -10.0, 10.0),
            },
        ),
        hud=dict(
            expr="fierce", yaw=20.0, cam=(0.05, 1.540, 0.72), tgt=(0.0, 1.506, 0.0), fov=24.0,
            pose={"chest": (2.0, 5.0, -1.5), "head": (4.0, -12.0, 2.0), "hair_b1": (6.0, -10.0, 6.0)},
        ),
    ),
    "song_haeun": dict(
        theme=(48, 96, 178), accent=(182, 232, 255),
        cut=dict(
            expr="smirk", yaw=24.0, cam=(0.08, 1.43, 1.38), tgt=(-0.01, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, -8.0, 0.0), "spine_lower": (2.0, 4.0, 1.0), "chest": (3.0, 6.0, -1.5),
                "neck": (-1.0, -3.0, 1.0), "head": (4.5, -14.0, 2.5),
                "shoulder_r": (0.0, 0.0, 4.0), "upper_arm_r": (12.0, -10.0, -6.0), "forearm_r": (-28.0, 12.0, 8.0),
                "weapon_root": (-6.0, 14.0, -16.0),
                "shoulder_l": (0.0, 0.0, -4.0), "upper_arm_l": (-42.0, 24.0, 16.0), "forearm_l": (-82.0, -18.0, -12.0),
                "hand_l": (12.0, -24.0, 18.0),
            },
        ),
        hud=dict(
            expr="smirk", yaw=20.0, cam=(0.05, 1.540, 0.72), tgt=(0.0, 1.506, 0.0), fov=24.0,
            pose={"chest": (2.0, 5.0, -1.5), "head": (4.5, -12.0, 2.5)},
        ),
    ),
    "kwon_yoojin": dict(
        theme=(42, 168, 48), accent=(172, 255, 92),
        cut=dict(
            expr="fierce", yaw=24.0, cam=(0.08, 1.43, 1.38), tgt=(-0.01, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, -10.0, 0.0), "spine_lower": (4.0, 6.0, 1.5), "chest": (6.0, 8.0, -2.0),
                "neck": (-2.0, -4.0, 1.0), "head": (6.0, -16.0, 3.0),
                "shoulder_r": (0.0, 0.0, 6.0), "upper_arm_r": (-34.0, -24.0, -12.0), "forearm_r": (-88.0, 22.0, 14.0),
                "shoulder_l": (0.0, 0.0, -6.0), "upper_arm_l": (-38.0, 22.0, 14.0), "forearm_l": (-92.0, -24.0, -14.0),
            },
        ),
        hud=dict(
            expr="fierce", yaw=20.0, cam=(0.05, 1.540, 0.72), tgt=(0.0, 1.506, 0.0), fov=24.0,
            pose={"chest": (3.0, 6.0, -1.5), "head": (5.5, -13.0, 2.5)},
        ),
    ),
    "lim_dohee": dict(
        theme=(196, 36, 42), accent=(255, 186, 118),
        cut=dict(
            expr="fierce", yaw=22.0, cam=(0.08, 1.43, 1.38), tgt=(-0.01, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, -8.0, 0.0), "spine_lower": (2.0, 5.0, 1.0), "chest": (3.0, 7.0, -2.0),
                "neck": (-1.0, -3.0, 1.0), "head": (4.5, -14.0, 2.5),
                "shoulder_r": (0.0, 0.0, 4.0), "upper_arm_r": (16.0, -8.0, -4.0), "forearm_r": (-30.0, 10.0, 8.0),
                "weapon_root": (-8.0, 14.0, -18.0), "weapon_tassel": (10.0, 0.0, 14.0),
                "shoulder_l": (0.0, 0.0, -4.0), "upper_arm_l": (-20.0, 14.0, 8.0), "forearm_l": (-62.0, -12.0, -8.0),
                "hair_b1": (8.0, -8.0, 6.0), "hair_b2": (8.0, -6.0, 8.0),
            },
        ),
        hud=dict(
            expr="fierce", yaw=20.0, cam=(0.05, 1.540, 0.72), tgt=(0.0, 1.506, 0.0), fov=24.0,
            pose={"chest": (2.0, 5.0, -1.5), "head": (4.5, -12.0, 2.5), "hair_b1": (6.0, -6.0, 4.0)},
        ),
    ),
    "jo_ayoung": dict(
        theme=(42, 164, 188), accent=(255, 224, 112),
        cut=dict(
            expr="smirk", yaw=22.0, cam=(0.08, 1.43, 1.40), tgt=(-0.01, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, -8.0, 0.0), "spine_lower": (2.0, 4.0, 1.5), "chest": (3.0, 6.0, -2.0),
                "neck": (-1.0, -3.0, 1.0), "head": (4.0, -14.0, 3.0),
                "shoulder_r": (0.0, 0.0, 4.0), "upper_arm_r": (-22.0, -12.0, -10.0), "forearm_r": (-52.0, 14.0, 10.0),
                "weapon_root": (12.0, 12.0, -18.0),
                "shoulder_l": (0.0, 0.0, -4.0), "upper_arm_l": (-18.0, 16.0, 12.0), "forearm_l": (-56.0, -12.0, -8.0),
                "hair_b1": (7.0, -6.0, 4.0),
            },
        ),
        hud=dict(
            expr="smirk", yaw=20.0, cam=(0.05, 1.545, 0.74), tgt=(0.0, 1.512, 0.0), fov=25.0,
            pose={"chest": (2.0, 5.0, -1.5), "head": (4.0, -12.0, 2.5)},
        ),
    ),
    "moon_garam": dict(
        theme=(196, 62, 26), accent=(255, 188, 72),
        cut=dict(
            expr="smirk", yaw=22.0, cam=(0.08, 1.43, 1.40), tgt=(-0.01, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, -8.0, 0.0), "spine_lower": (2.0, 5.0, 1.0), "chest": (3.0, 7.0, -2.0),
                "neck": (-1.0, -3.0, 1.0), "head": (4.0, -14.0, 2.5),
                "shoulder_r": (0.0, 0.0, 4.0), "upper_arm_r": (14.0, -8.0, -6.0), "forearm_r": (-36.0, 12.0, 8.0),
                "weapon_root": (-8.0, 14.0, -18.0),
                "shoulder_l": (0.0, 0.0, -4.0), "upper_arm_l": (-32.0, 18.0, 16.0), "forearm_l": (-68.0, -14.0, -10.0),
            },
        ),
        hud=dict(
            expr="smirk", yaw=20.0, cam=(0.05, 1.545, 0.74), tgt=(0.0, 1.512, 0.0), fov=25.0,
            pose={"chest": (2.0, 5.0, -1.5), "head": (4.0, -12.0, 2.5)},
        ),
    ),
    "jang_soyeon": dict(
        theme=(196, 108, 22), accent=(255, 222, 92),
        cut=dict(
            expr="fierce", yaw=24.0, cam=(0.08, 1.43, 1.40), tgt=(-0.01, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, -10.0, 0.0), "spine_lower": (3.0, 6.0, 1.5), "chest": (4.0, 8.0, -2.0),
                "neck": (-1.0, -3.0, 1.0), "head": (4.5, -16.0, 2.5),
                "shoulder_r": (0.0, 0.0, 4.0), "upper_arm_r": (-16.0, -12.0, -8.0), "forearm_r": (-52.0, 14.0, 10.0),
                "weapon_root": (12.0, 14.0, -22.0),
                "shoulder_l": (0.0, 0.0, -4.0), "upper_arm_l": (-28.0, 18.0, 12.0), "forearm_l": (-74.0, -16.0, -10.0),
                "hair_b1": (8.0, -6.0, 5.0),
            },
        ),
        hud=dict(
            expr="fierce", yaw=20.0, cam=(0.05, 1.540, 0.72), tgt=(0.0, 1.506, 0.0), fov=24.0,
            pose={"chest": (2.0, 5.0, -1.5), "head": (4.5, -12.0, 2.5)},
        ),
    ),
    "yoo_eunchae": dict(
        theme=(152, 138, 114), accent=(255, 232, 166),
        cut=dict(
            expr="neutral", yaw=-22.0, cam=(-0.08, 1.43, 1.42), tgt=(-0.01, 1.34, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, 8.0, 0.0), "spine_lower": (1.0, -4.0, -1.0), "chest": (2.0, -6.0, 1.5),
                "neck": (-1.0, 3.0, -1.0), "head": (4.0, 14.0, -2.0),
                "shoulder_r": (0.0, 0.0, 4.0), "upper_arm_r": (-30.0, -20.0, -10.0), "forearm_r": (-76.0, 16.0, 12.0),
                "shoulder_l": (0.0, 0.0, -4.0), "upper_arm_l": (-46.0, 12.0, 24.0), "forearm_l": (-18.0, -8.0, -6.0),
            },
        ),
        hud=dict(
            expr="neutral", yaw=-18.0, cam=(-0.05, 1.540, 0.72), tgt=(0.0, 1.506, 0.0), fov=24.0,
            pose={"chest": (1.5, -4.0, 1.0), "head": (4.0, 11.0, -1.5)},
        ),
    ),
}


def render_portrait(char, which, w, h, out_path, bg):
    spec = PORTRAIT_SPECS[char.char_id]
    sp = spec[which]
    pose = dict(sp["pose"])
    expr = sp["expr"]
    ov = {"face": char.materials[f"face_{expr}"]} if expr != "neutral" else None
    im = char.render(
        pose, width=w, height=h, ssaa=3, global_yaw_deg=sp["yaw"], cam_pos=sp["cam"], cam_target=sp["tgt"],
        fov_deg=sp["fov"], ortho_height=None,
        key_dir=(0.74 if sp["yaw"] > 0 else -0.74, 0.36, 0.56), key_color=(1.01, 0.97, 0.94),
        rim_dir=(-0.82 if sp["yaw"] > 0 else 0.82, 0.34, -0.52),
        rim_color=RIM_COLORS.get(char.char_id, (0.86, 0.88, 1.0)),
        sky_fill=(0.36, 0.32, 0.48), ground_fill=(0.40, 0.25, 0.22), outline_scale=0.52, mat_overrides=ov,
    )
    im = finish(im)
    comp = bg.copy()
    comp.alpha_composite(im)
    comp.convert("RGB").save(out_path, optimize=True)


def bake_portraits(char):
    e3d.TEX_MAX = None
    d = os.path.join(OUT, char.char_id)
    os.makedirs(d, exist_ok=True)
    spec = PORTRAIT_SPECS[char.char_id]
    render_portrait(char, "cut", 640, 790, os.path.join(d, "portrait_cutin.png"), portrait_bg(640, 790, spec["theme"], spec["accent"]))
    render_portrait(char, "hud", 192, 192, os.path.join(d, "portrait_hud.png"), portrait_bg(192, 192, spec["theme"], spec["accent"]))
    print(f"[{char.char_id}] portraits done", flush=True)


# ------------------------------------------------------------------ T-pose preview
def tpose(char):
    """Anatomical T-pose with natural clavicle lift (±8° shoulder + ±64° upper_arm)."""
    return {
        "shoulder_r": (0.0, 0.0, -8.0), "shoulder_l": (0.0, 0.0, 8.0),
        "upper_arm_r": (0.0, 0.0, -64.0), "upper_arm_l": (0.0, 0.0, 64.0),
        "forearm_r": (0.0, 0.0, -10.0), "forearm_l": (0.0, 0.0, 10.0),
        "hand_r": (0.0, 0.0, -6.0), "hand_l": (0.0, 0.0, 6.0),
        "weapon_root": (0.0, 0.0, 0.0 if char.char_id == "shin_ahrin" else 88.0),
    }


def bake_tpose_preview(char):
    e3d.TEX_MAX = 512
    os.makedirs(PREVIEW, exist_ok=True)
    pose = tpose(char)
    bg = Image.new("RGBA", (1200, 1200), (24, 20, 32, 255))
    yy = np.linspace(0, 1, 1200)[:, None, None]
    gr = np.array(bg).astype(np.float32)
    gr[..., :3] = gr[..., :3] * (0.82 + 0.42 * (1 - yy))
    bg = Image.fromarray(np.clip(gr, 0, 255).astype(np.uint8), "RGBA")
    oh, cy, cx = TPOSE_FRAMING.get(char.char_id, (2.60, 1.05, 0.0))
    im = char.render(pose, width=1200, height=1200, ssaa=2, global_yaw_deg=0.0,
                     cam_pos=(cx, cy, 6.0), cam_target=(cx, cy, 0.0),
                     ortho_height=oh, key_dir=(0.58, 0.50, 0.64), key_color=(1.01, 0.97, 0.94),
                     rim_dir=(-0.6, 0.45, -0.7),
                     rim_color=RIM_COLORS.get(char.char_id, (0.86, 0.88, 1.0)),
                     sky_fill=(0.34, 0.32, 0.48), ground_fill=(0.38, 0.25, 0.22),
                     outline_scale=0.50)
    bg.alpha_composite(finish(im))
    ImageDraw.Draw(bg).text((22, 18), f"{char.display_name} - T-pose, textured, in-game shading", fill=(232, 186, 98, 255))
    bg.convert("RGB").save(os.path.join(PREVIEW, f"{char.char_id}_tpose.png"), optimize=True)
    print(f"[{char.char_id}] T-pose preview done", flush=True)


# ------------------------------------------------------------------ sprite sheets (Mocap-v1)
def _load_motion_doc(cid: str, st: str) -> dict:
    p = os.path.join(MOT_DIR, cid, f"{st}.json")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _compute_mocap_walk_deltas(doc: dict, fdir: int) -> list:
    """Exact 0.0-pixel-slide horizontal root deltas per frame directly from mocap root[2] trajectory."""
    data = doc["data"]
    n = len(data)
    travel_z = float(doc.get("travel_xz_per_cycle", [0.0, 0.0])[1])
    zs = [float(f["root"][2]) for f in data]
    out = []
    for fi in range(n):
        if fi == 0:
            dz = (zs[0] + travel_z) - zs[-1]
        else:
            dz = zs[fi] - zs[fi - 1]
        out.append(round(float(dz * PPM * fdir), 2))
    return out


def bake_sprites(char, workers: int = 4):
    t0 = time.time()
    shrink_faces(char, 512)
    d = os.path.join(OUT, char.char_id)
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        if f.startswith("sheet_"):
            os.remove(os.path.join(d, f))

    meta = {"format": 2, "character_id": char.char_id, "display_name": char.display_name, "ppm": PPM,
            "sheets": {"right": {}, "left": {}}, "animations": {"right": {}, "left": {}}}

    for direction, yaw_base, fdir in (("right", YAW_R, 1), ("left", YAW_L, -1)):
        for gname, states in SHEET_GROUPS.items():
            frames = {}
            docs = {}
            for st in states:
                doc = _load_motion_doc(char.char_id, st)
                docs[st] = doc
                data = doc["data"]
                n = len(data)
                loop = bool(doc.get("loop", False))

                # Build per-frame render jobs with mocap velocity-driven hair/cloth physics
                jobs = []
                for fi in range(n):
                    f = data[fi]
                    pv = (fi - 1) % n if loop else max(0, fi - 1)
                    fp = data[pv]
                    pose = {b: tuple(v) for b, v in f["rot"].items()}
                    root = f["root"]
                    roff = (0.0, float(root[1]) - 0.90, 0.0)
                    yaw = yaw_base + float(f["heading"])
                    # Compute world-space velocity vector from mocap root trajectory (+ angular spin inertia!)
                    dz_loc = float(root[2]) - float(fp["root"][2])
                    dy_loc = float(root[1]) - float(fp["root"][1])
                    if fi == 0 and loop and st in ("walk_fwd", "walk_back"):
                        dz_loc = float(doc.get("travel_xz_per_cycle", [0.0, 0.0])[1]) / max(1, n)
                    dh = (float(f["heading"]) - float(fp["heading"]))
                    # Convert forward velocity dz_loc into world X along facing direction + wind drag
                    vx_w = dz_loc * 3.8 * fdir
                    vy_w = dy_loc * 3.2
                    vz_w = math.radians(dh) * 0.45
                    if st == "dash_fwd":
                        vx_w += 0.24 * fdir
                    elif st == "backstep":
                        vx_w -= 0.22 * fdir
                    mvec = tuple(np.clip([-vx_w, -vy_w, -vz_w], -0.55, 0.55).tolist())
                    expr = expr_from_motion(doc, fi, "neutral")
                    jobs.append((fi, pose, roff, yaw, expr, mvec))

                def _run_job(job):
                    fi, pose, roff, yaw, expr, mvec = job
                    im = render_canvas(char, pose, roff, yaw, expr, motion_vec=mvec)
                    crop, ox, oy = crop_frame(im)
                    return fi, (finish(crop), ox, oy)

                with ThreadPoolExecutor(max_workers=workers) as ex:
                    for fi, res in ex.map(_run_job, jobs):
                        frames[(st, fi)] = res

                print(f"[{char.char_id}] {direction} {st} ({n}f@{doc['fps']}) {time.time() - t0:.0f}s", flush=True)

            place, sizes = shelf_pack([(k, v[0].width, v[0].height) for k, v in frames.items()])
            sheets = [Image.new("RGBA", s, (0, 0, 0, 0)) for s in sizes]
            for k, (si, x, y) in place.items():
                sheets[si].paste(frames[k][0], (x, y))
            names = []
            for si, sh in enumerate(sheets):
                fn = f"{gname}_{direction}_{si}.png"
                save_sheet(sh, os.path.join(d, fn))
                names.append(fn)
                print(f"[{char.char_id}] {fn} {sh.width}x{sh.height}", flush=True)
            meta["sheets"][direction][gname] = names
            for st in states:
                doc = docs[st]
                n = len(doc["data"])
                fl = []
                for fi in range(n):
                    si, x, y = place[(st, fi)]
                    im, ox, oy = frames[(st, fi)]
                    fl.append([si, x, y, im.width, im.height, ox, oy])
                entry = {"group": gname, "fps": int(doc["fps"]), "loop": bool(doc["loop"]), "frames": fl}
                if st in ("walk_fwd", "walk_back"):
                    entry["root_dx"] = _compute_mocap_walk_deltas(doc, fdir)
                meta["animations"][direction][st] = entry

    with open(os.path.join(d, "metadata.json"), "w") as f:
        json.dump(meta, f, separators=(",", ":"))
    print(f"[{char.char_id}] sprites done in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", default="all")
    ap.add_argument("--portraits-only", action="store_true")
    ap.add_argument("--preview-only", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    ids = list(PORTRAIT_SPECS.keys()) if a.char == "all" else [c.strip() for c in a.char.split(",") if c.strip()]
    for cid in ids:
        char = getattr(cm, "build_" + cid)()
        if not a.preview_only and not a.portraits_only and not a.no_export:
            glb = char.export_3d_assets(os.path.join(bc.DEV_MODELS, cid))
            print("exported", glb, flush=True)
        bake_tpose_preview(char)
        bake_portraits(char)
        if not a.portraits_only and not a.preview_only:
            bake_sprites(char, workers=a.workers)
        del char
        gc.collect()


if __name__ == "__main__":
    main()
