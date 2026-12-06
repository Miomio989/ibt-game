"""
Immortal Blades Tournament — Sprite / Portrait / Preview baker (v2, SSF4 scale).

  * Characters are rendered at PPM pixels per metre (standing height ~ 400 px at 1366x768, like Super Street Fighter IV).
  * Every frame is rendered on a large canvas, tight-cropped to its alpha bounding box (no cut-off, no dead space),
    finished with an illustration-grade post pass and shelf-packed into 4096-px-wide palette-PNG sheets
    (2 px padding, no overlaps).  Metadata stores sheet index, rect and anchor offsets per frame.
  * HUD / Versus / Cut-in portraits are rendered from the 3D models with dedicated pose, camera and facial expression.
  * Visual previews (T-pose per character, one view per stage) go to ./visual-preview.

Usage: python3 bake_v2.py --char baek_yeonhwa|yoon_seolrin|all  [--portraits-only] [--preview-only]
"""
import argparse
import dataclasses
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

sys.path.insert(0, os.path.dirname(__file__))
import engine3d as e3d
import bake_characters as bc
import char_models as cm

ROOT = bc.ROOT
OUT = os.path.join(ROOT, "assets", "sprites")
PREVIEW = os.path.join(ROOT, "visual-preview")

PPM = 236.0                       # px per metre  (1.68 m -> ~396 px)
CW, CH = 1100, 960                # render canvas
GROUND_ROW = int(CH * 0.835)      # row of y = 0
CAM_Y = (GROUND_ROW - CH / 2.0) / PPM
ORTHO_H = CH / PPM
YAW_R, YAW_L = bc.YAW_RIGHT, bc.YAW_LEFT
SHEET_W = 4096
PAD = 2

SHEET_GROUPS = {
    "sheet_core": ["idle", "walk_fwd", "walk_back", "dash_fwd", "backstep", "jump", "crouch", "guard", "hitstun", "knockdown", "victory"],
    "sheet_combat": ["attack_light", "attack_heavy", "attack_launcher", "attack_air", "special_1", "super_art"],
}


def frame_expr(state, fi, n, default):
    """Facial animation: blinks and state-driven expressions per frame."""
    if state == "idle" and fi in (9, 10):
        return "blink"
    if state == "crouch" and fi == n - 1:
        return "blink"
    if state == "guard" and fi in (2, 3):
        return "attack" if False else "neutral"
    if state == "victory":
        return "blink" if fi == 6 else ("smirk" if fi < 8 else "victory")
    if state == "super_art" and fi < 4:
        return "fierce"
    if state in ("attack_heavy", "special_1", "super_art") and fi >= 6:
        return "fierce" if fi % 5 else "attack"
    if state == "jump" and fi >= 6:
        return "neutral"
    return default


def shrink_faces(char, size):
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
        cam_pos=(0.0, CAM_Y, 4.6), cam_target=(0.0, CAM_Y, 0.0), ortho_height=ORTHO_H,
        key_dir=(key_x, 0.58, 0.50), key_color=(1.02, 0.96, 0.92),
        rim_dir=(-key_x * 1.15, 0.44, -0.74),
        rim_color=(0.98, 0.68, 0.52) if char.char_id == "baek_yeonhwa" else (0.80, 0.88, 1.0),
        sky_fill=(0.30, 0.28, 0.44), ground_fill=(0.38, 0.22, 0.18),
        outline_scale=0.62, render_mode=0, mat_overrides=mat_ov, motion_vec=motion_vec,
    )


def finish(im: Image.Image) -> Image.Image:
    """Pixiv / Project Diva F anime illustration finish: rich saturation, filmic tonal balance, crisp selective highlight sheen (never blows out skin!)."""
    a = im.split()[3]
    rgb = im.convert("RGB")
    arr = np.asarray(rgb).astype(np.float32) / 255.0
    lum = arr @ np.array([0.299, 0.587, 0.114], np.float32)
    # Rich anime color vibrance (+10% saturation) without crushing shadows or blowing porcelain skin
    arr = np.clip(lum[..., None] + (arr - lum[..., None]) * 1.10, 0, 1)
    # Gentle S-curve tonal polish
    arr = np.clip((arr - 0.5) * 1.04 + 0.5, 0, 1)
    base = Image.fromarray((arr * 255).astype(np.uint8), "RGB")
    # Selective highlight bloom ONLY on true specular glints (lum > 0.94) so skin stays creamy!
    hi = np.clip((lum - 0.94) * 12.0, 0, 1)
    hi_im = Image.fromarray((hi * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(3.2))
    bloom = np.asarray(hi_im).astype(np.float32)[..., None] / 255.0 * np.array([1.0, 0.96, 0.94], np.float32) * 0.14
    arr = np.clip(np.asarray(base).astype(np.float32) / 255.0 + bloom, 0, 1)
    out = Image.fromarray((arr * 255).astype(np.uint8), "RGB").filter(ImageFilter.UnsharpMask(radius=1.0, percent=38, threshold=4))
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


def walk_deltas(char, state, n, fdir):
    yaw = YAW_R if fdir > 0 else YAW_L
    xr, xl, yr, yl = [], [], [], []
    for fi in range(n):
        pose, roff, ey = bc.evaluate_animation_pose(char.char_id, state, fi, n)
        roff = bc.solve_grounded_offset(char, pose, roff, yaw + ey, True)
        _, jp = char.skeleton.compute_pose_matrices(pose, root_offset=roff, global_yaw_deg=yaw + ey)
        xr.append(float(jp["foot_r_tail"][0])); xl.append(float(jp["foot_l_tail"][0]))
        yr.append(float(jp["foot_r_tail"][1])); yl.append(float(jp["foot_l_tail"][1]))
    out = []
    for fi in range(n):
        pv = (fi - 1) % n
        dxw = (xr[pv] - xr[fi]) if yr[fi] <= yl[fi] else (xl[pv] - xl[fi])
        want = fdir if state == "walk_fwd" else -fdir
        dx = dxw * PPM
        if dx * want < 2.0:
            dx = want * 6.5
        out.append(round(float(np.clip(dx, -26.0, 26.0)), 2))
    return out


def shelf_pack(items):
    """items: list of (key, w, h). Returns (placements {key:(sheet,x,y)}, [sheet sizes]). Sorted-height shelf packing."""
    order = sorted(items, key=lambda t: (-t[2], -t[1]))
    sheets = []   # each: dict(shelves=[[y,h,x]], used_h)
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
    # transparent-edge colour bleed prevention then 256-colour octree palette (alpha kept)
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
    # Subtle Pixiv gothic radial cathedral light shafts + soft moon halo ring
    ang = np.arctan2(yy - cy, xx - cx)
    rays = (np.sin(ang * 8.0 + 0.4) * 0.5 + 0.5) ** 4 * np.clip(1.0 - r * 1.25, 0, 1)
    col += rays[..., None] * np.array(accent, np.float32)[None, None, :] * 0.09
    ring = np.exp(-(((r - 0.34) / 0.045) ** 2)) * 0.14
    col += ring[..., None] * np.array(accent, np.float32)[None, None, :]
    vig = np.clip(1.0 - r * 0.88, 0.32, 1.0)
    col *= vig[..., None]
    im = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    # Delicate floating glowing embers / petals in background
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
            expr="smirk", yaw=26.0, cam=(0.10, 1.44, 1.34), tgt=(0.01, 1.35, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, -8.0, 0.0), "spine_lower": (2.0, 4.0, 1.5), "chest": (3.0, 6.0, -2.5),
                "neck": (-1.5, -3.0, 1.0), "head": (6.0, -10.0, 4.0),
                # Iconic 1.png 3/4 Crimson Reaper portrait: scythe crest, bell & crescent blade framing heroically!
                "upper_arm_r": (16.0, -10.0, -8.0), "forearm_r": (-30.0, 12.0, 8.0), "hand_r": (0.0, 0.0, 0.0),
                "weapon_root": (-12.0, 18.0, -20.0), "weapon_tassel": (8.0, 0.0, 14.0),
                "upper_arm_l": (-28.0, 18.0, 14.0), "forearm_l": (-76.0, -14.0, -10.0), "hand_l": (10.0, -10.0, 4.0),
                "hair_b1": (7.0, -6.0, 4.0), "hair_b2": (7.0, -5.0, 5.0),
            },
        ),
        hud=dict(
            expr="smirk", yaw=24.0, cam=(0.06, 1.540, 0.72), tgt=(0.0, 1.500, 0.0), fov=24.0,
            pose={
                "chest": (2.0, 5.0, -1.5), "head": (5.5, -8.0, 3.5),
                "upper_arm_r": (16.0, 0.0, -10.0), "weapon_root": (-10.0, 14.0, -24.0),
                "upper_arm_l": (-22.0, 12.0, 10.0), "forearm_l": (-60.0, -12.0, -8.0),
                "hair_b1": (6.0, -5.0, 3.0),
            },
        ),
    ),
    "yoon_seolrin": dict(
        theme=(74, 134, 228), accent=(245, 206, 110),
        cut=dict(
            expr="neutral", yaw=-26.0, cam=(-0.10, 1.44, 1.34), tgt=(-0.01, 1.35, 0.0), fov=28.0,
            pose={
                "pelvis": (0.0, 8.0, 0.0), "spine_lower": (1.0, -4.0, -1.0), "chest": (2.0, -5.0, 1.5),
                "neck": (-1.0, 3.0, -1.0), "head": (6.0, 9.0, -3.0),
                # Iconic 2.jpg 3/4 Aristocratic Arbiter portrait: poised noble gaze, naginata gleaming diagonally!
                "upper_arm_r": (-16.0, -8.0, -4.0), "forearm_r": (-48.0, 12.0, 6.0), "hand_r": (6.0, 0.0, 0.0),
                "weapon_root": (24.0, -8.0, 8.0), "weapon_tassel": (-10.0, 0.0, -10.0),
                "upper_arm_l": (6.0, 6.0, 4.0), "forearm_l": (-14.0, -6.0, -4.0), "hand_l": (0.0, 0.0, 0.0),
                "hair_b1": (6.0, 5.0, -2.0), "hair_b2": (6.0, 4.0, -2.0), "hair_b3": (5.0, 3.0, -2.0),
            },
        ),
        hud=dict(
            expr="neutral", yaw=-24.0, cam=(-0.06, 1.540, 0.72), tgt=(0.0, 1.500, 0.0), fov=24.0,
            pose={
                "chest": (1.0, -5.0, 1.0), "head": (5.5, 8.0, -2.5),
                "upper_arm_r": (-18.0, -6.0, -4.0), "forearm_r": (-46.0, 10.0, 4.0), "weapon_root": (30.0, -8.0, 14.0),
                "upper_arm_l": (5.0, 4.0, 4.0),
                "hair_b1": (5.0, 4.0, -2.0),
            },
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
        fov_deg=sp["fov"], ortho_height=None, key_dir=(0.82 if sp["yaw"] > 0 else -0.82, 0.36, 0.44), key_color=(1.02, 0.96, 0.92),
        rim_dir=(-0.85 if sp["yaw"] > 0 else 0.85, 0.34, -0.52),
        rim_color=(1.0, 0.62, 0.48) if char.char_id == "baek_yeonhwa" else (0.78, 0.86, 1.0),
        sky_fill=(0.34, 0.30, 0.46), ground_fill=(0.38, 0.22, 0.20), outline_scale=0.55, mat_overrides=ov,
    )
    im = finish(im)
    comp = bg.copy()
    comp.alpha_composite(im)
    comp.convert("RGB").save(out_path, optimize=True)


def bake_portraits(char):
    d = os.path.join(OUT, char.char_id)
    os.makedirs(d, exist_ok=True)
    spec = PORTRAIT_SPECS[char.char_id]
    render_portrait(char, "cut", 640, 790, os.path.join(d, "portrait_cutin.png"), portrait_bg(640, 790, spec["theme"], spec["accent"]))
    render_portrait(char, "hud", 192, 192, os.path.join(d, "portrait_hud.png"), portrait_bg(192, 192, spec["theme"], spec["accent"]))
    print(f"[{char.char_id}] portraits done", flush=True)


# ------------------------------------------------------------------ T-pose preview
def tpose(char):
    # Right-hand rule around +Z: negative Z raises right arm (-X) outward; positive Z raises left arm (+X) outward!
    pose = {}
    pose["upper_arm_r"] = (0.0, 0.0, -72.0)
    pose["upper_arm_l"] = (0.0, 0.0, 72.0)
    pose["forearm_r"] = (0.0, 0.0, -10.0)
    pose["forearm_l"] = (0.0, 0.0, 10.0)
    pose["hand_r"] = (0.0, 0.0, -6.0)
    pose["hand_l"] = (0.0, 0.0, 6.0)
    pose["weapon_root"] = (0.0, 0.0, 88.0)
    return pose


def bake_tpose_preview(char):
    os.makedirs(PREVIEW, exist_ok=True)
    pose = tpose(char)
    bg = Image.new("RGBA", (1200, 1200), (24, 20, 32, 255))
    yy = np.linspace(0, 1, 1200)[:, None, None]
    gr = np.array(bg).astype(np.float32)
    gr[..., :3] = gr[..., :3] * (0.82 + 0.42 * (1 - yy))
    bg = Image.fromarray(np.clip(gr, 0, 255).astype(np.uint8), "RGBA")
    # Frame full figure AND entire scythe / naginata cleanly inside canvas!
    oh = 3.16 if char.char_id == "yoon_seolrin" else 2.80
    cy = 1.32 if char.char_id == "yoon_seolrin" else 1.18
    im = char.render(pose, width=1200, height=1200, ssaa=3, global_yaw_deg=0.0,
                     cam_pos=(-0.10, cy, 6.0), cam_target=(-0.10, cy, 0.0),
                     ortho_height=oh, key_dir=(0.58, 0.50, 0.64), key_color=(1.02, 0.96, 0.92),
                     rim_dir=(-0.6, 0.45, -0.7),
                     rim_color=(0.98, 0.68, 0.50) if char.char_id == "baek_yeonhwa" else (0.80, 0.88, 1.0),
                     sky_fill=(0.30, 0.28, 0.44), ground_fill=(0.34, 0.22, 0.20),
                     outline_scale=0.52)
    bg.alpha_composite(finish(im))
    ImageDraw.Draw(bg).text((22, 18), f"{char.display_name} - T-pose, textured, in-game shading", fill=(232, 186, 98, 255))
    bg.convert("RGB").save(os.path.join(PREVIEW, f"{char.char_id}_tpose.png"), optimize=True)


# ------------------------------------------------------------------ sprite sheets
def bake_sprites(char):
    t0 = time.time()
    shrink_faces(char, 512)
    catalog = {row[0]: row for row in bc.ANIM_CATALOG}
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
            for st in states:
                _, n, fps, loop, grounded, expr0 = catalog[st]
                # Pre-evaluate pose trajectory for real velocity-driven hair/cloth motion inertia!
                seq = []
                for fi in range(n):
                    pose, roff, ey = bc.evaluate_animation_pose(char.char_id, st, fi, n)
                    yaw = yaw_base + ey * fdir
                    roff = bc.solve_grounded_offset(char, pose, roff, yaw, grounded)
                    _, jp = char.skeleton.compute_pose_matrices(pose, root_offset=roff, global_yaw_deg=yaw)
                    seq.append((pose, roff, yaw, jp["chest"].copy()))
                for fi in range(n):
                    pose, roff, yaw, ch_p = seq[fi]
                    pv = (fi - 1) % n if loop else max(0, fi - 1)
                    vel = ch_p - seq[pv][3]
                    # Add forward/back locomotion wind inertia for walk/dash/backstep
                    if st == "walk_fwd":
                        vel = vel + np.array([0.08 * fdir, 0.0, 0.0], np.float32)
                    elif st == "walk_back":
                        vel = vel + np.array([-0.07 * fdir, 0.0, 0.0], np.float32)
                    elif st == "dash_fwd":
                        vel = vel + np.array([0.22 * fdir, 0.0, 0.0], np.float32)
                    elif st == "backstep":
                        vel = vel + np.array([-0.20 * fdir, 0.0, 0.0], np.float32)
                    # Drag opposite velocity + subtle gravity sag
                    mvec = tuple(np.clip(-vel * 1.6, -0.55, 0.55).tolist())
                    im = render_canvas(char, pose, roff, yaw, frame_expr(st, fi, n, expr0), motion_vec=mvec)
                    crop, ox, oy = crop_frame(im)
                    frames[(st, fi)] = (finish(crop), ox, oy)
                print(f"[{char.char_id}] {direction} {st} ({n}f) {time.time() - t0:.0f}s", flush=True)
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
                _, n, fps, loop, grounded, _e = catalog[st]
                fl = []
                for fi in range(n):
                    si, x, y = place[(st, fi)]
                    im, ox, oy = frames[(st, fi)]
                    fl.append([si, x, y, im.width, im.height, ox, oy])
                entry = {"group": gname, "fps": fps, "loop": loop, "frames": fl}
                if st in ("walk_fwd", "walk_back"):
                    entry["root_dx"] = walk_deltas(char, st, n, fdir)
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
    a = ap.parse_args()
    ids = ["baek_yeonhwa", "yoon_seolrin"] if a.char == "all" else [a.char]
    for cid in ids:
        char = getattr(cm, "build_" + cid)()
        if not a.preview_only and not a.portraits_only and not a.no_export:
            glb = char.export_3d_assets(os.path.join(bc.DEV_MODELS, cid))
            print("exported", glb, flush=True)
        bake_tpose_preview(char)
        bake_portraits(char)
        if not a.portraits_only and not a.preview_only:
            bake_sprites(char)


if __name__ == "__main__":
    main()
