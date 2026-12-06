"""
Immortal Blades Tournament — Chinese-MMO / Xianxia / Anime Combat VFX Sprite Sheet Generator
Creates luminous, calligraphic, layered Oriental-Gothic combat VFX sheets (ink-brush slash arcs,
lotus burst hitsparks, Taoist/Buddhist mandala guard shields, temple-bell sonic rings,
frost-moon piercing lances, and overdrive gothic flame pillars).
"""
import json
import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VFX_DIR = os.path.join(ROOT, "assets", "vfx")
PREVIEW_DIR = os.path.join(ROOT, "visual-preview")


def render_calligraphic_slash_sheet(out_path, col_outer, col_mid, col_core, n_frames=8, fw=256, fh=256):
    """Sweeping Wuxia/MMO calligraphic energy crescent slash with ink wisps & luminous hot core."""
    sheet = Image.new("RGBA", (fw * n_frames, fh), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    cx, cy = fw * 0.44, fh * 0.52
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-4
    ang = np.arctan2(dy, dx)  # -pi..pi

    for fi in range(n_frames):
        u = fi / float(n_frames - 1)
        # Arc sweeps across from -140 deg to +110 deg
        head_a = math.radians(-115.0 + u * 235.0)
        tail_a = head_a - math.radians(125.0 * (1.0 - 0.35 * u))
        fade = math.sin(min(1.0, u * 1.15) * math.pi) ** 0.72
        if fi == 0:
            fade = 0.75

        # Wrapped angular position along arc [0=tail .. 1=head]
        da = (ang - tail_a + math.pi) % (2 * math.pi) - math.pi
        span = max(0.2, head_a - tail_a)
        arc_t = da / span
        in_arc = (arc_t >= 0.0) & (arc_t <= 1.0)

        # Crescent radius tapers razor-sharp at head and wisps out at tail
        taper = (np.maximum(0.0, np.sin(np.clip(arc_t, 0.0, 1.0) * math.pi)) ** 0.65) * (0.45 + 0.55 * np.clip(arc_t, 0.0, 1.0))
        r_target = fw * (0.31 + 0.06 * u)
        thick = (24.0 + 18.0 * taper) * (1.0 - 0.35 * u)
        # Calligraphic ink-flame striations along radius
        striation = 0.75 + 0.25 * np.sin(r * 0.35 + ang * 7.0 - u * 8.0) + 0.16 * np.cos(ang * 19.0)
        dist_r = np.abs(r - r_target) / np.maximum(2.0, thick)
        band = np.exp(-(dist_r ** 2.2) * 2.4) * np.where(in_arc, taper, 0.0) * fade * np.clip(striation, 0.2, 1.3)
        core = np.exp(-((np.abs(r - (r_target + 4.0)) / np.maximum(1.5, thick * 0.26)) ** 2.0) * 3.0) * np.where(in_arc, taper, 0.0) * fade

        # Blend outer -> mid -> radiant white core
        alpha = np.clip((band * 1.25 + core * 0.9), 0.0, 1.0)
        m1 = np.clip(band * 1.4, 0.0, 1.0)
        m2 = np.clip(core * 1.5, 0.0, 1.0)

        rgb = np.zeros((fh, fw, 3), dtype=np.float32)
        for c in range(3):
            col = col_outer[c] * (1.0 - m1) + col_mid[c] * m1
            col = col * (1.0 - m2) + col_core[c] * m2
            rgb[:, :, c] = col

        rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
        rgba[:, :, :3] = np.clip(rgb, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        fr = Image.fromarray(rgba, "RGBA")

        # Add crackling calligraphic energy sparks along slash front
        d = ImageDraw.Draw(fr)
        rng = np.random.default_rng(100 + fi * 17)
        for _ in range(14):
            sa = rng.uniform(tail_a, head_a)
            sr = r_target + rng.uniform(-24, 24)
            sx, sy = cx + math.cos(sa) * sr, cy + math.sin(sa) * sr
            ex, ey = sx + math.cos(sa + 0.5) * rng.uniform(6, 20), sy + math.sin(sa + 0.5) * rng.uniform(6, 20)
            d.line([(sx, sy), (ex, ey)], fill=(*col_core, int(235 * fade)), width=2)
        sheet.paste(fr, (fi * fw, 0))
    # Premultiply RGB by alpha so additive BLEND_RGB_ADD never draws a square box!
    _a = np.asarray(sheet, dtype=np.float32)
    _a[..., :3] *= (_a[..., 3:4] / 255.0)
    sheet = Image.fromarray(np.clip(_a, 0, 255).astype(np.uint8), 'RGBA')
    sheet.save(out_path, optimize=True)
    return sheet


def render_hitspark_sheet(out_path, col_outer, col_mid, col_core, n_frames=8, fw=192, fh=192):
    """Explosive Chinese-MMO lotus-star hitspark with expanding sonic ring & petal shards."""
    sheet = Image.new("RGBA", (fw * n_frames, fh), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    cx, cy = fw * 0.5, fh * 0.5
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-4
    ang = np.arctan2(dy, dx)

    for fi in range(n_frames):
        u = fi / float(n_frames - 1)
        fade = (1.0 - u) ** 0.72
        ring_r = 14.0 + u * 74.0
        ring = np.exp(-((r - ring_r) / (9.0 - 5.0 * u)) ** 2) * fade * 0.95
        # 8-pointed ornate lotus/star flare burst
        rays = (np.abs(np.cos(ang * 4.0 + u * 0.5)) ** 5.0) * np.exp(-r / (26.0 + 48.0 * u)) * fade * 1.4
        core = np.exp(-(r / (22.0 * (1.0 - 0.65 * u) + 4.0)) ** 2) * fade * 1.35

        inten = np.clip(ring + rays + core, 0.0, 1.0)
        c_mix = np.clip(core * 1.2 + rays * 0.5, 0.0, 1.0)
        rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
        for c in range(3):
            col = col_outer[c] * (1.0 - inten) + col_mid[c] * inten
            col = col * (1.0 - c_mix) + col_core[c] * c_mix
            rgba[:, :, c] = np.clip(col, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(inten * 255.0, 0, 255).astype(np.uint8)
        fr = Image.fromarray(rgba, "RGBA")
        # Crisp flying lotus diamond shards
        d = ImageDraw.Draw(fr)
        for k in range(10):
            ka = k * (2 * math.pi / 10.0) + 0.25 * u
            dist = 18.0 + u * 72.0 + (k % 3) * 10.0
            px, py = cx + math.cos(ka) * dist, cy + math.sin(ka) * dist
            sz = (7.5 - 5.0 * u)
            ca, sa = math.cos(ka), math.sin(ka)
            pts = [
                (px + ca * sz * 2.2, py + sa * sz * 2.2),
                (px - sa * sz * 0.6, py + ca * sz * 0.6),
                (px - ca * sz * 1.4, py - sa * sz * 1.4),
                (px + sa * sz * 0.6, py - ca * sz * 0.6),
            ]
            d.polygon(pts, fill=(*col_core, int(240 * fade)))
        sheet.paste(fr, (fi * fw, 0))
    # Premultiply RGB by alpha so additive BLEND_RGB_ADD never draws a square box!
    _a = np.asarray(sheet, dtype=np.float32)
    _a[..., :3] *= (_a[..., 3:4] / 255.0)
    sheet = Image.fromarray(np.clip(_a, 0, 255).astype(np.uint8), 'RGBA')
    sheet.save(out_path, optimize=True)
    return sheet


def render_guard_mandala_sheet(out_path, n_frames=8, fw=192, fh=192):
    """Rotating sacred Oriental-Gothic octagonal Taoist/Buddhist rune barrier shield."""
    sheet = Image.new("RGBA", (fw * n_frames, fh), (0, 0, 0, 0))
    cx, cy = fw // 2, fh // 2
    for fi in range(n_frames):
        u = fi / float(n_frames - 1)
        fade = math.sin(min(1.0, (0.15 + u * 0.85)) * math.pi)
        rot = u * math.pi * 0.5
        fr = Image.new("RGBA", (fw, fh), (0, 0, 0, 0))
        d = ImageDraw.Draw(fr)
        rad = 44 + u * 30
        # Soft luminous barrier disc
        for rr in range(int(rad + 14), 8, -4):
            a = int(52 * fade * (1.0 - rr / (rad + 16)))
            d.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], fill=(120, 175, 255, a))
        # Twin counter-rotating octagonal sacred geometric sigils (Bagua / Dharma style)
        for sign, r_m, col in [(1, rad, (255, 214, 118, int(235 * fade))), (-1, rad * 0.78, (152, 224, 255, int(220 * fade)))]:
            pts = []
            for k in range(9):
                a = rot * sign + k * (2 * math.pi / 8.0)
                pts.append((cx + math.cos(a) * r_m, cy + math.sin(a) * r_m))
            d.line(pts, fill=col, width=3)
            # Inner interlocking star
            for k in range(8):
                a1 = rot * sign + k * (2 * math.pi / 8.0)
                a2 = rot * sign + ((k + 3) % 8) * (2 * math.pi / 8.0)
                d.line([
                    (cx + math.cos(a1) * r_m, cy + math.sin(a1) * r_m),
                    (cx + math.cos(a2) * r_m, cy + math.sin(a2) * r_m),
                ], fill=(col[0], col[1], col[2], int(col[3] * 0.55)), width=1)
        d.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(255, 240, 195, int(245 * fade)), width=3)
        sheet.paste(fr, (fi * fw, 0))
    # Premultiply RGB by alpha so additive BLEND_RGB_ADD never draws a square box!
    _a = np.asarray(sheet, dtype=np.float32)
    _a[..., :3] *= (_a[..., 3:4] / 255.0)
    sheet = Image.fromarray(np.clip(_a, 0, 255).astype(np.uint8), 'RGBA')
    sheet.save(out_path, optimize=True)
    return sheet


def render_special_wave_sheet(out_path, kind="bell", n_frames=10, fw=256, fh=256):
    """
    Signature Chinese-MMO Special & Overdrive VFX:
      - kind == 'bell': Baek Yeon-hwa Crimson Bell Toll — expanding lotus mandala shockwave + crimson petals!
      - kind == 'moon': Yoon Seol-rin Frost-Moon Piercer — blazing silver-indigo crescent lance surge!
      - kind == 'super': Overdrive Gothic Crimson-Gold Flame Pillar + swirling runes!
    """
    sheet = Image.new("RGBA", (fw * n_frames, fh), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    cx, cy = fw * 0.5, fh * 0.5
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy) + 1e-4
    ang = np.arctan2(dy, dx)

    for fi in range(n_frames):
        u = fi / float(n_frames - 1)
        fade = math.sin(max(0.08, min(0.98, u)) * math.pi) ** 0.55
        if kind == "bell":
            ring_r = 22.0 + u * 96.0
            petal_mod = 1.0 + 0.14 * np.cos(ang * 8.0 + u * 4.0)
            ring1 = np.exp(-((r / petal_mod - ring_r) / 11.0) ** 2) * fade
            ring2 = np.exp(-((r - ring_r * 0.65) / 6.0) ** 2) * fade * 0.8
            aura = np.exp(-(r / (36.0 + 62.0 * u)) ** 2) * fade * 0.45
            inten = np.clip(ring1 * 1.1 + ring2 + aura, 0.0, 1.0)
            core = np.clip(ring1 * 0.9 + ring2 * 0.7, 0.0, 1.0)
            rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
            rgba[:, :, 0] = np.clip(210 + 45 * core, 0, 255).astype(np.uint8)
            rgba[:, :, 1] = np.clip(24 + 170 * core, 0, 255).astype(np.uint8)
            rgba[:, :, 2] = np.clip(48 + 70 * core, 0, 255).astype(np.uint8)
            rgba[:, :, 3] = np.clip(inten * 245.0, 0, 255).astype(np.uint8)
            fr = Image.fromarray(rgba, "RGBA")
            d = ImageDraw.Draw(fr)
            # Swirling crimson lotus petals
            for k in range(12):
                pa = k * (2 * math.pi / 12.0) + u * 2.4
                pr = ring_r * (0.72 + 0.35 * ((k % 3) / 2.0))
                px, py = cx + math.cos(pa) * pr, cy + math.sin(pa) * pr
                d.ellipse([px - 6, py - 3, px + 6, py + 3], fill=(255, 88, 108, int(230 * fade)))
        elif kind == "moon":
            # Forward piercing silver-azure calligraphic lance wave (left-to-right thrust!)
            px_head = fw * (0.18 + u * 0.76)
            lx = xx - px_head
            ly = yy - cy
            # Sharp arrowhead shock cone pointing +X
            cone = np.exp(-((ly / np.maximum(5.0, 44.0 - lx * 0.35)) ** 2)) * np.exp(-np.maximum(0.0, -lx) / 72.0) * np.where(lx < 22.0, np.exp(-np.maximum(0.0, lx) / 8.0), 0.0)
            core = np.exp(-((ly / 6.5) ** 2)) * np.exp(-np.maximum(0.0, -lx) / 110.0) * np.where(lx < 16.0, 1.0, 0.0)
            streak = 0.75 + 0.25 * np.sin(ly * 0.55 + lx * 0.14 - u * 12.0)
            inten = np.clip((cone * 1.15 * streak + core * 1.1) * fade, 0.0, 1.0)
            rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
            rgba[:, :, 0] = np.clip(110 + 145 * core, 0, 255).astype(np.uint8)
            rgba[:, :, 1] = np.clip(175 + 80 * core, 0, 255).astype(np.uint8)
            rgba[:, :, 2] = 255
            rgba[:, :, 3] = np.clip(inten * 250.0, 0, 255).astype(np.uint8)
            fr = Image.fromarray(rgba, "RGBA")
        else:
            # Overdrive Gothic Crimson-Gold Flame Aura Pillar
            xw = 52.0 + 36.0 * math.sin(u * math.pi)
            swirl = np.sin(yy * 0.09 + u * 10.0 + np.sin(xx * 0.08) * 2.0)
            col_shape = np.exp(-((dx + swirl * 16.0) / xw) ** 2) * np.clip(1.15 - (fh - yy) / (fh * 1.05), 0.0, 1.0)
            core = np.exp(-(dx / (xw * 0.35)) ** 2) * (0.65 + 0.35 * swirl)
            inten = np.clip((col_shape * 1.1 + core * 0.55) * fade, 0.0, 1.0)
            rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
            rgba[:, :, 0] = np.clip(195 + 60 * core, 0, 255).astype(np.uint8)
            rgba[:, :, 1] = np.clip(28 + 165 * core, 0, 255).astype(np.uint8)
            rgba[:, :, 2] = np.clip(54 + 60 * core, 0, 255).astype(np.uint8)
            rgba[:, :, 3] = np.clip(inten * 235.0, 0, 255).astype(np.uint8)
            fr = Image.fromarray(rgba, "RGBA")
        sheet.paste(fr, (fi * fw, 0))
    # Premultiply RGB by alpha so additive BLEND_RGB_ADD never draws a square box!
    _a = np.asarray(sheet, dtype=np.float32)
    _a[..., :3] *= (_a[..., 3:4] / 255.0)
    sheet = Image.fromarray(np.clip(_a, 0, 255).astype(np.uint8), 'RGBA')
    sheet.save(out_path, optimize=True)
    return sheet




def render_talisman_projectile_sheet(out_path, n_frames=8, fw=192, fh=192):
    """Spinning Oriental-Gothic Lunar Ofuda Talisman projectile with glowing indigo-gold spirit aura (Kang Ye-seul)."""
    sheet = Image.new("RGBA", (fw * n_frames, fh), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    cx, cy = fw * 0.5, fh * 0.5
    dx, dy = xx - cx, yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    for fi in range(n_frames):
        u = fi / float(n_frames)
        phase = u * 2.0 * math.pi
        # Trailing spirit comet + glowing crescent ring
        comet = np.exp(-((dy / 26.0) ** 2)) * np.exp(-(((dx + 22.0) / 56.0) ** 2)) * (dx < 26.0)
        aura = np.exp(-((rr / 54.0) ** 2)) * (0.75 + 0.25 * np.sin(ang * 4.0 - phase * 2.0))
        ring = np.exp(-(((rr - 46.0) / 7.5) ** 2)) * (0.55 + 0.45 * np.cos(ang * 2.0 + phase))
        inten = np.clip(comet * 0.85 + aura * 0.90 + ring * 0.95, 0.0, 1.0)
        rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
        rgba[:, :, 0] = np.clip(122 + 133 * ring + 70 * aura, 0, 255).astype(np.uint8)
        rgba[:, :, 1] = np.clip(84 + 132 * ring + 44 * comet, 0, 255).astype(np.uint8)
        rgba[:, :, 2] = np.clip(235 + 20 * aura, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(inten * 240.0, 0, 255).astype(np.uint8)
        fr = Image.fromarray(rgba, "RGBA")
        # Crisp rotating parchment Ofuda talisman core with crimson seal
        card = Image.new("RGBA", (88, 128), (0, 0, 0, 0))
        cd = ImageDraw.Draw(card)
        cd.rectangle([20, 14, 68, 114], fill=(248, 236, 206, 245), outline=(238, 186, 84, 255), width=3)
        cd.line([(44, 26), (44, 102)], fill=(196, 38, 56, 255), width=4)
        for ky in (38, 56, 74, 90):
            cd.line([(30, ky), (58, ky - 4)], fill=(48, 28, 66, 255), width=3)
        card = card.rotate(-22.0 + 14.0 * math.sin(phase), resample=Image.Resampling.BICUBIC, expand=True)
        fr.alpha_composite(card, (int(cx - card.width * 0.5), int(cy - card.height * 0.5)))
        sheet.paste(fr, (fi * fw, 0))
    # Premultiply RGB by alpha so additive BLEND_RGB_ADD never draws a square box!
    _a = np.asarray(sheet, dtype=np.float32)
    _a[..., :3] *= (_a[..., 3:4] / 255.0)
    sheet = Image.fromarray(np.clip(_a, 0, 255).astype(np.uint8), 'RGBA')
    sheet.save(out_path, optimize=True)
    return sheet


def render_just_parry_sheet(out_path, n_frames=8, fw=224, fh=224):
    """Dazzling Golden Sacred Lotus Perfect-Parry burst!"""
    sheet = Image.new("RGBA", (fw * n_frames, fh), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    cx, cy = fw * 0.5, fh * 0.5
    dx, dy = xx - cx, yy - cy
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    for fi in range(n_frames):
        u = fi / float(max(1, n_frames - 1))
        fade = math.sin(min(1.0, u * 1.15) * math.pi) ** 0.55
        r_ring = 22.0 + 76.0 * (u ** 0.72)
        ring = np.exp(-(((rr - r_ring) / (9.0 * (1.15 - 0.5 * u))) ** 2))
        petals = np.exp(-(((rr - r_ring * 0.75) / 14.0) ** 2)) * (np.cos(ang * 8.0 + u * 2.5) * 0.5 + 0.5) ** 2
        star = np.exp(-((np.abs(dx) / (10.0 * (1.2 - u))) ** 2)) * np.exp(-((rr / (96.0 * (0.4 + 0.8 * u))) ** 2))
        star += np.exp(-((np.abs(dy) / (10.0 * (1.2 - u))) ** 2)) * np.exp(-((rr / (96.0 * (0.4 + 0.8 * u))) ** 2))
        inten = np.clip((ring * 1.1 + petals * 0.85 + star * 0.9) * fade, 0.0, 1.0)
        rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
        rgba[:, :, 0] = 255
        rgba[:, :, 1] = np.clip(208 + 47 * star, 0, 255).astype(np.uint8)
        rgba[:, :, 2] = np.clip(112 + 143 * star, 0, 255).astype(np.uint8)
        rgba[:, :, 3] = np.clip(inten * 252.0, 0, 255).astype(np.uint8)
        sheet.paste(Image.fromarray(rgba, "RGBA"), (fi * fw, 0))
    # Premultiply RGB by alpha so additive BLEND_RGB_ADD never draws a square box!
    _a = np.asarray(sheet, dtype=np.float32)
    _a[..., :3] *= (_a[..., 3:4] / 255.0)
    sheet = Image.fromarray(np.clip(_a, 0, 255).astype(np.uint8), 'RGBA')
    sheet.save(out_path, optimize=True)
    return sheet


def render_frost_gale_sheet(out_path: str) -> Image.Image:
    """Song Ha-eun's Frost-Fan Crescent Gale projectile: swirling icy-azure wind-blade wave (premultiplied)."""
    n_frames, fw, fh = 8, 224, 224
    sheet = Image.new("RGBA", (fw * n_frames, fh), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    dx = (xx - fw * 0.50) / (fw * 0.5)
    dy = (yy - fh * 0.50) / (fh * 0.5)
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    for fi in range(n_frames):
        u = fi / float(n_frames)
        # Sweeping forward crescent wind-blade arc pointing +X with spiraling frost trails!
        arc_r = 0.56 + 0.05 * math.sin(u * 2.0 * math.pi)
        ang_w = np.exp(-((ang / 0.88) ** 2))
        blade = np.exp(-(((rr - arc_r) / 0.13) ** 2)) * ang_w
        inner = np.exp(-(((rr - (arc_r - 0.14)) / 0.10) ** 2)) * np.exp(-((ang / 0.72) ** 2)) * 0.65
        swirl = np.exp(-(((rr - 0.34) / 0.20) ** 2)) * (0.5 + 0.5 * np.sin(ang * 5.0 - u * 12.566)) * 0.55 * (dx > -0.35)
        core = np.exp(-(((rr - arc_r) / 0.05) ** 2)) * np.exp(-((ang / 0.65) ** 2))
        inten = np.clip(blade * 1.15 + inner + swirl, 0.0, 1.0)
        rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
        rgba[..., 0] = np.clip(110 + 145 * core, 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip(195 + 60 * core, 0, 255).astype(np.uint8)
        rgba[..., 2] = 255
        rgba[..., 3] = np.clip(inten * 248.0, 0, 255).astype(np.uint8)
        sheet.paste(Image.fromarray(rgba, "RGBA"), (fi * fw, 0))
    _a = np.asarray(sheet, dtype=np.float32)
    _a[..., :3] *= (_a[..., 3:4] / 255.0)
    sheet = Image.fromarray(np.clip(_a, 0, 255).astype(np.uint8), "RGBA")
    sheet.save(out_path, optimize=True)
    return sheet


def render_crimson_javelin_sheet(out_path: str) -> Image.Image:
    """Lim Do-hee's Crimson Throwing Javelin projectile: razor steel spear bolt trailing blazing crimson ribbon & sparks."""
    n_frames, fw, fh = 8, 256, 160
    sheet = Image.new("RGBA", (fw * n_frames, fh), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    cy = fh * 0.50
    for fi in range(n_frames):
        u = fi / float(n_frames)
        # Tapered spearhead pointing right (+X) + blazing plasma-crimson ribbon wake behind
        wave = 10.0 * np.sin(xx * 0.065 - u * 12.566) * np.clip((fw * 0.72 - xx) / (fw * 0.72), 0.0, 1.0)
        dy = yy - (cy + wave * 0.35)
        dy_s = yy - cy
        # Metallic lance core from x=40..238
        shaft = np.exp(-((dy_s / 4.2) ** 2)) * np.clip((xx - 36.0) / 28.0, 0.0, 1.0) * np.clip((242.0 - xx) / 14.0, 0.0, 1.0)
        head = np.exp(-((dy_s / np.maximum(2.0, (244.0 - xx) * 0.34)) ** 2)) * (xx >= 186.0) * (xx <= 244.0)
        # Blazing crimson ribbon trail + speed cone
        trail = np.exp(-((dy / 16.0) ** 2)) * np.clip(xx / 180.0, 0.0, 1.0) * np.clip((232.0 - xx) / 36.0, 0.0, 1.0)
        cone = np.exp(-(((np.abs(dy_s) - np.maximum(0.0, (240.0 - xx) * 0.24)) / 8.5) ** 2)) * (xx > 120.0) * (xx < 238.0) * 0.72
        core = np.clip(shaft * 1.2 + head * 1.3, 0.0, 1.0)
        inten = np.clip(core + trail * 0.92 + cone, 0.0, 1.0)
        rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
        rgba[..., 0] = 255
        rgba[..., 1] = np.clip(48 + 204 * core + 72 * cone, 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip(54 + 196 * core + 30 * cone, 0, 255).astype(np.uint8)
        rgba[..., 3] = np.clip(inten * 252.0, 0, 255).astype(np.uint8)
        sheet.paste(Image.fromarray(rgba, "RGBA"), (fi * fw, 0))
    _a = np.asarray(sheet, dtype=np.float32)
    _a[..., :3] *= (_a[..., 3:4] / 255.0)
    sheet = Image.fromarray(np.clip(_a, 0, 255).astype(np.uint8), "RGBA")
    sheet.save(out_path, optimize=True)
    return sheet


def render_blade_surge_sheet(out_path: str) -> Image.Image:
    """Soul-Burst / Blade Surge shockwave: explosive golden-jade celestial mandala ring."""
    n_frames, fw, fh = 10, 256, 256
    sheet = Image.new("RGBA", (fw * n_frames, fh), (0, 0, 0, 0))
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    dx, dy = xx - fw * 0.5, yy - fh * 0.5
    rr = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    for fi in range(n_frames):
        u = fi / float(max(1, n_frames - 1))
        fade = math.sin(min(1.0, u * 1.12) * math.pi) ** 0.52
        r1 = 18.0 + 102.0 * (u ** 0.65)
        r2 = 10.0 + 72.0 * (u ** 0.78)
        ring1 = np.exp(-(((rr - r1) / (11.0 * (1.2 - 0.5 * u))) ** 2))
        ring2 = np.exp(-(((rr - r2) / 8.0) ** 2)) * (0.55 + 0.45 * np.cos(ang * 12.0 - u * 4.0))
        rays = (np.cos(ang * 8.0 + u * 2.0) * 0.5 + 0.5) ** 4 * np.exp(-((rr / (112.0 * (0.3 + 0.8 * u))) ** 2)) * 0.75
        inten = np.clip((ring1 * 1.2 + ring2 * 0.85 + rays) * fade, 0.0, 1.0)
        rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
        rgba[..., 0] = np.clip(240 + 15 * ring1, 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip(218 + 37 * ring1, 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip(112 + 128 * rays, 0, 255).astype(np.uint8)
        rgba[..., 3] = np.clip(inten * 252.0, 0, 255).astype(np.uint8)
        sheet.paste(Image.fromarray(rgba, "RGBA"), (fi * fw, 0))
    _a = np.asarray(sheet, dtype=np.float32)
    _a[..., :3] *= (_a[..., 3:4] / 255.0)
    sheet = Image.fromarray(np.clip(_a, 0, 255).astype(np.uint8), "RGBA")
    sheet.save(out_path, optimize=True)
    return sheet


def main():
    os.makedirs(VFX_DIR, exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)

    s1 = render_calligraphic_slash_sheet(os.path.join(VFX_DIR, "vfx_slash_crimson.png"), (125, 8, 28), (242, 42, 66), (255, 224, 175))
    s2 = render_calligraphic_slash_sheet(os.path.join(VFX_DIR, "vfx_slash_frost.png"), (42, 58, 165), (125, 195, 255), (242, 252, 255))
    h1 = render_hitspark_sheet(os.path.join(VFX_DIR, "vfx_hitspark_crimson.png"), (168, 14, 34), (255, 88, 52), (255, 245, 200))
    h2 = render_hitspark_sheet(os.path.join(VFX_DIR, "vfx_hitspark_frost.png"), (68, 86, 215), (146, 215, 255), (250, 254, 255))
    g1 = render_guard_mandala_sheet(os.path.join(VFX_DIR, "vfx_guard_mandala.png"))
    w1 = render_special_wave_sheet(os.path.join(VFX_DIR, "vfx_bell_shockwave.png"), "bell")
    w2 = render_special_wave_sheet(os.path.join(VFX_DIR, "vfx_moon_pierce.png"), "moon")
    a1 = render_special_wave_sheet(os.path.join(VFX_DIR, "vfx_super_aura.png"), "super")

    # v7 Roster Character-Specific Oriental-Gothic MMO VFX Sheets!
    render_calligraphic_slash_sheet(os.path.join(VFX_DIR, "vfx_slash_jade.png"), (14, 118, 66), (48, 242, 146), (222, 255, 236))
    render_hitspark_sheet(os.path.join(VFX_DIR, "vfx_hitspark_jade.png"), (18, 138, 76), (62, 248, 156), (235, 255, 244))
    render_calligraphic_slash_sheet(os.path.join(VFX_DIR, "vfx_slash_gold.png"), (148, 96, 28), (244, 204, 108), (255, 250, 226))
    render_hitspark_sheet(os.path.join(VFX_DIR, "vfx_hitspark_gold.png"), (166, 108, 32), (255, 214, 118), (255, 252, 234))
    render_calligraphic_slash_sheet(os.path.join(VFX_DIR, "vfx_slash_violet.png"), (94, 24, 152), (196, 86, 255), (248, 224, 255))
    render_hitspark_sheet(os.path.join(VFX_DIR, "vfx_hitspark_violet.png"), (116, 28, 174), (218, 108, 255), (252, 232, 255))
    render_talisman_projectile_sheet(os.path.join(VFX_DIR, "vfx_lunar_talisman.png"))
    render_just_parry_sheet(os.path.join(VFX_DIR, "vfx_just_parry.png"))

    # v8 Roster + Blade Surge VFX Sheets (premultiplied alpha!)
    render_calligraphic_slash_sheet(os.path.join(VFX_DIR, "vfx_slash_silver_moon.png"), (42, 72, 168), (156, 206, 255), (246, 252, 255))
    render_calligraphic_slash_sheet(os.path.join(VFX_DIR, "vfx_slash_azure_fan.png"), (28, 92, 164), (118, 214, 255), (242, 252, 255))
    render_calligraphic_slash_sheet(os.path.join(VFX_DIR, "vfx_slash_venom.png"), (38, 128, 22), (144, 250, 56), (236, 255, 198))
    render_calligraphic_slash_sheet(os.path.join(VFX_DIR, "vfx_slash_valkyrie.png"), (146, 16, 24), (255, 68, 52), (255, 232, 186))
    render_frost_gale_sheet(os.path.join(VFX_DIR, "vfx_proj_frost_gale.png"))
    render_crimson_javelin_sheet(os.path.join(VFX_DIR, "vfx_proj_javelin.png"))
    render_blade_surge_sheet(os.path.join(VFX_DIR, "vfx_blade_surge.png"))

    vfx_meta = {
        "slash_crimson": {"file": "vfx_slash_crimson.png", "frames": 8, "w": 256, "h": 256, "fps": 28},
        "slash_frost": {"file": "vfx_slash_frost.png", "frames": 8, "w": 256, "h": 256, "fps": 28},
        "slash_jade": {"file": "vfx_slash_jade.png", "frames": 8, "w": 256, "h": 256, "fps": 30},
        "slash_gold": {"file": "vfx_slash_gold.png", "frames": 8, "w": 256, "h": 256, "fps": 26},
        "slash_violet": {"file": "vfx_slash_violet.png", "frames": 8, "w": 256, "h": 256, "fps": 30},
        "hitspark_crimson": {"file": "vfx_hitspark_crimson.png", "frames": 8, "w": 192, "h": 192, "fps": 30},
        "hitspark_frost": {"file": "vfx_hitspark_frost.png", "frames": 8, "w": 192, "h": 192, "fps": 30},
        "hitspark_jade": {"file": "vfx_hitspark_jade.png", "frames": 8, "w": 192, "h": 192, "fps": 32},
        "hitspark_gold": {"file": "vfx_hitspark_gold.png", "frames": 8, "w": 192, "h": 192, "fps": 28},
        "hitspark_violet": {"file": "vfx_hitspark_violet.png", "frames": 8, "w": 192, "h": 192, "fps": 32},
        "guard_mandala": {"file": "vfx_guard_mandala.png", "frames": 8, "w": 192, "h": 192, "fps": 24},
        "just_parry": {"file": "vfx_just_parry.png", "frames": 8, "w": 224, "h": 224, "fps": 28},
        "bell_shockwave": {"file": "vfx_bell_shockwave.png", "frames": 10, "w": 256, "h": 256, "fps": 24},
        "moon_pierce": {"file": "vfx_moon_pierce.png", "frames": 10, "w": 256, "h": 256, "fps": 26},
        "lunar_talisman": {"file": "vfx_lunar_talisman.png", "frames": 8, "w": 192, "h": 192, "fps": 20},
        "super_aura": {"file": "vfx_super_aura.png", "frames": 10, "w": 256, "h": 256, "fps": 22},
        "slash_silver_moon": {"file": "vfx_slash_silver_moon.png", "frames": 8, "w": 256, "h": 256, "fps": 28},
        "slash_azure_fan": {"file": "vfx_slash_azure_fan.png", "frames": 8, "w": 256, "h": 256, "fps": 30},
        "slash_venom": {"file": "vfx_slash_venom.png", "frames": 8, "w": 256, "h": 256, "fps": 32},
        "slash_valkyrie": {"file": "vfx_slash_valkyrie.png", "frames": 8, "w": 256, "h": 256, "fps": 28},
        "proj_frost_gale": {"file": "vfx_proj_frost_gale.png", "frames": 8, "w": 224, "h": 224, "fps": 24},
        "proj_javelin": {"file": "vfx_proj_javelin.png", "frames": 8, "w": 256, "h": 160, "fps": 26},
        "blade_surge": {"file": "vfx_blade_surge.png", "frames": 10, "w": 256, "h": 256, "fps": 26},
    }
    with open(os.path.join(VFX_DIR, "vfx.json"), "w") as f:
        json.dump(vfx_meta, f, indent=2)

    # Preview Board of all 8 VFX Sheets
    board = Image.new("RGB", (1280, 740), (14, 12, 18))
    bd = ImageDraw.Draw(board)
    bd.text((18, 12), "IMMORTAL BLADES TOURNAMENT | ORIENTAL-GOTHIC MMO COMBAT VFX SHEETS PREVIEW", fill=(238, 196, 126))
    rows = [
        ("CRIMSON SCYTHE SLASH ARC (BAEK YEON-HWA)", s1),
        ("FROST-MOON NAGINATA ARC (YOON SEOL-RIN)", s2),
        ("CRIMSON LOTUS HITSPARK + FROST STAR HITSPARK + SACRED MANDALA GUARD", None),
        ("CRIMSON BELL SHOCKWAVE + FROST-MOON LANCE + OVERDRIVE FLAME PILLAR", None),
    ]
    # Draw row 0 & 1 full strips scaled down cleanly
    for idx, (lbl, sh) in enumerate(rows[:2]):
        y = 44 + idx * 172
        bd.text((18, y), lbl, fill=(210, 198, 185))
        im = sh.resize((1240, 144), Image.Resampling.LANCZOS)
        board.paste(im, (18, y + 18), im)
    # Row 2: 3 key mid-frames from hitsparks & guard
    y2 = 44 + 2 * 172
    bd.text((18, y2), rows[2][0], fill=(210, 198, 185))
    xcur = 18
    for sh, fw in [(h1, 192), (h2, 192), (g1, 192)]:
        for fi in (1, 3, 5):
            crop = sh.crop((fi * fw, 0, (fi + 1) * fw, fw)).resize((132, 132), Image.Resampling.LANCZOS)
            board.paste(crop, (xcur, y2 + 20), crop)
            xcur += 136
    # Row 3: special waves & super aura
    y3 = 44 + 3 * 172
    bd.text((18, y3), rows[3][0], fill=(210, 198, 185))
    xcur = 18
    for sh, fw in [(w1, 256), (w2, 256), (a1, 256)]:
        for fi in (2, 5, 7):
            crop = sh.crop((fi * fw, 0, (fi + 1) * fw, fw)).resize((132, 132), Image.Resampling.LANCZOS)
            board.paste(crop, (xcur, y3 + 20), crop)
            xcur += 136

    pout = os.path.join(VFX_DIR, "_vfx_preview_ignore.png")
    pass  # keep ./visual-preview strictly to character T-poses and stages
    print(f"Generated all 8 VFX sheets and preview: {pout}")


if __name__ == "__main__":
    main()
