"""
Immortal Blades Tournament — Oriental-Gothic AAA Fighting HUD, 10-Fighter Character Select,
Stage Select, Versus Splash, Guard Gauge, Stylish Rank & Super Cut-In UI (v0.00.0.8).
Designed for 1366x768 landscape aspect ratio.
"""
import math
from typing import List, Optional
import pygame

from .constants import (
    SCREEN_W, SCREEN_H, ROSTER, ROSTER_ORDER, ROUNDS_TO_WIN, MAX_GUARD, MAX_TENSION,
    COL_GOLD, COL_GOLD_BRIGHT, COL_GOLD_DIM, COL_CRIMSON, COL_CRIMSON_DARK,
    COL_FROST, COL_JADE, COL_VIOLET, COL_IVORY, COL_SILVER,
)


def _load_font(size: int, bold: bool = True) -> pygame.font.Font:
    for name in ("georgia", "timesnewroman", "dejavuserif", "liberationserif", "arial"):
        p = pygame.font.match_font(name, bold=bold)
        if p:
            return pygame.font.Font(p, size)
    return pygame.font.SysFont("serif", size, bold=bold)


def _load_sans(size: int, bold: bool = True) -> pygame.font.Font:
    for name in ("dejavusans", "liberationsans", "arial", "helvetica"):
        p = pygame.font.match_font(name, bold=bold)
        if p:
            return pygame.font.Font(p, size)
    return pygame.font.SysFont("sans", size, bold=bold)


def draw_text_outlined(surf: pygame.Surface, font: pygame.font.Font, text: str, col, pos, center=False, right=False, outline=(10, 6, 12), thickness=2):
    fg = font.render(text, True, col)
    bg = font.render(text, True, outline)
    rect = fg.get_rect()
    if center:
        rect.center = pos
    elif right:
        rect.topright = pos
    else:
        rect.topleft = pos
    for dx in range(-thickness, thickness + 1):
        for dy in range(-thickness, thickness + 1):
            if dx != 0 or dy != 0:
                surf.blit(bg, (rect.x + dx, rect.y + dy))
    surf.blit(fg, rect)
    return rect


def _combo_style_rank(hits: int):
    if hits >= 10:
        return "SSS", (255, 118, 255)
    if hits >= 8:
        return "SS", (255, 214, 96)
    if hits >= 6:
        return "S", (255, 152, 68)
    if hits >= 4:
        return "A", (238, 62, 78)
    if hits >= 3:
        return "B", (96, 196, 255)
    return "C", (124, 242, 168)


class GameUI:
    def __init__(self, assets):
        self.assets = assets
        self.f_title = _load_font(62, True)
        self.f_huge = _load_font(74, True)
        self.f_sub = _load_font(26, True)
        self.f_name = _load_font(24, True)
        self.f_timer = _load_font(44, True)
        self.f_menu = _load_font(28, True)
        self.f_combo = _load_font(48, True)
        self.f_callout = _load_font(26, True)
        self.f_body = _load_sans(16, False)
        self.f_small = _load_sans(13, True)

        self.cutins = {}
        self.hud_thumbs = {}
        for cid, ca in assets.chars.items():
            self.cutins[cid] = pygame.transform.smoothscale(ca.portrait_cutin, (390, 480))
            self.cutins[cid + "_super"] = pygame.transform.smoothscale(ca.portrait_cutin, (320, 390))
            self.cutins[cid + "_sel"] = pygame.transform.smoothscale(ca.portrait_cutin, (186, 230))
            self.hud_thumbs[cid] = pygame.transform.smoothscale(ca.portrait_hud, (84, 84))

    # ---------- 1. TITLE SCREEN ----------

    def draw_title_screen(self, screen: pygame.Surface, stage_vfx, menu_idx: int, show_controls: bool, t: float):
        stage_vfx.draw_background(screen)
        veil = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        veil.fill((10, 8, 16, 148))
        screen.blit(veil, (0, 0))

        # Dynamically showcase pairs of heroines across all 6 fighters!
        n = len(ROSTER_ORDER)
        pair_idx = int(t / 4.5) % max(1, n // 2)
        c_left = ROSTER_ORDER[(pair_idx * 2) % n]
        c_right = ROSTER_ORDER[(pair_idx * 2 + 1) % n]
        p_left = self.cutins[c_left]
        p_right = self.cutins[c_right]
        bob = int(math.sin(t * 1.8) * 6)
        screen.blit(p_left, (46, 155 + bob))
        screen.blit(p_right, (SCREEN_W - 436, 155 - bob))
        pygame.draw.rect(screen, ROSTER[c_left]["theme_color"], (46, 155 + bob, 390, 480), 2)
        pygame.draw.rect(screen, ROSTER[c_right]["theme_color"], (SCREEN_W - 436, 155 - bob, 390, 480), 2)
        draw_text_outlined(screen, self.f_small, ROSTER[c_left]["name"].upper(), COL_GOLD_BRIGHT, (56, 610 + bob), thickness=1)
        draw_text_outlined(screen, self.f_small, ROSTER[c_right]["name"].upper(), COL_GOLD_BRIGHT, (SCREEN_W - 56, 610 - bob), right=True, thickness=1)

        # Ornate Title Crest Banner
        draw_text_outlined(screen, self.f_title, "IMMORTAL BLADES", COL_GOLD_BRIGHT, (SCREEN_W // 2, 118), center=True, thickness=3)
        draw_text_outlined(screen, self.f_sub, "T O U R N A M E N T", COL_CRIMSON, (SCREEN_W // 2, 168), center=True, thickness=2)
        pygame.draw.line(screen, COL_GOLD, (SCREEN_W // 2 - 220, 194), (SCREEN_W // 2 + 220, 194), 2)
        draw_text_outlined(screen, self.f_small, f"BUILD v0.00.0.8  |  {len(ROSTER_ORDER)} PLAYABLE HEROINES  |  8 PARALLAX STAGES", COL_SILVER, (SCREEN_W // 2, 214), center=True, thickness=1)

        items = ["PLAYER VS CPU", "CPU VS CPU  (AI SPECTATE)", "CONTROLS & MECHANICS", "EXIT"]
        box = pygame.Surface((420, 265), pygame.SRCALPHA)
        box.fill((14, 11, 20, 205))
        pygame.draw.rect(box, COL_GOLD_DIM, (0, 0, 420, 265), 2)
        screen.blit(box, (SCREEN_W // 2 - 210, 295))

        for i, lbl in enumerate(items):
            y = 335 + i * 56
            sel = (i == menu_idx)
            if sel:
                glow = pygame.Surface((386, 44), pygame.SRCALPHA)
                glow.fill((165, 24, 44, 150))
                pygame.draw.rect(glow, COL_GOLD_BRIGHT, (0, 0, 386, 44), 2)
                screen.blit(glow, (SCREEN_W // 2 - 193, y - 22))
            col = COL_GOLD_BRIGHT if sel else COL_IVORY
            if sel:
                dx_m = SCREEN_W // 2 - 174
                pygame.draw.polygon(screen, COL_GOLD_BRIGHT, [(dx_m, y - 7), (dx_m + 7, y), (dx_m, y + 7), (dx_m - 7, y)])
                dx_r = SCREEN_W // 2 + 174
                pygame.draw.polygon(screen, COL_GOLD_BRIGHT, [(dx_r, y - 7), (dx_r + 7, y), (dx_r, y + 7), (dx_r - 7, y)])
            draw_text_outlined(screen, self.f_menu, lbl, col, (SCREEN_W // 2, y), center=True, thickness=2)

        draw_text_outlined(screen, self.f_small, "UP/DOWN: Navigate   |   ENTER / Z / J: Confirm   |   ESC: Back", COL_GOLD, (SCREEN_W // 2, 718), center=True, thickness=1)

        if show_controls:
            self.draw_controls_modal(screen)

    def draw_controls_modal(self, screen: pygame.Surface):
        dim = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        dim.fill((6, 4, 10, 215))
        screen.blit(dim, (0, 0))
        panel = pygame.Rect(SCREEN_W // 2 - 430, 82, 860, 600)
        pygame.draw.rect(screen, (18, 14, 24), panel)
        pygame.draw.rect(screen, COL_GOLD, panel, 2)
        draw_text_outlined(screen, self.f_menu, "COMBAT CONTROLS & ARCADE SYSTEMS", COL_GOLD_BRIGHT, (SCREEN_W // 2, 122), center=True)

        lines = [
            ("Movement / Guard", "A / D  or  LEFT / RIGHT   (Hold BACK to Guard incoming blades)"),
            ("JUST GUARD (Parry)", "Tap BACK right before impact (<0.16s) -> 0 Chip, +14 Tension & Advantage!"),
            ("Jump / Crouch", "W / UP  (Jump & Jump-Cancel Launchers)   |   S / DOWN  (Crouch)"),
            ("Dash / Backstep", "SHIFT  (+ Forward to Dash, + Back for Invulnerable Backstep)"),
            ("Light Slash (L)", "J  or  Z   — Fast startup, chains into Heavy / Launcher / Special"),
            ("Heavy Cleave (H)", "K  or  X   — High Guard Damage; Ryu Seol-ah has SUPER ARMOR!"),
            ("Launcher (U)", "L  or  C  (or DOWN + H) — Launches enemy skyward for Air Rave combos!"),
            ("Signature Special", "U  or  V   — Unique weapon art (Kang Ye-seul casts Lunar Ofuda Projectiles!)"),
            ("OVERDRIVE SUPER", "I  or  SPACE  (50% Tension) — Invulnerable Cut-In Finisher!"),
            ("Counter & Guard Crush", "Interrupt attacks for COUNTER (+22% dmg); empty enemy Guard Gauge to CRUSH!"),
            ("Pause / Menu", "ESC"),
        ]
        for idx, (k, desc) in enumerate(lines):
            y = 168 + idx * 41
            draw_text_outlined(screen, self.f_body, k + ":", COL_GOLD_BRIGHT, (panel.x + 30, y), thickness=1)
            draw_text_outlined(screen, self.f_body, desc, COL_IVORY, (panel.x + 230, y), thickness=1)

        draw_text_outlined(screen, self.f_small, "Press ENTER, ESC, or SPACE to close", COL_GOLD, (SCREEN_W // 2, panel.bottom - 30), center=True, thickness=1)

    # ---------- 2. STAGE SELECT SCREEN ----------

    def draw_stage_select(self, screen: pygame.Surface, stage_vfx, stages, idx: int, t: float):
        stage_vfx.draw_background(screen)
        stage_vfx.draw_vfx_and_foreground(screen)
        veil = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        pygame.draw.rect(veil, (6, 4, 10, 170), (0, 0, SCREEN_W, 88))
        pygame.draw.rect(veil, (6, 4, 10, 205), (0, SCREEN_H - 214, SCREEN_W, 214))
        screen.blit(veil, (0, 0))
        draw_text_outlined(screen, self.f_menu, "S E L E C T   S T A G E", COL_GOLD_BRIGHT, (SCREEN_W // 2, 46), center=True, thickness=2)
        n = len(stages) + 1
        tw, th, gap = 128, 72, 12
        x0 = (SCREEN_W - (n * tw + (n - 1) * gap)) // 2
        y0 = SCREEN_H - 176
        for i in range(n):
            r = pygame.Rect(x0 + i * (tw + gap), y0, tw, th)
            if i < len(stages) and stages[i]["thumb"] is not None:
                screen.blit(pygame.transform.smoothscale(stages[i]["thumb"], (tw, th)), r)
            else:
                pygame.draw.rect(screen, (22, 16, 30), r)
                draw_text_outlined(screen, self.f_menu, "?", COL_GOLD, r.center, center=True, thickness=2)
            sel = (i == idx)
            pulse = 0.5 + 0.5 * math.sin(t * 6.0)
            col = COL_GOLD_BRIGHT if sel else (90, 78, 60)
            pygame.draw.rect(screen, col, r.inflate(8 if sel else 2, 8 if sel else 2), 3 if sel else 1)
            if sel:
                pygame.draw.rect(screen, (255, int(190 + 50 * pulse), 90), r.inflate(14, 14), 1)
        if idx < len(stages):
            nm, accent = stages[idx]["label"], stages[idx]["accent"]
            sub = "STAGE %02d / %02d" % (idx + 1, len(stages))
        else:
            nm, accent, sub = "RANDOM STAGE", COL_GOLD, "THE ARENA IS CHOSEN BY FATE"
        draw_text_outlined(screen, self.f_title, nm, accent, (SCREEN_W // 2, y0 + 118), center=True, thickness=3)
        draw_text_outlined(screen, self.f_small, sub, COL_SILVER, (SCREEN_W // 2, y0 + 92), center=True, thickness=1)
        draw_text_outlined(screen, self.f_small, "LEFT / RIGHT: Choose Stage   |   ENTER / Z / J: Fight   |   ESC: Back", COL_GOLD, (SCREEN_W // 2, SCREEN_H - 24), center=True, thickness=1)

    # ---------- 3. 10-FIGHTER CHARACTER SELECT SCREEN ----------

    def draw_char_select(self, screen: pygame.Surface, stage_vfx, mode: str, p1_idx: int, p2_idx: int, p1_locked: bool, t: float):
        stage_vfx.draw_background(screen)
        veil = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        veil.fill((10, 8, 16, 178))
        screen.blit(veil, (0, 0))

        mode_lbl = "PLAYER VS CPU — SELECT FIGHTERS" if mode == "pvc" else "CPU VS CPU — SELECT AI DUELISTS"
        draw_text_outlined(screen, self.f_menu, mode_lbl, COL_GOLD_BRIGHT, (SCREEN_W // 2, 36), center=True, thickness=2)

        for slot, cidx, is_locked in [(0, p1_idx, p1_locked), (1, p2_idx, False)]:
            cid = ROSTER_ORDER[cidx % len(ROSTER_ORDER)]
            cfg = ROSTER[cid]
            ca = self.assets.chars[cid]
            px = 42 if slot == 0 else SCREEN_W - 602
            panel = pygame.Rect(px, 68, 560, 492)
            active = (slot == 0 and not p1_locked) or (slot == 1 and p1_locked)
            border = COL_GOLD_BRIGHT if active else COL_GOLD_DIM
            bg = pygame.Surface((560, 492), pygame.SRCALPHA)
            bg.fill((16, 13, 22, 218))
            screen.blit(bg, (panel.x, panel.y))
            pygame.draw.rect(screen, border, panel, 3 if active else 1)

            tag = ("PLAYER 1" if mode == "pvc" else "CPU 1") if slot == 0 else "CPU 2"
            status_txt = "  [LOCKED]" if is_locked else ("  [SELECTING]" if active else "")
            draw_text_outlined(screen, self.f_small, tag + status_txt, COL_GOLD_BRIGHT if is_locked else cfg["theme_color"], (panel.x + 18, panel.y + 12), thickness=1)

            # Portrait + Live Asymmetric Standing Idle 3D-Rendered Sprite Preview!
            screen.blit(self.cutins[cid + "_sel"], (panel.x + 18, panel.y + 38))
            pygame.draw.rect(screen, cfg["theme_color"], (panel.x + 18, panel.y + 38, 186, 230), 2)

            dkey = "right" if slot == 0 else "left"
            ca.blit_frame(screen, dkey, "idle", int(t * 12), panel.x + 385, panel.y + 280, 0.66)

            # Character Dossier + Stat Bars
            draw_text_outlined(screen, self.f_name, cfg["name"].upper(), COL_GOLD_BRIGHT, (panel.x + 18, panel.y + 280), thickness=2)
            draw_text_outlined(screen, self.f_small, f"{cfg['title'].upper()}  |  {cfg['archetype']}", cfg["theme_color"], (panel.x + 18, panel.y + 312), thickness=1)
            w_txt = f"WEAPON: {cfg['weapon']}"
            if cfg.get("trait"):
                w_txt += f"  [{cfg['trait']}]"
            draw_text_outlined(screen, self.f_small, w_txt, COL_IVORY, (panel.x + 18, panel.y + 334), thickness=1)

            # Compact 4-stat gauges (Power / Speed / Reach / Tech)
            stats = cfg.get("stats", {"power": 8, "speed": 8, "reach": 8, "tech": 8})
            for si, (sk, slbl) in enumerate([("power", "PWR"), ("speed", "SPD"), ("reach", "RCH"), ("tech", "TCH")]):
                sx = panel.x + 18 + (si % 2) * 265
                sy = panel.y + 360 + (si // 2) * 24
                val = stats.get(sk, 7)
                draw_text_outlined(screen, self.f_small, slbl, COL_SILVER, (sx, sy), thickness=1)
                bx = sx + 42
                pygame.draw.rect(screen, (32, 26, 42), (bx, sy + 3, 188, 11))
                fw = int(188 * (val / 10.0))
                pygame.draw.rect(screen, cfg["theme_color"], (bx, sy + 3, fw, 11))
                pygame.draw.rect(screen, COL_GOLD_DIM, (bx, sy + 3, 188, 11), 1)

            # Bio text
            words = cfg["bio"].split()
            lines_w, cur = [], ""
            for w in words:
                if len(cur) + len(w) + 1 > 64:
                    lines_w.append(cur)
                    cur = w
                else:
                    cur = (cur + " " + w).strip()
            if cur:
                lines_w.append(cur)
            for li, ln in enumerate(lines_w[:3]):
                draw_text_outlined(screen, self.f_body, ln, COL_IVORY, (panel.x + 18, panel.y + 414 + li * 22), thickness=1)

        draw_text_outlined(screen, self.f_sub, "V S", COL_CRIMSON, (SCREEN_W // 2, 290), center=True, thickness=3)

        # 10-Fighter Arcade Bottom Roster Strip (fits cleanly centered at 1366x768 with P1 / P2 Cursors!)
        n = len(ROSTER_ORDER)
        tw, th, gap = (84, 84, 16) if n <= 10 else (72, 72, 10)
        total_w = n * tw + (n - 1) * gap
        x0 = (SCREEN_W - total_w) // 2
        y0 = 594
        pulse = 0.5 + 0.5 * math.sin(t * 7.0)
        for i, cid in enumerate(ROSTER_ORDER):
            r = pygame.Rect(x0 + i * (tw + gap), y0, tw, th)
            screen.blit(self.hud_thumbs[cid], r)
            pygame.draw.rect(screen, COL_GOLD_DIM, r, 1)
            is_p1 = (i == p1_idx % n)
            is_p2 = (i == p2_idx % n)
            if is_p1:
                c1 = COL_GOLD_BRIGHT if p1_locked else (255, int(70 + 60 * pulse), 86)
                pygame.draw.rect(screen, c1, r.inflate(8, 8), 3)
                draw_text_outlined(screen, self.f_small, "P1", c1, (r.x + 2, r.y - 18), thickness=1)
            if is_p2:
                c2 = (118, int(190 + 50 * pulse), 255)
                pygame.draw.rect(screen, c2, r.inflate(14 if is_p1 else 8, 14 if is_p1 else 8), 3)
                draw_text_outlined(screen, self.f_small, "P2", c2, (r.right - 2, r.y - 18), right=True, thickness=1)
            short_nm = ROSTER[cid]["name"].split()[1] if " " in ROSTER[cid]["name"] else ROSTER[cid]["name"]
            draw_text_outlined(screen, self.f_small, short_nm.upper(), COL_IVORY if (is_p1 or is_p2) else COL_SILVER, (r.centerx, r.bottom + 14), center=True, thickness=1)

        draw_text_outlined(screen, self.f_small, "LEFT / RIGHT: Select Fighter   |   ENTER / Z / J: Lock In   |   ESC: Back", COL_GOLD, (SCREEN_W // 2, 740), center=True, thickness=1)

    # ---------- 4. VERSUS SPLASH SCREEN ----------

    def draw_versus_splash(self, screen: pygame.Surface, p1_id: str, p2_id: str, prog: float):
        screen.fill((10, 8, 15))
        slide = min(1.0, prog * 2.8)
        eased = 1.0 - (1.0 - slide) ** 3

        c1 = ROSTER[p1_id]["theme_color"]
        c2 = ROSTER[p2_id]["theme_color"]
        bg1 = (max(14, c1[0] // 4), max(10, c1[1] // 4), max(18, c1[2] // 4))
        bg2 = (max(14, c2[0] // 4), max(10, c2[1] // 4), max(18, c2[2] // 4))
        pygame.draw.polygon(screen, bg1, [(0, 0), (SCREEN_W // 2 + 90, 0), (SCREEN_W // 2 - 90, SCREEN_H), (0, SCREEN_H)])
        pygame.draw.polygon(screen, bg2, [(SCREEN_W // 2 + 90, 0), (SCREEN_W, 0), (SCREEN_W, SCREEN_H), (SCREEN_W // 2 - 90, SCREEN_H)])
        pygame.draw.line(screen, COL_GOLD_BRIGHT, (SCREEN_W // 2 + 90, 0), (SCREEN_W // 2 - 90, SCREEN_H), 4)

        p1_im = pygame.transform.smoothscale(self.assets.chars[p1_id].portrait_cutin, (470, 580))
        p2_im = pygame.transform.smoothscale(self.assets.chars[p2_id].portrait_cutin, (470, 580))
        x1 = int(-480 + (590 * eased))
        x2 = int(SCREEN_W - 580 + (480 * (1.0 - eased)))
        screen.blit(p1_im, (x1, 95))
        screen.blit(p2_im, (x2, 95))

        draw_text_outlined(screen, self.f_title, ROSTER[p1_id]["name"].upper(), COL_GOLD_BRIGHT, (x1 + 20, 620), thickness=3)
        draw_text_outlined(screen, self.f_title, ROSTER[p2_id]["name"].upper(), COL_GOLD_BRIGHT, (x2 + 450, 620), right=True, thickness=3)
        draw_text_outlined(screen, self.f_huge, "VS", COL_CRIMSON, (SCREEN_W // 2, SCREEN_H // 2 - 12), center=True, thickness=4)
        draw_text_outlined(screen, self.f_small, "STAGE: " + getattr(self, "stage_label", "SANCTUM OF THE CRIMSON LOTUS ROSE"), COL_GOLD, (SCREEN_W // 2, 42), center=True, thickness=2)

    # ---------- 5. IN-COMBAT AAA ORIENTAL-GOTHIC HUD ----------

    def draw_combat_hud(self, screen: pygame.Surface, p1, p2, round_num: int, timer_sec: float, banner_text: str, banner_sub: str, super_cutin: Optional[tuple], callouts: Optional[List] = None):
        bar_w, bar_h = 485, 28
        bar_y = 30
        cx = SCREEN_W // 2

        # Central Gothic Timer Medallion
        pygame.draw.polygon(screen, (20, 15, 26), [(cx - 56, 14), (cx + 56, 14), (cx + 42, 82), (cx - 42, 82)])
        pygame.draw.polygon(screen, COL_GOLD, [(cx - 56, 14), (cx + 56, 14), (cx + 42, 82), (cx - 42, 82)], 2)
        t_col = COL_CRIMSON if timer_sec <= 15 else COL_GOLD_BRIGHT
        draw_text_outlined(screen, self.f_timer, f"{int(math.ceil(timer_sec)):02d}", t_col, (cx, 46), center=True, thickness=2)
        rp = pygame.Rect(cx - 56, 82, 112, 22)
        pygame.draw.rect(screen, (14, 10, 22), rp, border_radius=4)
        pygame.draw.rect(screen, COL_GOLD, rp, 1, border_radius=4)
        draw_text_outlined(screen, self.f_small, f"ROUND {round_num}", COL_GOLD_BRIGHT, (cx, 93), center=True, thickness=1)

        for idx, f in enumerate([p1, p2]):
            is_left = (idx == 0)
            hp_ratio = max(0.0, min(1.0, f.hp / float(f.max_hp)))
            trail_ratio = max(hp_ratio, min(1.0, f.display_hp / float(f.max_hp)))
            grd_ratio = max(0.0, min(1.0, getattr(f, "guard_hp", MAX_GUARD) / float(MAX_GUARD)))

            # Portrait Frame
            port_size = 76
            px = 26 if is_left else (SCREEN_W - 26 - port_size)
            py = 20
            pygame.draw.rect(screen, (16, 12, 22), (px - 3, py - 3, port_size + 6, port_size + 6))
            p_surf = pygame.transform.smoothscale(f.char_assets.portrait_hud, (port_size, port_size))
            screen.blit(p_surf, (px, py))
            pygame.draw.rect(screen, f.cfg["theme_color"], (px - 3, py - 3, port_size + 6, port_size + 6), 2)

            # Health Bar Frame
            bx = (cx - 64 - bar_w) if is_left else (cx + 64)
            pygame.draw.rect(screen, (22, 16, 26), (bx - 2, bar_y - 2, bar_w + 4, bar_h + 4))
            tw = int(bar_w * trail_ratio)
            hw = int(bar_w * hp_ratio)
            if is_left:
                if tw > 0:
                    pygame.draw.rect(screen, (175, 28, 38), (bx + (bar_w - tw), bar_y, tw, bar_h))
                if hw > 0:
                    fill_col = (232, 178, 52) if hp_ratio > 0.30 else (238, 62, 52)
                    pygame.draw.rect(screen, fill_col, (bx + (bar_w - hw), bar_y, hw, bar_h))
                    pygame.draw.rect(screen, (255, 232, 145), (bx + (bar_w - hw), bar_y, hw, 6))
            else:
                if tw > 0:
                    pygame.draw.rect(screen, (175, 28, 38), (bx, bar_y, tw, bar_h))
                if hw > 0:
                    fill_col = (232, 178, 52) if hp_ratio > 0.30 else (238, 62, 52)
                    pygame.draw.rect(screen, fill_col, (bx, bar_y, hw, bar_h))
                    pygame.draw.rect(screen, (255, 232, 145), (bx, bar_y, hw, 6))
            pygame.draw.rect(screen, COL_GOLD, (bx - 2, bar_y - 2, bar_w + 4, bar_h + 4), 2)

            # Guard Gauge (sleek shield strip directly beneath HP bar!)
            gw_max = 220
            gx = (bx + bar_w - gw_max) if is_left else bx
            gy = bar_y + bar_h + 5
            pygame.draw.rect(screen, (18, 16, 28), (gx, gy, gw_max, 7))
            gw = int(gw_max * grd_ratio)
            gcol = COL_FROST if grd_ratio > 0.35 else COL_CRIMSON
            if is_left:
                pygame.draw.rect(screen, gcol, (gx + (gw_max - gw), gy, gw, 7))
            else:
                pygame.draw.rect(screen, gcol, (gx, gy, gw, 7))
            pygame.draw.rect(screen, COL_GOLD_DIM, (gx, gy, gw_max, 7), 1)

            # Fighter Name + CPU tag
            tag = " [CPU]" if f.is_cpu else " [P1]"
            name_txt = f"{f.cfg['name'].upper()}{tag}"
            if is_left:
                draw_text_outlined(screen, self.f_name, name_txt, COL_IVORY, (bx + 4, bar_y + 40), thickness=2)
            else:
                draw_text_outlined(screen, self.f_name, name_txt, COL_IVORY, (bx + bar_w - 4, bar_y + 40), right=True, thickness=2)

            # Round Victory Orbs
            for ri in range(ROUNDS_TO_WIN):
                ox = (bx + bar_w - 18 - ri * 26) if is_left else (bx + 18 + ri * 26)
                oy = bar_y + 54
                won = ri < f.rounds_won
                pygame.draw.circle(screen, COL_CRIMSON if won else (28, 22, 34), (ox, oy), 9)
                pygame.draw.circle(screen, COL_GOLD_BRIGHT if won else COL_GOLD_DIM, (ox, oy), 9, 2)

            # Bottom Tension / Overdrive Gauge
            ten_w, ten_h = 390, 18
            tx = 36 if is_left else (SCREEN_W - 36 - ten_w)
            ty = SCREEN_H - 42
            pygame.draw.rect(screen, (16, 12, 22), (tx - 2, ty - 2, ten_w + 4, ten_h + 4))
            tr = max(0.0, min(1.0, f.tension / MAX_TENSION))
            tw_f = int(ten_w * tr)
            ready = f.tension >= 50.0
            tcol = f.cfg["theme_color"] if ready else (92, 98, 146)
            if is_left:
                pygame.draw.rect(screen, tcol, (tx, ty, tw_f, ten_h))
            else:
                pygame.draw.rect(screen, tcol, (tx + (ten_w - tw_f), ty, tw_f, ten_h))
            pygame.draw.line(screen, COL_GOLD_BRIGHT, (tx + ten_w // 2, ty - 2), (tx + ten_w // 2, ty + ten_h + 2), 2)
            pygame.draw.rect(screen, COL_GOLD_BRIGHT if ready else COL_GOLD_DIM, (tx - 2, ty - 2, ten_w + 4, ten_h + 4), 2)
            tlbl = f"TENSION {int(f.tension)}%  {'[OVERDRIVE / SURGE READY!]' if ready else ''}" + ("  [VENOM]" if getattr(f, "venom_timer", 0.0) > 0.0 else "")
            draw_text_outlined(screen, self.f_small, tlbl, COL_GOLD_BRIGHT if ready else COL_SILVER, (tx if is_left else tx + ten_w, ty - 18), right=(not is_left), thickness=1)

            # Dynamic Stylish Combo Counter + DMC3-style Rank Badge!
            if f.combo_count >= 2:
                rank_s, rank_col = _combo_style_rank(f.combo_count)
                cx_c = 115 if is_left else (SCREEN_W - 115)
                draw_text_outlined(screen, self.f_combo, f"{f.combo_count} HITS!", f.cfg["accent_color"], (cx_c, 194), center=True, thickness=3)
                draw_text_outlined(screen, self.f_sub, f"RANK {rank_s}  |  {f.combo_damage} DMG", rank_col, (cx_c, 238), center=True, thickness=2)

        # Floating Combat Callouts (COUNTER HIT!, JUST GUARD!, GUARD CRUSH!, SUPER ARMOR!)
        if callouts:
            slot_y = {0: 146, 1: 146}
            for c in callouts:
                px_c = 148 if c.slot == 0 else (SCREEN_W - 148)
                py_c = slot_y[c.slot]
                slot_y[c.slot] += 32
                draw_text_outlined(screen, self.f_callout, c.text, c.color, (px_c, py_c), center=True, thickness=2)

        # Subtle OST Now-Playing badge bottom-center
        now_pl = self.assets.audio.now_playing()
        if now_pl:
            draw_text_outlined(screen, self.f_small, f"BGM: {now_pl.upper()}", COL_SILVER, (SCREEN_W // 2, SCREEN_H - 22), center=True, thickness=1)

        # Dramatic Overdrive Super Portrait Cut-In Banner!
        if super_cutin is not None:
            cid, mname, slot, ct = super_cutin
            strip = pygame.Surface((SCREEN_W, 180), pygame.SRCALPHA)
            col_t = ROSTER[cid]["theme_color"]
            strip.fill((col_t[0] // 2, col_t[1] // 2, col_t[2] // 2, 220))
            pygame.draw.line(strip, COL_GOLD_BRIGHT, (0, 2), (SCREEN_W, 2), 3)
            pygame.draw.line(strip, COL_GOLD_BRIGHT, (0, 177), (SCREEN_W, 177), 3)
            screen.blit(strip, (0, 265))
            port = self.cutins[cid + "_super"]
            px = 64 if slot == 0 else (SCREEN_W - 384)
            screen.blit(port, (px, 165))
            draw_text_outlined(screen, self.f_sub, "OVERDRIVE SUPER ART", COL_GOLD_BRIGHT, (SCREEN_W // 2, 320), center=True, thickness=2)
            draw_text_outlined(screen, self.f_title, mname, COL_IVORY, (SCREEN_W // 2, 376), center=True, thickness=3)

        # Round / Fight / KO Banner
        if banner_text:
            draw_text_outlined(screen, self.f_huge, banner_text, COL_GOLD_BRIGHT, (SCREEN_W // 2, SCREEN_H // 2 - 35), center=True, thickness=4)
            if banner_sub:
                draw_text_outlined(screen, self.f_sub, banner_sub, COL_CRIMSON, (SCREEN_W // 2, SCREEN_H // 2 + 26), center=True, thickness=2)

    # ---------- 6. MATCH END OVERLAY ----------

    def draw_match_end_overlay(self, screen: pygame.Surface, winner, menu_idx: int):
        dim = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        dim.fill((8, 6, 14, 185))
        screen.blit(dim, (0, 0))
        port = self.cutins[winner.char_id]
        screen.blit(port, (130, 144))
        pygame.draw.rect(screen, winner.cfg["theme_color"], (130, 144, 390, 480), 3)

        rx = 880
        draw_text_outlined(screen, self.f_sub, "TOURNAMENT VICTOR", COL_CRIMSON, (rx, 186), center=True, thickness=2)
        draw_text_outlined(screen, self.f_title, winner.cfg["name"].upper(), COL_GOLD_BRIGHT, (rx, 244), center=True, thickness=3)
        draw_text_outlined(screen, self.f_body, winner.cfg["title"] + "  —  " + winner.cfg["weapon"], COL_SILVER, (rx, 294), center=True, thickness=1)

        opts = ["REMATCH", "CHARACTER SELECT", "RETURN TO TITLE"]
        for i, lbl in enumerate(opts):
            y = 390 + i * 64
            sel = (i == menu_idx)
            r = pygame.Rect(rx - 180, y - 24, 360, 48)
            pygame.draw.rect(screen, (152, 22, 42) if sel else (20, 16, 28), r)
            pygame.draw.rect(screen, COL_GOLD_BRIGHT if sel else COL_GOLD_DIM, r, 2)
            draw_text_outlined(screen, self.f_menu, lbl, COL_GOLD_BRIGHT if sel else COL_IVORY, (rx, y), center=True, thickness=2)
