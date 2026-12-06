"""
Immortal Blades Tournament — Oriental-Gothic AAA Fighting HUD, Menus, Versus Splash & Super Cut-In UI.
Designed for 1366x768 landscape aspect ratio.
"""
import math
from typing import Optional
import pygame

from .constants import (
    SCREEN_W, SCREEN_H, ROSTER, ROSTER_ORDER, ROUNDS_TO_WIN, MAX_TENSION,
    COL_GOLD, COL_GOLD_BRIGHT, COL_GOLD_DIM, COL_CRIMSON, COL_CRIMSON_DARK,
    COL_FROST, COL_IVORY, COL_SILVER,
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
        self.f_body = _load_sans(17, False)
        self.f_small = _load_sans(14, True)

        # Pre-scaled portrait cut-ins for Versus & Super Cut-In
        self.cutins = {}
        for cid, ca in assets.chars.items():
            self.cutins[cid] = pygame.transform.smoothscale(ca.portrait_cutin, (390, 480))
            self.cutins[cid + "_super"] = pygame.transform.smoothscale(ca.portrait_cutin, (320, 390))

    # ---------- 1. TITLE SCREEN ----------

    def draw_title_screen(self, screen: pygame.Surface, stage_vfx, menu_idx: int, show_controls: bool, t: float):
        stage_vfx.draw_background(screen)
        # Moody Gothic vignette veil
        veil = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        veil.fill((10, 8, 16, 148))
        screen.blit(veil, (0, 0))

        # Flanking Heroine Portraits (Baek Yeon-hwa Left, Yoon Seol-rin Right)
        p_left = self.cutins["baek_yeonhwa"]
        p_right = self.cutins["yoon_seolrin"]
        bob = int(math.sin(t * 1.8) * 6)
        screen.blit(p_left, (46, 155 + bob))
        screen.blit(p_right, (SCREEN_W - 436, 155 - bob))
        pygame.draw.rect(screen, COL_GOLD_DIM, (46, 155 + bob, 390, 480), 2)
        pygame.draw.rect(screen, COL_GOLD_DIM, (SCREEN_W - 436, 155 - bob, 390, 480), 2)

        # Ornate Title Crest Banner
        draw_text_outlined(screen, self.f_title, "IMMORTAL BLADES", COL_GOLD_BRIGHT, (SCREEN_W // 2, 118), center=True, thickness=3)
        draw_text_outlined(screen, self.f_sub, "T O U R N A M E N T", COL_CRIMSON, (SCREEN_W // 2, 168), center=True, thickness=2)
        pygame.draw.line(screen, COL_GOLD, (SCREEN_W // 2 - 220, 194), (SCREEN_W // 2 + 220, 194), 2)
        draw_text_outlined(screen, self.f_small, "SHAREWARE BUILD v0.00.0.4  |  SANCTUM OF THE CRIMSON LOTUS ROSE", COL_SILVER, (SCREEN_W // 2, 214), center=True, thickness=1)

        # Menu Box
        items = ["PLAYER VS CPU", "CPU VS CPU  (AI SPECTATE)", "CONTROLS & MOVELIST", "EXIT"]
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
        dim.fill((6, 4, 10, 210))
        screen.blit(dim, (0, 0))
        panel = pygame.Rect(SCREEN_W // 2 - 390, 120, 780, 520)
        pygame.draw.rect(screen, (18, 14, 24), panel)
        pygame.draw.rect(screen, COL_GOLD, panel, 2)
        draw_text_outlined(screen, self.f_menu, "COMBAT CONTROLS & BLADE TECHNIQUES", COL_GOLD_BRIGHT, (SCREEN_W // 2, 162), center=True)

        lines = [
            ("Movement / Guard", "A / D  or  LEFT / RIGHT   (Hold BACK to Guard incoming blades)"),
            ("Jump / Crouch", "W / UP  (Jump & Jump-Cancel Launchers)   |   S / DOWN  (Crouch)"),
            ("Dash / Backstep", "SHIFT  (+ Forward to Dash, + Back for Invulnerable Backstep)"),
            ("Light Slash (L)", "J  or  Z   — Fast startup, chains into Heavy / Launcher / Special"),
            ("Heavy Cleave (H)", "K  or  X   — Wide weapon reach, cancels into Launcher / Special / Super"),
            ("Launcher (U)", "L  or  C  (or DOWN + H) — Launches enemy skyward for Air Slash combos!"),
            ("Signature Special", "U  or  V   — Crimson Bell Toll (Yeon-hwa) / Frost-Moon Piercer (Seol-rin)"),
            ("OVERDRIVE SUPER", "I  or  SPACE  (Requires 50% Tension) — Invulnerable Cut-In Finisher!"),
            ("Pause / Menu", "ESC"),
        ]
        for idx, (k, desc) in enumerate(lines):
            y = 216 + idx * 42
            draw_text_outlined(screen, self.f_body, k + ":", COL_GOLD_BRIGHT, (panel.x + 36, y), thickness=1)
            draw_text_outlined(screen, self.f_body, desc, COL_IVORY, (panel.x + 225, y), thickness=1)

        draw_text_outlined(screen, self.f_small, "Press ENTER, ESC, or SPACE to close", COL_GOLD, (SCREEN_W // 2, panel.bottom - 34), center=True, thickness=1)

    # ---------- 2. CHARACTER SELECT SCREEN ----------

    def draw_stage_select(self, screen: pygame.Surface, stage_vfx, stages, idx: int, t: float):
        """Stage select: live parallax preview of the highlighted stage + thumbnail strip (+ RANDOM tile)."""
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

    def draw_char_select(self, screen: pygame.Surface, stage_vfx, mode: str, p1_idx: int, p2_idx: int, p1_locked: bool, t: float):
        stage_vfx.draw_background(screen)
        veil = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        veil.fill((10, 8, 16, 170))
        screen.blit(veil, (0, 0))

        mode_lbl = "PLAYER VS CPU — SELECT FIGHTERS" if mode == "pvc" else "CPU VS CPU — SELECT AI DUELISTS"
        draw_text_outlined(screen, self.f_menu, mode_lbl, COL_GOLD_BRIGHT, (SCREEN_W // 2, 46), center=True, thickness=2)

        for slot, cidx, is_locked in [(0, p1_idx, p1_locked), (1, p2_idx, False)]:
            cid = ROSTER_ORDER[cidx]
            cfg = ROSTER[cid]
            ca = self.assets.chars[cid]
            px = 64 if slot == 0 else SCREEN_W - 604
            panel = pygame.Rect(px, 92, 540, 560)
            border = COL_GOLD_BRIGHT if ((slot == 0 and not p1_locked) or (slot == 1 and p1_locked)) else COL_GOLD_DIM
            bg = pygame.Surface((540, 560), pygame.SRCALPHA)
            bg.fill((16, 13, 22, 212))
            screen.blit(bg, (panel.x, panel.y))
            pygame.draw.rect(screen, border, panel, 3 if border == COL_GOLD_BRIGHT else 1)

            tag = ("PLAYER 1" if mode == "pvc" else "CPU 1") if slot == 0 else "CPU 2"
            status_txt = "  [LOCKED]" if is_locked else "  [SELECTING]" if ((slot == 0 and not p1_locked) or (slot == 1 and p1_locked)) else ""
            draw_text_outlined(screen, self.f_small, tag + status_txt, COL_GOLD_BRIGHT if is_locked else cfg["theme_color"], (panel.x + 20, panel.y + 14), thickness=1)

            # Portrait + Live Idle 3D-Rendered Asymmetric Sprite Preview!
            p_im = pygame.transform.smoothscale(ca.portrait_cutin, (210, 260))
            screen.blit(p_im, (panel.x + 20, panel.y + 44))
            pygame.draw.rect(screen, COL_GOLD_DIM, (panel.x + 20, panel.y + 44, 210, 260), 1)

            # Live animated idle sprite facing center (P1 faces RIGHT, P2 faces LEFT — true asymmetric sheets!)
            dkey = "right" if slot == 0 else "left"
            ca.blit_frame(screen, dkey, "idle", int(t * 12), panel.x + 385, panel.y + 318, 0.72)

            # Character Dossier (English-only per specification)
            draw_text_outlined(screen, self.f_name, f"{cfg['name'].upper()}", COL_GOLD_BRIGHT, (panel.x + 20, panel.y + 322), thickness=2)
            draw_text_outlined(screen, self.f_small, f"TITLE: {cfg['title'].upper()}", cfg["theme_color"], (panel.x + 20, panel.y + 356), thickness=1)
            draw_text_outlined(screen, self.f_small, f"WEAPON: {cfg['weapon']}", COL_IVORY, (panel.x + 20, panel.y + 382), thickness=1)
            draw_text_outlined(screen, self.f_small, f"STYLE: {cfg['archetype']}", COL_SILVER, (panel.x + 20, panel.y + 406), thickness=1)

            # Wrapped bio
            words = cfg["bio"].split()
            lines_w, cur = [], ""
            for w in words:
                if len(cur) + len(w) + 1 > 56:
                    lines_w.append(cur)
                    cur = w
                else:
                    cur = (cur + " " + w).strip()
            if cur:
                lines_w.append(cur)
            for li, ln in enumerate(lines_w[:4]):
                draw_text_outlined(screen, self.f_body, ln, COL_IVORY, (panel.x + 20, panel.y + 440 + li * 24), thickness=1)

        draw_text_outlined(screen, self.f_sub, "V S", COL_CRIMSON, (SCREEN_W // 2, 360), center=True, thickness=3)
        draw_text_outlined(screen, self.f_small, "LEFT / RIGHT: Switch Fighter   |   ENTER / Z / J: Lock In   |   ESC: Back", COL_GOLD, (SCREEN_W // 2, 712), center=True, thickness=1)

    # ---------- 3. VERSUS SPLASH SCREEN ----------

    def draw_versus_splash(self, screen: pygame.Surface, p1_id: str, p2_id: str, prog: float):
        screen.fill((10, 8, 15))
        slide = min(1.0, prog * 2.8)
        eased = 1.0 - (1.0 - slide) ** 3

        # Diagonal crimson & indigo cathedral clash backdrop
        pygame.draw.polygon(screen, (62, 10, 22), [(0, 0), (SCREEN_W // 2 + 90, 0), (SCREEN_W // 2 - 90, SCREEN_H), (0, SCREEN_H)])
        pygame.draw.polygon(screen, (16, 22, 52), [(SCREEN_W // 2 + 90, 0), (SCREEN_W, 0), (SCREEN_W, SCREEN_H), (SCREEN_W // 2 - 90, SCREEN_H)])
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

    # ---------- 4. IN-COMBAT AAA ORIENTAL-GOTHIC HUD ----------

    def draw_combat_hud(self, screen: pygame.Surface, p1, p2, round_num: int, timer_sec: float, banner_text: str, banner_sub: str, super_cutin: Optional[tuple]):
        # Top Health Bar Geometry (Beveled ornate gold + obsidian frame!)
        bar_w, bar_h = 485, 30
        bar_y = 34
        cx = SCREEN_W // 2

        # Central Gothic Timer Medallion
        pygame.draw.polygon(screen, (20, 15, 26), [(cx - 56, 16), (cx + 56, 16), (cx + 42, 84), (cx - 42, 84)])
        pygame.draw.polygon(screen, COL_GOLD, [(cx - 56, 16), (cx + 56, 16), (cx + 42, 84), (cx - 42, 84)], 2)
        t_col = COL_CRIMSON if timer_sec <= 15 else COL_GOLD_BRIGHT
        draw_text_outlined(screen, self.f_timer, f"{int(math.ceil(timer_sec)):02d}", t_col, (cx, 48), center=True, thickness=2)
        rp = pygame.Rect(cx - 56, 84, 112, 22)
        pygame.draw.rect(screen, (14, 10, 22), rp, border_radius=4)
        pygame.draw.rect(screen, COL_GOLD, rp, 1, border_radius=4)
        draw_text_outlined(screen, self.f_small, f"ROUND {round_num}", COL_GOLD_BRIGHT, (cx, 95), center=True, thickness=1)

        # Draw Both Fighters' Health Bars, Portraits, Names, Round Orbs & Tension Gauges
        for idx, f in enumerate([p1, p2]):
            is_left = (idx == 0)
            hp_ratio = max(0.0, min(1.0, f.hp / float(f.max_hp)))
            trail_ratio = max(hp_ratio, min(1.0, f.display_hp / float(f.max_hp)))

            # Portrait Frame
            port_size = 76
            px = 26 if is_left else (SCREEN_W - 26 - port_size)
            py = 22
            pygame.draw.rect(screen, (16, 12, 22), (px - 3, py - 3, port_size + 6, port_size + 6))
            p_surf = pygame.transform.smoothscale(f.char_assets.portrait_hud, (port_size, port_size))
            screen.blit(p_surf, (px, py))
            pygame.draw.rect(screen, COL_GOLD_BRIGHT, (px - 3, py - 3, port_size + 6, port_size + 6), 2)

            # Health Bar Frame (drains inward toward center timer!)
            bx = (cx - 64 - bar_w) if is_left else (cx + 64)
            pygame.draw.rect(screen, (22, 16, 26), (bx - 2, bar_y - 2, bar_w + 4, bar_h + 4))
            # Red trailing damage fill
            tw = int(bar_w * trail_ratio)
            hw = int(bar_w * hp_ratio)
            if is_left:
                if tw > 0:
                    pygame.draw.rect(screen, (175, 28, 38), (bx + (bar_w - tw), bar_y, tw, bar_h))
                if hw > 0:
                    fill_col = (232, 178, 52) if hp_ratio > 0.30 else (238, 62, 52)
                    pygame.draw.rect(screen, fill_col, (bx + (bar_w - hw), bar_y, hw, bar_h))
                    pygame.draw.rect(screen, (255, 232, 145), (bx + (bar_w - hw), bar_y, hw, 7))
            else:
                if tw > 0:
                    pygame.draw.rect(screen, (175, 28, 38), (bx, bar_y, tw, bar_h))
                if hw > 0:
                    fill_col = (232, 178, 52) if hp_ratio > 0.30 else (238, 62, 52)
                    pygame.draw.rect(screen, fill_col, (bx, bar_y, hw, bar_h))
                    pygame.draw.rect(screen, (255, 232, 145), (bx, bar_y, hw, 7))
            pygame.draw.rect(screen, COL_GOLD, (bx - 2, bar_y - 2, bar_w + 4, bar_h + 4), 2)

            # Fighter Name + CPU tag
            tag = " [CPU]" if f.is_cpu else " [P1]"
            name_txt = f"{f.cfg['name'].upper()}{tag}"
            if is_left:
                draw_text_outlined(screen, self.f_name, name_txt, COL_IVORY, (bx + 4, bar_y + 36), thickness=2)
            else:
                draw_text_outlined(screen, self.f_name, name_txt, COL_IVORY, (bx + bar_w - 4, bar_y + 36), right=True, thickness=2)

            # Round Win Lotus Orbs
            for r_i in range(ROUNDS_TO_WIN):
                ox = (cx - 82 - r_i * 26) if is_left else (cx + 82 + r_i * 26)
                oy = bar_y + 49
                won = (r_i < f.rounds_won)
                pygame.draw.circle(screen, COL_CRIMSON if won else (34, 28, 42), (ox, oy), 9)
                pygame.draw.circle(screen, COL_GOLD_BRIGHT if won else COL_GOLD_DIM, (ox, oy), 9, 2)

            # Bottom Tension / Overdrive Gauge
            gw, gh = 390, 18
            gy = SCREEN_H - 42
            gx = 34 if is_left else (SCREEN_W - 34 - gw)
            pygame.draw.rect(screen, (16, 13, 24), (gx - 2, gy - 2, gw + 4, gh + 4))
            tr = max(0.0, min(1.0, f.tension / MAX_TENSION))
            fill_w = int(gw * tr)
            ready = (f.tension >= 50.0)
            gcol = COL_CRIMSON if (is_left and ready) else (COL_FROST if (not is_left and ready) else (105, 86, 142))
            if fill_w > 0:
                if is_left:
                    pygame.draw.rect(screen, gcol, (gx, gy, fill_w, gh))
                else:
                    pygame.draw.rect(screen, gcol, (gx + (gw - fill_w), gy, fill_w, gh))
            # 50% Overdrive threshold notch
            pygame.draw.line(screen, COL_GOLD_BRIGHT, (gx + gw // 2, gy - 2), (gx + gw // 2, gy + gh + 2), 2)
            pygame.draw.rect(screen, COL_GOLD_BRIGHT if ready else COL_GOLD_DIM, (gx - 2, gy - 2, gw + 4, gh + 4), 2)
            t_lbl = f"OVERDRIVE READY  ({int(f.tension)}%)" if ready else f"TENSION  {int(f.tension)}%"
            if is_left:
                draw_text_outlined(screen, self.f_small, t_lbl, COL_GOLD_BRIGHT if ready else COL_SILVER, (gx, gy - 20), thickness=1)
            else:
                draw_text_outlined(screen, self.f_small, t_lbl, COL_GOLD_BRIGHT if ready else COL_SILVER, (gx + gw, gy - 20), right=True, thickness=1)

            # Dynamic Combo Counter!
            if f.combo_count >= 2:
                cmx = 95 if is_left else (SCREEN_W - 95)
                cmy = 225
                draw_text_outlined(screen, self.f_combo, f"{f.combo_count} HITS!", COL_CRIMSON if is_left else COL_FROST, (cmx, cmy), center=False, right=(not is_left), thickness=3)
                draw_text_outlined(screen, self.f_small, f"{f.combo_damage} DMG  |  {f.last_move_name.upper()}", COL_GOLD_BRIGHT, (cmx, cmy + 52), center=False, right=(not is_left), thickness=2)

        # Overdrive Super Portrait Cut-In Banner!
        if super_cutin is not None:
            cid, move_name, slot, timer = super_cutin
            band_h = 210
            by = SCREEN_H // 2 - band_h // 2
            band = pygame.Surface((SCREEN_W, band_h), pygame.SRCALPHA)
            band.fill((120, 12, 30, 215) if slot == 0 else (22, 34, 96, 215))
            pygame.draw.line(band, COL_GOLD_BRIGHT, (0, 2), (SCREEN_W, 2), 3)
            pygame.draw.line(band, COL_GOLD_BRIGHT, (0, band_h - 3), (SCREEN_W, band_h - 3), 3)
            screen.blit(band, (0, by))
            pim = self.cutins[cid + "_super"]
            px_c = 110 if slot == 0 else (SCREEN_W - 430)
            screen.blit(pim, (px_c, by - 95))
            pygame.draw.rect(screen, COL_GOLD_BRIGHT, (px_c - 2, by - 97, pim.get_width() + 4, pim.get_height() + 4), 2)
            draw_text_outlined(screen, self.f_sub, "OVERDRIVE ART", COL_GOLD_BRIGHT, (SCREEN_W // 2, by + 56), center=True, thickness=2)
            draw_text_outlined(screen, self.f_title, move_name, COL_IVORY, (SCREEN_W // 2, by + 116), center=True, thickness=3)

        # Round Start / FIGHT! / K.O.! / Winner Center Banner
        if banner_text:
            draw_text_outlined(screen, self.f_huge, banner_text, COL_GOLD_BRIGHT, (SCREEN_W // 2, SCREEN_H // 2 - 22), center=True, thickness=4)
            if banner_sub:
                draw_text_outlined(screen, self.f_sub, banner_sub, COL_CRIMSON, (SCREEN_W // 2, SCREEN_H // 2 + 44), center=True, thickness=2)

        # Compact Bottom Center Key Hint
        draw_text_outlined(screen, self.f_small, "J/Z: Light   K/X: Heavy   L/C: Launcher   U/V: Special   I/SPACE: Overdrive   ESC: Menu", (190, 184, 178), (SCREEN_W // 2, SCREEN_H - 18), center=True, thickness=1)

    # ---------- 5. MATCH RESULT OVERLAY ----------

    def draw_match_end_overlay(self, screen: pygame.Surface, winner, menu_idx: int):
        box = pygame.Surface((540, 220), pygame.SRCALPHA)
        box.fill((14, 11, 20, 218))
        pygame.draw.rect(box, COL_GOLD_BRIGHT, (0, 0, 540, 220), 2)
        bx, by = SCREEN_W // 2 - 270, 445
        screen.blit(box, (bx, by))
        draw_text_outlined(screen, self.f_sub, f"{winner.cfg['name'].upper()} WINS THE TOURNAMENT BOUT", COL_GOLD_BRIGHT, (SCREEN_W // 2, by + 36), center=True, thickness=2)
        opts = ["REMATCH", "CHARACTER SELECT", "TITLE SCREEN"]
        for i, lbl in enumerate(opts):
            y = by + 90 + i * 40
            sel = (i == menu_idx)
            draw_text_outlined(screen, self.f_name, (">  " if sel else "   ") + lbl + ("  <" if sel else "   "), COL_GOLD_BRIGHT if sel else COL_IVORY, (SCREEN_W // 2, y), center=True, thickness=2)
