"""
Immortal Blades Tournament — Main 60 FPS PyGame Fighting Engine (v0.00.0.8).
Supports 10 playable heroines, 8 parallax stages with wet-floor reflections, Player vs CPU & CPU vs CPU,
Just Guard (Perfect Parry), Counter-Hits, Super Armor, Guard Crush, Projectile Clashes & Super Cut-Ins.
"""
import os
import sys
from typing import Dict, Optional
import pygame

from .constants import (
    SCREEN_W, SCREEN_H, FPS, TITLE, ROSTER_ORDER, ROUND_TIME_SEC, ROUNDS_TO_WIN, K, STAGE_W,
    COL_GOLD_BRIGHT,
)
from .assets_loader import AssetBundle, DEFAULT_STAGE
from .stage_vfx import StageAndVFX
from .fighter import Fighter
from .ui import GameUI


def read_human_p1_inputs() -> Dict[str, bool]:
    keys = pygame.key.get_pressed()
    return {
        "left": bool(keys[pygame.K_a] or keys[pygame.K_LEFT]),
        "right": bool(keys[pygame.K_d] or keys[pygame.K_RIGHT]),
        "up": bool(keys[pygame.K_w] or keys[pygame.K_UP]),
        "down": bool(keys[pygame.K_s] or keys[pygame.K_DOWN]),
        "dash": bool(keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]),
        "light": bool(keys[pygame.K_j] or keys[pygame.K_z]),
        "heavy": bool(keys[pygame.K_k] or keys[pygame.K_x]),
        "launcher": bool(keys[pygame.K_l] or keys[pygame.K_c]),
        "special": bool(keys[pygame.K_u] or keys[pygame.K_v]),
        "super": bool(keys[pygame.K_i] or keys[pygame.K_SPACE]),
        "burst": bool(keys[pygame.K_b] or keys[pygame.K_o]),
    }


class ImmortalBladesEngine:
    def __init__(self, headless: bool = False):
        if headless:
            os.environ["SDL_VIDEODRIVER"] = "dummy"
            os.environ["SDL_AUDIODRIVER"] = "dummy"
        pygame.init()
        pygame.display.set_caption(TITLE)
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        self.clock = pygame.time.Clock()

        self.assets = AssetBundle()
        self.assets.load_all()
        self.stage_vfx = StageAndVFX(self.assets)
        self.ui = GameUI(self.assets)
        self.stage_idx = 0
        self.ui.stage_label = self.assets.stage_list[0]["label"] if self.assets.stage_list else ""

        self.app_state = "title"
        self.mode = "pvc"
        self.menu_idx = 0
        self.show_controls = False
        self.p1_select_idx = 0
        self.p2_select_idx = 1
        self.p1_locked = False
        self.versus_timer = 0.0
        self.elapsed = 0.0

        self.p1: Optional[Fighter] = None
        self.p2: Optional[Fighter] = None
        self.round_num = 1
        self.round_timer = float(ROUND_TIME_SEC)
        self.phase = "intro"
        self.phase_timer = 0.0
        self.hitstop_timer = 0.0
        self.super_cutin: Optional[tuple] = None
        self.match_winner: Optional[Fighter] = None
        self.match_menu_idx = 0

        self.assets.audio.start_music()

    def _apply_stage(self, sid: str):
        if sid != self.assets.stage_id:
            self.assets.load_stage(sid)
            self.stage_vfx.set_stage()
        for st in self.assets.stage_list:
            if st["id"] == sid:
                self.ui.stage_label = st["label"]

    def _preview_stage(self):
        if self.stage_idx < len(self.assets.stage_list):
            self._apply_stage(self.assets.stage_list[self.stage_idx]["id"])

    def _choose_stage(self):
        import random
        n = len(self.assets.stage_list)
        idx = self.stage_idx if self.stage_idx < n else random.randrange(n)
        self._apply_stage(self.assets.stage_list[idx]["id"])

    def start_match(self):
        self._choose_stage()
        c1 = ROSTER_ORDER[self.p1_select_idx % len(ROSTER_ORDER)]
        c2 = ROSTER_ORDER[self.p2_select_idx % len(ROSTER_ORDER)]
        p1_cpu = (self.mode == "cvc")
        self.p1 = Fighter(0, c1, self.assets, start_x=STAGE_W * 0.5 - 330.0, facing=1, is_cpu=p1_cpu)
        self.p2 = Fighter(1, c2, self.assets, start_x=STAGE_W * 0.5 + 330.0, facing=-1, is_cpu=True)
        self.round_num = 1
        self.match_winner = None
        self.match_menu_idx = 0
        self.assets.audio.next_fight_track()
        self._start_round()
        self.app_state = "versus"
        self.versus_timer = 0.0

    def _start_round(self):
        self.p1.reset_for_round(start_x=STAGE_W * 0.5 - 330.0, facing=1)
        self.p2.reset_for_round(start_x=STAGE_W * 0.5 + 330.0, facing=-1)
        self.stage_vfx.reset_vfx()
        self.round_timer = float(ROUND_TIME_SEC)
        self.phase = "intro"
        self.phase_timer = 0.0
        self.hitstop_timer = 0.0
        self.super_cutin = None

    def _handle_key_event(self, key: int) -> bool:
        if self.app_state == "title":
            if self.show_controls:
                if key in (pygame.K_ESCAPE, pygame.K_RETURN, pygame.K_SPACE, pygame.K_z, pygame.K_j):
                    self.show_controls = False
                    self.assets.audio.play_sfx("menu_move")
                return True
            if key in (pygame.K_UP, pygame.K_w):
                self.menu_idx = (self.menu_idx - 1) % 4
                self.assets.audio.play_sfx("menu_move")
            elif key in (pygame.K_DOWN, pygame.K_s):
                self.menu_idx = (self.menu_idx + 1) % 4
                self.assets.audio.play_sfx("menu_move")
            elif key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z, pygame.K_j):
                self.assets.audio.play_sfx("menu_confirm")
                if self.menu_idx == 0:
                    self.mode = "pvc"
                    self.p1_locked = False
                    self.app_state = "select"
                elif self.menu_idx == 1:
                    self.mode = "cvc"
                    self.p1_locked = False
                    self.app_state = "select"
                elif self.menu_idx == 2:
                    self.show_controls = True
                elif self.menu_idx == 3:
                    return False
            elif key == pygame.K_ESCAPE:
                return False

        elif self.app_state == "select":
            if key == pygame.K_ESCAPE:
                self.assets.audio.play_sfx("menu_move")
                if self.p1_locked:
                    self.p1_locked = False
                else:
                    self.app_state = "title"
            elif key in (pygame.K_LEFT, pygame.K_a, pygame.K_RIGHT, pygame.K_d, pygame.K_UP, pygame.K_w, pygame.K_DOWN, pygame.K_s):
                delta = -1 if key in (pygame.K_LEFT, pygame.K_a, pygame.K_UP, pygame.K_w) else 1
                self.assets.audio.play_sfx("menu_move")
                if not self.p1_locked:
                    self.p1_select_idx = (self.p1_select_idx + delta) % len(ROSTER_ORDER)
                else:
                    self.p2_select_idx = (self.p2_select_idx + delta) % len(ROSTER_ORDER)
            elif key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z, pygame.K_j):
                self.assets.audio.play_sfx("menu_confirm")
                if not self.p1_locked:
                    self.p1_locked = True
                else:
                    self.app_state = "stage_select"
                    self._preview_stage()

        elif self.app_state == "stage_select":
            n = len(self.assets.stage_list) + 1
            if key in (pygame.K_LEFT, pygame.K_a, pygame.K_RIGHT, pygame.K_d):
                self.stage_idx = (self.stage_idx + (-1 if key in (pygame.K_LEFT, pygame.K_a) else 1)) % n
                self.assets.audio.play_sfx("menu_move")
                self._preview_stage()
            elif key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z, pygame.K_j):
                self.assets.audio.play_sfx("menu_confirm")
                self.start_match()
            elif key == pygame.K_ESCAPE:
                self.assets.audio.play_sfx("menu_move")
                self.app_state = "select"

        elif self.app_state == "versus":
            if key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_ESCAPE):
                self.app_state = "fight"

        elif self.app_state == "fight":
            if self.phase == "match_over":
                if key in (pygame.K_UP, pygame.K_w):
                    self.match_menu_idx = (self.match_menu_idx - 1) % 3
                    self.assets.audio.play_sfx("menu_move")
                elif key in (pygame.K_DOWN, pygame.K_s):
                    self.match_menu_idx = (self.match_menu_idx + 1) % 3
                    self.assets.audio.play_sfx("menu_move")
                elif key in (pygame.K_RETURN, pygame.K_SPACE, pygame.K_z, pygame.K_j):
                    self.assets.audio.play_sfx("menu_confirm")
                    if self.match_menu_idx == 0:
                        self.start_match()
                    elif self.match_menu_idx == 1:
                        self.p1_locked = False
                        self.app_state = "select"
                    else:
                        self.app_state = "title"
            elif key == pygame.K_ESCAPE:
                self.assets.audio.play_sfx("menu_move")
                self.app_state = "title"
        return True

    def _resolve_pushbox_and_combat(self):
        # 1. Body pushbox separation
        min_sep = 86.0 * K
        dx = self.p2.x - self.p1.x
        if abs(dx) < min_sep and abs(self.p1.y - self.p2.y) < 130.0 * K:
            push = (min_sep - abs(dx)) * 0.5
            if dx >= 0:
                self.p1.x -= push
                self.p2.x += push
            else:
                self.p1.x += push
                self.p2.x -= push

        # 2. Check Overdrive Super Flash Cut-In trigger
        for f in (self.p1, self.p2):
            if f.super_freeze_triggered and f.active_move:
                f.super_freeze_triggered = False
                self.super_cutin = (f.char_id, f.active_move.name, f.slot, 0.72)
                self.hitstop_timer = max(self.hitstop_timer, 0.42)

        # 3. Resolve Active Melee Hitboxes vs Opponent Hurtboxes
        for atk, dfn in ((self.p1, self.p2), (self.p2, self.p1)):
            hb = atk.get_active_hitbox()
            if hb is not None and hb.colliderect(dfn.get_hurtbox()):
                atk.move_hits_done += 1
                atk.move_connected = True
                _, hstop = dfn.receive_hit(atk, atk.active_move, self.stage_vfx)
                self.hitstop_timer = max(self.hitstop_timer, hstop)

        # 4. Resolve Projectile-vs-Projectile Clashes & Projectile-vs-Fighter Hits!
        projs = self.stage_vfx.projectiles
        for i in range(len(projs)):
            if projs[i].done:
                continue
            for j in range(i + 1, len(projs)):
                if projs[j].done or projs[i].owner_slot == projs[j].owner_slot:
                    continue
                if projs[i].get_hitbox().colliderect(projs[j].get_hitbox()):
                    projs[i].done = True
                    projs[j].done = True
                    mx = 0.5 * (projs[i].x + projs[j].x)
                    my = 0.5 * (projs[i].y + projs[j].y)
                    self.stage_vfx.spawn_vfx("just_parry", mx, my, 1, scale=1.05)
                    self.assets.audio.play_sfx("guard_clang")
                    break
        for p in projs:
            if p.done:
                continue
            target = self.p2 if p.owner_slot == 0 else self.p1
            if p.get_hitbox().colliderect(target.get_hurtbox()):
                p.done = True
                p.owner.move_connected = True
                _, hstop = target.receive_hit(p.owner, p.move, self.stage_vfx, hit_pos=(p.x, p.y))
                self.hitstop_timer = max(self.hitstop_timer, hstop * 0.85)

    def step_simulation(self, dt: float):
        self.elapsed += dt

        if self.app_state in ("title", "select") and self.assets.stage_id != DEFAULT_STAGE:
            self._apply_stage(DEFAULT_STAGE)
        if self.app_state in ("title", "select", "stage_select"):
            self.stage_vfx.update(dt, STAGE_W * 0.5 - 180.0, STAGE_W * 0.5 + 180.0)
            return

        if self.app_state == "versus":
            self.versus_timer += dt
            if self.versus_timer >= 2.2:
                self.app_state = "fight"
            return

        if self.super_cutin is not None:
            cid, mname, slot, ct = self.super_cutin
            ct -= dt
            self.super_cutin = (cid, mname, slot, ct) if ct > 0.0 else None

        if self.hitstop_timer > 0.0:
            self.hitstop_timer = max(0.0, self.hitstop_timer - dt)
            self.stage_vfx.update(dt * 0.15, self.p1.x, self.p2.x)
            return

        sim_dt = dt * (0.28 if self.phase == "ko_slow" else 1.0)
        self.phase_timer += dt

        can_act = (self.phase == "active")
        empty_inp = {}

        if self.phase == "intro":
            if self.phase_timer >= 1.75:
                self.phase = "active"
                self.phase_timer = 0.0
        elif self.phase == "active":
            self.round_timer = max(0.0, self.round_timer - dt)
            if self.p1.hp <= 0 or self.p2.hp <= 0 or self.round_timer <= 0.0:
                self.phase = "ko_slow"
                self.phase_timer = 0.0
        elif self.phase == "ko_slow":
            if self.phase_timer >= 1.35:
                if self.p1.hp > self.p2.hp:
                    self.p1.rounds_won += 1
                    self.p1.set_state("victory", force=True)
                elif self.p2.hp > self.p1.hp:
                    self.p2.rounds_won += 1
                    self.p2.set_state("victory", force=True)
                else:
                    self.p1.rounds_won += 1
                    self.p2.rounds_won += 1
                self.phase = "round_over"
                self.phase_timer = 0.0
        elif self.phase == "round_over":
            if self.phase_timer >= 2.2:
                if self.p1.rounds_won >= ROUNDS_TO_WIN or self.p2.rounds_won >= ROUNDS_TO_WIN:
                    self.match_winner = self.p1 if self.p1.rounds_won >= self.p2.rounds_won else self.p2
                    self.phase = "match_over"
                    self.phase_timer = 0.0
                else:
                    self.round_num += 1
                    self._start_round()

        inp1 = (self.p1.compute_ai_inputs(self.p2, sim_dt) if self.p1.is_cpu else read_human_p1_inputs()) if can_act else empty_inp
        inp2 = self.p2.compute_ai_inputs(self.p1, sim_dt) if can_act else empty_inp

        self.p1.update(sim_dt, self.p2, inp1, self.stage_vfx, can_act=can_act)
        self.p2.update(sim_dt, self.p1, inp2, self.stage_vfx, can_act=can_act)

        if can_act:
            self._resolve_pushbox_and_combat()

        self.stage_vfx.update(sim_dt, self.p1.x, self.p2.x)

    def render(self):
        self.assets.audio.ensure_track("fight" if self.app_state in ("fight",) else "menu")
        if self.app_state == "title":
            self.ui.draw_title_screen(self.screen, self.stage_vfx, self.menu_idx, self.show_controls, self.elapsed)
        elif self.app_state == "select":
            self.ui.draw_char_select(self.screen, self.stage_vfx, self.mode, self.p1_select_idx, self.p2_select_idx, self.p1_locked, self.elapsed)
        elif self.app_state == "stage_select":
            self.ui.draw_stage_select(self.screen, self.stage_vfx, self.assets.stage_list, self.stage_idx, self.elapsed)
        elif self.app_state == "versus":
            self.ui.draw_versus_splash(self.screen, self.p1.char_id, self.p2.char_id, self.versus_timer / 2.2)
        elif self.app_state == "fight":
            self.stage_vfx.draw_background(self.screen)
            self.stage_vfx.draw_fighter_reflections(self.screen, (self.p1, self.p2))
            self.stage_vfx.draw_fighter_shadows(self.screen, (self.p1, self.p2))

            cx, cy = self.stage_vfx.get_camera_offset()
            order = (self.p2, self.p1) if self.p1.is_attacking else (self.p1, self.p2)
            for f in order:
                f.draw(self.screen, cx, cy)

            self.stage_vfx.draw_vfx_and_foreground(self.screen)

            banner, sub = "", ""
            if self.phase == "intro":
                if self.phase_timer < 1.1:
                    banner, sub = f"ROUND {self.round_num}", self.ui.stage_label or "SANCTUM OF THE CRIMSON LOTUS ROSE"
                else:
                    banner, sub = "BLADES DRAWN!", "FIGHT!"
            elif self.phase == "ko_slow":
                banner = "TIME OVER" if self.round_timer <= 0.0 else "K . O ."
                sub = "FATAL CLEAVE"
            elif self.phase == "round_over":
                if self.p1.hp > self.p2.hp:
                    banner, sub = f"{self.p1.cfg['name'].upper()}", "WINS THE ROUND"
                elif self.p2.hp > self.p1.hp:
                    banner, sub = f"{self.p2.cfg['name'].upper()}", "WINS THE ROUND"
                else:
                    banner, sub = "DOUBLE K.O.", "DRAW ROUND"

            self.ui.draw_combat_hud(
                self.screen, self.p1, self.p2, self.round_num, self.round_timer,
                banner, sub, self.super_cutin, callouts=self.stage_vfx.callouts,
            )
            if self.phase == "match_over" and self.match_winner is not None:
                self.ui.draw_match_end_overlay(self.screen, self.match_winner, self.match_menu_idx)

        pygame.display.flip()

    def run(self):
        running = True
        while running:
            dt = min(0.05, self.clock.tick(FPS) / 1000.0)
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if not self._handle_key_event(ev.key):
                        running = False
            self.step_simulation(dt)
            self.render()
        pygame.quit()

    def capture_headless_previews(self, out_dir: str):
        """Run a headless multi-fighter verification capture across Title, 6-Fighter Select & Combat."""
        os.makedirs(out_dir, exist_ok=True)
        self.app_state = "title"
        self.step_simulation(0.05)
        self.render()
        pygame.image.save(self.screen, os.path.join(out_dir, "gameplay_title_preview.png"))

        self.mode = "cvc"
        self.p1_select_idx = 3  # Ryu Seol-ah
        self.p2_select_idx = 4  # Kang Ye-seul
        self.app_state = "select"
        self.p1_locked = True
        self.render()
        pygame.image.save(self.screen, os.path.join(out_dir, "gameplay_select_preview.png"))

        self.stage_idx = 6  # Rain Chapel of the Black Lotus (wet mirror floor!)
        self.start_match()
        self.app_state = "fight"
        self.phase = "active"
        self.phase_timer = 0.0
        self.p1.tension = 65.0
        self.p2.tension = 65.0

        best_frame = None
        for tick in range(420):
            self.step_simulation(1.0 / 60.0)
            sep = abs(self.p1.x - self.p2.x)
            if best_frame is None and tick > 45 and 155 * K <= sep <= 340 * K and (len(self.stage_vfx.vfx_list) >= 1 or len(self.stage_vfx.projectiles) >= 1):
                self.render()
                best_frame = self.screen.copy()
                break
        if best_frame is None:
            self.p1.x, self.p2.x = STAGE_W * 0.5 - 165.0, STAGE_W * 0.5 + 165.0
            self.p1.facing, self.p2.facing = 1, -1
            self.p1._start_attack("attack_heavy", self.stage_vfx)
            self.p2._start_attack("special_1", self.stage_vfx)
            for _ in range(14):
                self.step_simulation(1.0 / 60.0)
            self.render()
            best_frame = self.screen.copy()

        pygame.image.save(best_frame, os.path.join(out_dir, "gameplay_combat_preview.png"))
        pygame.quit()
        print(f"[Engine Test] Saved real 1366x768 PyGame captures to {out_dir}")
