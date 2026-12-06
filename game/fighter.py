"""
Immortal Blades Tournament — Fighter Combat State Machine, True Asymmetric Sprite Animator,
Non-Gliding Foot-Pinned Locomotion, Combo Cancel System, and Multi-Behavior Fighting AI.
"""
import math
import random
from typing import Dict, Optional, Tuple
import pygame

from .constants import (
    GRAVITY, GROUND_Y, LEFT_BOUND, RIGHT_BOUND, MAX_TENSION, ROSTER, MoveData,
)


class Fighter:
    def __init__(self, slot: int, char_id: str, assets, start_x: float, facing: int, is_cpu: bool = False):
        self.slot = slot  # 0 = P1, 1 = P2
        self.char_id = char_id
        self.cfg = ROSTER[char_id]
        self.assets = assets
        self.char_assets = assets.chars[char_id]
        self.is_cpu = is_cpu

        self.max_hp = int(self.cfg["max_hp"])
        self.hp = self.max_hp
        self.display_hp = float(self.max_hp)  # Red trailing damage gauge!
        self.tension = 35.0
        self.rounds_won = 0

        self.x = float(start_x)
        self.y = float(GROUND_Y)
        self.vx = 0.0
        self.vy = 0.0
        self.facing = facing  # +1 = right, -1 = left

        self.state = "idle"
        self.anim_time = 0.0
        self.prev_frame_idx = 0
        self.state_timer = 0.0
        self.stun_timer = 0.0
        self.invuln_timer = 0.0
        self.hit_flash_timer = 0.0

        # Active move tracking
        self.active_move: Optional[MoveData] = None
        self.move_hits_done = 0
        self.move_connected = False
        self.vfx_spawned_for_move = False
        self.combo_count = 0
        self.combo_display_timer = 0.0
        self.combo_damage = 0
        self.last_move_name = ""
        self.super_freeze_triggered = False

        # Input state (human or AI generated per tick)
        self.inp: Dict[str, bool] = {}
        self.prev_inp: Dict[str, bool] = {}
        self.ai_timer = 0.0
        self.ai_plan = "approach"
        self.ai_rng = random.Random(2026 + slot * 97)

    def reset_for_round(self, start_x: float, facing: int):
        self.hp = self.max_hp
        self.display_hp = float(self.max_hp)
        self.tension = min(MAX_TENSION, max(35.0, self.tension * 0.6 + 20.0))
        self.x = float(start_x)
        self.y = float(GROUND_Y)
        self.vx = 0.0
        self.vy = 0.0
        self.facing = facing
        self.state = "idle"
        self.anim_time = 0.0
        self.prev_frame_idx = 0
        self.stun_timer = 0.0
        self.invuln_timer = 0.0
        self.hit_flash_timer = 0.0
        self.active_move = None
        self.move_hits_done = 0
        self.move_connected = False
        self.combo_count = 0
        self.combo_display_timer = 0.0
        self.combo_damage = 0

    @property
    def is_grounded(self) -> bool:
        return self.y >= GROUND_Y - 0.5

    @property
    def is_attacking(self) -> bool:
        return self.state in ("attack_light", "attack_heavy", "attack_launcher", "attack_air", "special_1", "super_art")

    @property
    def is_incapacitated(self) -> bool:
        return self.state in ("hitstun", "knockdown", "victory")

    def dir_key(self) -> str:
        return "right" if self.facing >= 0 else "left"

    def set_state(self, new_state: str, force: bool = False):
        if self.state == new_state and not force:
            return
        self.state = new_state
        self.anim_time = 0.0
        self.prev_frame_idx = 0
        self.state_timer = 0.0
        self.move_hits_done = 0
        self.move_connected = False
        self.vfx_spawned_for_move = False
        self.super_freeze_triggered = False
        self.active_move = self.cfg["moves"].get(new_state, None)

    def pressed(self, key: str) -> bool:
        return self.inp.get(key, False) and not self.prev_inp.get(key, False)

    def get_current_frame_index(self) -> int:
        frames = self.char_assets.frames[self.dir_key()][self.state]
        fps = self.char_assets.fps_map[self.state]
        idx = int(self.anim_time * fps)
        if self.char_assets.loop_map[self.state]:
            return idx % len(frames)
        return min(len(frames) - 1, idx)

    def is_anim_finished(self) -> bool:
        if self.char_assets.loop_map[self.state]:
            return False
        frames = self.char_assets.frames[self.dir_key()][self.state]
        fps = self.char_assets.fps_map[self.state]
        return int(self.anim_time * fps) >= len(frames)

    def get_hurtbox(self) -> pygame.Rect:
        h = 148 if self.state == "crouch" else (70 if self.state == "knockdown" else 224)
        w = 78
        return pygame.Rect(int(self.x - w * 0.5), int(self.y - h), w, h)

    def get_active_hitbox(self) -> Optional[pygame.Rect]:
        if not self.active_move or not self.is_attacking:
            return None
        f_idx = self.get_current_frame_index()
        s0, s1 = self.active_move.startup_frames
        if not (s0 <= f_idx <= s1):
            return None
        if self.move_hits_done >= self.active_move.multi_hit:
            return None
        # Space multi-hits across the active window cleanly
        if self.active_move.multi_hit > 1 and self.move_hits_done > 0:
            span = max(1, s1 - s0 + 1)
            next_needed = s0 + int((self.move_hits_done / self.active_move.multi_hit) * span)
            if f_idx < next_needed:
                return None

        ox, oy, hw, hh = self.active_move.hitbox
        if self.facing >= 0:
            hx = int(self.x + ox)
        else:
            hx = int(self.x - ox - hw)
        hy = int(self.y + oy)
        return pygame.Rect(hx, hy, hw, hh)

    def _start_attack(self, move_state: str, stage_vfx) -> bool:
        mdata = self.cfg["moves"].get(move_state)
        if not mdata:
            return False
        if mdata.tension_cost > 0 and self.tension < mdata.tension_cost:
            return False
        self.tension = max(0.0, self.tension - mdata.tension_cost)
        self.set_state(move_state, force=True)
        self.last_move_name = mdata.name
        if mdata.invulnerable:
            self.invuln_timer = 0.45
        self.vx = self.facing * mdata.lunge_vx
        self.assets.audio.play_sfx(mdata.sfx_swing)
        if mdata.is_super:
            self.super_freeze_triggered = True
            self.assets.audio.play_sfx("super_flash")
            stage_vfx.super_dim = 1.15
            stage_vfx.spawn_vfx("super_aura", self.x, self.y - 130, self.facing, scale=1.35)
        return True

    def compute_ai_inputs(self, opponent: "Fighter", dt: float) -> Dict[str, bool]:
        """
        Dynamic fighting-game AI with footsies spacing, anti-air launchers, chain combos,
        defensive blocking against incoming slashes, and clutch Overdrive Super Arts!
        """
        inp = {k: False for k in ("left", "right", "up", "down", "dash", "light", "heavy", "launcher", "special", "super")}
        dist = abs(opponent.x - self.x)
        to_opp = "right" if opponent.x > self.x else "left"
        away_opp = "left" if opponent.x > self.x else "right"

        self.ai_timer -= dt
        if self.ai_timer <= 0.0:
            self.ai_timer = self.ai_rng.uniform(0.14, 0.34)
            roll = self.ai_rng.random()
            if opponent.is_attacking and dist < 240:
                self.ai_plan = "block" if roll < 0.56 else ("backstep" if roll < 0.78 else "counter")
            elif dist > 290:
                self.ai_plan = "dash_in" if roll < 0.45 else ("approach" if roll < 0.85 else "jump_in")
            elif dist > 160:
                self.ai_plan = "poke" if roll < 0.55 else ("approach" if roll < 0.80 else "special")
            else:
                self.ai_plan = "pressure" if roll < 0.60 else ("launcher" if roll < 0.80 else "block")

        # Smart chain-combo cancel on hit!
        if self.is_attacking and self.move_connected and self.active_move:
            if self.tension >= 50.0 and "super_art" in self.active_move.cancel_into and self.ai_rng.random() < 0.38:
                inp["super"] = True
                return inp
            if "attack_heavy" in self.active_move.cancel_into and self.ai_rng.random() < 0.65:
                inp["heavy"] = True
                return inp
            if "special_1" in self.active_move.cancel_into and self.ai_rng.random() < 0.48:
                inp["special"] = True
                return inp
            if "attack_launcher" in self.active_move.cancel_into and self.ai_rng.random() < 0.35:
                inp["launcher"] = True
                return inp

        if not self.is_grounded and dist < 190 and self.vy > -180 and self.ai_rng.random() < 0.14:
            inp["light"] = True
            return inp

        if self.ai_plan == "block":
            inp[away_opp] = True
            if self.ai_rng.random() < 0.3:
                inp["down"] = True
        elif self.ai_plan == "backstep":
            inp[away_opp] = True
            inp["dash"] = True
            self.ai_plan = "approach"
        elif self.ai_plan == "dash_in":
            inp[to_opp] = True
            inp["dash"] = True
            self.ai_plan = "pressure"
        elif self.ai_plan == "jump_in":
            inp[to_opp] = True
            inp["up"] = True
            self.ai_plan = "approach"
        elif self.ai_plan == "approach":
            inp[to_opp] = True
        elif self.ai_plan == "poke":
            if dist < 225:
                if self.tension >= 50.0 and opponent.hp < 420 and self.ai_rng.random() < 0.25:
                    inp["super"] = True
                elif self.ai_rng.random() < 0.55:
                    inp["light"] = True
                else:
                    inp["heavy"] = True
            else:
                inp[to_opp] = True
        elif self.ai_plan == "special":
            if dist < 245:
                inp["special"] = True
                self.ai_plan = "block"
            else:
                inp[to_opp] = True
        elif self.ai_plan == "launcher":
            if dist < 185:
                inp["launcher"] = True
                self.ai_plan = "jump_in"
            else:
                inp[to_opp] = True
        elif self.ai_plan == "counter":
            if self.tension >= 50.0 and self.ai_rng.random() < 0.40:
                inp["super"] = True
            elif dist < 190:
                inp["light"] = True
            else:
                inp[away_opp] = True
        elif self.ai_plan == "pressure":
            if dist < 175:
                r = self.ai_rng.random()
                if r < 0.45:
                    inp["light"] = True
                elif r < 0.78:
                    inp["heavy"] = True
                elif r < 0.92:
                    inp["special"] = True
                else:
                    inp["launcher"] = True
            else:
                inp[to_opp] = True
        return inp

    def update(self, dt: float, opponent: "Fighter", inp: Dict[str, bool], stage_vfx, can_act: bool = True):
        self.prev_inp = dict(self.inp)
        self.inp = inp

        # Smooth red trailing damage gauge
        if self.display_hp > self.hp:
            self.display_hp = max(float(self.hp), self.display_hp - 260.0 * dt)
        else:
            self.display_hp = float(self.hp)

        if self.invuln_timer > 0.0:
            self.invuln_timer = max(0.0, self.invuln_timer - dt)
        if self.hit_flash_timer > 0.0:
            self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
        if self.combo_display_timer > 0.0:
            self.combo_display_timer = max(0.0, self.combo_display_timer - dt)
            if self.combo_display_timer <= 0.0 and opponent.state not in ("hitstun", "knockdown"):
                self.combo_count = 0
                self.combo_damage = 0

        # Auto-face opponent when neutral & grounded
        if can_act and self.is_grounded and self.state in ("idle", "walk_fwd", "walk_back", "crouch", "guard"):
            if opponent.x > self.x + 8:
                self.facing = 1
            elif opponent.x < self.x - 8:
                self.facing = -1

        self.anim_time += dt
        self.state_timer += dt
        cur_frame = self.get_current_frame_index()

        # Passive subtle Tension regen while advancing
        if self.state in ("walk_fwd", "dash_fwd"):
            self.tension = min(MAX_TENSION, self.tension + 5.0 * dt)

        # Spawn weapon slash VFX right when active attack frames ignite!
        if self.is_attacking and self.active_move and not self.vfx_spawned_for_move:
            if cur_frame >= self.active_move.startup_frames[0]:
                self.vfx_spawned_for_move = True
                ox, oy, hw, hh = self.active_move.hitbox
                vx = self.x + self.facing * (ox + hw * 0.45)
                vy = self.y + oy + hh * 0.45
                sc = 1.38 if self.active_move.is_super else (1.18 if self.state == "special_1" else 0.96)
                stage_vfx.spawn_vfx(self.active_move.vfx_slash, vx, vy, self.facing, scale=sc)

        # Handle Hitstun / Knockdown / Guard Stun recovery
        if self.state == "hitstun":
            self.stun_timer -= dt
            self.vx *= max(0.0, 1.0 - 7.0 * dt)
            if self.stun_timer <= 0.0 and self.is_grounded:
                self.set_state("idle")
        elif self.state == "knockdown":
            self.vx *= max(0.0, 1.0 - 5.0 * dt)
            if self.is_grounded and self.state_timer > 0.82 and self.hp > 0:
                self.invuln_timer = 0.35
                self.set_state("idle")
        elif self.state == "guard":
            self.stun_timer -= dt
            self.vx *= max(0.0, 1.0 - 9.0 * dt)
            holding_back = (self.facing > 0 and inp.get("left")) or (self.facing < 0 and inp.get("right"))
            if self.stun_timer <= 0.0 and not (holding_back and opponent.is_attacking):
                self.set_state("idle")
        elif self.state == "victory":
            self.vx *= max(0.0, 1.0 - 8.0 * dt)
        elif can_act:
            self._handle_combat_actions(dt, opponent, inp, stage_vfx)

        # Non-gliding Foot-Pinned Locomotion for walk_fwd / walk_back!
        if self.state in ("walk_fwd", "walk_back") and self.is_grounded:
            rdx_list = self.char_assets.root_dx_map.get(self.dir_key(), {}).get(self.state)
            if rdx_list and cur_frame != self.prev_frame_idx:
                self.x += rdx_list[cur_frame] * 1.45
            else:
                # Smooth micro-step matching baked velocity
                step_sign = self.facing if self.state == "walk_fwd" else -self.facing
                self.x += step_sign * self.cfg["walk_speed"] * 0.35 * dt
        else:
            # Physics integration for dashes, jumps, lunges, knockback
            self.x += self.vx * dt
            if self.is_grounded and self.state not in ("dash_fwd",):
                self.vx *= max(0.0, 1.0 - 11.0 * dt)

        # Vertical gravity & floor landing
        if not self.is_grounded or self.vy < 0.0:
            self.vy += GRAVITY * dt
            self.y += self.vy * dt
            if self.y >= GROUND_Y:
                self.y = float(GROUND_Y)
                self.vy = 0.0
                if self.state in ("jump", "attack_air", "backstep"):
                    self.vx *= 0.35
                    self.set_state("idle")
                elif self.state == "knockdown":
                    stage_vfx.trigger_shake(7.0, 0.14)

        self.x = max(float(LEFT_BOUND), min(float(RIGHT_BOUND), self.x))
        self.prev_frame_idx = cur_frame

    def _handle_combat_actions(self, dt: float, opponent: "Fighter", inp: Dict[str, bool], stage_vfx):
        fwd_held = (self.facing > 0 and inp.get("right")) or (self.facing < 0 and inp.get("left"))
        back_held = (self.facing > 0 and inp.get("left")) or (self.facing < 0 and inp.get("right"))
        down_held = inp.get("down", False)

        # 1. Cancel Window during connected attacks (BlazBlue / DMC3 / Melty Blood combo cancels!)
        if self.is_attacking and self.active_move:
            if self.move_connected:
                if self.pressed("super") and "super_art" in self.active_move.cancel_into:
                    if self._start_attack("super_art", stage_vfx):
                        return
                if self.pressed("special") and "special_1" in self.active_move.cancel_into:
                    if self._start_attack("special_1", stage_vfx):
                        return
                if self.pressed("launcher") and "attack_launcher" in self.active_move.cancel_into:
                    if self._start_attack("attack_launcher", stage_vfx):
                        return
                if self.pressed("heavy") and "attack_heavy" in self.active_move.cancel_into:
                    if self._start_attack("attack_heavy", stage_vfx):
                        return
                if self.pressed("up") and "jump" in self.active_move.cancel_into and self.is_grounded:
                    # Jump-cancel out of launcher for DMC3 air rave!!
                    self.vy = self.cfg["jump_vy"]
                    self.vx = self.facing * 220.0
                    self.set_state("jump")
                    return
            if self.is_anim_finished():
                self.set_state("idle" if self.is_grounded else "jump")
            return

        # 2. Dash / Backstep completion
        if self.state in ("dash_fwd", "backstep"):
            if self.is_anim_finished():
                self.vx *= 0.4
                self.set_state("idle")
            return

        # 3. Airborne Attack
        if not self.is_grounded:
            if self.pressed("light") or self.pressed("heavy") or self.pressed("special"):
                self._start_attack("attack_air", stage_vfx)
            return

        # 4. Grounded Attacks & Specials
        if self.pressed("super") and self.tension >= 50.0:
            if self._start_attack("super_art", stage_vfx):
                return
        if self.pressed("special"):
            self._start_attack("special_1", stage_vfx)
            return
        if self.pressed("launcher") or (down_held and self.pressed("heavy")):
            self._start_attack("attack_launcher", stage_vfx)
            return
        if self.pressed("heavy"):
            self._start_attack("attack_heavy", stage_vfx)
            return
        if self.pressed("light"):
            self._start_attack("attack_light", stage_vfx)
            return

        # 5. Dash / Backstep
        if self.pressed("dash"):
            if back_held:
                self.set_state("backstep", force=True)
                self.vx = -self.facing * 540.0
                self.vy = -300.0
                self.invuln_timer = 0.16
                self.assets.audio.play_sfx("dash_whoosh")
                return
            else:
                self.set_state("dash_fwd", force=True)
                self.vx = self.facing * self.cfg["dash_speed"]
                self.assets.audio.play_sfx("dash_whoosh")
                return

        # 6. Jump
        if self.pressed("up"):
            self.vy = self.cfg["jump_vy"]
            self.vx = (self.facing * 265.0) if fwd_held else ((-self.facing * 225.0) if back_held else 0.0)
            self.set_state("jump", force=True)
            return

        # 7. Crouch / Walk / Idle
        if down_held:
            self.set_state("crouch")
        elif fwd_held:
            self.set_state("walk_fwd")
        elif back_held:
            self.set_state("walk_back")
        else:
            self.set_state("idle")

    def receive_hit(self, attacker: "Fighter", move: MoveData, stage_vfx) -> Tuple[bool, float]:
        """
        Resolve hit vs Sacred Mandala Guard!
        Returns (was_clean_hit, hitstop_seconds).
        """
        if self.invuln_timer > 0.0 or self.hp <= 0:
            return False, 0.0

        holding_back = (self.facing > 0 and self.inp.get("left")) or (self.facing < 0 and self.inp.get("right"))
        can_guard = self.is_grounded and not self.is_attacking and self.state not in ("hitstun", "knockdown", "dash_fwd")

        hx = 0.5 * (self.x + attacker.x) + (self.x - attacker.x) * 0.25
        hy = self.y - 135

        if holding_back and can_guard:
            # GUARDED! Spawn golden-indigo Taoist/Buddhist Mandala Shield!
            dmg = max(1, move.chip_damage // max(1, move.multi_hit))
            self.hp = max(1, self.hp - dmg)  # Chip doesn't kill cleanly except super
            if move.is_super:
                self.hp = max(0, self.hp - dmg)
            self.tension = min(MAX_TENSION, self.tension + 7.5)
            attacker.tension = min(MAX_TENSION, attacker.tension + move.tension_gain * 0.45)
            self.set_state("guard", force=True)
            self.stun_timer = move.blockstun
            self.vx = attacker.facing * (move.pushback * 0.72)
            self.assets.audio.play_sfx("guard_clang")
            stage_vfx.spawn_vfx("guard_mandala", hx, hy, self.facing, scale=1.05)
            stage_vfx.trigger_shake(4.0, 0.08)
            return False, move.hitstop * 0.65

        # CLEAN HIT! Apply combo damage scaling (authentic fighting-game proration!)
        attacker.combo_count += 1
        attacker.combo_display_timer = 1.65
        proration = max(0.35, 1.0 - 0.09 * (attacker.combo_count - 1))
        per_hit_dmg = int(round((move.damage / max(1, move.multi_hit)) * proration))
        self.hp = max(0, self.hp - per_hit_dmg)
        attacker.combo_damage += per_hit_dmg
        attacker.tension = min(MAX_TENSION, attacker.tension + move.tension_gain / max(1, move.multi_hit))
        self.tension = min(MAX_TENSION, self.tension + 6.0)

        self.hit_flash_timer = 0.14
        self.vx = attacker.facing * move.pushback
        if move.launch_vy < 0.0:
            self.vy = move.launch_vy
            if self.y >= GROUND_Y - 1:
                self.y -= 4.0

        if self.hp <= 0 or move.knockdown:
            self.set_state("knockdown", force=True)
            if self.hp <= 0:
                self.vy = min(self.vy, -420.0)
                self.vx = attacker.facing * 390.0
                self.assets.audio.play_sfx("ko_gong")
                stage_vfx.trigger_shake(14.0, 0.35)
        else:
            self.set_state("hitstun", force=True)
            self.stun_timer = move.hitstun

        self.assets.audio.play_sfx(move.sfx_hit)
        spark_sc = 1.45 if move.is_super else (1.15 if move.damage >= 100 else 0.90)
        stage_vfx.spawn_vfx(move.vfx_hit, hx, hy, attacker.facing, scale=spark_sc)
        stage_vfx.trigger_shake(11.0 if move.is_super else (7.5 if move.damage >= 100 else 4.5), move.hitstop + 0.06)
        return True, move.hitstop

    def draw(self, screen: pygame.Surface, cam_x: int, cam_y: int):
        frames = self.char_assets.frames[self.dir_key()][self.state]
        idx = self.get_current_frame_index()
        surf = frames[idx]
        # True 3D asymmetric sprite blitted directly (NEVER horizontally flipped!)
        dx = int(self.x - self.char_assets.anchor_x) - cam_x
        dy = int(self.y - self.char_assets.anchor_y) + cam_y
        screen.blit(surf, (dx, dy))

        # Clean alpha-masked impact tint (preserves transparency, zero bounding-box square!)
        if self.hit_flash_timer > 0.0:
            flash = surf.copy()
            flash.fill((255, 120, 120, 255), special_flags=pygame.BLEND_RGBA_MULT)
            flash.set_alpha(150)
            screen.blit(flash, (dx, dy))
