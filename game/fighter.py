"""
Immortal Blades Tournament — Fighter Combat State Machine, True Asymmetric Sprite Animator,
Non-Gliding Foot-Pinned Locomotion, Just Guard (Perfect Parry), Counter-Hit, Super Armor,
Guard Crush, Projectile Casting, Combo Cancel System, and Archetype-Aware Fighting AI.
"""
import math
import random
from typing import Dict, Optional, Tuple
import pygame

from .constants import (
    GRAVITY, GROUND_Y, LEFT_BOUND, RIGHT_BOUND, MAX_GUARD, MAX_TENSION, ROSTER, MoveData, K,
    COL_GOLD_BRIGHT, COL_CRIMSON, COL_FROST, COL_VIOLET,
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
        self.display_hp = float(self.max_hp)
        self.guard_hp = float(MAX_GUARD)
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
        self.armor_flash_timer = 0.0
        self.venom_timer = 0.0
        self.venom_tick_acc = 0.0
        self.blink_used_for_move = False
        self.afterimages = []  # list of (surf, x, y, ox, oy, alpha, tint)
        self._afterimage_acc = 0.0
        self.guard_hold_time = 9.0  # time since started holding back (for Just Guard!)

        # Active move tracking
        self.active_move: Optional[MoveData] = None
        self.move_hits_done = 0
        self.move_connected = False
        self.vfx_spawned_for_move = False
        self.projectiles_spawned = 0
        self.armor_left = 0
        self.combo_count = 0
        self.combo_display_timer = 0.0
        self.combo_damage = 0
        self.last_move_name = ""
        self.super_freeze_triggered = False

        # Input state
        self.inp: Dict[str, bool] = {}
        self.prev_inp: Dict[str, bool] = {}
        self.ai_timer = 0.0
        self.ai_plan = "approach"
        self.ai_rng = random.Random(2026 + slot * 97 + sum(ord(c) for c in char_id))

    def reset_for_round(self, start_x: float, facing: int):
        self.hp = self.max_hp
        self.display_hp = float(self.max_hp)
        self.guard_hp = float(MAX_GUARD)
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
        self.armor_flash_timer = 0.0
        self.venom_timer = 0.0
        self.venom_tick_acc = 0.0
        self.blink_used_for_move = False
        self.afterimages = []  # list of (surf, x, y, ox, oy, alpha, tint)
        self._afterimage_acc = 0.0
        self.guard_hold_time = 9.0
        self.active_move = None
        self.move_hits_done = 0
        self.move_connected = False
        self.projectiles_spawned = 0
        self.armor_left = 0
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
        self.projectiles_spawned = 0
        self.super_freeze_triggered = False
        self.blink_used_for_move = False
        self.active_move = self.cfg["moves"].get(new_state, None)
        self.armor_left = self.active_move.armor_hits if self.active_move else 0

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
        h = int((148 if self.state == "crouch" else (70 if self.state == "knockdown" else 224)) * K)
        w = int(78 * K)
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
        if self.active_move.multi_hit > 1 and self.move_hits_done > 0:
            span = max(1, s1 - s0 + 1)
            next_needed = s0 + int((self.move_hits_done / self.active_move.multi_hit) * span)
            if f_idx < next_needed:
                return None

        ox, oy, hw, hh = self.active_move.hitbox
        hx = int(self.x + ox) if self.facing >= 0 else int(self.x - ox - hw)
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
            stage_vfx.spawn_vfx("super_aura", self.x, self.y - 130 * K, self.facing, scale=1.35)
        return True

    def compute_ai_inputs(self, opponent: "Fighter", dt: float) -> Dict[str, bool]:
        """Archetype-aware fighting AI: zoners throw talismans, bruisers trade with armor, assassins/rushdown blitz!"""
        inp = {k: False for k in ("left", "right", "up", "down", "dash", "light", "heavy", "launcher", "special", "super", "burst")}
        if self.state == "hitstun" and self.tension >= 50.0 and self.hp < 520 and self.ai_rng.random() < 0.025:
            inp["burst"] = True
        dist = abs(opponent.x - self.x)
        to_opp = "right" if opponent.x > self.x else "left"
        away_opp = "left" if opponent.x > self.x else "right"
        style = self.cfg.get("ai_style", "midrange")

        self.ai_timer -= dt
        if self.ai_timer <= 0.0:
            self.ai_timer = self.ai_rng.uniform(0.12, 0.30)
            roll = self.ai_rng.random()
            if opponent.is_attacking and dist < 245 * K:
                if style == "bruiser" and roll < 0.34:
                    self.ai_plan = "armor_trade"
                else:
                    self.ai_plan = "block" if roll < 0.56 else ("backstep" if roll < 0.78 else "counter")
            elif dist > 290 * K:
                if style == "zoner" and roll < 0.58:
                    self.ai_plan = "zone_cast"
                elif style in ("rushdown", "assassin") and roll < 0.68:
                    self.ai_plan = "dash_in"
                else:
                    self.ai_plan = "dash_in" if roll < 0.45 else ("approach" if roll < 0.85 else "jump_in")
            elif dist > 165 * K:
                if style == "zoner" and roll < 0.42:
                    self.ai_plan = "zone_cast"
                elif style in ("rushdown", "assassin") and roll < 0.48:
                    self.ai_plan = "dash_in"
                else:
                    self.ai_plan = "poke" if roll < 0.55 else ("approach" if roll < 0.80 else "special")
            else:
                self.ai_plan = "pressure" if roll < 0.62 else ("launcher" if roll < 0.82 else "block")

        # Smart chain-combo cancel on hit!
        if self.is_attacking and self.move_connected and self.active_move:
            if self.tension >= 50.0 and "super_art" in self.active_move.cancel_into and self.ai_rng.random() < 0.40:
                inp["super"] = True
                return inp
            if "attack_heavy" in self.active_move.cancel_into and self.ai_rng.random() < 0.66:
                inp["heavy"] = True
                return inp
            if "special_1" in self.active_move.cancel_into and self.ai_rng.random() < 0.50:
                inp["special"] = True
                return inp
            if "attack_launcher" in self.active_move.cancel_into and self.ai_rng.random() < 0.35:
                inp["launcher"] = True
                return inp

        if not self.is_grounded and dist < 195 * K and self.vy > -180 and self.ai_rng.random() < 0.16:
            inp["light"] = True
            return inp

        if self.ai_plan == "block":
            inp[away_opp] = True
            if self.ai_rng.random() < 0.25:
                inp["down"] = True
        elif self.ai_plan == "armor_trade":
            inp["heavy" if self.ai_rng.random() < 0.65 else "special"] = True
            self.ai_plan = "pressure"
        elif self.ai_plan == "zone_cast":
            if self.tension >= 50.0 and self.ai_rng.random() < 0.26:
                inp["super"] = True
            else:
                inp["special"] = True
            self.ai_plan = "backstep" if dist < 240 * K else "block"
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
            if dist < 235 * K:
                if self.tension >= 50.0 and opponent.hp < 440 and self.ai_rng.random() < 0.28:
                    inp["super"] = True
                elif self.ai_rng.random() < 0.52:
                    inp["light"] = True
                else:
                    inp["heavy"] = True
            else:
                inp[to_opp] = True
        elif self.ai_plan == "special":
            if dist < 255 * K:
                inp["special"] = True
                self.ai_plan = "block"
            else:
                inp[to_opp] = True
        elif self.ai_plan == "launcher":
            if dist < 190 * K:
                inp["launcher"] = True
                self.ai_plan = "jump_in"
            else:
                inp[to_opp] = True
        elif self.ai_plan == "counter":
            if self.tension >= 50.0 and self.ai_rng.random() < 0.42:
                inp["super"] = True
            elif dist < 195 * K:
                inp["light"] = True
            else:
                inp[away_opp] = True
        elif self.ai_plan == "pressure":
            if dist < 185 * K:
                r = self.ai_rng.random()
                if r < 0.44:
                    inp["light"] = True
                elif r < 0.76:
                    inp["heavy"] = True
                elif r < 0.91:
                    inp["special"] = True
                else:
                    inp["launcher"] = True
            else:
                inp[to_opp] = True
        return inp

    def update(self, dt: float, opponent: "Fighter", inp: Dict[str, bool], stage_vfx, can_act: bool = True):
        self.prev_inp = dict(self.inp)
        self.inp = inp

        # Track Just Guard tap timing (pressing back right before impact -> Perfect Parry!)
        holding_back_now = (self.facing > 0 and inp.get("left")) or (self.facing < 0 and inp.get("right"))
        held_back_prev = (self.facing > 0 and self.prev_inp.get("left")) or (self.facing < 0 and self.prev_inp.get("right"))
        if holding_back_now:
            if not held_back_prev:
                self.guard_hold_time = 0.0
            else:
                self.guard_hold_time += dt
        else:
            self.guard_hold_time = 9.0

        # Smooth red trailing damage gauge & slow Guard Gauge recovery
        if self.display_hp > self.hp:
            self.display_hp = max(float(self.hp), self.display_hp - 260.0 * dt)
        else:
            self.display_hp = float(self.hp)
        if self.state not in ("guard", "hitstun") and self.guard_hp < MAX_GUARD:
            self.guard_hp = min(MAX_GUARD, self.guard_hp + 13.5 * dt)

        if self.invuln_timer > 0.0:
            self.invuln_timer = max(0.0, self.invuln_timer - dt)
        if self.hit_flash_timer > 0.0:
            self.hit_flash_timer = max(0.0, self.hit_flash_timer - dt)
        if self.armor_flash_timer > 0.0:
            self.armor_flash_timer = max(0.0, self.armor_flash_timer - dt)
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

        # Passive Tension regen while advancing
        if self.state in ("walk_fwd", "dash_fwd"):
            self.tension = min(MAX_TENSION, self.tension + 5.5 * dt)

        # Venom Mark non-lethal emerald DoT tick (Kwon Yoo-jin signature mechanic!)
        if self.venom_timer > 0.0 and self.hp > 1:
            self.venom_timer = max(0.0, self.venom_timer - dt)
            self.venom_tick_acc += dt
            if self.venom_tick_acc >= 0.35:
                self.venom_tick_acc -= 0.35
                self.hp = max(1, self.hp - 5)

        # Fade & record arcade Afterimage Ghost Trails during dashes, supers, and blink cross-ups!
        if self.afterimages:
            self.afterimages = [(s, ax, ay, ox, oy, al - 460.0 * dt, tn) for (s, ax, ay, ox, oy, al, tn) in self.afterimages if al - 460.0 * dt > 12.0]
        record_ghost = (
            self.state in ("dash_fwd", "backstep", "super_art")
            or (self.is_attacking and self.active_move is not None and self.active_move.blink_dash)
        )
        if record_ghost:
            self._afterimage_acc += dt
            if self._afterimage_acc >= 0.038:
                self._afterimage_acc = 0.0
                _fr_l = self.char_assets.frames[self.dir_key()][self.state]
                _fr = _fr_l[cur_frame % len(_fr_l)]
                self.afterimages.append((_fr.surf, self.x, self.y, _fr.ox, _fr.oy, 155.0, self.cfg["theme_color"]))
                if len(self.afterimages) > 6:
                    self.afterimages.pop(0)

        # BLADE SURGE / SOUL BURST (press B/O or Light+Heavy with Tension >= 50% — breaks hitstun/guard OR cancels recovery!)
        burst_req = self.pressed("burst") or (self.pressed("light") and self.pressed("heavy"))
        if can_act and burst_req and self.tension >= 50.0 and self.hp > 0 and self.state not in ("knockdown", "victory", "super_art"):
            self.tension = max(0.0, self.tension - 50.0)
            self.invuln_timer = 0.28
            self.stun_timer = 0.0
            self.set_state("idle", force=True)
            self.assets.audio.play_sfx("bell_toll", 0.95)
            stage_vfx.spawn_vfx("blade_surge", self.x, self.y - 120 * K, self.facing, scale=1.45)
            stage_vfx.trigger_flash((255, 232, 148), 0.36)
            stage_vfx.trigger_shake(10.0, 0.22)
            stage_vfx.push_callout(self.slot, "BLADE SURGE!", COL_GOLD_BRIGHT)
            if abs(opponent.x - self.x) < 280 * K and opponent.invuln_timer <= 0.0:
                push_dir = 1 if opponent.x >= self.x else -1
                opponent.vx = push_dir * 620.0 * K
                opponent.vy = -340.0 * K
                opponent.set_state("hitstun", force=True)
                opponent.stun_timer = 0.52

        # Cross-Up Blink Phase (Kwon Yoo-jin's Venom Blink Cross-Slash phases cleanly behind close opponent!)
        if self.is_attacking and self.active_move and self.active_move.blink_dash and not self.blink_used_for_move:
            s0, _ = self.active_move.startup_frames
            if cur_frame >= max(2, s0 - 1):
                self.blink_used_for_move = True
                dist_x = abs(opponent.x - self.x)
                if dist_x < 290 * K:
                    _fr_l = self.char_assets.frames[self.dir_key()][self.state]
                    _fr = _fr_l[cur_frame % len(_fr_l)]
                    start_x = self.x
                    target_x = max(float(LEFT_BOUND), min(float(RIGHT_BOUND), opponent.x + self.facing * (118 * K)))
                    for gi in range(3):
                        gx = start_x + (target_x - start_x) * (gi / 3.0)
                        self.afterimages.append((_fr.surf, gx, self.y, _fr.ox, _fr.oy, 175.0 - gi * 25.0, self.cfg["theme_color"]))
                    self.x = target_x
                    self.facing = -1 if opponent.x < self.x else 1
                    stage_vfx.push_callout(self.slot, "CROSS-UP BLINK!", self.cfg["theme_color"])

        # Spawn weapon slash VFX & real moving Projectiles when active frames ignite!
        if self.is_attacking and self.active_move:
            s0, s1 = self.active_move.startup_frames
            if not self.vfx_spawned_for_move and cur_frame >= s0:
                self.vfx_spawned_for_move = True
                ox, oy, hw, hh = self.active_move.hitbox
                vx = self.x + self.facing * (ox + hw * 0.45)
                vy = self.y + oy + hh * 0.45
                sc = 1.38 if self.active_move.is_super else (1.18 if self.state == "special_1" else 0.96)
                stage_vfx.spawn_vfx(self.active_move.vfx_slash, vx, vy, self.facing, scale=sc)
            if self.active_move.projectile_count > 0 and self.projectiles_spawned < self.active_move.projectile_count:
                span = max(1, s1 - s0)
                needed_f = s0 + int((self.projectiles_spawned / max(1, self.active_move.projectile_count)) * span)
                if cur_frame >= needed_f:
                    px = self.x + self.facing * (88 * K)
                    py = self.y - (132 + (self.projectiles_spawned % 2) * 32) * K
                    stage_vfx.spawn_projectile(self, self.active_move, px, py, self.active_move.projectile_speed, self.active_move.projectile_vfx)
                    self.projectiles_spawned += 1

        # Handle Hitstun / Knockdown / Guard Stun recovery
        if self.state == "hitstun":
            self.stun_timer -= dt
            self.vx *= max(0.0, 1.0 - 7.0 * dt)
            if self.stun_timer <= 0.0 and self.is_grounded:
                self.set_state("idle")
        elif self.state == "knockdown":
            self.vx *= max(0.0, 1.0 - 5.0 * dt)
            if self.is_grounded and self.state_timer > 0.98 and self.hp > 0:
                self.invuln_timer = 0.35
                self.set_state("idle")
        elif self.state == "guard":
            self.stun_timer -= dt
            self.vx *= max(0.0, 1.0 - 9.0 * dt)
            if self.stun_timer <= 0.0 and not (holding_back_now and opponent.is_attacking):
                self.set_state("idle")
        elif self.state == "victory":
            self.vx *= max(0.0, 1.0 - 8.0 * dt)
        elif can_act:
            self._handle_combat_actions(dt, opponent, inp, stage_vfx)

        # Non-gliding Foot-Pinned Locomotion for walk_fwd / walk_back (0.0 px foot slide!)
        if self.state in ("walk_fwd", "walk_back") and self.is_grounded:
            rdx_list = self.char_assets.root_dx_map.get(self.dir_key(), {}).get(self.state)
            if rdx_list:
                fps = self.char_assets.fps_map.get(self.state, 16.0)
                self.x += rdx_list[cur_frame % len(rdx_list)] * fps * dt
            else:
                step_sign = self.facing if self.state == "walk_fwd" else -self.facing
                self.x += step_sign * self.cfg["walk_speed"] * dt
        else:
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

        # 1. Combo Cancel Window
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
                    self.vy = self.cfg["jump_vy"]
                    self.vx = self.facing * 220.0 * K
                    self.set_state("jump")
                    return
            if self.is_anim_finished():
                self.set_state("idle" if self.is_grounded else "jump")
            return

        if self.state in ("dash_fwd", "backstep"):
            if self.is_anim_finished():
                self.vx *= 0.4
                self.set_state("idle")
            return

        if not self.is_grounded:
            if self.pressed("light") or self.pressed("heavy") or self.pressed("special"):
                self._start_attack("attack_air", stage_vfx)
            return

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

        if self.pressed("dash"):
            if back_held:
                self.set_state("backstep", force=True)
                self.vx = -self.facing * 540.0 * K
                self.vy = -300.0 * K
                self.invuln_timer = 0.16
                self.assets.audio.play_sfx("dash_whoosh")
                return
            else:
                self.set_state("dash_fwd", force=True)
                self.vx = self.facing * self.cfg["dash_speed"]
                self.assets.audio.play_sfx("dash_whoosh")
                return

        if self.pressed("up"):
            self.vy = self.cfg["jump_vy"]
            self.vx = (self.facing * 265.0 * K) if fwd_held else ((-self.facing * 225.0 * K) if back_held else 0.0)
            self.set_state("jump", force=True)
            return

        if down_held:
            self.set_state("crouch")
        elif fwd_held:
            self.set_state("walk_fwd")
        elif back_held:
            self.set_state("walk_back")
        else:
            self.set_state("idle")

    def receive_hit(self, attacker: "Fighter", move: MoveData, stage_vfx, hit_pos: Optional[Tuple[float, float]] = None) -> Tuple[bool, float]:
        """
        Resolve hit vs Just Guard (Perfect Parry), Sacred Mandala Guard, Guard Crush, Super Armor & Counter-Hit!
        Returns (was_clean_hit, hitstop_seconds).
        """
        if self.invuln_timer > 0.0 or self.hp <= 0:
            return False, 0.0

        holding_back = (self.facing > 0 and self.inp.get("left")) or (self.facing < 0 and self.inp.get("right"))
        can_guard = self.is_grounded and not self.is_attacking and self.state not in ("hitstun", "knockdown", "dash_fwd")

        if hit_pos is not None:
            hx, hy = hit_pos
        else:
            hx = 0.5 * (self.x + attacker.x) + (self.x - attacker.x) * 0.25
            hy = self.y - 135 * K

        # 1. GUARD / JUST GUARD / GUARD CRUSH
        if holding_back and can_guard:
            # JUST GUARD (Perfect Parry): pressed back within 0.16s of impact!
            if self.guard_hold_time <= 0.16:
                self.tension = min(MAX_TENSION, self.tension + 14.0)
                self.guard_hp = min(MAX_GUARD, self.guard_hp + 12.0)
                self.set_state("guard", force=True)
                self.stun_timer = move.blockstun * 0.35
                self.vx = attacker.facing * (move.pushback * 0.35)
                self.assets.audio.play_sfx("bell_toll", 0.85)
                stage_vfx.spawn_vfx("just_parry", hx, hy, self.facing, scale=1.18)
                stage_vfx.trigger_flash((255, 224, 128), 0.26)
                stage_vfx.trigger_shake(5.0, 0.09)
                stage_vfx.push_callout(self.slot, "JUST GUARD!", COL_GOLD_BRIGHT)
                return False, move.hitstop * 1.10

            # Standard Sacred Mandala Guard — drains Guard Gauge!
            g_loss = move.guard_dmg / max(1, move.multi_hit)
            self.guard_hp = max(0.0, self.guard_hp - g_loss)
            dmg = max(1, move.chip_damage // max(1, move.multi_hit))
            if move.is_super:
                self.hp = max(0, self.hp - dmg)
            else:
                self.hp = max(1, self.hp - dmg)
            self.tension = min(MAX_TENSION, self.tension + 7.5)
            attacker.tension = min(MAX_TENSION, attacker.tension + move.tension_gain * 0.45)

            if self.guard_hp <= 0.0:
                # GUARD CRUSH! Shatter defense -> wide-open dizzy stagger!
                self.guard_hp = 60.0
                self.set_state("hitstun", force=True)
                self.stun_timer = 0.82
                self.vx = attacker.facing * (move.pushback * 0.95)
                self.assets.audio.play_sfx("hit_slash_heavy")
                stage_vfx.spawn_vfx("bell_shockwave", hx, hy, attacker.facing, scale=1.15)
                stage_vfx.trigger_flash((255, 76, 84), 0.34)
                stage_vfx.trigger_shake(10.0, 0.22)
                stage_vfx.push_callout(attacker.slot, "GUARD CRUSH!", COL_CRIMSON)
                return True, move.hitstop * 1.35

            self.set_state("guard", force=True)
            self.stun_timer = move.blockstun
            self.vx = attacker.facing * (move.pushback * 0.72)
            self.assets.audio.play_sfx("guard_clang")
            stage_vfx.spawn_vfx("guard_mandala", hx, hy, self.facing, scale=1.05)
            stage_vfx.trigger_shake(4.0, 0.08)
            return False, move.hitstop * 0.65

        # 2. SUPER ARMOR vs ARMOR PIERCE CHECK (Seo Ji-yeon's Crescent Halberd shatters Super Armor!)
        if self.is_attacking and self.armor_left > 0 and not move.is_super:
            if move.pierce_armor:
                self.armor_left = 0
                stage_vfx.push_callout(attacker.slot, "ARMOR BREAK!", (140, 212, 255))
                stage_vfx.trigger_flash((160, 218, 255), 0.30)
            else:
                self.armor_left -= 1
                arm_dmg = max(1, int((move.damage / max(1, move.multi_hit)) * 0.45))
                self.hp = max(1, self.hp - arm_dmg)
                self.armor_flash_timer = 0.18
                self.assets.audio.play_sfx("guard_clang")
                stage_vfx.spawn_vfx(move.vfx_hit, hx, hy, attacker.facing, scale=0.95)
                stage_vfx.trigger_shake(5.0, 0.09)
                stage_vfx.push_callout(self.slot, "SUPER ARMOR!", COL_GOLD_BRIGHT)
                return False, move.hitstop * 0.80

        # 3. COUNTER-HIT CHECK (struck during startup/active/recovery of an attack!)
        is_counter = self.is_attacking
        if is_counter:
            stage_vfx.push_callout(attacker.slot, "COUNTER HIT!", COL_CRIMSON)
            stage_vfx.trigger_flash((255, 92, 68), 0.28)

        # 4. CLEAN HIT WITH COMBO PRORATION
        attacker.combo_count += 1
        attacker.combo_display_timer = 1.70
        proration = max(0.35, 1.0 - 0.09 * (attacker.combo_count - 1))
        counter_mul = 1.22 if is_counter else 1.0
        per_hit_dmg = int(round((move.damage / max(1, move.multi_hit)) * proration * counter_mul))
        self.hp = max(0, self.hp - per_hit_dmg)
        attacker.combo_damage += per_hit_dmg
        attacker.tension = min(MAX_TENSION, attacker.tension + move.tension_gain / max(1, move.multi_hit))
        self.tension = min(MAX_TENSION, self.tension + 6.5)

        self.hit_flash_timer = 0.15
        self.vx = attacker.facing * move.pushback * (1.12 if is_counter else 1.0)
        if move.launch_vy < 0.0:
            self.vy = move.launch_vy * (1.06 if is_counter else 1.0)
            if self.y >= GROUND_Y - 1:
                self.y -= 4.0

        if self.hp <= 0 or move.knockdown:
            self.set_state("knockdown", force=True)
            if self.hp <= 0:
                self.vy = -480.0 * K
                self.vx = attacker.facing * 420.0 * K
                self.assets.audio.play_sfx("ko_gong")
                stage_vfx.trigger_flash((255, 224, 185), 0.45)
                stage_vfx.trigger_shake(14.0, 0.35)
            else:
                self.assets.audio.play_sfx(move.sfx_hit)
                stage_vfx.trigger_shake(8.5, 0.16)
        else:
            self.set_state("hitstun", force=True)
            hs_decay = max(0.58, 1.0 - max(0, attacker.combo_count - 4) * 0.07)
            self.stun_timer = move.hitstun * (1.18 if is_counter else 1.0) * hs_decay
            self.assets.audio.play_sfx(move.sfx_hit)
            stage_vfx.trigger_shake(6.5 if is_counter else 5.0, 0.11)

        if move.venom_sec > 0.0 and self.hp > 0:
            self.venom_timer = max(self.venom_timer, move.venom_sec)
            stage_vfx.push_callout(attacker.slot, "VENOM MARK!", (132, 248, 62))
        sp_scale = 1.32 if (move.is_super or is_counter) else (1.15 if move.damage >= 100 else 0.92)
        stage_vfx.spawn_vfx(move.vfx_hit, hx, hy, attacker.facing, scale=sp_scale)
        return True, move.hitstop + (0.045 if is_counter else 0.0)

    def draw(self, screen: pygame.Surface, cam_x: int, cam_y: int):
        # 1. Arcade Afterimage Ghost Trails behind dashes, supers & blink cross-ups!
        for (gs, gx, gy, gox, goy, gal, gcol) in self.afterimages:
            g_copy = gs.copy()
            g_copy.fill((gcol[0] // 2, gcol[1] // 2, gcol[2] // 2, 255), special_flags=pygame.BLEND_RGBA_MULT)
            g_copy.set_alpha(max(0, min(180, int(gal))))
            screen.blit(g_copy, (int(gx - cam_x + gox), int(gy + cam_y + goy)))

        f_idx = self.get_current_frame_index()
        frames = self.char_assets.frames[self.dir_key()][self.state]
        fr = frames[f_idx % len(frames)]
        surf = fr.surf
        if self.hit_flash_timer > 0.0:
            surf = surf.copy()
            surf.fill((86, 26, 26, 0), special_flags=pygame.BLEND_RGBA_ADD)
        elif self.armor_flash_timer > 0.0:
            surf = surf.copy()
            surf.fill((58, 42, 12, 0), special_flags=pygame.BLEND_RGBA_ADD)
        elif self.is_attacking and self.armor_left > 0:
            surf = surf.copy()
            surf.fill((22, 16, 4, 0), special_flags=pygame.BLEND_RGBA_ADD)
        elif self.venom_timer > 0.0:
            surf = surf.copy()
            surf.fill((14, 42, 10, 0), special_flags=pygame.BLEND_RGBA_ADD)
        screen.blit(surf, (int(self.x - cam_x + fr.ox), int(self.y + cam_y + fr.oy)))
