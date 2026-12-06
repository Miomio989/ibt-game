"""
Immortal Blades Tournament — Animated Stage Renderer & Oriental-Gothic MMO VFX Manager.
"""
from dataclasses import dataclass
from typing import List, Tuple
import math
import pygame

from .constants import SCREEN_W, SCREEN_H, STAGE_W, GROUND_Y, K


@dataclass
class ActiveVFX:
    kind: str
    x: float
    y: float
    facing: int
    scale: float = 1.0
    timer: float = 0.0
    fps: float = 26.0
    additive: bool = True
    done: bool = False


class StageAndVFX:
    def __init__(self, assets):
        self.assets = assets
        self.time = 0.0
        self.cam_x = (STAGE_W - SCREEN_W) * 0.5
        self.shake_timer = 0.0
        self.shake_mag = 0.0
        self.super_dim = 0.0  # Darkens stage dramatically during Overdrive Super flash!
        self.vfx_list: List[ActiveVFX] = []
        self._rng_range = STAGE_W - SCREEN_W
        self.sid = None
        self._pfx = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
        self.set_stage()

    def set_stage(self):
        """(Re)build every per-stage cache from assets.stage_meta: overlay sheets, emitters (flames/candles), particles."""
        import random
        meta = self.assets.stage_meta
        self.sid = self.assets.stage_id
        self.cam_x = (STAGE_W - SCREEN_W) * 0.5
        self._overlays = {}
        for L in self.assets.stage_layers:
            if L.get("anim") and L["anim"] in self.assets.stage_anims:
                sc = L.get("scale", 2.4)
                add = bool(L.get("premult")) and L.get("blend") == "add"
                out = []
                for fr in self.assets.stage_anims[L["anim"]]:
                    sf = pygame.transform.smoothscale(fr, (int(fr.get_width() * sc), int(fr.get_height() * sc)))
                    if add:                      # premultiplied light sheet -> additive RGB, intensity baked in
                        if pygame.display.get_surface() is not None:
                            sf = sf.convert()
                        k = int(255 * L.get("alpha", 0.7))
                        sf.fill((k, k, k), special_flags=pygame.BLEND_RGB_MULT)
                    out.append(sf)
                self._overlays[L["id"]] = (out, add)
        emitters = list(meta.get("emitters", []))
        for b in meta.get("braziers", []):   # stage format v1
            emitters.append(dict(anim="flames", layer_parallax=b["layer_parallax"], x=b["x"], y=b["y"], scale=b["scale"], after="row"))
        self._emitters = emitters
        self._flame_cache = {}
        for e in emitters:
            key = (e["anim"], round(float(e["scale"]), 2))
            if key not in self._flame_cache and e["anim"] in self.assets.stage_anims:
                self._flame_cache[key] = [pygame.transform.smoothscale(fr, (max(1, int(fr.get_width() * key[1])), max(1, int(fr.get_height() * key[1]))))
                                          for fr in self.assets.stage_anims[e["anim"]]]
        cfgs = meta.get("particles") or [dict(kind="ember", count=46, colors=[[255, 168, 70], [255, 110, 70], [230, 60, 80]],
                                              speed=[8, 26], size=[1.2, 3.2], sway=28)]
        r = random.Random(7)
        self._parts = []
        for cfg in cfgs:
            for _ in range(int(cfg.get("count", 30))):
                self._parts.append(dict(kind=cfg["kind"], x=r.uniform(0, SCREEN_W), y=r.uniform(0, SCREEN_H),
                                        spd=r.uniform(*cfg.get("speed", [8, 24])), ph=r.uniform(0, 6.28),
                                        sz=r.uniform(*cfg.get("size", [1, 3])), col=tuple(r.choice(cfg["colors"])),
                                        sway=float(cfg.get("sway", 20))))

    def reset_vfx(self):
        self.vfx_list.clear()
        self.shake_timer = 0.0
        self.super_dim = 0.0

    def trigger_shake(self, mag: float, dur: float):
        self.shake_mag = max(self.shake_mag, mag)
        self.shake_timer = max(self.shake_timer, dur)

    def spawn_vfx(self, kind: str, x: float, y: float, facing: int = 1, scale: float = 1.0, additive: bool = True):
        if kind not in self.assets.vfx_frames:
            return
        self.vfx_list.append(ActiveVFX(
            kind=kind, x=x, y=y, facing=facing, scale=scale * K,
            fps=self.assets.vfx_fps[kind], additive=additive,
        ))

    def update(self, dt: float, p1_x: float, p2_x: float):
        self.time += dt
        mid_x = 0.5 * (p1_x + p2_x)
        target_cam = max(0.0, min(float(STAGE_W - SCREEN_W), mid_x - SCREEN_W * 0.5))
        self.cam_x += (target_cam - self.cam_x) * min(1.0, dt * 8.0)

        if self.shake_timer > 0.0:
            self.shake_timer = max(0.0, self.shake_timer - dt)
            if self.shake_timer <= 0.0:
                self.shake_mag = 0.0
        if self.super_dim > 0.0:
            self.super_dim = max(0.0, self.super_dim - dt * 1.4)

        for v in self.vfx_list:
            v.timer += dt
            if int(v.timer * v.fps) >= len(self.assets.vfx_frames[v.kind]):
                v.done = True
        self.vfx_list = [v for v in self.vfx_list if not v.done]

    def get_camera_offset(self) -> Tuple[int, int]:
        import math
        sx, sy = 0, 0
        if self.shake_timer > 0.0 and self.shake_mag > 0.0:
            sx = int(math.sin(self.time * 95.0) * self.shake_mag)
            sy = int(math.cos(self.time * 112.0) * self.shake_mag * 0.65)
        return int(self.cam_x) + sx, sy

    def draw_background(self, screen: pygame.Surface):
        """Layered parallax: every layer scrolls at its own speed (sky slowest -> floor 1:1 with fighters)."""
        cx, cy = self.get_camera_offset()
        raw_cam = self.cam_x
        for L in self.assets.stage_layers:
            par = L["parallax"]
            if L.get("surf") is not None:
                screen.blit(L["surf"], (int(-raw_cam * par), int(L.get("y", 0)) + cy))
            elif L.get("anim") and L["id"] in self._overlays:
                frames, add = self._overlays[L["id"]]
                fps = self.assets.stage_meta["animated"][L["anim"]]["fps"]
                g = frames[int(self.time * fps) % len(frames)]
                x0 = int((self._rng_range / 2 - raw_cam) * par + (SCREEN_W - g.get_width()) / 2)
                if add:
                    screen.blit(g, (x0, int(L.get("y", 0)) + cy), special_flags=pygame.BLEND_RGB_ADD)
                else:
                    g.set_alpha(int(255 * L.get("alpha", 0.55)))
                    screen.blit(g, (x0, int(L.get("y", 0)) + cy))
            self._draw_emitters(screen, raw_cam, cy, L["id"])
        if self.super_dim > 0.01:
            veil = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
            veil.fill((8, 4, 14, int(175 * min(1.0, self.super_dim))))
            screen.blit(veil, (0, 0))

    def _draw_emitters(self, screen, raw_cam, cy, after_id):
        """Animated sprites (brazier flames, candles, green spirit-fire ...) glued to a parallax layer."""
        for bi, e in enumerate(self._emitters):
            if e.get("after", "row") != after_id:
                continue
            fl = self._flame_cache.get((e["anim"], round(float(e["scale"]), 2)))
            if not fl:
                continue
            fps = self.assets.stage_meta["animated"][e["anim"]]["fps"]
            fs = fl[(int(self.time * fps) + bi * 3) % len(fl)]
            w_layer = SCREEN_W + self._rng_range * e["layer_parallax"] + 2
            x = int(e["x"] * w_layer - raw_cam * e["layer_parallax"]) - fs.get_width() // 2
            if -fs.get_width() < x < SCREEN_W:
                screen.blit(fs, (x, int(e["y"]) - fs.get_height() + 6 + cy))

    def _draw_particles(self, screen, cy):
        """Per-stage ambient particles (embers, ash, fireflies, motes, rain, petals) on one alpha layer."""
        t, cam = self.time, self.cam_x
        pfx = self._pfx
        pfx.fill((0, 0, 0, 0))
        for p in self._parts:
            k, col, sz, ph = p["kind"], p["col"], p["sz"], p["ph"]
            if k == "rain":
                x = (p["x"] - cam * 0.9 - t * 18) % (SCREEN_W + 60) - 30
                y = (p["y"] + t * p["spd"]) % (SCREEN_H + 80) - 40
                pygame.draw.line(pfx, (*col, 150), (int(x), int(y)), (int(x - 3), int(y + 10 + p["spd"] * 0.035)), 1)
                continue
            if k in ("ember", "spark"):
                x = (p["x"] + math.sin(t * 0.7 + ph) * p["sway"] - cam * 0.9) % (SCREEN_W + 40) - 20
                y = (p["y"] - t * p["spd"]) % SCREEN_H
                a = int(120 + 100 * math.sin(t * 2.4 + ph))
            elif k in ("ash", "petal"):
                x = (p["x"] + math.sin(t * 0.6 + ph) * p["sway"] - cam * 0.9) % (SCREEN_W + 40) - 20
                y = (p["y"] + t * p["spd"]) % SCREEN_H
                a = 170
            else:  # firefly / mote: slow wandering glow
                x = (p["x"] + math.sin(t * 0.5 + ph) * p["sway"] * 1.6 + math.cos(t * 0.23 + ph * 2) * p["sway"] - cam * 0.6) % (SCREEN_W + 40) - 20
                y = (p["y"] + math.cos(t * 0.41 + ph) * p["sway"] * 0.8 - t * p["spd"] * 0.15) % SCREEN_H
                a = int(70 + 170 * (0.5 + 0.5 * math.sin(t * 1.7 + ph * 3))) if k == "firefly" else int(110 + 70 * math.sin(t * 1.1 + ph))
            r_ = max(1, int(sz * 0.8))
            pygame.draw.circle(pfx, (*col, int(a * 0.28)), (int(x), int(y) + cy), r_ * 3)
            pygame.draw.circle(pfx, (*col, max(0, min(255, a))), (int(x), int(y) + cy), r_)
        screen.blit(pfx, (0, 0))

    def draw_fighter_shadows(self, screen: pygame.Surface, fighters):
        cx, cy = self.get_camera_offset()
        for f in fighters:
            height_above = max(0.0, GROUND_Y - f.y)
            sc = max(0.35, 1.0 - height_above / (420.0 * K))
            rw = int(126 * K * sc)
            rh = int(24 * K * sc)
            sh = pygame.Surface((rw, rh), pygame.SRCALPHA)
            pygame.draw.ellipse(sh, (8, 5, 12, int(145 * sc)), (0, 0, rw, rh))
            screen.blit(sh, (int(f.x - rw * 0.5) - cx, int(GROUND_Y - rh * 0.45) + cy))

    def draw_vfx_and_foreground(self, screen: pygame.Surface):
        cx, cy = self.get_camera_offset()

        # Active Oriental-Gothic MMO Combat VFX!
        for v in self.vfx_list:
            frames = self.assets.vfx_frames[v.kind]
            idx = min(len(frames) - 1, int(v.timer * v.fps))
            surf = frames[idx]
            if v.facing < 0:
                surf = pygame.transform.flip(surf, True, False)
            if abs(v.scale - 1.0) > 0.04:
                surf = pygame.transform.smoothscale(
                    surf, (int(surf.get_width() * v.scale), int(surf.get_height() * v.scale))
                )
            dx = int(v.x - surf.get_width() * 0.5) - cx
            dy = int(v.y - surf.get_height() * 0.5) + cy
            # Standard RGBA alpha composite preserves true calligraphic silhouette with zero bounding-box artifacts!
            screen.blit(surf, (dx, dy))

        self._draw_particles(screen, cy)

        # Foreground parallax frame: moves FASTER than the fighters, passing in front of them
        fgm = self.assets.stage_meta["foreground"]
        if self.assets.stage_fg is not None:
            screen.blit(self.assets.stage_fg, (int(-self.cam_x * fgm["parallax"]), cy))
