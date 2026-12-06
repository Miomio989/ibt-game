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
        meta = assets.stage_meta
        self._rng_range = STAGE_W - SCREEN_W
        # Pre-scale animated sheets once (god-rays are stored half-res)
        self._godrays = []
        gl = [L for L in assets.stage_layers if L.get("id") == "godrays"][0]
        self._godray_cfg = gl
        for fr in assets.stage_anims["godrays"]:
            sc = gl.get("scale", 2.4)
            self._godrays.append(pygame.transform.smoothscale(fr, (int(fr.get_width() * sc), int(fr.get_height() * sc))))
        self._flame_cache = {}
        for bz in meta["braziers"]:
            sc = round(float(bz["scale"]), 2)
            if sc not in self._flame_cache:
                self._flame_cache[sc] = [pygame.transform.smoothscale(fr, (int(fr.get_width() * sc), int(fr.get_height() * sc)))
                                         for fr in assets.stage_anims["flames"]]
        # drifting embers / lotus petals: simple deterministic particle field (cheap on low-end GPUs)
        import random
        r = random.Random(7)
        self._embers = [(r.uniform(0, SCREEN_W), r.uniform(0, SCREEN_H), r.uniform(8, 26), r.uniform(0, 6.28), r.uniform(1.2, 3.2),
                         r.choice(((255, 168, 70), (255, 110, 70), (230, 60, 80)))) for _ in range(46)]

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
                screen.blit(L["surf"], (int(-raw_cam * par) - (cx - int(raw_cam)) * 0, int(L.get("y", 0)) + cy))
            elif L.get("id") == "godrays":
                g = self._godrays[int(self.time * self.assets.stage_meta["animated"]["godrays"]["fps"]) % len(self._godrays)]
                g.set_alpha(int(255 * L.get("alpha", 0.55)))
                x0 = int((self._rng_range / 2 - raw_cam) * par + (SCREEN_W - g.get_width()) / 2)
                screen.blit(g, (x0, int(L.get("y", 0)) + cy), special_flags=pygame.BLEND_RGB_ADD if False else 0)
            if L.get("id") == "row":
                self._draw_flames(screen, raw_cam, cy)
            if L.get("id") == "mid":
                pass
        if self.super_dim > 0.01:
            veil = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
            veil.fill((8, 4, 14, int(175 * min(1.0, self.super_dim))))
            screen.blit(veil, (0, 0))

    def _draw_flames(self, screen, raw_cam, cy):
        fps = self.assets.stage_meta["animated"]["flames"]["fps"]
        for bi, bz in enumerate(self.assets.stage_meta["braziers"]):
            sc = round(float(bz["scale"]), 2)
            fl = self._flame_cache[sc]
            fs = fl[(int(self.time * fps) + bi * 3) % len(fl)]
            w_layer = SCREEN_W + self._rng_range * bz["layer_parallax"] + 2
            x = int(bz["x"] * w_layer - raw_cam * bz["layer_parallax"]) - fs.get_width() // 2
            if -fs.get_width() < x < SCREEN_W:
                screen.blit(fs, (x, int(bz["y"]) - fs.get_height() + 6 + cy))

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

        # drifting incense embers & crimson lotus petals
        t = self.time
        for (ex, ey, spd, ph, sz, col) in self._embers:
            x = (ex + math.sin(t * 0.7 + ph) * 28 - self.cam_x * 0.9) % (SCREEN_W + 40) - 20
            y = (ey - t * spd) % SCREEN_H
            a = int(90 + 80 * math.sin(t * 2.4 + ph))
            pygame.draw.circle(screen, col, (int(x), int(y) + cy), max(1, int(sz * 0.7)))

        # Foreground parallax frame: moves FASTER than the fighters, passing in front of them
        fgm = self.assets.stage_meta["foreground"]
        screen.blit(self.assets.stage_fg, (int(-self.cam_x * fgm["parallax"]), cy))
