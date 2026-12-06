"""
Immortal Blades Tournament — Animated Stage Renderer & Oriental-Gothic MMO VFX Manager.
"""
from dataclasses import dataclass
from typing import List, Tuple
import pygame

from .constants import SCREEN_W, SCREEN_H, STAGE_W, GROUND_Y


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

        # Pre-scale godrays & brazier surfaces for low-end GPU efficiency
        self._godray_scaled = []
        g_info = self.assets.stage_meta["animated_layers"]["godrays"]
        g_sc = float(g_info.get("scale", 2.3))
        for fr in self.assets.stage_anims["godrays"]:
            self._godray_scaled.append(
                pygame.transform.smoothscale(fr, (int(fr.get_width() * g_sc), int(fr.get_height() * g_sc)))
            )

        self._brazier_cache = {}
        for bz in self.assets.stage_meta["braziers"]:
            sc = round(float(bz["scale"]), 2)
            if sc not in self._brazier_cache:
                self._brazier_cache[sc] = [
                    pygame.transform.smoothscale(fr, (int(fr.get_width() * sc), int(fr.get_height() * sc)))
                    for fr in self.assets.stage_anims["braziers"]
                ]

        # Keep embers at native crisp resolution (tiled cleanly) so petals & sparks stay razor-sharp!
        self._embers_tiles = self.assets.stage_anims["embers"]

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
            kind=kind, x=x, y=y, facing=facing, scale=scale,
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
        cx, cy = self.get_camera_offset()
        screen.blit(self.assets.stage_bg, (-cx, cy))

        # 1. Animated Rose-Window Volumetric God-Rays (clean soft alpha blend!)
        g_info = self.assets.stage_meta["animated_layers"]["godrays"]
        g_idx = int(self.time * g_info["fps"]) % len(self._godray_scaled)
        g_surf = self._godray_scaled[g_idx]
        g_surf.set_alpha(115)
        gx = int(g_info["x"] - g_surf.get_width() * 0.5) - cx
        gy = int(g_info["y"] - 48) + cy
        screen.blit(g_surf, (gx, gy))

        # 2. Animated Sacred Temple Brazier Flames (clean alpha blend over cathedral braziers!)
        b_fps = self.assets.stage_meta["animated_layers"]["braziers"]["fps"]
        for bi, bz in enumerate(self.assets.stage_meta["braziers"]):
            sc = round(float(bz["scale"]), 2)
            flist = self._brazier_cache[sc]
            f_idx = (int(self.time * b_fps) + bi * 2) % len(flist)
            fs = flist[f_idx]
            bx = int(bz["x"] - fs.get_width() * 0.5) - cx
            by = int(bz["y"] - fs.get_height() * 0.85) + cy
            screen.blit(fs, (bx, by))

        # 3. Overdrive Super Darkened Dramatic Cathedral Veil
        if self.super_dim > 0.01:
            veil = pygame.Surface((SCREEN_W, SCREEN_H), pygame.SRCALPHA)
            veil.fill((8, 4, 14, int(175 * min(1.0, self.super_dim))))
            screen.blit(veil, (0, 0))

    def draw_fighter_shadows(self, screen: pygame.Surface, fighters):
        cx, cy = self.get_camera_offset()
        for f in fighters:
            height_above = max(0.0, GROUND_Y - f.y)
            sc = max(0.35, 1.0 - height_above / 420.0)
            rw = int(126 * sc)
            rh = int(24 * sc)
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

        # Subtle drifting incense embers & crimson lotus petals (sparse atmospheric pass)
        e_fps = self.assets.stage_meta["animated_layers"]["embers"]["fps"]
        e_idx = int(self.time * e_fps) % len(self._embers_tiles)
        tile = self._embers_tiles[e_idx]
        tile.set_alpha(135)
        for tx, ty in ((90, 220), (640, 170), (1180, 250)):
            screen.blit(tile, (tx - cx, ty + cy))

        # Subtle foreground Gothic parallax frame pillars
        fg_cx = int(cx * 1.12)
        screen.blit(self.assets.stage_fg, (-fg_cx, cy))
