"""
Immortal Blades Tournament — Low-End-Optimized Asset & Audio Manager.
Pre-slices asymmetric Left & Right sprite sheets, animated stage sheets, and Chinese-MMO VFX
sheets into converted PyGame surfaces at startup for silky 60 FPS even on Mobile Intel 4 Series.
"""
import json
import os
from typing import Dict, List, Optional
import pygame

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")


def _load_surface(path: str, alpha: bool = True) -> pygame.Surface:
    surf = pygame.image.load(path)
    if pygame.display.get_surface() is not None:
        return surf.convert_alpha() if alpha else surf.convert()
    return surf


class CharacterAssets:
    def __init__(self, char_id: str):
        self.char_id = char_id
        cdir = os.path.join(ASSETS_DIR, "sprites", char_id)
        with open(os.path.join(cdir, "metadata.json"), "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        # Scale 1.24x at load time for commanding SSF4 / KOF XIII fighter presence at 1366x768 (zero runtime cost!)
        self.render_scale: float = 1.24
        self.frame_w: int = int(round(self.meta["frame_width"] * self.render_scale))
        self.frame_h: int = int(round(self.meta["frame_height"] * self.render_scale))
        self.anchor_x: int = int(round(self.meta["anchor_x"] * self.render_scale))
        self.anchor_y: int = int(round(self.meta["anchor_y"] * self.render_scale))

        self.portrait_hud = _load_surface(os.path.join(cdir, "portrait_hud.png"), alpha=True)
        self.portrait_cutin = _load_surface(os.path.join(cdir, "portrait_cutin.png"), alpha=True)

        # Pre-slice all animation frames for BOTH true 3D facing directions ("right" and "left")
        self.frames: Dict[str, Dict[str, List[pygame.Surface]]] = {"right": {}, "left": {}}
        self.fps_map: Dict[str, float] = {}
        self.loop_map: Dict[str, bool] = {}
        self.root_dx_map: Dict[str, Dict[str, List[float]]] = {"right": {}, "left": {}}

        sheet_cache: Dict[str, pygame.Surface] = {}
        for direction in ("right", "left"):
            for state, info in self.meta["animations"][direction].items():
                sh_file = info["sheet"]
                if sh_file not in sheet_cache:
                    sheet_cache[sh_file] = _load_surface(os.path.join(cdir, sh_file), alpha=True)
                sh_surf = sheet_cache[sh_file]
                flist = []
                for (rx, ry, rw, rh) in info["frames"]:
                    sub = pygame.Surface((rw, rh), pygame.SRCALPHA)
                    sub.blit(sh_surf, (0, 0), (rx, ry, rw, rh))
                    if abs(self.render_scale - 1.0) > 0.01:
                        sub = pygame.transform.smoothscale(sub, (self.frame_w, self.frame_h))
                    if pygame.display.get_surface() is not None:
                        sub = sub.convert_alpha()
                    flist.append(sub)
                self.frames[direction][state] = flist
                self.fps_map[state] = float(info["fps"])
                self.loop_map[state] = bool(info["loop"])
                if "root_dx" in info:
                    self.root_dx_map[direction][state] = info["root_dx"]
        sheet_cache.clear()


class AudioManager:
    def __init__(self):
        self.enabled = False
        self.sfx: Dict[str, pygame.mixer.Sound] = {}
        self.music_loaded = False
        self.music_volume = 0.62
        self.sfx_volume = 0.78
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=1024)
            self.enabled = True
        except Exception:
            self.enabled = False
            return

        sfx_dir = os.path.join(ASSETS_DIR, "audio", "sfx")
        if os.path.isdir(sfx_dir):
            for fn in os.listdir(sfx_dir):
                if fn.endswith(".wav"):
                    key = os.path.splitext(fn)[0]
                    try:
                        snd = pygame.mixer.Sound(os.path.join(sfx_dir, fn))
                        snd.set_volume(self.sfx_volume)
                        self.sfx[key] = snd
                    except Exception:
                        pass

        ost_path = os.path.join(ASSETS_DIR, "audio", "ost_crimson_sanctum.wav")
        if os.path.exists(ost_path):
            try:
                pygame.mixer.music.load(ost_path)
                pygame.mixer.music.set_volume(self.music_volume)
                self.music_loaded = True
            except Exception:
                self.music_loaded = False

    def start_music(self):
        if self.enabled and self.music_loaded:
            try:
                if not pygame.mixer.music.get_busy():
                    pygame.mixer.music.play(loops=-1)
            except Exception:
                pass

    def play_sfx(self, key: str, vol_scale: float = 1.0):
        if self.enabled and key in self.sfx:
            try:
                snd = self.sfx[key]
                snd.set_volume(min(1.0, self.sfx_volume * vol_scale))
                snd.play()
            except Exception:
                pass


class AssetBundle:
    def __init__(self):
        self.chars: Dict[str, CharacterAssets] = {}
        self.vfx_frames: Dict[str, List[pygame.Surface]] = {}
        self.vfx_fps: Dict[str, float] = {}
        self.stage_bg: Optional[pygame.Surface] = None
        self.stage_fg: Optional[pygame.Surface] = None
        self.stage_meta: dict = {}
        self.stage_anims: Dict[str, List[pygame.Surface]] = {}
        self.audio = AudioManager()

    def load_all(self):
        # Load Stage 1
        sdir = os.path.join(ASSETS_DIR, "stages", "lotus_rose_sanctum")
        with open(os.path.join(sdir, "stage.json"), "r", encoding="utf-8") as f:
            self.stage_meta = json.load(f)
        self.stage_bg = _load_surface(os.path.join(sdir, "bg_main.png"), alpha=False)
        self.stage_fg = _load_surface(os.path.join(sdir, "fg_pillars.png"), alpha=True)

        for aname, ainfo in self.stage_meta["animated_layers"].items():
            sheet = _load_surface(os.path.join(sdir, ainfo["file"]), alpha=True)
            cols, rows, count = ainfo["cols"], ainfo["rows"], ainfo["frames"]
            fw = sheet.get_width() // cols
            fh = sheet.get_height() // rows
            frames = []
            for fi in range(count):
                r, c = divmod(fi, cols)
                sub = pygame.Surface((fw, fh), pygame.SRCALPHA)
                sub.blit(sheet, (0, 0), (c * fw, r * fh, fw, fh))
                if pygame.display.get_surface() is not None:
                    sub = sub.convert_alpha()
                frames.append(sub)
            self.stage_anims[aname] = frames

        # Load VFX sheets
        vdir = os.path.join(ASSETS_DIR, "vfx")
        with open(os.path.join(vdir, "vfx.json"), "r", encoding="utf-8") as f:
            vmeta = json.load(f)
        for vname, vinfo in vmeta.items():
            sheet = _load_surface(os.path.join(vdir, vinfo["file"]), alpha=True)
            fw, fh, count = vinfo["w"], vinfo["h"], vinfo["frames"]
            frames = []
            for fi in range(count):
                sub = pygame.Surface((fw, fh), pygame.SRCALPHA)
                sub.blit(sheet, (0, 0), (fi * fw, 0, fw, fh))
                if pygame.display.get_surface() is not None:
                    sub = sub.convert_alpha()
                frames.append(sub)
            self.vfx_frames[vname] = frames
            self.vfx_fps[vname] = float(vinfo["fps"])

        # Load both playable fighters
        for cid in ("baek_yeonhwa", "yoon_seolrin"):
            self.chars[cid] = CharacterAssets(cid)
