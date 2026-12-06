"""
Immortal Blades Tournament — Low-End-Optimized Asset & Audio Manager.
Pre-slices asymmetric Left & Right sprite sheets, animated stage sheets, and Chinese-MMO VFX
sheets into converted PyGame surfaces at startup for silky 60 FPS even on Mobile Intel 4 Series.
"""
import json
import os
import random
from typing import Dict, List, Optional
import pygame

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ASSETS_DIR = os.path.join(ROOT_DIR, "assets")


def _load_surface(path: str, alpha: bool = True) -> pygame.Surface:
    surf = pygame.image.load(path)
    if pygame.display.get_surface() is not None:
        return surf.convert_alpha() if alpha else surf.convert()
    return surf


class Frame:
    """One tight-cropped sprite frame (zero-copy subsurface of its packed sheet) + anchor offsets from the feet point."""
    __slots__ = ("surf", "ox", "oy")

    def __init__(self, surf, ox, oy):
        self.surf, self.ox, self.oy = surf, ox, oy


class CharacterAssets:
    def __init__(self, char_id: str):
        self.char_id = char_id
        cdir = os.path.join(ASSETS_DIR, "sprites", char_id)
        with open(os.path.join(cdir, "metadata.json"), "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.portrait_hud = _load_surface(os.path.join(cdir, "portrait_hud.png"), alpha=False)
        self.portrait_cutin = _load_surface(os.path.join(cdir, "portrait_cutin.png"), alpha=False)

        self.frames: Dict[str, Dict[str, List[Frame]]] = {"right": {}, "left": {}}
        self.fps_map: Dict[str, float] = {}
        self.loop_map: Dict[str, bool] = {}
        self.root_dx_map: Dict[str, Dict[str, List[float]]] = {"right": {}, "left": {}}

        for direction in ("right", "left"):
            sheets: Dict[str, List[pygame.Surface]] = {}
            for gname, files in self.meta["sheets"][direction].items():
                sheets[gname] = [_load_surface(os.path.join(cdir, fn), alpha=True) for fn in files]
            for state, info in self.meta["animations"][direction].items():
                flist = []
                for (si, x, y, w, h, ox, oy) in info["frames"]:
                    sub = sheets[info["group"]][si].subsurface((x, y, w, h))
                    flist.append(Frame(sub, ox, oy))
                self.frames[direction][state] = flist
                self.fps_map[state] = float(info["fps"])
                self.loop_map[state] = bool(info["loop"])
                if "root_dx" in info:
                    self.root_dx_map[direction][state] = info["root_dx"]

    def blit_frame(self, screen: pygame.Surface, direction: str, state: str, idx: int, x: int, y: int, scale: float = 1.0):
        """Draw frame with its feet anchor at screen point (x, y)."""
        fr = self.frames[direction][state][idx % len(self.frames[direction][state])]
        if abs(scale - 1.0) < 0.01:
            screen.blit(fr.surf, (x + fr.ox, y + fr.oy))
        else:
            w, h = fr.surf.get_size()
            sc = pygame.transform.smoothscale(fr.surf, (max(1, int(w * scale)), max(1, int(h * scale))))
            screen.blit(sc, (x + int(fr.ox * scale), y + int(fr.oy * scale)))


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

        adir = os.path.join(ASSETS_DIR, "audio")
        self.tracks = {
            "crimson": os.path.join(adir, "ost_crimson_sanctum.flac"),    # Crimson Pulse      - 138 BPM breakbeat / hard techno
            "obsidian": os.path.join(adir, "ost_obsidian_moonrise.flac"),  # Obsidian Moonrise  - 150 BPM techno-trance (menus)
            "jade": os.path.join(adir, "ost_jade_serpent.flac"),           # Jade Serpent Breaks - 130 BPM breakbeat / rave
            "lotus": os.path.join(adir, "ost_black_lotus.flac"),           # Black Lotus Descent - 160 BPM hard techno / rave
        }
        self.menu_playlist = ["obsidian"]
        self.fight_playlist = ["crimson", "jade", "lotus"]   # one per match, rotating
        self.fight_idx = random.randrange(len(self.fight_playlist))
        self.current_track = None
        self.music_loaded = any(os.path.exists(p) for p in self.tracks.values())

    def _resolve(self, kind: str) -> Optional[str]:
        """Map a logical context ('menu' / 'fight') to an existing track name (skips missing files)."""
        playlist = self.fight_playlist if kind == "fight" else self.menu_playlist
        for k in range(len(playlist)):
            name = playlist[(self.fight_idx + k) % len(playlist)] if kind == "fight" else playlist[k]
            if os.path.exists(self.tracks.get(name, "")):
                return name
        return None

    def next_fight_track(self):
        """Advance the fight playlist (called when a new match starts)."""
        self.fight_idx = (self.fight_idx + 1) % len(self.fight_playlist)

    def ensure_track(self, kind: str):
        """Menus play 'Obsidian Moonrise'; each match plays the next fight track. All are seamless loops."""
        if not (self.enabled and self.music_loaded):
            return
        name = self._resolve(kind)
        if name is None or name == self.current_track:
            return
        try:
            pygame.mixer.music.fadeout(250) if self.current_track else None
            pygame.mixer.music.load(self.tracks[name])
            pygame.mixer.music.set_volume(self.music_volume)
            pygame.mixer.music.play(loops=-1, fade_ms=400)
            self.current_track = name
        except Exception:
            pass

    def start_music(self):
        self.ensure_track("menu")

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
        self.stage_meta: dict = {}
        self.stage_layers: list = []       # [{"surf", "parallax", "y"}...] back-to-front parallax layers
        self.stage_fg: Optional[pygame.Surface] = None
        self.stage_anims: Dict[str, List[pygame.Surface]] = {}
        self.audio = AudioManager()

    def load_all(self):
        sdir = os.path.join(ASSETS_DIR, "stages", "lotus_rose_sanctum")
        with open(os.path.join(sdir, "stage.json"), "r", encoding="utf-8") as f:
            self.stage_meta = json.load(f)
        for L in self.stage_meta["layers"]:
            if "file" in L:
                opaque = L["id"] in ("sky",)
                self.stage_layers.append({"id": L["id"], "surf": _load_surface(os.path.join(sdir, L["file"]), alpha=not opaque),
                                          "parallax": L["parallax"], "y": L.get("y", 0)})
            else:
                self.stage_layers.append(dict(L, surf=None))
        fg = self.stage_meta["foreground"]
        self.stage_fg = _load_surface(os.path.join(sdir, fg["file"]), alpha=True)
        for aname, ainfo in self.stage_meta["animated"].items():
            sheet = _load_surface(os.path.join(sdir, ainfo["file"]), alpha=True)
            cols, rows, count = ainfo["cols"], ainfo["rows"], ainfo["frames"]
            fw, fh = sheet.get_width() // cols, sheet.get_height() // rows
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
