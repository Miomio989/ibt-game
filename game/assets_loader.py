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
            "crimson": os.path.join(adir, "ost_crimson_sanctum.flac"),     # Crimson Pulse       - 138 BPM breakbeat / hard techno
            "obsidian": os.path.join(adir, "ost_obsidian_moonrise.flac"),  # Obsidian Moonrise   - 150 BPM techno-trance (menus)
            "jade": os.path.join(adir, "ost_jade_serpent.flac"),           # Jade Serpent Breaks - 130 BPM breakbeat / rave
            "lotus": os.path.join(adir, "ost_black_lotus.flac"),           # Black Lotus Descent - 160 BPM hard techno / rave
            "meridian": os.path.join(adir, "ost_neon_meridian.flac"),      # Neon Meridian       - 124 BPM progressive techno
            "hellgate": os.path.join(adir, "ost_hellgate_protocol.flac"),  # Hellgate Protocol   - 148 BPM hard techno / industrial
            "pursuit": os.path.join(adir, "ost_neon_pursuit.flac"),        # Neon Pursuit        - 132 BPM breakbeat / big-beat
            "aurora": os.path.join(adir, "ost_aurora_gate.flac"),          # Aurora Gate         - 138 BPM techno-trance
        }
        self.track_titles = {
            "crimson": "Crimson Pulse", "obsidian": "Obsidian Moonrise", "jade": "Jade Serpent Breaks", "lotus": "Black Lotus Descent",
            "meridian": "Neon Meridian", "hellgate": "Hellgate Protocol", "pursuit": "Neon Pursuit", "aurora": "Aurora Gate",
        }
        # menus alternate between the two most melodic / calm tracks; fights draw from a no-repeat shuffle bag of all the rest
        self.menu_playlist = ["obsidian", "meridian"]
        self.fight_playlist = ["crimson", "jade", "lotus", "hellgate", "pursuit", "aurora", "meridian"]
        self.menu_idx = random.randrange(len(self.menu_playlist))
        self._fight_bag: List[str] = []
        self._last_fight: Optional[str] = None
        self.fight_idx = 0
        self._fight_name: Optional[str] = None
        self.current_track = None
        self.music_loaded = any(os.path.exists(p) for p in self.tracks.values())
        self._pick_fight_track()

    def _pick_fight_track(self):
        """Shuffle bag: every available fight track plays once before any repeats; never the same track twice in a row."""
        avail = [n for n in self.fight_playlist if os.path.exists(self.tracks.get(n, ""))]
        if not avail:
            self._fight_name = None
            return
        if not self._fight_bag:
            self._fight_bag = avail[:]
            random.shuffle(self._fight_bag)
            if len(self._fight_bag) > 1 and self._fight_bag[-1] == self._last_fight:
                self._fight_bag.insert(0, self._fight_bag.pop())     # the next pop() must not repeat the previous track
        self._fight_name = self._fight_bag.pop()
        self._last_fight = self._fight_name

    def _resolve(self, kind: str) -> Optional[str]:
        """Map a logical context ('menu' / 'fight') to an existing track name (skips missing files)."""
        if kind == "fight":
            return self._fight_name
        for k in range(len(self.menu_playlist)):
            name = self.menu_playlist[(self.menu_idx + k) % len(self.menu_playlist)]
            if os.path.exists(self.tracks.get(name, "")):
                return name
        return None

    def next_fight_track(self):
        """Advance to the next fight track (called when a new match starts); the menu track alternates after each match."""
        self._pick_fight_track()
        self.menu_idx = (self.menu_idx + 1) % len(self.menu_playlist)

    def now_playing(self) -> str:
        """Display title of the current music track (empty when nothing plays)."""
        return self.track_titles.get(self.current_track or "", "")

    def ensure_track(self, kind: str):
        """Menus alternate Obsidian Moonrise / Neon Meridian; each match plays the next track of the shuffle bag.
        All tracks are seamless loops."""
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


DEFAULT_STAGE = "lotus_rose_sanctum"


class AssetBundle:
    def __init__(self):
        self.chars: Dict[str, CharacterAssets] = {}
        self.vfx_frames: Dict[str, List[pygame.Surface]] = {}
        self.vfx_fps: Dict[str, float] = {}
        self.stage_meta: dict = {}
        self.stage_layers: list = []       # [{"surf", "parallax", "y"}...] back-to-front parallax layers
        self.stage_fg: Optional[pygame.Surface] = None
        self.stage_anims: Dict[str, List[pygame.Surface]] = {}
        self.stage_list: list = []
        self.stage_id: str = ""
        self.audio = AudioManager()

    def scan_stages(self):
        """Discover every stage folder (assets/stages/<id>/stage.json) -> ordered list with thumbnails."""
        self.stage_list = []
        root = os.path.join(ASSETS_DIR, "stages")
        for sid in sorted(os.listdir(root)):
            p = os.path.join(root, sid, "stage.json")
            if not os.path.isfile(p):
                continue
            with open(p, "r", encoding="utf-8") as f:
                m = json.load(f)
            tp = os.path.join(root, sid, "thumb.jpg")
            thumb = _load_surface(tp, alpha=False) if os.path.isfile(tp) else None
            nm = m.get("name", sid)
            self.stage_list.append(dict(id=sid, name=nm, label=m.get("label", nm.upper()), order=m.get("order", 1), thumb=thumb,
                                        accent=tuple(m.get("accent", (255, 214, 120)))))
        self.stage_list.sort(key=lambda d: (d["order"], d["id"]))

    def load_stage(self, sid: str):
        """(Re)load one stage: parallax layers, foreground, animated sheets - all described by its stage.json."""
        sdir = os.path.join(ASSETS_DIR, "stages", sid)
        with open(os.path.join(sdir, "stage.json"), "r", encoding="utf-8") as f:
            self.stage_meta = json.load(f)
        self.stage_layers, self.stage_anims, self.stage_fg = [], {}, None
        for L in self.stage_meta["layers"]:
            if "file" in L:
                opaque = bool(L.get("opaque")) or L["id"] == "sky"
                self.stage_layers.append({"id": L["id"], "surf": _load_surface(os.path.join(sdir, L["file"]), alpha=not opaque),
                                          "parallax": L["parallax"], "y": L.get("y", 0)})
            else:
                self.stage_layers.append(dict(L, surf=None))
        fg = self.stage_meta.get("foreground")
        if fg:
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
        self.stage_id = sid

    def load_all(self):
        self.scan_stages()
        self.load_stage(DEFAULT_STAGE)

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

        # Load all playable fighters in ROSTER_ORDER
        from .constants import ROSTER_ORDER
        for cid in ROSTER_ORDER:
            self.chars[cid] = CharacterAssets(cid)
