"""
Immortal Blades Tournament — Core Constants, Roster Profiles & Choreographed Moveset Frame Data.
Target resolution: 1366x768 @ 60 FPS (optimized for low-end PCs).
"""
from dataclasses import dataclass
from typing import Dict, Tuple

SCREEN_W = 1366
SCREEN_H = 768
FPS = 60
TITLE = "IMMORTAL BLADES TOURNAMENT — v0.00.0.1"

K = 1.42            # world scale: SSF4-size sprites (standing height ~400 px at 1366x768)
STAGE_W = 2300
STAGE_H = 768
GROUND_Y = 670
LEFT_BOUND = 190
RIGHT_BOUND = STAGE_W - 190

GRAVITY = 2150.0 * K
MAX_HP = 1000
MAX_TENSION = 100.0
ROUND_TIME_SEC = 99
ROUNDS_TO_WIN = 2

# Color Palette: Dark Oriental-Gothic + Vibrant Crimson/Amber/Frost Juxtaposition
COL_BG_DARK = (11, 10, 16)
COL_GOLD = (232, 186, 98)
COL_GOLD_BRIGHT = (255, 228, 152)
COL_GOLD_DIM = (128, 96, 48)
COL_CRIMSON = (214, 34, 58)
COL_CRIMSON_DARK = (104, 14, 28)
COL_FROST = (118, 192, 255)
COL_INDIGO = (64, 52, 118)
COL_IVORY = (242, 234, 224)
COL_SILVER = (182, 188, 206)


@dataclass(frozen=True)
class MoveData:
    state: str
    name: str
    startup_frames: Tuple[int, int]  # Active animation frame index range [start, end] inclusive
    damage: int
    chip_damage: int
    tension_gain: float
    tension_cost: float
    hitstun: float        # seconds
    blockstun: float      # seconds
    hitstop: float        # freeze frames in seconds (Samurai Shodown weight!)
    pushback: float       # horizontal knockback px/s
    launch_vy: float      # upward juggle velocity (<0 = launches up!)
    knockdown: bool
    lunge_vx: float       # forward momentum burst during swing
    hitbox: Tuple[int, int, int, int]  # (offset_x_forward, offset_y_from_ground, width, height)
    cancel_into: Tuple[str, ...]
    vfx_slash: str
    vfx_hit: str
    sfx_swing: str
    sfx_hit: str
    invulnerable: bool = False
    is_super: bool = False
    multi_hit: int = 1


ROSTER: Dict[str, dict] = {
    "baek_yeonhwa": {
        "id": "baek_yeonhwa",
        "name": "Baek Yeon-hwa",
        "korean_name": "백연화",
        "title": "Crimson Bell Reaper",
        "weapon": "Hyeol-ryeong (Crescent Temple-Bell Scythe)",
        "archetype": "Heavy Sweeping Midrange / Pressure",
        "theme_color": (224, 38, 66),
        "accent_color": (255, 198, 96),
        "walk_speed": 265.0,
        "dash_speed": 690.0,
        "jump_vy": -860.0,
        "max_hp": 1000,
        "bio": "Wielder of the crimson-tasseled bronze bell scythe. Her devastating wide arcs control the sanctum nave and punish hesitation with echoing temple-bell shockwaves.",
        "moves": {
            "attack_light": MoveData(
                "attack_light", "Scarlet Snap", (3, 5), 55, 8, 9.0, 0.0,
                0.28, 0.17, 0.055, 220.0, 0.0, False, 150.0,
                (35, -185, 150, 95), ("attack_heavy", "attack_launcher", "special_1", "super_art"),
                "slash_crimson", "hitspark_crimson", "swing_light", "hit_slash_light",
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Guillotine Lotus", (7, 10), 115, 18, 15.0, 0.0,
                0.42, 0.26, 0.095, 360.0, -140.0, False, 240.0,
                (40, -220, 195, 145), ("attack_launcher", "special_1", "super_art"),
                "slash_crimson", "hitspark_crimson", "swing_heavy", "hit_slash_heavy",
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Crimson Ascension", (6, 9), 90, 12, 13.0, 0.0,
                0.58, 0.22, 0.085, 150.0, -640.0, False, 175.0,
                (30, -255, 155, 175), ("jump", "special_1", "super_art"),
                "slash_crimson", "hitspark_crimson", "swing_heavy", "hit_slash_heavy",
            ),
            "attack_air": MoveData(
                "attack_air", "Reaper Dive Cleave", (3, 6), 80, 10, 11.0, 0.0,
                0.38, 0.20, 0.075, 240.0, 180.0, False, 120.0,
                (25, -175, 165, 130), (),
                "slash_crimson", "hitspark_crimson", "swing_heavy", "hit_slash_light",
            ),
            "special_1": MoveData(
                "special_1", "Crimson Bell Toll", (5, 13), 135, 24, 18.0, 0.0,
                0.48, 0.28, 0.105, 420.0, -280.0, True, 340.0,
                (20, -210, 215, 155), ("super_art",),
                "bell_shockwave", "hitspark_crimson", "bell_toll", "hit_slash_heavy", multi_hit=2,
            ),
            "super_art": MoveData(
                "super_art", "REQUIEM OF THE SCARLET LOTUS", (8, 19), 265, 46, 0.0, 50.0,
                0.65, 0.34, 0.145, 520.0, -480.0, True, 440.0,
                (25, -240, 250, 195), (),
                "bell_shockwave", "hitspark_crimson", "bell_toll", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=3,
            ),
        },
    },
    "yoon_seolrin": {
        "id": "yoon_seolrin",
        "name": "Yoon Seol-rin",
        "korean_name": "윤설린",
        "title": "Obsidian Glaive Arbiter",
        "weapon": "Seol-woldo (Frost-Moon Steel Naginata)",
        "archetype": "Precision Footsies / Rapid Piercer",
        "theme_color": (92, 168, 255),
        "accent_color": (245, 206, 110),
        "walk_speed": 295.0,
        "dash_speed": 755.0,
        "jump_vy": -890.0,
        "max_hp": 960,
        "bio": "Cold aristocratic duelist of the Obsidian Order. Her lightning-fast naginata thrusts pierce enemy guards from superior spear range before ending bouts with razor moonlight precision.",
        "moves": {
            "attack_light": MoveData(
                "attack_light", "Silver Needle Jab", (3, 5), 50, 8, 9.0, 0.0,
                0.26, 0.16, 0.050, 210.0, 0.0, False, 190.0,
                (45, -180, 180, 75), ("attack_heavy", "attack_launcher", "special_1", "super_art"),
                "slash_frost", "hitspark_frost", "swing_light", "hit_slash_light",
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Obsidian Crescent", (7, 10), 108, 16, 15.0, 0.0,
                0.40, 0.25, 0.090, 340.0, -120.0, False, 260.0,
                (45, -215, 210, 130), ("attack_launcher", "special_1", "super_art"),
                "slash_frost", "hitspark_frost", "swing_heavy", "hit_slash_heavy",
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Moonlit Vault", (6, 9), 86, 12, 13.0, 0.0,
                0.58, 0.21, 0.080, 140.0, -660.0, False, 195.0,
                (35, -255, 165, 175), ("jump", "special_1", "super_art"),
                "slash_frost", "hitspark_frost", "swing_heavy", "hit_slash_heavy",
            ),
            "attack_air": MoveData(
                "attack_air", "Falling Icicle Glaive", (3, 6), 76, 10, 11.0, 0.0,
                0.36, 0.19, 0.070, 230.0, 180.0, False, 145.0,
                (30, -175, 185, 115), (),
                "slash_frost", "hitspark_frost", "swing_light", "hit_slash_light",
            ),
            "special_1": MoveData(
                "special_1", "Frost-Moon Piercer", (4, 13), 130, 24, 18.0, 0.0,
                0.46, 0.27, 0.095, 390.0, -220.0, True, 395.0,
                (40, -195, 235, 120), ("super_art",),
                "moon_pierce", "hitspark_frost", "frost_lance", "hit_slash_heavy", multi_hit=3,
            ),
            "super_art": MoveData(
                "super_art", "JUDGMENT OF THE OBSIDIAN MOON", (8, 19), 260, 44, 0.0, 50.0,
                0.65, 0.34, 0.140, 510.0, -490.0, True, 480.0,
                (35, -230, 265, 180), (),
                "moon_pierce", "hitspark_frost", "frost_lance", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=3,
            ),
        },
    },
}

import dataclasses as _dc

for _c in ROSTER.values():  # scale all tuned pixel values to the SSF4-size sprite world
    for _k in ("walk_speed", "dash_speed", "jump_vy"):
        _c[_k] = _c[_k] * K
    for _st, _m in list(_c["moves"].items()):
        _ox, _oy, _w, _h = _m.hitbox
        _c["moves"][_st] = _dc.replace(
            _m, pushback=_m.pushback * K, launch_vy=_m.launch_vy * K, lunge_vx=_m.lunge_vx * K,
            hitbox=(int(_ox * K), int(_oy * K), int(_w * K), int(_h * K)))

ROSTER_ORDER = ["baek_yeonhwa", "yoon_seolrin"]
