"""
Immortal Blades Tournament — Core Constants, 10-Fighter Roster Profiles & Choreographed Moveset Frame Data.
Target resolution: 1366x768 @ 60 FPS (optimized for low-end PCs).
"""
from dataclasses import dataclass
from typing import Dict, Tuple

SCREEN_W = 1366
SCREEN_H = 768
FPS = 60
TITLE = "IMMORTAL BLADES TOURNAMENT — v0.00.0.8"

K = 1.42            # world scale: SSF4-size sprites (standing height ~400 px at 1366x768)
STAGE_W = 2300
STAGE_H = 768
GROUND_Y = 670
LEFT_BOUND = 190
RIGHT_BOUND = STAGE_W - 190

GRAVITY = 2150.0 * K
MAX_HP = 1000
MAX_GUARD = 100.0
MAX_TENSION = 100.0
ROUND_TIME_SEC = 99
ROUNDS_TO_WIN = 2

# Color Palette: Dark Oriental-Gothic + Vibrant Crimson/Amber/Frost/Jade/Amethyst Juxtaposition
COL_BG_DARK = (11, 10, 16)
COL_GOLD = (232, 186, 98)
COL_GOLD_BRIGHT = (255, 228, 152)
COL_GOLD_DIM = (128, 96, 48)
COL_CRIMSON = (214, 34, 58)
COL_CRIMSON_DARK = (104, 14, 28)
COL_FROST = (118, 192, 255)
COL_JADE = (62, 242, 150)
COL_VIOLET = (206, 104, 255)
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
    guard_dmg: float = 14.0
    armor_hits: int = 0
    projectile_speed: float = 0.0
    projectile_count: int = 0
    projectile_vfx: str = ""
    pierce_armor: bool = False
    blink_dash: bool = False
    venom_sec: float = 0.0


ROSTER: Dict[str, dict] = {
    "baek_yeonhwa": {
        "id": "baek_yeonhwa",
        "name": "Baek Yeon-hwa",
        "title": "Crimson Bell Reaper",
        "weapon": "Hyeol-ryeong (Crescent Temple-Bell Scythe)",
        "archetype": "Heavy Sweeping Midrange / Pressure",
        "ai_style": "midrange",
        "stats": {"power": 9, "speed": 7, "reach": 9, "tech": 7},
        "theme_color": (224, 38, 66),
        "accent_color": (255, 198, 96),
        "walk_speed": 265.0,
        "dash_speed": 690.0,
        "jump_vy": -860.0,
        "max_hp": 1000,
        "bio": "Wielder of the crimson-tasseled bronze bell scythe. Her devastating wide arcs control the sanctum nave and punish hesitation with echoing temple-bell shockwaves.",
        "moves": {
            "attack_light": MoveData(
                "attack_light", "Scarlet Snap", (4, 6), 55, 8, 9.0, 0.0,
                0.28, 0.17, 0.055, 220.0, 0.0, False, 150.0,
                (35, -185, 150, 95), ("attack_heavy", "attack_launcher", "special_1", "super_art"),
                "slash_crimson", "hitspark_crimson", "swing_light", "hit_slash_light",
                guard_dmg=10.0,
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Guillotine Lotus", (10, 13), 115, 18, 15.0, 0.0,
                0.42, 0.26, 0.095, 360.0, -140.0, False, 240.0,
                (40, -220, 195, 145), ("attack_launcher", "special_1", "super_art"),
                "slash_crimson", "hitspark_crimson", "swing_heavy", "hit_slash_heavy",
                guard_dmg=22.0,
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Crimson Ascension", (8, 11), 90, 12, 13.0, 0.0,
                0.58, 0.22, 0.085, 150.0, -640.0, False, 175.0,
                (30, -255, 155, 175), ("jump", "special_1", "super_art"),
                "slash_crimson", "hitspark_crimson", "swing_heavy", "hit_slash_heavy",
                guard_dmg=16.0,
            ),
            "attack_air": MoveData(
                "attack_air", "Reaper Dive Cleave", (4, 7), 80, 10, 11.0, 0.0,
                0.38, 0.20, 0.075, 240.0, 180.0, False, 120.0,
                (25, -175, 165, 130), (),
                "slash_crimson", "hitspark_crimson", "swing_heavy", "hit_slash_light",
                guard_dmg=15.0,
            ),
            "special_1": MoveData(
                "special_1", "Crimson Bell Toll", (7, 17), 135, 24, 18.0, 0.0,
                0.48, 0.28, 0.105, 420.0, -280.0, True, 340.0,
                (20, -210, 215, 155), ("super_art",),
                "bell_shockwave", "hitspark_crimson", "bell_toll", "hit_slash_heavy",
                multi_hit=2, guard_dmg=26.0,
            ),
            "super_art": MoveData(
                "super_art", "REQUIEM OF THE SCARLET LOTUS", (14, 24), 265, 46, 0.0, 50.0,
                0.65, 0.34, 0.145, 520.0, -480.0, True, 440.0,
                (25, -240, 250, 195), (),
                "bell_shockwave", "hitspark_crimson", "bell_toll", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=3, guard_dmg=40.0,
            ),
        },
    },
    "yoon_seolrin": {
        "id": "yoon_seolrin",
        "name": "Yoon Seol-rin",
        "title": "Obsidian Glaive Arbiter",
        "weapon": "Seol-woldo (Frost-Moon Steel Naginata)",
        "archetype": "Precision Footsies / Rapid Piercer",
        "ai_style": "footsies",
        "stats": {"power": 8, "speed": 8, "reach": 10, "tech": 8},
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
                guard_dmg=9.0,
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Obsidian Crescent", (8, 11), 108, 16, 15.0, 0.0,
                0.40, 0.25, 0.090, 340.0, -120.0, False, 260.0,
                (45, -215, 210, 130), ("attack_launcher", "special_1", "super_art"),
                "slash_frost", "hitspark_frost", "swing_heavy", "hit_slash_heavy",
                guard_dmg=20.0,
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Moonlit Vault", (7, 10), 86, 12, 13.0, 0.0,
                0.58, 0.21, 0.080, 140.0, -660.0, False, 195.0,
                (35, -255, 165, 175), ("jump", "special_1", "super_art"),
                "slash_frost", "hitspark_frost", "swing_heavy", "hit_slash_heavy",
                guard_dmg=15.0,
            ),
            "attack_air": MoveData(
                "attack_air", "Falling Icicle Glaive", (4, 7), 76, 10, 11.0, 0.0,
                0.36, 0.19, 0.070, 230.0, 180.0, False, 145.0,
                (30, -175, 185, 115), (),
                "slash_frost", "hitspark_frost", "swing_light", "hit_slash_light",
                guard_dmg=14.0,
            ),
            "special_1": MoveData(
                "special_1", "Frost-Moon Piercer", (6, 18), 130, 24, 18.0, 0.0,
                0.46, 0.27, 0.095, 390.0, -220.0, True, 395.0,
                (40, -195, 235, 120), ("super_art",),
                "moon_pierce", "hitspark_frost", "frost_lance", "hit_slash_heavy",
                multi_hit=3, guard_dmg=24.0,
            ),
            "super_art": MoveData(
                "super_art", "JUDGMENT OF THE OBSIDIAN MOON", (15, 24), 260, 44, 0.0, 50.0,
                0.65, 0.34, 0.140, 510.0, -490.0, True, 480.0,
                (35, -230, 265, 180), (),
                "moon_pierce", "hitspark_frost", "frost_lance", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=3, guard_dmg=38.0,
            ),
        },
    },
    "han_chaeryeon": {
        "id": "han_chaeryeon",
        "name": "Han Chae-ryeon",
        "title": "Jade Talon Arbiter",
        "weapon": "Bicheon-jo (Runic Titanium Claw Gauntlets)",
        "archetype": "Blazing Rushdown / Claw Rekka",
        "ai_style": "rushdown",
        "stats": {"power": 8, "speed": 10, "reach": 6, "tech": 9},
        "theme_color": (46, 224, 132),
        "accent_color": (162, 255, 206),
        "walk_speed": 322.0,
        "dash_speed": 825.0,
        "jump_vy": -915.0,
        "max_hp": 940,
        "bio": "Executive enforcer clad in cyber-occult titanium claw gauntlets etched with glowing jade seals. She closes gaps in a heartbeat to overwhelm foes with relentless Wing-Chun claw flurries.",
        "moves": {
            "attack_light": MoveData(
                "attack_light", "Jade Needle Snap", (3, 5), 48, 7, 10.0, 0.0,
                0.26, 0.16, 0.045, 185.0, 0.0, False, 210.0,
                (28, -180, 128, 86), ("attack_heavy", "attack_launcher", "special_1", "super_art"),
                "slash_jade", "hitspark_jade", "swing_light", "hit_slash_light",
                guard_dmg=11.0,
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Emerald Scissor Rend", (7, 11), 104, 16, 15.0, 0.0,
                0.40, 0.24, 0.085, 310.0, -135.0, False, 290.0,
                (30, -205, 155, 130), ("attack_launcher", "special_1", "super_art"),
                "slash_jade", "hitspark_jade", "swing_heavy", "hit_slash_heavy",
                multi_hit=2, guard_dmg=22.0,
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Jade Dragon Uppercut", (6, 10), 86, 12, 14.0, 0.0,
                0.60, 0.21, 0.080, 135.0, -685.0, False, 215.0,
                (24, -255, 135, 185), ("jump", "special_1", "super_art"),
                "slash_jade", "hitspark_jade", "swing_heavy", "hit_slash_heavy",
                guard_dmg=16.0,
            ),
            "attack_air": MoveData(
                "attack_air", "Talon Dive Rip", (4, 7), 74, 10, 12.0, 0.0,
                0.38, 0.19, 0.068, 215.0, 190.0, False, 175.0,
                (22, -170, 142, 125), (),
                "slash_jade", "hitspark_jade", "swing_light", "hit_slash_light",
                multi_hit=2, guard_dmg=15.0,
            ),
            "special_1": MoveData(
                "special_1", "Jade Fang Flurry", (5, 19), 144, 24, 20.0, 0.0,
                0.46, 0.26, 0.088, 345.0, -240.0, True, 420.0,
                (24, -200, 175, 135), ("super_art",),
                "slash_jade", "hitspark_jade", "dash_whoosh", "hit_slash_heavy",
                multi_hit=4, guard_dmg=28.0,
            ),
            "super_art": MoveData(
                "super_art", "EMERALD SIGIL ANNIHILATION", (12, 24), 275, 46, 0.0, 50.0,
                0.68, 0.34, 0.135, 510.0, -520.0, True, 520.0,
                (24, -230, 215, 185), (),
                "slash_jade", "hitspark_jade", "frost_lance", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=5, guard_dmg=44.0,
            ),
        },
    },
    "ryu_seolah": {
        "id": "ryu_seolah",
        "name": "Ryu Seol-ah",
        "title": "Porcelain Requiem Bell-Maiden",
        "weapon": "Seong-jong (Cathedral Rose-Window Censer-Mace)",
        "archetype": "Armored Bruiser / Guard Crusher",
        "ai_style": "bruiser",
        "stats": {"power": 10, "speed": 5, "reach": 9, "tech": 7},
        "theme_color": (236, 198, 124),
        "accent_color": (255, 240, 200),
        "walk_speed": 238.0,
        "dash_speed": 635.0,
        "jump_vy": -825.0,
        "max_hp": 1080,
        "bio": "Solemn porcelain bride bearing a massive consecrated cathedral censer-mace. Her Super-Armored slams shrug off light blades and shatter defensive guards in a single thunderous toll.",
        "moves": {
            "attack_light": MoveData(
                "attack_light", "Sanctum Backhand Bash", (5, 8), 66, 10, 10.0, 0.0,
                0.31, 0.20, 0.068, 255.0, 0.0, False, 155.0,
                (34, -195, 165, 115), ("attack_heavy", "attack_launcher", "special_1", "super_art"),
                "slash_gold", "hitspark_gold", "swing_heavy", "hit_slash_light",
                guard_dmg=16.0,
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Cathedral Requiem Smash", (11, 15), 142, 24, 17.0, 0.0,
                0.48, 0.30, 0.125, 430.0, -180.0, True, 245.0,
                (38, -230, 210, 165), ("special_1", "super_art"),
                "slash_gold", "hitspark_gold", "bell_toll", "hit_slash_heavy",
                guard_dmg=36.0, armor_hits=1,
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Ascending Bell Pendulum", (9, 13), 106, 16, 14.0, 0.0,
                0.60, 0.24, 0.100, 165.0, -670.0, False, 185.0,
                (32, -260, 170, 185), ("jump", "special_1", "super_art"),
                "slash_gold", "hitspark_gold", "swing_heavy", "hit_slash_heavy",
                guard_dmg=24.0,
            ),
            "attack_air": MoveData(
                "attack_air", "Meteor Censer Drop", (4, 7), 96, 14, 12.0, 0.0,
                0.42, 0.22, 0.095, 275.0, 220.0, True, 120.0,
                (26, -185, 180, 145), (),
                "slash_gold", "hitspark_gold", "swing_heavy", "hit_slash_heavy",
                guard_dmg=24.0,
            ),
            "special_1": MoveData(
                "special_1", "Requiem Censer Tempest", (7, 17), 158, 28, 19.0, 0.0,
                0.52, 0.31, 0.120, 465.0, -320.0, True, 325.0,
                (22, -220, 225, 165), ("super_art",),
                "bell_shockwave", "hitspark_gold", "bell_toll", "hit_slash_heavy",
                multi_hit=2, guard_dmg=38.0, armor_hits=1,
            ),
            "super_art": MoveData(
                "super_art", "CONSECRATED CATHEDRAL REQUIEM", (14, 24), 300, 54, 0.0, 50.0,
                0.70, 0.38, 0.165, 560.0, -520.0, True, 420.0,
                (26, -245, 265, 205), (),
                "bell_shockwave", "hitspark_gold", "bell_toll", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=3, guard_dmg=55.0,
            ),
        },
    },
    "kang_yeseul": {
        "id": "kang_yeseul",
        "name": "Kang Ye-seul",
        "title": "Crescent Talisman Exorcist",
        "weapon": "Wol-yeongjang (Moon-Crescent Ofuda Staff)",
        "archetype": "Lunar Zoner / Talisman Caster",
        "ai_style": "zoner",
        "stats": {"power": 7, "speed": 7, "reach": 10, "tech": 10},
        "theme_color": (132, 92, 238),
        "accent_color": (255, 214, 118),
        "walk_speed": 274.0,
        "dash_speed": 715.0,
        "jump_vy": -885.0,
        "max_hp": 950,
        "bio": "Elven shrine exorcist of the Broken Moon. With a flick of her enchanted ofuda staff she controls full-screen space via flying Lunar Talisman projectiles and sweeping sacred arcs.",
        "moves": {
            "attack_light": MoveData(
                "attack_light", "Lunar Staff Snap", (4, 6), 50, 8, 10.0, 0.0,
                0.27, 0.17, 0.052, 215.0, 0.0, False, 145.0,
                (40, -185, 175, 85), ("attack_heavy", "attack_launcher", "special_1", "super_art"),
                "slash_violet", "hitspark_violet", "swing_light", "hit_slash_light",
                guard_dmg=10.0,
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Crescent Moon Arc", (8, 12), 108, 17, 16.0, 0.0,
                0.42, 0.26, 0.092, 375.0, -135.0, False, 215.0,
                (42, -220, 215, 145), ("attack_launcher", "special_1", "super_art"),
                "slash_violet", "hitspark_gold", "swing_heavy", "hit_slash_heavy",
                guard_dmg=20.0,
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Ascending Moon-Lotus", (8, 11), 86, 12, 13.0, 0.0,
                0.58, 0.22, 0.082, 155.0, -650.0, False, 175.0,
                (32, -255, 165, 178), ("jump", "special_1", "super_art"),
                "slash_violet", "hitspark_gold", "swing_heavy", "hit_slash_heavy",
                guard_dmg=16.0,
            ),
            "attack_air": MoveData(
                "attack_air", "Descending Lunar Sweep", (4, 7), 76, 10, 11.0, 0.0,
                0.36, 0.20, 0.072, 235.0, 175.0, False, 130.0,
                (28, -178, 180, 120), (),
                "slash_violet", "hitspark_violet", "swing_light", "hit_slash_light",
                guard_dmg=14.0,
            ),
            "special_1": MoveData(
                "special_1", "Lunar Ofuda Volley", (8, 14), 88, 16, 18.0, 0.0,
                0.40, 0.24, 0.065, 310.0, -160.0, False, 60.0,
                (45, -195, 135, 115), ("super_art",),
                "lunar_talisman", "hitspark_gold", "frost_lance", "hit_slash_light",
                guard_dmg=18.0, projectile_speed=760.0, projectile_count=1, projectile_vfx="lunar_talisman",
            ),
            "super_art": MoveData(
                "super_art", "ECLIPSE TALISMAN BARRAGE", (12, 23), 240, 42, 0.0, 50.0,
                0.62, 0.32, 0.125, 480.0, -450.0, True, 90.0,
                (45, -225, 185, 165), (),
                "moon_pierce", "hitspark_gold", "bell_toll", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=2, guard_dmg=34.0,
                projectile_speed=920.0, projectile_count=3, projectile_vfx="lunar_talisman",
            ),
        },
    },
    "shin_ahrin": {
        "id": "shin_ahrin",
        "name": "Shin Ah-rin",
        "title": "Violet Bell-Moon Assassin",
        "weapon": "Ssang-wolryeong (Dual Amethyst Bell Sickles)",
        "archetype": "Acrobatic Dual-Wield / Mixup",
        "ai_style": "assassin",
        "stats": {"power": 8, "speed": 10, "reach": 7, "tech": 9},
        "theme_color": (198, 56, 212),
        "accent_color": (244, 152, 255),
        "walk_speed": 318.0,
        "dash_speed": 855.0,
        "jump_vy": -935.0,
        "max_hp": 930,
        "bio": "Lethal nocturnal kunoichi wielding twin amethyst-edged crescent sickles hung with silver temple bells. She dances through the air with blinding speed and multi-hit cyclone cross-cuts.",
        "moves": {
            "attack_light": MoveData(
                "attack_light", "Violet Crescent Cut", (3, 5), 48, 8, 10.0, 0.0,
                0.26, 0.16, 0.048, 195.0, 0.0, False, 215.0,
                (30, -182, 145, 92), ("attack_heavy", "attack_launcher", "special_1", "super_art"),
                "slash_violet", "hitspark_violet", "swing_light", "hit_slash_light",
                guard_dmg=10.0,
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Twin-Bell Cross Ripper", (7, 11), 108, 17, 15.0, 0.0,
                0.41, 0.25, 0.088, 325.0, -145.0, False, 305.0,
                (32, -210, 170, 138), ("attack_launcher", "special_1", "super_art"),
                "slash_violet", "hitspark_violet", "swing_heavy", "hit_slash_heavy",
                multi_hit=2, guard_dmg=21.0,
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Rising Bell-Moon Fang", (6, 10), 88, 12, 14.0, 0.0,
                0.60, 0.21, 0.082, 140.0, -700.0, False, 225.0,
                (26, -258, 148, 188), ("jump", "special_1", "super_art"),
                "slash_violet", "hitspark_violet", "swing_heavy", "hit_slash_heavy",
                guard_dmg=15.0,
            ),
            "attack_air": MoveData(
                "attack_air", "Phantom Air Cross-Sickle", (4, 7), 78, 11, 12.0, 0.0,
                0.38, 0.20, 0.072, 225.0, 185.0, False, 190.0,
                (24, -172, 158, 132), (),
                "slash_violet", "hitspark_violet", "swing_light", "hit_slash_light",
                multi_hit=2, guard_dmg=15.0,
            ),
            "special_1": MoveData(
                "special_1", "Crescent Bell Cyclone", (6, 18), 142, 24, 19.0, 0.0,
                0.48, 0.27, 0.092, 370.0, -265.0, True, 445.0,
                (20, -205, 192, 148), ("super_art",),
                "slash_violet", "hitspark_violet", "bell_toll", "hit_slash_heavy",
                multi_hit=4, guard_dmg=27.0,
            ),
            "super_art": MoveData(
                "super_art", "PHANTOM BELL-MOON DANCE", (12, 24), 278, 46, 0.0, 50.0,
                0.68, 0.35, 0.140, 520.0, -510.0, True, 540.0,
                (24, -235, 228, 190), (),
                "slash_violet", "hitspark_violet", "bell_toll", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=5, guard_dmg=44.0,
            ),
        },
    },
    "seo_jiyeon": {
        "id": "seo_jiyeon",
        "name": "Seo Ji-yeon",
        "title": "Crescent Vanguard Halberdier",
        "weapon": "Wol-wolgeuk (Silver Crescent Moon Great-Halberd)",
        "archetype": "Armor-Piercing Midrange / Halberd Sweeper",
        "trait": "ARMOR PIERCE",
        "ai_style": "midrange",
        "stats": {"power": 9, "speed": 7, "reach": 10, "tech": 8},
        "theme_color": (82, 134, 240),
        "accent_color": (208, 232, 255),
        "walk_speed": 272.0,
        "dash_speed": 705.0,
        "jump_vy": -865.0,
        "max_hp": 1040,
        "bio": "Vanguard halberdier clad in asymmetric silver crescent plate. Her massive double-headed moon axe cleaves clean through Super Armor and shatters enemy guards at commanding polearm range.",
        "moves": {
            "attack_light": MoveData(
                "attack_light", "Crescent Shaft Snap", (3, 5), 54, 8, 9.0, 0.0,
                0.28, 0.17, 0.055, 225.0, 0.0, False, 175.0,
                (44, -184, 176, 84), ("attack_heavy", "attack_launcher", "special_1", "super_art"),
                "slash_silver_moon", "hitspark_frost", "swing_light", "hit_slash_light",
                guard_dmg=12.0,
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Lunar Guillotine Cleave", (8, 12), 124, 20, 16.0, 0.0,
                0.45, 0.28, 0.105, 375.0, -140.0, False, 255.0,
                (42, -225, 205, 160), ("attack_launcher", "special_1", "super_art"),
                "slash_silver_moon", "hitspark_frost", "swing_heavy", "hit_slash_heavy",
                guard_dmg=28.0, pierce_armor=True,
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Moon-Arc Uppercut", (8, 11), 94, 14, 14.0, 0.0,
                0.60, 0.23, 0.088, 155.0, -660.0, False, 185.0,
                (34, -260, 168, 182), ("jump", "special_1", "super_art"),
                "slash_silver_moon", "hitspark_frost", "swing_heavy", "hit_slash_heavy",
                guard_dmg=18.0,
            ),
            "attack_air": MoveData(
                "attack_air", "Falling Moon Cleave", (4, 7), 84, 12, 12.0, 0.0,
                0.38, 0.21, 0.078, 250.0, 190.0, False, 130.0,
                (28, -178, 178, 136), (),
                "slash_silver_moon", "hitspark_frost", "swing_light", "hit_slash_light",
                guard_dmg=16.0,
            ),
            "special_1": MoveData(
                "special_1", "Lunar Halberd Tempest", (7, 17), 146, 26, 18.0, 0.0,
                0.48, 0.29, 0.105, 435.0, -290.0, True, 355.0,
                (26, -215, 224, 162), ("super_art",),
                "slash_silver_moon", "hitspark_frost", "frost_lance", "hit_slash_heavy",
                multi_hit=2, guard_dmg=32.0, pierce_armor=True,
            ),
            "super_art": MoveData(
                "super_art", "ECLIPSE GUILLOTINE EXECUTION", (14, 24), 280, 48, 0.0, 50.0,
                0.68, 0.36, 0.145, 540.0, -500.0, True, 450.0,
                (28, -242, 260, 198), (),
                "moon_pierce", "hitspark_frost", "frost_lance", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=3, guard_dmg=46.0, pierce_armor=True,
            ),
        },
    },
    "song_haeun": {
        "id": "song_haeun",
        "name": "Song Ha-eun",
        "title": "Frost-Swan Fan & Jian Duelist",
        "weapon": "Cheong-geom (Jian Sword) & Bing-seon (Crane War-Fan)",
        "archetype": "Graceful Wuxia Duelist / Wind-Fan Zoning",
        "trait": "FROST GALE",
        "ai_style": "zoning",
        "stats": {"power": 7, "speed": 9, "reach": 9, "tech": 10},
        "theme_color": (86, 178, 248),
        "accent_color": (214, 244, 255),
        "walk_speed": 302.0,
        "dash_speed": 770.0,
        "jump_vy": -900.0,
        "max_hp": 940,
        "bio": "Aristocratic frost-swordstress pairing a straight Oriental Jian with a crane-painted folding war-fan. She controls neutral with razor frost-gale projectiles before finishing foes in a swirling tempest dance.",
        "moves": {
            "attack_light": MoveData(
                "attack_light", "Frost Needle Thrust", (4, 6), 48, 8, 10.0, 0.0,
                0.27, 0.17, 0.050, 200.0, 0.0, False, 195.0,
                (40, -182, 165, 84), ("attack_heavy", "attack_launcher", "special_1", "super_art"),
                "slash_azure_fan", "hitspark_frost", "swing_light", "hit_slash_light",
                guard_dmg=10.0,
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Crane-Wing Cross-Slash", (7, 11), 106, 16, 15.0, 0.0,
                0.41, 0.25, 0.088, 330.0, -145.0, False, 275.0,
                (36, -212, 188, 140), ("attack_launcher", "special_1", "super_art"),
                "slash_azure_fan", "hitspark_frost", "swing_heavy", "hit_slash_heavy",
                multi_hit=2, guard_dmg=20.0,
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Rising Swan Arc", (7, 10), 86, 12, 14.0, 0.0,
                0.60, 0.22, 0.080, 145.0, -685.0, False, 205.0,
                (30, -258, 158, 182), ("jump", "special_1", "super_art"),
                "slash_azure_fan", "hitspark_frost", "swing_heavy", "hit_slash_heavy",
                guard_dmg=15.0,
            ),
            "attack_air": MoveData(
                "attack_air", "Falling Swan Slice", (4, 7), 76, 10, 12.0, 0.0,
                0.38, 0.20, 0.070, 225.0, 185.0, False, 160.0,
                (26, -172, 168, 128), (),
                "slash_azure_fan", "hitspark_frost", "swing_light", "hit_slash_light",
                guard_dmg=14.0,
            ),
            "special_1": MoveData(
                "special_1", "Frost-Fan Crescent Gale", (8, 14), 102, 20, 16.0, 0.0,
                0.42, 0.24, 0.080, 320.0, -140.0, False, 140.0,
                (44, -195, 160, 130), ("super_art",),
                "slash_azure_fan", "hitspark_frost", "frost_lance", "hit_slash_light",
                guard_dmg=18.0, projectile_speed=760.0, projectile_count=1, projectile_vfx="proj_frost_gale",
            ),
            "super_art": MoveData(
                "super_art", "SWAN-LOTUS TEMPEST DANCE", (8, 22), 268, 44, 0.0, 50.0,
                0.66, 0.35, 0.140, 515.0, -505.0, True, 495.0,
                (26, -234, 232, 188), (),
                "slash_azure_fan", "hitspark_frost", "frost_lance", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=5, guard_dmg=40.0,
                projectile_speed=820.0, projectile_count=2, projectile_vfx="proj_frost_gale",
            ),
        },
    },
    "kwon_yoojin": {
        "id": "kwon_yoojin",
        "name": "Kwon Yoo-jin",
        "title": "Venom Mantis Cyber-Assassin",
        "weapon": "Dok-dangnang (Dual Forearm Mantis Tonfa-Blades)",
        "archetype": "Hyper-Speed Rushdown / Blink Cross-Up & Venom",
        "trait": "BLINK + VENOM",
        "ai_style": "rushdown",
        "stats": {"power": 8, "speed": 10, "reach": 7, "tech": 10},
        "theme_color": (128, 242, 54),
        "accent_color": (214, 255, 148),
        "walk_speed": 334.0,
        "dash_speed": 855.0,
        "jump_vy": -935.0,
        "max_hp": 900,
        "bio": "Cyber-occult viper wielding dual forearm mantis tonfa-blades etched with emerald venom circuits. She blinks straight through enemy guards for deadly cross-ups that leave festering Venom Marks.",
        "moves": {
            "attack_light": MoveData(
                "attack_light", "Mantis Snap Jab", (3, 5), 46, 7, 10.0, 0.0,
                0.25, 0.16, 0.044, 180.0, 0.0, False, 220.0,
                (28, -178, 134, 88), ("attack_heavy", "attack_launcher", "special_1", "super_art"),
                "slash_venom", "hitspark_jade", "swing_light", "hit_slash_light",
                guard_dmg=10.0,
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Venom X-Scissor Rend", (7, 11), 102, 16, 15.0, 0.0,
                0.40, 0.24, 0.084, 305.0, -140.0, False, 305.0,
                (30, -206, 162, 134), ("attack_launcher", "special_1", "super_art"),
                "slash_venom", "hitspark_jade", "swing_heavy", "hit_slash_heavy",
                multi_hit=2, guard_dmg=21.0,
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Viper Rising Uppercut", (6, 10), 84, 12, 14.0, 0.0,
                0.60, 0.21, 0.078, 135.0, -705.0, False, 225.0,
                (24, -258, 142, 186), ("jump", "special_1", "super_art"),
                "slash_venom", "hitspark_jade", "swing_heavy", "hit_slash_heavy",
                guard_dmg=15.0,
            ),
            "attack_air": MoveData(
                "attack_air", "Mantis Dive Shred", (4, 7), 74, 10, 12.0, 0.0,
                0.38, 0.19, 0.068, 220.0, 190.0, False, 195.0,
                (22, -170, 148, 128), (),
                "slash_venom", "hitspark_jade", "swing_light", "hit_slash_light",
                multi_hit=2, guard_dmg=14.0,
            ),
            "special_1": MoveData(
                "special_1", "Venom Blink Cross-Slash", (5, 19), 132, 22, 19.0, 0.0,
                0.46, 0.26, 0.088, 340.0, -230.0, True, 445.0,
                (22, -202, 184, 138), ("super_art",),
                "slash_venom", "hitspark_jade", "dash_whoosh", "hit_slash_heavy",
                multi_hit=3, guard_dmg=24.0, blink_dash=True, venom_sec=2.8,
            ),
            "super_art": MoveData(
                "super_art", "EMERALD MANTIS GUILLOTINE", (12, 24), 272, 44, 0.0, 50.0,
                0.68, 0.34, 0.135, 515.0, -525.0, True, 550.0,
                (24, -232, 224, 188), (),
                "slash_venom", "hitspark_jade", "frost_lance", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=5, guard_dmg=42.0, venom_sec=4.0,
            ),
        },
    },
    "lim_dohee": {
        "id": "lim_dohee",
        "name": "Lim Do-hee",
        "title": "Crimson Lotus Spear Valkyrie",
        "weapon": "Hyeol-chang (Crimson War-Spear) & Back-Quiver Iron Javelins",
        "archetype": "Long-Reach Lancer / High-Speed Javelin Hybrid",
        "trait": "SPEAR + JAVELIN",
        "ai_style": "footsies",
        "stats": {"power": 9, "speed": 8, "reach": 10, "tech": 8},
        "theme_color": (228, 48, 52),
        "accent_color": (255, 198, 126),
        "walk_speed": 292.0,
        "dash_speed": 750.0,
        "jump_vy": -895.0,
        "max_hp": 980,
        "bio": "Fierce crimson-haired spear valkyrie carrying a quiver of feathered iron javelins. She skewers foes from extreme lance distance and punishes retreat with blazing javelin volleys.",
        "moves": {
            "attack_light": MoveData(
                "attack_light", "Crimson Needle Thrust", (3, 5), 52, 8, 9.0, 0.0,
                0.27, 0.16, 0.052, 215.0, 0.0, False, 195.0,
                (48, -182, 188, 78), ("attack_heavy", "attack_launcher", "special_1", "super_art"),
                "slash_valkyrie", "hitspark_crimson", "swing_light", "hit_slash_light",
                guard_dmg=10.0,
            ),
            "attack_heavy": MoveData(
                "attack_heavy", "Blood-Lotus Cleave", (8, 11), 112, 17, 15.0, 0.0,
                0.42, 0.25, 0.092, 355.0, -130.0, False, 270.0,
                (48, -218, 218, 134), ("attack_launcher", "special_1", "super_art"),
                "slash_valkyrie", "hitspark_crimson", "swing_heavy", "hit_slash_heavy",
                guard_dmg=22.0,
            ),
            "attack_launcher": MoveData(
                "attack_launcher", "Valkyrie Pole-Vault Lift", (7, 10), 88, 12, 13.0, 0.0,
                0.59, 0.22, 0.082, 145.0, -675.0, False, 200.0,
                (38, -258, 172, 180), ("jump", "special_1", "super_art"),
                "slash_valkyrie", "hitspark_crimson", "swing_heavy", "hit_slash_heavy",
                guard_dmg=16.0,
            ),
            "attack_air": MoveData(
                "attack_air", "Diving Spear Skewer", (4, 7), 78, 11, 11.0, 0.0,
                0.37, 0.19, 0.072, 235.0, 185.0, False, 155.0,
                (34, -176, 192, 120), (),
                "slash_valkyrie", "hitspark_crimson", "swing_light", "hit_slash_light",
                guard_dmg=15.0,
            ),
            "special_1": MoveData(
                "special_1", "Crimson Javelin Throw", (8, 14), 108, 20, 16.0, 0.0,
                0.42, 0.24, 0.082, 340.0, -150.0, False, 150.0,
                (42, -196, 168, 122), ("super_art",),
                "slash_valkyrie", "hitspark_crimson", "swing_heavy", "hit_slash_heavy",
                guard_dmg=20.0, projectile_speed=940.0, projectile_count=1, projectile_vfx="proj_javelin",
            ),
            "super_art": MoveData(
                "super_art", "VALKYRIE BLOOD-RAIN BARRAGE", (15, 24), 274, 46, 0.0, 50.0,
                0.67, 0.35, 0.142, 525.0, -505.0, True, 485.0,
                (38, -234, 268, 186), (),
                "slash_valkyrie", "hitspark_crimson", "bell_toll", "hit_slash_heavy",
                invulnerable=True, is_super=True, multi_hit=3, guard_dmg=42.0,
                projectile_speed=980.0, projectile_count=3, projectile_vfx="proj_javelin",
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
            projectile_speed=_m.projectile_speed * K,
            hitbox=(int(_ox * K), int(_oy * K), int(_w * K), int(_h * K)))

ROSTER_ORDER = [
    "baek_yeonhwa",
    "yoon_seolrin",
    "han_chaeryeon",
    "ryu_seolah",
    "kang_yeseul",
    "shin_ahrin",
    "seo_jiyeon",
    "song_haeun",
    "kwon_yoojin",
    "lim_dohee",
]
