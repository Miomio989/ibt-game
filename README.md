v0.00.0.7:
- Roster Expansion (+4 new playable Korean female fighters -> 6 fighters total) & Characters v7 base upgrades:
  - Base SubD Anatomy, Face & Garment Kit v2 (`dev-resources/pipeline/mesh_subd.py`, `char_v5.py`, `garment_kit.py`): fixed deltoid/axilla shoulder skinning seam in T-pose & combat swings, refined feminine thigh/knee/calf S-curve & oval-heart jawline, added double-eyelid crease & delicate PaintTool SAI cheek blush hatching, added sculpted pointed anime elf ears & hoop/crescent earring options, polished Baek Yeon-hwa's choker/bangs and Yoon Seol-rin's bangs/swallowtail silhouette, and extended Garment Kit v2 with double-layer pencil skirt, multi-tier scalloped Victorian lace skirt/train, and furisode kimono sleeve builders.
  - 4 brand-new high-poly Catmull-Clark SubD fighters (`dev-resources/pipeline/char_v7_roster.py`) from `concept/characters.zip`, exported to `dev-resources/models/<id>/` (.glb/.obj/.mtl/skeleton_rig.json/textures), baked into full 17-animation asymmetric Left & Right mocap-v1 sprite sheets + PaintTool SAI portraits (`assets/sprites/<id>/`), with textured in-game T-pose previews added to `./visual-preview/`:
    - Han Chae-ryeon (`concept/3.png`, Jade Talon Arbiter): emerald-black bob & rat-tail braid, crisp tailored white shirt with steel collar chain & rolled 3/4 cuffs, black pencil skirt, sheer tights, dual articulated runic titanium claw gauntlets (fast Wing-Chun/Bajiquan rushdown & 4-hit Jade Fang Flurry).
    - Ryu Seol-ah (`concept/4.jpg`, Porcelain Requiem Bell-Maiden): champagne-platinum bob & ruffled Victorian bridal lace headdress, boned ivory lace corset dress, multi-tier scalloped high-low cathedral train, white thigh-high stockings & laced boots, massive Gothic Rose-Window Cathedral Censer-Mace (high-HP armored bruiser & guard crusher).
    - Kang Ye-seul (`concept/6.jpg`, Crescent Talisman Exorcist): pointed elf ears, golden crescent hair clip, midnight-plum ultra-long hime-cut hair, off-shoulder ivory & indigo-gold brocade priestess robes with furisode sleeves & slit train, asymmetric single left-leg dark-plum thigh-high stocking, runic wood Crescent-Moon Staff with 3 hanging Ofuda talismans (zoning & real Lunar Ofuda projectile caster).
    - Shin Ah-rin (`concept/7.jpg`, Violet Bell-Moon Assassin): fluffy ruby high ponytail with gothic black bow, royal-plum halter corset leotard, leather cross-harness & asymmetric left garter strap, opera gloves, sheer thigh-highs, true dual-wield glowing amethyst-silver Crescent Bell Sickles with hanging temple bells (ultra-mobile mixup & multi-hit cyclone assassin).
- Motion & Choreography v2 (`dev-resources/pipeline/motion_chars.py`, `motion_kit.py`): added dual-wield & one-handed stance support and generated 68 new zero-foot-slide mocap-v1 JSON + BVH animations (`dev-resources/motion/<id>/`) with 0 QC warnings across all four new fighters.
- Combat Mechanics, VFX, Stage Presentation & 6-Fighter UI (`dev-resources/pipeline/build_vfx.py`, `game/`):
  - Added 8 new premultiplied-alpha Chinese-MMO combat VFX sheets (`slash_jade/gold/violet`, `hitspark_jade/gold/violet`, `lunar_talisman`, `just_parry` -> 16 total in `assets/vfx/vfx.json`) and eliminated additive square-box artifacts across all VFX sheets.
  - Deepened arcade fighting mechanics (`game/constants.py`, `fighter.py`, `engine.py`, `stage_vfx.py`): Just Guard / Perfect Parry (<0.16s window -> 0 chip, +14 Tension, golden lotus burst & frame advantage), Counter-Hit (+22% dmg, extra hitstop & crimson flash), Super Armor (Ryu Seol-ah heavy/special absorbs 1 hit), Guard Gauge & Guard Crush dizzy shatter, real moving Projectiles with projectile-vs-projectile clashes (Kang Ye-seul Ofuda Volley & Eclipse Barrage), Stylish Combo Rank (C..SSS), floating combat callouts, and archetype-aware fighting AI.
  - Final in-game graphics polish: live wet-floor mirror reflections of fighters on reflective/flooded stages (`gopuram_tidal_flats`, `rain_chapel_black_lotus`, `drowned_banyan_shrine`, `lotus_rose_sanctum`, `jade_chain_throne`), double-ring dynamic contact shadows, cinematic atmospheric edge vignette, and dynamic stage names in round intros.
  - Upgraded UI (`game/ui.py`, `assets_loader.py`): dynamic 6-fighter loader, 6-fighter Character Select screen with bottom roster portrait strip, live asymmetric idle previews & PWR/SPD/RCH/TCH stat bars, rotating 6-heroine Title Screen, expanded Controls & Mechanics modal, Guard Gauge bars, Stylish Rank display, and BGM now-playing badge.

v0.00.0.6:
- Characters v6.1 - 2D graphics & animation quality audit (garments, cloth solver, cel terminator, bows, previews):
  - Audit findings (T-pose, close-ups, side/back views and sampled game frames): both skirts were open single-sided cones whose top edge floated at hip radius (a flat "lid" over the corset/blazer), had zero hem thickness (paper-doll in profile), pleats of only +-1.2 cm, and a hard seam against the garment above; Baek's train was a flat grid whose ragged edge was faked with alpha noise; bows were flat unshaded clip-art red; the patent belt first tried here produced a blown-out glare patch (caught in review, switched to matte satin).
  - Root cause in the pipeline: `_solve_cloth_hair_collisions` (`engine3d.py`) ran Laplacian relaxation on absolute positions, which averaged every authored pleat/fold away in all animation frames. Relaxation now smooths only the simulated displacement from the authored pose (detail-preserving), so folds survive in motion.
  - New `dev-resources/pipeline/garment_kit.py` (the standard for all future garments): torso-profile-aware skirts that hug the waist and flare in metres, ONE continuous double-layer surface (outer shell -> rolled hem lip -> inner lining) that the cloth solver keeps welded, per-vertex AO in pleat valleys plus a contact shadow under the jacket/belt, bevelled waist belt that hides the seam, and a tapered-shard train builder (geometry-cut silhouette instead of alpha noise).
  - Baek Yeon-hwa: godet-folded asymmetric black skirt with belt + gold buckle, 11-shard two-layer tattered crimson train, shaded silk bows (new `crimson_bow` material, knot/loop/tail fold AO), matte puff sleeve (roughness 0.66 instead of plastic smears). Yoon Seol-rin: 20 real knife pleats (up to 3.6 cm deep at the hem, calm under the blazer), lined rolled hem, contact shadow under the blazer hem, rippled swallowtail coattails moved outside the pleats (no poke-through) with the centre vent closed.
  - Renderer (`anime_renderer.cpp`): cel terminator raised for body skin (0.38-0.48 -> 0.50-0.58), cloth (0.32-0.42 -> 0.43-0.51) and hair (0.32-0.43 -> 0.40-0.49), so form shadows read as graphic shapes instead of everything sitting in the lit band.
  - Re-baked both fighters end-to-end from mocap-v1 (608 / 602 frames, left + right sheets), refreshed GLB/OBJ, cut-in/HUD portraits and the T-pose renders in `./visual-preview/` (old renders replaced in place; stage renders untouched).
  - Known remaining items for the next session: stylised gloved hands still taper to needle fingers, puff-sleeve silhouette is still a lumpy blob, hair strands lack a painted highlight ring on the dark half, back-hair tips poke out in extreme T-pose arm raises.

v0.00.0.6:
- Characters v5 (unified SubD anatomy, template-exact faces, 3-tier Pixiv hair, PBD cloth/hair physics, mocap-v1 sprites & PaintTool SAI portraits):
  - Unified watertight Catmull-Clark Subdivision Surface female anime body topology (`dev-resources/pipeline/mesh_subd.py`): single continuous polygonal mesh seamlessly bridging neck, clavicles, shoulders/axilla, arms, palms/fingers, sculpted torso/bust/waist, pelvic saddle, thighs, knees, calves, and arched footwear (zero detached limb primitives, zero shoulder intersections).
  - Exact `concept/face-stylization-template.png` facial & cranial sculpting (`dev-resources/pipeline/char_v5.py`): C2-smooth egg-heart front/3/4 jawline, upturned-nose side-profile contour, detailed anime ears, and 2048px PaintTool SAI face painter (7-layer jewel irises, horizontal winged lashes, open airy lower rim, delicate nose tick, refined gradient lips, authentic pained hurt expression, and brows-through-bangs ILM channel).
  - 3-tier silky Pixiv layered anime hair with unified crown-dome normals, clean brushstroke hair textures, seamless side-profile hairline coverage, sweeping asymmetric gothic wolf-cut (Baek Yeon-hwa, `concept/1.png`) and silky curtain hime-cut (Yoon Seol-rin, `concept/2.jpg`), plus precision surface-fitted 3D blazer collar, shirt V-placket, peak lapels, silk tie, sweetheart bustier, Victorian puff sleeve, 3-tier tattered crimson train, and gilded temple-bell scythe head.
  - Renderer v5 (`dev-resources/pipeline/anime_renderer.cpp`) & Engine (`dev-resources/pipeline/engine3d.py`): directional hair-on-forehead anime shadow map, eyebrows-through-bangs stylistic ghosting, matte-porcelain skin shading, graphic patent-leather slash highlights, volume-preserving Dual-Quaternion Skinning (DQS), and PBD gravity-drape + velocity-ripple + multi-capsule collision cloth/hair solver.
  - Sprite Baker v5 (`dev-resources/pipeline/bake_v2.py`) & Runtime Sync (`game/constants.py`, `game/fighter.py`): baked all 17 animations for both fighters (608 frames Baek / 602 frames Yoon, up to 32f) directly from `dev-resources/motion/` mocap-v1 data in both left & right directions with exact 0.0-pixel-slide `root_dx` locomotion, synced attack active frames, refreshed high-poly `.glb`/`.obj`/textures, refreshed PaintTool SAI cut-in & HUD portraits, and refreshed `./visual-preview/` T-pose renders.

v0.00.0.6:
- Stages 2-8 added (all seven remaining references of concept/stages.zip): Ribcage of the Ember Colossus (lava cavern), Drowned Shrine of the Thousand Roots (banyan swamp), Gopuram of the Tidal Mirror (sunset tidal flat), Skyfall Agora (floating marble ruins + eclipse), Lantern Bazaar of the Broken Moon (cliff night market), Rain Chapel of the Black Lotus (flooded chapel, vector stained glass), Throne Hall of Jade Chains (skull throne, green fire).
- Every stage is built from scratch (no reference image is read or reused) as 6 parallax layers moving at different speeds (sky 0.04 / far 0.12 / mid 0.34 / row 0.68 / floor 1.0 / foreground 1.38) with the project's 4-step technique: 3D base geometry render -> vector details (SVG) -> real bristle-stroke digital brush painting -> post-production; plus animated sheets (flames, candles, mist, god-rays, heat glow) and per-stage particles (embers, ash, fireflies, rain, motes, petals).
- New shared pipeline: dev-resources/pipeline/stage_kit.py (Stage object, materials, fx sheets, wet-floor reflections, previews), stage_props.py (3D prop library) and build_stage_02..08 scripts; 3D bases stored as GLB in dev-resources/stages/<id>/ with their vector SVGs.
- Game: stage-driven loader (stage.json v2: layers, overlays, emitters, particles), new Stage Select screen (live parallax preview, thumbnails, RANDOM) between fighter select and the match.
- visual-preview/ now holds one in-game render per stage (8 stages) next to the two character T-poses.

v0.00.0.6:
- Soundtrack session (music only): +4 new full-length tracks, all techno-first - "Neon Meridian" (progressive techno, 124 BPM, A minor -> B minor), "Hellgate Protocol" (hard techno / industrial, 148 BPM, F# Phrygian -> G minor), "Neon Pursuit" (breakbeat / big-beat, 132 BPM, D minor -> F minor), "Aurora Gate" (techno-trance, 138 BPM, B minor -> D major Canon break -> C# minor); 8 tracks in total (2:10-2:50 each, seamless loops).
- Remaster / postproduction of the 4 existing tracks: re-rendered from their composers with the traditional-instrument models replaced by synth voices at the same notes (the identity is techno, not "asian exotic"), and mastered with the new Mastering v4 (loop-safe auto match-EQ, multiband dynamics, exciter, mono-bass M/S imaging, 4x-oversampled true-peak limiter, BS.1770 loudness targeting, TPDF dither). Fixed inter-sample overs (+0.55 / +0.42 / +0.23 dBTP -> all tracks now -1.15 dBTP) and matched loudness across the OST (-10.8 .. -12.0 LUFS).
- Game: fight music is a no-repeat shuffle bag over 7 tracks, menus alternate between Obsidian Moonrise and Neon Meridian; AudioManager.now_playing() exposes the track title. Dev tools: ost_master4.py, ost_kit5.py, compose_ost5-8.py, remaster_ost.py, extended ost_analyze.py (LUFS, true-peak, tonal deviation).

v0.00.0.5:
- The very basic implementation. It doesn't follow the quality standards of the project yet, so the improvements are required to raise the project to the professional game development standards, as per the design direction and the constraints.

[Important: do NOT change anything below this line in the following document.]

# Project summary:

This repository contains a videogame development project.
**Name:** Immortal Blades Tournament
**Genre:** Fighting, 2D
**Language:** English only
**Source code langage:** Python 3.10.0, PyGame
**Technical details:** the engine uses 2D raster sprites (3D model base -> rendered animated sprites and vfx; the sprites are stored in efficiently-organized sheets while the 3D data is development-only resources). The rendered models are looking authentically in anime style, with the exact artistic style and shading as the typical artworks from Pixiv, Danbooru/Gelbooru or Zerochan. The in-game characters' sprites are rendered in both directions (leftward and rightward) to handle asymmetrical designs properly (e.g. when the weapon is held in right hand, it shall stay in right hand and not "magically switch" the hand holding it). The backgrounds are stored in raster, but are created with a mixture of tools: very basic 3D geometry built as a primary step, the vector tools as the secondary for fine work on shapes and details, then digital painting technique (simulation of brushwork with Wacom tablet - textured brush strokes, digital simulation of oil/acrylic/watercolor painting technique, etc) applied as a tertiary step for most complicated tasks, to work on the fine details; any kind of postproduction can also be applied. Some parts of the backgrounds can also be animated, with moving parts (stored as frame sheets on their own, applied seamlessly onto background).
**Target audience**: Console gamers, Mobile gamers, Hardcore gamers (like those who likes Dark Souls or Ghosts'n'Goblins type of a game), Userbase in Japanese and South Korean market, adult men, otaku, anime fans, Visual Novel (VN) and Eroge games players, gacha gamers. Rating is R18+ (realistic depiction of combat scenes, though no explicit/full nudity).
**Production quality standards:** Same as in Tecmo Koei, Team Ninja, SNK Playmore, Kojima Production, FROM SOFTWARE, Square Enix, Konami, Square Enix, Capcom, Sega. This project is considered AAA-tier, with high budget, and shall be treated as such in terms of extra effort and quality checks put in every part of the development.
**System requirements and optimization:** Suitable for low-end systems such as a laptop with Mobile Intel 4 Series Express Chipset, or an old Android smartphone/Android tablet (but this specific version shall stay PC-oriented without mobile/touch controls).
**Target resolution:** 1366x768, on landscape aspect ratio; characters' size on screen: like in SSF4.
**Size constraints:** not more than 3 GB stored in the repository.
**Launching from:** ibt.py, as the main file (assuming the OS has Python installed)
**Extra resources in the repository:** 1) The base 3D models, textured and rigged (not a part of the game but as development resources) with any other related data that is not a part of game resources, 2) The concepts (references and key artworks, serving as a reference of visual designs only)
**Current Implementation:** Minimal, with just two modes: Player vs CPU, CPU vs CPU; up to 17 characters, up to 8 stages in total. The implementation can be described as a demo version of a larger project, or a free distributed version of shareware videogame.


# Developer's memo:

The game is old-school (90s-2000s) mixed with modern Asian gamedesign, is arcade-style, console-style (PS3, PS Vita, Nintendo 3DS, Wii U) 2d fighting game. Technical implementation is close to KOF 13 (sprites rendered from 3D models).
Graphics are 2d, but implemented via render of 3D hi-poly models; the rendered sprites are saved as assets with all the textural, using shaders for anime-illustration look. Make sure the sprites look can't be distinguished from artworks from Pixiv, danbooru, etc.
For the base 3d models, use also normal maps, displacement maps, etc. - any means for accurate anime stylization.
All the base models and textures are to be saved in projects repo for later changes/adjustments.
Importantly, for animation:
- Make sure it is physically accurate! No gliding feet, etc.
- Save as many as frames as it takes, to keep the timings reasonable. For the longest animations, up to 32 frames is allowed.
The VFX resembles those from China-made videogames (online MMO, mobile games etc).
The characters artstyle must feature smooth and vibrant shading, with expressive specular highlights to read shapes better. Use smartly the colors, temperature, etc.
The animations shall also reflect distinctive personalities and manners, with charisma and body language.
The outline shall be artistically implemented (dynamical weight) very thin and barely visible: it is shading what reads.

**Overall resemblances:** Blaz Blue, Melty Blood, Samurai Shodown, KOF (but it's armed/melee combat, not unarmed)
**Combat styles/moves:** Inspired by DMC3, Bayonetta, Ninja gaiden Sigma, all for perfect choreography. The facial animation must be considered too, with anime-ish expressiveness
**Weapons:** can be katanas, jian, longswords, rapiers, sabres, scythes, spears, staves etc, can be dual-wield; can have secondary ranged (e.g. a small crossbow)
**The setting, lore, overall design universe:**Vampire: The Masquerade Bloodlines (for modern setting with mystical elements), Hellgate: London, E.Y.E: Divine Cybermancy (for cyberpunk + mystical), Shin Megami Tensei (NOT Persona, just SMT). Additionally, art direction is based on artistic juxtapositions: vibrant vs bleak, bright vs dark, etc., as per best practices in visual arts.
**Character design principles:** The characters are all female. Anime-stylized face and overall anime stylization combined with accurate anatomy. The sprites has accurate and authentic anime/illustrated look. Designs are: Oriental + Gothic; various types of fighters but all are 'oriental + anime style + gothic' more or less. Oriental includes diverse and mixed influences of various Asian cultures and aesthetical directions: buddhist, taoist, hindu etc., all implemented in a gothic-stylized way. Fanservice part of design includes specific items in attire: thighhighs or tights, above-elbow length gloves, thigh-high boots, high heels etc., think of it as the approach from Dead or Alive, Azur Lane etc.; additionally, the overall aesthetics has a mild influence by Frazetta and Boris Vallejo tarot designs, or by retro/80s/90s anime aesthetic in general.
**The art direction:** Both dark-gothic and vibrant, like it were implemented in Heretic (1994) and Hexen (by Raven Software); designs also mildly influenced by Dark Souls (FROM SOFTWARE), so it's generally has a feel of a serious and dark universe, NOT oversweetened and NOT sanitized. The designs also has the feel of 80s-90s anime and old VNs.
**Soundtrack:** Implement the tracks as a professional, creative, senior-level composer and DJ, making it studio-quality, production-ready.
Do the work to the production standards, craftsmanship and quality-control level of:
- Daft Punk
- Frank Klepacki
- Lazerhawk
What to emulate: Their melodic craft, arrangement density, sound-design detail and mix-and-master quality; Every section should have a purpose; nothing is a placeholder loop.
Sample rate: 44.1 kHz, 16- or 24-bit stereo.
The overall idea of the game soundtrack: it is amazing, mindblowing, hypnotizing, captivating tracks of the following genres: breakbeat, progressive techno, techno-trance, rave, hard techno.
Comparable existing products (to study them and NOT to clone them): Frank Clepacki (e.g. C&C OSTs) — borrow: the rhythmical, repeating parts with hypnotizing effects; Quake III Arena OST (e.g. Frontline Assembly, Sonic Mayhem) — borrow: approach to hard, aggressive, brutal techno; Payday 2 Beta ost (assault tracks especially), Tekken 6 Synthetic Pulse OST, Vocaloid Techno music producers (such as AVtechNO or Wowaka, though your current project has none of vocal), the rhythmical Touhou Project BGMs, and the like.
It shall be designed/composed exactly as a soundtrack for a game (Action game / Fighting game)
Features of the soundtrack:
- It is looped for the game
- A variety of distinct sections (A, B, bridge, etc.) with clear transitions
- A memorable lead melody / motif that returns in varied form
- Harmony with at least one deliberate modulation or reharmonisation
- Drums / percussion with humanised timing and velocity
- Bass line that locks with the groove
- Stereo image: pads wide, bass and kick centred
Length: varied, in range between 1 and 4 minutes.
Instrumentation: whatever goes for the idea. No vocal.
Sound design: warm, slightly detuned oscillators, filter envelopes, subtle reverb and delay sends.
Music theory respected: rhythmic variety, phrase lengths in 4 / 8 / 16 bars. Velocity, timing and filter automation so nothing sounds mechanical. Proper gain staging, EQ separation and bus compression. Fade-in/out and click-free edits (zero-crossing or short crossfades). In terms of the theory mastery, knowledge and approach: inspiration from the classical music, from traditional/folk music etc., applying and adjusting the best practices seamlessly for the composition of the target genre.

