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

