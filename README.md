v0.00.0.1:
- Initial playable demo build launched via `ibt.py` (Python 3.10+, PyGame, 1366x768 @ 60 FPS) supporting Player vs CPU and CPU vs CPU modes.
- Restored intact `concept/characters.zip` archive from repository history.
- Built custom C++ NPR anime cel-shading 3D renderer (`dev-resources/pipeline/anime_renderer.cpp`) and Python hi-poly 3D sculpting, skeletal rigging, normal/displacement/specular map baking, GLB/OBJ export, and dual-direction sprite-sheet pipeline.
- Implemented playable fighter **Baek Yeon-hwa** (*Crimson Bell Reaper*, based on `concept/characters.zip -> 1.png`): 30-bone rigged 3D base model (`dev-resources/models/baek_yeonhwa/`), 17 choreographed combat animations rendered separately for both Right-facing and Left-facing 3D orientations (404 asymmetric sprites, non-gliding foot-pinned walk cycles, multi-expression anime faces), HUD/Versus portraits, and visual previews in `./visual-preview/`.
- Implemented playable fighter **Yoon Seol-rin** (*Obsidian Glaive Arbiter*, based on `concept/characters.zip -> 2.jpg`): 30-bone rigged 3D base model (`dev-resources/models/yoon_seolrin/`), 17 choreographed combat animations rendered separately for both Right-facing and Left-facing 3D orientations (404 asymmetric sprites, non-gliding foot-pinned walk cycles, multi-expression anime faces), HUD/Versus portraits, and visual previews in `./visual-preview/`.
- Implemented Stage 1 **Sanctum of the Crimson Lotus Rose** (based on `concept/stages.zip -> sheet-01.jpg`) using the 3-step art pipeline (3D base geometry OBJ/GLB -> SVG vector Gothic-Lotus rose window tracery -> digital painting brushwork & post-production) plus seamless animated background sheets (volumetric god-rays, sacred temple braziers, drifting incense embers & crimson petals) and 4-panel breakdown in `./visual-preview/`.
- Created 8 Oriental-Gothic MMO-style combat VFX sprite sheets (crimson scythe & frost-moon calligraphic slash arcs, lotus/star hitsparks, Taoist/Buddhist sacred mandala guard shield, Crimson Bell Toll shockwave, Frost-Moon piercing lance, and Overdrive flame aura).
- Composed, mixed, and mastered studio-quality seamless-loop soundtrack `assets/audio/ost_crimson_sanctum.wav` (*Sanctum of Immortal Blades — Crimson Pulse*, 44.1 kHz, 16-bit stereo, 138 BPM, 80 bars / ~2m19s, breakbeat/progressive/hard-techno with Korean modal & Baroque counterpoint and F-minor bridge modulation) plus 12 combat and UI SFX WAVs.
- Implemented core 2D fighting engine (`game/`): hitboxes/hurtboxes, chain-cancel combos, air launchers, hitstop, screen shake, Sacred Mandala guard, Tension/Overdrive Super Arts with portrait cut-ins, multi-behavior fighting AI, Oriental-Gothic HUD, Title Screen, Character Select, Versus Splash, and Controls overlay.

[Important: do NOT change anything below this line in the following document.]

# Project summary:

This repository contains a videogame development project.
**Name:** Immortal Blades Tournament
**Genre:** Fighting, 2D
**Language:** English only
**Source code langage:** Python 3.10.0, PyGame
**Technical details:** the engine uses 2D raster sprites (3D model base -> rendered animated sprites and vfx; the sprites are stored in efficiently-organized sheets while the 3D data is development-only resources). The rendered models are looking authentically in anime style, with the exact artistic style and shading as the typical artworks from Pixiv, Danbooru/Gelbooru or Zerochan. The in-game characters' sprites are rendered in both directions (leftward and rightward) to handle asymmetrical designs properly (e.g. when the weapon is held in right hand, it shall stay in right hand and not "magically switch" the hand holding it). The backgrounds are stored in raster, but are created with a mixture of tools: very basic 3D geometry built as a primary step, the vector tools as the secondary for fine work on shapes and details, then digital painting technique (simulation of brushwork with Wacom tablet) applied as a tertiary step for most complicated tasks; any kind of postproduction can also be applied. Some parts of the backgrounds can also be animated, with moving parts (stored as frame sheets on their own, applied seamlessly onto background).
**Target audience**: Console gamers, Mobile gamers, Hardcore gamers (like those who likes Dark Souls or Ghosts'n'Goblins type of a game), Userbase in Japanese and South Korean market, adult men, otaku, anime fans, Visual Novel (VN) and Eroge games players, gacha gamers. Rating is R18+ (realistic depiction of combat scenes, though no explicit/full nudity).
**Production quality standards:** Same as in Tecmo Koei, Team Ninja, SNK Playmore, Kojima Production, FROM SOFTWARE, Square Enix, Konami, Square Enix, Capcom, Sega. This project is considered AAA-tier, with high budget, and shall be treated as such in terms of extra effort and quality checks put in every part of the development.
**System requirements and optimization:** Suitable for low-end systems such as a laptop with Mobile Intel 4 Series Express Chipset, or an old Android smartphone/Android tablet (but this specific version shall stay PC-oriented without mobile/touch controls).
**Target resolution:** 1366x768, on landscape aspect ratio; characters' size on screen: like in SSF4.
**Size constraints:** not more than 300 megabytes stored in the repository.
**Launching from:** ibt.py, as the main file (assuming the OS has Python installed)
**Extra resources in the repository:** 1) The base 3D models, textured and rigged (not a part of the game but as development resources) with any other related data that is not a part of game resources, 2) The concepts (references and key artworks, serving as a reference of visual designs only)
**Current Implementation:** Minimal, with just two modes: Player vs CPU, CPU vs CPU. The implementation can be described as a demo version of a larger project, or a free distributed version of shareware videogame.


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

