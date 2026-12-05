v0.00.0.1:
- ...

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

