// Immortal Blades Tournament — Studio NPR Anime Illustration 3D Software Renderer (v4)
// Calibrated to Pixiv / Danbooru 2D anime illustrations + Idolmaster (Xbox 360),
// Persona 3/4, Project Diva F, Koikatsu, MMD, Guilty Gear Xrd, and KOF XIII.
//
// Shaders:
//   0: Anime Body Skin (crisp 2-band warm porcelain cel + coral-rose SSS terminator + subtle rim)
//   1: Anime Hair (vibrant 2-tone cel + crisp scalloped Koikatsu/Project Diva F Angel-Ring halo + backlit rim)
//   2: Anime Cloth / Fabric (sharp chromatic cel + subtle satin sheen + crisp rim separation)
//   3: Glossy Patent Leather (deep obsidian-violet cel + graphic razor-crisp anime reflection ribbons)
//   4: Mirror Steel & Antique Gold Metal (3-band anime metallic cel + environment reflection + sharp glare)
//   5: Anime Eye / Luminous Detail (vibrant unlit-biased jewel clarity)
//   6: Emissive / Glowing Stained Glass & Accents
//   7: Pixiv Anime Face with ILM map (R=lip/nose pinpoint gloss, G=cel shadow bias, B=unlit eye/ink mask)
//   8: Sheer Nylon Stockings (Pixiv/Azur Lane view-angle Fresnel skin-through-nylon + silky contour)
//   9: Architectural 3D Stage (chiaroscuro Gothic-Oriental stonework, gilded reliefs, ambient occlusion)
//
// Outline Pass:
//   Light-modulated, hue-tinted, ultra-thin variable-weight anime ink lineart (silhouette + depth +
//   selective material-group & hair/cloth fold creases) with premultiplied SSAA downsampling.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

struct Vec2 {
    float x, y;
    Vec2() : x(0), y(0) {}
    Vec2(float x, float y) : x(x), y(y) {}
};

struct Vec3 {
    float x, y, z;
    Vec3() : x(0), y(0), z(0) {}
    Vec3(float x, float y, float z) : x(x), y(y), z(z) {}
    Vec3 operator+(const Vec3& b) const { return Vec3(x+b.x, y+b.y, z+b.z); }
    Vec3 operator-(const Vec3& b) const { return Vec3(x-b.x, y-b.y, z-b.z); }
    Vec3 operator*(float s) const { return Vec3(x*s, y*s, z*s); }
    Vec3 operator*(const Vec3& b) const { return Vec3(x*b.x, y*b.y, z*b.z); }
    Vec3 operator/(float s) const { return Vec3(x/s, y/s, z/s); }
};

inline float dot(const Vec3& a, const Vec3& b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return Vec3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}
inline float length(const Vec3& v) { return std::sqrt(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) {
    float l = length(v);
    return l > 1e-8f ? v * (1.0f / l) : Vec3(0, 1, 0);
}
inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }
inline Vec3 clamp3(const Vec3& v, float lo, float hi) {
    return Vec3(clampf(v.x, lo, hi), clampf(v.y, lo, hi), clampf(v.z, lo, hi));
}
inline float smoothstep(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0 + 1e-8f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
inline Vec3 mix3(const Vec3& a, const Vec3& b, float t) {
    return a * (1.0f - t) + b * t;
}

struct Mat4 {
    float m[16];
    Vec3 mulPoint(const Vec3& p, float& outW) const {
        float x = m[0]*p.x + m[1]*p.y + m[2]*p.z + m[3];
        float y = m[4]*p.x + m[5]*p.y + m[6]*p.z + m[7];
        float z = m[8]*p.x + m[9]*p.y + m[10]*p.z + m[11];
        outW    = m[12]*p.x + m[13]*p.y + m[14]*p.z + m[15];
        return Vec3(x, y, z);
    }
};

struct Texture {
    int w = 0, h = 0, ch = 4;
    std::vector<uint8_t> data;

    void sampleRGBA(float u, float v, float out[4], bool clampUV = false) const {
        if (w <= 0 || h <= 0 || data.empty()) {
            out[0] = out[1] = out[2] = out[3] = 1.0f;
            return;
        }
        if (clampUV) {
            u = clampf(u, 0.0f, 1.0f);
            v = clampf(v, 0.0f, 1.0f);
        } else {
            u = u - std::floor(u);
            v = v - std::floor(v);
        }
        float fx = u * (w - 1);
        float fy = (1.0f - v) * (h - 1);
        int x0 = (int)fx;
        int y0 = (int)fy;
        int x1 = std::min(x0 + 1, w - 1);
        int y1 = std::min(y0 + 1, h - 1);
        float tx = fx - x0;
        float ty = fy - y0;

        const uint8_t* p00 = &data[(y0 * w + x0) * ch];
        const uint8_t* p10 = &data[(y0 * w + x1) * ch];
        const uint8_t* p01 = &data[(y1 * w + x0) * ch];
        const uint8_t* p11 = &data[(y1 * w + x1) * ch];

        float w00 = (1.0f - tx) * (1.0f - ty);
        float w10 = tx * (1.0f - ty);
        float w01 = (1.0f - tx) * ty;
        float w11 = tx * ty;

        for (int c = 0; c < 4; ++c) {
            if (c < ch) {
                float val = (p00[c]*w00 + p10[c]*w10 + p01[c]*w01 + p11[c]*w11) * (1.0f / 255.0f);
                out[c] = val;
            } else {
                out[c] = 1.0f;
            }
        }
    }
};

struct Material {
    int shaderType = 2;
    int translucent = 0;
    int doubleSided = 1;
    int albedoTex = -1;
    int normalTex = -1;
    int specTex = -1;
    float baseColor[4] = {1, 1, 1, 1};
    float shadowTint[3] = {0.46f, 0.38f, 0.54f};
    float specColor[3] = {1.0f, 0.96f, 0.92f};
    float rimColor[3] = {0.95f, 0.72f, 0.58f};
    float roughness = 0.45f;
    float metallic = 0.0f;
    float rimStrength = 0.35f;
    float normalStrength = 0.45f;
    float outlineWeight = 0.65f;
    float outlineColor[3] = {0.14f, 0.07f, 0.10f};
    int matGroup = 0;
};

struct Vertex {
    Vec3 pos;
    Vec3 normal;
    Vec3 tangent;
    Vec2 uv;
    Vec3 vcolor;
    float ao;
};

struct Triangle {
    int i0, i1, i2;
    int matId;
};

struct RenderConfig {
    int width = 512;
    int height = 512;
    int ssaa = 2;
    int renderMode = 0;
    Mat4 viewProj;
    Vec3 camPos;
    Vec3 keyDir;
    Vec3 keyColor;
    Vec3 rimDir;
    Vec3 rimColor;
    Vec3 skyFill;
    Vec3 groundFill;
    float bgRGBA[4];
    float outlineScale;
};

struct PixelGBuf {
    float r = 0, g = 0, b = 0, a = 0;
    float depth = 1e9f;
    Vec3 normal = Vec3(0, 0, 1);
    float ndl = 0.5f;
    int matGroup = -1;
    int shaderType = -1;
    float outlineWeight = 0.0f;
    Vec3 outlineColor = Vec3(0.12f, 0.06f, 0.09f);
};

inline void shadeAnimeFragment(
    const Material& mat,
    const std::vector<Texture>& textures,
    const Vec3& worldPos,
    const Vec3& smoothN,
    const Vec3& smoothT,
    const Vec2& uv,
    const Vec3& vcol,
    float ao,
    const RenderConfig& cfg,
    float outRGBA[4],
    Vec3& outShadedN,
    float& outNdl
) {
    bool clampUV = (mat.shaderType == 7 || mat.shaderType == 5 || mat.shaderType == 1);
    float texC[4] = {1, 1, 1, 1};
    if (mat.albedoTex >= 0 && mat.albedoTex < (int)textures.size()) {
        textures[mat.albedoTex].sampleRGBA(uv.x, uv.y, texC, clampUV);
    }
    Vec3 albedo(
        texC[0] * mat.baseColor[0] * vcol.x,
        texC[1] * mat.baseColor[1] * vcol.y,
        texC[2] * mat.baseColor[2] * vcol.z
    );
    float alpha = clampf(texC[3] * mat.baseColor[3], 0.0f, 1.0f);

    Vec3 N = normalize(smoothN);
    Vec3 T = normalize(smoothT - N * dot(smoothT, N));
    Vec3 B = cross(N, T);

    if (mat.normalTex >= 0 && mat.normalTex < (int)textures.size() && mat.normalStrength > 1e-4f) {
        float nSample[4];
        textures[mat.normalTex].sampleRGBA(uv.x, uv.y, nSample, clampUV);
        float nx = (nSample[0] * 2.0f - 1.0f) * mat.normalStrength;
        float ny = (nSample[1] * 2.0f - 1.0f) * mat.normalStrength;
        float nz = std::max(0.25f, nSample[2] * 2.0f - 1.0f);
        N = normalize(T * nx + B * ny + N * nz);
    }
    outShadedN = N;

    if (cfg.renderMode == 1) {
        outRGBA[0] = N.x * 0.5f + 0.5f;
        outRGBA[1] = N.y * 0.5f + 0.5f;
        outRGBA[2] = N.z * 0.5f + 0.5f;
        outRGBA[3] = alpha;
        outNdl = 0.5f;
        return;
    }

    float rough = mat.roughness;
    float specMask = 1.0f;
    float ilmShadowBias = 0.5f;
    float ilmUnlitMask = 0.0f;
    if (mat.specTex >= 0 && mat.specTex < (int)textures.size()) {
        float sp[4];
        textures[mat.specTex].sampleRGBA(uv.x, uv.y, sp, clampUV);
        specMask = sp[0];
        if (mat.shaderType == 7) {
            ilmShadowBias = sp[1];
            ilmUnlitMask = sp[2];
        } else {
            rough = clampf(sp[1], 0.06f, 0.98f);
        }
    }

    Vec3 V = normalize(cfg.camPos - worldPos);
    Vec3 L = normalize(cfg.keyDir);
    Vec3 H = normalize(L + V);
    Vec3 RL = normalize(cfg.rimDir);

    float ndl = dot(N, L);
    float ndv = std::max(0.0f, dot(N, V));
    float ndh = std::max(0.0f, dot(N, H));
    outNdl = ndl;

    if (cfg.renderMode == 2) {
        float diff = 0.25f + 0.75f * smoothstep(-0.25f, 0.75f, ndl);
        float rim = std::pow(1.0f - ndv, 3.0f) * 0.28f;
        float clay = clampf((0.68f * diff + rim) * (0.65f + 0.35f * ao), 0.0f, 1.0f);
        outRGBA[0] = clay * 0.96f;
        outRGBA[1] = clay * 0.94f;
        outRGBA[2] = clay * 0.98f;
        outRGBA[3] = alpha;
        return;
    }

    if (mat.shaderType == 6) {
        outRGBA[0] = clampf(albedo.x * 1.28f, 0.0f, 1.0f);
        outRGBA[1] = clampf(albedo.y * 1.28f, 0.0f, 1.0f);
        outRGBA[2] = clampf(albedo.z * 1.28f, 0.0f, 1.0f);
        outRGBA[3] = alpha;
        return;
    }

    if (mat.shaderType == 5) {
        float eyeLit = 0.94f + 0.06f * smoothstep(-0.4f, 0.6f, ndl);
        Vec3 col = albedo * eyeLit;
        outRGBA[0] = clampf(col.x, 0.0f, 1.0f);
        outRGBA[1] = clampf(col.y, 0.0f, 1.0f);
        outRGBA[2] = clampf(col.z, 0.0f, 1.0f);
        outRGBA[3] = alpha;
        return;
    }

    Vec3 shadowTint(mat.shadowTint[0], mat.shadowTint[1], mat.shadowTint[2]);
    Vec3 specCol(mat.specColor[0], mat.specColor[1], mat.specColor[2]);
    Vec3 rimCol(mat.rimColor[0], mat.rimColor[1], mat.rimColor[2]);

    // Half-Lambert wrapped anime lighting modulated by baked anatomical AO
    float litVal = (ndl * 0.5f + 0.5f) * (0.72f + 0.28f * ao);
    Vec3 finalCol(0, 0, 0);

    if (mat.shaderType == 7) {
        // =====================================================================
        // SHADER 7: PIXIV / IDOLMASTER / PROJECT DIVA F / KOIKATSU ANIME FACE
        // Crisp-yet-delicate warm cel cheek shadow on transferred spherical normals,
        // vibrant peach-coral SSS edge band, gentle lip/cheek glow, and ILM-masked
        // 100% crisp illustrated eyes, lashes, brows & catchlights!
        // =====================================================================
        float biasedLit = litVal + (ilmShadowBias - 0.5f) * 0.52f;
        // Crisp anime cel ramp (clean side-cheek cel crescent without muddy gradients)
        float mainCel = smoothstep(0.47f, 0.545f, biasedLit);
        float deepCel = smoothstep(0.16f, 0.25f, biasedLit);
        float sssBand = smoothstep(0.41f, 0.50f, biasedLit) * (1.0f - smoothstep(0.50f, 0.59f, biasedLit));

        Vec3 litSkin = albedo * mix3(Vec3(1.01f, 0.995f, 0.99f), clamp3(cfg.keyColor, 0.92f, 1.03f), 0.14f);
        // Warm rosy-peach anime shadow (NEVER muddy grey!)
        Vec3 midShadow = albedo * shadowTint;
        Vec3 deepShadow = albedo * shadowTint * Vec3(0.92f, 0.85f, 0.90f);

        Vec3 shadedSkin = mix3(deepShadow, midShadow, deepCel);
        shadedSkin = mix3(shadedSkin, litSkin, mainCel);
        // Warm Pixiv coral-peach SSS glow right along the cel shadow boundary
        shadedSkin = shadedSkin + Vec3(0.082f, 0.024f, 0.028f) * sssBand * (1.0f - ilmUnlitMask);

        // Pinpoint anime lip & nose-tip specular sheen (ILM R channel)
        float lipSpec = smoothstep(0.55f, 0.82f, std::pow(ndh, 38.0f)) * specMask * 0.34f;
        // Soft stepped anime jawline rim light
        float rawFres = std::pow(1.0f - ndv, 3.2f) * smoothstep(-0.10f, 0.65f, dot(N, RL));
        float stepRim = smoothstep(0.24f, 0.52f, rawFres);
        shadedSkin = shadedSkin + specCol * lipSpec + rimCol * (stepRim * mat.rimStrength * 0.42f * (1.0f - ilmUnlitMask));

        // Preserve illustrated eyes, double-lid creases, winged lashes, brows, mouth lines!
        Vec3 unlitIllustrative = albedo * (0.96f + 0.04f * mainCel);
        finalCol = mix3(shadedSkin, unlitIllustrative, clampf(ilmUnlitMask, 0.0f, 1.0f));
    }
    else if (mat.shaderType == 0) {
        // =====================================================================
        // SHADER 0: ANIME BODY SKIN (neck, clavicles, shoulders, arms, thighs)
        // Sharp 2-band cel + rich coral-rose SSS terminator + ZERO plastic blobs!
        // =====================================================================
        float mainCel = smoothstep(0.39f, 0.465f, litVal);
        float deepCel = smoothstep(0.18f, 0.27f, litVal);
        float sssBand = smoothstep(0.33f, 0.42f, litVal) * (1.0f - smoothstep(0.42f, 0.51f, litVal));

        Vec3 litColor = albedo * mix3(Vec3(1.00f, 0.985f, 0.98f), clamp3(cfg.keyColor, 0.88f, 1.03f), 0.16f);
        Vec3 midShadow = albedo * shadowTint;
        Vec3 deepShadow = albedo * shadowTint * Vec3(0.90f, 0.83f, 0.89f);

        Vec3 base = mix3(deepShadow, midShadow, deepCel);
        base = mix3(base, litColor, mainCel);
        base = base + Vec3(0.090f, 0.028f, 0.036f) * sssBand;

        // Ultra-subtle collarbone/thigh anime satin glint (NO wide plastic Phong!)
        float spPow = std::pow(ndh, 54.0f);
        float spec = smoothstep(0.66f, 0.86f, spPow) * 0.10f * specMask * mainCel;
        // Stepped crisp directional anime rim light
        float rawFres = std::pow(1.0f - ndv, 2.8f) * smoothstep(-0.10f, 0.65f, dot(N, RL));
        float stepRim = smoothstep(0.28f, 0.56f, rawFres);
        finalCol = base + specCol * spec + rimCol * (stepRim * mat.rimStrength * 0.55f);
    }
    else if (mat.shaderType == 8) {
        // =====================================================================
        // SHADER 8: SHEER NYLON STOCKINGS (Pixiv / Azur Lane / concept 2.jpg)
        // Translucent warm skin center fading smoothly into rich charcoal-black
        // nylon edges with crisp anime cel contrast & delicate contour sheen!
        // =====================================================================
        float sheer = std::pow(clampf(ndv, 0.0f, 1.0f), 1.48f);
        Vec3 skinUnder(0.98f, 0.86f, 0.81f);
        float sheerAmt = clampf(sheer * 0.54f * specMask, 0.0f, 0.60f);
        Vec3 nylonCol = mix3(albedo * 0.46f, mix3(albedo * 0.72f, skinUnder, 0.60f), sheerAmt);

        float cel = smoothstep(0.35f, 0.44f, litVal);
        Vec3 shCol = nylonCol * shadowTint * 0.74f;
        Vec3 litCol = nylonCol * 1.14f;
        Vec3 base = mix3(shCol, litCol, cel);

        // Crisp vertical nylon thigh sheen
        float sp = smoothstep(0.54f, 0.76f, std::pow(ndh, 34.0f)) * 0.16f * specMask * cel;
        float rawFres = std::pow(1.0f - ndv, 2.5f) * smoothstep(-0.15f, 0.75f, dot(N, RL));
        float stepRim = smoothstep(0.25f, 0.58f, rawFres);
        finalCol = base + specCol * sp + rimCol * (stepRim * mat.rimStrength * 0.68f);
    }
    else if (mat.shaderType == 1) {
        // =====================================================================
        // SHADER 1: ANIME HAIR (Koikatsu / Project Diva F / Persona 4 / Pixiv)
        // Saturated 2-tone cel + CRISP scalloped graphic Angel-Ring halo +
        // soft backlit tip glow & rim!
        // =====================================================================
        float band1 = smoothstep(0.35f, 0.44f, litVal);
        float band2 = smoothstep(0.68f, 0.78f, litVal);
        Vec3 shCol = albedo * shadowTint * 0.74f;
        Vec3 midCol = albedo * 1.06f;
        Vec3 hiCol = albedo * 1.24f + Vec3(0.03f, 0.025f, 0.04f);

        Vec3 base = mix3(shCol, midCol, band1);
        base = mix3(base, hiCol, band2 * 0.42f);

        // True Koikatsu / Project Diva F / Pixiv Bandpass Scalloped Angel-Ring Halo!
        // Uses vertical pitch & half-vector alignment along crown/bangs so ONLY a sleek narrow
        // horizontal zigzag ring glows across upper-mid hair while roots & lower tips stay deep lush dark!
        float scallop = 0.055f * std::sin(uv.x * 18.8495f) + 0.032f * std::cos(uv.x * 31.4159f + 0.8f);
        // Primary bandpass along half-vector vertical alignment (peaks cleanly across upper forehead/crown arc!)
        float ringCoord = (N.y * 0.62f + H.y * 0.38f) + scallop;
        float distRing = std::fabs(ringCoord - 0.34f);
        float ringOuter = smoothstep(0.145f, 0.065f, distRing);
        float ringCore  = smoothstep(0.072f, 0.025f, distRing);
        // Subtle secondary lower highlight ribbon
        float ringSub   = smoothstep(0.060f, 0.020f, std::fabs(ringCoord - 0.14f)) * 0.32f;
        // Strand segmentation (crisp Pixiv comb-tooth breaks in the halo!)
        float seg = 0.42f + 0.58f * smoothstep(-0.15f, 0.35f, std::sin(uv.x * 25.1327f + uv.y * 3.0f));
        float frontFacing = smoothstep(0.20f, 0.58f, ndv);
        float haloMask = specMask * smoothstep(0.32f, 0.54f, litVal) * frontFacing;
        float halo = (ringOuter * 0.22f + ringCore * 0.36f + ringSub) * seg * haloMask;

        // Soft upper-tip translucent bounce & crisp outer rim light
        float rawFres = std::pow(1.0f - ndv, 2.4f) * (0.35f + 0.65f * smoothstep(-0.20f, 0.75f, dot(N, RL)));
        float stepRim = smoothstep(0.22f, 0.54f, rawFres);
        Vec3 tipBounce = mix3(cfg.groundFill, cfg.skyFill, 0.55f) * albedo * 0.14f * (1.0f - band1);
        finalCol = base + tipBounce + specCol * halo + rimCol * (stepRim * mat.rimStrength * 0.88f);
    }
    else if (mat.shaderType == 3) {
        // =====================================================================
        // SHADER 3: GLOSSY PATENT LEATHER (boots, opera gloves, choker, loafers)
        // Graphic Pixiv-style razor-sharp specular reflection ribbons + rim!
        // =====================================================================
        float cel = smoothstep(0.34f, 0.43f, litVal);
        Vec3 shCol = albedo * shadowTint * 0.58f;
        Vec3 litCol = albedo * 1.18f;
        Vec3 base = mix3(shCol, litCol, cel);

        // Crisp hard-edged anime glossy leather highlight ribbons (like 1.png boots!)
        float spSharp = std::pow(ndh, std::max(36.0f, (1.0f - rough) * 96.0f));
        float spWide  = std::pow(ndh, 18.0f);
        float specRibbon = (smoothstep(0.46f, 0.54f, spSharp) * 0.82f
                          + smoothstep(0.56f, 0.66f, spWide) * 0.18f) * specMask;

        // Sharp anime edge reflection ribbon along boot/glove silhouette
        float rawFres = std::pow(1.0f - ndv, 2.3f);
        float stepRim = smoothstep(0.32f, 0.56f, rawFres);
        Vec3 envBounce = mix3(cfg.groundFill, cfg.skyFill, N.y * 0.5f + 0.5f) * 0.14f;
        finalCol = base + envBounce + specCol * specRibbon + rimCol * (stepRim * mat.rimStrength * 1.12f);
    }
    else if (mat.shaderType == 4) {
        // =====================================================================
        // SHADER 4: MIRROR STEEL & ANTIQUE GOLD METAL (weapons, bells, buckles)
        // Crisp 3-band anime metallic reflection + razor blade glint!
        // =====================================================================
        float band1 = smoothstep(0.26f, 0.34f, litVal);
        float band2 = smoothstep(0.58f, 0.66f, litVal);
        Vec3 darkMetal = albedo * shadowTint * 0.48f;
        Vec3 midMetal = albedo * 1.08f;
        Vec3 brightMetal = albedo * 1.44f + Vec3(0.11f, 0.10f, 0.10f);

        Vec3 base = mix3(darkMetal, midMetal, band1);
        base = mix3(base, brightMetal, band2);

        Vec3 R = N * (2.0f * dot(N, V)) - V;
        float envGrad = smoothstep(-0.22f, 0.52f, R.y * 0.65f + R.x * 0.35f);
        Vec3 envCol = mix3(Vec3(0.20f, 0.14f, 0.26f), Vec3(1.12f, 0.98f, 0.88f), envGrad);
        base = mix3(base, base * envCol * 1.18f, 0.44f + 0.32f * mat.metallic);

        float sp = std::pow(ndh, std::max(28.0f, (1.0f - rough) * 110.0f));
        float specHit = (smoothstep(0.40f, 0.50f, sp) * 0.92f + smoothstep(0.58f, 0.72f, std::pow(ndh, 18.0f)) * 0.20f) * specMask;
        float rawFres = std::pow(1.0f - ndv, 2.3f);
        float stepRim = smoothstep(0.28f, 0.54f, rawFres);
        finalCol = base + specCol * specHit + rimCol * (stepRim * mat.rimStrength);
    }
    else if (mat.shaderType == 9) {
        // ARCHITECTURAL 3D STAGE SHADER (Dark Souls / Heretic / Oriental-Gothic Sanctum)
        float diff = smoothstep(-0.25f, 0.85f, ndl);
        float warmBounce = smoothstep(-0.4f, 0.6f, -N.y) * 0.22f;
        Vec3 shCol = albedo * shadowTint * (0.45f + 0.55f * ao);
        Vec3 litCol = albedo * cfg.keyColor * (0.62f + 0.38f * ao);
        Vec3 base = mix3(shCol, litCol, diff);
        base = base + albedo * cfg.groundFill * warmBounce;
        base = base + albedo * cfg.skyFill * (0.14f * (N.y * 0.5f + 0.5f) * ao);

        float sp = std::pow(ndh, std::max(8.0f, (1.0f - rough) * 64.0f)) * (0.20f + 0.65f * mat.metallic) * specMask;
        float fresnel = std::pow(1.0f - ndv, 3.0f) * (0.35f + 0.65f * smoothstep(-0.2f, 0.8f, dot(N, RL)));
        finalCol = base + specCol * sp + rimCol * (fresnel * mat.rimStrength);
    }
    else {
        // =====================================================================
        // SHADER 2: ANIME CLOTH / FABRIC (corset, blazer, skirt, velvet, silk)
        // Sharp clean 2-step Pixiv cel shading + cool chromatic shadows +
        // crisp rim separation (ZERO blurry plastic Phong!)
        // =====================================================================
        float band1 = smoothstep(0.34f, 0.42f, litVal);
        float band2 = smoothstep(0.72f, 0.82f, litVal);
        Vec3 shCol = albedo * shadowTint * 0.74f;
        Vec3 litCol = albedo * mix3(Vec3(1.01f, 1.0f, 1.0f), clamp3(cfg.keyColor, 0.88f, 1.05f), 0.15f);
        Vec3 hiCol = albedo * 1.16f + Vec3(0.025f, 0.022f, 0.028f);

        Vec3 base = mix3(shCol, litCol, band1);
        base = mix3(base, hiCol, band2 * 0.32f);

        Vec3 amb = mix3(cfg.groundFill, cfg.skyFill, N.y * 0.5f + 0.5f) * albedo * 0.14f;
        // Tight subtle satin glint only on silky materials (low roughness)
        float satin = smoothstep(0.62f, 0.82f, std::pow(ndh, std::max(24.0f, (1.0f - rough) * 60.0f))) * (0.12f * (1.0f - rough)) * specMask * band1;
        float rawFres = std::pow(1.0f - ndv, 2.7f) * smoothstep(-0.15f, 0.72f, dot(N, RL));
        float stepRim = smoothstep(0.28f, 0.58f, rawFres);
        finalCol = base + amb + specCol * satin + rimCol * (stepRim * mat.rimStrength * 0.74f);
    }

    outRGBA[0] = clampf(finalCol.x, 0.0f, 1.0f);
    outRGBA[1] = clampf(finalCol.y, 0.0f, 1.0f);
    outRGBA[2] = clampf(finalCol.z, 0.0f, 1.0f);
    outRGBA[3] = alpha;
}

template <typename T>
bool readExact(FILE* f, T* dst, size_t bytes) {
    return std::fread(dst, 1, bytes, f) == bytes;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <scene.bin> <output.raw>\n", argv[0]);
        return 1;
    }

    FILE* f = std::fopen(argv[1], "rb");
    if (!f) {
        std::fprintf(stderr, "Failed to open scene file: %s\n", argv[1]);
        return 1;
    }

    uint32_t magic = 0;
    readExact(f, &magic, 4);
    if (magic != 0x49425431) {
        std::fprintf(stderr, "Invalid scene magic: 0x%x\n", magic);
        std::fclose(f);
        return 1;
    }

    RenderConfig cfg;
    readExact(f, &cfg.width, 4);
    readExact(f, &cfg.height, 4);
    readExact(f, &cfg.ssaa, 4);
    readExact(f, &cfg.renderMode, 4);
    readExact(f, cfg.viewProj.m, sizeof(float) * 16);
    readExact(f, &cfg.camPos, sizeof(float) * 3);
    readExact(f, &cfg.keyDir, sizeof(float) * 3);
    readExact(f, &cfg.keyColor, sizeof(float) * 3);
    readExact(f, &cfg.rimDir, sizeof(float) * 3);
    readExact(f, &cfg.rimColor, sizeof(float) * 3);
    readExact(f, &cfg.skyFill, sizeof(float) * 3);
    readExact(f, &cfg.groundFill, sizeof(float) * 3);
    readExact(f, cfg.bgRGBA, sizeof(float) * 4);
    readExact(f, &cfg.outlineScale, sizeof(float));

    uint32_t numTex = 0, numMat = 0, numVert = 0, numTri = 0;
    readExact(f, &numTex, 4);
    readExact(f, &numMat, 4);
    readExact(f, &numVert, 4);
    readExact(f, &numTri, 4);

    std::vector<Texture> textures(numTex);
    for (uint32_t i = 0; i < numTex; ++i) {
        int32_t w, h, ch;
        readExact(f, &w, 4);
        readExact(f, &h, 4);
        readExact(f, &ch, 4);
        textures[i].w = w;
        textures[i].h = h;
        textures[i].ch = ch;
        textures[i].data.resize((size_t)w * h * ch);
        if (!textures[i].data.empty()) {
            readExact(f, textures[i].data.data(), textures[i].data.size());
        }
    }

    std::vector<Material> materials(numMat);
    for (uint32_t i = 0; i < numMat; ++i) {
        Material& m = materials[i];
        readExact(f, &m.shaderType, 4);
        readExact(f, &m.translucent, 4);
        readExact(f, &m.doubleSided, 4);
        readExact(f, &m.albedoTex, 4);
        readExact(f, &m.normalTex, 4);
        readExact(f, &m.specTex, 4);
        readExact(f, m.baseColor, sizeof(float) * 4);
        readExact(f, m.shadowTint, sizeof(float) * 3);
        readExact(f, m.specColor, sizeof(float) * 3);
        readExact(f, m.rimColor, sizeof(float) * 3);
        readExact(f, &m.roughness, 4);
        readExact(f, &m.metallic, 4);
        readExact(f, &m.rimStrength, 4);
        readExact(f, &m.normalStrength, 4);
        readExact(f, &m.outlineWeight, 4);
        readExact(f, m.outlineColor, sizeof(float) * 3);
        readExact(f, &m.matGroup, 4);
    }

    std::vector<Vertex> verts(numVert);
    for (uint32_t i = 0; i < numVert; ++i) {
        readExact(f, &verts[i].pos, sizeof(float) * 3);
        readExact(f, &verts[i].normal, sizeof(float) * 3);
        readExact(f, &verts[i].tangent, sizeof(float) * 3);
        readExact(f, &verts[i].uv, sizeof(float) * 2);
        readExact(f, &verts[i].vcolor, sizeof(float) * 3);
        readExact(f, &verts[i].ao, sizeof(float));
    }

    std::vector<Triangle> tris(numTri);
    for (uint32_t i = 0; i < numTri; ++i) {
        readExact(f, &tris[i].i0, 4);
        readExact(f, &tris[i].i1, 4);
        readExact(f, &tris[i].i2, 4);
        readExact(f, &tris[i].matId, 4);
    }
    std::fclose(f);

    int W = cfg.width * cfg.ssaa;
    int H = cfg.height * cfg.ssaa;
    std::vector<PixelGBuf> fb((size_t)W * H);

    struct ProjVert {
        float sx, sy, sz, invW;
        bool valid;
    };
    std::vector<ProjVert> pverts(numVert);
    for (uint32_t i = 0; i < numVert; ++i) {
        float w = 1.0f;
        Vec3 c = cfg.viewProj.mulPoint(verts[i].pos, w);
        if (w <= 1e-4f) {
            pverts[i].valid = false;
            continue;
        }
        float invW = 1.0f / w;
        float ndcX = c.x * invW;
        float ndcY = c.y * invW;
        float ndcZ = c.z * invW;
        pverts[i].sx = (ndcX * 0.5f + 0.5f) * W;
        pverts[i].sy = (0.5f - ndcY * 0.5f) * H;
        pverts[i].sz = ndcZ;
        pverts[i].invW = invW;
        pverts[i].valid = true;
    }

    std::vector<int> opaqueTris;
    std::vector<std::pair<float, int>> transTris;
    opaqueTris.reserve(numTri);
    for (uint32_t i = 0; i < numTri; ++i) {
        const Triangle& t = tris[i];
        if (!pverts[t.i0].valid || !pverts[t.i1].valid || !pverts[t.i2].valid) continue;
        if (materials[t.matId].translucent) {
            float avgZ = (pverts[t.i0].sz + pverts[t.i1].sz + pverts[t.i2].sz) * (1.0f / 3.0f);
            transTris.push_back({avgZ, (int)i});
        } else {
            opaqueTris.push_back((int)i);
        }
    }
    std::sort(transTris.begin(), transTris.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    auto rasterizeTri = [&](int triIdx, bool isTranslucent) {
        const Triangle& t = tris[triIdx];
        const Material& mat = materials[t.matId];
        const ProjVert& p0 = pverts[t.i0];
        const ProjVert& p1 = pverts[t.i1];
        const ProjVert& p2 = pverts[t.i2];

        float area = (p1.sx - p0.sx) * (p2.sy - p0.sy) - (p1.sy - p0.sy) * (p2.sx - p0.sx);
        if (std::fabs(area) < 1e-4f) return;
        bool backFacing = (area > 0.0f);
        if (backFacing && !mat.doubleSided) return;

        int minX = std::max(0, (int)std::floor(std::min({p0.sx, p1.sx, p2.sx})));
        int maxX = std::min(W - 1, (int)std::ceil(std::max({p0.sx, p1.sx, p2.sx})));
        int minY = std::max(0, (int)std::floor(std::min({p0.sy, p1.sy, p2.sy})));
        int maxY = std::min(H - 1, (int)std::ceil(std::max({p0.sy, p1.sy, p2.sy})));
        if (minX > maxX || minY > maxY) return;

        float invArea = 1.0f / area;
        const Vertex& v0 = verts[t.i0];
        const Vertex& v1 = verts[t.i1];
        const Vertex& v2 = verts[t.i2];

        for (int y = minY; y <= maxY; ++y) {
            float py = y + 0.5f;
            for (int x = minX; x <= maxX; ++x) {
                float px = x + 0.5f;
                float w0 = ((p1.sx - px) * (p2.sy - py) - (p1.sy - py) * (p2.sx - px)) * invArea;
                float w1 = ((p2.sx - px) * (p0.sy - py) - (p2.sy - py) * (p0.sx - px)) * invArea;
                float w2 = 1.0f - w0 - w1;
                if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;

                float depth = w0 * p0.sz + w1 * p1.sz + w2 * p2.sz;
                PixelGBuf& pix = fb[(size_t)y * W + x];
                if (depth >= pix.depth) continue;

                float pc0 = w0 * p0.invW;
                float pc1 = w1 * p1.invW;
                float pc2 = w2 * p2.invW;
                float invSum = 1.0f / (pc0 + pc1 + pc2 + 1e-12f);
                pc0 *= invSum; pc1 *= invSum; pc2 *= invSum;

                Vec3 wPos = v0.pos * pc0 + v1.pos * pc1 + v2.pos * pc2;
                Vec3 wN = v0.normal * pc0 + v1.normal * pc1 + v2.normal * pc2;
                if (backFacing) wN = wN * -1.0f;
                Vec3 wT = v0.tangent * pc0 + v1.tangent * pc1 + v2.tangent * pc2;
                Vec2 uv(v0.uv.x * pc0 + v1.uv.x * pc1 + v2.uv.x * pc2,
                        v0.uv.y * pc0 + v1.uv.y * pc1 + v2.uv.y * pc2);
                Vec3 vcol = v0.vcolor * pc0 + v1.vcolor * pc1 + v2.vcolor * pc2;
                float ao = v0.ao * pc0 + v1.ao * pc1 + v2.ao * pc2;

                float rgba[4];
                Vec3 shadedN;
                float pixNdl = 0.5f;
                shadeAnimeFragment(mat, textures, wPos, wN, wT, uv, vcol, ao, cfg, rgba, shadedN, pixNdl);

                if (cfg.renderMode == 2) {
                    float minEdge = std::min({w0, w1, w2});
                    if (minEdge < 0.032f) {
                        rgba[0] *= 0.62f; rgba[1] *= 0.65f; rgba[2] *= 0.78f;
                    }
                }

                if (!isTranslucent) {
                    if (rgba[3] < 0.42f) continue;
                    pix.depth = depth;
                    pix.r = rgba[0];
                    pix.g = rgba[1];
                    pix.b = rgba[2];
                    pix.a = 1.0f;
                    pix.normal = shadedN;
                    pix.ndl = pixNdl;
                    pix.matGroup = mat.matGroup;
                    pix.shaderType = mat.shaderType;
                    pix.outlineWeight = mat.outlineWeight;
                    pix.outlineColor = Vec3(mat.outlineColor[0], mat.outlineColor[1], mat.outlineColor[2]);
                } else {
                    if (rgba[3] < 0.01f) continue;
                    float sa = rgba[3];
                    float da = pix.a;
                    float outA = sa + da * (1.0f - sa);
                    if (outA > 1e-5f) {
                        pix.r = (rgba[0] * sa + pix.r * da * (1.0f - sa)) / outA;
                        pix.g = (rgba[1] * sa + pix.g * da * (1.0f - sa)) / outA;
                        pix.b = (rgba[2] * sa + pix.b * da * (1.0f - sa)) / outA;
                        pix.a = outA;
                    }
                    if (sa > 0.55f && pix.matGroup < 0) {
                        pix.matGroup = mat.matGroup;
                        pix.shaderType = mat.shaderType;
                        pix.ndl = pixNdl;
                        pix.outlineWeight = mat.outlineWeight * 0.45f;
                        pix.outlineColor = Vec3(mat.outlineColor[0], mat.outlineColor[1], mat.outlineColor[2]);
                    }
                }
            }
        }
    };

    for (int ti : opaqueTris) rasterizeTri(ti, false);
    for (const auto& tp : transTris) rasterizeTri(tp.second, true);

    // =========================================================================
    // LIGHT-MODULATED VARIABLE-WEIGHT PIXIV ANIME INK LINEART PASS
    // Crisp colored ultra-thin ink: slightly bolder in shadow, delicate on lit edge!
    // =========================================================================
    std::vector<float> outCol((size_t)W * H * 4);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const PixelGBuf& c = fb[(size_t)y * W + x];
            float r = c.r, g = c.g, b = c.b, a = c.a;

            if (cfg.renderMode == 0 && cfg.outlineScale > 0.01f && a > 0.2f && c.outlineWeight > 0.01f) {
                float edgeStr = 0.0f;
                int rad = std::max(1, (cfg.ssaa + 1) / 2);
                const int dx[8] = {-rad, rad, 0, 0, -rad, rad, -rad, rad};
                const int dy[8] = {0, 0, -rad, rad, -rad, -rad, rad, rad};
                for (int k = 0; k < 8; ++k) {
                    int nx = (int)clampf((float)(x + dx[k]), 0, (float)(W - 1));
                    int ny = (int)clampf((float)(y + dy[k]), 0, (float)(H - 1));
                    const PixelGBuf& nb = fb[(size_t)ny * W + nx];
                    float diagW = (k < 4) ? 1.0f : 0.72f;
                    if (nb.a < 0.15f) {
                        // Clean exterior anime ink contour
                        edgeStr = std::max(edgeStr, 0.84f * diagW);
                    } else {
                        float dz = nb.depth - c.depth;
                        // Crisp interior occlusion contour (hair locks over cheek, jaw over neck, skirt over leg)
                        float zThresh = (c.shaderType == 7) ? 0.0048f : 0.0042f;
                        if (dz > zThresh) {
                            edgeStr = std::max(edgeStr, clampf((dz - zThresh) * 72.0f, 0.0f, 0.78f) * diagW);
                        }
                        if (nb.matGroup != c.matGroup && nb.depth >= c.depth - 0.002f) {
                            // Suppress seam between face(7) and body skin(0); delicate ink between clothing groups!
                            bool skinJoin = (c.shaderType == 7 && nb.shaderType == 0) || (c.shaderType == 0 && nb.shaderType == 7);
                            float grpW = skinJoin ? 0.0f : 0.44f;
                            edgeStr = std::max(edgeStr, grpW * diagW);
                        }
                        // Crisp interior fold lineart ONLY on hair, cloth & metal (zero artifacts on skin/face!)
                        if (c.shaderType == 1 || c.shaderType == 2 || c.shaderType == 4) {
                            float nd = dot(c.normal, nb.normal);
                            if (nd < 0.24f) {
                                edgeStr = std::max(edgeStr, (0.24f - nd) * 0.56f * diagW);
                            }
                        }
                    }
                }
                // Dynamic light-responsive pen pressure (finer on sunlit side, slightly stronger in shadow)
                float penWeight = 0.78f + 0.34f * (1.0f - clampf(c.ndl * 0.5f + 0.5f, 0.0f, 1.0f));
                float ink = clampf(edgeStr * c.outlineWeight * cfg.outlineScale * penWeight, 0.0f, 0.82f);
                // Blend toward hue-tinted dark anime ink (warm sepia on skin, deep wine on crimson, dark indigo on hair)
                r = r * (1.0f - ink) + c.outlineColor.x * ink;
                g = g * (1.0f - ink) + c.outlineColor.y * ink;
                b = b * (1.0f - ink) + c.outlineColor.z * ink;
            }

            if (cfg.bgRGBA[3] > 0.0f) {
                float bgA = cfg.bgRGBA[3];
                float outA = a + bgA * (1.0f - a);
                if (outA > 1e-5f) {
                    r = (r * a + cfg.bgRGBA[0] * bgA * (1.0f - a)) / outA;
                    g = (g * a + cfg.bgRGBA[1] * bgA * (1.0f - a)) / outA;
                    b = (b * a + cfg.bgRGBA[2] * bgA * (1.0f - a)) / outA;
                    a = outA;
                }
            }

            size_t idx = ((size_t)y * W + x) * 4;
            outCol[idx + 0] = r;
            outCol[idx + 1] = g;
            outCol[idx + 2] = b;
            outCol[idx + 3] = a;
        }
    }

    // Premultiplied SSAA Downsample
    int outW = cfg.width, outH = cfg.height;
    std::vector<uint8_t> outBytes((size_t)outW * outH * 4);
    float invN = 1.0f / (float)(cfg.ssaa * cfg.ssaa);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < outH; ++y) {
        for (int x = 0; x < outW; ++x) {
            float sr = 0, sg = 0, sb = 0, sa = 0;
            for (int sy = 0; sy < cfg.ssaa; ++sy) {
                for (int sx = 0; sx < cfg.ssaa; ++sx) {
                    size_t idx = ((size_t)(y * cfg.ssaa + sy) * W + (x * cfg.ssaa + sx)) * 4;
                    float a = outCol[idx + 3];
                    sr += outCol[idx + 0] * a;
                    sg += outCol[idx + 1] * a;
                    sb += outCol[idx + 2] * a;
                    sa += a;
                }
            }
            sa *= invN;
            float r = 0, g = 0, b = 0;
            if (sa > 1e-5f) {
                r = (sr * invN) / sa;
                g = (sg * invN) / sa;
                b = (sb * invN) / sa;
            }
            size_t oidx = ((size_t)y * outW + x) * 4;
            outBytes[oidx + 0] = (uint8_t)clampf(r * 255.0f + 0.5f, 0.0f, 255.0f);
            outBytes[oidx + 1] = (uint8_t)clampf(g * 255.0f + 0.5f, 0.0f, 255.0f);
            outBytes[oidx + 2] = (uint8_t)clampf(b * 255.0f + 0.5f, 0.0f, 255.0f);
            outBytes[oidx + 3] = (uint8_t)clampf(sa * 255.0f + 0.5f, 0.0f, 255.0f);
        }
    }

    FILE* fo = std::fopen(argv[2], "wb");
    if (!fo) {
        std::fprintf(stderr, "Failed to open output file: %s\n", argv[2]);
        return 1;
    }
    std::fwrite(outBytes.data(), 1, outBytes.size(), fo);
    std::fclose(fo);
    return 0;
}
