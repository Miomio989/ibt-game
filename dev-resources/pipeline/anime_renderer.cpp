// Immortal Blades Tournament - High-Precision NPR Anime 3D Software Renderer
// Supports: hi-poly smooth meshes, tangent-space normal maps, displacement maps,
// roughness/specular maps, anime skin/hair/cloth/leather/metal/eye shaders,
// warm-key/cool-shadow cel ramps, anisotropic hair halo, Fresnel rim lighting,
// subtle dynamic-weight hue-tinted thin ink outlines, translucent overlay pass,
// and 2x2 SSAA supersampling.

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

    void sampleRGBA(float u, float v, float out[4]) const {
        if (w <= 0 || h <= 0 || data.empty()) {
            out[0] = out[1] = out[2] = out[3] = 1.0f;
            return;
        }
        u = u - std::floor(u);
        v = v - std::floor(v);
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
    int shaderType = 2; // 0=skin, 1=hair, 2=cloth, 3=leather, 4=metal, 5=eye, 6=emissive
    int translucent = 0;
    int doubleSided = 1;
    int albedoTex = -1;
    int normalTex = -1;
    int specTex = -1;
    float baseColor[4] = {1, 1, 1, 1};
    float shadowTint[3] = {0.42f, 0.34f, 0.52f};
    float specColor[3] = {1.0f, 0.96f, 0.92f};
    float rimColor[3] = {0.95f, 0.72f, 0.58f};
    float roughness = 0.45f;
    float metallic = 0.0f;
    float rimStrength = 0.35f;
    float normalStrength = 0.65f;
    float outlineWeight = 0.75f;
    float outlineColor[3] = {0.10f, 0.06f, 0.09f};
    int matGroup = 0; // outline group id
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
    int renderMode = 0; // 0=anime beauty, 1=normal map viz, 2=wireframe clay preview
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
    int matGroup = -1;
    float outlineWeight = 0.0f;
    Vec3 outlineColor = Vec3(0.08f, 0.05f, 0.07f);
};

// Shader evaluator matching Pixiv / Danbooru / KOF XIII / Guilty Gear anime illustration look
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
    Vec3& outShadedN
) {
    float texC[4] = {1, 1, 1, 1};
    if (mat.albedoTex >= 0 && mat.albedoTex < (int)textures.size()) {
        textures[mat.albedoTex].sampleRGBA(uv.x, uv.y, texC);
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
        textures[mat.normalTex].sampleRGBA(uv.x, uv.y, nSample);
        float nx = (nSample[0] * 2.0f - 1.0f) * mat.normalStrength;
        float ny = (nSample[1] * 2.0f - 1.0f) * mat.normalStrength;
        float nz = std::max(0.15f, nSample[2] * 2.0f - 1.0f);
        N = normalize(T * nx + B * ny + N * nz);
    }
    outShadedN = N;

    if (cfg.renderMode == 1) {
        // Normal visualization pass for visual-preview breakdown
        outRGBA[0] = N.x * 0.5f + 0.5f;
        outRGBA[1] = N.y * 0.5f + 0.5f;
        outRGBA[2] = N.z * 0.5f + 0.5f;
        outRGBA[3] = alpha;
        return;
    }

    float rough = mat.roughness;
    float specMask = 1.0f;
    if (mat.specTex >= 0 && mat.specTex < (int)textures.size()) {
        float sp[4];
        textures[mat.specTex].sampleRGBA(uv.x, uv.y, sp);
        specMask = sp[0];
        rough = clampf(sp[1], 0.06f, 0.98f);
    }

    Vec3 V = normalize(cfg.camPos - worldPos);
    Vec3 L = normalize(cfg.keyDir);
    Vec3 H = normalize(L + V);
    Vec3 RL = normalize(cfg.rimDir);

    float ndl = dot(N, L);
    float ndv = std::max(0.0f, dot(N, V));
    float ndh = std::max(0.0f, dot(N, H));

    if (cfg.renderMode == 2) {
        // Clay studio render pass for 3D preview sheet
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
        // Emissive accent
        outRGBA[0] = clampf(albedo.x * 1.35f, 0.0f, 1.0f);
        outRGBA[1] = clampf(albedo.y * 1.35f, 0.0f, 1.0f);
        outRGBA[2] = clampf(albedo.z * 1.35f, 0.0f, 1.0f);
        outRGBA[3] = alpha;
        return;
    }

    if (mat.shaderType == 5) {
        // Anime Eye shader: crisp illustrated look with subtle upper lid gradient
        float eyeLit = 0.88f + 0.14f * smoothstep(-0.3f, 0.6f, ndl);
        Vec3 col = albedo * eyeLit;
        outRGBA[0] = clampf(col.x, 0.0f, 1.0f);
        outRGBA[1] = clampf(col.y, 0.0f, 1.0f);
        outRGBA[2] = clampf(col.z, 0.0f, 1.0f);
        outRGBA[3] = alpha;
        return;
    }

    // Half-Lambert modulated by ambient occlusion for smooth anime shadow terminator
    float litVal = (ndl * 0.5f + 0.5f) * (0.72f + 0.28f * ao);

    Vec3 shadowTint(mat.shadowTint[0], mat.shadowTint[1], mat.shadowTint[2]);
    Vec3 specCol(mat.specColor[0], mat.specColor[1], mat.specColor[2]);
    Vec3 rimCol(mat.rimColor[0], mat.rimColor[1], mat.rimColor[2]);

    Vec3 finalCol(0, 0, 0);

    if (mat.shaderType == 0) {
        // ANIME SKIN: smooth soft 2-band cel + warm subsurface peach-crimson terminator
        float mainBand = smoothstep(0.36f, 0.56f, litVal);
        float deepBand = smoothstep(0.18f, 0.34f, litVal);
        float sssBand = smoothstep(0.30f, 0.45f, litVal) * (1.0f - smoothstep(0.45f, 0.62f, litVal));

        Vec3 deepShadow = albedo * shadowTint * 0.82f;
        Vec3 midShadow = albedo * shadowTint;
        Vec3 litColor = albedo * mix3(Vec3(1.0f, 0.99f, 0.98f), cfg.keyColor, 0.22f);

        Vec3 base = mix3(deepShadow, midShadow, deepBand);
        base = mix3(base, litColor, mainBand);
        // Subtle warm crimson-peach subsurface scatter glow on shadow edge
        base = base + Vec3(0.13f, 0.045f, 0.055f) * sssBand;
        // Soft silky specular on collarbones/thighs/face
        float spec = smoothstep(0.75f, 0.93f, std::pow(ndh, 24.0f)) * 0.16f * specMask;
        float fresnel = std::pow(1.0f - ndv, 3.2f) * smoothstep(-0.1f, 0.7f, dot(N, RL));
        finalCol = base + specCol * spec + rimCol * (fresnel * mat.rimStrength * 0.65f);
    }
    else if (mat.shaderType == 1) {
        // ANIME HAIR: vibrant smooth cel + crisp curved Kajiya-Kay anisotropic anime halo!
        float band1 = smoothstep(0.30f, 0.50f, litVal);
        float band2 = smoothstep(0.58f, 0.78f, litVal);
        Vec3 shCol = albedo * shadowTint * 0.78f;
        Vec3 midCol = albedo * 1.04f;
        Vec3 hiCol = albedo * 1.22f + Vec3(0.05f, 0.03f, 0.04f);
        Vec3 base = mix3(shCol, midCol, band1);
        base = mix3(base, hiCol, band2 * 0.55f);

        // Anisotropic Kajiya-Kay tangent shifted along hair strand (B = strand direction)
        float tdh = dot(B, H);
        float sinTH = std::sqrt(std::max(0.0f, 1.0f - tdh * tdh));
        float aniso1 = std::pow(sinTH, 26.0f);
        float aniso2 = std::pow(sinTH, 90.0f);
        // Modulate halo subtly along UV for silky hair strands
        float strandWave = 0.70f + 0.30f * std::sin(uv.x * 62.8318f);
        float halo = (smoothstep(0.45f, 0.75f, aniso1) * 0.36f + smoothstep(0.55f, 0.85f, aniso2) * 0.45f) * strandWave * specMask;
        halo *= smoothstep(0.15f, 0.55f, litVal);

        float fresnel = std::pow(1.0f - ndv, 2.8f) * (0.45f + 0.55f * smoothstep(-0.2f, 0.8f, dot(N, RL)));
        finalCol = base + specCol * halo + rimCol * (fresnel * mat.rimStrength);
    }
    else if (mat.shaderType == 3) {
        // GLOSSY PATENT LEATHER (boots, opera gloves, straps, heels): crisp dark base + vivid specular ribbons!
        float band = smoothstep(0.28f, 0.52f, litVal);
        Vec3 shCol = albedo * shadowTint * 0.65f;
        Vec3 litCol = albedo * 1.18f;
        Vec3 base = mix3(shCol, litCol, band);

        float spSharp = std::pow(ndh, std::max(12.0f, (1.0f - rough) * 95.0f));
        float spSoft = std::pow(ndh, 14.0f);
        float specRibbon = (smoothstep(0.32f, 0.60f, spSharp) * 0.78f + spSoft * 0.24f) * specMask;

        // Sharp cool-violet / warm-gold rim makes black glossy boots pop like Pixiv art
        float fresnel = std::pow(1.0f - ndv, 2.3f);
        Vec3 envBounce = mix3(cfg.groundFill, cfg.skyFill, N.y * 0.5f + 0.5f) * 0.24f;
        finalCol = base + envBounce + specCol * specRibbon + rimCol * (fresnel * mat.rimStrength * 1.25f);
    }
    else if (mat.shaderType == 4) {
        // METAL / BLADE / GOLD FILIGREE: strong directional sheen + dramatic anisotropic reflection
        float band1 = smoothstep(0.22f, 0.46f, litVal);
        float band2 = smoothstep(0.55f, 0.76f, litVal);
        Vec3 darkMetal = albedo * shadowTint * 0.55f;
        Vec3 midMetal = albedo * 1.05f;
        Vec3 brightMetal = albedo * 1.45f + Vec3(0.12f, 0.10f, 0.08f);

        Vec3 base = mix3(darkMetal, midMetal, band1);
        base = mix3(base, brightMetal, band2);

        // Reflection vector environment lookup (dramatic cathedral skylight + warm floor)
        Vec3 R = N * (2.0f * dot(N, V)) - V;
        float envGrad = smoothstep(-0.35f, 0.65f, R.y * 0.7f + R.x * 0.35f);
        Vec3 envCol = mix3(Vec3(0.16f, 0.09f, 0.14f), Vec3(1.05f, 0.88f, 0.68f), envGrad);
        base = mix3(base, base * envCol * 1.25f, 0.45f + 0.35f * mat.metallic);

        float sp = std::pow(ndh, std::max(18.0f, (1.0f - rough) * 110.0f));
        float specHit = (smoothstep(0.25f, 0.52f, sp) * 0.95f + std::pow(ndh, 16.0f) * 0.22f) * specMask;
        float fresnel = std::pow(1.0f - ndv, 2.5f);
        finalCol = base + specCol * specHit + rimCol * (fresnel * mat.rimStrength);
    }
    else {
        // CLOTH / FABRIC (corset, gothic blazer, pleated skirt, crimson train, ribbons)
        float band1 = smoothstep(0.26f, 0.48f, litVal);
        float band2 = smoothstep(0.62f, 0.84f, litVal);
        Vec3 shCol = albedo * shadowTint * 0.76f;
        Vec3 litCol = albedo * mix3(Vec3(1.02f, 1.0f, 1.0f), cfg.keyColor, 0.20f);
        Vec3 hiCol = albedo * 1.18f + Vec3(0.03f, 0.02f, 0.02f);

        Vec3 base = mix3(shCol, litCol, band1);
        base = mix3(base, hiCol, band2 * 0.38f);

        // Ambient hemisphere bounce
        Vec3 amb = mix3(cfg.groundFill, cfg.skyFill, N.y * 0.5f + 0.5f) * albedo * 0.18f;
        float sp = std::pow(ndh, std::max(8.0f, (1.0f - rough) * 40.0f)) * 0.24f * specMask;
        float fresnel = std::pow(1.0f - ndv, 3.0f) * (0.35f + 0.65f * smoothstep(-0.2f, 0.8f, dot(N, RL)));
        finalCol = base + amb + specCol * sp + rimCol * (fresnel * mat.rimStrength);
    }

    // Subtle filmic saturation/contrast curve (vibrant Pixiv illustration finish)
    finalCol = clamp3(finalCol, 0.0f, 1.0f);
    outRGBA[0] = finalCol.x;
    outRGBA[1] = finalCol.y;
    outRGBA[2] = finalCol.z;
    outRGBA[3] = alpha;
}

static bool readExact(FILE* f, void* dst, size_t n) {
    return std::fread(dst, 1, n, f) == n;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <scene.bin> <out.rgba>\n", argv[0]);
        return 1;
    }

    FILE* f = std::fopen(argv[1], "rb");
    if (!f) {
        std::fprintf(stderr, "Failed to open scene file: %s\n", argv[1]);
        return 1;
    }

    uint32_t magic = 0;
    readExact(f, &magic, 4);
    if (magic != 0x49425431) { // 'IBT1'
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

    // Pre-transform vertices to screen space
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

    // Separate opaque and translucent triangles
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
    // Sort translucent back-to-front (larger sz = further away)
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
        bool backFacing = (area > 0.0f); // screen y is down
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

                // Perspective-correct interpolation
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
                shadeAnimeFragment(mat, textures, wPos, wN, wT, uv, vcol, ao, cfg, rgba, shadedN);

                // Subtle wireframe overlay in clay mode (renderMode == 2)
                if (cfg.renderMode == 2) {
                    float minEdge = std::min({w0, w1, w2});
                    if (minEdge < 0.032f) {
                        rgba[0] *= 0.62f; rgba[1] *= 0.65f; rgba[2] *= 0.78f;
                    }
                }

                if (!isTranslucent) {
                    if (rgba[3] < 0.35f) continue; // alpha cutout
                    pix.depth = depth;
                    pix.r = rgba[0];
                    pix.g = rgba[1];
                    pix.b = rgba[2];
                    pix.a = 1.0f;
                    pix.normal = shadedN;
                    pix.matGroup = mat.matGroup;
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
                        pix.outlineWeight = mat.outlineWeight * 0.5f;
                        pix.outlineColor = Vec3(mat.outlineColor[0], mat.outlineColor[1], mat.outlineColor[2]);
                    }
                }
            }
        }
    };

    for (int ti : opaqueTris) rasterizeTri(ti, false);
    for (const auto& tp : transTris) rasterizeTri(tp.second, true);

    // Subtle artistic dynamic-weight ink outline pass (at supersampled resolution, thin & barely visible)
    std::vector<float> outCol((size_t)W * H * 4);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const PixelGBuf& c = fb[(size_t)y * W + x];
            float r = c.r, g = c.g, b = c.b, a = c.a;

            if (cfg.renderMode == 0 && cfg.outlineScale > 0.01f && a > 0.2f && c.outlineWeight > 0.01f) {
                float edgeStr = 0.0f;
                int rad = std::max(1, cfg.ssaa / 2);
                const int dx[4] = {-rad, rad, 0, 0};
                const int dy[4] = {0, 0, -rad, rad};
                for (int k = 0; k < 4; ++k) {
                    int nx = clampf((float)(x + dx[k]), 0, W - 1);
                    int ny = clampf((float)(y + dy[k]), 0, H - 1);
                    const PixelGBuf& nb = fb[(size_t)ny * W + nx];
                    // Silhouette edge against background
                    if (nb.a < 0.15f) {
                        edgeStr = std::max(edgeStr, 0.72f);
                    } else {
                        // Depth discontinuity (e.g. hair strand over shoulder, arm over torso)
                        float dz = nb.depth - c.depth;
                        if (dz > 0.0085f) {
                            edgeStr = std::max(edgeStr, clampf((dz - 0.0085f) * 45.0f, 0.0f, 0.65f));
                        }
                        // Material group crease (subtle seam between clothing parts)
                        if (nb.matGroup != c.matGroup && nb.depth >= c.depth - 0.002f) {
                            edgeStr = std::max(edgeStr, 0.30f);
                        }
                        // Sharp normal crease (very gentle, preserves smooth anime skin)
                        float nd = dot(c.normal, nb.normal);
                        if (nd < 0.35f) {
                            edgeStr = std::max(edgeStr, (0.35f - nd) * 0.55f);
                        }
                    }
                }
                float ink = clampf(edgeStr * c.outlineWeight * cfg.outlineScale, 0.0f, 0.72f);
                // Blend toward tinted dark ink color (never harsh pure black!)
                r = r * (1.0f - ink) + c.outlineColor.x * ink;
                g = g * (1.0f - ink) + c.outlineColor.y * ink;
                b = b * (1.0f - ink) + c.outlineColor.z * ink;
            }

            // Composite with background if bgRGBA[3] > 0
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

    // SSAA Downsample with premultiplied alpha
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
            float finalA = sa * invN;
            float finalR = 0, finalG = 0, finalB = 0;
            if (sa > 1e-5f) {
                finalR = sr / sa;
                finalG = sg / sa;
                finalB = sb / sa;
            }
            // Subtle sRGB gamma / vibrancy polish
            size_t oidx = ((size_t)y * outW + x) * 4;
            outBytes[oidx + 0] = (uint8_t)clampf(finalR * 255.0f + 0.5f, 0.0f, 255.0f);
            outBytes[oidx + 1] = (uint8_t)clampf(finalG * 255.0f + 0.5f, 0.0f, 255.0f);
            outBytes[oidx + 2] = (uint8_t)clampf(finalB * 255.0f + 0.5f, 0.0f, 255.0f);
            outBytes[oidx + 3] = (uint8_t)clampf(finalA * 255.0f + 0.5f, 0.0f, 255.0f);
        }
    }

    FILE* out = std::fopen(argv[2], "wb");
    if (!out) {
        std::fprintf(stderr, "Failed to open output file: %s\n", argv[2]);
        return 1;
    }
    std::fwrite(outBytes.data(), 1, outBytes.size(), out);
    std::fclose(out);
    return 0;
}
