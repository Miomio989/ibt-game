// Immortal Blades Tournament — Studio NPR Anime Illustration 3D Software Renderer (v5)
// Calibrated to PaintTool SAI / Pixiv 2D Anime Illustrations (face-stylization-template.png,
// concept 1.png & 2.jpg), Guilty Gear Strive, Granblue Fantasy Versus, KOF XIII, and Project Diva.
//
// Key v5 Upgrades:
//   * Fast Directional Cast-Shadow Map (1024x1024) with material-aware anime shadow rules:
//       - Hair casts crisp translucent rosy-peach cel shadows directly onto forehead/cheeks
//       - Head/Jaw casts crisp anatomical chin shadow onto neck
//       - Garments cast clean occlusion shadows onto thighs/arms
//       - Face self-shadowing suppressed for 100% pure PaintTool SAI skin clarity
//   * Eyebrow-through-Bangs stylistic ghosting (exact Pixiv / Guilty Gear / template.png look)
//   * Face-clamped key lighting + PaintTool SAI airbrush-cel face shader
//   * Cohesive silky PaintTool SAI hair shader with comb-tooth Angel-Ring halo + backlit tip translucency
//   * Graphic razor-edged anime patent-leather specular slashes (1.png boots/gloves)
//   * Smooth subpixel variable-weight colored ink lineart (thin, expressive, zero jagged aliasing)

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
inline float softKnee(float c) {
    const float k = 0.80f;
    if (c <= k) return c;
    return k + (1.0f - k) * (1.0f - std::exp(-(c - k) / (1.0f - k) * 1.35f));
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
                out[c] = (p00[c]*w00 + p10[c]*w10 + p01[c]*w01 + p11[c]*w11) * (1.0f / 255.0f);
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
    Vec3 albedo = Vec3(1, 1, 1);   // v8: local base colour -> colour-tinted ink lineart
    // Eyebrow-through-bangs ghost channel (Pixiv / Guilty Gear / template.png)
    float browDepth = 1e9f;
    float browAlpha = 0.0f;
    Vec3 browColor = Vec3(0.16f, 0.08f, 0.12f);
};

// ============================================================================
// DIRECTIONAL ANIME SHADOW MAP (Light-Space Orthographic Depth + Caster Shader)
// ============================================================================
struct ShadowMap {
    int res = 2048;
    bool enabled = false;
    Vec3 origin = Vec3(0, 0, 0);
    Vec3 axisX = Vec3(1, 0, 0);
    Vec3 axisY = Vec3(0, 1, 0);
    Vec3 axisZ = Vec3(0, 0, 1); // points TOWARD light
    float minX = -1, maxX = 1, minY = -1, maxY = 1, minZ = -1, maxZ = 1;
    float invSpanX = 1, invSpanY = 1;
    std::vector<float> zbuf;
    std::vector<int8_t> casterType;

    void project(const Vec3& p, float& sx, float& sy, float& lz) const {
        Vec3 d = p - origin;
        float lx = dot(d, axisX);
        float ly = dot(d, axisY);
        lz = dot(d, axisZ);
        sx = (lx - minX) * invSpanX * (res - 1);
        sy = (ly - minY) * invSpanY * (res - 1);
    }

    // Returns (hairShadowOnFace, generalShadow)
    void sampleAnimeShadow(const Vec3& worldPos, int recvShader, float& outHairShadow, float& outCastShadow) const {
        outHairShadow = 0.0f;
        outCastShadow = 0.0f;
        if (!enabled) return;
        float sx, sy, lz;
        project(worldPos, sx, sy, lz);
        if (sx < 1.5f || sx >= res - 2.5f || sy < 1.5f || sy >= res - 2.5f) return;

        // Soft 3x3 PCF with material-aware anime shadow filtering
        int cx = (int)std::round(sx);
        int cy = (int)std::round(sy);
        float hairHits = 0.0f;
        float genHits = 0.0f;
        float wSum = 0.0f;
        const float kW[9] = {0.75f, 1.0f, 0.75f, 1.0f, 1.5f, 1.0f, 0.75f, 1.0f, 0.75f};
        int ki = 0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int ix = cx + dx;
                int iy = cy + dy;
                float w = kW[ki++];
                wSum += w;
                size_t idx = (size_t)iy * res + ix;
                float smZ = zbuf[idx];
                int8_t ct = casterType[idx];
                if (ct < 0) continue;

                // Hair casting onto Face: silky tight shadow hugging right beneath bangs!
                if (ct == 1 && recvShader == 7) {
                    float dz = smZ - lz;
                    if (dz > 0.0045f && dz < 0.042f) {
                        hairHits += w;
                    }
                }
                // Head-on-neck uses silky smooth analytical AO (zero coarse shadow-map texel serration!)
                // Garment casting onto skin/stockings
                else if ((ct == 2 || ct == 3) && (recvShader == 0 || recvShader == 8)) {
                    if (smZ > lz + 0.016f) {
                        genHits += w;
                    }
                }
                // Hair/Head casting onto collar/cloth
                else if ((ct == 1 || ct == 7) && recvShader == 2) {
                    if (smZ > lz + 0.020f) {
                        genHits += w * 0.72f;
                    }
                }
            }
        }
        outHairShadow = smoothstep(0.22f, 0.68f, hairHits / wSum);
        outCastShadow = smoothstep(0.26f, 0.74f, genHits / wSum);
    }
};

inline void buildShadowMap(
    ShadowMap& sm,
    const std::vector<Vertex>& verts,
    const std::vector<Triangle>& tris,
    const std::vector<Material>& materials,
    const RenderConfig& cfg
) {
    // Only build character shadow map when character shaders are present (skip architectural stage passes)
    bool hasChar = false;
    for (const auto& m : materials) {
        if (m.shaderType == 7 || m.shaderType == 0 || m.shaderType == 1) {
            hasChar = true;
            break;
        }
    }
    if (!hasChar || cfg.renderMode != 0) {
        sm.enabled = false;
        return;
    }

    // Use a slightly elevated anime key-shadow direction (clean downward bang & chin shadows!)
    Vec3 k = normalize(cfg.keyDir);
    Vec3 sDir = normalize(Vec3(k.x * 0.32f, 0.72f, 0.62f));
    Vec3 upRef = (std::fabs(sDir.y) > 0.95f) ? Vec3(0, 0, 1) : Vec3(0, 1, 0);
    sm.axisZ = sDir;
    sm.axisX = normalize(cross(upRef, sm.axisZ));
    sm.axisY = normalize(cross(sm.axisZ, sm.axisX));
    sm.origin = Vec3(0, 0, 0);

    float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f, minZ = 1e9f, maxZ = -1e9f;
    for (const auto& v : verts) {
        float lx = dot(v.pos, sm.axisX);
        float ly = dot(v.pos, sm.axisY);
        float lz = dot(v.pos, sm.axisZ);
        if (lx < minX) minX = lx;
        if (lx > maxX) maxX = lx;
        if (ly < minY) minY = ly;
        if (ly > maxY) maxY = ly;
        if (lz < minZ) minZ = lz;
        if (lz > maxZ) maxZ = lz;
    }
    float padX = std::max(0.08f, (maxX - minX) * 0.05f);
    float padY = std::max(0.08f, (maxY - minY) * 0.05f);
    sm.minX = minX - padX; sm.maxX = maxX + padX;
    sm.minY = minY - padY; sm.maxY = maxY + padY;
    sm.minZ = minZ - 0.1f; sm.maxZ = maxZ + 0.1f;
    sm.invSpanX = 1.0f / std::max(1e-4f, sm.maxX - sm.minX);
    sm.invSpanY = 1.0f / std::max(1e-4f, sm.maxY - sm.minY);
    sm.res = 2048;
    sm.zbuf.assign((size_t)sm.res * sm.res, -1e9f);
    sm.casterType.assign((size_t)sm.res * sm.res, -1);
    sm.enabled = true;

    struct SProj { float sx, sy, lz; };
    std::vector<SProj> sp(verts.size());
    for (size_t i = 0; i < verts.size(); ++i) {
        sm.project(verts[i].pos, sp[i].sx, sp[i].sy, sp[i].lz);
    }

    int R = sm.res;
    for (const auto& t : tris) {
        const Material& mat = materials[t.matId];
        if (mat.translucent || mat.shaderType == 6 || mat.shaderType == 5) continue;
        // Only hair, head, cloth, leather cast shadows
        if (mat.shaderType != 1 && mat.shaderType != 7 && mat.shaderType != 2 && mat.shaderType != 3) continue;
        const SProj& p0 = sp[t.i0];
        const SProj& p1 = sp[t.i1];
        const SProj& p2 = sp[t.i2];
        float area = (p1.sx - p0.sx) * (p2.sy - p0.sy) - (p1.sy - p0.sy) * (p2.sx - p0.sx);
        if (std::fabs(area) < 1e-4f) continue;
        float invA = 1.0f / area;

        int x0 = std::max(0, (int)std::floor(std::min({p0.sx, p1.sx, p2.sx})));
        int x1 = std::min(R - 1, (int)std::ceil(std::max({p0.sx, p1.sx, p2.sx})));
        int y0 = std::max(0, (int)std::floor(std::min({p0.sy, p1.sy, p2.sy})));
        int y1 = std::min(R - 1, (int)std::ceil(std::max({p0.sy, p1.sy, p2.sy})));
        int8_t st = (int8_t)mat.shaderType;

        for (int y = y0; y <= y1; ++y) {
            float py = y + 0.5f;
            for (int x = x0; x <= x1; ++x) {
                float px = x + 0.5f;
                float w0 = ((p1.sx - px) * (p2.sy - py) - (p1.sy - py) * (p2.sx - px)) * invA;
                float w1 = ((p2.sx - px) * (p0.sy - py) - (p2.sy - py) * (p0.sx - px)) * invA;
                float w2 = 1.0f - w0 - w1;
                if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;
                float lz = w0 * p0.lz + w1 * p1.lz + w2 * p2.lz;
                size_t idx = (size_t)y * R + x;
                // Closer to light = larger lz
                if (lz > sm.zbuf[idx]) {
                    sm.zbuf[idx] = lz;
                    sm.casterType[idx] = st;
                }
            }
        }
    }
}

inline void shadeAnimeFragment(
    const Material& mat,
    const std::vector<Texture>& textures,
    const ShadowMap& smap,
    const Vec3& worldPos,
    const Vec3& smoothN,
    const Vec3& smoothT,
    const Vec2& uv,
    const Vec3& vcol,
    float ao,
    const RenderConfig& cfg,
    float outRGBA[4],
    Vec3& outShadedN,
    float& outNdl,
    float& outBrowAlpha,
    Vec3& outBrowCol,
    Vec3& outAlbedo
) {
    outBrowAlpha = 0.0f;
    outBrowCol = Vec3(0, 0, 0);
    outAlbedo = Vec3(1, 1, 1);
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
            // Eyebrow ghost flag encoded in ILM R > 0.82 (lip spec lives in 0.0..0.72)
            if (specMask > 0.82f && ilmUnlitMask > 0.65f) {
                outBrowAlpha = clampf((specMask - 0.82f) / 0.18f, 0.0f, 1.0f);
                outBrowCol = albedo;
                specMask = 0.0f; // eyebrows are matte ink!
            }
        } else {
            rough = clampf(sp[1], 0.06f, 0.98f);
        }
    }
    outAlbedo = albedo;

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
        float eyeLit = 0.95f + 0.05f * smoothstep(-0.4f, 0.6f, ndl);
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

    float hairCastSh = 0.0f, genCastSh = 0.0f;
    if (mat.shaderType == 7 || mat.shaderType == 0 || mat.shaderType == 8 || mat.shaderType == 2) {
        smap.sampleAnimeShadow(worldPos, mat.shaderType, hairCastSh, genCastSh);
    }

    // Chromatic ambient hemisphere: cool violet sky above, warm umber ground bounce below.
    float upness = clampf(N.y * 0.5f + 0.5f, 0.0f, 1.0f);
    Vec3 ambientHemi = mix3(cfg.groundFill, cfg.skyFill, upness);

    // Half-Lambert wrapped anime lighting modulated by baked anatomical AO
    float litVal = (ndl * 0.5f + 0.5f) * (0.74f + 0.26f * ao);
    Vec3 finalCol(0, 0, 0);

    if (mat.shaderType == 7) {
        // =====================================================================
        // SHADER 7: PAINTTOOL SAI / PIXIV ANIME FACE (face-stylization-template.png)
        //  * Clamped stylized face key light (never casts harsh under-eye or ugly 3D shadows)
        //  * Soft 3-band airbrush cel: warm rose core shadow -> cool plum deep shadow
        //  * Crisp translucent rosy-peach hair-bang cast shadow onto forehead & temples
        //  * 100% crisp unlit-preserved illustrated eyes, lashes, double-lid, nose & lip ink
        // =====================================================================
        Vec3 Lface = normalize(Vec3(L.x * 0.92f, clampf(L.y * 0.55f, 0.08f, 0.36f), std::max(0.42f, L.z * 0.95f)));
        float fNdl = dot(N, Lface);
        float fLit = (fNdl * 0.5f + 0.5f) * (0.86f + 0.14f * ao);
        float biasedLit = fLit + (ilmShadowBias - 0.5f) * 0.44f;

        float mainCel = smoothstep(0.41f, 0.535f, biasedLit);
        float deepCel = smoothstep(0.26f, 0.36f, biasedLit);
        float sssBand = smoothstep(0.34f, 0.45f, biasedLit) * (1.0f - smoothstep(0.45f, 0.56f, biasedLit));

        Vec3 litSkin = albedo * mix3(Vec3(1.015f, 1.005f, 1.00f), clamp3(cfg.keyColor, 0.95f, 1.03f), 0.12f);
        Vec3 midShadow = albedo * shadowTint;
        Vec3 deepShadow = albedo * shadowTint * Vec3(0.90f, 0.83f, 0.89f);
        Vec3 shadedSkin = mix3(deepShadow, midShadow, deepCel);
        shadedSkin = mix3(shadedSkin, litSkin, mainCel);
        // Warm rosy-coral SSS warmth right along the shadow terminator
        shadedSkin = shadedSkin + Vec3(0.085f, 0.026f, 0.030f) * sssBand * (1.0f - ilmUnlitMask);

        // Crisp translucent anime bang cast-shadow strictly on forehead/brow/temples (uv.y > 0.37)
        float foreMask = smoothstep(0.35f, 0.44f, uv.y);
        Vec3 bangShCol = shadedSkin * Vec3(0.88f, 0.76f, 0.81f);
        shadedSkin = mix3(shadedSkin, bangShCol, hairCastSh * foreMask * 0.72f * (1.0f - ilmUnlitMask * 0.86f));

        // Nose-tip / cheekbone pinpoint gloss (delicate, never plastic)
        float noseSpec = smoothstep(0.86f, 0.97f, std::pow(ndh, 96.0f)) * 0.10f;
        float lipSpec = smoothstep(0.78f, 0.94f, std::pow(ndh, 72.0f)) * specMask * 0.16f;
        float rawFres = std::pow(1.0f - ndv, 3.6f) * smoothstep(-0.15f, 0.65f, dot(N, RL));
        float stepRim = smoothstep(0.28f, 0.60f, rawFres);
        shadedSkin = shadedSkin + specCol * (lipSpec + noseSpec) + rimCol * (stepRim * mat.rimStrength * 0.30f * (1.0f - ilmUnlitMask));

        Vec3 unlitIllustrative = albedo * (0.97f + 0.03f * mainCel);
        unlitIllustrative = mix3(unlitIllustrative, unlitIllustrative * Vec3(0.92f, 0.88f, 0.94f), hairCastSh * 0.18f);
        finalCol = mix3(shadedSkin, unlitIllustrative, clampf(ilmUnlitMask, 0.0f, 1.0f));
    }
    else if (mat.shaderType == 0) {
        // =====================================================================
        // SHADER 0: ANIME BODY SKIN (neck, clavicles, shoulders, arms, thighs)
        //  * 3-band cel with a warm rose core shadow and a cool plum deep shadow
        //  * Reflected-light band at the terminator (the "anime bounce" that reads as volume)
        // =====================================================================
        float castSh = std::max(hairCastSh * 0.78f, genCastSh * 0.88f);
        float aoShadow = smoothstep(0.87f, 0.75f, ao);
        float effLit = litVal * (1.0f - castSh * 0.42f) * (1.0f - aoShadow * 0.52f);

        float mainCel = smoothstep(0.495f, 0.545f, effLit);
        float deepCel = smoothstep(0.33f, 0.395f, effLit);
        float sssBand = smoothstep(0.30f, 0.40f, effLit) * (1.0f - smoothstep(0.40f, 0.50f, effLit));
        float reflBand = smoothstep(0.455f, 0.515f, effLit) * (1.0f - smoothstep(0.515f, 0.585f, effLit));

        Vec3 litColor = albedo * mix3(Vec3(1.02f, 1.00f, 0.995f), clamp3(cfg.keyColor, 0.92f, 1.03f), 0.14f);
        Vec3 midShadow = albedo * shadowTint;
        Vec3 deepShadow = albedo * shadowTint * Vec3(0.90f, 0.82f, 0.88f);

        Vec3 base = mix3(deepShadow, midShadow, deepCel);
        base = mix3(base, litColor, mainCel);
        base = base + Vec3(0.090f, 0.028f, 0.034f) * sssBand;
        base = base + albedo * Vec3(0.055f, 0.045f, 0.075f) * reflBand;

        // Crisp translucent cast-shadow tint (clean chin shadow on neck!)
        base = mix3(base, base * Vec3(0.90f, 0.78f, 0.82f), castSh * 0.45f * mainCel);

        float spec = smoothstep(0.90f, 0.985f, std::pow(ndh, 120.0f)) * 0.06f;
        float rawFres = std::pow(1.0f - ndv, 3.0f) * smoothstep(-0.10f, 0.65f, dot(N, RL));
        float stepRim = smoothstep(0.30f, 0.58f, rawFres);
        finalCol = base + specCol * spec + rimCol * (stepRim * mat.rimStrength * 0.46f) + ambientHemi * albedo * 0.05f;
    }
    else if (mat.shaderType == 8) {
        // =====================================================================
        // SHADER 8: SHEER NYLON STOCKINGS (Pixiv / Azur Lane / concept 2.jpg)
        // =====================================================================
        float sheer = std::pow(clampf(ndv, 0.0f, 1.0f), 1.38f);
        Vec3 skinUnder(0.98f, 0.87f, 0.82f);
        float sheerAmt = clampf(sheer * 0.56f * specMask, 0.0f, 0.62f);
        Vec3 nylonCol = mix3(albedo * 0.44f, mix3(albedo * 0.70f, skinUnder, 0.62f), sheerAmt);

        float effLit = litVal * (1.0f - genCastSh * 0.36f);
        float cel = smoothstep(0.34f, 0.45f, effLit);
        Vec3 shCol = nylonCol * shadowTint * 0.76f;
        Vec3 litCol = nylonCol * 1.12f;
        Vec3 base = mix3(shCol, litCol, cel);

        float sp = smoothstep(0.56f, 0.78f, std::pow(ndh, 38.0f)) * 0.14f * specMask * cel;
        float rawFres = std::pow(1.0f - ndv, 2.6f) * smoothstep(-0.15f, 0.75f, dot(N, RL));
        float stepRim = smoothstep(0.28f, 0.58f, rawFres);
        finalCol = base + specCol * sp + rimCol * (stepRim * mat.rimStrength * 0.56f);
    }
    else if (mat.shaderType == 1) {
        // =====================================================================
        // SHADER 1: PAINTTOOL SAI / PIXIV SILKY ANIME HAIR (KoF 13 / BlazBlue grade)
        //  * Saturated 3-tone cel shading with rich chromatic cool/warm shadows
        //  * Kajiya-Kay anisotropic strand highlight (real hair, not a plastic helmet)
        //  * Angel-Ring ribbon halo + comb-teeth break-up + backlit tip translucency
        // =====================================================================
        float band1 = smoothstep(0.40f, 0.49f, litVal);
        float band2 = smoothstep(0.66f, 0.78f, litVal);
        Vec3 shCol = albedo * shadowTint * 0.80f + Vec3(0.026f, 0.020f, 0.048f);
        Vec3 midCol = albedo * 1.14f + Vec3(0.020f, 0.016f, 0.032f);
        Vec3 hiCol = albedo * 1.32f + Vec3(0.050f, 0.044f, 0.060f);

        Vec3 base = mix3(shCol, midCol, band1);
        base = mix3(base, hiCol, band2 * 0.40f);

        // Kajiya-Kay anisotropic strand specular: highlight runs ACROSS the strand,
        // producing the broken jewel band of a painted Pixiv hair highlight.
        float TdotL = dot(T, L);
        float TdotV = dot(T, V);
        float sinTH = std::sqrt(std::max(0.0f, 1.0f - TdotL * TdotL)) *
                      std::sqrt(std::max(0.0f, 1.0f - TdotV * TdotV)) - TdotL * TdotV;
        float strandSpec = std::pow(std::max(0.0f, sinTH), 1.0f / std::max(0.055f, rough * 0.42f));
        strandSpec = smoothstep(0.42f, 0.72f, strandSpec);

        // v8 Pixiv / ArcSys Graphic Scalloped Angel-Ring Halo (visible on BOTH lit AND shadow halves!)
        // Crisp comb-tooth ribbon wrapping crown/bangs: bright specular on lit side, chromatic cool sheen on dark side.
        float zigzag = 0.034f * std::sin(uv.x * 18.849f + 0.4f) + 0.016f * std::cos(uv.x * 37.699f);
        float ringCoord = (N.y * 0.72f + H.y * 0.28f) + zigzag;
        float dRing1 = std::fabs(ringCoord - 0.36f);
        float ringMain = smoothstep(0.095f, 0.032f, dRing1);
        float ringCore = smoothstep(0.044f, 0.014f, dRing1);
        float ringSub  = smoothstep(0.046f, 0.015f, std::fabs(ringCoord - 0.15f)) * 0.34f;

        float comb = 0.36f + 0.64f * smoothstep(0.28f, 0.70f, specMask);
        float frontFacing = smoothstep(0.16f, 0.52f, ndv);
        float crownMask = smoothstep(0.80f, 0.38f, uv.y) * smoothstep(0.02f, 0.14f, uv.y);
        float litFactor = smoothstep(0.26f, 0.54f, litVal);
        // Keep 44% angel-ring presence on the shadow half (chromatic rim-tinted) so dark hair never reads flat!
        float haloMask = (0.44f + 0.56f * litFactor) * frontFacing * crownMask;
        float halo = (ringMain * 0.26f + ringCore * 0.48f + ringSub) * comb * haloMask;

        // Subtle PaintTool SAI translucent backlit tip glow near feathered hair ends
        float tipGlow = smoothstep(0.66f, 0.96f, uv.y) * (0.16f + 0.22f * std::pow(1.0f - ndv, 1.8f));
        Vec3 tipCol = mix3(albedo * 1.28f + Vec3(0.09f, 0.05f, 0.08f), rimCol, 0.48f);

        // Razor-slender crisp anime backlit hair rim (ZERO wide hazy fog bands!)
        float rawFres = std::pow(1.0f - ndv, 3.4f) * smoothstep(0.00f, 0.78f, dot(N, RL));
        float stepRim = smoothstep(0.32f, 0.58f, rawFres);

        Vec3 litHaloCol = mix3(albedo * 1.50f + Vec3(0.12f, 0.11f, 0.16f), specCol, 0.62f);
        Vec3 shHaloCol  = mix3(albedo * 1.26f + Vec3(0.06f, 0.07f, 0.14f), rimCol, 0.52f);
        Vec3 haloCol = mix3(shHaloCol, litHaloCol, litFactor);
        finalCol = base + haloCol * halo + specCol * (strandSpec * 0.26f * comb * frontFacing) + tipCol * (tipGlow * 0.26f) + rimCol * (stepRim * mat.rimStrength * 0.56f);
    }
    else if (mat.shaderType == 3) {
        // =====================================================================
        // SHADER 3: GRAPHIC ANIME PATENT LEATHER (KoF 13 / Azur Lane / 1.png boots & gloves)
        // =====================================================================
        float cel1 = smoothstep(0.32f, 0.42f, litVal);
        float cel2 = smoothstep(0.68f, 0.78f, litVal);
        Vec3 shCol = albedo * shadowTint * 0.78f + Vec3(0.024f, 0.020f, 0.044f);
        float patLum = (albedo.x + albedo.y + albedo.z) * 0.333f;
        float patGain = 1.48f - 0.46f * smoothstep(0.30f, 0.80f, patLum);   // v9: pale patent (Song Ha-eun boots) no longer clips to flat white
        Vec3 litCol = albedo * patGain + Vec3(0.046f, 0.042f, 0.068f) * (1.0f - 0.6f * smoothstep(0.30f, 0.80f, patLum));
        Vec3 hiCol = litCol * 1.16f + Vec3(0.028f, 0.026f, 0.042f);
        Vec3 base = mix3(shCol, litCol, cel1);
        base = mix3(base, hiCol, cel2 * 0.36f);

        float spSharp = std::pow(ndh, 36.0f);
        float slash1 = smoothstep(0.30f, 0.50f, spSharp) * 0.74f;   // v10: wider falloff -> graded gloss band, not a pasted white sticker
        float slash2 = smoothstep(0.56f, 0.64f, std::pow(ndh, 16.0f)) * 0.24f;
        float edgeSheen = smoothstep(0.46f, 0.62f, std::pow(1.0f - ndv, 2.0f)) * 0.34f;
        float rawFres = std::pow(1.0f - ndv, 2.1f) * smoothstep(-0.25f, 0.70f, dot(N, RL));
        float stepRim = smoothstep(0.20f, 0.44f, rawFres);
        finalCol = base + specCol * ((slash1 + slash2 + edgeSheen) * specMask) + rimCol * (stepRim * mat.rimStrength * 0.92f);
        finalCol = Vec3(softKnee(finalCol.x), softKnee(finalCol.y), softKnee(finalCol.z));
    }
    else if (mat.shaderType == 4) {
        // =====================================================================
        // SHADER 4: MIRROR STEEL & ANTIQUE GOLD ANIME METAL
        // =====================================================================
        float band1 = smoothstep(0.32f, 0.40f, litVal);
        float band2 = smoothstep(0.66f, 0.74f, litVal);
        Vec3 darkMetal = albedo * shadowTint * 0.48f;
        Vec3 midMetal = albedo * 1.08f;
        Vec3 brightMetal = albedo * 1.22f + Vec3(0.045f, 0.040f, 0.045f);   // v9: was 1.44+0.11 -> blown-out lavender/white blades

        Vec3 base = mix3(darkMetal, midMetal, band1);
        base = mix3(base, brightMetal, band2);

        Vec3 R = N * (2.0f * dot(N, V)) - V;
        float envGrad = smoothstep(-0.22f, 0.52f, R.y * 0.65f + R.x * 0.35f);
        // v10 graphic chrome: a crisp horizon split (cool dark floor / warm bright sky) with a thin bright
        // "horizon glint" line, the way KOF/GG/Granblue paint steel, instead of one smooth lavender gradient.
        float hz = R.y * 0.80f + R.x * 0.30f;
        float horizon = smoothstep(-0.05f, 0.05f, hz);
        float glint = smoothstep(0.075f, 0.0f, std::fabs(hz + 0.02f)) * 0.55f;
        float envMix = 0.55f * envGrad + 0.45f * horizon;
        Vec3 envCol = mix3(Vec3(0.30f, 0.34f, 0.46f), Vec3(1.04f, 1.02f, 1.00f), envMix);
        float paleSteel = smoothstep(0.62f, 0.92f, (albedo.x + albedo.y + albedo.z) * 0.333f);
        base = mix3(base, base * envCol * (1.18f - 0.16f * paleSteel), 0.50f + 0.30f * mat.metallic);
        base = base + Vec3(0.60f, 0.68f, 0.82f) * glint * 0.20f * specMask;

        float sp = std::pow(ndh, std::max(30.0f, (1.0f - rough) * 115.0f));
        float specHit = (smoothstep(0.38f, 0.46f, sp) * 0.94f + smoothstep(0.58f, 0.68f, std::pow(ndh, 18.0f)) * 0.22f) * specMask;
        float rawFres = std::pow(1.0f - ndv, 2.3f);
        float stepRim = smoothstep(0.28f, 0.52f, rawFres);
        finalCol = base + specCol * specHit * 0.86f + rimCol * (stepRim * mat.rimStrength * 0.80f);
        // v9 soft-knee highlight roll-off: bevel glints stay bright but steel keeps its colour & form in the lights
        finalCol = Vec3(softKnee(finalCol.x), softKnee(finalCol.y), softKnee(finalCol.z));
    }
    else if (mat.shaderType == 9) {
        // ARCHITECTURAL 3D STAGE SHADER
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
        // SHADER 2: KoF 13 / BLAZBLUE / PAINTTOOL SAI ANIME CLOTH & FABRIC
        // Crisp 3-step normal-driven cel + chromatic bounce + vivid fold & rim separation
        // (Dark fabrics stay rich slate/plum/indigo with readable sculpted folds!)
        // =====================================================================
        float effLit = litVal * (1.0f - genCastSh * 0.32f);
        float band1 = smoothstep(0.43f, 0.51f, effLit);
        float band2 = smoothstep(0.68f, 0.78f, effLit);
        float albLum = (albedo.x + albedo.y + albedo.z) * 0.333f;
        float darkBoost = smoothstep(0.32f, 0.08f, albLum);
        // v10 pale-fabric handling (NCSoft-style tone mapping): bright whites/creams used to hit
        // litCol*1.18 and clip to flat paper-white, erasing every pleat. Pale cloth now gets a gain
        // roll-off, a cooler/deeper fold shadow (so folds read) and a final soft-knee shoulder.
        float paleMask = smoothstep(0.58f, 0.92f, albLum);
        Vec3 shCol = albedo * shadowTint * (0.80f - 0.10f * paleMask) + Vec3(0.020f, 0.018f, 0.036f) * darkBoost
                   + Vec3(-0.010f, 0.000f, 0.020f) * paleMask;
        float litGain = 1.0f - 0.12f * paleMask;
        Vec3 litCol = albedo * mix3(Vec3(1.03f, 1.01f, 1.01f), clamp3(cfg.keyColor, 0.92f, 1.06f), 0.16f) * litGain
                    + Vec3(0.028f, 0.026f, 0.044f) * darkBoost;
        Vec3 hiCol = litCol * (1.18f - 0.13f * paleMask) + Vec3(0.034f, 0.030f, 0.042f) * (1.0f - paleMask);

        Vec3 base = mix3(shCol, litCol, band1);
        base = mix3(base, hiCol, band2 * 0.38f);

        // Fold crease darkening driven by baked AO (reads as sculpted cloth, not flat fill)
        float fold = smoothstep(0.92f, 0.55f, ao);
        base = base * (1.0f - fold * 0.18f);

        Vec3 amb = ambientHemi * (albedo + Vec3(0.04f, 0.04f, 0.06f) * darkBoost) * 0.15f;
        float satinMask = smoothstep(0.55f, 0.24f, rough);
        // v10: broad soft-edged satin sheen (was a hard-edged round "stuck spotlight" disc on skirts)
        float satin = smoothstep(0.30f, 0.86f, std::pow(ndh, 26.0f)) * 0.13f * satinMask * specMask * band1 * (1.0f - 0.5f * paleMask);
        float rawFres = std::pow(1.0f - ndv, 2.3f) * smoothstep(-0.20f, 0.72f, dot(N, RL));
        float stepRim = smoothstep(0.24f, 0.50f, rawFres);
        finalCol = base + amb + specCol * satin + rimCol * (stepRim * mat.rimStrength * (0.88f - 0.28f * paleMask));
        finalCol = Vec3(softKnee(finalCol.x), softKnee(finalCol.y), softKnee(finalCol.z));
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

    // Pass 0: Fast directional cast-shadow map
    ShadowMap smap;
    buildShadowMap(smap, verts, tris, materials, cfg);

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

    // Order opaque tris so face (shader 7) renders BEFORE hair (shader 1) -> enables brow-through-bangs!
    std::vector<int> faceTris, otherOpaqueTris, hairTris;
    std::vector<std::pair<float, int>> transTris;
    for (uint32_t i = 0; i < numTri; ++i) {
        const Triangle& t = tris[i];
        if (!pverts[t.i0].valid || !pverts[t.i1].valid || !pverts[t.i2].valid) continue;
        int st = materials[t.matId].shaderType;
        if (materials[t.matId].translucent) {
            float avgZ = (pverts[t.i0].sz + pverts[t.i1].sz + pverts[t.i2].sz) * (1.0f / 3.0f);
            transTris.push_back({avgZ, (int)i});
        } else if (st == 7) {
            faceTris.push_back((int)i);
        } else if (st == 1) {
            hairTris.push_back((int)i);
        } else {
            otherOpaqueTris.push_back((int)i);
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
                float browA = 0.0f;
                Vec3 browC(0, 0, 0);
                Vec3 albedoOut(1, 1, 1);
                shadeAnimeFragment(mat, textures, smap, wPos, wN, wT, uv, vcol, ao, cfg,
                                   rgba, shadedN, pixNdl, browA, browC, albedoOut);

                if (cfg.renderMode == 2) {
                    float minEdge = std::min({w0, w1, w2});
                    if (minEdge < 0.032f) {
                        rgba[0] *= 0.62f; rgba[1] *= 0.65f; rgba[2] *= 0.78f;
                    }
                }

                if (!isTranslucent) {
                    if (rgba[3] < 0.42f) continue;
                    // Record eyebrow ghost data when drawing face (shader 7)
                    if (mat.shaderType == 7 && browA > 0.05f) {
                        pix.browDepth = depth;
                        pix.browAlpha = browA;
                        pix.browColor = browC;
                    }
                    // Apply eyebrow-through-bangs stylistic ghosting when front bangs cover brows!
                    if (mat.shaderType == 1 && pix.browAlpha > 0.05f) {
                        float dzBrow = pix.browDepth - depth;
                        if (dzBrow > 0.0002f && dzBrow < 0.055f) {
                            float ghost = pix.browAlpha * 0.34f;
                            rgba[0] = rgba[0] * (1.0f - ghost) + pix.browColor.x * ghost;
                            rgba[1] = rgba[1] * (1.0f - ghost) + pix.browColor.y * ghost;
                            rgba[2] = rgba[2] * (1.0f - ghost) + pix.browColor.z * ghost;
                        }
                    }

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
                    pix.albedo = albedoOut;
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
                        pix.albedo = albedoOut;
                    }
                }
            }
        }
    };

    for (int ti : faceTris) rasterizeTri(ti, false);
    for (int ti : otherOpaqueTris) rasterizeTri(ti, false);
    for (int ti : hairTris) rasterizeTri(ti, false);
    for (const auto& tp : transTris) rasterizeTri(tp.second, true);

    // =========================================================================
    // v8 PAINTTOOL SAI VARIABLE-WEIGHT COLORED INK LINEART
    //  1. Edge detection in the G-buffer: silhouette (alpha), depth discontinuity,
    //     normal crease and material-group boundary, sampled on two rings so the
    //     silhouette line has real weight (2 px at SSAA) instead of a hairline.
    //  2. Weighted 3x3 reconstruction -> smooth anti-aliased line coverage.
    //  3. Line colour is derived from the LOCAL albedo (darkened, hue-shifted cool)
    //     so white cloth gets a blue-grey line and crimson silk gets a wine line:
    //     this is what separates a painted sprite from a "3D render with a border".
    // =========================================================================
    std::vector<float> edgeMask((size_t)W * H, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const PixelGBuf& c = fb[(size_t)y * W + x];
            if (c.a < 0.2f || c.outlineWeight <= 0.01f) continue;
            float e = 0.0f;
            float zThresh = (c.shaderType == 7) ? 0.0050f : ((c.shaderType == 1) ? 0.0038f : 0.0046f);
            for (int ring = 1; ring <= 2; ++ring) {
                float ringW = (ring == 1) ? 1.0f : 0.40f;
                for (int k = 0; k < 8; ++k) {
                    static const int RX[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
                    static const int RY[8] = {0, 0, -1, 1, -1, -1, 1, 1};
                    int nx = (int)clampf((float)(x + RX[k] * ring), 0.0f, (float)(W - 1));
                    int ny = (int)clampf((float)(y + RY[k] * ring), 0.0f, (float)(H - 1));
                    const PixelGBuf& nb = fb[(size_t)ny * W + nx];
                    float diagW = (k < 4) ? 1.0f : 0.707f;
                    float w = ringW * diagW;
                    if (nb.a < 0.15f) {
                        float silW = (c.shaderType == 1) ? 0.72f : 1.0f;
                        e = std::max(e, silW * w);
                    } else {
                        float dz = nb.depth - c.depth;
                        if (dz > zThresh) {
                            e = std::max(e, clampf((dz - zThresh) * 72.0f, 0.0f, 0.90f) * w);
                        }
                        if (nb.matGroup != c.matGroup && nb.depth >= c.depth - 0.002f) {
                            bool skinJoin = (c.shaderType == 7 && nb.shaderType == 0) || (c.shaderType == 0 && nb.shaderType == 7);
                            bool hairSelf = (c.shaderType == 1 && nb.shaderType == 1);
                            float grpW = skinJoin ? 0.0f : (hairSelf ? 0.30f : 0.46f);
                            e = std::max(e, grpW * w);
                        }
                        if (c.shaderType == 1 || c.shaderType == 2 || c.shaderType == 4) {
                            float nd = dot(c.normal, nb.normal);
                            float creaseLim = (c.shaderType == 1) ? 0.09f : 0.26f;
                            if (nd < creaseLim) {
                                e = std::max(e, (creaseLim - nd) * (c.shaderType == 1 ? 0.30f : 0.55f) * w);
                            }
                        }
                    }
                }
            }
            edgeMask[(size_t)y * W + x] = clampf(e, 0.0f, 1.0f);
        }
    }

    std::vector<float> edgeBlur((size_t)W * H, 0.0f);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            float sum = 0.0f, wsum = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = (int)clampf((float)(x + dx), 0.0f, (float)(W - 1));
                    int ny = (int)clampf((float)(y + dy), 0.0f, (float)(H - 1));
                    float w = (dx == 0 && dy == 0) ? 2.0f : ((dx == 0 || dy == 0) ? 1.0f : 0.6f);
                    sum += edgeMask[(size_t)ny * W + nx] * w;
                    wsum += w;
                }
            }
            edgeBlur[(size_t)y * W + x] = sum / wsum;
        }
    }

    std::vector<float> outCol((size_t)W * H * 4);
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const PixelGBuf& c = fb[(size_t)y * W + x];
            float r = c.r, g = c.g, b = c.b, a = c.a;

            if (cfg.renderMode == 0 && cfg.outlineScale > 0.01f && a > 0.2f && c.outlineWeight > 0.01f) {
                float litF = clampf(c.ndl * 0.5f + 0.5f, 0.0f, 1.0f);
                float penWeight = 0.72f + 0.38f * (1.0f - litF);
                float ink = clampf(edgeBlur[(size_t)y * W + x] * c.outlineWeight * cfg.outlineScale * penWeight, 0.0f, 0.74f);
                // Local-colour ink: preserves the painting's chroma inside the line.
                Vec3 inkCol(
                    c.albedo.x * 0.20f + c.outlineColor.x * 0.80f,
                    c.albedo.y * 0.19f + c.outlineColor.y * 0.80f,
                    c.albedo.z * 0.22f + c.outlineColor.z * 0.80f
                );
                inkCol = mix3(inkCol, Vec3(c.outlineColor.x, c.outlineColor.y, c.outlineColor.z), 0.35f);
                r = r * (1.0f - ink) + inkCol.x * ink;
                g = g * (1.0f - ink) + inkCol.y * ink;
                b = b * (1.0f - ink) + inkCol.z * ink;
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
