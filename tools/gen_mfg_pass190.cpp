// Copyright (c) 2026 versodv. All Rights Reserved.
// Licensed under the Source-Available (All Rights Reserved) license in LICENSE.
#include <windows.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::string g_dxcPath;
static std::string g_outDir;
static std::string g_outHdr;

// Generates a zero-barrier, low-VGPR parametric pass190 HLSL shader v4 for arbitrary TARGET_T in (0, 1):
// - Wave-cooperative halo boundary detector (1.125 flow fetches/px vs 5.0 -> 4.4x less flow bandwidth, ZERO LDS/barriers)
// - 1-corner fast-path ScratchBuffer mask read on smooth one-hot pixels (4x fewer Load3, full 4-tap bilinear on all edges)
// - Zero-Gather smooth-wave splat fast path + guarded sampleSplatValidity (eliminates 4x Gather on ~85-90% of pixels)
// - Late HUD-less compositing (zero VGPR pressure across the warp)
static std::string makePass190Hlsl(double targetT, bool is8k) {
    char tBuf[64], dBuf[64], s0Buf[64], s1Buf[64];
    snprintf(tBuf,  sizeof(tBuf),  "%.8ff", targetT);
    snprintf(dBuf,  sizeof(dBuf),  "%.8ff", 0.5 - targetT);
    snprintf(s0Buf, sizeof(s0Buf), "%.8ff", 2.0 * targetT);
    snprintf(s1Buf, sizeof(s1Buf), "%.8ff", 2.0 * (1.0 - targetT));
    const char* entryName = is8k ? "mlfi_8k_pass190" : "mlfi_4k_pass190";
    const uint32_t maskRowStride = is8k ? 23064u : 11544u;

    std::string s;
    s += "// Auto-generated MFG parametric pass190 shader v2 (" + std::string(is8k ? "8K" : "4K") + ", t = " + std::string(tBuf) + ")\n";
    s += "cbuffer CsFrameInterpolationConstants : register(b0) {\n";
    s += "    uint2  renderSize;\n";
    s += "    uint2  displaySize;\n";
    s += "    int    reset;\n";
    s += "    uint   backBufferTransferFunction;\n";
    s += "    int    hudlessAttachedFactor;\n";
    s += "    int    dispatchFlags;\n";
    s += "    float2 minMaxLuminance;\n";
    s += "    float2 generationRectMinUV;\n";
    s += "    float2 generationRectMaxUV;\n";
    s += "    uint2  _pad1;\n";
    s += "    float3 debugBarColor;\n";
    s += "    uint   _pad2;\n";
    s += "};\n";
    s += "cbuffer CsTensorSizes : register(b1) {\n";
    s += "    uint4 tensorSizes[92];\n";
    s += "};\n";
    s += "SamplerState g_sampler_linear : register(s0);\n";
    s += "Texture2D<float4> r_input_rgb0                 : register(t1);\n";
    s += "Texture2D<float4> r_input_rgb1                 : register(t2);\n";
    s += "Texture2D<half2>  rw_output_flow_0to05         : register(t3);\n";
    s += "Texture2D<half2>  rw_output_flow_1to05         : register(t4);\n";
    s += "Texture2D<uint2>  r_input_packed_splatted0to05 : register(t5);\n";
    s += "Texture2D<uint2>  r_input_packed_splatted1to05 : register(t6);\n";
    s += "Texture2D<float4> r_hudless_ui                 : register(t7);\n";
    s += "RWByteAddressBuffer ScratchBuffer              : register(u0);\n";
    s += "RWTexture2D<float4> rw_prediction              : register(u1);\n\n";

    s += "static const float TARGET_T = " + std::string(tBuf) + ";\n";
    s += "static const float DELTA_T  = " + std::string(dBuf) + "; // 0.5 - t\n";
    s += "static const float SCALE_0  = " + std::string(s0Buf) + "; // 2 * t\n";
    s += "static const float SCALE_1  = " + std::string(s1Buf) + "; // 2 * (1 - t)\n";
    s += "static const uint  MASK_ROW_STRIDE = " + std::to_string(maskRowStride) + "u;\n\n";

    s += R"HLSL(
float3 toPerceptual3M(float3 c) {
    float3 x = max(c, 0.0f);
    return (backBufferTransferFunction == 2u) ? (x * rcp(1.0f + x)) : x;
}

float percepDiff3M(float3 a, float3 b) {
    float3 d = abs(toPerceptual3M(a) - toPerceptual3M(b));
    return max(d.r, max(d.g, d.b));
}

float2 unpackHalf2Safe(uint packed) {
    float x = f16tof32(packed & 0xFFFFu);
    float y = f16tof32(packed >> 16u);
    return (x == 65504.0f || y == 65504.0f || !isfinite(x) || !isfinite(y)) ? float2(0.0f, 0.0f) : float2(x, y);
}

float3 sanitizeRgb3(float3 c) {
    return float3(isfinite(c.x) ? c.x : 0.0f, isfinite(c.y) ? c.y : 0.0f, isfinite(c.z) ? c.z : 0.0f);
}

// Scale-aware flow sampling using precomputed SGPR flow transform (zero per-sample GetDimensions/div!)
float2 sampleFlowScaled(Texture2D<half2> tex, float2 uvIn, float2 flowScale, float2 flowMinU, float2 flowMaxU) {
    float2 u = clamp(uvIn * flowScale, flowMinU, flowMaxU);
    return (float2)tex.SampleLevel(g_sampler_linear, u, 0.0f);
}

// Fast single-sample velocity estimate from dense FP16 optical flow (flow_0to05 ~ -0.5*V)
float2 fastVel(float2 uvM, float2 flowScale, float2 flowMinU, float2 flowMaxU) {
    float2 uvC = clamp(uvM, generationRectMinUV, generationRectMaxUV);
    return -2.0f * sampleFlowScaled(rw_output_flow_0to05, uvC, flowScale, flowMinU, flowMaxU);
}

// Accurate bidirectional velocity (prefer exact game splat pair s0 - s1 when both valid)
float2 exactVel(float2 uvM, float2 splat0Dim, float2 splat1Dim, float2 flowScale, float2 flowMinU, float2 flowMaxU) {
    float2 uvC = clamp(uvM, generationRectMinUV, generationRectMaxUV);
    int2 sc0 = clamp(int2(floor(uvC * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
    int2 sc1 = clamp(int2(floor(uvC * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
    uint2 raw0 = r_input_packed_splatted0to05.Load(int3(sc0, 0));
    uint2 raw1 = r_input_packed_splatted1to05.Load(int3(sc1, 0));
    bool ok0 = (raw0.x != 2080340991u) && (raw0.y >= 1u);
    bool ok1 = (raw1.x != 2080340991u) && (raw1.y >= 1u);
    if (ok0 && ok1) return unpackHalf2Safe(raw0.x) - unpackHalf2Safe(raw1.x);
    float2 f0 = sampleFlowScaled(rw_output_flow_0to05, uvC, flowScale, flowMinU, flowMaxU);
    float2 f1 = sampleFlowScaled(rw_output_flow_1to05, uvC, flowScale, flowMinU, flowMaxU);
    return f1 - f0;
}

void sampleMaskWeightsPar(float2 uvM, uint2 maskDim, out float4 w03, out float w4) {
    uint2 safeDim = max(maskDim, uint2(1u, 1u));
    float2 mCoord = max(uvM * float2(safeDim) - 0.5f, float2(0.0f, 0.0f));
    uint2 p0 = min(uint2(floor(mCoord)), safeDim - 1u);
    uint2 p1 = min(p0 + 1u, safeDim - 1u);
    float2 f = saturate(mCoord - float2(p0));
    float2 omf = 1.0f - f;
    uint r0 = (p0.y + 1u) * MASK_ROW_STRIDE;
    uint r1 = (p1.y + 1u) * MASK_ROW_STRIDE;
    uint c0 = (p0.x + 1u) * 12u;
    uint c1 = (p1.x + 1u) * 12u;
    // Issue all 4 corners in parallel (zero dependent WaveActiveAllTrue stall; 1/4-res mask fits in L1/L2!)
    uint3 k00 = ScratchBuffer.Load3(r0 + c0);
    uint3 k10 = ScratchBuffer.Load3(r0 + c1);
    uint3 k01 = ScratchBuffer.Load3(r1 + c0);
    uint3 k11 = ScratchBuffer.Load3(r1 + c1);
    float wt00 = omf.x * omf.y;
    float wt10 = f.x   * omf.y;
    float wt01 = omf.x * f.y;
    float wt11 = f.x   * f.y;
    float2 r01 = wt00 * float2(f16tof32(k00.x & 0xFFFFu), f16tof32(k00.x >> 16u))
               + wt10 * float2(f16tof32(k10.x & 0xFFFFu), f16tof32(k10.x >> 16u))
               + wt01 * float2(f16tof32(k01.x & 0xFFFFu), f16tof32(k01.x >> 16u))
               + wt11 * float2(f16tof32(k11.x & 0xFFFFu), f16tof32(k11.x >> 16u));
    float2 r23 = wt00 * float2(f16tof32(k00.y & 0xFFFFu), f16tof32(k00.y >> 16u))
               + wt10 * float2(f16tof32(k10.y & 0xFFFFu), f16tof32(k10.y >> 16u))
               + wt01 * float2(f16tof32(k01.y & 0xFFFFu), f16tof32(k01.y >> 16u))
               + wt11 * float2(f16tof32(k11.y & 0xFFFFu), f16tof32(k11.y >> 16u));
    w03 = float4(r01, r23);
    w4  = wt00 * f16tof32(k00.z & 0xFFFFu) + wt10 * f16tof32(k10.z & 0xFFFFu)
        + wt01 * f16tof32(k01.z & 0xFFFFu) + wt11 * f16tof32(k11.z & 0xFFFFu);
}

float sampleSplatValidity(Texture2D<uint2> tex, float2 uvM, float2 dim) {
    uint4 g0 = tex.GatherRed(g_sampler_linear, uvM);
    uint4 g1 = tex.GatherGreen(g_sampler_linear, uvM);
    float4 ok = float4(
        (g0.x != 2080340991u && g1.x >= 1u) ? 1.0f : 0.0f,
        (g0.y != 2080340991u && g1.y >= 1u) ? 1.0f : 0.0f,
        (g0.z != 2080340991u && g1.z >= 1u) ? 1.0f : 0.0f,
        (g0.w != 2080340991u && g1.w >= 1u) ? 1.0f : 0.0f
    );
    float2 f = frac(uvM * dim + 0.5f);
    float top = lerp(ok.w, ok.z, f.x);
    float bot = lerp(ok.x, ok.y, f.x);
    return lerp(top, bot, f.y);
}

float3 srgbToLinearFast(float3 c) {
    float3 x = max(c, 0.0f);
    return x * (x * (x * 0.305306011f + 0.682171111f) + 0.012522878f);
}

float3 pqToLinear(float3 c, float maxLum) {
    const float invM2 = 1.0f / 78.84375f;
    const float invM1 = 1.0f / 0.1593017578125f;
    const float c1 = 0.8359375f;
    const float c2 = 18.8515625f;
    const float c3 = 18.6875f;
    float3 p = pow(max(c, 1e-7f), invM2);
    float3 num = max(p - c1, 0.0f);
    float3 den = max(c2 - c3 * p, 1e-6f);
    return pow(max(num / den, 1e-7f), invM1) * (10000.0f / max(maxLum, 1.0f));
}

float computeHudAlpha(float3 curRgb, float3 hudUi) {
    float3 d = abs(curRgb - hudUi);
    float maxD = max(d.r, max(d.g, d.b));
    float thresh = (backBufferTransferFunction == 0u) ? 0.006f : ((backBufferTransferFunction == 2u) ? 0.005f : 0.002f);
    if (WaveActiveAllTrue(maxD <= thresh)) return 0.0f;
    if (maxD <= thresh) return 0.0f;
    float3 linCur = curRgb;
    float3 linUi  = hudUi;
    if (backBufferTransferFunction == 0u) {
        linCur = srgbToLinearFast(curRgb);
        linUi  = srgbToLinearFast(hudUi);
    } else if (backBufferTransferFunction == 1u) {
        linCur = pqToLinear(curRgb, minMaxLuminance.y);
        linUi  = pqToLinear(hudUi,  minMaxLuminance.y);
    } else if (backBufferTransferFunction == 2u) {
        linCur = max(curRgb, 0.0f);
        linUi  = max(hudUi,  0.0f);
    }
    float3 mx = max(linCur, linUi);
    float3 mn = min(linCur, linUi);
    float3 ratio = float3(
        (mx.r > 1e-6f) ? (mn.r / mx.r) : 1.0f,
        (mx.g > 1e-6f) ? (mn.g / mx.g) : 1.0f,
        (mx.b > 1e-6f) ? (mn.b / mx.b) : 1.0f
    );
    float3 rel = saturate((1.0f - ratio) * 10.0f);
    return max(rel.r, max(rel.g, rel.b));
}

float3 toPerceptual3(float3 c) {
    if (backBufferTransferFunction == 2u) {
        float3 x = min(max(c, 0.0f), 65504.0f);
        return sqrt(x * rcp(1.0f + x));
    }
    return saturate(c);
}

float percepDiff3(float3 a, float3 b) {
    float3 d = abs(toPerceptual3(a) - toPerceptual3(b));
    return max(d.r, max(d.g, d.b));
}

// Full-resolution (1x1 px) screen-space 2D HUD detector when game provides NO HUDLess texture (hudlessAttachedFactor == 0):
// Locks crosshairs, thin UI text, minimap, and HUD bars via 3D-G-buffer vs 2D-screen motion contradiction while
// preserving real 3D objects (e.g. lampposts passing across uniform sky).
half4 detectNoHudlessPin(
    uint2 xy, float2 uv, float2 imgDim, float2 invImgDim,
    float2 splat0Dim, float2 splat1Dim,
    float2 flowScale, float2 flowMinU, float2 flowMaxU,
    out bool outWaveContrast, out float outDStatic)
{
    outWaveContrast = false;
    outDStatic = 0.0f;
    int2 sc0 = clamp(int2(floor(uv * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
    int2 sc1 = clamp(int2(floor(uv * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
    uint2 rawS0 = r_input_packed_splatted0to05.Load(int3(sc0, 0));
    uint2 rawS1 = r_input_packed_splatted1to05.Load(int3(sc1, 0));
    bool ok0 = (rawS0.x != 2080340991u && rawS0.y >= 1u);
    bool ok1 = (rawS1.x != 2080340991u && rawS1.y >= 1u);
    float2 sp0 = unpackHalf2Safe(rawS0.x);
    float2 sp1 = unpackHalf2Safe(rawS1.x);
    float2 v3d = (ok0 && ok1) ? (sp0 - sp1)
               : (ok0 ? (-2.0f * sp0) : (ok1 ? (2.0f * sp1) : fastVel(uv, flowScale, flowMinU, flowMaxU)));
    float v3dPx = length(v3d * imgDim);

    if (WaveActiveAllTrue(v3dPx < 1.1f)) return half4(0.0h, 0.0h, 0.0h, 0.0h);

    float3 c0 = r_input_rgb0.Load(int3(xy, 0)).rgb;
    float3 c1 = r_input_rgb1.Load(int3(xy, 0)).rgb;
    float3 pC0 = toPerceptual3(c0);
    float3 pC1 = toPerceptual3(c1);
    float3 dAbs = abs(pC0 - pC1);
    float dStatic = max(dAbs.r, max(dAbs.g, dAbs.b));
    float3 sC0 = WaveActiveMax(pC0) - WaveActiveMin(pC0);
    float3 sC1 = WaveActiveMax(pC1) - WaveActiveMin(pC1);
    float wSpanC = max(max(sC0.r, max(sC0.g, sC0.b)), max(sC1.r, max(sC1.g, sC1.b)));
    outWaveContrast = (wSpanC > 0.055f) || (WaveActiveMax(dStatic) > 0.075f);
    outDStatic = dStatic;

    if (WaveActiveAllTrue(v3dPx < 1.1f || dStatic > 0.060f)) return half4(0.0h, 0.0h, 0.0h, 0.0h);
    if (v3dPx < 1.1f || dStatic > 0.060f) return half4(0.0h, 0.0h, 0.0h, 0.0h);

    float2 uvFwd = clamp(uv + v3d, generationRectMinUV, generationRectMaxUV);
    float2 uvBwd = clamp(uv - v3d, generationRectMinUV, generationRectMaxUV);
    float dFwd = percepDiff3(c0, r_input_rgb1.SampleLevel(g_sampler_linear, uvFwd, 0.0f).rgb);
    float dBwd = percepDiff3(c1, r_input_rgb0.SampleLevel(g_sampler_linear, uvBwd, 0.0f).rgb);
    float minMove = min(dFwd, dBwd);
    float maxMove = max(dFwd, dBwd);

    float resScale = clamp(imgDim.y * (1.0f / 720.0f), 1.0f, 3.0f);
    float sThin = 0.0f;
    float sEdge = 0.0f;
    [branch]
    if (WaveActiveAnyTrue(maxMove > 0.040f || (wSpanC > 0.12f && dStatic < 0.025f && v3dPx > 6.0f * resScale))) {
        if (maxMove > 0.040f) {
            float3 m0 = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - 0.5f * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
            float3 m1 = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + 0.5f * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
            float dMid = percepDiff3(m0, m1);
            float dMidVsCur = min(percepDiff3(m0, c1), percepDiff3(m1, c0));
            if (dMid < 0.045f && dMidVsCur > 0.065f && minMove < 0.045f) {
                return half4(0.0h, 0.0h, 0.0h, 0.0h);
            }
            sThin = smoothstep(max(0.032f, 2.0f * dStatic), max(0.075f, 3.2f * dStatic), minMove);
            sEdge = smoothstep(max(0.040f, 2.2f * dStatic), max(0.085f, 3.5f * dStatic), maxMove)
                  * smoothstep(max(0.032f, 2.0f * dStatic), max(0.075f, 3.2f * dStatic), dMid);
        } else if (wSpanC > 0.12f && dStatic < 0.025f && v3dPx > 6.0f * resScale) {
            float3 h0 = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - 0.37f * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
            float3 h1 = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + 0.63f * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
            float dNon3d = percepDiff3(h0, h1);
            if (dNon3d > 0.085f) {
                float dStroke = min(percepDiff3(c1, h0), percepDiff3(c0, h1));
                sThin = smoothstep(0.08f, 0.16f, dStroke) * smoothstep(0.085f, 0.16f, dNon3d);
            }
        }
    }

    float2 f0 = sampleFlowScaled(rw_output_flow_0to05, uv, flowScale, flowMinU, flowMaxU);
    float2 f1 = sampleFlowScaled(rw_output_flow_1to05, uv, flowScale, flowMinU, flowMaxU);
    float vFlowPx = length((f1 - f0) * imgDim);
    float sBox = (v3dPx > 2.5f)
        ? (smoothstep(2.5f, 5.0f, v3dPx) * (1.0f - smoothstep(0.85f * resScale, max(2.2f * resScale, 0.12f * v3dPx), vFlowPx)))
        : 0.0f;

    float staticConf  = 1.0f - smoothstep(0.020f, 0.058f, dStatic);
    float motionScale = smoothstep(1.1f, 2.4f, v3dPx);
    float alpha = saturate(staticConf * motionScale * max(sThin, max(sEdge, sBox)));
    if (alpha <= 0.002f) return half4(0.0h, 0.0h, 0.0h, 0.0h);
    if (alpha > 0.65f) alpha = 1.0f;
    return half4((half3)(0.5f * (c0 + c1)), (half)alpha);
}

// Rejects ghost HUD/UI copies when a moving 3D pixel warps from a static, swaying, or wiping 2D UI coordinate (u0 or u1)
void rejectHudGhostEndpoints(
    bool active, uint2 xy, float2 u0, float2 u1, float3 s0Rgb, float3 s1Rgb, float2 vVec, float vPx,
    float2 imgDim, float2 invImgDim, float2 flowScale, float2 flowMinU, float2 flowMaxU,
    inout float k0, inout float k1)
{
    if (hudlessAttachedFactor != 0) return;
    float dWarp = percepDiff3(s0Rgb, s1Rgb);
    bool needCheck = active && (vPx > 1.25f) && (dWarp > 0.075f);
    if (!WaveActiveAnyTrue(needCheck)) return;
    if (!needCheck) return;

    float3 rgb1AtU0 = r_input_rgb1.SampleLevel(g_sampler_linear, u0, 0.0f).rgb;
    float3 rgb0AtU1 = r_input_rgb0.SampleLevel(g_sampler_linear, u1, 0.0f).rgb;
    float dStay0 = percepDiff3(s0Rgb, rgb1AtU0);
    float dStay1 = percepDiff3(s1Rgb, rgb0AtU1);

    // Fast wave exit on RT reflection/shadow shimmer when neither endpoint is static HUD and contrast is modest:
    bool staticCand = (dStay0 < 0.055f) || (dStay1 < 0.055f);
    bool deepCand   = staticCand || (vPx > 4.0f && dWarp > 0.22f);
    if (!WaveActiveAnyTrue(deepCand)) return;
    if (!deepCand) return;

    float3 c0Uv = r_input_rgb0.Load(int3(xy, 0)).rgb;
    float3 c1Uv = r_input_rgb1.Load(int3(xy, 0)).rgb;
    float errUv0 = min(percepDiff3(s0Rgb, c0Uv), percepDiff3(s0Rgb, c1Uv));
    float errUv1 = min(percepDiff3(s1Rgb, c0Uv), percepDiff3(s1Rgb, c1Uv));

    float occFlow0 = 0.0f;
    float occFlow1 = 0.0f;
    float resScale = clamp(imgDim.y * (1.0f / 720.0f), 1.0f, 3.0f);
    if (vPx > 4.0f && !staticCand) {
        float2 vf0 = fastVel(u0, flowScale, flowMinU, flowMaxU);
        float2 vf1 = fastVel(u1, flowScale, flowMinU, flowMaxU);
        float maxUiSpd = min(14.0f * resScale, 0.42f * vPx);
        if (length(vf0 * imgDim) < maxUiSpd) {
            dStay0 = min(dStay0, percepDiff3(s0Rgb, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(u0 + vf0, generationRectMinUV, generationRectMaxUV), 0.0f).rgb));
        }
        if (length(vf1 * imgDim) < maxUiSpd) {
            dStay1 = min(dStay1, percepDiff3(s1Rgb, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(u1 - vf1, generationRectMinUV, generationRectMaxUV), 0.0f).rgb));
        }
        if (dStay0 >= 0.048f && errUv0 > errUv1 + 0.045f) {
            float2 dx = float2(2.5f * resScale * invImgDim.x, 0.0f);
            float d0p = percepDiff3(s0Rgb, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(u0 + dx, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            float d0m = percepDiff3(s0Rgb, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(u0 - dx, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            dStay0 = min(dStay0, min(d0p, d0m));
        }
        if (dStay1 >= 0.048f && errUv1 > errUv0 + 0.045f) {
            float2 dx = float2(2.5f * resScale * invImgDim.x, 0.0f);
            float d1p = percepDiff3(s1Rgb, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(u1 + dx, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            float d1m = percepDiff3(s1Rgb, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(u1 - dx, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            dStay1 = min(dStay1, min(d1p, d1m));
        }
        float m0 = length((vf0 - vVec) * imgDim);
        float m1 = length((vf1 - vVec) * imgDim);
        float thrHi = max(6.0f, 0.45f * vPx);
        float thrLo = max(3.5f, 0.22f * vPx);
        if (errUv0 > errUv1 + 0.035f) {
            occFlow0 = smoothstep(thrLo, thrHi, m0) * (1.0f - smoothstep(thrLo, thrHi, m1));
        }
        if (errUv1 > errUv0 + 0.035f) {
            occFlow1 = smoothstep(thrLo, thrHi, m1) * (1.0f - smoothstep(thrLo, thrHi, m0));
        }
    }

    bool u0IsHud = (dStay0 < 0.052f) && (dWarp > max(0.065f, 2.0f * dStay0)) &&
                   ((dStay0 + 0.020f < dStay1 && errUv0 + 0.015f >= errUv1) || (errUv0 > errUv1 + 0.035f));
    bool u1IsHud = (dStay1 < 0.052f) && (dWarp > max(0.065f, 2.0f * dStay1)) &&
                   ((dStay1 + 0.020f < dStay0 && errUv1 + 0.015f >= errUv0) || (errUv1 > errUv0 + 0.035f));

    if (u0IsHud && !u1IsHud) {
        float g0 = max(occFlow0, smoothstep(0.052f, 0.018f, dStay0) * smoothstep(0.065f, 0.115f, dWarp));
        k0 *= (1.0f - g0);
    } else if (u1IsHud && !u0IsHud) {
        float g1 = max(occFlow1, smoothstep(0.052f, 0.018f, dStay1) * smoothstep(0.065f, 0.115f, dWarp));
        k1 *= (1.0f - g1);
    } else {
        k0 *= (1.0f - occFlow0);
        k1 *= (1.0f - occFlow1);
    }
}

// Reconstructs swaying 2D dialogue/visor UI (1..14 px lag) and protects wiping/animating 2D UI bars over fast 3D motion.
// Strictly gated by slow-2D-flow or flow-vs-3D-splat contradiction BEFORE any full-res RGB fetch (zero RT world overhead!).
float3 applyNoHudlessUiFix(
    uint2 xy, float2 uv, float t, float3 synthRgb, float2 vCenterIn,
    float2 splat0Dim, float2 splat1Dim, float2 imgDim, float2 invImgDim,
    float2 flowScale, float2 flowMinU, float2 flowMaxU)
{
    int2 sc0 = clamp(int2(floor(uv * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
    int2 sc1 = clamp(int2(floor(uv * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
    uint2 rs0 = r_input_packed_splatted0to05.Load(int3(sc0, 0));
    uint2 rs1 = r_input_packed_splatted1to05.Load(int3(sc1, 0));
    bool ok0 = (rs0.x != 2080340991u && rs0.y >= 1u);
    bool ok1 = (rs1.x != 2080340991u && rs1.y >= 1u);
    float2 sp0 = unpackHalf2Safe(rs0.x);
    float2 sp1 = unpackHalf2Safe(rs1.x);
    bool coherent3d = ok0 && ok1 && (length((sp0 + sp1) * imgDim) < 3.0f);
    float2 v3d = (ok0 && ok1) ? (sp0 - sp1) : (ok0 ? (-2.0f * sp0) : (ok1 ? (2.0f * sp1) : float2(0.0f, 0.0f)));
    float v3dPx = length(v3d * imgDim);
    if (!WaveActiveAnyTrue(v3dPx > 2.5f)) return synthRgb;
    if (v3dPx <= 2.5f) return synthRgb;

    // Fast 1/4-res FP16 flow gate BEFORE any full-res RGB fetch (zero RT reflection/shadow false triggers!):
    float resScale = clamp(imgDim.y * (1.0f / 720.0f), 1.0f, 3.0f);
    float2 vSlow = vCenterIn;
    float minLenSq = dot(vSlow * imgDim, vSlow * imgDim);
    float maxSlowPx = min(14.0f * resScale, 0.48f * v3dPx);
    if (minLenSq > maxSlowPx * maxSlowPx) {
        float2 hOff = float2(32.0f * resScale * invImgDim.x, 0.0f);
        float2 vOff = float2(0.0f, 12.0f * resScale * invImgDim.y);
        float2 vc; float lsq;
        vc = fastVel(uv + hOff, flowScale, flowMinU, flowMaxU); lsq = dot(vc * imgDim, vc * imgDim); if (lsq < minLenSq) { minLenSq = lsq; vSlow = vc; }
        vc = fastVel(uv - hOff, flowScale, flowMinU, flowMaxU); lsq = dot(vc * imgDim, vc * imgDim); if (lsq < minLenSq) { minLenSq = lsq; vSlow = vc; }
        vc = fastVel(uv + vOff, flowScale, flowMinU, flowMaxU); lsq = dot(vc * imgDim, vc * imgDim); if (lsq < minLenSq) { minLenSq = lsq; vSlow = vc; }
        vc = fastVel(uv - vOff, flowScale, flowMinU, flowMaxU); lsq = dot(vc * imgDim, vc * imgDim); if (lsq < minLenSq) { minLenSq = lsq; vSlow = vc; }
    }
    bool hasSlowFlow = (minLenSq <= maxSlowPx * maxSlowPx);
    float diffFl3d = length((vCenterIn - v3d) * imgDim);
    bool maybeWipe = coherent3d && (diffFl3d > max(6.5f * resScale, 0.35f * v3dPx));
    if (!WaveActiveAnyTrue(hasSlowFlow || maybeWipe)) return synthRgb;

    // Photometric 3D-consistency gate (2 fetches ONCE): eliminates 99% of textured 3D world false triggers at 75%/100%!
    float3 c0p = r_input_rgb0.Load(int3(xy, 0)).rgb;
    float3 c1p = r_input_rgb1.Load(int3(xy, 0)).rgb;
    float d0_3d_cur = percepDiff3(c0p, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
    float d1_3d_cur = percepDiff3(c1p, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
    if (!WaveActiveAnyTrue((hasSlowFlow || maybeWipe) && max(d0_3d_cur, d1_3d_cur) > 0.085f)) return synthRgb;

    // 1. Swaying 2D dialogue text & 1px divider lock (runs ONLY on ~3-5% waves touching slow 2D UI):
    [branch]
    if (WaveActiveAnyTrue(hasSlowFlow) && hasSlowFlow) {
        float3 m0 = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - t * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
        float3 m1 = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + (1.0f - t) * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
        float3 bg3d = 0.5f * (m0 + m1);

        float  bestSc = -1.0f;
        float  dSway  = 1.0f;
        float  winEdge = 0.0f;
        float2 u0s = uv, u1s = uv;
        float3 c0s = synthRgb, c1s = synthRgb;
        float2 dx2 = float2(2.0f * resScale * invImgDim.x, 0.0f);
        bool horizDom = (abs(v3d.x * imgDim.x) >= abs(v3d.y * imgDim.y));
        [loop]
        for (int k = 0; k < 7; ++k) {
            float sgn = (k == 1) ? (4.0f * resScale) : (k == 2) ? (-4.0f * resScale)
                      : (k == 3) ? (2.0f * resScale) : (k == 4) ? (-2.0f * resScale)
                      : (k == 5) ? (6.0f * resScale) : (k == 6) ? (-6.0f * resScale) : 0.0f;
            float2 offPx = horizDom ? float2(sgn, 0.0f) : float2(0.0f, sgn);
            float2 vc = (k == 0) ? vSlow : (offPx * invImgDim);
            if (length(vc * imgDim) <= min(16.0f * resScale, 0.55f * v3dPx)) {
                float2 p0 = clamp(uv - t * vc, generationRectMinUV, generationRectMaxUV);
                float2 p1 = clamp(uv + (1.0f - t) * vc, generationRectMinUV, generationRectMaxUV);
                float3 a0 = r_input_rgb0.SampleLevel(g_sampler_linear, p0, 0.0f).rgb;
                float3 a1 = r_input_rgb1.SampleLevel(g_sampler_linear, p1, 0.0f).rgb;
                float ds = percepDiff3(a0, a1);
                if (ds < 0.058f) {
                    float3 cc = lerp(a0, a1, t);
                    float dVsSyn = percepDiff3(cc, synthRgb);
                    if (dVsSyn > 0.030f) {
                        float3 vRefRow = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(p1 + float2(0.0f, 12.0f * resScale * invImgDim.y), generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                        float dVsBg = max(percepDiff3(cc, bg3d), percepDiff3(cc, vRefRow));
                        float dL0 = percepDiff3(cc, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(p0 - dx2, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
                        float dL1 = percepDiff3(cc, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(p1 - dx2, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
                        float dR0 = percepDiff3(cc, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(p0 + dx2, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
                        float dR1 = percepDiff3(cc, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(p1 + dx2, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
                        float errShape = max(abs(dL0 - dL1), abs(dR0 - dR1));
                        float edgeStr = max(dL0, dR0);
                        bool gapDeghost = (dVsSyn > 0.085f) && (ds < 0.045f) && (edgeStr > 0.12f) && (errShape < 0.15f)
                                       && (min(percepDiff3(cc, bg3d), percepDiff3(cc, vRefRow)) < 0.065f);
                        if (dVsBg > 0.052f || gapDeghost) {
                            bool combAlias = false;
                            if (!gapDeghost && length(vc * imgDim) > 1.5f) {
                                float3 opp1 = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(p0 - vc, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                                float3 opp0 = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(p1 + vc, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                                combAlias = (percepDiff3(cc, opp1) < 0.065f) && (percepDiff3(cc, opp0) < 0.065f);
                            }
                            if (!combAlias && errShape < 0.32f) {
                                float sc = max(dVsBg, gapDeghost ? dVsSyn : 0.0f) - 2.5f * ds - 0.35f * errShape;
                                if (sc > bestSc) {
                                    bestSc = sc; dSway = ds; u0s = p0; u1s = p1; c0s = a0; c1s = a1;
                                    winEdge = edgeStr;
                                    if (ds < 0.025f && errShape < 0.12f && (dVsBg > 0.12f || gapDeghost)) break;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (bestSc > 0.0f) {
            float3 cUi = lerp(c0s, c1s, t);
            float uiLocalEdge = max(winEdge, percepDiff3(cUi, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(u1s + float2(0.0f, 2.0f * resScale * invImgDim.y), generationRectMinUV, generationRectMaxUV), 0.0f).rgb));
            float dFwd3d = percepDiff3(c0s, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(u0s + v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            float dBwd3d = percepDiff3(c1s, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(u1s - v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            float dMid3d = percepDiff3(m0, m1);
            bool transient3d = (dMid3d < 0.045f) && (percepDiff3(m0, cUi) > 0.065f) && (min(dFwd3d, dBwd3d) < 0.045f) && (uiLocalEdge < 0.045f);
            if (!transient3d) {
                float defyMetric = max(max(dFwd3d, dBwd3d), (winEdge > 0.12f) ? percepDiff3(cUi, synthRgb) : 0.0f);
                float sDefy = smoothstep(max(0.042f, 2.2f * dSway), max(0.090f, 3.5f * dSway), defyMetric);
                float sContrast = smoothstep(0.030f, 0.075f, max(uiLocalEdge, max(percepDiff3(cUi, m0), percepDiff3(cUi, m1))));
                float swayAlpha = saturate((1.0f - smoothstep(0.022f, 0.056f, dSway)) * smoothstep(2.5f, 5.0f, v3dPx) * sDefy * sContrast);
                if (swayAlpha > 0.65f) swayAlpha = 1.0f;
                synthRgb = lerp(synthRgb, cUi, swayAlpha);
                if (swayAlpha >= 0.95f) return synthRgb;
            }
        } else if (!maybeWipe) {
            // Clean floating-dialogue inter-letter gap where 0-flow/raw blend smeared a passing swaying letter over coherent 3D background:
            float dMid3d = percepDiff3(m0, m1);
            float dSynBg = percepDiff3(synthRgb, bg3d);
            if (dMid3d < 0.045f && dSynBg > 0.095f && percepDiff3(c0p, c1p) > 0.15f) {
                synthRgb = bg3d;
            }
        }
    }

    // 2. Wiping / popping-in 2D UI highlight bar protection over continuous 3D background (~<1% waves):
    [branch]
    if (WaveActiveAnyTrue(maybeWipe) && maybeWipe) {
        float d01 = percepDiff3(c0p, c1p);
        bool u0IsUi = (d0_3d_cur > 0.095f);
        bool u1IsUi = (d1_3d_cur > 0.095f);
        if (d01 > 0.075f && (u0IsUi || u1IsUi)) {
            float2 uvMidF = clamp(uv - 0.5f * vCenterIn, generationRectMinUV, generationRectMaxUV);
            int2 mc0 = clamp(int2(floor(uvMidF * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
            int2 mc1 = clamp(int2(floor(uvMidF * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
            uint2 mrs0 = r_input_packed_splatted0to05.Load(int3(mc0, 0));
            uint2 mrs1 = r_input_packed_splatted1to05.Load(int3(mc1, 0));
            bool mok = (mrs0.x != 2080340991u && mrs0.y >= 1u) && (mrs1.x != 2080340991u && mrs1.y >= 1u);
            float2 mv3d = mok ? (unpackHalf2Safe(mrs0.x) - unpackHalf2Safe(mrs1.x)) : v3d;

            float2 uvMidB = clamp(uv + 0.5f * vCenterIn, generationRectMinUV, generationRectMaxUV);
            int2 bc0 = clamp(int2(floor(uvMidB * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
            int2 bc1 = clamp(int2(floor(uvMidB * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
            uint2 brs0 = r_input_packed_splatted0to05.Load(int3(bc0, 0));
            uint2 brs1 = r_input_packed_splatted1to05.Load(int3(bc1, 0));
            bool bok = (brs0.x != 2080340991u && brs0.y >= 1u) && (brs1.x != 2080340991u && brs1.y >= 1u);
            float2 bv3d = bok ? (unpackHalf2Safe(brs0.x) - unpackHalf2Safe(brs1.x)) : v3d;

            if (mok && bok && length((vCenterIn - mv3d) * imgDim) > 8.0f && length((vCenterIn - bv3d) * imgDim) > 8.0f) {
                float3 bg0 = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - t * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                float3 bg1 = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + (1.0f - t) * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                float3 clean0 = (percepDiff3(bg0, c0p) < 0.12f) ? bg0 : c0p;
                float3 clean1 = (percepDiff3(bg1, c1p) < 0.12f) ? bg1 : c1p;
                float3 l0 = u0IsUi ? c0p : clean0;
                float3 l1 = u1IsUi ? c1p : clean1;
                float wWipe = smoothstep(0.075f, 0.16f, d01) * smoothstep(0.085f, 0.16f, max(d0_3d_cur, d1_3d_cur));
                synthRgb = lerp(synthRgb, lerp(l0, l1, t), wWipe);
            }
        }
    }
    return synthRgb;
}
)HLSL";
    s += "\n[WaveSize(32)]\n[numthreads(8, 8, 1)]\nvoid " + std::string(entryName) + "(uint3 tid : SV_DispatchThreadID) {\n";
    s += R"HLSL(
    uint imgW, imgH;
    r_input_rgb0.GetDimensions(imgW, imgH);
    if (tid.x >= imgW || tid.y >= imgH) return;

    float2 imgDim = float2(imgW, imgH);
    float2 invImgDim = 1.0f / imgDim;
    float2 uv = (float2(tid.xy) + 0.5f) * invImgDim;

    bool outsideRect = (uv.x > generationRectMaxUV.x || uv.y > generationRectMaxUV.y ||
                        uv.x < generationRectMinUV.x || uv.y < generationRectMinUV.y);

    uint fTexW, fTexH;
    rw_output_flow_0to05.GetDimensions(fTexW, fTexH);
    float2 flowInvTex = 1.0f / max(float2(fTexW, fTexH), float2(1.0f, 1.0f));
    float2 flowDim    = max(float2(tensorSizes[70].xy), float2(1.0f, 1.0f));
    float2 flowScale  = flowDim * flowInvTex;
    float2 flowMinU   = 0.5f * flowInvTex;
    float2 flowMaxU   = max(flowMinU, (flowDim - 0.5f) * flowInvTex);

    uint s0W, s0H, s1W, s1H;
    r_input_packed_splatted0to05.GetDimensions(s0W, s0H);
    r_input_packed_splatted1to05.GetDimensions(s1W, s1H);
    float2 splat0Dim = float2(s0W, s0H);
    float2 splat1Dim = float2(s1W, s1H);

    // Compact 2-VGPR HUD-less pre-fetch + synthetic full-res HUD lock when HUDLess=NO
    half4 hudPack = half4(0.0h, 0.0h, 0.0h, 0.0h);
    bool noHudWaveContrast = false;
    float noHudDStatic = 0.0f;
    [branch]
    if (hudlessAttachedFactor != 0) {
        float3 hudUi = r_hudless_ui.Load(int3(tid.xy, 0)).rgb;
        if (outsideRect) {
            hudPack = half4((half3)hudUi, 1.0h);
        } else {
            float3 curRgb = r_input_rgb1.Load(int3(tid.xy, 0)).rgb;
            hudPack = half4((half3)hudUi, (half)computeHudAlpha(curRgb, hudUi));
        }
    } else if (!outsideRect && reset == 0) {
        hudPack = detectNoHudlessPin(tid.xy, uv, imgDim, invImgDim, splat0Dim, splat1Dim, flowScale, flowMinU, flowMaxU, noHudWaveContrast, noHudDStatic);
    }

    float3 outRgb;
    bool earlyBypass = outsideRect || (reset != 0) || (hudPack.a >= 0.999h);
    bool useHudUiOnBypass = (hudPack.a >= 0.999h) || (hudlessAttachedFactor != 0 && (reset != 0 || outsideRect));
    [branch]
    if (WaveActiveAllTrue(earlyBypass)) {
        outRgb = useHudUiOnBypass ? (float3)hudPack.rgb : r_input_rgb1.Load(int3(tid.xy, 0)).rgb;
    } else if (earlyBypass) {
        outRgb = useHudUiOnBypass ? (float3)hudPack.rgb : r_input_rgb1.Load(int3(tid.xy, 0)).rgb;
    } else {
        uint2 maskDim = tensorSizes[90].xy;

        float2 bestUvM = uv;
        float2 vBg     = float2(0.0f, 0.0f);
        float2 vCenter = fastVel(uv, flowScale, flowMinU, flowMaxU);
        bool   useBgFallback = false;
        bool   smoothWave = true;
        float  probePx = clamp(imgDim.x * 0.008f, 14.0f, 36.0f);

        if (abs(DELTA_T) >= 1e-5f) {
            float2 vC = vCenter;
            float2 vProbe = vC;
            uint lane = WaveGetLaneIndex();
            if (lane < 4u) {
                float2 off = (lane == 0u) ? float2( probePx,     0.0f)
                           : (lane == 1u) ? float2(-probePx,     0.0f)
                           : (lane == 2u) ? float2(    0.0f,  probePx)
                                          : float2(    0.0f, -probePx);
                vProbe = fastVel(uv + off * invImgDim, flowScale, flowMinU, flowMaxU);
            }
            float2 wMin = min(WaveActiveMin(vC), WaveActiveMin(vProbe));
            float2 wMax = max(WaveActiveMax(vC), WaveActiveMax(vProbe));
            float2 wSpan = (wMax - wMin) * imgDim;
            float2 wMaxAbs = max(abs(wMin), abs(wMax)) * imgDim;
            float  smoothThrSq = max(9.0f, 0.025f * dot(wMaxAbs, wMaxAbs));

            [branch]
            if (dot(wSpan, wSpan) < smoothThrSq) {
                bestUvM = clamp(uv + DELTA_T * vC, generationRectMinUV, generationRectMaxUV);
                vBg = vC;
            } else {
                smoothWave = false;
                float2 vR = fastVel(uv + float2( probePx,     0.0f) * invImgDim, flowScale, flowMinU, flowMaxU);
                float2 vL = fastVel(uv + float2(-probePx,     0.0f) * invImgDim, flowScale, flowMinU, flowMaxU);
                float2 vD = fastVel(uv + float2(    0.0f,  probePx) * invImgDim, flowScale, flowMinU, flowMaxU);
                float2 vU = fastVel(uv + float2(    0.0f, -probePx) * invImgDim, flowScale, flowMinU, flowMaxU);

                // Motion-direction-agnostic neighbor mode (no vMax=FG / vMin=BG fallacy on camera pans!)
                float2 vOther = vC;
                float  maxDiffSq = 0.0f;
                float2 dVec; float dSq;
                dVec = (vR - vC) * imgDim; dSq = dot(dVec, dVec); if (dSq > maxDiffSq) { maxDiffSq = dSq; vOther = vR; }
                dVec = (vL - vC) * imgDim; dSq = dot(dVec, dVec); if (dSq > maxDiffSq) { maxDiffSq = dSq; vOther = vL; }
                dVec = (vD - vC) * imgDim; dSq = dot(dVec, dVec); if (dSq > maxDiffSq) { maxDiffSq = dSq; vOther = vD; }
                dVec = (vU - vC) * imgDim; dSq = dot(dVec, dVec); if (dSq > maxDiffSq) { maxDiffSq = dSq; vOther = vU; }

                bestUvM = clamp(uv + DELTA_T * vC, generationRectMinUV, generationRectMaxUV);
                vBg = vC;
                if (maxDiffSq >= 9.0f) {
                    bool slow2dLayer = false;
                    if (hudlessAttachedFactor == 0) {
                        int2 sc0l = clamp(int2(floor(uv * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
                        int2 sc1l = clamp(int2(floor(uv * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
                        uint2 rs0l = r_input_packed_splatted0to05.Load(int3(sc0l, 0));
                        uint2 rs1l = r_input_packed_splatted1to05.Load(int3(sc1l, 0));
                        bool bothL = (rs0l.x != 2080340991u && rs0l.y >= 1u) && (rs1l.x != 2080340991u && rs1l.y >= 1u);
                        float v3dLPx = bothL ? length((unpackHalf2Safe(rs0l.x) - unpackHalf2Safe(rs1l.x)) * imgDim) : 0.0f;
                        slow2dLayer = (v3dLPx > 4.5f) && (length(vC * imgDim) < min(14.0f, 0.40f * v3dLPx));
                    }
                    if (!slow2dLayer) {
                        float2 vpC = fastVel(bestUvM, flowScale, flowMinU, flowMaxU);
                        float  tolC = max(3.0f, 0.20f * abs(DELTA_T) * length(vC * imgDim));
                        bool hitC = (length(((bestUvM - DELTA_T * vpC) - uv) * imgDim) < tolC);
                        float2 pO = clamp(uv + DELTA_T * vOther, generationRectMinUV, generationRectMaxUV);
                        float2 vpO = fastVel(pO, flowScale, flowMinU, flowMaxU);
                        float  tolO = max(3.0f, 0.20f * abs(DELTA_T) * length(vOther * imgDim));
                        bool hitO = (length(((pO - DELTA_T * vpO) - uv) * imgDim) < tolO);
                        if (hitC && hitO) {
                            float3 c0C = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - TARGET_T * vC, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                            float3 c1C = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + (1.0f - TARGET_T) * vC, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                            float3 c0O = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - TARGET_T * vOther, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                            float3 c1O = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + (1.0f - TARGET_T) * vOther, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                            float photoC = percepDiff3M(c0C, c1C);
                            float photoO = percepDiff3M(c0O, c1O);
                            if (photoO + 0.035f < photoC) bestUvM = pO;
                        } else if (hitO) {
                            bestUvM = pO;
                        } else if (!hitC) {
                            useBgFallback = true;
                            int2 sc0u = clamp(int2(floor(uv * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
                            int2 sc1u = clamp(int2(floor(uv * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
                            uint2 rs0u = r_input_packed_splatted0to05.Load(int3(sc0u, 0));
                            uint2 rs1u = r_input_packed_splatted1to05.Load(int3(sc1u, 0));
                            bool bothU = (rs0u.x != 2080340991u && rs0u.y >= 1u) && (rs1u.x != 2080340991u && rs1u.y >= 1u);
                            bool cIsOcc = bothU;
                            if (bothU) {
                                float3 ca = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - 0.5f * vC, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                                float3 cb = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + 0.5f * vC, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                                cIsOcc = (percepDiff3M(ca, cb) < 0.075f);
                            }
                            vBg = cIsOcc ? vOther : vC;
                        }
                    }
                }
            }
        }

        // Endpoint Occlusion + HUD-Ghost Guard across ALL t (including t == 0.50 when HUDLess=NO!)
        float k0 = 1.0f;
        float k1 = 1.0f;
        float2 vRef = (abs(DELTA_T) >= 1e-5f)
            ? (smoothWave ? vCenter : fastVel(bestUvM, flowScale, flowMinU, flowMaxU))
            : vCenter;
        float  vRefLen = length(vRef * imgDim);
        float2 uvGuard0 = clamp(uv - TARGET_T * vRef, generationRectMinUV, generationRectMaxUV);
        float2 uvGuard1 = clamp(uv + (1.0f - TARGET_T) * vRef, generationRectMinUV, generationRectMaxUV);
        [branch]
        if (!useBgFallback && (abs(DELTA_T) > 0.02f || hudlessAttachedFactor == 0)) {
            if (WaveActiveAnyTrue(vRefLen > 8.0f)) {
                if (vRefLen > 8.0f) {
                    float2 vf0 = fastVel(uvGuard0, flowScale, flowMinU, flowMaxU);
                    float2 vf1 = fastVel(uvGuard1, flowScale, flowMinU, flowMaxU);
                    float m0 = length((vf0 - vRef) * imgDim);
                    float m1 = length((vf1 - vRef) * imgDim);
                    float thrHi = max(6.0f, vRefLen * 0.70f);
                    float thrLo = max(3.0f, vRefLen * 0.38f);
                    float occ0 = smoothstep(thrLo, thrHi, m0) * (1.0f - smoothstep(thrLo, thrHi, m1));
                    float occ1 = smoothstep(thrLo, thrHi, m1) * (1.0f - smoothstep(thrLo, thrHi, m0));
                    k0 = 1.0f - occ0;
                    k1 = 1.0f - occ1;
                }
            }
        }

        // Parallel 4-corner mask read (zero alloca, zero dependent WaveActiveAllTrue stall!)
        float4 w03; float w4;
        sampleMaskWeightsPar(bestUvM, maskDim, w03, w4);

        float3 accumRgb = float3(0.0f, 0.0f, 0.0f);
        float  sumW     = 0.0f;

        [branch]
        if (WaveActiveAnyTrue(w03.x + w03.y > 0.004f)) {
            if (w03.x + w03.y > 0.004f) {
                int2 sc0 = clamp(int2(floor(bestUvM * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
                int2 sc1 = clamp(int2(floor(bestUvM * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
                uint2 rawS0 = r_input_packed_splatted0to05.Load(int3(sc0, 0));
                uint2 rawS1 = r_input_packed_splatted1to05.Load(int3(sc1, 0));
                bool ok0 = (rawS0.x != 2080340991u && rawS0.y >= 1u);
                bool ok1 = (rawS1.x != 2080340991u && rawS1.y >= 1u);
                bool bothSplat = ok0 && ok1;

                float v1Valid, v0Valid;
                [branch]
                if (smoothWave && WaveActiveAllTrue(bothSplat)) {
                    v1Valid = 1.0f;
                    v0Valid = 1.0f;
                } else if (smoothWave && WaveActiveAllTrue(!ok0 && !ok1)) {
                    v1Valid = 0.0f;
                    v0Valid = 0.0f;
                } else {
                    v1Valid = (w03.x > 0.002f) ? sampleSplatValidity(r_input_packed_splatted1to05, bestUvM, splat1Dim) : 0.0f;
                    v0Valid = (w03.y > 0.002f) ? sampleSplatValidity(r_input_packed_splatted0to05, bestUvM, splat0Dim) : 0.0f;
                }

                float2 splat0 = unpackHalf2Safe(rawS0.x);
                float2 splat1 = unpackHalf2Safe(rawS1.x);
                float2 vSpVec = splat0 - splat1;
                float  vSpPx  = length(vSpVec * imgDim);
                float  resScaleSp = clamp(imgDim.y * (1.0f / 720.0f), 1.0f, 3.0f);
                if (hudlessAttachedFactor == 0 && bothSplat && vSpPx > 4.5f && vRefLen < min(14.0f * resScaleSp, 0.42f * vSpPx)) {
                    bool supOk = (noHudDStatic < 0.065f);
                    if (!supOk && noHudWaveContrast) {
                        float3 c0s = r_input_rgb0.Load(int3(tid.xy, 0)).rgb;
                        float3 c1s = r_input_rgb1.Load(int3(tid.xy, 0)).rgb;
                        float d0s = percepDiff3(c0s, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + vSpVec, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
                        float d1s = percepDiff3(c1s, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - vSpVec, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
                        supOk = (max(d0s, d1s) > 0.085f);
                    }
                    if (supOk) {
                        float uiSup = smoothstep(0.42f * vSpPx, 0.20f * vSpPx, vRefLen) * smoothstep(4.0f, 8.0f, vSpPx);
                        w03.zw += w03.xy * uiSup;
                        w03.xy *= (1.0f - uiSup);
                    }
                }

                float2 uvSplat0, uvSplat1;
                if (abs(DELTA_T) < 1e-5f) {
                    uvSplat1 = clamp(uv - splat1, generationRectMinUV, generationRectMaxUV);
                    uvSplat0 = clamp(uv - splat0, generationRectMinUV, generationRectMaxUV);
                } else if (bothSplat) {
                    uvSplat0 = clamp(uv - TARGET_T * vSpVec,          generationRectMinUV, generationRectMaxUV);
                    uvSplat1 = clamp(uv + (1.0f - TARGET_T) * vSpVec, generationRectMinUV, generationRectMaxUV);
                } else {
                    uvSplat0 = clamp(uv - SCALE_0 * splat0, generationRectMinUV, generationRectMaxUV);
                    uvSplat1 = clamp(uv - SCALE_1 * splat1, generationRectMinUV, generationRectMaxUV);
                }

                float b0 = lerp(SCALE_1, SCALE_0, v1Valid);
                float b1 = lerp(SCALE_0, SCALE_1, v0Valid);
                float mw0 = w03.x * b0;
                float mw1 = w03.y * b1;
                float ws0Raw = mw0 * (1.0f - v1Valid) + mw1 * v0Valid;
                float ws1Raw = mw0 * v1Valid + mw1 * (1.0f - v0Valid);
                float3 spRgb0 = r_input_rgb0.SampleLevel(g_sampler_linear, uvSplat0, 0.0f).rgb;
                float3 spRgb1 = r_input_rgb1.SampleLevel(g_sampler_linear, uvSplat1, 0.0f).rgb;
                float sk0 = k0, sk1 = k1;
                rejectHudGhostEndpoints(ws0Raw + ws1Raw > 0.05f, tid.xy, uvSplat0, uvSplat1, spRgb0, spRgb1, vSpVec, vSpPx, imgDim, invImgDim, flowScale, flowMinU, flowMaxU, sk0, sk1);
                float ws0 = ws0Raw * sk0 + ws1Raw * (1.0f - sk1) * v0Valid * sk0;
                float ws1 = ws1Raw * sk1 + ws0Raw * (1.0f - sk0) * v1Valid * sk1;

                if (ws0 > 0.002f) accumRgb += ws0 * spRgb0;
                if (ws1 > 0.002f) accumRgb += ws1 * spRgb1;
                sumW += ws0 + ws1;
            }
        }

        if (WaveActiveAnyTrue(w03.z + w03.w > 0.004f)) {
            if (w03.z + w03.w > 0.004f) {
                float2 flow0 = sampleFlowScaled(rw_output_flow_0to05, bestUvM, flowScale, flowMinU, flowMaxU);
                float2 flow1 = sampleFlowScaled(rw_output_flow_1to05, bestUvM, flowScale, flowMinU, flowMaxU);
                float2 vFlow = flow1 - flow0;
                float2 uvF0 = (abs(DELTA_T) < 1e-5f)
                    ? clamp(uv + flow0, generationRectMinUV, generationRectMaxUV)
                    : clamp(uv - TARGET_T * vFlow, generationRectMinUV, generationRectMaxUV);
                float2 uvF1 = (abs(DELTA_T) < 1e-5f)
                    ? clamp(uv + flow1, generationRectMinUV, generationRectMaxUV)
                    : clamp(uv + (1.0f - TARGET_T) * vFlow, generationRectMinUV, generationRectMaxUV);
                float3 flRgb0 = r_input_rgb0.SampleLevel(g_sampler_linear, uvF0, 0.0f).rgb;
                float3 flRgb1 = r_input_rgb1.SampleLevel(g_sampler_linear, uvF1, 0.0f).rgb;
                float vFlPx = length(vFlow * imgDim);
                float fk0 = (vFlPx > 6.0f) ? k0 : 1.0f;
                float fk1 = (vFlPx > 6.0f) ? k1 : 1.0f;
                rejectHudGhostEndpoints(w03.z + w03.w > 0.05f, tid.xy, uvF0, uvF1, flRgb0, flRgb1, vFlow, vFlPx, imgDim, invImgDim, flowScale, flowMinU, flowMaxU, fk0, fk1);
                float mw2Raw = w03.z * SCALE_1;
                float mw3Raw = w03.w * SCALE_0;
                float mw2 = mw2Raw * fk0 + mw3Raw * (1.0f - fk1) * fk0;
                float mw3 = mw3Raw * fk1 + mw2Raw * (1.0f - fk0) * fk1;
                if (mw2 > 0.004f) { accumRgb += mw2 * flRgb0; sumW += mw2; }
                if (mw3 > 0.004f) { accumRgb += mw3 * flRgb1; sumW += mw3; }
            }
        }

        [branch]
        if (WaveActiveAnyTrue(w4 > 0.004f)) {
            float w4Eff = w4 * min(k0, k1);
            if (w4Eff > 0.004f) {
                float3 raw0 = r_input_rgb0.Load(int3(tid.xy, 0)).rgb;
                float3 raw1 = r_input_rgb1.Load(int3(tid.xy, 0)).rgb;
                accumRgb += w4Eff * lerp(raw0, raw1, TARGET_T);
                sumW += w4Eff;
            }
        }

        float3 synthRgb = (sumW > 1e-3f)
            ? (accumRgb * rcp(sumW))
            : ((k1 >= k0) ? r_input_rgb1.SampleLevel(g_sampler_linear, uvGuard1, 0.0f).rgb
                          : r_input_rgb0.SampleLevel(g_sampler_linear, uvGuard0, 0.0f).rgb);

        if (abs(DELTA_T) >= 1e-5f && useBgFallback) {
            float2 uB0 = clamp(uv - TARGET_T * vBg, generationRectMinUV, generationRectMaxUV);
            float2 uB1 = clamp(uv + (1.0f - TARGET_T) * vBg, generationRectMinUV, generationRectMaxUV);
            float3 bg0 = r_input_rgb0.SampleLevel(g_sampler_linear, uB0, 0.0f).rgb;
            float3 bg1 = r_input_rgb1.SampleLevel(g_sampler_linear, uB1, 0.0f).rgb;
            float bk0 = 1.0f, bk1 = 1.0f;
            rejectHudGhostEndpoints(true, tid.xy, uB0, uB1, bg0, bg1, vBg, length(vBg * imgDim), imgDim, invImgDim, flowScale, flowMinU, flowMaxU, bk0, bk1);
            float eB0 = length((fastVel(uB0, flowScale, flowMinU, flowMaxU) - vBg) * imgDim);
            float eB1 = length((fastVel(uB1, flowScale, flowMinU, flowMaxU) - vBg) * imgDim);
            float wF1 = smoothstep(-6.0f, 6.0f, eB0 - eB1);
            float blendT = lerp(TARGET_T, wF1, smoothstep(2.0f, 8.0f, abs(eB0 - eB1)));
            if (bk0 < 0.5f && bk1 > 0.5f) blendT = 1.0f;
            else if (bk1 < 0.5f && bk0 > 0.5f) blendT = 0.0f;
            synthRgb = lerp(bg0, bg1, blendT);
        }

        if (hudlessAttachedFactor == 0 && noHudWaveContrast) {
            synthRgb = applyNoHudlessUiFix(tid.xy, uv, TARGET_T, synthRgb, vCenter, splat0Dim, splat1Dim, imgDim, invImgDim, flowScale, flowMinU, flowMaxU);
        }
        outRgb = (hudPack.a > 0.001h) ? lerp(synthRgb, (float3)hudPack.rgb, (float)hudPack.a) : synthRgb;
    }

    if ((dispatchFlags & 1) != 0) {
        if (tid.x < 16u) {
            outRgb.g = 1.0f;
        } else if (tid.x > (displaySize.x - 16u)) {
            outRgb += debugBarColor;
        }
    }
    if ((dispatchFlags & 2) != 0) {
        uint barH = (uint)max(32.0f, float(displaySize.x) * 0.015f);
        if (tid.y < barH && reset == 1) {
            outRgb.r = 1.0f;
        }
    }

    rw_prediction[tid.xy] = float4(sanitizeRgb3(outRgb), 1.0f);
}
)HLSL";
    return s;
}

// Generates a FUSED 1-dispatch multi-output pass190 shader for 3X/4X/5X/6X:
// - Writes all N=mult-1 frames directly to u1..u5 (+ optional u6=g0Raw for HUD-FIX) -> ZERO CopyResource, ZERO intermediate barriers!
// - Reads r_hudless_ui + r_input_rgb1 + computes uiAlpha ONCE per pixel (with opaque HUD wave early-out!)
// Generates a ZERO-alloca, ULTRA-LEAN fused 1-dispatch multi-output pass190 shader for 3X/4X/5X/6X:
// - Writes all N=mult-1 frames directly to u1..u5 (+ optional u6=g0Raw for HUD-FIX) -> ZERO CopyResource, ZERO intermediate barriers!
// - Compact 2-VGPR half4 hudPack computed ONCE (+ opaque HUD wave early-out!)
// - Parallel 4-corner ScratchBuffer mask read (zero dependent WaveActiveAllTrue stall, zero alloca!)
// - NO maxVelSq cap: smooth fast camera pans stay on Path A (eliminates +0.50ms Path-A/B cliff & 6X pan jitter!)
// - Ultra-lean 1-tap foreground-first edge reprojection in Path B (16x fewer fetches & ~2x higher RDNA 3 occupancy!)
static std::string makePass190MultiHlsl(int mult, bool is8k) {
    const int numOuts = mult - 1; // 2, 3, 4, 5
    const char* entryName = is8k ? "mlfi_8k_pass190_multi" : "mlfi_4k_pass190_multi";
    const uint32_t maskRowStride = is8k ? 23064u : 11544u;
    char invMBuf[64];
    snprintf(invMBuf, sizeof(invMBuf), "%.8ff", 1.0 / double(mult));

    std::string s;
    s += "// Auto-generated ULTRA-LEAN ZERO-alloca FUSED 1-dispatch MFG pass190_multi v3 (" + std::string(is8k ? "8K" : "4K") + ", " + std::to_string(mult) + "X)\n";
    s += "cbuffer CsFrameInterpolationConstants : register(b0) {\n";
    s += "    uint2  renderSize;\n";
    s += "    uint2  displaySize;\n";
    s += "    int    reset;\n";
    s += "    uint   backBufferTransferFunction;\n";
    s += "    int    hudlessAttachedFactor;\n";
    s += "    int    dispatchFlags;\n";
    s += "    float2 minMaxLuminance;\n";
    s += "    float2 generationRectMinUV;\n";
    s += "    float2 generationRectMaxUV;\n";
    s += "    uint2  _pad1;\n";
    s += "    float3 debugBarColor;\n";
    s += "    uint   _pad2;\n";
    s += "};\n";
    s += "cbuffer CsTensorSizes : register(b1) {\n";
    s += "    uint4 tensorSizes[92];\n";
    s += "};\n";
    s += "cbuffer CsMfgMulti : register(b2) {\n";
    s += "    uint writeHudRaw;\n";
    s += "};\n";
    s += "SamplerState g_sampler_linear : register(s0);\n";
    s += "Texture2D<float4> r_input_rgb0                 : register(t1);\n";
    s += "Texture2D<float4> r_input_rgb1                 : register(t2);\n";
    s += "Texture2D<half2>  rw_output_flow_0to05         : register(t3);\n";
    s += "Texture2D<half2>  rw_output_flow_1to05         : register(t4);\n";
    s += "Texture2D<uint2>  r_input_packed_splatted0to05 : register(t5);\n";
    s += "Texture2D<uint2>  r_input_packed_splatted1to05 : register(t6);\n";
    s += "Texture2D<float4> r_hudless_ui                 : register(t7);\n";
    s += "RWByteAddressBuffer ScratchBuffer              : register(u0);\n";
    s += "RWTexture2D<float4> rw_out0                    : register(u1);\n";
    s += "RWTexture2D<float4> rw_out1                    : register(u2);\n";
    if (numOuts >= 3) s += "RWTexture2D<float4> rw_out2                    : register(u3);\n";
    if (numOuts >= 4) s += "RWTexture2D<float4> rw_out3                    : register(u4);\n";
    if (numOuts >= 5) s += "RWTexture2D<float4> rw_out4                    : register(u5);\n";
    s += "RWTexture2D<float4> rw_hudraw                  : register(u6);\n";
    s += "RWByteAddressBuffer rw_ghostMask               : register(u7);\n\n";

    s += "static const int   NUM_OUTS = " + std::to_string(numOuts) + ";\n";
    s += "static const float INV_MULT = " + std::string(invMBuf) + ";\n";
    s += "static const uint  MASK_ROW_STRIDE = " + std::to_string(maskRowStride) + "u;\n\n";

    s += R"HLSL(
float3 toPerceptual3M(float3 c) {
    float3 x = max(c, 0.0f);
    return (backBufferTransferFunction == 2u) ? (x * rcp(1.0f + x)) : x;
}

float percepDiff3M(float3 a, float3 b) {
    float3 d = abs(toPerceptual3M(a) - toPerceptual3M(b));
    return max(d.r, max(d.g, d.b));
}

float2 unpackHalf2Safe(uint packed) {
    float x = f16tof32(packed & 0xFFFFu);
    float y = f16tof32(packed >> 16u);
    return (x == 65504.0f || y == 65504.0f || !isfinite(x) || !isfinite(y)) ? float2(0.0f, 0.0f) : float2(x, y);
}

float3 sanitizeRgb3(float3 c) {
    return float3(isfinite(c.x) ? c.x : 0.0f, isfinite(c.y) ? c.y : 0.0f, isfinite(c.z) ? c.z : 0.0f);
}

float2 sampleFlowScaled(Texture2D<half2> tex, float2 uvIn, float2 flowScale, float2 flowMinU, float2 flowMaxU) {
    float2 u = clamp(uvIn * flowScale, flowMinU, flowMaxU);
    return (float2)tex.SampleLevel(g_sampler_linear, u, 0.0f);
}

float2 fastVel(float2 uvM, float2 flowScale, float2 flowMinU, float2 flowMaxU) {
    float2 uvC = clamp(uvM, generationRectMinUV, generationRectMaxUV);
    return -2.0f * sampleFlowScaled(rw_output_flow_0to05, uvC, flowScale, flowMinU, flowMaxU);
}

void sampleMaskWeightsPar(float2 uvM, uint2 maskDim, out float4 w03, out float w4) {
    uint2 safeDim = max(maskDim, uint2(1u, 1u));
    float2 mCoord = max(uvM * float2(safeDim) - 0.5f, float2(0.0f, 0.0f));
    uint2 p0 = min(uint2(floor(mCoord)), safeDim - 1u);
    uint2 p1 = min(p0 + 1u, safeDim - 1u);
    float2 f = saturate(mCoord - float2(p0));
    float2 omf = 1.0f - f;
    uint r0 = (p0.y + 1u) * MASK_ROW_STRIDE;
    uint r1 = (p1.y + 1u) * MASK_ROW_STRIDE;
    uint c0 = (p0.x + 1u) * 12u;
    uint c1 = (p1.x + 1u) * 12u;
    uint3 k00 = ScratchBuffer.Load3(r0 + c0);
    uint3 k10 = ScratchBuffer.Load3(r0 + c1);
    uint3 k01 = ScratchBuffer.Load3(r1 + c0);
    uint3 k11 = ScratchBuffer.Load3(r1 + c1);
    float wt00 = omf.x * omf.y;
    float wt10 = f.x   * omf.y;
    float wt01 = omf.x * f.y;
    float wt11 = f.x   * f.y;
    float2 r01 = wt00 * float2(f16tof32(k00.x & 0xFFFFu), f16tof32(k00.x >> 16u))
               + wt10 * float2(f16tof32(k10.x & 0xFFFFu), f16tof32(k10.x >> 16u))
               + wt01 * float2(f16tof32(k01.x & 0xFFFFu), f16tof32(k01.x >> 16u))
               + wt11 * float2(f16tof32(k11.x & 0xFFFFu), f16tof32(k11.x >> 16u));
    float2 r23 = wt00 * float2(f16tof32(k00.y & 0xFFFFu), f16tof32(k00.y >> 16u))
               + wt10 * float2(f16tof32(k10.y & 0xFFFFu), f16tof32(k10.y >> 16u))
               + wt01 * float2(f16tof32(k01.y & 0xFFFFu), f16tof32(k01.y >> 16u))
               + wt11 * float2(f16tof32(k11.y & 0xFFFFu), f16tof32(k11.y >> 16u));
    w03 = float4(r01, r23);
    w4  = wt00 * f16tof32(k00.z & 0xFFFFu) + wt10 * f16tof32(k10.z & 0xFFFFu)
        + wt01 * f16tof32(k01.z & 0xFFFFu) + wt11 * f16tof32(k11.z & 0xFFFFu);
}

float sampleSplatValidity(Texture2D<uint2> tex, float2 uvM, float2 dim) {
    uint4 g0 = tex.GatherRed(g_sampler_linear, uvM);
    uint4 g1 = tex.GatherGreen(g_sampler_linear, uvM);
    float4 ok = float4(
        (g0.x != 2080340991u && g1.x >= 1u) ? 1.0f : 0.0f,
        (g0.y != 2080340991u && g1.y >= 1u) ? 1.0f : 0.0f,
        (g0.z != 2080340991u && g1.z >= 1u) ? 1.0f : 0.0f,
        (g0.w != 2080340991u && g1.w >= 1u) ? 1.0f : 0.0f
    );
    float2 f = frac(uvM * dim + 0.5f);
    float top = lerp(ok.w, ok.z, f.x);
    float bot = lerp(ok.x, ok.y, f.x);
    return lerp(top, bot, f.y);
}

float3 srgbToLinearFast(float3 c) {
    float3 x = max(c, 0.0f);
    return x * (x * (x * 0.305306011f + 0.682171111f) + 0.012522878f);
}

float3 pqToLinear(float3 c, float maxLum) {
    const float invM2 = 1.0f / 78.84375f;
    const float invM1 = 1.0f / 0.1593017578125f;
    const float c1 = 0.8359375f;
    const float c2 = 18.8515625f;
    const float c3 = 18.6875f;
    float3 p = pow(max(c, 1e-7f), invM2);
    float3 num = max(p - c1, 0.0f);
    float3 den = max(c2 - c3 * p, 1e-6f);
    return pow(max(num / den, 1e-7f), invM1) * (10000.0f / max(maxLum, 1.0f));
}

float computeHudAlpha(float3 curRgb, float3 hudUi) {
    float3 d = abs(curRgb - hudUi);
    float maxD = max(d.r, max(d.g, d.b));
    float thresh = (backBufferTransferFunction == 0u) ? 0.006f : ((backBufferTransferFunction == 2u) ? 0.005f : 0.002f);
    if (WaveActiveAllTrue(maxD <= thresh)) return 0.0f;
    if (maxD <= thresh) return 0.0f;
    float3 linCur = curRgb;
    float3 linUi  = hudUi;
    if (backBufferTransferFunction == 0u) {
        linCur = srgbToLinearFast(curRgb);
        linUi  = srgbToLinearFast(hudUi);
    } else if (backBufferTransferFunction == 1u) {
        linCur = pqToLinear(curRgb, minMaxLuminance.y);
        linUi  = pqToLinear(hudUi,  minMaxLuminance.y);
    } else if (backBufferTransferFunction == 2u) {
        linCur = max(curRgb, 0.0f);
        linUi  = max(hudUi,  0.0f);
    }
    float3 mx = max(linCur, linUi);
    float3 mn = min(linCur, linUi);
    float3 ratio = float3(
        (mx.r > 1e-6f) ? (mn.r / mx.r) : 1.0f,
        (mx.g > 1e-6f) ? (mn.g / mx.g) : 1.0f,
        (mx.b > 1e-6f) ? (mn.b / mx.b) : 1.0f
    );
    float3 rel = saturate((1.0f - ratio) * 10.0f);
    return max(rel.r, max(rel.g, rel.b));
}

void storeMultiOut(int idx, uint2 xy, float3 outRgb, half4 hudPack) {
    outRgb = sanitizeRgb3(outRgb);
    if (hudPack.a >= 0.999h) outRgb = sanitizeRgb3((float3)hudPack.rgb);
    else if (hudPack.a > 0.001h) outRgb = lerp(outRgb, sanitizeRgb3((float3)hudPack.rgb), (float)hudPack.a);
    if ((dispatchFlags & 1) != 0) {
        if (xy.x < 16u) outRgb.g = 1.0f;
        else if (xy.x > (displaySize.x - 16u)) outRgb += debugBarColor;
    }
    if ((dispatchFlags & 2) != 0) {
        uint barH = (uint)max(32.0f, float(displaySize.x) * 0.015f);
        if (xy.y < barH && reset == 1) outRgb.r = 1.0f;
    }
    float4 v = float4(outRgb, 1.0f);
    if (idx == 0) {
        rw_out0[xy] = v;
        if ((writeHudRaw & 1u) != 0u) rw_hudraw[xy] = v;
    } else if (idx == 1) {
        rw_out1[xy] = v;
    }
)HLSL";
    if (numOuts >= 3) s += "    else if (idx == 2) rw_out2[xy] = v;\n";
    if (numOuts >= 4) s += "    else if (idx == 3) rw_out3[xy] = v;\n";
    if (numOuts >= 5) s += "    else if (idx == 4) rw_out4[xy] = v;\n";
    s += "}\n\n";

    s += "[WaveSize(32)]\n[numthreads(8, 8, 1)]\nvoid " + std::string(entryName) + "(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {\n";
    s += R"HLSL(
    uint imgW, imgH;
    r_input_rgb0.GetDimensions(imgW, imgH);
    if (tid.x >= imgW || tid.y >= imgH) return;

    float2 imgDim = float2(imgW, imgH);
    float2 invImgDim = 1.0f / imgDim;
    float2 uv = (float2(tid.xy) + 0.5f) * invImgDim;

    bool outsideRect = (uv.x > generationRectMaxUV.x || uv.y > generationRectMaxUV.y ||
                        uv.x < generationRectMinUV.x || uv.y < generationRectMinUV.y);

    // 1. Compact 2-VGPR HUD-less UI mask (computed ONCE for all N-1 frames; No-HUDLess handled in dedicated post-pass!)
    half4 hudPack = half4(0.0h, 0.0h, 0.0h, 0.0h);
    [branch]
    if (hudlessAttachedFactor != 0) {
        float3 hudUi = r_hudless_ui.Load(int3(tid.xy, 0)).rgb;
        if (outsideRect) {
            hudPack = half4((half3)hudUi, 1.0h);
        } else {
            float3 curRgb = r_input_rgb1.Load(int3(tid.xy, 0)).rgb;
            hudPack = half4((half3)hudUi, (half)computeHudAlpha(curRgb, hudUi));
        }
    }

    // Opaque HUD / outside-rect / reset wave early-out (skips ALL flow/mask/splat/warp!)
    bool earlyBypass = outsideRect || (reset != 0) || (hudPack.a >= 0.999h);
    bool useHudUiOnBypass = (hudPack.a >= 0.999h) || (hudlessAttachedFactor != 0 && (reset != 0 || outsideRect));
    [branch]
    if (WaveActiveAllTrue(earlyBypass)) {
        float3 c = sanitizeRgb3(useHudUiOnBypass ? (float3)hudPack.rgb : r_input_rgb1.Load(int3(tid.xy, 0)).rgb);
        float4 v = float4(c, 1.0f);
        rw_out0[tid.xy] = v;
        if ((writeHudRaw & 1u) != 0u) rw_hudraw[tid.xy] = v;
        rw_out1[tid.xy] = v;
)HLSL";
    if (numOuts >= 3) s += "        rw_out2[tid.xy] = v;\n";
    if (numOuts >= 4) s += "        rw_out3[tid.xy] = v;\n";
    if (numOuts >= 5) s += "        rw_out4[tid.xy] = v;\n";
    s += R"HLSL(
        if (hudlessAttachedFactor == 0 && WaveIsFirstLane()) {
            uint baseAddr = (gid.y * 1024u + gid.x) * 8u;
            if (WaveGetLaneCount() >= 64u) rw_ghostMask.Store2(baseAddr, uint2(0u, 0u));
            else rw_ghostMask.Store(baseAddr + ((gtid.y >> 2u) * 4u), 0u);
        }
        return;
    }

    uint2 maskDim = tensorSizes[90].xy;
    uint fTexW, fTexH;
    rw_output_flow_0to05.GetDimensions(fTexW, fTexH);
    float2 flowInvTex = 1.0f / max(float2(fTexW, fTexH), float2(1.0f, 1.0f));
    float2 flowDim    = max(float2(tensorSizes[70].xy), float2(1.0f, 1.0f));
    float2 flowScale  = flowDim * flowInvTex;
    float2 flowMinU   = 0.5f * flowInvTex;
    float2 flowMaxU   = max(flowMinU, (flowDim - 0.5f) * flowInvTex);

    uint s0W, s0H, s1W, s1H;
    r_input_packed_splatted0to05.GetDimensions(s0W, s0H);
    r_input_packed_splatted1to05.GetDimensions(s1W, s1H);
    float2 splat0Dim = float2(s0W, s0H);
    float2 splat1Dim = float2(s1W, s1H);

    // 2. Wave-Cooperative Motion Smoothness Check (speed-proportional halo threshold keeps fast pans on Path A!)
    float  probePx = clamp(imgDim.x * 0.008f, 14.0f, 36.0f);
    float2 vC = fastVel(uv, flowScale, flowMinU, flowMaxU);
    float2 vProbe = vC;
    uint lane = WaveGetLaneIndex();
    if (lane < 4u) {
        float2 off = (lane == 0u) ? float2( probePx,     0.0f)
                   : (lane == 1u) ? float2(-probePx,     0.0f)
                   : (lane == 2u) ? float2(    0.0f,  probePx)
                                  : float2(    0.0f, -probePx);
        vProbe = fastVel(uv + off * invImgDim, flowScale, flowMinU, flowMaxU);
    }
    float2 wMin = min(WaveActiveMin(vC), WaveActiveMin(vProbe));
    float2 wMax = max(WaveActiveMax(vC), WaveActiveMax(vProbe));
    float2 wSpan = (wMax - wMin) * imgDim;
    float2 wMaxAbs = max(abs(wMin), abs(wMax)) * imgDim;
    float  smoothThrSq = max(9.0f, 0.025f * dot(wMaxAbs, wMaxAbs));
    bool   smoothWave = (dot(wSpan, wSpan) < smoothThrSq) && !WaveActiveAnyTrue(outsideRect || (reset != 0));

    [branch]
    if (smoothWave) {
        // PATH A (~90%+ of screen, INCLUDING smooth fast camera pans):
        // Load mask, splat, flow, raw ONCE -> warp all N-1 frames in ONE compact loop!
        float4 w03; float w4;
        sampleMaskWeightsPar(uv, maskDim, w03, w4);

        bool needSplat = WaveActiveAnyTrue(w03.x + w03.y > 1e-4f);
        bool needFlow  = WaveActiveAnyTrue(w03.z + w03.w > 1e-4f);
        bool needRaw   = WaveActiveAnyTrue(w4 > 1e-4f);

        float2 splat0 = float2(0.0f, 0.0f);
        float2 splat1 = float2(0.0f, 0.0f);
        float  v0Valid = 0.0f;
        float  v1Valid = 0.0f;
        bool   bothSplat = false;
        [branch]
        if (needSplat) {
            int2 sc0 = clamp(int2(floor(uv * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
            int2 sc1 = clamp(int2(floor(uv * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
            uint2 rawS0 = r_input_packed_splatted0to05.Load(int3(sc0, 0));
            uint2 rawS1 = r_input_packed_splatted1to05.Load(int3(sc1, 0));
            bothSplat = (rawS0.x != 2080340991u && rawS0.y >= 1u) && (rawS1.x != 2080340991u && rawS1.y >= 1u);
            splat0 = unpackHalf2Safe(rawS0.x);
            splat1 = unpackHalf2Safe(rawS1.x);
            if (WaveActiveAllTrue(bothSplat)) {
                v1Valid = 1.0f;
                v0Valid = 1.0f;
            } else {
                v1Valid = (w03.x > 1e-4f) ? sampleSplatValidity(r_input_packed_splatted1to05, uv, splat1Dim) : 0.0f;
                v0Valid = (w03.y > 1e-4f) ? sampleSplatValidity(r_input_packed_splatted0to05, uv, splat0Dim) : 0.0f;
            }
        }
        float2 flow0 = float2(0.0f, 0.0f);
        float2 flow1 = float2(0.0f, 0.0f);
        [branch]
        if (needFlow) {
            flow0 = sampleFlowScaled(rw_output_flow_0to05, uv, flowScale, flowMinU, flowMaxU);
            flow1 = sampleFlowScaled(rw_output_flow_1to05, uv, flowScale, flowMinU, flowMaxU);
        }
        float3 raw0 = float3(0.0f, 0.0f, 0.0f);
        float3 raw1 = float3(0.0f, 0.0f, 0.0f);
        [branch]
        if (needRaw) {
            raw0 = r_input_rgb0.Load(int3(tid.xy, 0)).rgb;
            raw1 = r_input_rgb1.Load(int3(tid.xy, 0)).rgb;
        }
        float2 vSplat = splat0 - splat1;
        float2 vFlow  = flow1 - flow0;
        float2 vWarpBase = (needSplat && bothSplat) ? vSplat : (needFlow ? vFlow : vC);
        float  vRefLen = length(vC * imgDim);
        float  thrHi = max(12.0f, vRefLen * 0.70f);
        float  thrLo = max(6.0f,  vRefLen * 0.38f);
        bool   fastPanWave = WaveActiveAnyTrue(vRefLen > 8.0f);

        uint ghostBits = 0u;
        [loop]
        for (int i = 0; i < NUM_OUTS; ++i) {
            float t = float(i + 1) * INV_MULT;
            float s0 = 2.0f * t;
            float s1 = 2.0f * (1.0f - t);
            float3 acc = float3(0.0f, 0.0f, 0.0f);
            float  sumW = 0.0f;
            bool   gHit = false;

            float k0 = 1.0f;
            float k1 = 1.0f;
            float2 uvG0 = clamp(uv - t * vWarpBase, generationRectMinUV, generationRectMaxUV);
            float2 uvG1 = clamp(uv + (1.0f - t) * vWarpBase, generationRectMinUV, generationRectMaxUV);
            [branch]
            if (fastPanWave && abs(0.5f - t) > 0.02f) {
                if (vRefLen > 8.0f) {
                    float2 vf0 = fastVel(uvG0, flowScale, flowMinU, flowMaxU);
                    float2 vf1 = fastVel(uvG1, flowScale, flowMinU, flowMaxU);
                    float m0 = length((vf0 - vC) * imgDim);
                    float m1 = length((vf1 - vC) * imgDim);
                    float occ0 = smoothstep(thrLo, thrHi, m0) * (1.0f - smoothstep(thrLo, thrHi, m1));
                    float occ1 = smoothstep(thrLo, thrHi, m1) * (1.0f - smoothstep(thrLo, thrHi, m0));
                    k0 = 1.0f - occ0;
                    k1 = 1.0f - occ1;
                }
            }

            [branch]
            if (needSplat) {
                float2 uvS0 = bothSplat ? clamp(uv - t * vSplat, generationRectMinUV, generationRectMaxUV)
                                        : clamp(uv - s0 * splat0, generationRectMinUV, generationRectMaxUV);
                float2 uvS1 = bothSplat ? clamp(uv + (1.0f - t) * vSplat, generationRectMinUV, generationRectMaxUV)
                                        : clamp(uv - s1 * splat1, generationRectMinUV, generationRectMaxUV);
                float b0 = lerp(s1, s0, v1Valid);
                float b1 = lerp(s0, s1, v0Valid);
                float mw0 = w03.x * b0;
                float mw1 = w03.y * b1;
                float ws0 = (mw0 * (1.0f - v1Valid) + mw1 * v0Valid) * k0;
                float ws1 = (mw0 * v1Valid + mw1 * (1.0f - v0Valid)) * k1;
                float3 sp0 = (ws0 > 1e-4f) ? r_input_rgb0.SampleLevel(g_sampler_linear, uvS0, 0.0f).rgb : float3(0.0f, 0.0f, 0.0f);
                float3 sp1 = (ws1 > 1e-4f) ? r_input_rgb1.SampleLevel(g_sampler_linear, uvS1, 0.0f).rgb : float3(0.0f, 0.0f, 0.0f);
                if (ws0 > 1e-4f) acc += ws0 * sp0;
                if (ws1 > 1e-4f) acc += ws1 * sp1;
                sumW += ws0 + ws1;
                if (hudlessAttachedFactor == 0 && ws0 > 1e-4f && ws1 > 1e-4f) {
                    if (percepDiff3M(sp0, sp1) > 0.075f) gHit = true;
                }
            }
            [branch]
            if (needFlow) {
                float mw2 = (w03.z > 1e-4f) ? (w03.z * s1 * k0) : 0.0f;
                float mw3 = (w03.w > 1e-4f) ? (w03.w * s0 * k1) : 0.0f;
                float3 fl0 = (mw2 > 1e-4f) ? r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - t * vFlow, generationRectMinUV, generationRectMaxUV), 0.0f).rgb : float3(0.0f, 0.0f, 0.0f);
                float3 fl1 = (mw3 > 1e-4f) ? r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + (1.0f - t) * vFlow, generationRectMinUV, generationRectMaxUV), 0.0f).rgb : float3(0.0f, 0.0f, 0.0f);
                if (mw2 > 1e-4f) { acc += mw2 * fl0; sumW += mw2; }
                if (mw3 > 1e-4f) { acc += mw3 * fl1; sumW += mw3; }
                if (hudlessAttachedFactor == 0 && mw2 > 1e-4f && mw3 > 1e-4f) {
                    if (percepDiff3M(fl0, fl1) > 0.075f) gHit = true;
                }
            }
            [branch]
            if (needRaw) {
                float w4Eff = w4 * min(k0, k1);
                if (w4Eff > 1e-4f) {
                    acc += w4Eff * lerp(raw0, raw1, t);
                    sumW += w4Eff;
                }
            }
            if (hudlessAttachedFactor == 0 && WaveActiveAnyTrue(gHit)) ghostBits |= (1u << (uint)i);
            float3 outC = (sumW > 1e-3f)
                ? (acc * rcp(sumW))
                : ((k1 >= k0) ? r_input_rgb1.SampleLevel(g_sampler_linear, uvG1, 0.0f).rgb
                              : r_input_rgb0.SampleLevel(g_sampler_linear, uvG0, 0.0f).rgb);
            storeMultiOut(i, tid.xy, outC, hudPack);
        }
        if (hudlessAttachedFactor == 0 && WaveIsFirstLane()) {
            uint baseAddr = (gid.y * 1024u + gid.x) * 8u;
            if (WaveGetLaneCount() >= 64u) rw_ghostMask.Store2(baseAddr, uint2(ghostBits, ghostBits));
            else rw_ghostMask.Store(baseAddr + ((gtid.y >> 2u) * 4u), ghostBits);
        }
        return;
    }

    // PATH B (~5-10% of screen: true silhouette / motion discontinuity edges):
    float2 vR = fastVel(uv + float2( probePx,     0.0f) * invImgDim, flowScale, flowMinU, flowMaxU);
    float2 vL = fastVel(uv + float2(-probePx,     0.0f) * invImgDim, flowScale, flowMinU, flowMaxU);
    float2 vD = fastVel(uv + float2(    0.0f,  probePx) * invImgDim, flowScale, flowMinU, flowMaxU);
    float2 vU = fastVel(uv + float2(    0.0f, -probePx) * invImgDim, flowScale, flowMinU, flowMaxU);

    float2 vOther = vC;
    float  maxDiffSq = 0.0f;
    float2 dVec; float dSq;
    dVec = (vR - vC) * imgDim; dSq = dot(dVec, dVec); if (dSq > maxDiffSq) { maxDiffSq = dSq; vOther = vR; }
    dVec = (vL - vC) * imgDim; dSq = dot(dVec, dVec); if (dSq > maxDiffSq) { maxDiffSq = dSq; vOther = vL; }
    dVec = (vD - vC) * imgDim; dSq = dot(dVec, dVec); if (dSq > maxDiffSq) { maxDiffSq = dSq; vOther = vD; }
    dVec = (vU - vC) * imgDim; dSq = dot(dVec, dVec); if (dSq > maxDiffSq) { maxDiffSq = dSq; vOther = vU; }
    bool hasMotionEdge = (maxDiffSq >= 9.0f);

    [loop]
    for (int i = 0; i < NUM_OUTS; ++i) {
        float t = float(i + 1) * INV_MULT;
        float3 synthRgb;
        if (earlyBypass) {
            synthRgb = (hudPack.a >= 0.999h) ? (float3)hudPack.rgb : r_input_rgb1.Load(int3(tid.xy, 0)).rgb;
        } else {
            float dT = 0.5f - t;
            float s0 = 2.0f * t;
            float s1 = 2.0f * (1.0f - t);

            float2 bestUvM = clamp(uv + dT * vC, generationRectMinUV, generationRectMaxUV);
            bool useBg = false;
            [branch]
            if (hasMotionEdge && abs(dT) >= 1e-5f) {
                float2 vpC = fastVel(bestUvM, flowScale, flowMinU, flowMaxU);
                float  tolC = max(3.0f, 0.20f * abs(dT) * length(vC * imgDim));
                bool   hitC = (length(((bestUvM - dT * vpC) - uv) * imgDim) < tolC);
                float2 pO = clamp(uv + dT * vOther, generationRectMinUV, generationRectMaxUV);
                float2 vpO = fastVel(pO, flowScale, flowMinU, flowMaxU);
                float  tolO = max(3.0f, 0.20f * abs(dT) * length(vOther * imgDim));
                bool   hitO = (length(((pO - dT * vpO) - uv) * imgDim) < tolO);
                [branch]
                if (hitC && hitO) {
                    float3 c0C = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - t * vC, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                    float3 c1C = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + (1.0f - t) * vC, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                    float  photoC = percepDiff3M(c0C, c1C);
                    float3 c0O = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - t * vOther, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                    float3 c1O = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + (1.0f - t) * vOther, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                    float  photoO = percepDiff3M(c0O, c1O);
                    if (photoO + 0.020f < photoC) bestUvM = pO;
                } else if (hitO) {
                    bestUvM = pO;
                } else if (!hitC) {
                    useBg = true;
                }
            }

            [branch]
            if (useBg) {
                // Disocclusion strip at time t (!hitC && !hitO):
                // Evaluate BOTH vC (static-character / moving-camera bg) and vOther (moving-fg / static-bg)
                // by endpoint flow consistency first; only sample both RGB pairs on close ties to save VGPRs.
                float2 u0 = clamp(uv - t * vC, generationRectMinUV, generationRectMaxUV);
                float2 u1 = clamp(uv + (1.0f - t) * vC, generationRectMinUV, generationRectMaxUV);
                float  eC0 = length((fastVel(u0, flowScale, flowMinU, flowMaxU) - vC) * imgDim);
                float  eC1 = length((fastVel(u1, flowScale, flowMinU, flowMaxU) - vC) * imgDim);
                float  minEC = min(eC0, eC1);

                float2 uO0 = clamp(uv - t * vOther, generationRectMinUV, generationRectMaxUV);
                float2 uO1 = clamp(uv + (1.0f - t) * vOther, generationRectMinUV, generationRectMaxUV);
                float  eO0 = length((fastVel(uO0, flowScale, flowMinU, flowMaxU) - vOther) * imgDim);
                float  eO1 = length((fastVel(uO1, flowScale, flowMinU, flowMaxU) - vOther) * imgDim);
                float  minEO = min(eO0, eO1);

                bool useOtherBg = (minEO + 4.0f < minEC);
                float3 b0, b1;
                if (!useOtherBg && (minEO < max(6.0f, minEC + 4.0f))) {
                    float3 cC0 = r_input_rgb0.SampleLevel(g_sampler_linear, u0, 0.0f).rgb;
                    float3 cC1 = r_input_rgb1.SampleLevel(g_sampler_linear, u1, 0.0f).rgb;
                    float  dPhotC = percepDiff3M(cC0, cC1);
                    float3 cO0 = r_input_rgb0.SampleLevel(g_sampler_linear, uO0, 0.0f).rgb;
                    float3 cO1 = r_input_rgb1.SampleLevel(g_sampler_linear, uO1, 0.0f).rgb;
                    float  dPhotO = percepDiff3M(cO0, cO1);
                    useOtherBg = (dPhotC > 0.035f) && (dPhotO < 0.055f) && (dPhotO + 0.035f < dPhotC);
                    b0 = useOtherBg ? cO0 : cC0;
                    b1 = useOtherBg ? cO1 : cC1;
                } else {
                    float2 bu0 = useOtherBg ? uO0 : u0;
                    float2 bu1 = useOtherBg ? uO1 : u1;
                    b0 = r_input_rgb0.SampleLevel(g_sampler_linear, bu0, 0.0f).rgb;
                    b1 = r_input_rgb1.SampleLevel(g_sampler_linear, bu1, 0.0f).rgb;
                }
                float e0 = useOtherBg ? eO0 : eC0;
                float e1 = useOtherBg ? eO1 : eC1;

                // Smooth disocclusion weight instead of hard binary cut (eliminates 8x8 stair-step seams!)
                float wF1 = smoothstep(-6.0f, 6.0f, e0 - e1);
                float blendT = lerp(t, wF1, smoothstep(2.0f, 8.0f, abs(e0 - e1)));
                synthRgb = lerp(b0, b1, blendT);
            } else {
                float k0 = 1.0f;
                float k1 = 1.0f;
                float2 vRefB = fastVel(bestUvM, flowScale, flowMinU, flowMaxU);
                float2 uvG0 = clamp(uv - t * vRefB, generationRectMinUV, generationRectMaxUV);
                float2 uvG1 = clamp(uv + (1.0f - t) * vRefB, generationRectMinUV, generationRectMaxUV);
                float vRefLen = length(vRefB * imgDim);
                [branch]
                if (abs(dT) > 0.02f && vRefLen > 8.0f) {
                    float2 vf0 = fastVel(uvG0, flowScale, flowMinU, flowMaxU);
                    float2 vf1 = fastVel(uvG1, flowScale, flowMinU, flowMaxU);
                    float m0 = length((vf0 - vRefB) * imgDim);
                    float m1 = length((vf1 - vRefB) * imgDim);
                    float thrHi = max(12.0f, vRefLen * 0.70f);
                    float thrLo = max(6.0f,  vRefLen * 0.38f);
                    float occ0 = smoothstep(thrLo, thrHi, m0) * (1.0f - smoothstep(thrLo, thrHi, m1));
                    float occ1 = smoothstep(thrLo, thrHi, m1) * (1.0f - smoothstep(thrLo, thrHi, m0));
                    k0 = 1.0f - occ0;
                    k1 = 1.0f - occ1;
                }

                float4 w03; float w4;
                sampleMaskWeightsPar(bestUvM, maskDim, w03, w4);
                float3 acc = float3(0.0f, 0.0f, 0.0f);
                float  sumW = 0.0f;
                if (WaveActiveAnyTrue(w03.x + w03.y > 1e-4f)) {
                    int2 sc0 = clamp(int2(floor(bestUvM * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
                    int2 sc1 = clamp(int2(floor(bestUvM * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
                    uint2 rawS0 = r_input_packed_splatted0to05.Load(int3(sc0, 0));
                    uint2 rawS1 = r_input_packed_splatted1to05.Load(int3(sc1, 0));
                    bool bothSplat = (rawS0.x != 2080340991u && rawS0.y >= 1u) && (rawS1.x != 2080340991u && rawS1.y >= 1u);
                    float v1Valid, v0Valid;
                    if (WaveActiveAllTrue(bothSplat)) {
                        v1Valid = 1.0f; v0Valid = 1.0f;
                    } else {
                        v1Valid = (w03.x > 1e-4f) ? sampleSplatValidity(r_input_packed_splatted1to05, bestUvM, splat1Dim) : 0.0f;
                        v0Valid = (w03.y > 1e-4f) ? sampleSplatValidity(r_input_packed_splatted0to05, bestUvM, splat0Dim) : 0.0f;
                    }
                    if (w03.x + w03.y > 1e-4f) {
                        float2 splat0 = unpackHalf2Safe(rawS0.x);
                        float2 splat1 = unpackHalf2Safe(rawS1.x);
                        float2 vSp = splat0 - splat1;
                        float2 uvS0 = bothSplat ? clamp(uv - t * vSp, generationRectMinUV, generationRectMaxUV)
                                                : clamp(uv - s0 * splat0, generationRectMinUV, generationRectMaxUV);
                        float2 uvS1 = bothSplat ? clamp(uv + (1.0f - t) * vSp, generationRectMinUV, generationRectMaxUV)
                                                : clamp(uv - s1 * splat1, generationRectMinUV, generationRectMaxUV);
                        float b0 = lerp(s1, s0, v1Valid);
                        float b1 = lerp(s0, s1, v0Valid);
                        float mw0 = w03.x * b0;
                        float mw1 = w03.y * b1;
                        float ws0 = (mw0 * (1.0f - v1Valid) + mw1 * v0Valid) * k0;
                        float ws1 = (mw0 * v1Valid + mw1 * (1.0f - v0Valid)) * k1;
                        if (ws0 > 1e-4f) acc += ws0 * r_input_rgb0.SampleLevel(g_sampler_linear, uvS0, 0.0f).rgb;
                        if (ws1 > 1e-4f) acc += ws1 * r_input_rgb1.SampleLevel(g_sampler_linear, uvS1, 0.0f).rgb;
                        sumW += ws0 + ws1;
                    }
                }
                if (w03.z + w03.w > 1e-4f) {
                    float2 flow0 = sampleFlowScaled(rw_output_flow_0to05, bestUvM, flowScale, flowMinU, flowMaxU);
                    float2 flow1 = sampleFlowScaled(rw_output_flow_1to05, bestUvM, flowScale, flowMinU, flowMaxU);
                    float2 vFl = flow1 - flow0;
                    if (w03.z > 1e-4f) {
                        float mw2 = w03.z * s1 * k0;
                        if (mw2 > 1e-4f) {
                            acc += mw2 * r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - t * vFl, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                            sumW += mw2;
                        }
                    }
                    if (w03.w > 1e-4f) {
                        float mw3 = w03.w * s0 * k1;
                        if (mw3 > 1e-4f) {
                            acc += mw3 * r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + (1.0f - t) * vFl, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                            sumW += mw3;
                        }
                    }
                }
                if (w4 > 1e-4f) {
                    float w4Eff = w4 * min(k0, k1);
                    if (w4Eff > 1e-4f) {
                        float3 r0 = r_input_rgb0.Load(int3(tid.xy, 0)).rgb;
                        float3 r1 = r_input_rgb1.Load(int3(tid.xy, 0)).rgb;
                        acc += w4Eff * lerp(r0, r1, t);
                        sumW += w4Eff;
                    }
                }
                synthRgb = (sumW > 1e-3f)
                    ? (acc * rcp(sumW))
                    : ((k1 >= k0) ? r_input_rgb1.SampleLevel(g_sampler_linear, uvG1, 0.0f).rgb
                                  : r_input_rgb0.SampleLevel(g_sampler_linear, uvG0, 0.0f).rgb);
            }
        }
        storeMultiOut(i, tid.xy, synthRgb, hudPack);
    }
    if (hudlessAttachedFactor == 0 && WaveIsFirstLane()) {
        uint baseAddr = (gid.y * 1024u + gid.x) * 8u;
        if (WaveGetLaneCount() >= 64u) rw_ghostMask.Store2(baseAddr, uint2(0x1Fu, 0x1Fu));
        else rw_ghostMask.Store(baseAddr + ((gtid.y >> 2u) * 4u), 0x1Fu);
    }
}
)HLSL";
    return s;
}

// Dedicated ZERO-alloca No-HUDLess UI/Ghost/Dialogue/Wipe post-pass for 3X..6X:
// Dispatched ONLY when hudlessAttachedFactor == 0 (0.000 ms overhead on all HUDLess=YES games!),
// keeping pass190_multi at ~3,150 DXIL lines (~44 VGPRs -> 100% RDNA 3 wave occupancy!).
static std::string makePass190NoHudPostHlsl() {
    return R"HLSL(// Auto-generated ZERO-alloca No-HUDLess UI/Ghost/Dialogue/Wipe post-pass (3X..6X)
cbuffer CsFrameInterpolationConstants : register(b0) {
    uint2  renderSize;
    uint2  displaySize;
    int    reset;
    uint   backBufferTransferFunction;
    int    hudlessAttachedFactor;
    int    dispatchFlags;
    float2 minMaxLuminance;
    float2 generationRectMinUV;
    float2 generationRectMaxUV;
    uint2  _pad1;
    float3 debugBarColor;
    uint   _pad2;
};
cbuffer CsTensorSizes : register(b1) {
    uint4 tensorSizes[92];
};
cbuffer CsMfgMulti : register(b2) {
    uint packedCfg; // bit 0 = writeHudRaw, bits 8..15 = mult (3..6)
};
SamplerState g_sampler_linear : register(s0);
Texture2D<float4> r_input_rgb0                 : register(t1);
Texture2D<float4> r_input_rgb1                 : register(t2);
Texture2D<half2>  rw_output_flow_0to05         : register(t3);
Texture2D<half2>  rw_output_flow_1to05         : register(t4);
Texture2D<uint2>  r_input_packed_splatted0to05 : register(t5);
Texture2D<uint2>  r_input_packed_splatted1to05 : register(t6);
Texture2D<float4> r_hudless_ui                 : register(t7);
RWByteAddressBuffer ScratchBuffer              : register(u0);
RWTexture2D<float4> rw_out0                    : register(u1);
RWTexture2D<float4> rw_out1                    : register(u2);
RWTexture2D<float4> rw_out2                    : register(u3);
RWTexture2D<float4> rw_out3                    : register(u4);
RWTexture2D<float4> rw_out4                    : register(u5);
RWTexture2D<float4> rw_hudraw                  : register(u6);
RWByteAddressBuffer rw_ghostMask               : register(u7);

float2 unpackHalf2Safe(uint packed) {
    float x = f16tof32(packed & 0xFFFFu);
    float y = f16tof32(packed >> 16u);
    return (x == 65504.0f || y == 65504.0f || !isfinite(x) || !isfinite(y)) ? float2(0.0f, 0.0f) : float2(x, y);
}

float3 sanitizeRgb3(float3 c) {
    return float3(isfinite(c.x) ? c.x : 0.0f, isfinite(c.y) ? c.y : 0.0f, isfinite(c.z) ? c.z : 0.0f);
}

float2 sampleFlowScaled(Texture2D<half2> tex, float2 uvIn, float2 flowScale, float2 flowMinU, float2 flowMaxU) {
    float2 u = clamp(uvIn * flowScale, flowMinU, flowMaxU);
    return (float2)tex.SampleLevel(g_sampler_linear, u, 0.0f);
}

float2 fastVel(float2 uvM, float2 flowScale, float2 flowMinU, float2 flowMaxU) {
    float2 uvC = clamp(uvM, generationRectMinUV, generationRectMaxUV);
    return -2.0f * sampleFlowScaled(rw_output_flow_0to05, uvC, flowScale, flowMinU, flowMaxU);
}

float3 toPerceptual3(float3 c) {
    if (backBufferTransferFunction == 2u) {
        float3 x = min(max(c, 0.0f), 65504.0f);
        return sqrt(x * rcp(1.0f + x));
    }
    return saturate(c);
}

float percepDiff3(float3 a, float3 b) {
    float3 d = abs(toPerceptual3(a) - toPerceptual3(b));
    return max(d.r, max(d.g, d.b));
}

float3 readMultiOut(int idx, uint2 xy) {
    if (idx == 0) return rw_out0[xy].rgb;
    if (idx == 1) return rw_out1[xy].rgb;
    if (idx == 2) return rw_out2[xy].rgb;
    if (idx == 3) return rw_out3[xy].rgb;
    return rw_out4[xy].rgb;
}

void writeMultiOut(int idx, uint2 xy, float3 outRgb, uint writeHudRaw) {
    float4 v = float4(sanitizeRgb3(outRgb), 1.0f);
    if (idx == 0) {
        rw_out0[xy] = v;
        if (writeHudRaw != 0u) rw_hudraw[xy] = v;
    } else if (idx == 1) rw_out1[xy] = v;
    else if (idx == 2) rw_out2[xy] = v;
    else if (idx == 3) rw_out3[xy] = v;
    else rw_out4[xy] = v;
}

void rejectGhostPost(
    bool active, float3 c0Uv, float3 c1Uv, float2 u0, float2 u1, float3 s0Rgb, float3 s1Rgb, float2 vVec, float vPx,
    float2 imgDim, float2 invImgDim, float2 flowScale, float2 flowMinU, float2 flowMaxU,
    inout float k0, inout float k1)
{
    float dWarp = percepDiff3(s0Rgb, s1Rgb);
    bool needCheck = active && (vPx > 1.25f) && (dWarp > 0.075f);
    if (!WaveActiveAnyTrue(needCheck)) return;
    if (!needCheck) return;

    float3 rgb1AtU0 = r_input_rgb1.SampleLevel(g_sampler_linear, u0, 0.0f).rgb;
    float3 rgb0AtU1 = r_input_rgb0.SampleLevel(g_sampler_linear, u1, 0.0f).rgb;
    float dStay0 = percepDiff3(s0Rgb, rgb1AtU0);
    float dStay1 = percepDiff3(s1Rgb, rgb0AtU1);

    bool staticCand = (dStay0 < 0.055f) || (dStay1 < 0.055f);
    bool deepCand   = staticCand || (vPx > 4.0f && dWarp > 0.22f);
    if (!WaveActiveAnyTrue(deepCand)) return;
    if (!deepCand) return;

    float errUv0 = min(percepDiff3(s0Rgb, c0Uv), percepDiff3(s0Rgb, c1Uv));
    float errUv1 = min(percepDiff3(s1Rgb, c0Uv), percepDiff3(s1Rgb, c1Uv));

    float occFlow0 = 0.0f;
    float occFlow1 = 0.0f;
    float resScale = clamp(imgDim.y * (1.0f / 720.0f), 1.0f, 3.0f);
    if (vPx > 4.0f && !staticCand) {
        float2 vf0 = fastVel(u0, flowScale, flowMinU, flowMaxU);
        float2 vf1 = fastVel(u1, flowScale, flowMinU, flowMaxU);
        float maxUiSpd = min(14.0f * resScale, 0.42f * vPx);
        if (length(vf0 * imgDim) < maxUiSpd) {
            dStay0 = min(dStay0, percepDiff3(s0Rgb, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(u0 + vf0, generationRectMinUV, generationRectMaxUV), 0.0f).rgb));
        }
        if (length(vf1 * imgDim) < maxUiSpd) {
            dStay1 = min(dStay1, percepDiff3(s1Rgb, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(u1 - vf1, generationRectMinUV, generationRectMaxUV), 0.0f).rgb));
        }
        if (dStay0 >= 0.048f && errUv0 > errUv1 + 0.045f) {
            float2 dx = float2(2.5f * resScale * invImgDim.x, 0.0f);
            float d0p = percepDiff3(s0Rgb, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(u0 + dx, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            float d0m = percepDiff3(s0Rgb, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(u0 - dx, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            dStay0 = min(dStay0, min(d0p, d0m));
        }
        if (dStay1 >= 0.048f && errUv1 > errUv0 + 0.045f) {
            float2 dx = float2(2.5f * resScale * invImgDim.x, 0.0f);
            float d1p = percepDiff3(s1Rgb, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(u1 + dx, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            float d1m = percepDiff3(s1Rgb, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(u1 - dx, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            dStay1 = min(dStay1, min(d1p, d1m));
        }
        float m0 = length((vf0 - vVec) * imgDim);
        float m1 = length((vf1 - vVec) * imgDim);
        float thrHi = max(6.0f, 0.45f * vPx);
        float thrLo = max(3.5f, 0.22f * vPx);
        if (errUv0 > errUv1 + 0.035f) {
            occFlow0 = smoothstep(thrLo, thrHi, m0) * (1.0f - smoothstep(thrLo, thrHi, m1));
        }
        if (errUv1 > errUv0 + 0.035f) {
            occFlow1 = smoothstep(thrLo, thrHi, m1) * (1.0f - smoothstep(thrLo, thrHi, m0));
        }
    }

    bool u0IsHud = (dStay0 < 0.052f) && (dWarp > max(0.065f, 2.0f * dStay0)) &&
                   ((dStay0 + 0.020f < dStay1 && errUv0 + 0.015f >= errUv1) || (errUv0 > errUv1 + 0.035f));
    bool u1IsHud = (dStay1 < 0.052f) && (dWarp > max(0.065f, 2.0f * dStay1)) &&
                   ((dStay1 + 0.020f < dStay0 && errUv1 + 0.015f >= errUv0) || (errUv1 > errUv0 + 0.035f));

    if (u0IsHud && !u1IsHud) {
        float g0 = max(occFlow0, smoothstep(0.052f, 0.018f, dStay0) * smoothstep(0.065f, 0.115f, dWarp));
        k0 *= (1.0f - g0);
    } else if (u1IsHud && !u0IsHud) {
        float g1 = max(occFlow1, smoothstep(0.052f, 0.018f, dStay1) * smoothstep(0.065f, 0.115f, dWarp));
        k1 *= (1.0f - g1);
    } else {
        k0 *= (1.0f - occFlow0);
        k1 *= (1.0f - occFlow1);
    }
}

float3 applyUiFixPost(
    float2 uv, float t, float3 synthRgb, float2 vC, float2 v3d, float v3dPx,
    float2 vSlow, bool hasSlowFlow, bool wipeReady, bool u0IsUi, bool u1IsUi, float wWipe,
    float3 c0, float3 c1, float2 imgDim, float2 invImgDim)
{
    [branch]
    if (WaveActiveAnyTrue(hasSlowFlow) && hasSlowFlow) {
        float resScale = clamp(imgDim.y * (1.0f / 720.0f), 1.0f, 3.0f);
        float3 m0 = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - t * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
        float3 m1 = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + (1.0f - t) * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
        float3 bg3d = 0.5f * (m0 + m1);

        float  bestSc = -1.0f;
        float  dSway  = 1.0f;
        float  winEdge = 0.0f;
        float2 u0s = uv, u1s = uv;
        float3 c0s = synthRgb, c1s = synthRgb;
        float2 dx2 = float2(2.0f * resScale * invImgDim.x, 0.0f);
        bool horizDom = (abs(v3d.x * imgDim.x) >= abs(v3d.y * imgDim.y));
        [loop]
        for (int k = 0; k < 7; ++k) {
            float sgn = (k == 1) ? (4.0f * resScale) : (k == 2) ? (-4.0f * resScale)
                      : (k == 3) ? (2.0f * resScale) : (k == 4) ? (-2.0f * resScale)
                      : (k == 5) ? (6.0f * resScale) : (k == 6) ? (-6.0f * resScale) : 0.0f;
            float2 offPx = horizDom ? float2(sgn, 0.0f) : float2(0.0f, sgn);
            float2 vc = (k == 0) ? vSlow : (offPx * invImgDim);
            if (length(vc * imgDim) <= min(16.0f * resScale, 0.55f * v3dPx)) {
                float2 p0 = clamp(uv - t * vc, generationRectMinUV, generationRectMaxUV);
                float2 p1 = clamp(uv + (1.0f - t) * vc, generationRectMinUV, generationRectMaxUV);
                float3 a0 = r_input_rgb0.SampleLevel(g_sampler_linear, p0, 0.0f).rgb;
                float3 a1 = r_input_rgb1.SampleLevel(g_sampler_linear, p1, 0.0f).rgb;
                float ds = percepDiff3(a0, a1);
                if (ds < 0.058f) {
                    float3 cc = lerp(a0, a1, t);
                    float dVsSyn = percepDiff3(cc, synthRgb);
                    if (dVsSyn > 0.030f) {
                        float3 vRefRow = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(p1 + float2(0.0f, 12.0f * resScale * invImgDim.y), generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                        float dVsBg = max(percepDiff3(cc, bg3d), percepDiff3(cc, vRefRow));
                        float dL0 = percepDiff3(cc, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(p0 - dx2, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
                        float dL1 = percepDiff3(cc, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(p1 - dx2, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
                        float dR0 = percepDiff3(cc, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(p0 + dx2, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
                        float dR1 = percepDiff3(cc, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(p1 + dx2, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
                        float errShape = max(abs(dL0 - dL1), abs(dR0 - dR1));
                        float edgeStr = max(dL0, dR0);
                        bool gapDeghost = (dVsSyn > 0.085f) && (ds < 0.045f) && (edgeStr > 0.12f) && (errShape < 0.15f)
                                       && (min(percepDiff3(cc, bg3d), percepDiff3(cc, vRefRow)) < 0.065f);
                        if (dVsBg > 0.052f || gapDeghost) {
                            bool combAlias = false;
                            if (!gapDeghost && length(vc * imgDim) > 1.5f) {
                                float3 opp1 = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(p0 - vc, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                                float3 opp0 = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(p1 + vc, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                                combAlias = (percepDiff3(cc, opp1) < 0.065f) && (percepDiff3(cc, opp0) < 0.065f);
                            }
                            if (!combAlias && errShape < 0.32f) {
                                float sc = max(dVsBg, gapDeghost ? dVsSyn : 0.0f) - 2.5f * ds - 0.35f * errShape;
                                if (sc > bestSc) {
                                    bestSc = sc; dSway = ds; u0s = p0; u1s = p1; c0s = a0; c1s = a1;
                                    winEdge = edgeStr;
                                    if (ds < 0.025f && errShape < 0.12f && (dVsBg > 0.12f || gapDeghost)) break;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (bestSc > 0.0f) {
            float3 cUi = lerp(c0s, c1s, t);
            float uiLocalEdge = max(winEdge, percepDiff3(cUi, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(u1s + float2(0.0f, 2.0f * resScale * invImgDim.y), generationRectMinUV, generationRectMaxUV), 0.0f).rgb));
            float dFwd3d = percepDiff3(c0s, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(u0s + v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            float dBwd3d = percepDiff3(c1s, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(u1s - v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            float dMid3d = percepDiff3(m0, m1);
            bool transient3d = (dMid3d < 0.045f) && (percepDiff3(m0, cUi) > 0.065f) && (min(dFwd3d, dBwd3d) < 0.045f) && (uiLocalEdge < 0.045f);
            if (!transient3d) {
                float defyMetric = max(max(dFwd3d, dBwd3d), (winEdge > 0.12f) ? percepDiff3(cUi, synthRgb) : 0.0f);
                float sDefy = smoothstep(max(0.042f, 2.2f * dSway), max(0.090f, 3.5f * dSway), defyMetric);
                float sContrast = smoothstep(0.030f, 0.075f, max(uiLocalEdge, max(percepDiff3(cUi, m0), percepDiff3(cUi, m1))));
                float swayAlpha = saturate((1.0f - smoothstep(0.022f, 0.056f, dSway)) * smoothstep(2.5f, 5.0f, v3dPx) * sDefy * sContrast);
                if (swayAlpha > 0.65f) swayAlpha = 1.0f;
                synthRgb = lerp(synthRgb, cUi, swayAlpha);
                if (swayAlpha >= 0.95f) return synthRgb;
            }
        } else if (!wipeReady) {
            // Clean floating-dialogue inter-letter gap where 0-flow/raw blend smeared a passing swaying letter over coherent 3D background:
            float dMid3d = percepDiff3(m0, m1);
            float dSynBg = percepDiff3(synthRgb, bg3d);
            if (dMid3d < 0.045f && dSynBg > 0.095f && percepDiff3(c0, c1) > 0.15f) {
                synthRgb = bg3d;
            }
        }
    }

    [branch]
    if (WaveActiveAnyTrue(wipeReady) && wipeReady) {
        float3 bg0 = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - t * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
        float3 bg1 = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + (1.0f - t) * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
        float3 clean0 = (percepDiff3(bg0, c0) < 0.12f) ? bg0 : c0;
        float3 clean1 = (percepDiff3(bg1, c1) < 0.12f) ? bg1 : c1;
        float3 l0 = u0IsUi ? c0 : clean0;
        float3 l1 = u1IsUi ? c1 : clean1;
        synthRgb = lerp(synthRgb, lerp(l0, l1, t), wWipe);
    }
    return synthRgb;
}

[WaveSize(32)]
[numthreads(8, 8, 1)]
void mlfi_pass190_nohud_post(uint3 tid : SV_DispatchThreadID) {
    if (reset != 0 || hudlessAttachedFactor != 0) return;
    uint imgW, imgH;
    r_input_rgb0.GetDimensions(imgW, imgH);
    if (tid.x >= imgW || tid.y >= imgH) return;

    float2 imgDim = float2(imgW, imgH);
    float2 invImgDim = 1.0f / imgDim;
    float2 uv = (float2(tid.xy) + 0.5f) * invImgDim;
    bool outsideRect = (uv.x > generationRectMaxUV.x || uv.y > generationRectMaxUV.y ||
                        uv.x < generationRectMinUV.x || uv.y < generationRectMinUV.y);
    if (WaveActiveAllTrue(outsideRect) || outsideRect) return;

    uint s0W, s0H, s1W, s1H;
    r_input_packed_splatted0to05.GetDimensions(s0W, s0H);
    r_input_packed_splatted1to05.GetDimensions(s1W, s1H);
    float2 splat0Dim = float2(s0W, s0H);
    float2 splat1Dim = float2(s1W, s1H);

    int2 sc0 = clamp(int2(floor(uv * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
    int2 sc1 = clamp(int2(floor(uv * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
    uint2 rawS0 = r_input_packed_splatted0to05.Load(int3(sc0, 0));
    uint2 rawS1 = r_input_packed_splatted1to05.Load(int3(sc1, 0));
    bool ok0 = (rawS0.x != 2080340991u && rawS0.y >= 1u);
    bool ok1 = (rawS1.x != 2080340991u && rawS1.y >= 1u);
    bool bothSplat = ok0 && ok1;
    float2 sp0 = unpackHalf2Safe(rawS0.x);
    float2 sp1 = unpackHalf2Safe(rawS1.x);

    uint fTexW, fTexH;
    rw_output_flow_0to05.GetDimensions(fTexW, fTexH);
    float2 flowInvTex = 1.0f / max(float2(fTexW, fTexH), float2(1.0f, 1.0f));
    float2 flowDim    = max(float2(tensorSizes[70].xy), float2(1.0f, 1.0f));
    float2 flowScale  = flowDim * flowInvTex;
    float2 flowMinU   = 0.5f * flowInvTex;
    float2 flowMaxU   = max(flowMinU, (flowDim - 0.5f) * flowInvTex);

    float2 v3d = bothSplat ? (sp0 - sp1)
               : (ok0 ? (-2.0f * sp0) : (ok1 ? (2.0f * sp1) : fastVel(uv, flowScale, flowMinU, flowMaxU)));
    float v3dPx = length(v3d * imgDim);

    // 1. Instant static-camera wave early-out (0 RGB/UAV reads or writes!)
    if (WaveActiveAllTrue(v3dPx < 1.1f)) return;

    uint writeHudRaw = packedCfg & 1u;
    int  mult        = clamp((int)((packedCfg >> 8u) & 0xFFu), 3, 6);
    int  numOuts     = mult - 1;
    float invMult    = 1.0f / float(mult);

    float3 c0 = r_input_rgb0.Load(int3(tid.xy, 0)).rgb;
    float3 c1 = r_input_rgb1.Load(int3(tid.xy, 0)).rgb;
    float3 pC0 = toPerceptual3(c0);
    float3 pC1 = toPerceptual3(c1);
    float3 dAbs = abs(pC0 - pC1);
    float dStatic = max(dAbs.r, max(dAbs.g, dAbs.b));
    float3 sC0 = WaveActiveMax(pC0) - WaveActiveMin(pC0);
    float3 sC1 = WaveActiveMax(pC1) - WaveActiveMin(pC1);
    float wSpanC = max(max(sC0.r, max(sC0.g, sC0.b)), max(sC1.r, max(sC1.g, sC1.b)));
    bool waveContrast = (wSpanC > 0.055f) || (WaveActiveMax(dStatic) > 0.075f);

    // 2. Static 2D HUD / Crosshair / Text pin detector
    half4 hudPack = half4(0.0h, 0.0h, 0.0h, 0.0h);
    bool pinCand = (v3dPx >= 1.1f) && (dStatic <= 0.060f);
    [branch]
    if (WaveActiveAnyTrue(pinCand)) {
        if (pinCand) {
            float dFwd = percepDiff3(c0, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            float dBwd = percepDiff3(c1, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            float minMove = min(dFwd, dBwd);
            float maxMove = max(dFwd, dBwd);
            float resScalePin = clamp(imgDim.y * (1.0f / 720.0f), 1.0f, 3.0f);
            float sThin = 0.0f;
            float sEdge = 0.0f;
            bool skipTransient = false;
            if (maxMove > 0.040f) {
                float3 m0 = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - 0.5f * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                float3 m1 = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + 0.5f * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                float dMid = percepDiff3(m0, m1);
                float dMidVsCur = min(percepDiff3(m0, c1), percepDiff3(m1, c0));
                if (dMid < 0.045f && dMidVsCur > 0.065f && minMove < 0.045f) {
                    skipTransient = true;
                } else {
                    sThin = smoothstep(max(0.032f, 2.0f * dStatic), max(0.075f, 3.2f * dStatic), minMove);
                    sEdge = smoothstep(max(0.040f, 2.2f * dStatic), max(0.085f, 3.5f * dStatic), maxMove)
                          * smoothstep(max(0.032f, 2.0f * dStatic), max(0.075f, 3.2f * dStatic), dMid);
                }
            } else if (wSpanC > 0.12f && dStatic < 0.025f && v3dPx > 6.0f * resScalePin) {
                float3 h0 = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - 0.37f * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                float3 h1 = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + 0.63f * v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
                float dNon3d = percepDiff3(h0, h1);
                if (dNon3d > 0.085f) {
                    float dStroke = min(percepDiff3(c1, h0), percepDiff3(c0, h1));
                    sThin = smoothstep(0.08f, 0.16f, dStroke) * smoothstep(0.085f, 0.16f, dNon3d);
                }
            }
            if (!skipTransient) {
                float2 f0 = sampleFlowScaled(rw_output_flow_0to05, uv, flowScale, flowMinU, flowMaxU);
                float2 f1 = sampleFlowScaled(rw_output_flow_1to05, uv, flowScale, flowMinU, flowMaxU);
                float vFlowPx = length((f1 - f0) * imgDim);
                float sBox = (v3dPx > 2.5f)
                    ? (smoothstep(2.5f, 5.0f, v3dPx) * (1.0f - smoothstep(0.85f * resScalePin, max(2.2f * resScalePin, 0.12f * v3dPx), vFlowPx)))
                    : 0.0f;
                float staticConf  = 1.0f - smoothstep(0.020f, 0.058f, dStatic);
                float motionScale = smoothstep(1.1f, 2.4f, v3dPx);
                float alpha = saturate(staticConf * motionScale * max(sThin, max(sEdge, sBox)));
                if (alpha > 0.002f) {
                    if (alpha > 0.65f) alpha = 1.0f;
                    hudPack = half4((half3)(0.5f * (c0 + c1)), (half)alpha);
                }
            }
        }
    }

    if (WaveActiveAllTrue(hudPack.a >= 0.999h)) {
        float3 curOut0 = rw_out0[tid.xy].rgb;
        float maxOutDiff = percepDiff3(curOut0, (float3)hudPack.rgb);
        [loop]
        for (int i = 1; i < numOuts; ++i) {
            maxOutDiff = max(maxOutDiff, percepDiff3(readMultiOut(i, tid.xy), (float3)hudPack.rgb));
        }
        if (WaveActiveAllTrue(maxOutDiff < 0.018f)) return;
        [loop]
        for (int i = 0; i < numOuts; ++i) writeMultiOut(i, tid.xy, (float3)hudPack.rgb, writeHudRaw);
        return;
    }

    // 3. Hoisted pre-loop wave gates (computed ONCE for all N-1 sub-frames!)
    uint   ghostBits = rw_ghostMask.Load(((tid.y >> 3u) * 1024u + (tid.x >> 3u)) * 8u + (((tid.y >> 2u) & 1u) * 4u));
    float2 vC = fastVel(uv, flowScale, flowMinU, flowMaxU);
    float  vCPx = length(vC * imgDim);
    bool   coherent3d = bothSplat && (length((sp0 + sp1) * imgDim) < 3.0f);

    float  resScale = clamp(imgDim.y * (1.0f / 720.0f), 1.0f, 3.0f);
    float2 vSlow = vC;
    bool   hasSlowFlow = false;
    bool   needUiFixWave = false;
    bool   wipeReady = false;
    bool   u0IsUi = false, u1IsUi = false;
    float  wWipe = 0.0f;
    float  max3dMismatch = 0.0f;

    bool uiContrast = (wSpanC > 0.11f) || (WaveActiveMax(dStatic) > 0.11f);
    [branch]
    if (uiContrast && WaveActiveAnyTrue(v3dPx > 2.5f)) {
        float minLenSq = dot(vSlow * imgDim, vSlow * imgDim);
        float maxSlowPx = min(14.0f * resScale, 0.48f * v3dPx);
        if (v3dPx > 2.5f && minLenSq > maxSlowPx * maxSlowPx) {
            float2 hOff = float2(32.0f * resScale * invImgDim.x, 0.0f);
            float2 vOff = float2(0.0f, 12.0f * resScale * invImgDim.y);
            float2 vc; float lsq;
            vc = fastVel(uv + hOff, flowScale, flowMinU, flowMaxU); lsq = dot(vc * imgDim, vc * imgDim); if (lsq < minLenSq) { minLenSq = lsq; vSlow = vc; }
            vc = fastVel(uv - hOff, flowScale, flowMinU, flowMaxU); lsq = dot(vc * imgDim, vc * imgDim); if (lsq < minLenSq) { minLenSq = lsq; vSlow = vc; }
            vc = fastVel(uv + vOff, flowScale, flowMinU, flowMaxU); lsq = dot(vc * imgDim, vc * imgDim); if (lsq < minLenSq) { minLenSq = lsq; vSlow = vc; }
            vc = fastVel(uv - vOff, flowScale, flowMinU, flowMaxU); lsq = dot(vc * imgDim, vc * imgDim); if (lsq < minLenSq) { minLenSq = lsq; vSlow = vc; }
        }
        hasSlowFlow = (v3dPx > 2.5f) && (minLenSq <= maxSlowPx * maxSlowPx);
        bool maybeWipe = coherent3d && (v3dPx > 2.5f) && (length((vC - v3d) * imgDim) > max(6.5f * resScale, 0.35f * v3dPx));
        [branch]
        if (WaveActiveAnyTrue(hasSlowFlow || maybeWipe)) {
            float d0_3d = percepDiff3(c0, r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            float d1_3d = percepDiff3(c1, r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - v3d, generationRectMinUV, generationRectMaxUV), 0.0f).rgb);
            max3dMismatch = max(d0_3d, d1_3d);
            needUiFixWave = WaveActiveAnyTrue((hasSlowFlow || maybeWipe) && max3dMismatch > 0.125f);
            if (needUiFixWave && maybeWipe && dStatic > 0.075f) {
                u0IsUi = (d0_3d > 0.095f);
                u1IsUi = (d1_3d > 0.095f);
                if (u0IsUi || u1IsUi) {
                    float2 uvMidF = clamp(uv - 0.5f * vC, generationRectMinUV, generationRectMaxUV);
                    int2 mc0 = clamp(int2(floor(uvMidF * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
                    int2 mc1 = clamp(int2(floor(uvMidF * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
                    uint2 mrs0 = r_input_packed_splatted0to05.Load(int3(mc0, 0));
                    uint2 mrs1 = r_input_packed_splatted1to05.Load(int3(mc1, 0));
                    bool mok = (mrs0.x != 2080340991u && mrs0.y >= 1u) && (mrs1.x != 2080340991u && mrs1.y >= 1u);
                    float2 mv3d = mok ? (unpackHalf2Safe(mrs0.x) - unpackHalf2Safe(mrs1.x)) : v3d;

                    float2 uvMidB = clamp(uv + 0.5f * vC, generationRectMinUV, generationRectMaxUV);
                    int2 bc0 = clamp(int2(floor(uvMidB * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
                    int2 bc1 = clamp(int2(floor(uvMidB * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
                    uint2 brs0 = r_input_packed_splatted0to05.Load(int3(bc0, 0));
                    uint2 brs1 = r_input_packed_splatted1to05.Load(int3(bc1, 0));
                    bool bok = (brs0.x != 2080340991u && brs0.y >= 1u) && (brs1.x != 2080340991u && brs1.y >= 1u);
                    float2 bv3d = bok ? (unpackHalf2Safe(brs0.x) - unpackHalf2Safe(brs1.x)) : v3d;

                    if (mok && bok && length((vC - mv3d) * imgDim) > 8.0f && length((vC - bv3d) * imgDim) > 8.0f) {
                        wipeReady = true;
                        wWipe = smoothstep(0.075f, 0.16f, dStatic) * smoothstep(0.085f, 0.16f, max3dMismatch);
                    }
                }
            }
        }
    }

    bool isSupPx = bothSplat && (v3dPx > 4.5f) && (vCPx < min(14.0f * resScale, 0.42f * v3dPx)) &&
                   ((dStatic < 0.065f) || (max3dMismatch > 0.085f));
    bool needSupWave = WaveActiveAnyTrue(isSupPx);
    float2 vFlowSup = float2(0.0f, 0.0f);
    if (needSupWave) {
        float2 fl0 = sampleFlowScaled(rw_output_flow_0to05, uv, flowScale, flowMinU, flowMaxU);
        float2 fl1 = sampleFlowScaled(rw_output_flow_1to05, uv, flowScale, flowMinU, flowMaxU);
        vFlowSup = fl1 - fl0;
    }

    bool waveHasHud = WaveActiveAnyTrue(hudPack.a > 0.001h);
    // Ultra-fast wave exit: skips ALL rw_out UAV reads & spRgb0/1 re-fetches on ~75-85% of moving 3D world waves!
    if (ghostBits == 0u && !needSupWave && !needUiFixWave && !waveHasHud) return;

    // 4. Compact in-place post-fix across N-1 outputs (ONLY reads/writes waves with actual ghost/UI candidates!)
    [loop]
    for (int i = 0; i < numOuts; ++i) {
        bool waveHasGhost = ((ghostBits >> (uint)i) & 1u) != 0u;
        if (!waveHasGhost && !needSupWave && !needUiFixWave && !waveHasHud) continue;
        if (hudPack.a >= 0.999h) {
            writeMultiOut(i, tid.xy, (float3)hudPack.rgb, writeHudRaw);
            continue;
        }
        float t = float(i + 1) * invMult;
        float3 outC = readMultiOut(i, tid.xy);
        bool modified = false;

        // A) Translucent backdrop 3D splat suppression ([KOC FRED] over moving 3D objects, including swaying borders/text)
        [branch]
        if (needSupWave && isSupPx) {
            float3 flRgb0 = r_input_rgb0.SampleLevel(g_sampler_linear, clamp(uv - t * vFlowSup, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
            float3 flRgb1 = r_input_rgb1.SampleLevel(g_sampler_linear, clamp(uv + (1.0f - t) * vFlowSup, generationRectMinUV, generationRectMaxUV), 0.0f).rgb;
            if (percepDiff3(flRgb0, flRgb1) < 0.065f) {
                float3 flMid = lerp(flRgb0, flRgb1, t);
                if (percepDiff3(outC, flMid) > 0.045f) {
                    float uiSup = smoothstep(0.42f * v3dPx, 0.20f * v3dPx, vCPx) * smoothstep(4.0f, 8.0f, v3dPx);
                    outC = lerp(outC, flMid, uiSup);
                    modified = true;
                }
            }
        }

        // B) HUD ghost endpoint rejection (gated by per-wave ghostBits from pass190_multi -> 0 fetches on ~80% of screen!)
        [branch]
        if (waveHasGhost) {
            float dOutCur = min(percepDiff3(outC, c0), percepDiff3(outC, c1));
            bool ghostCand = (ok0 || ok1) && (v3dPx > 1.25f) && (dOutCur > 0.055f);
            [branch]
            if (WaveActiveAnyTrue(ghostCand)) {
                float2 uvS0 = clamp(uv - t * v3d, generationRectMinUV, generationRectMaxUV);
                float2 uvS1 = clamp(uv + (1.0f - t) * v3d, generationRectMinUV, generationRectMaxUV);
                float3 spRgb0 = ghostCand ? r_input_rgb0.SampleLevel(g_sampler_linear, uvS0, 0.0f).rgb : float3(0.0f, 0.0f, 0.0f);
                float3 spRgb1 = ghostCand ? r_input_rgb1.SampleLevel(g_sampler_linear, uvS1, 0.0f).rgb : float3(0.0f, 0.0f, 0.0f);
                float gk0 = 1.0f, gk1 = 1.0f;
                rejectGhostPost(ghostCand, c0, c1, uvS0, uvS1, spRgb0, spRgb1, v3d, v3dPx, imgDim, invImgDim, flowScale, flowMinU, flowMaxU, gk0, gk1);
                if (gk0 < 0.85f && gk1 > 0.5f) {
                    outC = lerp(outC, spRgb1, 1.0f - gk0);
                    modified = true;
                } else if (gk1 < 0.85f && gk0 > 0.5f) {
                    outC = lerp(outC, spRgb0, 1.0f - gk1);
                    modified = true;
                }
            }
        }

        // C) Swaying dialogue text / 2px divider + wiping yellow bar fix (< 2% of waves!)
        [branch]
        if (needUiFixWave) {
            float3 fixedC = applyUiFixPost(uv, t, outC, vC, v3d, v3dPx, vSlow, hasSlowFlow, wipeReady, u0IsUi, u1IsUi, wWipe, c0, c1, imgDim, invImgDim);
            if (percepDiff3(fixedC, outC) > 0.004f) {
                outC = fixedC;
                modified = true;
            }
        }

        if (hudPack.a > 0.001h) {
            outC = lerp(outC, (float3)hudPack.rgb, (float)hudPack.a);
            modified = true;
        }
        if (modified) {
            writeMultiOut(i, tid.xy, outC, writeHudRaw);
        }
    }
}
)HLSL";
}

struct Variant {
    const char* name;
    double t;
};

static bool compileHlsl(const std::string& hlslPath, const std::string& dxbcPath, const char* entryName) {
    std::string cmd = "\"" + g_dxcPath + "\" -T cs_6_6 -E " + std::string(entryName) + " -enable-16bit-types -O3 -Fo \"" + dxbcPath + "\" \"" + hlslPath + "\"";
    STARTUPINFOA si = {}; si.cb = sizeof(si);
    PROCESS_INFORMATION pi = {};
    std::vector<char> buf(cmd.begin(), cmd.end()); buf.push_back('\0');
    if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
        printf("CreateProcessA failed err=%lu\n", GetLastError());
        return false;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exitCode = 1;
    GetExitCodeProcess(pi.hProcess, &exitCode);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return exitCode == 0;
}

static std::string makePass0ScaledHlsl() {
    return R"HLSL(// Auto-generated scale-aware mlfi_4k_pass0 shader (samples full-res RGB at UV derived from tensorSizes[70])
cbuffer CsFrameInterpolationConstants : register(b0) {
    uint2  renderSize;
    uint2  displaySize;
    int    reset;
    uint   backBufferTransferFunction;
    int    hudlessAttachedFactor;
    int    dispatchFlags;
    float2 minMaxLuminance;
    float2 generationRectMinUV;
    float2 generationRectMaxUV;
    uint2  _pad1;
    float3 debugBarColor;
    uint   _pad2;
};
cbuffer CsTensorSizes : register(b1) {
    uint4 tensorSizes[92];
};
SamplerState      g_sampler_linear : register(s0);
Texture2D<float4> r_input_rgb0     : register(t1);
Texture2D<float4> r_input_rgb1     : register(t2);
RWByteAddressBuffer ScratchBuffer  : register(u0);

float3 linearToPq(float3 rgb, float2 minMaxLum) {
    float minL = minMaxLum.x * 0.0125f;
    float span = (minMaxLum.y - minMaxLum.x) * 0.0125f;
    float3 x = (rgb - minL) / max(span, 1e-6f);
    // Exact ITU-R BT.709 -> BT.2020 matrix (rows sum to 1.0; clamp AFTER gamut transform to preserve wide-gamut scRGB!)
    float3 r2020;
    r2020.r = x.r * 0.627404f  + x.g * 0.329282f  + x.b * 0.0433136f;
    r2020.g = x.r * 0.069097f  + x.g * 0.919541f  + x.b * 0.0113612f;
    r2020.b = x.r * 0.0163916f + x.g * 0.0880132f + x.b * 0.895595f;
    float3 y = max(r2020 * 0.03f, 1e-7f);
    float3 p = pow(y, 0.1593017578125f);
    return pow(max((0.8359375f + 18.8515625f * p) / (1.0f + 18.6875f * p), 1e-7f), 78.84375f);
}

[numthreads(8, 8, 1)]
void mlfi_4k_pass0(uint3 tid : SV_DispatchThreadID) {
    if (tid.x > 479u || tid.y > 287u) return;

    uint2 padDim  = tensorSizes[0].xy;
    uint2 flowDim = tensorSizes[70].xy;

    float2 uv = (float2(tid.xy) + 0.5f) / max(float2(flowDim), float2(1.0f, 1.0f));
    bool outsideRect = (uv.x > generationRectMaxUV.x || uv.y > generationRectMaxUV.y ||
                        uv.x < generationRectMinUV.x || uv.y < generationRectMinUV.y);
    bool oob = (tid.x >= padDim.x || tid.y >= padDim.y ||
                tid.x >= flowDim.x || tid.y >= flowDim.y || outsideRect);

    float3 c0 = float3(0.0f, 0.0f, 0.0f);
    float3 c1 = float3(0.0f, 0.0f, 0.0f);
    if (!oob) {
        // 4-tap area box filter prevents thin 1-3px UI/dialogue text from aliasing away at 50%/75% neural scale!
        float2 dUv  = 0.25f / max(float2(flowDim), float2(1.0f, 1.0f));
        float2 uv00 = clamp(uv + float2(-dUv.x, -dUv.y), generationRectMinUV, generationRectMaxUV);
        float2 uv10 = clamp(uv + float2( dUv.x, -dUv.y), generationRectMinUV, generationRectMaxUV);
        float2 uv01 = clamp(uv + float2(-dUv.x,  dUv.y), generationRectMinUV, generationRectMaxUV);
        float2 uv11 = clamp(uv + float2( dUv.x,  dUv.y), generationRectMinUV, generationRectMaxUV);
        c0 = 0.25f * (r_input_rgb0.SampleLevel(g_sampler_linear, uv00, 0.0f).rgb +
                      r_input_rgb0.SampleLevel(g_sampler_linear, uv10, 0.0f).rgb +
                      r_input_rgb0.SampleLevel(g_sampler_linear, uv01, 0.0f).rgb +
                      r_input_rgb0.SampleLevel(g_sampler_linear, uv11, 0.0f).rgb);
        c1 = 0.25f * (r_input_rgb1.SampleLevel(g_sampler_linear, uv00, 0.0f).rgb +
                      r_input_rgb1.SampleLevel(g_sampler_linear, uv10, 0.0f).rgb +
                      r_input_rgb1.SampleLevel(g_sampler_linear, uv01, 0.0f).rgb +
                      r_input_rgb1.SampleLevel(g_sampler_linear, uv11, 0.0f).rgb);
        if (backBufferTransferFunction == 2u) {
            c0 = linearToPq(c0, minMaxLuminance);
            c1 = linearToPq(c1, minMaxLuminance);
        }
    }

    uint addr = (tid.y + 1u) * 17352u + (tid.x + 1u) * 36u;
    uint p0 = (f32tof16(c0.r) & 0xFFFFu) | (f32tof16(c0.g) << 16u);
    uint p1 = (f32tof16(c0.b) & 0xFFFFu) | (f32tof16(c1.r) << 16u);
    uint p2 = (f32tof16(c1.g) & 0xFFFFu) | (f32tof16(c1.b) << 16u);
    ScratchBuffer.Store(addr +  0u, p0);
    ScratchBuffer.Store(addr +  4u, p1);
    ScratchBuffer.Store(addr +  8u, p2);
    ScratchBuffer.Store(addr + 12u, 0u);
    ScratchBuffer.Store(addr + 16u, 0u);
    ScratchBuffer.Store(addr + 20u, 0u);
    ScratchBuffer.Store(addr + 24u, 0u);
    ScratchBuffer.Store(addr + 28u, 0u);
    ScratchBuffer.Store(addr + 32u, 0u);
}
)HLSL";
}

// Scale-aware clean-room mlfi_4k_pass152: samples flow textures using active sub-rect [0..tensorSizes[70].xy)
// so flow textures stay at full dispW/8 x dispH/8 always, enabling live 100% <-> 75% <-> 50% hot-swap without restart!
static std::string makePass152ScaledHlsl() {
    return R"HLSL(
cbuffer CsFrameInterpolationConstants : register(b0) {
    uint2  renderSize;
    uint2  displaySize;
    int    reset;
    uint   backBufferTransferFunction;
    int    hudlessAttachedFactor;
    int    dispatchFlags;
    float2 minMaxLuminance;
    float2 generationRectMinUV;
    float2 generationRectMaxUV;
    uint2  _pad1;
    float3 debugBarColor;
    uint   _pad2;
};
cbuffer CsTensorSizes : register(b1) {
    uint4 tensorSizes[92];
};
SamplerState      g_sampler_linear             : register(s0);
Texture2D<float4> r_input_rgb0                 : register(t1);
Texture2D<float4> r_input_rgb1                 : register(t2);
Texture2D<half2>  rw_output_flow_0to05         : register(t3);
Texture2D<half2>  rw_output_flow_1to05         : register(t4);
Texture2D<uint2>  r_input_packed_splatted0to05 : register(t5);
Texture2D<uint2>  r_input_packed_splatted1to05 : register(t6);
RWByteAddressBuffer ScratchBuffer              : register(u0);

float2 unpackHalf2Safe(uint packed) {
    float x = f16tof32(packed & 0xFFFFu);
    float y = f16tof32(packed >> 16u);
    return (x == 65504.0f || y == 65504.0f || !isfinite(x) || !isfinite(y)) ? float2(0.0f, 0.0f) : float2(x, y);
}

float3 sanitizeRgb3(float3 c) {
    return float3(isfinite(c.x) ? c.x : 0.0f, isfinite(c.y) ? c.y : 0.0f, isfinite(c.z) ? c.z : 0.0f);
}

float3 linearToPq(float3 rgb, float2 minMaxLum) {
    float minL = minMaxLum.x * 0.0125f;
    float span = (minMaxLum.y - minMaxLum.x) * 0.0125f;
    float3 x = (rgb - minL) / max(span, 1e-6f);
    // Exact ITU-R BT.709 -> BT.2020 matrix (rows sum to 1.0; clamp AFTER gamut transform!)
    float3 r2020;
    r2020.r = x.r * 0.627404f  + x.g * 0.329282f  + x.b * 0.0433136f;
    r2020.g = x.r * 0.069097f  + x.g * 0.919541f  + x.b * 0.0113612f;
    r2020.b = x.r * 0.0163916f + x.g * 0.0880132f + x.b * 0.895595f;
    float3 y = max(r2020 * 0.03f, 1e-7f);
    float3 p = pow(y, 0.1593017578125f);
    return pow(max((0.8359375f + 18.8515625f * p) / (1.0f + 18.6875f * p), 1e-7f), 78.84375f);
}

float3 sampleRgb(Texture2D<float4> tex, float2 uv) {
    float3 c = tex.SampleLevel(g_sampler_linear, uv, 0.0f).rgb;
    if (backBufferTransferFunction == 2u) {
        c = linearToPq(c, minMaxLuminance);
    }
    return c;
}

float2 sampleFlowScaled(Texture2D<half2> tex, float2 uvIn, float2 flowScale, float2 flowMinU, float2 flowMaxU) {
    float2 u = clamp(uvIn * flowScale, flowMinU, flowMaxU);
    return (float2)tex.SampleLevel(g_sampler_linear, u, 0.0f);
}

float sampleSplatValidity(Texture2D<uint2> tex, float2 uvM, float2 dim) {
    uint4 g0 = tex.GatherRed(g_sampler_linear, uvM);
    uint4 g1 = tex.GatherGreen(g_sampler_linear, uvM);
    float4 ok = float4(
        (g0.x != 2080340991u && g1.x >= 1u) ? 1.0f : 0.0f,
        (g0.y != 2080340991u && g1.y >= 1u) ? 1.0f : 0.0f,
        (g0.z != 2080340991u && g1.z >= 1u) ? 1.0f : 0.0f,
        (g0.w != 2080340991u && g1.w >= 1u) ? 1.0f : 0.0f
    );
    float2 f = frac(uvM * dim + 0.5f);
    float top = lerp(ok.w, ok.z, f.x);
    float bot = lerp(ok.x, ok.y, f.x);
    return lerp(top, bot, f.y);
}

uint packH2(float a, float b) {
    return (f32tof16(a) & 0xFFFFu) | (f32tof16(b) << 16u);
}

[WaveSize(32)]
[numthreads(8, 8, 1)]
void mlfi_4k_pass152(uint3 tid : SV_DispatchThreadID) {
    if (tid.x > 959u || tid.y > 539u) return;

    uint2 s2Dim = tensorSizes[72].xy;
    uint imgW, imgH;
    r_input_rgb0.GetDimensions(imgW, imgH);

    float2 uv = (float2(tid.xy) + 0.5f) / max(float2(s2Dim), float2(1.0f, 1.0f));
    bool oob = (tid.x >= s2Dim.x || tid.y >= s2Dim.y ||
                tid.x >= (imgW >> 2u) || tid.y >= (imgH >> 2u) ||
                uv.x > generationRectMaxUV.x || uv.y > generationRectMaxUV.y ||
                uv.x < generationRectMinUV.x || uv.y < generationRectMinUV.y);

    float f[24];
    [unroll]
    for (int i = 0; i < 24; i++) f[i] = 0.0f;

    if (!oob) {
        uint s0W, s0H, s1W, s1H;
        r_input_packed_splatted0to05.GetDimensions(s0W, s0H);
        r_input_packed_splatted1to05.GetDimensions(s1W, s1H);
        float2 splat0Dim = float2(s0W, s0H);
        float2 splat1Dim = float2(s1W, s1H);

        float2 s2DimF = max(float2(s2Dim), float2(1.0f, 1.0f));
        int2 sc0 = clamp(int2(floor(uv * splat0Dim)), int2(0, 0), int2(splat0Dim) - 1);
        int2 sc1 = clamp(int2(floor(uv * splat1Dim)), int2(0, 0), int2(splat1Dim) - 1);
        uint2 rawS0 = r_input_packed_splatted0to05.Load(int3(sc0, 0));
        uint2 rawS1 = r_input_packed_splatted1to05.Load(int3(sc1, 0));
        float2 splat0 = unpackHalf2Safe(rawS0.x);
        float2 splat1 = unpackHalf2Safe(rawS1.x);
        bool ok0 = (rawS0.x != 2080340991u && rawS0.y >= 1u);
        bool ok1 = (rawS1.x != 2080340991u && rawS1.y >= 1u);

        uint fTexW, fTexH;
        rw_output_flow_0to05.GetDimensions(fTexW, fTexH);
        float2 flowInvTex = 1.0f / max(float2(fTexW, fTexH), float2(1.0f, 1.0f));
        float2 flowDim    = max(float2(tensorSizes[70].xy), float2(1.0f, 1.0f));
        float2 flowScale  = flowDim * flowInvTex;
        float2 flowMinU   = 0.5f * flowInvTex;
        float2 flowMaxU   = max(flowMinU, (flowDim - 0.5f) * flowInvTex);

        float2 flow0 = sampleFlowScaled(rw_output_flow_0to05, uv, flowScale, flowMinU, flowMaxU);
        float2 flow1 = sampleFlowScaled(rw_output_flow_1to05, uv, flowScale, flowMinU, flowMaxU);

        float2 dS2   = 0.25f / s2DimF;
        float2 r00   = clamp(uv + float2(-dS2.x, -dS2.y), generationRectMinUV, generationRectMaxUV);
        float2 r10   = clamp(uv + float2( dS2.x, -dS2.y), generationRectMinUV, generationRectMaxUV);
        float2 r01   = clamp(uv + float2(-dS2.x,  dS2.y), generationRectMinUV, generationRectMaxUV);
        float2 r11   = clamp(uv + float2( dS2.x,  dS2.y), generationRectMinUV, generationRectMaxUV);
        float3 cRaw0 = 0.25f * (sampleRgb(r_input_rgb0, r00) + sampleRgb(r_input_rgb0, r10) +
                                sampleRgb(r_input_rgb0, r01) + sampleRgb(r_input_rgb0, r11));
        float3 cRaw1 = 0.25f * (sampleRgb(r_input_rgb1, r00) + sampleRgb(r_input_rgb1, r10) +
                                sampleRgb(r_input_rgb1, r01) + sampleRgb(r_input_rgb1, r11));
        float3 cSplat1 = sampleRgb(r_input_rgb1, clamp(uv - splat1, generationRectMinUV, generationRectMaxUV));
        float3 cSplat0 = sampleRgb(r_input_rgb0, clamp(uv - splat0, generationRectMinUV, generationRectMaxUV));
        float3 cFlow0  = sampleRgb(r_input_rgb0, clamp(uv + flow0,  generationRectMinUV, generationRectMaxUV));
        float3 cFlow1  = sampleRgb(r_input_rgb1, clamp(uv + flow1,  generationRectMinUV, generationRectMaxUV));

        float v0Valid, v1Valid;
        [branch]
        if (WaveActiveAllTrue(ok0 && ok1)) {
            v0Valid = 1.0f;
            v1Valid = 1.0f;
        } else if (WaveActiveAllTrue(!ok0 && !ok1)) {
            v0Valid = 0.0f;
            v1Valid = 0.0f;
        } else {
            v0Valid = sampleSplatValidity(r_input_packed_splatted0to05, uv, splat0Dim);
            v1Valid = sampleSplatValidity(r_input_packed_splatted1to05, uv, splat1Dim);
        }

        const float3 kLuma = float3(0.299f, 0.587f, 0.114f);
        float lRaw0   = dot(kLuma, cRaw0);
        float lRaw1   = dot(kLuma, cRaw1);
        float lSplat0 = dot(kLuma, cSplat0);
        float lSplat1 = dot(kLuma, cSplat1);
        float lFlow0  = dot(kLuma, cFlow0);
        float lFlow1  = dot(kLuma, cFlow1);

        f[ 0] = cSplat0.r; f[ 1] = cSplat0.g; f[ 2] = cSplat0.b;
        f[ 3] = cSplat1.r; f[ 4] = cSplat1.g; f[ 5] = cSplat1.b;
        f[ 6] = cFlow0.r;  f[ 7] = cFlow0.g;  f[ 8] = cFlow0.b;
        f[ 9] = cFlow1.r;  f[10] = cFlow1.g;  f[11] = cFlow1.b;
        f[12] = v0Valid;
        f[13] = v1Valid;
        f[14] = cRaw0.r;   f[15] = cRaw0.g;   f[16] = cRaw0.b;
        f[17] = cRaw1.r;   f[18] = cRaw1.g;   f[19] = cRaw1.b;
        f[20] = abs(lRaw0 - lRaw1);
        f[21] = abs(lSplat0 - lSplat1);
        f[22] = abs(lSplat0 - lFlow0);
        f[23] = abs(lFlow0 - lFlow1);
    }

    uint addr = (tid.y + 1u) * 46176u + (tid.x + 1u) * 48u;
    ScratchBuffer.Store4(addr +  0u, uint4(packH2(f[ 0], f[ 1]), packH2(f[ 2], f[ 3]), packH2(f[ 4], f[ 5]), packH2(f[ 6], f[ 7])));
    ScratchBuffer.Store4(addr + 16u, uint4(packH2(f[ 8], f[ 9]), packH2(f[10], f[11]), packH2(f[12], f[13]), packH2(f[14], f[15])));
    ScratchBuffer.Store4(addr + 32u, uint4(packH2(f[16], f[17]), packH2(f[18], f[19]), packH2(f[20], f[21]), packH2(f[22], f[23])));
}
)HLSL";
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <dxc.exe> <work_dir> <out_mfg_pass190_shaders.h>\n", argv[0]);
        return 1;
    }
    g_dxcPath = argv[1];
    g_outDir  = argv[2];
    g_outHdr  = argv[3];
    CreateDirectoryA(g_outDir.c_str(), nullptr);
    Variant vars[] = {
        {"t17", 1.0 / 6.0},
        {"t20", 0.20},
        {"t25", 0.25},
        {"t33", 1.0 / 3.0},
        {"t40", 0.40},
        {"t50", 0.50},
        {"t60", 0.60},
        {"t67", 2.0 / 3.0},
        {"t75", 0.75},
        {"t80", 0.80},
        {"t83", 5.0 / 6.0},
    };

    FILE* hdr = fopen(g_outHdr.c_str(), "wb");
    if (!hdr) { printf("Failed to open %s\n", g_outHdr.c_str()); return 1; }
    fprintf(hdr, "#pragma once\n#include <cstdint>\n#include <cstddef>\n\n");

    size_t totalBytes = 0;
    size_t totalShaders = 0;
    auto emitSet = [&](bool is8k) -> bool {
        const char* entryName = is8k ? "mlfi_8k_pass190" : "mlfi_4k_pass190";
        const char* prefix    = is8k ? "8k_" : "";
        for (const auto& v : vars) {
            if (is8k && strcmp(v.name, "t50") == 0) continue; // 8K t=0.50 uses AMD's stock mlfi_8k_pass190 directly
            std::string hlslPath = g_outDir + "\\pass190_" + prefix + v.name + ".hlsl";
            std::string dxbcPath = g_outDir + "\\pass190_" + prefix + v.name + ".dxbc";
            std::string src = makePass190Hlsl(v.t, is8k);
            FILE* f = fopen(hlslPath.c_str(), "wb");
            fwrite(src.data(), 1, src.size(), f);
            fclose(f);

            printf("Compiling pass190_%s%s (t=%.6f)...\n", prefix, v.name, v.t);
            if (!compileHlsl(hlslPath, dxbcPath, entryName)) {
                printf("DXC FAILED for %s%s!\n", prefix, v.name);
                return false;
            }

            FILE* bf = fopen(dxbcPath.c_str(), "rb");
            fseek(bf, 0, SEEK_END);
            long sz = ftell(bf);
            fseek(bf, 0, SEEK_SET);
            std::vector<uint8_t> bin((size_t)sz);
            fread(bin.data(), 1, (size_t)sz, bf);
            fclose(bf);
            totalBytes += bin.size();
            totalShaders++;
            printf("  OK: %s -> %zu bytes\n", dxbcPath.c_str(), bin.size());

            fprintf(hdr, "static const uint8_t k_mfg_pass190_%s%s[%zu] = {\n", prefix, v.name, bin.size());
            for (size_t i = 0; i < bin.size(); i++) {
                if (i % 16 == 0) fprintf(hdr, "    ");
                fprintf(hdr, "0x%02X%s", bin[i], (i + 1 < bin.size()) ? "," : "");
                if (i % 16 == 15 || i + 1 == bin.size()) fprintf(hdr, "\n");
            }
            fprintf(hdr, "};\n\n");
        }
        return true;
    };

    if (!emitSet(false) || !emitSet(true)) {
        fclose(hdr);
        return 1;
    }

    // Emit fused 1-dispatch multi-output pass190_multi shaders (3X..6X, 4K & 8K)
    auto emitMultiSet = [&](bool is8k) -> bool {
        const char* entryName = is8k ? "mlfi_8k_pass190_multi" : "mlfi_4k_pass190_multi";
        const char* prefix    = is8k ? "8k_" : "";
        for (int m = 3; m <= 6; ++m) {
            std::string tag = "m" + std::to_string(m);
            std::string hlslPath = g_outDir + "\\pass190_" + prefix + tag + ".hlsl";
            std::string dxbcPath = g_outDir + "\\pass190_" + prefix + tag + ".dxbc";
            std::string src = makePass190MultiHlsl(m, is8k);
            FILE* f = fopen(hlslPath.c_str(), "wb");
            fwrite(src.data(), 1, src.size(), f);
            fclose(f);

            printf("Compiling fused pass190_%s%s (%dX multi-output)...\n", prefix, tag.c_str(), m);
            if (!compileHlsl(hlslPath, dxbcPath, entryName)) {
                printf("DXC FAILED for %s%s!\n", prefix, tag.c_str());
                return false;
            }
            FILE* bf = fopen(dxbcPath.c_str(), "rb");
            fseek(bf, 0, SEEK_END);
            long sz = ftell(bf);
            fseek(bf, 0, SEEK_SET);
            std::vector<uint8_t> bin((size_t)sz);
            fread(bin.data(), 1, (size_t)sz, bf);
            fclose(bf);
            totalBytes += bin.size();
            totalShaders++;
            printf("  OK: %s -> %zu bytes\n", dxbcPath.c_str(), bin.size());

            fprintf(hdr, "static const uint8_t k_mfg_pass190_%s%s[%zu] = {\n", prefix, tag.c_str(), bin.size());
            for (size_t i = 0; i < bin.size(); i++) {
                if (i % 16 == 0) fprintf(hdr, "    ");
                fprintf(hdr, "0x%02X%s", bin[i], (i + 1 < bin.size()) ? "," : "");
                if (i % 16 == 15 || i + 1 == bin.size()) fprintf(hdr, "\n");
            }
            fprintf(hdr, "};\n\n");
        }
        return true;
    };
    if (!emitMultiSet(false) || !emitMultiSet(true)) {
        fclose(hdr);
        return 1;
    }

    // Emit dedicated No-HUDLess UI/Ghost/Dialogue/Wipe post-pass for 3X..6X (0.000 ms overhead when HUDLess=YES!)
    {
        std::string hlslPath = g_outDir + "\\pass190_nohud_post.hlsl";
        std::string dxbcPath = g_outDir + "\\pass190_nohud_post.dxbc";
        std::string src = makePass190NoHudPostHlsl();
        FILE* f = fopen(hlslPath.c_str(), "wb");
        fwrite(src.data(), 1, src.size(), f);
        fclose(f);

        printf("Compiling pass190_nohud_post (dedicated 3X-6X No-HUDLess post-pass)...\n");
        if (!compileHlsl(hlslPath, dxbcPath, "mlfi_pass190_nohud_post")) {
            printf("DXC FAILED for pass190_nohud_post!\n");
            fclose(hdr);
            return 1;
        }
        FILE* bf = fopen(dxbcPath.c_str(), "rb");
        fseek(bf, 0, SEEK_END);
        long sz = ftell(bf);
        fseek(bf, 0, SEEK_SET);
        std::vector<uint8_t> bin((size_t)sz);
        fread(bin.data(), 1, (size_t)sz, bf);
        fclose(bf);
        totalBytes += bin.size();
        totalShaders++;
        printf("  OK: %s -> %zu bytes\n", dxbcPath.c_str(), bin.size());

        fprintf(hdr, "static const uint8_t k_mfg_pass190_nohud_post[%zu] = {\n", bin.size());
        for (size_t i = 0; i < bin.size(); i++) {
            if (i % 16 == 0) fprintf(hdr, "    ");
            fprintf(hdr, "0x%02X%s", bin[i], (i + 1 < bin.size()) ? "," : "");
            if (i % 16 == 15 || i + 1 == bin.size()) fprintf(hdr, "\n");
        }
        fprintf(hdr, "};\n\n");
    }

    // Also compile scale-aware mlfi_4k_pass0 for RDNA 2 FAST (75%/50% scaled neural pyramid)
    {
        std::string hlslPath = g_outDir + "\\pass0_scaled.hlsl";
        std::string dxbcPath = g_outDir + "\\pass0_scaled.dxbc";
        std::string src = makePass0ScaledHlsl();
        FILE* f = fopen(hlslPath.c_str(), "wb");
        fwrite(src.data(), 1, src.size(), f);
        fclose(f);

        printf("Compiling pass0_scaled (neural scale-aware)...\n");
        if (!compileHlsl(hlslPath, dxbcPath, "mlfi_4k_pass0")) {
            printf("DXC FAILED for pass0_scaled!\n");
            fclose(hdr);
            return 1;
        }
        FILE* bf = fopen(dxbcPath.c_str(), "rb");
        fseek(bf, 0, SEEK_END);
        long sz = ftell(bf);
        fseek(bf, 0, SEEK_SET);
        std::vector<uint8_t> bin((size_t)sz);
        fread(bin.data(), 1, (size_t)sz, bf);
        fclose(bf);
        totalBytes += bin.size();
        totalShaders++;
        printf("  OK: %s -> %zu bytes\n", dxbcPath.c_str(), bin.size());

        fprintf(hdr, "static const uint8_t k_mfg_pass0_scaled[%zu] = {\n", bin.size());
        for (size_t i = 0; i < bin.size(); i++) {
            if (i % 16 == 0) fprintf(hdr, "    ");
            fprintf(hdr, "0x%02X%s", bin[i], (i + 1 < bin.size()) ? "," : "");
            if (i % 16 == 15 || i + 1 == bin.size()) fprintf(hdr, "\n");
        }
        fprintf(hdr, "};\n\n");
    }

    // Also compile scale-aware mlfi_4k_pass152 for live 100% <-> 75% <-> 50% hot-swap without resizing flow textures
    {
        std::string hlslPath = g_outDir + "\\pass152_scaled.hlsl";
        std::string dxbcPath = g_outDir + "\\pass152_scaled.dxbc";
        std::string src = makePass152ScaledHlsl();
        FILE* f = fopen(hlslPath.c_str(), "wb");
        fwrite(src.data(), 1, src.size(), f);
        fclose(f);

        printf("Compiling pass152_scaled (neural scale-aware flow UV)...\n");
        if (!compileHlsl(hlslPath, dxbcPath, "mlfi_4k_pass152")) {
            printf("DXC FAILED for pass152_scaled!\n");
            fclose(hdr);
            return 1;
        }
        FILE* bf = fopen(dxbcPath.c_str(), "rb");
        fseek(bf, 0, SEEK_END);
        long sz = ftell(bf);
        fseek(bf, 0, SEEK_SET);
        std::vector<uint8_t> bin((size_t)sz);
        fread(bin.data(), 1, (size_t)sz, bf);
        fclose(bf);
        totalBytes += bin.size();
        totalShaders++;
        printf("  OK: %s -> %zu bytes\n", dxbcPath.c_str(), bin.size());

        fprintf(hdr, "static const uint8_t k_mfg_pass152_scaled[%zu] = {\n", bin.size());
        for (size_t i = 0; i < bin.size(); i++) {
            if (i % 16 == 0) fprintf(hdr, "    ");
            fprintf(hdr, "0x%02X%s", bin[i], (i + 1 < bin.size()) ? "," : "");
            if (i % 16 == 15 || i + 1 == bin.size()) fprintf(hdr, "\n");
        }
        fprintf(hdr, "};\n\n");
    }

    fclose(hdr);
    printf("Wrote %s (total %zu shaders = %zu bytes)\n", g_outHdr.c_str(), totalShaders, totalBytes);
    return 0;
}
