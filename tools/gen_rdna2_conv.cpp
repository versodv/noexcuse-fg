// Copyright (c) 2026 versodv. All Rights Reserved.
// Licensed under the Source-Available (All Rights Reserved) license in LICENSE.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../src/rdna2_int8_layout.h"

static uint32_t initFp16Off(uint32_t origOff) {
    return 10657152u + 2u * (origOff - 10385664u);
}

// 32-Pixel-Wide Wave-Uniform SCALAR-SMEM Weight GEMM + Native dot2add (v_dot2_f32_f16) for RDNA 2 (Pure SM 6.6)
// Every lane (0..31) owns 1 complete pixel across all 16 output channels (WM16):
//  - 100% wave-uniform weight loads -> s_buffer_load_dwordx4 (SMEM scalar cache, 0 VGPRs, 2x fewer loads!)
//  - 1x TileB per lane (8 VGPRs instead of 16!)
//  - Native dot2add (v_dot2_f32_f16) dual-accumulates directly in FP32
//  - ZERO ds_bpermute, ZERO alloca, <15 KB DXBC (100% L1 I-cache fit)
static const char* kRdna2ConvHeader = R"HLSL(cbuffer CsTensorSizes : register(b1) { uint4 tensorSizes[92]; };
ByteAddressBuffer InitializerBuffer : register(t0);
RWByteAddressBuffer ScratchBuffer : register(u0);

struct WM {
    float r0, r1, r2, r3, r4, r5, r6, r7;
};

struct WM16 {
    float r0, r1, r2, r3, r4, r5, r6, r7;
    float r8, r9, r10, r11, r12, r13, r14, r15;
};

struct H8 {
    float16_t2 v0, v1, v2, v3;
};

struct TileB {
    H8 lo;
    H8 hi;
};

float16_t2 U2H2(uint u) {
    return float16_t2(asfloat16(uint16_t(u & 0xFFFFu)), asfloat16(uint16_t(u >> 16u)));
}

H8 UnpackU4ToH8(uint4 u) {
    H8 h;
    h.v0 = U2H2(u.x); h.v1 = U2H2(u.y); h.v2 = U2H2(u.z); h.v3 = U2H2(u.w);
    return h;
}

TileB LoadScratchTileB(uint byteOff, uint col) {
    uint base = byteOff + col * 32u;
    TileB t;
    t.lo = UnpackU4ToH8(ScratchBuffer.Load4(base));
    t.hi = UnpackU4ToH8(ScratchBuffer.Load4(base + 16u));
    return t;
}

TileB LoadScratchTileB_s(uint byteOff, uint stride, uint col) {
    uint base = byteOff + col * stride;
    TileB t;
    t.lo = UnpackU4ToH8(ScratchBuffer.Load4(base));
    t.hi = UnpackU4ToH8(ScratchBuffer.Load4(base + 16u));
    return t;
}

WM LoadBiasAcc(uint initBiasByteOff, uint lane) {
    uint addr = initBiasByteOff + (lane >> 4u) * 32u;
    float4 lo = asfloat(InitializerBuffer.Load4(addr));
    float4 hi = asfloat(InitializerBuffer.Load4(addr + 16u));
    WM m;
    m.r0 = lo.x; m.r1 = lo.y; m.r2 = lo.z; m.r3 = lo.w;
    m.r4 = hi.x; m.r5 = hi.y; m.r6 = hi.z; m.r7 = hi.w;
    return m;
}

WM16 LoadBiasAcc16(uint initBiasByteOff) {
    float4 v0 = asfloat(InitializerBuffer.Load4(initBiasByteOff +  0u));
    float4 v1 = asfloat(InitializerBuffer.Load4(initBiasByteOff + 16u));
    float4 v2 = asfloat(InitializerBuffer.Load4(initBiasByteOff + 32u));
    float4 v3 = asfloat(InitializerBuffer.Load4(initBiasByteOff + 48u));
    WM16 m;
    m.r0 = v0.x; m.r1 = v0.y; m.r2 = v0.z; m.r3 = v0.w;
    m.r4 = v1.x; m.r5 = v1.y; m.r6 = v1.z; m.r7 = v1.w;
    m.r8 = v2.x; m.r9 = v2.y; m.r10 = v2.z; m.r11 = v2.w;
    m.r12 = v3.x; m.r13 = v3.y; m.r14 = v3.z; m.r15 = v3.w;
    return m;
}

WM16 ZeroAcc16() {
    WM16 m;
    m.r0=0; m.r1=0; m.r2=0; m.r3=0; m.r4=0; m.r5=0; m.r6=0; m.r7=0;
    m.r8=0; m.r9=0; m.r10=0; m.r11=0; m.r12=0; m.r13=0; m.r14=0; m.r15=0;
    return m;
}

float Dot16Acc(uint4 aLoU, uint4 aHiU, TileB b, float acc) {
    float s0 = dot2add(U2H2(aLoU.x), b.lo.v0, acc);
    float s1 = dot2add(U2H2(aLoU.y), b.lo.v1, 0.0f);
    s0 = dot2add(U2H2(aLoU.z), b.lo.v2, s0);
    s1 = dot2add(U2H2(aLoU.w), b.lo.v3, s1);
    s0 = dot2add(U2H2(aHiU.x), b.hi.v0, s0);
    s1 = dot2add(U2H2(aHiU.y), b.hi.v1, s1);
    s0 = dot2add(U2H2(aHiU.z), b.hi.v2, s0);
    s1 = dot2add(U2H2(aHiU.w), b.hi.v3, s1);
    return s0 + s1;
}

WM WmmaAccDirect(uint initFp16ByteOff, TileB b, WM c, uint mBase) {
    uint wAddr = initFp16ByteOff + mBase * 32u;
    WM o;
    o.r0 = Dot16Acc(InitializerBuffer.Load4(wAddr +   0u), InitializerBuffer.Load4(wAddr +  16u), b, c.r0);
    o.r1 = Dot16Acc(InitializerBuffer.Load4(wAddr +  32u), InitializerBuffer.Load4(wAddr +  48u), b, c.r1);
    o.r2 = Dot16Acc(InitializerBuffer.Load4(wAddr +  64u), InitializerBuffer.Load4(wAddr +  80u), b, c.r2);
    o.r3 = Dot16Acc(InitializerBuffer.Load4(wAddr +  96u), InitializerBuffer.Load4(wAddr + 112u), b, c.r3);
    o.r4 = Dot16Acc(InitializerBuffer.Load4(wAddr + 128u), InitializerBuffer.Load4(wAddr + 144u), b, c.r4);
    o.r5 = Dot16Acc(InitializerBuffer.Load4(wAddr + 160u), InitializerBuffer.Load4(wAddr + 176u), b, c.r5);
    o.r6 = Dot16Acc(InitializerBuffer.Load4(wAddr + 192u), InitializerBuffer.Load4(wAddr + 208u), b, c.r6);
    o.r7 = Dot16Acc(InitializerBuffer.Load4(wAddr + 224u), InitializerBuffer.Load4(wAddr + 240u), b, c.r7);
    return o;
}

// 4-Row-Interleaved Scalar-SMEM dot2add block: zero v_add_f32 overhead, zero 4-cycle RAW stalls!
void Dot4Rows(uint w0, uint w1, uint w2, uint w3, TileB b,
              inout float c0, inout float c1, inout float c2, inout float c3) {
    uint4 a0L = InitializerBuffer.Load4(w0);
    uint4 a1L = InitializerBuffer.Load4(w1);
    uint4 a2L = InitializerBuffer.Load4(w2);
    uint4 a3L = InitializerBuffer.Load4(w3);
    c0 = dot2add(U2H2(a0L.x), b.lo.v0, c0);
    c1 = dot2add(U2H2(a1L.x), b.lo.v0, c1);
    c2 = dot2add(U2H2(a2L.x), b.lo.v0, c2);
    c3 = dot2add(U2H2(a3L.x), b.lo.v0, c3);
    c0 = dot2add(U2H2(a0L.y), b.lo.v1, c0);
    c1 = dot2add(U2H2(a1L.y), b.lo.v1, c1);
    c2 = dot2add(U2H2(a2L.y), b.lo.v1, c2);
    c3 = dot2add(U2H2(a3L.y), b.lo.v1, c3);
    c0 = dot2add(U2H2(a0L.z), b.lo.v2, c0);
    c1 = dot2add(U2H2(a1L.z), b.lo.v2, c1);
    c2 = dot2add(U2H2(a2L.z), b.lo.v2, c2);
    c3 = dot2add(U2H2(a3L.z), b.lo.v2, c3);
    c0 = dot2add(U2H2(a0L.w), b.lo.v3, c0);
    c1 = dot2add(U2H2(a1L.w), b.lo.v3, c1);
    c2 = dot2add(U2H2(a2L.w), b.lo.v3, c2);
    c3 = dot2add(U2H2(a3L.w), b.lo.v3, c3);

    uint4 a0H = InitializerBuffer.Load4(w0 + 16u);
    uint4 a1H = InitializerBuffer.Load4(w1 + 16u);
    uint4 a2H = InitializerBuffer.Load4(w2 + 16u);
    uint4 a3H = InitializerBuffer.Load4(w3 + 16u);
    c0 = dot2add(U2H2(a0H.x), b.hi.v0, c0);
    c1 = dot2add(U2H2(a1H.x), b.hi.v0, c1);
    c2 = dot2add(U2H2(a2H.x), b.hi.v0, c2);
    c3 = dot2add(U2H2(a3H.x), b.hi.v0, c3);
    c0 = dot2add(U2H2(a0H.y), b.hi.v1, c0);
    c1 = dot2add(U2H2(a1H.y), b.hi.v1, c1);
    c2 = dot2add(U2H2(a2H.y), b.hi.v1, c2);
    c3 = dot2add(U2H2(a3H.y), b.hi.v1, c3);
    c0 = dot2add(U2H2(a0H.z), b.hi.v2, c0);
    c1 = dot2add(U2H2(a1H.z), b.hi.v2, c1);
    c2 = dot2add(U2H2(a2H.z), b.hi.v2, c2);
    c3 = dot2add(U2H2(a3H.z), b.hi.v2, c3);
    c0 = dot2add(U2H2(a0H.w), b.hi.v3, c0);
    c1 = dot2add(U2H2(a1H.w), b.hi.v3, c1);
    c2 = dot2add(U2H2(a2H.w), b.hi.v3, c2);
    c3 = dot2add(U2H2(a3H.w), b.hi.v3, c3);
}

void Dot4Rows_8ch(uint w0, uint w1, uint w2, uint w3, H8 bLo,
                  inout float c0, inout float c1, inout float c2, inout float c3) {
    uint4 a0L = InitializerBuffer.Load4(w0);
    uint4 a1L = InitializerBuffer.Load4(w1);
    uint4 a2L = InitializerBuffer.Load4(w2);
    uint4 a3L = InitializerBuffer.Load4(w3);
    c0 = dot2add(U2H2(a0L.x), bLo.v0, c0);
    c1 = dot2add(U2H2(a1L.x), bLo.v0, c1);
    c2 = dot2add(U2H2(a2L.x), bLo.v0, c2);
    c3 = dot2add(U2H2(a3L.x), bLo.v0, c3);
    c0 = dot2add(U2H2(a0L.y), bLo.v1, c0);
    c1 = dot2add(U2H2(a1L.y), bLo.v1, c1);
    c2 = dot2add(U2H2(a2L.y), bLo.v1, c2);
    c3 = dot2add(U2H2(a3L.y), bLo.v1, c3);
    c0 = dot2add(U2H2(a0L.z), bLo.v2, c0);
    c1 = dot2add(U2H2(a1L.z), bLo.v2, c1);
    c2 = dot2add(U2H2(a2L.z), bLo.v2, c2);
    c3 = dot2add(U2H2(a3L.z), bLo.v2, c3);
    c0 = dot2add(U2H2(a0L.w), bLo.v3, c0);
    c1 = dot2add(U2H2(a1L.w), bLo.v3, c1);
    c2 = dot2add(U2H2(a2L.w), bLo.v3, c2);
    c3 = dot2add(U2H2(a3L.w), bLo.v3, c3);
}

void Gemm16Scalar_8ch(uint wAddr, H8 bLo, inout WM16 c) {
    Dot4Rows_8ch(wAddr +   0u, wAddr +  32u, wAddr +  64u, wAddr +  96u, bLo, c.r0,  c.r1,  c.r2,  c.r3);
    Dot4Rows_8ch(wAddr + 128u, wAddr + 160u, wAddr + 192u, wAddr + 224u, bLo, c.r4,  c.r5,  c.r6,  c.r7);
    Dot4Rows_8ch(wAddr + 256u, wAddr + 288u, wAddr + 320u, wAddr + 352u, bLo, c.r8,  c.r9,  c.r10, c.r11);
    Dot4Rows_8ch(wAddr + 384u, wAddr + 416u, wAddr + 448u, wAddr + 480u, bLo, c.r12, c.r13, c.r14, c.r15);
}

// 100% Wave-Uniform Scalar-SMEM Weight GEMM across 32 pixels x 16 channels!
void Gemm16Scalar(uint wAddr, TileB b, inout WM16 c) {
    Dot4Rows(wAddr +   0u, wAddr +  32u, wAddr +  64u, wAddr +  96u, b, c.r0,  c.r1,  c.r2,  c.r3);
    Dot4Rows(wAddr + 128u, wAddr + 160u, wAddr + 192u, wAddr + 224u, b, c.r4,  c.r5,  c.r6,  c.r7);
    Dot4Rows(wAddr + 256u, wAddr + 288u, wAddr + 320u, wAddr + 352u, b, c.r8,  c.r9,  c.r10, c.r11);
    Dot4Rows(wAddr + 384u, wAddr + 416u, wAddr + 448u, wAddr + 480u, b, c.r12, c.r13, c.r14, c.r15);
}

uint4 AccToU4(WM c) {
    return uint4(
        f32tof16(c.r0) | (f32tof16(c.r1) << 16u),
        f32tof16(c.r2) | (f32tof16(c.r3) << 16u),
        f32tof16(c.r4) | (f32tof16(c.r5) << 16u),
        f32tof16(c.r6) | (f32tof16(c.r7) << 16u));
}

void StoreScratch16(uint byteOff, uint lane, WM16 c) {
    uint base = byteOff + lane * 32u;
    ScratchBuffer.Store4(base, uint4(
        f32tof16(c.r0) | (f32tof16(c.r1) << 16u),
        f32tof16(c.r2) | (f32tof16(c.r3) << 16u),
        f32tof16(c.r4) | (f32tof16(c.r5) << 16u),
        f32tof16(c.r6) | (f32tof16(c.r7) << 16u)));
    ScratchBuffer.Store4(base + 16u, uint4(
        f32tof16(c.r8)  | (f32tof16(c.r9)  << 16u),
        f32tof16(c.r10) | (f32tof16(c.r11) << 16u),
        f32tof16(c.r12) | (f32tof16(c.r13) << 16u),
        f32tof16(c.r14) | (f32tof16(c.r15) << 16u)));
}

WM16 LoadScratchAcc16(uint byteOff, uint lane) {
    uint base = byteOff + lane * 32u;
    uint4 u0 = ScratchBuffer.Load4(base);
    uint4 u1 = ScratchBuffer.Load4(base + 16u);
    float16_t2 a0=U2H2(u0.x), a1=U2H2(u0.y), a2=U2H2(u0.z), a3=U2H2(u0.w);
    float16_t2 b0=U2H2(u1.x), b1=U2H2(u1.y), b2=U2H2(u1.z), b3=U2H2(u1.w);
    WM16 o;
    o.r0=float(a0.x); o.r1=float(a0.y); o.r2=float(a1.x); o.r3=float(a1.y);
    o.r4=float(a2.x); o.r5=float(a2.y); o.r6=float(a3.x); o.r7=float(a3.y);
    o.r8=float(b0.x); o.r9=float(b0.y); o.r10=float(b1.x); o.r11=float(b1.y);
    o.r12=float(b2.x); o.r13=float(b2.y); o.r14=float(b3.x); o.r15=float(b3.y);
    return o;
}

WM16 ReluAcc16(WM16 c) {
    WM16 o;
    o.r0=max(c.r0,0.0f); o.r1=max(c.r1,0.0f); o.r2=max(c.r2,0.0f); o.r3=max(c.r3,0.0f);
    o.r4=max(c.r4,0.0f); o.r5=max(c.r5,0.0f); o.r6=max(c.r6,0.0f); o.r7=max(c.r7,0.0f);
    o.r8=max(c.r8,0.0f); o.r9=max(c.r9,0.0f); o.r10=max(c.r10,0.0f); o.r11=max(c.r11,0.0f);
    o.r12=max(c.r12,0.0f); o.r13=max(c.r13,0.0f); o.r14=max(c.r14,0.0f); o.r15=max(c.r15,0.0f);
    return o;
}

float lrelu02(float x) { return (x > 0.0f) ? x : (x * 0.2f); }
WM16 LeakyRelu02Acc16(WM16 c) {
    WM16 o;
    o.r0=lrelu02(c.r0); o.r1=lrelu02(c.r1); o.r2=lrelu02(c.r2); o.r3=lrelu02(c.r3);
    o.r4=lrelu02(c.r4); o.r5=lrelu02(c.r5); o.r6=lrelu02(c.r6); o.r7=lrelu02(c.r7);
    o.r8=lrelu02(c.r8); o.r9=lrelu02(c.r9); o.r10=lrelu02(c.r10); o.r11=lrelu02(c.r11);
    o.r12=lrelu02(c.r12); o.r13=lrelu02(c.r13); o.r14=lrelu02(c.r14); o.r15=lrelu02(c.r15);
    return o;
}

WM16 AddAcc16(WM16 a, WM16 b) {
    WM16 o;
    o.r0=a.r0+b.r0; o.r1=a.r1+b.r1; o.r2=a.r2+b.r2; o.r3=a.r3+b.r3;
    o.r4=a.r4+b.r4; o.r5=a.r5+b.r5; o.r6=a.r6+b.r6; o.r7=a.r7+b.r7;
    o.r8=a.r8+b.r8; o.r9=a.r9+b.r9; o.r10=a.r10+b.r10; o.r11=a.r11+b.r11;
    o.r12=a.r12+b.r12; o.r13=a.r13+b.r13; o.r14=a.r14+b.r14; o.r15=a.r15+b.r15;
    return o;
}

WM16 MaskZeroAcc16(WM16 c, bool oob) {
    WM16 o;
    o.r0=oob?0:c.r0; o.r1=oob?0:c.r1; o.r2=oob?0:c.r2; o.r3=oob?0:c.r3;
    o.r4=oob?0:c.r4; o.r5=oob?0:c.r5; o.r6=oob?0:c.r6; o.r7=oob?0:c.r7;
    o.r8=oob?0:c.r8; o.r9=oob?0:c.r9; o.r10=oob?0:c.r10; o.r11=oob?0:c.r11;
    o.r12=oob?0:c.r12; o.r13=oob?0:c.r13; o.r14=oob?0:c.r14; o.r15=oob?0:c.r15;
    return o;
}

WM MaskZeroAcc(WM c, bool oob) {
    WM o;
    o.r0 = oob ? 0.0f : c.r0; o.r1 = oob ? 0.0f : c.r1; o.r2 = oob ? 0.0f : c.r2; o.r3 = oob ? 0.0f : c.r3;
    o.r4 = oob ? 0.0f : c.r4; o.r5 = oob ? 0.0f : c.r5; o.r6 = oob ? 0.0f : c.r6; o.r7 = oob ? 0.0f : c.r7;
    return o;
}

void StoreScratch16_s(uint byteOff, uint stride, uint lane, WM16 c) {
    uint base = byteOff + lane * stride;
    ScratchBuffer.Store4(base, uint4(
        f32tof16(c.r0) | (f32tof16(c.r1) << 16u),
        f32tof16(c.r2) | (f32tof16(c.r3) << 16u),
        f32tof16(c.r4) | (f32tof16(c.r5) << 16u),
        f32tof16(c.r6) | (f32tof16(c.r7) << 16u)));
    ScratchBuffer.Store4(base + 16u, uint4(
        f32tof16(c.r8)  | (f32tof16(c.r9)  << 16u),
        f32tof16(c.r10) | (f32tof16(c.r11) << 16u),
        f32tof16(c.r12) | (f32tof16(c.r13) << 16u),
        f32tof16(c.r14) | (f32tof16(c.r15) << 16u)));
}

void StoreScratchB_s(uint byteOff, uint stride, uint lane, uint4 b) {
    ScratchBuffer.Store4(byteOff + (lane & 15u) * stride + (lane >> 4u) * 16u, b);
}

WM LeakyRelu02Acc(WM c) {
    WM o;
    o.r0 = lrelu02(c.r0); o.r1 = lrelu02(c.r1); o.r2 = lrelu02(c.r2); o.r3 = lrelu02(c.r3);
    o.r4 = lrelu02(c.r4); o.r5 = lrelu02(c.r5); o.r6 = lrelu02(c.r6); o.r7 = lrelu02(c.r7);
    return o;
}

uint ScrFp16(uint origOff) { return 58397248u + (origOff << 1u); }
)HLSL";

static std::string gen154() {
    std::ostringstream os;
    os << "// 2-Wave Parallel-IC 32-Wide Scalar-SMEM + 0-BC LDS (5-Barrier + 8ch ic=1) dot2add RDNA 2 shader for mlfi_4k_pass154\n";
    os << kRdna2ConvHeader << "\ngroupshared uint sTile0[8][35];\ngroupshared uint sTile1[4][35];\n\n[WaveSize(32)]\n[numthreads(32, 1, 2)]\n";
    os << "void mlfi_4k_pass154(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint oc = (gz << 1u) + z;\n";
    os << "    WM16 c = LoadBiasAcc16(10372992u + (oc << 6u));\n";
    os << "    uint xBase = gx * 1536u;\n";
    os << "    uint wBase = 10354560u + oc * 9216u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint row = 46176u * (gy + dy) + xBase;\n";
    os << "        uint wRow = wBase + dy * 1536u;\n";
    os << "        if (z == 0u) {\n";
    os << "            uint sOff = row + lane * 48u;\n";
    os << "            uint4 u0 = ScratchBuffer.Load4(sOff);\n";
    os << "            uint4 u1 = ScratchBuffer.Load4(sOff + 16u);\n";
    os << "            sTile0[0][lane] = u0.x; sTile0[1][lane] = u0.y; sTile0[2][lane] = u0.z; sTile0[3][lane] = u0.w;\n";
    os << "            sTile0[4][lane] = u1.x; sTile0[5][lane] = u1.y; sTile0[6][lane] = u1.z; sTile0[7][lane] = u1.w;\n";
    os << "            if (lane < 2u) {\n";
    os << "                uint eOff = row + (32u + lane) * 48u;\n";
    os << "                uint4 e0 = ScratchBuffer.Load4(eOff);\n";
    os << "                uint4 e1 = ScratchBuffer.Load4(eOff + 16u);\n";
    os << "                uint ep = 32u + lane;\n";
    os << "                sTile0[0][ep] = e0.x; sTile0[1][ep] = e0.y; sTile0[2][ep] = e0.z; sTile0[3][ep] = e0.w;\n";
    os << "                sTile0[4][ep] = e1.x; sTile0[5][ep] = e1.y; sTile0[6][ep] = e1.z; sTile0[7][ep] = e1.w;\n";
    os << "            }\n";
    os << "        } else {\n";
    os << "            uint sOff = row + 32u + lane * 48u;\n";
    os << "            uint4 u0 = ScratchBuffer.Load4(sOff);\n";
    os << "            sTile1[0][lane] = u0.x; sTile1[1][lane] = u0.y; sTile1[2][lane] = u0.z; sTile1[3][lane] = u0.w;\n";
    os << "            if (lane < 2u) {\n";
    os << "                uint eOff = row + 32u + (32u + lane) * 48u;\n";
    os << "                uint4 e0 = ScratchBuffer.Load4(eOff);\n";
    os << "                uint ep = 32u + lane;\n";
    os << "                sTile1[0][ep] = e0.x; sTile1[1][ep] = e0.y; sTile1[2][ep] = e0.z; sTile1[3][ep] = e0.w;\n";
    os << "            }\n";
    os << "        }\n";
    os << "        GroupMemoryBarrierWithGroupSync();\n";
    os << "        [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            uint p = lane + dx;\n";
    os << "            TileB b;\n";
    os << "            b.lo.v0 = U2H2(sTile0[0][p]); b.lo.v1 = U2H2(sTile0[1][p]);\n";
    os << "            b.lo.v2 = U2H2(sTile0[2][p]); b.lo.v3 = U2H2(sTile0[3][p]);\n";
    os << "            b.hi.v0 = U2H2(sTile0[4][p]); b.hi.v1 = U2H2(sTile0[5][p]);\n";
    os << "            b.hi.v2 = U2H2(sTile0[6][p]); b.hi.v3 = U2H2(sTile0[7][p]);\n";
    os << "            Gemm16Scalar(wRow + dx * 512u, b, c);\n";
    os << "        }\n";
    os << "        uint wIc1 = wRow + 4608u;\n";
    os << "        [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            uint p = lane + dx;\n";
    os << "            H8 bLo;\n";
    os << "            bLo.v0 = U2H2(sTile1[0][p]); bLo.v1 = U2H2(sTile1[1][p]);\n";
    os << "            bLo.v2 = U2H2(sTile1[2][p]); bLo.v3 = U2H2(sTile1[3][p]);\n";
    os << "            Gemm16Scalar_8ch(wIc1 + dx * 512u, bLo, c);\n";
    os << "        }\n";
    os << "        if (dy < 2u) GroupMemoryBarrierWithGroupSync();\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[73u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 25027392u + 30784u * (gy + 1u) + ((gx << 10u) | 32u) + oc * 16684928u;\n";
    os << "    StoreScratch16(outRow, lane, MaskZeroAcc16(ReluAcc16(c), oob));\n";
    os << "}\n";
    return os.str();
}

static std::string gen156() {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add Multi-Wave-OC RDNA 2 shader for mlfi_4k_pass156\n";
    os << kRdna2ConvHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass156(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;\n";
    os << "    uint oc = gz * 3u + WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = LoadBiasAcc16(10385408u + oc * 64u);\n";
    os << "    uint y0 = (gy << 1u) | 1u;\n";
    os << "    uint x0 = (gx << 11u) | 32u;\n";
    os << "    uint wBase = 10373120u + oc * 4096u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 2u; ++dy) {\n";
    os << "        uint r = 30784u * (y0 + dy) + x0;\n";
    os << "        uint wDy = wBase + dy * 1024u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 2u; ++dx) {\n";
    os << "            [loop] for (uint ic = 0u; ic < 2u; ++ic) {\n";
    os << "                uint sOff = r + (ic == 0u ? 25027392u : 41712320u) + dx * 32u;\n";
    os << "                uint wOff = wDy + ic * 2048u + dx * 512u;\n";
    os << "                TileB b = LoadScratchTileB_s(sOff, 64u, lane);\n";
    os << "                Gemm16Scalar(wOff, b, c);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[74u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 7712u * (gy + 1u) + ((gx << 9u) | 16u) + oc * 2097664u;\n";
    os << "    StoreScratch16(ScrFp16(outRow), lane, MaskZeroAcc16(c, oob));\n";
    os << "}\n";
    return os.str();
}

static std::string gen166() {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add Multi-Wave-OC RDNA 2 shader for mlfi_4k_pass166\n";
    os << kRdna2ConvHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass166(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;\n";
    os << "    uint oc = (gz << 2u) + WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = LoadBiasAcc16(10447104u + oc * 64u);\n";
    os << "    uint y0 = (gy << 1u) | 1u;\n";
    os << "    uint x0 = (gx << 10u) | 16u;\n";
    os << "    uint wBase = " << initFp16Off(10434816u) << "u + oc * 6144u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 2u; ++dy) {\n";
    os << "        uint r = 7712u * (y0 + dy) + x0;\n";
    os << "        uint wDy = wBase + dy * 1024u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 2u; ++dx) {\n";
    os << "            [loop] for (uint ic = 0u; ic < 3u; ++ic) {\n";
    os << "                uint sOff = r + ic * 2097664u + dx * 16u;\n";
    os << "                uint wStep = wDy + ic * 2048u + dx * 512u;\n";
    os << "                TileB b = LoadScratchTileB_s(ScrFp16(sOff), 64u, lane);\n";
    os << "                Gemm16Scalar(wStep, b, c);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[79u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 6292992u + 4128u * (gy + 1u) + ((gx << 9u) | 16u) + oc * 565536u;\n";
    os << "    StoreScratch16(ScrFp16(outRow), lane, MaskZeroAcc16(c, oob));\n";
    os << "}\n";
    return os.str();
}

struct PlanarConv3x3 {
    int passId, cbIdx, nOc, nIc;
    uint32_t W0, Bias0, inBase, outBase, planeStride, rowStride;
};
static const std::vector<PlanarConv3x3> kPlanar3x3 = {
    {59, 27, 4, 4, 5922048u, 5995776u,  9611568u, 5032080u,  307840u, 4160u},
    {88, 42, 3, 3, 8512128u, 8553600u, 18557488u, 7355696u, 1205376u, 8256u},
};

static std::string genPlanar3x3(const PlanarConv3x3& p) {
    std::ostringstream os;
    uint32_t wOcStride = (uint32_t)p.nIc * 4608u;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add Multi-Wave-OC(" << p.nOc << ") RDNA 2 3x3 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, " << p.nOc << ")]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;\n";
    os << "    uint oc = gz * " << p.nOc << "u + WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + oc * 64u);\n";
    os << "    uint row0 = " << p.rowStride << "u * gy + (gx << 10u);\n";
    os << "    uint wBase = " << p.W0 << "u + oc * " << wOcStride << "u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint row = row0 + dy * " << p.rowStride << "u + " << p.inBase << "u;\n";
    os << "        uint wDy = wBase + dy * 1536u;\n";
    os << "        [loop] for (uint ic = 0u; ic < " << p.nIc << "u; ++ic) {\n";
    os << "            uint sIc = row + ic * " << p.planeStride << "u;\n";
    os << "            uint wIc = wDy + ic * 4608u;\n";
    os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                TileB b = LoadScratchTileB(sIc + dx * 32u, lane);\n";
    os << "                Gemm16Scalar(wIc + dx * 512u, b, c);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = " << p.outBase << "u + row0 + " << p.rowStride << "u + 32u + oc * " << p.planeStride << "u;\n";
    os << "    StoreScratch16(outRow, lane, MaskZeroAcc16(LeakyRelu02Acc16(c), oob));\n";
    os << "}\n";
    return os.str();
}

struct Stride2Conv2x2 {
    int passId, cbIdx, nOc;
    uint32_t W0, Bias0, inBase, inRowStride, outBase, outPlaneStride, outRowStride;
};
static const std::vector<Stride2Conv2x2> kStride2 = {
    { 57, 26, 4, 5905408u,  5921792u, 6082576u, 16512u,  9611568u,  307840u, 4160u},
    { 86, 41, 3, 8499584u,  8511872u, 9611568u, 30848u, 18557488u, 1205376u, 8256u},
    {119, 58, 3, 9991552u, 10003840u, 8561072u, 16512u,  6150320u,  307840u, 4160u},
};

static std::string genStride2(const Stride2Conv2x2& p) {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add Multi-Wave-OC(" << p.nOc << ") RDNA 2 Stride-2 2x2 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, " << p.nOc << ")]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;\n";
    os << "    uint oc = gz * " << p.nOc << "u + WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + oc * 64u);\n";
    os << "    uint y0 = (gy << 1u) | 1u;\n";
    os << "    uint x0 = (gx << 12u) | 64u;\n";
    os << "    uint wBase = " << p.W0 << "u + oc * 4096u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 2u; ++dy) {\n";
    os << "        uint r = " << p.inRowStride << "u * (y0 + dy) + x0 + " << p.inBase << "u;\n";
    os << "        uint wDy = wBase + dy * 1024u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 2u; ++dx) {\n";
    os << "            [loop] for (uint ic = 0u; ic < 2u; ++ic) {\n";
    os << "                uint sOff = r + dx * 64u + ic * 32u;\n";
    os << "                uint wOff = wDy + ic * 2048u + dx * 512u;\n";
    os << "                TileB b = LoadScratchTileB_s(sOff, 128u, lane);\n";
    os << "                Gemm16Scalar(wOff, b, c);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = " << p.outBase << "u + " << p.outRowStride << "u * (gy + 1u) + ((gx << 10u) | 32u) + oc * " << p.outPlaneStride << "u;\n";
    os << "    StoreScratch16(outRow, lane, MaskZeroAcc16(LeakyRelu02Acc16(c), oob));\n";
    os << "}\n";
    return os.str();
}

static std::string gen186() {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM 4-Wave Parallel Subpixel + dot2add RDNA 2 2x2 Upsample for mlfi_4k_pass186\n";
    os << kRdna2ConvHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass186(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, sub = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint inOff = 7712u * (gy + 1u) + ((gx << 8u) | 16u) + 6292992u;\n";
    os << "    WM16 a = LoadBiasAcc16(10647680u + (gz << 6u));\n";
    os << "    uint wSub = (sub == 0u) ? 0u : ((sub == 1u) ? 1024u : ((sub == 2u) ? 512u : 1536u));\n";
    os << "    uint wBase = " << initFp16Off(10641536u) << "u + gz * 6144u + wSub;\n";
    os << "    [loop] for (uint ic = 0u; ic < 3u; ++ic) {\n";
    os << "        Gemm16Scalar(wBase + ic * 2048u, LoadScratchTileB(ScrFp16(inOff + ic * 2097664u), lane), a);\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[89u];\n";
    os << "    bool inGrid = (lane < 16u) || (((gx + 1u) << 5u) < tsz.x);\n";
    os << "    if (inGrid) {\n";
    os << "        uint px = ((gx << 5u) + (lane << 1u)) | (sub >> 1u);\n";
    os << "        uint py = (gy << 1u) + (sub & 1u);\n";
    os << "        bool oob = (px >= tsz.x) || (py >= tsz.y);\n";
    os << "        uint outOff = 12585984u + gz * 16684928u + 30784u * (py + 1u) + ((gx << 10u) | 32u) + ((sub >> 1u) * 32u);\n";
    os << "        StoreScratch16_s(outOff, 64u, lane, MaskZeroAcc16(a, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static void emitSplitKStore16(std::ostringstream& os, const char* ind, const std::string& baseExpr) {
    os << ind << "uint base = " << baseExpr << ";\n";
    os << ind << "g_splitK[base +   0u] = c.r0;  g_splitK[base +  32u] = c.r1;  g_splitK[base +  64u] = c.r2;  g_splitK[base +  96u] = c.r3;\n";
    os << ind << "g_splitK[base + 128u] = c.r4;  g_splitK[base + 160u] = c.r5;  g_splitK[base + 192u] = c.r6;  g_splitK[base + 224u] = c.r7;\n";
    os << ind << "g_splitK[base + 256u] = c.r8;  g_splitK[base + 288u] = c.r9;  g_splitK[base + 320u] = c.r10; g_splitK[base + 352u] = c.r11;\n";
    os << ind << "g_splitK[base + 384u] = c.r12; g_splitK[base + 416u] = c.r13; g_splitK[base + 448u] = c.r14; g_splitK[base + 480u] = c.r15;\n";
}

static void emitSplitKAdd16(std::ostringstream& os, const char* ind, const std::string& baseExpr) {
    os << ind << "uint base = " << baseExpr << ";\n";
    os << ind << "c.r0  += g_splitK[base +   0u]; c.r1  += g_splitK[base +  32u]; c.r2  += g_splitK[base +  64u]; c.r3  += g_splitK[base +  96u];\n";
    os << ind << "c.r4  += g_splitK[base + 128u]; c.r5  += g_splitK[base + 160u]; c.r6  += g_splitK[base + 192u]; c.r7  += g_splitK[base + 224u];\n";
    os << ind << "c.r8  += g_splitK[base + 256u]; c.r9  += g_splitK[base + 288u]; c.r10 += g_splitK[base + 320u]; c.r11 += g_splitK[base + 352u];\n";
    os << ind << "c.r12 += g_splitK[base + 384u]; c.r13 += g_splitK[base + 416u]; c.r14 += g_splitK[base + 448u]; c.r15 += g_splitK[base + 480u];\n";
}

struct Upsample2x2 {
    int passId, cbIdx, nIc;
    uint32_t W0, Bias0, inBase, inRowStride, inPlaneStride, outBase, outRowStride, outPlaneStride;
};
static const std::vector<Upsample2x2> kUpsample2x2 = {
    { 50, 22, 12, 5745152u, 5892608u, 5032080u, 1088u,  21760u,  5293200u, 2112u,   80256u},
    { 79, 37,  8, 8425472u, 8491008u, 5674128u, 2112u,  80256u,  6316176u, 4160u,  307840u},
    {108, 52,  6, 9921280u, 9958144u, 9202736u, 4160u, 307840u, 11049776u, 8256u, 1205376u},
};

static std::string genUpsample2x2(const Upsample2x2& p) {
    std::ostringstream os;
    uint32_t wOcStride = (uint32_t)p.nIc * 2048u;
    os << "// 32-Wide Scalar-SMEM 4-Wave Parallel Subpixel + dot2add RDNA 2 2x2 Upsample for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, sub = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 a = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "    uint wSub = (sub == 0u) ? 0u : ((sub == 1u) ? 1024u : ((sub == 2u) ? 512u : 1536u));\n";
    os << "    uint wBase = " << p.W0 << "u + gz * " << wOcStride << "u + wSub;\n";
    os << "    uint inBase = " << p.inBase << "u + " << p.inRowStride << "u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "    [loop] for (uint ic = 0u; ic < " << p.nIc << "u; ++ic) {\n";
    os << "        TileB b = LoadScratchTileB(inBase + ic * " << p.inPlaneStride << "u, lane);\n";
    os << "        Gemm16Scalar(wBase + ic * 2048u, b, a);\n";
    os << "    }\n";
    os << "    a = LeakyRelu02Acc16(a);\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    bool inGrid = (lane < 16u) || (((gx + 1u) << 5u) < tsz.x);\n";
    os << "    if (inGrid) {\n";
    os << "        uint px = ((gx << 5u) + (lane << 1u)) | (sub >> 1u);\n";
    os << "        uint py = (gy << 1u) + (sub & 1u);\n";
    os << "        bool oob = (px >= tsz.x) || (py >= tsz.y);\n";
    os << "        uint outOff = " << p.outBase << "u + " << p.outPlaneStride << "u * gz + " << p.outRowStride << "u * (py + 1u) + ((gx << 10u) | 32u) + ((sub >> 1u) * 32u);\n";
    os << "        StoreScratch16_s(outOff, 64u, lane, MaskZeroAcc16(a, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

struct ResBlock48 { int passId, cbIdx; uint32_t W0, Bias0, inBase, outBase; };
static const std::vector<ResBlock48> kRes48 = {
    {121, 59, 10004096u, 10045568u, 6150320u, 7073840u},
    {124, 60, 10045824u, 10087296u, 7073840u, 6150320u},
    {127, 61, 10087552u, 10129024u, 6150320u, 7073840u},
    {130, 62, 10129280u, 10170752u, 7073840u, 6150320u},
    {133, 63, 10171008u, 10212480u, 6150320u, 7073840u},
    {136, 64, 10212736u, 10254208u, 7073840u, 6150320u},
    {139, 65, 10254464u, 10295936u, 6150320u, 7073840u},
    {142, 66, 10296192u, 10337664u, 7073840u, 6150320u},
};

static std::string genRes48(const ResBlock48& p) {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add Split-K=3 RDNA 2 48->48 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << "\ngroupshared float g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint sIc = 4160u * gy + (gx << 10u) + " << p.inBase << "u + kz * 307840u;\n";
    os << "    uint wIc = " << p.W0 << "u + gz * 13824u + kz * 4608u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint sRow = sIc + dy * 4160u;\n";
    os << "        uint wRow = wIc + dy * 1536u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            TileB b = LoadScratchTileB(sRow + dx * 32u, lane);\n";
    os << "            Gemm16Scalar(wRow + dx * 512u, b, c);\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 2u; ++s) {\n";
    emitSplitKAdd16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 307840u * gz + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "        StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

struct Conv32 { int passId, cbIdx; uint32_t W0, Bias0, inBase, outBase; bool interleaved; };
static const std::vector<Conv32> kConv32 = {
    {  4,  3,    4224u,   22656u, 5032080u, 7442832u, false},
    {  6,  4,   22784u,   41216u, 7442832u, 5032080u, false},
    { 12,  7,   49792u,   68224u, 5032080u, 7442832u, false},
    { 14,  8,   68352u,   86784u, 7442832u, 5032080u, false},
    {117, 57, 9972992u, 9991424u, 6150320u, 8561072u, true },
};

static std::string genConv32(const Conv32& p) {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add 4-Wave (2-OC x Split-K=2) RDNA 2 32->32 3x3 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << "\ngroupshared float g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint ocRel = z & 1u, kz = z >> 1u;\n";
    os << "    uint oc = (gz << 1u) + ocRel;\n";
    os << "    WM16 c = ZeroAcc16();\n";
    if (!p.interleaved) {
        os << "    uint sIc = 8256u * gy + (gx << 10u) + " << p.inBase << "u + kz * 1205376u;\n";
        os << "    uint wIc = " << p.W0 << "u + oc * 9216u + kz * 4608u;\n";
        os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "        uint sRow = sIc + dy * 8256u;\n";
        os << "        uint wRow = wIc + dy * 1536u;\n";
        os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "            TileB b = LoadScratchTileB(sRow + dx * 32u, lane);\n";
        os << "            Gemm16Scalar(wRow + dx * 512u, b, c);\n";
        os << "        }\n";
        os << "    }\n";
    } else {
        os << "    uint sIc = 16512u * gy + (gx << 11u) + " << p.inBase << "u + (kz << 5u);\n";
        os << "    uint wIc = " << p.W0 << "u + oc * 9216u + kz * 4608u;\n";
        os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "        uint sRow = sIc + dy * 16512u;\n";
        os << "        uint wRow = wIc + dy * 1536u;\n";
        os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "            TileB b = LoadScratchTileB_s(sRow + dx * 64u, 64u, lane);\n";
        os << "            Gemm16Scalar(wRow + dx * 512u, b, c);\n";
        os << "        }\n";
        os << "    }\n";
    }
    os << "    if (kz == 1u) {\n";
    emitSplitKStore16(os, "        ", "ocRel * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    emitSplitKAdd16(os, "        ", "ocRel * 512u + lane");
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (oc << 6u));\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(c, bias));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    if (!p.interleaved) {
        os << "        uint outRow = " << p.outBase << "u + 1205376u * oc + 8256u * (gy + 1u) + ((gx << 10u) | 32u);\n";
        os << "        StoreScratch16(outRow, lane, MaskZeroAcc16(c, oob));\n";
    } else {
        os << "        uint outRow = " << p.outBase << "u + 16512u * (gy + 1u) + ((gx << 11u) | 64u) + (oc << 5u);\n";
        os << "        StoreScratch16_s(outRow, 64u, lane, MaskZeroAcc16(c, oob));\n";
    }
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen22() {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add Split-K=6 Paired-GX RDNA 2 96->96 3x3 Conv for mlfi_4k_pass22\n";
    os << kRdna2ConvHeader << "\ngroupshared float g_splitK[2560];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
    os << "void mlfi_4k_pass22(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint sIc = 2112u * gy + (gx << 9u) + 5378400u + kz * 80256u;\n";
    os << "    uint wIc = 116096u + gz * 27648u + kz * 4608u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint sRow = sIc + dy * 2112u;\n";
    os << "        uint wRow = wIc + dy * 1536u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            TileB b = LoadScratchTileB(sRow + dx * 32u, lane);\n";
    os << "            Gemm16Scalar(wRow + dx * 512u, b, c);\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 5u; ++s) {\n";
    emitSplitKAdd16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 bias = LoadBiasAcc16(281984u + (gz << 6u));\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(c, bias));\n";
    os << "        uint4 tsz = tensorSizes[12u];\n";
    os << "        bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
    os << "        if (inGrid) {\n";
    os << "            uint px = (gx << 4u) + lane;\n";
    os << "            bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "            uint outRow = 5859936u + 80256u * gz + 2112u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "            StoreScratch16(outRow, lane, MaskZeroAcc16(c, oob));\n";
    os << "        }\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen24() {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add Split-K=3 Paired-GX Stride-2 2x2 Conv (96->192) RDNA 2 for mlfi_4k_pass24\n";
    os << kRdna2ConvHeader << "\ngroupshared float g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass24(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 10u) | 32u;\n";
    os << "    uint r0 = 2112u * y0 + x0 + 5859936u, r1 = 2112u * y1 + x0 + 5859936u;\n";
    os << "    uint wBase = 282368u + gz * 12288u;\n";
    os << "    uint ic0 = kz << 1u;\n";
    os << "    [loop] for (uint k = 0u; k < 2u; ++k) {\n";
    os << "        uint ic = ic0 + k;\n";
    os << "        uint pOff = ic * 80256u;\n";
    os << "        uint wIc = wBase + ic * 2048u;\n";
    os << "        Gemm16Scalar(wIc +    0u, LoadScratchTileB_s(r0 + pOff +  0u, 64u, lane), c);\n";
    os << "        Gemm16Scalar(wIc +  512u, LoadScratchTileB_s(r0 + pOff + 32u, 64u, lane), c);\n";
    os << "        Gemm16Scalar(wIc + 1024u, LoadScratchTileB_s(r1 + pOff +  0u, 64u, lane), c);\n";
    os << "        Gemm16Scalar(wIc + 1536u, LoadScratchTileB_s(r1 + pOff + 32u, 64u, lane), c);\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 2u; ++s) {\n";
    emitSplitKAdd16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 bias = LoadBiasAcc16(429824u + (gz << 6u));\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(c, bias));\n";
    os << "        uint4 tsz = tensorSizes[13u];\n";
    os << "        bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
    os << "        if (inGrid) {\n";
    os << "            uint px = (gx << 4u) + lane;\n";
    os << "            bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "            uint outRow = 5032080u + 21760u * gz + 1088u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "            StoreScratch16(outRow, lane, MaskZeroAcc16(c, oob));\n";
    os << "        }\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen115() {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add 4-Wave (2-OC x Split-K=2) Stride-2 2x2 Conv RDNA 2 for mlfi_4k_pass115\n";
    os << kRdna2ConvHeader << "\ngroupshared float g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass115(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint ocRel = z & 1u, kz = z >> 1u;\n";
    os << "    uint oc = (gz << 1u) + ocRel;\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 12u) | 64u;\n";
    os << "    uint r0 = 30848u * y0 + x0 + 19138864u + (kz << 5u);\n";
    os << "    uint r1 = 30848u * y1 + x0 + 19138864u + (kz << 5u);\n";
    os << "    uint wIc = 9964672u + oc * 4096u + kz * 2048u;\n";
    os << "    Gemm16Scalar(wIc +    0u, LoadScratchTileB_s(r0 +  0u, 128u, lane), c);\n";
    os << "    Gemm16Scalar(wIc +  512u, LoadScratchTileB_s(r0 + 64u, 128u, lane), c);\n";
    os << "    Gemm16Scalar(wIc + 1024u, LoadScratchTileB_s(r1 +  0u, 128u, lane), c);\n";
    os << "    Gemm16Scalar(wIc + 1536u, LoadScratchTileB_s(r1 + 64u, 128u, lane), c);\n";
    os << "    if (kz == 1u) {\n";
    emitSplitKStore16(os, "        ", "ocRel * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    emitSplitKAdd16(os, "        ", "ocRel * 512u + lane");
    os << "        WM16 bias = LoadBiasAcc16(9972864u + (oc << 6u));\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(c, bias));\n";
    os << "        uint4 tsz = tensorSizes[56u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "        uint outRow = 6150320u + 16512u * (gy + 1u) + ((gx << 11u) | 64u) + (oc << 5u);\n";
    os << "        StoreScratch16_s(outRow, 64u, lane, MaskZeroAcc16(c, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

struct ResBlock96 {
    int passId, cbIdx;
    uint32_t W0, Bias0, inBase, outBase;
};
static const std::vector<ResBlock96> kRes96 = {
    { 92, 44, 8591104u, 8756992u, 10971824u, 7355696u},
    { 94, 45, 8757376u, 8923264u,  7355696u, 9202736u},
    { 96, 46, 8923648u, 9089536u,  9202736u, 7355696u},
    { 98, 47, 9089920u, 9255808u,  7355696u, 9202736u},
    {100, 48, 9256192u, 9422080u,  9202736u, 7355696u},
    {102, 49, 9422464u, 9588352u,  7355696u, 9202736u},
    {104, 50, 9588736u, 9754624u,  9202736u, 7355696u},
    {106, 51, 9755008u, 9920896u,  7355696u, 9202736u},
};

static std::string genRes96(const ResBlock96& p) {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add Split-K=6 (Zero-Loop!) RDNA 2 96->96 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << "\ngroupshared float g_splitK[2560];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint sIc = 4160u * gy + (gx << 10u) + " << p.inBase << "u + kz * 307840u;\n";
    os << "    uint wIc = " << p.W0 << "u + gz * 27648u + kz * 4608u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint sRow = sIc + dy * 4160u;\n";
    os << "        uint wRow = wIc + dy * 1536u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            TileB b = LoadScratchTileB(sRow + dx * 32u, lane);\n";
    os << "            Gemm16Scalar(wRow + dx * 512u, b, c);\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    os << "        uint base = (kz - 1u) * 512u + lane;\n";
    os << "        g_splitK[base +   0u] = c.r0;  g_splitK[base +  32u] = c.r1;  g_splitK[base +  64u] = c.r2;  g_splitK[base +  96u] = c.r3;\n";
    os << "        g_splitK[base + 128u] = c.r4;  g_splitK[base + 160u] = c.r5;  g_splitK[base + 192u] = c.r6;  g_splitK[base + 224u] = c.r7;\n";
    os << "        g_splitK[base + 256u] = c.r8;  g_splitK[base + 288u] = c.r9;  g_splitK[base + 320u] = c.r10; g_splitK[base + 352u] = c.r11;\n";
    os << "        g_splitK[base + 384u] = c.r12; g_splitK[base + 416u] = c.r13; g_splitK[base + 448u] = c.r14; g_splitK[base + 480u] = c.r15;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 5u; ++s) {\n";
    os << "            uint base = s * 512u + lane;\n";
    os << "            c.r0  += g_splitK[base +   0u]; c.r1  += g_splitK[base +  32u]; c.r2  += g_splitK[base +  64u]; c.r3  += g_splitK[base +  96u];\n";
    os << "            c.r4  += g_splitK[base + 128u]; c.r5  += g_splitK[base + 160u]; c.r6  += g_splitK[base + 192u]; c.r7  += g_splitK[base + 224u];\n";
    os << "            c.r8  += g_splitK[base + 256u]; c.r9  += g_splitK[base + 288u]; c.r10 += g_splitK[base + 320u]; c.r11 += g_splitK[base + 352u];\n";
    os << "            c.r12 += g_splitK[base + 384u]; c.r13 += g_splitK[base + 416u]; c.r14 += g_splitK[base + 448u]; c.r15 += g_splitK[base + 480u];\n";
    os << "        }\n";
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 307840u * gz + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "        StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

struct ResBlock128 {
    int passId, cbIdx;
    uint32_t W0, Bias0, inBase, outBase;
};
static const std::vector<ResBlock128> kRes128 = {
    {63, 29, 6062080u, 6356992u, 6263440u, 5032080u},
    {65, 30, 6357504u, 6652416u, 5032080u, 5674128u},
    {67, 31, 6652928u, 6947840u, 5674128u, 5032080u},
    {69, 32, 6948352u, 7243264u, 5032080u, 5674128u},
    {71, 33, 7243776u, 7538688u, 5674128u, 5032080u},
    {73, 34, 7539200u, 7834112u, 5032080u, 5674128u},
    {75, 35, 7834624u, 8129536u, 5674128u, 5032080u},
    {77, 36, 8130048u, 8424960u, 5032080u, 5674128u},
};

static std::string genRes128(const ResBlock128& p) {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add Split-K=8 (Zero-Loop!) RDNA 2 128->128 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << "\ngroupshared float g_splitK[3584];\n\n[WaveSize(32)]\n[numthreads(32, 1, 8)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint sIc = 2112u * gy + (gx << 10u) + " << p.inBase << "u + kz * 80256u;\n";
    os << "    uint wIc = " << p.W0 << "u + gz * 36864u + kz * 4608u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint sRow = sIc + dy * 2112u;\n";
    os << "        uint wRow = wIc + dy * 1536u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            TileB b = LoadScratchTileB(sRow + dx * 32u, lane);\n";
    os << "            Gemm16Scalar(wRow + dx * 512u, b, c);\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    os << "        uint base = (kz - 1u) * 512u + lane;\n";
    os << "        g_splitK[base +   0u] = c.r0;  g_splitK[base +  32u] = c.r1;  g_splitK[base +  64u] = c.r2;  g_splitK[base +  96u] = c.r3;\n";
    os << "        g_splitK[base + 128u] = c.r4;  g_splitK[base + 160u] = c.r5;  g_splitK[base + 192u] = c.r6;  g_splitK[base + 224u] = c.r7;\n";
    os << "        g_splitK[base + 256u] = c.r8;  g_splitK[base + 288u] = c.r9;  g_splitK[base + 320u] = c.r10; g_splitK[base + 352u] = c.r11;\n";
    os << "        g_splitK[base + 384u] = c.r12; g_splitK[base + 416u] = c.r13; g_splitK[base + 448u] = c.r14; g_splitK[base + 480u] = c.r15;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 7u; ++s) {\n";
    os << "            uint base = s * 512u + lane;\n";
    os << "            c.r0  += g_splitK[base +   0u]; c.r1  += g_splitK[base +  32u]; c.r2  += g_splitK[base +  64u]; c.r3  += g_splitK[base +  96u];\n";
    os << "            c.r4  += g_splitK[base + 128u]; c.r5  += g_splitK[base + 160u]; c.r6  += g_splitK[base + 192u]; c.r7  += g_splitK[base + 224u];\n";
    os << "            c.r8  += g_splitK[base + 256u]; c.r9  += g_splitK[base + 288u]; c.r10 += g_splitK[base + 320u]; c.r11 += g_splitK[base + 352u];\n";
    os << "            c.r12 += g_splitK[base + 384u]; c.r13 += g_splitK[base + 416u]; c.r14 += g_splitK[base + 448u]; c.r15 += g_splitK[base + 480u];\n";
    os << "        }\n";
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 80256u * gz + 2112u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "        StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen188() {
    std::ostringstream os;
    os << "// Ultra-Fast 32-Wide Scalar-SMEM Weight + dot2add 5-channel Zero-LDS RDNA 2 shader for mlfi_4k_pass188\n";
    os << kRdna2ConvHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 1)]\n";
    os << "void mlfi_4k_pass188(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;\n";
    os << "    uint biasOff = 10657024u + (gz << 6u);\n";
    os << "    float4 b03 = asfloat(InitializerBuffer.Load4(biasOff));\n";
    os << "    float o0 = b03.x, o1 = b03.y, o2 = b03.z, o3 = b03.w;\n";
    os << "    float o4 = asfloat(InitializerBuffer.Load(biasOff + 16u));\n";
    os << "    uint xLane = (gx << 10u) + (lane << 5u);\n";
    os << "    uint wBase = 10647808u + gz * 9216u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint row = 30784u * (gy + dy) + xLane;\n";
    os << "        uint wDy = wBase + dy * 1536u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            [loop] for (uint ic = 0u; ic < 2u; ++ic) {\n";
    os << "                uint sOff = row + (ic == 0u ? 12585984u : 29270912u) + dx * 32u;\n";
    os << "                TileB b;\n";
    os << "                b.lo = UnpackU4ToH8(ScratchBuffer.Load4(sOff));\n";
    os << "                b.hi = UnpackU4ToH8(ScratchBuffer.Load4(sOff + 16u));\n";
    os << "                uint wTap = wDy + ic * 4608u + dx * 512u;\n";
    os << "                o0 = Dot16Acc(InitializerBuffer.Load4(wTap +   0u), InitializerBuffer.Load4(wTap +  16u), b, o0);\n";
    os << "                o1 = Dot16Acc(InitializerBuffer.Load4(wTap +  32u), InitializerBuffer.Load4(wTap +  48u), b, o1);\n";
    os << "                o2 = Dot16Acc(InitializerBuffer.Load4(wTap +  64u), InitializerBuffer.Load4(wTap +  80u), b, o2);\n";
    os << "                o3 = Dot16Acc(InitializerBuffer.Load4(wTap +  96u), InitializerBuffer.Load4(wTap + 112u), b, o3);\n";
    os << "                o4 = Dot16Acc(InitializerBuffer.Load4(wTap + 128u), InitializerBuffer.Load4(wTap + 144u), b, o4);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[90u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    if (oob) { o0 = 0.0f; o1 = 0.0f; o2 = 0.0f; o3 = 0.0f; o4 = 0.0f; }\n";
    os << "    o0 = f16tof32(f32tof16(o0)); o1 = f16tof32(f32tof16(o1)); o2 = f16tof32(f32tof16(o2));\n";
    os << "    o3 = f16tof32(f32tof16(o3)); o4 = f16tof32(f32tof16(o4));\n";
    os << "    float m = max(max(max(max(max(o0, 0.0f), o1), o2), o3), o4);\n";
    os << "    float e0 = exp2((o0 - m) * 1.442695022e+00f);\n";
    os << "    float e1 = exp2((o1 - m) * 1.442695022e+00f);\n";
    os << "    float e2 = exp2((o2 - m) * 1.442695022e+00f);\n";
    os << "    float e3 = exp2((o3 - m) * 1.442695022e+00f);\n";
    os << "    float e4 = exp2((o4 - m) * 1.442695022e+00f);\n";
    os << "    float inv = 1.0f / (e0 + e1 + e2 + e3 + e4);\n";
    os << "    bool clip = (px > 959u);\n";
    os << "    uint h0 = f32tof16(clip ? 0.0f : f16tof32(f32tof16(inv * e0)));\n";
    os << "    uint h1 = f32tof16(clip ? 0.0f : f16tof32(f32tof16(inv * e1)));\n";
    os << "    uint h2 = f32tof16(clip ? 0.0f : f16tof32(f32tof16(inv * e2)));\n";
    os << "    uint h3 = f32tof16(clip ? 0.0f : f16tof32(f32tof16(inv * e3)));\n";
    os << "    uint h4 = f32tof16(clip ? 0.0f : f16tof32(f32tof16(inv * e4)));\n";
    os << "    uint outOff = 11544u * (gy + 1u) + px * 12u + 12u + (gz << 5u);\n";
    os << "    ScratchBuffer.Store3(outOff, uint3(h0 | (h1 << 16u), h2 | (h3 << 16u), h4));\n";
    os << "}\n";
    return os.str();
}

static const char* kRdna2ConvInt8Extra = R"HLSL(
struct IM16 {
    int r0, r1, r2, r3, r4, r5, r6, r7;
    int r8, r9, r10, r11, r12, r13, r14, r15;
};

IM16 ZeroIAcc16() {
    IM16 m;
    m.r0=0; m.r1=0; m.r2=0; m.r3=0; m.r4=0; m.r5=0; m.r6=0; m.r7=0;
    m.r8=0; m.r9=0; m.r10=0; m.r11=0; m.r12=0; m.r13=0; m.r14=0; m.r15=0;
    return m;
}

float MaxAbsU8(uint4 u0, uint4 u1) {
    float16_t2 m0 = max(max(abs(U2H2(u0.x)), abs(U2H2(u0.y))), max(abs(U2H2(u0.z)), abs(U2H2(u0.w))));
    float16_t2 m1 = max(max(abs(U2H2(u1.x)), abs(U2H2(u1.y))), max(abs(U2H2(u1.z)), abs(U2H2(u1.w))));
    float16_t2 m = max(m0, m1);
    return float(max(m.x, m.y));
}

uint4 QuantU8ToI8(uint4 u0, uint4 u1, float invS) {
    float16_t2 hInv = float16_t2(float16_t(invS), float16_t(invS));
    int16_t2 a0 = int16_t2(round(U2H2(u0.x) * hInv));
    int16_t2 a1 = int16_t2(round(U2H2(u0.y) * hInv));
    int16_t2 a2 = int16_t2(round(U2H2(u0.z) * hInv));
    int16_t2 a3 = int16_t2(round(U2H2(u0.w) * hInv));
    int16_t2 b0 = int16_t2(round(U2H2(u1.x) * hInv));
    int16_t2 b1 = int16_t2(round(U2H2(u1.y) * hInv));
    int16_t2 b2 = int16_t2(round(U2H2(u1.z) * hInv));
    int16_t2 b3 = int16_t2(round(U2H2(u1.w) * hInv));
    return uint4(
        pack_s8(int4(a0.x, a0.y, a1.x, a1.y)),
        pack_s8(int4(a2.x, a2.y, a3.x, a3.y)),
        pack_s8(int4(b0.x, b0.y, b1.x, b1.y)),
        pack_s8(int4(b2.x, b2.y, b3.x, b3.y)));
}

void Dot4RowsI8(uint w0, uint w1, uint w2, uint w3, uint4 b,
                inout int c0, inout int c1, inout int c2, inout int c3) {
    uint4 a0 = InitializerBuffer.Load4(w0);
    uint4 a1 = InitializerBuffer.Load4(w1);
    uint4 a2 = InitializerBuffer.Load4(w2);
    uint4 a3 = InitializerBuffer.Load4(w3);
    c0 = dot4add_i8packed(a0.x, b.x, c0);
    c1 = dot4add_i8packed(a1.x, b.x, c1);
    c2 = dot4add_i8packed(a2.x, b.x, c2);
    c3 = dot4add_i8packed(a3.x, b.x, c3);
    c0 = dot4add_i8packed(a0.y, b.y, c0);
    c1 = dot4add_i8packed(a1.y, b.y, c1);
    c2 = dot4add_i8packed(a2.y, b.y, c2);
    c3 = dot4add_i8packed(a3.y, b.y, c3);
    c0 = dot4add_i8packed(a0.z, b.z, c0);
    c1 = dot4add_i8packed(a1.z, b.z, c1);
    c2 = dot4add_i8packed(a2.z, b.z, c2);
    c3 = dot4add_i8packed(a3.z, b.z, c3);
    c0 = dot4add_i8packed(a0.w, b.w, c0);
    c1 = dot4add_i8packed(a1.w, b.w, c1);
    c2 = dot4add_i8packed(a2.w, b.w, c2);
    c3 = dot4add_i8packed(a3.w, b.w, c3);
}

float MaxAbsU4(uint4 u0) {
    float16_t2 m = max(max(abs(U2H2(u0.x)), abs(U2H2(u0.y))), max(abs(U2H2(u0.z)), abs(U2H2(u0.w))));
    return float(max(m.x, m.y));
}

uint2 QuantU4ToI8(uint4 u0, float invS) {
    float16_t2 hInv = float16_t2(float16_t(invS), float16_t(invS));
    int16_t2 a0 = int16_t2(round(U2H2(u0.x) * hInv));
    int16_t2 a1 = int16_t2(round(U2H2(u0.y) * hInv));
    int16_t2 a2 = int16_t2(round(U2H2(u0.z) * hInv));
    int16_t2 a3 = int16_t2(round(U2H2(u0.w) * hInv));
    return uint2(
        pack_s8(int4(a0.x, a0.y, a1.x, a1.y)),
        pack_s8(int4(a2.x, a2.y, a3.x, a3.y)));
}

void Dot4RowsI8_8ch(uint w0, uint w1, uint w2, uint w3, uint2 b,
                    inout int c0, inout int c1, inout int c2, inout int c3) {
    uint2 a0 = InitializerBuffer.Load2(w0);
    uint2 a1 = InitializerBuffer.Load2(w1);
    uint2 a2 = InitializerBuffer.Load2(w2);
    uint2 a3 = InitializerBuffer.Load2(w3);
    c0 = dot4add_i8packed(a0.x, b.x, c0);
    c1 = dot4add_i8packed(a1.x, b.x, c1);
    c2 = dot4add_i8packed(a2.x, b.x, c2);
    c3 = dot4add_i8packed(a3.x, b.x, c3);
    c0 = dot4add_i8packed(a0.y, b.y, c0);
    c1 = dot4add_i8packed(a1.y, b.y, c1);
    c2 = dot4add_i8packed(a2.y, b.y, c2);
    c3 = dot4add_i8packed(a3.y, b.y, c3);
}

void Gemm16Int8_8ch(uint wAddr, uint2 b, inout IM16 c) {
    Dot4RowsI8_8ch(wAddr +   0u, wAddr +  16u, wAddr +  32u, wAddr +  48u, b, c.r0,  c.r1,  c.r2,  c.r3);
    Dot4RowsI8_8ch(wAddr +  64u, wAddr +  80u, wAddr +  96u, wAddr + 112u, b, c.r4,  c.r5,  c.r6,  c.r7);
    Dot4RowsI8_8ch(wAddr + 128u, wAddr + 144u, wAddr + 160u, wAddr + 176u, b, c.r8,  c.r9,  c.r10, c.r11);
    Dot4RowsI8_8ch(wAddr + 192u, wAddr + 208u, wAddr + 224u, wAddr + 240u, b, c.r12, c.r13, c.r14, c.r15);
}

void Gemm16Int8(uint wAddr, uint4 b, inout IM16 c) {
    Dot4RowsI8(wAddr +   0u, wAddr +  16u, wAddr +  32u, wAddr +  48u, b, c.r0,  c.r1,  c.r2,  c.r3);
    Dot4RowsI8(wAddr +  64u, wAddr +  80u, wAddr +  96u, wAddr + 112u, b, c.r4,  c.r5,  c.r6,  c.r7);
    Dot4RowsI8(wAddr + 128u, wAddr + 144u, wAddr + 160u, wAddr + 176u, b, c.r8,  c.r9,  c.r10, c.r11);
    Dot4RowsI8(wAddr + 192u, wAddr + 208u, wAddr + 224u, wAddr + 240u, b, c.r12, c.r13, c.r14, c.r15);
}

void DequantAdd16(uint scaleOff, float actScale, IM16 ia, inout WM16 c) {
    float4 s0 = asfloat(InitializerBuffer.Load4(scaleOff +  0u)) * actScale;
    float4 s1 = asfloat(InitializerBuffer.Load4(scaleOff + 16u)) * actScale;
    float4 s2 = asfloat(InitializerBuffer.Load4(scaleOff + 32u)) * actScale;
    float4 s3 = asfloat(InitializerBuffer.Load4(scaleOff + 48u)) * actScale;
    c.r0  += float(ia.r0)  * s0.x; c.r1  += float(ia.r1)  * s0.y; c.r2  += float(ia.r2)  * s0.z; c.r3  += float(ia.r3)  * s0.w;
    c.r4  += float(ia.r4)  * s1.x; c.r5  += float(ia.r5)  * s1.y; c.r6  += float(ia.r6)  * s1.z; c.r7  += float(ia.r7)  * s1.w;
    c.r8  += float(ia.r8)  * s2.x; c.r9  += float(ia.r9)  * s2.y; c.r10 += float(ia.r10) * s2.z; c.r11 += float(ia.r11) * s2.w;
    c.r12 += float(ia.r12) * s3.x; c.r13 += float(ia.r13) * s3.y; c.r14 += float(ia.r14) * s3.z; c.r15 += float(ia.r15) * s3.w;
}

void AccScaledI16(float actScale, IM16 ia, inout WM16 c) {
    c.r0  += float(ia.r0)  * actScale; c.r1  += float(ia.r1)  * actScale; c.r2  += float(ia.r2)  * actScale; c.r3  += float(ia.r3)  * actScale;
    c.r4  += float(ia.r4)  * actScale; c.r5  += float(ia.r5)  * actScale; c.r6  += float(ia.r6)  * actScale; c.r7  += float(ia.r7)  * actScale;
    c.r8  += float(ia.r8)  * actScale; c.r9  += float(ia.r9)  * actScale; c.r10 += float(ia.r10) * actScale; c.r11 += float(ia.r11) * actScale;
    c.r12 += float(ia.r12) * actScale; c.r13 += float(ia.r13) * actScale; c.r14 += float(ia.r14) * actScale; c.r15 += float(ia.r15) * actScale;
}

void ApplyWeightScaleAdd16(uint scaleOff, WM16 rowAcc, inout WM16 c) {
    float4 s0 = asfloat(InitializerBuffer.Load4(scaleOff +  0u));
    float4 s1 = asfloat(InitializerBuffer.Load4(scaleOff + 16u));
    float4 s2 = asfloat(InitializerBuffer.Load4(scaleOff + 32u));
    float4 s3 = asfloat(InitializerBuffer.Load4(scaleOff + 48u));
    c.r0  += rowAcc.r0  * s0.x; c.r1  += rowAcc.r1  * s0.y; c.r2  += rowAcc.r2  * s0.z; c.r3  += rowAcc.r3  * s0.w;
    c.r4  += rowAcc.r4  * s1.x; c.r5  += rowAcc.r5  * s1.y; c.r6  += rowAcc.r6  * s1.z; c.r7  += rowAcc.r7  * s1.w;
    c.r8  += rowAcc.r8  * s2.x; c.r9  += rowAcc.r9  * s2.y; c.r10 += rowAcc.r10 * s2.z; c.r11 += rowAcc.r11 * s2.w;
    c.r12 += rowAcc.r12 * s3.x; c.r13 += rowAcc.r13 * s3.y; c.r14 += rowAcc.r14 * s3.z; c.r15 += rowAcc.r15 * s3.w;
}

float MaxAbsAcc16(WM16 c) {
    float4 v0 = max(abs(float4(c.r0, c.r1, c.r2, c.r3)), abs(float4(c.r4, c.r5, c.r6, c.r7)));
    float4 v1 = max(abs(float4(c.r8, c.r9, c.r10, c.r11)), abs(float4(c.r12, c.r13, c.r14, c.r15)));
    float4 m = max(v0, v1);
    float2 m2 = max(m.xy, m.zw);
    return max(m2.x, m2.y);
}

uint4 QuantAcc16ToI8(WM16 c, float invS) {
    uint p0 = pack_s8(int4(round(float4(c.r0,  c.r1,  c.r2,  c.r3)  * invS)));
    uint p1 = pack_s8(int4(round(float4(c.r4,  c.r5,  c.r6,  c.r7)  * invS)));
    uint p2 = pack_s8(int4(round(float4(c.r8,  c.r9,  c.r10, c.r11) * invS)));
    uint p3 = pack_s8(int4(round(float4(c.r12, c.r13, c.r14, c.r15) * invS)));
    return uint4(p0, p1, p2, p3);
}

void StoreScratchI8(uint byteOff, uint lane, WM16 c) {
    uint base = byteOff + lane * 32u;
    float m = MaxAbsAcc16(c);
    float invS = (m > 1e-12f) ? (126.5f / m) : 0.0f;
    float s = m * (1.0f / 126.5f);
    ScratchBuffer.Store4(base, QuantAcc16ToI8(c, invS));
    ScratchBuffer.Store(base + 16u, asuint(s));
}

WM16 LoadScratchI8AsAcc16(uint byteOff, uint lane) {
    uint base = byteOff + lane * 32u;
    uint4 q = ScratchBuffer.Load4(base);
    float s = asfloat(ScratchBuffer.Load(base + 16u));
    WM16 o;
    o.r0  = float(asint(q.x << 24u) >> 24) * s; o.r1  = float(asint(q.x << 16u) >> 24) * s;
    o.r2  = float(asint(q.x <<  8u) >> 24) * s; o.r3  = float(asint(q.x)        >> 24) * s;
    o.r4  = float(asint(q.y << 24u) >> 24) * s; o.r5  = float(asint(q.y << 16u) >> 24) * s;
    o.r6  = float(asint(q.y <<  8u) >> 24) * s; o.r7  = float(asint(q.y)        >> 24) * s;
    o.r8  = float(asint(q.z << 24u) >> 24) * s; o.r9  = float(asint(q.z << 16u) >> 24) * s;
    o.r10 = float(asint(q.z <<  8u) >> 24) * s; o.r11 = float(asint(q.z)        >> 24) * s;
    o.r12 = float(asint(q.w << 24u) >> 24) * s; o.r13 = float(asint(q.w << 16u) >> 24) * s;
    o.r14 = float(asint(q.w <<  8u) >> 24) * s; o.r15 = float(asint(q.w)        >> 24) * s;
    return o;
}

void Conv2x2TapsInt8(uint o00, uint o01, uint o10, uint o11, uint stride, uint lane,
                     uint wIc, uint sIc, inout WM16 c) {
    uint lo = lane * stride;
    uint4 u00_0 = ScratchBuffer.Load4(o00 + lo); uint4 u00_1 = ScratchBuffer.Load4(o00 + lo + 16u);
    uint4 u01_0 = ScratchBuffer.Load4(o01 + lo); uint4 u01_1 = ScratchBuffer.Load4(o01 + lo + 16u);
    uint4 u10_0 = ScratchBuffer.Load4(o10 + lo); uint4 u10_1 = ScratchBuffer.Load4(o10 + lo + 16u);
    uint4 u11_0 = ScratchBuffer.Load4(o11 + lo); uint4 u11_1 = ScratchBuffer.Load4(o11 + lo + 16u);
    float m = max(max(MaxAbsU8(u00_0, u00_1), MaxAbsU8(u01_0, u01_1)),
                  max(MaxAbsU8(u10_0, u10_1), MaxAbsU8(u11_0, u11_1)));
    float invS = (m > 1e-12f) ? (127.0f / m) : 0.0f;
    float actS = m * (1.0f / 127.0f);
    IM16 ia = ZeroIAcc16();
    Gemm16Int8(wIc +   0u, QuantU8ToI8(u00_0, u00_1, invS), ia);
    Gemm16Int8(wIc + 256u, QuantU8ToI8(u01_0, u01_1, invS), ia);
    Gemm16Int8(wIc + 512u, QuantU8ToI8(u10_0, u10_1, invS), ia);
    Gemm16Int8(wIc + 768u, QuantU8ToI8(u11_0, u11_1, invS), ia);
    DequantAdd16(sIc, actS, ia, c);
}

// --- Static-Scale PTQ (v6) saturating helpers (zero dynamic barriers, folded actScale) ---
uint4 QuantClampU8ToI8(uint4 u0, uint4 u1, float invS) {
    float16_t2 hInv = float16_t2(float16_t(invS), float16_t(invS));
    float16_t2 lo = float16_t2(-127.0h, -127.0h), hi = float16_t2(127.0h, 127.0h);
    int16_t2 a0 = int16_t2(clamp(round(U2H2(u0.x) * hInv), lo, hi));
    int16_t2 a1 = int16_t2(clamp(round(U2H2(u0.y) * hInv), lo, hi));
    int16_t2 a2 = int16_t2(clamp(round(U2H2(u0.z) * hInv), lo, hi));
    int16_t2 a3 = int16_t2(clamp(round(U2H2(u0.w) * hInv), lo, hi));
    int16_t2 b0 = int16_t2(clamp(round(U2H2(u1.x) * hInv), lo, hi));
    int16_t2 b1 = int16_t2(clamp(round(U2H2(u1.y) * hInv), lo, hi));
    int16_t2 b2 = int16_t2(clamp(round(U2H2(u1.z) * hInv), lo, hi));
    int16_t2 b3 = int16_t2(clamp(round(U2H2(u1.w) * hInv), lo, hi));
    return uint4(
        pack_s8(int4(a0.x, a0.y, a1.x, a1.y)),
        pack_s8(int4(a2.x, a2.y, a3.x, a3.y)),
        pack_s8(int4(b0.x, b0.y, b1.x, b1.y)),
        pack_s8(int4(b2.x, b2.y, b3.x, b3.y)));
}

uint4 QuantClampAcc16ToI8(WM16 c, float invS) {
    uint p0 = pack_s8(int4(clamp(round(float4(c.r0,  c.r1,  c.r2,  c.r3)  * invS), -127.0f, 127.0f)));
    uint p1 = pack_s8(int4(clamp(round(float4(c.r4,  c.r5,  c.r6,  c.r7)  * invS), -127.0f, 127.0f)));
    uint p2 = pack_s8(int4(clamp(round(float4(c.r8,  c.r9,  c.r10, c.r11) * invS), -127.0f, 127.0f)));
    uint p3 = pack_s8(int4(clamp(round(float4(c.r12, c.r13, c.r14, c.r15) * invS), -127.0f, 127.0f)));
    return uint4(p0, p1, p2, p3);
}

void DequantAdd16Static(uint scaleOff, IM16 ia, inout WM16 c) {
    float4 s0 = asfloat(InitializerBuffer.Load4(scaleOff +  0u));
    float4 s1 = asfloat(InitializerBuffer.Load4(scaleOff + 16u));
    float4 s2 = asfloat(InitializerBuffer.Load4(scaleOff + 32u));
    float4 s3 = asfloat(InitializerBuffer.Load4(scaleOff + 48u));
    c.r0  += float(ia.r0)  * s0.x; c.r1  += float(ia.r1)  * s0.y; c.r2  += float(ia.r2)  * s0.z; c.r3  += float(ia.r3)  * s0.w;
    c.r4  += float(ia.r4)  * s1.x; c.r5  += float(ia.r5)  * s1.y; c.r6  += float(ia.r6)  * s1.z; c.r7  += float(ia.r7)  * s1.w;
    c.r8  += float(ia.r8)  * s2.x; c.r9  += float(ia.r9)  * s2.y; c.r10 += float(ia.r10) * s2.z; c.r11 += float(ia.r11) * s2.w;
    c.r12 += float(ia.r12) * s3.x; c.r13 += float(ia.r13) * s3.y; c.r14 += float(ia.r14) * s3.z; c.r15 += float(ia.r15) * s3.w;
}

void StoreScratchI8Static(uint byteOff, uint lane, WM16 c, float invS) {
    ScratchBuffer.Store4(byteOff + lane * 32u, QuantClampAcc16ToI8(c, invS));
}

WM16 LoadScratchI8StaticAsAcc16(uint byteOff, uint lane, float actS) {
    uint4 q = ScratchBuffer.Load4(byteOff + lane * 32u);
    WM16 o;
    o.r0  = float(asint(q.x << 24u) >> 24) * actS; o.r1  = float(asint(q.x << 16u) >> 24) * actS;
    o.r2  = float(asint(q.x <<  8u) >> 24) * actS; o.r3  = float(asint(q.x)        >> 24) * actS;
    o.r4  = float(asint(q.y << 24u) >> 24) * actS; o.r5  = float(asint(q.y << 16u) >> 24) * actS;
    o.r6  = float(asint(q.y <<  8u) >> 24) * actS; o.r7  = float(asint(q.y)        >> 24) * actS;
    o.r8  = float(asint(q.z << 24u) >> 24) * actS; o.r9  = float(asint(q.z << 16u) >> 24) * actS;
    o.r10 = float(asint(q.z <<  8u) >> 24) * actS; o.r11 = float(asint(q.z)        >> 24) * actS;
    o.r12 = float(asint(q.w << 24u) >> 24) * actS; o.r13 = float(asint(q.w << 16u) >> 24) * actS;
    o.r14 = float(asint(q.w <<  8u) >> 24) * actS; o.r15 = float(asint(q.w)        >> 24) * actS;
    return o;
}
)HLSL";

static std::string gen154_int8(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(154, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A 2-Wave Shared-LDS 3x3 Conv for mlfi_4k_pass154\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared uint sTileQ0[4][35];\ngroupshared uint sTileQ1[2][35];\ngroupshared float sActS[2];\n\n[WaveSize(32)]\n[numthreads(32, 1, 2)]\n";
    os << "void mlfi_4k_pass154(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint oc = (gz << 1u) + z;\n";
    os << "    WM16 c = LoadBiasAcc16(10372992u + (oc << 6u));\n";
    os << "    uint xBase = gx * 1536u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 4608u;\n";
    os << "    uint sBase = " << tl->dstScaleOff << "u + oc * 384u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint row = 46176u * (gy + dy) + xBase;\n";
    os << "        uint wRow = wBase + dy * 768u;\n";
    os << "        uint sRow = sBase + dy * 64u;\n";
    os << "        if (z == 0u) {\n";
    os << "            uint sOff = row + lane * 48u;\n";
    os << "            uint4 u0 = ScratchBuffer.Load4(sOff);\n";
    os << "            uint4 u1 = ScratchBuffer.Load4(sOff + 16u);\n";
    os << "            float myMax = MaxAbsU8(u0, u1);\n";
    os << "            uint4 e0 = uint4(0,0,0,0), e1 = uint4(0,0,0,0);\n";
    os << "            if (lane < 2u) {\n";
    os << "                uint eOff = row + (32u + lane) * 48u;\n";
    os << "                e0 = ScratchBuffer.Load4(eOff);\n";
    os << "                e1 = ScratchBuffer.Load4(eOff + 16u);\n";
    os << "                myMax = max(myMax, MaxAbsU8(e0, e1));\n";
    os << "            }\n";
    os << "            float rowMax = WaveActiveMax(myMax);\n";
    os << "            float safeMax = max(rowMax, 0.0026f);\n";
    os << "            float invS = (rowMax > 1e-12f) ? (126.5f / safeMax) : 0.0f;\n";
    os << "            if (lane == 0u) sActS[0] = (rowMax > 1e-12f) ? (safeMax * (1.0f / 126.5f)) : 0.0f;\n";
    os << "            uint4 q = QuantU8ToI8(u0, u1, invS);\n";
    os << "            sTileQ0[0][lane] = q.x; sTileQ0[1][lane] = q.y; sTileQ0[2][lane] = q.z; sTileQ0[3][lane] = q.w;\n";
    os << "            if (lane < 2u) {\n";
    os << "                uint4 qe = QuantU8ToI8(e0, e1, invS);\n";
    os << "                uint ep = 32u + lane;\n";
    os << "                sTileQ0[0][ep] = qe.x; sTileQ0[1][ep] = qe.y; sTileQ0[2][ep] = qe.z; sTileQ0[3][ep] = qe.w;\n";
    os << "            }\n";
    os << "        } else {\n";
    os << "            uint sOff = row + 32u + lane * 48u;\n";
    os << "            uint4 u0 = ScratchBuffer.Load4(sOff);\n";
    os << "            float myMax = MaxAbsU4(u0);\n";
    os << "            uint4 e0 = uint4(0,0,0,0);\n";
    os << "            if (lane < 2u) {\n";
    os << "                uint eOff = row + 32u + (32u + lane) * 48u;\n";
    os << "                e0 = ScratchBuffer.Load4(eOff);\n";
    os << "                myMax = max(myMax, MaxAbsU4(e0));\n";
    os << "            }\n";
    os << "            float rowMax = WaveActiveMax(myMax);\n";
    os << "            float safeMax = max(rowMax, 0.0026f);\n";
    os << "            float invS = (rowMax > 1e-12f) ? (126.5f / safeMax) : 0.0f;\n";
    os << "            if (lane == 0u) sActS[1] = (rowMax > 1e-12f) ? (safeMax * (1.0f / 126.5f)) : 0.0f;\n";
    os << "            uint2 q = QuantU4ToI8(u0, invS);\n";
    os << "            sTileQ1[0][lane] = q.x; sTileQ1[1][lane] = q.y;\n";
    os << "            if (lane < 2u) {\n";
    os << "                uint2 qe = QuantU4ToI8(e0, invS);\n";
    os << "                uint ep = 32u + lane;\n";
    os << "                sTileQ1[0][ep] = qe.x; sTileQ1[1][ep] = qe.y;\n";
    os << "            }\n";
    os << "        }\n";
    os << "        GroupMemoryBarrierWithGroupSync();\n";
    os << "        {\n";
    os << "            IM16 ia = ZeroIAcc16();\n";
    os << "            [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                uint p = lane + dx;\n";
    os << "                uint4 q = uint4(sTileQ0[0][p], sTileQ0[1][p], sTileQ0[2][p], sTileQ0[3][p]);\n";
    os << "                Gemm16Int8(wRow + dx * 256u, q, ia);\n";
    os << "            }\n";
    os << "            DequantAdd16(sRow, sActS[0], ia, c);\n";
    os << "        }\n";
    os << "        {\n";
    os << "            IM16 ia = ZeroIAcc16();\n";
    os << "            uint wIc1 = wRow + 2304u;\n";
    os << "            [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                uint p = lane + dx;\n";
    os << "                uint2 q = uint2(sTileQ1[0][p], sTileQ1[1][p]);\n";
    os << "                Gemm16Int8_8ch(wIc1 + dx * 256u, q, ia);\n";
    os << "            }\n";
    os << "            DequantAdd16(sRow + 192u, sActS[1], ia, c);\n";
    os << "        }\n";
    os << "        if (dy < 2u) GroupMemoryBarrierWithGroupSync();\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[73u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 25027392u + 30784u * (gy + 1u) + ((gx << 10u) | 32u) + oc * 16684928u;\n";
    os << "    StoreScratch16(outRow, lane, MaskZeroAcc16(ReluAcc16(c), oob));\n";
    os << "}\n";
    return os.str();
}

static std::string gen156_int8(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(156, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A Multi-Wave 2x2 Stride-2 Conv for mlfi_4k_pass156\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass156(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;\n";
    os << "    uint oc = gz * 3u + WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = LoadBiasAcc16(10385408u + oc * 64u);\n";
    os << "    uint y0 = (gy << 1u) | 1u;\n";
    os << "    uint x0 = (gx << 11u) | 32u;\n";
    os << "    uint r0 = 30784u * y0 + x0, r1 = 30784u * (y0 + 1u) + x0;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 2048u;\n";
    os << "    uint sBase = " << tl->dstScaleOff << "u + oc * 128u;\n";
    os << "    [loop] for (uint ic = 0u; ic < 2u; ++ic) {\n";
    os << "        uint pl = (ic == 0u ? 25027392u : 41712320u);\n";
    os << "        Conv2x2TapsInt8(r0 + pl, r0 + pl + 32u, r1 + pl, r1 + pl + 32u, 64u, lane, wBase + ic * 1024u, sBase + ic * 64u, c);\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[74u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 7712u * (gy + 1u) + ((gx << 9u) | 16u) + oc * 2097664u;\n";
    os << "    StoreScratch16(ScrFp16(outRow), lane, MaskZeroAcc16(c, oob));\n";
    os << "}\n";
    return os.str();
}

static std::string gen166_int8(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(166, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A Multi-Wave 2x2 Stride-2 Conv for mlfi_4k_pass166\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass166(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;\n";
    os << "    uint oc = (gz << 2u) + WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = LoadBiasAcc16(10447104u + oc * 64u);\n";
    os << "    uint y0 = (gy << 1u) | 1u;\n";
    os << "    uint x0 = (gx << 10u) | 16u;\n";
    os << "    uint r0 = 7712u * y0 + x0, r1 = 7712u * (y0 + 1u) + x0;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 3072u;\n";
    os << "    uint sBase = " << tl->dstScaleOff << "u + oc * 192u;\n";
    os << "    [loop] for (uint ic = 0u; ic < 3u; ++ic) {\n";
    os << "        uint pl = ic * 2097664u;\n";
    os << "        Conv2x2TapsInt8(ScrFp16(r0 + pl), ScrFp16(r0 + pl + 16u), ScrFp16(r1 + pl), ScrFp16(r1 + pl + 16u), 64u, lane, wBase + ic * 1024u, sBase + ic * 64u, c);\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[79u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 6292992u + 4128u * (gy + 1u) + ((gx << 9u) | 16u) + oc * 565536u;\n";
    os << "    StoreScratch16(ScrFp16(outRow), lane, MaskZeroAcc16(c, oob));\n";
    os << "}\n";
    return os.str();
}

static std::string genPlanar3x3_int8(const PlanarConv3x3& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    uint32_t wOcStride = (uint32_t)p.nIc * 2304u;
    uint32_t sOcStride = (uint32_t)p.nIc * 192u;
    std::ostringstream os;
    os << "// Experimental INT8 DP4A Shared-LDS Multi-Wave-OC(" << p.nOc << ") 3x3 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared uint4 sTileQ[34];\ngroupshared float sWaveMax[2];\n\n[WaveSize(32)]\n[numthreads(32, 1, " << p.nOc << ")]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint oc = gz * " << p.nOc << "u + z;\n";
    os << "    WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + oc * 64u);\n";
    os << "    uint row0 = " << p.rowStride << "u * gy + (gx << 10u);\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * " << wOcStride << "u;\n";
    os << "    uint sBase = " << tl->dstScaleOff << "u + oc * " << sOcStride << "u;\n";
    os << "    uint pIdx = (z << 5u) + lane;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint row = row0 + dy * " << p.rowStride << "u + " << p.inBase << "u;\n";
    os << "        uint wDy = wBase + dy * 768u;\n";
    os << "        uint sDy = sBase + dy * 64u;\n";
    os << "        [loop] for (uint ic = 0u; ic < " << p.nIc << "u; ++ic) {\n";
    os << "            uint sIc = row + ic * " << p.planeStride << "u;\n";
    os << "            uint4 u0 = uint4(0,0,0,0), u1 = uint4(0,0,0,0);\n";
    os << "            float myMax = 0.0f;\n";
    os << "            if (pIdx < 34u) {\n";
    os << "                uint sOff = sIc + pIdx * 32u;\n";
    os << "                u0 = ScratchBuffer.Load4(sOff);\n";
    os << "                u1 = ScratchBuffer.Load4(sOff + 16u);\n";
    os << "                myMax = MaxAbsU8(u0, u1);\n";
    os << "            }\n";
    os << "            if (z < 2u) {\n";
    os << "                float wMax = WaveActiveMax(myMax);\n";
    os << "                if (lane == 0u) sWaveMax[z] = wMax;\n";
    os << "            }\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            float rowMax = max(sWaveMax[0], sWaveMax[1]);\n";
    os << "            float safeMax = max(rowMax, 0.0026f);\n";
    os << "            float invS = (rowMax > 1e-12f) ? (126.5f / safeMax) : 0.0f;\n";
    os << "            float actS = (rowMax > 1e-12f) ? (safeMax * (1.0f / 126.5f)) : 0.0f;\n";
    os << "            if (pIdx < 34u) sTileQ[pIdx] = QuantU8ToI8(u0, u1, invS);\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            IM16 ia = ZeroIAcc16();\n";
    os << "            uint wIc = wDy + ic * 2304u;\n";
    os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                Gemm16Int8(wIc + dx * 256u, sTileQ[lane + dx], ia);\n";
    os << "            }\n";
    os << "            DequantAdd16(sDy + ic * 192u, actS, ia, c);\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "        }\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = " << p.outBase << "u + row0 + " << p.rowStride << "u + 32u + oc * " << p.planeStride << "u;\n";
    os << "    StoreScratch16(outRow, lane, MaskZeroAcc16(LeakyRelu02Acc16(c), oob));\n";
    os << "}\n";
    return os.str();
}

static std::string genStride2_int8(const Stride2Conv2x2& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A Multi-Wave-OC(" << p.nOc << ") Stride-2 2x2 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\n[WaveSize(32)]\n[numthreads(32, 1, " << p.nOc << ")]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;\n";
    os << "    uint oc = gz * " << p.nOc << "u + WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + oc * 64u);\n";
    os << "    uint y0 = (gy << 1u) | 1u;\n";
    os << "    uint x0 = (gx << 12u) | 64u;\n";
    os << "    uint r0 = " << p.inRowStride << "u * y0 + x0 + " << p.inBase << "u;\n";
    os << "    uint r1 = " << p.inRowStride << "u * (y0 + 1u) + x0 + " << p.inBase << "u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 2048u;\n";
    os << "    uint sBase = " << tl->dstScaleOff << "u + oc * 128u;\n";
    os << "    [loop] for (uint ic = 0u; ic < 2u; ++ic) {\n";
    os << "        uint icOff = ic * 32u;\n";
    os << "        Conv2x2TapsInt8(r0 + icOff, r0 + 64u + icOff, r1 + icOff, r1 + 64u + icOff, 128u, lane, wBase + ic * 1024u, sBase + ic * 64u, c);\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = " << p.outBase << "u + " << p.outRowStride << "u * (gy + 1u) + ((gx << 10u) | 32u) + oc * " << p.outPlaneStride << "u;\n";
    os << "    StoreScratch16(outRow, lane, MaskZeroAcc16(LeakyRelu02Acc16(c), oob));\n";
    os << "}\n";
    return os.str();
}

static std::string gen186_int8(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(186, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A 0-BC 4-Wave Shared-LDS 2x2 Upsample for mlfi_4k_pass186\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared uint sInQ[3][4][33];\ngroupshared float sMax[3][33];\ngroupshared float sScale[33];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass186(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, sub = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint inOff = 7712u * (gy + 1u) + ((gx << 8u) | 16u) + 6292992u;\n";
    os << "    uint4 u0 = uint4(0,0,0,0), u1 = uint4(0,0,0,0);\n";
    os << "    if (sub < 3u) {\n";
    os << "        uint bOff = ScrFp16(inOff + sub * 2097664u) + lane * 32u;\n";
    os << "        u0 = ScratchBuffer.Load4(bOff);\n";
    os << "        u1 = ScratchBuffer.Load4(bOff + 16u);\n";
    os << "        sMax[sub][lane] = MaxAbsU8(u0, u1);\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    {\n";
    os << "        float gMax = max(sMax[0][lane], max(sMax[1][lane], sMax[2][lane]));\n";
    os << "        float safeMax = max(gMax, 0.0026f);\n";
    os << "        float invS = (gMax > 1e-12f) ? (126.5f / safeMax) : 0.0f;\n";
    os << "        if (sub < 3u) {\n";
    os << "            uint4 q = QuantU8ToI8(u0, u1, invS);\n";
    os << "            sInQ[sub][0][lane] = q.x; sInQ[sub][1][lane] = q.y; sInQ[sub][2][lane] = q.z; sInQ[sub][3][lane] = q.w;\n";
    os << "        }\n";
    os << "        if (sub == 0u) sScale[lane] = (gMax > 1e-12f) ? (safeMax * (1.0f / 126.5f)) : 0.0f;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    uint g = (gz << 2u) + sub;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + g * 768u;\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    [loop] for (uint ic = 0u; ic < 3u; ++ic) {\n";
    os << "        uint4 q = uint4(sInQ[ic][0][lane], sInQ[ic][1][lane], sInQ[ic][2][lane], sInQ[ic][3][lane]);\n";
    os << "        Gemm16Int8(wBase + ic * 256u, q, ia);\n";
    os << "    }\n";
    os << "    WM16 a = LoadBiasAcc16(10647680u + (gz << 6u));\n";
    os << "    DequantAdd16(" << tl->dstScaleOff << "u + g * 64u, sScale[lane], ia, a);\n";
    os << "    uint4 tsz = tensorSizes[89u];\n";
    os << "    bool inGrid = (lane < 16u) || (((gx + 1u) << 5u) < tsz.x);\n";
    os << "    if (inGrid) {\n";
    os << "        uint px = ((gx << 5u) + (lane << 1u)) | (sub >> 1u);\n";
    os << "        uint py = (gy << 1u) + (sub & 1u);\n";
    os << "        bool oob = (px >= tsz.x) || (py >= tsz.y);\n";
    os << "        uint outOff = 12585984u + gz * 16684928u + 30784u * (py + 1u) + ((gx << 10u) | 32u) + ((sub >> 1u) * 32u);\n";
    os << "        StoreScratch16_s(outOff, 64u, lane, MaskZeroAcc16(a, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genUpsample2x2_int8(const Upsample2x2& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    uint32_t wSubStride = (uint32_t)p.nIc * 256u;
    std::ostringstream os;
    os << "// Experimental INT8 DP4A 4-Wave Shared-LDS 2x2 Upsample for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared uint4 sIn[" << p.nIc << "][32][2];\ngroupshared float sMax[4][32];\ngroupshared float sScale[32];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, sub = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint inBase = " << p.inBase << "u + " << p.inRowStride << "u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "    float myMax = 0.0f;\n";
    os << "    [loop] for (uint ic = sub; ic < " << p.nIc << "u; ic += 4u) {\n";
    os << "        uint bOff = inBase + ic * " << p.inPlaneStride << "u + lane * 32u;\n";
    os << "        uint4 u0 = ScratchBuffer.Load4(bOff);\n";
    os << "        uint4 u1 = ScratchBuffer.Load4(bOff + 16u);\n";
    os << "        sIn[ic][lane][0] = u0;\n";
    os << "        sIn[ic][lane][1] = u1;\n";
    os << "        myMax = max(myMax, MaxAbsU8(u0, u1));\n";
    os << "    }\n";
    os << "    sMax[sub][lane] = myMax;\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    {\n";
    os << "        float gMax = max(max(sMax[0][lane], sMax[1][lane]), max(sMax[2][lane], sMax[3][lane]));\n";
    os << "        float safeMax = max(gMax, 0.0026f);\n";
    os << "        float invS = (gMax > 1e-12f) ? (126.5f / safeMax) : 0.0f;\n";
    os << "        if (sub == 0u) sScale[lane] = (gMax > 1e-12f) ? (safeMax * (1.0f / 126.5f)) : 0.0f;\n";
    os << "        [loop] for (uint ic = sub; ic < " << p.nIc << "u; ic += 4u) {\n";
    os << "            sIn[ic][lane][0] = QuantU8ToI8(sIn[ic][lane][0], sIn[ic][lane][1], invS);\n";
    os << "        }\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    uint g = (gz << 2u) + sub;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + g * " << wSubStride << "u;\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    [loop] for (uint ic = 0u; ic < " << p.nIc << "u; ++ic) {\n";
    os << "        Gemm16Int8(wBase + ic * 256u, sIn[ic][lane][0], ia);\n";
    os << "    }\n";
    os << "    WM16 a = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "    DequantAdd16(" << tl->dstScaleOff << "u + g * 64u, sScale[lane], ia, a);\n";
    os << "    a = LeakyRelu02Acc16(a);\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    bool inGrid = (lane < 16u) || (((gx + 1u) << 5u) < tsz.x);\n";
    os << "    if (inGrid) {\n";
    os << "        uint px = ((gx << 5u) + (lane << 1u)) | (sub >> 1u);\n";
    os << "        uint py = (gy << 1u) + (sub & 1u);\n";
    os << "        bool oob = (px >= tsz.x) || (py >= tsz.y);\n";
    os << "        uint outOff = " << p.outBase << "u + " << p.outPlaneStride << "u * gz + " << p.outRowStride << "u * (py + 1u) + ((gx << 10u) | 32u) + ((sub >> 1u) * 32u);\n";
    os << "        StoreScratch16_s(outOff, 64u, lane, MaskZeroAcc16(a, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genRes48_int8(const ResBlock48& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A v2 Multi-OC(3) Shared-LDS (9x Reuse, 0 Split-K!) 48->48 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared uint4 sTileQ[34];\ngroupshared float sWaveMax[2];\n\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    if (_gid.z != 0u) return;\n";
    os << "    uint gx = _gid.x, gy = _gid.y, lane = _gtid.x & 31u, oc = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + (oc << 6u));\n";
    os << "    uint row0 = 4160u * gy + (gx << 10u) + " << p.inBase << "u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 6912u;\n";
    os << "    uint sBase = " << tl->dstScaleOff << "u + oc * 576u;\n";
    os << "    uint pIdx = (oc << 5u) + lane;\n";
    os << "    [loop] for (uint ic = 0u; ic < 3u; ++ic) {\n";
    os << "        uint sIc = row0 + ic * 307840u;\n";
    os << "        uint wIc = wBase + ic * 2304u;\n";
    os << "        uint scIc = sBase + ic * 192u;\n";
    os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "            uint sRow = sIc + dy * 4160u;\n";
    os << "            uint4 u0 = uint4(0,0,0,0), u1 = uint4(0,0,0,0);\n";
    os << "            float myMax = 0.0f;\n";
    os << "            if (pIdx < 34u) {\n";
    os << "                uint sOff = sRow + pIdx * 32u;\n";
    os << "                u0 = ScratchBuffer.Load4(sOff);\n";
    os << "                u1 = ScratchBuffer.Load4(sOff + 16u);\n";
    os << "                myMax = MaxAbsU8(u0, u1);\n";
    os << "            }\n";
    os << "            if (oc < 2u) {\n";
    os << "                float wMax = WaveActiveMax(myMax);\n";
    os << "                if (lane == 0u) sWaveMax[oc] = wMax;\n";
    os << "            }\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            float rowMax = max(sWaveMax[0], sWaveMax[1]);\n";
    os << "            float safeMax = max(rowMax, 0.0026f);\n";
    os << "            float invS = (rowMax > 1e-12f) ? (126.5f / safeMax) : 0.0f;\n";
    os << "            float actS = (rowMax > 1e-12f) ? (safeMax * (1.0f / 126.5f)) : 0.0f;\n";
    os << "            if (pIdx < 34u) sTileQ[pIdx] = QuantU8ToI8(u0, u1, invS);\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            IM16 ia = ZeroIAcc16();\n";
    os << "            uint wRow = wIc + dy * 768u;\n";
    os << "            [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                Gemm16Int8(wRow + dx * 256u, sTileQ[lane + dx], ia);\n";
    os << "            }\n";
    os << "            DequantAdd16(scIc + dy * 64u, actS, ia, c);\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "        }\n";
    os << "    }\n";
    os << "    uint centerRel = 307840u * oc + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    os << "    c = LeakyRelu02Acc16(AddAcc16(c, LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    os << "}\n";
    return os.str();
}

static std::string genConv32_int8(const Conv32& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A 4-Wave Shared-Row-LDS 32->32 3x3 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared float g_splitK[1024];\ngroupshared uint4 sRowQ[2][34];\ngroupshared float sWaveMax[2][2];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint ocRel = z & 1u, kz = z >> 1u;\n";
    os << "    uint oc = (gz << 1u) + ocRel;\n";
    os << "    WM16 c = ZeroAcc16();\n";
    if (!p.interleaved) {
        os << "    uint sIc = 8256u * gy + (gx << 10u) + " << p.inBase << "u + kz * 1205376u;\n";
    } else {
        os << "    uint sIc = 16512u * gy + (gx << 11u) + " << p.inBase << "u + (kz << 5u);\n";
    }
    os << "    uint wIc = " << tl->dstWeightOff << "u + oc * 4608u + kz * 2304u;\n";
    os << "    uint scIc = " << tl->dstScaleOff << "u + oc * 384u + kz * 192u;\n";
    os << "    uint pIdx = (ocRel << 5u) + lane;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    if (!p.interleaved) {
        os << "        uint sRow = sIc + dy * 8256u;\n";
        os << "        uint pixStride = 32u;\n";
    } else {
        os << "        uint sRow = sIc + dy * 16512u;\n";
        os << "        uint pixStride = 64u;\n";
    }
    os << "        uint4 u0 = uint4(0,0,0,0), u1 = uint4(0,0,0,0);\n";
    os << "        float myMax = 0.0f;\n";
    os << "        if (pIdx < 34u) {\n";
    os << "            uint sOff = sRow + pIdx * pixStride;\n";
    os << "            u0 = ScratchBuffer.Load4(sOff);\n";
    os << "            u1 = ScratchBuffer.Load4(sOff + 16u);\n";
    os << "            myMax = MaxAbsU8(u0, u1);\n";
    os << "        }\n";
    os << "        float wMax = WaveActiveMax(myMax);\n";
    os << "        if (lane == 0u) sWaveMax[kz][ocRel] = wMax;\n";
    os << "        GroupMemoryBarrierWithGroupSync();\n";
    os << "        float rowMax = max(sWaveMax[kz][0], sWaveMax[kz][1]);\n";
    os << "        float safeMax = max(rowMax, 0.0026f);\n";
    os << "        float invS = (rowMax > 1e-12f) ? (126.5f / safeMax) : 0.0f;\n";
    os << "        float actS = (rowMax > 1e-12f) ? (safeMax * (1.0f / 126.5f)) : 0.0f;\n";
    os << "        if (pIdx < 34u) sRowQ[kz][pIdx] = QuantU8ToI8(u0, u1, invS);\n";
    os << "        GroupMemoryBarrierWithGroupSync();\n";
    os << "        IM16 ia = ZeroIAcc16();\n";
    os << "        uint wRow = wIc + dy * 768u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            Gemm16Int8(wRow + dx * 256u, sRowQ[kz][lane + dx], ia);\n";
    os << "        }\n";
    os << "        DequantAdd16(scIc + dy * 64u, actS, ia, c);\n";
    os << "        GroupMemoryBarrierWithGroupSync();\n";
    os << "    }\n";
    os << "    if (kz == 1u) {\n";
    emitSplitKStore16(os, "        ", "ocRel * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    emitSplitKAdd16(os, "        ", "ocRel * 512u + lane");
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (oc << 6u));\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(c, bias));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    if (!p.interleaved) {
        os << "        uint outRow = " << p.outBase << "u + 1205376u * oc + 8256u * (gy + 1u) + ((gx << 10u) | 32u);\n";
        os << "        StoreScratch16(outRow, lane, MaskZeroAcc16(c, oob));\n";
    } else {
        os << "        uint outRow = " << p.outBase << "u + 16512u * (gy + 1u) + ((gx << 11u) | 64u) + (oc << 5u);\n";
        os << "        StoreScratch16_s(outRow, 64u, lane, MaskZeroAcc16(c, oob));\n";
    }
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen22_int8(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(22, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A v2 Multi-OC(3) x Split-K=2 Shared-LDS (9x Reuse!) 96->96 3x3 Conv for mlfi_4k_pass22\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared float g_splitK[1536];\ngroupshared uint4 sRowQ[2][34];\ngroupshared float sWaveMax[2][2];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
    os << "void mlfi_4k_pass22(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gz = _gid.z;\n";
    os << "    if (((gx & 1u) != 0u) || ((gz % 3u) != 0u)) return;\n";
    os << "    uint gy = _gid.y, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint ocRel = z % 3u, kz = z / 3u;\n";
    os << "    uint oc = gz + ocRel;\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint row0 = 2112u * gy + (gx << 9u) + 5378400u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 13824u;\n";
    os << "    uint sBase = " << tl->dstScaleOff << "u + oc * 1152u;\n";
    os << "    uint pIdx = (ocRel << 5u) + lane;\n";
    os << "    uint icStart = kz * 3u;\n";
    os << "    [loop] for (uint k = 0u; k < 3u; ++k) {\n";
    os << "        uint ic = icStart + k;\n";
    os << "        uint sIc = row0 + ic * 80256u;\n";
    os << "        uint wIc = wBase + ic * 2304u;\n";
    os << "        uint scIc = sBase + ic * 192u;\n";
    os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "            uint sRow = sIc + dy * 2112u;\n";
    os << "            uint4 u0 = uint4(0,0,0,0), u1 = uint4(0,0,0,0);\n";
    os << "            float myMax = 0.0f;\n";
    os << "            if (pIdx < 34u) {\n";
    os << "                uint sOff = sRow + pIdx * 32u;\n";
    os << "                u0 = ScratchBuffer.Load4(sOff);\n";
    os << "                u1 = ScratchBuffer.Load4(sOff + 16u);\n";
    os << "                myMax = MaxAbsU8(u0, u1);\n";
    os << "            }\n";
    os << "            if (ocRel < 2u) {\n";
    os << "                float wMax = WaveActiveMax(myMax);\n";
    os << "                if (lane == 0u) sWaveMax[kz][ocRel] = wMax;\n";
    os << "            }\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            float rowMax = max(sWaveMax[kz][0], sWaveMax[kz][1]);\n";
    os << "            float safeMax = max(rowMax, 0.0026f);\n";
    os << "            float invS = (rowMax > 1e-12f) ? (126.5f / safeMax) : 0.0f;\n";
    os << "            float actS = (rowMax > 1e-12f) ? (safeMax * (1.0f / 126.5f)) : 0.0f;\n";
    os << "            if (pIdx < 34u) sRowQ[kz][pIdx] = QuantU8ToI8(u0, u1, invS);\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            IM16 ia = ZeroIAcc16();\n";
    os << "            uint wRow = wIc + dy * 768u;\n";
    os << "            [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                Gemm16Int8(wRow + dx * 256u, sRowQ[kz][lane + dx], ia);\n";
    os << "            }\n";
    os << "            DequantAdd16(scIc + dy * 64u, actS, ia, c);\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz == 1u) {\n";
    emitSplitKStore16(os, "        ", "ocRel * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    emitSplitKAdd16(os, "        ", "ocRel * 512u + lane");
    os << "        WM16 bias = LoadBiasAcc16(281984u + (oc << 6u));\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(c, bias));\n";
    os << "        uint4 tsz = tensorSizes[12u];\n";
    os << "        bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
    os << "        if (inGrid) {\n";
    os << "            uint px = (gx << 4u) + lane;\n";
    os << "            bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "            uint outRow = 5859936u + 80256u * oc + 2112u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "            StoreScratch16(outRow, lane, MaskZeroAcc16(c, oob));\n";
    os << "        }\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen24_int8(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(24, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A Split-K=3 Stride-2 2x2 Conv (96->192) for mlfi_4k_pass24\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared float g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass24(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 10u) | 32u;\n";
    os << "    uint r0 = 2112u * y0 + x0 + 5859936u, r1 = 2112u * y1 + x0 + 5859936u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + gz * 6144u;\n";
    os << "    uint sBase = " << tl->dstScaleOff << "u + gz * 384u;\n";
    os << "    uint ic0 = kz << 1u;\n";
    os << "    [loop] for (uint k = 0u; k < 2u; ++k) {\n";
    os << "        uint ic = ic0 + k;\n";
    os << "        uint pOff = ic * 80256u;\n";
    os << "        Conv2x2TapsInt8(r0 + pOff, r0 + pOff + 32u, r1 + pOff, r1 + pOff + 32u, 64u, lane, wBase + ic * 1024u, sBase + ic * 64u, c);\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 2u; ++s) {\n";
    emitSplitKAdd16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 bias = LoadBiasAcc16(429824u + (gz << 6u));\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(c, bias));\n";
    os << "        uint4 tsz = tensorSizes[13u];\n";
    os << "        bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
    os << "        if (inGrid) {\n";
    os << "            uint px = (gx << 4u) + lane;\n";
    os << "            bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "            uint outRow = 5032080u + 21760u * gz + 1088u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "            StoreScratch16(outRow, lane, MaskZeroAcc16(c, oob));\n";
    os << "        }\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen115_int8(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(115, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A 4-Wave Stride-2 2x2 Conv for mlfi_4k_pass115\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared float g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass115(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint ocRel = z & 1u, kz = z >> 1u;\n";
    os << "    uint oc = (gz << 1u) + ocRel;\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 12u) | 64u;\n";
    os << "    uint r0 = 30848u * y0 + x0 + 19138864u + (kz << 5u);\n";
    os << "    uint r1 = 30848u * y1 + x0 + 19138864u + (kz << 5u);\n";
    os << "    uint wIc = " << tl->dstWeightOff << "u + oc * 2048u + kz * 1024u;\n";
    os << "    uint sIc = " << tl->dstScaleOff << "u + oc * 128u + kz * 64u;\n";
    os << "    Conv2x2TapsInt8(r0, r0 + 64u, r1, r1 + 64u, 128u, lane, wIc, sIc, c);\n";
    os << "    if (kz == 1u) {\n";
    emitSplitKStore16(os, "        ", "ocRel * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    emitSplitKAdd16(os, "        ", "ocRel * 512u + lane");
    os << "        WM16 bias = LoadBiasAcc16(9972864u + (oc << 6u));\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(c, bias));\n";
    os << "        uint4 tsz = tensorSizes[56u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "        uint outRow = 6150320u + 16512u * (gy + 1u) + ((gx << 11u) | 64u) + (oc << 5u);\n";
    os << "        StoreScratch16_s(outRow, 64u, lane, MaskZeroAcc16(c, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genRes96_int8(const ResBlock96& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A v3 6-OC Shared-LDS (18x Reuse, 0 Split-K, 544B LDS!) 96->96 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared uint4 sTileQ[34];\ngroupshared float sWaveMax[2];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    if (_gid.z != 0u) return;\n";
    os << "    uint gx = _gid.x, gy = _gid.y, lane = _gtid.x & 31u, oc = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + (oc << 6u));\n";
    os << "    uint row0 = 4160u * gy + (gx << 10u) + " << p.inBase << "u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 13824u;\n";
    os << "    uint sBase = " << tl->dstScaleOff << "u + oc * 1152u;\n";
    os << "    uint pIdx = (oc << 5u) + lane;\n";
    os << "    [loop] for (uint ic = 0u; ic < 6u; ++ic) {\n";
    os << "        uint sIc = row0 + ic * 307840u;\n";
    os << "        uint wIc = wBase + ic * 2304u;\n";
    os << "        uint scIc = sBase + ic * 192u;\n";
    os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "            uint sRow = sIc + dy * 4160u;\n";
    os << "            uint4 u0 = uint4(0,0,0,0), u1 = uint4(0,0,0,0);\n";
    os << "            float myMax = 0.0f;\n";
    os << "            if (pIdx < 34u) {\n";
    os << "                uint sOff = sRow + pIdx * 32u;\n";
    os << "                u0 = ScratchBuffer.Load4(sOff);\n";
    os << "                u1 = ScratchBuffer.Load4(sOff + 16u);\n";
    os << "                myMax = MaxAbsU8(u0, u1);\n";
    os << "            }\n";
    os << "            if (oc < 2u) {\n";
    os << "                float wMax = WaveActiveMax(myMax);\n";
    os << "                if (lane == 0u) sWaveMax[oc] = wMax;\n";
    os << "            }\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            float rowMax = max(sWaveMax[0], sWaveMax[1]);\n";
    os << "            float safeMax = max(rowMax, 0.0026f);\n";
    os << "            float invS = (rowMax > 1e-12f) ? (126.5f / safeMax) : 0.0f;\n";
    os << "            float actS = (rowMax > 1e-12f) ? (safeMax * (1.0f / 126.5f)) : 0.0f;\n";
    os << "            if (pIdx < 34u) sTileQ[pIdx] = QuantU8ToI8(u0, u1, invS);\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            IM16 ia = ZeroIAcc16();\n";
    os << "            uint wRow = wIc + dy * 768u;\n";
    os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                Gemm16Int8(wRow + dx * 256u, sTileQ[lane + dx], ia);\n";
    os << "            }\n";
    os << "            DequantAdd16(scIc + dy * 64u, actS, ia, c);\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "        }\n";
    os << "    }\n";
    os << "    uint centerRel = 307840u * oc + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    os << "    c = LeakyRelu02Acc16(AddAcc16(c, LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    os << "}\n";
    return os.str();
}

static std::string genRes128_int8(const ResBlock128& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A v3 Multi-OC(4) x Split-K=2 Shared-LDS (12x Reuse!) 128->128 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared float g_splitK[2048];\ngroupshared uint4 sRowQ[2][34];\ngroupshared float sWaveMax[2][2];\n\n[WaveSize(32)]\n[numthreads(32, 1, 8)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gz = _gid.z;\n";
    os << "    if ((gz & 3u) != 0u) return;\n";
    os << "    uint gx = _gid.x, gy = _gid.y, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint ocRel = z & 3u, kz = z >> 2u;\n";
    os << "    uint oc = gz + ocRel;\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint row0 = 2112u * gy + (gx << 10u) + " << p.inBase << "u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 18432u;\n";
    os << "    uint sBase = " << tl->dstScaleOff << "u + oc * 1536u;\n";
    os << "    uint pIdx = (ocRel << 5u) + lane;\n";
    os << "    uint icStart = kz << 2u;\n";
    os << "    [loop] for (uint k = 0u; k < 4u; ++k) {\n";
    os << "        uint ic = icStart + k;\n";
    os << "        uint sIc = row0 + ic * 80256u;\n";
    os << "        uint wIc = wBase + ic * 2304u;\n";
    os << "        uint scIc = sBase + ic * 192u;\n";
    os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "            uint sRow = sIc + dy * 2112u;\n";
    os << "            uint4 u0 = uint4(0,0,0,0), u1 = uint4(0,0,0,0);\n";
    os << "            float myMax = 0.0f;\n";
    os << "            if (pIdx < 34u) {\n";
    os << "                uint sOff = sRow + pIdx * 32u;\n";
    os << "                u0 = ScratchBuffer.Load4(sOff);\n";
    os << "                u1 = ScratchBuffer.Load4(sOff + 16u);\n";
    os << "                myMax = MaxAbsU8(u0, u1);\n";
    os << "            }\n";
    os << "            if (ocRel < 2u) {\n";
    os << "                float wMax = WaveActiveMax(myMax);\n";
    os << "                if (lane == 0u) sWaveMax[kz][ocRel] = wMax;\n";
    os << "            }\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            float rowMax = max(sWaveMax[kz][0], sWaveMax[kz][1]);\n";
    os << "            float safeMax = max(rowMax, 0.0026f);\n";
    os << "            float invS = (rowMax > 1e-12f) ? (126.5f / safeMax) : 0.0f;\n";
    os << "            float actS = (rowMax > 1e-12f) ? (safeMax * (1.0f / 126.5f)) : 0.0f;\n";
    os << "            if (pIdx < 34u) sRowQ[kz][pIdx] = QuantU8ToI8(u0, u1, invS);\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            IM16 ia = ZeroIAcc16();\n";
    os << "            uint wRow = wIc + dy * 768u;\n";
    os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                Gemm16Int8(wRow + dx * 256u, sRowQ[kz][lane + dx], ia);\n";
    os << "            }\n";
    os << "            DequantAdd16(scIc + dy * 64u, actS, ia, c);\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz == 1u) {\n";
    emitSplitKStore16(os, "        ", "ocRel * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    emitSplitKAdd16(os, "        ", "ocRel * 512u + lane");
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (oc << 6u));\n";
    os << "        uint centerRel = 80256u * oc + 2112u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "        StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genRes48_preq(const ResBlock48& p, const rdna2_int8::ArenaLayout& arena, bool readPreQ, bool writePreQ) {
    const auto* tl = arena.find(p.passId, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A Pre-Quantized (Zero-Loop-Barrier!) Split-K=3 48->48 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared float g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint sIc = 4160u * gy + (gx << 10u) + " << p.inBase << "u + kz * 307840u;\n";
    if (!readPreQ) {
        os << "    uint wIc = " << p.W0 << "u + gz * 13824u + kz * 4608u;\n";
        os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "        uint sRow = sIc + dy * 4160u;\n";
        os << "        uint wRow = wIc + dy * 1536u;\n";
        os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "            Gemm16Scalar(wRow + dx * 512u, LoadScratchTileB(sRow + dx * 32u, lane), c);\n";
        os << "        }\n";
        os << "    }\n";
    } else {
        os << "    uint wIc = " << tl->dstWeightOff << "u + gz * 6912u + kz * 2304u;\n";
        os << "    uint scIc = " << tl->dstScaleOff << "u + gz * 576u + kz * 192u;\n";
        os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "        uint sRow = sIc + dy * 4160u + lane * 32u;\n";
        os << "        uint wRow = wIc + dy * 768u;\n";
        os << "        WM16 rowAcc = ZeroAcc16();\n";
        os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "            uint off = sRow + dx * 32u;\n";
        os << "            uint4 q = ScratchBuffer.Load4(off);\n";
        os << "            float s = asfloat(ScratchBuffer.Load(off + 16u));\n";
        os << "            IM16 ia = ZeroIAcc16();\n";
        os << "            Gemm16Int8(wRow + dx * 256u, q, ia);\n";
        os << "            AccScaledI16(s, ia, rowAcc);\n";
        os << "        }\n";
        os << "        ApplyWeightScaleAdd16(scIc + dy * 64u, rowAcc, c);\n";
        os << "    }\n";
    }
    os << "    if (kz > 0u) {\n";
    emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 2u; ++s) {\n";
    emitSplitKAdd16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 307840u * gz + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    if (readPreQ) {
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchI8AsAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    } else {
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    }
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    if (writePreQ) {
        os << "        StoreScratchI8(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    } else {
        os << "        StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    }
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genRes96_preq(const ResBlock96& p, const rdna2_int8::ArenaLayout& arena, bool readPreQ, bool writePreQ) {
    const auto* tl = arena.find(p.passId, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A Pre-Quantized (Zero-Loop-Barrier!) Split-K=2 96->96 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared float g_splitK[512];\n\n[WaveSize(32)]\n[numthreads(32, 1, 2)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint row0 = 4160u * gy + (gx << 10u) + " << p.inBase << "u;\n";
    os << "    uint icStart = kz * 3u;\n";
    if (!readPreQ) {
        os << "    uint wBase = " << p.W0 << "u + gz * 27648u;\n";
        os << "    [loop] for (uint k = 0u; k < 3u; ++k) {\n";
        os << "        uint ic = icStart + k;\n";
        os << "        uint sIc = row0 + ic * 307840u;\n";
        os << "        uint wIc = wBase + ic * 4608u;\n";
        os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "            uint sRow = sIc + dy * 4160u;\n";
        os << "            uint wRow = wIc + dy * 1536u;\n";
        os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "                Gemm16Scalar(wRow + dx * 512u, LoadScratchTileB(sRow + dx * 32u, lane), c);\n";
        os << "            }\n";
        os << "        }\n";
        os << "    }\n";
    } else {
        os << "    uint wBase = " << tl->dstWeightOff << "u + gz * 13824u;\n";
        os << "    uint sBase = " << tl->dstScaleOff << "u + gz * 1152u;\n";
        os << "    [loop] for (uint k = 0u; k < 3u; ++k) {\n";
        os << "        uint ic = icStart + k;\n";
        os << "        uint sIc = row0 + ic * 307840u + lane * 32u;\n";
        os << "        uint wIc = wBase + ic * 2304u;\n";
        os << "        uint scIc = sBase + ic * 192u;\n";
        os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "            uint sRow = sIc + dy * 4160u;\n";
        os << "            uint wRow = wIc + dy * 768u;\n";
        os << "            WM16 rowAcc = ZeroAcc16();\n";
        os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "                uint off = sRow + dx * 32u;\n";
        os << "                uint4 q = ScratchBuffer.Load4(off);\n";
        os << "                float s = asfloat(ScratchBuffer.Load(off + 16u));\n";
        os << "                IM16 ia = ZeroIAcc16();\n";
        os << "                Gemm16Int8(wRow + dx * 256u, q, ia);\n";
        os << "                AccScaledI16(s, ia, rowAcc);\n";
        os << "            }\n";
        os << "            ApplyWeightScaleAdd16(scIc + dy * 64u, rowAcc, c);\n";
        os << "        }\n";
        os << "    }\n";
    }
    os << "    if (kz == 1u) {\n";
    emitSplitKStore16(os, "        ", "lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    emitSplitKAdd16(os, "        ", "lane");
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 307840u * gz + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    if (readPreQ) {
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchI8AsAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    } else {
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    }
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    if (writePreQ) {
        os << "        StoreScratchI8(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    } else {
        os << "        StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    }
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genRes128_preq(const ResBlock128& p, const rdna2_int8::ArenaLayout& arena, bool readPreQ, bool writePreQ) {
    const auto* tl = arena.find(p.passId, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A Pre-Quantized (Zero-Loop-Barrier!) Split-K=4 128->128 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared float g_splitK[1536];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint row0 = 2112u * gy + (gx << 10u) + " << p.inBase << "u;\n";
    os << "    uint icStart = kz << 1u;\n";
    if (!readPreQ) {
        os << "    uint wBase = " << p.W0 << "u + gz * 36864u;\n";
        os << "    [loop] for (uint k = 0u; k < 2u; ++k) {\n";
        os << "        uint ic = icStart + k;\n";
        os << "        uint sIc = row0 + ic * 80256u;\n";
        os << "        uint wIc = wBase + ic * 4608u;\n";
        os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "            uint sRow = sIc + dy * 2112u;\n";
        os << "            uint wRow = wIc + dy * 1536u;\n";
        os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "                Gemm16Scalar(wRow + dx * 512u, LoadScratchTileB(sRow + dx * 32u, lane), c);\n";
        os << "            }\n";
        os << "        }\n";
        os << "    }\n";
    } else {
        os << "    uint wBase = " << tl->dstWeightOff << "u + gz * 18432u;\n";
        os << "    uint sBase = " << tl->dstScaleOff << "u + gz * 1536u;\n";
        os << "    [loop] for (uint k = 0u; k < 2u; ++k) {\n";
        os << "        uint ic = icStart + k;\n";
        os << "        uint sIc = row0 + ic * 80256u + lane * 32u;\n";
        os << "        uint wIc = wBase + ic * 2304u;\n";
        os << "        uint scIc = sBase + ic * 192u;\n";
        os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "            uint sRow = sIc + dy * 2112u;\n";
        os << "            uint wRow = wIc + dy * 768u;\n";
        os << "            WM16 rowAcc = ZeroAcc16();\n";
        os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "                uint off = sRow + dx * 32u;\n";
        os << "                uint4 q = ScratchBuffer.Load4(off);\n";
        os << "                float s = asfloat(ScratchBuffer.Load(off + 16u));\n";
        os << "                IM16 ia = ZeroIAcc16();\n";
        os << "                Gemm16Int8(wRow + dx * 256u, q, ia);\n";
        os << "                AccScaledI16(s, ia, rowAcc);\n";
        os << "            }\n";
        os << "            ApplyWeightScaleAdd16(scIc + dy * 64u, rowAcc, c);\n";
        os << "        }\n";
        os << "    }\n";
    }
    os << "    if (kz > 0u) {\n";
    emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 3u; ++s) {\n";
    emitSplitKAdd16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 80256u * gz + 2112u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    if (readPreQ) {
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchI8AsAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    } else {
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    }
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    if (writePreQ) {
        os << "        StoreScratchI8(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    } else {
        os << "        StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    }
    os << "    }\n";
    os << "}\n";
    return os.str();
}

// ============================================================================
// Experimental INT8 DP4A v6 STATIC (Pure-INT32 Loops, int32 Split-K, ~24 VGPRs!)
// ============================================================================
static void emitSplitKStoreI16(std::ostringstream& os, const char* ind, const std::string& baseExpr) {
    os << ind << "uint base = " << baseExpr << ";\n";
    os << ind << "g_splitK[base +   0u] = ia.r0;  g_splitK[base +  32u] = ia.r1;  g_splitK[base +  64u] = ia.r2;  g_splitK[base +  96u] = ia.r3;\n";
    os << ind << "g_splitK[base + 128u] = ia.r4;  g_splitK[base + 160u] = ia.r5;  g_splitK[base + 192u] = ia.r6;  g_splitK[base + 224u] = ia.r7;\n";
    os << ind << "g_splitK[base + 256u] = ia.r8;  g_splitK[base + 288u] = ia.r9;  g_splitK[base + 320u] = ia.r10; g_splitK[base + 352u] = ia.r11;\n";
    os << ind << "g_splitK[base + 384u] = ia.r12; g_splitK[base + 416u] = ia.r13; g_splitK[base + 448u] = ia.r14; g_splitK[base + 480u] = ia.r15;\n";
}

static void emitSplitKAddI16(std::ostringstream& os, const char* ind, const std::string& baseExpr) {
    os << ind << "uint base = " << baseExpr << ";\n";
    os << ind << "ia.r0  += g_splitK[base +   0u]; ia.r1  += g_splitK[base +  32u]; ia.r2  += g_splitK[base +  64u]; ia.r3  += g_splitK[base +  96u];\n";
    os << ind << "ia.r4  += g_splitK[base + 128u]; ia.r5  += g_splitK[base + 160u]; ia.r6  += g_splitK[base + 192u]; ia.r7  += g_splitK[base + 224u];\n";
    os << ind << "ia.r8  += g_splitK[base + 256u]; ia.r9  += g_splitK[base + 288u]; ia.r10 += g_splitK[base + 320u]; ia.r11 += g_splitK[base + 352u];\n";
    os << ind << "ia.r12 += g_splitK[base + 384u]; ia.r13 += g_splitK[base + 416u]; ia.r14 += g_splitK[base + 448u]; ia.r15 += g_splitK[base + 480u];\n";
}

static std::string gen154_static(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(154, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_P154_IN;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC (2-Barrier Pure-INT32, 544B LDS) for mlfi_4k_pass154\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared uint4 sTileQ[34];\n\n[WaveSize(32)]\n[numthreads(32, 1, 2)]\n";
    os << "void mlfi_4k_pass154(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint oc = (gz << 1u) + z;\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint xBase = gx * 1536u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 4608u;\n";
    os << "    uint pIdx = (z << 5u) + lane;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint row = 46176u * (gy + dy) + xBase;\n";
    os << "        uint wRow = wBase + dy * 768u;\n";
    os << "        [loop] for (uint ic = 0u; ic < 2u; ++ic) {\n";
    os << "            if (pIdx < 34u) {\n";
    os << "                uint sOff = row + ic * 32u + pIdx * 48u;\n";
    os << "                sTileQ[pIdx] = QuantClampU8ToI8(ScratchBuffer.Load4(sOff), ScratchBuffer.Load4(sOff + 16u), " << invS << "f);\n";
    os << "            }\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            uint wIc = wRow + ic * 2304u;\n";
    os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) Gemm16Int8(wIc + dx * 256u, sTileQ[lane + dx], ia);\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "        }\n";
    os << "    }\n";
    os << "    WM16 c = LoadBiasAcc16(10372992u + (oc << 6u));\n";
    os << "    DequantAdd16Static(" << tl->dstScaleOff << "u + oc * 64u, ia, c);\n";
    os << "    uint4 tsz = tensorSizes[73u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 25027392u + 30784u * (gy + 1u) + ((gx << 10u) | 32u) + oc * 16684928u;\n";
    const float invOut = 127.0f / rdna2_int8::K_SCALE_P154_OUT;
    os << "    StoreScratchI8Static(outRow, lane, MaskZeroAcc16(ReluAcc16(c), oob), " << invOut << "f);\n";
    os << "}\n";
    return os.str();
}

static std::string gen156_static(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(156, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_P154_OUT;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC Pure-INT32 FP16-Read 2x2 Stride-2 Conv for mlfi_4k_pass156\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass156(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;\n";
    os << "    uint oc = gz * 3u + WaveReadLaneFirst(_gtid.z);\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint y0 = (gy << 1u) | 1u;\n";
    os << "    uint x0 = (gx << 11u) | 32u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 2048u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 2u; ++dy) {\n";
    os << "        uint r = 30784u * (y0 + dy) + x0 + lane * 64u;\n";
    os << "        uint wDy = wBase + dy * 512u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 2u; ++dx) {\n";
    os << "            [loop] for (uint ic = 0u; ic < 2u; ++ic) {\n";
    os << "                uint sOff = r + (ic == 0u ? 25027392u : 41712320u) + dx * 32u;\n";
    os << "                uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(sOff), ScratchBuffer.Load4(sOff + 16u), " << invS << "f);\n";
    os << "                Gemm16Int8(wDy + ic * 1024u + dx * 256u, q, ia);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    WM16 c = LoadBiasAcc16(10385408u + oc * 64u);\n";
    os << "    DequantAdd16Static(" << tl->dstScaleOff << "u + oc * 64u, ia, c);\n";
    os << "    uint4 tsz = tensorSizes[74u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 7712u * (gy + 1u) + ((gx << 9u) | 16u) + oc * 2097664u;\n";
    os << "    StoreScratch16(ScrFp16(outRow), lane, MaskZeroAcc16(c, oob));\n";
    os << "}\n";
    return os.str();
}

static std::string gen166_static(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(166, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_FN48;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC Pure-INT32 2x2 Stride-2 Conv for mlfi_4k_pass166\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass166(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;\n";
    os << "    uint oc = (gz << 2u) + WaveReadLaneFirst(_gtid.z);\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint y0 = (gy << 1u) | 1u;\n";
    os << "    uint x0 = (gx << 10u) | 16u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 3072u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 2u; ++dy) {\n";
    os << "        uint r = 7712u * (y0 + dy) + x0;\n";
    os << "        uint wDy = wBase + dy * 512u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 2u; ++dx) {\n";
    os << "            [loop] for (uint ic = 0u; ic < 3u; ++ic) {\n";
    os << "                uint sOff = ScrFp16(r + ic * 2097664u + dx * 16u) + lane * 64u;\n";
    os << "                uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(sOff), ScratchBuffer.Load4(sOff + 16u), " << invS << "f);\n";
    os << "                Gemm16Int8(wDy + ic * 1024u + dx * 256u, q, ia);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    WM16 c = LoadBiasAcc16(10447104u + oc * 64u);\n";
    os << "    DequantAdd16Static(" << tl->dstScaleOff << "u + oc * 64u, ia, c);\n";
    os << "    uint4 tsz = tensorSizes[79u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 6292992u + 4128u * (gy + 1u) + ((gx << 9u) | 16u) + oc * 565536u;\n";
    os << "    StoreScratch16(ScrFp16(outRow), lane, MaskZeroAcc16(c, oob));\n";
    os << "}\n";
    return os.str();
}

static std::string gen186_static(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(186, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_FN48;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC 1-Barrier 4-Wave 2x2 Upsample for mlfi_4k_pass186\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared uint4 sInQ[3][32];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass186(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, sub = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint inOff = 7712u * (gy + 1u) + ((gx << 8u) | 16u) + 6292992u;\n";
    os << "    if (sub < 3u) {\n";
    os << "        uint bOff = ScrFp16(inOff + sub * 2097664u) + lane * 32u;\n";
    os << "        sInQ[sub][lane] = QuantClampU8ToI8(ScratchBuffer.Load4(bOff), ScratchBuffer.Load4(bOff + 16u), " << invS << "f);\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    uint g = (gz << 2u) + sub;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + g * 768u;\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    [loop] for (uint ic = 0u; ic < 3u; ++ic) Gemm16Int8(wBase + ic * 256u, sInQ[ic][lane], ia);\n";
    os << "    WM16 a = LoadBiasAcc16(10647680u + (gz << 6u));\n";
    os << "    DequantAdd16Static(" << tl->dstScaleOff << "u + g * 64u, ia, a);\n";
    os << "    uint4 tsz = tensorSizes[89u];\n";
    os << "    bool inGrid = (lane < 16u) || (((gx + 1u) << 5u) < tsz.x);\n";
    os << "    if (inGrid) {\n";
    os << "        uint px = ((gx << 5u) + (lane << 1u)) | (sub >> 1u);\n";
    os << "        uint py = (gy << 1u) + (sub & 1u);\n";
    os << "        bool oob = (px >= tsz.x) || (py >= tsz.y);\n";
    os << "        uint outOff = 12585984u + gz * 16684928u + 30784u * (py + 1u) + ((gx << 10u) | 32u) + ((sub >> 1u) * 32u);\n";
    os << "        StoreScratch16_s(outOff, 64u, lane, MaskZeroAcc16(a, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genUpsample2x2_static(const Upsample2x2& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    uint32_t wSubStride = (uint32_t)p.nIc * 256u;
    float range = (p.passId == 79) ? rdna2_int8::K_SCALE_RES128 : ((p.passId == 108) ? rdna2_int8::K_SCALE_RES96 : rdna2_int8::K_SCALE_PLANAR);
    float invS = 127.0f / range;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC 0-BC 1-Barrier 4-Wave 2x2 Upsample for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared uint sInQ[" << p.nIc << "][4][33];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, sub = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint inBase = " << p.inBase << "u + " << p.inRowStride << "u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "    [loop] for (uint ic = sub; ic < " << p.nIc << "u; ic += 4u) {\n";
    os << "        uint bOff = inBase + ic * " << p.inPlaneStride << "u + lane * 32u;\n";
    os << "        uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(bOff), ScratchBuffer.Load4(bOff + 16u), " << invS << "f);\n";
    os << "        sInQ[ic][0][lane] = q.x; sInQ[ic][1][lane] = q.y; sInQ[ic][2][lane] = q.z; sInQ[ic][3][lane] = q.w;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    uint g = (gz << 2u) + sub;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + g * " << wSubStride << "u;\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    [loop] for (uint ic = 0u; ic < " << p.nIc << "u; ++ic) {\n";
    os << "        uint4 q = uint4(sInQ[ic][0][lane], sInQ[ic][1][lane], sInQ[ic][2][lane], sInQ[ic][3][lane]);\n";
    os << "        Gemm16Int8(wBase + ic * 256u, q, ia);\n";
    os << "    }\n";
    os << "    WM16 a = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "    DequantAdd16Static(" << tl->dstScaleOff << "u + g * 64u, ia, a);\n";
    os << "    a = LeakyRelu02Acc16(a);\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    bool inGrid = (lane < 16u) || (((gx + 1u) << 5u) < tsz.x);\n";
    os << "    if (inGrid) {\n";
    os << "        uint px = ((gx << 5u) + (lane << 1u)) | (sub >> 1u);\n";
    os << "        uint py = (gy << 1u) + (sub & 1u);\n";
    os << "        bool oob = (px >= tsz.x) || (py >= tsz.y);\n";
    os << "        uint outOff = " << p.outBase << "u + " << p.outPlaneStride << "u * gz + " << p.outRowStride << "u * (py + 1u) + ((gx << 10u) | 32u) + ((sub >> 1u) * 32u);\n";
    os << "        StoreScratch16_s(outOff, 64u, lane, MaskZeroAcc16(a, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genPlanar3x3_static(const PlanarConv3x3& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    uint32_t wOcStride = (uint32_t)p.nIc * 2304u;
    const float invS = 127.0f / rdna2_int8::K_SCALE_PLANAR;
    std::ostringstream os;
    os.precision(9);
    // Split-K across all nIc planes: (nOc x nIc) waves/WG -> 4x waves/CU on small [2x24] grids & 4x fewer barriers!
    if (p.nOc == 4 && p.nIc == 4) {
        os << "// Experimental INT8 DP4A v6 STATIC Split-K=4 (16-Wave, 0-BC LDS, 4x CU Occupancy!) 3x3 Conv for mlfi_4k_pass" << p.passId << "\n";
        os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
        os << "\ngroupshared uint sTileQ[4][4][35];\ngroupshared int g_splitK[4096];\n\n[WaveSize(32)]\n[numthreads(32, 1, 16)]\n";
        os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
        os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
        os << "    uint ocRel = z & 3u, ic = z >> 2u;\n";
        os << "    uint oc = gz * 4u + ocRel;\n";
        os << "    IM16 ia = ZeroIAcc16();\n";
        os << "    uint row0 = " << p.rowStride << "u * gy + (gx << 10u);\n";
        os << "    uint wIcBase = " << tl->dstWeightOff << "u + oc * " << wOcStride << "u + ic * 2304u;\n";
        os << "    uint sIcBase = row0 + " << p.inBase << "u + ic * " << p.planeStride << "u;\n";
        os << "    uint pIdx = (ocRel << 5u) + lane;\n";
        os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "        uint sRow = sIcBase + dy * " << p.rowStride << "u;\n";
        os << "        if (pIdx < 34u) {\n";
        os << "            uint sOff = sRow + pIdx * 32u;\n";
        os << "            uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(sOff), ScratchBuffer.Load4(sOff + 16u), " << invS << "f);\n";
        os << "            sTileQ[ic][0][pIdx] = q.x; sTileQ[ic][1][pIdx] = q.y; sTileQ[ic][2][pIdx] = q.z; sTileQ[ic][3][pIdx] = q.w;\n";
        os << "        }\n";
        os << "        GroupMemoryBarrierWithGroupSync();\n";
        os << "        uint wRow = wIcBase + dy * 768u;\n";
        os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "            uint px0 = lane + dx;\n";
        os << "            uint4 q = uint4(sTileQ[ic][0][px0], sTileQ[ic][1][px0], sTileQ[ic][2][px0], sTileQ[ic][3][px0]);\n";
        os << "            Gemm16Int8(wRow + dx * 256u, q, ia);\n";
        os << "        }\n";
        os << "        GroupMemoryBarrierWithGroupSync();\n";
        os << "    }\n";
        // 2-stage Split-K reduction across ic=0..3 per ocRel (uses 8x512=4096 ints = 16 KB LDS -> 3 WGs / 48 waves per CU!)
        os << "    if (ic >= 2u) {\n";
        emitSplitKStoreI16(os, "        ", "(((ic - 2u) << 2u) + ocRel) * 512u + lane");
        os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (ic < 2u) {\n";
        emitSplitKAddI16(os, "        ", "((ic << 2u) + ocRel) * 512u + lane");
        os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (ic == 1u) {\n";
        emitSplitKStoreI16(os, "        ", "ocRel * 512u + lane");
        os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (ic == 0u) {\n";
        emitSplitKAddI16(os, "        ", "ocRel * 512u + lane");
        os << "        WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + oc * 64u);\n";
        os << "        DequantAdd16Static(" << tl->dstScaleOff << "u + oc * 64u, ia, c);\n";
        os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
        os << "        uint px = (gx << 5u) | lane;\n";
        os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
        os << "        uint outRow = " << p.outBase << "u + row0 + " << p.rowStride << "u + 32u + oc * " << p.planeStride << "u;\n";
        os << "        StoreScratch16(outRow, lane, MaskZeroAcc16(LeakyRelu02Acc16(c), oob));\n";
        os << "    }\n}\n";
        return os.str();
    }
    os << "// Experimental INT8 DP4A v6 STATIC (0-BC LDS 2-Barrier Pure-INT32) 3x3 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared uint sTileQ[4][35];\n\n[WaveSize(32)]\n[numthreads(32, 1, " << p.nOc << ")]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint oc = gz * " << p.nOc << "u + z;\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint row0 = " << p.rowStride << "u * gy + (gx << 10u);\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * " << wOcStride << "u;\n";
    os << "    uint pIdx = (z << 5u) + lane;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint row = row0 + dy * " << p.rowStride << "u + " << p.inBase << "u;\n";
    os << "        uint wDy = wBase + dy * 768u;\n";
    os << "        [loop] for (uint ic = 0u; ic < " << p.nIc << "u; ++ic) {\n";
    os << "            uint sIc = row + ic * " << p.planeStride << "u;\n";
    os << "            if (pIdx < 34u) {\n";
    os << "                uint sOff = sIc + pIdx * 32u;\n";
    os << "                uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(sOff), ScratchBuffer.Load4(sOff + 16u), " << invS << "f);\n";
    os << "                sTileQ[0][pIdx] = q.x; sTileQ[1][pIdx] = q.y; sTileQ[2][pIdx] = q.z; sTileQ[3][pIdx] = q.w;\n";
    os << "            }\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "            uint wIc = wDy + ic * 2304u;\n";
    os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                uint p = lane + dx;\n";
    os << "                uint4 q = uint4(sTileQ[0][p], sTileQ[1][p], sTileQ[2][p], sTileQ[3][p]);\n";
    os << "                Gemm16Int8(wIc + dx * 256u, q, ia);\n";
    os << "            }\n";
    os << "            GroupMemoryBarrierWithGroupSync();\n";
    os << "        }\n";
    os << "    }\n";
    os << "    WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + oc * 64u);\n";
    os << "    DequantAdd16Static(" << tl->dstScaleOff << "u + oc * 64u, ia, c);\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = " << p.outBase << "u + row0 + " << p.rowStride << "u + 32u + oc * " << p.planeStride << "u;\n";
    os << "    StoreScratch16(outRow, lane, MaskZeroAcc16(LeakyRelu02Acc16(c), oob));\n";
    os << "}\n";
    return os.str();
}

static std::string genConv32_static(const Conv32& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_PLANAR;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC (0-BC 2-Barrier Pure-INT32 + int32 Split-K) 32->32 3x3 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared int g_splitK[1024];\ngroupshared uint sRowQ[2][4][35];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint ocRel = z & 1u, kz = z >> 1u;\n";
    os << "    uint oc = (gz << 1u) + ocRel;\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    if (!p.interleaved) {
        os << "    uint sIc = 8256u * gy + (gx << 10u) + " << p.inBase << "u + kz * 1205376u;\n";
    } else {
        os << "    uint sIc = 16512u * gy + (gx << 11u) + " << p.inBase << "u + (kz << 5u);\n";
    }
    os << "    uint wIc = " << tl->dstWeightOff << "u + oc * 4608u + kz * 2304u;\n";
    os << "    uint pIdx = (ocRel << 5u) + lane;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    if (!p.interleaved) {
        os << "        uint sRow = sIc + dy * 8256u;\n";
        os << "        uint pixStride = 32u;\n";
    } else {
        os << "        uint sRow = sIc + dy * 16512u;\n";
        os << "        uint pixStride = 64u;\n";
    }
    os << "        if (pIdx < 34u) {\n";
    os << "            uint sOff = sRow + pIdx * pixStride;\n";
    os << "            uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(sOff), ScratchBuffer.Load4(sOff + 16u), " << invS << "f);\n";
    os << "            sRowQ[kz][0][pIdx] = q.x; sRowQ[kz][1][pIdx] = q.y; sRowQ[kz][2][pIdx] = q.z; sRowQ[kz][3][pIdx] = q.w;\n";
    os << "        }\n";
    os << "        GroupMemoryBarrierWithGroupSync();\n";
    os << "        uint wRow = wIc + dy * 768u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            uint p = lane + dx;\n";
    os << "            uint4 q = uint4(sRowQ[kz][0][p], sRowQ[kz][1][p], sRowQ[kz][2][p], sRowQ[kz][3][p]);\n";
    os << "            Gemm16Int8(wRow + dx * 256u, q, ia);\n";
    os << "        }\n";
    os << "        GroupMemoryBarrierWithGroupSync();\n";
    os << "    }\n";
    os << "    if (kz == 1u) {\n";
    emitSplitKStoreI16(os, "        ", "ocRel * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    emitSplitKAddI16(os, "        ", "ocRel * 512u + lane");
    os << "        WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + (oc << 6u));\n";
    os << "        DequantAdd16Static(" << tl->dstScaleOff << "u + oc * 64u, ia, c);\n";
    os << "        c = LeakyRelu02Acc16(c);\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    if (!p.interleaved) {
        os << "        uint outRow = " << p.outBase << "u + 1205376u * oc + 8256u * (gy + 1u) + ((gx << 10u) | 32u);\n";
        os << "        StoreScratch16(outRow, lane, MaskZeroAcc16(c, oob));\n";
    } else {
        os << "        uint outRow = " << p.outBase << "u + 16512u * (gy + 1u) + ((gx << 11u) | 64u) + (oc << 5u);\n";
        os << "        StoreScratch16_s(outRow, 64u, lane, MaskZeroAcc16(c, oob));\n";
    }
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen22_static(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(22, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_PLANAR;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC Pure-INT32 Split-K=6 Paired-GX 96->96 3x3 Conv for mlfi_4k_pass22\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared int g_splitK[2560];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
    os << "void mlfi_4k_pass22(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint sIc = 2112u * gy + (gx << 9u) + 5378400u + kz * 80256u + lane * 32u;\n";
    os << "    uint wIc = " << tl->dstWeightOff << "u + gz * 13824u + kz * 2304u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint sRow = sIc + dy * 2112u;\n";
    os << "        uint wRow = wIc + dy * 768u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            uint off = sRow + dx * 32u;\n";
    os << "            uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(off), ScratchBuffer.Load4(off + 16u), " << invS << "f);\n";
    os << "            Gemm16Int8(wRow + dx * 256u, q, ia);\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    emitSplitKStoreI16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 5u; ++s) {\n";
    emitSplitKAddI16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 c = LoadBiasAcc16(281984u + (gz << 6u));\n";
    os << "        DequantAdd16Static(" << tl->dstScaleOff << "u + gz * 64u, ia, c);\n";
    os << "        c = LeakyRelu02Acc16(c);\n";
    os << "        uint4 tsz = tensorSizes[12u];\n";
    os << "        bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
    os << "        if (inGrid) {\n";
    os << "            uint px = (gx << 4u) + lane;\n";
    os << "            bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "            uint outRow = 5859936u + 80256u * gz + 2112u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "            StoreScratch16(outRow, lane, MaskZeroAcc16(c, oob));\n";
    os << "        }\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen24_static(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(24, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_PLANAR;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC Pure-INT32 Split-K=3 Paired-GX Stride-2 2x2 Conv (96->192) for mlfi_4k_pass24\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared int g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass24(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 10u) | 32u;\n";
    os << "    uint r0 = 2112u * y0 + x0 + 5859936u + lane * 64u, r1 = 2112u * y1 + x0 + 5859936u + lane * 64u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + gz * 6144u;\n";
    os << "    uint ic0 = kz << 1u;\n";
    os << "    [loop] for (uint k = 0u; k < 2u; ++k) {\n";
    os << "        uint ic = ic0 + k;\n";
    os << "        uint pOff = ic * 80256u;\n";
    os << "        uint wIc = wBase + ic * 1024u;\n";
    os << "        uint o0 = r0 + pOff, o1 = r1 + pOff;\n";
    os << "        Gemm16Int8(wIc +   0u, QuantClampU8ToI8(ScratchBuffer.Load4(o0 +  0u), ScratchBuffer.Load4(o0 + 16u), " << invS << "f), ia);\n";
    os << "        Gemm16Int8(wIc + 256u, QuantClampU8ToI8(ScratchBuffer.Load4(o0 + 32u), ScratchBuffer.Load4(o0 + 48u), " << invS << "f), ia);\n";
    os << "        Gemm16Int8(wIc + 512u, QuantClampU8ToI8(ScratchBuffer.Load4(o1 +  0u), ScratchBuffer.Load4(o1 + 16u), " << invS << "f), ia);\n";
    os << "        Gemm16Int8(wIc + 768u, QuantClampU8ToI8(ScratchBuffer.Load4(o1 + 32u), ScratchBuffer.Load4(o1 + 48u), " << invS << "f), ia);\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    emitSplitKStoreI16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 2u; ++s) {\n";
    emitSplitKAddI16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 c = LoadBiasAcc16(429824u + (gz << 6u));\n";
    os << "        DequantAdd16Static(" << tl->dstScaleOff << "u + gz * 64u, ia, c);\n";
    os << "        c = LeakyRelu02Acc16(c);\n";
    os << "        uint4 tsz = tensorSizes[13u];\n";
    os << "        bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
    os << "        if (inGrid) {\n";
    os << "            uint px = (gx << 4u) + lane;\n";
    os << "            bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "            uint outRow = 5032080u + 21760u * gz + 1088u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "            StoreScratch16(outRow, lane, MaskZeroAcc16(c, oob));\n";
    os << "        }\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen115_static(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(115, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_PLANAR;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC Pure-INT32 4-Wave Stride-2 2x2 Conv for mlfi_4k_pass115\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared int g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass115(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint ocRel = z & 1u, kz = z >> 1u;\n";
    os << "    uint oc = (gz << 1u) + ocRel;\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 12u) | 64u;\n";
    os << "    uint r0 = 30848u * y0 + x0 + 19138864u + (kz << 5u) + lane * 128u;\n";
    os << "    uint r1 = 30848u * y1 + x0 + 19138864u + (kz << 5u) + lane * 128u;\n";
    os << "    uint wIc = " << tl->dstWeightOff << "u + oc * 2048u + kz * 1024u;\n";
    os << "    Gemm16Int8(wIc +   0u, QuantClampU8ToI8(ScratchBuffer.Load4(r0 +  0u), ScratchBuffer.Load4(r0 + 16u), " << invS << "f), ia);\n";
    os << "    Gemm16Int8(wIc + 256u, QuantClampU8ToI8(ScratchBuffer.Load4(r0 + 64u), ScratchBuffer.Load4(r0 + 80u), " << invS << "f), ia);\n";
    os << "    Gemm16Int8(wIc + 512u, QuantClampU8ToI8(ScratchBuffer.Load4(r1 +  0u), ScratchBuffer.Load4(r1 + 16u), " << invS << "f), ia);\n";
    os << "    Gemm16Int8(wIc + 768u, QuantClampU8ToI8(ScratchBuffer.Load4(r1 + 64u), ScratchBuffer.Load4(r1 + 80u), " << invS << "f), ia);\n";
    os << "    if (kz == 1u) {\n";
    emitSplitKStoreI16(os, "        ", "ocRel * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    emitSplitKAddI16(os, "        ", "ocRel * 512u + lane");
    os << "        WM16 c = LoadBiasAcc16(9972864u + (oc << 6u));\n";
    os << "        DequantAdd16Static(" << tl->dstScaleOff << "u + oc * 64u, ia, c);\n";
    os << "        c = LeakyRelu02Acc16(c);\n";
    os << "        uint4 tsz = tensorSizes[56u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "        uint outRow = 6150320u + 16512u * (gy + 1u) + ((gx << 11u) | 64u) + (oc << 5u);\n";
    os << "        StoreScratch16_s(outRow, 64u, lane, MaskZeroAcc16(c, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genStride2_static(const Stride2Conv2x2& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_PLANAR;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC Pure-INT32 Multi-Wave-OC(" << p.nOc << ") Stride-2 2x2 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\n[WaveSize(32)]\n[numthreads(32, 1, " << p.nOc << ")]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;\n";
    os << "    uint oc = gz * " << p.nOc << "u + WaveReadLaneFirst(_gtid.z);\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint y0 = (gy << 1u) | 1u;\n";
    os << "    uint x0 = (gx << 12u) | 64u;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + oc * 2048u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 2u; ++dy) {\n";
    os << "        uint r = " << p.inRowStride << "u * (y0 + dy) + x0 + " << p.inBase << "u + lane * 128u;\n";
    os << "        uint wDy = wBase + dy * 512u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 2u; ++dx) {\n";
    os << "            [loop] for (uint ic = 0u; ic < 2u; ++ic) {\n";
    os << "                uint sOff = r + dx * 64u + ic * 32u;\n";
    os << "                uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(sOff), ScratchBuffer.Load4(sOff + 16u), " << invS << "f);\n";
    os << "                Gemm16Int8(wDy + ic * 1024u + dx * 256u, q, ia);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + oc * 64u);\n";
    os << "    DequantAdd16Static(" << tl->dstScaleOff << "u + oc * 64u, ia, c);\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    uint px = (gx << 5u) | lane;\n";
    os << "    bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = " << p.outBase << "u + " << p.outRowStride << "u * (gy + 1u) + ((gx << 10u) | 32u) + oc * " << p.outPlaneStride << "u;\n";
    os << "    StoreScratch16(outRow, lane, MaskZeroAcc16(LeakyRelu02Acc16(c), oob));\n";
    os << "}\n";
    return os.str();
}

static std::string genRes48_static(const ResBlock48& p, const rdna2_int8::ArenaLayout& arena, bool readPreQ, bool writePreQ) {
    const auto* tl = arena.find(p.passId, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_RES48;
    const float actS = rdna2_int8::K_SCALE_RES48 / 127.0f;
    std::ostringstream os;
    os.precision(9);
    if (!readPreQ) {
        // First pass of chain: fast FP16 conv -> StoreScratchI8Static (faster & lossless input!)
        os << "// Experimental INT8 DP4A v6 STATIC Chain-Entry FP16->PreQ 48->48 ResBlock for mlfi_4k_pass" << p.passId << "\n";
        os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared float g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
        os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
        os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
        os << "    WM16 c = ZeroAcc16();\n";
        os << "    uint sIc = 4160u * gy + (gx << 10u) + " << p.inBase << "u + kz * 307840u;\n";
        os << "    uint wIc = " << p.W0 << "u + gz * 13824u + kz * 4608u;\n";
        os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "        uint sRow = sIc + dy * 4160u; uint wRow = wIc + dy * 1536u;\n";
        os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) Gemm16Scalar(wRow + dx * 512u, LoadScratchTileB(sRow + dx * 32u, lane), c);\n";
        os << "    }\n";
        os << "    if (kz > 0u) {\n";
        emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
        os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (kz == 0u) {\n";
        os << "        [unroll] for (uint s = 0u; s < 2u; ++s) {\n";
        emitSplitKAdd16(os, "            ", "s * 512u + lane");
        os << "        }\n";
        os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
        os << "        uint centerRel = 307840u * gz + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
        os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u]; uint px = (gx << 5u) | lane; bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
        os << "        StoreScratchI8Static(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob), " << invS << "f);\n";
        os << "    }\n}\n";
        return os.str();
    }
    os << "// Experimental INT8 DP4A v6 STATIC Pure-INT32 Split-K=3 (~24 VGPRs!) 48->48 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared int g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint sIc = 4160u * gy + (gx << 10u) + " << p.inBase << "u + kz * 307840u + lane * 32u;\n";
    os << "    uint wIc = " << tl->dstWeightOff << "u + gz * 6912u + kz * 2304u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint sRow = sIc + dy * 4160u;\n";
    os << "        uint wRow = wIc + dy * 768u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    if (readPreQ) {
        os << "            Gemm16Int8(wRow + dx * 256u, ScratchBuffer.Load4(sRow + dx * 32u), ia);\n";
    } else {
        os << "            uint off = sRow + dx * 32u;\n";
        os << "            uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(off), ScratchBuffer.Load4(off + 16u), " << invS << "f);\n";
        os << "            Gemm16Int8(wRow + dx * 256u, q, ia);\n";
    }
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    emitSplitKStoreI16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 2u; ++s) {\n";
    emitSplitKAddI16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        DequantAdd16Static(" << tl->dstScaleOff << "u + gz * 64u, ia, c);\n";
    os << "        uint centerRel = 307840u * gz + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    if (readPreQ) {
        os << "        c = LeakyRelu02Acc16(AddAcc16(c, LoadScratchI8StaticAsAcc16(centerRel + " << p.inBase << "u, lane, " << actS << "f)));\n";
    } else {
        os << "        c = LeakyRelu02Acc16(AddAcc16(c, LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    }
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    if (writePreQ) {
        os << "        StoreScratchI8Static(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob), " << invS << "f);\n";
    } else {
        os << "        StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    }
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genRes96_static(const ResBlock96& p, const rdna2_int8::ArenaLayout& arena, bool readPreQ, bool writePreQ) {
    const auto* tl = arena.find(p.passId, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_RES96;
    const float actS = rdna2_int8::K_SCALE_RES96 / 127.0f;
    std::ostringstream os;
    os.precision(9);
    if (!readPreQ) {
        os << "// Experimental INT8 DP4A v6 STATIC Chain-Entry FP16->PreQ Split-K=6 (Zero-Loop!) 96->96 ResBlock for mlfi_4k_pass" << p.passId << "\n";
        os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared float g_splitK[2560];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
        os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
        os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
        os << "    WM16 c = ZeroAcc16();\n";
        os << "    uint sIc = 4160u * gy + (gx << 10u) + " << p.inBase << "u + kz * 307840u;\n";
        os << "    uint wIc = " << p.W0 << "u + gz * 27648u + kz * 4608u;\n";
        os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "        uint sRow = sIc + dy * 4160u; uint wRow = wIc + dy * 1536u;\n";
        os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) Gemm16Scalar(wRow + dx * 512u, LoadScratchTileB(sRow + dx * 32u, lane), c);\n";
        os << "    }\n";
        os << "    if (kz > 0u) {\n";
        emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
        os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (kz == 0u) {\n";
        os << "        [unroll] for (uint s = 0u; s < 5u; ++s) {\n";
        emitSplitKAdd16(os, "            ", "s * 512u + lane");
        os << "        }\n";
        os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
        os << "        uint centerRel = 307840u * gz + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
        os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u]; uint px = (gx << 5u) | lane; bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
        os << "        StoreScratchI8Static(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob), " << invS << "f);\n";
        os << "    }\n}\n";
        return os.str();
    }
    os << "// Experimental INT8 DP4A v6 STATIC Pure-INT32 Split-K=6 (Zero-Loop! ~24 VGPRs!) 96->96 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared int g_splitK[2560];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint sIc = 4160u * gy + (gx << 10u) + " << p.inBase << "u + kz * 307840u + lane * 32u;\n";
    os << "    uint wIc = " << tl->dstWeightOff << "u + gz * 13824u + kz * 2304u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint sRow = sIc + dy * 4160u;\n";
    os << "        uint wRow = wIc + dy * 768u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    if (readPreQ) {
        os << "            Gemm16Int8(wRow + dx * 256u, ScratchBuffer.Load4(sRow + dx * 32u), ia);\n";
    } else {
        os << "            uint off = sRow + dx * 32u;\n";
        os << "            uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(off), ScratchBuffer.Load4(off + 16u), " << invS << "f);\n";
        os << "            Gemm16Int8(wRow + dx * 256u, q, ia);\n";
    }
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    emitSplitKStoreI16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 5u; ++s) {\n";
    emitSplitKAddI16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        DequantAdd16Static(" << tl->dstScaleOff << "u + gz * 64u, ia, c);\n";
    os << "        uint centerRel = 307840u * gz + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    if (readPreQ) {
        os << "        c = LeakyRelu02Acc16(AddAcc16(c, LoadScratchI8StaticAsAcc16(centerRel + " << p.inBase << "u, lane, " << actS << "f)));\n";
    } else {
        os << "        c = LeakyRelu02Acc16(AddAcc16(c, LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    }
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    if (writePreQ) {
        os << "        StoreScratchI8Static(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob), " << invS << "f);\n";
    } else {
        os << "        StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    }
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genRes128_static(const ResBlock128& p, const rdna2_int8::ArenaLayout& arena, bool readPreQ, bool writePreQ) {
    const auto* tl = arena.find(p.passId, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_RES128;
    const float actS = rdna2_int8::K_SCALE_RES128 / 127.0f;
    std::ostringstream os;
    os.precision(9);
    if (!readPreQ) {
        os << "// Experimental INT8 DP4A v6 STATIC Chain-Entry FP16->PreQ Split-K=8 (Zero-Loop!) 128->128 ResBlock for mlfi_4k_pass" << p.passId << "\n";
        os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared float g_splitK[3584];\n\n[WaveSize(32)]\n[numthreads(32, 1, 8)]\n";
        os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
        os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
        os << "    WM16 c = ZeroAcc16();\n";
        os << "    uint sIc = 2112u * gy + (gx << 10u) + " << p.inBase << "u + kz * 80256u;\n";
        os << "    uint wIc = " << p.W0 << "u + gz * 36864u + kz * 4608u;\n";
        os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "        uint sRow = sIc + dy * 2112u; uint wRow = wIc + dy * 1536u;\n";
        os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) Gemm16Scalar(wRow + dx * 512u, LoadScratchTileB(sRow + dx * 32u, lane), c);\n";
        os << "    }\n";
        os << "    if (kz > 0u) {\n";
        emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
        os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (kz == 0u) {\n";
        os << "        [unroll] for (uint s = 0u; s < 7u; ++s) {\n";
        emitSplitKAdd16(os, "            ", "s * 512u + lane");
        os << "        }\n";
        os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
        os << "        uint centerRel = 80256u * gz + 2112u * (gy + 1u) + ((gx << 10u) | 32u);\n";
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
        os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u]; uint px = (gx << 5u) | lane; bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
        os << "        StoreScratchI8Static(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob), " << invS << "f);\n";
        os << "    }\n}\n";
        return os.str();
    }
    os << "// Experimental INT8 DP4A v6 STATIC Pure-INT32 Split-K=8 (Zero-Loop! ~24 VGPRs!) 128->128 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared int g_splitK[3584];\n\n[WaveSize(32)]\n[numthreads(32, 1, 8)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint sIc = 2112u * gy + (gx << 10u) + " << p.inBase << "u + kz * 80256u + lane * 32u;\n";
    os << "    uint wIc = " << tl->dstWeightOff << "u + gz * 18432u + kz * 2304u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint sRow = sIc + dy * 2112u;\n";
    os << "        uint wRow = wIc + dy * 768u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    if (readPreQ) {
        os << "            Gemm16Int8(wRow + dx * 256u, ScratchBuffer.Load4(sRow + dx * 32u), ia);\n";
    } else {
        os << "            uint off = sRow + dx * 32u;\n";
        os << "            uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(off), ScratchBuffer.Load4(off + 16u), " << invS << "f);\n";
        os << "            Gemm16Int8(wRow + dx * 256u, q, ia);\n";
    }
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    emitSplitKStoreI16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 7u; ++s) {\n";
    emitSplitKAddI16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        DequantAdd16Static(" << tl->dstScaleOff << "u + gz * 64u, ia, c);\n";
    os << "        uint centerRel = 80256u * gz + 2112u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    if (readPreQ) {
        os << "        c = LeakyRelu02Acc16(AddAcc16(c, LoadScratchI8StaticAsAcc16(centerRel + " << p.inBase << "u, lane, " << actS << "f)));\n";
    } else {
        os << "        c = LeakyRelu02Acc16(AddAcc16(c, LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    }
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 5u) | lane;\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    if (writePreQ) {
        os << "        StoreScratchI8Static(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob), " << invS << "f);\n";
    } else {
        os << "        StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    }
    os << "    }\n";
    os << "}\n";
    return os.str();
}

// ============================================================================
// kRes192 (pass26, 29, 32, 35, 38, 41, 44, 47): 192->192 3x3 ResBlocks (Paired-GX Split-K=6)
// Previously slow 16-wide decomp_swm (0.157 ms)! Huge win in FP16, Dynamic INT8, and Static INT8!
// ============================================================================
struct ResBlock192 {
    int passId, cbIdx;
    uint32_t W0, Bias0, inBase, outBase;
};
static const std::vector<ResBlock192> kRes192 = {
    {26, 14,  430592u, 1094144u, 5032080u, 5293200u},
    {29, 15, 1094912u, 1758464u, 5293200u, 5032080u},
    {32, 16, 1759232u, 2422784u, 5032080u, 5293200u},
    {35, 17, 2423552u, 3087104u, 5293200u, 5032080u},
    {38, 18, 3087872u, 3751424u, 5032080u, 5293200u},
    {41, 19, 3752192u, 4415744u, 5293200u, 5032080u},
    {44, 20, 4416512u, 5080064u, 5032080u, 5293200u},
    {47, 21, 5080832u, 5744384u, 5293200u, 5032080u},
};

static std::string genRes192(const ResBlock192& p) {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM Weight + dot2add Split-K=6 Paired-GX RDNA 2 192->192 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << "\ngroupshared float g_splitK[2560];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint row0 = 1088u * gy + (gx << 9u) + " << p.inBase << "u;\n";
    os << "    uint wBase = " << p.W0 << "u + gz * 55296u;\n";
    os << "    uint icStart = kz << 1u;\n";
    os << "    [loop] for (uint k = 0u; k < 2u; ++k) {\n";
    os << "        uint ic = icStart + k;\n";
    os << "        uint sIc = row0 + ic * 21760u;\n";
    os << "        uint wIc = wBase + ic * 4608u;\n";
    os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "            uint sRow = sIc + dy * 1088u;\n";
    os << "            uint wRow = wIc + dy * 1536u;\n";
    os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                Gemm16Scalar(wRow + dx * 512u, LoadScratchTileB(sRow + dx * 32u, lane), c);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 5u; ++s) {\n";
    emitSplitKAdd16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 21760u * gz + 1088u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
    os << "        if (inGrid) {\n";
    os << "            uint px = (gx << 4u) + lane;\n";
    os << "            bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "            StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    os << "        }\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string genRes192_preq(const ResBlock192& p, const rdna2_int8::ArenaLayout& arena, bool readPreQ, bool writePreQ) {
    const auto* tl = arena.find(p.passId, 0);
    std::ostringstream os;
    os << "// Experimental INT8 DP4A Safe-Dynamic PreQ Split-K=6 Paired-GX 192->192 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared float g_splitK[2560];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x;\n";
    os << "    if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint row0 = 1088u * gy + (gx << 9u) + " << p.inBase << "u;\n";
    os << "    uint icStart = kz << 1u;\n";
    if (!readPreQ) {
        os << "    uint wBase = " << p.W0 << "u + gz * 55296u;\n";
        os << "    [loop] for (uint k = 0u; k < 2u; ++k) {\n";
        os << "        uint ic = icStart + k;\n";
        os << "        uint sIc = row0 + ic * 21760u; uint wIc = wBase + ic * 4608u;\n";
        os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "            uint sRow = sIc + dy * 1088u; uint wRow = wIc + dy * 1536u;\n";
        os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) Gemm16Scalar(wRow + dx * 512u, LoadScratchTileB(sRow + dx * 32u, lane), c);\n";
        os << "        }\n    }\n";
    } else {
        os << "    uint wBase = " << tl->dstWeightOff << "u + gz * 27648u;\n";
        os << "    uint sBase = " << tl->dstScaleOff << "u + gz * 2304u;\n";
        os << "    [loop] for (uint k = 0u; k < 2u; ++k) {\n";
        os << "        uint ic = icStart + k;\n";
        os << "        uint sIc = row0 + ic * 21760u + lane * 32u;\n";
        os << "        uint wIc = wBase + ic * 2304u; uint scIc = sBase + ic * 192u;\n";
        os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "            uint sRow = sIc + dy * 1088u; uint wRow = wIc + dy * 768u;\n";
        os << "            WM16 rowAcc = ZeroAcc16();\n";
        os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "                uint off = sRow + dx * 32u;\n";
        os << "                uint4 q = ScratchBuffer.Load4(off);\n";
        os << "                float s = asfloat(ScratchBuffer.Load(off + 16u));\n";
        os << "                IM16 ia = ZeroIAcc16();\n";
        os << "                Gemm16Int8(wRow + dx * 256u, q, ia);\n";
        os << "                AccScaledI16(s, ia, rowAcc);\n";
        os << "            }\n";
        os << "            ApplyWeightScaleAdd16(scIc + dy * 64u, rowAcc, c);\n";
        os << "        }\n    }\n";
    }
    os << "    if (kz > 0u) {\n";
    emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 5u; ++s) {\n";
    emitSplitKAdd16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 21760u * gz + 1088u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    if (readPreQ) {
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchI8AsAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    } else {
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
    }
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
    os << "        if (inGrid) {\n";
    os << "            uint px = (gx << 4u) + lane; bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    if (writePreQ) {
        os << "            StoreScratchI8(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    } else {
        os << "            StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    }
    os << "        }\n    }\n}\n";
    return os.str();
}

static std::string genRes192_static(const ResBlock192& p, const rdna2_int8::ArenaLayout& arena, bool readPreQ, bool writePreQ) {
    const auto* tl = arena.find(p.passId, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_RES192;
    const float actS = rdna2_int8::K_SCALE_RES192 / 127.0f;
    std::ostringstream os;
    os.precision(9);
    if (!readPreQ) {
        os << "// Experimental INT8 DP4A v6 STATIC Chain-Entry FP16->PreQ 192->192 ResBlock for mlfi_4k_pass" << p.passId << "\n";
        os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared float g_splitK[2560];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
        os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
        os << "    uint gx = _gid.x; if ((gx & 1u) != 0u) return;\n";
        os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
        os << "    WM16 c = ZeroAcc16();\n";
        os << "    uint row0 = 1088u * gy + (gx << 9u) + " << p.inBase << "u;\n";
        os << "    uint wBase = " << p.W0 << "u + gz * 55296u; uint icStart = kz << 1u;\n";
        os << "    [loop] for (uint k = 0u; k < 2u; ++k) {\n";
        os << "        uint ic = icStart + k; uint sIc = row0 + ic * 21760u; uint wIc = wBase + ic * 4608u;\n";
        os << "        [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "            uint sRow = sIc + dy * 1088u; uint wRow = wIc + dy * 1536u;\n";
        os << "            [loop] for (uint dx = 0u; dx < 3u; ++dx) Gemm16Scalar(wRow + dx * 512u, LoadScratchTileB(sRow + dx * 32u, lane), c);\n";
        os << "        }\n    }\n";
        os << "    if (kz > 0u) {\n";
        emitSplitKStore16(os, "        ", "(kz - 1u) * 512u + lane");
        os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (kz == 0u) {\n";
        os << "        [unroll] for (uint s = 0u; s < 5u; ++s) {\n";
        emitSplitKAdd16(os, "            ", "s * 512u + lane");
        os << "        }\n";
        os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
        os << "        uint centerRel = 21760u * gz + 1088u * (gy + 1u) + ((gx << 9u) | 32u);\n";
        os << "        c = LeakyRelu02Acc16(AddAcc16(AddAcc16(c, bias), LoadScratchAcc16(centerRel + " << p.inBase << "u, lane)));\n";
        os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u]; bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
        os << "        if (inGrid) {\n";
        os << "            uint px = (gx << 4u) + lane; bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
        os << "            StoreScratchI8Static(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob), " << invS << "f);\n";
        os << "        }\n    }\n}\n";
        return os.str();
    }
    os << "// Experimental INT8 DP4A v6 STATIC Pure-INT32 Split-K=12 (Zero-Loop! 12KB-Tree-LDS!) Paired-GX 192->192 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared int g_splitK[3072];\n\n[WaveSize(32)]\n[numthreads(32, 1, 12)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x; if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint sIc = 1088u * gy + (gx << 9u) + " << p.inBase << "u + kz * 21760u + lane * 32u;\n";
    os << "    uint wIc = " << tl->dstWeightOff << "u + gz * 27648u + kz * 2304u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint sRow = sIc + dy * 1088u; uint wRow = wIc + dy * 768u;\n";
    os << "        [loop] for (uint dx = 0u; dx < 3u; ++dx) Gemm16Int8(wRow + dx * 256u, ScratchBuffer.Load4(sRow + dx * 32u), ia);\n";
    os << "    }\n";
    // 2-stage 12KB-LDS tree reduction (12 -> 6 -> 1)
    os << "    if (kz >= 6u) {\n";
    emitSplitKStoreI16(os, "        ", "(kz - 6u) * 512u + lane");
    os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (kz < 6u) {\n";
    emitSplitKAddI16(os, "        ", "kz * 512u + lane");
    os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (kz > 0u && kz < 6u) {\n";
    emitSplitKStoreI16(os, "        ", "(kz - 1u) * 512u + lane");
    os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 5u; ++s) {\n";
    emitSplitKAddI16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        DequantAdd16Static(" << tl->dstScaleOff << "u + gz * 64u, ia, c);\n";
    os << "        uint centerRel = 21760u * gz + 1088u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(c, LoadScratchI8StaticAsAcc16(centerRel + " << p.inBase << "u, lane, " << actS << "f)));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u]; bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
    os << "        if (inGrid) {\n";
    os << "            uint px = (gx << 4u) + lane; bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    if (writePreQ) {
        os << "            StoreScratchI8Static(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob), " << invS << "f);\n";
    } else {
        os << "            StoreScratch16(centerRel + " << p.outBase << "u, lane, MaskZeroAcc16(c, oob));\n";
    }
    os << "        }\n    }\n}\n";
    return os.str();
}

// ============================================================================
// Planar Stride-2 2x2 Conv (pass61: 64->128, pass90: 48->96) & pass145 (2x2 Upsample 48->32)
// Replaces remaining slow 16-wide decomp_swm passes!
// ============================================================================
struct PlanarStride2 {
    int passId, cbIdx, nIc;
    uint32_t W0, Bias0, inBase, inPlaneStride, inRowStride, outBase, outPlaneStride, outRowStride;
};
static const std::vector<PlanarStride2> kPlanarStride2 = {
    {61, 28, 4, 5996032u, 6061568u, 5032080u,  307840u, 4160u,  6263440u,  80256u, 2112u},
    {90, 43, 3, 8553856u, 8590720u, 7355696u, 1205376u, 8256u, 10971824u, 307840u, 4160u},
};

static std::string genPlanarStride2(const PlanarStride2& p) {
    uint32_t wOcStride = (uint32_t)p.nIc * 2048u;
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM + dot2add Split-K=" << p.nIc << " Paired-GX Planar Stride-2 2x2 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << "\ngroupshared float g_splitK[" << ((p.nIc - 1) * 512) << "];\n\n[WaveSize(32)]\n[numthreads(32, 1, " << p.nIc << ")]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x; if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, ic = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM16 c = ZeroAcc16();\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 10u) | 32u;\n";
    os << "    uint pOff = " << p.inBase << "u + ic * " << p.inPlaneStride << "u;\n";
    os << "    uint r0 = " << p.inRowStride << "u * y0 + x0 + pOff;\n";
    os << "    uint r1 = " << p.inRowStride << "u * y1 + x0 + pOff;\n";
    os << "    uint wIc = " << p.W0 << "u + gz * " << wOcStride << "u + ic * 2048u;\n";
    os << "    Gemm16Scalar(wIc +    0u, LoadScratchTileB_s(r0,       64u, lane), c);\n";
    os << "    Gemm16Scalar(wIc +  512u, LoadScratchTileB_s(r0 + 32u, 64u, lane), c);\n";
    os << "    Gemm16Scalar(wIc + 1024u, LoadScratchTileB_s(r1,       64u, lane), c);\n";
    os << "    Gemm16Scalar(wIc + 1536u, LoadScratchTileB_s(r1 + 32u, 64u, lane), c);\n";
    os << "    if (ic > 0u) {\n";
    emitSplitKStore16(os, "        ", "(ic - 1u) * 512u + lane");
    os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (ic == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < " << (p.nIc - 1) << "u; ++s) {\n";
    emitSplitKAdd16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 bias = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        c = LeakyRelu02Acc16(AddAcc16(c, bias));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
    os << "        if (inGrid) {\n";
    os << "            uint px = (gx << 4u) + lane; bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "            uint outRow = " << p.outBase << "u + " << p.outPlaneStride << "u * gz + " << p.outRowStride << "u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "            StoreScratch16(outRow, lane, MaskZeroAcc16(c, oob));\n";
    os << "        }\n    }\n}\n";
    return os.str();
}

static std::string genPlanarStride2_static(const PlanarStride2& p, const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(p.passId, 0);
    uint32_t wOcStride = (uint32_t)p.nIc * 1024u;
    const float invS = 127.0f / rdna2_int8::K_SCALE_PLANAR;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC Pure-INT32 Split-K=" << p.nIc << " Paired-GX Planar Stride-2 2x2 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra << "\ngroupshared int g_splitK[" << ((p.nIc - 1) * 512) << "];\n\n[WaveSize(32)]\n[numthreads(32, 1, " << p.nIc << ")]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x; if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, ic = WaveReadLaneFirst(_gtid.z);\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 10u) | 32u;\n";
    os << "    uint pOff = " << p.inBase << "u + ic * " << p.inPlaneStride << "u + lane * 64u;\n";
    os << "    uint r0 = " << p.inRowStride << "u * y0 + x0 + pOff;\n";
    os << "    uint r1 = " << p.inRowStride << "u * y1 + x0 + pOff;\n";
    os << "    uint wIc = " << tl->dstWeightOff << "u + gz * " << wOcStride << "u + ic * 1024u;\n";
    os << "    Gemm16Int8(wIc +   0u, QuantClampU8ToI8(ScratchBuffer.Load4(r0 +  0u), ScratchBuffer.Load4(r0 + 16u), " << invS << "f), ia);\n";
    os << "    Gemm16Int8(wIc + 256u, QuantClampU8ToI8(ScratchBuffer.Load4(r0 + 32u), ScratchBuffer.Load4(r0 + 48u), " << invS << "f), ia);\n";
    os << "    Gemm16Int8(wIc + 512u, QuantClampU8ToI8(ScratchBuffer.Load4(r1 +  0u), ScratchBuffer.Load4(r1 + 16u), " << invS << "f), ia);\n";
    os << "    Gemm16Int8(wIc + 768u, QuantClampU8ToI8(ScratchBuffer.Load4(r1 + 32u), ScratchBuffer.Load4(r1 + 48u), " << invS << "f), ia);\n";
    os << "    if (ic > 0u) {\n";
    emitSplitKStoreI16(os, "        ", "(ic - 1u) * 512u + lane");
    os << "    }\n    GroupMemoryBarrierWithGroupSync();\n    if (ic == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < " << (p.nIc - 1) << "u; ++s) {\n";
    emitSplitKAddI16(os, "            ", "s * 512u + lane");
    os << "        }\n";
    os << "        WM16 c = LoadBiasAcc16(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        DequantAdd16Static(" << tl->dstScaleOff << "u + gz * 64u, ia, c);\n";
    os << "        c = LeakyRelu02Acc16(c);\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        bool inGrid = (lane < 16u) || (((gx + 1u) << 4u) < tsz.x);\n";
    os << "        if (inGrid) {\n";
    os << "            uint px = (gx << 4u) + lane; bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "            uint outRow = " << p.outBase << "u + " << p.outPlaneStride << "u * gz + " << p.outRowStride << "u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "            StoreScratch16(outRow, lane, MaskZeroAcc16(c, oob));\n";
    os << "        }\n    }\n}\n";
    return os.str();
}

static std::string gen145() {
    std::ostringstream os;
    os << "// 32-Wide Scalar-SMEM 4-Wave Parallel Subpixel + dot2add Paired-GX 2x2 Upsample (48->32 interleaved) for mlfi_4k_pass145\n";
    os << kRdna2ConvHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass145(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x; if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, sub = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint inBase = 6150320u + 4160u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "    WM16 a = LoadBiasAcc16(10350208u + (gz << 6u));\n";
    os << "    uint wSub = (sub == 0u) ? 0u : ((sub == 1u) ? 1024u : ((sub == 2u) ? 512u : 1536u));\n";
    os << "    uint wBase = 10337920u + gz * 6144u + wSub;\n";
    os << "    [loop] for (uint ic = 0u; ic < 3u; ++ic) {\n";
    os << "        Gemm16Scalar(wBase + ic * 2048u, LoadScratchTileB(inBase + ic * 307840u, lane), a);\n";
    os << "    }\n";
    os << "    a = LeakyRelu02Acc16(a);\n";
    os << "    uint4 tsz = tensorSizes[67u];\n";
    os << "    bool inGrid = (lane < 16u) || (((gx + 1u) << 5u) < tsz.x);\n";
    os << "    if (inGrid) {\n";
    os << "        uint px = ((gx << 5u) + (lane << 1u)) | (sub >> 1u);\n";
    os << "        uint py = (gy << 1u) + (sub & 1u);\n";
    os << "        bool oob = (px >= tsz.x) || (py >= tsz.y);\n";
    os << "        uint outOff = 7073840u + 16512u * (py + 1u) + ((gx << 11u) | 64u) + ((sub >> 1u) * 64u) + (gz << 5u);\n";
    os << "        StoreScratch16_s(outOff, 128u, lane, MaskZeroAcc16(a, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen145_static(const rdna2_int8::ArenaLayout& arena) {
    const auto* tl = arena.find(145, 0);
    const float invS = 127.0f / rdna2_int8::K_SCALE_RES48;
    std::ostringstream os;
    os.precision(9);
    os << "// Experimental INT8 DP4A v6 STATIC 0-BC 1-Barrier 4-Wave 2x2 Upsample (48->32 interleaved) for mlfi_4k_pass145\n";
    os << kRdna2ConvHeader << kRdna2ConvInt8Extra;
    os << "\ngroupshared uint sInQ[3][4][33];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass145(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x; if ((gx & 1u) != 0u) return;\n";
    os << "    uint gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u, sub = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint inBase = 6150320u + 4160u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "    if (sub < 3u) {\n";
    os << "        uint bOff = inBase + sub * 307840u + lane * 32u;\n";
    os << "        uint4 q = QuantClampU8ToI8(ScratchBuffer.Load4(bOff), ScratchBuffer.Load4(bOff + 16u), " << invS << "f);\n";
    os << "        sInQ[sub][0][lane] = q.x; sInQ[sub][1][lane] = q.y; sInQ[sub][2][lane] = q.z; sInQ[sub][3][lane] = q.w;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    uint g = (gz << 2u) + sub;\n";
    os << "    uint wBase = " << tl->dstWeightOff << "u + g * 768u;\n";
    os << "    IM16 ia = ZeroIAcc16();\n";
    os << "    [loop] for (uint ic = 0u; ic < 3u; ++ic) {\n";
    os << "        uint4 q = uint4(sInQ[ic][0][lane], sInQ[ic][1][lane], sInQ[ic][2][lane], sInQ[ic][3][lane]);\n";
    os << "        Gemm16Int8(wBase + ic * 256u, q, ia);\n";
    os << "    }\n";
    os << "    WM16 a = LoadBiasAcc16(10350208u + (gz << 6u));\n";
    os << "    DequantAdd16Static(" << tl->dstScaleOff << "u + g * 64u, ia, a);\n";
    os << "    a = LeakyRelu02Acc16(a);\n";
    os << "    uint4 tsz = tensorSizes[67u];\n";
    os << "    bool inGrid = (lane < 16u) || (((gx + 1u) << 5u) < tsz.x);\n";
    os << "    if (inGrid) {\n";
    os << "        uint px = ((gx << 5u) + (lane << 1u)) | (sub >> 1u);\n";
    os << "        uint py = (gy << 1u) + (sub & 1u);\n";
    os << "        bool oob = (px >= tsz.x) || (py >= tsz.y);\n";
    os << "        uint outOff = 7073840u + 16512u * (py + 1u) + ((gx << 11u) | 64u) + ((sub >> 1u) * 64u) + (gz << 5u);\n";
    os << "        StoreScratch16_s(outOff, 128u, lane, MaskZeroAcc16(a, oob));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <out_rdna2_dir> [--int8|--int8-static]\n", argv[0]);
        return 1;
    }
    std::string outDir = argv[1];
    int int8Mode = 0; // 0=FP16, 1=Dynamic INT8, 2=Static INT8 v6
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--int8") == 0) int8Mode = 1;
        else if (std::strcmp(argv[i], "--int8-static") == 0) int8Mode = 2;
    }
    if (!outDir.empty() && outDir.back() != '\\' && outDir.back() != '/') outDir.push_back('/');
    auto writeS = [&](int pn, const std::string& s) {
        std::ofstream f(outDir + "mlfi_4k_pass" + std::to_string(pn) + "_rdna2.hlsl", std::ios::binary);
        f.write(s.data(), s.size());
    };
    if (int8Mode == 2) {
        const auto arena = rdna2_int8::buildArenaLayout(true);
        writeS(22,  gen22());   // Keep FP16: avoids -3.8 dB FastMotion cliff (~0.5 us delta)
        writeS(24,  gen24());   // Keep FP16: avoids FastMotion pyramid-entry cliff
        writeS(115, gen115_static(arena));
        writeS(145, gen145_static(arena));
        writeS(154, gen154());
        writeS(156, gen156());
        writeS(166, gen166());  // Keep FP16: avoids -3.9 dB HDR 1000-nit Softmax clipping
        writeS(186, gen186_int8(arena));
        writeS(188, gen188());
        for (const auto& p : kPlanarStride2) writeS(p.passId, genPlanarStride2_static(p, arena));
        for (const auto& p : kUpsample2x2)   writeS(p.passId, (p.passId == 50) ? genUpsample2x2_int8(p, arena) : genUpsample2x2_static(p, arena));
        for (const auto& p : kConv32)        writeS(p.passId, (p.passId == 117) ? genConv32_static(p, arena) : genConv32(p));
        for (size_t i = 0; i < kRes48.size(); ++i)  writeS(kRes48[i].passId,  genRes48_static(kRes48[i],  arena, i > 0, i + 1 < kRes48.size()));
        for (const auto& p : kPlanar3x3)     writeS(p.passId, (p.passId == 88) ? genPlanar3x3_int8(p, arena) : genPlanar3x3_static(p, arena));
        for (const auto& p : kStride2)       writeS(p.passId, genStride2_static(p, arena));
        for (size_t i = 0; i < kRes96.size(); ++i)  writeS(kRes96[i].passId,  genRes96_static(kRes96[i],  arena, i > 0, i + 1 < kRes96.size()));
        for (size_t i = 0; i < kRes128.size(); ++i) writeS(kRes128[i].passId, genRes128_static(kRes128[i], arena, i > 0, i + 1 < kRes128.size()));
        for (size_t i = 0; i < kRes192.size(); ++i) writeS(kRes192[i].passId, genRes192_static(kRes192[i], arena, i > 0, i + 1 < kRes192.size()));
        std::printf("Generated 56 Experimental INT8 DP4A v6 STATIC (Full Pure-INT32 + 0-BC LDS + 61/90/145 + 8ch pass154) RDNA 2 shaders!\n");
    } else if (int8Mode == 1) {
        const auto arena = rdna2_int8::buildArenaLayout(false);
        writeS(22,  gen22());
        writeS(24,  gen24());
        writeS(115, gen115());
        writeS(145, gen145());
        writeS(154, gen154());
        writeS(156, gen156());
        writeS(166, gen166());
        writeS(186, gen186_int8(arena));
        writeS(188, gen188());
        for (const auto& p : kPlanarStride2) writeS(p.passId, genPlanarStride2(p));
        for (const auto& p : kUpsample2x2)   writeS(p.passId, genUpsample2x2_int8(p, arena));
        for (const auto& p : kConv32)        writeS(p.passId, genConv32(p));
        for (size_t i = 0; i < kRes48.size(); ++i)  writeS(kRes48[i].passId,  genRes48_preq(kRes48[i],  arena, i > 0, i + 1 < kRes48.size()));
        for (const auto& p : kPlanar3x3)     writeS(p.passId, genPlanar3x3_int8(p, arena));
        for (const auto& p : kStride2)       writeS(p.passId, genStride2(p));
        for (size_t i = 0; i < kRes96.size(); ++i)  writeS(kRes96[i].passId,  genRes96_preq(kRes96[i],  arena, i > 0, i + 1 < kRes96.size()));
        for (size_t i = 0; i < kRes128.size(); ++i) writeS(kRes128[i].passId, genRes128_preq(kRes128[i], arena, i > 0, i + 1 < kRes128.size()));
        for (size_t i = 0; i < kRes192.size(); ++i) writeS(kRes192[i].passId, genRes192_preq(kRes192[i], arena, i > 0, i + 1 < kRes192.size()));
        std::printf("Generated 56 Experimental INT8 DP4A Safe-Dynamic (+Res192/96/128/48 PreQ + 61/90/145) RDNA 2 shaders!\n");
    } else {
        writeS(22,  gen22());
        writeS(24,  gen24());
        writeS(115, gen115());
        writeS(145, gen145());
        writeS(154, gen154());
        writeS(156, gen156());
        writeS(166, gen166());
        writeS(186, gen186());
        writeS(188, gen188());
        for (const auto& p : kPlanarStride2) writeS(p.passId, genPlanarStride2(p));
        for (const auto& p : kUpsample2x2)   writeS(p.passId, genUpsample2x2(p));
        for (const auto& p : kConv32)        writeS(p.passId, genConv32(p));
        for (const auto& p : kRes48)         writeS(p.passId, genRes48(p));
        for (const auto& p : kPlanar3x3)     writeS(p.passId, genPlanar3x3(p));
        for (const auto& p : kStride2)       writeS(p.passId, genStride2(p));
        for (const auto& p : kRes96)         writeS(p.passId, genRes96(p));
        for (const auto& p : kRes128)        writeS(p.passId, genRes128(p));
        for (const auto& p : kRes192)        writeS(p.passId, genRes192(p));
        std::printf("Generated 56 32-Wide Scalar-SMEM + dot2add RDNA 2 Conv/ResBlock/Upsample/Softmax shaders!\n");
    }
    return 0;
}
