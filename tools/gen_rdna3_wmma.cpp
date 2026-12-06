// Copyright (c) 2026 versodv. All Rights Reserved.
// Licensed under the Source-Available (All Rights Reserved) license in LICENSE.
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static uint32_t initFp16Off(uint32_t origOff) {
    return 10657152u + 2u * (origOff - 10385664u);
}

static const char* kHwHeader = R"HLSL(cbuffer CsTensorSizes : register(b1) { uint4 tensorSizes[92]; };
ByteAddressBuffer InitializerBuffer : register(t0);
RWByteAddressBuffer ScratchBuffer : register(u0);
RWByteAddressBuffer AmdExtD3DShaderIntrinsicsUAV : register(u0, space2147420894);

uint AmdExtOp(uint op, uint a, uint b) {
    uint prev;
    AmdExtD3DShaderIntrinsicsUAV.InterlockedCompareExchange(op, a, b, prev);
    return prev;
}

struct WM { uint r0, r1, r2, r3, r4, r5, r6, r7; };

WM ZeroAcc() {
    WM m; m.r0=0; m.r1=0; m.r2=0; m.r3=0; m.r4=0; m.r5=0; m.r6=0; m.r7=0;
    return m;
}

WM LoadWeightA(uint byteOff) {
    uint o = byteOff + ((WaveGetLaneIndex() & 15u) << 5u);
    uint4 a = InitializerBuffer.Load4(o);
    uint4 b = InitializerBuffer.Load4(o + 16u);
    WM m;
    m.r0 = a.x; m.r1 = a.y; m.r2 = a.z; m.r3 = a.w;
    m.r4 = b.x; m.r5 = b.y; m.r6 = b.z; m.r7 = b.w;
    return m;
}

WM LoadScratchB(uint byteOff) {
    uint o = byteOff + ((WaveGetLaneIndex() & 15u) << 5u);
    uint4 a = ScratchBuffer.Load4(o);
    uint4 b = ScratchBuffer.Load4(o + 16u);
    WM m;
    m.r0 = a.x; m.r1 = a.y; m.r2 = a.z; m.r3 = a.w;
    m.r4 = b.x; m.r5 = b.y; m.r6 = b.z; m.r7 = b.w;
    return m;
}

WM LoadScratchB_s(uint byteOff, uint strideBytes) {
    uint o = byteOff + (WaveGetLaneIndex() & 15u) * strideBytes;
    uint4 a = ScratchBuffer.Load4(o);
    uint4 b = ScratchBuffer.Load4(o + 16u);
    WM m;
    m.r0 = a.x; m.r1 = a.y; m.r2 = a.z; m.r3 = a.w;
    m.r4 = b.x; m.r5 = b.y; m.r6 = b.z; m.r7 = b.w;
    return m;
}

WM LoadBiasAcc(uint initBiasByteOff) {
    uint h = AmdExtOp(0x50000029u, initBiasByteOff, 0u);
    uint r = InitializerBuffer.Load(h);
    AmdExtOp(0x5100A629u, r, 0u);
    uint b0 = AmdExtOp(0x52000029u,0u,0u), b1 = AmdExtOp(0x52000129u,0u,0u);
    uint b2 = AmdExtOp(0x52000229u,0u,0u), b3 = AmdExtOp(0x52000329u,0u,0u);
    uint b4 = AmdExtOp(0x52001029u,0u,0u), b5 = AmdExtOp(0x52001129u,0u,0u);
    uint b6 = AmdExtOp(0x52001229u,0u,0u), b7 = AmdExtOp(0x52001329u,0u,0u);
    AmdExtOp(0x50000032u, b0, b1);
    AmdExtOp(0x50000132u, b2, b3);
    AmdExtOp(0x50001032u, b4, b5);
    AmdExtOp(0x50001132u, b6, b7);
    AmdExtOp(0x51002632u, 38u, 0u);
    WM m;
    m.r0 = AmdExtOp(0x52000032u,0u,0u); m.r1 = AmdExtOp(0x52000132u,0u,0u);
    m.r2 = AmdExtOp(0x52000232u,0u,0u); m.r3 = AmdExtOp(0x52000332u,0u,0u);
    m.r4 = AmdExtOp(0x52001032u,0u,0u); m.r5 = AmdExtOp(0x52001132u,0u,0u);
    m.r6 = AmdExtOp(0x52001232u,0u,0u); m.r7 = AmdExtOp(0x52001332u,0u,0u);
    return m;
}

WM WmmaAcc(WM a, WM b, WM c) {
    AmdExtOp(0x50010028u, a.r0, a.r1); AmdExtOp(0x50010128u, a.r2, a.r3);
    AmdExtOp(0x50011028u, a.r4, a.r5); AmdExtOp(0x50011128u, a.r6, a.r7);
    AmdExtOp(0x50020028u, b.r0, b.r1); AmdExtOp(0x50020128u, b.r2, b.r3);
    AmdExtOp(0x50021028u, b.r4, b.r5); AmdExtOp(0x50021128u, b.r6, b.r7);
    AmdExtOp(0x50030028u, c.r0, c.r1); AmdExtOp(0x50030128u, c.r2, c.r3);
    AmdExtOp(0x50031028u, c.r4, c.r5); AmdExtOp(0x50031128u, c.r6, c.r7);
    AmdExtOp(0x51000528u, 0u, 0u);
    WM o;
    o.r0 = AmdExtOp(0x52000028u,0u,0u); o.r1 = AmdExtOp(0x52000128u,0u,0u);
    o.r2 = AmdExtOp(0x52000228u,0u,0u); o.r3 = AmdExtOp(0x52000328u,0u,0u);
    o.r4 = AmdExtOp(0x52001028u,0u,0u); o.r5 = AmdExtOp(0x52001128u,0u,0u);
    o.r6 = AmdExtOp(0x52001228u,0u,0u); o.r7 = AmdExtOp(0x52001328u,0u,0u);
    return o;
}

WM AccToB(WM c) {
    AmdExtOp(0x50000032u, c.r0, c.r1); AmdExtOp(0x50000132u, c.r2, c.r3);
    AmdExtOp(0x50001032u, c.r4, c.r5); AmdExtOp(0x50001132u, c.r6, c.r7);
    AmdExtOp(0x51002632u, 20u, 1u);
    WM o;
    o.r0 = AmdExtOp(0x52000032u,0u,0u); o.r1 = AmdExtOp(0x52000132u,0u,0u);
    o.r2 = AmdExtOp(0x52000232u,0u,0u); o.r3 = AmdExtOp(0x52000332u,0u,0u);
    o.r4 = AmdExtOp(0x52001032u,0u,0u); o.r5 = AmdExtOp(0x52001132u,0u,0u);
    o.r6 = AmdExtOp(0x52001232u,0u,0u); o.r7 = AmdExtOp(0x52001332u,0u,0u);
    return o;
}

WM BToAcc(WM b) {
    AmdExtOp(0x50000032u, b.r0, b.r1); AmdExtOp(0x50000132u, b.r2, b.r3);
    AmdExtOp(0x50001032u, b.r4, b.r5); AmdExtOp(0x50001132u, b.r6, b.r7);
    AmdExtOp(0x51001432u, 38u, 0u);
    WM o;
    o.r0 = AmdExtOp(0x52000032u,0u,0u); o.r1 = AmdExtOp(0x52000132u,0u,0u);
    o.r2 = AmdExtOp(0x52000232u,0u,0u); o.r3 = AmdExtOp(0x52000332u,0u,0u);
    o.r4 = AmdExtOp(0x52001032u,0u,0u); o.r5 = AmdExtOp(0x52001132u,0u,0u);
    o.r6 = AmdExtOp(0x52001232u,0u,0u); o.r7 = AmdExtOp(0x52001332u,0u,0u);
    return o;
}

WM ReluAcc(WM c) {
    WM o;
    o.r0 = asuint(max(asfloat(c.r0), 0.0f)); o.r1 = asuint(max(asfloat(c.r1), 0.0f));
    o.r2 = asuint(max(asfloat(c.r2), 0.0f)); o.r3 = asuint(max(asfloat(c.r3), 0.0f));
    o.r4 = asuint(max(asfloat(c.r4), 0.0f)); o.r5 = asuint(max(asfloat(c.r5), 0.0f));
    o.r6 = asuint(max(asfloat(c.r6), 0.0f)); o.r7 = asuint(max(asfloat(c.r7), 0.0f));
    return o;
}

float lrelu02(float x) { return (x > 0.0f) ? x : (x * 0.2f); }
WM LeakyRelu02Acc(WM c) {
    WM o;
    o.r0 = asuint(lrelu02(asfloat(c.r0))); o.r1 = asuint(lrelu02(asfloat(c.r1)));
    o.r2 = asuint(lrelu02(asfloat(c.r2))); o.r3 = asuint(lrelu02(asfloat(c.r3)));
    o.r4 = asuint(lrelu02(asfloat(c.r4))); o.r5 = asuint(lrelu02(asfloat(c.r5)));
    o.r6 = asuint(lrelu02(asfloat(c.r6))); o.r7 = asuint(lrelu02(asfloat(c.r7)));
    return o;
}

WM AddAcc(WM a, WM b) {
    WM o;
    o.r0 = asuint(asfloat(a.r0)+asfloat(b.r0)); o.r1 = asuint(asfloat(a.r1)+asfloat(b.r1));
    o.r2 = asuint(asfloat(a.r2)+asfloat(b.r2)); o.r3 = asuint(asfloat(a.r3)+asfloat(b.r3));
    o.r4 = asuint(asfloat(a.r4)+asfloat(b.r4)); o.r5 = asuint(asfloat(a.r5)+asfloat(b.r5));
    o.r6 = asuint(asfloat(a.r6)+asfloat(b.r6)); o.r7 = asuint(asfloat(a.r7)+asfloat(b.r7));
    return o;
}

WM MaskZeroAcc(WM c, bool oob) {
    WM o;
    o.r0 = oob ? 0u : c.r0; o.r1 = oob ? 0u : c.r1;
    o.r2 = oob ? 0u : c.r2; o.r3 = oob ? 0u : c.r3;
    o.r4 = oob ? 0u : c.r4; o.r5 = oob ? 0u : c.r5;
    o.r6 = oob ? 0u : c.r6; o.r7 = oob ? 0u : c.r7;
    return o;
}

void StoreScratchB(uint byteOff, WM b) {
    uint h = AmdExtOp(0x5000002Au, byteOff, 32u);
    uint r = ScratchBuffer.Load(h);
    AmdExtOp(0x5100002Au, b.r0, b.r1); AmdExtOp(0x5100012Au, b.r2, b.r3);
    AmdExtOp(0x5100102Au, b.r4, b.r5); AmdExtOp(0x5100112Au, b.r6, b.r7);
    AmdExtOp(0x5200942Au, r, 0u);
}

void StoreScratchB_s(uint byteOff, uint strideBytes, WM b) {
    uint h = AmdExtOp(0x5000002Au, byteOff, strideBytes);
    uint r = ScratchBuffer.Load(h);
    AmdExtOp(0x5100002Au, b.r0, b.r1); AmdExtOp(0x5100012Au, b.r2, b.r3);
    AmdExtOp(0x5100102Au, b.r4, b.r5); AmdExtOp(0x5100112Au, b.r6, b.r7);
    AmdExtOp(0x5200942Au, r, 0u);
}

uint ScrFp16(uint origOff) { return 58397248u + (origOff << 1u); }
)HLSL";

static std::string gen154() {
    std::ostringstream os;
    os << "// Zero-alloca 2x2-tiled RDNA 3 FP16 WMMA shader for mlfi_4k_pass154\n";
    os << kHwHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 1)]\n";
    os << "void mlfi_4k_pass154(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u;\n";
    os << "    uint oc0 = gz << 1u;\n";
    os << "    WM c00 = LoadBiasAcc(10372992u + (oc0 << 6u)); WM c01 = c00;\n";
    os << "    WM c10 = LoadBiasAcc(10372992u + ((oc0 | 1u) << 6u)); WM c11 = c10;\n";
    os << "    uint xBase0 = gx * 1536u;\n";
    os << "    uint wBase0 = 10354560u + oc0 * 9216u;\n";
    os << "    uint wBase1 = wBase0 + 9216u;\n";
    for (int dy = 0; dy < 3; ++dy) os << "    uint row" << dy << " = 46176u * (gy + " << dy << "u) + xBase0;\n";
    for (int dy = 0; dy < 3; ++dy) {
        for (int dx = 0; dx < 3; ++dx) {
            int tap = dy * 3 + dx;
            for (int ic = 0; ic < 2; ++ic) {
                uint32_t sOff = dx * 48u + ic * 32u;
                uint32_t wOff = ic * 4608u + tap * 512u;
                os << "    {\n";
                os << "        WM b0 = LoadScratchB_s(row" << dy << " + " << sOff << "u, 48u);\n";
                os << "        WM b1 = LoadScratchB_s(row" << dy << " + " << (sOff + 768u) << "u, 48u);\n";
                os << "        WM w0 = LoadWeightA(wBase0 + " << wOff << "u);\n";
                os << "        WM w1 = LoadWeightA(wBase1 + " << wOff << "u);\n";
                os << "        c00 = WmmaAcc(w0, b0, c00); c01 = WmmaAcc(w0, b1, c01);\n";
                os << "        c10 = WmmaAcc(w1, b0, c10); c11 = WmmaAcc(w1, b1, c11);\n";
                os << "    }\n";
            }
        }
    }
    os << "    uint4 tsz = tensorSizes[73u];\n";
    os << "    uint px0 = (gx << 5u) | (gtid & 15u);\n";
    os << "    uint px1 = ((gx << 5u) + 16u) | (gtid & 15u);\n";
    os << "    bool oob0 = (px0 >= tsz.x) || (gy >= tsz.y);\n";
    os << "    bool oob1 = (px1 >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 25027392u + 30784u * (gy + 1u) + ((gx << 10u) | 32u) + oc0 * 16684928u;\n";
    os << "    StoreScratchB(outRow,                  AccToB(MaskZeroAcc(ReluAcc(c00), oob0)));\n";
    os << "    StoreScratchB(outRow + 512u,           AccToB(MaskZeroAcc(ReluAcc(c01), oob1)));\n";
    os << "    StoreScratchB(outRow + 16684928u,      AccToB(MaskZeroAcc(ReluAcc(c10), oob0)));\n";
    os << "    StoreScratchB(outRow + 16684928u+512u, AccToB(MaskZeroAcc(ReluAcc(c11), oob1)));\n";
    os << "}\n";
    return os.str();
}

static std::string gen156() {
    std::ostringstream os;
    os << "// Zero-alloca Multi-Wave-OC(3) 2x-tiled RDNA 3 FP16 WMMA shader for mlfi_4k_pass156\n";
    os << kHwHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass156(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, oc = gz * 3u + WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM c0 = LoadBiasAcc(10385408u + oc * 64u); WM c1 = c0;\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 11u) | 32u;\n";
    os << "    uint r0 = 30784u * y0 + x0, r1 = 30784u * y1 + x0;\n";
    os << "    uint wBase = 10373120u + oc * 4096u;\n";
    const char* rN[2] = {"r0", "r1"};
    const uint32_t plB[2] = {25027392u, 41712320u};
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int tap = dy * 2 + dx;
            for (int ic = 0; ic < 2; ++ic) {
                uint32_t sOff = plB[ic] + dx * 32u;
                uint32_t wOff = ic * 2048u + tap * 512u;
                os << "    { WM b0 = LoadScratchB_s(" << rN[dy] << " + " << sOff << "u, 64u); WM b1 = LoadScratchB_s(" << rN[dy] << " + " << (sOff + 1024u) << "u, 64u); WM w = LoadWeightA(wBase + " << wOff << "u); c0 = WmmaAcc(w, b0, c0); c1 = WmmaAcc(w, b1, c1); }\n";
            }
        }
    }
    os << "    uint4 tsz = tensorSizes[74u];\n";
    os << "    uint px0 = (gx << 5u) | (gtid & 15u), px1 = ((gx << 5u) + 16u) | (gtid & 15u);\n";
    os << "    bool oob0 = (px0 >= tsz.x) || (gy >= tsz.y), oob1 = (px1 >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 7712u * (gy + 1u) + ((gx << 9u) | 16u) + oc * 2097664u;\n";
    os << "    StoreScratchB(ScrFp16(outRow),        AccToB(MaskZeroAcc(c0, oob0)));\n";
    os << "    StoreScratchB(ScrFp16(outRow + 256u), AccToB(MaskZeroAcc(c1, oob1)));\n";
    os << "}\n";
    return os.str();
}

static std::string gen166() {
    std::ostringstream os;
    os << "// Zero-alloca Multi-Wave-OC(4) 2x-tiled RDNA 3 FP16 WMMA shader for mlfi_4k_pass166\n";
    os << kHwHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass166(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, oc = (gz << 2u) + WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM c0 = LoadBiasAcc(10447104u + oc * 64u); WM c1 = c0;\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 10u) | 16u;\n";
    os << "    uint r0 = 7712u * y0 + x0, r1 = 7712u * y1 + x0;\n";
    os << "    uint wBase = " << initFp16Off(10434816u) << "u + oc * 6144u;\n";
    const char* rN[2] = {"r0", "r1"};
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int tap = dy * 2 + dx;
            for (int ic = 0; ic < 3; ++ic) {
                uint32_t sOff = ic * 2097664u + dx * 16u;
                uint32_t wStep = 2u * (ic * 1024u + tap * 256u);
                os << "    { WM b0 = LoadScratchB_s(ScrFp16(" << rN[dy] << " + " << sOff << "u), 64u); WM b1 = LoadScratchB_s(ScrFp16(" << rN[dy] << " + " << (sOff + 512u) << "u), 64u); WM w = LoadWeightA(wBase + " << wStep << "u); c0 = WmmaAcc(w, b0, c0); c1 = WmmaAcc(w, b1, c1); }\n";
            }
        }
    }
    os << "    uint4 tsz = tensorSizes[79u];\n";
    os << "    uint px0 = (gx << 5u) | (gtid & 15u), px1 = ((gx << 5u) + 16u) | (gtid & 15u);\n";
    os << "    bool oob0 = (px0 >= tsz.x) || (gy >= tsz.y), oob1 = (px1 >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = 6292992u + 4128u * (gy + 1u) + ((gx << 9u) | 16u) + oc * 565536u;\n";
    os << "    StoreScratchB(ScrFp16(outRow),        AccToB(MaskZeroAcc(c0, oob0)));\n";
    os << "    StoreScratchB(ScrFp16(outRow + 256u), AccToB(MaskZeroAcc(c1, oob1)));\n";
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
    os << "// Zero-alloca Multi-Wave-OC(" << p.nOc << ") 2x-tiled RDNA 3 FP16 WMMA 3x3 Conv + LeakyReLU(0.2) for mlfi_4k_pass" << p.passId << "\n";
    os << kHwHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, " << p.nOc << ")]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, oc = gz * " << p.nOc << "u + WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM c0 = LoadBiasAcc(" << p.Bias0 << "u + oc * 64u); WM c1 = c0;\n";
    os << "    uint xBase = gx << 10u;\n";
    os << "    uint row0 = " << p.rowStride << "u * gy + xBase;\n";
    os << "    uint wBase = " << p.W0 << "u + oc * " << wOcStride << "u;\n";
    os << "    [loop] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint r = row0 + dy * " << p.rowStride << "u + " << p.inBase << "u;\n";
    os << "        uint wDy = wBase + dy * 1536u;\n";
    os << "        [unroll] for (uint ic = 0u; ic < " << p.nIc << "u; ++ic) {\n";
    os << "            uint sIc = r + ic * " << p.planeStride << "u;\n";
    os << "            uint wIc = wDy + ic * 4608u;\n";
    os << "            [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                WM b0 = LoadScratchB(sIc + dx * 32u);\n";
    os << "                WM b1 = LoadScratchB(sIc + dx * 32u + 512u);\n";
    os << "                WM w  = LoadWeightA(wIc + dx * 512u);\n";
    os << "                c0 = WmmaAcc(w, b0, c0); c1 = WmmaAcc(w, b1, c1);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    uint px0 = (gx << 5u) | (gtid & 15u), px1 = ((gx << 5u) + 16u) | (gtid & 15u);\n";
    os << "    bool oob0 = (px0 >= tsz.x) || (gy >= tsz.y), oob1 = (px1 >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = " << p.outBase << "u + row0 + " << p.rowStride << "u + 32u + oc * " << p.planeStride << "u;\n";
    os << "    StoreScratchB(outRow,        AccToB(MaskZeroAcc(LeakyRelu02Acc(c0), oob0)));\n";
    os << "    StoreScratchB(outRow + 512u, AccToB(MaskZeroAcc(LeakyRelu02Acc(c1), oob1)));\n";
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
    os << "// Zero-alloca Multi-Wave-OC(" << p.nOc << ") 2x-tiled RDNA 3 FP16 WMMA Stride-2 2x2 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kHwHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, " << p.nOc << ")]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, oc = gz * " << p.nOc << "u + WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM c0 = LoadBiasAcc(" << p.Bias0 << "u + oc * 64u); WM c1 = c0;\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 12u) | 64u;\n";
    os << "    uint r0 = " << p.inRowStride << "u * y0 + x0 + " << p.inBase << "u;\n";
    os << "    uint r1 = " << p.inRowStride << "u * y1 + x0 + " << p.inBase << "u;\n";
    os << "    uint wBase = " << p.W0 << "u + oc * 4096u;\n";
    const char* rN[2] = {"r0", "r1"};
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int tap = dy * 2 + dx;
            for (int ic = 0; ic < 2; ++ic) {
                uint32_t sAdd = (uint32_t)dx * 64u + (uint32_t)ic * 32u;
                uint32_t wOff = (uint32_t)ic * 2048u + (uint32_t)tap * 512u;
                os << "    { WM b0 = LoadScratchB_s(" << rN[dy] << " + " << sAdd << "u, 128u); WM b1 = LoadScratchB_s(" << rN[dy] << " + " << (sAdd + 2048u) << "u, 128u); WM w = LoadWeightA(wBase + " << wOff << "u); c0 = WmmaAcc(w, b0, c0); c1 = WmmaAcc(w, b1, c1); }\n";
            }
        }
    }
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    uint px0 = (gx << 5u) | (gtid & 15u), px1 = ((gx << 5u) + 16u) | (gtid & 15u);\n";
    os << "    bool oob0 = (px0 >= tsz.x) || (gy >= tsz.y), oob1 = (px1 >= tsz.x) || (gy >= tsz.y);\n";
    os << "    uint outRow = " << p.outBase << "u + " << p.outRowStride << "u * (gy + 1u) + ((gx << 10u) | 32u) + oc * " << p.outPlaneStride << "u;\n";
    os << "    StoreScratchB(outRow,        AccToB(MaskZeroAcc(LeakyRelu02Acc(c0), oob0)));\n";
    os << "    StoreScratchB(outRow + 512u, AccToB(MaskZeroAcc(LeakyRelu02Acc(c1), oob1)));\n";
    os << "}\n";
    return os.str();
}

static std::string gen186() {
    std::ostringstream os;
    os << "// Zero-alloca 4-Wave Parallel Subpixel RDNA 3 FP16 WMMA 2x2 Upsample for mlfi_4k_pass186\n";
    os << kHwHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass186(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, sub = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint inOff = 7712u * (gy + 1u) + ((gx << 8u) | 16u) + 6292992u;\n";
    os << "    WM a = LoadBiasAcc(10647680u + (gz << 6u));\n";
    os << "    uint wSub = (sub == 0u) ? 0u : ((sub == 1u) ? 1024u : ((sub == 2u) ? 512u : 1536u));\n";
    os << "    uint wBase = " << initFp16Off(10641536u) << "u + gz * 6144u + wSub;\n";
    os << "    a = WmmaAcc(LoadWeightA(wBase +    0u), LoadScratchB(ScrFp16(inOff)), a);\n";
    os << "    a = WmmaAcc(LoadWeightA(wBase + 2048u), LoadScratchB(ScrFp16(inOff + 2097664u)), a);\n";
    os << "    a = WmmaAcc(LoadWeightA(wBase + 4096u), LoadScratchB(ScrFp16(inOff + 4195328u)), a);\n";
    os << "    uint4 tsz = tensorSizes[89u];\n";
    os << "    uint px = (((gtid << 1u) & 30u) | (gx << 5u)) | (sub >> 1u);\n";
    os << "    uint py = (gy << 1u) + (sub & 1u);\n";
    os << "    bool oob = (px >= tsz.x) || (py >= tsz.y);\n";
    os << "    uint outOff = 12585984u + gz * 16684928u + 30784u * (py + 1u) + ((gx << 10u) | 32u) + ((sub >> 1u) * 32u);\n";
    os << "    StoreScratchB_s(outOff, 64u, AccToB(MaskZeroAcc(a, oob)));\n";
    os << "}\n";
    return os.str();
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
    os << "// Zero-alloca 4-Wave Parallel Subpixel RDNA 3 FP16 WMMA 2x2 Upsample for mlfi_4k_pass" << p.passId << "\n";
    os << kHwHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, sub = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM a = LoadBiasAcc(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "    uint wSub = (sub == 0u) ? 0u : ((sub == 1u) ? 1024u : ((sub == 2u) ? 512u : 1536u));\n";
    os << "    uint wBase = " << p.W0 << "u + gz * " << wOcStride << "u + wSub;\n";
    os << "    uint inBase = " << p.inBase << "u + " << p.inRowStride << "u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "    [loop] for (uint ic = 0u; ic < " << p.nIc << "u; ++ic) {\n";
    os << "        a = WmmaAcc(LoadWeightA(wBase + ic * 2048u), LoadScratchB(inBase + ic * " << p.inPlaneStride << "u), a);\n";
    os << "    }\n";
    os << "    a = LeakyRelu02Acc(a);\n";
    os << "    uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "    uint px = (((gtid << 1u) & 30u) | (gx << 5u)) | (sub >> 1u);\n";
    os << "    uint py = (gy << 1u) + (sub & 1u);\n";
    os << "    bool oob = (px >= tsz.x) || (py >= tsz.y);\n";
    os << "    uint outOff = " << p.outBase << "u + " << p.outPlaneStride << "u * gz + " << p.outRowStride << "u * (py + 1u) + ((gx << 10u) | 32u) + ((sub >> 1u) * 32u);\n";
    os << "    StoreScratchB_s(outOff, 64u, AccToB(MaskZeroAcc(a, oob)));\n";
    os << "}\n";
    return os.str();
}

struct ResBlock96 { int passId, cbIdx; uint32_t W0, Bias0, inBase, outBase; };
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
    os << "// Zero-alloca Split-K=2 2x-tiled RDNA 3 FP16 WMMA 96->96 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kHwHeader << "\ngroupshared uint g_splitK[512];\n\n[WaveSize(32)]\n[numthreads(32, 1, 2)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM c0 = ZeroAcc(), c1 = ZeroAcc();\n";
    os << "    uint row0 = 4160u * gy + (gx << 10u) + " << p.inBase << "u;\n";
    os << "    uint wBase = " << p.W0 << "u + gz * 27648u;\n";
    os << "    uint icStart = kz * 3u;\n";
    os << "    [loop] for (uint k = 0u; k < 3u; ++k) {\n";
    os << "        uint ic = icStart + k;\n";
    os << "        uint sIc = row0 + ic * 307840u;\n";
    os << "        uint wIc = wBase + ic * 4608u;\n";
    os << "        [unroll] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "            uint sRow = sIc + dy * 4160u;\n";
    os << "            uint wRow = wIc + dy * 1536u;\n";
    os << "            [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                WM b0 = LoadScratchB(sRow + dx * 32u);\n";
    os << "                WM b1 = LoadScratchB(sRow + dx * 32u + 512u);\n";
    os << "                WM w  = LoadWeightA(wRow + dx * 512u);\n";
    os << "                c0 = WmmaAcc(w, b0, c0); c1 = WmmaAcc(w, b1, c1);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz == 1u) {\n";
    os << "        g_splitK[gtid +   0u] = c0.r0; g_splitK[gtid +  32u] = c0.r1; g_splitK[gtid +  64u] = c0.r2; g_splitK[gtid +  96u] = c0.r3;\n";
    os << "        g_splitK[gtid + 128u] = c0.r4; g_splitK[gtid + 160u] = c0.r5; g_splitK[gtid + 192u] = c0.r6; g_splitK[gtid + 224u] = c0.r7;\n";
    os << "        g_splitK[gtid + 256u] = c1.r0; g_splitK[gtid + 288u] = c1.r1; g_splitK[gtid + 320u] = c1.r2; g_splitK[gtid + 352u] = c1.r3;\n";
    os << "        g_splitK[gtid + 384u] = c1.r4; g_splitK[gtid + 416u] = c1.r5; g_splitK[gtid + 448u] = c1.r6; g_splitK[gtid + 480u] = c1.r7;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        WM p0, p1;\n";
    os << "        p0.r0 = g_splitK[gtid +   0u]; p0.r1 = g_splitK[gtid +  32u]; p0.r2 = g_splitK[gtid +  64u]; p0.r3 = g_splitK[gtid +  96u];\n";
    os << "        p0.r4 = g_splitK[gtid + 128u]; p0.r5 = g_splitK[gtid + 160u]; p0.r6 = g_splitK[gtid + 192u]; p0.r7 = g_splitK[gtid + 224u];\n";
    os << "        p1.r0 = g_splitK[gtid + 256u]; p1.r1 = g_splitK[gtid + 288u]; p1.r2 = g_splitK[gtid + 320u]; p1.r3 = g_splitK[gtid + 352u];\n";
    os << "        p1.r4 = g_splitK[gtid + 384u]; p1.r5 = g_splitK[gtid + 416u]; p1.r6 = g_splitK[gtid + 448u]; p1.r7 = g_splitK[gtid + 480u];\n";
    os << "        WM bias = LoadBiasAcc(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 307840u * gz + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    os << "        c0 = LeakyRelu02Acc(AddAcc(AddAcc(AddAcc(c0, p0), bias), BToAcc(LoadScratchB(centerRel + " << p.inBase << "u))));\n";
    os << "        c1 = LeakyRelu02Acc(AddAcc(AddAcc(AddAcc(c1, p1), bias), BToAcc(LoadScratchB(centerRel + " << (p.inBase + 512u) << "u))));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px0 = (gx << 5u) | (gtid & 15u), px1 = ((gx << 5u) + 16u) | (gtid & 15u);\n";
    os << "        bool oob0 = (px0 >= tsz.x) || (gy >= tsz.y), oob1 = (px1 >= tsz.x) || (gy >= tsz.y);\n";
    os << "        StoreScratchB(centerRel + " << p.outBase << "u,        AccToB(MaskZeroAcc(c0, oob0)));\n";
    os << "        StoreScratchB(centerRel + " << (p.outBase + 512u) << "u, AccToB(MaskZeroAcc(c1, oob1)));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

struct ResBlock128 { int passId, cbIdx; uint32_t W0, Bias0, inBase, outBase; };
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
    os << "// Zero-alloca Split-K=4 2x-tiled RDNA 3 FP16 WMMA 128->128 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kHwHeader << "\ngroupshared uint g_splitK[1536];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM c0 = ZeroAcc(), c1 = ZeroAcc();\n";
    os << "    uint row0 = 2112u * gy + (gx << 10u) + " << p.inBase << "u;\n";
    os << "    uint wBase = " << p.W0 << "u + gz * 36864u;\n";
    os << "    uint icStart = kz << 1u;\n";
    os << "    [loop] for (uint k = 0u; k < 2u; ++k) {\n";
    os << "        uint ic = icStart + k;\n";
    os << "        uint sIc = row0 + ic * 80256u;\n";
    os << "        uint wIc = wBase + ic * 4608u;\n";
    os << "        [unroll] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "            uint sRow = sIc + dy * 2112u;\n";
    os << "            uint wRow = wIc + dy * 1536u;\n";
    os << "            [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                WM b0 = LoadScratchB(sRow + dx * 32u);\n";
    os << "                WM b1 = LoadScratchB(sRow + dx * 32u + 512u);\n";
    os << "                WM w  = LoadWeightA(wRow + dx * 512u);\n";
    os << "                c0 = WmmaAcc(w, b0, c0); c1 = WmmaAcc(w, b1, c1);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    os << "        uint base = (kz - 1u) * 512u + gtid;\n";
    os << "        g_splitK[base +   0u] = c0.r0; g_splitK[base +  32u] = c0.r1; g_splitK[base +  64u] = c0.r2; g_splitK[base +  96u] = c0.r3;\n";
    os << "        g_splitK[base + 128u] = c0.r4; g_splitK[base + 160u] = c0.r5; g_splitK[base + 192u] = c0.r6; g_splitK[base + 224u] = c0.r7;\n";
    os << "        g_splitK[base + 256u] = c1.r0; g_splitK[base + 288u] = c1.r1; g_splitK[base + 320u] = c1.r2; g_splitK[base + 352u] = c1.r3;\n";
    os << "        g_splitK[base + 384u] = c1.r4; g_splitK[base + 416u] = c1.r5; g_splitK[base + 448u] = c1.r6; g_splitK[base + 480u] = c1.r7;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 3u; ++s) {\n";
    os << "            uint base = s * 512u + gtid;\n";
    os << "            WM p0, p1;\n";
    os << "            p0.r0 = g_splitK[base +   0u]; p0.r1 = g_splitK[base +  32u]; p0.r2 = g_splitK[base +  64u]; p0.r3 = g_splitK[base +  96u];\n";
    os << "            p0.r4 = g_splitK[base + 128u]; p0.r5 = g_splitK[base + 160u]; p0.r6 = g_splitK[base + 192u]; p0.r7 = g_splitK[base + 224u];\n";
    os << "            p1.r0 = g_splitK[base + 256u]; p1.r1 = g_splitK[base + 288u]; p1.r2 = g_splitK[base + 320u]; p1.r3 = g_splitK[base + 352u];\n";
    os << "            p1.r4 = g_splitK[base + 384u]; p1.r5 = g_splitK[base + 416u]; p1.r6 = g_splitK[base + 448u]; p1.r7 = g_splitK[base + 480u];\n";
    os << "            c0 = AddAcc(c0, p0); c1 = AddAcc(c1, p1);\n";
    os << "        }\n";
    os << "        WM bias = LoadBiasAcc(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 80256u * gz + 2112u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    os << "        c0 = LeakyRelu02Acc(AddAcc(AddAcc(c0, bias), BToAcc(LoadScratchB(centerRel + " << p.inBase << "u))));\n";
    os << "        c1 = LeakyRelu02Acc(AddAcc(AddAcc(c1, bias), BToAcc(LoadScratchB(centerRel + " << (p.inBase + 512u) << "u))));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px0 = (gx << 5u) | (gtid & 15u), px1 = ((gx << 5u) + 16u) | (gtid & 15u);\n";
    os << "        bool oob0 = (px0 >= tsz.x) || (gy >= tsz.y), oob1 = (px1 >= tsz.x) || (gy >= tsz.y);\n";
    os << "        StoreScratchB(centerRel + " << p.outBase << "u,        AccToB(MaskZeroAcc(c0, oob0)));\n";
    os << "        StoreScratchB(centerRel + " << (p.outBase + 512u) << "u, AccToB(MaskZeroAcc(c1, oob1)));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen188() {
    // 32-Wide Scalar-SMEM + Native dot2add 5-Channel Zero-LDS Softmax (ZERO AmdExt overhead, 5/16 = 3.2x fewer FLOPs!)
    return R"HLSL(// Ultra-Fast 32-Wide Scalar-SMEM + dot2add 5-Channel Zero-LDS Softmax for mlfi_4k_pass188
cbuffer CsTensorSizes : register(b1) { uint4 tensorSizes[92]; };
ByteAddressBuffer InitializerBuffer : register(t0);
RWByteAddressBuffer ScratchBuffer : register(u0);

float16_t2 U2H2(uint u) { return float16_t2(asfloat16(uint16_t(u & 0xFFFFu)), asfloat16(uint16_t(u >> 16u))); }
struct H8 { float16_t2 v0, v1, v2, v3; };
struct TileB { H8 lo; H8 hi; };
H8 UnpackU4ToH8(uint4 u) { H8 h; h.v0=U2H2(u.x); h.v1=U2H2(u.y); h.v2=U2H2(u.z); h.v3=U2H2(u.w); return h; }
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

[WaveSize(32)]
[numthreads(32, 1, 1)]
void mlfi_4k_pass188(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {
    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, lane = _gtid.x & 31u;
    uint biasOff = 10657024u + (gz << 6u);
    float4 b03 = asfloat(InitializerBuffer.Load4(biasOff));
    float o0 = b03.x, o1 = b03.y, o2 = b03.z, o3 = b03.w;
    float o4 = asfloat(InitializerBuffer.Load(biasOff + 16u));
    uint xLane = (gx << 10u) + (lane << 5u);
    uint wBase = 10647808u + gz * 9216u;
    [loop] for (uint dy = 0u; dy < 3u; ++dy) {
        uint row = 30784u * (gy + dy) + xLane;
        uint wDy = wBase + dy * 1536u;
        [loop] for (uint dx = 0u; dx < 3u; ++dx) {
            [loop] for (uint ic = 0u; ic < 2u; ++ic) {
                uint sOff = row + (ic == 0u ? 12585984u : 29270912u) + dx * 32u;
                TileB b;
                b.lo = UnpackU4ToH8(ScratchBuffer.Load4(sOff));
                b.hi = UnpackU4ToH8(ScratchBuffer.Load4(sOff + 16u));
                uint wTap = wDy + ic * 4608u + dx * 512u;
                o0 = Dot16Acc(InitializerBuffer.Load4(wTap +   0u), InitializerBuffer.Load4(wTap +  16u), b, o0);
                o1 = Dot16Acc(InitializerBuffer.Load4(wTap +  32u), InitializerBuffer.Load4(wTap +  48u), b, o1);
                o2 = Dot16Acc(InitializerBuffer.Load4(wTap +  64u), InitializerBuffer.Load4(wTap +  80u), b, o2);
                o3 = Dot16Acc(InitializerBuffer.Load4(wTap +  96u), InitializerBuffer.Load4(wTap + 112u), b, o3);
                o4 = Dot16Acc(InitializerBuffer.Load4(wTap + 128u), InitializerBuffer.Load4(wTap + 144u), b, o4);
            }
        }
    }
    uint4 tsz = tensorSizes[90u];
    uint px = (gx << 5u) | lane;
    bool oob = (px >= tsz.x) || (gy >= tsz.y);
    if (oob) { o0 = 0.0f; o1 = 0.0f; o2 = 0.0f; o3 = 0.0f; o4 = 0.0f; }
    o0 = f16tof32(f32tof16(o0)); o1 = f16tof32(f32tof16(o1)); o2 = f16tof32(f32tof16(o2));
    o3 = f16tof32(f32tof16(o3)); o4 = f16tof32(f32tof16(o4));
    float m = max(max(max(max(max(o0, 0.0f), o1), o2), o3), o4);
    float e0 = exp2((o0 - m) * 1.442695022e+00f);
    float e1 = exp2((o1 - m) * 1.442695022e+00f);
    float e2 = exp2((o2 - m) * 1.442695022e+00f);
    float e3 = exp2((o3 - m) * 1.442695022e+00f);
    float e4 = exp2((o4 - m) * 1.442695022e+00f);
    float inv = 1.0f / (e0 + e1 + e2 + e3 + e4);
    bool clip = (px > 959u);
    uint h0 = f32tof16(clip ? 0.0f : f16tof32(f32tof16(inv * e0)));
    uint h1 = f32tof16(clip ? 0.0f : f16tof32(f32tof16(inv * e1)));
    uint h2 = f32tof16(clip ? 0.0f : f16tof32(f32tof16(inv * e2)));
    uint h3 = f32tof16(clip ? 0.0f : f16tof32(f32tof16(inv * e3)));
    uint h4 = f32tof16(clip ? 0.0f : f16tof32(f32tof16(inv * e4)));
    uint outOff = 11544u * (gy + 1u) + px * 12u + 12u + (gz << 5u);
    ScratchBuffer.Store3(outOff, uint3(h0 | (h1 << 16u), h2 | (h3 << 16u), h4));
}
)HLSL";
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
    os << "// Zero-alloca 4-Wave (2-OC x Split-K=2) 2x-tiled RDNA 3 FP16 WMMA 32->32 3x3 Conv for mlfi_4k_pass" << p.passId << "\n";
    os << kHwHeader << "\ngroupshared uint g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint ocRel = z & 1u, kz = z >> 1u;\n";
    os << "    uint oc = (gz << 1u) + ocRel;\n";
    os << "    WM c0 = ZeroAcc(), c1 = ZeroAcc();\n";
    if (!p.interleaved) {
        os << "    uint sIc = 8256u * gy + (gx << 10u) + " << p.inBase << "u + kz * 1205376u;\n";
        os << "    uint wIc = " << p.W0 << "u + oc * 9216u + kz * 4608u;\n";
        os << "    [unroll] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "        uint sRow = sIc + dy * 8256u;\n";
        os << "        uint wRow = wIc + dy * 1536u;\n";
        os << "        [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "            WM b0 = LoadScratchB(sRow + dx * 32u);\n";
        os << "            WM b1 = LoadScratchB(sRow + dx * 32u + 512u);\n";
        os << "            WM w  = LoadWeightA(wRow + dx * 512u);\n";
        os << "            c0 = WmmaAcc(w, b0, c0); c1 = WmmaAcc(w, b1, c1);\n";
        os << "        }\n";
        os << "    }\n";
    } else {
        os << "    uint sIc = 16512u * gy + (gx << 11u) + " << p.inBase << "u + (kz << 5u);\n";
        os << "    uint wIc = " << p.W0 << "u + oc * 9216u + kz * 4608u;\n";
        os << "    [unroll] for (uint dy = 0u; dy < 3u; ++dy) {\n";
        os << "        uint sRow = sIc + dy * 16512u;\n";
        os << "        uint wRow = wIc + dy * 1536u;\n";
        os << "        [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
        os << "            WM b0 = LoadScratchB_s(sRow + dx * 64u, 64u);\n";
        os << "            WM b1 = LoadScratchB_s(sRow + dx * 64u + 1024u, 64u);\n";
        os << "            WM w  = LoadWeightA(wRow + dx * 512u);\n";
        os << "            c0 = WmmaAcc(w, b0, c0); c1 = WmmaAcc(w, b1, c1);\n";
        os << "        }\n";
        os << "    }\n";
    }
    os << "    if (kz == 1u) {\n";
    os << "        uint base = ocRel * 512u + gtid;\n";
    os << "        g_splitK[base +   0u] = c0.r0; g_splitK[base +  32u] = c0.r1; g_splitK[base +  64u] = c0.r2; g_splitK[base +  96u] = c0.r3;\n";
    os << "        g_splitK[base + 128u] = c0.r4; g_splitK[base + 160u] = c0.r5; g_splitK[base + 192u] = c0.r6; g_splitK[base + 224u] = c0.r7;\n";
    os << "        g_splitK[base + 256u] = c1.r0; g_splitK[base + 288u] = c1.r1; g_splitK[base + 320u] = c1.r2; g_splitK[base + 352u] = c1.r3;\n";
    os << "        g_splitK[base + 384u] = c1.r4; g_splitK[base + 416u] = c1.r5; g_splitK[base + 448u] = c1.r6; g_splitK[base + 480u] = c1.r7;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        uint base = ocRel * 512u + gtid;\n";
    os << "        WM p0, p1;\n";
    os << "        p0.r0 = g_splitK[base +   0u]; p0.r1 = g_splitK[base +  32u]; p0.r2 = g_splitK[base +  64u]; p0.r3 = g_splitK[base +  96u];\n";
    os << "        p0.r4 = g_splitK[base + 128u]; p0.r5 = g_splitK[base + 160u]; p0.r6 = g_splitK[base + 192u]; p0.r7 = g_splitK[base + 224u];\n";
    os << "        p1.r0 = g_splitK[base + 256u]; p1.r1 = g_splitK[base + 288u]; p1.r2 = g_splitK[base + 320u]; p1.r3 = g_splitK[base + 352u];\n";
    os << "        p1.r4 = g_splitK[base + 384u]; p1.r5 = g_splitK[base + 416u]; p1.r6 = g_splitK[base + 448u]; p1.r7 = g_splitK[base + 480u];\n";
    os << "        WM bias = LoadBiasAcc(" << p.Bias0 << "u + (oc << 6u));\n";
    os << "        c0 = LeakyRelu02Acc(AddAcc(AddAcc(c0, p0), bias));\n";
    os << "        c1 = LeakyRelu02Acc(AddAcc(AddAcc(c1, p1), bias));\n";
    if (p.passId == 117) {
        os << "        if (oc == 1u) { c0.r4=0u; c0.r5=0u; c0.r6=0u; c0.r7=0u; c1.r4=0u; c1.r5=0u; c1.r6=0u; c1.r7=0u; }\n";
    }
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px0 = (gx << 5u) | (gtid & 15u), px1 = ((gx << 5u) + 16u) | (gtid & 15u);\n";
    os << "        bool oob0 = (px0 >= tsz.x) || (gy >= tsz.y), oob1 = (px1 >= tsz.x) || (gy >= tsz.y);\n";
    if (!p.interleaved) {
        os << "        uint outRow = " << p.outBase << "u + 1205376u * oc + 8256u * (gy + 1u) + ((gx << 10u) | 32u);\n";
        os << "        StoreScratchB(outRow,        AccToB(MaskZeroAcc(c0, oob0)));\n";
        os << "        StoreScratchB(outRow + 512u, AccToB(MaskZeroAcc(c1, oob1)));\n";
    } else {
        os << "        uint outRow = " << p.outBase << "u + 16512u * (gy + 1u) + ((gx << 11u) | 64u) + (oc << 5u);\n";
        os << "        StoreScratchB_s(outRow,         64u, AccToB(MaskZeroAcc(c0, oob0)));\n";
        os << "        StoreScratchB_s(outRow + 1024u, 64u, AccToB(MaskZeroAcc(c1, oob1)));\n";
    }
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
    os << "// Zero-alloca Split-K=3 2x-tiled RDNA 3 FP16 WMMA 48->48 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kHwHeader << "\ngroupshared uint g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM c0 = ZeroAcc(), c1 = ZeroAcc();\n";
    os << "    uint sIc = 4160u * gy + (gx << 10u) + " << p.inBase << "u + kz * 307840u;\n";
    os << "    uint wIc = " << p.W0 << "u + gz * 13824u + kz * 4608u;\n";
    os << "    [unroll] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint sRow = sIc + dy * 4160u;\n";
    os << "        uint wRow = wIc + dy * 1536u;\n";
    os << "        [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            WM b0 = LoadScratchB(sRow + dx * 32u);\n";
    os << "            WM b1 = LoadScratchB(sRow + dx * 32u + 512u);\n";
    os << "            WM w  = LoadWeightA(wRow + dx * 512u);\n";
    os << "            c0 = WmmaAcc(w, b0, c0); c1 = WmmaAcc(w, b1, c1);\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    os << "        uint base = (kz - 1u) * 512u + gtid;\n";
    os << "        g_splitK[base +   0u] = c0.r0; g_splitK[base +  32u] = c0.r1; g_splitK[base +  64u] = c0.r2; g_splitK[base +  96u] = c0.r3;\n";
    os << "        g_splitK[base + 128u] = c0.r4; g_splitK[base + 160u] = c0.r5; g_splitK[base + 192u] = c0.r6; g_splitK[base + 224u] = c0.r7;\n";
    os << "        g_splitK[base + 256u] = c1.r0; g_splitK[base + 288u] = c1.r1; g_splitK[base + 320u] = c1.r2; g_splitK[base + 352u] = c1.r3;\n";
    os << "        g_splitK[base + 384u] = c1.r4; g_splitK[base + 416u] = c1.r5; g_splitK[base + 448u] = c1.r6; g_splitK[base + 480u] = c1.r7;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 2u; ++s) {\n";
    os << "            uint base = s * 512u + gtid;\n";
    os << "            WM p0, p1;\n";
    os << "            p0.r0 = g_splitK[base +   0u]; p0.r1 = g_splitK[base +  32u]; p0.r2 = g_splitK[base +  64u]; p0.r3 = g_splitK[base +  96u];\n";
    os << "            p0.r4 = g_splitK[base + 128u]; p0.r5 = g_splitK[base + 160u]; p0.r6 = g_splitK[base + 192u]; p0.r7 = g_splitK[base + 224u];\n";
    os << "            p1.r0 = g_splitK[base + 256u]; p1.r1 = g_splitK[base + 288u]; p1.r2 = g_splitK[base + 320u]; p1.r3 = g_splitK[base + 352u];\n";
    os << "            p1.r4 = g_splitK[base + 384u]; p1.r5 = g_splitK[base + 416u]; p1.r6 = g_splitK[base + 448u]; p1.r7 = g_splitK[base + 480u];\n";
    os << "            c0 = AddAcc(c0, p0); c1 = AddAcc(c1, p1);\n";
    os << "        }\n";
    os << "        WM bias = LoadBiasAcc(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 307840u * gz + 4160u * (gy + 1u) + ((gx << 10u) | 32u);\n";
    os << "        c0 = LeakyRelu02Acc(AddAcc(AddAcc(c0, bias), BToAcc(LoadScratchB(centerRel + " << p.inBase << "u))));\n";
    os << "        c1 = LeakyRelu02Acc(AddAcc(AddAcc(c1, bias), BToAcc(LoadScratchB(centerRel + " << (p.inBase + 512u) << "u))));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px0 = (gx << 5u) | (gtid & 15u), px1 = ((gx << 5u) + 16u) | (gtid & 15u);\n";
    os << "        bool oob0 = (px0 >= tsz.x) || (gy >= tsz.y), oob1 = (px1 >= tsz.x) || (gy >= tsz.y);\n";
    os << "        StoreScratchB(centerRel + " << p.outBase << "u,        AccToB(MaskZeroAcc(c0, oob0)));\n";
    os << "        StoreScratchB(centerRel + " << (p.outBase + 512u) << "u, AccToB(MaskZeroAcc(c1, oob1)));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen22() {
    std::ostringstream os;
    os << "// Zero-alloca Split-K=6 RDNA 3 FP16 WMMA 96->96 3x3 Conv for mlfi_4k_pass22\n";
    os << kHwHeader << "\ngroupshared uint g_splitK[1280];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
    os << "void mlfi_4k_pass22(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM c = ZeroAcc();\n";
    os << "    uint sIc = 2112u * gy + (gx << 9u) + 5378400u + kz * 80256u;\n";
    os << "    uint wIc = 116096u + gz * 27648u + kz * 4608u;\n";
    os << "    [unroll] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "        uint sRow = sIc + dy * 2112u;\n";
    os << "        uint wRow = wIc + dy * 1536u;\n";
    os << "        [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "            c = WmmaAcc(LoadWeightA(wRow + dx * 512u), LoadScratchB(sRow + dx * 32u), c);\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    os << "        uint base = (kz - 1u) * 256u + gtid;\n";
    os << "        g_splitK[base +   0u] = c.r0; g_splitK[base +  32u] = c.r1; g_splitK[base +  64u] = c.r2; g_splitK[base +  96u] = c.r3;\n";
    os << "        g_splitK[base + 128u] = c.r4; g_splitK[base + 160u] = c.r5; g_splitK[base + 192u] = c.r6; g_splitK[base + 224u] = c.r7;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 5u; ++s) {\n";
    os << "            uint base = s * 256u + gtid;\n";
    os << "            WM p;\n";
    os << "            p.r0 = g_splitK[base +   0u]; p.r1 = g_splitK[base +  32u]; p.r2 = g_splitK[base +  64u]; p.r3 = g_splitK[base +  96u];\n";
    os << "            p.r4 = g_splitK[base + 128u]; p.r5 = g_splitK[base + 160u]; p.r6 = g_splitK[base + 192u]; p.r7 = g_splitK[base + 224u];\n";
    os << "            c = AddAcc(c, p);\n";
    os << "        }\n";
    os << "        WM bias = LoadBiasAcc(281984u + (gz << 6u));\n";
    os << "        c = LeakyRelu02Acc(AddAcc(c, bias));\n";
    os << "        uint4 tsz = tensorSizes[12u];\n";
    os << "        uint px = (gx << 4u) | (gtid & 15u);\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "        uint outRow = 5859936u + 80256u * gz + 2112u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "        StoreScratchB(outRow, AccToB(MaskZeroAcc(c, oob)));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen24() {
    std::ostringstream os;
    os << "// Zero-alloca Split-K=3 RDNA 3 FP16 WMMA Stride-2 2x2 Conv (96->192) for mlfi_4k_pass24\n";
    os << kHwHeader << "\ngroupshared uint g_splitK[512];\n\n[WaveSize(32)]\n[numthreads(32, 1, 3)]\n";
    os << "void mlfi_4k_pass24(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM c = ZeroAcc();\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 10u) | 32u;\n";
    os << "    uint r0 = 2112u * y0 + x0 + 5859936u, r1 = 2112u * y1 + x0 + 5859936u;\n";
    os << "    uint wBase = 282368u + gz * 12288u;\n";
    os << "    uint ic0 = kz << 1u;\n";
    os << "    [unroll] for (uint k = 0u; k < 2u; ++k) {\n";
    os << "        uint ic = ic0 + k;\n";
    os << "        uint pOff = ic * 80256u;\n";
    os << "        uint wIc  = wBase + ic * 2048u;\n";
    os << "        c = WmmaAcc(LoadWeightA(wIc +    0u), LoadScratchB_s(r0 + pOff +  0u, 64u), c);\n";
    os << "        c = WmmaAcc(LoadWeightA(wIc +  512u), LoadScratchB_s(r0 + pOff + 32u, 64u), c);\n";
    os << "        c = WmmaAcc(LoadWeightA(wIc + 1024u), LoadScratchB_s(r1 + pOff +  0u, 64u), c);\n";
    os << "        c = WmmaAcc(LoadWeightA(wIc + 1536u), LoadScratchB_s(r1 + pOff + 32u, 64u), c);\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    os << "        uint base = (kz - 1u) * 256u + gtid;\n";
    os << "        g_splitK[base +   0u] = c.r0; g_splitK[base +  32u] = c.r1; g_splitK[base +  64u] = c.r2; g_splitK[base +  96u] = c.r3;\n";
    os << "        g_splitK[base + 128u] = c.r4; g_splitK[base + 160u] = c.r5; g_splitK[base + 192u] = c.r6; g_splitK[base + 224u] = c.r7;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 2u; ++s) {\n";
    os << "            uint base = s * 256u + gtid;\n";
    os << "            WM p;\n";
    os << "            p.r0 = g_splitK[base +   0u]; p.r1 = g_splitK[base +  32u]; p.r2 = g_splitK[base +  64u]; p.r3 = g_splitK[base +  96u];\n";
    os << "            p.r4 = g_splitK[base + 128u]; p.r5 = g_splitK[base + 160u]; p.r6 = g_splitK[base + 192u]; p.r7 = g_splitK[base + 224u];\n";
    os << "            c = AddAcc(c, p);\n";
    os << "        }\n";
    os << "        WM bias = LoadBiasAcc(429824u + (gz << 6u));\n";
    os << "        c = LeakyRelu02Acc(AddAcc(c, bias));\n";
    os << "        uint4 tsz = tensorSizes[13u];\n";
    os << "        uint px = (gx << 4u) | (gtid & 15u);\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "        uint outRow = 5032080u + 21760u * gz + 1088u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "        StoreScratchB(outRow, AccToB(MaskZeroAcc(c, oob)));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen115() {
    std::ostringstream os;
    os << "// Zero-alloca 4-Wave (2-OC x Split-K=2) 2x-tiled RDNA 3 FP16 WMMA Stride-2 2x2 Conv for mlfi_4k_pass115\n";
    os << kHwHeader << "\ngroupshared uint g_splitK[1024];\n\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass115(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, z = WaveReadLaneFirst(_gtid.z);\n";
    os << "    uint ocRel = z & 1u, kz = z >> 1u;\n";
    os << "    uint oc = (gz << 1u) + ocRel;\n";
    os << "    WM c0 = ZeroAcc(), c1 = ZeroAcc();\n";
    os << "    uint y0 = (gy << 1u) | 1u, y1 = y0 + 1u, x0 = (gx << 12u) | 64u;\n";
    os << "    uint r0 = 30848u * y0 + x0 + 19138864u + (kz << 5u);\n";
    os << "    uint r1 = 30848u * y1 + x0 + 19138864u + (kz << 5u);\n";
    os << "    uint wIc = 9964672u + oc * 4096u + kz * 2048u;\n";
    os << "    { WM w = LoadWeightA(wIc +    0u); c0 = WmmaAcc(w, LoadScratchB_s(r0 +    0u, 128u), c0); c1 = WmmaAcc(w, LoadScratchB_s(r0 + 2048u, 128u), c1); }\n";
    os << "    { WM w = LoadWeightA(wIc +  512u); c0 = WmmaAcc(w, LoadScratchB_s(r0 +   64u, 128u), c0); c1 = WmmaAcc(w, LoadScratchB_s(r0 + 2112u, 128u), c1); }\n";
    os << "    { WM w = LoadWeightA(wIc + 1024u); c0 = WmmaAcc(w, LoadScratchB_s(r1 +    0u, 128u), c0); c1 = WmmaAcc(w, LoadScratchB_s(r1 + 2048u, 128u), c1); }\n";
    os << "    { WM w = LoadWeightA(wIc + 1536u); c0 = WmmaAcc(w, LoadScratchB_s(r1 +   64u, 128u), c0); c1 = WmmaAcc(w, LoadScratchB_s(r1 + 2112u, 128u), c1); }\n";
    os << "    if (kz == 1u) {\n";
    os << "        uint base = ocRel * 512u + gtid;\n";
    os << "        g_splitK[base +   0u] = c0.r0; g_splitK[base +  32u] = c0.r1; g_splitK[base +  64u] = c0.r2; g_splitK[base +  96u] = c0.r3;\n";
    os << "        g_splitK[base + 128u] = c0.r4; g_splitK[base + 160u] = c0.r5; g_splitK[base + 192u] = c0.r6; g_splitK[base + 224u] = c0.r7;\n";
    os << "        g_splitK[base + 256u] = c1.r0; g_splitK[base + 288u] = c1.r1; g_splitK[base + 320u] = c1.r2; g_splitK[base + 352u] = c1.r3;\n";
    os << "        g_splitK[base + 384u] = c1.r4; g_splitK[base + 416u] = c1.r5; g_splitK[base + 448u] = c1.r6; g_splitK[base + 480u] = c1.r7;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        uint base = ocRel * 512u + gtid;\n";
    os << "        WM p0, p1;\n";
    os << "        p0.r0 = g_splitK[base +   0u]; p0.r1 = g_splitK[base +  32u]; p0.r2 = g_splitK[base +  64u]; p0.r3 = g_splitK[base +  96u];\n";
    os << "        p0.r4 = g_splitK[base + 128u]; p0.r5 = g_splitK[base + 160u]; p0.r6 = g_splitK[base + 192u]; p0.r7 = g_splitK[base + 224u];\n";
    os << "        p1.r0 = g_splitK[base + 256u]; p1.r1 = g_splitK[base + 288u]; p1.r2 = g_splitK[base + 320u]; p1.r3 = g_splitK[base + 352u];\n";
    os << "        p1.r4 = g_splitK[base + 384u]; p1.r5 = g_splitK[base + 416u]; p1.r6 = g_splitK[base + 448u]; p1.r7 = g_splitK[base + 480u];\n";
    os << "        WM bias = LoadBiasAcc(9972864u + (oc << 6u));\n";
    os << "        c0 = LeakyRelu02Acc(AddAcc(AddAcc(c0, p0), bias));\n";
    os << "        c1 = LeakyRelu02Acc(AddAcc(AddAcc(c1, p1), bias));\n";
    os << "        if (oc == 1u) { c0.r4=0u; c0.r5=0u; c0.r6=0u; c0.r7=0u; c1.r4=0u; c1.r5=0u; c1.r6=0u; c1.r7=0u; }\n";
    os << "        uint4 tsz = tensorSizes[56u];\n";
    os << "        uint px0 = (gx << 5u) | (gtid & 15u), px1 = ((gx << 5u) + 16u) | (gtid & 15u);\n";
    os << "        bool oob0 = (px0 >= tsz.x) || (gy >= tsz.y), oob1 = (px1 >= tsz.x) || (gy >= tsz.y);\n";
    os << "        uint outRow = 6150320u + 16512u * (gy + 1u) + ((gx << 11u) | 64u) + (oc << 5u);\n";
    os << "        StoreScratchB_s(outRow,         64u, AccToB(MaskZeroAcc(c0, oob0)));\n";
    os << "        StoreScratchB_s(outRow + 1024u, 64u, AccToB(MaskZeroAcc(c1, oob1)));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

static std::string gen145() {
    std::ostringstream os;
    os << "// Zero-alloca 4-Wave Parallel Subpixel RDNA 3 FP16 WMMA 2x2 Upsample (48->24ch padded to 32ch interleaved) for mlfi_4k_pass145\n";
    os << "// Fixes stock AMD FSR 4.0.2 RDNA4 lane>15 channel-24..31 mask bug on RDNA 3 (GFX11 interleaved row layout).\n";
    os << kHwHeader << "\n[WaveSize(32)]\n[numthreads(32, 1, 4)]\n";
    os << "void mlfi_4k_pass145(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, sub = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM a = LoadBiasAcc(10350208u + (gz << 6u));\n";
    os << "    uint wSub = (sub == 0u) ? 0u : ((sub == 1u) ? 1024u : ((sub == 2u) ? 512u : 1536u));\n";
    os << "    uint wBase = 10337920u + gz * 6144u + wSub;\n";
    os << "    uint inBase = 6150320u + 4160u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "    [unroll] for (uint ic = 0u; ic < 3u; ++ic) {\n";
    os << "        a = WmmaAcc(LoadWeightA(wBase + ic * 2048u), LoadScratchB(inBase + ic * 307840u), a);\n";
    os << "    }\n";
    os << "    a = LeakyRelu02Acc(a);\n";
    os << "    if (gz == 1u) { a.r4 = 0u; a.r5 = 0u; a.r6 = 0u; a.r7 = 0u; }\n";
    os << "    uint4 tsz = tensorSizes[67u];\n";
    os << "    uint px = (((gtid << 1u) & 30u) | (gx << 5u)) | (sub >> 1u);\n";
    os << "    uint py = (gy << 1u) + (sub & 1u);\n";
    os << "    bool oob = (px >= tsz.x) || (py >= tsz.y);\n";
    os << "    uint outOff = 7073840u + 16512u * (py + 1u) + ((gx << 11u) | 64u) + ((sub >> 1u) * 64u) + (gz << 5u);\n";
    os << "    StoreScratchB_s(outOff, 128u, AccToB(MaskZeroAcc(a, oob)));\n";
    os << "}\n";
    return os.str();
}

struct ResBlock192 { int passId, cbIdx; uint32_t W0, Bias0, inBase, outBase; };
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
    os << "// Zero-alloca Split-K=6 RDNA 3 FP16 HW-WMMA 192->192 3x3 ResBlock for mlfi_4k_pass" << p.passId << "\n";
    os << kHwHeader << "\ngroupshared uint g_splitK[1280];\n\n[WaveSize(32)]\n[numthreads(32, 1, 6)]\n";
    os << "void mlfi_4k_pass" << p.passId << "(uint3 _gid : SV_GroupID, uint3 _tid : SV_DispatchThreadID, uint3 _gtid : SV_GroupThreadID) {\n";
    os << "    uint gx = _gid.x, gy = _gid.y, gz = _gid.z, gtid = _gtid.x & 31u, kz = WaveReadLaneFirst(_gtid.z);\n";
    os << "    WM c = ZeroAcc();\n";
    os << "    uint row0 = 1088u * gy + (gx << 9u) + " << p.inBase << "u;\n";
    os << "    uint wBase = " << p.W0 << "u + gz * 55296u;\n";
    os << "    uint icStart = kz << 1u;\n";
    os << "    [unroll] for (uint k = 0u; k < 2u; ++k) {\n";
    os << "        uint ic = icStart + k;\n";
    os << "        uint sIc = row0 + ic * 21760u;\n";
    os << "        uint wIc = wBase + ic * 4608u;\n";
    os << "        [unroll] for (uint dy = 0u; dy < 3u; ++dy) {\n";
    os << "            uint sRow = sIc + dy * 1088u;\n";
    os << "            uint wRow = wIc + dy * 1536u;\n";
    os << "            [unroll] for (uint dx = 0u; dx < 3u; ++dx) {\n";
    os << "                c = WmmaAcc(LoadWeightA(wRow + dx * 512u), LoadScratchB(sRow + dx * 32u), c);\n";
    os << "            }\n";
    os << "        }\n";
    os << "    }\n";
    os << "    if (kz > 0u) {\n";
    os << "        uint base = (kz - 1u) * 256u + gtid;\n";
    os << "        g_splitK[base +   0u] = c.r0; g_splitK[base +  32u] = c.r1; g_splitK[base +  64u] = c.r2; g_splitK[base +  96u] = c.r3;\n";
    os << "        g_splitK[base + 128u] = c.r4; g_splitK[base + 160u] = c.r5; g_splitK[base + 192u] = c.r6; g_splitK[base + 224u] = c.r7;\n";
    os << "    }\n";
    os << "    GroupMemoryBarrierWithGroupSync();\n";
    os << "    if (kz == 0u) {\n";
    os << "        [unroll] for (uint s = 0u; s < 5u; ++s) {\n";
    os << "            uint base = s * 256u + gtid;\n";
    os << "            WM p0;\n";
    os << "            p0.r0 = g_splitK[base +   0u]; p0.r1 = g_splitK[base +  32u]; p0.r2 = g_splitK[base +  64u]; p0.r3 = g_splitK[base +  96u];\n";
    os << "            p0.r4 = g_splitK[base + 128u]; p0.r5 = g_splitK[base + 160u]; p0.r6 = g_splitK[base + 192u]; p0.r7 = g_splitK[base + 224u];\n";
    os << "            c = AddAcc(c, p0);\n";
    os << "        }\n";
    os << "        WM bias = LoadBiasAcc(" << p.Bias0 << "u + (gz << 6u));\n";
    os << "        uint centerRel = 21760u * gz + 1088u * (gy + 1u) + ((gx << 9u) | 32u);\n";
    os << "        c = LeakyRelu02Acc(AddAcc(AddAcc(c, bias), BToAcc(LoadScratchB(centerRel + " << p.inBase << "u))));\n";
    os << "        uint4 tsz = tensorSizes[" << p.cbIdx << "u];\n";
    os << "        uint px = (gx << 4u) | (gtid & 15u);\n";
    os << "        bool oob = (px >= tsz.x) || (gy >= tsz.y);\n";
    os << "        StoreScratchB(centerRel + " << p.outBase << "u, AccToB(MaskZeroAcc(c, oob)));\n";
    os << "    }\n";
    os << "}\n";
    return os.str();
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s <out_r3opt_dir>\n", argv[0]);
        return 1;
    }
    std::string outDir = argv[1];
    if (!outDir.empty() && outDir.back() != '\\' && outDir.back() != '/') outDir.push_back('/');
    auto writeS = [&](int pn, const std::string& s) {
        std::ofstream f(outDir + "mlfi_4k_pass" + std::to_string(pn) + "_r3opt.hlsl", std::ios::binary);
        f.write(s.data(), s.size());
    };
    writeS(22,  gen22());
    writeS(24,  gen24());
    writeS(115, gen115());
    writeS(145, gen145());
    writeS(154, gen154());
    writeS(156, gen156());
    writeS(166, gen166());
    writeS(186, gen186());
    writeS(188, gen188());
    for (const auto& p : kConv32)      writeS(p.passId, genConv32(p));
    for (const auto& p : kUpsample2x2) writeS(p.passId, genUpsample2x2(p));
    for (const auto& p : kRes48)       writeS(p.passId, genRes48(p));
    for (const auto& p : kPlanar3x3)   writeS(p.passId, genPlanar3x3(p));
    for (const auto& p : kStride2)     writeS(p.passId, genStride2(p));
    for (const auto& p : kRes96)       writeS(p.passId, genRes96(p));
    for (const auto& p : kRes128)      writeS(p.passId, genRes128(p));
    for (const auto& p : kRes192)      writeS(p.passId, genRes192(p));
    std::printf("Generated 54 zero-alloca Multi-Wave/Split-K RDNA 3 HW-WMMA + 5ch pass188 shaders!\n");
    return 0;
}
