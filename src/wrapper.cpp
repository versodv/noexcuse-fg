// Copyright (c) 2026 versodv. All Rights Reserved.
// Licensed under the Source-Available (All Rights Reserved) license in LICENSE.
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <mutex>
#include <atomic>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <vector>
#include <algorithm>

#include "rdna3_opt_shaders.h"
#include "rdna2_int8_layout.h"
#include "zero_touch_proxy.h"
#include "mfg_swapchain.h"

// Native Windows RtlDecompressBufferEx (built into ntdll.dll) for local user-generated shader packs
typedef LONG (NTAPI *PFN_RtlGetCompressionWorkSpaceSize)(USHORT, PULONG, PULONG);
typedef LONG (NTAPI *PFN_RtlDecompressBufferEx)(USHORT, PUCHAR, ULONG, PUCHAR, ULONG, PULONG, PVOID);
static constexpr uint16_t FMT_XPRESS_HUFF_DECOMP = 0x0004;

#pragma pack(push, 1)
struct ShaderPackEntry { uint32_t passId; uint32_t offset; uint32_t size; };
struct ShaderPackHeader { uint32_t magic; uint32_t count; uint32_t rawSize; uint32_t compSize; };
#pragma pack(pop)

struct ShaderSlice { const uint8_t* data; size_t size; };
static std::vector<uint8_t> g_r3IslandDecompBuf;
static std::unordered_map<int, ShaderSlice> g_r3IslandShaders;
static bool g_r3IslandLoaded = false;

static std::vector<uint8_t> g_r2DecompBuf;
static std::unordered_map<int, ShaderSlice> g_r2Shaders;
static bool g_r2Loaded = false;

static std::vector<uint8_t> g_r2Int8DynDecompBuf;
static std::unordered_map<int, ShaderSlice> g_r2Int8DynShaders;
static bool g_r2Int8DynLoaded = false;

static std::vector<uint8_t> g_r2Int8HybDecompBuf;
static std::unordered_map<int, ShaderSlice> g_r2Int8HybShaders;
static bool g_r2Int8HybLoaded = false;

static int  g_rdna2Int8Active  = 0; // 0=NATIVE(FP16), 1=QUALITY(INT8-DYN), 2=BALANCED(INT8-HYBRID), 3=FAST(Scaled Neural + INT8-HYBRID)
static bool g_neuralScaleActive = false;
static int  g_neuralScalePct    = 100;

static bool ensureR2PackBySet(int shaderSet);
static bool lookupR2ShaderBySet(int shaderSet, int passId, const uint8_t*& outData, size_t& outSize);
static bool quantizeR2ArenaCallback(ID3D12Resource* initUp, bool isStatic, uint8_t* dstArena, size_t dstSize, uint32_t& outBaseOff, uint32_t& outCopyBytes);

static bool g_isFsr402Core = false;

static size_t getModuleImageSize(HMODULE mod) {
    if (!mod) return 0;
    const uint8_t* base = (const uint8_t*)mod;
    const auto* dos = (const IMAGE_DOS_HEADER*)base;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return 0;
    const auto* nt = (const IMAGE_NT_HEADERS*)(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return 0;
    return (size_t)nt->OptionalHeader.SizeOfImage;
}

static bool loadR3IslandPack();
static bool loadR2ShaderPack();
static bool loadR2Int8ShaderPack(int mode);

// Official FFX API C types
typedef uint32_t ffxReturnCode_t;
typedef void*    ffxContext;
struct ffxApiHeader { uint64_t type; ffxApiHeader* pNext; };
struct ffxCreateBackendDX12Desc { ffxApiHeader header; ID3D12Device* device; };

typedef ffxReturnCode_t (*PFN_ffxCreateContext)(ffxContext*, ffxApiHeader*, const void*);
typedef ffxReturnCode_t (*PFN_ffxDestroyContext)(ffxContext*, const void*);
typedef ffxReturnCode_t (*PFN_ffxConfigure)(ffxContext*, const ffxApiHeader*);
typedef ffxReturnCode_t (*PFN_ffxQuery)(ffxContext*, ffxApiHeader*);
typedef ffxReturnCode_t (*PFN_ffxDispatch)(ffxContext*, const ffxApiHeader*);

// AMD D3D12 Extension COM interfaces for Device8 WaveMatrix query & ShaderIntrinsics::Enable()
static const GUID IID_IAmdExtD3DFactory =
    {0x014937ec, 0x9288, 0x446f, {0xa9,0xac,0xd7,0x5a,0x8e,0x3a,0x98,0x4f}};
static const GUID IID_IAmdExtD3DDevice8 =
    {0xf714e11a, 0xb54e, 0x4e0f, {0xab,0xc5,0xdf,0x58,0xb1,0x81,0x33,0xd1}};
static const GUID IID_IAmdExtD3DShaderIntrinsics =
    {0xba019d53, 0xccab, 0x4cbd, {0xb5,0x6a,0x72,0x30,0xed,0x43,0x30,0xad}};
struct AmdWaveMatrixProps {
    uint64_t M, N, K;
    uint32_t A, B, C, D;
    uint8_t  sat;
    uint8_t  pad[7];
};
struct IAmdExtD3DFactory : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE CreateInterface(IUnknown*, REFIID, void**) = 0;
};
struct IAmdExtD3DShaderIntrinsics : IUnknown {
    virtual HRESULT STDMETHODCALLTYPE GetInfo(void* pInfo) = 0;   // vt[3] (+0x18)
    virtual HRESULT STDMETHODCALLTYPE CheckSupport(uint32_t) = 0; // vt[4] (+0x20)
    virtual HRESULT STDMETHODCALLTYPE Enable() = 0;               // vt[5] (+0x28)
};
typedef HRESULT (WINAPI *PFN_AmdExtD3DCreateInterface)(IUnknown*, REFIID, void**);

// Constants matching our transpiled island_shaders_4k.h
// Max FP8 ScratchBuffer offset in pass156..186 is pass176/177/178:
//   8,555,136 + 3 * 2,097,664 = 14,848,128 B -> 2x FP16 shadow = 29,696,256 B (total 88,093,504 B at 4K).
// Allocate +32 MB (33,554,432 B) -> 91,951,680 B total (+3.68 MB safety headroom above 4K max!).
static constexpr uint64_t ORIG_SCRATCH_SIZE  = 58397248ULL;
static constexpr uint64_t EXTRA_SCRATCH_SIZE = 33554432ULL; // +32 MB FP16 shadow island (covers full 4K 88.09 MB max)
static constexpr uint64_t NEW_SCRATCH_SIZE   = ORIG_SCRATCH_SIZE + EXTRA_SCRATCH_SIZE; // 91,951,680 B

static constexpr uint64_t ORIG_INIT_SIZE     = 10657152ULL;
static constexpr uint64_t INIT_FP8_START     = 10385664ULL;
static constexpr uint64_t INIT_FP8_END       = 10647680ULL;
static constexpr uint64_t INIT_FP8_LEN       = INIT_FP8_END - INIT_FP8_START; // 262,016 B
static constexpr uint64_t EXTRA_INIT_SIZE    = 524288ULL;   // +512 KB (>= 2 * 262,016 B)
static constexpr uint64_t NEW_INIT_SIZE      = ORIG_INIT_SIZE + EXTRA_INIT_SIZE; // 11,181,440 B

enum class GpuPath : int {
    RDNA2_SWM    = 0, // Pure SM 6.6 Software-WMMA (RDNA 2 RX 6000 / generic SM 6.6)
    RDNA3_FP16   = 1, // RDNA 3 / 3.5 Hardware FP16 WMMA + FP8->FP16 shadow island (RX 7000, 780M/890M/8060S)
    RDNA4_NATIVE = 2, // RDNA 4 Native Hardware FP8 WMMA — ZERO emulation, MFG-only (RX 9000)
};
static GpuPath g_gpuPath = GpuPath::RDNA3_FP16;

static inline uint64_t activeInitSize() {
    if (g_gpuPath == GpuPath::RDNA2_SWM) {
        return std::max<uint64_t>(rdna2_int8::getTotalInitSize(false), rdna2_int8::getTotalInitSize(true));
    }
    return NEW_INIT_SIZE;
}

// Logging helper (dual log: DLL directory + %LOCALAPPDATA%\RDNA3-MLFG\last_run.log on C:)
static FILE* g_log = nullptr;
static FILE* g_logLocal = nullptr;
static std::mutex g_logMtx;
static void logMsg(const char* fmt, ...) {
    std::lock_guard<std::mutex> lk(g_logMtx);
    if (!g_log && !g_logLocal) return;
    if (g_log) {
        va_list ap; va_start(ap, fmt);
        vfprintf(g_log, fmt, ap);
        va_end(ap);
        fflush(g_log);
    }
    if (g_logLocal) {
        va_list ap2; va_start(ap2, fmt);
        vfprintf(g_logLocal, fmt, ap2);
        va_end(ap2);
        fflush(g_logLocal);
    }
}

// Bit-exact OCP FP8 E4M3FN -> IEEE 754 FP16 (100% lossless!)
static uint16_t fp8_e4m3fn_to_fp16(uint8_t b) {
    uint16_t s = (uint16_t)(b & 0x80u) << 8;
    uint32_t e = (b >> 3) & 0xFu;
    uint32_t m = b & 0x7u;
    if (e == 0) {
        if (m == 0) return s; // +/-0.0
        // Subnormal FP8: value = m * 2^-9 -> always NORMAL in FP16! (min FP16 normal = 2^-14)
        // Normalize m (1..7):
        int shift = 0;
        uint32_t mm = m;
        while ((mm & 0x8u) == 0) { mm <<= 1; shift++; }
        // m * 2^-9 = (mm/8) * 2^(-9 - shift + 3)? Check:
        // m=4 (100b): shift=1, mm=8 -> 1.0 * 2^-7 (4 * 2^-9 = 2^-7!). exp16 = 15 - 7 = 8.
        // m=2 (010b): shift=2, mm=8 -> 1.0 * 2^-8. exp16 = 15 - 8 = 7.
        // m=1 (001b): shift=3, mm=8 -> 1.0 * 2^-9. exp16 = 15 - 9 = 6.
        // Formula: exp16 = 9 - shift!
        uint16_t exp16 = (uint16_t)(9 - shift);
        uint16_t mant16 = (uint16_t)((mm & 0x7u) << 7);
        return (uint16_t)(s | (exp16 << 10) | mant16);
    }
    if (e == 15 && m == 7) {
        return (uint16_t)(s | 0x7E00u); // NaN
    }
    // Normal FP8: exponent bias 7 -> FP16 bias 15 (delta = +8), 3-bit mantissa -> 10-bit mantissa (<< 7)
    uint16_t exp16 = (uint16_t)(e + 8);
    uint16_t mant16 = (uint16_t)(m << 7);
    return (uint16_t)(s | (exp16 << 10) | mant16);
}

static uint16_t g_fp8Lut[256];
static void initFp8Lut() {
    for (int i = 0; i < 256; i++) g_fp8Lut[i] = fp8_e4m3fn_to_fp16((uint8_t)i);
}

// Original DLL handles & functions
static HMODULE g_selfMod = nullptr;
static HMODULE g_origDll = nullptr;
static PFN_ffxCreateContext  g_origCreateContext  = nullptr;
static PFN_ffxDestroyContext g_origDestroyContext = nullptr;
static PFN_ffxConfigure      g_origConfigure      = nullptr;
static PFN_ffxQuery          g_origQuery          = nullptr;
static PFN_ffxDispatch       g_origDispatch       = nullptr;

// Universal Monolithic Mode (deployed as amd_fidelityfx_dx12.dll OR Zero-Touch version.dll / dxgi.dll / d3d12.dll):
// Routes Upscaler (0x0001xxxx) & other effects to game's original untouched amd_fidelityfx_dx12.dll (preserving Adrenalin FSR 4!),
// while routing FrameGen (0x0002xxxx) & SwapChain (0x0003xxxx) to our FSR 4.0.2 MLFG + MFG core!
static bool    g_monolithicMode = false;
static bool    g_zeroTouchMode  = false;
static HMODULE g_hostDll        = nullptr;
static PFN_ffxCreateContext  g_hostCreateContext  = nullptr;
static PFN_ffxDestroyContext g_hostDestroyContext = nullptr;
static PFN_ffxConfigure      g_hostConfigure      = nullptr;
static PFN_ffxQuery          g_hostQuery          = nullptr;
static PFN_ffxDispatch       g_hostDispatch       = nullptr;
static std::mutex g_routeMtx;
static std::unordered_set<ffxContext> g_fgManagedContexts;

static void onZeroTouchHostDiscovered(HMODULE hHost, FARPROC (WINAPI* realGpa)(HMODULE, LPCSTR)) {
    if (!hHost || !realGpa) return;
    g_hostDll            = hHost;
    g_hostCreateContext  = (PFN_ffxCreateContext) realGpa(hHost, "ffxCreateContext");
    g_hostDestroyContext = (PFN_ffxDestroyContext)realGpa(hHost, "ffxDestroyContext");
    g_hostConfigure      = (PFN_ffxConfigure)     realGpa(hHost, "ffxConfigure");
    g_hostQuery          = (PFN_ffxQuery)         realGpa(hHost, "ffxQuery");
    g_hostDispatch       = (PFN_ffxDispatch)      realGpa(hHost, "ffxDispatch");
}

static bool isFgOrSwapChainType(uint64_t type) {
    uint32_t eff = (uint32_t)(type & 0x00FF0000ULL);
    return (eff == 0x00020000u || eff == 0x00030000u);
}

static bool isFgOrSwapChainChain(const ffxApiHeader* head) {
    for (const auto* p = head; p != nullptr; p = p->pNext) {
        if (isFgOrSwapChainType(p->type)) return true;
    }
    return false;
}

static void registerFgContext(ffxContext ctx) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lk(g_routeMtx);
    g_fgManagedContexts.insert(ctx);
}

static bool unregisterFgContext(ffxContext ctx) {
    if (!ctx) return false;
    std::lock_guard<std::mutex> lk(g_routeMtx);
    return g_fgManagedContexts.erase(ctx) > 0;
}

static bool isFgContext(ffxContext* ctxPtr) {
    if (!ctxPtr || !*ctxPtr) return false;
    std::lock_guard<std::mutex> lk(g_routeMtx);
    return g_fgManagedContexts.find(*ctxPtr) != g_fgManagedContexts.end();
}

static std::once_flag g_initOnce;

// Official AMD FSR 4.0.2 amd_fidelityfx_framegeneration_dx12.dll SHA-256
static const char* kExpectedOrigSha256 = "E6843252F58B0341A0D80F6A20BC0D840643EE95BC48C22CAC08745344577BB6";

// Runtime configuration (loaded from rdna3_mlfg.ini next to DLL, overridable via env vars)
static bool g_cfgDisableLog       = false;
static bool g_cfgForceRdna2       = false;
static int  g_cfgRdna2Int8        = 3; // 0=NATIVE(FP16), 1=QUALITY(INT8-DYN), 2=BALANCED(INT8-HYBRID), 3=FAST(Scaled+INT8, default on RDNA 2)
static int  g_cfgNeuralScale      = 0; // 0=auto (75% @ <=1440p / 50% @ 4K for FAST), or explicit 75 / 50 override
static bool g_cfgForceSync        = false;
static int  g_cfgDisableHudless   = 0; // 0=Auto black-HUDLess guard, 1=Force disable HUDLess, 2=Force keep HUDLess
static bool g_cfgAllowAbove4K     = false;
static bool g_cfgEnablePacingStats = false;
static bool g_cfgDebugPacingLines  = false;
static bool g_cfgGpuTimestamps    = true;
static bool g_cfgTelemetry        = true;
static bool g_cfgBlockInputInMenu = true;
static int  g_cfgAutoVrrCap        = mfg::VRR_AUTO; // 0=MANUAL, 1=AUTO, 2=OFF (uncapped)
static int  g_cfgTargetBaseFps     = 0;
static int  g_cfgFrameGenMultiplier = 2;

// Built-in frame pacing telemetry & hybrid Sleep+Spin base-FPS pacer
static std::string g_dllDir;
static std::string g_localDir;
static LARGE_INTEGER g_qpcFreq{};
static LARGE_INTEGER g_lastFgQpc{};
static LARGE_INTEGER g_pacerNextQpc{};
static std::vector<float> g_pacingDtMs;
static std::mutex g_pacingMtx;
static bool g_winmmTimerActive = false;
typedef UINT (WINAPI *PFN_timePeriod)(UINT);
static PFN_timePeriod g_pTimeEndPeriod = nullptr;

static void initWinmmHighResTimer() {
    if (g_winmmTimerActive) return;
    HMODULE hWinmm = LoadLibraryA("winmm.dll");
    if (!hWinmm) return;
    auto pBegin = (PFN_timePeriod)GetProcAddress(hWinmm, "timeBeginPeriod");
    auto pEnd   = (PFN_timePeriod)GetProcAddress(hWinmm, "timeEndPeriod");
    if (pBegin && pEnd && pBegin(1) == 0) {
        g_pTimeEndPeriod = pEnd;
        g_winmmTimerActive = true;
    }
}

static void shutdownWinmmHighResTimer() {
    if (g_winmmTimerActive && g_pTimeEndPeriod) {
        g_pTimeEndPeriod(1);
        g_winmmTimerActive = false;
    }
}

static void pacingWaitTargetFps() {
    if (g_cfgTargetBaseFps <= 0 || g_qpcFreq.QuadPart <= 0) return;
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    const int64_t intervalTicks = (int64_t)((double)g_qpcFreq.QuadPart / (double)g_cfgTargetBaseFps);
    if (g_pacerNextQpc.QuadPart == 0) {
        g_pacerNextQpc.QuadPart = now.QuadPart + intervalTicks;
        return;
    }
    // If we fell behind by more than 1.5 frame intervals (e.g. loading screen / hitch), resync cleanly
    if (now.QuadPart > g_pacerNextQpc.QuadPart + intervalTicks + (intervalTicks >> 1)) {
        g_pacerNextQpc.QuadPart = now.QuadPart + intervalTicks;
        return;
    }
    const int64_t spinMarginTicks = (g_qpcFreq.QuadPart * 15LL) / 10000LL; // 1.5 ms spin margin
    while (now.QuadPart < g_pacerNextQpc.QuadPart) {
        int64_t rem = g_pacerNextQpc.QuadPart - now.QuadPart;
        if (rem > spinMarginTicks) {
            DWORD sleepMs = (DWORD)(((rem - spinMarginTicks) * 1000LL) / g_qpcFreq.QuadPart);
            if (sleepMs >= 1) Sleep(sleepMs);
            else SwitchToThread();
        } else {
            YieldProcessor();
        }
        QueryPerformanceCounter(&now);
    }
    g_pacerNextQpc.QuadPart += intervalTicks;
}

static void flushPacingReport(const char* reason, bool writeCsv) {
    std::lock_guard<std::mutex> lk(g_pacingMtx);
    if (g_pacingDtMs.size() < 10) return;
    const size_t n = g_pacingDtMs.size();
    double sum = 0.0;
    std::vector<float> sorted = g_pacingDtMs;
    std::sort(sorted.begin(), sorted.end());
    for (float v : sorted) sum += v;
    const double avgMs = sum / (double)n;
    const double medMs = sorted[n / 2];
    const double p95Ms = sorted[(size_t)(0.95 * (n - 1))];
    const double p99Ms = sorted[(size_t)(0.99 * (n - 1))];
    const double maxMs = sorted.back();
    // 1% Low = average of worst 1% frametimes; 0.1% Low = worst 0.1%
    const size_t n1 = (n >= 100) ? (n / 100) : 1;
    const size_t n01 = (n >= 1000) ? (n / 1000) : 1;
    double sum1 = 0.0, sum01 = 0.0;
    for (size_t i = n - n1; i < n; ++i) sum1 += sorted[i];
    for (size_t i = n - n01; i < n; ++i) sum01 += sorted[i];
    const double low1Fps  = (sum1  > 0.0) ? (1000.0 * (double)n1  / sum1)  : 0.0;
    const double low01Fps = (sum01 > 0.0) ? (1000.0 * (double)n01 / sum01) : 0.0;

    // Consecutive frame-to-frame delta |dt[i] - dt[i-1]| = true pacing jitter metric
    std::vector<float> deltas;
    deltas.reserve(n - 1);
    double sumJit = 0.0;
    size_t stut15 = 0, stut20 = 0;
    for (size_t i = 0; i < n; ++i) {
        if (g_pacingDtMs[i] > medMs * 1.5) stut15++;
        if (g_pacingDtMs[i] > medMs * 2.0) stut20++;
        if (i > 0) {
            float d = fabsf(g_pacingDtMs[i] - g_pacingDtMs[i - 1]);
            deltas.push_back(d);
            sumJit += d;
        }
    }
    std::sort(deltas.begin(), deltas.end());
    const double avgJit = deltas.empty() ? 0.0 : (sumJit / (double)deltas.size());
    const double p95Jit = deltas.empty() ? 0.0 : deltas[(size_t)(0.95 * (deltas.size() - 1))];
    const double avgBaseFps = (avgMs > 0.0) ? (1000.0 / avgMs) : 0.0;

    logMsg("[RDNA-MLFG] === PACING REPORT (%s, %zu frames) ===\n", reason, n);
    logMsg("[RDNA-MLFG]   Base FPS : Avg=%.1f | 1%%Low=%.1f | 0.1%%Low=%.1f  (Output 2x FG ~%.1f FPS)\n",
        avgBaseFps, low1Fps, low01Fps, avgBaseFps * 2.0);
    logMsg("[RDNA-MLFG]   Frametime: Avg=%.2f ms | Med=%.2f | P95=%.2f | P99=%.2f | Max=%.2f ms\n",
        avgMs, medMs, p95Ms, p99Ms, maxMs);
    logMsg("[RDNA-MLFG]   Jitter   : Avg|dDT|=%.2f ms | P95|dDT|=%.2f ms | Stutter(>1.5x=%zu, >2.0x=%zu)\n",
        avgJit, p95Jit, stut15, stut20);

    if (writeCsv) {
        auto dumpCsv = [&](const std::string& p) {
            if (p.empty()) return;
            FILE* f = fopen(p.c_str(), "w");
            if (!f) return;
            fprintf(f, "frame,dt_ms,abs_delta_ms\n");
            for (size_t i = 0; i < n; ++i) {
                float d = (i > 0) ? fabsf(g_pacingDtMs[i] - g_pacingDtMs[i - 1]) : 0.0f;
                fprintf(f, "%zu,%.4f,%.4f\n", i + 1, g_pacingDtMs[i], d);
            }
            fclose(f);
        };
        if (!g_dllDir.empty())   dumpCsv(g_dllDir + "rdna3_mlfg_pacing.csv");
        if (!g_localDir.empty()) dumpCsv(g_localDir + "\\pacing.csv");
    }
}

static void recordFgPacingSample() {
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    bool shouldPeriodicLog = false;
    bool shouldPeriodicCsv = false;
    {
        std::lock_guard<std::mutex> lk(g_pacingMtx);
        if (g_lastFgQpc.QuadPart != 0 && g_qpcFreq.QuadPart > 0) {
            float dtMs = (float)(1000.0 * (double)(now.QuadPart - g_lastFgQpc.QuadPart) / (double)g_qpcFreq.QuadPart);
            // Ignore pause/alt-tab gaps > 500 ms so menu pauses don't skew pacing percentiles
            if (dtMs > 0.1f && dtMs < 500.0f && g_pacingDtMs.size() < 30000) {
                g_pacingDtMs.push_back(dtMs);
                if (g_pacingDtMs.size() % 300 == 0) shouldPeriodicLog = true;
                if (g_pacingDtMs.size() % 1200 == 0) shouldPeriodicCsv = true;
            }
        }
        g_lastFgQpc = now;
    }
    if (shouldPeriodicLog) {
        flushPacingReport("periodic", shouldPeriodicCsv);
    }
}

static int readIntEnvOrIni(const char* envName, const char* iniPath, const char* keyName, int defVal) {
    char envBuf[32] = {};
    if (GetEnvironmentVariableA(envName, envBuf, sizeof(envBuf)) > 0) {
        return atoi(envBuf);
    }
    return (int)GetPrivateProfileIntA("Settings", keyName, defVal, iniPath);
}

static bool computeFileSha256Hex(const std::string& filePath, char outHex[65]) {
    outHex[0] = '\0';
    HMODULE hBcrypt = LoadLibraryA("bcrypt.dll");
    if (!hBcrypt) return false;
    typedef LONG (WINAPI *PFN_OpenAlg)(void**, LPCWSTR, LPCWSTR, ULONG);
    typedef LONG (WINAPI *PFN_CloseAlg)(void*, ULONG);
    typedef LONG (WINAPI *PFN_GetProp)(void*, LPCWSTR, PUCHAR, ULONG, PULONG, ULONG);
    typedef LONG (WINAPI *PFN_CreateHash)(void*, void**, PUCHAR, ULONG, PUCHAR, ULONG, ULONG);
    typedef LONG (WINAPI *PFN_HashData)(void*, PUCHAR, ULONG, ULONG);
    typedef LONG (WINAPI *PFN_FinishHash)(void*, PUCHAR, ULONG, ULONG);
    typedef LONG (WINAPI *PFN_DestroyHash)(void*);
    auto pOpen   = (PFN_OpenAlg)GetProcAddress(hBcrypt, "BCryptOpenAlgorithmProvider");
    auto pClose  = (PFN_CloseAlg)GetProcAddress(hBcrypt, "BCryptCloseAlgorithmProvider");
    auto pProp   = (PFN_GetProp)GetProcAddress(hBcrypt, "BCryptGetProperty");
    auto pCreate = (PFN_CreateHash)GetProcAddress(hBcrypt, "BCryptCreateHash");
    auto pData   = (PFN_HashData)GetProcAddress(hBcrypt, "BCryptHashData");
    auto pFinish = (PFN_FinishHash)GetProcAddress(hBcrypt, "BCryptFinishHash");
    auto pDestr  = (PFN_DestroyHash)GetProcAddress(hBcrypt, "BCryptDestroyHash");
    if (!pOpen || !pClose || !pProp || !pCreate || !pData || !pFinish || !pDestr) return false;

    HANDLE hFile = CreateFileA(filePath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) return false;

    void* hAlg = nullptr;
    void* hHash = nullptr;
    bool ok = false;
    if (pOpen(&hAlg, L"SHA256", nullptr, 0) == 0) {
        DWORD objLen = 0, cbRes = 0;
        if (pProp(hAlg, L"ObjectLength", (PUCHAR)&objLen, sizeof(objLen), &cbRes, 0) == 0 && objLen > 0) {
            std::vector<uint8_t> hashObj(objLen);
            if (pCreate(hAlg, &hHash, hashObj.data(), objLen, nullptr, 0, 0) == 0) {
                std::vector<uint8_t> buf(262144);
                DWORD rd = 0;
                bool readOk = true;
                while (ReadFile(hFile, buf.data(), (DWORD)buf.size(), &rd, nullptr) && rd > 0) {
                    if (pData(hHash, buf.data(), rd, 0) != 0) { readOk = false; break; }
                }
                uint8_t digest[32] = {};
                if (readOk && pFinish(hHash, digest, 32, 0) == 0) {
                    static const char* kHex = "0123456789ABCDEF";
                    for (int i = 0; i < 32; ++i) {
                        outHex[i * 2]     = kHex[digest[i] >> 4];
                        outHex[i * 2 + 1] = kHex[digest[i] & 0xF];
                    }
                    outHex[64] = '\0';
                    ok = true;
                }
                pDestr(hHash);
            }
        }
        pClose(hAlg, 0);
    }
    CloseHandle(hFile);
    return ok;
}

static bool readBoolEnvOrIni(const char* envName, const char* iniPath, const char* keyName, bool defVal) {
    char envBuf[16] = {};
    if (GetEnvironmentVariableA(envName, envBuf, sizeof(envBuf)) > 0) {
        return (envBuf[0] == '1' || envBuf[0] == 't' || envBuf[0] == 'T' || envBuf[0] == 'y' || envBuf[0] == 'Y');
    }
    return GetPrivateProfileIntA("Settings", keyName, defVal ? 1 : 0, iniPath) != 0;
}

static void ensureLoaded() {
    std::call_once(g_initOnce, []() {
        initFp8Lut();
        char path[MAX_PATH] = {};
        GetModuleFileNameA(g_selfMod, path, MAX_PATH);
        std::string fullSelf(path);
        std::string dir(fullSelf);
        std::string selfFileName(fullSelf);
        auto slash = dir.find_last_of("\\/");
        if (slash != std::string::npos) {
            selfFileName = fullSelf.substr(slash + 1);
            dir = fullSelf.substr(0, slash + 1);
        } else {
            dir.clear();
        }
        // Detect Monolithic FFX mode (Zero-Touch version/dxgi/d3d12 proxy OR legacy amd_fidelityfx_dx12.dll)
        if (_stricmp(selfFileName.c_str(), "amd_fidelityfx_dx12.dll") == 0) {
            g_monolithicMode = true;
        } else if (zero_touch::isActive()) {
            g_monolithicMode = true;
            g_zeroTouchMode  = true;
        }

        std::string iniPath = dir + "rdna3_mlfg.ini";
        g_dllDir = dir;
        g_cfgDisableLog        = readBoolEnvOrIni("MLFG_DISABLE_LOG",   iniPath.c_str(), "DisableLog",        false);
        g_cfgForceRdna2        = readBoolEnvOrIni("MLFG_FORCE_RDNA2",   iniPath.c_str(), "ForceRDNA2",        false);
        {
            char ibuf[32] = {};
            g_cfgRdna2Int8 = 3;
            if (GetEnvironmentVariableA("MLFG_RDNA2_INT8", ibuf, sizeof(ibuf)) > 0 ||
                GetPrivateProfileStringA("Settings", "RDNA2Int8", "", ibuf, sizeof(ibuf), iniPath.c_str()) > 0) {
                if (_stricmp(ibuf, "3") == 0 || _stricmp(ibuf, "fast") == 0 || _stricmp(ibuf, "scaled") == 0) g_cfgRdna2Int8 = 3;
                else if (_stricmp(ibuf, "2") == 0 || _stricmp(ibuf, "static") == 0 || _stricmp(ibuf, "hybrid") == 0 || _stricmp(ibuf, "balanced") == 0) g_cfgRdna2Int8 = 2;
                else if (_stricmp(ibuf, "1") == 0 || _stricmp(ibuf, "true") == 0 || _stricmp(ibuf, "dyn") == 0 || _stricmp(ibuf, "dynamic") == 0 || _stricmp(ibuf, "quality") == 0) g_cfgRdna2Int8 = 1;
                else g_cfgRdna2Int8 = 0;
            }
            g_cfgNeuralScale = readIntEnvOrIni("MLFG_NEURAL_SCALE", iniPath.c_str(), "NeuralScale", 0);
            if (g_cfgNeuralScale != 50 && g_cfgNeuralScale != 75 && g_cfgNeuralScale != 100) g_cfgNeuralScale = 0;
        }
        g_cfgForceSync         = readBoolEnvOrIni("MLFG_FORCE_SYNC",    iniPath.c_str(), "ForceSyncPacing",   false);
        {
            char hbuf[32] = {};
            int hmode = 0; // 0=Auto
            if (GetEnvironmentVariableA("MLFG_DISABLE_HUDLESS", hbuf, sizeof(hbuf)) > 0 ||
                GetPrivateProfileStringA("Settings", "DisableHudless", "", hbuf, sizeof(hbuf), iniPath.c_str()) > 0) {
                if (_stricmp(hbuf, "1") == 0 || _stricmp(hbuf, "true") == 0 || _stricmp(hbuf, "on") == 0 || _stricmp(hbuf, "force") == 0) hmode = 1;
                else if (_stricmp(hbuf, "2") == 0 || _stricmp(hbuf, "off") == 0 || _stricmp(hbuf, "never") == 0 || _stricmp(hbuf, "keep") == 0) hmode = 2;
                else hmode = 0;
            }
            g_cfgDisableHudless = hmode;
            mfg::setDisableHudlessCfg(hmode);
        }
        g_cfgAllowAbove4K      = readBoolEnvOrIni("MLFG_ALLOW_ABOVE_4K", iniPath.c_str(), "AllowAbove4K",     false);
        g_cfgEnablePacingStats = readBoolEnvOrIni("MLFG_PACING_STATS",  iniPath.c_str(), "EnablePacingStats", false);
        g_cfgDebugPacingLines  = readBoolEnvOrIni("MLFG_DEBUG_PACING",  iniPath.c_str(), "DebugPacingLines",  false);
        g_cfgGpuTimestamps     = readBoolEnvOrIni("MLFG_GPU_TIMESTAMPS", iniPath.c_str(), "GpuTimestamps",    true);
        g_cfgTelemetry         = readBoolEnvOrIni("MLFG_TELEMETRY",     iniPath.c_str(), "Telemetry",         true);
        g_cfgBlockInputInMenu  = readBoolEnvOrIni("MLFG_BLOCK_INPUT_IN_MENU", iniPath.c_str(), "BlockInputInMenu", true);
        {
            char vbuf[32] = {};
            int vmode = mfg::VRR_AUTO;
            if (GetEnvironmentVariableA("MLFG_AUTO_VRR_CAP", vbuf, sizeof(vbuf)) > 0 ||
                GetPrivateProfileStringA("Settings", "AutoVrrCap", "", vbuf, sizeof(vbuf), iniPath.c_str()) > 0) {
                if (_stricmp(vbuf, "2") == 0 || _stricmp(vbuf, "off") == 0 || _stricmp(vbuf, "uncapped") == 0 || _stricmp(vbuf, "none") == 0) {
                    vmode = mfg::VRR_OFF;
                } else if (_stricmp(vbuf, "0") == 0 || _stricmp(vbuf, "false") == 0 || _stricmp(vbuf, "manual") == 0) {
                    vmode = mfg::VRR_MANUAL;
                } else {
                    vmode = mfg::VRR_AUTO;
                }
            }
            g_cfgAutoVrrCap = vmode;
        }
        g_cfgTargetBaseFps     = readIntEnvOrIni ("MLFG_TARGET_BASE_FPS", iniPath.c_str(), "TargetBaseFps",   0);
        g_cfgFrameGenMultiplier = readIntEnvOrIni("MLFG_MULTIPLIER",      iniPath.c_str(), "FrameGenMultiplier", 2);
        if (g_cfgFrameGenMultiplier < 2) g_cfgFrameGenMultiplier = 2;
        if (g_cfgFrameGenMultiplier > 6) g_cfgFrameGenMultiplier = 6;
        if (g_cfgTargetBaseFps < 0) g_cfgTargetBaseFps = 0;
        if (g_cfgTargetBaseFps > 360) g_cfgTargetBaseFps = 360;

        mfg::OverlaySettings initOverlayCfg{};
        initOverlayCfg.selectedMode = g_cfgFrameGenMultiplier;
        {
            char envMultBuf[32] = {};
            const bool hasEnvMult = (GetEnvironmentVariableA("MLFG_MULTIPLIER", envMultBuf, sizeof(envMultBuf)) > 0);
            char modeBuf[32] = {};
            if (!hasEnvMult && GetPrivateProfileStringA("Settings", "FrameGenMode", "", modeBuf, sizeof(modeBuf), iniPath.c_str()) > 0) {
                if (_stricmp(modeBuf, "DFG") == 0 || _stricmp(modeBuf, "0") == 0) {
                    initOverlayCfg.selectedMode = mfg::MODE_DFG;
                } else {
                    int m = atoi(modeBuf);
                    if (m >= 2 && m <= 6) initOverlayCfg.selectedMode = m;
                }
            }
        }
        initOverlayCfg.vrrMode      = g_cfgAutoVrrCap;
        initOverlayCfg.vrrManualHz  = std::clamp(readIntEnvOrIni("MLFG_MANUAL_VRR_HZ", iniPath.c_str(), "ManualVrrHz", 144), 30, 600);
        initOverlayCfg.dfgAuto      = readBoolEnvOrIni("MLFG_DFG_AUTO", iniPath.c_str(), "DfgAuto", true);
        initOverlayCfg.dfgTargetFps = std::clamp(readIntEnvOrIni("MLFG_DFG_TARGET_FPS", iniPath.c_str(), "DfgTargetFps", 180), 40, 600);
        initOverlayCfg.rdna2Int8    = g_cfgRdna2Int8;
        initOverlayCfg.neuralScale  = (g_cfgNeuralScale == 50 || g_cfgNeuralScale == 75) ? g_cfgNeuralScale : 0;
        {
            char thBuf[32] = {};
            int thVal = mfg::THEME_FLUENT;
            if (GetEnvironmentVariableA("MLFG_OVERLAY_THEME", thBuf, sizeof(thBuf)) > 0 ||
                GetPrivateProfileStringA("Settings", "OverlayTheme", "", thBuf, sizeof(thBuf), iniPath.c_str()) > 0) {
                thVal = mfg::parseOverlayTheme(thBuf, mfg::THEME_FLUENT);
            }
            initOverlayCfg.overlayTheme = thVal;
        }

        QueryPerformanceFrequency(&g_qpcFreq);
        if (g_cfgEnablePacingStats) {
            g_pacingDtMs.reserve(30000);
        }
        // Enable 1 ms Windows timer resolution so live DFG/3x/4x sub-frame Hybrid Sleep+Spin pacer is sub-0.1 ms accurate!
        initWinmmHighResTimer();

        g_dllDir = dir;
        char localApp[MAX_PATH] = {};
        if (GetEnvironmentVariableA("LOCALAPPDATA", localApp, MAX_PATH) > 0) {
            g_localDir = std::string(localApp) + "\\RDNA3-MLFG";
            CreateDirectoryA(g_localDir.c_str(), nullptr);
        }
        if (!g_cfgDisableLog) {
            std::string logPath = dir + "rdna_mlfg.log";
            g_log = fopen(logPath.c_str(), "w");
            if (!g_localDir.empty()) {
                std::string localLog = g_localDir + "\\last_run.log";
                g_logLocal = fopen(localLog.c_str(), "w");
            }
        }
        char exePath[MAX_PATH] = {};
        GetModuleFileNameA(nullptr, exePath, MAX_PATH);
        const char* kBanner = "NoExcuse v1.5.5.7 (noexcuse-fg | RDNA-MLFG-MFG-6X)";
        const char* modeLabel = g_zeroTouchMode
            ? "ZERO-TOUCH-MONOLITHIC"
            : (g_monolithicMode ? "MONOLITHIC(amd_fidelityfx_dx12)" : "MODULAR(framegeneration)");
        logMsg("[RDNA-MLFG] %s Initializing (mode=%s self=%s pid=%lu exe=%s dir=%s scratchTarget=%llu B)\n",
            kBanner, modeLabel,
            selfFileName.c_str(), (unsigned long)GetCurrentProcessId(), exePath, dir.c_str(), (unsigned long long)NEW_SCRATCH_SIZE);
        mfg::initEngine(logMsg, iniPath, initOverlayCfg, dir, g_localDir, exePath, "1.5.5.7", g_cfgTelemetry, g_cfgGpuTimestamps, g_cfgBlockInputInMenu, g_cfgEnablePacingStats);
        mfg::setRdna2HotSwapCallbacks(ensureR2PackBySet, lookupR2ShaderBySet, quantizeR2ArenaCallback);
        logMsg("[RDNA-MLFG] Config: FrameGenMultiplier=%dx AutoVrrCap=%d ForceSyncPacing=%d TargetBaseFps=%d EnablePacingStats=%d DebugPacingLines=%d ForceRDNA2=%d RDNA2Int8=%d NeuralScale=%d AllowAbove4K=%d DisableLog=%d GpuTimestamps=%d Telemetry=%d BlockInputInMenu=%d MenuKey=%s(0x%02X) FpsKey=%s(0x%02X) Theme=%s (ini=%s)\n",
            g_cfgFrameGenMultiplier, (int)g_cfgAutoVrrCap, (int)g_cfgForceSync, g_cfgTargetBaseFps, (int)g_cfgEnablePacingStats, (int)g_cfgDebugPacingLines,
            (int)g_cfgForceRdna2, (int)g_cfgRdna2Int8, (int)g_cfgNeuralScale, (int)g_cfgAllowAbove4K, (int)g_cfgDisableLog, (int)g_cfgGpuTimestamps, (int)g_cfgTelemetry, (int)g_cfgBlockInputInMenu,
            mfg::getMenuKeyLabel(), (unsigned)mfg::getMenuKeyVk(), mfg::getFpsKeyLabel(), (unsigned)mfg::getFpsKeyVk(), mfg::overlayThemeIniName(initOverlayCfg.overlayTheme), iniPath.c_str());

        // In Monolithic mode, bind the game's original monolithic DLL for Upscaler & non-FG effects:
        // - Zero-Touch mode (version/dxgi/d3d12.dll): original AMD-signed amd_fidelityfx_dx12.dll is 100% untouched!
        // - Legacy monolithic mode (amd_fidelityfx_dx12.dll): load backed-up amd_fidelityfx_dx12.dll.old.
        if (g_monolithicMode) {
            if (g_zeroTouchMode) {
                if (!g_hostDll) {
                    HMODULE hUntouched = zero_touch::getHostMod();
                    if (!hUntouched) hUntouched = GetModuleHandleW(L"amd_fidelityfx_dx12.dll");
                    if (hUntouched && hUntouched != g_selfMod) {
                        onZeroTouchHostDiscovered(hUntouched, zero_touch::getRealGetProcAddress());
                    }
                }
                logMsg("[RDNA-MLFG] Zero-Touch Monolithic host: Untouched AMD-signed 'amd_fidelityfx_dx12.dll' -> %p (proxy=%s, exports=%d, chained=%d, iatMods=%u, iatSlots=%u, gpa=%u — Adrenalin FSR 4 Upscaler upgrade preserved!)\n",
                    g_hostDll,
                    zero_touch::proxyKindName(zero_touch::getActiveKind()),
                    (g_hostCreateContext && g_hostDestroyContext && g_hostConfigure && g_hostQuery && g_hostDispatch) ? 1 : 0,
                    zero_touch::isChainedModUsed() ? 1 : 0,
                    zero_touch::g_zt.iatModulesPatched.load(std::memory_order_relaxed),
                    zero_touch::g_zt.iatSlotsPatched.load(std::memory_order_relaxed),
                    zero_touch::g_zt.gpaIntercepts.load(std::memory_order_relaxed));
            } else {
                const char* kHostNames[] = {
                    "amd_fidelityfx_dx12.dll.old",
                    "amd_fidelityfx_dx12_orig.dll"
                };
                for (const char* hname : kHostNames) {
                    std::string hostPath = dir + hname;
                    HMODULE hHost = LoadLibraryA(hostPath.c_str());
                    if (hHost) {
                        g_hostDll            = hHost;
                        g_hostCreateContext  = (PFN_ffxCreateContext) GetProcAddress(hHost, "ffxCreateContext");
                        g_hostDestroyContext = (PFN_ffxDestroyContext)GetProcAddress(hHost, "ffxDestroyContext");
                        g_hostConfigure      = (PFN_ffxConfigure)     GetProcAddress(hHost, "ffxConfigure");
                        g_hostQuery          = (PFN_ffxQuery)         GetProcAddress(hHost, "ffxQuery");
                        g_hostDispatch       = (PFN_ffxDispatch)      GetProcAddress(hHost, "ffxDispatch");
                        logMsg("[RDNA-MLFG] Monolithic host DLL loaded '%s' -> %p (exports=%d)\n",
                            hname, g_hostDll,
                            (g_hostCreateContext && g_hostDestroyContext && g_hostConfigure && g_hostQuery && g_hostDispatch) ? 1 : 0);
                        break;
                    }
                }
                if (!g_hostDll) {
                    logMsg("[RDNA-MLFG] WARNING: Monolithic mode active but 'amd_fidelityfx_dx12.dll.old' not found in %s! Upscaler calls will fail unless original DLL is backed up as .dll.old.\n", dir.c_str());
                }
            }
        }

        // Locate official AMD FSR 4.0.2 Frame Generation core DLL:
        // 1) Local game dir (.dll.old / _orig.dll / fsr402_core.dll)
        // 2) Global shared cache (%LOCALAPPDATA%\RDNA3-MLFG\fsr402_core.dll) -> works even if game shipped with FSR 4.0.1 / 3.1.x or single amd_fidelityfx_dx12.dll!
        std::vector<std::string> coreCandidates;
        coreCandidates.push_back(dir + "amd_fidelityfx_framegeneration_dx12.dll.old");
        coreCandidates.push_back(dir + "amd_fidelityfx_framegeneration_dx12_orig.dll");
        coreCandidates.push_back(dir + "fsr402_core.dll");
        if (!g_localDir.empty()) {
            coreCandidates.push_back(g_localDir + "\\fsr402_core.dll");
            coreCandidates.push_back(g_localDir + "\\amd_fidelityfx_framegeneration_dx12.dll.old");
        }

        HMODULE fallbackOrig = nullptr;
        std::string fallbackName;
        for (const std::string& origPath : coreCandidates) {
            HMODULE extOrig = LoadLibraryA(origPath.c_str());
            if (!extOrig) continue;
            char shaHex[65] = {};
            if (computeFileSha256Hex(origPath, shaHex)) {
                bool hashMatch = (_stricmp(shaHex, kExpectedOrigSha256) == 0);
                logMsg("[RDNA-MLFG] Candidate '%s' SHA-256: %s (%s)\n",
                    origPath.c_str(), shaHex, hashMatch ? "VERIFIED Official AMD FSR 4.0.2" : "UNVERIFIED hash - checking gate bytes");
            }
            size_t imgSz = getModuleImageSize(extOrig);
            bool is402 = false;
            if (imgSz > 0x1060C0) {
                const uint8_t* gateChk = (const uint8_t*)extOrig + 0x1060B0;
                const uint8_t exp402[6] = {0x48, 0x89, 0x5C, 0x24, 0x10, 0x55};
                const uint8_t patched402[6] = {0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3};
                is402 = (memcmp(gateChk, exp402, 6) == 0 || memcmp(gateChk, patched402, 6) == 0);
            }
            if (is402) {
                g_origDll = extOrig;
                g_isFsr402Core = true;
                logMsg("[RDNA-MLFG] Using official FSR 4.0.2 core '%s' -> %p\n", origPath.c_str(), g_origDll);
                break;
            } else {
                logMsg("[RDNA-MLFG] NOTE: '%s' is NOT AMD FSR 4.0.2 (imgSz=0x%zX, likely FSR 4.0.1/3.1.x) — continuing search for FSR 4.0.2 core...\n", origPath.c_str(), imgSz);
                if (!fallbackOrig && GetProcAddress(extOrig, "ffxCreateContext")) {
                    fallbackOrig = extOrig;
                    fallbackName = origPath;
                } else {
                    FreeLibrary(extOrig);
                }
            }
        }
        if (!g_origDll && fallbackOrig) {
            g_origDll = fallbackOrig;
            g_isFsr402Core = false;
            logMsg("[RDNA-MLFG] SAFE PASSTHROUGH MODE: No FSR 4.0.2 core found; forwarding FG to '%s'. Run setup_shaders.bat once with official AMD FSR 4.0.2 (4.0.2.4555) to cache fsr402_core.dll globally!\n", fallbackName.c_str());
        } else if (fallbackOrig) {
            FreeLibrary(fallbackOrig);
        }
        if (!g_origDll && g_monolithicMode && g_hostDll) {
            g_origDll = g_hostDll;
            g_isFsr402Core = false;
            logMsg("[RDNA-MLFG] SAFE PASSTHROUGH MODE (Monolithic): No FSR 4.0.2 core found; forwarding ALL calls to '%s'. Run setup_shaders.bat once with FSR 4.0.2 to enable MLFG + MFG!\n", "amd_fidelityfx_dx12.dll.old");
        }
        if (!g_origDll) {
            logMsg("[RDNA-MLFG] ERROR: Missing official AMD FSR 4.0.2 core DLL!\n");
            logMsg("[RDNA-MLFG] Run setup_shaders.bat once with official AMD FSR 4.0.2 (4.0.2.4555) to cache it in %%LOCALAPPDATA%%\\RDNA3-MLFG\\fsr402_core.dll, or place it as 'fsr402_core.dll' / '.dll.old' in: %s\n", dir.c_str());
            return;
        }

        if (g_isFsr402Core) {
            // Verify signature and unlock 4.0.2 hardware gate (RVA 0x1060B0)
            uint8_t* gate = (uint8_t*)g_origDll + 0x1060B0;
            const uint8_t expected[6] = {0x48, 0x89, 0x5C, 0x24, 0x10, 0x55};
            if (memcmp(gate, expected, 6) == 0) {
                DWORD oldP = 0;
                if (VirtualProtect(gate, 16, PAGE_EXECUTE_READWRITE, &oldP)) {
                    const uint8_t patch[6] = {0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3}; // mov eax, 1; ret
                    memcpy(gate, patch, 6);
                    VirtualProtect(gate, 16, oldP, &oldP);
                    FlushInstructionCache(GetCurrentProcess(), gate, 16);
                    logMsg("[RDNA-MLFG] Patched MLFG 4.0.2 RDNA4 gate at RVA 0x1060B0 -> OK\n");
                }
            } else {
                logMsg("[RDNA-MLFG] WARNING: Unexpected bytes at RVA 0x1060B0: %02X %02X %02X %02X %02X %02X\n",
                    gate[0], gate[1], gate[2], gate[3], gate[4], gate[5]);
            }

            // Also unlock Windows 10 build check in FSR 4.0.2 IsSupported (RVA 0xF3051: cmp build, 22000; jb +4)
            uint8_t* win11Gate = (uint8_t*)g_origDll + 0xF3051;
            const uint8_t expWin11[10] = {0x81, 0x7C, 0x24, 0x3C, 0xEC, 0x55, 0x00, 0x00, 0x72, 0x04};
            if (memcmp(win11Gate, expWin11, 10) == 0) {
                DWORD oldP = 0;
                if (VirtualProtect(win11Gate + 8, 4, PAGE_EXECUTE_READWRITE, &oldP)) {
                    win11Gate[8] = 0x90; // nop
                    win11Gate[9] = 0x90; // nop
                    VirtualProtect(win11Gate + 8, 4, oldP, &oldP);
                    FlushInstructionCache(GetCurrentProcess(), win11Gate + 8, 4);
                    logMsg("[RDNA-MLFG] Patched MLFG 4.0.2 Win11-only gate at RVA 0xF3059 -> OK (Win10 unlocked)\n");
                }
            }

            // Install uniform 1/N pacer & zero-stall instant reset hook in AMD ML Interpolation Thread (5/5 copies)
            mfg::installAmdPacerHook(g_origDll);
        }

        g_origCreateContext  = (PFN_ffxCreateContext) GetProcAddress(g_origDll, "ffxCreateContext");
        g_origDestroyContext = (PFN_ffxDestroyContext)GetProcAddress(g_origDll, "ffxDestroyContext");
        g_origConfigure      = (PFN_ffxConfigure)     GetProcAddress(g_origDll, "ffxConfigure");
        g_origQuery          = (PFN_ffxQuery)         GetProcAddress(g_origDll, "ffxQuery");
        g_origDispatch       = (PFN_ffxDispatch)      GetProcAddress(g_origDll, "ffxDispatch");
        logMsg("[RDNA-MLFG] Loaded original DLL=%p, all 5 exports resolved=%d\n",
            g_origDll, (g_origCreateContext && g_origDestroyContext && g_origConfigure && g_origQuery && g_origDispatch) ? 1 : 0);
    });
}

// Active hook state protected by mutex during ffxCreateContext / first ffxDispatch
static std::mutex g_hookMtx;
static thread_local bool g_inCreateContext = false;

static ID3D12Resource* g_lastScratchRes = nullptr;
static ID3D12Resource* g_lastInitDefRes = nullptr;
static ID3D12Resource* g_lastInitUpRes  = nullptr;
static int g_replacedPsoCount = 0;

static bool loadExternalShaderPack(
    const char* fileName, uint32_t expectedMagic, const char* label,
    std::vector<uint8_t>& outBuf, std::unordered_map<int, ShaderSlice>& outMap)
{
    std::vector<std::string> candidates;
    if (!g_dllDir.empty())   candidates.push_back(g_dllDir + fileName);
    if (!g_localDir.empty()) candidates.push_back(g_localDir + "\\" + fileName);

    std::vector<uint8_t> fileBytes;
    std::string foundPath;
    for (const auto& p : candidates) {
        FILE* f = fopen(p.c_str(), "rb");
        if (!f) continue;
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz >= (long)sizeof(ShaderPackHeader)) {
            fileBytes.resize((size_t)sz);
            if (fread(fileBytes.data(), 1, (size_t)sz, f) == (size_t)sz) {
                foundPath = p;
                fclose(f);
                break;
            }
            fileBytes.clear();
        }
        fclose(f);
    }
    if (foundPath.empty()) {
        logMsg("[RDNA-MLFG] ERROR: Local shader pack '%s' not found! Run setup_shaders.bat once on your PC to generate it from your official AMD FSR 4.0.2 DLL.\n", fileName);
        return false;
    }

    ShaderPackHeader hdr{};
    memcpy(&hdr, fileBytes.data(), sizeof(hdr));
    if (hdr.magic != expectedMagic || sizeof(hdr) + hdr.compSize > fileBytes.size() || hdr.rawSize == 0) {
        logMsg("[RDNA-MLFG] ERROR: Outdated or corrupt %s header in %s (magic=0x%08X, expected=0x%08X) - re-run setup_shaders.bat\n", label, foundPath.c_str(), hdr.magic, expectedMagic);
        return false;
    }

    HMODULE ntdll = GetModuleHandleA("ntdll.dll");
    auto pWork = (PFN_RtlGetCompressionWorkSpaceSize)GetProcAddress(ntdll, "RtlGetCompressionWorkSpaceSize");
    auto pDec  = (PFN_RtlDecompressBufferEx)GetProcAddress(ntdll, "RtlDecompressBufferEx");
    if (!pWork || !pDec) { logMsg("[RDNA-MLFG] ERROR: ntdll decompression unavailable\n"); return false; }
    ULONG wsComp = 0, wsFrag = 0;
    pWork(FMT_XPRESS_HUFF_DECOMP, &wsComp, &wsFrag);
    std::vector<uint8_t> ws(wsFrag);
    outBuf.resize(hdr.rawSize);
    ULONG outSz = 0;
    LONG st = pDec(FMT_XPRESS_HUFF_DECOMP, outBuf.data(), hdr.rawSize,
                   (PUCHAR)(fileBytes.data() + sizeof(hdr)), hdr.compSize, &outSz, ws.data());
    if (st != 0 || outSz != hdr.rawSize) {
        logMsg("[RDNA-MLFG] ERROR: RtlDecompressBufferEx failed for %s st=0x%08lX\n", label, st);
        outBuf.clear();
        return false;
    }
    const uint64_t hdrTableBytes = (uint64_t)hdr.count * sizeof(ShaderPackEntry);
    if (hdrTableBytes > hdr.rawSize) {
        logMsg("[RDNA-MLFG] ERROR: Corrupt %s (entry table %llu > rawSize %u)\n", label, (unsigned long long)hdrTableBytes, hdr.rawSize);
        outBuf.clear();
        return false;
    }
    const uint64_t payloadSize = (uint64_t)hdr.rawSize - hdrTableBytes;
    const ShaderPackEntry* ents = (const ShaderPackEntry*)outBuf.data();
    const uint8_t* payload = outBuf.data() + hdrTableBytes;
    for (uint32_t i = 0; i < hdr.count; i++) {
        if ((uint64_t)ents[i].offset + (uint64_t)ents[i].size > payloadSize) {
            logMsg("[RDNA-MLFG] ERROR: Corrupt %s entry %u (off=%u sz=%u > payload=%llu)\n",
                label, i, ents[i].offset, ents[i].size, (unsigned long long)payloadSize);
            outMap.clear();
            outBuf.clear();
            return false;
        }
        outMap[(int)ents[i].passId] = { payload + ents[i].offset, (size_t)ents[i].size };
    }
    logMsg("[RDNA-MLFG] Loaded %s from '%s': %u shaders (%u B -> %u B)\n",
        label, foundPath.c_str(), hdr.count, hdr.compSize, hdr.rawSize);
    return true;
}

static std::mutex g_packMtx;

static bool loadR3IslandPack() {
    std::lock_guard<std::mutex> lk(g_packMtx);
    if (g_r3IslandLoaded) return !g_r3IslandShaders.empty();
    g_r3IslandLoaded = true;
    return loadExternalShaderPack("rdna3_island.bin", 0x53493352u, "RDNA3 FP16 island pack", g_r3IslandDecompBuf, g_r3IslandShaders);
}

static bool loadR2ShaderPack() {
    std::lock_guard<std::mutex> lk(g_packMtx);
    if (g_r2Loaded) return !g_r2Shaders.empty();
    g_r2Loaded = true;
    return loadExternalShaderPack("rdna2_shaders.bin", 0x48533252u, "RDNA2 Pure-SM6.6 shader pack", g_r2DecompBuf, g_r2Shaders);
}

static bool loadR2Int8ShaderPack(int mode) {
    std::lock_guard<std::mutex> lk(g_packMtx);
    const int packMode = (mode >= 2) ? 2 : mode; // mode 2 (BALANCED) and mode 3 (FAST) share the Hybrid INT8 pack!
    if (packMode == 2) {
        if (g_r2Int8HybLoaded) return !g_r2Int8HybShaders.empty();
        g_r2Int8HybLoaded = true;
        return loadExternalShaderPack("rdna2_int8_static_shaders.bin", 0x32533252u, "RDNA2 INT8-HYBRID shader pack (BALANCED/FAST)", g_r2Int8HybDecompBuf, g_r2Int8HybShaders);
    }
    if (packMode == 1) {
        if (g_r2Int8DynLoaded) return !g_r2Int8DynShaders.empty();
        g_r2Int8DynLoaded = true;
        return loadExternalShaderPack("rdna2_int8_shaders.bin", 0x38493252u, "RDNA2 INT8-DYN shader pack (QUALITY)", g_r2Int8DynDecompBuf, g_r2Int8DynShaders);
    }
    return false;
}

static bool ensureR2PackBySet(int shaderSet) {
    if (shaderSet == 0) return loadR2ShaderPack();
    if (shaderSet == 1) return loadR2Int8ShaderPack(1);
    if (shaderSet == 2) return loadR2Int8ShaderPack(2);
    return false;
}

static bool lookupR2ShaderBySet(int shaderSet, int passId, const uint8_t*& outData, size_t& outSize) {
    std::lock_guard<std::mutex> lk(g_packMtx);
    const auto& m = (shaderSet == 0) ? g_r2Shaders
                  : ((shaderSet == 1) ? g_r2Int8DynShaders : g_r2Int8HybShaders);
    auto it = m.find(passId);
    if (it == m.end() || !it->second.data || it->second.size == 0) return false;
    outData = it->second.data;
    outSize = it->second.size;
    return true;
}

static bool quantizeR2ArenaCallback(
    ID3D12Resource* initUp, bool isStatic, uint8_t* dstArena, size_t dstSize,
    uint32_t& outBaseOff, uint32_t& outCopyBytes)
{
    if (!initUp || !dstArena) return false;
    LARGE_INTEGER q0{}, q1{};
    QueryPerformanceCounter(&q0);
    // Fast path: if already cached in RAM, never even Map() initUp!
    bool ok = rdna2_int8::quantizeAllWeightsToArena(nullptr, isStatic, dstArena, dstSize, outBaseOff, outCopyBytes);
    if (!ok) {
        uint8_t* ptr = nullptr;
        if (FAILED(initUp->Map(0, nullptr, (void**)&ptr)) || !ptr) return false;
        ok = rdna2_int8::quantizeAllWeightsToArena(ptr, isStatic, dstArena, dstSize, outBaseOff, outCopyBytes);
        D3D12_RANGE writtenNone{0, 0};
        initUp->Unmap(0, &writtenNone);
    }
    QueryPerformanceCounter(&q1);
    double qMs = (g_qpcFreq.QuadPart > 0) ? (1000.0 * double(q1.QuadPart - q0.QuadPart) / double(g_qpcFreq.QuadPart)) : 0.0;
    logMsg("[RDNA-MLFG] Hot-swap quantized RDNA2 INT8-%s arena (%u B) in %.2f ms (ok=%d)\n",
        isStatic ? "HYBRID" : "DYN", outCopyBytes, qMs, ok ? 1 : 0);
    return ok;
}

struct ContextState {
    ID3D12Resource* initDef = nullptr;
    ID3D12Resource* initUp  = nullptr;
    bool fp16TailUploaded   = false;
    int  dispatchTries      = 0;
};
static std::unordered_map<ffxContext, ContextState> g_contexts;
static std::atomic<int> g_pendingTailUploads{0};

// Original ID3D12Device vtable function pointers
static HRESULT (STDMETHODCALLTYPE *g_origCreateComputePSO)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**) = nullptr;
static void    (STDMETHODCALLTYPE *g_origCreateSRV)(ID3D12Device*, ID3D12Resource*, const D3D12_SHADER_RESOURCE_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE) = nullptr;
static void    (STDMETHODCALLTYPE *g_origCreateUAV)(ID3D12Device*, ID3D12Resource*, ID3D12Resource*, const D3D12_UNORDERED_ACCESS_VIEW_DESC*, D3D12_CPU_DESCRIPTOR_HANDLE) = nullptr;
static HRESULT (STDMETHODCALLTYPE *g_origCreateCommittedResource)(ID3D12Device*, const D3D12_HEAP_PROPERTIES*, D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC*, D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID, void**) = nullptr;

static int findMlfi4kPass(const void* bc, size_t len, bool* outIs8k = nullptr) {
    if (!bc || len < 32) return -1;
    const char* p = (const char*)bc;
    auto parseNum = [&](size_t off) -> int {
        if (off >= len || p[off] < '0' || p[off] > '9') return -1;
        int v = 0;
        for (size_t k = off; k < len && k < off + 6 && p[k] >= '0' && p[k] <= '9'; k++) {
            v = v * 10 + (p[k] - '0');
        }
        return v;
    };
    for (size_t i = 0; i + 13 <= len; i++) {
        if (memcmp(p + i, "mlfi_4k_pass", 12) == 0) {
            int n = parseNum(i + 12);
            if (n >= 0) return n;
        }
        if (outIs8k && memcmp(p + i, "mlfi_8k_pass", 12) == 0) {
            int n = parseNum(i + 12);
            if (n >= 0) { *outIs8k = true; return n; }
        }
    }
    return -1;
}

static HRESULT STDMETHODCALLTYPE hook_CreateComputePSO(ID3D12Device* dev, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** pp) {
    if (g_inCreateContext && desc && desc->CS.pShaderBytecode) {
        bool is8k = false;
        int pn = findMlfi4kPass(desc->CS.pShaderBytecode, desc->CS.BytecodeLength, &is8k);
        if (g_gpuPath == GpuPath::RDNA4_NATIVE) {
            // RDNA 4 Native FP8 path: run 100% unmodified AMD shaders; clone pass190 (4K & 8K) for 3x-6x/DFG MFG!
            HRESULT hr = g_origCreateComputePSO(dev, desc, riid, pp);
            if (SUCCEEDED(hr) && pn == 190 && pp && *pp) {
                mfg::onPass190Created(dev, desc, (ID3D12PipelineState*)(*pp), g_origCreateComputePSO, is8k);
            }
            return hr;
        }
        if (is8k) {
            static int s_8kWarn = 0;
            if (s_8kWarn < 3) {
                s_8kWarn++;
                logMsg("[RDNA-MLFG] WARNING: Unpatched mlfi_8k_pass%d shader encountered (>4K not supported on RDNA 3 FP16 path)\n", pn);
            }
            return g_origCreateComputePSO(dev, desc, riid, pp);
        }
        const bool useScaleAwareIO = (g_gpuPath == GpuPath::RDNA2_SWM) || (g_gpuPath == GpuPath::RDNA3_FP16) || g_neuralScaleActive;
        if (g_gpuPath == GpuPath::RDNA2_SWM) {
            const auto& r2Map = (g_rdna2Int8Active == 0) ? g_r2Shaders
                              : ((g_rdna2Int8Active == 1) ? g_r2Int8DynShaders : g_r2Int8HybShaders);
            auto it = r2Map.find(pn);
            if (it != r2Map.end()) {
                D3D12_COMPUTE_PIPELINE_STATE_DESC mod = *desc;
                mod.CS.pShaderBytecode = it->second.data;
                mod.CS.BytecodeLength  = it->second.size;
                HRESULT hr = g_origCreateComputePSO(dev, &mod, riid, pp);
                g_replacedPsoCount++;
                if (SUCCEEDED(hr) && pp && *pp && pn >= 0 && pn <= 190) {
                    mfg::registerMlfgPassPso(pn, (ID3D12PipelineState*)(*pp));
                    mfg::registerHotSwapPassMeta(pn, desc, (ID3D12PipelineState*)(*pp));
                } else if (FAILED(hr)) {
                    logMsg("[RDNA-MLFG] ERROR: RDNA2%s PSO mlfi_4k_pass%d FAILED hr=0x%08lX\n",
                        g_rdna2Int8Active ? "-INT8" : "", pn, hr);
                }
                return hr;
            }
        } else {
            for (const auto& opt : k_r3opt_shaders) {
                if (opt.passId == pn) {
                    D3D12_COMPUTE_PIPELINE_STATE_DESC mod = *desc;
                    mod.CS.pShaderBytecode = opt.data;
                    mod.CS.BytecodeLength  = opt.size;
                    HRESULT hr = g_origCreateComputePSO(dev, &mod, riid, pp);
                    g_replacedPsoCount++;
                    if (SUCCEEDED(hr) && pp && *pp && useScaleAwareIO && pn >= 0 && pn <= 190) {
                        mfg::registerMlfgPassPso(pn, (ID3D12PipelineState*)(*pp));
                    } else if (FAILED(hr)) {
                        logMsg("[RDNA-MLFG] ERROR: R3Opt PSO mlfi_4k_pass%d FAILED hr=0x%08lX\n", pn, hr);
                    }
                    return hr;
                }
            }
            if (pn >= 156 && pn <= 186) {
                auto it = g_r3IslandShaders.find(pn);
                if (it != g_r3IslandShaders.end()) {
                    D3D12_COMPUTE_PIPELINE_STATE_DESC mod = *desc;
                    mod.CS.pShaderBytecode = it->second.data;
                    mod.CS.BytecodeLength  = it->second.size;
                    HRESULT hr = g_origCreateComputePSO(dev, &mod, riid, pp);
                    g_replacedPsoCount++;
                    if (SUCCEEDED(hr) && pp && *pp && useScaleAwareIO && pn >= 0 && pn <= 190) {
                        mfg::registerMlfgPassPso(pn, (ID3D12PipelineState*)(*pp));
                    } else if (FAILED(hr)) {
                        logMsg("[RDNA-MLFG] ERROR: Replacement PSO mlfi_4k_pass%d FAILED hr=0x%08lX\n", pn, hr);
                    }
                    return hr;
                }
            }
        }
        // On RDNA 3 (4K path), use our HUD-less-safe + alpha=1.0 (Bug C8/H7 fixed) pass190_t50 for 2x/4x/6x too (bit-exact SDR/HDR10 PQ);
        // keep 100% stock AMD pass0/pass152/pass190 on RDNA 2 100% profiles and pre-register scale-aware sidecars for live hot-swap!
        HRESULT hr = E_FAIL;
        if (pn == 190 && g_gpuPath == GpuPath::RDNA3_FP16) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC opt190 = *desc;
            opt190.CS.pShaderBytecode = k_mfg_pass190_t50;
            opt190.CS.BytecodeLength  = sizeof(k_mfg_pass190_t50);
            hr = g_origCreateComputePSO(dev, &opt190, riid, pp);
        }
        if (FAILED(hr)) {
            hr = g_origCreateComputePSO(dev, desc, riid, pp);
        }
        if (SUCCEEDED(hr) && pp && *pp) {
            if (pn == 190) {
                mfg::onPass190Created(dev, desc, (ID3D12PipelineState*)(*pp), g_origCreateComputePSO, false);
                if (useScaleAwareIO) mfg::registerScaledIoPso(dev, 190, desc, g_origCreateComputePSO);
            } else if (useScaleAwareIO && pn >= 0 && pn <= 190) {
                mfg::registerMlfgPassPso(pn, (ID3D12PipelineState*)(*pp));
                if (pn == 0 || pn == 152) {
                    mfg::registerScaledIoPso(dev, pn, desc, g_origCreateComputePSO);
                }
                if (g_gpuPath == GpuPath::RDNA2_SWM) {
                    mfg::registerHotSwapPassMeta(pn, desc, (ID3D12PipelineState*)(*pp));
                }
            }
        } else if (FAILED(hr)) {
            logMsg("[RDNA-MLFG] ERROR: Unreplaced PSO pass=%d (len=%zu) FAILED hr=0x%08lX\n",
                pn, desc->CS.BytecodeLength, hr);
        }
        return hr;
    }
    return g_origCreateComputePSO(dev, desc, riid, pp);
}

static HRESULT STDMETHODCALLTYPE hook_CreateCommittedResource(
    ID3D12Device* dev, const D3D12_HEAP_PROPERTIES* hp, D3D12_HEAP_FLAGS fl,
    const D3D12_RESOURCE_DESC* rd, D3D12_RESOURCE_STATES st,
    const D3D12_CLEAR_VALUE* cv, REFIID riid, void** pp)
{
    if (g_inCreateContext && rd && hp && rd->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER) {
        if (rd->Width == ORIG_SCRATCH_SIZE && hp->Type == D3D12_HEAP_TYPE_DEFAULT) {
            D3D12_RESOURCE_DESC mod = *rd;
            mod.Width = NEW_SCRATCH_SIZE;
            HRESULT hr = g_origCreateCommittedResource(dev, hp, fl, &mod, st, cv, riid, pp);
            if (SUCCEEDED(hr) && pp && *pp) {
                g_lastScratchRes = (ID3D12Resource*)(*pp);
                logMsg("[RDNA-MLFG] Expanded ScratchBuffer %p: %llu -> %llu B\n",
                    g_lastScratchRes, (unsigned long long)ORIG_SCRATCH_SIZE, (unsigned long long)NEW_SCRATCH_SIZE);
            }
            return hr;
        }
        if (rd->Width == ORIG_INIT_SIZE) {
            const uint64_t targetInitSize = activeInitSize();
            D3D12_RESOURCE_DESC mod = *rd;
            mod.Width = targetInitSize;
            HRESULT hr = g_origCreateCommittedResource(dev, hp, fl, &mod, st, cv, riid, pp);
            if (SUCCEEDED(hr) && pp && *pp) {
                if (hp->Type == D3D12_HEAP_TYPE_DEFAULT) {
                    g_lastInitDefRes = (ID3D12Resource*)(*pp);
                    logMsg("[RDNA-MLFG] Expanded InitializerBuffer DEFAULT %p: %llu -> %llu B\n",
                        g_lastInitDefRes, (unsigned long long)ORIG_INIT_SIZE, (unsigned long long)targetInitSize);
                } else if (hp->Type == D3D12_HEAP_TYPE_UPLOAD) {
                    g_lastInitUpRes = (ID3D12Resource*)(*pp);
                    logMsg("[RDNA-MLFG] Expanded InitializerBuffer UPLOAD  %p: %llu -> %llu B\n",
                        g_lastInitUpRes, (unsigned long long)ORIG_INIT_SIZE, (unsigned long long)targetInitSize);
                }
            }
            return hr;
        }
    }
    return g_origCreateCommittedResource(dev, hp, fl, rd, st, cv, riid, pp);
}

static void STDMETHODCALLTYPE hook_CreateSRV(
    ID3D12Device* dev, ID3D12Resource* res, const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    if (g_inCreateContext && res && desc && desc->ViewDimension == D3D12_SRV_DIMENSION_BUFFER) {
        if (res == g_lastScratchRes && desc->Buffer.NumElements == (UINT)(ORIG_SCRATCH_SIZE / 4)) {
            D3D12_SHADER_RESOURCE_VIEW_DESC mod = *desc;
            mod.Buffer.NumElements = (UINT)(NEW_SCRATCH_SIZE / 4);
            g_origCreateSRV(dev, res, &mod, h);
            return;
        }
        if (res == g_lastInitDefRes && desc->Buffer.NumElements == (UINT)(ORIG_INIT_SIZE / 4)) {
            D3D12_SHADER_RESOURCE_VIEW_DESC mod = *desc;
            mod.Buffer.NumElements = (UINT)(activeInitSize() / 4);
            g_origCreateSRV(dev, res, &mod, h);
            return;
        }
    }
    g_origCreateSRV(dev, res, desc, h);
}

static void STDMETHODCALLTYPE hook_CreateUAV(
    ID3D12Device* dev, ID3D12Resource* res, ID3D12Resource* cnt, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE h)
{
    if (g_inCreateContext && res && desc && desc->ViewDimension == D3D12_UAV_DIMENSION_BUFFER) {
        if (res == g_lastScratchRes && desc->Buffer.NumElements == (UINT)(ORIG_SCRATCH_SIZE / 4)) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC mod = *desc;
            mod.Buffer.NumElements = (UINT)(NEW_SCRATCH_SIZE / 4);
            g_origCreateUAV(dev, res, cnt, &mod, h);
            return;
        }
    }
    g_origCreateUAV(dev, res, cnt, desc, h);
}

// CommandList CopyBufferRegion hook for first-frame InitializerBuffer FP16 tail copy
static void (STDMETHODCALLTYPE *g_origCopyBufferRegion)(ID3D12GraphicsCommandList*, ID3D12Resource*, UINT64, ID3D12Resource*, UINT64, UINT64) = nullptr;
static std::atomic<ID3D12GraphicsCommandList*> g_activeCopyCl{nullptr};
static ID3D12Resource* g_activeCopyDst = nullptr;
static ID3D12Resource* g_activeCopySrc = nullptr;
static bool g_didExpandCopy = false;

static void STDMETHODCALLTYPE hook_CopyBufferRegion(
    ID3D12GraphicsCommandList* cl, ID3D12Resource* dst, UINT64 dstOff, ID3D12Resource* src, UINT64 srcOff, UINT64 numBytes)
{
    if (cl == g_activeCopyCl.load(std::memory_order_acquire) &&
        dst == g_activeCopyDst && src == g_activeCopySrc && dstOff == 0 && srcOff == 0 && numBytes == ORIG_INIT_SIZE) {
        const uint64_t targetInitSize = activeInitSize();
        logMsg("[RDNA-MLFG] Expanded CopyBufferRegion InitializerBuffer: %llu -> %llu B\n",
            (unsigned long long)numBytes, (unsigned long long)targetInitSize);
        numBytes = targetInitSize;
        g_didExpandCopy = true;
    }
    g_origCopyBufferRegion(cl, dst, dstOff, src, srcOff, numBytes);
}

static bool isRdna4PciDevice(uint32_t vendorId, uint32_t deviceId) {
    if (vendorId != 0x1002u) return false;
    // Navi 44 / Navi 48 (RDNA 4 RX 9000 series: RX 9060 / 9070 / 9070 XT)
    return (deviceId >= 0x7550u && deviceId <= 0x759Fu);
}

static bool isRdna3PciDevice(uint32_t vendorId, uint32_t deviceId) {
    if (vendorId != 0x1002u) return false;
    // Navi 31/32/33 (RDNA 3 discrete RX 7000)
    if (deviceId >= 0x7440u && deviceId <= 0x749Fu) return true;
    // RDNA 3 / 3.5 APUs (Phoenix, Hawk Point, Strix Point, Strix Halo, Krackan)
    if (deviceId == 0x15BFu || deviceId == 0x15C8u || deviceId == 0x150Eu ||
        deviceId == 0x1586u || deviceId == 0x1681u || deviceId == 0x1114u) return true;
    return false;
}

static std::string g_backendFallbackReason = "none";

static GpuPath detectGpuPath(ID3D12Device* dev) {
    g_backendFallbackReason = "none";
    if (g_cfgForceRdna2) {
        g_backendFallbackReason = "ForceRDNA2=1 in rdna3_mlfg.ini";
        logMsg("[RDNA-MLFG] ForceRDNA2 enabled -> forcing RDNA 2 Pure-SM6.6 Software-WMMA path (ZERO AmdExt)\n");
        return GpuPath::RDNA2_SWM;
    }
    if (!dev) {
        g_backendFallbackReason = "null ID3D12Device";
        return GpuPath::RDNA2_SWM;
    }

    bool probeRan = false;
    bool hasFp8Wmma = false;
    bool hasFp16Wmma = false;
    HMODULE hAmd = LoadLibraryA("amdxc64.dll");
    if (hAmd) {
        auto fn = (PFN_AmdExtD3DCreateInterface)GetProcAddress(hAmd, "AmdExtD3DCreateInterface");
        if (fn) {
            IAmdExtD3DFactory* fac = nullptr;
            HRESULT hrFac = fn(dev, IID_IAmdExtD3DFactory, (void**)&fac);
            if (SUCCEEDED(hrFac) && fac) {
                IUnknown* dev8 = nullptr;
                HRESULT hrDev8 = fac->CreateInterface(dev, IID_IAmdExtD3DDevice8, (void**)&dev8);
                if (SUCCEEDED(hrDev8) && dev8) {
                    typedef HRESULT (STDMETHODCALLTYPE *PFN_GetWM)(IUnknown*, uint64_t*, AmdWaveMatrixProps*);
                    auto vt = *reinterpret_cast<void***>(dev8);
                    auto pGetWM = reinterpret_cast<PFN_GetWM>(vt[16]);
                    uint64_t cnt = 32;
                    AmdWaveMatrixProps props[32]{};
                    HRESULT hrWM = pGetWM(dev8, &cnt, props);
                    if (SUCCEEDED(hrWM)) {
                        probeRan = true;
                        for (uint64_t i = 0; i < cnt && i < 32; ++i) {
                            // Native RDNA 4 FP8 E4M3FN WMMA (exact official AMD FSR 4.0.2 gate: 16x16x16 A=11 B=11 C=1 D=1 sat=0)
                            if (props[i].M == 16 && props[i].N == 16 && props[i].K == 16 &&
                                props[i].A == 11 && props[i].B == 11 && props[i].C == 1 && props[i].D == 1 && props[i].sat == 0) {
                                hasFp8Wmma = true;
                            }
                            // RDNA 3 / 3.5 Hardware FP16 WMMA (16x16x16 A=0 B=0)
                            if (props[i].M == 16 && props[i].N == 16 && props[i].K == 16 &&
                                props[i].A == 0 && props[i].B == 0) {
                                hasFp16Wmma = true;
                            }
                        }
                    }
                    dev8->Release();
                } else {
                    logMsg("[RDNA-MLFG] IAmdExtD3DDevice8 unavailable hr=0x%08lX\n", hrDev8);
                }
                fac->Release();
            } else {
                logMsg("[RDNA-MLFG] AmdExtD3DCreateInterface(dev) failed hr=0x%08lX (wrapped ID3D12Device or non-AMD)\n", hrFac);
            }
        }
    }

    GpuPath path = GpuPath::RDNA2_SWM;
    if (probeRan) {
        if (hasFp8Wmma)       path = GpuPath::RDNA4_NATIVE;
        else if (hasFp16Wmma) path = GpuPath::RDNA3_FP16;
        else                  path = GpuPath::RDNA2_SWM;
    } else {
        // Fallback for wrapped ID3D12Device* (e.g. AGS/OptiScaler/Overlay): query DXGI adapter LUID
        LUID luid = dev->GetAdapterLuid();
        IDXGIFactory4* dxgiFac = nullptr;
        if (SUCCEEDED(zero_touch::dynCreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&dxgiFac)) && dxgiFac) {
            IDXGIAdapter1* adp = nullptr;
            if (SUCCEEDED(dxgiFac->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter1), (void**)&adp)) && adp) {
                DXGI_ADAPTER_DESC1 ad{};
                if (SUCCEEDED(adp->GetDesc1(&ad))) {
                    if (isRdna4PciDevice(ad.VendorId, ad.DeviceId))      path = GpuPath::RDNA4_NATIVE;
                    else if (isRdna3PciDevice(ad.VendorId, ad.DeviceId)) path = GpuPath::RDNA3_FP16;
                    else                                                 path = GpuPath::RDNA2_SWM;
                    g_backendFallbackReason = "Wrapped ID3D12Device -> DXGI LUID fallback";
                    logMsg("[RDNA-MLFG] DXGI LUID fallback: Vendor=0x%04X Device=0x%04X -> %s\n",
                        ad.VendorId, ad.DeviceId,
                        path == GpuPath::RDNA4_NATIVE ? "RDNA4 NATIVE FP8 (MFG-only)" :
                        (path == GpuPath::RDNA3_FP16 ? "RDNA3/3.5 HW-WMMA" : "RDNA2/Generic Pure-SM6.6"));
                }
                adp->Release();
            }
            dxgiFac->Release();
        }
    }

    if (path == GpuPath::RDNA4_NATIVE) {
        logMsg("[RDNA-MLFG] Hardware FP8 WMMA probe: SUPPORTED (RDNA 4 NATIVE FP8 path — ZERO emulation, MFG-only!)\n");
    } else if (path == GpuPath::RDNA3_FP16) {
        logMsg("[RDNA-MLFG] Hardware FP16 WMMA probe: SUPPORTED (RDNA 3 / 3.5 HW-WMMA FP16 island path)\n");
    } else {
        logMsg("[RDNA-MLFG] Hardware WMMA probe: NOT SUPPORTED (RDNA 2 Pure-SM6.6 Software-WMMA path)\n");
    }
    return path;
}

static ID3D12Device* g_lastAmdExtEnabledDev = nullptr;
static void enableAmdExtIntrinsics(ID3D12Device* dev) {
    if (!dev || dev == g_lastAmdExtEnabledDev) return;
    HMODULE hAmd = LoadLibraryA("amdxc64.dll");
    if (!hAmd) return;
    auto fn = (PFN_AmdExtD3DCreateInterface)GetProcAddress(hAmd, "AmdExtD3DCreateInterface");
    if (!fn) return;
    IAmdExtD3DFactory* fac = nullptr;
    if (SUCCEEDED(fn(dev, IID_IAmdExtD3DFactory, (void**)&fac)) && fac) {
        IAmdExtD3DShaderIntrinsics* intr = nullptr;
        if (SUCCEEDED(fac->CreateInterface(dev, IID_IAmdExtD3DShaderIntrinsics, (void**)&intr)) && intr) {
            HRESULT hr = intr->Enable();
            logMsg("[RDNA-MLFG] IAmdExtD3DShaderIntrinsics::Enable() hr=0x%08lX\n", hr);
            if (SUCCEEDED(hr)) g_lastAmdExtEnabledDev = dev;
            intr->Release();
        }
        fac->Release();
    }
}

static ID3D12Device* g_lastLoggedAdapterDev = nullptr;
static void logAdapterIdentityOnce(ID3D12Device* dev) {
    if (!dev || dev == g_lastLoggedAdapterDev) return;
    g_lastLoggedAdapterDev = dev;
    LUID luid = dev->GetAdapterLuid();
    IDXGIFactory4* dxgiFac = nullptr;
    if (SUCCEEDED(zero_touch::dynCreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&dxgiFac)) && dxgiFac) {
        IDXGIAdapter1* adp = nullptr;
        if (SUCCEEDED(dxgiFac->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter1), (void**)&adp)) && adp) {
            DXGI_ADAPTER_DESC1 ad{};
            if (SUCCEEDED(adp->GetDesc1(&ad))) {
                char nameUtf8[256] = {};
                WideCharToMultiByte(CP_UTF8, 0, ad.Description, -1, nameUtf8, sizeof(nameUtf8), nullptr, nullptr);
                logMsg("[RDNA-MLFG] Adapter: %s (Vendor=0x%04X Device=0x%04X VRAM=%llu MB)\n",
                    nameUtf8, ad.VendorId, ad.DeviceId, (unsigned long long)(ad.DedicatedVideoMemory / (1024ULL * 1024ULL)));
            }
            adp->Release();
        }
        dxgiFac->Release();
    }
}

static ID3D12Device* findDeviceInChain(ffxApiHeader* head) {
    for (auto* p = head; p != nullptr; p = p->pNext) {
        if (p->type == 0x00000002ULL) { // FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12
            return ((ffxCreateBackendDX12Desc*)p)->device;
        }
    }
    return nullptr;
}

static ID3D12GraphicsCommandList* findCmdListInDispatch(const ffxApiHeader* head) {
    for (const auto* p = head; p != nullptr; p = p->pNext) {
        if (p->type == 0x00020003ULL) { // FFX_API_DISPATCH_DESC_TYPE_FRAMEGENERATION -> commandList is right after header (offset 16)
            return *(ID3D12GraphicsCommandList* const*)((const uint8_t*)p + 16);
        }
        if (p->type == 0x00020004ULL || p->type == 0x0002000CULL) { // PREPARE / PREPARE_V2 -> frameID(8)+flags(4)+pad(4) -> commandList at offset 32
            return *(ID3D12GraphicsCommandList* const*)((const uint8_t*)p + 32);
        }
    }
    return nullptr;
}

static const ffxApiHeader* findFrameGenCreateDesc(const ffxApiHeader* head) {
    for (const auto* p = head; p != nullptr; p = p->pNext) {
        if (p->type == 0x00020001ULL) return p; // FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION
    }
    return nullptr;
}

struct FfxOverrideVersionDesc { ffxApiHeader header; uint64_t versionId; };
static const FfxOverrideVersionDesc* findOverrideVersion(const ffxApiHeader* head) {
    for (const auto* p = head; p != nullptr; p = p->pNext) {
        if (p->type == 5ULL) return (const FfxOverrideVersionDesc*)p; // FFX_API_DESC_TYPE_OVERRIDE_VERSION
    }
    return nullptr;
}

static void logDescChain(const char* apiName, const ffxApiHeader* head) {
    std::string s;
    int n = 0;
    for (const auto* p = head; p != nullptr && n < 16; p = p->pNext, ++n) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%s0x%08llX", n ? "->" : "", (unsigned long long)p->type);
        s += buf;
    }
    logMsg("[RDNA-MLFG] %s desc=[%s]\n", apiName, s.c_str());
}

static ffxReturnCode_t callOrigCreateContextUpgrade(ffxContext* context, ffxApiHeader* desc, const void* memCb) {
    ffxReturnCode_t rc = g_origCreateContext(context, desc, memCb);
    if (rc != 4 || !desc) return rc; // 4 = FFX_API_RETURN_NO_PROVIDER

    // Game may have pinned an older FSR FG versionId (e.g. FSR 4.0.1 / 3.1.4 / 3.1.5) via FFX_API_DESC_TYPE_OVERRIDE_VERSION (5).
    // Temporarily unlink the override node and retry with FSR 4.0.2 default provider, then restore the caller's linked list intact!
    ffxApiHeader* prev = nullptr;
    ffxApiHeader* cur  = desc;
    while (cur && cur->type != 5ULL) {
        prev = cur;
        cur  = cur->pNext;
    }
    if (!cur) return rc;
    uint64_t oldVer = ((const FfxOverrideVersionDesc*)cur)->versionId;
    if (oldVer == 0xF600000000C01006ULL) return rc; // respect explicit 3.1.6

    ffxApiHeader* retryHead = desc;
    if (prev) prev->pNext = cur->pNext;
    else      retryHead   = cur->pNext;

    if (retryHead) {
        logMsg("[RDNA-MLFG] Legacy versionId=0x%016llX returned NO_PROVIDER -> auto-upgrading to FSR 4.0.2 MLFG!\n",
            (unsigned long long)oldVer);
        rc = g_origCreateContext(context, retryHead, memCb);
    }

    if (prev) prev->pNext = cur;
    return rc;
}

extern "C" {

ffxReturnCode_t ffxCreateContext(ffxContext* context, ffxApiHeader* desc, const void* memCb) {
    // Lazy Zero-Touch fast-path: forward pure Upscaler/non-FG contexts directly to untouched amd_fidelityfx_dx12.dll
    // WITHOUT initializing fsr402_core.dll or shader packs (0 MB overhead on Upscaler-only games like Split Fiction!)
    if (g_zeroTouchMode && !isFgOrSwapChainChain(desc)) {
        return g_hostCreateContext ? g_hostCreateContext(context, desc, memCb) : 1;
    }

    ensureLoaded();

    // Monolithic single-DLL mode (amd_fidelityfx_dx12.dll): route non-FG effects (e.g. Upscaler 0x0001xxxx) to game's original DLL!
    if (g_monolithicMode && !isFgOrSwapChainChain(desc)) {
        if (!g_hostCreateContext) return 1;
        ffxReturnCode_t rc = g_hostCreateContext(context, desc, memCb);
        logMsg("[RDNA-MLFG] ffxCreateContext (Monolithic Host passthrough) rc=%u ctx=%p\n",
            rc, context ? *context : nullptr);
        return rc;
    }

    if (!g_origCreateContext) return 1;
    if (!g_isFsr402Core) {
        ffxReturnCode_t rc = g_origCreateContext(context, desc, memCb);
        if (rc == 0 && g_monolithicMode && context && *context) registerFgContext(*context);
        return rc;
    }

    logDescChain("ffxCreateContext", desc);

    ID3D12Device* dev = findDeviceInChain(desc);
    const ffxApiHeader* fgDesc = findFrameGenCreateDesc(desc);
    if (!dev || !fgDesc) {
        uint32_t scRc = 0;
        if (mfg::tryHandleSwapChainCreate(context, desc, memCb,
                (uint32_t(*)(void*, void*, const void*))callOrigCreateContextUpgrade, scRc)) {
            if (scRc == 0 && g_monolithicMode && context && *context) registerFgContext(*context);
            logMsg("[RDNA-MLFG] ffxCreateContext (SwapChain MFG hook) rc=%u ctx=%p\n",
                scRc, context ? *context : nullptr);
            return scRc;
        }
        ffxReturnCode_t rc = callOrigCreateContextUpgrade(context, desc, memCb);
        if (rc == 0 && g_monolithicMode && context && *context) registerFgContext(*context);
        logMsg("[RDNA-MLFG] ffxCreateContext (passthrough, dev=%p) rc=%u ctx=%p\n",
            dev, rc, context ? *context : nullptr);
        return rc;
    }

    // ffxCreateContextDescFrameGeneration layout: header(16) + flags(4) + displaySize{w(4),h(4)} + maxRenderSize{w(4),h(4)}
    const uint32_t dispW    = *(const uint32_t*)((const uint8_t*)fgDesc + 20);
    const uint32_t dispH    = *(const uint32_t*)((const uint8_t*)fgDesc + 24);
    const uint32_t maxRendW = *(const uint32_t*)((const uint8_t*)fgDesc + 28);
    const uint32_t maxRendH = *(const uint32_t*)((const uint8_t*)fgDesc + 32);
    mfg::onTeleFgCreate(dispW, dispH, maxRendW, maxRendH);
    const FfxOverrideVersionDesc* ovDesc = findOverrideVersion(desc);
    const uint64_t reqVer = ovDesc ? ovDesc->versionId : 0ULL;
    const bool isExplicit316 = (reqVer == 0xF600000000C01006ULL);

    if (isExplicit316) {
        // Explicit FSR 3.1.6 request needs zero MLFG shader hooks
        ffxReturnCode_t rc = g_origCreateContext(context, desc, memCb);
        if (rc == 0 && g_monolithicMode && context && *context) registerFgContext(*context);
        logMsg("[RDNA-MLFG] ffxCreateContext (explicit FSR 3.1.6 passthrough, %ux%u) rc=%u ctx=%p\n",
            dispW, dispH, rc, context ? *context : nullptr);
        return rc;
    }

    std::lock_guard<std::mutex> lk(g_hookMtx);
    logAdapterIdentityOnce(dev);
    // Log D3D12 HighestShaderModel for diagnostics (MLFG 4.0.2 requires SM 6.6 = 0x66)
    {
        D3D12_FEATURE_DATA_SHADER_MODEL smData = { (D3D_SHADER_MODEL)0x68 };
        HRESULT hrSm = dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &smData, sizeof(smData));
        if (FAILED(hrSm)) {
            smData.HighestShaderModel = (D3D_SHADER_MODEL)0x66;
            hrSm = dev->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &smData, sizeof(smData));
        }
        logMsg("[RDNA-MLFG] Device ShaderModel probe: hr=0x%08lX HighestSM=0x%X display=%ux%u\n",
            hrSm, (unsigned)smData.HighestShaderModel, dispW, dispH);
    }
    g_gpuPath = detectGpuPath(dev);

    // 4K+ (>3840x2160) Safe Fallback Guard: only needed on RDNA 3/2 (mlfi_8k FP8 runs natively on RDNA 4!).
    if (g_gpuPath != GpuPath::RDNA4_NATIVE && (dispW > 3840u || dispH > 2160u) && !g_cfgAllowAbove4K) {
        if (reqVer == 0ULL) {
            logMsg("[RDNA-MLFG] Resolution %ux%u exceeds 4K (3840x2160); auto-falling back to FSR 3.1.6 for stability\n", dispW, dispH);
            ffxApiHeader* tail = desc;
            while (tail->pNext) tail = tail->pNext;
            FfxOverrideVersionDesc fbOv = { { 5ULL, nullptr }, 0xF600000000C01006ULL };
            tail->pNext = &fbOv.header;
            ffxReturnCode_t rc = g_origCreateContext(context, desc, memCb);
            tail->pNext = nullptr;
            if (rc == 0 && g_monolithicMode && context && *context) registerFgContext(*context);
            logMsg("[RDNA-MLFG] >4K FSR 3.1.6 auto-fallback rc=%u ctx=%p\n", rc, context ? *context : nullptr);
            return rc;
        }
        logMsg("[RDNA-MLFG] Resolution %ux%u exceeds 4K (3840x2160); declining explicit MLFG 4.0.2 (rc=4 NO_PROVIDER -> fallback to FSR 3.1.6)\n", dispW, dispH);
        return 4; // FFX_API_RETURN_NO_PROVIDER
    }

    g_rdna2Int8Active = 0;
    if (g_gpuPath == GpuPath::RDNA2_SWM) {
        // Sync live-selected profile & scale from overlay so resolution changes / context recreates preserve live hot-swaps!
        g_cfgRdna2Int8   = std::clamp(mfg::getDesiredRdna2Profile(), 0, 3);
        const int liveSc = mfg::getDesiredNeuralScale();
        if (liveSc == 0 || liveSc == 50 || liveSc == 75) g_cfgNeuralScale = liveSc;
        if (g_cfgRdna2Int8 >= 1 && g_cfgRdna2Int8 <= 3) {
            if (loadR2Int8ShaderPack(g_cfgRdna2Int8)) {
                g_rdna2Int8Active = g_cfgRdna2Int8;
                const char* modeDesc = (g_rdna2Int8Active == 3) ? "FAST (Scaled Neural + Hybrid INT8)" :
                                       (g_rdna2Int8Active == 2) ? "BALANCED (Hybrid INT8)" : "QUALITY (Dynamic INT8)";
                logMsg("[RDNA-MLFG] RDNA 2 DP4A INT8 profile %s ACTIVE (RDNA2Int8=%d)\n",
                    modeDesc, g_rdna2Int8Active);
            } else {
                logMsg("[RDNA-MLFG] WARNING: RDNA2Int8=%d requested but '%s' not found; falling back to lossless FP16 'rdna2_shaders.bin'. Re-run setup_shaders.bat to build INT8 shaders.\n",
                    g_cfgRdna2Int8, g_cfgRdna2Int8 >= 2 ? "rdna2_int8_static_shaders.bin" : "rdna2_int8_shaders.bin");
            }
        }
        if (g_rdna2Int8Active == 0 && !loadR2ShaderPack()) {
            logMsg("[RDNA-MLFG] ERROR: RDNA 2 GPU detected but local 'rdna2_shaders.bin' not found; declining MLFG 4.0.2 (fallback to FSR 3.1.6)\n");
            return 4; // FFX_API_RETURN_NO_PROVIDER -> graceful fallback to FSR 3.1.6!
        }
    } else if (g_gpuPath == GpuPath::RDNA3_FP16) {
        if (!loadR3IslandPack()) {
            logMsg("[RDNA-MLFG] ERROR: RDNA 3 GPU detected but local 'rdna3_island.bin' not found; declining MLFG 4.0.2 (fallback to FSR 3.1.6)\n");
            return 4; // FFX_API_RETURN_NO_PROVIDER -> graceful fallback to FSR 3.1.6!
        }
        enableAmdExtIntrinsics(dev);
    } else {
        enableAmdExtIntrinsics(dev);
        logMsg("[RDNA-MLFG] RDNA 4 NATIVE mode: zero shader emulation, zero buffer expansion -> pure MFG (DFG/2x-6x, 4K & >4K/8K) layer active!\n");
    }

    g_lastScratchRes = nullptr;
    g_lastInitDefRes = nullptr;
    g_lastInitUpRes  = nullptr;
    g_replacedPsoCount = 0;

    // Configure Neural Resolution Scaling (prebuilds 75% & 50% CB slots on BOTH RDNA 3 & RDNA 2 for live zero-restart hot-swap!)
    g_neuralScaleActive = false;
    g_neuralScalePct    = 100;
    int wantScalePct = 100;
    if (g_gpuPath == GpuPath::RDNA3_FP16) {
        const int liveSc = mfg::getDesiredNeuralScale();
        if (liveSc == 50 || liveSc == 75 || liveSc == 100) g_cfgNeuralScale = liveSc;
    }
    if (g_gpuPath == GpuPath::RDNA2_SWM && g_rdna2Int8Active == 3) {
        wantScalePct = (g_cfgNeuralScale == 50 || g_cfgNeuralScale == 75) ? g_cfgNeuralScale : ((dispW >= 3200u) ? 50 : 75);
    } else if (g_gpuPath != GpuPath::RDNA4_NATIVE && (g_cfgNeuralScale == 50 || g_cfgNeuralScale == 75)) {
        wantScalePct = g_cfgNeuralScale;
    }

    mfg::beginCreateContextPsos();
    const bool prebuildScaleSlots = (g_gpuPath == GpuPath::RDNA2_SWM || g_gpuPath == GpuPath::RDNA3_FP16);
    if (mfg::configureNeuralScale(dev, dispW, dispH, wantScalePct, prebuildScaleSlots)) {
        g_neuralScaleActive = true;
        g_neuralScalePct    = wantScalePct;
    }
    if (g_gpuPath == GpuPath::RDNA2_SWM) {
        const int initSet = (g_rdna2Int8Active == 0) ? 0 : ((g_rdna2Int8Active == 1) ? 1 : 2);
        mfg::beginRdna2HotSwap(initSet);
    }

    const bool needEmulationHooks = (g_gpuPath != GpuPath::RDNA4_NATIVE);

    // Temporarily hook ID3D12Device vtable slot 11 (PSO) always (for pass190 cloning on RDNA4 & replacements on RDNA3/2),
    // and slots 18 (SRV), 19 (UAV), 27 (CommittedResource) ONLY when FP8->FP16 buffer expansion is needed (RDNA3/2)!
    void** vt = *(void***)dev;
    DWORD oldP = 0;
    BOOL vpOk = VirtualProtect(vt, 32 * sizeof(void*), PAGE_READWRITE, &oldP);
    auto savedPSO = (decltype(g_origCreateComputePSO))vt[11];
    auto savedSRV = (decltype(g_origCreateSRV))vt[18];
    auto savedUAV = (decltype(g_origCreateUAV))vt[19];
    auto savedRes = (decltype(g_origCreateCommittedResource))vt[27];
    if (vpOk) {
        g_origCreateComputePSO        = savedPSO;
        g_origCreateSRV               = savedSRV;
        g_origCreateUAV               = savedUAV;
        g_origCreateCommittedResource = savedRes;
        InterlockedExchangePointer(&vt[11], (void*)hook_CreateComputePSO);
        if (needEmulationHooks) {
            InterlockedExchangePointer(&vt[18], (void*)hook_CreateSRV);
            InterlockedExchangePointer(&vt[19], (void*)hook_CreateUAV);
            InterlockedExchangePointer(&vt[27], (void*)hook_CreateCommittedResource);
        }
    } else {
        logMsg("[RDNA-MLFG] WARNING: VirtualProtect(device vtable) failed err=%lu\n", GetLastError());
    }

    g_inCreateContext = true;
    ffxReturnCode_t rc = callOrigCreateContextUpgrade(context, desc, memCb);
    g_inCreateContext = false;
    mfg::commitCreateContextPsos((rc == 0 && context) ? *context : nullptr);
    if (rc == 0 && g_monolithicMode && context && *context) registerFgContext(*context);

    // Restore THIS device's exact original vtable entries immediately!
    if (vpOk) {
        InterlockedExchangePointer(&vt[11], (void*)savedPSO);
        if (needEmulationHooks) {
            InterlockedExchangePointer(&vt[18], (void*)savedSRV);
            InterlockedExchangePointer(&vt[19], (void*)savedUAV);
            InterlockedExchangePointer(&vt[27], (void*)savedRes);
        }
        VirtualProtect(vt, 32 * sizeof(void*), oldP, &oldP);
    }

    char pathLabelBuf[64] = {};
    if (g_gpuPath == GpuPath::RDNA4_NATIVE) {
        snprintf(pathLabelBuf, sizeof(pathLabelBuf), "RDNA4 NATIVE [FP8]");
    } else if (g_gpuPath == GpuPath::RDNA3_FP16) {
        if (g_neuralScaleActive && g_neuralScalePct == 75)      snprintf(pathLabelBuf, sizeof(pathLabelBuf), "RDNA3 BALANCED [FP16-SCALE75]");
        else if (g_neuralScaleActive && g_neuralScalePct == 50) snprintf(pathLabelBuf, sizeof(pathLabelBuf), "RDNA3 FAST [FP16-SCALE50]");
        else                                                    snprintf(pathLabelBuf, sizeof(pathLabelBuf), "RDNA3 NATIVE [FP16]");
    } else if (g_rdna2Int8Active == 3 && g_neuralScaleActive) {
        snprintf(pathLabelBuf, sizeof(pathLabelBuf), "RDNA2 FAST [INT8-SCALE%d]", g_neuralScalePct);
    } else if (g_rdna2Int8Active >= 2) {
        snprintf(pathLabelBuf, sizeof(pathLabelBuf), "RDNA2 BALANCED [INT8-HYBRID]");
    } else if (g_rdna2Int8Active == 1) {
        snprintf(pathLabelBuf, sizeof(pathLabelBuf), "RDNA2 QUALITY [INT8-DYN]");
    } else {
        snprintf(pathLabelBuf, sizeof(pathLabelBuf), "RDNA2 NATIVE [SW-WMMA]");
    }
    const char* pathLabel = pathLabelBuf;
    if (rc == 0) mfg::setTeleBackendPath(pathLabel, g_backendFallbackReason.c_str());
    mfg::onTeleDeviceBound(dev);
    logMsg("[RDNA-MLFG] ffxCreateContext rc=%u ctx=%p path=%s replacedPSOs=%d initDef=%p initUp=%p\n",
        rc, context ? *context : nullptr, pathLabel,
        g_replacedPsoCount, g_lastInitDefRes, g_lastInitUpRes);

    // Pre-unpack 262,016 B of FP8 E4M3FN weights -> 524,032 B of IEEE FP16 at offset 10,657,152 in upload buffer!
    // If RDNA2Int8=1 (QUALITY), 2 (BALANCED), or 3 (FAST) is active, also quantize all INT8 DP4A weight+scale tensors into [INT8_ARENA_BASE..).
    if (rc == 0 && context && *context && g_lastInitUpRes && g_lastInitDefRes) {
        uint8_t* ptr = nullptr;
        HRESULT hr = g_lastInitUpRes->Map(0, nullptr, (void**)&ptr);
        if (SUCCEEDED(hr) && ptr) {
            std::vector<uint8_t> fp8Sys(INIT_FP8_LEN);
            rdna2_int8::copyFromWriteCombined(fp8Sys.data(), ptr + INIT_FP8_START, INIT_FP8_LEN);
            uint16_t* dstFp16 = (uint16_t*)(ptr + ORIG_INIT_SIZE);
            for (uint64_t i = 0; i < INIT_FP8_LEN; i++) {
                dstFp16[i] = g_fp8Lut[fp8Sys[i]];
            }
            // Zero any trailing padding bytes in FP16 tail (and INT8 arena if starting in NATIVE on RDNA 2)
            const uint64_t zeroStart = ORIG_INIT_SIZE + INIT_FP8_LEN * 2ULL;
            const uint64_t allocInit = activeInitSize();
            if (allocInit > zeroStart) {
                memset(ptr + zeroStart, 0, (size_t)(allocInit - zeroStart));
            }
            if (g_rdna2Int8Active > 0) {
                const bool isStatic = (g_rdna2Int8Active >= 2);
                LARGE_INTEGER q0{}, q1{};
                QueryPerformanceCounter(&q0);
                rdna2_int8::quantizeAllWeights(ptr, isStatic);
                QueryPerformanceCounter(&q1);
                double qMs = (g_qpcFreq.QuadPart > 0) ? (1000.0 * double(q1.QuadPart - q0.QuadPart) / double(g_qpcFreq.QuadPart)) : 0.0;
                uint32_t totSz = rdna2_int8::getTotalInitSize(isStatic);
                logMsg("[RDNA-MLFG] Quantized RDNA2 INT8-%s weight+scale arena at +%u..%u (%u B) in %.2f ms\n",
                    isStatic ? "HYBRID" : "DYN", rdna2_int8::INT8_ARENA_BASE, totSz,
                    totSz - rdna2_int8::INT8_ARENA_BASE, qMs);
            }
            g_lastInitUpRes->Unmap(0, nullptr);
            logMsg("[RDNA-MLFG] Unpacked %llu FP8 E4M3FN weights -> %llu B FP16 at InitializerBuffer+%llu\n",
                (unsigned long long)INIT_FP8_LEN, (unsigned long long)(INIT_FP8_LEN * 2), (unsigned long long)ORIG_INIT_SIZE);
        } else {
            logMsg("[RDNA-MLFG] ERROR: Failed to Map InitializerBuffer upload staging hr=0x%08lX\n", hr);
        }
        if (g_gpuPath == GpuPath::RDNA2_SWM) {
            const int initUpSet = (g_rdna2Int8Active == 1) ? 1 : ((g_rdna2Int8Active >= 2) ? 2 : 0);
            mfg::attachRdna2HotSwapBuffers(*context, g_lastInitDefRes, g_lastInitUpRes, initUpSet);
        }
        ContextState cs;
        cs.initDef = g_lastInitDefRes;
        cs.initUp  = g_lastInitUpRes;
        cs.fp16TailUploaded = false;
        cs.dispatchTries = 0;
        g_contexts[*context] = cs;
        g_pendingTailUploads.fetch_add(1, std::memory_order_release);
    }

    return rc;
}

ffxReturnCode_t ffxDestroyContext(ffxContext* context, const void* memCb) {
    if (g_zeroTouchMode && (!context || !*context || !unregisterFgContext(*context))) {
        return g_hostDestroyContext ? g_hostDestroyContext(context, memCb) : 1;
    }
    ensureLoaded();
    if (g_monolithicMode && !g_zeroTouchMode && (!context || !*context || !unregisterFgContext(*context))) {
        if (!g_hostDestroyContext) return 1;
        return g_hostDestroyContext(context, memCb);
    }
    if (!g_origDestroyContext) return 1;
    if (!g_isFsr402Core) return g_origDestroyContext(context, memCb);
    if (g_cfgEnablePacingStats) {
        flushPacingReport("destroy", true);
        std::lock_guard<std::mutex> plk(g_pacingMtx);
        g_pacingDtMs.clear();
        g_lastFgQpc.QuadPart = 0;
    }
    if (g_cfgTargetBaseFps > 0) {
        g_pacerNextQpc.QuadPart = 0;
    }
    {
        std::lock_guard<std::mutex> lk(g_hookMtx);
        if (context && *context) {
            auto it = g_contexts.find(*context);
            if (it != g_contexts.end()) {
                if (!it->second.fp16TailUploaded) {
                    int prev = g_pendingTailUploads.fetch_sub(1, std::memory_order_acq_rel);
                    if (prev <= 0) g_pendingTailUploads.store(0, std::memory_order_release);
                }
                g_contexts.erase(it);
            }
        }
    }
    ffxContext destroyingCtx = context ? *context : nullptr;
    mfg::beginDestroyContext(destroyingCtx);
    ffxReturnCode_t rc = g_origDestroyContext(context, memCb);
    mfg::finishDestroyContext(destroyingCtx);
    return rc;
}

static std::atomic<int> g_queryLogCount{0};
static std::atomic<int> g_cfgLogCount{0};

ffxReturnCode_t ffxConfigure(ffxContext* context, const ffxApiHeader* desc) {
    if (g_zeroTouchMode) {
        if (desc && desc->type == 7ULL) { // FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG
            uint64_t effId = *(const uint64_t*)((const uint8_t*)desc + 16);
            if (effId == 0ULL) {
                ffxReturnCode_t r1 = g_hostConfigure ? g_hostConfigure(context, desc) : 0;
                if (g_origConfigure && g_origDll != g_hostDll) g_origConfigure(context, desc);
                return r1;
            }
            if (!isFgOrSwapChainType(effId)) {
                return g_hostConfigure ? g_hostConfigure(context, desc) : 1;
            }
        } else if (!isFgOrSwapChainChain(desc) && !isFgContext(context)) {
            return g_hostConfigure ? g_hostConfigure(context, desc) : 1;
        }
    }
    ensureLoaded();
    if (g_monolithicMode && !g_zeroTouchMode) {
        if (desc && desc->type == 7ULL) { // FFX_API_CONFIGURE_DESC_TYPE_GLOBALDEBUG
            uint64_t effId = *(const uint64_t*)((const uint8_t*)desc + 16);
            if (effId == 0ULL) {
                ffxReturnCode_t r1 = g_hostConfigure ? g_hostConfigure(context, desc) : 0;
                if (g_origConfigure && g_origDll != g_hostDll) g_origConfigure(context, desc);
                return r1;
            }
            if (!isFgOrSwapChainType(effId)) {
                return g_hostConfigure ? g_hostConfigure(context, desc) : 1;
            }
        } else if (!isFgOrSwapChainChain(desc) && !isFgContext(context)) {
            return g_hostConfigure ? g_hostConfigure(context, desc) : 1;
        }
    }
    if (!g_origConfigure) return 1;
    if (!g_isFsr402Core) return g_origConfigure(context, desc);
    const int forceSync = g_cfgForceSync ? 1 : 0;
    const ffxApiHeader* fgCfgNode = nullptr;
    for (const ffxApiHeader* c = desc; c; c = c->pNext) {
        if (c->type == 0x00020002ULL) { fgCfgNode = c; break; }
    }
    if (fgCfgNode) {
        const uint8_t* raw = (const uint8_t*)fgCfgNode;
        bool fgEn = raw[56] != 0;
        bool asyncW = raw[57] != 0;
        void* pCb = *(void* const*)(raw + 24);
        void* hudRes = *(void* const*)(raw + 64);
        bool onlyGen = raw[116] != 0;
        uint32_t origFlags = *(const uint32_t*)(raw + 112);
        mfg::maybeTickHudlessSelfHeal(false);
        bool modAsync   = (forceSync == 1 && asyncW);
        bool modFlags   = (g_cfgDebugPacingLines && ((origFlags & 0x10u) == 0));
        bool modHudless = (hudRes != nullptr) &&
                          (g_cfgDisableHudless == 1 || (g_cfgDisableHudless == 0 && mfg::shouldAutoDisableHudless()));
        mfg::onConfigureFg(fgEn, pCb != nullptr);
        mfg::onTeleFgConfigure(asyncW && !modAsync, hudRes != nullptr && !modHudless, hudRes != nullptr);
        int cIdx = g_cfgLogCount.fetch_add(1, std::memory_order_relaxed);
        if (cIdx < 8) {
            logMsg("[RDNA-MLFG] ffxConfigure FG: enabled=%d allowAsync=%d flags=0x%X presentCb=%p hudless=%p onlyGen=%d forceSync=%d disableHudless=%d\n",
                fgEn ? 1 : 0, asyncW ? 1 : 0, origFlags, pCb, hudRes, onlyGen ? 1 : 0, forceSync, modHudless ? 1 : 0);
            if (cIdx == 0 && fgEn && hudRes) {
                auto* hr = (ID3D12Resource*)hudRes;
                D3D12_RESOURCE_DESC rd = hr->GetDesc();
                const uint32_t* ffx = (const uint32_t*)(raw + 72);
                logMsg("[RDNA-MLFG] HUDLess Meta: d3d=%llux%u fmt=%d flags=0x%X | ffxType=%u ffxFmt=%u ffxDim=%ux%u ffxUsage=0x%X ffxState=0x%X\n",
                    (unsigned long long)rd.Width, rd.Height, (int)rd.Format, (unsigned)rd.Flags,
                    ffx[0], ffx[1], ffx[2], ffx[3], ffx[7], ffx[8]);
            }
        }
        if (modAsync || modFlags || modHudless) {
            // Never const_cast caller descriptor (may reside in PAGE_READONLY memory or be shared across threads)
            // FfxConfigureDescFrameGeneration is 144 bytes (header 16 + fields up to frameID at +136..144)
            alignas(16) uint8_t cfgCopy[144];
            memcpy(cfgCopy, raw, sizeof(cfgCopy));
            if (modAsync) cfgCopy[57] = 0;
            if (modFlags) *(uint32_t*)(cfgCopy + 112) = (origFlags | 0x10u);
            if (modHudless) memset(cfgCopy + 64, 0, 48);
            if (fgCfgNode == desc) {
                return g_origConfigure(context, (const ffxApiHeader*)cfgCopy);
            }
            // If fgCfgNode is chained after a prefix node, clone prefix safely using known header sizes
            alignas(16) uint8_t headCopy[128] = {};
            if (desc->pNext == fgCfgNode) {
                size_t copySz = sizeof(ffxApiHeader);
                if (desc->type == 0x00000002ULL)      copySz = 24; // ffxOverrideVersion
                else if (desc->type == 0x00000007ULL) copySz = 32; // ffxConfigureDescGlobalDebug
                else if (desc->type == 0x0002000BULL) copySz = 32; // FfxConfigureDescFrameGenerationKeyValue
                memcpy(headCopy, desc, copySz);
                ((ffxApiHeader*)headCopy)->pNext = (ffxApiHeader*)cfgCopy;
                return g_origConfigure(context, (const ffxApiHeader*)headCopy);
            }
            return g_origConfigure(context, (const ffxApiHeader*)cfgCopy);
        }
    } else if (g_cfgLogCount.fetch_add(1, std::memory_order_relaxed) < 8) {
        logDescChain("ffxConfigure", desc);
    }
    return g_origConfigure(context, desc);
}

ffxReturnCode_t ffxQuery(ffxContext* context, ffxApiHeader* desc) {
    if (g_zeroTouchMode) {
        bool routeToFg = false;
        if (desc && desc->type == 0x00000004ULL) { // ffxQueryDescGetVersions
            uint64_t createType = *(const uint64_t*)((const uint8_t*)desc + 16);
            routeToFg = isFgOrSwapChainType(createType) || (desc->pNext && isFgOrSwapChainChain(desc->pNext));
        } else if (desc && desc->type == 0x00000006ULL) { // ffxQueryGetProviderVersion
            routeToFg = isFgContext(context) || (desc->pNext && isFgOrSwapChainChain(desc->pNext));
        } else {
            routeToFg = isFgOrSwapChainChain(desc) || isFgContext(context);
        }
        if (!routeToFg) {
            return g_hostQuery ? g_hostQuery(context, desc) : 1;
        }
    }
    ensureLoaded();
    if (g_monolithicMode && !g_zeroTouchMode) {
        bool routeToFg = false;
        if (desc && desc->type == 0x00000004ULL) { // ffxQueryDescGetVersions
            uint64_t createType = *(const uint64_t*)((const uint8_t*)desc + 16);
            routeToFg = isFgOrSwapChainType(createType) || (desc->pNext && isFgOrSwapChainChain(desc->pNext));
        } else if (desc && desc->type == 0x00000006ULL) { // ffxQueryGetProviderVersion
            routeToFg = isFgContext(context) || (desc->pNext && isFgOrSwapChainChain(desc->pNext));
        } else {
            routeToFg = isFgOrSwapChainChain(desc) || isFgContext(context);
        }
        if (!routeToFg) {
            return g_hostQuery ? g_hostQuery(context, desc) : 1;
        }
    }
    if (!g_origQuery) return 1;
    ffxReturnCode_t rc = g_origQuery(context, desc);
    if (g_queryLogCount.fetch_add(1, std::memory_order_relaxed) < 12) {
        logDescChain("ffxQuery", desc);
        if (desc && desc->type == 0x00000004ULL && rc == 0) {
            // ffxQueryDescGetVersions: +16 createDescType, +24 device, +32 outputCount*, +40 versionIds*, +48 versionNames*
            uint64_t createType = *(const uint64_t*)((const uint8_t*)desc + 16);
            void* qDev = *(void* const*)((const uint8_t*)desc + 24);
            uint64_t* pCount = *(uint64_t* const*)((const uint8_t*)desc + 32);
            const uint64_t* pIds = *(const uint64_t* const*)((const uint8_t*)desc + 40);
            uint64_t cnt = pCount ? *pCount : 0;
            logMsg("[RDNA-MLFG] ffxQuery GetVersions: createType=0x%llX dev=%p rc=%u count=%llu\n",
                (unsigned long long)createType, qDev, rc, (unsigned long long)cnt);
            if (pIds && cnt > 0 && cnt <= 8) {
                for (uint64_t i = 0; i < cnt; ++i) {
                    logMsg("[RDNA-MLFG]   version[%llu] = 0x%016llX\n", (unsigned long long)i, (unsigned long long)pIds[i]);
                }
            }
        } else {
            logMsg("[RDNA-MLFG] ffxQuery rc=%u\n", rc);
        }
    }
    return rc;
}

ffxReturnCode_t ffxDispatch(ffxContext* context, const ffxApiHeader* desc) {
    // Fast lock-free routing for Monolithic mode non-FG dispatches (e.g. Upscaler 0x0001xxxx)
    if (g_monolithicMode && desc && !isFgOrSwapChainChain(desc) && !isFgContext(context)) {
        if (g_hostDispatch) return g_hostDispatch(context, desc);
        ensureLoaded();
        return g_hostDispatch ? g_hostDispatch(context, desc) : 1;
    }
    if (g_origDispatch && !g_isFsr402Core) return g_origDispatch(context, desc);
    // Capture live renderSize & FOV from PREPARE / PREPARE_V2 (0x00020004 / 0x0002000C) for universal graphics telemetry
    if (desc && (desc->type == 0x00020004ULL || desc->type == 0x0002000CULL)) {
        const uint8_t* pr = (const uint8_t*)desc;
        uint32_t rW = *(const uint32_t*)(pr + 40);
        uint32_t rH = *(const uint32_t*)(pr + 44);
        float fovRad = *(const float*)(pr + 80);
        mfg::onTelePrepDispatch(rW, rH, fovRad);
    }
    // Lock-free hot path once InitializerBuffer FP16 tail is uploaded (zero mutex at 2x!)
    if (g_origDispatch && g_pendingTailUploads.load(std::memory_order_acquire) == 0) {
        if (desc && desc->type == 0x00020003ULL) {
            if (g_cfgTargetBaseFps > 0) pacingWaitTargetFps();
            if (g_cfgEnablePacingStats) recordFgPacingSample();
            return mfg::dispatchFrameGenMfg(context, desc, (uint32_t(*)(void*, const void*))g_origDispatch);
        }
        return g_origDispatch(context, desc);
    }
    ensureLoaded();
    if (g_monolithicMode && !isFgOrSwapChainChain(desc) && !isFgContext(context)) {
        return g_hostDispatch ? g_hostDispatch(context, desc) : 1;
    }
    if (!g_origDispatch) return 1;
    if (!g_isFsr402Core) return g_origDispatch(context, desc);

    // Slow path (first frame only): check if this context still needs InitializerBuffer CopyBufferRegion expanded
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Resource* initDef = nullptr;
    ID3D12Resource* initUp  = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_hookMtx);
        if (context && *context) {
            auto it = g_contexts.find(*context);
            if (it != g_contexts.end() && !it->second.fp16TailUploaded) {
                cl = findCmdListInDispatch(desc);
                if (cl) {
                    initDef = it->second.initDef;
                    initUp  = it->second.initUp;
                }
            }
        }
    }

    if (cl && initDef && initUp) {
        std::lock_guard<std::mutex> lk(g_hookMtx);
        void** clvt = *(void***)cl;
        if (clvt) {
            DWORD oldP = 0;
            BOOL vpOk = VirtualProtect(clvt, 32 * sizeof(void*), PAGE_READWRITE, &oldP);
            auto savedCopy = (decltype(g_origCopyBufferRegion))clvt[15];
            if (vpOk) {
                g_origCopyBufferRegion = savedCopy;
                g_activeCopyDst = initDef;
                g_activeCopySrc = initUp;
                g_didExpandCopy = false;
                g_activeCopyCl.store(cl, std::memory_order_release);
                InterlockedExchangePointer(&clvt[15], (void*)hook_CopyBufferRegion);
            }

            ffxReturnCode_t rc = (desc && desc->type == 0x00020003ULL && g_neuralScaleActive)
                ? mfg::dispatchFrameGenMfg(context, desc, (uint32_t(*)(void*, const void*))g_origDispatch)
                : g_origDispatch(context, desc);
            if (rc == 0 && desc && desc->type == 0x00020003ULL && !g_neuralScaleActive) {
                mfg::onSlowPathFgDispatched();
            }

            if (vpOk) {
                g_activeCopyCl.store(nullptr, std::memory_order_release);
                InterlockedExchangePointer(&clvt[15], (void*)savedCopy);
                VirtualProtect(clvt, 32 * sizeof(void*), oldP, &oldP);
            }

            if (context && *context) {
                auto it = g_contexts.find(*context);
                if (it != g_contexts.end() && !it->second.fp16TailUploaded) {
                    const bool isFgDisp = (desc && desc->type == 0x00020003ULL);
                    if (g_didExpandCopy || isFgDisp) it->second.dispatchTries++;
                    if (g_didExpandCopy || it->second.dispatchTries >= 16) {
                        it->second.fp16TailUploaded = true;
                        mfg::markHotSwapWeightsReady(*context);
                        int prev = g_pendingTailUploads.fetch_sub(1, std::memory_order_acq_rel);
                        if (prev <= 0) g_pendingTailUploads.store(0, std::memory_order_release);
                        if (!g_didExpandCopy) {
                            logMsg("[RDNA-MLFG] WARNING: CopyBufferRegion not observed after 16 FG dispatches; disabling hook for zero-overhead pacing\n");
                        }
                    }
                }
            }
            return rc;
        }
    }

    if (desc && desc->type == 0x00020003ULL) {
        if (g_cfgTargetBaseFps > 0) pacingWaitTargetFps();
        if (g_cfgEnablePacingStats) recordFgPacingSample();
        return mfg::dispatchFrameGenMfg(context, desc, (uint32_t(*)(void*, const void*))g_origDispatch);
    }
    return g_origDispatch(context, desc);
}

} // extern "C"

BOOL WINAPI DllMain(HINSTANCE hinst, DWORD reason, LPVOID lpReserved) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_selfMod = hinst;
        DisableThreadLibraryCalls(hinst);
        if (zero_touch::detectSelfProxyKind(hinst) != zero_touch::PROXY_NONE) {
            g_monolithicMode = true;
            g_zeroTouchMode  = true;
            zero_touch::FfxHookTable hooks{};
            hooks.fnCreateContext  = (void*)&ffxCreateContext;
            hooks.fnDestroyContext = (void*)&ffxDestroyContext;
            hooks.fnConfigure      = (void*)&ffxConfigure;
            hooks.fnQuery          = (void*)&ffxQuery;
            hooks.fnDispatch       = (void*)&ffxDispatch;
            hooks.onHostDiscovered = &onZeroTouchHostDiscovered;
            zero_touch::install(hinst, hooks);
        }
    } else if (reason == DLL_PROCESS_DETACH) {
        // When lpReserved != nullptr, the process is terminating: worker threads are already killed
        // by the OS and CRT/winmm/mutexes may be locked or torn down — never acquire locks or call winmm!
        if (lpReserved == nullptr) {
            if (g_zeroTouchMode) zero_touch::uninstall();
            mfg::OverlayInputBlocker::instance().detachAll();
            mfg::flushPendingIniSave(true);
            mfg::flushSessionBenchmark("dll-detach");
            if (g_cfgEnablePacingStats) flushPacingReport("detach", true);
            shutdownWinmmHighResTimer();
            if (g_log) { fclose(g_log); g_log = nullptr; }
            if (g_logLocal) { fclose(g_logLocal); g_logLocal = nullptr; }
        }
    }
    return TRUE;
}
