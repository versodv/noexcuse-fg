// Copyright (c) 2026 versodv. All Rights Reserved.
// Licensed under the Source-Available (All Rights Reserved) license in LICENSE.
#pragma once
// Comprehensive Zero-Dependency DX12 Telemetry, Graphics Profile & Multi-Mode Benchmark Engine
// Captures across ANY DX12 game (both FG=OFF and FG=ON 2x..6x/DFG):
//   1. Hardware System & Driver Profile (GPU, UMD + Adrenalin version, CPU, RAM, Windows Build)
//   2. Real-Time DX12 Hardware GPU Timestamps (ID3D12QueryHeap) -> exact MLFG + pass190 GPU ms!
//   3. Real-Time VRAM Usage / Budget / Shared Spillover (IDXGIAdapter3::QueryVideoMemoryInfo)
//   4. Universal Graphics Settings Profile (Display/Render Res, Upscaler Ratio, DRS min/max,
//      HDR10 PQ / scRGB / SDR + Max Nits, VSync, Tearing, Fullscreen, Async, HUDLess, Anti-Lag 2,
//      plus safe read-only game config parsing for Cyberpunk 2077, Unreal Engine 4/5, Crimson Desert)
//   5. PresentMon-Grade Per-Mode Session Summary (FG=OFF, 2X..6X, DFG: Avg/1%Low/0.1%Low/P99/Jitter,
//      MLFG GPU ms, GPU%, Est GPU ms, CPU ms, Peak VRAM, Bottleneck) + [F7] Live Benchmark CSV/Report!

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <mutex>
#include <atomic>
#include <string>
#include <vector>
#include <deque>
#include <algorithm>

namespace mfg {

using TeleLogFn = void (*)(const char* fmt, ...);

// Mode bucket indices for per-mode benchmark comparison table
enum BenchBucket : int {
    BUCKET_FG_OFF = 0,
    BUCKET_2X     = 1,
    BUCKET_3X     = 2,
    BUCKET_4X     = 3,
    BUCKET_5X     = 4,
    BUCKET_6X     = 5,
    BUCKET_DFG    = 6,
    BUCKET_COUNT  = 7
};

static constexpr int SCALE_COUNT = 3; // 0=100%, 1=75%, 2=50%

static inline int scaleIdxFromBackend(const char* pathStr) {
    if (!pathStr || !pathStr[0]) return 0;
    if (strstr(pathStr, "SCALE75") || strstr(pathStr, "75%")) return 1;
    if (strstr(pathStr, "SCALE50") || strstr(pathStr, "50%")) return 2;
    return 0;
}

static inline int scalePctVal(int scaleIdx) {
    if (scaleIdx == 1) return 75;
    if (scaleIdx == 2) return 50;
    return 100;
}

static inline const char* bucketName(int b) {
    switch (b) {
        case BUCKET_FG_OFF: return "FG=OFF";
        case BUCKET_2X:     return "MLFG 2X";
        case BUCKET_3X:     return "MLFG 3X";
        case BUCKET_4X:     return "MLFG 4X";
        case BUCKET_5X:     return "MLFG 5X";
        case BUCKET_6X:     return "MLFG 6X";
        case BUCKET_DFG:    return "DFG AUTO";
        default:            return "UNKNOWN";
    }
}

static inline const char* bucketScaleName(int b, int scaleIdx, char (&tmp)[24]) {
    if (b == BUCKET_FG_OFF) return "FG=OFF";
    const char* tag = (b == BUCKET_DFG) ? "DFG"
                    : (b == BUCKET_2X ? "2X" : (b == BUCKET_3X ? "3X" : (b == BUCKET_4X ? "4X" : (b == BUCKET_5X ? "5X" : (b == BUCKET_6X ? "6X" : "UNK")))));
    snprintf(tmp, sizeof(tmp), "%-3s %3d%%", tag, scalePctVal(scaleIdx));
    return tmp;
}

struct ModeStats {
    static constexpr size_t MAX_SAMPLES = 36000; // ~5-10 minutes @ 60-120 base FPS without unbounded RAM
    std::vector<float> baseDtMs;
    std::vector<float> outDtMs;
    double sumBaseDtMs    = 0.0;
    double sumOutDtMs     = 0.0;
    double sumOutJitterMs = 0.0;
    uint64_t totalBaseFrames = 0;
    uint64_t totalOutFrames  = 0;
    uint64_t jitterSamples   = 0;
    float    prevOutDtMs     = 0.0f;

    double   sumCpuMs     = 0.0;
    uint64_t cpuSamples   = 0;
    double   sumGpuUtil   = 0.0;
    uint64_t gpuSamples   = 0;
    double   sumMlfgGpuMs = 0.0;
    double   maxMlfgGpuMs = 0.0;
    uint64_t mlfgSamples  = 0;
    double   sumVrrWaitMs = 0.0;
    uint64_t vrrSamples   = 0;
    uint32_t peakVramMB   = 0;
    uint32_t peakSharedMB = 0;

    void clear() {
        baseDtMs.clear();
        outDtMs.clear();
        sumBaseDtMs = sumOutDtMs = sumOutJitterMs = 0.0;
        totalBaseFrames = totalOutFrames = jitterSamples = 0;
        prevOutDtMs = 0.0f;
        sumCpuMs = sumGpuUtil = sumMlfgGpuMs = maxMlfgGpuMs = sumVrrWaitMs = 0.0;
        cpuSamples = gpuSamples = mlfgSamples = vrrSamples = 0;
        peakVramMB = peakSharedMB = 0;
    }

    void addBase(float dtMs, float cpuMs, float gpuUtilPct, float mlfgGpuMs, float vrrWaitMs, uint32_t vramMB, uint32_t sharedMB) {
        if (!std::isfinite(dtMs) || dtMs <= 0.25f || dtMs >= 2000.0f) return;
        if (baseDtMs.capacity() == 0) baseDtMs.reserve(4096);
        totalBaseFrames++;
        sumBaseDtMs += dtMs;
        if (baseDtMs.size() < MAX_SAMPLES) {
            baseDtMs.push_back(dtMs);
        } else {
            // Deterministic stride replacement keeps representative distribution over long sessions
            baseDtMs[(size_t)((totalBaseFrames - 1u) % MAX_SAMPLES)] = dtMs;
        }
        if (std::isfinite(cpuMs) && cpuMs > 0.05f && cpuMs < 200.0f) { sumCpuMs += cpuMs; cpuSamples++; }
        if (std::isfinite(gpuUtilPct) && gpuUtilPct > 0.5f && gpuUtilPct <= 100.5f) { sumGpuUtil += gpuUtilPct; gpuSamples++; }
        if (std::isfinite(mlfgGpuMs) && mlfgGpuMs > 0.02f && mlfgGpuMs < 50.0f) {
            sumMlfgGpuMs += mlfgGpuMs;
            if (mlfgGpuMs > maxMlfgGpuMs) maxMlfgGpuMs = mlfgGpuMs;
            mlfgSamples++;
        }
        if (std::isfinite(vrrWaitMs) && vrrWaitMs >= 0.0f && vrrWaitMs < 100.0f) { sumVrrWaitMs += vrrWaitMs; vrrSamples++; }
        if (vramMB > peakVramMB) peakVramMB = vramMB;
        if (sharedMB > peakSharedMB) peakSharedMB = sharedMB;
    }

    void addOut(float outMs) {
        if (!std::isfinite(outMs) || outMs <= 0.25f || outMs >= 2000.0f) {
            prevOutDtMs = 0.0f;
            return;
        }
        if (outDtMs.capacity() == 0) outDtMs.reserve(16384);
        totalOutFrames++;
        sumOutDtMs += outMs;
        if (prevOutDtMs > 0.25f) {
            sumOutJitterMs += fabsf(outMs - prevOutDtMs);
            jitterSamples++;
        }
        prevOutDtMs = outMs;
        if (outDtMs.size() < MAX_SAMPLES * 4) {
            outDtMs.push_back(outMs);
        } else {
            outDtMs[(size_t)((totalOutFrames - 1u) % (MAX_SAMPLES * 4))] = outMs;
        }
    }
};

struct CsvBenchRow {
    double   elapsedMs;
    int      bucket;
    int      mult;
    int      scalePct;
    float    baseDtMs;
    float    outDtMs;
    float    cpuMs;
    float    gpuEstMs;
    float    mlfgGpuMs;
    float    gpuUtilPct;
    uint32_t vramUsedMB;
    uint32_t vramBudgetMB;
    uint32_t renderW;
    uint32_t renderH;
    uint32_t displayW;
    uint32_t displayH;
};

struct RecentBaseSample {
    uint64_t tickMs;
    int      bucket;
    int      mult;
    float    baseDtMs;
    float    cpuMs;
    float    mlfgGpuMs;
    float    gpuUtilPct;
    uint32_t vramUsedMB;
};

struct RecentOutSample {
    uint64_t tickMs;
    float    outDtMs;
    float    jitterMs;
};

struct GraphicsProfile {
    // System info
    std::string versionStr = "1.5.5.7";
    std::string exeName;
    std::string exePath;
    std::string gameDir;
    std::string localDir;
    std::string cpuName;
    uint32_t    cpuThreads = 0;
    uint32_t    ramTotalMB = 0;
    std::string osVersion;

    // GPU & Driver info
    std::string gpuName;
    uint32_t    gpuVendorId = 0;
    uint32_t    gpuDeviceId = 0;
    uint32_t    gpuVramTotalMB = 0;
    std::string umdDriverVer;
    std::string adrenalinVer;
    std::string backendPath = "UNKNOWN";
    std::string fallbackReason = "none";

    // Display & Render info (updated dynamically from DX12 + FFX API)
    uint32_t    displayW = 0, displayH = 0;
    uint32_t    renderW = 0, renderH = 0;
    uint32_t    minRenderW = 0, maxRenderW = 0;
    uint32_t    minRenderH = 0, maxRenderH = 0;
    DXGI_FORMAT backBufferFmt = DXGI_FORMAT_UNKNOWN;
    uint32_t    transferFunc = 0; // 0=sRGB, 1=HDR10 PQ, 2=scRGB
    float       minLumNits = 0.0f;
    float       maxLumNits = 0.0f;
    float       fovDeg = 0.0f;
    int         monitorHz = 0;
    UINT        swapChainBufs = 0;
    UINT        swapChainFlags = 0;
    UINT        lastSyncInterval = 0;
    bool        fullscreen = false;
    bool        allowAsync = false;
    bool        hudlessAttached = false;
    bool        antiLag2Active = false;

    // Parsed game graphics settings summary (read-only from known game configs)
    std::string gameConfigSource;
    std::string gameConfigSummary;
};

// Hardware DX12 GPU Timestamp Ring for exact MLFG + pass190 GPU execution duration (zero CPU stall!)
// Supports BOTH D3D12_COMMAND_LIST_TYPE_DIRECT (Async=OFF) and D3D12_COMMAND_LIST_TYPE_COMPUTE (Async=ON, e.g. Cyberpunk 2077).
struct GpuTimestampProfiler {
    static constexpr UINT SLOTS = 16;
    static constexpr uint64_t HARVEST_LAG = 8ULL; // 8-frame lag guarantees Async Compute completion with zero CPU wait
    std::atomic<bool>  enabled{true};
    std::mutex         tsMtx;
    ID3D12Device*      dev = nullptr;
    ID3D12QueryHeap*   heap = nullptr;
    ID3D12Resource*    readback = nullptr;
    uint64_t*          mapped = nullptr;
    uint64_t           directFreqHz = 0;
    uint64_t           computeFreqHz = 0;
    bool               computeFreqProbed = false;
    uint64_t           seq = 0;
    uint32_t           lastSlot = 0;
    uint32_t           heapGen = 0;
    bool               slotArmed[SLOTS] = {};
    bool               slotIsCompute[SLOTS] = {};
    double             emaMlfgGpuMs = 0.0;
    std::atomic<float> liveMlfgGpuMs{0.0f};
    bool               initFailed = false;

    void release() {
        std::lock_guard<std::mutex> lk(tsMtx);
        releaseLocked();
    }

    void releaseLocked() {
        heapGen++;
        if (readback && mapped) {
            D3D12_RANGE zero = {0, 0};
            readback->Unmap(0, &zero);
            mapped = nullptr;
        }
        if (readback) { readback->Release(); readback = nullptr; }
        if (heap)     { heap->Release();     heap = nullptr; }
        dev = nullptr;
        directFreqHz = 0;
        computeFreqHz = 0;
        computeFreqProbed = false;
        seq = 0;
        emaMlfgGpuMs = 0.0;
        liveMlfgGpuMs.store(0.0f, std::memory_order_relaxed);
        memset(slotArmed, 0, sizeof(slotArmed));
        memset(slotIsCompute, 0, sizeof(slotIsCompute));
        initFailed = false;
    }

    uint64_t queryComputeFreqOnceLocked(ID3D12Device* d) {
        if (computeFreqProbed) return computeFreqHz;
        computeFreqProbed = true;
        if (!d) return 0;
        D3D12_COMMAND_QUEUE_DESC qd = {};
        qd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        qd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
        qd.Flags = D3D12_COMMAND_QUEUE_FLAG_NONE;
        qd.NodeMask = 0;
        ID3D12CommandQueue* tmpQ = nullptr;
        if (SUCCEEDED(d->CreateCommandQueue(&qd, IID_PPV_ARGS(&tmpQ))) && tmpQ) {
            UINT64 f = 0;
            if (SUCCEEDED(tmpQ->GetTimestampFrequency(&f)) && f >= 1000000ULL) {
                computeFreqHz = (uint64_t)f;
            }
            tmpQ->Release();
        }
        return computeFreqHz;
    }

    bool ensureInitLocked(ID3D12Device* d, ID3D12CommandQueue* freqQueue, bool isCompute) {
        if (!d || initFailed) return false;
        if (dev && dev != d) releaseLocked();
        if (freqQueue && directFreqHz == 0) {
            UINT64 f = 0;
            if (SUCCEEDED(freqQueue->GetTimestampFrequency(&f)) && f >= 1000000ULL) {
                directFreqHz = (uint64_t)f;
            }
        }
        if (isCompute && computeFreqHz == 0) {
            queryComputeFreqOnceLocked(d);
        }
        const uint64_t activeFreq = isCompute ? (computeFreqHz ? computeFreqHz : directFreqHz) : directFreqHz;
        if (heap && readback && mapped) return (activeFreq >= 1000000ULL);

        D3D12_QUERY_HEAP_DESC qhd = {};
        qhd.Type  = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qhd.Count = SLOTS * 2u;
        if (FAILED(d->CreateQueryHeap(&qhd, IID_PPV_ARGS(&heap)))) {
            initFailed = true;
            return false;
        }
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = (UINT64)SLOTS * 2ULL * sizeof(uint64_t);
        rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback)))) {
            releaseLocked();
            initFailed = true;
            return false;
        }
        D3D12_RANGE fullRange = {0, (SIZE_T)(SLOTS * 2u * sizeof(uint64_t))};
        if (FAILED(readback->Map(0, &fullRange, (void**)&mapped)) || !mapped) {
            releaseLocked();
            initFailed = true;
            return false;
        }
        // Never CPU-write (memset) into D3D12_HEAP_TYPE_READBACK (D3D12 spec violation); slotArmed[] guards uninitialized slots
        dev = d;
        return (activeFreq >= 1000000ULL);
    }

    // Begin GPU timestamp on `cl` right before AMD MLFG dispatch; returns packed (heapGen<<8)|slot or -1 if skipped
    int beginMlfg(ID3D12Device* d, ID3D12CommandQueue* freqQueue, ID3D12GraphicsCommandList* cl) {
        if (!enabled.load(std::memory_order_relaxed)) return -1;
        if (!cl) return -1;
        const D3D12_COMMAND_LIST_TYPE clType = cl->GetType();
        if (clType != D3D12_COMMAND_LIST_TYPE_DIRECT && clType != D3D12_COMMAND_LIST_TYPE_COMPUTE) return -1;
        const bool isCompute = (clType == D3D12_COMMAND_LIST_TYPE_COMPUTE);
        std::lock_guard<std::mutex> lk(tsMtx);
        if (!ensureInitLocked(d, freqQueue, isCompute)) return -1;

        // Harvest an 8-frames-old slot (guaranteed completed on BOTH Direct & Async Compute queues, ZERO wait!)
        if (seq >= HARVEST_LAG) {
            UINT oldSlot = (UINT)((seq - HARVEST_LAG) % SLOTS);
            const uint64_t oldFreq = slotIsCompute[oldSlot] ? (computeFreqHz ? computeFreqHz : directFreqHz) : directFreqHz;
            if (slotArmed[oldSlot] && mapped && oldFreq >= 1000000ULL) {
                uint64_t t0 = mapped[oldSlot * 2u + 0u];
                uint64_t t1 = mapped[oldSlot * 2u + 1u];
                if (t1 > t0) {
                    double ms = 1000.0 * double(t1 - t0) / double(oldFreq);
                    if (ms >= 0.05 && ms <= 45.0) {
                        if (emaMlfgGpuMs <= 0.01) emaMlfgGpuMs = ms;
                        else emaMlfgGpuMs = emaMlfgGpuMs * 0.85 + ms * 0.15;
                        liveMlfgGpuMs.store((float)emaMlfgGpuMs, std::memory_order_relaxed);
                    }
                }
                slotArmed[oldSlot] = false;
            }
        }

        UINT slot = (UINT)(seq % SLOTS);
        seq++;
        slotIsCompute[slot] = isCompute;
        cl->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, slot * 2u + 0u);
        lastSlot = slot;
        return (int)(((heapGen & 0xFFFFu) << 8) | (slot & 0xFFu));
    }

    void endMlfg(ID3D12GraphicsCommandList* cl, int token) {
        if (!enabled.load(std::memory_order_relaxed) || token < 0 || !cl) return;
        std::lock_guard<std::mutex> lk(tsMtx);
        if (!heap || !readback) return;
        if (((uint32_t)token >> 8) != (heapGen & 0xFFFFu)) return; // heap was released/recreated between beginMlfg and endMlfg
        UINT s = (UINT)(token & 0xFFu);
        if (s >= SLOTS) return;
        cl->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, s * 2u + 1u);
        cl->ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, s * 2u, 2u, readback, (UINT64)s * 2ULL * sizeof(uint64_t));
        slotArmed[s] = true;
    }
};

class TelemetryEngine {
public:
    std::mutex mtx;
    TeleLogFn  log = nullptr;
    GraphicsProfile prof{};
    GpuTimestampProfiler gpuTs{};

    std::atomic<bool> telemetryEnabled{true};

    // Real-time VRAM probe via IDXGIAdapter3
    IDXGIAdapter3* adapter3 = nullptr;
    std::atomic<uint64_t> lastVramPollTick{0};
    std::atomic<uint32_t> liveVramUsedMB{0};
    std::atomic<uint32_t> liveVramBudgetMB{0};
    std::atomic<uint32_t> liveSharedUsedMB{0};

    // Per-mode session accumulators (always active for FG=OFF and 2x..6x/DFG)
    ModeStats sessionBuckets[BUCKET_COUNT];
    uint64_t  fgOffFrameCounter = 0;
    bool      sessionReportFlushed = false;
    bool      sysProfileLogged = false;
    bool      gfxProfileLogged = false;
    uint64_t  lastGfxLogTick = 0;
    bool      headerMetadataLogged = false;

    // Live [F7] Manual Benchmark Recorder
    std::atomic<bool> benchRecording{false};
    int64_t  benchStartQpc = 0;
    int64_t  qpcFreq = 0;
    ModeStats manualScaleBuckets[SCALE_COUNT][BUCKET_COUNT];
    std::vector<CsvBenchRow> manualRows;
    std::atomic<int> activeScaleIdx{0}; // 0=100%, 1=75%, 2=50%

    // Rolling 10-30s frametime/jitter sample ring & async [COLLECT LOG] writer
    std::deque<RecentBaseSample> recentBase;
    std::deque<RecentOutSample>  recentOut;
    float    recentPrevOutDtMs = 0.0f;
    std::string iniPath;
    std::atomic<bool>     collectInFlight{false};
    std::atomic<int>      collectLogState{0}; // 0=idle, 1=saving, 2=saved, 3=failed
    std::atomic<uint32_t> collectLogSeq{0};
    char                  collectFolderName[32] = {};

    // Dedicated non-blocking Presenter Thread ring (NEVER nested with TelemetryEngine::mtx!)
    struct OutRingEntry {
        uint64_t tickMs;
        int      bucket;
        uint8_t  scaleIdx;
        float    outDtMs;
        bool     benchRec;
    };
    static constexpr uint32_t OUT_RING_CAP = 2048u; // power of 2 (~3.4s @ 600 FPS)
    std::mutex   outMtx;
    OutRingEntry outRing[OUT_RING_CAP]{};
    uint32_t     outRingHead = 0; // consumer index
    uint32_t     outRingTail = 0; // producer index
    int          lastDrainedOutBucket = -1;
    int          lastDrainedOutScale  = -1;

    // Lock-free fast-path caches for per-frame onPrepDispatch / maybeLogSessionHeader / async F7 export
    std::atomic<bool>     headerMetadataLoggedAtomic{false};
    std::atomic<bool>     gfxProfileLoggedAtomic{false};
    std::atomic<uint32_t> lastPrepW{0};
    std::atomic<uint32_t> lastPrepH{0};
    std::atomic<int>      lastPrepFovTenths{-1};
    std::atomic<bool>     benchExportInFlight{false};
    std::atomic<bool>     checkpointInFlight{false};
    uint64_t              lastCheckpointTick = 0;
    uint64_t              lastCheckpointFrames = 0;

    void init(
        TeleLogFn logFn, const std::string& dllDir, const std::string& localDir, const std::string& exePath,
        const char* version = "1.5.5.7", bool enableTele = true, bool enableGpuTs = true,
        const std::string& cfgIniPath = "")
    {
        telemetryEnabled.store(enableTele, std::memory_order_release);
        gpuTs.enabled.store(enableGpuTs, std::memory_order_release);

        std::lock_guard<std::mutex> lk(mtx);
        log = logFn;
        iniPath = cfgIniPath;
        if (version && version[0]) prof.versionStr = version;
        LARGE_INTEGER f{};
        QueryPerformanceFrequency(&f);
        qpcFreq = f.QuadPart;

        prof.gameDir  = dllDir;
        prof.localDir = localDir;
        prof.exePath  = exePath;
        size_t sl = exePath.find_last_of("\\/");
        prof.exeName = (sl != std::string::npos) ? exePath.substr(sl + 1) : exePath;

        if (enableTele) {
            querySystemInfo();
            parseKnownGameConfigs();
            logSystemProfileLocked();
        }
    }

    void setBackendPath(const char* pathStr, const char* fbReason = nullptr) {
        if (pathStr) {
            activeScaleIdx.store(scaleIdxFromBackend(pathStr), std::memory_order_release);
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (pathStr) prof.backendPath = pathStr;
            if (fbReason && fbReason[0]) prof.fallbackReason = fbReason;
            else if (pathStr && pathStr[0]) prof.fallbackReason = "none";
        }
        maybeLogSessionHeader();
    }

    void bindAdapterFromDevice(ID3D12Device* dev) {
        if (!dev) return;
        bool needQuery = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            needQuery = (adapter3 == nullptr);
        }
        if (!needQuery) return;

        LUID luid = dev->GetAdapterLuid();
        std::string gName, umdVer, adrVer;
        uint32_t vId = 0, dId = 0, vramTot = 0;
        IDXGIAdapter3* newAd3 = nullptr;

        IDXGIFactory4* fac = nullptr;
        if (SUCCEEDED(zero_touch::dynCreateDXGIFactory1(IID_PPV_ARGS(&fac))) && fac) {
            IDXGIAdapter1* ad1 = nullptr;
            if (SUCCEEDED(fac->EnumAdapterByLuid(luid, IID_PPV_ARGS(&ad1))) && ad1) {
                DXGI_ADAPTER_DESC1 desc{};
                if (SUCCEEDED(ad1->GetDesc1(&desc))) {
                    char nameBuf[256] = {};
                    WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, nameBuf, sizeof(nameBuf), nullptr, nullptr);
                    gName = nameBuf;
                    vId = desc.VendorId;
                    dId = desc.DeviceId;
                    vramTot = (uint32_t)(desc.DedicatedVideoMemory / (1024ULL * 1024ULL));
                }
                LARGE_INTEGER uVer{};
                if (SUCCEEDED(ad1->CheckInterfaceSupport(__uuidof(IDXGIDevice), &uVer))) {
                    uint16_t a = (uint16_t)((uVer.QuadPart >> 48) & 0xFFFF);
                    uint16_t b = (uint16_t)((uVer.QuadPart >> 32) & 0xFFFF);
                    uint16_t c = (uint16_t)((uVer.QuadPart >> 16) & 0xFFFF);
                    uint16_t d = (uint16_t)(uVer.QuadPart & 0xFFFF);
                    char vb[64];
                    snprintf(vb, sizeof(vb), "%u.%u.%u.%u", a, b, c, d);
                    umdVer = vb;
                }
                adrVer = queryAmdAdrenalinVersion();
                ad1->QueryInterface(IID_PPV_ARGS(&newAd3));
                ad1->Release();
            }
            fac->Release();
        }

        std::string bPathSnap;
        TeleLogFn logFn = nullptr;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (!adapter3 && newAd3) {
                adapter3 = newAd3;
                newAd3 = nullptr;
            }
            if (prof.gpuName.empty() && !gName.empty()) {
                prof.gpuName = gName;
                prof.gpuVendorId = vId;
                prof.gpuDeviceId = dId;
                prof.gpuVramTotalMB = vramTot;
                prof.umdDriverVer = umdVer;
                prof.adrenalinVer = adrVer;
            }
            bPathSnap = prof.backendPath;
            logFn = log;
        }
        if (newAd3) newAd3->Release();

        if (telemetryEnabled.load(std::memory_order_relaxed)) {
            pollVram(GetTickCount64(), true);
        }
        if (logFn && !gName.empty()) {
            std::string pathPart = (bPathSnap != "UNKNOWN" && !bPathSnap.empty())
                ? (std::string(" | Backend=") + bPathSnap) : std::string();
            logFn("[RDNA-MLFG] [SYS-GPU] %s (0x%04X:0x%04X, %u MB VRAM) | UMD=%s%s%s | VRAM=%u/%u MB\n",
                gName.c_str(), vId, dId, vramTot,
                umdVer.empty() ? "N/A" : umdVer.c_str(),
                adrVer.empty() ? "" : (std::string(" Adrenalin=") + adrVer).c_str(),
                pathPart.c_str(),
                liveVramUsedMB.load(), liveVramBudgetMB.load());
        }
        maybeLogSessionHeader();
    }

    void onFgCreate(uint32_t dispW, uint32_t dispH, uint32_t maxRendW, uint32_t maxRendH) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (dispW > 0 && dispH > 0) { prof.displayW = dispW; prof.displayH = dispH; }
            if (maxRendW > 0 && maxRendH > 0 && prof.renderW == 0) {
                prof.renderW = maxRendW; prof.renderH = maxRendH;
            }
        }
        maybeLogSessionHeader();
    }

    void onFgConfigure(bool allowAsync, bool hudless) {
        std::lock_guard<std::mutex> lk(mtx);
        prof.allowAsync = allowAsync;
        prof.hudlessAttached = hudless;
    }

    void onPrepDispatch(uint32_t rendW, uint32_t rendH, float fovRad) {
        if (rendW == 0 || rendH == 0) return;
        const int fovTenths = (fovRad > 0.1f && fovRad < 3.1f)
            ? (int)(fovRad * (1800.0f / 3.14159265f) + 0.5f) : -1;
        if (gfxProfileLoggedAtomic.load(std::memory_order_acquire) &&
            headerMetadataLoggedAtomic.load(std::memory_order_acquire) &&
            rendW == lastPrepW.load(std::memory_order_relaxed) &&
            rendH == lastPrepH.load(std::memory_order_relaxed) &&
            (fovTenths < 0 || fovTenths == lastPrepFovTenths.load(std::memory_order_relaxed))) {
            return;
        }
        bool logNow = false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            bool changed = (prof.renderW != rendW || prof.renderH != rendH);
            prof.renderW = rendW;
            prof.renderH = rendH;
            lastPrepW.store(rendW, std::memory_order_relaxed);
            lastPrepH.store(rendH, std::memory_order_relaxed);
            if (prof.minRenderW == 0 || rendW < prof.minRenderW) { prof.minRenderW = rendW; prof.minRenderH = rendH; }
            if (rendW > prof.maxRenderW) { prof.maxRenderW = rendW; prof.maxRenderH = rendH; }
            if (fovTenths >= 0) {
                prof.fovDeg = fovRad * (180.0f / 3.14159265f);
                lastPrepFovTenths.store(fovTenths, std::memory_order_relaxed);
            }
            if (telemetryEnabled.load(std::memory_order_relaxed) && (!gfxProfileLogged || (changed && prof.displayW > 0))) {
                const uint64_t nowTick = GetTickCount64();
                // Rate-limit dynamic resolution scaling (DRS) [GFX-LIVE] logs to <= 1 per 5 seconds to prevent disk I/O stutter
                if (!gfxProfileLogged || (nowTick >= lastGfxLogTick && (nowTick - lastGfxLogTick) >= 5000ULL)) {
                    gfxProfileLogged = true;
                    lastGfxLogTick = nowTick;
                    gfxProfileLoggedAtomic.store(true, std::memory_order_release);
                    logNow = true;
                }
            }
        }
        if (logNow) logGraphicsProfile();
        maybeLogSessionHeader();
    }

    void onFgDispatchMeta(uint32_t transferFunc, float minLum, float maxLum) {
        std::lock_guard<std::mutex> lk(mtx);
        prof.transferFunc = transferFunc;
        prof.minLumNits = (std::isfinite(minLum) && minLum >= 0.0f && minLum <= 100000.0f) ? minLum : 0.0f;
        prof.maxLumNits = (std::isfinite(maxLum) && maxLum >= 0.0f && maxLum <= 100000.0f) ? maxLum : 0.0f;
    }

    void onSwapChainInfo(uint32_t w, uint32_t h, DXGI_FORMAT fmt, UINT bufCount, UINT flags, int monHz, bool isFs) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (w > 0 && h > 0) { prof.displayW = w; prof.displayH = h; }
            if (fmt != DXGI_FORMAT_UNKNOWN) prof.backBufferFmt = fmt;
            if (bufCount > 0) prof.swapChainBufs = bufCount;
            prof.swapChainFlags = flags;
            if (monHz > 0) prof.monitorHz = monHz;
            prof.fullscreen = isFs;
        }
        maybeLogSessionHeader();
    }

    void onAntiLag2Detected() {
        std::lock_guard<std::mutex> lk(mtx);
        prof.antiLag2Active = true;
    }

    void pollVram(uint64_t nowTick, bool force = false) {
        if (!telemetryEnabled.load(std::memory_order_relaxed) && !force) return;
        uint64_t prev = lastVramPollTick.load(std::memory_order_relaxed);
        if (!force && (nowTick >= prev && (nowTick - prev) < 500ULL)) return;
        if (!force && !lastVramPollTick.compare_exchange_strong(prev, nowTick, std::memory_order_acq_rel)) return;
        if (force) lastVramPollTick.store(nowTick, std::memory_order_release);

        IDXGIAdapter3* ad3 = nullptr;
        {
            std::lock_guard<std::mutex> lk(mtx);
            ad3 = adapter3;
            if (ad3) ad3->AddRef();
        }
        if (!ad3) return;

        // Read DXGI VRAM statistics into local stack variables strictly OUTSIDE mtx!
        DXGI_QUERY_VIDEO_MEMORY_INFO localInfo{}, nonLocalInfo{};
        const bool gotLocal  = SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &localInfo));
        const bool gotShared = SUCCEEDED(ad3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonLocalInfo));
        ad3->Release();

        if (gotLocal) {
            liveVramUsedMB.store((uint32_t)(localInfo.CurrentUsage / (1024ULL * 1024ULL)), std::memory_order_relaxed);
            liveVramBudgetMB.store((uint32_t)(localInfo.Budget / (1024ULL * 1024ULL)), std::memory_order_relaxed);
        }
        if (gotShared) {
            liveSharedUsedMB.store((uint32_t)(nonLocalInfo.CurrentUsage / (1024ULL * 1024ULL)), std::memory_order_relaxed);
        }
    }

    // Drain Presenter output samples from outRing into buckets/recentOut.
    // MUST be called strictly OUTSIDE both mtx and outMtx (never nested locks!).
    void drainOutRing() {
        for (;;) {
            OutRingEntry batch[64];
            uint32_t cnt = 0;
            {
                std::lock_guard<std::mutex> olk(outMtx);
                while (cnt < 64u && outRingHead != outRingTail) {
                    batch[cnt++] = outRing[outRingHead];
                    outRingHead = (outRingHead + 1u) & (OUT_RING_CAP - 1u);
                }
            }
            if (cnt == 0u) break;

            std::lock_guard<std::mutex> lk(mtx);
            for (uint32_t i = 0; i < cnt; ++i) {
                const OutRingEntry& e = batch[i];
                const int sc = (e.scaleIdx < SCALE_COUNT) ? (int)e.scaleIdx : 0;
                if (e.bucket != lastDrainedOutBucket || sc != lastDrainedOutScale) {
                    sessionBuckets[e.bucket].prevOutDtMs = 0.0f;
                    manualScaleBuckets[sc][e.bucket].prevOutDtMs = 0.0f;
                    recentPrevOutDtMs = 0.0f;
                    lastDrainedOutBucket = e.bucket;
                    lastDrainedOutScale = sc;
                }
                sessionBuckets[e.bucket].addOut(e.outDtMs);
                if (e.benchRec) {
                    manualScaleBuckets[sc][e.bucket].addOut(e.outDtMs);
                }
                if (e.outDtMs > 0.25f && e.outDtMs < 2000.0f) {
                    float jit = (recentPrevOutDtMs > 0.25f) ? fabsf(e.outDtMs - recentPrevOutDtMs) : 0.0f;
                    recentPrevOutDtMs = e.outDtMs;
                    recentOut.push_back({ e.tickMs, e.outDtMs, jit });
                    while (recentOut.size() > 12000 || (!recentOut.empty() && e.tickMs >= recentOut.front().tickMs && (e.tickMs - recentOut.front().tickMs) > 30000ULL)) {
                        recentOut.pop_front();
                    }
                } else {
                    recentPrevOutDtMs = 0.0f;
                }
            }
        }
    }

    void recordBaseFrame(
        bool fgOn, int selectedMode, int activeMult,
        float baseDtMs, float cpuMs, float gpuUtilPct, float vrrWaitMs, UINT syncInterval)
    {
        if (!telemetryEnabled.load(std::memory_order_relaxed)) return;
        drainOutRing();
        const uint64_t nowTick = GetTickCount64();
        pollVram(nowTick, false);

        const int bucket = resolveBucket(fgOn, selectedMode, activeMult);
        const float mlfgMs = fgOn ? gpuTs.liveMlfgGpuMs.load(std::memory_order_relaxed) : 0.0f;
        const uint32_t vramMB   = liveVramUsedMB.load(std::memory_order_relaxed);
        const uint32_t budgetMB = liveVramBudgetMB.load(std::memory_order_relaxed);
        const uint32_t sharedMB = liveSharedUsedMB.load(std::memory_order_relaxed);

        bool emitFgOffLog = false;
        uint64_t offCnt = 0;
        {
            std::lock_guard<std::mutex> lk(mtx);
            prof.lastSyncInterval = syncInterval;
            sessionReportFlushed = false;
            sessionBuckets[bucket].addBase(baseDtMs, cpuMs, gpuUtilPct, mlfgMs, vrrWaitMs, vramMB, sharedMB);

            if (baseDtMs > 0.25f && baseDtMs < 500.0f) {
                recentBase.push_back({ nowTick, bucket, fgOn ? activeMult : 1, baseDtMs, cpuMs, mlfgMs, gpuUtilPct, vramMB });
                while (recentBase.size() > 3600 || (!recentBase.empty() && (nowTick - recentBase.front().tickMs) > 30000ULL)) {
                    recentBase.pop_front();
                }
            }

            if (benchRecording.load(std::memory_order_relaxed)) {
                const int sc = (bucket == BUCKET_FG_OFF) ? 0 : std::clamp(activeScaleIdx.load(std::memory_order_relaxed), 0, SCALE_COUNT - 1);
                manualScaleBuckets[sc][bucket].addBase(baseDtMs, cpuMs, gpuUtilPct, mlfgMs, vrrWaitMs, vramMB, sharedMB);
                if (manualRows.size() < 120000) {
                    LARGE_INTEGER nowQ{};
                    QueryPerformanceCounter(&nowQ);
                    double elMs = (qpcFreq > 0) ? (1000.0 * double(nowQ.QuadPart - benchStartQpc) / double(qpcFreq)) : 0.0;
                    float gpuEst = (gpuUtilPct > 1.0f) ? (baseDtMs * (gpuUtilPct * 0.01f)) : 0.0f;
                    manualRows.push_back({
                        elMs, bucket, fgOn ? activeMult : 1,
                        (bucket == BUCKET_FG_OFF) ? 100 : scalePctVal(sc),
                        baseDtMs, fgOn ? (baseDtMs / (float)std::max(1, activeMult)) : baseDtMs,
                        cpuMs, gpuEst, mlfgMs, gpuUtilPct, vramMB, budgetMB,
                        prof.renderW, prof.renderH, prof.displayW, prof.displayH
                    });
                }
            }

            if (!fgOn) {
                fgOffFrameCounter++;
                if (fgOffFrameCounter == 60 || (fgOffFrameCounter % 300) == 0) {
                    emitFgOffLog = true;
                    offCnt = fgOffFrameCounter;
                }
            }
        }

        if (emitFgOffLog && log) {
            float fps = (baseDtMs > 0.25f) ? (1000.0f / baseDtMs) : 0.0f;
            float gpuEstMs = (gpuUtilPct > 1.0f) ? (baseDtMs * gpuUtilPct * 0.01f) : 0.0f;
            log("[RDNA-MLFG] LIVE [FG=OFF]: frame#%llu | Base=%.1f FPS (%.2f ms) | CPU=%.1f ms | GPU=%.0f%% (~%.1f ms) | VRAM=%u/%u MB%s | Res=%ux%u->%ux%u\n",
                (unsigned long long)offCnt, fps, baseDtMs, cpuMs, gpuUtilPct, gpuEstMs, vramMB, budgetMB,
                (sharedMB > 128) ? " (+SHARED)" : "",
                prof.renderW ? prof.renderW : prof.displayW, prof.renderH ? prof.renderH : prof.displayH,
                prof.displayW, prof.displayH);
        }

        // Periodic async session report checkpoint (every 15s) so fast-exit games (e.g. TerminateProcess without
        // SwapChain destroy / DLL_PROCESS_DETACH, like Crimson Desert) always leave an up-to-date benchmark report!
        if (lastCheckpointTick == 0) {
            lastCheckpointTick = nowTick;
        } else if ((nowTick - lastCheckpointTick) >= 15000ULL) {
            maybeCheckpointSessionReport(nowTick);
        }
    }

    void recordOutputPresent(bool fgOn, int selectedMode, int activeMult, float outDtMs) {
        if (!telemetryEnabled.load(std::memory_order_relaxed)) return;
        const int bucket = resolveBucket(fgOn, selectedMode, activeMult);
        const uint8_t sc = (bucket == BUCKET_FG_OFF) ? 0u : (uint8_t)std::clamp(activeScaleIdx.load(std::memory_order_relaxed), 0, SCALE_COUNT - 1);
        const uint64_t nowTick = GetTickCount64();
        const bool rec = benchRecording.load(std::memory_order_relaxed);
        std::lock_guard<std::mutex> olk(outMtx);
        uint32_t nextTail = (outRingTail + 1u) & (OUT_RING_CAP - 1u);
        if (nextTail == outRingHead) {
            outRingHead = (outRingHead + 1u) & (OUT_RING_CAP - 1u); // overwrite oldest if consumer paused
        }
        outRing[outRingTail] = { nowTick, bucket, sc, outDtMs, rec };
        outRingTail = nextTail;
    }

    // Live [F7] benchmark toggle -> returns true if now recording, false if just stopped & exported!
    bool toggleManualBenchmark() {
        if (!telemetryEnabled.load(std::memory_order_relaxed)) return false;
        if (!benchRecording.load(std::memory_order_acquire)) {
            drainOutRing();
            std::lock_guard<std::mutex> lk(mtx);
            for (int s = 0; s < SCALE_COUNT; ++s) {
                for (int i = 0; i < BUCKET_COUNT; ++i) manualScaleBuckets[s][i].clear();
            }
            manualRows.clear();
            manualRows.reserve(16384);
            LARGE_INTEGER nowQ{};
            QueryPerformanceCounter(&nowQ);
            benchStartQpc = nowQ.QuadPart;
            benchRecording.store(true, std::memory_order_release);
            if (log) {
                log("[RDNA-MLFG] [BENCH] Live F7 benchmark recording STARTED! Switch modes freely (FG OFF / 2X-6X / DFG) and press [F7] again to save report + CSV.\n");
            }
            return true;
        } else {
            benchRecording.store(false, std::memory_order_release);
            drainOutRing();
            exportManualBenchmark();
            return false;
        }
    }

    double getBenchElapsedSec() const {
        if (!benchRecording.load(std::memory_order_relaxed) || qpcFreq <= 0) return 0.0;
        LARGE_INTEGER nowQ{};
        QueryPerformanceCounter(&nowQ);
        return double(nowQ.QuadPart - benchStartQpc) / double(qpcFreq);
    }

    void flushSessionReport(const char* reason) {
        if (!telemetryEnabled.load(std::memory_order_relaxed)) return;
        drainOutRing();
        std::lock_guard<std::mutex> lk(mtx);
        if (sessionReportFlushed) return;
        uint64_t totalF = 0;
        for (int i = 0; i < BUCKET_COUNT; ++i) totalF += sessionBuckets[i].totalBaseFrames;
        if (totalF < 10) return;
        sessionReportFlushed = true;

        std::string report = buildReportText(prof, "SESSION AUTO-BENCHMARK SUMMARY", reason, sessionBuckets);
        if (log) log("%s", report.c_str());

        writeTextFile(prof.gameDir + "rdna_mlfg_benchmark_report.txt", report);
        if (!prof.localDir.empty()) {
            writeTextFile(prof.localDir + "\\last_benchmark_report.txt", report);
        }
    }

    void maybeCheckpointSessionReport(uint64_t nowTick) {
        if (!telemetryEnabled.load(std::memory_order_relaxed)) return;
        bool expected = false;
        if (!checkpointInFlight.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;

        struct CheckpointPayload {
            TelemetryEngine* engine = nullptr;
            GraphicsProfile  prof{};
            ModeStats        buckets[BUCKET_COUNT];
        };
        CheckpointPayload* pl = nullptr;
        {
            std::lock_guard<std::mutex> lk(mtx);
            lastCheckpointTick = nowTick;
            if (sessionReportFlushed) {
                checkpointInFlight.store(false, std::memory_order_release);
                return;
            }
            uint64_t totalF = 0;
            for (int i = 0; i < BUCKET_COUNT; ++i) totalF += sessionBuckets[i].totalBaseFrames;
            if (totalF < 30 || (totalF - lastCheckpointFrames) < 30) {
                checkpointInFlight.store(false, std::memory_order_release);
                return;
            }
            lastCheckpointFrames = totalF;
            pl = new CheckpointPayload();
            pl->engine = this;
            pl->prof = prof;
            for (int i = 0; i < BUCKET_COUNT; ++i) pl->buckets[i] = sessionBuckets[i];
        }

        auto worker = [](LPVOID rawArg) -> DWORD {
            CheckpointPayload* p = (CheckpointPayload*)rawArg;
            if (p) {
                std::string report = buildReportText(p->prof, "SESSION AUTO-BENCHMARK SUMMARY", "live-checkpoint", p->buckets);
                writeTextFile(p->prof.gameDir + "rdna_mlfg_benchmark_report.txt", report);
                if (!p->prof.localDir.empty()) {
                    writeTextFile(p->prof.localDir + "\\last_benchmark_report.txt", report);
                }
                if (p->engine) p->engine->checkpointInFlight.store(false, std::memory_order_release);
                delete p;
            }
            return 0;
        };
        HMODULE pinnedMod = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                           (LPCWSTR)(void*)&bucketName, &pinnedMod);
        HANDLE hTh = CreateThread(nullptr, 0, worker, pl, 0, nullptr);
        if (hTh) {
            CloseHandle(hTh);
        } else {
            checkpointInFlight.store(false, std::memory_order_release);
            delete pl;
        }
    }

    // Snapshot last 10-30s of telemetry under mtx and write single .txt asynchronously on a background thread.
    // Ignores rapid duplicate requests while a write is already in flight.
    bool triggerCollectLogSnapshot(
        int selectedMode, int activeMult, bool fgActive,
        int vrrMode, int effHz, int manualHz, bool dfgAuto, int dfgTargetFps)
    {
        if (!telemetryEnabled.load(std::memory_order_relaxed)) return false;
        bool expected = false;
        if (!collectInFlight.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            return false;
        }

        drainOutRing();

        struct CollectPayload {
            TelemetryEngine* engine = nullptr;
            GraphicsProfile  prof{};
            std::string      outDir;
            std::string      iniFilePath;
            int              selectedMode = 2;
            int              activeMult = 2;
            bool             fgActive = false;
            int              vrrMode = 1;
            int              effHz = 144;
            int              manualHz = 144;
            bool             dfgAuto = true;
            int              dfgTargetFps = 180;
            uint64_t         snapTick = 0;
            std::vector<RecentBaseSample> baseSamples;
            std::vector<RecentOutSample>  outSamples;
        };

        CollectPayload* pl = new CollectPayload();
        pl->engine       = this;
        pl->selectedMode = selectedMode;
        pl->activeMult   = activeMult;
        pl->fgActive     = fgActive;
        pl->vrrMode      = vrrMode;
        pl->effHz        = effHz;
        pl->manualHz     = manualHz;
        pl->dfgAuto      = dfgAuto;
        pl->dfgTargetFps = dfgTargetFps;
        pl->snapTick     = GetTickCount64();

        {
            std::lock_guard<std::mutex> lk(mtx);
            pl->prof        = prof;
            pl->outDir      = prof.gameDir;
            pl->iniFilePath = iniPath;
            pl->baseSamples.assign(recentBase.begin(), recentBase.end());
            pl->outSamples.assign(recentOut.begin(), recentOut.end());
        }

        std::string folder = extractFolderBasename(pl->outDir);
        snprintf(collectFolderName, sizeof(collectFolderName), "%s", folder.c_str());
        collectLogState.store(1, std::memory_order_release);

        auto worker = [](LPVOID rawArg) -> DWORD {
            CollectPayload* p = (CollectPayload*)rawArg;
            if (!p || !p->engine) { delete p; return 1; }

            SYSTEMTIME st{};
            GetLocalTime(&st);
            char stamp[32], isoTime[32];
            snprintf(stamp, sizeof(stamp), "%04u%02u%02u_%02u%02u%02u",
                st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);
            snprintf(isoTime, sizeof(isoTime), "%04u-%02u-%02u %02u:%02u:%02u",
                st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);

            std::string fileName = std::string("mlfg_log_") + stamp + ".txt";
            std::string outPath  = p->outDir + fileName;

            std::string iniContent;
            if (!p->iniFilePath.empty()) {
                FILE* fp = fopen(p->iniFilePath.c_str(), "rb");
                if (fp) {
                    fseek(fp, 0, SEEK_END);
                    long sz = ftell(fp);
                    fseek(fp, 0, SEEK_SET);
                    if (sz > 0) {
                        size_t n = std::min<size_t>((size_t)sz, 65536u);
                        iniContent.resize(n, '\0');
                        size_t got = fread(&iniContent[0], 1, n, fp);
                        iniContent.resize(got);
                    }
                    fclose(fp);
                }
            }

            const char* modeLabel = (p->selectedMode == 0) ? "DFG"
                : (p->selectedMode == 2 ? "2X" : (p->selectedMode == 3 ? "3X" : (p->selectedMode == 4 ? "4X" : (p->selectedMode == 5 ? "5X" : "6X"))));
            const char* vrrLabel = (p->vrrMode == 2) ? "OFF (UNCAPPED MAX)"
                : (p->vrrMode == 0 ? "MANUAL" : "AUTO");
            const double vrrCeil = (p->vrrMode == 2) ? 0.0 : ((double)p->effHz * 0.965);
            const char* hdrStr = (p->prof.transferFunc == 1u) ? "HDR10-PQ" : (p->prof.transferFunc == 2u ? "scRGB-HDR" : "SDR");

            // Compute min / avg / max / 1% low on last 10-30s samples
            struct Summary1D {
                double mn = 0.0, avg = 0.0, mx = 0.0, p99 = 0.0, low1Fps = 0.0;
                size_t cnt = 0;
            };
            auto calcStats = [](std::vector<float>& vals, bool computeFps) -> Summary1D {
                Summary1D r{};
                r.cnt = vals.size();
                if (vals.empty()) return r;
                double sum = 0.0;
                float mn = vals[0], mx = vals[0];
                for (float v : vals) {
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                    sum += v;
                }
                std::sort(vals.begin(), vals.end());
                r.mn  = mn;
                r.avg = sum / (double)vals.size();
                r.mx  = mx;
                r.p99 = percentileSorted(vals, 0.99);
                if (computeFps && r.p99 > 0.01) r.low1Fps = 1000.0 / r.p99;
                return r;
            };

            std::vector<float> bVec, oVec, jVec;
            bVec.reserve(p->baseSamples.size());
            oVec.reserve(p->outSamples.size());
            jVec.reserve(p->outSamples.size());
            uint64_t minT = UINT64_MAX, maxT = 0;
            for (const auto& s : p->baseSamples) {
                bVec.push_back(s.baseDtMs);
                if (s.tickMs < minT) minT = s.tickMs;
                if (s.tickMs > maxT) maxT = s.tickMs;
            }
            for (const auto& s : p->outSamples) {
                oVec.push_back(s.outDtMs);
                jVec.push_back(s.jitterMs);
                if (s.tickMs < minT) minT = s.tickMs;
                if (s.tickMs > maxT) maxT = s.tickMs;
            }
            double winSec = (minT != UINT64_MAX && maxT >= minT) ? (double(maxT - minT) / 1000.0) : 0.0;

            Summary1D bStat = calcStats(bVec, true);
            Summary1D oStat = calcStats(oVec, true);
            Summary1D jStat = calcStats(jVec, false);

            char buf[512];
            std::string doc;
            doc.reserve(p->baseSamples.size() * 64 + p->outSamples.size() * 32 + 4096);
            doc += "================================================================================\n";
            doc += "  RDNA MLFG + MFG DIAGNOSTIC LOG SNAPSHOT ([F6] COLLECT LOG)\n";
            doc += "================================================================================\n";
            snprintf(buf, sizeof(buf), "  Version         : %s\n", p->prof.versionStr.c_str()); doc += buf;
            snprintf(buf, sizeof(buf), "  Timestamp       : %s\n", isoTime); doc += buf;
            snprintf(buf, sizeof(buf), "  Game Executable : %s\n", p->prof.exeName.empty() ? "Unknown" : p->prof.exeName.c_str()); doc += buf;
            snprintf(buf, sizeof(buf), "  GPU             : %s\n", p->prof.gpuName.empty() ? "Unknown" : p->prof.gpuName.c_str()); doc += buf;
            snprintf(buf, sizeof(buf), "  Vendor/DeviceID : 0x%04X:0x%04X (%u MB VRAM)\n",
                p->prof.gpuVendorId, p->prof.gpuDeviceId, p->prof.gpuVramTotalMB); doc += buf;
            snprintf(buf, sizeof(buf), "  Driver Version  : UMD=%s%s\n",
                p->prof.umdDriverVer.empty() ? "N/A" : p->prof.umdDriverVer.c_str(),
                p->prof.adrenalinVer.empty() ? "" : (std::string(" | Adrenalin=") + p->prof.adrenalinVer).c_str()); doc += buf;
            snprintf(buf, sizeof(buf), "  Selected Backend: %s\n", p->prof.backendPath.c_str()); doc += buf;
            snprintf(buf, sizeof(buf), "  Fallback Reason : %s\n", p->prof.fallbackReason.empty() ? "none" : p->prof.fallbackReason.c_str()); doc += buf;
            snprintf(buf, sizeof(buf), "  System          : %s (%uT) | RAM %.1f GB | %s\n",
                p->prof.cpuName.empty() ? "Unknown" : p->prof.cpuName.c_str(),
                p->prof.cpuThreads, (double)p->prof.ramTotalMB / 1024.0, p->prof.osVersion.c_str()); doc += buf;
            snprintf(buf, sizeof(buf), "  Active Mode     : %s (liveMult=%dx, fgActive=%s)\n",
                modeLabel, p->activeMult, p->fgActive ? "ON" : "OFF"); doc += buf;
            snprintf(buf, sizeof(buf), "  VRR / DFG Config: VRR=%s (eff=%dHz, man=%dHz, cap=%.1f FPS) | DfgAuto=%d DfgTarget=%d\n",
                vrrLabel, p->effHz, p->manualHz, vrrCeil, p->dfgAuto ? 1 : 0, p->dfgTargetFps); doc += buf;
            snprintf(buf, sizeof(buf), "  Resolution      : Render=%ux%u -> Display=%ux%u @ %dHz (%s, %s)\n",
                p->prof.renderW, p->prof.renderH, p->prof.displayW, p->prof.displayH, p->prof.monitorHz,
                formatName(p->prof.backBufferFmt), hdrStr); doc += buf;
            snprintf(buf, sizeof(buf), "  Pipeline Flags  : Async=%s | HUDLess=%s | Anti-Lag 2=%s\n",
                p->prof.allowAsync ? "ON" : "OFF", p->prof.hudlessAttached ? "YES" : "NO",
                p->prof.antiLag2Active ? "ACTIVE(0x0C)" : "OFF"); doc += buf;
            if (!p->prof.gameConfigSummary.empty()) {
                snprintf(buf, sizeof(buf), "  Game Settings   : [%s] %s\n",
                    p->prof.gameConfigSource.c_str(), p->prof.gameConfigSummary.c_str()); doc += buf;
            }
            doc += "\n--- ACTIVE INI SETTINGS (rdna3_mlfg.ini) -------------------------------------\n";
            doc += iniContent.empty() ? "(rdna3_mlfg.ini not found — using built-in defaults)\n" : iniContent;
            if (!doc.empty() && doc.back() != '\n') doc += "\n";

            doc += "\n--- LAST 10-30s FRAMETIME & JITTER SUMMARY -------------------------------------\n";
            snprintf(buf, sizeof(buf), "  Window Covered  : %.2f s (BaseSamples=%zu, OutSamples=%zu)\n",
                winSec, bStat.cnt, oStat.cnt); doc += buf;
            if (bStat.cnt > 0) {
                snprintf(buf, sizeof(buf), "  Base Frametime  : min=%.2f ms | avg=%.2f ms (%.1f FPS) | max=%.2f ms | 1%%Low=%.2f ms (%.1f FPS)\n",
                    bStat.mn, bStat.avg, (bStat.avg > 0.01 ? 1000.0 / bStat.avg : 0.0), bStat.mx, bStat.p99, bStat.low1Fps);
                doc += buf;
            } else {
                doc += "  Base Frametime  : no samples captured yet\n";
            }
            if (oStat.cnt > 0) {
                snprintf(buf, sizeof(buf), "  Out Frametime   : min=%.2f ms | avg=%.2f ms (%.1f FPS) | max=%.2f ms | 1%%Low=%.2f ms (%.1f FPS)\n",
                    oStat.mn, oStat.avg, (oStat.avg > 0.01 ? 1000.0 / oStat.avg : 0.0), oStat.mx, oStat.p99, oStat.low1Fps);
                doc += buf;
                snprintf(buf, sizeof(buf), "  Out Jitter      : min=%.2f ms | avg=%.2f ms | max=%.2f ms | 1%%Low(P99)=%.2f ms\n",
                    jStat.mn, jStat.avg, jStat.mx, jStat.p99);
                doc += buf;
            } else {
                doc += "  Out Frametime   : no samples captured yet\n";
            }

            doc += "\n--- RAW BASE SAMPLES (rel_ms,mode,mult,base_dt_ms,cpu_ms,mlfg_gpu_ms,gpu_pct,vram_mb) ---\n";
            const uint64_t tOrigin = (minT != UINT64_MAX) ? minT : p->snapTick;
            for (const auto& s : p->baseSamples) {
                snprintf(buf, sizeof(buf), "%llu,%s,%d,%.3f,%.2f,%.3f,%.1f,%u\n",
                    (unsigned long long)(s.tickMs >= tOrigin ? (s.tickMs - tOrigin) : 0ULL),
                    bucketName(s.bucket), s.mult, s.baseDtMs, s.cpuMs, s.mlfgGpuMs, s.gpuUtilPct, s.vramUsedMB);
                doc += buf;
            }

            doc += "\n--- RAW OUTPUT SAMPLES (rel_ms,out_dt_ms,jitter_ms) ---\n";
            for (const auto& s : p->outSamples) {
                snprintf(buf, sizeof(buf), "%llu,%.3f,%.3f\n",
                    (unsigned long long)(s.tickMs >= tOrigin ? (s.tickMs - tOrigin) : 0ULL),
                    s.outDtMs, s.jitterMs);
                doc += buf;
            }

            sanitizeUserPaths(doc);

            bool writeOk = false;
            if (!outPath.empty()) {
                FILE* f = fopen(outPath.c_str(), "wb");
                if (f) {
                    size_t wr = fwrite(doc.data(), 1, doc.size(), f);
                    int cr = fclose(f);
                    writeOk = (wr == doc.size() && cr == 0);
                }
            }

            TelemetryEngine* eng = p->engine;
            if (eng->log) {
                std::string safeName = fileName;
                eng->log("[RDNA-MLFG] [COLLECT-LOG] %s: %s (baseSamples=%zu, outSamples=%zu)\n",
                    writeOk ? "SAVED" : "FAILED", safeName.c_str(),
                    p->baseSamples.size(), p->outSamples.size());
            }
            eng->collectLogState.store(writeOk ? 2 : 3, std::memory_order_release);
            eng->collectLogSeq.fetch_add(1, std::memory_order_release);
            eng->collectInFlight.store(false, std::memory_order_release);
            delete p;
            return 0;
        };

        HMODULE pinnedMod = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                           (LPCWSTR)(void*)&bucketName, &pinnedMod);
        HANDLE hTh = CreateThread(nullptr, 0, worker, pl, 0, nullptr);
        if (!hTh) {
            collectLogState.store(3, std::memory_order_release);
            collectLogSeq.fetch_add(1, std::memory_order_release);
            collectInFlight.store(false, std::memory_order_release);
            delete pl;
            return false;
        }
        CloseHandle(hTh);
        return true;
    }

    void releaseGpu(bool releaseTs = true) {
        if (releaseTs) gpuTs.release();
        IDXGIAdapter3* toRel = nullptr;
        {
            std::lock_guard<std::mutex> lk(mtx);
            toRel = adapter3;
            adapter3 = nullptr;
        }
        if (toRel) toRel->Release();
    }

private:
    static int resolveBucket(bool fgOn, int selectedMode, int activeMult) {
        if (!fgOn) return BUCKET_FG_OFF;
        if (selectedMode == 0) return BUCKET_DFG;
        if (activeMult >= 2 && activeMult <= 6) return (activeMult - 1); // 2->1, 3->2, 4->3, 5->4, 6->5
        return BUCKET_2X;
    }

    static const char* formatName(DXGI_FORMAT fmt) {
        switch (fmt) {
            case DXGI_FORMAT_R8G8B8A8_UNORM:       return "RGBA8_UNORM (SDR)";
            case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:  return "RGBA8_SRGB (SDR)";
            case DXGI_FORMAT_B8G8R8A8_UNORM:       return "BGRA8_UNORM (SDR)";
            case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:  return "BGRA8_SRGB (SDR)";
            case DXGI_FORMAT_R10G10B10A2_UNORM:    return "RGB10A2_UNORM (HDR10 PQ)";
            case DXGI_FORMAT_R16G16B16A16_FLOAT:   return "RGBA16F (scRGB HDR)";
            default:                               return "DXGI_FMT_OTHER";
        }
    }

    static std::string describeUpscaleRatio(uint32_t rW, uint32_t rH, uint32_t dW, uint32_t dH) {
        if (rW == 0 || rH == 0 || dW == 0 || dH == 0) return "Unknown";
        double ratio = (double)dW / (double)rW;
        double pct   = 100.0 * (double)rW / (double)dW;
        const char* label = "Custom";
        if (ratio <= 1.02)                   label = "Native";
        else if (ratio >= 1.22 && ratio <= 1.38) label = "Ultra Quality";
        else if (ratio >= 1.44 && ratio <= 1.56) label = "Quality";
        else if (ratio >= 1.64 && ratio <= 1.78) label = "Balanced";
        else if (ratio >= 1.92 && ratio <= 2.10) label = "Performance";
        else if (ratio >= 2.75)              label = "Ultra Performance";
        char buf[96];
        snprintf(buf, sizeof(buf), "%s (%.2fx / %.0f%%)", label, ratio, pct);
        return buf;
    }

    static double percentileSorted(const std::vector<float>& sorted, double p) {
        if (sorted.empty()) return 0.0;
        double idx = p * (double)(sorted.size() - 1);
        size_t lo = (size_t)idx;
        size_t hi = std::min(lo + 1, sorted.size() - 1);
        double frac = idx - (double)lo;
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    }

    static void replaceCaseInsensitive(std::string& s, const std::string& pat, const std::string& rep) {
        if (pat.empty() || s.size() < pat.size()) return;
        std::string sLow = s, pLow = pat;
        for (char& c : sLow) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        for (char& c : pLow) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        size_t pos = 0;
        std::string out;
        out.reserve(s.size());
        while (pos < s.size()) {
            size_t hit = sLow.find(pLow, pos);
            if (hit == std::string::npos) {
                out.append(s, pos, s.size() - pos);
                break;
            }
            out.append(s, pos, hit - pos);
            out.append(rep);
            pos = hit + pat.size();
        }
        s.swap(out);
    }

    static void sanitizeUserPaths(std::string& s) {
        char up[MAX_PATH] = {};
        if (GetEnvironmentVariableA("USERPROFILE", up, MAX_PATH) > 0 && up[0]) {
            std::string upBs(up);
            std::string upFs(up);
            for (char& c : upFs) if (c == '\\') c = '/';
            replaceCaseInsensitive(s, upBs, "%USERPROFILE%");
            replaceCaseInsensitive(s, upFs, "%USERPROFILE%");
        }
        char un[128] = {};
        if (GetEnvironmentVariableA("USERNAME", un, sizeof(un)) > 0 && strlen(un) >= 2) {
            std::string uname(un);
            replaceCaseInsensitive(s, std::string("\\") + uname + "\\", "\\%USERNAME%\\");
            replaceCaseInsensitive(s, std::string("/") + uname + "/", "/%USERNAME%/");
            replaceCaseInsensitive(s, std::string("\\") + uname, "\\%USERNAME%");
        }
    }

    static std::string extractFolderBasename(const std::string& dir) {
        std::string d = dir;
        while (!d.empty() && (d.back() == '\\' || d.back() == '/')) d.pop_back();
        size_t sl = d.find_last_of("\\/");
        std::string base = (sl != std::string::npos) ? d.substr(sl + 1) : d;
        sanitizeUserPaths(base);
        if (base.empty()) return "GAME DIR";
        return base;
    }

    static void writeTextFile(const std::string& path, const std::string& text) {
        if (path.empty()) return;
        std::string tmpPath = path + ".tmp";
        FILE* f = fopen(tmpPath.c_str(), "wb");
        if (f) {
            fwrite(text.data(), 1, text.size(), f);
            fclose(f);
            if (MoveFileExA(tmpPath.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                return;
            }
            DeleteFileA(tmpPath.c_str());
        }
        FILE* fd = fopen(path.c_str(), "wb");
        if (fd) {
            fwrite(text.data(), 1, text.size(), fd);
            fclose(fd);
        }
    }

    void maybeLogSessionHeader() {
        if (headerMetadataLoggedAtomic.load(std::memory_order_acquire)) return;
        TeleLogFn logFn = nullptr;
        GraphicsProfile snap;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (headerMetadataLogged || !log) return;
            if (prof.gpuName.empty() || prof.backendPath == "UNKNOWN" || prof.backendPath.empty() || prof.displayW == 0) return;
            headerMetadataLogged = true;
            headerMetadataLoggedAtomic.store(true, std::memory_order_release);
            logFn = log;
            snap = prof;
        }
        char resBuf[64];
        if (snap.renderW > 0 && snap.renderH > 0) {
            snprintf(resBuf, sizeof(resBuf), "%ux%u->%ux%u", snap.renderW, snap.renderH, snap.displayW, snap.displayH);
        } else {
            snprintf(resBuf, sizeof(resBuf), "%ux%u", snap.displayW, snap.displayH);
        }
        logFn("[RDNA-MLFG] [SESSION-HDR] Version=%s | GPU=%s (0x%04X:0x%04X) | Backend=%s | Resolution=%s\n",
            snap.versionStr.c_str(), snap.gpuName.c_str(), snap.gpuVendorId, snap.gpuDeviceId,
            snap.backendPath.c_str(), resBuf);
    }

    void querySystemInfo() {
        // CPU name
        HKEY hKey = nullptr;
        if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", 0, KEY_READ, &hKey) == ERROR_SUCCESS) {
            char buf[256] = {};
            DWORD sz = sizeof(buf) - 1, type = 0;
            if (RegQueryValueExA(hKey, "ProcessorNameString", nullptr, &type, (LPBYTE)buf, &sz) == ERROR_SUCCESS) {
                std::string s(buf);
                while (!s.empty() && s.back() == ' ') s.pop_back();
                prof.cpuName = s;
            }
            RegCloseKey(hKey);
        }
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        prof.cpuThreads = si.dwNumberOfProcessors;

        // System RAM
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) {
            prof.ramTotalMB = (uint32_t)(ms.ullTotalPhys / (1024ULL * 1024ULL));
        }

        // Exact Windows version/build via ntdll!RtlGetVersion (never lies like GetVersionEx!)
        HMODULE hNt = GetModuleHandleA("ntdll.dll");
        if (hNt) {
            using PfnRtlGetVer = LONG (NTAPI*)(PRTL_OSVERSIONINFOW);
            auto fn = (PfnRtlGetVer)GetProcAddress(hNt, "RtlGetVersion");
            if (fn) {
                RTL_OSVERSIONINFOW vi{};
                vi.dwOSVersionInfoSize = sizeof(vi);
                if (fn(&vi) == 0) {
                    const char* osLabel = (vi.dwMajorVersion == 10 && vi.dwBuildNumber >= 22000) ? "Windows 11" : "Windows 10";
                    char ob[64];
                    snprintf(ob, sizeof(ob), "%s (Build %lu)", osLabel, (unsigned long)vi.dwBuildNumber);
                    prof.osVersion = ob;
                }
            }
        }
    }

    static std::string queryAmdAdrenalinVersion() {
        HKEY hRoot = nullptr;
        const char* clsKey = "SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}";
        if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, clsKey, 0, KEY_READ, &hRoot) != ERROR_SUCCESS) return "";
        std::string found;
        for (int i = 0; i < 8; ++i) {
            char sub[16];
            snprintf(sub, sizeof(sub), "%04d", i);
            HKEY hSub = nullptr;
            if (RegOpenKeyExA(hRoot, sub, 0, KEY_READ, &hSub) == ERROR_SUCCESS) {
                char buf[128] = {};
                DWORD sz = sizeof(buf) - 1, type = 0;
                if (RegQueryValueExA(hSub, "RadeonSoftwareVersion", nullptr, &type, (LPBYTE)buf, &sz) == ERROR_SUCCESS && buf[0]) {
                    found = buf;
                    RegCloseKey(hSub);
                    break;
                }
                RegCloseKey(hSub);
            }
        }
        RegCloseKey(hRoot);
        return found;
    }

    // Safe, read-only parser for well-known game graphics config files (never touches unrelated drives/folders!)
    void parseKnownGameConfigs() {
        char localApp[MAX_PATH] = {};
        GetEnvironmentVariableA("LOCALAPPDATA", localApp, MAX_PATH);
        std::string exeLow = prof.exeName;
        for (char& c : exeLow) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');

        // 1. Cyberpunk 2077 (%LOCALAPPDATA%\CD Projekt Red\Cyberpunk 2077\UserSettings.json)
        auto readSmallFile = [](const std::string& path, size_t maxBytes) -> std::string {
            FILE* fp = fopen(path.c_str(), "rb");
            if (!fp) return "";
            fseek(fp, 0, SEEK_END);
            long sz = ftell(fp);
            fseek(fp, 0, SEEK_SET);
            if (sz <= 0) { fclose(fp); return ""; }
            size_t n = std::min<size_t>((size_t)sz, maxBytes);
            std::string out(n, '\0');
            size_t got = fread(&out[0], 1, n, fp);
            fclose(fp);
            out.resize(got);
            return out;
        };

        if (exeLow.find("cyberpunk2077") != std::string::npos && localApp[0]) {
            std::string p = std::string(localApp) + "\\CD Projekt Red\\Cyberpunk 2077\\UserSettings.json";
            std::string json = readSmallFile(p, 512 * 1024);
            if (!json.empty()) {
                auto extractCpVal = [&](const char* keyName) -> std::string {
                    std::string pat = std::string("\"name\": \"") + keyName + "\"";
                    size_t pos = json.find(pat);
                    if (pos == std::string::npos) return "";
                    size_t vPos = json.find("\"value\":", pos);
                    if (vPos == std::string::npos || vPos - pos > 300) return "";
                    size_t s = vPos + 8;
                    while (s < json.size() && (json[s] == ' ' || json[s] == '\t')) s++;
                    size_t e = s;
                    if (s < json.size() && json[s] == '"') {
                        s++; e = json.find('"', s);
                    } else {
                        while (e < json.size() && json[e] != ',' && json[e] != '\r' && json[e] != '\n' && json[e] != '}') e++;
                    }
                    if (e == std::string::npos || e <= s) return "";
                    return json.substr(s, std::min<size_t>(e - s, 40));
                };
                std::string summary;
                auto addKv = [&](const char* label, const char* key) {
                    std::string v = extractCpVal(key);
                    if (!v.empty()) {
                        if (!summary.empty()) summary += ", ";
                        summary += std::string(label) + "=" + v;
                    }
                };
                addKv("Preset", "Graphics");
                addKv("RT", "RayTracing");
                addKv("PathTracing", "RayTracingPathTracing");
                addKv("Tex", "TextureQuality");
                addKv("Shadows", "CascadedShadowsResolution");
                addKv("VolFog", "VolumetricFogResolution");
                addKv("Upscaler", "ResolutionScaling");
                if (!summary.empty()) {
                    prof.gameConfigSource = "Cyberpunk UserSettings.json";
                    prof.gameConfigSummary = summary;
                    return;
                }
            }
        }

        // 2. Unreal Engine 4 / 5 games (%LOCALAPPDATA%\<GameBase>\Saved\Config\Windows\GameUserSettings.ini)
        if (localApp[0]) {
            std::string base = prof.exeName;
            size_t dot = base.rfind('.');
            if (dot != std::string::npos) base = base.substr(0, dot);
            size_t ship = base.find("-Win64-Shipping");
            if (ship != std::string::npos) base = base.substr(0, ship);
            std::string uePaths[2] = {
                std::string(localApp) + "\\" + base + "\\Saved\\Config\\Windows\\GameUserSettings.ini",
                std::string(localApp) + "\\" + base + "\\Saved\\Config\\WindowsNoEditor\\GameUserSettings.ini"
            };
            for (const auto& up : uePaths) {
                if (GetFileAttributesA(up.c_str()) != INVALID_FILE_ATTRIBUTES) {
                    std::string summary;
                    const char* kKeys[] = {
                        "sg.ResolutionQuality", "sg.ViewDistanceQuality", "sg.AntiAliasingQuality",
                        "sg.ShadowQuality", "sg.GlobalIlluminationQuality", "sg.ReflectionQuality",
                        "sg.PostProcessQuality", "sg.TextureQuality", "sg.EffectsQuality", "sg.FoliageQuality"
                    };
                    const char* kShort[] = {
                        "ResQ", "ViewDist", "AA", "Shadow", "GI", "Refl", "Post", "Tex", "FX", "Foliage"
                    };
                    for (int i = 0; i < 10; ++i) {
                        char vbuf[32] = {};
                        if (GetPrivateProfileStringA("ScalabilityGroups", kKeys[i], "", vbuf, sizeof(vbuf), up.c_str()) > 0) {
                            if (!summary.empty()) summary += ", ";
                            summary += std::string(kShort[i]) + "=" + vbuf;
                        }
                    }
                    if (!summary.empty()) {
                        prof.gameConfigSource = "Unreal GameUserSettings.ini";
                        prof.gameConfigSummary = summary;
                        return;
                    }
                }
            }
        }

        // 3. Generic game-local option files inside the game's own directory (e.g. GameOption.txt / graphics.ini)
        const char* localOptNames[] = { "GameOption.txt", "graphics.ini", "VideoSettings.ini" };
        for (const char* nm : localOptNames) {
            std::string text = readSmallFile(prof.gameDir + nm, 128 * 1024);
            if (!text.empty()) {
                std::string summary;
                int kept = 0;
                size_t pos = 0;
                while (pos < text.size() && kept < 12) {
                    size_t nl = text.find('\n', pos);
                    std::string line = (nl == std::string::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
                    pos = (nl == std::string::npos) ? text.size() : (nl + 1);
                    if (line.find('=') == std::string::npos) continue;
                    std::string low = line;
                    for (char& c : low) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                    if (low.find("quality") != std::string::npos || low.find("shadow") != std::string::npos ||
                        low.find("texture") != std::string::npos || low.find("ray") != std::string::npos ||
                        low.find("preset") != std::string::npos || low.find("upscal") != std::string::npos ||
                        low.find("fsr") != std::string::npos || low.find("hdr") != std::string::npos) {
                        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                        if (!summary.empty()) summary += ", ";
                        summary += line;
                        kept++;
                    }
                }
                if (!summary.empty()) {
                    prof.gameConfigSource = nm;
                    prof.gameConfigSummary = summary;
                    return;
                }
            }
        }
    }

    void logSystemProfileLocked() {
        if (!log || sysProfileLogged) return;
        sysProfileLogged = true;
        log("[RDNA-MLFG] [SYS-HOST] Game=%s | CPU=%s (%u threads) | RAM=%.1f GB | OS=%s\n",
            prof.exeName.c_str(),
            prof.cpuName.empty() ? "Unknown CPU" : prof.cpuName.c_str(),
            prof.cpuThreads,
            (double)prof.ramTotalMB / 1024.0,
            prof.osVersion.empty() ? "Windows" : prof.osVersion.c_str());
        if (!prof.gameConfigSummary.empty()) {
            log("[RDNA-MLFG] [GFX-CONFIG] (%s): %s\n", prof.gameConfigSource.c_str(), prof.gameConfigSummary.c_str());
        }
    }

    void logGraphicsProfile() {
        GraphicsProfile snap;
        { std::lock_guard<std::mutex> lk(mtx); snap = prof; }
        if (!log) return;
        std::string upStr = describeUpscaleRatio(snap.renderW, snap.renderH, snap.displayW, snap.displayH);
        const char* hdrStr = (snap.transferFunc == 1u) ? "HDR10-PQ" : (snap.transferFunc == 2u ? "scRGB-HDR" : "SDR");
        log("[RDNA-MLFG] [GFX-LIVE] Display=%ux%u @ %dHz (%s) | Render=%ux%u [%s] | Format=%s (%s max=%.0f nits) | Async=%d HUDLess=%d AntiLag2=%d FOV=%.1fdeg\n",
            snap.displayW, snap.displayH, snap.monitorHz, snap.fullscreen ? "Fullscreen" : "Borderless/Windowed",
            snap.renderW, snap.renderH, upStr.c_str(),
            formatName(snap.backBufferFmt), hdrStr, snap.maxLumNits,
            snap.allowAsync ? 1 : 0, snap.hudlessAttached ? 1 : 0, snap.antiLag2Active ? 1 : 0, snap.fovDeg);
    }

    static void appendReportRow(std::string& out, const char* rowLabel, const ModeStats& st) {
        if (st.totalBaseFrames < 5) return;
        double durSec     = st.sumBaseDtMs / 1000.0;
        double avgBaseMs  = st.sumBaseDtMs / (double)st.totalBaseFrames;
        double avgBaseFps = (avgBaseMs > 0.01) ? (1000.0 / avgBaseMs) : 0.0;

        std::vector<float> bSorted = st.baseDtMs;
        std::sort(bSorted.begin(), bSorted.end());
        double b99Ms   = percentileSorted(bSorted, 0.99);
        double b1Low   = (b99Ms > 0.01) ? (1000.0 / b99Ms) : 0.0;

        double b999Ms  = percentileSorted(bSorted, 0.999);
        double b01Low  = (b999Ms > 0.01) ? (1000.0 / b999Ms) : 0.0;
        double avgOutMs = avgBaseMs, avgOutFps = avgBaseFps, out1Low = b1Low, out01Low = b01Low, outP99 = b99Ms, jitterMs = 0.0;
        if (st.totalOutFrames >= 5 && !st.outDtMs.empty()) {
            avgOutMs  = st.sumOutDtMs / (double)st.totalOutFrames;
            avgOutFps = (avgOutMs > 0.01) ? (1000.0 / avgOutMs) : 0.0;
            std::vector<float> oSorted = st.outDtMs;
            std::sort(oSorted.begin(), oSorted.end());
            outP99    = percentileSorted(oSorted, 0.99);
            double o999 = percentileSorted(oSorted, 0.999);
            out1Low   = (outP99 > 0.01) ? (1000.0 / outP99) : 0.0;
            out01Low  = (o999 > 0.01)   ? (1000.0 / o999)   : 0.0;
            jitterMs  = (st.jitterSamples > 0) ? (st.sumOutJitterMs / (double)st.jitterSamples) : 0.0;
        }

        double avgGpuPct = (st.gpuSamples > 0)  ? (st.sumGpuUtil / (double)st.gpuSamples) : 0.0;
        double estGpuMs  = (avgGpuPct > 1.0)    ? (avgBaseMs * avgGpuPct * 0.01) : 0.0;
        double avgCpuMs  = (st.cpuSamples > 0)  ? (st.sumCpuMs / (double)st.cpuSamples) : 0.0;
        double avgMlfgMs = (st.mlfgSamples > 0) ? (st.sumMlfgGpuMs / (double)st.mlfgSamples) : 0.0;
        double avgVrrMs  = (st.vrrSamples > 0)  ? (st.sumVrrWaitMs / (double)st.vrrSamples) : 0.0;

        const char* limitStr = (st.gpuSamples > 0) ? "GPU" : "N/A";
        if (avgVrrMs >= 1.5)                         limitStr = "VRR";
        else if (avgGpuPct > 1.0 && avgGpuPct < 88.0) limitStr = "CPU";

        char buf[512];
        snprintf(buf, sizeof(buf),
            "  %-8s | %5.1fs | %6.1f / %6.1f  | %6.1f / %6.1f / %5.1f | %5.2fms | %4.2fms |  %5.2fms | %4.0f%% (%5.1fms) | %5.1fms | %6u  | %-4s\n",
            rowLabel, durSec, avgBaseFps, b1Low, avgOutFps, out1Low, out01Low,
            outP99, jitterMs, avgMlfgMs, avgGpuPct, estGpuMs, avgCpuMs, st.peakVramMB, limitStr);
        out += buf;
    }

    static std::string buildReportHeader(const GraphicsProfile& prof, const char* title, const char* reason) {
        char buf[512];
        std::string out;
        out += "\n========================================================================================================================================\n";
        snprintf(buf, sizeof(buf), "  NOEXCUSE (noexcuse-fg) BENCHMARK REPORT - %s (%s)\n", title, reason ? reason : "auto");
        out += buf;
        out += "========================================================================================================================================\n";
        snprintf(buf, sizeof(buf), "  Version : %s\n", prof.versionStr.c_str());
        out += buf;
        snprintf(buf, sizeof(buf), "  Game    : %s\n", prof.exeName.c_str());
        out += buf;
        snprintf(buf, sizeof(buf), "  GPU     : %s (0x%04X:0x%04X, %u MB VRAM) | UMD=%s%s | Backend=%s\n",
            prof.gpuName.empty() ? "Unknown" : prof.gpuName.c_str(),
            prof.gpuVendorId, prof.gpuDeviceId, prof.gpuVramTotalMB,
            prof.umdDriverVer.empty() ? "N/A" : prof.umdDriverVer.c_str(),
            prof.adrenalinVer.empty() ? "" : (std::string(" Adrenalin=") + prof.adrenalinVer).c_str(),
            prof.backendPath.c_str());
        out += buf;
        snprintf(buf, sizeof(buf), "  System  : %s (%uT) | RAM %.1f GB | %s\n",
            prof.cpuName.empty() ? "Unknown" : prof.cpuName.c_str(), prof.cpuThreads,
            (double)prof.ramTotalMB / 1024.0, prof.osVersion.c_str());
        out += buf;

        std::string upStr = describeUpscaleRatio(prof.renderW, prof.renderH, prof.displayW, prof.displayH);
        const char* hdrStr = (prof.transferFunc == 1u) ? "HDR10-PQ" : (prof.transferFunc == 2u ? "scRGB-HDR" : "SDR");
        bool hasDrs = (prof.minRenderW > 0 && prof.maxRenderW > prof.minRenderW);
        snprintf(buf, sizeof(buf), "  Display : %ux%u @ %dHz (%s, bufs=%u, VSync=%u, Tearing=%s) | %s (%s max=%.0f nits)\n",
            prof.displayW, prof.displayH, prof.monitorHz, prof.fullscreen ? "Fullscreen" : "Borderless",
            prof.swapChainBufs, prof.lastSyncInterval, (prof.swapChainFlags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) ? "ON" : "OFF",
            formatName(prof.backBufferFmt), hdrStr, prof.maxLumNits);
        out += buf;
        snprintf(buf, sizeof(buf), "  Render  : %ux%u [%s]%s | Async=%s | HUDLess=%s | Anti-Lag 2=%s | FOV=%.1f deg\n",
            prof.renderW, prof.renderH, upStr.c_str(),
            hasDrs ? " (DRS ACTIVE)" : "",
            prof.allowAsync ? "ON" : "OFF", prof.hudlessAttached ? "YES" : "NO",
            prof.antiLag2Active ? "ACTIVE(0x0C)" : "OFF", prof.fovDeg);
        out += buf;
        if (!prof.gameConfigSummary.empty()) {
            snprintf(buf, sizeof(buf), "  Settings: [%s] %s\n", prof.gameConfigSource.c_str(), prof.gameConfigSummary.c_str());
            out += buf;
        }
        out += "----------------------------------------------------------------------------------------------------------------------------------------\n";
        out += "  MODE     |  TIME  | BASE AVG / 1%LOW | OUT AVG / 1%LOW / 0.1% | OUT P99 | JITTER | MLFG GPU |  GPU% (EST MS)  | CPU MS | VRAM MB | LIMIT\n";
        out += "----------------------------------------------------------------------------------------------------------------------------------------\n";
        return out;
    }

    static std::string buildReportText(
        const GraphicsProfile& prof, const char* title, const char* reason, const ModeStats buckets[BUCKET_COUNT])
    {
        std::string out = buildReportHeader(prof, title, reason);
        for (int i = 0; i < BUCKET_COUNT; ++i) {
            appendReportRow(out, bucketName(i), buckets[i]);
        }
        out += "========================================================================================================================================\n";
        return out;
    }

    static std::string buildManualReportText(
        const GraphicsProfile& prof, const char* title, const char* reason,
        const ModeStats scaleBuckets[SCALE_COUNT][BUCKET_COUNT])
    {
        int activeScales = 0;
        int onlyScale = 0;
        for (int s = 0; s < SCALE_COUNT; ++s) {
            bool used = false;
            for (int b = BUCKET_2X; b < BUCKET_COUNT; ++b) {
                if (scaleBuckets[s][b].totalBaseFrames >= 5) { used = true; break; }
            }
            if (used) { activeScales++; onlyScale = s; }
        }
        std::string out = buildReportHeader(prof, title, reason);
        appendReportRow(out, bucketName(BUCKET_FG_OFF), scaleBuckets[0][BUCKET_FG_OFF]);
        if (activeScales <= 1) {
            for (int b = BUCKET_2X; b < BUCKET_COUNT; ++b) {
                appendReportRow(out, bucketName(b), scaleBuckets[onlyScale][b]);
            }
        } else {
            char lbl[24];
            for (int b = BUCKET_2X; b < BUCKET_COUNT; ++b) {
                for (int s = 0; s < SCALE_COUNT; ++s) {
                    appendReportRow(out, bucketScaleName(b, s, lbl), scaleBuckets[s][b]);
                }
            }
        }
        out += "========================================================================================================================================\n";
        return out;
    }

    static void writeManualBenchmarkFiles(
        const GraphicsProfile& snapProf, TeleLogFn logFn,
        const ModeStats scaleBuckets[SCALE_COUNT][BUCKET_COUNT], const std::vector<CsvBenchRow>& rowsCopy)
    {
        std::string report = buildManualReportText(snapProf, "F7 MANUAL BENCHMARK", "user-F7", scaleBuckets);
        if (logFn) logFn("%s", report.c_str());

        SYSTEMTIME st{};
        GetLocalTime(&st);
        char stamp[32];
        snprintf(stamp, sizeof(stamp), "%04u%02u%02u_%02u%02u%02u",
            st.wYear, st.wMonth, st.wDay, st.wHour, st.wMinute, st.wSecond);

        std::string repName = std::string("rdna_mlfg_bench_") + stamp + "_report.txt";
        std::string csvName = std::string("rdna_mlfg_bench_") + stamp + ".csv";

        writeTextFile(snapProf.gameDir + repName, report);
        if (!snapProf.localDir.empty()) writeTextFile(snapProf.localDir + "\\" + repName, report);

        char csvHdr[512];
        snprintf(csvHdr, sizeof(csvHdr),
            "# version=%s\n"
            "# gpu=%s (0x%04X:0x%04X)\n"
            "# backend=%s\n"
            "# resolution=%ux%u (render %ux%u)\n",
            snapProf.versionStr.c_str(),
            snapProf.gpuName.empty() ? "Unknown" : snapProf.gpuName.c_str(),
            snapProf.gpuVendorId, snapProf.gpuDeviceId,
            snapProf.backendPath.c_str(),
            snapProf.displayW, snapProf.displayH, snapProf.renderW, snapProf.renderH);

        std::string csv(csvHdr);
        csv += "elapsed_ms,mode,mult,scale_pct,base_dt_ms,out_dt_ms,cpu_ms,gpu_est_ms,mlfg_gpu_ms,gpu_util_pct,vram_used_mb,vram_budget_mb,render_w,render_h,display_w,display_h\n";
        csv.reserve(rowsCopy.size() * 100 + 256);
        char line[256];
        for (const auto& r : rowsCopy) {
            snprintf(line, sizeof(line), "%.2f,%s,%d,%d,%.3f,%.3f,%.2f,%.2f,%.3f,%.1f,%u,%u,%u,%u,%u,%u\n",
                r.elapsedMs, bucketName(r.bucket), r.mult, r.scalePct, r.baseDtMs, r.outDtMs,
                r.cpuMs, r.gpuEstMs, r.mlfgGpuMs, r.gpuUtilPct,
                r.vramUsedMB, r.vramBudgetMB, r.renderW, r.renderH, r.displayW, r.displayH);
            csv += line;
        }
        writeTextFile(snapProf.gameDir + csvName, csv);
        if (!snapProf.localDir.empty()) writeTextFile(snapProf.localDir + "\\" + csvName, csv);

        if (logFn) {
            logFn("[RDNA-MLFG] [BENCH] Saved %zu frames -> %s%s & %s%s\n",
                rowsCopy.size(), snapProf.gameDir.c_str(), repName.c_str(), snapProf.gameDir.c_str(), csvName.c_str());
        }
    }

    void exportManualBenchmark() {
        bool expected = false;
        if (!benchExportInFlight.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            return;
        }
        struct BenchExportPayload {
            TelemetryEngine* engine = nullptr;
            GraphicsProfile  prof{};
            TeleLogFn        logFn = nullptr;
            ModeStats        scaleBuckets[SCALE_COUNT][BUCKET_COUNT];
            std::vector<CsvBenchRow> rows;
        };
        BenchExportPayload* pl = new BenchExportPayload();
        pl->engine = this;
        {
            std::lock_guard<std::mutex> lk(mtx);
            pl->prof  = prof;
            pl->logFn = log;
            for (int s = 0; s < SCALE_COUNT; ++s) {
                for (int i = 0; i < BUCKET_COUNT; ++i) {
                    pl->scaleBuckets[s][i] = std::move(manualScaleBuckets[s][i]);
                    manualScaleBuckets[s][i].clear();
                }
            }
            pl->rows.swap(manualRows);
        }

        auto worker = [](LPVOID rawArg) -> DWORD {
            BenchExportPayload* p = (BenchExportPayload*)rawArg;
            if (!p) return 1;
            writeManualBenchmarkFiles(p->prof, p->logFn, p->scaleBuckets, p->rows);
            if (p->engine) p->engine->benchExportInFlight.store(false, std::memory_order_release);
            delete p;
            return 0;
        };
        HMODULE pinnedMod = nullptr;
        GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                           (LPCWSTR)(void*)&bucketName, &pinnedMod);
        HANDLE hTh = CreateThread(nullptr, 0, worker, pl, 0, nullptr);
        if (hTh) {
            CloseHandle(hTh);
        } else {
            writeManualBenchmarkFiles(pl->prof, pl->logFn, pl->scaleBuckets, pl->rows);
            benchExportInFlight.store(false, std::memory_order_release);
            delete pl;
        }
    }
};

} // namespace mfg
