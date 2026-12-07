// Copyright (c) 2026 versodv. All Rights Reserved.
// Licensed under the Source-Available (All Rights Reserved) license in LICENSE.
#pragma once
// Multi-Frame Generation (DFG / 2x-6x) SwapChain & Synthesis Engine (Lock-Step FIFO + Zero-Stall Ring)
// Key Guarantees:
//   1. Strict FIFO phase lock between ffxSC->Present() and realSC->Present(): NEVER swaps Generated vs Real frames
//      even under mid-frame 2x-6x / DFG switching or deep GPU pipelining!
//   2. 6-slot GPU texture ring (extraRing[6][4]) so Game Thread ffxDispatch(N) NEVER overwrites textures being read
//      by Present Thread for frame N-1!
//   3. 48-slot CommandAllocator ring on presentQueue: ZERO synchronous CPU<->GPU stalls during Present!
//   4. Base frame time measured strictly on Game Thread (ffxSC->Present) so 3x-6x pacing can NEVER enter a feedback spiral!

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <mutex>
#include <atomic>
#include <string>
#include <deque>
#include <vector>
#include <memory>
#include <unordered_map>
#include <algorithm>

#include "mfg_pass190_shaders.h"
#include "mfg_overlay.h"
#include "mfg_telemetry.h"

namespace mfg {

static constexpr uint64_t DESC_SC_WRAP_DX12        = 0x00030001ULL;
static constexpr uint64_t DESC_SC_NEW_DX12         = 0x00030005ULL;
static constexpr uint64_t DESC_SC_FOR_HWND_DX12    = 0x00030006ULL;
static constexpr uint64_t DESC_SC_NEW_CREATED_DX12 = 0x0003000AULL;

static constexpr int  RING_SLOTS                 = 6;
static constexpr int  MAX_EXTRA_FRAMES           = 4;  // 3x:1, 4x:2, 5x:3, 6x:4 extra sub-frames per base frame
static constexpr int  CMD_RING_SLOTS             = 48; // 6x = 6 presents/frame x 8 base frames (zero allocator stall!)
static constexpr UINT MIN_REAL_SWAPCHAIN_BUFFERS = 12; // 6x = 6 presents/frame x 2 full base frames = 12 buffers (<= DXGI_MAX_SWAP_CHAIN_BUFFERS 16)

struct FfxSwapChainHeader { uint64_t type; FfxSwapChainHeader* pNext; };

struct FfxCreateSwapChainNewDX12 {
    FfxSwapChainHeader    header;
    IDXGISwapChain4**     swapchain;
    DXGI_SWAP_CHAIN_DESC* desc;
    IDXGIFactory*         dxgiFactory;
    ID3D12CommandQueue*   gameQueue;
};

struct FfxCreateSwapChainForHwndDX12 {
    FfxSwapChainHeader               header;
    IDXGISwapChain4**                swapchain;
    HWND                             hwnd;
    DXGI_SWAP_CHAIN_DESC1*           desc;
    DXGI_SWAP_CHAIN_FULLSCREEN_DESC* fullscreenDesc;
    IDXGIFactory*                    dxgiFactory;
    ID3D12CommandQueue*              gameQueue;
};

struct FfxCreateSwapChainWrapDX12 {
    FfxSwapChainHeader  header;
    IDXGISwapChain4**   swapchain;
    ID3D12CommandQueue* gameQueue;
};

struct PresentQueueEntry {
    bool isGenerated; // true = AMD Present #1 (outputs[0]), false = AMD Present #2 (Real frame R_n)
    int  mult;        // 2..6
    int  ringSlot;    // 0..RING_SLOTS-1 when isGenerated && mult >= 3, else -1
    int  extraCnt;    // 0 for 2x, 1 for 3x, 2 for 4x, 3 for 5x, 4 for 6x
};

typedef void (*LogFn)(const char* fmt, ...);

struct ActiveGuard {
    std::atomic<int>& c;
    explicit ActiveGuard(std::atomic<int>& x) : c(x) { c.fetch_add(1, std::memory_order_seq_cst); }
    ~ActiveGuard() { c.fetch_sub(1, std::memory_order_seq_cst); }
    ActiveGuard(const ActiveGuard&) = delete;
    ActiveGuard& operator=(const ActiveGuard&) = delete;
};

struct ScopedBoolGuard {
    bool& flag;
    explicit ScopedBoolGuard(bool& f) : flag(f) { flag = true; }
    ~ScopedBoolGuard() { flag = false; }
    ScopedBoolGuard(const ScopedBoolGuard&) = delete;
    ScopedBoolGuard& operator=(const ScopedBoolGuard&) = delete;
};

struct EngineState {
    std::mutex mtx;
    std::mutex dispatchMtx;
    std::mutex queueMtx;
    std::mutex iniSaveMtx;
    LogFn log = nullptr;
    std::string iniPath;
    std::atomic<bool> iniDirtyAtomic{false};
    std::atomic<bool> iniSaveInFlight{false};
    bool              iniDirty = false;
    uint64_t          iniDirtyAtTick = 0;
    OverlaySettings   pendingIniCfg{};
    int               pendingIniMult = 2;

    // Runtime user-configurable multiplier: 2 (passthrough), 3..6 (3x..6x MFG)
    std::atomic<int> multiplier{2};
    std::atomic<int> backendArchGen{0}; // 0=uninitialized, 2=RDNA2-NATIVE, 28=RDNA2-QUALITY(DYN), 29=RDNA2-BALANCED(HYB), 30=RDNA2-FAST(SCALED), 3=RDNA3, 4=RDNA4
    std::atomic<int> activeRdna2Int8{3}; // live loaded RDNA2 profile (0=NATIVE, 1=QUALITY, 2=BALANCED, 3=FAST)
    std::atomic<int> activeNeuralScalePct{0}; // live loaded neural scale (0=auto/100, 75=75%, 50=50%)
    std::atomic<int> desiredRdna2Profile{3};  // live hot-swap target profile (0..3)
    std::atomic<int> desiredNeuralScale{0};   // live hot-swap target FAST scale (0=auto, 75, 50)
    std::atomic<bool> hotSwapPending{false};
    std::atomic<bool> hotSwapPsoOverrideActive{false};
    std::atomic<bool> hasAnyNeuralScaleCtx{false};
    std::atomic<bool> fgConfiguredEnabled{false};
    std::atomic<uint64_t> lastFgDispatchTick{0};

    // Callbacks registered by wrapper.cpp for zero-restart RDNA 2 live profile hot-swap
    using EnsureR2PackFn    = bool(*)(int shaderSet);
    using LookupR2ShaderFn  = bool(*)(int shaderSet, int passId, const uint8_t*& outData, size_t& outSize);
    using QuantizeR2ArenaFn = bool(*)(ID3D12Resource* initUp, bool isStatic, uint8_t* dstArena, size_t dstSize, uint32_t& outBaseOff, uint32_t& outCopyBytes);
    EnsureR2PackFn    cbEnsureR2Pack    = nullptr;
    LookupR2ShaderFn  cbLookupR2Shader  = nullptr;
    QuantizeR2ArenaFn cbQuantizeR2Arena = nullptr;

    // Per-context cloned pass190_t PSOs (4K & >4K/8K, covers 2x, 3x, 4x, 5x, 6x uniform time samples!)
    struct Pass190Set {
        ID3D12PipelineState* psoStock190 = nullptr; // t = 0.50 (2x, 4x, 6x)
        ID3D12PipelineState* psoT17 = nullptr;      // t = 1/6  (6x fallback)
        ID3D12PipelineState* psoT20 = nullptr;      // t = 1/5  (5x fallback)
        ID3D12PipelineState* psoT25 = nullptr;      // t = 1/4  (4x fallback)
        ID3D12PipelineState* psoT33 = nullptr;      // t = 1/3  (3x, 6x fallback)
        ID3D12PipelineState* psoT40 = nullptr;      // t = 2/5  (5x fallback)
        ID3D12PipelineState* psoT50Custom = nullptr;// t = 1/2  (2x HUD-lock + anti-ghost when HUDLess=NO)
        ID3D12PipelineState* psoT60 = nullptr;      // t = 3/5  (5x fallback)
        ID3D12PipelineState* psoT67 = nullptr;      // t = 2/3  (3x, 6x fallback)
        ID3D12PipelineState* psoT75 = nullptr;      // t = 3/4  (4x fallback)
        ID3D12PipelineState* psoT80 = nullptr;      // t = 4/5  (5x fallback)
        ID3D12PipelineState* psoT83 = nullptr;      // t = 5/6  (6x fallback)
        // Fused 1-dispatch multi-output PSOs (zero CopyResource, zero intermediate barriers!)
        ID3D12PipelineState* psoMulti3 = nullptr;   // 3X: u1=t33, u2=t67
        ID3D12PipelineState* psoMulti4 = nullptr;   // 4X: u1=t25, u2=t50, u3=t75
        ID3D12PipelineState* psoMulti5 = nullptr;   // 5X: u1=t20, u2=t40, u3=t60, u4=t80
        ID3D12PipelineState* psoMulti6 = nullptr;   // 6X: u1=t17, u2=t33, u3=t50, u4=t67, u5=t83
        ID3D12PipelineState* psoNoHudPost = nullptr; // Dedicated No-HUDLess UI/Ghost/Dialogue/Wipe post-pass (3X..6X)
    };
    struct NeuralScaleState {
        struct ScaledDisp { UINT gx, gy; uint8_t kind; }; // 0=keep, 1=2D override, 4=1D border (+4 safe)
        struct ScaleSlot {
            bool valid = false;
            D3D12_GPU_VIRTUAL_ADDRESS cbGpuAddr = 0;
            uint32_t neuralW = 0, neuralH = 0;
            uint32_t flowW = 0, flowH = 0;
            uint32_t maskW = 0, maskH = 0;
            ScaledDisp disp[190] = {};
        };
        bool     ready = false;    // true when 75% and/or 50% CB slots are prebuilt
        bool     active = false;   // true when currently dispatching scaled (75% or 50%)
        int      scalePct = 100;   // active scale: 100, 75, or 50
        uint32_t dispW = 0, dispH = 0;
        ID3D12Resource* cbBuf = nullptr; // 4096 B upload buffer: +0 = 75% CB, +2048 = 50% CB
        ScaleSlot slot75{};
        ScaleSlot slot50{};
        static constexpr uint32_t PSO_HASH_CAP = 512u; // power-of-2, <=37% load factor (~8 KB L1d-resident)
        struct PsoHashSlot { ID3D12PipelineState* key; int passId; };
        PsoHashSlot psoHash[PSO_HASH_CAP] = {};
        bool        psoHashReady = false;
        std::vector<std::pair<ID3D12PipelineState*, int>> psoPassMap;
    };
    struct HotSwapState {
        struct PassMeta {
            ID3D12RootSignature* rootSig = nullptr; // AddRef'd; released on destroy
            UINT nodeMask = 0;
            D3D12_PIPELINE_STATE_FLAGS flags = D3D12_PIPELINE_STATE_FLAG_NONE;
            bool valid = false;
        };
        bool enabled = false;        // true on RDNA 2 4K contexts
        bool weightsReady = false;   // true after Frame 1 InitializerBuffer upload completes
        int  initShaderSet   = 0;    // 0=NATIVE(FP16), 1=QUALITY(INT8-DYN), 2=BALANCED/FAST(INT8-HYB)
        int  activeShaderSet = 0;    // currently active shader set (0, 1, or 2)
        int  uploadedInt8Set = 0;    // currently resident INT8 arena in initDef (0=none, 1=DYN, 2=HYB)
        ID3D12Resource* initDef = nullptr;      // AddRef'd; released on destroy
        ID3D12Resource* initUp  = nullptr;      // AddRef'd; released on destroy
        ID3D12Resource* stageDynUp = nullptr;   // lazy 5.44 MB upload staging for INT8-DYN
        ID3D12Resource* stageHybUp = nullptr;   // lazy 5.44 MB upload staging for INT8-HYB
        uint32_t stageDynBase = 0, stageDynBytes = 0;
        uint32_t stageHybBase = 0, stageHybBytes = 0;
        PassMeta passMeta[191] = {};
        ID3D12PipelineState* setPsos[3][191] = {}; // owned ONLY when s != initShaderSet
        bool setReady[3] = {false, false, false};
        // Scale-aware I/O PSOs swapped in ONLY when neural scale is active (75%/50%), keeping 100% stock AMD I/O at 100%!
        ID3D12PipelineState* psoPass0Scaled   = nullptr;
        ID3D12PipelineState* psoPass152Scaled = nullptr;
        ID3D12PipelineState* psoPass190Scaled = nullptr;
    };
    struct ContextPsos {
        Pass190Set       set4k{};
        Pass190Set       set8k{};
        ID3D12Device*    fgDevice = nullptr;
        ID3D12RootSignature*  multiRootSig = nullptr;
        ID3D12DescriptorHeap* multiHeap    = nullptr;
        ID3D12Resource*       ghostMaskBuf = nullptr; // Per-8x4-wave ghost-candidate bitmask (u7) for pass190_nohud_post fast-skip
        UINT                  multiDescInc = 0;
        uint32_t              multiSliceSeq = 0;
        NeuralScaleState scale{};
        HotSwapState     hotSwap{};
        bool hasAny() const { return set4k.psoStock190 != nullptr || set8k.psoStock190 != nullptr; }
    };
    ContextPsos pendingCreatePsos{};
    std::unordered_map<void*, std::unique_ptr<ContextPsos>> ctxPsos;
    ContextPsos* activeDispatchCtx = nullptr;

    // 6-slot GPU texture ring holding subsequent generated frames in COMMON state (lazily allocated per active mode!):
    //   3x (1 layer):  [0]=t67                      (G0=t33 in outTex)
    //   4x (2 layers): [0]=t50, [1]=t75             (G0=t25 in outTex)
    //   5x (3 layers): [0]=t40, [1]=t60, [2]=t80    (G0=t20 in outTex)
    //   6x (4 layers): [0]=t33, [1]=t50, [2]=t67, [3]=t83 (G0=t17 in outTex)
    ID3D12Resource* extraRing[RING_SLOTS][MAX_EXTRA_FRAMES] = {};
    int             extraLayersAlloc = 0;
    UINT            extraW = 0, extraH = 0;
    DXGI_FORMAT     extraFmt = DXGI_FORMAT_UNKNOWN;
    UINT            cachedBbW = 0, cachedBbH = 0;
    DXGI_FORMAT     cachedBbFmt = DXGI_FORMAT_UNKNOWN;
    bool            cachedBbValid = false;
    std::atomic<uint32_t> writeSlotSeq{0};

    // Strict FIFO phase queue linking ffxSC->Present() -> realSC->Present()
    std::deque<PresentQueueEntry> presentQueueFifo;
    std::atomic<uint64_t> dispatchedFrameSeq{0};
    std::atomic<uint64_t> lastSeenDispatchSeq{0};
    int     curFrameMult = 2;
    int     curFrameSlot = -1;
    int     curFrameExtraCnt = 0;

    // Real DXGI SwapChain + AMD proxy SwapChain + presentQueue
    void*               scContext = nullptr;
    IDXGISwapChain4*    proxySC = nullptr;
    IDXGISwapChain4*    realSC = nullptr;
    ID3D12CommandQueue* presentQueue = nullptr;
    ID3D12CommandQueue* scGameQueue = nullptr; // non-owning; diagnostic check for sameAsGameQueue
    ID3D12Device*       presentDev = nullptr;
    HWND                gameHwnd = nullptr;
    std::atomic<bool>   realScCanTear{false};
    std::atomic<bool>   realScIsFullscreen{false};
    std::atomic<bool>   tearingOverrideBlocked{false};
    bool                highPrioPresentQueue = true;
    std::atomic<bool>   tearFreeMailbox{false};
    std::atomic<bool>   gameRequestedVsync{false};

    // 48-slot non-stalling CommandAllocator ring on presentQueue
    ID3D12CommandAllocator*    cmdAlloc[CMD_RING_SLOTS] = {};
    ID3D12GraphicsCommandList* cmdList[CMD_RING_SLOTS] = {};
    UINT64                     cmdFenceVal[CMD_RING_SLOTS] = {};
    uint32_t                   cmdIdx = 0;
    ID3D12Fence*               fence = nullptr;
    HANDLE                     fenceEv = nullptr;
    UINT64                     fenceVal = 0;
    // Lightweight dedicated GPU completion fence for closed-loop G0/G1 phase alignment (zero extra threads!)
    ID3D12Fence*               paceFence = nullptr;
    HANDLE                     paceFenceG0Evt = nullptr;
    HANDLE                     paceFenceG1Evt = nullptr;
    UINT64                     paceFenceSeq = 0;
    std::atomic<float>         emaG0GpuLagMs{0.0f};
    std::atomic<float>         emaG1GpuLagMs{0.0f};

    // Timing state: baseDtMs is measured STRICTLY on Game Thread (ffxSC->Present), never polluted by Present sleeps!
    LARGE_INTEGER qpcFreq{};
    int64_t       lastGamePresentQpc = 0;
    int64_t       lastProxyExitQpc = 0;
    std::atomic<double> emaGameBaseDtMs{12.0};
    double        dispEmaBaseDtMs = 12.0;
    double        prevGameDtMs = 0.0;
    int64_t       realPresentTargetQpc = 0;
    double        realPresentMaxWaitMs = 0.0;
    bool          haveRealTarget = false;
    std::atomic<double> lastDispatchMs{0.0};
    std::atomic<double> maxBlitWaitMs{0.0};

    // Lifecycle & teardown safety barriers (prevents ANY UAF on ResizeBuffers / FG disable / SwapChain destroy!)
    std::atomic<bool> scShuttingDown{false};
    std::atomic<bool> scResizing{false};
    std::atomic<int>  activeRealPresents{0};
    std::atomic<int>  activeProxyPresents{0};
    std::atomic<int>  activeMfgDispatches{0};

    // VRR Refresh-Rate Auto/Manual Cap + Dynamic MFG (DFG) + Uniform 1/N AMD Pacer Hook
    OverlaySettings   uiCfg{};
    std::mutex        cfgMtx;
    std::atomic<int>  atomicSelectedMode{2};
    int               vrrMode = VRR_AUTO;
    std::atomic<int>  cachedMonitorHz{0};
    std::atomic<double> activeTargetOutFps{0.0};
    uint64_t          lastMonitorPollTick = 0;
    int64_t           vrrNextProxyQpc = 0;
    double            lastOrigProxyMs = 0.0;
    std::atomic<float> atomicOrigProxyMs{0.0f};
    double            emaUncappedRenderMs = 10.0;
    double            emaVrrWaitMs = 0.0;
    uint64_t          dfgUpSinceTick = 0;
    uint64_t          dfgDownSinceTick = 0;
    uint64_t          dfgLastSwitchTick = 0;
    uint64_t          dfgLastDownTick = 0;
    uint64_t          dfgDownBackoffMs = 2500ULL;
    uint64_t          dfgProbeBackoffMs = 10000ULL;
    uint64_t          dfgProbeReadySinceTick = 0;
    uint64_t          dfgLightSceneSinceTick = 0;
    uint64_t          dfgSwitchGraceUntilTick = 0;
    int               dfgBlockedDownMult = 0;
    double            dfgPreProbeUtil = 0.0;
    double            dfgProbeFailUtil = 0.0;
    double            dfgPeakBusyGpuUtil = 0.94;
    uint64_t          dfgLastStallTick = 0;

    // D3DKMT real-time GPU 3D/Compute utilization probe (zero external deps, prevents DFG CPU/GPU overlap ping-pong!)
    bool              gpuProbeInitDone = false;
    bool              gpuProbeReady = false;
    LUID              gpuAdapterLuid{};
    uint32_t          gpuNodeCount = 0;
    int               gpuNodeIdOffset = 0x320;
    int64_t           gpuPrevPollQpc = 0;
    int64_t           gpuPrevNode0Rt = 0;
    int64_t           gpuPrevProcNodeRt[16] = {};
    double            emaGpuUtil = 0.85;
    int               gpuProbeSamples = 0;
    uint32_t          gpuActiveNodeMask = 0;
    uint32_t          gpuPollCycle = 0;
    std::atomic<float> liveGpuUtilPct{0.0f};
    bool              pacerHookActive = false;
    std::atomic<int>  requestPacerReset{0}; // 1 = reset if slow (>11.5ms halfDelta), 2 = force reset (hitch)
    std::atomic<int64_t> amdBaseTicks{0};
    std::atomic<int64_t> amdStepTicks{0};
    std::atomic<int64_t> amdDelay1Ticks{0};
    std::atomic<int64_t> lastRealFramePresentQpc{0};
    // Uncorrupted MLFG-to-MLFG 10-sample rolling ring (avoids AMD %rdi's -stddev*k - safetyOffset under-estimate!)
    int64_t           pacerPrevQpc = 0;
    int64_t           pacerRing[10] = {};
    int               pacerRingIdx = 0;
    int               pacerRingCount = 0;
    int               pacerLastMult = 0;
    int64_t           pacerLastBaseT = 0;
    int64_t           pacerLastNetPhaseShiftT = 0;
    int               pacerDecayStreak = 0;
    std::atomic<uint64_t> ratchetUnwindCount{0};
    std::atomic<uint64_t> pacerHookHits{0};
    std::atomic<uint64_t> pacerResetCount{0};
    std::atomic<uint64_t> antiLag2TagCount{0};
    IDXGISwapChain*   al2NegCachedSc = nullptr;
    uint64_t          al2NegProbeTick = 0;
    uint64_t          lastAutoResetTick = 0;
    int64_t           lastGenLastPresentQpc = 0;

    // Live telemetry & diagnostics
    std::atomic<float> liveBaseFps{0.0f};
    std::atomic<float> liveOutFps{0.0f};
    std::atomic<float> liveBaseMs{0.0f};
    std::atomic<float> liveOutMs{0.0f};
    std::atomic<float> liveJitterMs{0.0f};
    std::atomic<uint64_t> totalRealPresents{0};
    std::atomic<uint64_t> totalMfgBursts{0};
    std::atomic<int> diagPresentLogsLeft{0};
    std::atomic<bool> hasPresentCb{false};
    int64_t lastRealPresentQpc = 0;

    // Overlay renderer & comprehensive DX12 telemetry/benchmark engine
    OverlayRenderer overlay;
    TelemetryEngine tele;
    std::atomic<ID3D12Device*> lastFgDevice{nullptr};
    int64_t lastOutPresentQpc = 0;

    // Saved original vtable pointers for realSC & proxySC
    HRESULT (STDMETHODCALLTYPE *origPresent)(IDXGISwapChain*, UINT, UINT) = nullptr;
    HRESULT (STDMETHODCALLTYPE *origPresent1)(IDXGISwapChain1*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*) = nullptr;
    HRESULT (STDMETHODCALLTYPE *origResizeBuffers)(IDXGISwapChain*, UINT, UINT, UINT, DXGI_FORMAT, UINT) = nullptr;
    HRESULT (STDMETHODCALLTYPE *origSetMaxLatency)(IDXGISwapChain2*, UINT) = nullptr;
    HRESULT (STDMETHODCALLTYPE *origResizeBuffers1)(IDXGISwapChain3*, UINT, UINT, UINT, DXGI_FORMAT, UINT, const UINT*, IUnknown* const*) = nullptr;
    void**  hookedRealVt = nullptr;

    HRESULT (STDMETHODCALLTYPE *origProxyPresent)(IDXGISwapChain*, UINT, UINT) = nullptr;
    HRESULT (STDMETHODCALLTYPE *origProxyPresent1)(IDXGISwapChain1*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*) = nullptr;
    void**  hookedProxyVt = nullptr;

    // Temporary hooks for IDXGIFactory2::CreateSwapChainForHwnd and ID3D12Device::CreateCommandQueue
    HRESULT (STDMETHODCALLTYPE *origCreateScForHwnd)(IDXGIFactory2*, IUnknown*, HWND, const DXGI_SWAP_CHAIN_DESC1*, const DXGI_SWAP_CHAIN_FULLSCREEN_DESC*, IDXGIOutput*, IDXGISwapChain1**) = nullptr;
    HRESULT (STDMETHODCALLTYPE *origCreateCommandQueue)(ID3D12Device*, const D3D12_COMMAND_QUEUE_DESC*, REFIID, void**) = nullptr;

    // Persistent thread-safe CL vtable hooks for pass190 multi-t execution (filtered STRICTLY by curDispatchCl!)
    // CRITICAL:
    //   1. Never per-frame VirtualProtect (safe for multi-threaded DX12 games like Cyberpunk 2077).
    //   2. On modern Windows 11 D3D12Core (e.g. Crimson Desert), each ID3D12GraphicsCommandList owns a
    //      per-instance heap vtable copy whose slots point to the SAME underlying Dispatch / SetPipelineState
    //      implementation. We therefore check live vtable slots directly (catching heap-address reuse and
    //      Reset vtable swaps) and ONLY consume an override entry if a genuinely DIFFERENT (origDispatch,
    //      origSetPSO) function pair appears -> zero leak & unlimited SwapChain/CL recreations!
    using PfnClSetPSO     = void (STDMETHODCALLTYPE *)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
    using PfnClDispatch   = void (STDMETHODCALLTYPE *)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
    using PfnClSetCBV     = void (STDMETHODCALLTYPE *)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS);
    using PfnClSetHeaps   = void (STDMETHODCALLTYPE *)(ID3D12GraphicsCommandList*, UINT, ID3D12DescriptorHeap* const*);
    using PfnClSetRootSig = void (STDMETHODCALLTYPE *)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
    using PfnClSetRootTbl = void (STDMETHODCALLTYPE *)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
    using PfnDevCopySimple = void (STDMETHODCALLTYPE *)(ID3D12Device*, UINT, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_TYPE);
    struct ClVtOverride {
        void** vt = nullptr;
        std::atomic<PfnClSetPSO>     origSetPSO{nullptr};
        std::atomic<PfnClDispatch>   origDispatch{nullptr};
        std::atomic<PfnClSetCBV>     origSetCBV{nullptr};
        std::atomic<PfnClSetHeaps>   origSetHeaps{nullptr};
        std::atomic<PfnClSetRootSig> origSetRootSig{nullptr};
        std::atomic<PfnClSetRootTbl> origSetRootTbl{nullptr};
    };
    static constexpr int MAX_CL_VT_OVERRIDES = 32;
    ClVtOverride                 clVtOverrides[MAX_CL_VT_OVERRIDES]{};
    std::atomic<int>             clVtOverrideCount{0};
    std::atomic<uint64_t>        clHookPatchCount{0};
    std::atomic<PfnClSetPSO>     origSetPSO{nullptr};
    std::atomic<PfnClDispatch>   origDispatch{nullptr};
    std::atomic<PfnClSetCBV>     origSetCBV{nullptr};
    std::atomic<PfnClSetHeaps>   origSetHeaps{nullptr};
    std::atomic<PfnClSetRootSig> origSetRootSig{nullptr};
    std::atomic<PfnClSetRootTbl> origSetRootTbl{nullptr};

    struct DevCopyOverride {
        void** vt = nullptr;
        std::atomic<PfnDevCopySimple> orig{nullptr};
    };
    static constexpr int MAX_DEV_COPY_OVERRIDES = 8;
    DevCopyOverride               devCopyOverrides[MAX_DEV_COPY_OVERRIDES]{};
    std::atomic<int>              devCopyOverrideCount{0};
    std::atomic<PfnDevCopySimple> origDevCopySimple{nullptr};
    std::atomic<DWORD>            curDispatchTid{0};
    struct RecentDescCopy { SIZE_T dst; SIZE_T src; UINT num; };
    static constexpr uint32_t RECENT_COPY_CAP = 32u;
    RecentDescCopy       recentCopies[RECENT_COPY_CAP]{};
    uint32_t             recentCopyHead = 0;
    ID3D12DescriptorHeap* curAmdHeaps[2] = {};
    UINT                  curAmdHeapCount = 0;
    SIZE_T                curAmdHeapCpu = 0;
    UINT64                curAmdHeapGpu = 0;
    ID3D12RootSignature*  curAmdRootSig = nullptr;
    UINT64                curAmdRootTbl[4] = {};
    UINT64                curAmdCbv[4] = {};
    bool                  multiDispatchLogged = false;
    bool                  multiFallbackLogged = false;

    std::atomic<ID3D12GraphicsCommandList*> curDispatchCl{nullptr};
    ID3D12PipelineState* curClPso = nullptr;
    int                  curClPassId = -1;
    ID3D12Resource*      curDispatchOut = nullptr;
    int                  curDispatchMult = 2;
    int                  curDispatchSlot = 0;
    bool                 dispatchedExtra = false;

    // HUD-Fix: GPU UI-transfer from G0 (after game presentCallback) onto extra frames G1..G4.
    // Enabled ONLY on games with presentCallback (e.g. Mafia 4) — zero overhead on HUDLess=1 games!
    bool                 hudFixEnabled = true;
    bool                 hudFixFailed = false;
    bool                 hudFixLogged = false;
    bool                 extraUavCapable = false;
    bool                 hudRawUavCapable = false;
    ID3D12Resource*      g0RawRing[RING_SLOTS] = {};
    std::atomic<bool>    g0RawFilled[RING_SLOTS] = {};
    ID3D12Resource*      curHudRaw = nullptr;
    ID3D12Resource*      hudTex = nullptr;
    ID3D12Device*        hudDev = nullptr;
    ID3D12RootSignature* hudRootSig = nullptr;
    ID3D12PipelineState* hudPso = nullptr;
    ID3D12DescriptorHeap* hudHeap = nullptr;
    UINT                 hudDescInc = 0;
    int                  hudDescLayers = 0;

    // Deep Pacing/Content/Scanout Diagnostic (active ONLY when EnablePacingStats=1; zero overhead when off!)
    bool                 pacingDiagEnabled = false;
    struct DiagGpuEntry {
        uint64_t fenceVal;
        int64_t  cpuQpc;
        int      kind;     // 0=R, 1=G0, 2=G1, 3=G2, 4=G3, 5=G4
        int      mult;
        UINT     presCnt;
        UINT     syncRef;
        int64_t  syncQpc;
    };
    static constexpr uint32_t DIAG_GPU_CAP = 256;
    DiagGpuEntry         diagGpuRing[DIAG_GPU_CAP]{};
    std::atomic<uint64_t> diagGpuWrite{0};
    std::atomic<uint64_t> diagGpuRead{0};
    ID3D12Fence*         diagGpuFence = nullptr;
    uint64_t             diagGpuFenceSeq = 0;
    HANDLE               diagGpuEvt = nullptr;
    HANDLE               diagGpuThread = nullptr;
    std::atomic<bool>    diagGpuStop{false};

    ID3D12Resource*      diagPixBuf = nullptr;
    UINT64               diagPixFenceVal = 0;
    int                  diagPixPhase = 0; // 0=idle, 1=Rprev captured, 2=G0(+G1) captured, 3=Rcurr captured (awaiting fence)
    bool                 diagPixHaveG1 = false;
    int                  diagPixMult = 2;
    uint64_t             diagPixCounter = 0;
    uint64_t             diagPixNextBurst = 120;

    // 1-thread pass190 b0 + t1/t2/t3/t7 inspector (EnablePacingStats=1 only)
    ID3D12Device*        diagInspDev = nullptr;
    ID3D12RootSignature* diagInspRs  = nullptr;
    ID3D12PipelineState* diagInspPso = nullptr;
    ID3D12Resource*      diagInspGpu = nullptr;
    ID3D12Resource*      diagInspRb  = nullptr;
    bool                 diagInspFailed = false;
    bool                 diagInspPending = false;
    uint64_t             diagInspSeq = 0;
    uint64_t             diagInspLastDispatchSeq = 0;
    std::atomic<uint64_t> lastFgConfigureTick{0};

    // Automatic broken/black HUDLess watchdog with hysteresis & exact-zero dark-scene protection
    // hudlessGuardStatus: 0=OFF, 1=OK (verified non-black), 2=FALLBACK (switched to presentColor), 3=CHECK, 4=FIX (presentCb HUD-Fix)
    std::atomic<bool>    hudlessCurrentlyAttached{false};
    std::atomic<bool>    rawHudlessAttached{false};
    std::atomic<bool>    autoDisableHudless{false};
    std::atomic<int>     disableHudlessCfg{0}; // 0=auto, 1=force disable, 2=force keep
    std::atomic<int>     hudlessGuardStatus{0};
    bool                 hudlessGuardChecked = false;
    int                  hudlessGuardBlackStreak = 0;
    int                  hudlessGuardOkStreak = 0;
    bool                 hudlessGuardHavePrevFlow = false;
    float                hudlessGuardPrevMaxF = -1.0f;
    float                hudlessGuardPrevF0x = 0.0f;
    int                  hudlessGuardTrips = 0;
    uint64_t             hudlessGuardTripTick = 0;

    // Cross-engine state tracking: explicit FFX transfer function (0=SDR, 1=PQ, 2=scRGB, -1=unknown)
    // and actual DXGI SwapChain buffer count after fallback-aware creation/resize.
    std::atomic<int>     lastKnownTransferFunc{-1};
    std::atomic<UINT>    actualRealBufCount{MIN_REAL_SWAPCHAIN_BUFFERS};
};

static EngineState g_mfg;

static void upgradePacerReset(int level) {
    int cur = g_mfg.requestPacerReset.load(std::memory_order_acquire);
    while (cur < level && !g_mfg.requestPacerReset.compare_exchange_weak(cur, level, std::memory_order_acq_rel, std::memory_order_acquire)) {}
}

static int queryMonitorRefreshHz(HWND hwnd) {
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    HWND targetWnd = hwnd ? hwnd : GetForegroundWindow();
    if (targetWnd) {
        HMONITOR hMon = MonitorFromWindow(targetWnd, MONITOR_DEFAULTTONEAREST);
        if (hMon) {
            MONITORINFOEXW mi{};
            mi.cbSize = sizeof(mi);
            if (GetMonitorInfoW(hMon, &mi)) {
                if (EnumDisplaySettingsExW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm, 0) &&
                    dm.dmDisplayFrequency >= 30 && dm.dmDisplayFrequency <= 1000) {
                    return (int)dm.dmDisplayFrequency;
                }
            }
        }
    }
    if (EnumDisplaySettingsW(nullptr, ENUM_CURRENT_SETTINGS, &dm) &&
        dm.dmDisplayFrequency >= 30 && dm.dmDisplayFrequency <= 1000) {
        return (int)dm.dmDisplayFrequency;
    }
    return 0;
}

static void refreshMonitorHz(HWND hwnd, bool forceLog = false) {
    int hz = queryMonitorRefreshHz(hwnd);
    if (hz <= 0) return;
    int prev = g_mfg.cachedMonitorHz.exchange(hz, std::memory_order_acq_rel);
    if ((forceLog || hz != prev) && g_mfg.log) {
        OverlaySettings snap{};
        { std::lock_guard<std::mutex> lk(g_mfg.cfgMtx); snap = g_mfg.uiCfg; }
        if (snap.vrrMode == VRR_OFF) {
            g_mfg.log("[RDNA-MLFG] MFG: Active display refresh=%d Hz (mode=OFF / UNCAPPED MAX FPS)\n", hz);
        } else {
            int effHz = (snap.vrrMode == VRR_AUTO) ? hz : snap.vrrManualHz;
            double vrrCeil = (double)effHz * 0.965;
            g_mfg.log("[RDNA-MLFG] MFG: Active display refresh=%d Hz (mode=%s, effHz=%d Hz -> VRR ceiling=%.1f FPS, maxBase: 3x=%.1f 4x=%.1f 5x=%.1f 6x=%.1f)\n",
                hz, (snap.vrrMode == VRR_AUTO) ? "AUTO" : "MANUAL", effHz, vrrCeil, vrrCeil / 3.0, vrrCeil / 4.0, vrrCeil / 5.0, vrrCeil / 6.0);
        }
    }
}

// Zero-dependency real-time GPU 3D/Compute utilization probe via gdi32!D3DKMTQueryStatistics.
// Measures exact hardware busy ratio (0.0..1.0) so Dynamic MFG (DFG) knows TRUE uncapped GPU
// performance even when the CPU is sleeping inside VRR cap while the GPU renders in parallel!
static void pollGpuUtil(int64_t nowQpc) {
    if (g_mfg.qpcFreq.QuadPart <= 0) return;
    using PfnD3dkmtQueryStats = LONG (WINAPI *)(void*);
    static PfnD3dkmtQueryStats sQueryStats = nullptr;
    static bool sLoadedFn = false;
    if (!sLoadedFn) {
        sLoadedFn = true;
        HMODULE gdi = GetModuleHandleA("gdi32.dll");
        if (!gdi) gdi = LoadLibraryA("gdi32.dll");
        if (gdi) sQueryStats = (PfnD3dkmtQueryStats)GetProcAddress(gdi, "D3DKMTQueryStatistics");
    }
    if (!sQueryStats) return;

    if (!g_mfg.gpuProbeInitDone) {
        ID3D12Device* dev = g_mfg.presentDev;
        ID3D12Device* tmpDev = nullptr;
        if (!dev && g_mfg.presentQueue) {
            if (SUCCEEDED(g_mfg.presentQueue->GetDevice(IID_PPV_ARGS(&tmpDev)))) dev = tmpDev;
        }
        if (!dev) return; // Wait until presentQueue/presentDev is ready

        g_mfg.gpuAdapterLuid = dev->GetAdapterLuid();
        if (tmpDev) tmpDev->Release();
        g_mfg.gpuProbeInitDone = true;

        alignas(16) uint8_t buf[2048] = {};
        *(uint32_t*)(buf + 0x00) = 0u; // D3DKMT_QUERYSTATISTICS_ADAPTER
        memcpy(buf + 0x04, &g_mfg.gpuAdapterLuid, sizeof(LUID));
        if (sQueryStats(buf) != 0) return;
        uint32_t nodeCnt = *(uint32_t*)(buf + 0x1C);
        if (nodeCnt == 0) return;
        if (nodeCnt > 16) nodeCnt = 16;

        // Self-verify exact QueryNode.NodeId offset (0x320 on Win10/Win11 x64; auto-probes if ever shifted)
        int foundOff = -1;
        auto testNodeOff = [&](int off) -> bool {
            memset(buf, 0, sizeof(buf));
            *(uint32_t*)(buf + 0x00) = 5u; // D3DKMT_QUERYSTATISTICS_NODE
            memcpy(buf + 0x04, &g_mfg.gpuAdapterLuid, sizeof(LUID));
            *(uint32_t*)(buf + off) = 999u; // Invalid node must fail
            if (sQueryStats(buf) == 0) return false;
            memset(buf, 0, sizeof(buf));
            *(uint32_t*)(buf + 0x00) = 5u;
            memcpy(buf + 0x04, &g_mfg.gpuAdapterLuid, sizeof(LUID));
            *(uint32_t*)(buf + off) = 0u; // Node 0 must succeed
            return (sQueryStats(buf) == 0);
        };
        if (testNodeOff(0x320)) {
            foundOff = 0x320;
        } else {
            for (int off = 0x2F0; off <= 0x360; off += 4) {
                if (testNodeOff(off)) { foundOff = off; break; }
            }
        }
        if (foundOff < 0) return;

        g_mfg.gpuNodeCount = nodeCnt;
        g_mfg.gpuNodeIdOffset = foundOff;
        g_mfg.gpuPrevPollQpc = nowQpc;

        // Baseline sample: global Node 0 (Primary 3D Engine) + per-process nodes (3D + Async Compute)
        memset(buf, 0, sizeof(buf));
        *(uint32_t*)(buf + 0x00) = 5u;
        memcpy(buf + 0x04, &g_mfg.gpuAdapterLuid, sizeof(LUID));
        *(uint32_t*)(buf + foundOff) = 0u;
        if (sQueryStats(buf) == 0) g_mfg.gpuPrevNode0Rt = *(int64_t*)(buf + 0x18);

        HANDLE hCurProc = GetCurrentProcess();
        for (uint32_t n = 0; n < nodeCnt; ++n) {
            memset(buf, 0, sizeof(buf));
            *(uint32_t*)(buf + 0x00) = 6u; // D3DKMT_QUERYSTATISTICS_PROCESS_NODE
            memcpy(buf + 0x04, &g_mfg.gpuAdapterLuid, sizeof(LUID));
            memcpy(buf + 0x10, &hCurProc, sizeof(HANDLE));
            *(uint32_t*)(buf + foundOff) = n;
            g_mfg.gpuPrevProcNodeRt[n] = (sQueryStats(buf) == 0) ? *(int64_t*)(buf + 0x18) : 0;
        }

        g_mfg.gpuProbeReady = true;
        g_mfg.gpuProbeSamples = 0;
        g_mfg.gpuActiveNodeMask = 0;
        g_mfg.gpuPollCycle = 0;
        if (g_mfg.log) {
            g_mfg.log("[RDNA-MLFG] DFG: GPU utilization probe ACTIVE (D3DKMT nodes=%u, nodeOff=0x%X)\n",
                nodeCnt, foundOff);
        }
        return;
    }

    if (!g_mfg.gpuProbeReady) return;
    const double dtSec = double(nowQpc - g_mfg.gpuPrevPollQpc) / double(g_mfg.qpcFreq.QuadPart);
    if (dtSec < 0.20) return; // Sample every 200 ms (~5 Hz, negligible overhead)
    g_mfg.gpuPrevPollQpc = nowQpc;
    if (dtSec > 5.0) {
        // Re-baseline running-time counters after long pause / Alt-Tab so the next poll
        // does not compute a multi-second delta over 200 ms and falsely spike GPU util to 100%.
        alignas(16) uint8_t reBuf[2048] = {};
        *(uint32_t*)(reBuf + 0x00) = 5u;
        memcpy(reBuf + 0x04, &g_mfg.gpuAdapterLuid, sizeof(LUID));
        *(uint32_t*)(reBuf + g_mfg.gpuNodeIdOffset) = 0u;
        if (sQueryStats(reBuf) == 0) {
            g_mfg.gpuPrevNode0Rt = *(int64_t*)(reBuf + 0x18);
        }
        HANDLE hCurProcRe = GetCurrentProcess();
        for (uint32_t n = 0; n < g_mfg.gpuNodeCount; ++n) {
            memset(reBuf, 0, sizeof(reBuf));
            *(uint32_t*)(reBuf + 0x00) = 6u;
            memcpy(reBuf + 0x04, &g_mfg.gpuAdapterLuid, sizeof(LUID));
            memcpy(reBuf + 0x10, &hCurProcRe, sizeof(HANDLE));
            *(uint32_t*)(reBuf + g_mfg.gpuNodeIdOffset) = n;
            if (sQueryStats(reBuf) == 0) {
                g_mfg.gpuPrevProcNodeRt[n] = *(int64_t*)(reBuf + 0x18);
            }
        }
        return;
    }

    const double dt100ns = dtSec * 1e7; // RunningTime is in 100-ns units
    alignas(16) uint8_t buf[2048] = {};
    double maxUtil = 0.0;

    // 1. Global Node 0 (Primary 3D Graphics Engine) — captures GPU 3D load including any background compositor/capture load
    *(uint32_t*)(buf + 0x00) = 5u;
    memcpy(buf + 0x04, &g_mfg.gpuAdapterLuid, sizeof(LUID));
    *(uint32_t*)(buf + g_mfg.gpuNodeIdOffset) = 0u;
    if (sQueryStats(buf) == 0) {
        int64_t rt = *(int64_t*)(buf + 0x18);
        int64_t dRt = rt - g_mfg.gpuPrevNode0Rt;
        g_mfg.gpuPrevNode0Rt = rt;
        if (dRt > 0) {
            double u = (double)dRt / dt100ns;
            if (u > maxUtil) maxUtil = u;
        }
    }

    // 2. Current process across active GPU nodes (captures Async Compute / MLFG compute engines while skipping idle nodes)
    HANDLE hCurProc = GetCurrentProcess();
    const uint32_t cycle = g_mfg.gpuPollCycle++;
    const bool inWarmup = (cycle < 5u);
    const bool rescanAll = inWarmup || ((cycle % 25u) == 0u);
    const uint32_t prevMask = g_mfg.gpuActiveNodeMask;
    const uint32_t queryMask = rescanAll
        ? ((g_mfg.gpuNodeCount >= 32u) ? 0xFFFFFFFFu : ((1u << g_mfg.gpuNodeCount) - 1u))
        : (prevMask ? prevMask : 1u);
    for (uint32_t n = 0; n < g_mfg.gpuNodeCount; ++n) {
        const uint32_t bit = 1u << n;
        if ((queryMask & bit) == 0u) continue;
        memset(buf, 0, sizeof(buf));
        *(uint32_t*)(buf + 0x00) = 6u;
        memcpy(buf + 0x04, &g_mfg.gpuAdapterLuid, sizeof(LUID));
        memcpy(buf + 0x10, &hCurProc, sizeof(HANDLE));
        *(uint32_t*)(buf + g_mfg.gpuNodeIdOffset) = n;
        if (sQueryStats(buf) == 0) {
            int64_t rt = *(int64_t*)(buf + 0x18);
            int64_t dRt = rt - g_mfg.gpuPrevProcNodeRt[n];
            g_mfg.gpuPrevProcNodeRt[n] = rt;
            if (dRt > 0) {
                g_mfg.gpuActiveNodeMask |= bit;
                if (inWarmup || (prevMask & bit) != 0u) {
                    double u = (double)dRt / dt100ns;
                    if (u > maxUtil) maxUtil = u;
                }
            }
        }
    }

    const double clampedUtil = std::clamp(maxUtil, 0.02, 1.0);
    if (g_mfg.gpuProbeSamples == 0) {
        g_mfg.emaGpuUtil = clampedUtil;
    } else {
        const double alpha = (clampedUtil > g_mfg.emaGpuUtil) ? 0.35 : 0.20;
        g_mfg.emaGpuUtil = g_mfg.emaGpuUtil * (1.0 - alpha) + clampedUtil * alpha;
    }
    g_mfg.gpuProbeSamples++;
    g_mfg.liveGpuUtilPct.store((float)(g_mfg.emaGpuUtil * 100.0), std::memory_order_relaxed);
}

// Called directly from ANY of the 5 AMD Interpolation Thread pacer copies once per base frame!
// Guarantees:
//   1. True uniform 1/N frame spacing:
//        2x:   delay[0]=1/2, delay[1]=1/2 (100% stock AMD)
//        3x:   delay[0]=1/3, delay[1]=2/3 -> R->G0->G1->R spaced 1/3 each
//        4x-6x: delay[0]=1/N, delay[1]=(N-1)/N -> equal 1/N spacing across R->G0..G_{N-2}->R
//   2. Zero-stall, zero-FIFO-wipe instant reset of AMD's 10-frame rolling-average ring when recovering from a lock/hitch!
static uint32_t handleAmdPacerHookImpl(
    int64_t   halfDelta,
    uint32_t* pRingAndCnt,
    int64_t*  outDelay0,
    int64_t*  outDelay1)
{
    uint64_t hits = g_mfg.pacerHookHits.fetch_add(1, std::memory_order_relaxed) + 1;
    if (hits == 1 && g_mfg.log) {
        g_mfg.log("[RDNA-MLFG] MFG: Uniform 1/N AMD pacer hook ACTIVE (first hit, halfDelta=%lld)\n", (long long)halfDelta);
    }

    const int req = g_mfg.requestPacerReset.exchange(0, std::memory_order_acq_rel);
    const int64_t slowHalfThresh = (g_mfg.qpcFreq.QuadPart * 115LL) / 10000LL; // 11.5 ms (< 43.5 Base FPS)
    if (req == 2) {
        if (pRingAndCnt) {
            pRingAndCnt[0] = 0; // ringIdx = 0
            pRingAndCnt[1] = 0; // sampleCount = 0
        }
        g_mfg.pacerPrevQpc = 0;
        g_mfg.pacerRingIdx = 0;
        g_mfg.pacerRingCount = 0;
        g_mfg.pacerLastBaseT = 0;
        g_mfg.pacerLastNetPhaseShiftT = 0;
        g_mfg.pacerDecayStreak = 0;
        g_mfg.emaG0GpuLagMs.store(0.0f, std::memory_order_relaxed);
        g_mfg.emaG1GpuLagMs.store(0.0f, std::memory_order_relaxed);
        *outDelay0 = 0;
        *outDelay1 = 0;
        g_mfg.amdBaseTicks.store(0, std::memory_order_release);
        g_mfg.amdStepTicks.store(0, std::memory_order_release);
        g_mfg.amdDelay1Ticks.store(0, std::memory_order_release);
        g_mfg.pacerResetCount.fetch_add(1, std::memory_order_relaxed);
        return 1; // Trampoline zeroes cached esi (ringIdx) & edi (halfDelta)!
    }

    // Lock-step exact per-frame multiplier from FIFO + live FIFO depth for GPU-phase headroom check
    int mult = g_mfg.multiplier.load(std::memory_order_acquire);
    size_t pacerFifoSize = 0;
    {
        std::lock_guard<std::mutex> qlk(g_mfg.queueMtx);
        pacerFifoSize = g_mfg.presentQueueFifo.size();
        for (const auto& e : g_mfg.presentQueueFifo) {
            if (e.isGenerated && e.mult >= 2 && e.mult <= 6) {
                mult = e.mult;
                break;
            }
        }
    }

    const double qpcMs = (g_mfg.qpcFreq.QuadPart > 0) ? ((double)g_mfg.qpcFreq.QuadPart / 1000.0) : 1.0;
    const double targetOut = g_mfg.activeTargetOutFps.load(std::memory_order_relaxed);
    const bool vrrCapped = (targetOut >= 30.0);
    const double vrrFloorMs = vrrCapped ? std::clamp((1000.0 * (double)mult) / targetOut, 3.0, 120.0) : 0.0;
    const int64_t vrrFloorTicks = (int64_t)(vrrFloorMs * qpcMs);
    const int64_t loTicks = (int64_t)(3.0 * qpcMs);
    const int64_t hiTicks = (int64_t)(125.0 * qpcMs);

    uint32_t didAmdReset = 0;
    if (req == 1 || g_mfg.pacerLastMult != mult) {
        g_mfg.pacerRingIdx = 0;
        g_mfg.pacerRingCount = 0;
        g_mfg.pacerPrevQpc = 0;
        g_mfg.pacerLastBaseT = 0;
        g_mfg.pacerLastNetPhaseShiftT = 0;
        g_mfg.pacerDecayStreak = 0;
        g_mfg.pacerLastMult = mult;
        g_mfg.emaG0GpuLagMs.store(0.0f, std::memory_order_relaxed);
        g_mfg.emaG1GpuLagMs.store(0.0f, std::memory_order_relaxed);
        if (req == 1 && halfDelta > slowHalfThresh) {
            if (pRingAndCnt) {
                pRingAndCnt[0] = 0;
                pRingAndCnt[1] = 0;
            }
            g_mfg.pacerResetCount.fetch_add(1, std::memory_order_relaxed);
            didAmdReset = 1;
        }
    }

    // Measure TRUE uncorrupted MLFG-to-MLFG base frame period directly on AMD's Pacer Thread!
    // (Disassembly at 0xD0F1..0xD113 proves AMD's %rdi = avg*0.5 - stddev*kVar - safetyOffset,
    //  which shrinks by 40-65% on RDNA 2 under frametime variance and crushed subDt to 0.00-0.15 ms!)
    int64_t trueBaseT = 0;
    const int64_t prevNetPhaseShiftT = g_mfg.pacerLastNetPhaseShiftT;
    g_mfg.pacerLastNetPhaseShiftT = 0;
    if (g_mfg.qpcFreq.QuadPart > 0) {
        LARGE_INTEGER pNow{};
        QueryPerformanceCounter(&pNow);
        const int64_t rawDtP = (g_mfg.pacerPrevQpc > 0) ? (pNow.QuadPart - g_mfg.pacerPrevQpc) : 0;
        g_mfg.pacerPrevQpc = pNow.QuadPart;
        // Strip our own intentional GPU-phase shift overshoot so baseT NEVER ratchets upward!
        const int64_t dtP = (prevNetPhaseShiftT > 0 && rawDtP > loTicks + prevNetPhaseShiftT)
            ? (rawDtP - prevNetPhaseShiftT) : rawDtP;
        if (dtP >= loTicks && dtP <= hiTicks) {
            int64_t sampleT = dtP;
            const bool aboveVrr = (!vrrCapped) || (g_mfg.pacerLastBaseT > vrrFloorTicks + (int64_t)(0.5 * qpcMs));
            const float gpuPctNow = g_mfg.liveGpuUtilPct.load(std::memory_order_relaxed);
            const float origProxyNow = g_mfg.atomicOrigProxyMs.load(std::memory_order_relaxed);
            const bool haveGpuNow = g_mfg.gpuProbeReady && (g_mfg.gpuProbeSamples >= 2) && (gpuPctNow > 1.0f);
            // Unwind both genuine scene speedups (>4.5% faster) AND true self-sustaining Presenter ratchet traps
            // (where origProxyPresent actually blocks >= 6 ms waiting on Presenter while GPU has headroom).
            // Never fire on steady CPU/GPU-limited frames where origProxyNow < 6 ms (effBaseT = 99.0% would
            // otherwise cause false -6..-10% sawtooth unwinds every few frames, e.g. 282x in Cyberpunk 2077!).
            if (aboveVrr && g_mfg.pacerLastBaseT > loTicks) {
                const bool al2Active     = (g_mfg.antiLag2TagCount.load(std::memory_order_relaxed) > 0);
                const bool fastSpeedup   = (dtP < (g_mfg.pacerLastBaseT * 955LL) / 1000LL);
                const bool proxyBlocked  = (origProxyNow >= 6.0f) && (!al2Active || origProxyNow >= 14.0f);
                const bool ratchetLocked = proxyBlocked &&
                    (!haveGpuNow || gpuPctNow < 86.0f) &&
                    (dtP <= (g_mfg.pacerLastBaseT * 1008LL) / 1000LL);
                if (fastSpeedup || ratchetLocked) {
                    g_mfg.pacerDecayStreak += 2; // unwinds in 4 consecutive frames (~150ms)
                } else {
                    g_mfg.pacerDecayStreak = 0;
                }
            } else {
                g_mfg.pacerDecayStreak = 0;
            }
            if (g_mfg.pacerDecayStreak >= 8) {
                const int64_t pullPct = (origProxyNow >= 6.0f && haveGpuNow && gpuPctNow < 78.0f) ? 90LL : 94LL;
                int64_t pullT = std::clamp((g_mfg.pacerLastBaseT * pullPct) / 100LL, std::max(loTicks, vrrFloorTicks), hiTicks);
                if (origProxyNow < 6.0f && dtP > pullT) pullT = dtP; // on genuine speedup, never undershoot real dtP
                sampleT = pullT;
                for (int i = 0; i < g_mfg.pacerRingCount; ++i) {
                    if (g_mfg.pacerRing[i] > pullT) g_mfg.pacerRing[i] = pullT;
                }
                g_mfg.pacerDecayStreak = 4;
                g_mfg.ratchetUnwindCount.fetch_add(1, std::memory_order_relaxed);
            }
            g_mfg.pacerRing[g_mfg.pacerRingIdx] = sampleT;
            g_mfg.pacerRingIdx = (g_mfg.pacerRingIdx + 1) % 10;
            if (g_mfg.pacerRingCount < 10) g_mfg.pacerRingCount++;
        } else if (dtP > hiTicks) {
            // Long pause/loading screen: reset ring cleanly like AMD's 0.10f gate
            g_mfg.pacerRingIdx = 0;
            g_mfg.pacerRingCount = 0;
            g_mfg.pacerLastBaseT = 0;
            g_mfg.pacerDecayStreak = 0;
        }
        const int rCnt = std::clamp(g_mfg.pacerRingCount, 0, 10);
        if (rCnt >= 2) {
            int64_t sum = 0, mn = g_mfg.pacerRing[0], mx = g_mfg.pacerRing[0];
            for (int i = 0; i < rCnt; ++i) {
                int64_t v = g_mfg.pacerRing[i];
                sum += v;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if (rCnt >= 6) {
                trueBaseT = (sum - mn - mx) / (int64_t)(rCnt - 2); // outlier-immune trimmed mean
            } else {
                // Blend early post-switch samples with game EMA so a single short frame after mode switch
                // can never collapse baseT (e.g. 22.8ms -> 16.9ms -> 9.5ms dtR2G0 spike).
                const double earlySeedMs = std::clamp(g_mfg.emaGameBaseDtMs.load(std::memory_order_relaxed), 3.0, 120.0);
                const int64_t earlySeedT = std::max(vrrFloorTicks, (int64_t)(earlySeedMs * qpcMs));
                const int64_t ringMeanT  = sum / (int64_t)rCnt;
                trueBaseT = (ringMeanT * (int64_t)rCnt + earlySeedT * 2LL) / (int64_t)(rCnt + 2);
            }
        }
    }

    const double seedMs = std::clamp(g_mfg.emaGameBaseDtMs.load(std::memory_order_relaxed), 3.0, 120.0);
    int64_t baseT = (trueBaseT > 0) ? trueBaseT : std::max(vrrFloorTicks, (int64_t)(seedMs * qpcMs));
    baseT = std::clamp(baseT, std::max(loTicks, vrrFloorTicks), hiTicks);
    g_mfg.pacerLastBaseT = baseT;

    if (mult >= 2 && mult <= 6) {
        // Drive AMD's native delay[0] & delay[1] sleeps OUTSIDE the R_n lock for ALL FG modes (2x..6x):
        //   - At VRR ceiling: 99.2% leaves ~0.14 ms margin so R_n always frees proxy buffer before next VRR tick.
        //   - Above VRR ceiling / VRR OFF / 360Hz GPU-bound: 99.0% minimizes systematic dtR2G0 undershoot on 5x/6x
        //     while keeping pipeline full (fifo=2) and preventing upward ratchet.
        //   - GPU-Phase Alignment (3x..6x): On Async=OFF titles (e.g. Ghost of Tsushima), 99.2%/99.0% forward drift
        //     can pin Presenter right against proxySC->Present() wake-up while GPU is still 2-4 ms behind finishing
        //     Render+MLFG, causing G0 to stall on m_interpolationFence (gpuDt=6.8ms) and G1 to clump onto G0 (1.1ms)!
        //     When G0 GPU lag exceeds baseline G1 lag AND origProxyPresent is non-blocking (<2.5ms), gently nudge
        //     Presenter phase later (uniformly across all N sub-frames) so G0 lands right on GPU completion (~0.7ms)
        //     and every sub-frame scans out evenly!
        const bool atVrrCeiling = vrrCapped && (baseT <= vrrFloorTicks + (int64_t)(0.5 * qpcMs));
        const int64_t effBaseT  = atVrrCeiling ? ((baseT * 992LL) / 1000LL) : ((baseT * 990LL) / 1000LL);
        int64_t phaseAddT = 0;
        if (mult >= 3 && qpcMs > 0.0) {
            // Check true Presenter FIFO headroom (<= 2 entries = <= 1 base frame queued) rather than origProxyMs alone,
            // because native Radeon Anti-Lag 2 inserts its own pacing wait inside origProxyPresent (3-15 ms)!
            const float origProxyCur = g_mfg.atomicOrigProxyMs.load(std::memory_order_relaxed);
            const bool hasPhaseRoom = (pacerFifoSize <= 2u) || (origProxyCur < 2.5f);
            if (hasPhaseRoom) {
                const double g0Lag = (double)g_mfg.emaG0GpuLagMs.load(std::memory_order_relaxed);
                const double g1Lag = (double)g_mfg.emaG1GpuLagMs.load(std::memory_order_relaxed);
                const double refLag = (mult >= 4 && g1Lag > 0.05) ? std::clamp(g1Lag, 0.30, 1.00) : 0.65;
                const double excessLag = std::max(0.0, g0Lag - refLag);
                if (excessLag > 0.35) {
                    const double baseMsNow = (double)baseT / qpcMs;
                    const double addMs = std::min(excessLag * 0.30, std::min(1.10, baseMsNow * 0.08));
                    phaseAddT = (int64_t)(addMs * qpcMs);
                }
            }
        }
        const int64_t pacedBaseT = effBaseT + phaseAddT;
        const int64_t stepT      = std::max<int64_t>(1, pacedBaseT / (int64_t)mult);
        int64_t compT = 0;
        if (!atVrrCeiling && mult >= 5) {
            const double mlfgMs = (double)g_mfg.tele.gpuTs.liveMlfgGpuMs.load(std::memory_order_relaxed);
            if (mlfgMs > 4.0) {
                const int64_t g0FloorT = (int64_t)(mlfgMs * 0.65 * qpcMs);
                if (g0FloorT > stepT) {
                    compT = std::min<int64_t>(g0FloorT - stepT, (int64_t)(1.4 * qpcMs));
                }
            }
        }
        const int64_t minD1T   = (int64_t)(mult - 1) * std::max<int64_t>(1, (int64_t)(1.0 * qpcMs));
        const int64_t d1T      = std::max<int64_t>(minD1T, pacedBaseT - stepT - compT);
        g_mfg.pacerLastNetPhaseShiftT = std::max<int64_t>(0, (stepT + d1T) - baseT);
        const int64_t subStepT = std::max<int64_t>(1, d1T / (int64_t)(mult - 1));
        g_mfg.amdBaseTicks.store(pacedBaseT, std::memory_order_release);
        g_mfg.amdStepTicks.store(subStepT, std::memory_order_release);
        g_mfg.amdDelay1Ticks.store(d1T, std::memory_order_release);
        *outDelay0 = stepT;
        *outDelay1 = d1T;
    } else {
        // Fallback for non-FG / unexpected multiplier
        g_mfg.amdBaseTicks.store(baseT, std::memory_order_release);
        g_mfg.amdStepTicks.store(halfDelta, std::memory_order_release);
        g_mfg.amdDelay1Ticks.store(halfDelta, std::memory_order_release);
        *outDelay0 = halfDelta;
        *outDelay1 = halfDelta;
    }
    return didAmdReset;
}

static bool installAmdPacerHook(HMODULE origDll) {
    if (!origDll || g_mfg.pacerHookActive) return g_mfg.pacerHookActive;

    struct PacerSiteSpec {
        uint32_t patchRva;
        uint32_t retRva;
        int32_t  ringOff;     // [rbp + ringOff] = ringIdx, [rbp + ringOff + 4] = sampleCount
        int32_t  d0Off;       // [rbp + d0Off]   = delay[0]
        int32_t  d1Off;       // [rbp + d1Off]   = delay[1]
        bool     callEnterCS; // true if 14-byte patch overwrites call [IAT EnterCriticalSection @ +0x116128]
        uint8_t  sig[14];
    };

    // All 5 compiled FrameInterpolationSwapChainDX12 pacer thread copies inside official AMD FSR 4.0.2 DLL:
    static const PacerSiteSpec kSites[5] = {
        { 0x00D117u, 0x00D125u,  0x0B0, -0x18,  0x038, true,
          {0x48,0x89,0x7D,0xE8, 0x48,0x89,0x7D,0x38, 0xFF,0x15,0x03,0x90,0x10,0x00} },
        { 0x00F836u, 0x00F844u,  0x230,  0x0E8, 0x1B8, false,
          {0x48,0x89,0xBD,0xE8,0x00,0x00,0x00, 0x48,0x89,0xBD,0xB8,0x01,0x00,0x00} },
        { 0x00FE26u, 0x00FE34u,  0x230,  0x0E8, 0x1B8, false,
          {0x48,0x89,0xBD,0xE8,0x00,0x00,0x00, 0x48,0x89,0xBD,0xB8,0x01,0x00,0x00} },
        { 0x0103D7u, 0x0103E5u,  0x0B0, -0x18,  0x038, true,
          {0x48,0x89,0x7D,0xE8, 0x48,0x89,0x7D,0x38, 0xFF,0x15,0x43,0x5D,0x10,0x00} },
        { 0x0FF3F6u, 0x0FF404u,  0x0D0, -0x18,  0x040, true,
          {0x48,0x89,0x7D,0xE8, 0x48,0x89,0x7D,0x40, 0xFF,0x15,0x24,0x6D,0x01,0x00} },
    };

    uint8_t* trampPage = (uint8_t*)VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    if (!trampPage) return false;

    const uint64_t fnAddr  = (uint64_t)(uintptr_t)&handleAmdPacerHookImpl;
    const uint64_t iatAddr = (uint64_t)(uintptr_t)((uint8_t*)origDll + 0x116128);
    int patchedCount = 0;

    for (int i = 0; i < 5; ++i) {
        const auto& sp = kSites[i];
        uint8_t* site = (uint8_t*)origDll + sp.patchRva;
        if (memcmp(site, sp.sig, 14) != 0) continue;

        uint8_t* tramp = trampPage + (size_t)i * 128u;
        uint8_t* p = tramp;
        auto emitBytes = [&](const std::initializer_list<uint8_t>& bs) {
            for (uint8_t b : bs) *p++ = b;
        };
        auto emitI32 = [&](int32_t v) { memcpy(p, &v, 4); p += 4; };
        auto emitU64 = [&](uint64_t v) { memcpy(p, &v, 8); p += 8; };

        const uint64_t retAddr = (uint64_t)(uintptr_t)((uint8_t*)origDll + sp.retRva);

        // All 5 sites have 16-byte aligned RSP (sub rsp, 0xXX8 after 2 pushes) and live rbx/rbp/rsi/rdi/r12-r15!
        emitBytes({0x48, 0x83, 0xEC, 0x30});             // sub rsp, 0x30 (keep 16B align + 32B shadow)
        emitBytes({0x48, 0x89, 0xF9});                   // mov rcx, rdi (arg1 = halfDelta)
        emitBytes({0x48, 0x8D, 0x95}); emitI32(sp.ringOff); // lea rdx, [rbp + ringOff] (arg2 = &ringIdx)
        emitBytes({0x4C, 0x8D, 0x85}); emitI32(sp.d0Off);   // lea r8,  [rbp + d0Off]   (arg3 = &delay[0])
        emitBytes({0x4C, 0x8D, 0x8D}); emitI32(sp.d1Off);   // lea r9,  [rbp + d1Off]   (arg4 = &delay[1])
        emitBytes({0x48, 0xB8}); emitU64(fnAddr);        // mov rax, &handleAmdPacerHookImpl
        emitBytes({0xFF, 0xD0});                         // call rax
        emitBytes({0x85, 0xC0});                         // test eax, eax
        emitBytes({0x74, 0x04});                         // jz +4 (.no_reset)
        emitBytes({0x31, 0xF6});                         // xor esi, esi (reset cached ringIdx = 0)
        emitBytes({0x31, 0xFF});                         // xor edi, edi (reset cached halfDelta = 0)
        // .no_reset:
        emitBytes({0x48, 0x83, 0xC4, 0x30});             // add rsp, 0x30
        emitBytes({0x48, 0x89, 0xD9});                   // mov rcx, rbx (arg1 = CriticalSection*)
        if (sp.callEnterCS) {
            emitBytes({0x48, 0xB8}); emitU64(iatAddr);   // mov rax, &IAT[EnterCriticalSection]
            emitBytes({0xFF, 0x10});                     // call qword ptr [rax]
        }
        emitBytes({0x48, 0xB8}); emitU64(retAddr);       // mov rax, origDll + retRva
        emitBytes({0xFF, 0xE0});                         // jmp rax

        DWORD oldP = 0;
        if (VirtualProtect(site, 16, PAGE_EXECUTE_READWRITE, &oldP)) {
            uint8_t jmp[14] = {0xFF, 0x25, 0x00, 0x00, 0x00, 0x00};
            uint64_t trampAddr = (uint64_t)(uintptr_t)tramp;
            memcpy(jmp + 6, &trampAddr, 8);
            memcpy(site, jmp, 14);
            VirtualProtect(site, 16, oldP, &oldP);
            FlushInstructionCache(GetCurrentProcess(), site, 16);
            patchedCount++;
        }
    }

    DWORD oldTp = 0;
    VirtualProtect(trampPage, 4096, PAGE_EXECUTE_READ, &oldTp);
    FlushInstructionCache(GetCurrentProcess(), trampPage, 4096);

    g_mfg.pacerHookActive = (patchedCount > 0);
    if (g_mfg.log) {
        g_mfg.log("[RDNA-MLFG] Patched MLFG 4.0.2 uniform 1/N pacer & zero-stall reset hook (%d/5 SwapChain copies) -> %s\n",
            patchedCount, g_mfg.pacerHookActive ? "OK" : "FALLBACK");
    }
    return g_mfg.pacerHookActive;
}

// Official AMD Anti-Lag 2 SwapChain PrivateData GUID ({5083AE5B-8070-4FCA-8EE5-3582DD367D13}):
// AMD's Presenter Thread tags G0 as INTERPOLATED (0x0C) via IAmdExtD3DAntiLag before realSC->Present().
// In 3x/4x MFG, we emit 1 or 2 additional interpolated sub-frames (G1, G2) inside that hook; tagging each
// extra sub-frame with the exact same 0x0C INTERPOLATED packet prevents Radeon Anti-Lag 2 from miscounting
// G1/G2 as REAL frames and sleeping the game thread for 158..198 ms!
static const GUID kAmdAntiLag2PrivateDataGuid = {
    0x5083AE5B, 0x8070, 0x4FCA, { 0x8E, 0xE5, 0x35, 0x82, 0xDD, 0x36, 0x7D, 0x13 }
};

struct AmdAntiLag2PrivateData {
    void*   pCtx;
    uint8_t enabled;
    uint8_t pad[7];
};

static void* resolveAmdAntiLag2Ext(IDXGISwapChain* sc) {
    if (!sc) return nullptr;
    const uint64_t nowTick = GetTickCount64();
    if (sc == g_mfg.al2NegCachedSc && (nowTick - g_mfg.al2NegProbeTick) < 1000ULL) {
        return nullptr;
    }
    AmdAntiLag2PrivateData data{};
    UINT sz = sizeof(data);
    HRESULT hrPd = sc->GetPrivateData(kAmdAntiLag2PrivateDataGuid, &sz, &data);
    if (SUCCEEDED(hrPd) && sz >= 9 && data.enabled && data.pCtx) {
        g_mfg.al2NegCachedSc = nullptr;
        g_mfg.al2NegProbeTick = 0;
        static std::atomic<bool> sTeleNotified{false};
        if (!sTeleNotified.exchange(true, std::memory_order_relaxed)) {
            g_mfg.tele.onAntiLag2Detected();
        }
        return *(void* const*)data.pCtx;
    }
    g_mfg.al2NegCachedSc = sc;
    g_mfg.al2NegProbeTick = nowTick;
    static std::atomic<bool> sLoggedMiss{false};
    if (!sLoggedMiss.exchange(true, std::memory_order_relaxed) && g_mfg.log) {
        g_mfg.log("[RDNA-MLFG] MFG: Anti-Lag 2 PrivateData not active on SwapChain (hr=0x%08lX sz=%u en=%u ctx=%p)\n",
            hrPd, sz, (unsigned)data.enabled, data.pCtx);
    }
    return nullptr;
}

static void markAmdAntiLag2Ext(void* pExt, bool isInterpolated) {
    if (!pExt) return;
    alignas(16) uint8_t pkt[0xB0] = {};
    *(uint32_t*)(pkt + 0x00) = 0xB0u;
    *(uint32_t*)(pkt + 0x04) = 2u;
    *(uint32_t*)(pkt + 0x08) = isInterpolated ? 0x0Cu : 0x04u; // (isGen << 3) | 4
    using PfnMark = HRESULT (STDMETHODCALLTYPE*)(void*, void*);
    void** vt = *(void***)pExt;
    if (vt && vt[3]) {
        HRESULT hr = ((PfnMark)vt[3])(pExt, pkt);
        uint64_t cnt = g_mfg.antiLag2TagCount.fetch_add(1, std::memory_order_relaxed) + 1;
        if (cnt == 1) {
            g_mfg.tele.onAntiLag2Detected();
            if (g_mfg.log) {
                g_mfg.log("[RDNA-MLFG] MFG: Detected AMD Anti-Lag 2 on SwapChain (ext=%p hr=0x%08lX) -> tagging G1..G4 INTERPOLATED (0x0C) only (AMD tags R_n REAL 0x04 once)!\n", pExt, hr);
            }
        }
    }
}

static void initEngine(
    LogFn logFn, const std::string& iniPath, const OverlaySettings& initialCfg,
    const std::string& dllDir = "", const std::string& localDir = "", const std::string& exePath = "",
    const char* version = "1.5.5.7", bool enableTelemetry = true, bool enableGpuTimestamps = true,
    bool blockInputInMenu = true, bool enablePacingDiag = false)
{
    g_mfg.log = logFn;
    g_mfg.iniPath = iniPath;
    g_mfg.pacingDiagEnabled = enablePacingDiag;
    g_mfg.hudFixEnabled = (GetPrivateProfileIntA("Settings", "HudFix", 1, iniPath.c_str()) != 0);
    g_mfg.highPrioPresentQueue = (GetPrivateProfileIntA("Settings", "HighPriorityPresentQueue", 1, iniPath.c_str()) != 0);
    g_mfg.tearFreeMailbox.store(GetPrivateProfileIntA("Settings", "TearFree", 0, iniPath.c_str()) != 0, std::memory_order_release);
    if (g_mfg.log) {
        g_mfg.log("[RDNA-MLFG] MFG Options: HighPriorityPresentQueue=%d TearFree=%d\n",
            g_mfg.highPrioPresentQueue ? 1 : 0,
            g_mfg.tearFreeMailbox.load(std::memory_order_relaxed) ? 1 : 0);
    }
    g_mfg.overlay.setInputBlockEnabled(blockInputInMenu);
    {
        char kbuf[32] = {};
        if (GetEnvironmentVariableA("MLFG_MENU_KEY", kbuf, sizeof(kbuf)) == 0) {
            GetPrivateProfileStringA("Settings", "MenuKey", "Home", kbuf, sizeof(kbuf), iniPath.c_str());
        }
        g_mfg.overlay.setMenuHotkey(kbuf);
        char fbuf[32] = {};
        if (GetEnvironmentVariableA("MLFG_FPS_KEY", fbuf, sizeof(fbuf)) == 0) {
            GetPrivateProfileStringA("Settings", "FpsCounterKey", "PageUp", fbuf, sizeof(fbuf), iniPath.c_str());
        }
        char ebuf[16] = {};
        bool startFps = false;
        if (GetEnvironmentVariableA("MLFG_FPS_COUNTER", ebuf, sizeof(ebuf)) > 0) {
            startFps = (atoi(ebuf) != 0 || _stricmp(ebuf, "true") == 0 || _stricmp(ebuf, "on") == 0);
        } else {
            startFps = (GetPrivateProfileIntA("Settings", "FpsCounter", 0, iniPath.c_str()) != 0);
        }
        g_mfg.overlay.setFpsCounterHotkey(fbuf, startFps);
    }
    OverlaySettings cfg = initialCfg;
    if (cfg.selectedMode != MODE_DFG && (cfg.selectedMode < 2 || cfg.selectedMode > 6)) cfg.selectedMode = 2;
    if (cfg.vrrMode < VRR_MANUAL || cfg.vrrMode > VRR_OFF) cfg.vrrMode = VRR_AUTO;
    cfg.vrrManualHz  = std::clamp(cfg.vrrManualHz, 30, 600);
    cfg.dfgTargetFps = std::clamp(cfg.dfgTargetFps, 40, 600);
    cfg.rdna2Int8    = std::clamp(cfg.rdna2Int8, 0, 3);
    if (cfg.neuralScale != 50 && cfg.neuralScale != 75) cfg.neuralScale = 0;
    cfg.overlayTheme = std::clamp(cfg.overlayTheme, 0, OVERLAY_THEME_COUNT - 1);
    {
        std::lock_guard<std::mutex> lk(g_mfg.cfgMtx);
        g_mfg.uiCfg = cfg;
    }
    g_mfg.activeRdna2Int8.store(cfg.rdna2Int8, std::memory_order_release);
    g_mfg.activeNeuralScalePct.store(cfg.neuralScale, std::memory_order_release);
    g_mfg.desiredRdna2Profile.store(cfg.rdna2Int8, std::memory_order_release);
    g_mfg.desiredNeuralScale.store(cfg.neuralScale, std::memory_order_release);
    g_mfg.hotSwapPending.store(false, std::memory_order_release);
    g_mfg.hotSwapPsoOverrideActive.store(false, std::memory_order_release);
    g_mfg.atomicSelectedMode.store(cfg.selectedMode, std::memory_order_release);
    g_mfg.vrrMode = cfg.vrrMode;
    int startMult = (cfg.selectedMode == MODE_DFG) ? 2 : cfg.selectedMode;
    g_mfg.multiplier.store(startMult, std::memory_order_release);
    QueryPerformanceFrequency(&g_mfg.qpcFreq);
    refreshMonitorHz(nullptr, true);
    if (!exePath.empty()) {
        g_mfg.tele.init(logFn, dllDir, localDir, exePath, version, enableTelemetry, enableGpuTimestamps, iniPath);
    }
}

static void setRdna2HotSwapCallbacks(
    EngineState::EnsureR2PackFn ensureFn,
    EngineState::LookupR2ShaderFn lookupFn,
    EngineState::QuantizeR2ArenaFn quantFn)
{
    g_mfg.cbEnsureR2Pack    = ensureFn;
    g_mfg.cbLookupR2Shader  = lookupFn;
    g_mfg.cbQuantizeR2Arena = quantFn;
}

static int getDesiredRdna2Profile() { return g_mfg.desiredRdna2Profile.load(std::memory_order_acquire); }
static int getDesiredNeuralScale()  { return g_mfg.desiredNeuralScale.load(std::memory_order_acquire); }
static const char* getMenuKeyLabel() { return g_mfg.overlay.getMenuKeyLabel(); }
static uint8_t     getMenuKeyVk()    { return g_mfg.overlay.getMenuVk(); }
static const char* getFpsKeyLabel()  { return g_mfg.overlay.getFpsKeyLabel(); }
static uint8_t     getFpsKeyVk()     { return g_mfg.overlay.getFpsCounterVk(); }

static void setTeleBackendPath(const char* p, const char* fbReason = nullptr) {
    g_mfg.tele.setBackendPath(p, fbReason);
    int gen = 0;
    if (p) {
        if (strstr(p, "RDNA4"))           gen = 4;
        else if (strstr(p, "RDNA3"))      gen = 3;
        else if (strstr(p, "INT8-SCALE")) gen = 30;
        else if (strstr(p, "INT8-HYBRID") || strstr(p, "INT8-STATIC")) gen = 29;
        else if (strstr(p, "INT8"))       gen = 28;
        else if (strstr(p, "RDNA2"))      gen = 2;
    }
    g_mfg.backendArchGen.store(gen, std::memory_order_release);
    if (gen == 2 || gen == 28 || gen == 29 || gen == 30) {
        int liveI8 = (gen == 30) ? 3 : ((gen == 29) ? 2 : ((gen == 28) ? 1 : 0));
        g_mfg.activeRdna2Int8.store(liveI8, std::memory_order_release);
    }
    if (p) {
        int liveSc = strstr(p, "SCALE50") ? 50 : (strstr(p, "SCALE75") ? 75 : 100);
        g_mfg.activeNeuralScalePct.store(liveSc, std::memory_order_release);
    }
}
static void onTeleDeviceBound(ID3D12Device* dev) { g_mfg.tele.bindAdapterFromDevice(dev); }
static void onTeleFgCreate(uint32_t dW, uint32_t dH, uint32_t rW, uint32_t rH) { g_mfg.tele.onFgCreate(dW, dH, rW, rH); }
static void setDisableHudlessCfg(int mode) {
    g_mfg.disableHudlessCfg.store(mode, std::memory_order_release);
    if (mode == 2) {
        g_mfg.autoDisableHudless.store(false, std::memory_order_release);
        g_mfg.hudlessGuardChecked = true;
    }
}
static void onTeleFgConfigure(bool asyncW, bool hudless, bool rawHudless = false) {
    g_mfg.lastFgConfigureTick.store(GetTickCount64(), std::memory_order_release);
    bool prevRaw = g_mfg.rawHudlessAttached.exchange(rawHudless || hudless, std::memory_order_acq_rel);
    if ((rawHudless || hudless) && !prevRaw && g_mfg.disableHudlessCfg.load(std::memory_order_relaxed) == 0 &&
        g_mfg.autoDisableHudless.load(std::memory_order_acquire))
    {
        // Self-heal when transitioning from a 2D menu/loading screen (hudless=NULL) into 3D gameplay (hudless!=NULL):
        g_mfg.autoDisableHudless.store(false, std::memory_order_release);
        g_mfg.hudlessGuardChecked = false;
        g_mfg.hudlessGuardBlackStreak = 0;
        g_mfg.hudlessGuardOkStreak = 0;
    }
    g_mfg.hudlessCurrentlyAttached.store(hudless, std::memory_order_release);
    int st = 0;
    if (g_mfg.autoDisableHudless.load(std::memory_order_acquire)) st = 2; // FALLBACK
    else if (hudless) st = g_mfg.hudlessGuardChecked ? 1 : 3;             // OK or CHECK
    else if (g_mfg.hasPresentCb.load(std::memory_order_relaxed) && g_mfg.hudFixEnabled) st = 4; // HUD-FIX
    g_mfg.hudlessGuardStatus.store(st, std::memory_order_release);
    if (g_mfg.fgConfiguredEnabled.load(std::memory_order_relaxed) || hudless) {
        g_mfg.tele.onFgConfigure(asyncW, hudless);
    }
}
static bool shouldAutoDisableHudless() { return g_mfg.autoDisableHudless.load(std::memory_order_acquire); }
static void maybeTickHudlessSelfHeal(bool isResetFrame = false) {
    if (!g_mfg.autoDisableHudless.load(std::memory_order_acquire) ||
        !g_mfg.rawHudlessAttached.load(std::memory_order_acquire) ||
        g_mfg.disableHudlessCfg.load(std::memory_order_relaxed) != 0 ||
        g_mfg.hudlessGuardTrips <= 0 || g_mfg.hudlessGuardTrips >= 3 ||
        g_mfg.hudlessGuardTripTick == 0) {
        return;
    }
    const uint64_t nowTick = GetTickCount64();
    const uint64_t elapsed = (nowTick >= g_mfg.hudlessGuardTripTick) ? (nowTick - g_mfg.hudlessGuardTripTick) : 0ULL;
    // After 1st trip (could be startup splash/loading screen), allow 1 timed re-probe at 12s OR on scene reset (>=1.5s).
    // After 2nd confirmed broken exact-zero trip, never interrupt steady gameplay — only re-probe on an explicit scene reset (>=10s).
    const bool allowTimed = (g_mfg.hudlessGuardTrips == 1) && (elapsed >= 12000ULL);
    const bool allowReset = isResetFrame && (elapsed >= ((g_mfg.hudlessGuardTrips == 1) ? 1500ULL : 10000ULL));
    if (allowTimed || allowReset) {
        g_mfg.hudlessGuardTripTick = nowTick;
        g_mfg.autoDisableHudless.store(false, std::memory_order_release);
        g_mfg.hudlessGuardChecked = false;
        g_mfg.hudlessGuardBlackStreak = 0;
        g_mfg.hudlessGuardOkStreak = 0;
        g_mfg.diagInspSeq = 0;
        g_mfg.diagInspLastDispatchSeq = 0;
        g_mfg.hudlessGuardStatus.store(3, std::memory_order_release); // CHECK
    }
}
static void onTelePrepDispatch(uint32_t rW, uint32_t rH, float fovRad) { g_mfg.tele.onPrepDispatch(rW, rH, fovRad); }
static void flushSessionBenchmark(const char* reason) { g_mfg.tele.flushSessionReport(reason); }

static void onConfigureFg(bool enabled, bool hasPresentCb) {
    bool prev = g_mfg.fgConfiguredEnabled.exchange(enabled, std::memory_order_acq_rel);
    g_mfg.hasPresentCb.store(hasPresentCb, std::memory_order_release);
    if (enabled && !prev) {
        // Clean phase resync whenever FG transitions OFF -> ON (e.g. leaving pause menu / loading screen)
        std::lock_guard<std::mutex> qlk(g_mfg.queueMtx);
        g_mfg.presentQueueFifo.clear();
        g_mfg.haveRealTarget = false;
        g_mfg.lastRealFramePresentQpc.store(0, std::memory_order_release);
        g_mfg.requestPacerReset.store(2, std::memory_order_release);
        g_mfg.vrrNextProxyQpc = 0;
        g_mfg.lastGamePresentQpc = 0;
        g_mfg.dfgUpSinceTick = 0;
        g_mfg.dfgDownSinceTick = 0;
        g_mfg.dfgLastDownTick = 0;
        g_mfg.dfgDownBackoffMs = 2500ULL;
        g_mfg.dfgProbeBackoffMs = 10000ULL;
        g_mfg.dfgProbeReadySinceTick = 0;
        g_mfg.dfgLightSceneSinceTick = 0;
        g_mfg.dfgSwitchGraceUntilTick = 0;
        g_mfg.dfgBlockedDownMult = 0;
        g_mfg.dfgProbeFailUtil = 0.0;
        g_mfg.lastSeenDispatchSeq.store(g_mfg.dispatchedFrameSeq.load(std::memory_order_acquire), std::memory_order_release);
    }
}

static void onSlowPathFgDispatched() {
    const uint64_t nowTick = GetTickCount64();
    const uint64_t prevTick = g_mfg.lastFgDispatchTick.exchange(nowTick, std::memory_order_acq_rel);
    g_mfg.dispatchedFrameSeq.fetch_add(1, std::memory_order_acq_rel);
    std::lock_guard<std::mutex> qlk(g_mfg.queueMtx);
    if (prevTick == 0 || (nowTick - prevTick) > 500ULL) {
        g_mfg.presentQueueFifo.clear();
    }
    while (!g_mfg.presentQueueFifo.empty() && !g_mfg.presentQueueFifo.front().isGenerated && g_mfg.presentQueueFifo.front().mult <= 1) {
        g_mfg.presentQueueFifo.pop_front();
    }
    while (g_mfg.presentQueueFifo.size() >= 4) {
        if (g_mfg.presentQueueFifo.front().isGenerated) {
            g_mfg.presentQueueFifo.pop_front();
            if (!g_mfg.presentQueueFifo.empty()) g_mfg.presentQueueFifo.pop_front();
        } else if (g_mfg.presentQueueFifo.size() >= 5) {
            g_mfg.presentQueueFifo.erase(g_mfg.presentQueueFifo.begin() + 1, g_mfg.presentQueueFifo.begin() + 3);
        } else {
            break;
        }
    }
    g_mfg.presentQueueFifo.push_back({true,  2, -1, 0});
    g_mfg.presentQueueFifo.push_back({false, 2, -1, 0});
}

static void writeIniFileSync(const std::string& iniPath, const OverlaySettings& cfg, int activeMult, int archGen) {
    if (iniPath.empty()) return;
    char buf[32];
    if (cfg.selectedMode == MODE_DFG) {
        WritePrivateProfileStringA("Settings", "FrameGenMode", "DFG", iniPath.c_str());
    } else {
        snprintf(buf, sizeof(buf), "%d", cfg.selectedMode);
        WritePrivateProfileStringA("Settings", "FrameGenMode", buf, iniPath.c_str());
    }
    snprintf(buf, sizeof(buf), "%d", activeMult);
    WritePrivateProfileStringA("Settings", "FrameGenMultiplier", buf, iniPath.c_str());
    snprintf(buf, sizeof(buf), "%d", cfg.vrrMode);
    WritePrivateProfileStringA("Settings", "AutoVrrCap", buf, iniPath.c_str());
    snprintf(buf, sizeof(buf), "%d", cfg.vrrManualHz);
    WritePrivateProfileStringA("Settings", "ManualVrrHz", buf, iniPath.c_str());
    WritePrivateProfileStringA("Settings", "DfgAuto", cfg.dfgAuto ? "1" : "0", iniPath.c_str());
    snprintf(buf, sizeof(buf), "%d", cfg.dfgTargetFps);
    WritePrivateProfileStringA("Settings", "DfgTargetFps", buf, iniPath.c_str());
    WritePrivateProfileStringA("Settings", "OverlayTheme", overlayThemeIniName(cfg.overlayTheme), iniPath.c_str());
    if (archGen == 2 || archGen == 28 || archGen == 29 || archGen == 30) {
        int clampedI8 = std::clamp(cfg.rdna2Int8, 0, 3);
        snprintf(buf, sizeof(buf), "%d", clampedI8);
        WritePrivateProfileStringA("Settings", "RDNA2Int8", buf, iniPath.c_str());
        int saveSc = (clampedI8 == 3 && (cfg.neuralScale == 50 || cfg.neuralScale == 75)) ? cfg.neuralScale : 0;
        snprintf(buf, sizeof(buf), "%d", saveSc);
        WritePrivateProfileStringA("Settings", "NeuralScale", buf, iniPath.c_str());
    } else if (archGen == 3) {
        int saveSc = (cfg.neuralScale == 50 || cfg.neuralScale == 75) ? cfg.neuralScale : 100;
        snprintf(buf, sizeof(buf), "%d", saveSc);
        WritePrivateProfileStringA("Settings", "NeuralScale", buf, iniPath.c_str());
    }
}

static void flushPendingIniSave(bool force = false) {
    if (g_mfg.iniPath.empty()) return;
    if (!force) {
        if (!g_mfg.iniDirtyAtomic.load(std::memory_order_relaxed)) return;
        if (g_mfg.iniSaveInFlight.load(std::memory_order_acquire)) return;
    } else {
        for (int w = 0; w < 300 && g_mfg.iniSaveInFlight.load(std::memory_order_acquire); ++w) {
            Sleep(1);
        }
    }
    OverlaySettings cfg{};
    int activeMult = 2;
    std::string pathCopy;
    {
        std::lock_guard<std::mutex> ilk(g_mfg.iniSaveMtx);
        if (!g_mfg.iniDirty) {
            g_mfg.iniDirtyAtomic.store(false, std::memory_order_relaxed);
            return;
        }
        if (!force && (GetTickCount64() - g_mfg.iniDirtyAtTick) < 350ULL) return;
        cfg = g_mfg.pendingIniCfg;
        activeMult = g_mfg.pendingIniMult;
        pathCopy = g_mfg.iniPath;
        g_mfg.iniDirty = false;
        g_mfg.iniDirtyAtomic.store(false, std::memory_order_release);
    }
    const int archGen = g_mfg.backendArchGen.load(std::memory_order_relaxed);
    if (force) {
        writeIniFileSync(pathCopy, cfg, activeMult, archGen);
        return;
    }
    bool expected = false;
    if (!g_mfg.iniSaveInFlight.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        // Another writer just started; re-mark dirty so it retries on next tick
        std::lock_guard<std::mutex> ilk(g_mfg.iniSaveMtx);
        if (!g_mfg.iniDirty) {
            g_mfg.pendingIniCfg = cfg;
            g_mfg.pendingIniMult = activeMult;
            g_mfg.iniDirty = true;
            g_mfg.iniDirtyAtomic.store(true, std::memory_order_release);
        }
        return;
    }
    struct IniSavePayload {
        std::string     iniPath;
        OverlaySettings cfg;
        int             activeMult;
        int             archGen;
    };
    IniSavePayload* pl = new IniSavePayload{std::move(pathCopy), cfg, activeMult, archGen};
    auto worker = [](LPVOID raw) -> DWORD {
        IniSavePayload* p = (IniSavePayload*)raw;
        writeIniFileSync(p->iniPath, p->cfg, p->activeMult, p->archGen);
        delete p;
        g_mfg.iniSaveInFlight.store(false, std::memory_order_release);
        return 0;
    };
    HANDLE h = CreateThread(nullptr, 0, worker, pl, 0, nullptr);
    if (h) {
        CloseHandle(h);
    } else {
        writeIniFileSync(pl->iniPath, pl->cfg, pl->activeMult, pl->archGen);
        delete pl;
        g_mfg.iniSaveInFlight.store(false, std::memory_order_release);
    }
}

static void saveSettingsToIni(const OverlaySettings& cfg, int activeMult, bool multChanged) {
    g_mfg.vrrNextProxyQpc = 0;
    g_mfg.haveRealTarget = false;
    g_mfg.vrrMode = cfg.vrrMode;
    g_mfg.atomicSelectedMode.store(cfg.selectedMode, std::memory_order_release);
    if (multChanged) {
        g_mfg.lastRealFramePresentQpc.store(0, std::memory_order_release);
        upgradePacerReset(1);
        g_mfg.diagPresentLogsLeft.store(16, std::memory_order_release);
    }
    const int archGen = g_mfg.backendArchGen.load(std::memory_order_relaxed);
    if (archGen == 2 || archGen == 28 || archGen == 29 || archGen == 30) {
        int clampedI8 = std::clamp(cfg.rdna2Int8, 0, 3);
        int saveSc = (clampedI8 == 3 && (cfg.neuralScale == 50 || cfg.neuralScale == 75)) ? cfg.neuralScale : 0;
        g_mfg.desiredRdna2Profile.store(clampedI8, std::memory_order_release);
        g_mfg.desiredNeuralScale.store(saveSc, std::memory_order_release);
        g_mfg.hotSwapPending.store(true, std::memory_order_release);
    } else if (archGen == 3) {
        int saveSc = (cfg.neuralScale == 50 || cfg.neuralScale == 75) ? cfg.neuralScale : 100;
        g_mfg.desiredNeuralScale.store(saveSc, std::memory_order_release);
        g_mfg.hotSwapPending.store(true, std::memory_order_release);
    }
    if (!g_mfg.iniPath.empty()) {
        std::lock_guard<std::mutex> ilk(g_mfg.iniSaveMtx);
        g_mfg.pendingIniCfg = cfg;
        g_mfg.pendingIniMult = activeMult;
        g_mfg.iniDirty = true;
        g_mfg.iniDirtyAtTick = GetTickCount64();
        g_mfg.iniDirtyAtomic.store(true, std::memory_order_release);
    }

    if (g_mfg.log) {
        const char* vrrStr = (cfg.vrrMode == VRR_AUTO) ? "AUTO" : (cfg.vrrMode == VRR_OFF ? "OFF" : "MANUAL");
        char modeStr[16];
        if (cfg.selectedMode == MODE_DFG) snprintf(modeStr, sizeof(modeStr), "DFG");
        else snprintf(modeStr, sizeof(modeStr), "%dX", cfg.selectedMode);
        g_mfg.log("[RDNA-MLFG] MFG: Settings saved -> Mode=%s (active=%dx) VrrMode=%s(%d) ManualHz=%d DfgAuto=%d DfgTarget=%d RDNA2Int8=%d NeuralScale=%d Theme=%s\n",
            modeStr, activeMult, vrrStr, cfg.vrrMode, cfg.vrrManualHz, cfg.dfgAuto ? 1 : 0, cfg.dfgTargetFps, cfg.rdna2Int8, cfg.neuralScale, overlayThemeIniName(cfg.overlayTheme));
    }
}

static void releaseExtraTextures() {
    for (int s = 0; s < RING_SLOTS; s++) {
        for (int i = 0; i < MAX_EXTRA_FRAMES; i++) {
            if (g_mfg.extraRing[s][i]) { g_mfg.extraRing[s][i]->Release(); g_mfg.extraRing[s][i] = nullptr; }
        }
        if (g_mfg.g0RawRing[s]) { g_mfg.g0RawRing[s]->Release(); g_mfg.g0RawRing[s] = nullptr; }
        g_mfg.g0RawFilled[s].store(false, std::memory_order_release);
    }
    if (g_mfg.hudTex) { g_mfg.hudTex->Release(); g_mfg.hudTex = nullptr; }
    g_mfg.hudDescLayers = 0;
    g_mfg.extraUavCapable = false;
    g_mfg.hudRawUavCapable = false;
    g_mfg.extraLayersAlloc = 0;
    g_mfg.extraW = g_mfg.extraH = 0;
    g_mfg.extraFmt = DXGI_FORMAT_UNKNOWN;
}

static void drainPresentQueueGpu() {
    if (g_mfg.fence && g_mfg.presentQueue && g_mfg.fenceEv) {
        g_mfg.presentQueue->Signal(g_mfg.fence, ++g_mfg.fenceVal);
        if (g_mfg.fence->GetCompletedValue() < g_mfg.fenceVal) {
            g_mfg.fence->SetEventOnCompletion(g_mfg.fenceVal, g_mfg.fenceEv);
            WaitForSingleObject(g_mfg.fenceEv, 1000);
        }
    }
}

static void stopDiagProbes() {
    if (g_mfg.diagGpuThread) {
        g_mfg.diagGpuStop.store(true, std::memory_order_seq_cst);
        if (g_mfg.diagGpuEvt) SetEvent(g_mfg.diagGpuEvt);
        WaitForSingleObject(g_mfg.diagGpuThread, 1000);
        CloseHandle(g_mfg.diagGpuThread);
        g_mfg.diagGpuThread = nullptr;
    }
    if (g_mfg.diagGpuEvt)   { CloseHandle(g_mfg.diagGpuEvt); g_mfg.diagGpuEvt = nullptr; }
    if (g_mfg.diagGpuFence) { g_mfg.diagGpuFence->Release(); g_mfg.diagGpuFence = nullptr; }
    g_mfg.diagGpuFenceSeq = 0;
    g_mfg.diagGpuWrite.store(0, std::memory_order_release);
    g_mfg.diagGpuRead.store(0, std::memory_order_release);
    g_mfg.diagGpuStop.store(false, std::memory_order_release);
    if (g_mfg.diagPixBuf)   { g_mfg.diagPixBuf->Release(); g_mfg.diagPixBuf = nullptr; }
    g_mfg.diagPixFenceVal = 0;
    g_mfg.diagPixPhase = 0;
    g_mfg.diagPixHaveG1 = false;
    // Note: Keep diagInsp* alive across ResizeBuffers because an in-flight Async Compute CL may
    // still reference them; safely released in finishDestroyContext() after GPU drain.
}

static void releaseDiagInspectorLocked() {
    if (g_mfg.diagInspPso) { g_mfg.diagInspPso->Release(); g_mfg.diagInspPso = nullptr; }
    if (g_mfg.diagInspRs)  { g_mfg.diagInspRs->Release();  g_mfg.diagInspRs = nullptr; }
    if (g_mfg.diagInspGpu) { g_mfg.diagInspGpu->Release(); g_mfg.diagInspGpu = nullptr; }
    if (g_mfg.diagInspRb)  { g_mfg.diagInspRb->Release();  g_mfg.diagInspRb = nullptr; }
    g_mfg.diagInspDev = nullptr;
    g_mfg.diagInspPending = false;
    g_mfg.diagInspSeq = 0;
    g_mfg.diagInspLastDispatchSeq = 0;
}

static void releasePresentGpuResources() {
    drainPresentQueueGpu();
    stopDiagProbes();
    g_mfg.overlay.releaseGpu();
    // NOTE: Do NOT release g_mfg.tele.gpuTs here during ResizeBuffers — the 256 B device-level
    // timestamp heap/readback is SwapChain/resolution-independent and may still be referenced by
    // an in-flight Async Compute MLFG command list! It is safely released in finishDestroyContext().
    releaseExtraTextures();
    {
        std::lock_guard<std::mutex> qlk(g_mfg.queueMtx);
        g_mfg.presentQueueFifo.clear();
    }
    g_mfg.lastRealFramePresentQpc.store(0, std::memory_order_release);
    g_mfg.pacerPrevQpc = 0;
    g_mfg.pacerRingIdx = 0;
    g_mfg.pacerRingCount = 0;
    g_mfg.pacerLastMult = 0;
    g_mfg.pacerLastBaseT = 0;
    g_mfg.pacerLastNetPhaseShiftT = 0;
    g_mfg.pacerDecayStreak = 0;
    g_mfg.emaG0GpuLagMs.store(0.0f, std::memory_order_relaxed);
    g_mfg.emaG1GpuLagMs.store(0.0f, std::memory_order_relaxed);
    g_mfg.haveRealTarget = false;
    g_mfg.realPresentTargetQpc = 0;
    g_mfg.realPresentMaxWaitMs = 0.0;
    g_mfg.lastOutPresentQpc = 0;
    g_mfg.cachedBbValid = false;
    g_mfg.lastSeenDispatchSeq.store(g_mfg.dispatchedFrameSeq.load(std::memory_order_acquire), std::memory_order_release);
}

static void unhookSwapChainsLocked() {
    if (g_mfg.hookedProxyVt) {
        DWORD oldP = 0;
        if (VirtualProtect(g_mfg.hookedProxyVt, 24 * sizeof(void*), PAGE_READWRITE, &oldP)) {
            if (g_mfg.origProxyPresent)  InterlockedExchangePointer(&g_mfg.hookedProxyVt[8],  (void*)g_mfg.origProxyPresent);
            if (g_mfg.origProxyPresent1) InterlockedExchangePointer(&g_mfg.hookedProxyVt[22], (void*)g_mfg.origProxyPresent1);
            VirtualProtect(g_mfg.hookedProxyVt, 24 * sizeof(void*), oldP, &oldP);
        }
        g_mfg.hookedProxyVt = nullptr;
    }
    if (g_mfg.hookedRealVt) {
        DWORD oldP = 0;
        if (VirtualProtect(g_mfg.hookedRealVt, 42 * sizeof(void*), PAGE_READWRITE, &oldP)) {
            if (g_mfg.origPresent)        InterlockedExchangePointer(&g_mfg.hookedRealVt[8],  (void*)g_mfg.origPresent);
            if (g_mfg.origResizeBuffers)  InterlockedExchangePointer(&g_mfg.hookedRealVt[13], (void*)g_mfg.origResizeBuffers);
            if (g_mfg.origPresent1)       InterlockedExchangePointer(&g_mfg.hookedRealVt[22], (void*)g_mfg.origPresent1);
            if (g_mfg.origSetMaxLatency)  InterlockedExchangePointer(&g_mfg.hookedRealVt[31], (void*)g_mfg.origSetMaxLatency);
            if (g_mfg.origResizeBuffers1) InterlockedExchangePointer(&g_mfg.hookedRealVt[39], (void*)g_mfg.origResizeBuffers1);
            VirtualProtect(g_mfg.hookedRealVt, 42 * sizeof(void*), oldP, &oldP);
        }
        g_mfg.hookedRealVt = nullptr;
    }
}

static void waitForActiveRealPresentsZero(DWORD maxMs) {
    uint64_t deadline = GetTickCount64() + maxMs;
    while (g_mfg.activeRealPresents.load(std::memory_order_seq_cst) > 0 &&
           GetTickCount64() < deadline) {
        Sleep(1);
    }
}

static void waitForActivePresentsZero(DWORD maxMs) {
    uint64_t deadline = GetTickCount64() + maxMs;
    while ((g_mfg.activeRealPresents.load(std::memory_order_seq_cst) > 0 ||
            g_mfg.activeProxyPresents.load(std::memory_order_seq_cst) > 0 ||
            g_mfg.activeMfgDispatches.load(std::memory_order_seq_cst) > 0) &&
           GetTickCount64() < deadline) {
        Sleep(1);
    }
}

static void waitForActiveDispatchesZero(DWORD maxMs) {
    uint64_t deadline = GetTickCount64() + maxMs;
    while (g_mfg.activeMfgDispatches.load(std::memory_order_seq_cst) > 0 &&
           GetTickCount64() < deadline) {
        Sleep(1);
    }
}

static void releaseAllPresentObjects() {
    g_mfg.overlay.detachInputBlocker();
    releasePresentGpuResources();
    g_mfg.tele.releaseGpu(/*releaseTs=*/g_mfg.ctxPsos.empty());
    g_mfg.lastFgDevice.store(nullptr, std::memory_order_release);
    if (g_mfg.hudPso)     { g_mfg.hudPso->Release();     g_mfg.hudPso = nullptr; }
    if (g_mfg.hudRootSig) { g_mfg.hudRootSig->Release(); g_mfg.hudRootSig = nullptr; }
    if (g_mfg.hudHeap)    { g_mfg.hudHeap->Release();    g_mfg.hudHeap = nullptr; }
    g_mfg.hudDev = nullptr;
    g_mfg.hudDescLayers = 0;
    for (int i = 0; i < CMD_RING_SLOTS; i++) {
        if (g_mfg.cmdList[i])  { g_mfg.cmdList[i]->Release();  g_mfg.cmdList[i] = nullptr; }
        if (g_mfg.cmdAlloc[i]) { g_mfg.cmdAlloc[i]->Release(); g_mfg.cmdAlloc[i] = nullptr; }
        g_mfg.cmdFenceVal[i] = 0;
    }
    if (g_mfg.fence)        { g_mfg.fence->Release();        g_mfg.fence = nullptr; }
    if (g_mfg.fenceEv)      { CloseHandle(g_mfg.fenceEv);    g_mfg.fenceEv = nullptr; }
    g_mfg.fenceVal = 0;
    if (g_mfg.paceFence)      { g_mfg.paceFence->Release();      g_mfg.paceFence = nullptr; }
    if (g_mfg.paceFenceG0Evt) { CloseHandle(g_mfg.paceFenceG0Evt); g_mfg.paceFenceG0Evt = nullptr; }
    if (g_mfg.paceFenceG1Evt) { CloseHandle(g_mfg.paceFenceG1Evt); g_mfg.paceFenceG1Evt = nullptr; }
    g_mfg.paceFenceSeq = 0;
    if (g_mfg.presentDev)   { g_mfg.presentDev->Release();   g_mfg.presentDev = nullptr; }
    if (g_mfg.presentQueue) { g_mfg.presentQueue->Release(); g_mfg.presentQueue = nullptr; }
    g_mfg.realSC = nullptr;
    g_mfg.proxySC = nullptr;
    g_mfg.scContext = nullptr;
    g_mfg.gpuProbeInitDone = false;
    g_mfg.gpuProbeReady = false;
    g_mfg.gpuProbeSamples = 0;
    g_mfg.gpuActiveNodeMask = 0;
    g_mfg.gpuPollCycle = 0;
    g_mfg.al2NegCachedSc = nullptr;
    g_mfg.al2NegProbeTick = 0;
}

static void releasePass190Set(EngineState::Pass190Set& s) {
    if (s.psoT17) { s.psoT17->Release(); s.psoT17 = nullptr; }
    if (s.psoT20) { s.psoT20->Release(); s.psoT20 = nullptr; }
    if (s.psoT25) { s.psoT25->Release(); s.psoT25 = nullptr; }
    if (s.psoT33) { s.psoT33->Release(); s.psoT33 = nullptr; }
    if (s.psoT40) { s.psoT40->Release(); s.psoT40 = nullptr; }
    if (s.psoT50Custom) { s.psoT50Custom->Release(); s.psoT50Custom = nullptr; }
    if (s.psoT60) { s.psoT60->Release(); s.psoT60 = nullptr; }
    if (s.psoT67) { s.psoT67->Release(); s.psoT67 = nullptr; }
    if (s.psoT75) { s.psoT75->Release(); s.psoT75 = nullptr; }
    if (s.psoT80) { s.psoT80->Release(); s.psoT80 = nullptr; }
    if (s.psoT83) { s.psoT83->Release(); s.psoT83 = nullptr; }
    if (s.psoMulti3) { s.psoMulti3->Release(); s.psoMulti3 = nullptr; }
    if (s.psoMulti4) { s.psoMulti4->Release(); s.psoMulti4 = nullptr; }
    if (s.psoMulti5) { s.psoMulti5->Release(); s.psoMulti5 = nullptr; }
    if (s.psoMulti6) { s.psoMulti6->Release(); s.psoMulti6 = nullptr; }
    if (s.psoNoHudPost) { s.psoNoHudPost->Release(); s.psoNoHudPost = nullptr; }
    s.psoStock190 = nullptr;
}

static void releaseContextPsos(EngineState::ContextPsos& cp) {
    releasePass190Set(cp.set4k);
    releasePass190Set(cp.set8k);
    if (cp.multiRootSig) { cp.multiRootSig->Release(); cp.multiRootSig = nullptr; }
    if (cp.multiHeap)    { cp.multiHeap->Release();    cp.multiHeap = nullptr; }
    if (cp.ghostMaskBuf) { cp.ghostMaskBuf->Release(); cp.ghostMaskBuf = nullptr; }
    cp.multiDescInc = 0;
    cp.multiSliceSeq = 0;
    if (cp.scale.cbBuf) { cp.scale.cbBuf->Release(); cp.scale.cbBuf = nullptr; }
    cp.scale.slot75 = {};
    cp.scale.slot50 = {};
    cp.scale.ready = false;
    cp.scale.active = false;
    cp.scale.scalePct = 100;
    memset(cp.scale.psoHash, 0, sizeof(cp.scale.psoHash));
    cp.scale.psoHashReady = false;
    cp.scale.psoPassMap.clear();

    auto& hs = cp.hotSwap;
    for (int s = 0; s < 3; ++s) {
        for (int i = 0; i < 191; ++i) {
            if (hs.setPsos[s][i]) {
                if (s != hs.initShaderSet) hs.setPsos[s][i]->Release();
                hs.setPsos[s][i] = nullptr;
            }
        }
        hs.setReady[s] = false;
    }
    for (int i = 0; i < 191; ++i) {
        if (hs.passMeta[i].rootSig) { hs.passMeta[i].rootSig->Release(); hs.passMeta[i].rootSig = nullptr; }
        hs.passMeta[i].valid = false;
    }
    if (hs.stageDynUp) { hs.stageDynUp->Release(); hs.stageDynUp = nullptr; }
    if (hs.stageHybUp) { hs.stageHybUp->Release(); hs.stageHybUp = nullptr; }
    if (hs.initDef)    { hs.initDef->Release();    hs.initDef = nullptr; }
    if (hs.initUp)     { hs.initUp->Release();     hs.initUp = nullptr; }
    if (hs.psoPass0Scaled)   { hs.psoPass0Scaled->Release();   hs.psoPass0Scaled = nullptr; }
    if (hs.psoPass152Scaled) { hs.psoPass152Scaled->Release(); hs.psoPass152Scaled = nullptr; }
    if (hs.psoPass190Scaled) { hs.psoPass190Scaled->Release(); hs.psoPass190Scaled = nullptr; }
    hs.enabled = false;
    hs.weightsReady = false;
    cp.fgDevice = nullptr;
}

static const EngineState::NeuralScaleState::ScaleSlot* activeScaleSlot(const EngineState::NeuralScaleState& sc) {
    if (!sc.active) return nullptr;
    if (sc.scalePct == 50 && sc.slot50.valid) return &sc.slot50;
    if (sc.scalePct == 75 && sc.slot75.valid) return &sc.slot75;
    return nullptr;
}

static bool buildNeuralScaleSlot(
    uint32_t dispW, uint32_t dispH, int scalePct,
    uint8_t* cbDst, D3D12_GPU_VIRTUAL_ADDRESS cbGpuAddr,
    EngineState::NeuralScaleState::ScaleSlot& slot)
{
    slot = {};
    uint32_t neuralW = (scalePct == 50) ? ((dispW / 2u) & ~7u) : (((dispW * 3u) / 4u) & ~7u);
    uint32_t neuralH = (scalePct == 50) ? ((dispH / 2u) & ~7u) : (((dispH * 3u) / 4u) & ~7u);
    if (neuralW < 960u || neuralH < 540u) return false;

    const uint32_t flowW = neuralW / 8u;
    const uint32_t flowH = neuralH / 8u;
    const uint32_t W1 = (flowW + 31u) & ~31u;
    const uint32_t H1 = (flowH + 31u) & ~31u;
    const uint32_t W2 = ((neuralW / 4u) + 3u) & ~3u;
    const uint32_t H2 = ((neuralH / 4u) + 3u) & ~3u;

    static const uint8_t kStage1Shifts[70] = {
        0,0,1,1,1,0,1,1,1,0,2,3,3,4,4,4,4,4,4,4,4,4,3,2,1,0,2,2,3,3,3,3,3,3,3,3,3,2,1,0,
        0,1,1,2,2,2,2,2,2,2,2,2,1,0,0,0,1,1,2,2,2,2,2,2,2,2,2,1,0,0
    };
    uint32_t ts[92 * 4] = {};
    for (int i = 0; i < 70; ++i) {
        ts[i * 4 + 0] = W1 >> kStage1Shifts[i];
        ts[i * 4 + 1] = H1 >> kStage1Shifts[i];
    }
    ts[70 * 4 + 0] = flowW; ts[70 * 4 + 1] = flowH;
    ts[71 * 4 + 0] = flowW; ts[71 * 4 + 1] = flowH;
    for (int i = 72; i <= 90; ++i) {
        uint32_t div = (i >= 79 && i <= 83) ? 4u : ((i >= 74 && i <= 88) ? 2u : 1u);
        ts[i * 4 + 0] = W2 / div;
        ts[i * 4 + 1] = H2 / div;
    }
    ts[91 * 4 + 0] = dispW;
    ts[91 * 4 + 1] = dispH;
    memcpy(cbDst, ts, sizeof(ts));

    // Verified 190-pass dispatch rule table (0=keep, 1=S1(W1,H1), 2=FL(flowW,flowH), 3=S2(W2,H2), 4=1D border with dx=cbIdx)
    struct Rule { uint8_t src; uint16_t dx; uint8_t dy; };
    static const Rule kDispRules[190] = {
        {1,8,8},{4,1,0},{1,64,2},{4,2,0},{1,64,2},{4,3,0},{1,64,2},{4,4,0},{1,32,2},{4,1,0},
        {1,64,2},{4,6,0},{1,64,2},{4,7,0},{1,64,2},{4,8,0},{1,32,2},{4,1,0},{1,32,32},{4,10,0},
        {1,128,8},{4,11,0},{1,128,8},{4,12,0},{1,256,16},{4,13,0},{1,256,16},{4,14,0},{0,0,0},{1,256,16},
        {4,15,0},{0,0,0},{1,256,16},{4,16,0},{0,0,0},{1,256,16},{4,17,0},{0,0,0},{1,256,16},{4,18,0},
        {0,0,0},{1,256,16},{4,19,0},{0,0,0},{1,256,16},{4,20,0},{0,0,0},{1,256,16},{4,21,0},{0,0,0},
        {1,256,16},{4,22,0},{1,128,8},{4,23,0},{1,64,2},{4,24,0},{4,25,0},{1,128,4},{4,26,0},{1,128,4},
        {4,27,0},{1,128,8},{4,28,0},{1,256,8},{4,29,0},{1,256,8},{4,30,0},{1,256,8},{4,31,0},{1,256,8},
        {4,32,0},{1,256,8},{4,33,0},{1,256,8},{4,34,0},{1,256,8},{4,35,0},{1,256,8},{4,36,0},{1,128,8},
        {4,37,0},{1,64,4},{4,38,0},{1,32,1},{4,39,0},{4,40,0},{1,64,2},{4,41,0},{1,64,2},{4,42,0},
        {1,64,4},{4,43,0},{1,128,4},{4,44,0},{1,128,4},{4,45,0},{1,128,4},{4,46,0},{1,128,4},{4,47,0},
        {1,128,4},{4,48,0},{1,128,4},{4,49,0},{1,128,4},{4,50,0},{1,128,4},{4,51,0},{1,64,4},{4,52,0},
        {1,32,2},{4,53,0},{1,32,1},{4,54,0},{4,55,0},{1,64,2},{4,56,0},{1,64,2},{4,57,0},{1,128,4},
        {4,58,0},{1,128,4},{4,59,0},{0,0,0},{1,128,4},{4,60,0},{0,0,0},{1,128,4},{4,61,0},{0,0,0},
        {1,128,4},{4,62,0},{0,0,0},{1,128,4},{4,63,0},{0,0,0},{1,128,4},{4,64,0},{0,0,0},{1,128,4},
        {4,65,0},{0,0,0},{1,128,4},{4,66,0},{0,0,0},{1,64,4},{4,67,0},{1,32,2},{4,68,0},{1,32,1},
        {4,69,0},{2,8,8},{3,8,8},{4,72,0},{3,32,1},{4,73,0},{3,64,2},{4,74,0},{3,32,2},{4,75,0},
        {3,32,2},{4,76,0},{3,32,2},{4,77,0},{3,32,2},{4,78,0},{3,128,4},{4,79,0},{3,64,4},{4,80,0},
        {3,64,4},{4,81,0},{3,64,4},{4,82,0},{3,64,4},{4,83,0},{3,64,4},{4,84,0},{3,32,2},{4,85,0},
        {3,32,2},{4,86,0},{3,32,2},{4,87,0},{3,32,2},{4,88,0},{3,32,2},{4,89,0},{3,32,1},{4,90,0}
    };
    for (int i = 0; i < 190; ++i) {
        const auto& r = kDispRules[i];
        if (r.src == 0) {
            slot.disp[i] = {0u, 0u, 0};
        } else if (r.src == 4) {
            const uint32_t cbIdx = (r.dx < 91u) ? (uint32_t)r.dx : 90u;
            const uint32_t sw = ts[cbIdx * 4u + 0u];
            const uint32_t sh = ts[cbIdx * 4u + 1u];
            // All 88 1D border-zeroer passes use padR = min(subW - W, 33), padB = min(subH - H, 1),
            // totalThreads = (W + 1 + padR)*(1 + padB) + H*(1 + padR) with NumThreads=(32,1,1).
            const uint32_t totalThreads = (sw + 34u) * 2u + sh * 34u;
            const UINT gx = (totalThreads + 31u) / 32u;
            slot.disp[i] = {gx, 1u, 4};
        } else {
            uint32_t sw = (r.src == 1) ? W1 : ((r.src == 2) ? flowW : W2);
            uint32_t sh = (r.src == 1) ? H1 : ((r.src == 2) ? flowH : H2);
            UINT gx = (sw + r.dx - 1u) / r.dx;
            UINT gy = (sh + r.dy - 1u) / r.dy;
            slot.disp[i] = {gx, gy, 1};
        }
    }
    slot.valid = true;
    slot.cbGpuAddr = cbGpuAddr;
    slot.neuralW = neuralW; slot.neuralH = neuralH;
    slot.flowW = flowW;     slot.flowH = flowH;
    slot.maskW = W2;        slot.maskH = H2;
    return true;
}

static bool configureNeuralScale(ID3D12Device* dev, uint32_t dispW, uint32_t dispH, int initialScalePct, bool prebuildAll = false) {
    auto& sc = g_mfg.pendingCreatePsos.scale;
    if (sc.cbBuf) { sc.cbBuf->Release(); sc.cbBuf = nullptr; }
    sc = {};
    sc.dispW = dispW;
    sc.dispH = dispH;
    if (!dev || dispW < 1280u || dispH < 720u || dispW > 3840u || dispH > 2160u) {
        return false;
    }
    const bool wantInit = (initialScalePct == 75 || initialScalePct == 50);
    if (!wantInit && !prebuildAll) return false;

    D3D12_HEAP_PROPERTIES uhp{D3D12_HEAP_TYPE_UPLOAD};
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = 4096; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1;
    bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(dev->CreateCommittedResource(&uhp, D3D12_HEAP_FLAG_NONE, &bd,
            D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&sc.cbBuf))) || !sc.cbBuf) {
        return false;
    }
    uint8_t* ptr = nullptr;
    if (FAILED(sc.cbBuf->Map(0, nullptr, (void**)&ptr)) || !ptr) {
        sc.cbBuf->Release(); sc.cbBuf = nullptr;
        return false;
    }
    memset(ptr, 0, 4096);
    const D3D12_GPU_VIRTUAL_ADDRESS baseAddr = sc.cbBuf->GetGPUVirtualAddress();
    buildNeuralScaleSlot(dispW, dispH, 75, ptr + 0,    baseAddr + 0ULL,    sc.slot75);
    buildNeuralScaleSlot(dispW, dispH, 50, ptr + 2048, baseAddr + 2048ULL, sc.slot50);
    sc.cbBuf->Unmap(0, nullptr);

    sc.ready = (sc.slot75.valid || sc.slot50.valid);
    if (!sc.ready) {
        sc.cbBuf->Release(); sc.cbBuf = nullptr;
        return false;
    }
    if (initialScalePct == 50 && sc.slot50.valid) {
        sc.active = true;
        sc.scalePct = 50;
    } else if (initialScalePct == 75 && sc.slot75.valid) {
        sc.active = true;
        sc.scalePct = 75;
    } else {
        sc.active = false;
        sc.scalePct = 100;
    }
    if (sc.active && g_mfg.log) {
        const auto* sl = activeScaleSlot(sc);
        if (sl) {
            g_mfg.log("[RDNA-MLFG] Neural Scale %d%% ACTIVE: display=%ux%u -> neural=%ux%u (flow=%ux%u, mask=%ux%u, pass190=100%% full-res)\n",
                sc.scalePct, dispW, dispH, sl->neuralW, sl->neuralH, sl->flowW, sl->flowH, sl->maskW, sl->maskH);
        }
    }
    return sc.active;
}

static void beginRdna2HotSwap(int initShaderSet) {
    auto& hs = g_mfg.pendingCreatePsos.hotSwap;
    hs.enabled = true;
    hs.weightsReady = false;
    hs.initShaderSet = std::clamp(initShaderSet, 0, 2);
    hs.activeShaderSet = hs.initShaderSet;
    hs.setReady[hs.initShaderSet] = true;
}

static void registerHotSwapPassMeta(int passId, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, ID3D12PipelineState* pso) {
    auto& hs = g_mfg.pendingCreatePsos.hotSwap;
    if (!hs.enabled || !desc || !pso || passId < 0 || passId > 190) return;
    if (desc->pRootSignature) {
        if (hs.passMeta[passId].rootSig) hs.passMeta[passId].rootSig->Release();
        hs.passMeta[passId].rootSig = desc->pRootSignature;
        hs.passMeta[passId].rootSig->AddRef();
        hs.passMeta[passId].nodeMask = desc->NodeMask;
        hs.passMeta[passId].flags    = desc->Flags;
        hs.passMeta[passId].valid    = true;
    }
    hs.setPsos[hs.initShaderSet][passId] = pso; // non-owning; owned by AMD context
}

static void attachRdna2HotSwapBuffers(void* ctx, ID3D12Resource* initDef, ID3D12Resource* initUp, int uploadedInt8Set) {
    if (!ctx || !initDef || !initUp) return;
    std::lock_guard<std::mutex> lk(g_mfg.mtx);
    auto it = g_mfg.ctxPsos.find(ctx);
    if (it == g_mfg.ctxPsos.end() || !it->second || !it->second->hotSwap.enabled) return;
    auto& hs = it->second->hotSwap;
    if (hs.initDef) hs.initDef->Release();
    if (hs.initUp)  hs.initUp->Release();
    hs.initDef = initDef; hs.initDef->AddRef();
    hs.initUp  = initUp;  hs.initUp->AddRef();
    hs.uploadedInt8Set = uploadedInt8Set;
}

static void markHotSwapWeightsReady(void* ctx) {
    if (!ctx) return;
    std::lock_guard<std::mutex> lk(g_mfg.mtx);
    auto it = g_mfg.ctxPsos.find(ctx);
    if (it != g_mfg.ctxPsos.end() && it->second && it->second->hotSwap.enabled) {
        it->second->hotSwap.weightsReady = true;
    }
}

static void registerScaledIoPso(
    ID3D12Device* dev, int passId, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
    HRESULT (STDMETHODCALLTYPE *origCreateComputePSO)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**))
{
    if (!dev || !desc || !origCreateComputePSO) return;
    if (!g_mfg.pendingCreatePsos.scale.ready && !g_mfg.pendingCreatePsos.hotSwap.enabled) return;
    auto& hs = g_mfg.pendingCreatePsos.hotSwap;
    D3D12_COMPUTE_PIPELINE_STATE_DESC mod = *desc;
    ID3D12PipelineState** dstSlot = nullptr;
    const char* tag = "";
    if (passId == 0) {
        mod.CS.pShaderBytecode = k_mfg_pass0_scaled;
        mod.CS.BytecodeLength  = sizeof(k_mfg_pass0_scaled);
        dstSlot = &hs.psoPass0Scaled;
        tag = "pass0_scaled";
    } else if (passId == 152) {
        mod.CS.pShaderBytecode = k_mfg_pass152_scaled;
        mod.CS.BytecodeLength  = sizeof(k_mfg_pass152_scaled);
        dstSlot = &hs.psoPass152Scaled;
        tag = "pass152_scaled";
    } else if (passId == 190) {
        mod.CS.pShaderBytecode = k_mfg_pass190_t50;
        mod.CS.BytecodeLength  = sizeof(k_mfg_pass190_t50);
        dstSlot = &hs.psoPass190Scaled;
        tag = "pass190_t50";
    } else {
        return;
    }
    if (*dstSlot) { (*dstSlot)->Release(); *dstSlot = nullptr; }
    HRESULT hr = origCreateComputePSO(dev, &mod, IID_PPV_ARGS(dstSlot));
    if (FAILED(hr) && g_mfg.log) {
        g_mfg.log("[RDNA-MLFG] ERROR: registerScaledIoPso(%s) FAILED hr=0x%08lX\n", tag, hr);
    }
}

static void registerMlfgPassPso(int passId, ID3D12PipelineState* pso) {
    if (!pso || passId < 0 || passId > 190) return;
    if (!g_mfg.pendingCreatePsos.scale.ready && !g_mfg.pendingCreatePsos.hotSwap.enabled) return;
    g_mfg.pendingCreatePsos.scale.psoPassMap.push_back({pso, passId});
}

static inline uint32_t hashPsoPtr(ID3D12PipelineState* pso) {
    uint64_t v = (uint64_t)(uintptr_t)pso;
    v ^= (v >> 16);
    v *= 0x9E3779B97F4A7C15ULL;
    return (uint32_t)(v >> 55) & (EngineState::NeuralScaleState::PSO_HASH_CAP - 1u);
}

static inline int findMlfgPassId(const EngineState::NeuralScaleState& sc, ID3D12PipelineState* pso) {
    if (!pso || !sc.psoHashReady) return -1;
    uint32_t idx = hashPsoPtr(pso);
    constexpr uint32_t kMask = EngineState::NeuralScaleState::PSO_HASH_CAP - 1u;
    for (uint32_t step = 0; step < EngineState::NeuralScaleState::PSO_HASH_CAP; ++step) {
        const auto& sl = sc.psoHash[(idx + step) & kMask];
        if (!sl.key) return -1;
        if (sl.key == pso) return sl.passId;
    }
    return -1;
}

static void beginCreateContextPsos() {
    releaseContextPsos(g_mfg.pendingCreatePsos);
}

static void commitCreateContextPsos(void* ctx) {
    std::unique_ptr<EngineState::ContextPsos> oldToRelease;
    if (ctx && g_mfg.pendingCreatePsos.hasAny()) {
        auto& sc = g_mfg.pendingCreatePsos.scale;
        memset(sc.psoHash, 0, sizeof(sc.psoHash));
        sc.psoHashReady = false;
        if (!sc.psoPassMap.empty()) {
            constexpr uint32_t kMask = EngineState::NeuralScaleState::PSO_HASH_CAP - 1u;
            for (const auto& kv : sc.psoPassMap) {
                if (!kv.first) continue;
                uint32_t idx = hashPsoPtr(kv.first);
                for (uint32_t step = 0; step < EngineState::NeuralScaleState::PSO_HASH_CAP; ++step) {
                    auto& sl = sc.psoHash[(idx + step) & kMask];
                    if (!sl.key || sl.key == kv.first) {
                        sl.key = kv.first;
                        sl.passId = kv.second;
                        break;
                    }
                }
            }
            sc.psoHashReady = true;
            sc.psoPassMap.clear();
            sc.psoPassMap.shrink_to_fit();
        }
        auto up = std::make_unique<EngineState::ContextPsos>(std::move(g_mfg.pendingCreatePsos));
        g_mfg.pendingCreatePsos = {};
        std::lock_guard<std::mutex> lk(g_mfg.mtx);
        auto it = g_mfg.ctxPsos.find(ctx);
        if (it != g_mfg.ctxPsos.end()) {
            oldToRelease = std::move(it->second);
        }
        g_mfg.lastFgDevice.store(up->fgDevice, std::memory_order_release);
        g_mfg.ctxPsos[ctx] = std::move(up);
        bool anySc = false, anyOv = false;
        for (const auto& kv : g_mfg.ctxPsos) {
            if (!kv.second) continue;
            if (kv.second->scale.active) anySc = true;
            if (kv.second->hotSwap.enabled && kv.second->hotSwap.activeShaderSet != kv.second->hotSwap.initShaderSet) anyOv = true;
        }
        g_mfg.hasAnyNeuralScaleCtx.store(anySc, std::memory_order_release);
        g_mfg.hotSwapPsoOverrideActive.store(anyOv, std::memory_order_release);
    } else {
        releaseContextPsos(g_mfg.pendingCreatePsos);
    }
    if (oldToRelease) {
        waitForActiveDispatchesZero(500);
        releaseContextPsos(*oldToRelease);
    }
}

static void beginDestroyContext(void* ctx) {
    if (!ctx) return;
    bool isSc = false;
    {
        std::lock_guard<std::mutex> lk(g_mfg.mtx);
        isSc = (ctx == g_mfg.scContext);
        if (isSc) {
            g_mfg.scShuttingDown.store(true, std::memory_order_seq_cst);
            // Restore original SwapChain vtables immediately so AMD's teardown and post-FG game presents run pure native DXGI!
            unhookSwapChainsLocked();
        }
    }
    if (isSc) {
        // Wait until any in-flight handleRealPresent / handleProxyPresent has cleanly exited!
        waitForActivePresentsZero(500);
        flushPendingIniSave(true);
        g_mfg.tele.flushSessionReport("swapchain-destroy");
        std::lock_guard<std::mutex> lk(g_mfg.mtx);
        if (g_mfg.log) {
            g_mfg.log("[RDNA-MLFG] MFG: Destroying SwapChain ctx=%p (totalRealPresents=%llu, totalMfgBursts=%llu, pacerHits=%llu, pacerResets=%llu, ratchetUnwinds=%llu, al2Tags=%llu)\n",
                ctx, (unsigned long long)g_mfg.totalRealPresents.load(), (unsigned long long)g_mfg.totalMfgBursts.load(),
                (unsigned long long)g_mfg.pacerHookHits.load(), (unsigned long long)g_mfg.pacerResetCount.load(),
                (unsigned long long)g_mfg.ratchetUnwindCount.load(),
                (unsigned long long)g_mfg.antiLag2TagCount.load());
        }
        releaseAllPresentObjects();
    }
}

static void finishDestroyContext(void* ctx) {
    if (!ctx) return;
    std::unique_ptr<EngineState::ContextPsos> toRelease;
    bool allContextsGone = false;
    {
        std::lock_guard<std::mutex> lk(g_mfg.mtx);
        auto it = g_mfg.ctxPsos.find(ctx);
        if (it != g_mfg.ctxPsos.end()) {
            toRelease = std::move(it->second);
            g_mfg.ctxPsos.erase(it);
        }
        bool anySc = false, anyOv = false;
        for (const auto& kv : g_mfg.ctxPsos) {
            if (!kv.second) continue;
            if (kv.second->scale.active) anySc = true;
            if (kv.second->hotSwap.enabled && kv.second->hotSwap.activeShaderSet != kv.second->hotSwap.initShaderSet) anyOv = true;
        }
        g_mfg.hasAnyNeuralScaleCtx.store(anySc, std::memory_order_release);
        g_mfg.hotSwapPsoOverrideActive.store(anyOv, std::memory_order_release);
        if (g_mfg.ctxPsos.empty()) {
            allContextsGone = true;
            g_mfg.lastFgDevice.store(nullptr, std::memory_order_release);
            g_mfg.lastKnownTransferFunc.store(-1, std::memory_order_release);
            g_mfg.hudlessGuardChecked = false;
            g_mfg.hudlessGuardBlackStreak = 0;
            g_mfg.hudlessGuardOkStreak = 0;
            g_mfg.autoDisableHudless.store(false, std::memory_order_release);
            g_mfg.hudlessGuardStatus.store(0, std::memory_order_release);
        }
    }
    if (toRelease || allContextsGone) {
        waitForActiveDispatchesZero(500);
        if (toRelease) releaseContextPsos(*toRelease);
        // Safe to release device-level resources now: AMD's origDestroyContext() has already
        // finished draining both Direct and Async Compute queues before finishDestroyContext() runs!
        if (allContextsGone) {
            releaseDiagInspectorLocked();
            g_mfg.tele.gpuTs.release();
        }
    }
}

static void onPass190Created(
    ID3D12Device* dev,
    const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
    ID3D12PipelineState* stockPso,
    HRESULT (STDMETHODCALLTYPE *origCreateComputePSO)(ID3D12Device*, const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**),
    bool is8k = false)
{
    if (!dev || !desc || !stockPso || !origCreateComputePSO) return;
    auto& dst = is8k ? g_mfg.pendingCreatePsos.set8k : g_mfg.pendingCreatePsos.set4k;
    releasePass190Set(dst);
    dst.psoStock190 = stockPso;
    g_mfg.pendingCreatePsos.fgDevice = dev;

    auto clone = [&](const uint8_t* bc, size_t len, const char* tag) -> ID3D12PipelineState* {
        D3D12_COMPUTE_PIPELINE_STATE_DESC d = *desc;
        d.CS.pShaderBytecode = bc;
        d.CS.BytecodeLength = len;
        ID3D12PipelineState* p = nullptr;
        HRESULT hr = origCreateComputePSO(dev, &d, IID_PPV_ARGS(&p));
        if (FAILED(hr) && g_mfg.log) {
            g_mfg.log("[RDNA-MLFG] MFG ERROR: clone %s pass190_%s failed hr=0x%08lX\n", is8k ? "8K" : "4K", tag, hr);
        }
        return p;
    };

    if (is8k) {
        dst.psoT17 = clone(k_mfg_pass190_8k_t17, sizeof(k_mfg_pass190_8k_t17), "t17");
        dst.psoT20 = clone(k_mfg_pass190_8k_t20, sizeof(k_mfg_pass190_8k_t20), "t20");
        dst.psoT25 = clone(k_mfg_pass190_8k_t25, sizeof(k_mfg_pass190_8k_t25), "t25");
        dst.psoT33 = clone(k_mfg_pass190_8k_t33, sizeof(k_mfg_pass190_8k_t33), "t33");
        dst.psoT40 = clone(k_mfg_pass190_8k_t40, sizeof(k_mfg_pass190_8k_t40), "t40");
        dst.psoT60 = clone(k_mfg_pass190_8k_t60, sizeof(k_mfg_pass190_8k_t60), "t60");
        dst.psoT67 = clone(k_mfg_pass190_8k_t67, sizeof(k_mfg_pass190_8k_t67), "t67");
        dst.psoT75 = clone(k_mfg_pass190_8k_t75, sizeof(k_mfg_pass190_8k_t75), "t75");
        dst.psoT80 = clone(k_mfg_pass190_8k_t80, sizeof(k_mfg_pass190_8k_t80), "t80");
        dst.psoT83 = clone(k_mfg_pass190_8k_t83, sizeof(k_mfg_pass190_8k_t83), "t83");
    } else {
        dst.psoT17 = clone(k_mfg_pass190_t17, sizeof(k_mfg_pass190_t17), "t17");
        dst.psoT20 = clone(k_mfg_pass190_t20, sizeof(k_mfg_pass190_t20), "t20");
        dst.psoT25 = clone(k_mfg_pass190_t25, sizeof(k_mfg_pass190_t25), "t25");
        dst.psoT33 = clone(k_mfg_pass190_t33, sizeof(k_mfg_pass190_t33), "t33");
        dst.psoT40 = clone(k_mfg_pass190_t40, sizeof(k_mfg_pass190_t40), "t40");
        dst.psoT50Custom = clone(k_mfg_pass190_t50, sizeof(k_mfg_pass190_t50), "t50");
        dst.psoT60 = clone(k_mfg_pass190_t60, sizeof(k_mfg_pass190_t60), "t60");
        dst.psoT67 = clone(k_mfg_pass190_t67, sizeof(k_mfg_pass190_t67), "t67");
        dst.psoT75 = clone(k_mfg_pass190_t75, sizeof(k_mfg_pass190_t75), "t75");
        dst.psoT80 = clone(k_mfg_pass190_t80, sizeof(k_mfg_pass190_t80), "t80");
        dst.psoT83 = clone(k_mfg_pass190_t83, sizeof(k_mfg_pass190_t83), "t83");
        if (g_mfg.pendingCreatePsos.scale.ready || g_mfg.pendingCreatePsos.hotSwap.enabled) {
            registerMlfgPassPso(190, stockPso);
            registerMlfgPassPso(190, dst.psoT17); registerMlfgPassPso(190, dst.psoT20);
            registerMlfgPassPso(190, dst.psoT25); registerMlfgPassPso(190, dst.psoT33);
            registerMlfgPassPso(190, dst.psoT40); registerMlfgPassPso(190, dst.psoT50Custom);
            registerMlfgPassPso(190, dst.psoT60);
            registerMlfgPassPso(190, dst.psoT67); registerMlfgPassPso(190, dst.psoT75);
            registerMlfgPassPso(190, dst.psoT80); registerMlfgPassPso(190, dst.psoT83);
        }
    }
    // Build fused 1-dispatch multi-output RootSignature, DescriptorHeap, and PSOs (3X..6X)!
    auto& pending = g_mfg.pendingCreatePsos;
    if (!pending.multiRootSig) {
        D3D12_DESCRIPTOR_RANGE uavRange = {};
        uavRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        uavRange.NumDescriptors = 8; // u0..u7 (u7 = per-wave ghost-candidate bitmask for nohud_post)
        uavRange.BaseShaderRegister = 0;
        uavRange.OffsetInDescriptorsFromTableStart = 0;

        D3D12_DESCRIPTOR_RANGE srvRange = {};
        srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srvRange.NumDescriptors = 7; // t1..t7
        srvRange.BaseShaderRegister = 1;
        srvRange.OffsetInDescriptorsFromTableStart = 0;

        D3D12_ROOT_PARAMETER params[5] = {};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[0].DescriptorTable = {1, &uavRange};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {1, &srvRange};
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[2].Descriptor = {0, 0}; // b0
        params[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[3].Descriptor = {1, 0}; // b1
        params[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        params[4].Constants = {2, 0, 1}; // b2: writeHudRaw
        params[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_STATIC_SAMPLER_DESC samp = {};
        samp.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
        samp.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        samp.ComparisonFunc = D3D12_COMPARISON_FUNC_NEVER;
        samp.MaxLOD = D3D12_FLOAT32_MAX;
        samp.ShaderRegister = 0;
        samp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC rsd = {};
        rsd.NumParameters = 5;
        rsd.pParameters = params;
        rsd.NumStaticSamplers = 1;
        rsd.pStaticSamplers = &samp;

        ID3DBlob* sig = nullptr;
        ID3DBlob* sigErr = nullptr;
        if (SUCCEEDED(zero_touch::dynD3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &sigErr)) && sig) {
            dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&pending.multiRootSig));
            sig->Release();
        }
        if (sigErr) sigErr->Release();
    }
    if (pending.multiRootSig && !pending.multiHeap) {
        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 16 * 16; // 16 rotating slices x 16 descriptors (u0..u7 + t1..t7)
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (SUCCEEDED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&pending.multiHeap)))) {
            pending.multiDescInc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        }
    }
    if (pending.multiRootSig && pending.multiHeap && !pending.ghostMaskBuf) {
        D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
        D3D12_RESOURCE_DESC bd = {};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = 1024ULL * 544ULL * 8ULL; // Up to 8K (960x540 8x8 groups x 2 uints = 4.45 MB)
        bd.Height = 1;
        bd.DepthOrArraySize = 1;
        bd.MipLevels = 1;
        bd.Format = DXGI_FORMAT_UNKNOWN;
        bd.SampleDesc.Count = 1;
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&pending.ghostMaskBuf));
    }
    if (pending.multiRootSig && pending.multiHeap) {
        auto cloneMulti = [&](const uint8_t* bc, size_t len, const char* tag) -> ID3D12PipelineState* {
            D3D12_COMPUTE_PIPELINE_STATE_DESC d = *desc;
            d.pRootSignature = pending.multiRootSig;
            d.CS.pShaderBytecode = bc;
            d.CS.BytecodeLength = len;
            ID3D12PipelineState* p = nullptr;
            HRESULT hr = origCreateComputePSO(dev, &d, IID_PPV_ARGS(&p));
            if (FAILED(hr) && g_mfg.log) {
                g_mfg.log("[RDNA-MLFG] MFG ERROR: clone %s pass190_%s failed hr=0x%08lX\n", is8k ? "8K" : "4K", tag, hr);
            }
            return p;
        };
        if (is8k) {
            dst.psoMulti3 = cloneMulti(k_mfg_pass190_8k_m3, sizeof(k_mfg_pass190_8k_m3), "m3");
            dst.psoMulti4 = cloneMulti(k_mfg_pass190_8k_m4, sizeof(k_mfg_pass190_8k_m4), "m4");
            dst.psoMulti5 = cloneMulti(k_mfg_pass190_8k_m5, sizeof(k_mfg_pass190_8k_m5), "m5");
            dst.psoMulti6 = cloneMulti(k_mfg_pass190_8k_m6, sizeof(k_mfg_pass190_8k_m6), "m6");
        } else {
            dst.psoMulti3 = cloneMulti(k_mfg_pass190_m3, sizeof(k_mfg_pass190_m3), "m3");
            dst.psoMulti4 = cloneMulti(k_mfg_pass190_m4, sizeof(k_mfg_pass190_m4), "m4");
            dst.psoMulti5 = cloneMulti(k_mfg_pass190_m5, sizeof(k_mfg_pass190_m5), "m5");
            dst.psoMulti6 = cloneMulti(k_mfg_pass190_m6, sizeof(k_mfg_pass190_m6), "m6");
        }
        dst.psoNoHudPost = cloneMulti(k_mfg_pass190_nohud_post, sizeof(k_mfg_pass190_nohud_post), "nohud_post");
    }
    if (g_mfg.log) {
        g_mfg.log("[RDNA-MLFG] MFG: Cloned 10+4 %s pass190 PSOs (stock=%p fused m3=%p m4=%p m5=%p m6=%p)\n",
            is8k ? "8K" : "4K", stockPso, dst.psoMulti3, dst.psoMulti4, dst.psoMulti5, dst.psoMulti6);
    }
}

static DXGI_FORMAT hudFixStripSrgb(DXGI_FORMAT f) {
    if (f == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || f == DXGI_FORMAT_R8G8B8A8_TYPELESS) return DXGI_FORMAT_R8G8B8A8_UNORM;
    if (f == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB || f == DXGI_FORMAT_B8G8R8A8_TYPELESS) return DXGI_FORMAT_B8G8R8A8_UNORM;
    if (f == DXGI_FORMAT_R10G10B10A2_TYPELESS)  return DXGI_FORMAT_R10G10B10A2_UNORM;
    if (f == DXGI_FORMAT_R16G16B16A16_TYPELESS) return DXGI_FORMAT_R16G16B16A16_FLOAT;
    return f;
}

static bool hudFixFormatOk(DXGI_FORMAT f) {
    f = hudFixStripSrgb(f);
    return f == DXGI_FORMAT_R10G10B10A2_UNORM || f == DXGI_FORMAT_R16G16B16A16_FLOAT ||
           f == DXGI_FORMAT_R8G8B8A8_UNORM    || f == DXGI_FORMAT_B8G8R8A8_UNORM ||
           f == DXGI_FORMAT_R11G11B10_FLOAT;
}

static bool ensureExtraTextures(ID3D12Device* dev, ID3D12Resource* refOut, int neededLayers) {
    if (!dev || !refOut) return false;
    neededLayers = std::clamp(neededLayers, 1, MAX_EXTRA_FRAMES);
    D3D12_RESOURCE_DESC rd = refOut->GetDesc();
    // Enable UAV on ALL games whose output format supports UAV -> powers fused 1-dispatch pass190_multi (zero CopyResource!)
    const bool needUav = hudFixFormatOk(rd.Format);
    const DXGI_FORMAT wantFmt = needUav ? hudFixStripSrgb(rd.Format) : rd.Format;
    if (g_mfg.extraW != (UINT)rd.Width || g_mfg.extraH != rd.Height ||
        (g_mfg.extraFmt != wantFmt && g_mfg.extraFmt != rd.Format) ||
        (needUav && g_mfg.extraLayersAlloc > 0 && !g_mfg.extraUavCapable)) {
        const bool wasResizing = g_mfg.scResizing.exchange(true, std::memory_order_seq_cst);
        waitForActiveRealPresentsZero(500);
        drainPresentQueueGpu();
        releaseExtraTextures();
        if (!wasResizing) g_mfg.scResizing.store(false, std::memory_order_seq_cst);
    }
    if (g_mfg.extraLayersAlloc >= neededLayers && g_mfg.extraRing[0][neededLayers - 1]) {
        return true;
    }
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC nd = {};
    nd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    nd.Width = rd.Width; nd.Height = rd.Height;
    nd.DepthOrArraySize = 1; nd.MipLevels = 1;
    nd.SampleDesc.Count = 1;
    if (g_mfg.extraLayersAlloc == 0) {
        g_mfg.extraUavCapable = needUav;
    }
    nd.Format = g_mfg.extraUavCapable ? hudFixStripSrgb(rd.Format) : rd.Format;
    nd.Flags = g_mfg.extraUavCapable ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE;
    g_mfg.extraW = (UINT)rd.Width;
    g_mfg.extraH = rd.Height;
    g_mfg.extraFmt = nd.Format;
    for (int i = g_mfg.extraLayersAlloc; i < neededLayers; i++) {
        for (int s = 0; s < RING_SLOTS; s++) {
            HRESULT hrc = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &nd,
                    D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&g_mfg.extraRing[s][i]));
            if (FAILED(hrc) && nd.Flags != D3D12_RESOURCE_FLAG_NONE) {
                g_mfg.extraUavCapable = false;
                nd.Format = rd.Format;
                nd.Flags = D3D12_RESOURCE_FLAG_NONE;
                g_mfg.extraFmt = nd.Format;
                hrc = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &nd,
                    D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&g_mfg.extraRing[s][i]));
            }
            if (FAILED(hrc)) {
                // Clean up partially allocated layer i without breaking previously allocated layers!
                for (int k = 0; k < s; k++) {
                    if (g_mfg.extraRing[k][i]) { g_mfg.extraRing[k][i]->Release(); g_mfg.extraRing[k][i] = nullptr; }
                }
                return false;
            }
        }
        std::atomic_thread_fence(std::memory_order_release);
        g_mfg.extraLayersAlloc = i + 1;
    }
    if (g_mfg.log) {
        g_mfg.log("[RDNA-MLFG] MFG: Allocated %dx%d ring buffers lazily (%ux%u fmt=%d)\n",
            RING_SLOTS, g_mfg.extraLayersAlloc, g_mfg.extraW, g_mfg.extraH, (int)g_mfg.extraFmt);
    }
    return true;
}

static bool ensurePresentCmd(ID3D12Resource* bb) {
    if (!g_mfg.presentQueue || !bb) return false;
    if (!g_mfg.presentDev) {
        if (FAILED(g_mfg.presentQueue->GetDevice(IID_PPV_ARGS(&g_mfg.presentDev)))) return false;
    }
    if (!g_mfg.fence) {
        if (FAILED(g_mfg.presentDev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_mfg.fence)))) return false;
        g_mfg.fenceEv = CreateEventA(nullptr, FALSE, FALSE, nullptr);
    }
    if (!g_mfg.paceFence) {
        if (SUCCEEDED(g_mfg.presentDev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_mfg.paceFence)))) {
            g_mfg.paceFenceG0Evt = CreateEventA(nullptr, FALSE, FALSE, nullptr);
            g_mfg.paceFenceG1Evt = CreateEventA(nullptr, FALSE, FALSE, nullptr);
        }
    }
    for (int i = 0; i < CMD_RING_SLOTS; i++) {
        if (!g_mfg.cmdAlloc[i]) {
            if (FAILED(g_mfg.presentDev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&g_mfg.cmdAlloc[i])))) return false;
        }
        if (!g_mfg.cmdList[i]) {
            if (FAILED(g_mfg.presentDev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, g_mfg.cmdAlloc[i], nullptr, IID_PPV_ARGS(&g_mfg.cmdList[i])))) return false;
            g_mfg.cmdList[i]->Close();
        }
    }
    return true;
}

// Acquire a non-stalling CommandList from the 32-slot ring (only waits if that 32-subframes-old slot is still busy)
static ID3D12GraphicsCommandList* beginPresentCmd(uint32_t& outSlot) {
    outSlot = (g_mfg.cmdIdx++) % CMD_RING_SLOTS;
    UINT64 needed = g_mfg.cmdFenceVal[outSlot];
    if (needed > 0 && g_mfg.fence->GetCompletedValue() < needed) {
        LARGE_INTEGER w0{}, w1{};
        QueryPerformanceCounter(&w0);
        g_mfg.fence->SetEventOnCompletion(needed, g_mfg.fenceEv);
        WaitForSingleObject(g_mfg.fenceEv, 500);
        QueryPerformanceCounter(&w1);
        if (g_mfg.qpcFreq.QuadPart > 0) {
            double wMs = 1000.0 * double(w1.QuadPart - w0.QuadPart) / double(g_mfg.qpcFreq.QuadPart);
            double prev = g_mfg.maxBlitWaitMs.load(std::memory_order_relaxed);
            if (wMs > prev) g_mfg.maxBlitWaitMs.store(wMs, std::memory_order_relaxed);
        }
    }
    g_mfg.cmdAlloc[outSlot]->Reset();
    g_mfg.cmdList[outSlot]->Reset(g_mfg.cmdAlloc[outSlot], nullptr);
    return g_mfg.cmdList[outSlot];
}

// Non-blocking submit on presentQueue (ZERO CPU wait! GPU executes Copy -> Present strictly in-order!)
static void submitPresentCmdAsync(uint32_t slot) {
    g_mfg.cmdList[slot]->Close();
    ID3D12CommandList* lists[] = {g_mfg.cmdList[slot]};
    g_mfg.presentQueue->ExecuteCommandLists(1, lists);
    UINT64 fv = ++g_mfg.fenceVal;
    g_mfg.presentQueue->Signal(g_mfg.fence, fv);
    g_mfg.cmdFenceVal[slot] = fv;
}

// ============================================================================
// HUD-Fix: fused 1-dispatch GPU UI transfer onto G1..G4 (no game callback re-entry!)
// ============================================================================
static const char kHudFixHlsl[] =
    "Texture2D<float4> HudSrc : register(t0);\n"
    "Texture2D<float4> RawSrc : register(t1);\n"
    "RWTexture2D<float4> Dst0 : register(u0);\n"
    "RWTexture2D<float4> Dst1 : register(u1);\n"
    "RWTexture2D<float4> Dst2 : register(u2);\n"
    "RWTexture2D<float4> Dst3 : register(u3);\n"
    "cbuffer C : register(b0) { uint W; uint H; float Thr; uint Cnt; };\n"
    "float DiffAt(int2 p) {\n"
    "  p = clamp(p, int2(0, 0), int2((int)W - 1, (int)H - 1));\n"
    "  float3 d = abs(HudSrc[p].rgb - RawSrc[p].rgb);\n"
    "  return max(d.r, max(d.g, d.b));\n"
    "}\n"
    "[numthreads(8, 8, 1)]\n"
    "void main(uint3 id : SV_DispatchThreadID) {\n"
    "  if (id.x >= W || id.y >= H) return;\n"
    "  int2 p = int2(id.xy);\n"
    "  float m = 0.0f;\n"
    "  [unroll] for (int y = -1; y <= 1; y++) {\n"
    "    [unroll] for (int x = -1; x <= 1; x++) { m = max(m, DiffAt(p + int2(x, y))); }\n"
    "  }\n"
    "  if (m > Thr) {\n"
    "    float4 c = HudSrc[p];\n"
    "    Dst0[id.xy] = c;\n"
    "    if (Cnt > 1u) Dst1[id.xy] = c;\n"
    "    if (Cnt > 2u) Dst2[id.xy] = c;\n"
    "    if (Cnt > 3u) Dst3[id.xy] = c;\n"
    "  }\n"
    "}\n";

static void hudFixDisable(const char* why) {
    g_mfg.hudFixFailed = true;
    if (g_mfg.log) g_mfg.log("[RDNA-MLFG] HUD-FIX: disabled (%s)\n", why);
}

static bool ensureHudFixPipeline(ID3D12Device* dev) {
    if (g_mfg.hudFixFailed || !dev) return false;
    if (g_mfg.hudPso && g_mfg.hudRootSig && g_mfg.hudHeap && g_mfg.hudDev == dev) return true;
    if (g_mfg.hudPso)     { g_mfg.hudPso->Release();     g_mfg.hudPso = nullptr; }
    if (g_mfg.hudRootSig) { g_mfg.hudRootSig->Release(); g_mfg.hudRootSig = nullptr; }
    if (g_mfg.hudHeap)    { g_mfg.hudHeap->Release();    g_mfg.hudHeap = nullptr; }
    g_mfg.hudDescLayers = 0;

    using PfnD3DCompile = HRESULT (WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*,
                                            LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);
    HMODULE hc = LoadLibraryExA("d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!hc) hc = LoadLibraryA("d3dcompiler_47.dll");
    auto pCompile = hc ? (PfnD3DCompile)GetProcAddress(hc, "D3DCompile") : nullptr;
    if (!pCompile) { hudFixDisable("d3dcompiler_47.dll not found"); return false; }

    LARGE_INTEGER c0{}, c1{};
    QueryPerformanceCounter(&c0);
    ID3DBlob* cs = nullptr;
    ID3DBlob* err = nullptr;
    HRESULT hr = pCompile(kHudFixHlsl, sizeof(kHudFixHlsl) - 1, "noexcuse_hudfix", nullptr, nullptr,
                          "main", "cs_5_0", (1u << 15), 0, &cs, &err);
    QueryPerformanceCounter(&c1);
    if (FAILED(hr) || !cs) {
        if (g_mfg.log && err) g_mfg.log("[RDNA-MLFG] HUD-FIX: shader compile error: %s\n", (const char*)err->GetBufferPointer());
        if (err) err->Release();
        if (cs) cs->Release();
        hudFixDisable("shader compile failed");
        return false;
    }
    if (err) err->Release();

    D3D12_DESCRIPTOR_RANGE ranges[2] = {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 2;
    ranges[0].BaseShaderRegister = 0;
    ranges[0].OffsetInDescriptorsFromTableStart = 0;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[1].NumDescriptors = MAX_EXTRA_FRAMES;
    ranges[1].BaseShaderRegister = 0;
    ranges[1].OffsetInDescriptorsFromTableStart = 2;
    D3D12_ROOT_PARAMETER params[2] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants = {0, 0, 4};
    params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable = {2, ranges};
    params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.NumParameters = 2;
    rsd.pParameters = params;
    ID3DBlob* sig = nullptr;
    ID3DBlob* sigErr = nullptr;
    hr = zero_touch::dynD3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &sigErr);
    if (sigErr) sigErr->Release();
    if (FAILED(hr) || !sig) { cs->Release(); hudFixDisable("root signature serialize failed"); return false; }
    hr = dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g_mfg.hudRootSig));
    sig->Release();
    if (FAILED(hr)) { cs->Release(); hudFixDisable("CreateRootSignature failed"); return false; }

    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = g_mfg.hudRootSig;
    pd.CS = {cs->GetBufferPointer(), cs->GetBufferSize()};
    hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g_mfg.hudPso));
    cs->Release();
    if (FAILED(hr)) { hudFixDisable("CreateComputePipelineState failed"); return false; }

    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = RING_SLOTS * (2 + MAX_EXTRA_FRAMES);
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&g_mfg.hudHeap)))) { hudFixDisable("CreateDescriptorHeap failed"); return false; }
    g_mfg.hudDescInc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    g_mfg.hudDev = dev;
    if (g_mfg.log && g_mfg.qpcFreq.QuadPart > 0) {
        g_mfg.log("[RDNA-MLFG] HUD-FIX: fused 1-dispatch pipeline ready (cs_5_0 compiled in %.1f ms)\n",
            1000.0 * double(c1.QuadPart - c0.QuadPart) / double(g_mfg.qpcFreq.QuadPart));
    }
    return true;
}

static bool ensureHudRawTextures(ID3D12Device* dev) {
    if (!dev || !g_mfg.extraUavCapable || g_mfg.extraW == 0) return false;
    if (g_mfg.g0RawRing[RING_SLOTS - 1]) return true;
    D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC nd = {};
    nd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    nd.Width = g_mfg.extraW; nd.Height = g_mfg.extraH;
    nd.DepthOrArraySize = 1; nd.MipLevels = 1;
    nd.Format = hudFixStripSrgb(g_mfg.extraFmt); nd.SampleDesc.Count = 1;
    nd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    bool uavOk = true;
    for (int s = 0; s < RING_SLOTS; s++) {
        if (g_mfg.g0RawRing[s]) continue;
        HRESULT hrc = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &nd,
                D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&g_mfg.g0RawRing[s]));
        if (FAILED(hrc) && nd.Flags != D3D12_RESOURCE_FLAG_NONE) {
            uavOk = false;
            nd.Format = g_mfg.extraFmt;
            nd.Flags = D3D12_RESOURCE_FLAG_NONE;
            hrc = dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &nd,
                D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&g_mfg.g0RawRing[s]));
        }
        if (FAILED(hrc)) {
            return false;
        }
        g_mfg.g0RawFilled[s].store(false, std::memory_order_release);
    }
    g_mfg.hudRawUavCapable = uavOk;
    return true;
}

static bool hudFixWanted() {
    return g_mfg.hudFixEnabled && !g_mfg.hudFixFailed && g_mfg.extraUavCapable &&
           g_mfg.hasPresentCb.load(std::memory_order_acquire);
}

static void submitHudFix(ID3D12Resource* bb0, int slot, int cnt) {
    if (!bb0 || slot < 0 || slot >= RING_SLOTS || cnt <= 0 || cnt > MAX_EXTRA_FRAMES) return;
    if (!hudFixWanted() || !g_mfg.g0RawRing[slot] || !g_mfg.g0RawFilled[slot].load(std::memory_order_acquire)) return;
    for (int e = 0; e < cnt; ++e) if (!g_mfg.extraRing[slot][e]) return;
    ID3D12Device* dev = g_mfg.presentDev;
    if (!ensureHudFixPipeline(dev)) return;

    D3D12_RESOURCE_DESC bd = bb0->GetDesc();
    if ((UINT)bd.Width != g_mfg.extraW || bd.Height != g_mfg.extraH || hudFixStripSrgb(bd.Format) != hudFixStripSrgb(g_mfg.extraFmt)) {
        if (!g_mfg.hudFixLogged && g_mfg.log) {
            g_mfg.hudFixLogged = true;
            g_mfg.log("[RDNA-MLFG] HUD-FIX: skipped (backbuffer %llux%u fmt=%d != FG output %ux%u fmt=%d)\n",
                (unsigned long long)bd.Width, bd.Height, (int)bd.Format, g_mfg.extraW, g_mfg.extraH, (int)g_mfg.extraFmt);
        }
        return;
    }
    const DXGI_FORMAT uavFmt = hudFixStripSrgb(g_mfg.extraFmt);
    if (!g_mfg.hudTex) {
        D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC nd = {};
        nd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        nd.Width = g_mfg.extraW; nd.Height = g_mfg.extraH;
        nd.DepthOrArraySize = 1; nd.MipLevels = 1;
        nd.Format = uavFmt; nd.SampleDesc.Count = 1;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &nd,
                D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&g_mfg.hudTex)))) {
            hudFixDisable("hudTex allocation failed");
            return;
        }
        g_mfg.hudDescLayers = 0;
    }
    constexpr int STRIDE = 2 + MAX_EXTRA_FRAMES;
    const int curLayers = g_mfg.extraLayersAlloc;
    std::atomic_thread_fence(std::memory_order_acquire);
    if (g_mfg.hudDescLayers != curLayers) {
        drainPresentQueueGpu();
        D3D12_CPU_DESCRIPTOR_HANDLE base = g_mfg.hudHeap->GetCPUDescriptorHandleForHeapStart();
        D3D12_SHADER_RESOURCE_VIEW_DESC sv = {};
        sv.Format = uavFmt;
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sv.Texture2D.MipLevels = 1;
        D3D12_UNORDERED_ACCESS_VIEW_DESC uv = {};
        uv.Format = uavFmt;
        uv.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        for (int s = 0; s < RING_SLOTS; s++) {
            if (!g_mfg.g0RawRing[s] || !g_mfg.extraRing[s][0]) continue;
            SIZE_T idx = (SIZE_T)(s * STRIDE);
            D3D12_CPU_DESCRIPTOR_HANDLE h0 = {base.ptr + idx * g_mfg.hudDescInc};
            dev->CreateShaderResourceView(g_mfg.hudTex, &sv, h0);
            dev->CreateShaderResourceView(g_mfg.g0RawRing[s], &sv, {h0.ptr + g_mfg.hudDescInc});
            for (int e = 0; e < MAX_EXTRA_FRAMES; e++) {
                ID3D12Resource* target = (e < curLayers && g_mfg.extraRing[s][e])
                    ? g_mfg.extraRing[s][e] : g_mfg.extraRing[s][0];
                dev->CreateUnorderedAccessView(target, nullptr, &uv, {h0.ptr + (SIZE_T)(2 + e) * g_mfg.hudDescInc});
            }
        }
        g_mfg.hudDescLayers = curLayers;
    }

    uint32_t cmdSlot = 0;
    ID3D12GraphicsCommandList* cl = beginPresentCmd(cmdSlot);
    ID3D12Resource* raw = g_mfg.g0RawRing[slot];

    D3D12_RESOURCE_BARRIER b1[2] = {};
    b1[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b1[0].Transition = {bb0, 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE};
    b1[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b1[1].Transition = {g_mfg.hudTex, 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST};
    cl->ResourceBarrier(2, b1);
    cl->CopyResource(g_mfg.hudTex, bb0);

    D3D12_RESOURCE_BARRIER b2[3 + MAX_EXTRA_FRAMES] = {};
    UINT n2 = 0;
    b2[n2].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b2[n2++].Transition = {bb0, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT};
    b2[n2].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b2[n2++].Transition = {g_mfg.hudTex, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
    b2[n2].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b2[n2++].Transition = {raw, 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
    for (int e = 0; e < cnt; ++e) {
        b2[n2].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b2[n2++].Transition = {g_mfg.extraRing[slot][e], 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
    }
    cl->ResourceBarrier(n2, b2);

    ID3D12DescriptorHeap* heaps[] = {g_mfg.hudHeap};
    cl->SetDescriptorHeaps(1, heaps);
    cl->SetComputeRootSignature(g_mfg.hudRootSig);
    cl->SetPipelineState(g_mfg.hudPso);
    const float thr = (uavFmt == DXGI_FORMAT_R10G10B10A2_UNORM) ? (2.5f / 1023.0f)
                    : (uavFmt == DXGI_FORMAT_R8G8B8A8_UNORM || uavFmt == DXGI_FORMAT_B8G8R8A8_UNORM) ? (1.5f / 255.0f)
                    : 0.004f;
    uint32_t thrBits = 0;
    memcpy(&thrBits, &thr, sizeof(thrBits));
    const uint32_t consts[4] = {g_mfg.extraW, g_mfg.extraH, thrBits, (uint32_t)cnt};
    cl->SetComputeRoot32BitConstants(0, 4, consts, 0);
    const D3D12_GPU_DESCRIPTOR_HANDLE gbase = g_mfg.hudHeap->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE gh = {gbase.ptr + (UINT64)(slot * STRIDE) * g_mfg.hudDescInc};
    cl->SetComputeRootDescriptorTable(1, gh);
    cl->Dispatch((g_mfg.extraW + 7u) / 8u, (g_mfg.extraH + 7u) / 8u, 1);

    D3D12_RESOURCE_BARRIER b3[2 + MAX_EXTRA_FRAMES] = {};
    UINT n3 = 0;
    b3[n3].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b3[n3++].Transition = {g_mfg.hudTex, 0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON};
    b3[n3].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b3[n3++].Transition = {raw, 0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON};
    for (int e = 0; e < cnt; ++e) {
        b3[n3].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b3[n3++].Transition = {g_mfg.extraRing[slot][e], 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON};
    }
    cl->ResourceBarrier(n3, b3);
    submitPresentCmdAsync(cmdSlot);

    if (!g_mfg.hudFixLogged && g_mfg.log) {
        g_mfg.hudFixLogged = true;
        g_mfg.log("[RDNA-MLFG] HUD-FIX: ACTIVE (1-dispatch G0 UI -> %d extra frame(s), %ux%u fmt=%d thr=%.4f)\n",
            cnt, g_mfg.extraW, g_mfg.extraH, (int)g_mfg.extraFmt, thr);
    }
}

static HANDLE getThreadHiResTimer() {
    using PfnCreateWaitableTimerExW = HANDLE (WINAPI*)(LPSECURITY_ATTRIBUTES, LPCWSTR, DWORD, DWORD);
    static std::atomic<bool> sLoaded{false};
    static PfnCreateWaitableTimerExW sCreateTimerEx = nullptr;
    if (!sLoaded.load(std::memory_order_acquire)) {
        HMODULE k32 = GetModuleHandleA("kernel32.dll");
        if (k32) {
            sCreateTimerEx = (PfnCreateWaitableTimerExW)GetProcAddress(k32, "CreateWaitableTimerExW");
        }
        sLoaded.store(true, std::memory_order_release);
    }
    struct TlsTimer {
        HANDLE h = nullptr;
        bool   tried = false;
        ~TlsTimer() { if (h) { CloseHandle(h); h = nullptr; } }
    };
    static thread_local TlsTimer tls;
    if (!tls.tried) {
        tls.tried = true;
        if (sCreateTimerEx) {
            // CREATE_WAITABLE_TIMER_HIGH_RESOLUTION = 0x00000002 (Win10 1803+ / Win11)
            tls.h = sCreateTimerEx(nullptr, nullptr, 0x00000002u, TIMER_ALL_ACCESS);
        }
    }
    return tls.h;
}

static void hybridWaitUntil(
    int64_t targetQpc,
    double maxWaitMs,
    ID3D12Fence* watchFence = nullptr,
    UINT64 watchVal = 0,
    HANDLE watchEvt = nullptr,
    int64_t* outFenceDoneQpc = nullptr)
{
    if (outFenceDoneQpc) *outFenceDoneQpc = 0;
    if (g_mfg.qpcFreq.QuadPart <= 0 || maxWaitMs <= 0.1) return;
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    int64_t maxTicks = (int64_t)(maxWaitMs * (double)g_mfg.qpcFreq.QuadPart / 1000.0);
    if (targetQpc > now.QuadPart + maxTicks) targetQpc = now.QuadPart + maxTicks;

    bool watchArmed = false;
    auto checkWatch = [&]() {
        if (!watchFence || !outFenceDoneQpc || *outFenceDoneQpc != 0) return;
        if (watchFence->GetCompletedValue() >= watchVal) {
            LARGE_INTEGER fq{};
            QueryPerformanceCounter(&fq);
            *outFenceDoneQpc = fq.QuadPart;
            watchFence = nullptr;
            watchArmed = false;
        }
    };
    checkWatch();
    if (watchFence && watchEvt && outFenceDoneQpc && *outFenceDoneQpc == 0) {
        ResetEvent(watchEvt);
        if (SUCCEEDED(watchFence->SetEventOnCompletion(watchVal, watchEvt))) {
            watchArmed = true;
        }
    }

    HANDLE hTimer = getThreadHiResTimer();
    const int64_t spinMargin = hTimer
        ? ((g_mfg.qpcFreq.QuadPart * 65LL) / 100000LL)  // 0.65 ms spin margin with hi-res kernel timer
        : ((g_mfg.qpcFreq.QuadPart * 16LL) / 10000LL);  // 1.60 ms fallback spin margin for Sleep()

    while (now.QuadPart < targetQpc) {
        if (g_mfg.scShuttingDown.load(std::memory_order_relaxed) ||
            g_mfg.scResizing.load(std::memory_order_relaxed)) {
            return;
        }
        checkWatch();
        int64_t rem = targetQpc - now.QuadPart;
        if (rem > spinMargin) {
            if (hTimer) {
                int64_t wait100ns = (int64_t)((double)(rem - spinMargin) * (10000000.0 / (double)g_mfg.qpcFreq.QuadPart));
                if (wait100ns >= 2500LL) {
                    if (wait100ns > 200000LL) wait100ns = 200000LL; // 20 ms chunk cap for responsive resize/shutdown
                    LARGE_INTEGER due{};
                    due.QuadPart = -wait100ns;
                    if (SetWaitableTimer(hTimer, &due, 0, nullptr, nullptr, FALSE)) {
                        if (watchArmed && watchEvt) {
                            HANDLE hs[2] = { hTimer, watchEvt };
                            DWORD wr = WaitForMultipleObjects(2, hs, FALSE, 30);
                            if (wr == WAIT_OBJECT_0 + 1) {
                                checkWatch();
                            }
                        } else {
                            WaitForSingleObject(hTimer, 30);
                        }
                    } else {
                        SwitchToThread();
                    }
                } else {
                    SwitchToThread();
                }
            } else {
                DWORD ms = (DWORD)(((rem - spinMargin) * 1000LL) / g_mfg.qpcFreq.QuadPart);
                if (ms >= 1) Sleep(std::min<DWORD>(ms, 20u));
                else SwitchToThread();
            }
        } else {
            YieldProcessor();
        }
        QueryPerformanceCounter(&now);
    }
    checkWatch();
}

static void recordCopy(ID3D12GraphicsCommandList* cl, ID3D12Resource* dst, ID3D12Resource* src) {
    if (!g_mfg.cachedBbValid) {
        D3D12_RESOURCE_DESC dd = dst->GetDesc();
        g_mfg.cachedBbW = (UINT)dd.Width;
        g_mfg.cachedBbH = dd.Height;
        g_mfg.cachedBbFmt = dd.Format;
        g_mfg.cachedBbValid = true;
    }
    UINT sw = g_mfg.extraW;
    UINT sh = g_mfg.extraH;
    DXGI_FORMAT sfmt = g_mfg.extraFmt;
    if (sw == 0 || sh == 0 || sfmt == DXGI_FORMAT_UNKNOWN) {
        D3D12_RESOURCE_DESC sd = src->GetDesc();
        sw = (UINT)sd.Width;
        sh = sd.Height;
        sfmt = sd.Format;
    }
    if (sw == g_mfg.cachedBbW && sh == g_mfg.cachedBbH && hudFixStripSrgb(sfmt) == hudFixStripSrgb(g_mfg.cachedBbFmt)) {
        cl->CopyResource(dst, src);
    } else if (hudFixStripSrgb(sfmt) == hudFixStripSrgb(g_mfg.cachedBbFmt)) {
        UINT cw = std::min(sw, g_mfg.cachedBbW);
        UINT ch = std::min(sh, g_mfg.cachedBbH);
        D3D12_TEXTURE_COPY_LOCATION dLoc = {dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX}; dLoc.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION sLoc = {src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX}; sLoc.SubresourceIndex = 0;
        D3D12_BOX box = {0, 0, 0, cw, ch, 1};
        cl->CopyTextureRegion(&dLoc, 0, 0, 0, &sLoc, &box);
    }
}

// Fused non-blocking GPU submission: optionally copies srcTex->bb and/or draws overlay!
static void submitSubFrameBlitAsync(
    ID3D12Resource* bb,
    ID3D12Resource* srcTex,
    D3D12_RESOURCE_STATES srcRestState,
    bool drawOverlay,
    bool fgActive)
{
    uint32_t slot = 0;
    ID3D12GraphicsCommandList* cl = beginPresentCmd(slot);

    if (srcTex) {
        D3D12_RESOURCE_BARRIER b1[2] = {};
        b1[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b1[0].Transition = {srcTex, 0, srcRestState, D3D12_RESOURCE_STATE_COPY_SOURCE};
        b1[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b1[1].Transition = {bb, 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST};
        cl->ResourceBarrier(2, b1);

        recordCopy(cl, bb, srcTex);

        D3D12_RESOURCE_BARRIER b2[2] = {};
        b2[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b2[0].Transition = {srcTex, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, srcRestState};
        b2[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b2[1].Transition = {bb, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT};
        cl->ResourceBarrier(2, b2);
    }

    if (drawOverlay && g_mfg.overlay.shouldDraw()) {
        OverlaySettings snap{};
        { std::lock_guard<std::mutex> lk(g_mfg.cfgMtx); snap = g_mfg.uiCfg; }
        g_mfg.overlay.drawOntoBackBuffer(
            g_mfg.presentDev, cl, bb,
            snap,
            g_mfg.multiplier.load(std::memory_order_acquire),
            g_mfg.cachedMonitorHz.load(std::memory_order_relaxed),
            fgActive,
            g_mfg.liveBaseFps.load(std::memory_order_relaxed),
            g_mfg.liveOutFps.load(std::memory_order_relaxed),
            g_mfg.liveBaseMs.load(std::memory_order_relaxed),
            g_mfg.liveOutMs.load(std::memory_order_relaxed),
            g_mfg.liveJitterMs.load(std::memory_order_relaxed),
            g_mfg.tele.gpuTs.liveMlfgGpuMs.load(std::memory_order_relaxed),
            g_mfg.liveGpuUtilPct.load(std::memory_order_relaxed),
            g_mfg.tele.benchRecording.load(std::memory_order_relaxed),
            g_mfg.tele.getBenchElapsedSec(),
            g_mfg.backendArchGen.load(std::memory_order_relaxed),
            g_mfg.tele.telemetryEnabled.load(std::memory_order_relaxed),
            g_mfg.tele.collectLogState.load(std::memory_order_relaxed),
            g_mfg.activeRdna2Int8.load(std::memory_order_relaxed),
            g_mfg.activeNeuralScalePct.load(std::memory_order_relaxed),
            g_mfg.lastKnownTransferFunc.load(std::memory_order_relaxed),
            g_mfg.hudlessGuardStatus.load(std::memory_order_relaxed));
    }

    submitPresentCmdAsync(slot);
}

// ============================================================================
// CommandList hooks active ONLY during ffxDispatch(0x00020003) when Mult >= 3!
// ============================================================================
static void copyOutToExtra(ID3D12GraphicsCommandList* cl, ID3D12Resource* dst) {
    // UNORDERED_ACCESS -> COPY_SOURCE transition already flushes prior UAV writes; separate UAV barrier is redundant
    D3D12_RESOURCE_BARRIER b[2] = {};
    b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b[0].Transition = {g_mfg.curDispatchOut, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
    b[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b[1].Transition = {dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST};
    cl->ResourceBarrier(2, b);
    cl->CopyResource(dst, g_mfg.curDispatchOut);
    D3D12_RESOURCE_BARRIER b2[2] = {};
    b2[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b2[0].Transition = {g_mfg.curDispatchOut, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
    b2[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b2[1].Transition = {dst, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON};
    cl->ResourceBarrier(2, b2);
}

static void STDMETHODCALLTYPE hook_MfgSetPSO(ID3D12GraphicsCommandList* cl, ID3D12PipelineState* pso) {
    if (cl == g_mfg.curDispatchCl.load(std::memory_order_acquire)) {
        g_mfg.curClPso = pso;
        const auto* cp = g_mfg.activeDispatchCtx;
        if (cp) {
            const int pid = findMlfgPassId(cp->scale, pso);
            g_mfg.curClPassId = pid;
            if (pid >= 0 && pid <= 190) {
                if (cp->hotSwap.enabled && cp->hotSwap.activeShaderSet != cp->hotSwap.initShaderSet) {
                    ID3D12PipelineState* alt = cp->hotSwap.setPsos[cp->hotSwap.activeShaderSet][pid];
                    if (alt) pso = alt;
                }
                if (activeScaleSlot(cp->scale) != nullptr) {
                    if (pid == 0   && cp->hotSwap.psoPass0Scaled)   pso = cp->hotSwap.psoPass0Scaled;
                    else if (pid == 152 && cp->hotSwap.psoPass152Scaled) pso = cp->hotSwap.psoPass152Scaled;
                    else if (pid == 190 && cp->hotSwap.psoPass190Scaled) pso = cp->hotSwap.psoPass190Scaled;
                }
            }
        } else {
            g_mfg.curClPassId = -1;
        }
    }
    auto psoFn = g_mfg.origSetPSO.load(std::memory_order_relaxed);
    const int ovCnt = g_mfg.clVtOverrideCount.load(std::memory_order_relaxed);
    if (ovCnt > 0) {
        std::atomic_thread_fence(std::memory_order_acquire);
        void** vt = *(void***)cl;
        for (int i = 0; i < ovCnt; ++i) {
            if (g_mfg.clVtOverrides[i].vt == vt) {
                psoFn = g_mfg.clVtOverrides[i].origSetPSO.load(std::memory_order_acquire);
                break;
            }
        }
    }
    psoFn(cl, pso);
}

static EngineState::PfnDevCopySimple resolveDevCopySimple(ID3D12Device* dev) {
    auto fn = g_mfg.origDevCopySimple.load(std::memory_order_relaxed);
    const int ovCnt = g_mfg.devCopyOverrideCount.load(std::memory_order_relaxed);
    if (ovCnt > 0 && dev) {
        std::atomic_thread_fence(std::memory_order_acquire);
        void** vt = *(void***)dev;
        for (int i = 0; i < ovCnt; ++i) {
            if (g_mfg.devCopyOverrides[i].vt == vt) {
                return g_mfg.devCopyOverrides[i].orig.load(std::memory_order_acquire);
            }
        }
    }
    return fn;
}

static void STDMETHODCALLTYPE hook_MfgCopyDescSimple(
    ID3D12Device* dev, UINT num,
    D3D12_CPU_DESCRIPTOR_HANDLE dst, D3D12_CPU_DESCRIPTOR_HANDLE src,
    D3D12_DESCRIPTOR_HEAP_TYPE heapType)
{
    if (heapType == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV &&
        g_mfg.curDispatchCl.load(std::memory_order_acquire) != nullptr &&
        GetCurrentThreadId() == g_mfg.curDispatchTid.load(std::memory_order_relaxed))
    {
        uint32_t w = (g_mfg.recentCopyHead++) & (EngineState::RECENT_COPY_CAP - 1u);
        g_mfg.recentCopies[w] = { dst.ptr, src.ptr, num };
    }
    auto origFn = resolveDevCopySimple(dev);
    origFn(dev, num, dst, src, heapType);
}

static bool ensureDevCopyHookedLocked(ID3D12Device* dev) {
    if (!dev) return false;
    void** dvt = *(void***)dev;
    if (!dvt) return false;
    auto curFn = (EngineState::PfnDevCopySimple)dvt[24];
    if (curFn == &hook_MfgCopyDescSimple) return true;
    if (!curFn) return false;

    auto primFn = g_mfg.origDevCopySimple.load(std::memory_order_relaxed);
    const int ovCnt = g_mfg.devCopyOverrideCount.load(std::memory_order_relaxed);
    if (!primFn) {
        g_mfg.origDevCopySimple.store(curFn, std::memory_order_release);
    } else if (curFn != primFn) {
        int found = -1;
        for (int i = 0; i < ovCnt; ++i) {
            if (g_mfg.devCopyOverrides[i].vt == dvt) {
                g_mfg.devCopyOverrides[i].orig.store(curFn, std::memory_order_release);
                found = i;
                break;
            }
        }
        if (found < 0) {
            if (ovCnt >= EngineState::MAX_DEV_COPY_OVERRIDES) return false;
            g_mfg.devCopyOverrides[ovCnt].vt = dvt;
            g_mfg.devCopyOverrides[ovCnt].orig.store(curFn, std::memory_order_release);
            g_mfg.devCopyOverrideCount.store(ovCnt + 1, std::memory_order_release);
        }
    }
    DWORD oldP = 0;
    if (!VirtualProtect(&dvt[24], sizeof(void*), PAGE_READWRITE, &oldP)) return false;
    InterlockedExchangePointer(&dvt[24], (void*)&hook_MfgCopyDescSimple);
    if (oldP != PAGE_READWRITE) VirtualProtect(&dvt[24], sizeof(void*), oldP, &oldP);
    return true;
}

static void STDMETHODCALLTYPE hook_MfgSetHeaps(ID3D12GraphicsCommandList* cl, UINT numHeaps, ID3D12DescriptorHeap* const* heaps) {
    if (cl == g_mfg.curDispatchCl.load(std::memory_order_acquire) && heaps && numHeaps > 0) {
        const UINT cnt = std::min<UINT>(numHeaps, 2u);
        g_mfg.curAmdHeapCount = cnt;
        for (UINT i = 0; i < cnt; ++i) {
            g_mfg.curAmdHeaps[i] = heaps[i];
            if (heaps[i] && heaps[i]->GetDesc().Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) {
                g_mfg.curAmdHeapCpu = heaps[i]->GetCPUDescriptorHandleForHeapStart().ptr;
                g_mfg.curAmdHeapGpu = heaps[i]->GetGPUDescriptorHandleForHeapStart().ptr;
            }
        }
    }
    auto fn = g_mfg.origSetHeaps.load(std::memory_order_relaxed);
    const int ovCnt = g_mfg.clVtOverrideCount.load(std::memory_order_relaxed);
    if (ovCnt > 0) {
        std::atomic_thread_fence(std::memory_order_acquire);
        void** vt = *(void***)cl;
        for (int i = 0; i < ovCnt; ++i) {
            if (g_mfg.clVtOverrides[i].vt == vt) {
                fn = g_mfg.clVtOverrides[i].origSetHeaps.load(std::memory_order_acquire);
                break;
            }
        }
    }
    fn(cl, numHeaps, heaps);
}

static void STDMETHODCALLTYPE hook_MfgSetRootSig(ID3D12GraphicsCommandList* cl, ID3D12RootSignature* rs) {
    if (cl == g_mfg.curDispatchCl.load(std::memory_order_acquire)) {
        g_mfg.curAmdRootSig = rs;
    }
    auto fn = g_mfg.origSetRootSig.load(std::memory_order_relaxed);
    const int ovCnt = g_mfg.clVtOverrideCount.load(std::memory_order_relaxed);
    if (ovCnt > 0) {
        std::atomic_thread_fence(std::memory_order_acquire);
        void** vt = *(void***)cl;
        for (int i = 0; i < ovCnt; ++i) {
            if (g_mfg.clVtOverrides[i].vt == vt) {
                fn = g_mfg.clVtOverrides[i].origSetRootSig.load(std::memory_order_acquire);
                break;
            }
        }
    }
    fn(cl, rs);
}

static void STDMETHODCALLTYPE hook_MfgSetRootTbl(ID3D12GraphicsCommandList* cl, UINT slot, D3D12_GPU_DESCRIPTOR_HANDLE gh) {
    if (cl == g_mfg.curDispatchCl.load(std::memory_order_acquire) && slot < 4u) {
        g_mfg.curAmdRootTbl[slot] = gh.ptr;
    }
    auto fn = g_mfg.origSetRootTbl.load(std::memory_order_relaxed);
    const int ovCnt = g_mfg.clVtOverrideCount.load(std::memory_order_relaxed);
    if (ovCnt > 0) {
        std::atomic_thread_fence(std::memory_order_acquire);
        void** vt = *(void***)cl;
        for (int i = 0; i < ovCnt; ++i) {
            if (g_mfg.clVtOverrides[i].vt == vt) {
                fn = g_mfg.clVtOverrides[i].origSetRootTbl.load(std::memory_order_acquire);
                break;
            }
        }
    }
    fn(cl, slot, gh);
}

static void STDMETHODCALLTYPE hook_MfgSetCBV(ID3D12GraphicsCommandList* cl, UINT slot, D3D12_GPU_VIRTUAL_ADDRESS addr) {
    if (cl == g_mfg.curDispatchCl.load(std::memory_order_acquire)) {
        const auto* cp = g_mfg.activeDispatchCtx;
        const auto* sl = cp ? activeScaleSlot(cp->scale) : nullptr;
        const int pid = g_mfg.curClPassId;
        if (sl && sl->cbGpuAddr != 0 && pid >= 0) {
            // pass0, pass152, pass190 bind b0 at slot=2 and b1 (CsTensorSizes) at slot=3;
            // all other 188 passes bind ONLY b1 (CsTensorSizes) at slot=1 or slot=2.
            const bool isTensorSizes = (pid == 0 || pid == 152 || pid == 190) ? (slot == 3u) : true;
            if (isTensorSizes) {
                addr = sl->cbGpuAddr;
            }
        }
        if (slot < 4u) {
            g_mfg.curAmdCbv[slot] = addr;
        }
    }
    auto cbvFn = g_mfg.origSetCBV.load(std::memory_order_relaxed);
    const int ovCnt = g_mfg.clVtOverrideCount.load(std::memory_order_relaxed);
    if (ovCnt > 0) {
        std::atomic_thread_fence(std::memory_order_acquire);
        void** vt = *(void***)cl;
        for (int i = 0; i < ovCnt; ++i) {
            if (g_mfg.clVtOverrides[i].vt == vt) {
                cbvFn = g_mfg.clVtOverrides[i].origSetCBV.load(std::memory_order_acquire);
                break;
            }
        }
    }
    cbvFn(cl, slot, addr);
}

static const char kDiagInspHlsl[] =
    "cbuffer B0 : register(b0) {\n"
    "  uint2 renderSize; uint2 displaySize;\n"
    "  int reset; uint tf; int hudAtt; int flags;\n"
    "  float2 minMaxLum; float2 rectMin; float2 rectMax; uint2 pad1;\n"
    "};\n"
    "Texture2D<float4> t1_rgb0 : register(t1);\n"
    "Texture2D<float4> t2_rgb1 : register(t2);\n"
    "Texture2D<float2> t3_f0   : register(t3);\n"
    "Texture2D<float2> t4_f1   : register(t4);\n"
    "Texture2D<uint2>  t5_s0   : register(t5);\n"
    "Texture2D<uint2>  t6_s1   : register(t6);\n"
    "Texture2D<float4> t7_ui   : register(t7);\n"
    "RWByteAddressBuffer Out   : register(u0);\n"
    "float3 s2l(float3 c) { float3 x = max(c, 0.0f); return x * (x * (x * 0.305306011f + 0.682171111f) + 0.012522878f); }\n"
    "float hudA(float3 a, float3 b) {\n"
    "  float3 d = abs(a - b); if (max(d.r, max(d.g, d.b)) <= 0.002f) return 0.0f;\n"
    "  float3 la = (tf == 0u) ? s2l(a) : a; float3 lb = (tf == 0u) ? s2l(b) : b;\n"
    "  float3 mx = max(la, lb); float3 mn = min(la, lb);\n"
    "  float3 rt = float3(mx.r!=0?mn.r/mx.r:0, mx.g!=0?mn.g/mx.g:0, mx.b!=0?mn.b/mx.b:0);\n"
    "  float3 rel = saturate((1.0f - rt) * 10.0f);\n"
    "  return max(rel.r, max(rel.g, rel.b));\n"
    "}\n"
    "[numthreads(1,1,1)]\n"
    "void main() {\n"
    "  uint W, H, fW, fH;\n"
    "  t1_rgb0.GetDimensions(W, H);\n"
    "  t3_f0.GetDimensions(fW, fH);\n"
    "  int2 c = int2(W / 2u, H / 2u);\n"
    "  float3 c0 = t1_rgb0.Load(int3(c, 0)).rgb;\n"
    "  float3 c1 = t2_rgb1.Load(int3(c, 0)).rgb;\n"
    "  float3 ui = t7_ui.Load(int3(c, 0)).rgb;\n"
    "  float2 f0 = t3_f0.Load(int3(int2(fW / 2u, fH / 2u), 0)).xy;\n"
    "  float2 f1 = t4_f1.Load(int3(int2(fW / 2u, fH / 2u), 0)).xy;\n"
    "  float aC = hudA(c1, ui);\n"
    "  uint hiCnt = 0u;\n"
    "  uint rgb1Lit = 0u;\n"
    "  uint rgb1Any = 0u;\n"
    "  uint uiLit = 0u;\n"
    "  float maxF = 0.0f;\n"
    "  [unroll] for (uint gy = 1u; gy <= 5u; ++gy) {\n"
    "    [unroll] for (uint gx = 1u; gx <= 5u; ++gx) {\n"
    "      int2 p = int2((W * gx) / 6u, (H * gy) / 6u);\n"
    "      float3 p1 = t2_rgb1.Load(int3(p, 0)).rgb;\n"
    "      float3 pu = t7_ui.Load(int3(p, 0)).rgb;\n"
    "      float m1 = max(p1.r, max(p1.g, p1.b));\n"
    "      if (m1 > 0.004f)  rgb1Lit++;\n"
    "      if (m1 > 0.0002f) rgb1Any++;\n"
    "      if (max(pu.r, max(pu.g, pu.b)) > 0.015f) uiLit++;\n"
    "      float a = hudA(p1, pu);\n"
    "      if (a >= 0.999f) hiCnt++;\n"
    "      int2 fp = int2((fW * gx) / 6u, (fH * gy) / 6u);\n"
    "      float2 fv = t3_f0.Load(int3(fp, 0)).xy;\n"
    "      uint sW, sH; t5_s0.GetDimensions(sW, sH);\n"
    "      int2 sp = int2((sW * gx) / 6u, (sH * gy) / 6u);\n"
    "      uint2 rs = t5_s0.Load(int3(sp, 0));\n"
    "      float2 sv = (rs.x != 2080340991u && rs.y >= 1u) ? float2(f16tof32(rs.x & 0xFFFFu), f16tof32(rs.x >> 16u)) : float2(0.0f, 0.0f);\n"
    "      if (!isfinite(sv.x) || !isfinite(sv.y) || abs(sv.x) > 4.0f || abs(sv.y) > 4.0f) sv = float2(0.0f, 0.0f);\n"
    "      maxF = max(maxF, max(length(fv), length(sv)));\n"
    "    }\n"
    "  }\n"
    "  Out.Store4(0,  uint4(renderSize.x, renderSize.y, displaySize.x, displaySize.y));\n"
    "  Out.Store4(16, uint4((uint)reset, tf, (uint)hudAtt, (uint)flags));\n"
    "  Out.Store4(32, asuint(float4(rectMin.x, rectMin.y, rectMax.x, rectMax.y)));\n"
    "  Out.Store4(48, uint4(W, H, hiCnt | (uiLit << 8u) | (rgb1Lit << 16u) | (rgb1Any << 24u), asuint(aC)));\n"
    "  Out.Store4(64, asuint(float4(c0.r, c0.g, c0.b, maxF)));\n"
    "  Out.Store4(80, asuint(float4(c1.r, c1.g, c1.b, f0.x)));\n"
    "  Out.Store4(96, asuint(float4(ui.r, ui.g, ui.b, f0.y)));\n"
    "  Out.Store4(112, asuint(float4(f1.x, f1.y, minMaxLum.x, minMaxLum.y)));\n"
    "}\n";

static bool runDiagPass190Inspector(
    ID3D12Device* dev,
    ID3D12GraphicsCommandList* cl,
    D3D12_GPU_DESCRIPTOR_HANDLE srvTableGpu,
    D3D12_GPU_VIRTUAL_ADDRESS cbvB0,
    EngineState::PfnClSetRootSig setRootSigFn,
    EngineState::PfnClSetPSO psoFn,
    EngineState::PfnClSetRootTbl setRootTblFn,
    EngineState::PfnClSetCBV cbvFn,
    EngineState::PfnClDispatch dispFn)
{
    const bool wantGuard = !g_mfg.hudlessGuardChecked &&
                           (g_mfg.disableHudlessCfg.load(std::memory_order_relaxed) == 0) &&
                           g_mfg.hudlessCurrentlyAttached.load(std::memory_order_acquire) &&
                           !g_mfg.autoDisableHudless.load(std::memory_order_relaxed);
    if ((!g_mfg.pacingDiagEnabled && !wantGuard) || g_mfg.diagInspFailed || !dev || !cl) return false;
    const uint64_t seq = ++g_mfg.diagInspSeq;
    const bool hitDiag  = g_mfg.pacingDiagEnabled && (seq == 15ULL || (seq % 120ULL) == 0ULL);
    const bool hitGuard = wantGuard && ((seq >= 6ULL && seq <= 38ULL && ((seq - 6ULL) % 8ULL) == 0ULL) ||
                                        (seq > 38ULL && (seq % 90ULL) == 0ULL && seq <= 18000ULL));
    if (!hitDiag && !hitGuard) return false;

    if (g_mfg.diagInspPending && g_mfg.diagInspRb && (seq >= g_mfg.diagInspLastDispatchSeq + 4ULL)) {
        const uint32_t* u = nullptr;
        D3D12_RANGE rr = { 0, 128 };
        if (SUCCEEDED(g_mfg.diagInspRb->Map(0, &rr, (void**)&u)) && u) {
            const float* f = (const float*)u;
            const uint32_t hiCnt   = (u[14] & 0xFFu);
            const uint32_t uiLit   = ((u[14] >> 8u) & 0xFFu);
            const uint32_t rgb1Lit = ((u[14] >> 16u) & 0xFFu);
            const uint32_t rgb1Any = ((u[14] >> 24u) & 0xFFu);
            const int hudAtt = (int)u[6];
            if (wantGuard && hudAtt != 0) {
                const bool isReset = ((int)u[4] != 0);
                const float maxFlow = f[19];
                if (rgb1Any >= 1u) {
                    // Even a single dark-night/HDR10 pixel >0.0002f proves HUDLess is genuinely populated (not all-black)!
                    // Apply hysteresis decay on blackStreak and confirm OK after 2 samples (or 1 lit sample >=2/25).
                    g_mfg.hudlessGuardBlackStreak = std::max(0, g_mfg.hudlessGuardBlackStreak - 2);
                    g_mfg.hudlessGuardOkStreak++;
                    if (rgb1Lit >= 2u || g_mfg.hudlessGuardOkStreak >= 2) {
                        g_mfg.hudlessGuardChecked = true;
                        g_mfg.hudlessGuardBlackStreak = 0;
                        g_mfg.hudlessGuardStatus.store(1, std::memory_order_release); // OK
                    }
                } else if (uiLit >= 10u && hiCnt >= 20u && !isReset && std::isfinite(maxFlow) && maxFlow > 0.0032f) {
                    // Exact 0.0000 across all 25 grid points (rgb1Any==0) while presentColor is brightly lit (>=10/25)
                    // and hudAlpha>=0.999 across >=20/25 points during active non-reset motion -> broken all-black HUDLess!
                    // (Do NOT suppress small constant optical-flow bias; timed self-heal re-probes handle loading screens.)
                    g_mfg.hudlessGuardOkStreak = 0;
                    g_mfg.hudlessGuardBlackStreak++;
                    if (g_mfg.hudlessGuardBlackStreak >= 4) {
                        g_mfg.autoDisableHudless.store(true, std::memory_order_release);
                        g_mfg.hudlessGuardStatus.store(2, std::memory_order_release); // FALLBACK
                        g_mfg.hudlessGuardChecked = true;
                        g_mfg.hudlessGuardTrips++;
                        g_mfg.hudlessGuardTripTick = GetTickCount64();
                        if (g_mfg.log) {
                            g_mfg.log("[RDNA-MLFG] AUTO-HUDLESS-GUARD: Detected broken exact-zero HUDLess texture (rgb1Any=0/25 vs presentColor=%u/25 lit, maxFlow=%.4f, hudAlpha>=0.99=%u/25) -> switching to presentColor fallback for true MLFG interpolation!\n",
                                uiLit, maxFlow, hiCnt);
                        }
                    }
                } else {
                    // Ambiguous frame (loading/static/reset): hysteresis decay rather than instant wipe or runaway
                    g_mfg.hudlessGuardOkStreak = 0;
                    if (g_mfg.hudlessGuardBlackStreak > 0) g_mfg.hudlessGuardBlackStreak--;
                }
            }
            if (g_mfg.pacingDiagEnabled && g_mfg.log) {
                g_mfg.log("[RDNA-MLFG] [PASS190-INSPECT] reset=%d tf=%u hudAtt=%d flags=0x%X rect=(%.2f,%.2f)-(%.2f,%.2f) ren=%ux%u disp=%ux%u tex=%ux%u | rgb0=(%.3f,%.3f,%.3f) rgb1=(%.3f,%.3f,%.3f) hudUi=(%.3f,%.3f,%.3f) | f0=(%.4f,%.4f) f1=(%.4f,%.4f) maxF=%.4f | hudAlphaC=%.3f grid>=0.99=%u/25 lit(rgb1=%u,ui=%u) lum=(%.1f,%.1f)\n",
                    (int)u[4], u[5], hudAtt, u[7],
                    f[8], f[9], f[10], f[11],
                    u[0], u[1], u[2], u[3], u[12], u[13],
                    f[16], f[17], f[18], f[20], f[21], f[22], f[24], f[25], f[26],
                    f[23], f[27], f[28], f[29], f[19], f[15], hiCnt, rgb1Lit, uiLit, f[30], f[31]);
            }
            D3D12_RANGE wr = { 0, 0 };
            g_mfg.diagInspRb->Unmap(0, &wr);
        }
        g_mfg.diagInspPending = false;
        if (!g_mfg.pacingDiagEnabled && g_mfg.hudlessGuardChecked) return false;
    }
    if (!g_mfg.pacingDiagEnabled && seq >= 18000ULL) {
        g_mfg.hudlessGuardChecked = true;
        if (g_mfg.hudlessCurrentlyAttached.load(std::memory_order_relaxed) &&
            !g_mfg.autoDisableHudless.load(std::memory_order_relaxed)) {
            g_mfg.hudlessGuardStatus.store(1, std::memory_order_release);
        }
        return false;
    }

    if (!g_mfg.diagInspPso || g_mfg.diagInspDev != dev) {
        if (g_mfg.diagInspPso) { g_mfg.diagInspPso->Release(); g_mfg.diagInspPso = nullptr; }
        if (g_mfg.diagInspRs)  { g_mfg.diagInspRs->Release();  g_mfg.diagInspRs = nullptr; }
        if (g_mfg.diagInspGpu) { g_mfg.diagInspGpu->Release(); g_mfg.diagInspGpu = nullptr; }
        if (g_mfg.diagInspRb)  { g_mfg.diagInspRb->Release();  g_mfg.diagInspRb = nullptr; }
        g_mfg.diagInspDev = nullptr;
        g_mfg.diagInspPending = false;
        using PfnD3DCompile = HRESULT (WINAPI*)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*,
                                                LPCSTR, LPCSTR, UINT, UINT, ID3DBlob**, ID3DBlob**);
        HMODULE hc = LoadLibraryExA("d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!hc) hc = LoadLibraryA("d3dcompiler_47.dll");
        auto pCompile = hc ? (PfnD3DCompile)GetProcAddress(hc, "D3DCompile") : nullptr;
        if (!pCompile) { g_mfg.diagInspFailed = true; return false; }
        ID3DBlob* cs = nullptr; ID3DBlob* err = nullptr;
        HRESULT hr = pCompile(kDiagInspHlsl, sizeof(kDiagInspHlsl) - 1, "noexcuse_insp", nullptr, nullptr,
                              "main", "cs_5_0", 0, 0, &cs, &err);
        if (err) {
            if (FAILED(hr) && g_mfg.log) g_mfg.log("[RDNA-MLFG] [PASS190-INSPECT] compile err: %s\n", (const char*)err->GetBufferPointer());
            err->Release();
        }
        if (FAILED(hr) || !cs) { g_mfg.diagInspFailed = true; return false; }

        D3D12_DESCRIPTOR_RANGE srvRange = {};
        srvRange.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        srvRange.NumDescriptors = 7;
        srvRange.BaseShaderRegister = 1; // t1..t7
        D3D12_ROOT_PARAMETER rp[3] = {};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        rp[0].DescriptorTable = { 1, &srvRange };
        rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        rp[1].Descriptor = { 0, 0 }; // b0
        rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
        rp[2].Descriptor = { 0, 0 }; // u0
        rp[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rsd = { 3, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
        ID3DBlob* sig = nullptr; ID3DBlob* serr = nullptr;
        hr = zero_touch::dynD3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sig, &serr);
        if (serr) serr->Release();
        if (FAILED(hr) || !sig) { cs->Release(); g_mfg.diagInspFailed = true; return false; }
        hr = dev->CreateRootSignature(0, sig->GetBufferPointer(), sig->GetBufferSize(), IID_PPV_ARGS(&g_mfg.diagInspRs));
        sig->Release();
        if (FAILED(hr) || !g_mfg.diagInspRs) { cs->Release(); g_mfg.diagInspFailed = true; return false; }

        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = g_mfg.diagInspRs;
        pd.CS = { cs->GetBufferPointer(), cs->GetBufferSize() };
        hr = dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&g_mfg.diagInspPso));
        cs->Release();
        if (FAILED(hr) || !g_mfg.diagInspPso) { g_mfg.diagInspFailed = true; return false; }

        D3D12_HEAP_PROPERTIES dhp = { D3D12_HEAP_TYPE_DEFAULT };
        D3D12_HEAP_PROPERTIES rhp = { D3D12_HEAP_TYPE_READBACK };
        D3D12_RESOURCE_DESC bd = {};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = 256; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1;
        bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        bd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (FAILED(dev->CreateCommittedResource(&dhp, D3D12_HEAP_FLAG_NONE, &bd,
                D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&g_mfg.diagInspGpu)))) {
            g_mfg.diagInspFailed = true; return false;
        }
        bd.Flags = D3D12_RESOURCE_FLAG_NONE;
        if (FAILED(dev->CreateCommittedResource(&rhp, D3D12_HEAP_FLAG_NONE, &bd,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g_mfg.diagInspRb)))) {
            g_mfg.diagInspFailed = true; return false;
        }
        g_mfg.diagInspDev = dev;
    }

    D3D12_RESOURCE_BARRIER b0 = {};
    b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b0.Transition = { g_mfg.diagInspGpu, 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
    cl->ResourceBarrier(1, &b0);

    setRootSigFn(cl, g_mfg.diagInspRs);
    psoFn(cl, g_mfg.diagInspPso);
    setRootTblFn(cl, 0, srvTableGpu);
    cbvFn(cl, 1, cbvB0);
    cl->SetComputeRootUnorderedAccessView(2, g_mfg.diagInspGpu->GetGPUVirtualAddress());
    dispFn(cl, 1, 1, 1);

    D3D12_RESOURCE_BARRIER b1 = {};
    b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b1.Transition = { g_mfg.diagInspGpu, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
    cl->ResourceBarrier(1, &b1);
    cl->CopyBufferRegion(g_mfg.diagInspRb, 0, g_mfg.diagInspGpu, 0, 128);
    D3D12_RESOURCE_BARRIER b2 = {};
    b2.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b2.Transition = { g_mfg.diagInspGpu, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON };
    cl->ResourceBarrier(1, &b2);

    g_mfg.diagInspPending = true;
    g_mfg.diagInspLastDispatchSeq = seq;
    return true;
}

static bool tryFusedMultiDispatch(
    ID3D12GraphicsCommandList* cl,
    EngineState::ContextPsos* cp,
    const EngineState::Pass190Set* ps,
    ID3D12PipelineState* psoT50,
    UINT gx, UINT gy, UINT gz,
    int matchedOv,
    EngineState::PfnClDispatch dispFn,
    EngineState::PfnClSetPSO psoFn)
{
    if (!cp || !ps || !cp->fgDevice || !cp->multiRootSig || !cp->multiHeap || cp->multiDescInc == 0) return false;
    if (!g_mfg.extraUavCapable || !g_mfg.curDispatchOut) return false;
    if (g_mfg.curAmdHeapCount == 0 || g_mfg.curAmdHeapCpu == 0 || g_mfg.curAmdHeapGpu == 0 || !g_mfg.curAmdRootSig) return false;
    if (g_mfg.curAmdRootTbl[0] < g_mfg.curAmdHeapGpu || g_mfg.curAmdRootTbl[1] < g_mfg.curAmdHeapGpu) return false;
    if (g_mfg.curAmdCbv[2] == 0 || g_mfg.curAmdCbv[3] == 0) return false;

    const int mult = g_mfg.curDispatchMult;
    const int s    = g_mfg.curDispatchSlot;
    const int extraCnt = mult - 2;
    if (extraCnt < 1 || extraCnt > MAX_EXTRA_FRAMES || s < 0 || s >= RING_SLOTS) return false;
    ID3D12PipelineState* multiPso = (mult == 3) ? ps->psoMulti3
                                  : (mult == 4) ? ps->psoMulti4
                                  : (mult == 5) ? ps->psoMulti5
                                  : (mult == 6) ? ps->psoMulti6 : nullptr;
    if (!multiPso) return false;
    for (int e = 0; e < extraCnt; ++e) {
        if (!g_mfg.extraRing[s][e]) return false;
    }

    auto copyFn = resolveDevCopySimple(cp->fgDevice);
    if (!copyFn) return false;

    const UINT inc = cp->multiDescInc;
    const SIZE_T uavBaseCpu = g_mfg.curAmdHeapCpu + (SIZE_T)(g_mfg.curAmdRootTbl[0] - g_mfg.curAmdHeapGpu);
    const SIZE_T srvBaseCpu = g_mfg.curAmdHeapCpu + (SIZE_T)(g_mfg.curAmdRootTbl[1] - g_mfg.curAmdHeapGpu);

    auto findCapturedSrc = [&](SIZE_T targetDst) -> SIZE_T {
        const uint32_t head = g_mfg.recentCopyHead;
        const uint32_t avail = std::min<uint32_t>(head, EngineState::RECENT_COPY_CAP);
        for (uint32_t k = 1; k <= avail; ++k) {
            const auto& r = g_mfg.recentCopies[(head - k) & (EngineState::RECENT_COPY_CAP - 1u)];
            if (r.num == 0) continue;
            if (targetDst >= r.dst && targetDst < r.dst + (SIZE_T)r.num * inc) {
                return r.src + (targetDst - r.dst);
            }
        }
        return 0;
    };

    const SIZE_T capU0 = findCapturedSrc(uavBaseCpu + 0u * inc);
    SIZE_T capT[7] = {};
    for (int k = 0; k < 7; ++k) {
        capT[k] = findCapturedSrc(srvBaseCpu + (SIZE_T)(k + 1) * inc);
    }
    if (capU0 == 0 || capT[0] == 0 || capT[1] == 0 || capT[2] == 0 || capT[3] == 0 || capT[4] == 0 || capT[5] == 0) {
        if (!g_mfg.multiFallbackLogged && g_mfg.log) {
            g_mfg.multiFallbackLogged = true;
            g_mfg.log("[RDNA-MLFG] MFG: pass190_multi descriptor capture incomplete (u0=%d t1..t6=%d%d%d%d%d%d) -> fallback to multi-dispatch\n",
                capU0 ? 1 : 0, capT[0]?1:0, capT[1]?1:0, capT[2]?1:0, capT[3]?1:0, capT[4]?1:0, capT[5]?1:0);
        }
        return false;
    }
    const bool hasT7 = (capT[6] != 0);
    if (!hasT7) capT[6] = capT[1]; // safe valid dummy SRV when HUDLess=NO

    const uint32_t sliceIdx = (cp->multiSliceSeq++) & 15u;
    const SIZE_T sliceCpu = cp->multiHeap->GetCPUDescriptorHandleForHeapStart().ptr + (SIZE_T)(sliceIdx * 16u) * inc;
    const UINT64 sliceGpu = cp->multiHeap->GetGPUDescriptorHandleForHeapStart().ptr + (UINT64)(sliceIdx * 16u) * inc;

    // 1. Copy u0 (ScratchBuffer) & t1..t7 directly from AMD's non-shader-visible CPU heap into our shader-visible slice!
    copyFn(cp->fgDevice, 1, {sliceCpu + 0u * inc}, {capU0}, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    for (int k = 0; k < 7; ++k) {
        copyFn(cp->fgDevice, 1, {sliceCpu + (SIZE_T)(8 + k) * inc}, {capT[k]}, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }

    // 2. Create UAVs u1 (out0), u2..u5 (extraRing[s][0..3]), u6 (curHudRaw or dummy out0), u7 (ghostMaskBuf)
    D3D12_UNORDERED_ACCESS_VIEW_DESC uavOut = {};
    uavOut.Format = hudFixStripSrgb(g_mfg.curDispatchOut->GetDesc().Format);
    uavOut.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    cp->fgDevice->CreateUnorderedAccessView(g_mfg.curDispatchOut, nullptr, &uavOut, {sliceCpu + 1u * inc});

    D3D12_UNORDERED_ACCESS_VIEW_DESC uavEx = {};
    uavEx.Format = hudFixStripSrgb(g_mfg.extraFmt);
    uavEx.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    for (int e = 0; e < MAX_EXTRA_FRAMES; ++e) {
        ID3D12Resource* res = (e < extraCnt) ? g_mfg.extraRing[s][e] : g_mfg.curDispatchOut;
        const D3D12_UNORDERED_ACCESS_VIEW_DESC* vd = (e < extraCnt) ? &uavEx : &uavOut;
        cp->fgDevice->CreateUnorderedAccessView(res, nullptr, vd, {sliceCpu + (SIZE_T)(2 + e) * inc});
    }
    const bool fuseHudRaw = (g_mfg.curHudRaw != nullptr && g_mfg.hudRawUavCapable);
    cp->fgDevice->CreateUnorderedAccessView(
        fuseHudRaw ? g_mfg.curHudRaw : g_mfg.curDispatchOut,
        nullptr, fuseHudRaw ? &uavEx : &uavOut, {sliceCpu + 6u * inc});
    if (cp->ghostMaskBuf) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavGm = {};
        uavGm.Format = DXGI_FORMAT_R32_TYPELESS;
        uavGm.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
        uavGm.Buffer.FirstElement = 0;
        uavGm.Buffer.NumElements = 1024u * 544u * 2u;
        uavGm.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
        cp->fgDevice->CreateUnorderedAccessView(cp->ghostMaskBuf, nullptr, &uavGm, {sliceCpu + 7u * inc});
    } else {
        copyFn(cp->fgDevice, 1, {sliceCpu + 7u * inc}, {capU0}, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }

    auto setHeapsFn   = (matchedOv >= 0) ? g_mfg.clVtOverrides[matchedOv].origSetHeaps.load(std::memory_order_acquire)   : g_mfg.origSetHeaps.load(std::memory_order_relaxed);
    auto setRootSigFn = (matchedOv >= 0) ? g_mfg.clVtOverrides[matchedOv].origSetRootSig.load(std::memory_order_acquire) : g_mfg.origSetRootSig.load(std::memory_order_relaxed);
    auto setRootTblFn = (matchedOv >= 0) ? g_mfg.clVtOverrides[matchedOv].origSetRootTbl.load(std::memory_order_acquire) : g_mfg.origSetRootTbl.load(std::memory_order_relaxed);
    auto cbvFn        = (matchedOv >= 0) ? g_mfg.clVtOverrides[matchedOv].origSetCBV.load(std::memory_order_acquire)     : g_mfg.origSetCBV.load(std::memory_order_relaxed);

    // 3. Batch transition extraRing (+ curHudRaw if fused): COMMON -> UNORDERED_ACCESS
    D3D12_RESOURCE_BARRIER bIn[MAX_EXTRA_FRAMES + 1] = {};
    UINT nB = 0;
    for (int e = 0; e < extraCnt; ++e) {
        bIn[nB].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bIn[nB++].Transition = {g_mfg.extraRing[s][e], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
    }
    if (fuseHudRaw) {
        bIn[nB].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        bIn[nB++].Transition = {g_mfg.curHudRaw, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
    }
    cl->ResourceBarrier(nB, bIn);

    // 4. Bind fused pass190_multi pipeline & execute ONE SINGLE DISPATCH for all N-1 frames!
    ID3D12DescriptorHeap* myHeaps[1] = { cp->multiHeap };
    setHeapsFn(cl, 1, myHeaps);
    setRootSigFn(cl, cp->multiRootSig);
    psoFn(cl, multiPso);
    setRootTblFn(cl, 0, {sliceGpu});
    setRootTblFn(cl, 1, {sliceGpu + 8ULL * inc});
    cbvFn(cl, 2, g_mfg.curAmdCbv[2]);
    cbvFn(cl, 3, g_mfg.curAmdCbv[3]);
    cl->SetComputeRoot32BitConstant(4, fuseHudRaw ? 1u : 0u, 0);
    dispFn(cl, gx, gy, gz);

    // 4b. Dedicated No-HUDLess UI/Ghost/Dialogue/Wipe post-pass: runs ONLY when HUDLess=NO AND presentCallback=NO
    //     (0.000 ms on both HUDLess=YES games and presentCallback/HUD-FIX games like Mafia 4!)
    const bool noHudlessNow = (!hasT7 || !g_mfg.hudlessCurrentlyAttached.load(std::memory_order_acquire) ||
                               g_mfg.autoDisableHudless.load(std::memory_order_relaxed)) &&
                              !g_mfg.hasPresentCb.load(std::memory_order_acquire);
    if (noHudlessNow && ps->psoNoHudPost && cp->ghostMaskBuf) {
        D3D12_RESOURCE_BARRIER uavBar = {};
        uavBar.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        uavBar.UAV.pResource = nullptr;
        cl->ResourceBarrier(1, &uavBar);
        psoFn(cl, ps->psoNoHudPost);
        cl->SetComputeRoot32BitConstant(4, (fuseHudRaw ? 1u : 0u) | (uint32_t(mult) << 8u), 0);
        dispFn(cl, gx, gy, gz);
    }

    if (g_mfg.pacingDiagEnabled || (!g_mfg.hudlessGuardChecked && hasT7 && !g_mfg.autoDisableHudless.load(std::memory_order_relaxed))) {
        runDiagPass190Inspector(cp->fgDevice, cl, {sliceGpu + 8ULL * inc}, g_mfg.curAmdCbv[2],
            setRootSigFn, psoFn, setRootTblFn, cbvFn, dispFn);
    }

    // 5. Batch transition extraRing (+ curHudRaw if fused): UNORDERED_ACCESS -> COMMON
    D3D12_RESOURCE_BARRIER bOut[MAX_EXTRA_FRAMES + 1] = {};
    for (UINT i = 0; i < nB; ++i) {
        bOut[i] = bIn[i];
        bOut[i].Transition.StateBefore = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        bOut[i].Transition.StateAfter  = D3D12_RESOURCE_STATE_COMMON;
    }
    cl->ResourceBarrier(nB, bOut);

    if (g_mfg.curHudRaw && !fuseHudRaw) {
        copyOutToExtra(cl, g_mfg.curHudRaw);
    }

    // 6. Restore AMD's exact descriptor heap, root signature, PSO, and root bindings!
    setHeapsFn(cl, g_mfg.curAmdHeapCount, g_mfg.curAmdHeaps);
    setRootSigFn(cl, g_mfg.curAmdRootSig);
    psoFn(cl, psoT50);
    setRootTblFn(cl, 0, {g_mfg.curAmdRootTbl[0]});
    setRootTblFn(cl, 1, {g_mfg.curAmdRootTbl[1]});
    cbvFn(cl, 2, g_mfg.curAmdCbv[2]);
    cbvFn(cl, 3, g_mfg.curAmdCbv[3]);

    if (!g_mfg.multiDispatchLogged && g_mfg.log) {
        g_mfg.multiDispatchLogged = true;
        g_mfg.log("[RDNA-MLFG] MFG: Fused 1-dispatch pass190_multi ACTIVE (%dX -> %d frames, ZERO CopyResource, hudRawFused=%d, t7=%d)\n",
            mult, mult - 1, fuseHudRaw ? 1 : 0, hasT7 ? 1 : 0);
    }
    g_mfg.dispatchedExtra = true;
    return true;
}

static void STDMETHODCALLTYPE hook_MfgDispatch(ID3D12GraphicsCommandList* cl, UINT gx, UINT gy, UINT gz) {
    auto dispFn = g_mfg.origDispatch.load(std::memory_order_relaxed);
    const int ovCnt = g_mfg.clVtOverrideCount.load(std::memory_order_relaxed);
    int matchedOv = -1;
    if (ovCnt > 0) {
        std::atomic_thread_fence(std::memory_order_acquire);
        void** vt = *(void***)cl;
        for (int i = 0; i < ovCnt; ++i) {
            if (g_mfg.clVtOverrides[i].vt == vt) {
                dispFn = g_mfg.clVtOverrides[i].origDispatch.load(std::memory_order_acquire);
                matchedOv = i;
                break;
            }
        }
    }
    if (cl == g_mfg.curDispatchCl.load(std::memory_order_acquire)) {
        const auto* cp = g_mfg.activeDispatchCtx;
        const int s = g_mfg.curDispatchSlot;
        const EngineState::Pass190Set* ps = nullptr;
        if (cp && cp->set4k.psoStock190 && g_mfg.curClPso == cp->set4k.psoStock190)      ps = &cp->set4k;
        else if (cp && cp->set8k.psoStock190 && g_mfg.curClPso == cp->set8k.psoStock190) ps = &cp->set8k;
        if (ps && g_mfg.curDispatchOut && g_mfg.curDispatchMult <= 2) {
            const bool noHudlessNow = (!g_mfg.hudlessCurrentlyAttached.load(std::memory_order_acquire) ||
                                       g_mfg.autoDisableHudless.load(std::memory_order_relaxed)) &&
                                      !g_mfg.hasPresentCb.load(std::memory_order_acquire);
            auto psoFn = (matchedOv >= 0) ? g_mfg.clVtOverrides[matchedOv].origSetPSO.load(std::memory_order_acquire)
                                          : g_mfg.origSetPSO.load(std::memory_order_relaxed);
            ID3D12PipelineState* psoT50 = (activeScaleSlot(cp->scale) && cp->hotSwap.psoPass190Scaled)
                ? cp->hotSwap.psoPass190Scaled
                : ((noHudlessNow && ps->psoT50Custom) ? ps->psoT50Custom : ps->psoStock190);
            if (psoT50 && psoT50 != g_mfg.curClPso) {
                psoFn(cl, psoT50);
            }
            if ((g_mfg.pacingDiagEnabled || (!g_mfg.hudlessGuardChecked && g_mfg.hudlessCurrentlyAttached.load(std::memory_order_acquire) &&
                                             !g_mfg.autoDisableHudless.load(std::memory_order_relaxed))) &&
                cp && cp->fgDevice && cp->multiDescInc > 0 &&
                g_mfg.curAmdRootSig && g_mfg.curAmdRootTbl[1] >= g_mfg.curAmdHeapGpu && g_mfg.curAmdCbv[2] != 0)
            {
                dispFn(cl, gx, gy, gz);
                auto setRootSigFn = (matchedOv >= 0) ? g_mfg.clVtOverrides[matchedOv].origSetRootSig.load(std::memory_order_acquire) : g_mfg.origSetRootSig.load(std::memory_order_relaxed);
                auto setRootTblFn = (matchedOv >= 0) ? g_mfg.clVtOverrides[matchedOv].origSetRootTbl.load(std::memory_order_acquire) : g_mfg.origSetRootTbl.load(std::memory_order_relaxed);
                auto cbvFn        = (matchedOv >= 0) ? g_mfg.clVtOverrides[matchedOv].origSetCBV.load(std::memory_order_acquire)     : g_mfg.origSetCBV.load(std::memory_order_relaxed);
                if (runDiagPass190Inspector(cp->fgDevice, cl, {g_mfg.curAmdRootTbl[1] + 1ULL * cp->multiDescInc}, g_mfg.curAmdCbv[2],
                                            setRootSigFn, psoFn, setRootTblFn, cbvFn, dispFn)) {
                    setRootSigFn(cl, g_mfg.curAmdRootSig);
                    psoFn(cl, psoT50);
                    setRootTblFn(cl, 0, {g_mfg.curAmdRootTbl[0]});
                    setRootTblFn(cl, 1, {g_mfg.curAmdRootTbl[1]});
                    cbvFn(cl, 2, g_mfg.curAmdCbv[2]);
                    cbvFn(cl, 3, g_mfg.curAmdCbv[3]);
                }
                return;
            }
            dispFn(cl, gx, gy, gz);
            return;
        }
        if (ps && g_mfg.curDispatchOut && g_mfg.curDispatchMult >= 3) {
            auto psoFn = (matchedOv >= 0)
                ? g_mfg.clVtOverrides[matchedOv].origSetPSO.load(std::memory_order_acquire)
                : g_mfg.origSetPSO.load(std::memory_order_relaxed);
            // Reverse chronological dispatch: write LATER sub-frames into extraRing, and leave the FIRST sub-frame
            // (3x: t33, 4x: t25, 5x: t20, 6x: t17) directly in AMD's outTex so AMD blits it straight into bb0!
            // Eliminates savedLastTex + 2 full-frame 3D-queue CopyResource passes + 4 barriers EVERY frame!
            ID3D12PipelineState* psoT50 = (activeScaleSlot(cp->scale) && cp->hotSwap.psoPass190Scaled)
                ? cp->hotSwap.psoPass190Scaled : ps->psoStock190;
            // Fast path: FUSED 1-dispatch pass190_multi (writes u1..u5 + optional u6=g0Raw directly -> ZERO CopyResource!)
            if (tryFusedMultiDispatch(cl, const_cast<EngineState::ContextPsos*>(cp), ps, psoT50, gx, gy, gz, matchedOv, dispFn, psoFn)) {
                return;
            }
            auto finishExtraDispatch = [&]() {
                if (g_mfg.curHudRaw) copyOutToExtra(cl, g_mfg.curHudRaw);
                psoFn(cl, psoT50);
                g_mfg.dispatchedExtra = true;
            };
            if (g_mfg.curDispatchMult == 3 && ps->psoT33 && ps->psoT67 && g_mfg.extraRing[s][0]) {
                psoFn(cl, ps->psoT67); dispFn(cl, gx, gy, gz); copyOutToExtra(cl, g_mfg.extraRing[s][0]);
                psoFn(cl, ps->psoT33); dispFn(cl, gx, gy, gz);
                finishExtraDispatch();
                return;
            } else if (g_mfg.curDispatchMult == 4 && ps->psoT25 && ps->psoT75 &&
                       g_mfg.extraRing[s][0] && g_mfg.extraRing[s][1]) {
                psoFn(cl, ps->psoT75); dispFn(cl, gx, gy, gz); copyOutToExtra(cl, g_mfg.extraRing[s][1]);
                psoFn(cl, psoT50);     dispFn(cl, gx, gy, gz); copyOutToExtra(cl, g_mfg.extraRing[s][0]);
                psoFn(cl, ps->psoT25); dispFn(cl, gx, gy, gz);
                finishExtraDispatch();
                return;
            } else if (g_mfg.curDispatchMult == 5 && ps->psoT20 && ps->psoT40 && ps->psoT60 && ps->psoT80 &&
                       g_mfg.extraRing[s][0] && g_mfg.extraRing[s][1] && g_mfg.extraRing[s][2]) {
                psoFn(cl, ps->psoT80); dispFn(cl, gx, gy, gz); copyOutToExtra(cl, g_mfg.extraRing[s][2]);
                psoFn(cl, ps->psoT60); dispFn(cl, gx, gy, gz); copyOutToExtra(cl, g_mfg.extraRing[s][1]);
                psoFn(cl, ps->psoT40); dispFn(cl, gx, gy, gz); copyOutToExtra(cl, g_mfg.extraRing[s][0]);
                psoFn(cl, ps->psoT20); dispFn(cl, gx, gy, gz);
                finishExtraDispatch();
                return;
            } else if (g_mfg.curDispatchMult == 6 && ps->psoT17 && ps->psoT33 && ps->psoT67 && ps->psoT83 &&
                       g_mfg.extraRing[s][0] && g_mfg.extraRing[s][1] && g_mfg.extraRing[s][2] && g_mfg.extraRing[s][3]) {
                psoFn(cl, ps->psoT83); dispFn(cl, gx, gy, gz); copyOutToExtra(cl, g_mfg.extraRing[s][3]);
                psoFn(cl, ps->psoT67); dispFn(cl, gx, gy, gz); copyOutToExtra(cl, g_mfg.extraRing[s][2]);
                psoFn(cl, psoT50);     dispFn(cl, gx, gy, gz); copyOutToExtra(cl, g_mfg.extraRing[s][1]);
                psoFn(cl, ps->psoT33); dispFn(cl, gx, gy, gz); copyOutToExtra(cl, g_mfg.extraRing[s][0]);
                psoFn(cl, ps->psoT17); dispFn(cl, gx, gy, gz);
                finishExtraDispatch();
                return;
            }
        }
        // Skip 3 guaranteed no-op odd passes (179, 181, 183) on RDNA 2 BALANCED/FAST (activeShaderSet == 2)
        if (cp && cp->hotSwap.activeShaderSet == 2 &&
            (g_mfg.curClPassId == 179 || g_mfg.curClPassId == 181 || g_mfg.curClPassId == 183)) {
            return;
        }
        // Scaled neural pyramid (FAST): shrink pass0..pass189 dispatch grid; leave pass190 at 100% full display res!
        const auto* sl = cp ? activeScaleSlot(cp->scale) : nullptr;
        if (sl && g_mfg.curClPassId >= 0 && g_mfg.curClPassId < 190) {
            const auto& sd = sl->disp[g_mfg.curClPassId];
            if (sd.kind == 1) {
                gx = sd.gx;
                gy = sd.gy;
            } else if (sd.kind == 4) {
                gx = std::max(gx, sd.gx);
            }
        }
    }
    dispFn(cl, gx, gy, gz);
}

static bool ensureClVtableHookedLocked(ID3D12GraphicsCommandList* cl) {
    if (!cl) return false;
    void** clvt = *(void***)cl;
    if (!clvt) return false;

    // 1. Live slot check (zero VirtualProtect, zero table scan; automatically catches heap-address reuse & Reset swaps!)
    auto curDisp    = (EngineState::PfnClDispatch)clvt[14];
    auto curPso     = (EngineState::PfnClSetPSO)clvt[25];
    auto curHeaps   = (EngineState::PfnClSetHeaps)clvt[28];
    auto curRootSig = (EngineState::PfnClSetRootSig)clvt[29];
    auto curRootTbl = (EngineState::PfnClSetRootTbl)clvt[31];
    auto curCbv     = (EngineState::PfnClSetCBV)clvt[37];
    if (curDisp == &hook_MfgDispatch && curPso == &hook_MfgSetPSO &&
        curHeaps == &hook_MfgSetHeaps && curRootSig == &hook_MfgSetRootSig &&
        curRootTbl == &hook_MfgSetRootTbl && curCbv == &hook_MfgSetCBV) {
        return true;
    }
    if (!curDisp || !curPso || !curHeaps || !curRootSig || !curRootTbl || !curCbv) {
        return false;
    }
    // If an external overlay/profiler (RTSS, Steam, Discord, PIX) wrapped one or more slots AFTER our hook,
    // our hook chain is STILL live underneath -> return true so MFG/Scale stay active without recursion!
    if (curDisp == &hook_MfgDispatch || curPso == &hook_MfgSetPSO ||
        curHeaps == &hook_MfgSetHeaps || curRootSig == &hook_MfgSetRootSig ||
        curRootTbl == &hook_MfgSetRootTbl || curCbv == &hook_MfgSetCBV) {
        return true;
    }

    // 2. Deduplicate by actual implementation function tuple:
    auto primDisp    = g_mfg.origDispatch.load(std::memory_order_relaxed);
    auto primPso     = g_mfg.origSetPSO.load(std::memory_order_relaxed);
    auto primHeaps   = g_mfg.origSetHeaps.load(std::memory_order_relaxed);
    auto primRootSig = g_mfg.origSetRootSig.load(std::memory_order_relaxed);
    auto primRootTbl = g_mfg.origSetRootTbl.load(std::memory_order_relaxed);
    auto primCbv     = g_mfg.origSetCBV.load(std::memory_order_relaxed);
    const int ovCnt = g_mfg.clVtOverrideCount.load(std::memory_order_relaxed);
    bool isSharedFn = false;

    if (!primDisp || !primPso || !primCbv || !primHeaps || !primRootSig || !primRootTbl) {
        g_mfg.origDispatch.store(curDisp, std::memory_order_release);
        g_mfg.origSetPSO.store(curPso, std::memory_order_release);
        g_mfg.origSetHeaps.store(curHeaps, std::memory_order_release);
        g_mfg.origSetRootSig.store(curRootSig, std::memory_order_release);
        g_mfg.origSetRootTbl.store(curRootTbl, std::memory_order_release);
        g_mfg.origSetCBV.store(curCbv, std::memory_order_release);
        isSharedFn = true;
    } else if (curDisp == primDisp && curPso == primPso && curCbv == primCbv &&
               curHeaps == primHeaps && curRootSig == primRootSig && curRootTbl == primRootTbl) {
        isSharedFn = true;
        for (int i = 0; i < ovCnt; ++i) {
            if (g_mfg.clVtOverrides[i].vt == clvt) {
                g_mfg.clVtOverrides[i].origDispatch.store(curDisp, std::memory_order_release);
                g_mfg.clVtOverrides[i].origSetPSO.store(curPso, std::memory_order_release);
                g_mfg.clVtOverrides[i].origSetHeaps.store(curHeaps, std::memory_order_release);
                g_mfg.clVtOverrides[i].origSetRootSig.store(curRootSig, std::memory_order_release);
                g_mfg.clVtOverrides[i].origSetRootTbl.store(curRootTbl, std::memory_order_release);
                g_mfg.clVtOverrides[i].origSetCBV.store(curCbv, std::memory_order_release);
                break;
            }
        }
    } else {
        int found = -1;
        for (int i = 0; i < ovCnt; ++i) {
            if (g_mfg.clVtOverrides[i].vt == clvt) {
                g_mfg.clVtOverrides[i].origDispatch.store(curDisp, std::memory_order_release);
                g_mfg.clVtOverrides[i].origSetPSO.store(curPso, std::memory_order_release);
                g_mfg.clVtOverrides[i].origSetHeaps.store(curHeaps, std::memory_order_release);
                g_mfg.clVtOverrides[i].origSetRootSig.store(curRootSig, std::memory_order_release);
                g_mfg.clVtOverrides[i].origSetRootTbl.store(curRootTbl, std::memory_order_release);
                g_mfg.clVtOverrides[i].origSetCBV.store(curCbv, std::memory_order_release);
                found = i;
                break;
            }
        }
        if (found < 0) {
            if (ovCnt >= EngineState::MAX_CL_VT_OVERRIDES) {
                if (g_mfg.log) {
                    g_mfg.log("[RDNA-MLFG] MFG: CL hook override table full (vt=%p disp=%p pso=%p cbv=%p)\n",
                        clvt, (void*)curDisp, (void*)curPso, (void*)curCbv);
                }
                return false;
            }
            g_mfg.clVtOverrides[ovCnt].vt = clvt;
            g_mfg.clVtOverrides[ovCnt].origDispatch.store(curDisp, std::memory_order_release);
            g_mfg.clVtOverrides[ovCnt].origSetPSO.store(curPso, std::memory_order_release);
            g_mfg.clVtOverrides[ovCnt].origSetHeaps.store(curHeaps, std::memory_order_release);
            g_mfg.clVtOverrides[ovCnt].origSetRootSig.store(curRootSig, std::memory_order_release);
            g_mfg.clVtOverrides[ovCnt].origSetRootTbl.store(curRootTbl, std::memory_order_release);
            g_mfg.clVtOverrides[ovCnt].origSetCBV.store(curCbv, std::memory_order_release);
            g_mfg.clVtOverrideCount.store(ovCnt + 1, std::memory_order_release);
        }
    }

    DWORD oldP = 0;
    if (!VirtualProtect(&clvt[14], 26 * sizeof(void*), PAGE_READWRITE, &oldP)) return false;
    InterlockedExchangePointer(&clvt[14], (void*)&hook_MfgDispatch);
    InterlockedExchangePointer(&clvt[25], (void*)&hook_MfgSetPSO);
    InterlockedExchangePointer(&clvt[28], (void*)&hook_MfgSetHeaps);
    InterlockedExchangePointer(&clvt[29], (void*)&hook_MfgSetRootSig);
    InterlockedExchangePointer(&clvt[31], (void*)&hook_MfgSetRootTbl);
    InterlockedExchangePointer(&clvt[37], (void*)&hook_MfgSetCBV);
    if (oldP != PAGE_READWRITE) {
        VirtualProtect(&clvt[14], 26 * sizeof(void*), oldP, &oldP);
    }

    const uint64_t patchNum = g_mfg.clHookPatchCount.fetch_add(1, std::memory_order_relaxed) + 1;
    if (g_mfg.log && (patchNum <= 8 || !isSharedFn || (patchNum % 50) == 0)) {
        g_mfg.log("[RDNA-MLFG] MFG: Installed thread-safe CL hook #%llu (vt=%p disp=%p pso=%p cbv=%p sharedFn=%d overrides=%d)\n",
            (unsigned long long)patchNum, clvt, (void*)curDisp, (void*)curPso, (void*)curCbv,
            isSharedFn ? 1 : 0, g_mfg.clVtOverrideCount.load(std::memory_order_relaxed));
    }
    return true;
}

// ============================================================================
// AMD Proxy SwapChain (ffxSC) Present hook -> Game Thread strict FIFO producer!
// ============================================================================
static HRESULT handleProxyPresent(
    IDXGISwapChain* sc,
    UINT syncInterval,
    UINT flags,
    const DXGI_PRESENT_PARAMETERS* params)
{
    static thread_local bool tls_inProxyPresent = false;
    auto callOrigWith = [&](UINT si, UINT fl) -> HRESULT {
        if (params && g_mfg.origProxyPresent1) {
            return g_mfg.origProxyPresent1((IDXGISwapChain1*)sc, si, fl, params);
        }
        return g_mfg.origProxyPresent(sc, si, fl);
    };
    auto callOrig = [&]() -> HRESULT { return callOrigWith(syncInterval, flags); };

    if (sc != (IDXGISwapChain*)g_mfg.proxySC || tls_inProxyPresent || (flags & DXGI_PRESENT_TEST) ||
        g_mfg.scShuttingDown.load(std::memory_order_seq_cst)) {
        return callOrig();
    }
    ActiveGuard activeGuard(g_mfg.activeProxyPresents);
    if (g_mfg.scShuttingDown.load(std::memory_order_seq_cst)) {
        return callOrig();
    }
    ScopedBoolGuard proxyReentryGuard(tls_inProxyPresent);

    LARGE_INTEGER enterProxyQpc{};
    QueryPerformanceCounter(&enterProxyQpc);
    const double qpcMs = (g_mfg.qpcFreq.QuadPart > 0) ? ((double)g_mfg.qpcFreq.QuadPart / 1000.0) : 1.0;
    const double gameEngineMs = (g_mfg.lastProxyExitQpc > 0)
        ? (double(enterProxyQpc.QuadPart - g_mfg.lastProxyExitQpc) / qpcMs) : 0.0;

    const uint64_t nowTick = GetTickCount64();

    // 1. Refresh active desktop/game monitor Hz every 1s so VRR Auto-Cap stays synced across monitor/mode changes!
    if (nowTick - g_mfg.lastMonitorPollTick >= 1000ULL) {
        g_mfg.lastMonitorPollTick = nowTick;
        refreshMonitorHz(g_mfg.gameHwnd, false);
        if (g_mfg.realSC) {
            BOOL isFs = FALSE;
            if (SUCCEEDED(g_mfg.realSC->GetFullscreenState(&isFs, nullptr))) {
                bool wasFs = g_mfg.realScIsFullscreen.exchange(isFs != FALSE, std::memory_order_acq_rel);
                if (wasFs && !isFs) {
                    g_mfg.tearingOverrideBlocked.store(false, std::memory_order_release);
                }
            }
        }
    }
    const int monHz = g_mfg.cachedMonitorHz.load(std::memory_order_relaxed);

    // 2. Poll Home / Arrows / Space / Digits / F7-F12 hotkeys FIRST so changes apply immediately!
    const bool teleOn = g_mfg.tele.telemetryEnabled.load(std::memory_order_relaxed);
    const uint32_t lSeq = g_mfg.tele.collectLogSeq.load(std::memory_order_acquire);
    const int      lSt  = g_mfg.tele.collectLogState.load(std::memory_order_acquire);
    if (lSt == 2 || lSt == 3) {
        g_mfg.overlay.notifyLogResult(lSeq, lSt, g_mfg.tele.collectFolderName);
    }

    int curMult = g_mfg.multiplier.load(std::memory_order_acquire);
    OverlaySettings cfg{};
    { std::lock_guard<std::mutex> lk(g_mfg.cfgMtx); cfg = g_mfg.uiCfg; }
    const OverlaySettings prevCfg = cfg;
    bool toggleBench = false;
    bool collectLog  = false;
    const int curArchGen = g_mfg.backendArchGen.load(std::memory_order_relaxed);
    const int curLiveI8  = g_mfg.activeRdna2Int8.load(std::memory_order_relaxed);
    const int curLiveSc  = g_mfg.activeNeuralScalePct.load(std::memory_order_relaxed);
    bool uiChanged = g_mfg.overlay.pollInput(g_mfg.gameHwnd, cfg, monHz, &toggleBench, teleOn, &collectLog, curArchGen, curLiveI8, curLiveSc);
    static const bool s_testHotSwap = (GetEnvironmentVariableA("MLFG_TEST_HOTSWAP", nullptr, 0) > 0);
    if (s_testHotSwap) {
        static int s_hsFrame = 0;
        s_hsFrame++;
        // Automated live zero-restart hot-swap verification sequence (only when MLFG_TEST_HOTSWAP is set)
        struct Step { int frame; int prof; int sc; };
        static const Step kStepsR2[] = {
            { 8, 1, 0}, {16, 2, 0}, {24, 3, 75}, {32, 3, 50}, {40, 3, 75}, {48, 0, 0}, {56, 3, 50}
        };
        static const Step kStepsR3[] = {
            { 6, 0, 75}, {12, 0, 50}, {18, 0, 100}, {22, 0, 75}
        };
        const Step* steps = (curArchGen == 3) ? kStepsR3 : kStepsR2;
        const size_t nSteps = (curArchGen == 3) ? (sizeof(kStepsR3) / sizeof(kStepsR3[0])) : (sizeof(kStepsR2) / sizeof(kStepsR2[0]));
        for (size_t si = 0; si < nSteps; ++si) {
            if (s_hsFrame == steps[si].frame) {
                if (curArchGen != 3) cfg.rdna2Int8 = steps[si].prof;
                cfg.neuralScale = steps[si].sc;
                uiChanged = true;
                break;
            }
        }
    }
    if (uiChanged) {
        bool multChanged = false;
        if (cfg.selectedMode != MODE_DFG && curMult != cfg.selectedMode) {
            curMult = cfg.selectedMode;
            g_mfg.multiplier.store(curMult, std::memory_order_release);
            multChanged = true;
        }
        const bool vrrOrTargetChanged =
            (cfg.vrrMode != prevCfg.vrrMode) ||
            (cfg.vrrManualHz != prevCfg.vrrManualHz) ||
            (cfg.dfgAuto != prevCfg.dfgAuto) ||
            (cfg.dfgTargetFps != prevCfg.dfgTargetFps);
        if (vrrOrTargetChanged || multChanged) {
            // Instantly release stale low-Hz VRR pacer history when VRR ceiling changes (e.g. 144Hz -> 240Hz / OFF)
            const int newEffHz = (cfg.vrrMode == VRR_AUTO) ? (monHz >= 30 ? monHz : 144) : cfg.vrrManualHz;
            const double newTargetOut = (cfg.selectedMode == MODE_DFG && !cfg.dfgAuto)
                ? (double)cfg.dfgTargetFps
                : ((cfg.vrrMode == VRR_OFF) ? 0.0 : ((double)newEffHz * 0.965));
            const double newFloorMs = (newTargetOut >= 30.0)
                ? std::clamp((1000.0 * (double)curMult) / newTargetOut, 3.0, 120.0)
                : 0.0;
            const double oldEma = g_mfg.emaGameBaseDtMs.load(std::memory_order_relaxed);
            const double safeFastMs = std::max(newFloorMs, std::clamp(g_mfg.emaUncappedRenderMs, 5.0, 22.0));
            if (oldEma > safeFastMs + 0.5) {
                g_mfg.emaGameBaseDtMs.store(safeFastMs, std::memory_order_relaxed);
            }
            g_mfg.vrrNextProxyQpc = 0;
            upgradePacerReset(1);
        }
        { std::lock_guard<std::mutex> lk(g_mfg.cfgMtx); g_mfg.uiCfg = cfg; }
        g_mfg.dfgUpSinceTick = 0;
        g_mfg.dfgDownSinceTick = 0;
        g_mfg.dfgLastDownTick = 0;
        g_mfg.dfgDownBackoffMs = 2500ULL;
        g_mfg.dfgProbeBackoffMs = 10000ULL;
        g_mfg.dfgProbeReadySinceTick = 0;
        g_mfg.dfgLightSceneSinceTick = 0;
        g_mfg.dfgSwitchGraceUntilTick = nowTick + 2000ULL;
        g_mfg.dfgBlockedDownMult = 0;
        g_mfg.dfgProbeFailUtil = 0.0;
        saveSettingsToIni(cfg, curMult, multChanged);
    } else if (g_mfg.iniDirtyAtomic.load(std::memory_order_relaxed)) {
        flushPendingIniSave(false);
    }
    if (toggleBench) {
        bool nowRec = g_mfg.tele.toggleManualBenchmark();
        g_mfg.overlay.m_benchRecVisual = nowRec;
        g_mfg.overlay.notifyBenchState(nowRec);
    }

    const bool fgOn = g_mfg.fgConfiguredEnabled.load(std::memory_order_acquire) &&
                      (nowTick - g_mfg.lastFgDispatchTick.load(std::memory_order_acquire) < 500ULL);

    // 3. Compute effective VRR ceiling & target output FPS (0.0 = UNCAPPED when VRR_OFF!)
    const int effHz = (cfg.vrrMode == VRR_AUTO) ? (monHz >= 30 ? monHz : 144) : cfg.vrrManualHz;
    if (collectLog) {
        g_mfg.tele.triggerCollectLogSnapshot(
            cfg.selectedMode, curMult, fgOn,
            cfg.vrrMode, effHz, cfg.vrrManualHz, cfg.dfgAuto, cfg.dfgTargetFps);
    }
    const double vrrMaxOutFps = (cfg.vrrMode == VRR_OFF)
        ? ((syncInterval > 0 || g_mfg.gameRequestedVsync.load(std::memory_order_acquire)) && monHz >= 30 ? ((double)monHz * 0.990) : 0.0)
        : ((double)effHz * 0.965); // e.g. 231.6 FPS @ 240Hz, 139.0 FPS @ 144Hz
    const double monFallbackOutFps = (monHz >= 30) ? ((double)monHz * 0.965) : (double)cfg.dfgTargetFps;
    // DFG scaling goal NEVER collapses to 0 when VRR=OFF:
    //   - DfgAuto=1 + VRR!=OFF -> fills VRR ceiling (e.g. 231.6 FPS @ 240Hz)
    //   - DfgAuto=1 + VRR==OFF -> scales toward active monitor refresh (without engaging VRR limiter unless VSync=1)
    //   - DfgAuto=0 (Fixed TGT) -> always targets & locks cfg.dfgTargetFps (even if VRR=OFF!)
    const double dfgGoalOutFps = (cfg.selectedMode == MODE_DFG)
        ? (cfg.dfgAuto ? ((vrrMaxOutFps >= 40.0) ? vrrMaxOutFps : monFallbackOutFps) : (double)cfg.dfgTargetFps)
        : vrrMaxOutFps;
    const double targetOutFps = (cfg.selectedMode == MODE_DFG)
        ? (cfg.dfgAuto ? vrrMaxOutFps : (double)cfg.dfgTargetFps)
        : vrrMaxOutFps;
    g_mfg.activeTargetOutFps.store(targetOutFps, std::memory_order_relaxed);

    // 4. Track BOTH CPU render time AND real hardware GPU 3D/Compute busy ratio (D3DKMT) for Dynamic MFG!
    pollGpuUtil(enterProxyQpc.QuadPart);
    const double effProxyMs = (g_mfg.emaVrrWaitMs >= 0.5 || targetOutFps >= 30.0)
        ? std::min(g_mfg.lastOrigProxyMs, 2.5)
        : g_mfg.lastOrigProxyMs;
    const double rawRenderMs = gameEngineMs + effProxyMs;
    if (rawRenderMs > 1.0 && rawRenderMs < 80.0) {
        double alpha = (rawRenderMs > g_mfg.emaUncappedRenderMs) ? 0.25 : 0.10;
        g_mfg.emaUncappedRenderMs = g_mfg.emaUncappedRenderMs * (1.0 - alpha) + rawRenderMs * alpha;
    }

    // 5. Base-Preserving Dynamic MFG (DFG 2x <-> 3x <-> 4x <-> 5x <-> 6x) + DVFS Headroom Probe:
    //    - Preserves real Base FPS within 90% (<=10% sacrifice vs uncapped) so a moderate dip (e.g. 70->66 FPS on 240Hz)
    //      stays at 3x (66->198 FPS, ~95% GPU) instead of crushing Base to 57.9 FPS at 4x (~75% GPU)!
    //    - Only steps up N -> N+1 when uncapped Base genuinely drops near the next tier's ceiling (<=10% Base cost)
    //      and steps back down cleanly with >=7% hysteresis (>17% Base crush) -> zero ping-pong!
    if (cfg.selectedMode == MODE_DFG && fgOn && dfgGoalOutFps >= 40.0 &&
        (nowTick >= g_mfg.dfgSwitchGraceUntilTick))
    {
        const double curBaseFps     = 1000.0 / std::max(2.0, g_mfg.emaGameBaseDtMs.load(std::memory_order_relaxed));
        const double cpuUncappedFps = 1000.0 / std::max(1.5, g_mfg.emaUncappedRenderMs);
        double rawBaseFps           = cpuUncappedFps;
        const bool haveGpu          = g_mfg.gpuProbeReady && (g_mfg.gpuProbeSamples >= 2);
        const double gpuUtilNow     = g_mfg.emaGpuUtil;
        if (haveGpu) {
            // Track actual peak GPU utilization when uncapped (Async Compute / RT titles often saturate at 88-92%, not 100%).
            if (g_mfg.emaVrrWaitMs < 0.5 && gpuUtilNow >= 0.78) {
                double obsPeak = std::clamp(gpuUtilNow, 0.86, 1.0);
                g_mfg.dfgPeakBusyGpuUtil = g_mfg.dfgPeakBusyGpuUtil * 0.90 + obsPeak * 0.10;
            }
            const double normUtil       = (g_mfg.emaVrrWaitMs >= 0.5)
                ? (gpuUtilNow / std::clamp(g_mfg.dfgPeakBusyGpuUtil, 0.86, 1.0))
                : gpuUtilNow;
            const double effGpuUtil     = std::clamp(normUtil, 0.12, 1.0);
            const double gpuUncappedFps = curBaseFps / effGpuUtil;
            rawBaseFps = std::min(cpuUncappedFps, gpuUncappedFps);
        }
        // Only clamp rawBaseFps to curBaseFps when genuinely GPU-bound (>=78% GPU), preventing false 5x->6x spikes after VRR switches.
        if (g_mfg.emaVrrWaitMs < 0.5 && (!haveGpu || gpuUtilNow >= 0.78)) {
            rawBaseFps = std::min(rawBaseFps, curBaseFps * 1.03);
        }
        const double maxOutCur = rawBaseFps * (double)curMult;

        // Reset anti-ping-pong backoff after 1.5s lighter scene OR 20s cooldown so DFG never stays permanently frozen.
        if (g_mfg.dfgDownBackoffMs > 2500ULL || g_mfg.dfgProbeBackoffMs > 10000ULL || g_mfg.dfgBlockedDownMult != 0) {
            const bool cooldownExpired    = (g_mfg.dfgLastDownTick > 0) && ((nowTick - g_mfg.dfgLastDownTick) >= 20000ULL);
            const bool utilCollapsed      = haveGpu && (gpuUtilNow < 0.62);
            const bool utilClearBelowFail = haveGpu && (g_mfg.dfgProbeFailUtil > 0.10) &&
                (gpuUtilNow <= g_mfg.dfgProbeFailUtil - 0.10) && (gpuUtilNow < 0.80);
            const bool hugeHeadroom       = (curMult > 2) &&
                (rawBaseFps * (double)(curMult - 1) >= dfgGoalOutFps * 1.15);
            if (cooldownExpired || utilCollapsed || utilClearBelowFail || hugeHeadroom) {
                if (g_mfg.dfgLightSceneSinceTick == 0) g_mfg.dfgLightSceneSinceTick = nowTick;
                if (cooldownExpired || (nowTick - g_mfg.dfgLightSceneSinceTick >= 1500ULL)) {
                    g_mfg.dfgDownBackoffMs       = 2500ULL;
                    g_mfg.dfgProbeBackoffMs      = 10000ULL;
                    g_mfg.dfgBlockedDownMult     = 0;
                    g_mfg.dfgProbeFailUtil       = 0.0;
                    g_mfg.dfgLightSceneSinceTick = 0;
                }
            } else {
                g_mfg.dfgLightSceneSinceTick = 0;
            }
        } else {
            g_mfg.dfgLightSceneSinceTick = 0;
        }

        const double prevMultGoalRatio  = (rawBaseFps * (double)(curMult - 1)) / dfgGoalOutFps;
        const double cappedBaseAtCur    = dfgGoalOutFps / (double)curMult;
        // Speculative DVFS probe works BOTH under VRR cap (vrrWait >= 1.5ms) AND VRR=OFF when output overshoots goal by >=10%.
        const bool blockedAtCurMult = haveGpu && (g_mfg.dfgBlockedDownMult == curMult) &&
            (g_mfg.dfgProbeFailUtil > 0.10) && (gpuUtilNow >= g_mfg.dfgProbeFailUtil - 0.06);
        // Direct Step-Down: either (N-1) already covers >=98% of goal, or current multiplier is crushing Base >17%
        // while (N-1) still sustains >=83% of goal (+7% hysteresis vs <=10% Step-Up Base sacrifice -> zero ping-pong!).
        // Guard VRR-extrapolated direct step-down with !blockedAtCurMult so Async/RT titles never ping-pong 3x <-> 4x!
        const bool baseOverCrushedAtCur = (curMult > 2) && (cappedBaseAtCur < rawBaseFps * 0.83) && (prevMultGoalRatio >= 0.83);
        const bool vrrDirectBlocked     = (g_mfg.emaVrrWaitMs >= 1.0) && blockedAtCurMult;
        const bool directDownReady      = (curMult > 2) && !vrrDirectBlocked && ((prevMultGoalRatio >= 0.98) || baseOverCrushedAtCur);
        const bool canProbeOut = (g_mfg.emaVrrWaitMs >= 1.5) ||
            (cfg.vrrMode == VRR_OFF && (curBaseFps * (double)curMult >= dfgGoalOutFps * 1.10));
        const bool probeEligible = (curMult > 2) && canProbeOut &&
            (!haveGpu || gpuUtilNow < 0.90) &&
            (prevMultGoalRatio >= 0.88) &&
            !blockedAtCurMult;
        if (probeEligible) {
            if (g_mfg.dfgProbeReadySinceTick == 0) g_mfg.dfgProbeReadySinceTick = nowTick;
        } else {
            g_mfg.dfgProbeReadySinceTick = 0;
        }
        const uint64_t probeDelayMs = std::max<uint64_t>(g_mfg.dfgProbeBackoffMs, g_mfg.dfgDownBackoffMs);
        const bool probeDownReady = probeEligible &&
            (nowTick - g_mfg.dfgProbeReadySinceTick >= probeDelayMs) &&
            (nowTick - g_mfg.dfgLastSwitchTick >= probeDelayMs);

        // Step-UP guard with Base 10% protection (avoids unnecessary Base FPS sacrifice / GPU drop):
        //   1) Ignore Step-UP for 2000 ms after any >100 ms game loading/shader hitch.
        //   2) Require output deficit (maxOutCur < dfgGoalOutFps * 0.88) AND cappedBaseAtNext >= rawBaseFps * 0.90 (>= 28 FPS).
        const bool recentStall         = (g_mfg.dfgLastStallTick > 0) && ((nowTick - g_mfg.dfgLastStallTick) < 2000ULL);
        const int nextMult             = curMult + 1;
        const double cappedBaseAtNext  = dfgGoalOutFps / (double)nextMult;
        const bool basePreservedAtNext = (cappedBaseAtNext >= 28.0) && (cappedBaseAtNext >= rawBaseFps * 0.90);
        const bool vrrOffAlreadyFull   = (cfg.vrrMode == VRR_OFF) && (curBaseFps * (double)curMult >= dfgGoalOutFps * 0.90);
        if (curMult < 6 && !recentStall && maxOutCur < dfgGoalOutFps * 0.88 && basePreservedAtNext && !vrrOffAlreadyFull) {
            if (g_mfg.dfgUpSinceTick == 0) g_mfg.dfgUpSinceTick = nowTick;
            g_mfg.dfgDownSinceTick = 0;
            if ((nowTick - g_mfg.dfgUpSinceTick >= 850ULL) && (nowTick - g_mfg.dfgLastSwitchTick >= 1200ULL)) {
                int idealMult = std::clamp((int)std::ceil((dfgGoalOutFps * 0.97) / std::max(20.0, rawBaseFps)), curMult + 1, 6);
                while (idealMult > curMult + 1 &&
                       ((dfgGoalOutFps / (double)idealMult) < 28.0 ||
                        (dfgGoalOutFps / (double)idealMult) < rawBaseFps * 0.90)) {
                    idealMult--;
                }
                int newMult = (maxOutCur < dfgGoalOutFps * 0.72) ? idealMult : std::min(curMult + 1, 6);
                if (g_mfg.dfgLastDownTick > 0 && (nowTick - g_mfg.dfgLastDownTick) < 20000ULL) {
                    g_mfg.dfgDownBackoffMs  = std::min<uint64_t>(12000ULL, g_mfg.dfgDownBackoffMs * 2ULL);
                    g_mfg.dfgProbeBackoffMs = std::min<uint64_t>(24000ULL, (g_mfg.dfgProbeBackoffMs * 3ULL) / 2ULL);
                    if (g_mfg.dfgPreProbeUtil > 0.10) {
                        if (g_mfg.dfgBlockedDownMult == newMult && g_mfg.dfgProbeFailUtil > 0.10)
                            g_mfg.dfgProbeFailUtil = std::min(g_mfg.dfgProbeFailUtil, g_mfg.dfgPreProbeUtil);
                        else
                            g_mfg.dfgProbeFailUtil = g_mfg.dfgPreProbeUtil;
                    }
                    g_mfg.dfgBlockedDownMult = newMult;
                }
                if (g_mfg.log) {
                    g_mfg.log("[RDNA-MLFG] DFG: Step UP %dx -> %dx (estBase=%.1f FPS, curBase=%.1f, capBase=%.1f, gpu=%.0f%%, cpu=%.1f, goalOut=%.1f FPS, backoff=%llums, probe=%llums)\n",
                        curMult, newMult, rawBaseFps, curBaseFps, dfgGoalOutFps / (double)newMult, haveGpu ? (gpuUtilNow * 100.0) : -1.0,
                        cpuUncappedFps, dfgGoalOutFps, (unsigned long long)g_mfg.dfgDownBackoffMs,
                        (unsigned long long)g_mfg.dfgProbeBackoffMs);
                }
                curMult = newMult;
                g_mfg.multiplier.store(curMult, std::memory_order_release);
                g_mfg.haveRealTarget = false;
                upgradePacerReset(1);
                g_mfg.dfgLastSwitchTick = nowTick;
                g_mfg.dfgUpSinceTick = 0;
                g_mfg.dfgProbeReadySinceTick = 0;
                g_mfg.dfgLightSceneSinceTick = 0;
            }
        } else if (directDownReady || probeDownReady) {
            if (g_mfg.dfgDownSinceTick == 0) g_mfg.dfgDownSinceTick = nowTick;
            g_mfg.dfgUpSinceTick = 0;
            const bool fireDirect = directDownReady &&
                (nowTick - g_mfg.dfgDownSinceTick >= g_mfg.dfgDownBackoffMs) &&
                (nowTick - g_mfg.dfgLastSwitchTick >= g_mfg.dfgDownBackoffMs);
            if (fireDirect || probeDownReady) {
                int newMult = curMult - 1;
                if (g_mfg.log) {
                    g_mfg.log("[RDNA-MLFG] DFG: Step DOWN (%s) %dx -> %dx (estBase=%.1f FPS, curBase=%.1f, vrrWait=%.1fms, gpu=%.0f%%, cpu=%.1f, goalOut=%.1f FPS)\n",
                        fireDirect ? "direct" : "dvfs-probe", curMult, newMult, rawBaseFps, curBaseFps,
                        g_mfg.emaVrrWaitMs, haveGpu ? (gpuUtilNow * 100.0) : -1.0, cpuUncappedFps, dfgGoalOutFps);
                }
                curMult = newMult;
                g_mfg.multiplier.store(curMult, std::memory_order_release);
                g_mfg.haveRealTarget = false;
                upgradePacerReset(1);
                g_mfg.dfgLastSwitchTick = nowTick;
                g_mfg.dfgLastDownTick = nowTick;
                g_mfg.dfgPreProbeUtil = haveGpu ? gpuUtilNow : 0.0;
                g_mfg.dfgDownSinceTick = 0;
                g_mfg.dfgProbeReadySinceTick = 0;
                g_mfg.dfgLightSceneSinceTick = 0;
            }
        } else {
            g_mfg.dfgUpSinceTick = 0;
            g_mfg.dfgDownSinceTick = 0;
        }
    }

    // 6. Phase-Locked VRR / DFG Base-FPS Limiter (keeps output locked to targetOutFps with 0.00 ms jitter!)
    const bool capActive = fgOn && targetOutFps >= 30.0 && g_mfg.qpcFreq.QuadPart > 0 &&
                           (cfg.selectedMode == MODE_DFG || curMult >= 2);
    double vrrWaitMs = 0.0;
    if (capActive) {
        const double minBaseDtMs  = (1000.0 * (double)curMult) / targetOutFps;
        const int64_t minTicks    = (int64_t)(minBaseDtMs * qpcMs);
        const double maxVrrWaitMs = std::clamp(minBaseDtMs * 1.25, 40.0, 125.0);
        LARGE_INTEGER curQ{};
        QueryPerformanceCounter(&curQ);
        if (g_mfg.vrrNextProxyQpc > 0) {
            int64_t targetQ = g_mfg.vrrNextProxyQpc + minTicks;
            if (curQ.QuadPart < targetQ) {
                double wMs = double(targetQ - curQ.QuadPart) / qpcMs;
                if (wMs > 0.05 && wMs < maxVrrWaitMs) {
                    LARGE_INTEGER vw0 = curQ;
                    hybridWaitUntil(targetQ, wMs);
                    QueryPerformanceCounter(&curQ);
                    vrrWaitMs = double(curQ.QuadPart - vw0.QuadPart) / qpcMs;
                } else {
                    targetQ = curQ.QuadPart;
                }
            }
            if (targetQ < curQ.QuadPart - (minTicks / 4)) {
                targetQ = curQ.QuadPart;
            }
            g_mfg.vrrNextProxyQpc = targetQ;
        } else {
            g_mfg.vrrNextProxyQpc = curQ.QuadPart;
        }
    } else {
        g_mfg.vrrNextProxyQpc = 0;
    }
    g_mfg.emaVrrWaitMs = g_mfg.emaVrrWaitMs * 0.80 + vrrWaitMs * 0.20;

    // 3. Measure TRUE game base frame time on Game Thread (zero feedback loop from Present Thread sleeps!)
    LARGE_INTEGER now{};
    QueryPerformanceCounter(&now);
    double dtMs = 0.0;
    if (g_mfg.lastGamePresentQpc > 0 && g_mfg.qpcFreq.QuadPart > 0) {
        dtMs = double(now.QuadPart - g_mfg.lastGamePresentQpc) / qpcMs;
        if (dtMs >= 100.0 || gameEngineMs >= 100.0) {
            g_mfg.dfgLastStallTick = nowTick;
        }
        // Update pacing EMA symmetrically for normal frames (< 100 ms; ignores loading/shader hitches!)
        // Symmetric alpha prevents downward bias under +-3ms GPU variance (which previously inflated DFG curBaseFps +11%!).
        if (dtMs > 2.0 && dtMs < 100.0) {
            double oldEma = g_mfg.emaGameBaseDtMs.load(std::memory_order_relaxed);
            double ema = oldEma * 0.85 + dtMs * 0.15;
            g_mfg.emaGameBaseDtMs.store(ema, std::memory_order_relaxed);
        }
        // Always update overlay telemetry (even during stalls up to 1000 ms, and down to 0.25 ms matching outDtMs!) so overlay NEVER lies!
        if (dtMs > 0.25 && dtMs < 1000.0) {
            double dispAlpha = (dtMs > 45.0) ? 0.30 : 0.15;
            g_mfg.dispEmaBaseDtMs = g_mfg.dispEmaBaseDtMs * (1.0 - dispAlpha) + dtMs * dispAlpha;
            if (g_mfg.prevGameDtMs > 0.0) {
                float jit = (float)fabs(dtMs - g_mfg.prevGameDtMs);
                float oldJ = g_mfg.liveJitterMs.load(std::memory_order_relaxed);
                g_mfg.liveJitterMs.store(oldJ * 0.90f + jit * 0.10f, std::memory_order_relaxed);
            }
            g_mfg.prevGameDtMs = dtMs;

            const bool fgCfgOn = g_mfg.fgConfiguredEnabled.load(std::memory_order_acquire);
            const int mShow = fgCfgOn ? curMult : 1;
            float baseFps = (float)(1000.0 / g_mfg.dispEmaBaseDtMs);
            g_mfg.liveBaseMs.store((float)g_mfg.dispEmaBaseDtMs, std::memory_order_relaxed);
            g_mfg.liveBaseFps.store(baseFps, std::memory_order_relaxed);
            g_mfg.liveOutFps.store(baseFps * (float)mShow, std::memory_order_relaxed);
            g_mfg.liveOutMs.store((float)(g_mfg.dispEmaBaseDtMs / (double)mShow), std::memory_order_relaxed);

            // Feed comprehensive per-mode session & F7 telemetry (captures BOTH FG=OFF and FG=ON!)
            g_mfg.tele.recordBaseFrame(
                fgOn, cfg.selectedMode, curMult,
                (float)dtMs, (float)rawRenderMs,
                g_mfg.liveGpuUtilPct.load(std::memory_order_relaxed),
                (float)vrrWaitMs, syncInterval);
        }
    }
    g_mfg.lastGamePresentQpc = now.QuadPart;

    // 4. Invoke AMD's origProxyPresent (which may invoke fgCallback -> dispatchFrameGenMfg);
    //    we track dispatches via monotonic atomic sequence so manual pre-Present or async dispatches are never lost!
    //    Auto-bypass in-game VSync (syncInterval > 0) on proxySC while FG is active so AMD's internal SwapChain
    //    never deadlocks/caps high-multiplier MFG (5x/6x) at 240Hz/N; handleRealPresent preserves Tear-Free Mailbox!
    g_mfg.gameRequestedVsync.store(syncInterval > 0, std::memory_order_release);
    const bool fseBlocked = g_mfg.realScIsFullscreen.load(std::memory_order_acquire) &&
                            !g_mfg.realScCanTear.load(std::memory_order_acquire);
    const bool bypassProxyVsync = fgOn && (curMult >= 2) && (syncInterval > 0) && !fseBlocked;
    const UINT proxySi = bypassProxyVsync ? 0u : syncInterval;
    const UINT proxyFl = bypassProxyVsync ? (flags & ~DXGI_PRESENT_ALLOW_TEARING) : flags;
    LARGE_INTEGER p0{}, p1{};
    QueryPerformanceCounter(&p0);
    HRESULT hr = callOrigWith(proxySi, proxyFl);
    QueryPerformanceCounter(&p1);
    g_mfg.lastProxyExitQpc = p1.QuadPart;
    const double origProxyMs = double(p1.QuadPart - p0.QuadPart) / qpcMs;
    g_mfg.lastOrigProxyMs = origProxyMs;
    g_mfg.atomicOrigProxyMs.store((float)origProxyMs, std::memory_order_relaxed);
    const uint64_t curDispSeq = g_mfg.dispatchedFrameSeq.load(std::memory_order_acquire);
    const uint64_t prevDispSeq = g_mfg.lastSeenDispatchSeq.exchange(curDispSeq, std::memory_order_acq_rel);
    const bool frameDispatched = (curDispSeq != prevDispSeq);

    // Stall profiler: log significant stalls (> stallLogThreshMs), and reset AMD's pacer ring only on major pauses (> stallResetThreshMs)
    const double vrrPeriodMs = (capActive && targetOutFps >= 30.0) ? ((1000.0 * (double)curMult) / targetOutFps) : 0.0;
    const double stallLogThreshMs   = std::max(65.0,  vrrPeriodMs * 1.45);
    const double stallResetThreshMs = std::max(120.0, vrrPeriodMs * 1.80);
    if (fgOn && (dtMs > stallLogThreshMs || origProxyMs > 40.0) && (nowTick - g_mfg.lastAutoResetTick > 2500ULL)) {
        g_mfg.lastAutoResetTick = nowTick;
        if (dtMs > stallResetThreshMs || origProxyMs > 60.0) {
            g_mfg.requestPacerReset.store(2, std::memory_order_release);
        }
        UINT64 pqLag = 0;
        if (g_mfg.fence) {
            UINT64 done = g_mfg.fence->GetCompletedValue();
            pqLag = (g_mfg.fenceVal > done) ? (g_mfg.fenceVal - done) : 0;
        }
        double blitWait = g_mfg.maxBlitWaitMs.exchange(0.0, std::memory_order_relaxed);
        double dispMs   = g_mfg.lastDispatchMs.load(std::memory_order_relaxed);
        if (g_mfg.log) {
            g_mfg.log("[RDNA-MLFG] MFG-STALL(%dx): dt=%.1fms | gameMs=%.1fms vrrMs=%.1fms origProxyMs=%.1fms dispMs=%.2fms | pqLag=%llu blitWait=%.1fms\n",
                curMult, dtMs, gameEngineMs, vrrWaitMs, origProxyMs, dispMs, (unsigned long long)pqLag, blitWait);
        }
    }

    // 4. If FG was OFF / menu (dispatchFrameGenMfg was NOT called), keep FIFO clean!
    //    Never accumulate stale {false, 1} ghost entries during FG=OFF / DXGI_STATUS_OCCLUDED / warmup frames
    //    (e.g. UE5 titles like Mafia: The Old Country), which would otherwise pin presentQueueFifo 3-4 frames behind realSC->Present()!
    if (hr == S_OK && !(flags & DXGI_PRESENT_TEST) && !frameDispatched) {
        std::lock_guard<std::mutex> qlk(g_mfg.queueMtx);
        if (!fgOn) {
            g_mfg.presentQueueFifo.clear();
        } else if (g_mfg.presentQueueFifo.size() < 2) {
            g_mfg.presentQueueFifo.push_back({false, 1, -1, 0});
        }
    }

    return hr;
}

static HRESULT STDMETHODCALLTYPE hook_ProxyPresent(IDXGISwapChain* sc, UINT si, UINT fl) {
    return handleProxyPresent(sc, si, fl, nullptr);
}
static HRESULT STDMETHODCALLTYPE hook_ProxyPresent1(IDXGISwapChain1* sc, UINT si, UINT fl, const DXGI_PRESENT_PARAMETERS* p) {
    return handleProxyPresent(sc, si, fl, p);
}

// ============================================================================
// Deep GPU-Complete + Pixel-Diff + DXGI Scanout Diagnostic (EnablePacingStats=1)
// ============================================================================
static DWORD WINAPI diagGpuWatcherThread(LPVOID) {
    const double qpcMs = (g_mfg.qpcFreq.QuadPart > 0) ? ((double)g_mfg.qpcFreq.QuadPart / 1000.0) : 1.0;
    int64_t prevCpuQpc = 0;
    int64_t prevGpuQpc = 0;
    UINT    prevPres   = 0;
    UINT    prevRef    = 0;
    int64_t winStartQpc = 0;
    UINT    winStartPres = 0;
    UINT    winStartRef  = 0;
    uint64_t winFrames   = 0;
    double   winSumGpuLag = 0.0;
    double   winMinGpuDtGen = 999.0;
    double   winMaxGpuDtGen = 0.0;
    int      winClumpedGen = 0;
    int      winTotalGen   = 0;
    uint64_t sampleNum = 0;

    while (!g_mfg.diagGpuStop.load(std::memory_order_acquire)) {
        uint64_t ri = g_mfg.diagGpuRead.load(std::memory_order_relaxed);
        uint64_t wi = g_mfg.diagGpuWrite.load(std::memory_order_acquire);
        if (ri >= wi) {
            Sleep(1);
            continue;
        }
        if (wi - ri > EngineState::DIAG_GPU_CAP - 4u) {
            ri = wi - (EngineState::DIAG_GPU_CAP - 4u);
            g_mfg.diagGpuRead.store(ri, std::memory_order_release);
        }
        const auto e = g_mfg.diagGpuRing[ri & (EngineState::DIAG_GPU_CAP - 1u)];
        g_mfg.diagGpuRead.store(ri + 1, std::memory_order_release);

        if (!g_mfg.diagGpuFence || !g_mfg.diagGpuEvt) break;
        if (g_mfg.diagGpuFence->GetCompletedValue() < e.fenceVal) {
            if (FAILED(g_mfg.diagGpuFence->SetEventOnCompletion(e.fenceVal, g_mfg.diagGpuEvt))) continue;
            DWORD w = WaitForSingleObject(g_mfg.diagGpuEvt, 100);
            if (w != WAIT_OBJECT_0 || g_mfg.diagGpuStop.load(std::memory_order_acquire)) continue;
        }
        LARGE_INTEGER gq{};
        QueryPerformanceCounter(&gq);
        const double cpuDt  = (prevCpuQpc > 0) ? (double(e.cpuQpc - prevCpuQpc) / qpcMs) : 0.0;
        const double gpuDt  = (prevGpuQpc > 0) ? (double(gq.QuadPart - prevGpuQpc) / qpcMs) : 0.0;
        const double gpuLag = double(gq.QuadPart - e.cpuQpc) / qpcMs;
        const int dPres = (prevPres > 0 && e.presCnt >= prevPres) ? (int)(e.presCnt - prevPres) : 0;
        const int dRef  = (prevRef  > 0 && e.syncRef >= prevRef)  ? (int)(e.syncRef - prevRef)  : 0;
        prevCpuQpc = e.cpuQpc;
        prevGpuQpc = gq.QuadPart;
        prevPres   = e.presCnt;
        prevRef    = e.syncRef;
        sampleNum++;

        if (winStartQpc == 0) {
            winStartQpc  = gq.QuadPart;
            winStartPres = e.presCnt;
            winStartRef  = e.syncRef;
        }
        winFrames++;
        winSumGpuLag += gpuLag;
        if (e.kind > 0 && gpuDt > 0.0) {
            winTotalGen++;
            if (gpuDt < winMinGpuDtGen) winMinGpuDtGen = gpuDt;
            if (gpuDt > winMaxGpuDtGen) winMaxGpuDtGen = gpuDt;
            if (gpuDt < 0.75) winClumpedGen++;
        }

        // Print 12 consecutive frames every 400 samples to see exact R -> G0 -> G1 -> G2 -> R GPU timeline!
        if (g_mfg.log && ((sampleNum % 400ULL) >= 1ULL && (sampleNum % 400ULL) <= 12ULL)) {
            static const char* kNames[6] = { "R ", "G0", "G1", "G2", "G3", "G4" };
            const char* nm = (e.kind >= 0 && e.kind < 6) ? kNames[e.kind] : "??";
            g_mfg.log("[RDNA-MLFG] [GPU-PACING] #%llu (%dx) %s | cpuDt=%5.2fms gpuDt=%5.2fms gpuLag=%6.2fms | dxgiPres=%u(+%d) dxgiRef=%u(+%d)\n",
                (unsigned long long)sampleNum, e.mult, nm, cpuDt, gpuDt, gpuLag, e.presCnt, dPres, e.syncRef, dRef);
        }

        const double winSec = double(gq.QuadPart - winStartQpc) / (qpcMs * 1000.0);
        if (winSec >= 2.0 && winFrames >= 30 && g_mfg.log) {
            const double dxgiPresFps = (e.presCnt >= winStartPres) ? (double(e.presCnt - winStartPres) / winSec) : 0.0;
            const double dxgiRefHz   = (e.syncRef >= winStartRef)  ? (double(e.syncRef - winStartRef)  / winSec) : 0.0;
            g_mfg.log("[RDNA-MLFG] [GPU-SUMMARY] %.1fs (%llu f, %dx): avgGpuLag=%.2fms | genGpuDt min=%.2fms max=%.2fms clumped(<0.75ms)=%d/%d | DXGI scanout=%.1f pres/s, monitor=%.1f ref/s\n",
                winSec, (unsigned long long)winFrames, e.mult, winSumGpuLag / (double)winFrames,
                (winTotalGen > 0) ? winMinGpuDtGen : 0.0, winMaxGpuDtGen, winClumpedGen, winTotalGen,
                dxgiPresFps, dxgiRefHz);
            winStartQpc = gq.QuadPart;
            winStartPres = e.presCnt;
            winStartRef = e.syncRef;
            winFrames = 0;
            winSumGpuLag = 0.0;
            winMinGpuDtGen = 999.0;
            winMaxGpuDtGen = 0.0;
            winClumpedGen = 0;
            winTotalGen = 0;
        }
    }
    return 0;
}

static void diagRecordPresent(IDXGISwapChain* sc, int kind, int mult) {
    if (!g_mfg.pacingDiagEnabled || !g_mfg.presentDev || !g_mfg.presentQueue) return;
    if (!g_mfg.diagGpuFence) {
        if (FAILED(g_mfg.presentDev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&g_mfg.diagGpuFence)))) return;
        g_mfg.diagGpuEvt = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        g_mfg.diagGpuStop.store(false, std::memory_order_release);
        g_mfg.diagGpuThread = CreateThread(nullptr, 0, diagGpuWatcherThread, nullptr, 0, nullptr);
    }
    const uint64_t fv = ++g_mfg.diagGpuFenceSeq;
    g_mfg.presentQueue->Signal(g_mfg.diagGpuFence, fv);
    LARGE_INTEGER cq{};
    QueryPerformanceCounter(&cq);
    DXGI_FRAME_STATISTICS fs{};
    UINT pCnt = 0, sRef = 0;
    int64_t sQpc = 0;
    if (sc && SUCCEEDED(sc->GetFrameStatistics(&fs))) {
        pCnt = fs.PresentCount;
        sRef = fs.SyncRefreshCount;
        sQpc = fs.SyncQPCTime.QuadPart;
    }
    const uint64_t wi = g_mfg.diagGpuWrite.load(std::memory_order_relaxed);
    g_mfg.diagGpuRing[wi & (EngineState::DIAG_GPU_CAP - 1u)] = { fv, cq.QuadPart, kind, mult, pCnt, sRef, sQpc };
    g_mfg.diagGpuWrite.store(wi + 1, std::memory_order_release);
}

static bool diagCaptureCenterPatch(ID3D12Resource* bb, int slot) {
    if (!g_mfg.pacingDiagEnabled || !bb || slot < 0 || slot > 3 || !g_mfg.presentDev || !g_mfg.presentQueue) return false;
    D3D12_RESOURCE_DESC bd = bb->GetDesc();
    DXGI_FORMAT fmt = hudFixStripSrgb(bd.Format);
    if ((fmt != DXGI_FORMAT_R8G8B8A8_UNORM && fmt != DXGI_FORMAT_B8G8R8A8_UNORM) || bd.Width < 128 || bd.Height < 128) return false;
    if (!g_mfg.diagPixBuf) {
        D3D12_HEAP_PROPERTIES rhp = { D3D12_HEAP_TYPE_READBACK };
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = 4ULL * 64ULL * 256ULL;
        rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(g_mfg.presentDev->CreateCommittedResource(&rhp, D3D12_HEAP_FLAG_NONE, &rd,
                D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&g_mfg.diagPixBuf)))) {
            return false;
        }
    }
    uint32_t cmdSlot = 0;
    ID3D12GraphicsCommandList* cl = beginPresentCmd(cmdSlot);
    D3D12_RESOURCE_BARRIER b1{};
    b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b1.Transition = { bb, 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE };
    cl->ResourceBarrier(1, &b1);

    D3D12_TEXTURE_COPY_LOCATION srcLoc{};
    srcLoc.pResource = bb;
    srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    srcLoc.SubresourceIndex = 0;

    D3D12_TEXTURE_COPY_LOCATION dstLoc{};
    dstLoc.pResource = g_mfg.diagPixBuf;
    dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dstLoc.PlacedFootprint.Offset = (UINT64)slot * 64ULL * 256ULL;
    dstLoc.PlacedFootprint.Footprint.Format = fmt;
    dstLoc.PlacedFootprint.Footprint.Width = 64;
    dstLoc.PlacedFootprint.Footprint.Height = 64;
    dstLoc.PlacedFootprint.Footprint.Depth = 1;
    dstLoc.PlacedFootprint.Footprint.RowPitch = 256;

    UINT cx = (UINT)(bd.Width / 2ULL) - 32u;
    UINT cy = (bd.Height / 2u) - 32u;
    D3D12_BOX box = { cx, cy, 0, cx + 64u, cy + 64u, 1 };
    cl->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, &box);

    D3D12_RESOURCE_BARRIER b2{};
    b2.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b2.Transition = { bb, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT };
    cl->ResourceBarrier(1, &b2);

    submitPresentCmdAsync(cmdSlot);
    g_mfg.diagPixFenceVal = g_mfg.fenceVal;
    return true;
}

static void diagMaybeFlushPixDiff() {
    if (!g_mfg.pacingDiagEnabled || g_mfg.diagPixPhase != 3 || !g_mfg.diagPixBuf || !g_mfg.fence) return;
    if (g_mfg.fence->GetCompletedValue() < g_mfg.diagPixFenceVal) return;
    const uint8_t* ptr = nullptr;
    D3D12_RANGE rr = { 0, 4ULL * 64ULL * 256ULL };
    if (SUCCEEDED(g_mfg.diagPixBuf->Map(0, &rr, (void**)&ptr)) && ptr) {
        auto calcDiff = [&](int sA, int sB, double& outMad, double& outChgPct) {
            const uint8_t* a = ptr + (size_t)sA * 64u * 256u;
            const uint8_t* b = ptr + (size_t)sB * 64u * 256u;
            double sum = 0.0;
            int chg = 0;
            for (int i = 0; i < 64 * 64; ++i) {
                int dr = abs((int)a[i * 4 + 0] - (int)b[i * 4 + 0]);
                int dg = abs((int)a[i * 4 + 1] - (int)b[i * 4 + 1]);
                int db = abs((int)a[i * 4 + 2] - (int)b[i * 4 + 2]);
                sum += (double)(dr + dg + db) / 3.0;
                if (dr > 2 || dg > 2 || db > 2) chg++;
            }
            outMad    = sum / (64.0 * 64.0);
            outChgPct = (100.0 * (double)chg) / (64.0 * 64.0);
        };
        double madRR = 0, chgRR = 0;
        double madRG0 = 0, chgRG0 = 0;
        double madG0R = 0, chgG0R = 0;
        double madG0G1 = 0, chgG0G1 = 0;
        calcDiff(0, 3, madRR, chgRR);
        calcDiff(0, 1, madRG0, chgRG0);
        calcDiff(1, 3, madG0R, chgG0R);
        if (g_mfg.diagPixHaveG1) calcDiff(1, 2, madG0G1, chgG0G1);
        D3D12_RANGE wr = { 0, 0 };
        g_mfg.diagPixBuf->Unmap(0, &wr);
        if (g_mfg.log) {
            if (g_mfg.diagPixHaveG1) {
                g_mfg.log("[RDNA-MLFG] [PIX-DIFF] center 64x64 (%dx): Rprev->Rn=%.2f(%.0f%%) | Rprev->G0=%.2f(%.0f%%) | G0->Rn=%.2f(%.0f%%) | G0->G1=%.2f(%.0f%%)\n",
                    g_mfg.diagPixMult, madRR, chgRR, madRG0, chgRG0, madG0R, chgG0R, madG0G1, chgG0G1);
            } else {
                g_mfg.log("[RDNA-MLFG] [PIX-DIFF] center 64x64 (%dx): Rprev->Rn=%.2f(%.0f%%) | Rprev->G0=%.2f(%.0f%%) | G0->Rn=%.2f(%.0f%%)\n",
                    g_mfg.diagPixMult, madRR, chgRR, madRG0, chgRG0, madG0R, chgG0R);
            }
        }
    }
    g_mfg.diagPixPhase = 0;
    g_mfg.diagPixHaveG1 = false;
}

// ============================================================================
// Real DXGI SwapChain Present / Present1 / ResizeBuffers hooks (Present Thread)
// ============================================================================
static HRESULT handleRealPresent(
    IDXGISwapChain* sc,
    UINT syncInterval,
    UINT flags,
    const DXGI_PRESENT_PARAMETERS* present1Params)
{
    static thread_local bool tls_inRealPresent = false;
    auto callOrig = [&](UINT si, UINT fl) -> HRESULT {
        g_mfg.totalRealPresents.fetch_add(1, std::memory_order_relaxed);
        HRESULT hrP;
        if (present1Params && g_mfg.origPresent1) {
            hrP = g_mfg.origPresent1((IDXGISwapChain1*)sc, si, fl, present1Params);
        } else {
            hrP = g_mfg.origPresent(sc, si, fl);
        }
        // Record true PresentMon-grade present-to-present output frametime across ALL presents (FG=OFF & FG=ON!)
        if (SUCCEEDED(hrP) && !(fl & DXGI_PRESENT_TEST) && g_mfg.qpcFreq.QuadPart > 0) {
            LARGE_INTEGER pq{};
            QueryPerformanceCounter(&pq);
            if (g_mfg.lastOutPresentQpc > 0) {
                float outDtMs = (float)(1000.0 * double(pq.QuadPart - g_mfg.lastOutPresentQpc) / double(g_mfg.qpcFreq.QuadPart));
                const bool fgNow = g_mfg.fgConfiguredEnabled.load(std::memory_order_relaxed) &&
                                   (GetTickCount64() - g_mfg.lastFgDispatchTick.load(std::memory_order_relaxed) < 500ULL);
                int selM = g_mfg.atomicSelectedMode.load(std::memory_order_relaxed);
                g_mfg.tele.recordOutputPresent(fgNow, selM, g_mfg.multiplier.load(std::memory_order_relaxed), outDtMs);
            }
            g_mfg.lastOutPresentQpc = pq.QuadPart;
        }
        return hrP;
    };

    if (sc != (IDXGISwapChain*)g_mfg.realSC || tls_inRealPresent || (flags & DXGI_PRESENT_TEST) ||
        g_mfg.scShuttingDown.load(std::memory_order_seq_cst) ||
        g_mfg.scResizing.load(std::memory_order_seq_cst)) {
        return callOrig(syncInterval, flags);
    }
    ActiveGuard activeGuard(g_mfg.activeRealPresents);
    // Double-check after incrementing activeRealPresents so teardown/resize never races!
    if (g_mfg.scShuttingDown.load(std::memory_order_seq_cst) ||
        g_mfg.scResizing.load(std::memory_order_seq_cst)) {
        return callOrig(syncInterval, flags);
    }
    ScopedBoolGuard realReentryGuard(tls_inRealPresent);

    // Pop the EXACT FIFO identity of THIS realSC->Present() call!
    PresentQueueEntry ent = {false, 2, -1, 0};
    size_t fifoLeft = 0;
    {
        std::lock_guard<std::mutex> qlk(g_mfg.queueMtx);
        if (!g_mfg.presentQueueFifo.empty()) {
            ent = g_mfg.presentQueueFifo.front();
            g_mfg.presentQueueFifo.pop_front();
        }
        fifoLeft = g_mfg.presentQueueFifo.size();
    }

    LARGE_INTEGER enterQpc{};
    QueryPerformanceCounter(&enterQpc);
    const int64_t prevRealQpc = g_mfg.lastRealPresentQpc;
    const int64_t dtSincePrevTicks = (prevRealQpc > 0) ? (enterQpc.QuadPart - prevRealQpc) : 0;
    double dtSincePrevRealMs = (dtSincePrevTicks > 0 && g_mfg.qpcFreq.QuadPart > 0)
        ? (1000.0 * double(dtSincePrevTicks) / double(g_mfg.qpcFreq.QuadPart)) : 0.0;
    g_mfg.lastRealPresentQpc = enterQpc.QuadPart;

    const bool doDiag = (g_mfg.diagPresentLogsLeft.load(std::memory_order_relaxed) > 0) &&
                        (g_mfg.diagPresentLogsLeft.fetch_sub(1, std::memory_order_relaxed) > 0);

    const uint64_t nowTick = GetTickCount64();
    const bool fgActive = g_mfg.fgConfiguredEnabled.load(std::memory_order_acquire) &&
                          (nowTick - g_mfg.lastFgDispatchTick.load(std::memory_order_acquire) < 500ULL);
    const bool needOverlay = g_mfg.overlay.shouldDraw();
    IDXGISwapChain4* sc4 = g_mfg.realSC ? g_mfg.realSC : (IDXGISwapChain4*)sc;

    // CASE 1 (edi = 0): Generated Sub-frame G0_n in 3x..6x mode!
    // AMD's Presenter Thread already slept *outDelay0 = 1/N * baseTicks and tagged G0_n INTERPOLATED (0x0C),
    // and will sleep *outDelay1 = (N-1)/N * baseTicks between CASE 1 exit and CASE 2 (R_n).
    // Present G0_n + G1..G_{N-2} at uniform subTicks intervals here and return immediately with ZERO CASE 2 sleep
    // so Game Frame N+1 runs in full pipeline overlap (fifo=2, max GPU utilization)!
    if (ent.isGenerated && ent.extraCnt > 0 && ent.extraCnt <= MAX_EXTRA_FRAMES &&
        ent.ringSlot >= 0 && ent.ringSlot < RING_SLOTS &&
        g_mfg.presentQueue && sc4 && g_mfg.extraRing[ent.ringSlot][0])
    {
        const int mult = ent.mult; // 3, 4, 5, or 6
        const double qpcMs = (g_mfg.qpcFreq.QuadPart > 0) ? ((double)g_mfg.qpcFreq.QuadPart / 1000.0) : 1.0;
        const int64_t amdBase = g_mfg.amdBaseTicks.load(std::memory_order_acquire);
        const int64_t amdStep = g_mfg.amdStepTicks.load(std::memory_order_acquire);
        const int64_t amdD1   = g_mfg.amdDelay1Ticks.load(std::memory_order_acquire);
        const int64_t prevR   = g_mfg.lastRealFramePresentQpc.load(std::memory_order_acquire);

        int64_t subTicks = 0;
        if (g_mfg.pacerHookActive && amdStep > 0 && amdD1 > 0) {
            const int64_t marginTicks   = (int64_t)(0.35 * qpcMs);
            const int64_t maxTotalTicks = (amdD1 > marginTicks) ? (amdD1 - marginTicks) : (amdD1 / 2);
            const int64_t maxSubTicks   = maxTotalTicks / (int64_t)std::max(1, ent.extraCnt);
            subTicks = std::min(amdStep, maxSubTicks);
        } else {
            const double baseDtMs = std::clamp(g_mfg.emaGameBaseDtMs.load(std::memory_order_relaxed), 5.0, 22.0);
            const double totalBudgetMs = std::clamp(baseDtMs * 0.30, 1.5, 5.2);
            subTicks = (int64_t)((totalBudgetMs / (double)std::max(1, ent.extraCnt)) * qpcMs);
        }
        const double subDtMs = (qpcMs > 0.0) ? ((double)subTicks / qpcMs) : 0.0;
        const LARGE_INTEGER tG0 = enterQpc;

        const bool wantTearFree = g_mfg.tearFreeMailbox.load(std::memory_order_acquire) ||
                                  (syncInterval > 0) ||
                                  g_mfg.gameRequestedVsync.load(std::memory_order_acquire);
        const bool canInjectTearing = !wantTearFree &&
                                      g_mfg.realScCanTear.load(std::memory_order_acquire) &&
                                      !g_mfg.realScIsFullscreen.load(std::memory_order_acquire) &&
                                      !g_mfg.tearingOverrideBlocked.load(std::memory_order_acquire);
        const UINT baseSubFlags = wantTearFree ? (flags & ~DXGI_PRESENT_ALLOW_TEARING) : (flags & DXGI_PRESENT_ALLOW_TEARING);
        UINT subFlags = (!wantTearFree && baseSubFlags == 0 && canInjectTearing) ? DXGI_PRESENT_ALLOW_TEARING : baseSubFlags;
        auto presentSubFrame = [&](UINT& useFl) -> HRESULT {
            HRESULT h = callOrig(0, useFl);
            if (h == DXGI_ERROR_INVALID_CALL && (useFl & DXGI_PRESENT_ALLOW_TEARING) && baseSubFlags == 0) {
                g_mfg.tearingOverrideBlocked.store(true, std::memory_order_release);
                useFl = 0;
                h = callOrig(0, 0);
            }
            return h;
        };
        UINT idx0 = sc4->GetCurrentBackBufferIndex();
        ID3D12Resource* bb0 = nullptr;
        if (SUCCEEDED(sc4->GetBuffer(idx0, IID_PPV_ARGS(&bb0))) && bb0 && ensurePresentCmd(bb0)) {
            submitHudFix(bb0, ent.ringSlot, ent.extraCnt);
            if (needOverlay) {
                submitSubFrameBlitAsync(bb0, nullptr, D3D12_RESOURCE_STATE_COMMON, true, true);
            }
            if (g_mfg.pacingDiagEnabled && g_mfg.diagPixPhase == 1) {
                if (diagCaptureCenterPatch(bb0, 1)) {
                    g_mfg.diagPixPhase = 2;
                    g_mfg.diagPixHaveG1 = false;
                    g_mfg.diagPixMult = mult;
                }
            }
            bb0->Release();
            bb0 = nullptr;

            if (g_mfg.pacingDiagEnabled) diagRecordPresent(sc, 1, mult);
            UINT64 g0PaceFv = 0;
            int64_t g0SigQpc = 0;
            if (g_mfg.paceFence && g_mfg.paceFenceG0Evt) {
                g0PaceFv = ++g_mfg.paceFenceSeq;
                g_mfg.presentQueue->Signal(g_mfg.paceFence, g0PaceFv);
                LARGE_INTEGER sq{};
                QueryPerformanceCounter(&sq);
                g0SigQpc = sq.QuadPart;
            }
            LARGE_INTEGER c0{}, c1{};
            QueryPerformanceCounter(&c0);
            HRESULT hr = presentSubFrame(subFlags);
            QueryPerformanceCounter(&c1);
            double call0Ms = 1000.0 * double(c1.QuadPart - c0.QuadPart) / double(g_mfg.qpcFreq.QuadPart);

            auto canContinue = [&]() -> bool {
                return SUCCEEDED(hr) &&
                       !g_mfg.scShuttingDown.load(std::memory_order_acquire) &&
                       !g_mfg.scResizing.load(std::memory_order_acquire);
            };

            double origMidMaxMs = 0.0, origLMs = 0.0;
            void* al2Ext = resolveAmdAntiLag2Ext(sc);
            UINT64 g1PaceFv = 0;
            int64_t g1SigQpc = 0;
            int64_t effAnchorQpc = tG0.QuadPart;
            int64_t effSubTicks  = subTicks;
            double  effSubDtMs   = subDtMs;
            int64_t leadBiasTicks = 0;
            for (int e = 0; e < ent.extraCnt; ++e) {
                if (!canContinue() || !g_mfg.extraRing[ent.ringSlot][e]) break;
                // Pre-stage GPU sub-frame blit IMMEDIATELY after previous Present() rotates FLIP_DISCARD backbuffer,
                // BEFORE CPU pacing sleep! Gives G1..G4 a full subDtMs (4-6 ms) GPU head start ahead of RT DispatchRays!
                UINT idxE = sc4->GetCurrentBackBufferIndex();
                ID3D12Resource* bbE = nullptr;
                if (FAILED(sc4->GetBuffer(idxE, IID_PPV_ARGS(&bbE))) || !bbE) break;
                submitSubFrameBlitAsync(bbE, g_mfg.extraRing[ent.ringSlot][e], D3D12_RESOURCE_STATE_COMMON, needOverlay, true);
                if (g_mfg.pacingDiagEnabled && e == 0 && g_mfg.diagPixPhase == 2) {
                    if (diagCaptureCenterPatch(bbE, 2)) {
                        g_mfg.diagPixHaveG1 = true;
                    }
                }
                bbE->Release();

                if (e == 0 && g0PaceFv > 0 && g_mfg.paceFence && g_mfg.paceFenceG0Evt && g_mfg.pacerHookActive && amdD1 > 0 && qpcMs > 0.0) {
                    // GPU-Anchored Sub-Frame Pacing:
                    // Wait (0% CPU spin, strictly bounded before amdD1!) for G0 to finish on GPU before scheduling G1..G_{N-2}.
                    const int64_t exitMarginTicks = (int64_t)(0.45 * qpcMs);
                    const int64_t exitLimitQpc    = tG0.QuadPart + std::max<int64_t>(0, amdD1 - exitMarginTicks);
                    const int64_t minTailTicks    = (int64_t)((0.85 * (double)ent.extraCnt + 0.55) * qpcMs);
                    const int64_t maxAnchorQpc    = std::max(tG0.QuadPart + subTicks, exitLimitQpc - minTailTicks);
                    const int64_t clampedAnchorLimit = std::min(maxAnchorQpc, exitLimitQpc);
                    const bool g0AlreadyDoneOnEntry = (g_mfg.paceFence->GetCompletedValue() >= g0PaceFv);
                    int64_t g0DoneQpc = 0;
                    bool g0TimedOut = false;
                    if (g0AlreadyDoneOnEntry) {
                        LARGE_INTEGER nq{};
                        QueryPerformanceCounter(&nq);
                        g0DoneQpc = nq.QuadPart;
                    } else {
                        LARGE_INTEGER nq{};
                        QueryPerformanceCounter(&nq);
                        if (nq.QuadPart < clampedAnchorLimit) {
                            ResetEvent(g_mfg.paceFenceG0Evt);
                            if (SUCCEEDED(g_mfg.paceFence->SetEventOnCompletion(g0PaceFv, g_mfg.paceFenceG0Evt))) {
                                if (g_mfg.paceFence->GetCompletedValue() >= g0PaceFv) {
                                    QueryPerformanceCounter(&nq);
                                    g0DoneQpc = nq.QuadPart;
                                } else {
                                    HANDLE hTimer = getThreadHiResTimer();
                                    int64_t remTicks = clampedAnchorLimit - nq.QuadPart;
                                    DWORD wMs = (DWORD)std::clamp((int)std::ceil(double(remTicks) / qpcMs), 1, 16);
                                    if (hTimer && remTicks > 0) {
                                        int64_t wait100ns = (int64_t)((double)remTicks * (10000000.0 / (double)g_mfg.qpcFreq.QuadPart));
                                        if (wait100ns > 1000LL) {
                                            LARGE_INTEGER due{};
                                            due.QuadPart = -wait100ns;
                                            SetWaitableTimer(hTimer, &due, 0, nullptr, nullptr, FALSE);
                                            HANDLE hs[2] = { g_mfg.paceFenceG0Evt, hTimer };
                                            WaitForMultipleObjects(2, hs, FALSE, wMs);
                                        } else {
                                            WaitForSingleObject(g_mfg.paceFenceG0Evt, wMs);
                                        }
                                    } else {
                                        WaitForSingleObject(g_mfg.paceFenceG0Evt, wMs);
                                    }
                                    if (g_mfg.paceFence->GetCompletedValue() >= g0PaceFv) {
                                        QueryPerformanceCounter(&nq);
                                        g0DoneQpc = nq.QuadPart;
                                    }
                                }
                            }
                        }
                        if (g0DoneQpc == 0 && g_mfg.paceFence->GetCompletedValue() >= g0PaceFv) {
                            QueryPerformanceCounter(&nq);
                            g0DoneQpc = nq.QuadPart;
                        }
                        if (g0DoneQpc == 0) g0TimedOut = true;
                    }

                    const double measMs = (g0DoneQpc > g0SigQpc)
                        ? (double(g0DoneQpc - g0SigQpc) / qpcMs)
                        : (std::max(subDtMs, double(clampedAnchorLimit - g0SigQpc) / qpcMs) + 0.5);
                    if (measMs >= 0.0 && measMs < 40.0) {
                        float prev = g_mfg.emaG0GpuLagMs.load(std::memory_order_relaxed);
                        float alpha = (prev <= 0.01f) ? 1.0f : ((measMs > prev) ? 0.30f : 0.20f);
                        g_mfg.emaG0GpuLagMs.store(prev * (1.0f - alpha) + (float)measMs * alpha, std::memory_order_relaxed);
                    }

                    const double g1BaseMs = (double)g_mfg.emaG1GpuLagMs.load(std::memory_order_relaxed);
                    const double refLagMs = (mult >= 4 && g1BaseMs > 0.05) ? std::clamp(g1BaseMs, 0.35, 1.20) : 0.80;
                    if (!g0TimedOut && !g0AlreadyDoneOnEntry && g0DoneQpc > 0 && measMs > refLagMs + 0.50 && g0DoneQpc < exitLimitQpc) {
                        // G0 finished late on GPU: anchor G1..G_{N-2} evenly across [G0_gpu_done, R_n_gpu_est]
                        // while strictly staying <= exitLimitQpc so R_n is NEVER delayed!
                        const int64_t rGpuEstQpc = tG0.QuadPart + amdD1 + (int64_t)(refLagMs * qpcMs);
                        const int64_t remGpuTicks = std::max<int64_t>(0, rGpuEstQpc - g0DoneQpc);
                        const int64_t idealStep = remGpuTicks / (int64_t)(ent.extraCnt + 1);
                        const int64_t leadBias  = (int64_t)(std::min(0.45, refLagMs * 0.45) * qpcMs);
                        const int64_t maxStep   = std::max<int64_t>(0, (exitLimitQpc - g0DoneQpc + leadBias) / (int64_t)ent.extraCnt);
                        effAnchorQpc  = g0DoneQpc;
                        leadBiasTicks = leadBias;
                        effSubTicks   = std::min(std::min(idealStep, subTicks), maxStep);
                        effSubDtMs    = (double)effSubTicks / qpcMs;
                    } else if (g0TimedOut) {
                        // Equal remaining spacing fallback across [clampedAnchorLimit, exitLimitQpc] on timeout
                        const int64_t remAvail = std::max<int64_t>(0, exitLimitQpc - clampedAnchorLimit);
                        effAnchorQpc  = clampedAnchorLimit;
                        leadBiasTicks = 0;
                        effSubTicks   = std::min(subTicks, remAvail / (int64_t)std::max(1, ent.extraCnt));
                        effSubDtMs    = (double)effSubTicks / qpcMs;
                    }
                    int64_t tgtQpc = effAnchorQpc + (int64_t)(e + 1) * effSubTicks - leadBiasTicks;
                    if (tgtQpc > exitLimitQpc) tgtQpc = exitLimitQpc;
                    hybridWaitUntil(tgtQpc, std::max(effSubDtMs, subDtMs));
                } else if (e == 1 && g1PaceFv > 0 && g_mfg.paceFenceG1Evt) {
                    int64_t doneQpc = 0;
                    int64_t tgtQpc = effAnchorQpc + (int64_t)(e + 1) * effSubTicks - leadBiasTicks;
                    hybridWaitUntil(tgtQpc, std::max(effSubDtMs, subDtMs),
                        g_mfg.paceFence, g1PaceFv, g_mfg.paceFenceG1Evt, &doneQpc);
                    if (doneQpc > g1SigQpc && qpcMs > 0.0) {
                        double measMs = double(doneQpc - g1SigQpc) / qpcMs;
                        if (measMs >= 0.0 && measMs < 20.0) {
                            float prev = g_mfg.emaG1GpuLagMs.load(std::memory_order_relaxed);
                            float alpha = (prev <= 0.01f) ? 1.0f : 0.20f;
                            g_mfg.emaG1GpuLagMs.store(prev * (1.0f - alpha) + (float)measMs * alpha, std::memory_order_relaxed);
                        }
                    }
                } else {
                    int64_t tgtQpc = effAnchorQpc + (int64_t)(e + 1) * effSubTicks - leadBiasTicks;
                    hybridWaitUntil(tgtQpc, std::max(effSubDtMs, subDtMs));
                }
                if (!canContinue()) break;

                if (al2Ext) markAmdAntiLag2Ext(al2Ext, true); // INTERPOLATED (0x0C) ONLY — AMD handles single REAL (0x04) on R_n!
                if (g_mfg.pacingDiagEnabled) diagRecordPresent(sc, 2 + e, mult);
                if (e == 0 && ent.extraCnt >= 2 && g_mfg.paceFence && g_mfg.paceFenceG1Evt) {
                    g1PaceFv = ++g_mfg.paceFenceSeq;
                    g_mfg.presentQueue->Signal(g_mfg.paceFence, g1PaceFv);
                    LARGE_INTEGER sq{};
                    QueryPerformanceCounter(&sq);
                    g1SigQpc = sq.QuadPart;
                }
                QueryPerformanceCounter(&c0);
                hr = presentSubFrame(subFlags);
                QueryPerformanceCounter(&c1);
                double callMs = 1000.0 * double(c1.QuadPart - c0.QuadPart) / double(g_mfg.qpcFreq.QuadPart);
                if (e + 1 == ent.extraCnt) {
                    g_mfg.lastGenLastPresentQpc = c0.QuadPart;
                    origLMs = callMs;
                } else if (callMs > origMidMaxMs) {
                    origMidMaxMs = callMs;
                }
            }

            // ZERO sleep in CASE 2: AMD sleeps the remaining 1*subTicks cleanly outside the R_n lock!
            g_mfg.haveRealTarget = false;

            if (doDiag && g_mfg.log) {
                double remMs = (qpcMs > 0.0) ? ((double)amdD1 / qpcMs) : 0.0;
                double baseMs = (qpcMs > 0.0) ? ((double)amdBase / qpcMs) : 0.0;
                double dtR2G0Ms = (prevR > 0 && qpcMs > 0.0) ? (double(enterQpc.QuadPart - prevR) / qpcMs) : dtSincePrevRealMs;
                g_mfg.log("[RDNA-MLFG] MFG-DIAG GEN %dx: fifo=%zu bb0=%u dtR2G0=%.2fms base=%.2fms rem=%.2fms subDt=%.2fms callMs=(%.2f,%.2f,%.2f)\n",
                    mult, fifoLeft, idx0, dtR2G0Ms, baseMs, remMs, subDtMs, call0Ms, origMidMaxMs, origLMs);
            }

            uint64_t burst = g_mfg.totalMfgBursts.fetch_add(1, std::memory_order_relaxed) + 1;
            if (burst == 1 || burst == 10 || (burst % 300) == 0) {
                if (g_mfg.log) {
                    g_mfg.log("[RDNA-MLFG] MFG LIVE %dx: burst#%llu | realPresents=%llu | Base=%.1f FPS -> Out=%.1f FPS (subDt=%.2f ms, mlfgGpu=%.2f ms, gpu=%.0f%%, VRAM=%u/%u MB)\n",
                        mult, (unsigned long long)burst, (unsigned long long)g_mfg.totalRealPresents.load(),
                        g_mfg.liveBaseFps.load(), g_mfg.liveOutFps.load(), subDtMs,
                        g_mfg.tele.gpuTs.liveMlfgGpuMs.load(std::memory_order_relaxed),
                        g_mfg.liveGpuUtilPct.load(),
                        g_mfg.tele.liveVramUsedMB.load(std::memory_order_relaxed),
                        g_mfg.tele.liveVramBudgetMB.load(std::memory_order_relaxed));
                }
            }

            return hr;
        }
        if (bb0) bb0->Release();
    }

    // CASE 2 (edi = 1): Real Frame R_n arriving after AMD's *outDelay1 sleep (ZERO Presenter sleep here!).
    g_mfg.haveRealTarget = false;

    // Draw overlay if open (Home menu / F8 badge / toast) — non-blocking!
    if ((needOverlay || g_mfg.pacingDiagEnabled) && g_mfg.presentQueue && sc4) {
        if (g_mfg.pacingDiagEnabled) diagMaybeFlushPixDiff();
        UINT idx = sc4->GetCurrentBackBufferIndex();
        ID3D12Resource* bb = nullptr;
        if (SUCCEEDED(sc4->GetBuffer(idx, IID_PPV_ARGS(&bb))) && bb && ensurePresentCmd(bb)) {
            if (needOverlay) {
                submitSubFrameBlitAsync(bb, nullptr, D3D12_RESOURCE_STATE_COMMON, true, fgActive);
            }
            if (g_mfg.pacingDiagEnabled && fgActive) {
                if (!ent.isGenerated) {
                    g_mfg.diagPixCounter++;
                    if (g_mfg.diagPixPhase == 2) {
                        if (diagCaptureCenterPatch(bb, 3)) {
                            g_mfg.diagPixPhase = 3;
                        } else {
                            g_mfg.diagPixPhase = 0;
                        }
                    } else if (g_mfg.diagPixPhase == 0 && g_mfg.diagPixCounter >= g_mfg.diagPixNextBurst) {
                        g_mfg.diagPixNextBurst = g_mfg.diagPixCounter + 120ULL;
                        if (diagCaptureCenterPatch(bb, 0)) {
                            g_mfg.diagPixPhase = 1;
                            g_mfg.diagPixHaveG1 = false;
                            g_mfg.diagPixMult = ent.mult;
                        }
                    }
                } else if (g_mfg.diagPixPhase == 1) {
                    // 2X generated frame arrives in CASE 2
                    if (diagCaptureCenterPatch(bb, 1)) {
                        g_mfg.diagPixPhase = 2;
                        g_mfg.diagPixHaveG1 = false;
                        g_mfg.diagPixMult = ent.mult;
                    }
                }
            }
            bb->Release();
        } else if (bb) {
            bb->Release();
        }
    }

    if (g_mfg.pacingDiagEnabled && fgActive) {
        diagRecordPresent(sc, ent.isGenerated ? 1 : 0, ent.mult);
    }
    if (fgActive && ent.mult <= 2 && sc != g_mfg.al2NegCachedSc) {
        resolveAmdAntiLag2Ext(sc);
    }

    LARGE_INTEGER r0{}, r1{};
    QueryPerformanceCounter(&r0);
    if (!ent.isGenerated) {
        g_mfg.lastRealFramePresentQpc.store(r0.QuadPart, std::memory_order_release);
    }
    const bool isFseReal = g_mfg.realScIsFullscreen.load(std::memory_order_acquire);
    const bool canTearReal = g_mfg.realScCanTear.load(std::memory_order_acquire);
    const bool fgVsyncBypass = fgActive && (g_mfg.multiplier.load(std::memory_order_relaxed) >= 2) && (!isFseReal || canTearReal);
    const bool wantTearFree = g_mfg.tearFreeMailbox.load(std::memory_order_acquire) ||
                              (syncInterval > 0) ||
                              g_mfg.gameRequestedVsync.load(std::memory_order_acquire);
    const UINT useSi = (fgVsyncBypass && syncInterval > 0) ? 0 : syncInterval;
    UINT useFlags = wantTearFree ? (flags & ~DXGI_PRESENT_ALLOW_TEARING) : flags;
    bool addedTearing = false;
    if (!wantTearFree && fgVsyncBypass && useSi == 0 && !(useFlags & DXGI_PRESENT_ALLOW_TEARING) &&
        g_mfg.realScCanTear.load(std::memory_order_acquire) &&
        !g_mfg.realScIsFullscreen.load(std::memory_order_acquire) &&
        !g_mfg.tearingOverrideBlocked.load(std::memory_order_acquire))
    {
        useFlags |= DXGI_PRESENT_ALLOW_TEARING;
        addedTearing = true;
    }
    HRESULT hr = callOrig(useSi, useFlags);
    if (hr == DXGI_ERROR_INVALID_CALL && addedTearing) {
        g_mfg.tearingOverrideBlocked.store(true, std::memory_order_release);
        useFlags = flags;
        hr = callOrig(useSi, useFlags);
    }
    QueryPerformanceCounter(&r1);
    if (doDiag && g_mfg.log) {
        double rMs = 1000.0 * double(r1.QuadPart - r0.QuadPart) / double(g_mfg.qpcFreq.QuadPart);
        double gapLastToRealMs = (!ent.isGenerated && ent.mult >= 3 && g_mfg.lastGenLastPresentQpc > 0 && g_mfg.qpcFreq.QuadPart > 0)
            ? (1000.0 * double(r0.QuadPart - g_mfg.lastGenLastPresentQpc) / double(g_mfg.qpcFreq.QuadPart)) : 0.0;
        g_mfg.log("[RDNA-MLFG] MFG-DIAG REAL: isGen=%d mult=%d fifo=%zu si=%u fl=0x%X dtPrev=%.2fms gapG2R=%.2fms callMs=%.2fms\n",
            ent.isGenerated ? 1 : 0, ent.mult, fifoLeft, useSi, useFlags, dtSincePrevRealMs, gapLastToRealMs, rMs);
    }
    return hr;
}

static HRESULT STDMETHODCALLTYPE hook_RealPresent(IDXGISwapChain* sc, UINT syncInterval, UINT flags) {
    return handleRealPresent(sc, syncInterval, flags, nullptr);
}

static HRESULT STDMETHODCALLTYPE hook_RealPresent1(IDXGISwapChain1* sc, UINT syncInterval, UINT flags, const DXGI_PRESENT_PARAMETERS* params) {
    return handleRealPresent(sc, syncInterval, flags, params);
}

static HRESULT STDMETHODCALLTYPE hook_RealResizeBuffers(
    IDXGISwapChain* sc, UINT bufCount, UINT w, UINT h, DXGI_FORMAT fmt, UINT flags)
{
    if (sc != (IDXGISwapChain*)g_mfg.realSC) {
        return g_mfg.origResizeBuffers(sc, bufCount, w, h, fmt, flags);
    }
    UINT adjBufCount = (bufCount > 0 && bufCount < MIN_REAL_SWAPCHAIN_BUFFERS) ? MIN_REAL_SWAPCHAIN_BUFFERS : bufCount;
    g_mfg.scResizing.store(true, std::memory_order_seq_cst);
    waitForActivePresentsZero(500);
    HRESULT hr = S_OK;
    {
        std::lock_guard<std::mutex> lk(g_mfg.mtx);
        releasePresentGpuResources();
        if (g_mfg.log) g_mfg.log("[RDNA-MLFG] MFG: ResizeBuffers(%u->%u, %ux%u, fmt=%d)\n", bufCount, adjBufCount, w, h, (int)fmt);
        hr = g_mfg.origResizeBuffers(sc, adjBufCount, w, h, fmt, flags);
        if (FAILED(hr) && adjBufCount > 8u && bufCount < 8u) {
            if (g_mfg.log) g_mfg.log("[RDNA-MLFG] MFG: ResizeBuffers(%u) failed hr=0x%08lX -> retrying with 8 buffers\n", adjBufCount, hr);
            hr = g_mfg.origResizeBuffers(sc, 8u, w, h, fmt, flags);
        }
        if (FAILED(hr) && adjBufCount != bufCount) {
            if (g_mfg.log) g_mfg.log("[RDNA-MLFG] MFG: ResizeBuffers fallback -> retrying original bufCount=%u\n", bufCount);
            hr = g_mfg.origResizeBuffers(sc, bufCount, w, h, fmt, flags);
        }
        if (SUCCEEDED(hr) && g_mfg.realSC) {
            DXGI_SWAP_CHAIN_DESC1 sd1{};
            BOOL isFs = FALSE;
            g_mfg.realSC->GetFullscreenState(&isFs, nullptr);
            g_mfg.realScIsFullscreen.store(isFs != FALSE, std::memory_order_release);
            if (SUCCEEDED(g_mfg.realSC->GetDesc1(&sd1))) {
                g_mfg.realScCanTear.store((sd1.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) != 0, std::memory_order_release);
                g_mfg.actualRealBufCount.store(sd1.BufferCount > 0 ? sd1.BufferCount : MIN_REAL_SWAPCHAIN_BUFFERS, std::memory_order_release);
                g_mfg.tele.onSwapChainInfo(sd1.Width, sd1.Height, sd1.Format, sd1.BufferCount, sd1.Flags,
                    g_mfg.cachedMonitorHz.load(std::memory_order_relaxed), isFs != FALSE);
            }
            g_mfg.tearingOverrideBlocked.store(false, std::memory_order_release);
        }
    }
    g_mfg.scResizing.store(false, std::memory_order_seq_cst);
    return hr;
}

static HRESULT STDMETHODCALLTYPE hook_RealResizeBuffers1(
    IDXGISwapChain3* sc, UINT bufCount, UINT w, UINT h, DXGI_FORMAT fmt, UINT flags,
    const UINT* nodeMask, IUnknown* const* presentQueues)
{
    if ((IDXGISwapChain*)sc != (IDXGISwapChain*)g_mfg.realSC) {
        return g_mfg.origResizeBuffers1(sc, bufCount, w, h, fmt, flags, nodeMask, presentQueues);
    }
    UINT adjBufCount = bufCount;
    UINT extMasks[16] = {};
    IUnknown* extQueues[16] = {};
    const UINT* passMasks = nodeMask;
    IUnknown* const* passQueues = presentQueues;
    if (bufCount == 0 && nodeMask && presentQueues) {
        // DXGI preserves existing BufferCount when bufCount == 0 and reads that many entries from
        // nodeMask/presentQueues. Because we inflated the real SwapChain to MIN_REAL_SWAPCHAIN_BUFFERS,
        // callers expecting 2-3 buffers may pass a smaller array -> safely broadcast entry [0] to actual count!
        DXGI_SWAP_CHAIN_DESC1 curSd{};
        UINT curCnt = g_mfg.actualRealBufCount.load(std::memory_order_acquire);
        if (SUCCEEDED(sc->GetDesc1(&curSd)) && curSd.BufferCount > 0) curCnt = curSd.BufferCount;
        if (curCnt > 16u) curCnt = 16u;
        for (UINT i = 0; i < curCnt; i++) {
            extMasks[i]  = nodeMask[0];
            extQueues[i] = presentQueues[0];
        }
        passMasks  = extMasks;
        passQueues = extQueues;
    } else if (bufCount > 0 && bufCount < MIN_REAL_SWAPCHAIN_BUFFERS) {
        adjBufCount = MIN_REAL_SWAPCHAIN_BUFFERS;
        if (nodeMask && presentQueues) {
            for (UINT i = 0; i < MIN_REAL_SWAPCHAIN_BUFFERS; i++) {
                extMasks[i]  = nodeMask[i < bufCount ? i : 0];
                extQueues[i] = presentQueues[i < bufCount ? i : 0];
            }
            passMasks  = extMasks;
            passQueues = extQueues;
        }
    }
    g_mfg.scResizing.store(true, std::memory_order_seq_cst);
    waitForActivePresentsZero(500);
    HRESULT hr = S_OK;
    {
        std::lock_guard<std::mutex> lk(g_mfg.mtx);
        releasePresentGpuResources();
        if (g_mfg.log) g_mfg.log("[RDNA-MLFG] MFG: ResizeBuffers1(%u->%u, %ux%u, fmt=%d)\n", bufCount, adjBufCount, w, h, (int)fmt);
        hr = g_mfg.origResizeBuffers1(sc, adjBufCount, w, h, fmt, flags, passMasks, passQueues);
        if (FAILED(hr) && adjBufCount > 8u && bufCount > 0 && bufCount < 8u) {
            if (g_mfg.log) g_mfg.log("[RDNA-MLFG] MFG: ResizeBuffers1(%u) failed hr=0x%08lX -> retrying with 8 buffers\n", adjBufCount, hr);
            hr = g_mfg.origResizeBuffers1(sc, 8u, w, h, fmt, flags, passMasks, passQueues);
        }
        if (FAILED(hr) && adjBufCount != bufCount) {
            if (g_mfg.log) g_mfg.log("[RDNA-MLFG] MFG: ResizeBuffers1 fallback -> retrying original bufCount=%u\n", bufCount);
            hr = g_mfg.origResizeBuffers1(sc, bufCount, w, h, fmt, flags, nodeMask, presentQueues);
        }
        if (SUCCEEDED(hr) && g_mfg.realSC) {
            DXGI_SWAP_CHAIN_DESC1 sd1{};
            BOOL isFs = FALSE;
            g_mfg.realSC->GetFullscreenState(&isFs, nullptr);
            g_mfg.realScIsFullscreen.store(isFs != FALSE, std::memory_order_release);
            if (SUCCEEDED(g_mfg.realSC->GetDesc1(&sd1))) {
                g_mfg.realScCanTear.store((sd1.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) != 0, std::memory_order_release);
                g_mfg.actualRealBufCount.store(sd1.BufferCount > 0 ? sd1.BufferCount : MIN_REAL_SWAPCHAIN_BUFFERS, std::memory_order_release);
                g_mfg.tele.onSwapChainInfo(sd1.Width, sd1.Height, sd1.Format, sd1.BufferCount, sd1.Flags,
                    g_mfg.cachedMonitorHz.load(std::memory_order_relaxed), isFs != FALSE);
            }
            g_mfg.tearingOverrideBlocked.store(false, std::memory_order_release);
        }
    }
    g_mfg.scResizing.store(false, std::memory_order_seq_cst);
    return hr;
}

static HRESULT STDMETHODCALLTYPE hook_RealSetMaxLatency(IDXGISwapChain2* sc, UINT maxLatency) {
    if ((IDXGISwapChain*)sc == (IDXGISwapChain*)g_mfg.realSC) {
        UINT actualCnt = g_mfg.actualRealBufCount.load(std::memory_order_acquire);
        UINT targetLat = (actualCnt > 0 && actualCnt < MIN_REAL_SWAPCHAIN_BUFFERS) ? actualCnt : MIN_REAL_SWAPCHAIN_BUFFERS;
        if (maxLatency < targetLat) maxLatency = targetLat;
    }
    return g_mfg.origSetMaxLatency(sc, maxLatency);
}

static void hookProxySwapChain(IDXGISwapChain4* proxySC) {
    if (!proxySC) return;
    std::lock_guard<std::mutex> lk(g_mfg.mtx);
    g_mfg.proxySC = proxySC;
    g_mfg.lastSeenDispatchSeq.store(g_mfg.dispatchedFrameSeq.load(std::memory_order_acquire), std::memory_order_release);
    void** vt = *(void***)proxySC;
    if (vt && vt != g_mfg.hookedProxyVt && vt != g_mfg.hookedRealVt) {
        DWORD oldP = 0;
        if (VirtualProtect(vt, 24 * sizeof(void*), PAGE_READWRITE, &oldP)) {
            g_mfg.origProxyPresent  = (decltype(g_mfg.origProxyPresent))vt[8];
            g_mfg.origProxyPresent1 = (decltype(g_mfg.origProxyPresent1))vt[22];
            InterlockedExchangePointer(&vt[8],  (void*)hook_ProxyPresent);
            InterlockedExchangePointer(&vt[22], (void*)hook_ProxyPresent1);
            VirtualProtect(vt, 24 * sizeof(void*), oldP, &oldP);
            g_mfg.hookedProxyVt = vt;
            if (g_mfg.log) {
                g_mfg.log("[RDNA-MLFG] MFG: Hooked FFX proxy SwapChain=%p (lock-step FIFO phase active!)\n", proxySC);
            }
        } else if (g_mfg.log) {
            g_mfg.log("[RDNA-MLFG] MFG WARN: VirtualProtect failed on proxy SwapChain vtable=%p (err=%lu)\n", vt, GetLastError());
        }
    }
}

static void hookRealSwapChain(IDXGISwapChain4* realSC, ID3D12CommandQueue* presentQueue, HWND hwnd) {
    if (!realSC) return;
    std::lock_guard<std::mutex> lk(g_mfg.mtx);
    if (g_mfg.realSC == realSC && g_mfg.hookedRealVt != nullptr) return;

    g_mfg.scShuttingDown.store(false, std::memory_order_release);
    g_mfg.scResizing.store(false, std::memory_order_release);
    g_mfg.vrrNextProxyQpc = 0;
    g_mfg.lastGenLastPresentQpc = 0;
    g_mfg.cachedBbValid = false;
    g_mfg.al2NegCachedSc = nullptr;
    g_mfg.al2NegProbeTick = 0;
    g_mfg.realSC = realSC;
    if (g_mfg.presentQueue != presentQueue) {
        if (g_mfg.presentQueue) g_mfg.presentQueue->Release();
        g_mfg.presentQueue = presentQueue;
        if (g_mfg.presentQueue) g_mfg.presentQueue->AddRef();
    }
    if (hwnd) {
        g_mfg.gameHwnd = hwnd;
        OverlayInputBlocker::instance().ensureAttached(hwnd);
    }
    g_mfg.lastMonitorPollTick = GetTickCount64();
    refreshMonitorHz(g_mfg.gameHwnd, true);

    // Ensure DXGI kernel flip queue allows all 4x sub-frame flips without throttling CompositionFence!
    DXGI_SWAP_CHAIN_DESC1 sd1{};
    UINT prevLat = 0, newLat = 0;
    HRESULT hrLat = S_FALSE;
    if (SUCCEEDED(realSC->GetDesc1(&sd1))) {
        BOOL isFs = FALSE;
        realSC->GetFullscreenState(&isFs, nullptr);
        g_mfg.realScCanTear.store((sd1.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING) != 0, std::memory_order_release);
        g_mfg.realScIsFullscreen.store(isFs != FALSE, std::memory_order_release);
        g_mfg.actualRealBufCount.store(sd1.BufferCount > 0 ? sd1.BufferCount : MIN_REAL_SWAPCHAIN_BUFFERS, std::memory_order_release);
        g_mfg.tearingOverrideBlocked.store(false, std::memory_order_release);
        g_mfg.tele.onSwapChainInfo(sd1.Width, sd1.Height, sd1.Format, sd1.BufferCount, sd1.Flags,
            g_mfg.cachedMonitorHz.load(std::memory_order_relaxed), isFs != FALSE);
        if (sd1.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) {
            UINT targetLat = (sd1.BufferCount > 0 && sd1.BufferCount < MIN_REAL_SWAPCHAIN_BUFFERS)
                ? sd1.BufferCount : MIN_REAL_SWAPCHAIN_BUFFERS;
            realSC->GetMaximumFrameLatency(&prevLat);
            hrLat = realSC->SetMaximumFrameLatency(targetLat);
            realSC->GetMaximumFrameLatency(&newLat);
        }
    }
    if (presentQueue) {
        ID3D12Device* qDev = nullptr;
        if (SUCCEEDED(presentQueue->GetDevice(IID_PPV_ARGS(&qDev))) && qDev) {
            g_mfg.tele.bindAdapterFromDevice(qDev);
            qDev->Release();
        }
    }

    void** vt = *(void***)realSC;
    if (vt && vt != g_mfg.hookedRealVt) {
        DWORD oldP = 0;
        if (VirtualProtect(vt, 42 * sizeof(void*), PAGE_READWRITE, &oldP)) {
            g_mfg.origPresent        = (decltype(g_mfg.origPresent))vt[8];
            g_mfg.origResizeBuffers  = (decltype(g_mfg.origResizeBuffers))vt[13];
            g_mfg.origPresent1       = (decltype(g_mfg.origPresent1))vt[22];
            g_mfg.origSetMaxLatency  = (decltype(g_mfg.origSetMaxLatency))vt[31];
            g_mfg.origResizeBuffers1 = (decltype(g_mfg.origResizeBuffers1))vt[39];
            InterlockedExchangePointer(&vt[8],  (void*)hook_RealPresent);
            InterlockedExchangePointer(&vt[13], (void*)hook_RealResizeBuffers);
            InterlockedExchangePointer(&vt[22], (void*)hook_RealPresent1);
            InterlockedExchangePointer(&vt[31], (void*)hook_RealSetMaxLatency);
            InterlockedExchangePointer(&vt[39], (void*)hook_RealResizeBuffers1);
            VirtualProtect(vt, 42 * sizeof(void*), oldP, &oldP);
            g_mfg.hookedRealVt = vt;
            if (g_mfg.log) {
                int qType = -1, qPrio = 0;
                if (presentQueue) {
                    D3D12_COMMAND_QUEUE_DESC qd = presentQueue->GetDesc();
                    qType = (int)qd.Type;
                    qPrio = qd.Priority;
                }
                const int sameGame = (presentQueue && presentQueue == g_mfg.scGameQueue) ? 1 : 0;
                g_mfg.log("[RDNA-MLFG] MFG: Hooked real DXGI SwapChain=%p queue=%p (type=%d prio=%d sameAsGame=%d) hwnd=%p realBufs=%u maxLat=%u->%u (hr=0x%08lX)\n",
                    realSC, presentQueue, qType, qPrio, sameGame, hwnd, sd1.BufferCount, prevLat, newLat, hrLat);
            }
        } else if (g_mfg.log) {
            g_mfg.log("[RDNA-MLFG] MFG WARN: VirtualProtect failed on real SwapChain vtable=%p (err=%lu)\n", vt, GetLastError());
        }
    }
}

static HRESULT STDMETHODCALLTYPE hook_CreateSwapChainForHwnd(
    IDXGIFactory2* fac, IUnknown* pDevice, HWND hWnd,
    const DXGI_SWAP_CHAIN_DESC1* pDesc,
    const DXGI_SWAP_CHAIN_FULLSCREEN_DESC* pFsDesc,
    IDXGIOutput* pRestrict, IDXGISwapChain1** ppSc)
{
    // CRITICAL FOR 4x MFG:
    // AMD's FrameInterpolationSwapChainDX12 already saved the game's BufferCount (3) into m_proxyBufferCount,
    // and bumped realDesc.BufferCount to >= 3 (2x = 2 presents + 1 free buffer).
    // For 4x MFG (3 presents in GEN + 1 in REAL = 4 presents/frame), realSC MUST have >= 6 buffers so
    // AMD's Presenter Thread NEVER stalls on CompositionFence waiting for an unretired flip-discard buffer!
    DXGI_SWAP_CHAIN_DESC1 modDesc{};
    const DXGI_SWAP_CHAIN_DESC1* passDesc = pDesc;
    UINT origBufs = pDesc ? pDesc->BufferCount : 0;
    if (pDesc &&
        (pDesc->SwapEffect == DXGI_SWAP_EFFECT_FLIP_DISCARD ||
         pDesc->SwapEffect == DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL) &&
        pDesc->BufferCount < MIN_REAL_SWAPCHAIN_BUFFERS)
    {
        modDesc = *pDesc;
        modDesc.BufferCount = MIN_REAL_SWAPCHAIN_BUFFERS;
        passDesc = &modDesc;
    }
    if (passDesc && g_mfg.log) {
        g_mfg.log("[RDNA-MLFG] MFG: CreateSwapChainForHwnd %ux%u fmt=%d bufCount=%u->%u swapEffect=%u flags=0x%X\n",
            passDesc->Width, passDesc->Height, (int)passDesc->Format, origBufs, passDesc->BufferCount,
            (unsigned)passDesc->SwapEffect, passDesc->Flags);
    }
    HRESULT hr = g_mfg.origCreateScForHwnd(fac, pDevice, hWnd, passDesc, pFsDesc, pRestrict, ppSc);
    if (FAILED(hr) && passDesc != pDesc && pDesc && modDesc.BufferCount > 8) {
        if (g_mfg.log) {
            g_mfg.log("[RDNA-MLFG] MFG: CreateSwapChainForHwnd with bufCount=%u failed (hr=0x%08lX), retrying with bufCount=8\n",
                modDesc.BufferCount, hr);
        }
        modDesc.BufferCount = 8;
        hr = g_mfg.origCreateScForHwnd(fac, pDevice, hWnd, &modDesc, pFsDesc, pRestrict, ppSc);
    }
    if (FAILED(hr) && passDesc != pDesc && pDesc) {
        if (g_mfg.log) {
            g_mfg.log("[RDNA-MLFG] MFG: CreateSwapChainForHwnd with bufCount=%u failed (hr=0x%08lX), retrying with original bufCount=%u\n",
                modDesc.BufferCount, hr, pDesc->BufferCount);
        }
        hr = g_mfg.origCreateScForHwnd(fac, pDevice, hWnd, pDesc, pFsDesc, pRestrict, ppSc);
    }
    if (SUCCEEDED(hr) && ppSc && *ppSc) {
        IDXGISwapChain4* sc4 = nullptr;
        ID3D12CommandQueue* pq = nullptr;
        if (SUCCEEDED((*ppSc)->QueryInterface(IID_PPV_ARGS(&sc4))) && sc4) {
            if (pDevice) pDevice->QueryInterface(IID_PPV_ARGS(&pq));
            hookRealSwapChain(sc4, pq, hWnd);
            if (pq) pq->Release();
            sc4->Release();
        }
    }
    return hr;
}

static thread_local bool tls_inScCreate = false;

static HRESULT STDMETHODCALLTYPE hook_ScCreateCommandQueue(
    ID3D12Device* dev, const D3D12_COMMAND_QUEUE_DESC* pDesc, REFIID riid, void** ppQueue)
{
    if (tls_inScCreate && g_mfg.highPrioPresentQueue && pDesc &&
        (pDesc->Type == D3D12_COMMAND_LIST_TYPE_DIRECT || pDesc->Type == D3D12_COMMAND_LIST_TYPE_COMPUTE) &&
        pDesc->Priority == D3D12_COMMAND_QUEUE_PRIORITY_NORMAL)
    {
        D3D12_COMMAND_QUEUE_DESC mod = *pDesc;
        mod.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
        HRESULT hr = g_mfg.origCreateCommandQueue(dev, &mod, riid, ppQueue);
        if (SUCCEEDED(hr)) {
            if (g_mfg.log) {
                g_mfg.log("[RDNA-MLFG] MFG: Upgraded AMD SwapChain queue (type=%d) priority NORMAL(0) -> HIGH(100) for GPU preemption!\n",
                    (int)pDesc->Type);
            }
            return hr;
        }
        if (g_mfg.log) {
            g_mfg.log("[RDNA-MLFG] MFG: HIGH priority queue (type=%d) failed (hr=0x%08lX), falling back to NORMAL\n",
                (int)pDesc->Type, hr);
        }
    }
    return g_mfg.origCreateCommandQueue(dev, pDesc, riid, ppQueue);
}

static bool tryHandleSwapChainCreate(
    void* context, void* desc, const void* memCb,
    uint32_t (*origCreateContext)(void*, void*, const void*),
    uint32_t& outRc)
{
    auto* hdr = (FfxSwapChainHeader*)desc;
    for (auto* p = hdr; p != nullptr; p = p->pNext) {
        IDXGIFactory2* fac2 = nullptr;
        IDXGISwapChain4** ppSwapchain = nullptr;
        ID3D12CommandQueue* gameQueue = nullptr;
        bool matched = false;

        if (p->type == DESC_SC_FOR_HWND_DX12) {
            matched = true;
            auto* scd = (FfxCreateSwapChainForHwndDX12*)p;
            ppSwapchain = scd->swapchain;
            gameQueue = scd->gameQueue;
            if (scd->dxgiFactory) scd->dxgiFactory->QueryInterface(IID_PPV_ARGS(&fac2));
        } else if (p->type == DESC_SC_NEW_DX12) {
            matched = true;
            auto* ncd = (FfxCreateSwapChainNewDX12*)p;
            ppSwapchain = ncd->swapchain;
            gameQueue = ncd->gameQueue;
            if (ncd->dxgiFactory) ncd->dxgiFactory->QueryInterface(IID_PPV_ARGS(&fac2));
        } else if (p->type == DESC_SC_WRAP_DX12) {
            // CRITICAL: FSR 4.0.2 WRAP_DX12 (0x00030001, e.g. Cyberpunk 2077) calls oldSc->GetParent(IDXGIFactory2),
            // IMMEDIATELY calls oldSc->Release() (destroying oldSc!), and creates a brand-new real DXGI SwapChain
            // via factory->CreateSwapChainForHwnd()! NEVER dereference oldSc after origCreateContext()!
            matched = true;
            auto* wcd = (FfxCreateSwapChainWrapDX12*)p;
            ppSwapchain = wcd->swapchain;
            gameQueue = wcd->gameQueue;
            IDXGISwapChain4* oldSc = (wcd->swapchain && *wcd->swapchain) ? *wcd->swapchain : nullptr;
            if (oldSc) {
                if (FAILED(oldSc->GetParent(IID_PPV_ARGS(&fac2))) || !fac2) {
                    IDXGIFactory* fac1 = nullptr;
                    if (SUCCEEDED(oldSc->GetParent(IID_PPV_ARGS(&fac1))) && fac1) {
                        fac1->QueryInterface(IID_PPV_ARGS(&fac2));
                        fac1->Release();
                    }
                }
            }
        }

        if (!matched) continue;

        g_mfg.scGameQueue = gameQueue;
        ID3D12Device* scDev = nullptr;
        void** devVt = nullptr;
        DWORD devOldP = 0;
        decltype(g_mfg.origCreateCommandQueue) savedCreateQ = nullptr;
        if (g_mfg.highPrioPresentQueue && gameQueue &&
            SUCCEEDED(gameQueue->GetDevice(IID_PPV_ARGS(&scDev))) && scDev)
        {
            devVt = *(void***)scDev;
            if (devVt && VirtualProtect(&devVt[8], sizeof(void*), PAGE_READWRITE, &devOldP)) {
                savedCreateQ = (decltype(g_mfg.origCreateCommandQueue))devVt[8];
                g_mfg.origCreateCommandQueue = savedCreateQ;
                InterlockedExchangePointer(&devVt[8], (void*)hook_ScCreateCommandQueue);
            } else {
                devVt = nullptr;
            }
        }

        {
            ScopedBoolGuard scCreateGuard(tls_inScCreate);
            if (fac2) {
                // Normalize via QI to match the exact IDXGIFactory2 vtable AMD's createFrameinterpolationSwapchainForHwndDX12 calls
                IDXGIFactory2* fac2qi = nullptr;
                if (SUCCEEDED(fac2->QueryInterface(IID_PPV_ARGS(&fac2qi))) && fac2qi) {
                    fac2->Release();
                    fac2 = fac2qi;
                }
                void** vt = *(void***)fac2;
                DWORD oldP = 0;
                if (VirtualProtect(&vt[15], sizeof(void*), PAGE_READWRITE, &oldP)) {
                    auto saved = (decltype(g_mfg.origCreateScForHwnd))vt[15];
                    g_mfg.origCreateScForHwnd = saved;
                    InterlockedExchangePointer(&vt[15], (void*)hook_CreateSwapChainForHwnd);

                    outRc = origCreateContext(context, desc, memCb);

                    InterlockedExchangePointer(&vt[15], (void*)saved);
                    VirtualProtect(&vt[15], sizeof(void*), oldP, &oldP);
                } else {
                    outRc = origCreateContext(context, desc, memCb);
                }
                fac2->Release();
            } else {
                outRc = origCreateContext(context, desc, memCb);
            }
        }

        if (devVt && savedCreateQ) {
            InterlockedExchangePointer(&devVt[8], (void*)savedCreateQ);
            VirtualProtect(&devVt[8], sizeof(void*), devOldP, &devOldP);
        }
        if (scDev) scDev->Release();

        if (outRc == 0) {
            if (context) g_mfg.scContext = *(void**)context;
            if (ppSwapchain && *ppSwapchain) hookProxySwapChain(*ppSwapchain);
        }
        return true;
    }
    return false;
}

// Apply pending zero-restart RDNA 2 profile OR RDNA 3 neural scale hot-swap right before origDispatch on `cl`!
static void applyPendingHotSwapLocked(EngineState::ContextPsos& cp, ID3D12GraphicsCommandList* cl) {
    auto& hs = cp.hotSwap;
    // Fast 0.0ms scale-only live hot-swap path for RDNA 3 (no PSO recompile or weight staging needed!)
    if (!hs.enabled) {
        if (!cp.scale.ready) {
            g_mfg.hotSwapPending.store(false, std::memory_order_release);
            return;
        }
        const int wantScaleCfg = g_mfg.desiredNeuralScale.load(std::memory_order_acquire);
        int wantScalePct = 100;
        if (wantScaleCfg == 50 && cp.scale.slot50.valid)      wantScalePct = 50;
        else if (wantScaleCfg == 75 && cp.scale.slot75.valid) wantScalePct = 75;
        if (wantScalePct == cp.scale.scalePct) {
            g_mfg.hotSwapPending.store(false, std::memory_order_release);
            return;
        }
        cp.scale.scalePct = wantScalePct;
        cp.scale.active   = (wantScalePct == 75 || wantScalePct == 50);
        g_mfg.activeNeuralScalePct.store(wantScalePct, std::memory_order_release);
        g_mfg.hasAnyNeuralScaleCtx.store(cp.scale.active, std::memory_order_release);
        g_mfg.hotSwapPending.store(false, std::memory_order_release);
        char label[64] = {};
        if (wantScalePct == 75)      snprintf(label, sizeof(label), "RDNA3 BALANCED [FP16-SCALE75]");
        else if (wantScalePct == 50) snprintf(label, sizeof(label), "RDNA3 FAST [FP16-SCALE50]");
        else                         snprintf(label, sizeof(label), "RDNA3 NATIVE [FP16]");
        setTeleBackendPath(label);
        if (g_mfg.log) {
            g_mfg.log("[RDNA-MLFG] LIVE HOT-SWAP -> %s (scale=%d%%, instant 0.0ms)\n", label, wantScalePct);
        }
        return;
    }
    if (!hs.weightsReady || !cp.fgDevice || !cl) return;

    const int wantProfile  = std::clamp(g_mfg.desiredRdna2Profile.load(std::memory_order_acquire), 0, 3);
    const int wantScaleCfg = g_mfg.desiredNeuralScale.load(std::memory_order_acquire);
    const int wantSet      = (wantProfile == 0) ? 0 : ((wantProfile == 1) ? 1 : 2);
    int wantScalePct = 100;
    if (wantProfile == 3) {
        const int autoPct = (cp.scale.dispW >= 3200u) ? 50 : 75;
        const int effPct  = (wantScaleCfg == 50 || wantScaleCfg == 75) ? wantScaleCfg : autoPct;
        if (effPct == 50 && cp.scale.slot50.valid)      wantScalePct = 50;
        else if (effPct == 75 && cp.scale.slot75.valid) wantScalePct = 75;
    }

    if (wantSet == hs.activeShaderSet && wantScalePct == cp.scale.scalePct) {
        g_mfg.hotSwapPending.store(false, std::memory_order_release);
        return;
    }

    const int prevSet = hs.activeShaderSet;
    double compileMs = 0.0;
    bool didWeightCopy = false;

    if (wantSet != hs.activeShaderSet) {
        if (!hs.setReady[wantSet]) {
            if (!g_mfg.cbEnsureR2Pack || !g_mfg.cbLookupR2Shader || !g_mfg.cbEnsureR2Pack(wantSet)) {
                if (g_mfg.log) {
                    g_mfg.log("[RDNA-MLFG] HOT-SWAP WARN: Shader pack for profile=%d (set=%d) not found; keeping current profile.\n",
                        wantProfile, wantSet);
                }
                int curLive = g_mfg.activeRdna2Int8.load(std::memory_order_relaxed);
                g_mfg.desiredRdna2Profile.store(curLive, std::memory_order_release);
                { std::lock_guard<std::mutex> clk(g_mfg.cfgMtx); g_mfg.uiCfg.rdna2Int8 = curLive; }
                g_mfg.hotSwapPending.store(false, std::memory_order_release);
                return;
            }
            LARGE_INTEGER c0{}, c1{};
            QueryPerformanceCounter(&c0);
            int created = 0;
            for (int pid = 0; pid <= 190; ++pid) {
                if (!hs.passMeta[pid].valid || !hs.passMeta[pid].rootSig) continue;
                const uint8_t* bc = nullptr;
                size_t sz = 0;
                if (!g_mfg.cbLookupR2Shader(wantSet, pid, bc, sz) || !bc || sz == 0) continue;
                D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
                d.pRootSignature = hs.passMeta[pid].rootSig;
                d.CS.pShaderBytecode = bc;
                d.CS.BytecodeLength  = sz;
                d.NodeMask = hs.passMeta[pid].nodeMask;
                d.Flags    = hs.passMeta[pid].flags;
                ID3D12PipelineState* p = nullptr;
                HRESULT hr = cp.fgDevice->CreateComputePipelineState(&d, IID_PPV_ARGS(&p));
                if (SUCCEEDED(hr) && p) {
                    hs.setPsos[wantSet][pid] = p;
                    created++;
                } else if (g_mfg.log) {
                    g_mfg.log("[RDNA-MLFG] HOT-SWAP ERROR: PSO pass%d (set=%d) failed hr=0x%08lX\n", pid, wantSet, hr);
                }
            }
            QueryPerformanceCounter(&c1);
            if (g_mfg.qpcFreq.QuadPart > 0) {
                compileMs = 1000.0 * double(c1.QuadPart - c0.QuadPart) / double(g_mfg.qpcFreq.QuadPart);
            }
            if (created < 90) {
                if (g_mfg.log) g_mfg.log("[RDNA-MLFG] HOT-SWAP ERROR: Only compiled %d PSOs for set=%d; aborting swap.\n", created, wantSet);
                for (int pid = 0; pid <= 190; ++pid) {
                    if (hs.setPsos[wantSet][pid]) { hs.setPsos[wantSet][pid]->Release(); hs.setPsos[wantSet][pid] = nullptr; }
                }
                int curLive = g_mfg.activeRdna2Int8.load(std::memory_order_relaxed);
                g_mfg.desiredRdna2Profile.store(curLive, std::memory_order_release);
                g_mfg.hotSwapPending.store(false, std::memory_order_release);
                return;
            }
            hs.setReady[wantSet] = true;
        }

        // If switching into an INT8 set (1=DYN or 2=HYB) whose weights aren't currently resident in initDef, copy 5.44 MB on GPU!
        if ((wantSet == 1 || wantSet == 2) && hs.uploadedInt8Set != wantSet && hs.initDef && hs.initUp && g_mfg.cbQuantizeR2Arena) {
            const bool isStatic = (wantSet == 2);
            ID3D12Resource*& stageBuf = isStatic ? hs.stageHybUp : hs.stageDynUp;
            uint32_t& baseOff   = isStatic ? hs.stageHybBase  : hs.stageDynBase;
            uint32_t& copyBytes = isStatic ? hs.stageHybBytes : hs.stageDynBytes;
            if (!stageBuf) {
                constexpr uint64_t kMaxArenaBytes = 6ULL * 1024ULL * 1024ULL;
                D3D12_HEAP_PROPERTIES uhp{D3D12_HEAP_TYPE_UPLOAD};
                D3D12_RESOURCE_DESC bd{};
                bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
                bd.Width = kMaxArenaBytes; bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1;
                bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
                if (SUCCEEDED(cp.fgDevice->CreateCommittedResource(&uhp, D3D12_HEAP_FLAG_NONE, &bd,
                        D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&stageBuf))) && stageBuf) {
                    uint8_t* dstPtr = nullptr;
                    if (SUCCEEDED(stageBuf->Map(0, nullptr, (void**)&dstPtr)) && dstPtr) {
                        bool ok = g_mfg.cbQuantizeR2Arena(hs.initUp, isStatic, dstPtr, (size_t)kMaxArenaBytes, baseOff, copyBytes);
                        stageBuf->Unmap(0, nullptr);
                        if (!ok || copyBytes == 0 || copyBytes > kMaxArenaBytes) {
                            stageBuf->Release(); stageBuf = nullptr;
                        }
                    } else {
                        stageBuf->Release(); stageBuf = nullptr;
                    }
                }
            }
            if (stageBuf && copyBytes > 0) {
                D3D12_RESOURCE_BARRIER b0{};
                b0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                b0.Transition = {hs.initDef, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                 D3D12_RESOURCE_STATE_COPY_DEST};
                cl->ResourceBarrier(1, &b0);
                cl->CopyBufferRegion(hs.initDef, (UINT64)baseOff, stageBuf, 0ULL, (UINT64)copyBytes);
                D3D12_RESOURCE_BARRIER b1{};
                b1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                b1.Transition = {hs.initDef, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                 D3D12_RESOURCE_STATE_COPY_DEST,
                                 D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
                cl->ResourceBarrier(1, &b1);
                hs.uploadedInt8Set = wantSet;
                didWeightCopy = true;
            }
        }
        if (wantSet == 0 || didWeightCopy || hs.uploadedInt8Set == wantSet) {
            hs.activeShaderSet = wantSet;
        } else if (g_mfg.log) {
            g_mfg.log("[RDNA-MLFG] LIVE HOT-SWAP WARN: INT8 weight staging failed for set=%d -> keeping psoSet=%d to avoid weight mismatch!\n",
                wantSet, prevSet);
        }
    }

    cp.scale.scalePct = wantScalePct;
    cp.scale.active   = (wantScalePct == 75 || wantScalePct == 50);

    g_mfg.hotSwapPsoOverrideActive.store(hs.activeShaderSet != hs.initShaderSet, std::memory_order_release);
    g_mfg.hasAnyNeuralScaleCtx.store(cp.scale.active, std::memory_order_release);
    g_mfg.hotSwapPending.store(false, std::memory_order_release);

    char label[64] = {};
    if (wantProfile == 3 && cp.scale.active) {
        snprintf(label, sizeof(label), "RDNA2 FAST [INT8-SCALE%d]", wantScalePct);
    } else if (hs.activeShaderSet == 2) {
        snprintf(label, sizeof(label), "RDNA2 BALANCED [INT8-HYBRID]");
    } else if (hs.activeShaderSet == 1) {
        snprintf(label, sizeof(label), "RDNA2 QUALITY [INT8-DYN]");
    } else {
        snprintf(label, sizeof(label), "RDNA2 NATIVE [SW-WMMA]");
    }
    setTeleBackendPath(label);
    if (g_mfg.log) {
        g_mfg.log("[RDNA-MLFG] LIVE HOT-SWAP -> %s (psoSet=%d->%d, weightCopy=%d, scale=%d%%, compileMs=%.1f)\n",
            label, prevSet, hs.activeShaderSet, didWeightCopy ? 1 : 0, wantScalePct, compileMs);
    }
}

// Called from ffxDispatch(0x00020003) on Game Thread (sync) or Worker Thread (async)
static uint32_t dispatchFrameGenMfg(
    void* contextPtr, const void* desc,
    uint32_t (*origDispatch)(void*, const void*))
{
    const uint64_t nowDispTick = GetTickCount64();
    const uint64_t prevDispTick = g_mfg.lastFgDispatchTick.exchange(nowDispTick, std::memory_order_acq_rel);
    const bool fgJustResumed = (prevDispTick == 0 || (nowDispTick - prevDispTick) > 500ULL);
    const uint8_t* raw = (const uint8_t*)desc;
    const bool isResetFrame = (raw[268] != 0);
    // Delayed self-heal re-probe: if AUTO-HUDLESS-GUARD tripped during a startup splash/loading screen
    // (where HUDLess was temporarily black), re-probe at 10s / 25s / 45s or on scene reset cut (>=2s cooldown), up to 5 trips!
    maybeTickHudlessSelfHeal(isResetFrame);
    g_mfg.dispatchedFrameSeq.fetch_add(1, std::memory_order_acq_rel);
    ActiveGuard activeDispatchGuard(g_mfg.activeMfgDispatches);

    const int mult = g_mfg.multiplier.load(std::memory_order_acquire);
    auto pushFgPair = [&](int m, int sl, int ex) {
        std::lock_guard<std::mutex> qlk(g_mfg.queueMtx);
        if (fgJustResumed) {
            g_mfg.presentQueueFifo.clear();
        }
        // Strip any stale FG=OFF/warmup {false, 1} entries at the front so extraRing[slot] stays 1:1 locked to realSC->Present()!
        while (!g_mfg.presentQueueFifo.empty() && !g_mfg.presentQueueFifo.front().isGenerated && g_mfg.presentQueueFifo.front().mult <= 1) {
            g_mfg.presentQueueFifo.pop_front();
        }
        // Cap at <= 2 base frames (4 entries, matching AMD FrameInterpolationSwapChain s_maxQueuedFrames=2)
        // while trimming ONLY whole {true, false} pairs so phase can NEVER invert!
        while (g_mfg.presentQueueFifo.size() >= 4) {
            if (g_mfg.presentQueueFifo.front().isGenerated) {
                g_mfg.presentQueueFifo.pop_front();
                if (!g_mfg.presentQueueFifo.empty()) g_mfg.presentQueueFifo.pop_front();
            } else if (g_mfg.presentQueueFifo.size() >= 5) {
                g_mfg.presentQueueFifo.erase(g_mfg.presentQueueFifo.begin() + 1, g_mfg.presentQueueFifo.begin() + 3);
            } else {
                break;
            }
        }
        g_mfg.presentQueueFifo.push_back({true,  m, sl, ex});
        g_mfg.presentQueueFifo.push_back({false, m, -1, 0});
    };

    // Capture HDR transfer function & luminance metadata cleanly once/when changed
    {
        static uint32_t sLastTf = 0xFFFFFFFFu;
        static float sLastMaxL = -1.0f;
        uint32_t tf = *(const uint32_t*)(raw + 272);
        float minL  = *(const float*)(raw + 276);
        float maxL  = *(const float*)(raw + 280);
        g_mfg.lastKnownTransferFunc.store((int)tf, std::memory_order_relaxed);
        if (tf != sLastTf || fabsf(maxL - sLastMaxL) > 1.0f) {
            sLastTf = tf; sLastMaxL = maxL;
            g_mfg.tele.onFgDispatchMeta(tf, minL, maxL);
        }
    }

    auto* cl = *(ID3D12GraphicsCommandList* const*)(raw + 16);
    auto* out0 = *(ID3D12Resource* const*)(raw + 72);

    const bool needNeuralScale  = g_mfg.hasAnyNeuralScaleCtx.load(std::memory_order_acquire);
    const bool needPsoSwap      = g_mfg.hotSwapPsoOverrideActive.load(std::memory_order_acquire);
    const bool hotSwapRequested = g_mfg.hotSwapPending.load(std::memory_order_acquire);
    const bool needHudGuard     = !g_mfg.hudlessGuardChecked &&
                                  g_mfg.hudlessCurrentlyAttached.load(std::memory_order_acquire) &&
                                  !g_mfg.autoDisableHudless.load(std::memory_order_relaxed);
    const bool needNoHudless2x  = (mult <= 2) &&
                                  (!g_mfg.hudlessCurrentlyAttached.load(std::memory_order_acquire) ||
                                   g_mfg.autoDisableHudless.load(std::memory_order_acquire)) &&
                                  !g_mfg.hasPresentCb.load(std::memory_order_acquire);
    const bool needDiag         = g_mfg.pacingDiagEnabled;

    if ((mult <= 2 && !needNeuralScale && !needPsoSwap && !hotSwapRequested && !needHudGuard && !needNoHudless2x && !needDiag) || isResetFrame || !contextPtr || !cl || !out0 ||
        g_mfg.scShuttingDown.load(std::memory_order_seq_cst) ||
        g_mfg.scResizing.load(std::memory_order_seq_cst)) {
        ID3D12Device* tsDev = g_mfg.lastFgDevice.load(std::memory_order_acquire);
        int tsSlot = (!isResetFrame && tsDev && cl && !g_mfg.scShuttingDown.load(std::memory_order_seq_cst) &&
                      !g_mfg.scResizing.load(std::memory_order_seq_cst))
            ? g_mfg.tele.gpuTs.beginMlfg(tsDev, g_mfg.presentQueue, cl) : -1;
        LARGE_INTEGER d0{}, d1{};
        QueryPerformanceCounter(&d0);
        uint32_t rc = origDispatch(contextPtr, desc);
        QueryPerformanceCounter(&d1);
        g_mfg.tele.gpuTs.endMlfg(cl, tsSlot);
        if (g_mfg.qpcFreq.QuadPart > 0) {
            g_mfg.lastDispatchMs.store(1000.0 * double(d1.QuadPart - d0.QuadPart) / double(g_mfg.qpcFreq.QuadPart), std::memory_order_relaxed);
        }
        if (rc == 0) pushFgPair(2, -1, 0);
        return rc;
    }

    void* ctx = *(void**)contextPtr;
    std::lock_guard<std::mutex> dlk(g_mfg.dispatchMtx);

    EngineState::ContextPsos* cp = nullptr;
    ID3D12Device* fgDev = nullptr;
    ID3D12CommandQueue* pqSnap = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mfg.mtx);
        auto it = g_mfg.ctxPsos.find(ctx);
        if (it != g_mfg.ctxPsos.end() && it->second && it->second->hasAny() && it->second->fgDevice &&
            !g_mfg.scShuttingDown.load(std::memory_order_seq_cst) &&
            !g_mfg.scResizing.load(std::memory_order_seq_cst))
        {
            cp = it->second.get();
            fgDev = cp->fgDevice;
            pqSnap = g_mfg.presentQueue;
        }
    }

    // Apply any pending live zero-restart RDNA 2 profile/scale switch BEFORE hooking/recording origDispatch!
    if (cp && hotSwapRequested) {
        applyPendingHotSwapLocked(*cp, cl);
    }

    bool readyHook = false;
    bool clHooked = false;
    int slot = -1;
    int effMult = mult;
    ID3D12Resource* hudRawTarget = nullptr;
    if (cp && fgDev &&
        !g_mfg.scShuttingDown.load(std::memory_order_seq_cst) &&
        !g_mfg.scResizing.load(std::memory_order_seq_cst))
    {
        std::lock_guard<std::mutex> lk(g_mfg.mtx);
        const bool wantMfg = (mult >= 3) && ensureExtraTextures(fgDev, out0, mult - 2);
        const bool wantScale = cp->scale.active;
        const bool wantPsoOv = cp->hotSwap.enabled && (cp->hotSwap.activeShaderSet != cp->hotSwap.initShaderSet);
        const bool wantGuard = !g_mfg.hudlessGuardChecked &&
                               g_mfg.hudlessCurrentlyAttached.load(std::memory_order_acquire) &&
                               !g_mfg.autoDisableHudless.load(std::memory_order_relaxed);
        const bool wantNoHudless2x = (mult <= 2) &&
                                     (!g_mfg.hudlessCurrentlyAttached.load(std::memory_order_acquire) ||
                                      g_mfg.autoDisableHudless.load(std::memory_order_acquire)) &&
                                     !g_mfg.hasPresentCb.load(std::memory_order_acquire);
        if (wantMfg || wantScale || wantPsoOv || wantGuard || wantNoHudless2x || g_mfg.pacingDiagEnabled) {
            effMult = wantMfg ? mult : 2;
            slot = wantMfg ? (int)(g_mfg.writeSlotSeq.fetch_add(1, std::memory_order_relaxed) % RING_SLOTS) : -1;
            if (wantMfg && slot >= 0 && hudFixWanted() && ensureHudRawTextures(fgDev)) {
                hudRawTarget = g_mfg.g0RawRing[slot];
            }
            g_mfg.activeDispatchCtx = cp;
            clHooked = ensureClVtableHookedLocked(cl);
            if (wantMfg) ensureDevCopyHookedLocked(fgDev);
            readyHook = true;
        }
    }
    // g_mfg.mtx is released BEFORE origDispatch()!

    if (!readyHook) {
        int tsSlot = (fgDev && cl) ? g_mfg.tele.gpuTs.beginMlfg(fgDev, pqSnap, cl) : -1;
        LARGE_INTEGER d0{}, d1{};
        QueryPerformanceCounter(&d0);
        uint32_t rc = origDispatch(contextPtr, desc);
        QueryPerformanceCounter(&d1);
        g_mfg.tele.gpuTs.endMlfg(cl, tsSlot);
        if (g_mfg.qpcFreq.QuadPart > 0) {
            g_mfg.lastDispatchMs.store(1000.0 * double(d1.QuadPart - d0.QuadPart) / double(g_mfg.qpcFreq.QuadPart), std::memory_order_relaxed);
        }
        if (rc == 0) pushFgPair(2, -1, 0);
        return rc;
    }

    if (slot >= 0 && slot < RING_SLOTS) {
        g_mfg.g0RawFilled[slot].store(false, std::memory_order_release);
    }
    g_mfg.curClPso = nullptr;
    g_mfg.curClPassId = -1;
    g_mfg.curDispatchOut = out0;
    g_mfg.curDispatchMult = effMult;
    g_mfg.curDispatchSlot = slot;
    g_mfg.curHudRaw = hudRawTarget;
    g_mfg.dispatchedExtra = false;
    g_mfg.recentCopyHead = 0;
    memset(g_mfg.recentCopies, 0, sizeof(g_mfg.recentCopies));
    g_mfg.curAmdHeapCount = 0;
    g_mfg.curAmdHeapCpu = 0;
    g_mfg.curAmdHeapGpu = 0;
    g_mfg.curAmdRootSig = nullptr;
    memset(g_mfg.curAmdRootTbl, 0, sizeof(g_mfg.curAmdRootTbl));
    memset(g_mfg.curAmdCbv, 0, sizeof(g_mfg.curAmdCbv));
    if (clHooked) {
        g_mfg.curDispatchTid.store(GetCurrentThreadId(), std::memory_order_release);
        g_mfg.curDispatchCl.store(cl, std::memory_order_release);
    }

    int tsSlot = g_mfg.tele.gpuTs.beginMlfg(fgDev, pqSnap, cl);
    LARGE_INTEGER d0{}, d1{};
    QueryPerformanceCounter(&d0);
    uint32_t rc = origDispatch(contextPtr, desc);
    QueryPerformanceCounter(&d1);
    g_mfg.tele.gpuTs.endMlfg(cl, tsSlot);

    g_mfg.curDispatchCl.store(nullptr, std::memory_order_release);
    g_mfg.curDispatchTid.store(0, std::memory_order_release);
    g_mfg.activeDispatchCtx = nullptr;
    const bool didHudRaw = (rc == 0 && g_mfg.dispatchedExtra && g_mfg.curHudRaw != nullptr && slot >= 0 && slot < RING_SLOTS);
    g_mfg.curHudRaw = nullptr;
    if (didHudRaw) {
        g_mfg.g0RawFilled[slot].store(true, std::memory_order_release);
    }

    if (g_mfg.qpcFreq.QuadPart > 0) {
        g_mfg.lastDispatchMs.store(1000.0 * double(d1.QuadPart - d0.QuadPart) / double(g_mfg.qpcFreq.QuadPart), std::memory_order_relaxed);
    }

    if (rc == 0) {
        if (g_mfg.dispatchedExtra) pushFgPair(effMult, slot, effMult - 2);
        else                       pushFgPair(2, -1, 0);
    }
    return rc;
}

} // namespace mfg
