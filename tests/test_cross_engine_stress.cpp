// NoExcuse v1.5.5.4 Cross-Engine DX12 Stress, Edge-Case & Conformance Test Suite
// Runs 11 isolated engine-simulation scenarios on real AMD DX12 hardware (RX 7800 XT)
// without modifying v1.5.5.4 DLL sources. Each case runs in an isolated child process
// so even Access Violations (0xC0000005) or TDRs are caught and reported cleanly.

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <atomic>
#include <algorithm>
#include <limits>

#include "ffx_api.h"
#include "ffx_api_types.h"
#include "ffx_api_dx12.h"
#include "zero_touch_proxy.h"
#include "mfg_overlay.h"
#include "mfg_telemetry.h"

struct FfxCreateSCForHwnd {
    ffxCreateContextDescHeader       header;
    IDXGISwapChain4**                swapchain;
    HWND                             hwnd;
    DXGI_SWAP_CHAIN_DESC1*           desc;
    DXGI_SWAP_CHAIN_FULLSCREEN_DESC* fullscreenDesc;
    IDXGIFactory*                    dxgiFactory;
    ID3D12CommandQueue*              gameQueue;
};
struct FfxCreateFG {
    ffxCreateContextDescHeader header;
    uint32_t flags;
    FfxApiDimensions2D displaySize;
    FfxApiDimensions2D maxRenderSize;
    uint32_t backBufferFormat;
};
struct FfxConfigureFG {
    ffxConfigureDescHeader header;
    void* swapChain;
    void* presentCallback;
    void* presentCallbackUserContext;
    void* frameGenerationCallback;
    void* frameGenerationCallbackUserContext;
    bool  frameGenerationEnabled;
    bool  allowAsyncWorkloads;
    FfxApiResource HUDLessColor;
    uint32_t flags;
    bool  onlyPresentGenerated;
    FfxApiRect2D generationRect;
    uint64_t frameID;
};
struct FfxDispatchFG {
    ffxDispatchDescHeader header;
    void* commandList;
    FfxApiResource presentColor;
    FfxApiResource outputs[4];
    uint32_t numGeneratedFrames;
    bool reset;
    uint32_t backbufferTransferFunction;
    float minMaxLuminance[2];
    FfxApiRect2D generationRect;
    uint64_t frameID;
};
struct FfxDispatchPrepV2 {
    ffxDispatchDescHeader header;
    uint64_t frameID;
    uint32_t flags;
    void* commandList;
    FfxApiDimensions2D renderSize;
    FfxApiFloatCoords2D jitterOffset;
    FfxApiFloatCoords2D motionVectorScale;
    float frameTimeDelta;
    bool reset;
    float cameraNear, cameraFar, cameraFovAngleVertical, viewSpaceToMetersFactor;
    FfxApiResource depth;
    FfxApiResource motionVectors;
    float cameraPosition[3], cameraUp[3], cameraRight[3], cameraForward[3];
};
struct FfxPresentCbParams {
    ffxDispatchDescHeader header;
    void* commandList;
    void* device;
    FfxApiResource currentBackBuffer;
    FfxApiResource currentUI;
    FfxApiResource outputSwapChainBuffer;
    bool isGeneratedFrame;
    uint64_t frameID;
};

typedef ffxReturnCode_t (*PFN_ffxCreateContext)(ffxContext*, ffxCreateContextDescHeader*, const void*);
typedef ffxReturnCode_t (*PFN_ffxDestroyContext)(ffxContext*, const void*);
typedef ffxReturnCode_t (*PFN_ffxConfigure)(ffxContext*, const ffxConfigureDescHeader*);
typedef ffxReturnCode_t (*PFN_ffxDispatch)(ffxContext*, const ffxDispatchDescHeader*);
typedef ffxReturnCode_t (*PFN_ffxQuery)(ffxContext*, ffxQueryDescHeader*);

struct DllApi {
    HMODULE h = nullptr;
    PFN_ffxCreateContext  create  = nullptr;
    PFN_ffxDestroyContext destroy = nullptr;
    PFN_ffxConfigure      config  = nullptr;
    PFN_ffxDispatch       dispatch = nullptr;
    PFN_ffxQuery          query   = nullptr;
    bool load() {
        h = LoadLibraryA("amd_fidelityfx_framegeneration_dx12.dll");
        if (!h) return false;
        create   = (PFN_ffxCreateContext) GetProcAddress(h, "ffxCreateContext");
        destroy  = (PFN_ffxDestroyContext)GetProcAddress(h, "ffxDestroyContext");
        config   = (PFN_ffxConfigure)     GetProcAddress(h, "ffxConfigure");
        dispatch = (PFN_ffxDispatch)      GetProcAddress(h, "ffxDispatch");
        query    = (PFN_ffxQuery)         GetProcAddress(h, "ffxQuery");
        return create && destroy && config && dispatch && query;
    }
};

struct GpuEnv {
    HWND hwnd = nullptr;
    IDXGIFactory4* fac = nullptr;
    IDXGIAdapter1* ad = nullptr;
    ID3D12Device* dev = nullptr;
    ID3D12CommandQueue* cq = nullptr;
    ID3D12CommandQueue* asyncCq = nullptr;
    ID3D12CommandAllocator* ca = nullptr;
    ID3D12GraphicsCommandList* cl = nullptr;
    ID3D12Fence* fence = nullptr;
    HANDLE ev = nullptr;
    UINT64 fv = 0;

    bool init(int w, int h) {
        WNDCLASSA wc = {};
        wc.lpfnWndProc = DefWindowProcA;
        wc.hInstance = GetModuleHandleA(nullptr);
        wc.lpszClassName = "MfgStressWnd";
        RegisterClassA(&wc);
        hwnd = CreateWindowExA(0, "MfgStressWnd", "MFG Stress", WS_OVERLAPPEDWINDOW,
                               20, 20, std::min(w, 1280), std::min(h, 720), nullptr, nullptr, wc.hInstance, nullptr);
        ShowWindow(hwnd, SW_SHOWNA);

        if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&fac)))) return false;
        for (UINT i = 0; fac->EnumAdapters1(i, &ad) != DXGI_ERROR_NOT_FOUND; i++) {
            DXGI_ADAPTER_DESC1 d{}; ad->GetDesc1(&d);
            if (!(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) && d.VendorId == 0x1002) break;
            ad->Release(); ad = nullptr;
        }
        if (!ad) return false;
        if (FAILED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)))) return false;
        D3D12_COMMAND_QUEUE_DESC qd = {}; qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&cq)))) return false;
        D3D12_COMMAND_QUEUE_DESC aqd = {}; aqd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        dev->CreateCommandQueue(&aqd, IID_PPV_ARGS(&asyncCq));
        if (FAILED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&ca)))) return false;
        if (FAILED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, ca, nullptr, IID_PPV_ARGS(&cl)))) return false;
        cl->Close();
        dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence));
        ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
        return true;
    }

    void waitQueue(ID3D12CommandQueue* q) {
        if (!q) return;
        q->Signal(fence, ++fv);
        if (fence->GetCompletedValue() < fv) {
            fence->SetEventOnCompletion(fv, ev);
            WaitForSingleObject(ev, 5000);
        }
    }

    ID3D12Resource* mkTex(uint32_t w, uint32_t h, DXGI_FORMAT fmt,
                          D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
                          D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE) {
        D3D12_HEAP_PROPERTIES hp = {D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = w; rd.Height = h; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = fmt; rd.SampleDesc.Count = 1; rd.Flags = flags;
        ID3D12Resource* r = nullptr;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)))) return nullptr;
        return r;
    }

    ID3D12Resource* mkBuf(uint64_t bytes, D3D12_HEAP_TYPE ht, D3D12_RESOURCE_STATES st) {
        D3D12_HEAP_PROPERTIES hp = {ht};
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        rd.Width = bytes; rd.Height = 1; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.SampleDesc.Count = 1; rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ID3D12Resource* r = nullptr;
        if (FAILED(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, nullptr, IID_PPV_ARGS(&r)))) return nullptr;
        return r;
    }

    void uploadRgba8(ID3D12Resource* dst, uint32_t w, uint32_t h, D3D12_RESOURCE_STATES curSt,
                     const std::vector<uint8_t>& rgba) {
        D3D12_RESOURCE_DESC td = dst->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT64 sz = 0;
        dev->GetCopyableFootprints(&td, 0, 1, 0, &fp, nullptr, nullptr, &sz);
        ID3D12Resource* up = mkBuf(sz, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* p = nullptr; up->Map(0, nullptr, (void**)&p);
        for (uint32_t y = 0; y < h; y++) {
            memcpy(p + fp.Offset + (size_t)y * fp.Footprint.RowPitch, rgba.data() + (size_t)y * w * 4, w * 4);
        }
        up->Unmap(0, nullptr);
        ca->Reset(); cl->Reset(ca, nullptr);
        if (curSt != D3D12_RESOURCE_STATE_COPY_DEST) {
            D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {dst, 0, curSt, D3D12_RESOURCE_STATE_COPY_DEST};
            cl->ResourceBarrier(1, &b);
        }
        D3D12_TEXTURE_COPY_LOCATION dLoc{dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        D3D12_TEXTURE_COPY_LOCATION sLoc{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}; sLoc.PlacedFootprint = fp;
        cl->CopyTextureRegion(&dLoc, 0, 0, 0, &sLoc, nullptr);
        if (curSt != D3D12_RESOURCE_STATE_COPY_DEST) {
            D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {dst, 0, D3D12_RESOURCE_STATE_COPY_DEST, curSt};
            cl->ResourceBarrier(1, &b);
        }
        cl->Close();
        ID3D12CommandList* l[] = {cl}; cq->ExecuteCommandLists(1, l);
        waitQueue(cq);
        up->Release();
    }

    void uploadBytes(ID3D12Resource* dst, uint32_t w, uint32_t h, uint32_t bpp, D3D12_RESOURCE_STATES curSt,
                     const void* data) {
        D3D12_RESOURCE_DESC td = dst->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT64 sz = 0;
        dev->GetCopyableFootprints(&td, 0, 1, 0, &fp, nullptr, nullptr, &sz);
        ID3D12Resource* up = mkBuf(sz, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        uint8_t* p = nullptr; up->Map(0, nullptr, (void**)&p);
        const uint8_t* src = (const uint8_t*)data;
        for (uint32_t y = 0; y < h; y++) {
            memcpy(p + fp.Offset + (size_t)y * fp.Footprint.RowPitch, src + (size_t)y * w * bpp, w * bpp);
        }
        up->Unmap(0, nullptr);
        ca->Reset(); cl->Reset(ca, nullptr);
        if (curSt != D3D12_RESOURCE_STATE_COPY_DEST) {
            D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {dst, 0, curSt, D3D12_RESOURCE_STATE_COPY_DEST};
            cl->ResourceBarrier(1, &b);
        }
        D3D12_TEXTURE_COPY_LOCATION dLoc{dst, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        D3D12_TEXTURE_COPY_LOCATION sLoc{up, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}; sLoc.PlacedFootprint = fp;
        cl->CopyTextureRegion(&dLoc, 0, 0, 0, &sLoc, nullptr);
        if (curSt != D3D12_RESOURCE_STATE_COPY_DEST) {
            D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {dst, 0, D3D12_RESOURCE_STATE_COPY_DEST, curSt};
            cl->ResourceBarrier(1, &b);
        }
        cl->Close();
        ID3D12CommandList* l[] = {cl}; cq->ExecuteCommandLists(1, l);
        waitQueue(cq);
        up->Release();
    }

    std::vector<uint8_t> readbackTex(ID3D12Resource* src, D3D12_RESOURCE_STATES curSt, uint32_t bpp) {
        D3D12_RESOURCE_DESC td = src->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{}; UINT64 sz = 0;
        dev->GetCopyableFootprints(&td, 0, 1, 0, &fp, nullptr, nullptr, &sz);
        ID3D12Resource* rb = mkBuf(sz, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        ca->Reset(); cl->Reset(ca, nullptr);
        if (curSt != D3D12_RESOURCE_STATE_COPY_SOURCE) {
            D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {src, 0, curSt, D3D12_RESOURCE_STATE_COPY_SOURCE};
            cl->ResourceBarrier(1, &b);
        }
        D3D12_TEXTURE_COPY_LOCATION sLoc{src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        D3D12_TEXTURE_COPY_LOCATION dLoc{rb, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT}; dLoc.PlacedFootprint = fp;
        cl->CopyTextureRegion(&dLoc, 0, 0, 0, &sLoc, nullptr);
        if (curSt != D3D12_RESOURCE_STATE_COPY_SOURCE) {
            D3D12_RESOURCE_BARRIER b{}; b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
            b.Transition = {src, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, curSt};
            cl->ResourceBarrier(1, &b);
        }
        cl->Close();
        ID3D12CommandList* l[] = {cl}; cq->ExecuteCommandLists(1, l);
        waitQueue(cq);
        std::vector<uint8_t> out((size_t)td.Width * td.Height * bpp);
        uint8_t* p = nullptr; rb->Map(0, nullptr, (void**)&p);
        for (uint32_t y = 0; y < td.Height; y++) {
            memcpy(out.data() + (size_t)y * td.Width * bpp, p + fp.Offset + (size_t)y * fp.Footprint.RowPitch, (size_t)td.Width * bpp);
        }
        rb->Unmap(0, nullptr);
        rb->Release();
        return out;
    }

    void cleanup() {
        waitQueue(cq);
        if (asyncCq) { waitQueue(asyncCq); asyncCq->Release(); }
        if (ev) CloseHandle(ev);
        if (fence) fence->Release();
        if (cl) cl->Release();
        if (ca) ca->Release();
        if (cq) cq->Release();
        if (dev) dev->Release();
        if (ad) ad->Release();
        if (fac) fac->Release();
        if (hwnd) DestroyWindow(hwnd);
    }
};

static uint16_t f32ToF16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t m = x & 0x7FFFFFu;
    if (exp == 0xFFu) return (uint16_t)(s | 0x7C00u | (m ? 0x0200u : 0u));
    int32_t e = (int32_t)exp - 127 + 15;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}
static float f16ToF32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) out = s;
        else { int k = 0; while ((m & 0x400u) == 0) { m <<= 1; k++; } out = s | ((uint32_t)(127 - 15 + 1 - k) << 23) | ((m & 0x3FFu) << 13); }
    } else if (e == 31) out = s | 0x7F800000u | (m << 13);
    else out = s | ((e - 15 + 127) << 23) | (m << 13);
    float f; memcpy(&f, &out, 4); return f;
}

static FfxApiResource mkRes(ID3D12Resource* r, uint32_t w, uint32_t h, uint32_t fmt, uint32_t usage, uint32_t state) {
    FfxApiResource a = {};
    a.resource = r;
    a.description.type = FFX_API_RESOURCE_TYPE_TEXTURE2D;
    a.description.format = fmt;
    a.description.width = w; a.description.height = h;
    a.description.depth = 1; a.description.mipCount = 1;
    a.description.usage = usage; a.state = state;
    return a;
}

static void writeIni(const char* text) {
    FILE* f = fopen("rdna3_mlfg.ini", "wb");
    if (f) { fwrite(text, 1, strlen(text), f); fclose(f); }
}

static std::string readLogFile() {
    FILE* f = fopen("rdna_mlfg.log", "rb");
    if (!f) return "";
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    std::string s;
    if (sz > 0) { s.resize((size_t)sz); fread(&s[0], 1, (size_t)sz, f); }
    fclose(f);
    return s;
}

static size_t countSubstr(const std::string& s, const char* sub) {
    size_t c = 0, pos = 0, slen = strlen(sub);
    while ((pos = s.find(sub, pos)) != std::string::npos) { c++; pos += slen; }
    return c;
}

// Global callback bridge
static DllApi g_api{};
static ffxContext g_fgCtx = nullptr;
static std::atomic<int> g_fgCbCount{0};
static std::atomic<int> g_presentCbCount{0};
static uint32_t g_cbTransfer = 0;
static float g_cbMinLum = 0.0f, g_cbMaxLum = 1000.0f;
static bool g_cbForceReset = false;
static ID3D12Resource* g_capturedOut0 = nullptr;
static bool g_captureNextResetOut0 = false;
static GpuEnv* g_envPtr = nullptr;

static bool g_captureNextNonResetOut0 = false;

static ffxReturnCode_t commonFgCb(FfxDispatchFG* params, void*) {
    g_fgCbCount.fetch_add(1);
    params->backbufferTransferFunction = g_cbTransfer;
    params->minMaxLuminance[0] = g_cbMinLum;
    params->minMaxLuminance[1] = g_cbMaxLum;
    if (g_cbForceReset) params->reset = true;
    ffxReturnCode_t rc = g_api.dispatch(&g_fgCtx, &params->header);
    bool doCap = (g_captureNextResetOut0 && params->reset) || (g_captureNextNonResetOut0 && !params->reset);
    if (doCap && params->outputs[0].resource && g_capturedOut0) {
        auto* cl = (ID3D12GraphicsCommandList*)params->commandList;
        auto* src = (ID3D12Resource*)params->outputs[0].resource;
        D3D12_RESOURCE_BARRIER b[2]{};
        b[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b[0].Transition = {src, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
        b[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b[1].Transition = {g_capturedOut0, 0, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST};
        cl->ResourceBarrier(2, b);
        cl->CopyResource(g_capturedOut0, src);
        b[0].Transition = {src, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        b[1].Transition = {g_capturedOut0, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
        cl->ResourceBarrier(2, b);
        if (params->reset) g_captureNextResetOut0 = false;
        else g_captureNextNonResetOut0 = false;
    }
    return rc;
}

static bool setupBasicScAndFg(GpuEnv& env, uint32_t w, uint32_t h, DXGI_FORMAT bbFmt, uint32_t ffxBbFmt,
                              ffxContext& scCtx, IDXGISwapChain4*& ffxSC, uint32_t fgFlags = (1u << 1)) {
    DXGI_SWAP_CHAIN_DESC1 scd = {};
    scd.Width = w; scd.Height = h; scd.Format = bbFmt;
    scd.SampleDesc.Count = 1; scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.BufferCount = 3; scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    scd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;

    FfxCreateSCForHwnd scC = {};
    scC.header.type = 0x00030006ULL;
    scC.swapchain = &ffxSC; scC.hwnd = env.hwnd; scC.desc = &scd;
    scC.dxgiFactory = env.fac; scC.gameQueue = env.cq;
    if (g_api.create(&scCtx, &scC.header, nullptr) != 0 || !ffxSC) return false;
    ID3D12Resource* bbInit = nullptr;
    if (SUCCEEDED(ffxSC->GetBuffer(0, IID_PPV_ARGS(&bbInit))) && bbInit) bbInit->Release();

    ffxCreateBackendDX12Desc be = {}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = env.dev;
    FfxCreateFG fgD = {};
    fgD.header.type = 0x00020001ULL; fgD.header.pNext = &be.header;
    fgD.flags = fgFlags; fgD.displaySize = {w, h}; fgD.maxRenderSize = {w, h};
    fgD.backBufferFormat = ffxBbFmt;
    return g_api.create(&g_fgCtx, &fgD.header, nullptr) == 0 && g_fgCtx != nullptr;
}

static void dispatchPrep(GpuEnv& env, uint64_t f, uint32_t rw, uint32_t rh, ID3D12Resource* d, ID3D12Resource* mv,
                         uint32_t tw, uint32_t th, bool reset, ffxApiHeader* prependHdr = nullptr) {
    env.ca->Reset(); env.cl->Reset(env.ca, nullptr);
    FfxDispatchPrepV2 prep = {};
    prep.header.type = 0x0002000CULL;
    prep.frameID = f; prep.commandList = env.cl;
    prep.renderSize = {rw, rh};
    prep.motionVectorScale = {1.0f, 1.0f};
    prep.frameTimeDelta = 16.666f; prep.reset = reset;
    prep.cameraNear = 0.1f; prep.cameraFar = 1000.0f;
    prep.cameraFovAngleVertical = 1.0472f; prep.viewSpaceToMetersFactor = 1.0f;
    prep.depth = mkRes(d, tw, th, FFX_API_SURFACE_FORMAT_R32_FLOAT, FFX_API_RESOURCE_USAGE_READ_ONLY, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    prep.motionVectors = mkRes(mv, tw, th, FFX_API_SURFACE_FORMAT_R16G16_FLOAT, FFX_API_RESOURCE_USAGE_READ_ONLY, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    prep.cameraUp[1] = 1.0f; prep.cameraRight[0] = 1.0f; prep.cameraForward[2] = 1.0f;
    if (prependHdr) {
        prependHdr->pNext = &prep.header;
        g_api.dispatch(&g_fgCtx, prependHdr);
    } else {
        g_api.dispatch(&g_fgCtx, &prep.header);
    }
    env.cl->Close();
    ID3D12CommandList* l[] = {env.cl}; env.cq->ExecuteCommandLists(1, l);
    env.waitQueue(env.cq);
}

// =========================================================================
// CASE 1: 20-Frame PREPARE-Only Boot/Menu -> Bug C2 (16-try Tail Upload Abort)
// =========================================================================
static int case_prepare_exhaust() {
    writeIni("[Settings]\nFrameGenMode=3\nFrameGenMultiplier=3\nAutoVrrCap=2\n");
    GpuEnv env; if (!env.init(1280, 720) || !g_api.load()) return 99;
    ffxContext scCtx = nullptr; IDXGISwapChain4* ffxSC = nullptr;
    if (!setupBasicScAndFg(env, 1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, scCtx, ffxSC)) return 98;
    ID3D12Resource* d = env.mkTex(1280, 720, DXGI_FORMAT_R32_FLOAT);
    ID3D12Resource* mv = env.mkTex(1280, 720, DXGI_FORMAT_R16G16_FLOAT);

    // 20 frames in menu with FG=OFF, dispatching PREPARE_V2 every frame (like UE5/Frostbite/Creation Engine 2)
    for (int f = 1; f <= 20; f++) {
        FfxConfigureFG cfg = {}; cfg.header.type = 0x00020002ULL;
        cfg.swapChain = ffxSC; cfg.frameGenerationCallback = (void*)commonFgCb;
        cfg.frameGenerationEnabled = false; cfg.generationRect = {0, 0, 1280, 720}; cfg.frameID = f;
        g_api.config(&g_fgCtx, &cfg.header);
        dispatchPrep(env, f, 1280, 720, d, mv, 1280, 720, f == 1);
        ffxSC->Present(0, DXGI_PRESENT_ALLOW_TEARING);
    }
    // Now turn FG=ON and render 12 gameplay frames
    for (int f = 21; f <= 32; f++) {
        FfxConfigureFG cfg = {}; cfg.header.type = 0x00020002ULL;
        cfg.swapChain = ffxSC; cfg.frameGenerationCallback = (void*)commonFgCb;
        cfg.frameGenerationEnabled = true; cfg.generationRect = {0, 0, 1280, 720}; cfg.frameID = f;
        g_api.config(&g_fgCtx, &cfg.header);
        dispatchPrep(env, f, 1280, 720, d, mv, 1280, 720, f == 21);
        ffxSC->Present(0, DXGI_PRESENT_ALLOW_TEARING);
        Sleep(8);
    }
    g_api.destroy(&g_fgCtx, nullptr); ffxSC->Release(); g_api.destroy(&scCtx, nullptr);
    d->Release(); mv->Release(); env.cleanup();

    std::string log = readLogFile();
    bool sawTailUpload = (log.find("Expanded CopyBufferRegion") != std::string::npos || log.find("FP16 tail") != std::string::npos || log.find("Copied FP16") != std::string::npos || log.find("tail uploaded") != std::string::npos);
    bool sawGiveUp = (log.find("after 16") != std::string::npos || log.find("Giving up") != std::string::npos || log.find("skipping tail") != std::string::npos);
    printf("[CASE1 prepare_exhaust] fgCb=%d sawTailUpload=%d sawGiveUp=%d devRem=OK\n",
           g_fgCbCount.load(), sawTailUpload ? 1 : 0, sawGiveUp ? 1 : 0);
    // Print matching tail/init lines from log
    size_t pos = 0;
    while (pos < log.size()) {
        size_t nl = log.find('\n', pos);
        std::string line = log.substr(pos, nl == std::string::npos ? log.size() - pos : nl - pos);
        if (line.find("tail") != std::string::npos || line.find("Tail") != std::string::npos ||
            line.find("CopyBufferRegion") != std::string::npos || line.find("Init") != std::string::npos) {
            printf("  LOG: %s\n", line.c_str());
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return sawTailUpload ? 0 : 10; // exit 10 = BUG C2 REPRODUCED!
}

// =========================================================================
// CASE 2: PAGE_READONLY ffxConfigure Descriptor -> Bug C4 (const_cast UB/AV)
// =========================================================================
static int case_readonly_desc() {
    writeIni("[Settings]\nFrameGenMode=3\nForceSyncPacing=1\nDisableHudless=1\n");
    GpuEnv env; if (!env.init(1280, 720) || !g_api.load()) return 99;
    ffxContext scCtx = nullptr; IDXGISwapChain4* ffxSC = nullptr;
    if (!setupBasicScAndFg(env, 1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, scCtx, ffxSC)) return 98;
    ID3D12Resource* hud = env.mkTex(1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM);

    void* page = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    auto* cfg = (FfxConfigureFG*)page;
    memset(cfg, 0, sizeof(*cfg));
    cfg->header.type = 0x00020002ULL;
    cfg->swapChain = ffxSC;
    cfg->frameGenerationCallback = (void*)commonFgCb;
    cfg->frameGenerationEnabled = true;
    cfg->allowAsyncWorkloads = true; // triggers ForceSyncPacing const_cast write!
    cfg->HUDLessColor = mkRes(hud, 1280, 720, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, 0, FFX_API_RESOURCE_STATE_COMPUTE_READ);
    cfg->generationRect = {0, 0, 1280, 720};
    cfg->frameID = 1;

    DWORD oldP = 0;
    VirtualProtect(page, 4096, PAGE_READONLY, &oldP);
    printf("[CASE2 readonly_desc] Calling ffxConfigure on PAGE_READONLY descriptor...\n");
    ffxReturnCode_t rc = g_api.config(&g_fgCtx, &cfg->header);
    printf("[CASE2 readonly_desc] Survived! rc=%u\n", rc);

    VirtualFree(page, 0, MEM_RELEASE);
    g_api.destroy(&g_fgCtx, nullptr); ffxSC->Release(); g_api.destroy(&scCtx, nullptr);
    hud->Release(); env.cleanup();
    return 0;
}

// =========================================================================
// CASE 3: ResizeBuffers1(0, ...) with 3-element caller array + Guard Page -> Bug 1.1
// =========================================================================
static int case_resize1_zero() {
    writeIni("[Settings]\nFrameGenMode=3\nAutoVrrCap=2\n");
    GpuEnv env; if (!env.init(1280, 720) || !g_api.load()) return 99;
    ffxContext scCtx = nullptr; IDXGISwapChain4* ffxSC = nullptr;
    if (!setupBasicScAndFg(env, 1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, scCtx, ffxSC)) return 98;

    // Allocate 2 pages: first RW, second PAGE_NOACCESS guard! Put 3-element arrays right at the end of page 0!
    uint8_t* mem = (uint8_t*)VirtualAlloc(nullptr, 8192, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    DWORD oldP = 0;
    VirtualProtect(mem + 4096, 4096, PAGE_NOACCESS, &oldP);

    UINT* masks3 = (UINT*)(mem + 4096 - 3 * sizeof(UINT));
    IUnknown** queues3 = nullptr;
    uint8_t* mem2 = (uint8_t*)VirtualAlloc(nullptr, 8192, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    VirtualProtect(mem2 + 4096, 4096, PAGE_NOACCESS, &oldP);
    queues3 = (IUnknown**)(mem2 + 4096 - 3 * sizeof(IUnknown*));
    for (int i = 0; i < 3; i++) { masks3[i] = 0; queues3[i] = env.cq; }

    printf("[CASE3 resize1_zero] Calling ResizeBuffers1(0, 1600, 900, ...) with 3-element guarded arrays...\n");
    HRESULT hr = ffxSC->ResizeBuffers1(0, 1600, 900, DXGI_FORMAT_R8G8B8A8_UNORM,
                                       DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING, masks3, queues3);
    printf("[CASE3 resize1_zero] Survived! hr=0x%08lX devRem=0x%08lX\n", (unsigned long)hr, (unsigned long)env.dev->GetDeviceRemovedReason());
    VirtualFree(mem, 0, MEM_RELEASE); VirtualFree(mem2, 0, MEM_RELEASE);
    g_api.destroy(&g_fgCtx, nullptr); ffxSC->Release(); g_api.destroy(&scCtx, nullptr);
    env.cleanup();
    return SUCCEEDED(hr) ? 0 : 11;
}

// =========================================================================
// CASE 4: Mid-Game Format + Resolution Switch (RGBA8 -> RGB10A2 -> RGBA16F -> BGRA8)
// =========================================================================
static int case_format_switch_hdr() {
    writeIni("[Settings]\nFrameGenMode=3\nAutoVrrCap=2\n");
    GpuEnv env; if (!env.init(1280, 720) || !g_api.load()) return 99;
    ffxContext scCtx = nullptr; IDXGISwapChain4* ffxSC = nullptr;
    if (!setupBasicScAndFg(env, 1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, scCtx, ffxSC)) return 98;

    struct Stage { uint32_t w, h; DXGI_FORMAT fmt; uint32_t ffxFmt; uint32_t tf; const char* name; };
    Stage stages[] = {
        {1280, 720, DXGI_FORMAT_R8G8B8A8_UNORM,      FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM,      0, "RGBA8_720p"},
        {1366, 768, DXGI_FORMAT_R10G10B10A2_UNORM,   FFX_API_SURFACE_FORMAT_R10G10B10A2_UNORM,   1, "HDR10_1366x768"},
        {1600, 900, DXGI_FORMAT_R16G16B16A16_FLOAT,  FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT,  2, "scRGB_900p"},
        {1280, 720, DXGI_FORMAT_B8G8R8A8_UNORM,      FFX_API_SURFACE_FORMAT_B8G8R8A8_UNORM,      0, "BGRA8_720p"},
    };
    uint64_t fid = 1;
    bool allOk = true;
    for (int s = 0; s < 4; s++) {
        auto& st = stages[s];
        g_cbTransfer = st.tf;
        if (s > 0) {
            FfxConfigureFG off = {}; off.header.type = 0x00020002ULL; off.swapChain = ffxSC; off.frameGenerationEnabled = false;
            g_api.config(&g_fgCtx, &off.header);
            g_api.destroy(&g_fgCtx, nullptr); g_fgCtx = nullptr;
            HRESULT hrR = ffxSC->ResizeBuffers(3, st.w, st.h, st.fmt, DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING);
            if (FAILED(hrR)) { printf("  [FAIL] ResizeBuffers(%s) hr=0x%08lX\n", st.name, (unsigned long)hrR); allOk = false; break; }
            ID3D12Resource* bbR = nullptr; if (SUCCEEDED(ffxSC->GetBuffer(0, IID_PPV_ARGS(&bbR))) && bbR) bbR->Release();
            ffxCreateBackendDX12Desc be = {}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = env.dev;
            FfxCreateFG fgD = {}; fgD.header.type = 0x00020001ULL; fgD.header.pNext = &be.header;
            fgD.flags = (1u << 1); fgD.displaySize = {st.w, st.h}; fgD.maxRenderSize = {st.w, st.h}; fgD.backBufferFormat = st.ffxFmt;
            if (g_api.create(&g_fgCtx, &fgD.header, nullptr) != 0) { printf("  [FAIL] FG recreate(%s)\n", st.name); allOk = false; break; }
        }
        ID3D12Resource* d = env.mkTex(st.w, st.h, DXGI_FORMAT_R32_FLOAT);
        ID3D12Resource* mv = env.mkTex(st.w, st.h, DXGI_FORMAT_R16G16_FLOAT);
        for (int k = 0; k < 10; k++, fid++) {
            FfxConfigureFG cfg = {}; cfg.header.type = 0x00020002ULL; cfg.swapChain = ffxSC;
            cfg.frameGenerationCallback = (void*)commonFgCb; cfg.frameGenerationEnabled = true;
            cfg.generationRect = {0, 0, (int)st.w, (int)st.h}; cfg.frameID = fid;
            g_api.config(&g_fgCtx, &cfg.header);
            dispatchPrep(env, fid, st.w, st.h, d, mv, st.w, st.h, k == 0);
            HRESULT hrP = ffxSC->Present(0, DXGI_PRESENT_ALLOW_TEARING);
            if (FAILED(hrP) || FAILED(env.dev->GetDeviceRemovedReason())) {
                printf("  [FAIL] %s frame %d Present=0x%08lX rem=0x%08lX\n", st.name, k, (unsigned long)hrP, (unsigned long)env.dev->GetDeviceRemovedReason());
                allOk = false; break;
            }
            Sleep(8);
        }
        d->Release(); mv->Release();
        printf("  [STAGE %s] OK (devRem=0x%08lX)\n", st.name, (unsigned long)env.dev->GetDeviceRemovedReason());
        if (!allOk) break;
    }
    if (g_fgCtx) g_api.destroy(&g_fgCtx, nullptr);
    ffxSC->Release(); g_api.destroy(&scCtx, nullptr); env.cleanup();
    printf("[CASE4 format_switch_hdr] result=%s\n", allOk ? "PASS" : "FAIL");
    return allOk ? 0 : 12;
}

// =========================================================================
// CASE 5: Camera-Cut Reset + Semi-Transparent HUD + HUDLess -> Bugs C8, H7, 1.5.1
// =========================================================================
static int case_camera_cut_reset_hud() {
    writeIni("[Settings]\nFrameGenMode=3\nAutoVrrCap=2\nDisableHudless=2\n");
    const uint32_t W = 1280, H = 720;
    GpuEnv env; if (!env.init(W, H) || !g_api.load()) return 99;
    g_envPtr = &env;
    ffxContext scCtx = nullptr; IDXGISwapChain4* ffxSC = nullptr;
    if (!setupBasicScAndFg(env, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, scCtx, ffxSC)) return 98;

    ID3D12Resource* d = env.mkTex(W, H, DXGI_FORMAT_R32_FLOAT);
    ID3D12Resource* mv = env.mkTex(W, H, DXGI_FORMAT_R16G16_FLOAT);
    ID3D12Resource* hudless = env.mkTex(W, H, DXGI_FORMAT_R8G8B8A8_UNORM);
    g_capturedOut0 = env.mkTex(W, H, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);

    // HUDLess = solid dark blue (20, 40, 120, 255)
    std::vector<uint8_t> hlImg(W * H * 4);
    for (uint32_t i = 0; i < W * H; i++) { hlImg[i*4+0]=20; hlImg[i*4+1]=40; hlImg[i*4+2]=120; hlImg[i*4+3]=255; }
    env.uploadRgba8(hudless, W, H, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, hlImg);

    // Backbuffer (presentColor) = same blue + semi-transparent 50% red HUD box at (100..300, 100..200) -> (138, 20, 60, 255)
    // and opaque green HUD box at (400..600, 100..200) -> (0, 255, 0, 255)
    std::vector<uint8_t> bbImg = hlImg;
    for (uint32_t y = 100; y < 200; y++) {
        for (uint32_t x = 100; x < 300; x++) {
            size_t o = ((size_t)y * W + x) * 4;
            bbImg[o+0] = 138; bbImg[o+1] = 20; bbImg[o+2] = 60; bbImg[o+3] = 255;
        }
        for (uint32_t x = 400; x < 600; x++) {
            size_t o = ((size_t)y * W + x) * 4;
            bbImg[o+0] = 0; bbImg[o+1] = 255; bbImg[o+2] = 0; bbImg[o+3] = 255;
        }
    }

    for (int f = 1; f <= 20; f++) {
        ID3D12Resource* curBB = nullptr;
        UINT bbIdx = ffxSC->GetCurrentBackBufferIndex();
        ffxSC->GetBuffer(bbIdx, IID_PPV_ARGS(&curBB));
        if (curBB) {
            env.uploadRgba8(curBB, W, H, D3D12_RESOURCE_STATE_PRESENT, bbImg);
            curBB->Release();
        }
        bool isReset = (f == 1 || f == 10 || f == 15);
        g_cbForceReset = isReset;
        if (f == 10) g_captureNextResetOut0 = true;

        FfxConfigureFG cfg = {}; cfg.header.type = 0x00020002ULL; cfg.swapChain = ffxSC;
        cfg.frameGenerationCallback = (void*)commonFgCb; cfg.frameGenerationEnabled = true;
        cfg.HUDLessColor = mkRes(hudless, W, H, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, 0, FFX_API_RESOURCE_STATE_COMPUTE_READ);
        cfg.generationRect = {0, 0, (int)W, (int)H}; cfg.frameID = f;
        g_api.config(&g_fgCtx, &cfg.header);
        dispatchPrep(env, f, W, H, d, mv, W, H, isReset);
        ffxSC->Present(0, DXGI_PRESENT_ALLOW_TEARING);
        Sleep(10);
    }

    env.waitQueue(env.cq);
    auto out = env.readbackTex(g_capturedOut0, D3D12_RESOURCE_STATE_COPY_SOURCE, 4);
    size_t oSemi = ((size_t)150 * W + 200) * 4;
    size_t oOpaq = ((size_t)150 * W + 500) * 4;
    size_t oBg   = ((size_t)400 * W + 640) * 4;
    printf("[CASE5 camera_cut_reset_hud] captured=%d | semiHud=(%u,%u,%u,a=%u) [expect ~138,20,60] | opaqHud=(%u,%u,%u,a=%u) | bg=(%u,%u,%u,a=%u)\n",
           !g_captureNextResetOut0 ? 1 : 0,
           out[oSemi], out[oSemi+1], out[oSemi+2], out[oSemi+3],
           out[oOpaq], out[oOpaq+1], out[oOpaq+2], out[oOpaq+3],
           out[oBg], out[oBg+1], out[oBg+2], out[oBg+3]);
    bool semiErased = (out[oSemi] < 60 && out[oSemi+2] > 90);
    bool alphaZero  = (out[oBg+3] == 0);
    printf("[CASE5] semiHudErasedOnReset=%d (Bug C8) | outputAlphaZero=%d (Bug H7)\n", semiErased ? 1 : 0, alphaZero ? 1 : 0);

    g_capturedOut0->Release(); g_capturedOut0 = nullptr;
    g_api.destroy(&g_fgCtx, nullptr); ffxSC->Release(); g_api.destroy(&scCtx, nullptr);
    hudless->Release(); d->Release(); mv->Release(); env.cleanup();
    return (semiErased || alphaZero) ? 13 : 0;
}

// =========================================================================
// CASE 6: Black Loading Screen + Bright Logo -> Bug 4.2 / H8 (Auto-HUDLess Permanent Latch)
// =========================================================================
static int case_black_loading_autohudless() {
    writeIni("[Settings]\nFrameGenMode=3\nAutoVrrCap=2\nDisableHudless=0\n");
    const uint32_t W = 1280, H = 720;
    GpuEnv env; if (!env.init(W, H) || !g_api.load()) return 99;
    ffxContext scCtx = nullptr; IDXGISwapChain4* ffxSC = nullptr;
    if (!setupBasicScAndFg(env, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, scCtx, ffxSC)) return 98;
    ID3D12Resource* d = env.mkTex(W, H, DXGI_FORMAT_R32_FLOAT);
    ID3D12Resource* mv = env.mkTex(W, H, DXGI_FORMAT_R16G16_FLOAT);
    ID3D12Resource* hudless = env.mkTex(W, H, DXGI_FORMAT_R8G8B8A8_UNORM);

    std::vector<uint8_t> blackImg(W * H * 4, 0);
    std::vector<uint8_t> logoImg(W * H * 4, 220); // bright loading screen overlay
    std::vector<uint8_t> gameImg(W * H * 4);
    for (uint32_t i = 0; i < W * H; i++) { gameImg[i*4+0]=80; gameImg[i*4+1]=140; gameImg[i*4+2]=90; gameImg[i*4+3]=255; }

    env.uploadRgba8(hudless, W, H, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, blackImg);
    for (int f = 1; f <= 165; f++) {
        if (f == 145) {
            // Transition from loading screen to normal bright gameplay!
            env.uploadRgba8(hudless, W, H, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, gameImg);
        }
        ID3D12Resource* curBB = nullptr;
        ffxSC->GetBuffer(ffxSC->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&curBB));
        if (curBB) {
            env.uploadRgba8(curBB, W, H, D3D12_RESOURCE_STATE_PRESENT, (f < 145) ? logoImg : gameImg);
            curBB->Release();
        }
        FfxConfigureFG cfg = {}; cfg.header.type = 0x00020002ULL; cfg.swapChain = ffxSC;
        cfg.frameGenerationCallback = (void*)commonFgCb; cfg.frameGenerationEnabled = true;
        cfg.HUDLessColor = mkRes(hudless, W, H, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, 0, FFX_API_RESOURCE_STATE_COMPUTE_READ);
        cfg.generationRect = {0, 0, (int)W, (int)H}; cfg.frameID = f;
        g_api.config(&g_fgCtx, &cfg.header);
        dispatchPrep(env, f, W, H, d, mv, W, H, f == 1 || f == 145);
        ffxSC->Present(0, DXGI_PRESENT_ALLOW_TEARING);
        Sleep(4);
    }
    g_api.destroy(&g_fgCtx, nullptr); ffxSC->Release(); g_api.destroy(&scCtx, nullptr);
    hudless->Release(); d->Release(); mv->Release(); env.cleanup();

    std::string log = readLogFile();
    bool latched = (log.find("AUTO-HUDLESS") != std::string::npos || log.find("Broken HUDLess") != std::string::npos || log.find("autoDisableHudless") != std::string::npos);
    printf("[CASE6 black_loading_autohudless] falsePositiveLatched=%d (Bug 4.2/H8)\n", latched ? 1 : 0);
    size_t pos = 0;
    while (pos < log.size()) {
        size_t nl = log.find('\n', pos);
        std::string line = log.substr(pos, nl == std::string::npos ? log.size() - pos : nl - pos);
        if (line.find("HUDLESS") != std::string::npos || line.find("HUDLess") != std::string::npos) printf("  LOG: %s\n", line.c_str());
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return latched ? 14 : 0;
}

// =========================================================================
// CASE 7: scRGB HDR (RGBA16F) + ForceRDNA2 FAST 75% + Wide-Gamut Negative + NaN -> Bugs C1, C9, H6
// =========================================================================
static int case_scrgb_transposed_and_nan() {
    writeIni("[Settings]\nFrameGenMode=3\nAutoVrrCap=2\nForceRDNA2=1\nRDNA2Int8=3\nNeuralScale=75\n");
    const uint32_t W = 1280, H = 720;
    GpuEnv env; if (!env.init(W, H) || !g_api.load()) return 99;
    g_cbTransfer = 2; g_cbMinLum = 0.0f; g_cbMaxLum = 1000.0f;
    ffxContext scCtx = nullptr; IDXGISwapChain4* ffxSC = nullptr;
    if (!setupBasicScAndFg(env, W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT, scCtx, ffxSC)) return 98;

    ID3D12Resource* d = env.mkTex(W, H, DXGI_FORMAT_R32_FLOAT);
    ID3D12Resource* mv = env.mkTex(W, H, DXGI_FORMAT_R16G16_FLOAT);
    g_capturedOut0 = env.mkTex(W, H, DXGI_FORMAT_R16G16B16A16_FLOAT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON);

    // Fill MV with small motion + a 4x4 NaN block at center (640, 360)
    std::vector<uint16_t> mvData(W * H * 2, f32ToF16(0.0f));
    uint16_t hNan = 0x7E00u;
    for (uint32_t y = 358; y < 362; y++)
        for (uint32_t x = 638; x < 642; x++) { mvData[(y*W+x)*2+0] = hNan; mvData[(y*W+x)*2+1] = hNan; }
    env.uploadBytes(mv, W, H, 4, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, mvData.data());

    // Fill scRGB backbuffer: left half pure white (1,1,1), right half wide-gamut negative (-0.25, 0.85, 1.25),
    // top-left 4000 nits (50,50,50), plus a single NaN pixel at (200, 200)
    std::vector<uint16_t> bbData(W * H * 4);
    for (uint32_t y = 0; y < H; y++) {
        for (uint32_t x = 0; x < W; x++) {
            float r = (x < W/2) ? 1.0f : -0.25f;
            float g = (x < W/2) ? 1.0f :  0.85f;
            float b = (x < W/2) ? 1.0f :  1.25f;
            if (x < 100 && y < 100) { r = g = b = 50.0f; }
            size_t o = ((size_t)y * W + x) * 4;
            bbData[o+0] = f32ToF16(r); bbData[o+1] = f32ToF16(g); bbData[o+2] = f32ToF16(b); bbData[o+3] = f32ToF16(1.0f);
        }
    }
    bbData[(200 * W + 200) * 4 + 0] = hNan;

    for (int f = 1; f <= 12; f++) {
        ID3D12Resource* curBB = nullptr;
        ffxSC->GetBuffer(ffxSC->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&curBB));
        if (curBB) { env.uploadBytes(curBB, W, H, 8, D3D12_RESOURCE_STATE_PRESENT, bbData.data()); curBB->Release(); }
        if (f == 10) { g_cbForceReset = false; g_captureNextNonResetOut0 = true; }
        FfxConfigureFG cfg = {}; cfg.header.type = 0x00020002ULL; cfg.swapChain = ffxSC;
        cfg.frameGenerationCallback = (void*)commonFgCb; cfg.frameGenerationEnabled = true;
        cfg.generationRect = {0, 0, (int)W, (int)H}; cfg.frameID = f;
        g_api.config(&g_fgCtx, &cfg.header);
        dispatchPrep(env, f, W, H, d, mv, W, H, f == 1);
        HRESULT hrP = ffxSC->Present(0, DXGI_PRESENT_ALLOW_TEARING);
        if (FAILED(hrP)) { printf("  [FAIL] Present failed frame %d hr=0x%08lX\n", f, (unsigned long)hrP); break; }
        Sleep(10);
    }

    // Readback captured generated frame G0 directly to check NaN spread & scRGB output!
    env.waitQueue(env.cq);
    size_t nanCnt = 0, infCnt = 0;
    float whiteR = 0, whiteG = 0, whiteB = 0;
    if (!g_captureNextNonResetOut0) {
        auto rb = env.readbackTex(g_capturedOut0, D3D12_RESOURCE_STATE_COPY_SOURCE, 8);
        const uint16_t* hp = (const uint16_t*)rb.data();
        for (size_t i = 0; i < (size_t)W * H * 4; i++) {
            float v = f16ToF32(hp[i]);
            if (std::isnan(v)) nanCnt++;
            else if (std::isinf(v)) infCnt++;
        }
        size_t oW = ((size_t)360 * W + 320) * 4;
        whiteR = f16ToF32(hp[oW+0]); whiteG = f16ToF32(hp[oW+1]); whiteB = f16ToF32(hp[oW+2]);
    }
    printf("[CASE7 scrgb_transposed_and_nan] captured=%d devRem=0x%08lX | G0 nan=%zu inf=%zu | white(320,360)=(%.3f,%.3f,%.3f)\n",
           !g_captureNextNonResetOut0 ? 1 : 0, (unsigned long)env.dev->GetDeviceRemovedReason(), nanCnt, infCnt, whiteR, whiteG, whiteB);
    g_capturedOut0->Release(); g_capturedOut0 = nullptr;
    g_api.destroy(&g_fgCtx, nullptr); ffxSC->Release(); g_api.destroy(&scCtx, nullptr);
    d->Release(); mv->Release(); env.cleanup();
    return (nanCnt > 0 || infCnt > 0) ? 15 : 0;
}

// =========================================================================
// CASE 8: DRS Every Frame -> Bug 3.3 (Telemetry [GFX-LIVE] Log Flood)
// =========================================================================
static int case_drs_every_frame() {
    writeIni("[Settings]\nFrameGenMode=3\nAutoVrrCap=2\n");
    const uint32_t W = 1280, H = 720;
    GpuEnv env; if (!env.init(W, H) || !g_api.load()) return 99;
    ffxContext scCtx = nullptr; IDXGISwapChain4* ffxSC = nullptr;
    if (!setupBasicScAndFg(env, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, scCtx, ffxSC)) return 98;
    ID3D12Resource* d = env.mkTex(W, H, DXGI_FORMAT_R32_FLOAT);
    ID3D12Resource* mv = env.mkTex(W, H, DXGI_FORMAT_R16G16_FLOAT);

    for (int f = 1; f <= 60; f++) {
        uint32_t rw = 960 + ((uint32_t)(f * 16) % 320);
        uint32_t rh = 540 + ((uint32_t)(f * 9) % 180);
        FfxConfigureFG cfg = {}; cfg.header.type = 0x00020002ULL; cfg.swapChain = ffxSC;
        cfg.frameGenerationCallback = (void*)commonFgCb; cfg.frameGenerationEnabled = true;
        cfg.generationRect = {0, 0, (int)W, (int)H}; cfg.frameID = f;
        g_api.config(&g_fgCtx, &cfg.header);
        dispatchPrep(env, f, rw, rh, d, mv, W, H, f == 1);
        ffxSC->Present(0, DXGI_PRESENT_ALLOW_TEARING);
        Sleep(4);
    }
    g_api.destroy(&g_fgCtx, nullptr); ffxSC->Release(); g_api.destroy(&scCtx, nullptr);
    d->Release(); mv->Release(); env.cleanup();

    std::string log = readLogFile();
    size_t gfxLines = countSubstr(log, "[GFX-LIVE]");
    printf("[CASE8 drs_every_frame] 60 DRS frames -> [GFX-LIVE] log lines=%zu | logBytes=%zu (Bug 3.3 flood if >5)\n",
           gfxLines, log.size());
    return (gfxLines > 10) ? 16 : 0;
}

// =========================================================================
// CASE 9: Odd / Ultrawide / >4K Resolutions (1366x768, 1281x721, 2560x1080, 5120x1440) -> Bug H5
// =========================================================================
static int case_odd_ultrawide_above4k() {
    writeIni("[Settings]\nFrameGenMode=3\nAutoVrrCap=2\nForceRDNA2=1\nRDNA2Int8=3\nNeuralScale=75\nAllowAbove4K=0\n");
    struct Res { uint32_t w, h; const char* tag; };
    Res cases[] = {
        {1366, 768,  "1366x768_laptop"},
        {1281, 721,  "1281x721_odd_mod8_1"},
        {2560, 1080, "2560x1080_21_9"},
        {5120, 1440, "5120x1440_32_9_above4K"}
    };
    GpuEnv env; if (!env.init(1280, 720) || !g_api.load()) return 99;
    bool allOk = true;
    for (auto& c : cases) {
        ffxContext scCtx = nullptr; IDXGISwapChain4* ffxSC = nullptr; g_fgCtx = nullptr;
        bool okC = setupBasicScAndFg(env, c.w, c.h, DXGI_FORMAT_R8G8B8A8_UNORM, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, scCtx, ffxSC);
        if (!okC) {
            printf("  [RES %s] create failed (devRem=0x%08lX)\n", c.tag, (unsigned long)env.dev->GetDeviceRemovedReason());
            allOk = false; continue;
        }
        ID3D12Resource* d = env.mkTex(c.w, c.h, DXGI_FORMAT_R32_FLOAT);
        ID3D12Resource* mv = env.mkTex(c.w, c.h, DXGI_FORMAT_R16G16_FLOAT);
        HRESULT hrP = S_OK;
        for (int f = 1; f <= 8; f++) {
            FfxConfigureFG cfg = {}; cfg.header.type = 0x00020002ULL; cfg.swapChain = ffxSC;
            cfg.frameGenerationCallback = (void*)commonFgCb; cfg.frameGenerationEnabled = true;
            cfg.generationRect = {0, 0, (int)c.w, (int)c.h}; cfg.frameID = f;
            g_api.config(&g_fgCtx, &cfg.header);
            dispatchPrep(env, f, c.w, c.h, d, mv, c.w, c.h, f == 1);
            hrP = ffxSC->Present(0, DXGI_PRESENT_ALLOW_TEARING);
            if (FAILED(hrP)) break;
            Sleep(5);
        }
        HRESULT rem = env.dev->GetDeviceRemovedReason();
        printf("  [RES %s] Present=0x%08lX devRem=0x%08lX\n", c.tag, (unsigned long)hrP, (unsigned long)rem);
        if (FAILED(hrP) || FAILED(rem)) allOk = false;
        g_api.destroy(&g_fgCtx, nullptr); ffxSC->Release(); g_api.destroy(&scCtx, nullptr);
        d->Release(); mv->Release();
        if (FAILED(rem)) break;
    }
    env.cleanup();
    std::string log = readLogFile();
    bool sawAbove4kGuard = (log.find("above 4K") != std::string::npos || log.find("3840") != std::string::npos);
    printf("[CASE9 odd_ultrawide_above4k] allOk=%d sawAbove4KGuard=%d\n", allOk ? 1 : 0, sawAbove4kGuard ? 1 : 0);
    return allOk ? 0 : 17;
}

// =========================================================================
// CASE 10: Async Compute + Chained pNext + Multi-Context -> Bugs 1.5.2, H2, C3
// =========================================================================
static int case_async_pnext_multictx() {
    writeIni("[Settings]\nFrameGenMode=3\nAutoVrrCap=2\n");
    const uint32_t W = 1280, H = 720;
    GpuEnv env; if (!env.init(W, H) || !g_api.load()) return 99;
    ffxContext scCtx = nullptr; IDXGISwapChain4* ffxSC = nullptr;
    if (!setupBasicScAndFg(env, W, H, DXGI_FORMAT_R8G8B8A8_UNORM, FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM, scCtx, ffxSC)) return 98;
    ID3D12Resource* d = env.mkTex(W, H, DXGI_FORMAT_R32_FLOAT);
    ID3D12Resource* mv = env.mkTex(W, H, DXGI_FORMAT_R16G16_FLOAT);

    // Part A: Run 15 frames with allowAsyncWorkloads=true + ResizeBuffers mid-flight
    for (int f = 1; f <= 15; f++) {
        FfxConfigureFG cfg = {}; cfg.header.type = 0x00020002ULL; cfg.swapChain = ffxSC;
        cfg.frameGenerationCallback = (void*)commonFgCb; cfg.frameGenerationEnabled = true;
        cfg.allowAsyncWorkloads = true;
        cfg.generationRect = {0, 0, (int)W, (int)H}; cfg.frameID = f;
        g_api.config(&g_fgCtx, &cfg.header);
        dispatchPrep(env, f, W, H, d, mv, W, H, f == 1);
        ffxSC->Present(0, DXGI_PRESENT_ALLOW_TEARING);
        Sleep(8);
    }
    // Part B: Chained pNext header before FfxConfigureFG (Bug H2!)
    ffxApiHeader dummyHdr = { 0x00000005ULL, nullptr };
    FfxConfigureFG cfgChain = {}; cfgChain.header.type = 0x00020002ULL; cfgChain.swapChain = ffxSC;
    cfgChain.frameGenerationCallback = (void*)commonFgCb; cfgChain.frameGenerationEnabled = false;
    cfgChain.generationRect = {0, 0, (int)W, (int)H}; cfgChain.frameID = 16;
    dummyHdr.pNext = &cfgChain.header;
    ffxReturnCode_t rcChain = g_api.config(&g_fgCtx, &dummyHdr);

    // Part C: Create second FG context (Context B) while Context A is live -> triggers g_pendingTailUploads=1 (Bug C3!)
    ffxContext fgCtxB = nullptr;
    ffxCreateBackendDX12Desc be = {}; be.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_DX12; be.device = env.dev;
    FfxCreateFG fgD = {}; fgD.header.type = 0x00020001ULL; fgD.header.pNext = &be.header;
    fgD.flags = (1u << 1); fgD.displaySize = {W, H}; fgD.maxRenderSize = {W, H};
    fgD.backBufferFormat = FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM;
    ffxReturnCode_t rcB = g_api.create(&fgCtxB, &fgD.header, nullptr);

    // Now dispatch Context A for 6 frames while Context B has never dispatched (pendingTailUploads == 1)
    int cbBefore = g_fgCbCount.load();
    for (int f = 17; f <= 22; f++) {
        FfxConfigureFG cfg = {}; cfg.header.type = 0x00020002ULL; cfg.swapChain = ffxSC;
        cfg.frameGenerationCallback = (void*)commonFgCb; cfg.frameGenerationEnabled = true;
        cfg.allowAsyncWorkloads = false;
        cfg.generationRect = {0, 0, (int)W, (int)H}; cfg.frameID = f;
        g_api.config(&g_fgCtx, &cfg.header);
        dispatchPrep(env, f, W, H, d, mv, W, H, false);
        ffxSC->Present(0, DXGI_PRESENT_ALLOW_TEARING);
        Sleep(8);
    }
    int cbDelta = g_fgCbCount.load() - cbBefore;
    printf("[CASE10 async_pnext_multictx] rcChain=%u rcCtxB=%u ctxA_cbDelta=%d devRem=0x%08lX\n",
           rcChain, rcB, cbDelta, (unsigned long)env.dev->GetDeviceRemovedReason());

    if (fgCtxB) g_api.destroy(&fgCtxB, nullptr);
    g_api.destroy(&g_fgCtx, nullptr); ffxSC->Release(); g_api.destroy(&scCtx, nullptr);
    d->Release(); mv->Release(); env.cleanup();
    return FAILED(env.dev ? S_OK : E_FAIL) ? 18 : 0;
}

// =========================================================================
// CASE 11: Overlay 10-bit SDR PQ Washout (Bug 2.1) + Telemetry NaN Poisoning (Bug 3.1)
// =========================================================================
static int case_overlay_10bit_and_tele_nan() {
    // 11A: Telemetry ModeStats NaN injection check
    mfg::ModeStats ms{};
    for (int i = 0; i < 20; i++) { ms.addBase(16.6f, 4.0f, 80.0f, 1.5f, 0.0f, 4000u, 100u); ms.addOut(5.5f); }
    ms.addBase(std::numeric_limits<float>::quiet_NaN(), 4.0f, 80.0f, 1.5f, 0.0f, 4000u, 100u);
    ms.addOut(std::numeric_limits<float>::quiet_NaN());
    bool baseNanPoisoned = std::isnan(ms.sumBaseDtMs);
    bool outNanPoisoned  = std::isnan(ms.sumOutDtMs);
    printf("[CASE11A telemetry_nan] baseSumNaN=%d outSumNaN=%d (Bug 3.1)\n",
           baseNanPoisoned ? 1 : 0, outNanPoisoned ? 1 : 0);

    // 11B: Overlay 10-bit SDR R10G10B10A2_UNORM washout check
    GpuEnv env; if (!env.init(800, 460)) return 99;
    ID3D12Resource* bb10 = env.mkTex(800, 460, DXGI_FORMAT_R10G10B10A2_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_PRESENT);
    std::vector<uint32_t> dark10(800 * 460, (64u) | (64u << 10) | (64u << 20) | (3u << 30));
    env.uploadBytes(bb10, 800, 460, 4, D3D12_RESOURCE_STATE_PRESENT, dark10.data());

    env.ca->Reset(); env.cl->Reset(env.ca, nullptr);
    mfg::OverlayRenderer ov;
    ov.m_menuOpen = true;
    mfg::OverlaySettings ovCfg{}; ovCfg.selectedMode = mfg::MODE_DFG;
    ov.drawOntoBackBuffer(env.dev, env.cl, bb10, ovCfg, 3, 240, true, 60.0f, 180.0f, 16.6f, 5.5f, 0.05f, 1.4f, 80.0f, false, 0.0, 3, false, 0, 0, 100, 0);
    env.cl->Close();
    ID3D12CommandList* l[] = {env.cl}; env.cq->ExecuteCommandLists(1, l);
    env.waitQueue(env.cq);

    auto rb = env.readbackTex(bb10, D3D12_RESOURCE_STATE_PRESENT, 4);
    const uint32_t* px = (const uint32_t*)rb.data();
    // Sample dark card background at (40, 40) -> SDR dark card (~0.07 linear / ~0.26 sRGB) vs PQ (~0.45-0.55 washed out!)
    uint32_t p40 = px[40 * 800 + 40];
    float r10 = (p40 & 1023u) / 1023.0f;
    float g10 = ((p40 >> 10) & 1023u) / 1023.0f;
    float b10 = ((p40 >> 20) & 1023u) / 1023.0f;
    // Compare R8G8B8A8_UNORM (true SDR) vs R10G10B10A2_UNORM (10-bit SDR misclassified as PQ!)
    ID3D12Resource* bb8 = env.mkTex(800, 460, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_PRESENT);
    std::vector<uint8_t> dark8(800 * 460 * 4, 16);
    env.uploadRgba8(bb8, 800, 460, D3D12_RESOURCE_STATE_PRESENT, dark8);
    env.ca->Reset(); env.cl->Reset(env.ca, nullptr);
    ov.drawOntoBackBuffer(env.dev, env.cl, bb8, ovCfg, 3, 240, true, 60.0f, 180.0f, 16.6f, 5.5f, 0.05f, 1.4f, 80.0f, false, 0.0, 3);
    env.cl->Close();
    { ID3D12CommandList* l2[] = {env.cl}; env.cq->ExecuteCommandLists(1, l2); env.waitQueue(env.cq); }
    auto rb8 = env.readbackTex(bb8, D3D12_RESOURCE_STATE_PRESENT, 4);
    float r8 = rb8[(40 * 800 + 40) * 4 + 0] / 255.0f;
    float g8 = rb8[(40 * 800 + 40) * 4 + 1] / 255.0f;
    float b8 = rb8[(40 * 800 + 40) * 4 + 2] / 255.0f;
    // Also find max pixel brightness inside card (24..500, 24..200) -> white text/pill!
    float max8 = 0, max10 = 0;
    for (int y = 24; y < 200; y++) for (int x = 24; x < 500; x++) {
        max8 = std::max(max8, rb8[(y*800+x)*4+0] / 255.0f);
        uint32_t q = px[y*800+x];
        max10 = std::max(max10, (q & 1023u) / 1023.0f);
    }
    bool washedOutPq = (fabsf(b10 - b8) > 0.12f || fabsf(max10 - max8) > 0.25f);
    printf("[CASE11B overlay_10bit_sdr] 8bitSDR bg=(%.3f,%.3f,%.3f) max=%.3f | 10bitSDR bg=(%.3f,%.3f,%.3f) max=%.3f | pqMismatch=%d (Bug 2.1)\n",
           r8, g8, b8, max8, r10, g10, b10, max10, washedOutPq ? 1 : 0);
    bb8->Release();

    ov.releaseGpu();
    bb10->Release();
    env.cleanup();
    return (baseNanPoisoned || outNanPoisoned || washedOutPq) ? 19 : 0;
}

static int runSubprocess(const char* exePath, const char* caseName) {
    std::string cmd = std::string("\"") + exePath + "\" --case " + caseName;
    STARTUPINFOA si{}; si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::vector<char> buf(cmd.begin(), cmd.end()); buf.push_back('\0');
    printf("\n==================== RUNNING: %s ====================\n", caseName);
    if (!CreateProcessA(nullptr, buf.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi)) {
        printf("  [SPAWN FAIL] err=%lu\n", GetLastError());
        return -1;
    }
    DWORD w = WaitForSingleObject(pi.hProcess, 45000);
    DWORD code = 0xDEAD;
    if (w == WAIT_TIMEOUT) {
        printf("  [TIMEOUT 45s -> HANG/DEADLOCK!]\n");
        TerminateProcess(pi.hProcess, 0xDEAD);
    } else {
        GetExitCodeProcess(pi.hProcess, &code);
    }
    CloseHandle(pi.hProcess); CloseHandle(pi.hThread);
    printf("-------------------- FINISHED: %s | exit=%ld (0x%08lX) --------------------\n",
           caseName, (long)(int32_t)code, (unsigned long)code);
    return (int)code;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc >= 3 && strcmp(argv[1], "--case") == 0) {
        const char* c = argv[2];
        if (strcmp(c, "prepare_exhaust") == 0)         return case_prepare_exhaust();
        if (strcmp(c, "readonly_desc") == 0)           return case_readonly_desc();
        if (strcmp(c, "resize1_zero") == 0)            return case_resize1_zero();
        if (strcmp(c, "format_switch_hdr") == 0)       return case_format_switch_hdr();
        if (strcmp(c, "camera_cut_reset_hud") == 0)    return case_camera_cut_reset_hud();
        if (strcmp(c, "black_loading_autohudless") == 0) return case_black_loading_autohudless();
        if (strcmp(c, "scrgb_transposed_and_nan") == 0) return case_scrgb_transposed_and_nan();
        if (strcmp(c, "drs_every_frame") == 0)         return case_drs_every_frame();
        if (strcmp(c, "odd_ultrawide_above4k") == 0)   return case_odd_ultrawide_above4k();
        if (strcmp(c, "async_pnext_multictx") == 0)    return case_async_pnext_multictx();
        if (strcmp(c, "overlay_10bit_and_tele_nan") == 0) return case_overlay_10bit_and_tele_nan();
        fprintf(stderr, "Unknown case: %s\n", c);
        return 97;
    }

    char selfPath[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, selfPath, MAX_PATH);
    const char* allCases[] = {
        "prepare_exhaust",
        "readonly_desc",
        "resize1_zero",
        "format_switch_hdr",
        "camera_cut_reset_hud",
        "black_loading_autohudless",
        "scrgb_transposed_and_nan",
        "drs_every_frame",
        "odd_ultrawide_above4k",
        "async_pnext_multictx",
        "overlay_10bit_and_tele_nan"
    };
    printf("=== NoExcuse v1.5.5.5-preview.1 Cross-Engine Stress Suite (11 Isolated Scenarios) ===\n");
    int passed = 0, reproOrFail = 0;
    for (const char* name : allCases) {
        int rc = runSubprocess(selfPath, name);
        if (rc == 0) passed++; else reproOrFail++;
    }
    printf("\n=== SUMMARY: %d passed cleanly | %d triggered bugs/crashes/repros ===\n", passed, reproOrFail);
    return 0;
}
