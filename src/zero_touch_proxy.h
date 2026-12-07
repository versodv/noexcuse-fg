// Copyright (c) 2026 versodv. All Rights Reserved.
// Zero-Touch Multi-Proxy (version.dll / dxgi.dll / d3d12.dll) for Monolithic FFX Games
//
// Leaves the game's original AMD-signed amd_fidelityfx_dx12.dll 100% UNTOUCHED on disk
// AND in memory so AMD Adrenalin's FSR 3.1 -> FSR 4 driver Upscaler upgrade (amdxcffx64.dll)
// activates natively, while routing ONLY Frame Generation (0x0002xxxx) & SwapChain (0x0003xxxx)
// to NoExcuse FSR 4.0.2 MLFG + MFG (2x-6x / DFG)!
//
// Also eliminates static imports of version.dll / dxgi.dll / d3d12.dll so one universal DLL
// can safely be deployed as amd_fidelityfx_framegeneration_dx12.dll, version.dll, dxgi.dll,
// or d3d12.dll with zero circular dependencies and automatic *_orig.dll chain-loading!

#pragma once

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdint>
#include <cstring>
#include <cwchar>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <vector>

namespace zero_touch {

enum ProxyKind : int {
    PROXY_NONE    = 0,
    PROXY_VERSION = 1,
    PROXY_DXGI    = 2,
    PROXY_D3D12   = 3,
    PROXY_AUTO    = 4, // Used for shared exports like SetAppCompatStringPointer (dxgi & d3d12)
};

struct FfxHookTable {
    void* fnCreateContext  = nullptr;
    void* fnDestroyContext = nullptr;
    void* fnConfigure      = nullptr;
    void* fnQuery          = nullptr;
    void* fnDispatch       = nullptr;
    void (*onHostDiscovered)(HMODULE hHost, FARPROC (WINAPI* realGetProcAddr)(HMODULE, LPCSTR)) = nullptr;
};

using PfnGetProcAddress = FARPROC (WINAPI*)(HMODULE, LPCSTR);

struct State {
    HMODULE selfMod = nullptr;
    ProxyKind activeKind = PROXY_NONE;
    std::wstring selfDir;
    std::wstring gameRootLower;

    // Chain-loaded or System32 backing DLLs (indexed by ProxyKind 1..3)
    std::atomic<HMODULE> forwardMod[4] = {};
    // Pure System32 DLLs for NoExcuse's own internal DX12/DXGI helpers (never chain/self!)
    std::atomic<HMODULE> sysMod[4] = {};

    std::atomic<HMODULE>  hostFfxMod{nullptr};
    std::atomic<bool>     active{false};
    std::atomic<bool>     selfPinned{false};
    std::atomic<bool>     hostNotified{false};
    std::atomic<bool>     chainedModUsed{false};
    std::atomic<uint32_t> iatModulesPatched{0};
    std::atomic<uint32_t> iatSlotsPatched{0};
    std::atomic<uint32_t> gpaIntercepts{0};

    struct PatchedIatEntry {
        HMODULE mod;
        void**  slot;
        void*   origVal;
        void*   hookVal;
    };

    PfnGetProcAddress realGetProcAddress = nullptr;
    FfxHookTable      hooks{};
    void*             ldrCookie = nullptr;
    std::vector<HMODULE> trackedGameMods;
    std::vector<PatchedIatEntry> patchedSlots;
    std::mutex        mtx;
    std::mutex        hostMtx;
    std::mutex        iatMtx;
};

static State g_zt;

static std::wstring toLowerW(const wchar_t* s, size_t len) {
    std::wstring out;
    out.reserve(len);
    for (size_t i = 0; i < len; ++i) {
        wchar_t c = s[i];
        if (c >= L'A' && c <= L'Z') c = (wchar_t)(c - L'A' + L'a');
        if (c == L'/') c = L'\\';
        out.push_back(c);
    }
    return out;
}

static const wchar_t* proxyDllBaseName(ProxyKind k) {
    switch (k) {
        case PROXY_VERSION: return L"version";
        case PROXY_DXGI:    return L"dxgi";
        case PROXY_D3D12:   return L"d3d12";
        default:            return L"";
    }
}

static ProxyKind detectSelfProxyKind(HMODULE selfMod) {
    wchar_t path[MAX_PATH] = {};
    DWORD len = GetModuleFileNameW(selfMod, path, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return PROXY_NONE;
    size_t start = (size_t)len;
    while (start > 0 && path[start - 1] != L'\\' && path[start - 1] != L'/') --start;
    std::wstring base = toLowerW(path + start, (size_t)len - start);
    if (base == L"version.dll") return PROXY_VERSION;
    if (base == L"dxgi.dll")    return PROXY_DXGI;
    if (base == L"d3d12.dll")   return PROXY_D3D12;
    return PROXY_NONE;
}

static const char* proxyKindName(ProxyKind k) {
    switch (k) {
        case PROXY_VERSION: return "version.dll";
        case PROXY_DXGI:    return "dxgi.dll";
        case PROXY_D3D12:   return "d3d12.dll";
        default:            return "none";
    }
}

static HMODULE loadPureSystemDll(ProxyKind kind) {
    if (kind < PROXY_VERSION || kind > PROXY_D3D12) return nullptr;
    HMODULE h = g_zt.sysMod[kind].load(std::memory_order_acquire);
    if (h) return h;

    wchar_t sysDir[MAX_PATH] = {};
    UINT n = GetSystemDirectoryW(sysDir, MAX_PATH);
    if (n == 0 || n >= MAX_PATH - 24) return nullptr;
    std::wstring path(sysDir, n);
    if (!path.empty() && path.back() != L'\\') path.push_back(L'\\');
    path += proxyDllBaseName(kind);
    path += L".dll";

    HMODULE loaded = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!loaded) loaded = LoadLibraryW(path.c_str());
    if (loaded) {
        HMODULE expected = nullptr;
        if (!g_zt.sysMod[kind].compare_exchange_strong(expected, loaded, std::memory_order_acq_rel)) {
            FreeLibrary(loaded);
            return expected;
        }
    }
    return loaded;
}

// Loads backing DLL for forwarding exports:
// 1. If deployed as <kind>.dll and <selfDir>\<kind>_orig.dll (or <kind>.dll.old) exists -> chain-load it!
// 2. Otherwise load pure C:\Windows\System32\<kind>.dll!
static HMODULE loadForwardBackingDll(ProxyKind kind) {
    if (kind == PROXY_AUTO) {
        kind = (g_zt.activeKind == PROXY_D3D12) ? PROXY_D3D12 : PROXY_DXGI;
    }
    if (kind < PROXY_VERSION || kind > PROXY_D3D12) return nullptr;
    HMODULE h = g_zt.forwardMod[kind].load(std::memory_order_acquire);
    if (h) return h;

    HMODULE loaded = nullptr;
    if (g_zt.activeKind == kind && !g_zt.selfDir.empty()) {
        const wchar_t* bn = proxyDllBaseName(kind);
        std::wstring cands[2] = {
            g_zt.selfDir + bn + L"_orig.dll",
            g_zt.selfDir + bn + L".dll.old"
        };
        for (const auto& c : cands) {
            DWORD attr = GetFileAttributesW(c.c_str());
            if (attr != INVALID_FILE_ATTRIBUTES && !(attr & FILE_ATTRIBUTE_DIRECTORY)) {
                HMODULE ch = LoadLibraryW(c.c_str());
                if (ch && ch != g_zt.selfMod) {
                    loaded = ch;
                    g_zt.chainedModUsed.store(true, std::memory_order_release);
                    break;
                }
            }
        }
    }
    if (!loaded) {
        loaded = loadPureSystemDll(kind);
    }
    if (loaded) {
        HMODULE expected = nullptr;
        if (!g_zt.forwardMod[kind].compare_exchange_strong(expected, loaded, std::memory_order_acq_rel)) {
            if (loaded != g_zt.sysMod[kind].load(std::memory_order_relaxed)) {
                FreeLibrary(loaded);
            }
            return expected;
        }
    }
    return loaded;
}

// Internal zero-circular-dependency helpers replacing static -ld3d12 / -ldxgi calls
static HRESULT dynD3D12SerializeRootSignature(
    const D3D12_ROOT_SIGNATURE_DESC* pRootSignature,
    D3D_ROOT_SIGNATURE_VERSION Version,
    ID3DBlob** ppBlob,
    ID3DBlob** ppErrorBlob)
{
    using Fn = HRESULT (WINAPI*)(const D3D12_ROOT_SIGNATURE_DESC*, D3D_ROOT_SIGNATURE_VERSION, ID3DBlob**, ID3DBlob**);
    static std::atomic<Fn> sFn{nullptr};
    Fn fn = sFn.load(std::memory_order_acquire);
    if (!fn) {
        HMODULE h = loadPureSystemDll(PROXY_D3D12);
        PfnGetProcAddress gpa = g_zt.realGetProcAddress ? g_zt.realGetProcAddress : &::GetProcAddress;
        fn = h ? (Fn)gpa(h, "D3D12SerializeRootSignature") : nullptr;
        if (fn) sFn.store(fn, std::memory_order_release);
    }
    return fn ? fn(pRootSignature, Version, ppBlob, ppErrorBlob) : E_FAIL;
}

static HRESULT dynCreateDXGIFactory1(REFIID riid, void** ppFactory) {
    using Fn = HRESULT (WINAPI*)(REFIID, void**);
    static std::atomic<Fn> sFn{nullptr};
    Fn fn = sFn.load(std::memory_order_acquire);
    if (!fn) {
        HMODULE h = loadPureSystemDll(PROXY_DXGI);
        PfnGetProcAddress gpa = g_zt.realGetProcAddress ? g_zt.realGetProcAddress : &::GetProcAddress;
        fn = h ? (Fn)gpa(h, "CreateDXGIFactory1") : nullptr;
        if (fn) sFn.store(fn, std::memory_order_release);
    }
    return fn ? fn(riid, ppFactory) : E_FAIL;
}

static bool isBasenameAmdFfxMonolithic(const wchar_t* path, size_t len) {
    if (!path || len == 0) return false;
    size_t start = len;
    while (start > 0 && path[start - 1] != L'\\' && path[start - 1] != L'/') --start;
    std::wstring base = toLowerW(path + start, len - start);
    return (base == L"amd_fidelityfx_dx12.dll");
}

static bool isModuleAmdFfxMonolithic(HMODULE hMod) {
    if (!hMod || hMod == g_zt.selfMod) return false;
    HMODULE cached = g_zt.hostFfxMod.load(std::memory_order_acquire);
    if (cached) return (hMod == cached);
    wchar_t buf[MAX_PATH] = {};
    DWORD len = GetModuleFileNameW(hMod, buf, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return false;
    if (isBasenameAmdFfxMonolithic(buf, (size_t)len)) {
        g_zt.hostFfxMod.store(hMod, std::memory_order_release);
        return true;
    }
    return false;
}

static void pinSelfOutsideDllMain() {
    if (g_zt.selfPinned.load(std::memory_order_acquire)) return;
    HMODULE pinned = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                           (LPCWSTR)(const void*)&pinSelfOutsideDllMain, &pinned) && pinned) {
        g_zt.selfPinned.store(true, std::memory_order_release);
    }
}

static void notifyHostIfReady(HMODULE hHost) {
    if (!hHost || hHost == g_zt.selfMod) return;
    pinSelfOutsideDllMain();
    g_zt.hostFfxMod.store(hHost, std::memory_order_release);
    std::lock_guard<std::mutex> hlk(g_zt.hostMtx);
    if (!g_zt.hostNotified.load(std::memory_order_acquire)) {
        if (g_zt.hooks.onHostDiscovered) {
            PfnGetProcAddress gpa = g_zt.realGetProcAddress ? g_zt.realGetProcAddress : &::GetProcAddress;
            g_zt.hooks.onHostDiscovered(hHost, gpa);
        }
        g_zt.hostNotified.store(true, std::memory_order_release);
    }
}

static void* mapFfxExportName(const char* name) {
    if (!name) return nullptr;
    if (strcmp(name, "ffxCreateContext")  == 0) return g_zt.hooks.fnCreateContext;
    if (strcmp(name, "ffxDestroyContext") == 0) return g_zt.hooks.fnDestroyContext;
    if (strcmp(name, "ffxConfigure")      == 0) return g_zt.hooks.fnConfigure;
    if (strcmp(name, "ffxQuery")          == 0) return g_zt.hooks.fnQuery;
    if (strcmp(name, "ffxDispatch")       == 0) return g_zt.hooks.fnDispatch;
    return nullptr;
}

static FARPROC WINAPI hook_GetProcAddress(HMODULE hModule, LPCSTR lpProcName) {
    pinSelfOutsideDllMain();
    PfnGetProcAddress realGpa = g_zt.realGetProcAddress ? g_zt.realGetProcAddress : &::GetProcAddress;
    // Ultra-fast rejection for ordinal lookups & non-ffx symbols (~1 CPU cycle)
    if (!hModule || !lpProcName || ((uintptr_t)lpProcName >> 16) == 0) {
        return realGpa(hModule, lpProcName);
    }
    if (lpProcName[0] == 'f' && lpProcName[1] == 'f' && lpProcName[2] == 'x') {
        void* repl = mapFfxExportName(lpProcName);
        if (repl && isModuleAmdFfxMonolithic(hModule)) {
            notifyHostIfReady(hModule);
            g_zt.gpaIntercepts.fetch_add(1, std::memory_order_relaxed);
            return (FARPROC)repl;
        }
    }
    return realGpa(hModule, lpProcName);
}

static bool writeIatSlot(HMODULE mod, void** slot, void* newVal) {
    if (!slot || *slot == newVal) return false;
    DWORD oldProt = 0;
    if (!VirtualProtect(slot, sizeof(void*), PAGE_READWRITE, &oldProt)) return false;
    void* prevVal = InterlockedExchangePointer(slot, newVal);
    DWORD dummy = 0;
    VirtualProtect(slot, sizeof(void*), oldProt, &dummy);
    {
        std::lock_guard<std::mutex> ilk(g_zt.iatMtx);
        if (g_zt.patchedSlots.size() < 4096) {
            g_zt.patchedSlots.push_back({ mod, slot, prevVal, newVal });
        }
    }
    return true;
}

static bool isKernelLoaderDllName(const char* dllName) {
    if (!dllName) return false;
    return (_stricmp(dllName, "kernel32.dll") == 0 ||
            _stricmp(dllName, "kernelbase.dll") == 0 ||
            _strnicmp(dllName, "api-ms-win-core-libraryloader-", 30) == 0);
}

// Delay-load descriptor (matches Windows ImgDelayDescr)
struct DelayLoadDescrZT {
    DWORD grAttrs;
    DWORD rvaDLLName;
    DWORD rvaHmod;
    DWORD rvaIAT;
    DWORD rvaINT;
    DWORD rvaBoundIAT;
    DWORD rvaUnloadIAT;
    DWORD dwTimeStamp;
};

static bool isSkippedAntiCheatOrOverlay(const wchar_t* path, size_t len) {
    if (!path || len == 0) return false;
    size_t start = len;
    while (start > 0 && path[start - 1] != L'\\' && path[start - 1] != L'/') --start;
    std::wstring base = toLowerW(path + start, len - start);
    static const wchar_t* kSkip[] = {
        L"easyanticheat", L"beservice", L"beclient", L"vgk", L"vgc",
        L"gameguard", L"nprotect", L"xigncode", L"eosovh", L"overlay"
    };
    for (const wchar_t* s : kSkip) {
        if (base.find(s) != std::wstring::npos) return true;
    }
    return false;
}

static bool patchModuleIat(HMODULE mod) {
    if (!mod || mod == g_zt.selfMod) return false;
    if (mod == g_zt.hostFfxMod.load(std::memory_order_acquire)) return false;

    wchar_t modPath[MAX_PATH] = {};
    DWORD modLen = GetModuleFileNameW(mod, modPath, MAX_PATH);
    if (modLen > 0 && modLen < MAX_PATH && isSkippedAntiCheatOrOverlay(modPath, (size_t)modLen)) {
        return false;
    }

    uint8_t* base = (uint8_t*)mod;
    auto* dos = (const IMAGE_DOS_HEADER*)base;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return false;
    if (dos->e_lfanew <= 0 || dos->e_lfanew > 0x100000) return false;
    auto* nt = (const IMAGE_NT_HEADERS64*)(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return false;

    const DWORD imgSize = nt->OptionalHeader.SizeOfImage;
    auto inImage = [&](DWORD rva, size_t sz) -> bool {
        return (rva > 0) && (sz <= imgSize) && (rva <= imgSize - (DWORD)sz);
    };

    bool anyPatched = false;

    // 1. Standard PE Import Table
    const auto& impDir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
    if (impDir.VirtualAddress != 0 && impDir.Size >= sizeof(IMAGE_IMPORT_DESCRIPTOR) && inImage(impDir.VirtualAddress, sizeof(IMAGE_IMPORT_DESCRIPTOR))) {
        auto* desc = (const IMAGE_IMPORT_DESCRIPTOR*)(base + impDir.VirtualAddress);
        for (; inImage((DWORD)((const uint8_t*)desc - base), sizeof(IMAGE_IMPORT_DESCRIPTOR)) && desc->Name != 0; ++desc) {
            if (!inImage(desc->Name, 2)) continue;
            const char* dllName = (const char*)(base + desc->Name);
            const bool isKern = isKernelLoaderDllName(dllName);
            const bool isFfx  = (_stricmp(dllName, "amd_fidelityfx_dx12.dll") == 0);
            if (!isKern && !isFfx) continue;

            if (isFfx) {
                HMODULE hHost = GetModuleHandleW(L"amd_fidelityfx_dx12.dll");
                if (hHost && hHost != g_zt.selfMod) notifyHostIfReady(hHost);
            }

            if (desc->OriginalFirstThunk == 0 || desc->FirstThunk == 0) continue;
            if (!inImage(desc->OriginalFirstThunk, sizeof(IMAGE_THUNK_DATA64)) || !inImage(desc->FirstThunk, sizeof(IMAGE_THUNK_DATA64))) continue;
            auto* origThunk = (const IMAGE_THUNK_DATA64*)(base + desc->OriginalFirstThunk);
            auto* iatThunk  = (IMAGE_THUNK_DATA64*)(base + desc->FirstThunk);

            for (; inImage((DWORD)((const uint8_t*)origThunk - base), sizeof(IMAGE_THUNK_DATA64)) &&
                   inImage((DWORD)((uint8_t*)iatThunk - base), sizeof(IMAGE_THUNK_DATA64)) &&
                   origThunk->u1.AddressOfData != 0;
                   ++origThunk, ++iatThunk)
            {
                if (IMAGE_SNAP_BY_ORDINAL64(origThunk->u1.Ordinal)) continue;
                const ULONGLONG ibnRva64 = origThunk->u1.AddressOfData;
                if (ibnRva64 >= imgSize || !inImage((DWORD)ibnRva64, 4)) continue;
                auto* ibn = (const IMAGE_IMPORT_BY_NAME*)(base + (DWORD)ibnRva64);
                const char* fnName = (const char*)ibn->Name;
                void* target = nullptr;
                if (isKern && strcmp(fnName, "GetProcAddress") == 0) {
                    target = (void*)&hook_GetProcAddress;
                } else if (isFfx) {
                    target = mapFfxExportName(fnName);
                }
                if (target) {
                    if (writeIatSlot(mod, (void**)&iatThunk->u1.Function, target)) {
                        g_zt.iatSlotsPatched.fetch_add(1, std::memory_order_relaxed);
                        anyPatched = true;
                    }
                }
            }
        }
    }

    // 2. Delay-Load PE Import Table (used by some UE5 / Nixxes builds for amd_fidelityfx_dx12.dll)
    const auto& dlyDir = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT];
    if (dlyDir.VirtualAddress != 0 && dlyDir.Size >= sizeof(DelayLoadDescrZT) && inImage(dlyDir.VirtualAddress, sizeof(DelayLoadDescrZT))) {
        auto* d = (const DelayLoadDescrZT*)(base + dlyDir.VirtualAddress);
        for (; inImage((DWORD)((const uint8_t*)d - base), sizeof(DelayLoadDescrZT)) && d->rvaDLLName != 0; ++d) {
            if ((d->grAttrs & 1u) == 0u) continue; // RVA-based delay import (all modern x64 PE)
            if (!inImage(d->rvaDLLName, 2)) continue;
            const char* dllName = (const char*)(base + d->rvaDLLName);
            const bool isKern = isKernelLoaderDllName(dllName);
            const bool isFfx  = (_stricmp(dllName, "amd_fidelityfx_dx12.dll") == 0);
            if (!isKern && !isFfx) continue;

            if (isFfx) {
                HMODULE hHost = GetModuleHandleW(L"amd_fidelityfx_dx12.dll");
                if (hHost && hHost != g_zt.selfMod) notifyHostIfReady(hHost);
            }
            if (!d->rvaINT || !d->rvaIAT) continue;
            if (!inImage(d->rvaINT, sizeof(IMAGE_THUNK_DATA64)) || !inImage(d->rvaIAT, sizeof(IMAGE_THUNK_DATA64))) continue;
            auto* intThunk = (const IMAGE_THUNK_DATA64*)(base + d->rvaINT);
            auto* iatThunk = (IMAGE_THUNK_DATA64*)(base + d->rvaIAT);
            for (; inImage((DWORD)((const uint8_t*)intThunk - base), sizeof(IMAGE_THUNK_DATA64)) &&
                   inImage((DWORD)((uint8_t*)iatThunk - base), sizeof(IMAGE_THUNK_DATA64)) &&
                   intThunk->u1.AddressOfData != 0;
                   ++intThunk, ++iatThunk)
            {
                if (IMAGE_SNAP_BY_ORDINAL64(intThunk->u1.Ordinal)) continue;
                const ULONGLONG ibnRva64 = intThunk->u1.AddressOfData;
                if (ibnRva64 >= imgSize || !inImage((DWORD)ibnRva64, 4)) continue;
                auto* ibn = (const IMAGE_IMPORT_BY_NAME*)(base + (DWORD)ibnRva64);
                const char* fnName = (const char*)ibn->Name;
                void* target = nullptr;
                if (isKern && strcmp(fnName, "GetProcAddress") == 0) {
                    target = (void*)&hook_GetProcAddress;
                } else if (isFfx && g_zt.hostFfxMod.load(std::memory_order_acquire) != nullptr) {
                    // Only overwrite delay-load FFX slot once amd_fidelityfx_dx12.dll is already loaded so
                    // the OS delay-load helper still loads the genuine signed DLL first!
                    target = mapFfxExportName(fnName);
                }
                if (target) {
                    if (writeIatSlot(mod, (void**)&iatThunk->u1.Function, target)) {
                        g_zt.iatSlotsPatched.fetch_add(1, std::memory_order_relaxed);
                        anyPatched = true;
                    }
                }
            }
        }
    }

    if (anyPatched) {
        g_zt.iatModulesPatched.fetch_add(1, std::memory_order_relaxed);
    }
    return anyPatched;
}

static bool isPathUnderGameRoot(const wchar_t* fullPath, size_t len) {
    if (!fullPath || len == 0 || g_zt.gameRootLower.empty()) return false;
    std::wstring low = toLowerW(fullPath, len);
    if (low.size() < g_zt.gameRootLower.size()) return false;
    return (low.compare(0, g_zt.gameRootLower.size(), g_zt.gameRootLower) == 0);
}

// Re-scans main .exe + all tracked game-root modules once amd_fidelityfx_dx12.dll loads
// (handles Denuvo / SteamStub unpacked IATs AND delay-load amd_fidelityfx_dx12.dll slots!)
static void rescanGameModulesForFfx() {
    HMODULE hExe = GetModuleHandleW(nullptr);
    if (hExe) patchModuleIat(hExe);
    std::lock_guard<std::mutex> lk(g_zt.mtx);
    for (HMODULE m : g_zt.trackedGameMods) {
        if (m && m != g_zt.selfMod && m != g_zt.hostFfxMod.load(std::memory_order_acquire)) {
            patchModuleIat(m);
        }
    }
}

struct UNICODE_STRING_ZT {
    USHORT Length;
    USHORT MaximumLength;
    PWSTR  Buffer;
};
struct LDR_DLL_LOADED_NOTIFICATION_DATA_ZT {
    ULONG                    Flags;
    const UNICODE_STRING_ZT* FullDllName;
    const UNICODE_STRING_ZT* BaseDllName;
    PVOID                    DllBase;
    ULONG                    SizeOfImage;
};
struct LDR_DLL_UNLOADED_NOTIFICATION_DATA_ZT {
    ULONG                    Flags;
    const UNICODE_STRING_ZT* FullDllName;
    const UNICODE_STRING_ZT* BaseDllName;
    PVOID                    DllBase;
    ULONG                    SizeOfImage;
};
union LDR_DLL_NOTIFICATION_DATA_ZT {
    LDR_DLL_LOADED_NOTIFICATION_DATA_ZT   Loaded;
    LDR_DLL_UNLOADED_NOTIFICATION_DATA_ZT Unloaded;
};
using PLDR_DLL_NOTIFICATION_FUNCTION_ZT = VOID (CALLBACK*)(ULONG, const LDR_DLL_NOTIFICATION_DATA_ZT*, PVOID);
using PfnLdrRegisterDllNotification   = LONG (NTAPI*)(ULONG, PLDR_DLL_NOTIFICATION_FUNCTION_ZT, PVOID, PVOID*);
using PfnLdrUnregisterDllNotification = LONG (NTAPI*)(PVOID);

static VOID CALLBACK onLdrDllNotification(ULONG reason, const LDR_DLL_NOTIFICATION_DATA_ZT* data, PVOID /*ctx*/) {
    if (!data) return;
    if (reason == 2 /*LDR_DLL_NOTIFICATION_REASON_UNLOADED*/) {
        HMODULE mod = (HMODULE)data->Unloaded.DllBase;
        if (!mod || mod == g_zt.selfMod) return;
        std::lock_guard<std::mutex> lk(g_zt.mtx);
        for (auto it = g_zt.trackedGameMods.begin(); it != g_zt.trackedGameMods.end(); ) {
            if (*it == mod) it = g_zt.trackedGameMods.erase(it);
            else ++it;
        }
        if (g_zt.hostFfxMod.load(std::memory_order_acquire) == mod) {
            g_zt.hostFfxMod.store(nullptr, std::memory_order_release);
            g_zt.hostNotified.store(false, std::memory_order_release);
        }
        {
            std::lock_guard<std::mutex> ilk(g_zt.iatMtx);
            for (auto it = g_zt.patchedSlots.begin(); it != g_zt.patchedSlots.end(); ) {
                if (it->mod == mod) it = g_zt.patchedSlots.erase(it);
                else ++it;
            }
        }
        return;
    }
    if (reason != 1 /*LDR_DLL_NOTIFICATION_REASON_LOADED*/) return;
    HMODULE mod = (HMODULE)data->Loaded.DllBase;
    if (!mod || mod == g_zt.selfMod) return;

    const UNICODE_STRING_ZT* baseName = data->Loaded.BaseDllName;
    const UNICODE_STRING_ZT* fullName = data->Loaded.FullDllName;
    if (baseName && baseName->Buffer && baseName->Length > 0) {
        size_t blen = baseName->Length / sizeof(wchar_t);
        if (isBasenameAmdFfxMonolithic(baseName->Buffer, blen)) {
            // Leave amd_fidelityfx_dx12.dll 100% UNTOUCHED (zero byte edits!) so Adrenalin FSR 4 activates!
            notifyHostIfReady(mod);
            // Re-scan .exe & game-dir DLLs now that Denuvo/SteamStub is unpacked & delay-load host is ready!
            rescanGameModulesForFfx();
            return;
        }
    }
    if (fullName && fullName->Buffer && fullName->Length > 0) {
        size_t flen = fullName->Length / sizeof(wchar_t);
        if (isPathUnderGameRoot(fullName->Buffer, flen) &&
            !isSkippedAntiCheatOrOverlay(fullName->Buffer, flen)) {
            {
                std::lock_guard<std::mutex> lk(g_zt.mtx);
                if (g_zt.trackedGameMods.size() < 256 &&
                    std::find(g_zt.trackedGameMods.begin(), g_zt.trackedGameMods.end(), mod) == g_zt.trackedGameMods.end()) {
                    g_zt.trackedGameMods.push_back(mod);
                }
            }
            patchModuleIat(mod);
        }
    }
}

static void computePaths(HMODULE selfMod) {
    wchar_t selfPath[MAX_PATH] = {};
    DWORD slen = GetModuleFileNameW(selfMod, selfPath, MAX_PATH);
    if (slen > 0 && slen < MAX_PATH) {
        std::wstring s(selfPath, slen);
        auto pos = s.find_last_of(L"\\/");
        if (pos != std::wstring::npos) g_zt.selfDir = s.substr(0, pos + 1);
    }

    wchar_t exePath[MAX_PATH] = {};
    DWORD len = GetModuleFileNameW(nullptr, exePath, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) return;
    std::wstring low = toLowerW(exePath, (size_t)len);
    auto cutDir = [](std::wstring& p) {
        auto pos = p.find_last_of(L'\\');
        if (pos != std::wstring::npos) p.resize(pos);
    };
    cutDir(low);
    std::wstring parent = low;
    if (parent.size() > 15 && parent.compare(parent.size() - 15, 15, L"\\binaries\\win64") == 0) {
        parent.resize(parent.size() - 15);
        cutDir(parent);
        if (parent.size() >= 6) low = parent;
    }
    if (!low.empty() && low.back() != L'\\') low.push_back(L'\\');
    g_zt.gameRootLower = low;
}

static bool install(HMODULE selfMod, const FfxHookTable& hooks) {
    {
        std::lock_guard<std::mutex> lk(g_zt.mtx);
        if (g_zt.active.load(std::memory_order_acquire)) return true;

        ProxyKind kind = detectSelfProxyKind(selfMod);
        if (kind == PROXY_NONE) return false;

        // NOTE: Do NOT call GetModuleHandleExW(PIN) inside DllMain(DLL_PROCESS_ATTACH) because
        // OS LoaderLock/initialization can cause PIN to silently fail or prematurely mark selfPinned!
        // Instead, pinSelfOutsideDllMain() runs safely on first post-DllMain entry (hook_GetProcAddress,
        // notifyHostIfReady, ztResolveThunk), while uninstall() restores IAT slots if unloaded immediately.

        g_zt.selfMod = selfMod;
        g_zt.activeKind = kind;
        g_zt.hooks = hooks;
        HMODULE hK32 = GetModuleHandleW(L"kernel32.dll");
        g_zt.realGetProcAddress = hK32 ? (PfnGetProcAddress)::GetProcAddress(hK32, "GetProcAddress") : &::GetProcAddress;
        if (!g_zt.realGetProcAddress) g_zt.realGetProcAddress = &::GetProcAddress;

        computePaths(selfMod);

        // Scan already-loaded modules in process so pre-loaded game-root plugins/engines get IAT-hooked too
        using PfnEnumMods = BOOL (WINAPI*)(HANDLE, HMODULE*, DWORD, LPDWORD);
        auto pEnumMods = hK32 ? (PfnEnumMods)g_zt.realGetProcAddress(hK32, "K32EnumProcessModules") : nullptr;
        if (pEnumMods) {
            HMODULE mods[512] = {};
            DWORD needed = 0;
            if (pEnumMods(GetCurrentProcess(), mods, sizeof(mods), &needed)) {
                size_t count = std::min<size_t>(needed / sizeof(HMODULE), 512);
                for (size_t i = 0; i < count; ++i) {
                    HMODULE m = mods[i];
                    if (!m || m == selfMod) continue;
                    wchar_t mpath[MAX_PATH] = {};
                    DWORD mlen = GetModuleFileNameW(m, mpath, MAX_PATH);
                    if (mlen > 0 && mlen < MAX_PATH &&
                        isPathUnderGameRoot(mpath, (size_t)mlen) &&
                        !isBasenameAmdFfxMonolithic(mpath, (size_t)mlen) &&
                        !isSkippedAntiCheatOrOverlay(mpath, (size_t)mlen)) {
                        if (g_zt.trackedGameMods.size() < 256 &&
                            std::find(g_zt.trackedGameMods.begin(), g_zt.trackedGameMods.end(), m) == g_zt.trackedGameMods.end()) {
                            g_zt.trackedGameMods.push_back(m);
                        }
                    }
                }
            }
        }
    }

    // Perform host discovery, initial IAT patching, and LDR registration outside g_zt.mtx
    HMODULE hAlready = GetModuleHandleW(L"amd_fidelityfx_dx12.dll");
    if (hAlready && hAlready != selfMod) {
        notifyHostIfReady(hAlready);
    }

    HMODULE hExe = GetModuleHandleW(nullptr);
    if (hExe) patchModuleIat(hExe);
    {
        std::vector<HMODULE> initMods;
        {
            std::lock_guard<std::mutex> lk(g_zt.mtx);
            initMods = g_zt.trackedGameMods;
        }
        for (HMODULE m : initMods) {
            if (m && m != selfMod && m != g_zt.hostFfxMod.load(std::memory_order_acquire)) {
                patchModuleIat(m);
            }
        }
    }

    HMODULE hNt = GetModuleHandleW(L"ntdll.dll");
    if (hNt) {
        auto pReg = (PfnLdrRegisterDllNotification)g_zt.realGetProcAddress(hNt, "LdrRegisterDllNotification");
        if (pReg) {
            std::lock_guard<std::mutex> lk(g_zt.mtx);
            if (!g_zt.ldrCookie) pReg(0, onLdrDllNotification, nullptr, &g_zt.ldrCookie);
        }
    }

    g_zt.active.store(true, std::memory_order_release);
    return true;
}

static void uninstall() {
    {
        std::lock_guard<std::mutex> lk(g_zt.mtx);
        if (g_zt.ldrCookie) {
            HMODULE hNt = GetModuleHandleW(L"ntdll.dll");
            if (hNt) {
                PfnGetProcAddress gpa = g_zt.realGetProcAddress ? g_zt.realGetProcAddress : &::GetProcAddress;
                auto pUnreg = (PfnLdrUnregisterDllNotification)gpa(hNt, "LdrUnregisterDllNotification");
                if (pUnreg) pUnreg(g_zt.ldrCookie);
            }
            g_zt.ldrCookie = nullptr;
        }
        g_zt.active.store(false, std::memory_order_release);
    }
    std::lock_guard<std::mutex> ilk(g_zt.iatMtx);
    for (auto it = g_zt.patchedSlots.rbegin(); it != g_zt.patchedSlots.rend(); ++it) {
        HMODULE curMod = nullptr;
        if (it->slot &&
            GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               (LPCWSTR)(const void*)it->slot, &curMod) &&
            curMod == it->mod &&
            *it->slot == it->hookVal)
        {
            DWORD oldProt = 0;
            if (VirtualProtect(it->slot, sizeof(void*), PAGE_READWRITE, &oldProt)) {
                InterlockedCompareExchangePointer(it->slot, it->origVal, it->hookVal);
                DWORD dummy = 0;
                VirtualProtect(it->slot, sizeof(void*), oldProt, &dummy);
            }
        }
    }
    g_zt.patchedSlots.clear();
}

static bool isActive() { return g_zt.active.load(std::memory_order_acquire); }
static ProxyKind getActiveKind() { return g_zt.activeKind; }
static bool isChainedModUsed() { return g_zt.chainedModUsed.load(std::memory_order_acquire); }
static HMODULE getHostMod() { return g_zt.hostFfxMod.load(std::memory_order_acquire); }
static PfnGetProcAddress getRealGetProcAddress() {
    return g_zt.realGetProcAddress ? g_zt.realGetProcAddress : &::GetProcAddress;
}

} // namespace zero_touch

// ============================================================================
// ABI-exact x86-64 tail-call jump trampolines for ALL exports of:
//   - version.dll (17 exports)
//   - dxgi.dll    (20 exports)
//   - d3d12.dll   (18 exports; SetAppCompatStringPointer shared with dxgi.dll)
// Preserves ALL registers (rcx,rdx,r8,r9,xmm0..xmm3) and original stack frame!
// ============================================================================
extern "C" void* ztResolveThunk(void** pSlot, int kind, const char* exportName) {
    zero_touch::pinSelfOutsideDllMain();
    void* cur = __atomic_load_n(pSlot, __ATOMIC_ACQUIRE);
    if (cur) return cur;
    HMODULE h = zero_touch::loadForwardBackingDll((zero_touch::ProxyKind)kind);
    auto gpa = zero_touch::getRealGetProcAddress();
    void* fn = h ? (void*)gpa(h, exportName) : nullptr;
    if (!fn && zero_touch::isChainedModUsed()) {
        zero_touch::ProxyKind sysKind = (kind == zero_touch::PROXY_AUTO)
            ? ((zero_touch::g_zt.activeKind == zero_touch::PROXY_D3D12) ? zero_touch::PROXY_D3D12 : zero_touch::PROXY_DXGI)
            : (zero_touch::ProxyKind)kind;
        HMODULE hSys = zero_touch::loadPureSystemDll(sysKind);
        if (hSys && hSys != h) fn = (void*)gpa(hSys, exportName);
    }
    if (fn) __atomic_store_n(pSlot, fn, __ATOMIC_RELEASE);
    return fn;
}

#define ZT_DEFINE_PROXY_EX(KIND, NAME, FAIL_RET) \
    extern "C" { \
        void* g_zt_slot_##NAME __attribute__((used)) = nullptr; \
        extern const char g_zt_name_##NAME[] __attribute__((used)) = #NAME; \
        __attribute__((naked)) void Proxy_##NAME() { \
            __asm__ __volatile__ ( \
                "movq g_zt_slot_" #NAME "(%%rip), %%rax\n\t" \
                "testq %%rax, %%rax\n\t" \
                "jz 1f\n\t" \
                "jmp *%%rax\n\t" \
                "1:\n\t" \
                "subq $0x88, %%rsp\n\t" \
                "movq %%rcx, 0x20(%%rsp)\n\t" \
                "movq %%rdx, 0x28(%%rsp)\n\t" \
                "movq %%r8,  0x30(%%rsp)\n\t" \
                "movq %%r9,  0x38(%%rsp)\n\t" \
                "movaps %%xmm0, 0x40(%%rsp)\n\t" \
                "movaps %%xmm1, 0x50(%%rsp)\n\t" \
                "movaps %%xmm2, 0x60(%%rsp)\n\t" \
                "movaps %%xmm3, 0x70(%%rsp)\n\t" \
                "leaq g_zt_slot_" #NAME "(%%rip), %%rcx\n\t" \
                "movl %0, %%edx\n\t" \
                "leaq g_zt_name_" #NAME "(%%rip), %%r8\n\t" \
                "call ztResolveThunk\n\t" \
                "movaps 0x70(%%rsp), %%xmm3\n\t" \
                "movaps 0x60(%%rsp), %%xmm2\n\t" \
                "movaps 0x50(%%rsp), %%xmm1\n\t" \
                "movaps 0x40(%%rsp), %%xmm0\n\t" \
                "movq 0x38(%%rsp), %%r9\n\t" \
                "movq 0x30(%%rsp), %%r8\n\t" \
                "movq 0x28(%%rsp), %%rdx\n\t" \
                "movq 0x20(%%rsp), %%rcx\n\t" \
                "addq $0x88, %%rsp\n\t" \
                "testq %%rax, %%rax\n\t" \
                "jz 2f\n\t" \
                "jmp *%%rax\n\t" \
                "2:\n\t" \
                "movl %1, %%eax\n\t" \
                "ret\n\t" \
                : : "i"(KIND), "i"(FAIL_RET) \
            ); \
        } \
    }

#define ZT_DEFINE_PROXY(KIND, NAME)    ZT_DEFINE_PROXY_EX(KIND, NAME, 0)
#define ZT_DEFINE_PROXY_HR(KIND, NAME) ZT_DEFINE_PROXY_EX(KIND, NAME, (int)0x80004005)

// --- version.dll (17 exports) ---
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, GetFileVersionInfoA)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, GetFileVersionInfoByHandle)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, GetFileVersionInfoExA)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, GetFileVersionInfoExW)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, GetFileVersionInfoSizeA)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, GetFileVersionInfoSizeExA)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, GetFileVersionInfoSizeExW)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, GetFileVersionInfoSizeW)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, GetFileVersionInfoW)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, VerFindFileA)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, VerFindFileW)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, VerInstallFileA)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, VerInstallFileW)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, VerLanguageNameA)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, VerLanguageNameW)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, VerQueryValueA)
ZT_DEFINE_PROXY(zero_touch::PROXY_VERSION, VerQueryValueW)

// --- dxgi.dll (19 unique exports + 1 shared) ---
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, ApplyCompatResolutionQuirking)
ZT_DEFINE_PROXY(zero_touch::PROXY_DXGI, CompatString)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, CompatValue)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, CreateDXGIFactory)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, CreateDXGIFactory1)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, CreateDXGIFactory2)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, DXGID3D10CreateDevice)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, DXGID3D10CreateLayeredDevice)
ZT_DEFINE_PROXY(zero_touch::PROXY_DXGI, DXGID3D10GetLayeredDeviceSize)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, DXGID3D10RegisterLayers)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, DXGIDeclareAdapterRemovalSupport)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, DXGIDisableVBlankVirtualization)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, DXGIDumpJournal)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, DXGIGetDebugInterface1)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, DXGIReportAdapterConfiguration)
ZT_DEFINE_PROXY(zero_touch::PROXY_DXGI, PIXBeginCapture)
ZT_DEFINE_PROXY(zero_touch::PROXY_DXGI, PIXEndCapture)
ZT_DEFINE_PROXY(zero_touch::PROXY_DXGI, PIXGetCaptureState)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_DXGI, UpdateHMDEmulationStatus)

// --- Shared between dxgi.dll and d3d12.dll ---
ZT_DEFINE_PROXY(zero_touch::PROXY_AUTO, SetAppCompatStringPointer)

// --- d3d12.dll (17 unique exports) ---
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, D3D12CoreCreateLayeredDevice)
ZT_DEFINE_PROXY(zero_touch::PROXY_D3D12, D3D12CoreGetLayeredDeviceSize)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, D3D12CoreRegisterLayers)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, D3D12CreateDevice)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, D3D12CreateRootSignatureDeserializer)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, D3D12CreateVersionedRootSignatureDeserializer)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, D3D12DeviceRemovedExtendedData)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, D3D12EnableExperimentalFeatures)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, D3D12GetDebugInterface)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, D3D12GetInterface)
ZT_DEFINE_PROXY(zero_touch::PROXY_D3D12, D3D12PIXEventsReplaceBlock)
ZT_DEFINE_PROXY(zero_touch::PROXY_D3D12, D3D12PIXGetThreadInfo)
ZT_DEFINE_PROXY(zero_touch::PROXY_D3D12, D3D12PIXNotifyWakeFromFenceSignal)
ZT_DEFINE_PROXY(zero_touch::PROXY_D3D12, D3D12PIXReportCounter)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, D3D12SerializeRootSignature)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, D3D12SerializeVersionedRootSignature)
ZT_DEFINE_PROXY_HR(zero_touch::PROXY_D3D12, GetBehaviorValue)

#undef ZT_DEFINE_PROXY
#undef ZT_DEFINE_PROXY_HR
#undef ZT_DEFINE_PROXY_EX
