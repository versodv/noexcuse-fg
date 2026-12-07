// Copyright (c) 2026 versodv. All Rights Reserved.
// Licensed under the Source-Available (All Rights Reserved) license in LICENSE.
#pragma once
// Zero-dependency DX12 Compute In-Game Overlay for Dynamic Multi-Frame Generation (DFG / 2x / 3x / 4x)
// Renders a crisp dark-glass interactive HUD onto ANY DXGI SwapChain backbuffer via a 448x256 CopyTextureRegion patch.
// Supports SDR (RGBA8/BGRA8), HDR10 PQ (R10G10B10A2), and scRGB Linear (RGBA16F).

#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <atomic>
#include <mutex>
#include <algorithm>

#include "mfg_overlay_shader.h"
#include "mfg_overlay_ui.h"

namespace mfg {

#ifndef WM_MOUSEHWHEEL
#define WM_MOUSEHWHEEL 0x020E
#endif
#ifndef WM_UNICHAR
#define WM_UNICHAR 0x0109
#endif

// Clean Win32 WndProc + Raw Input (WM_INPUT) blocker reserving ONLY the 4 arrow keys
// (Up/Down/Left/Right, plus Home) while the [Home] overlay menu is open — all other
// keyboard keys (WASD, Esc, Space, Enter, etc.) and ALL mouse input keep working in-game.
// - Zero system-DLL inline patching and zero SetWindowsHookEx (AV/VirusTotal & overlay-chain safe).
// - Tracks swallowed Arrow KeyDown bitmasks so arrows held BEFORE opening the menu still release cleanly.
class OverlayInputBlocker {
public:
    static OverlayInputBlocker& instance() {
        static OverlayInputBlocker s_inst;
        return s_inst;
    }

    void setEnabled(bool en) {
        m_featureEnabled.store(en, std::memory_order_release);
        if (!en) {
            m_blocking.store(false, std::memory_order_release);
        }
    }

    bool isEnabled() const {
        return m_featureEnabled.load(std::memory_order_acquire);
    }

    void setMenuVk(uint8_t vk) {
        if (vk != 0) m_menuVk.store(vk, std::memory_order_release);
    }

    uint8_t getMenuVk() const {
        return m_menuVk.load(std::memory_order_acquire);
    }

    void setBlocking(bool open, uint8_t closeVk = 0) {
        const bool eff = open && m_featureEnabled.load(std::memory_order_acquire);
        const bool prev = m_blocking.exchange(eff, std::memory_order_acq_rel);
        if (prev && !eff && closeVk != 0) {
            // Brief 120 ms grace for the key that closed the menu (Home) so render-thread
            // pollInput() racing ahead of GUI-thread WM_KEYDOWN never leaks Home to the game.
            m_graceVk.store(closeVk, std::memory_order_relaxed);
            m_graceUntilTick.store(GetTickCount64() + 120ULL, std::memory_order_release);
        }
    }

    void ensureAttached(HWND gameHwnd) {
        if (!m_featureEnabled.load(std::memory_order_acquire)) return;
        if (!gameHwnd || !IsWindow(gameHwnd)) return;

        HWND rootHwnd = GetAncestor(gameHwnd, GA_ROOT);
        if (!rootHwnd || !IsWindow(rootHwnd)) rootHwnd = gameHwnd;

        const HWND s0 = m_slots[0].hwnd.load(std::memory_order_acquire);
        const HWND s1 = m_slots[1].hwnd.load(std::memory_order_acquire);
        if (s0 == gameHwnd && (rootHwnd == gameHwnd || s1 == rootHwnd)) {
            return;
        }

        std::lock_guard<std::mutex> lk(m_attachMtx);
        attachSlotLocked(0, gameHwnd);
        if (rootHwnd != gameHwnd) {
            attachSlotLocked(1, rootHwnd);
        } else {
            detachSlotLocked(1);
        }
    }

    void detachAll() {
        m_blocking.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(m_attachMtx);
        detachSlotLocked(0);
        detachSlotLocked(1);
        clearSwallowedState();
    }

private:
    struct HookSlot {
        std::atomic<HWND>    hwnd{nullptr};
        std::atomic<WNDPROC> origProc{nullptr};
        std::atomic<bool>    isUnicode{true};
    };

    HookSlot              m_slots[2];
    std::mutex            m_attachMtx;
    std::atomic<bool>     m_featureEnabled{true};
    std::atomic<bool>     m_blocking{false};
    std::atomic<uint8_t>  m_menuVk{VK_HOME};
    std::atomic<uint8_t>  m_graceVk{0};
    std::atomic<uint64_t> m_graceUntilTick{0};
    std::atomic<uint64_t> m_swallowedVk[4]{{0}, {0}, {0}, {0}};
    std::atomic<uint64_t> m_swallowedRawVk[4]{{0}, {0}, {0}, {0}};

    static void setVkBit(std::atomic<uint64_t> (&bits)[4], uint8_t vk) {
        bits[vk >> 6].fetch_or(1ULL << (vk & 63), std::memory_order_relaxed);
    }
    static void clearVkBit(std::atomic<uint64_t> (&bits)[4], uint8_t vk) {
        bits[vk >> 6].fetch_and(~(1ULL << (vk & 63)), std::memory_order_relaxed);
    }
    static bool testAndClearVkBit(std::atomic<uint64_t> (&bits)[4], uint8_t vk) {
        const uint64_t mask = 1ULL << (vk & 63);
        return (bits[vk >> 6].fetch_and(~mask, std::memory_order_relaxed) & mask) != 0;
    }

    bool hasAnySwallowed() const {
        uint64_t v = m_swallowedVk[0].load(std::memory_order_relaxed)
                   | m_swallowedVk[1].load(std::memory_order_relaxed)
                   | m_swallowedVk[2].load(std::memory_order_relaxed)
                   | m_swallowedVk[3].load(std::memory_order_relaxed)
                   | m_swallowedRawVk[0].load(std::memory_order_relaxed)
                   | m_swallowedRawVk[1].load(std::memory_order_relaxed)
                   | m_swallowedRawVk[2].load(std::memory_order_relaxed)
                   | m_swallowedRawVk[3].load(std::memory_order_relaxed);
        return v != 0;
    }

    void clearSwallowedState() {
        for (int i = 0; i < 4; ++i) {
            m_swallowedVk[i].store(0, std::memory_order_relaxed);
            m_swallowedRawVk[i].store(0, std::memory_order_relaxed);
        }
        m_graceUntilTick.store(0, std::memory_order_relaxed);
    }

    static bool isArrowVk(uint8_t vk) {
        return vk == VK_LEFT || vk == VK_UP || vk == VK_RIGHT || vk == VK_DOWN;
    }

    static bool isSystemPassthroughVk(uint8_t vk, bool isSysKey) {
        if (vk == VK_LWIN || vk == VK_RWIN || vk == VK_SNAPSHOT) return true;
        if (vk >= VK_VOLUME_MUTE && vk <= VK_MEDIA_PLAY_PAUSE) return true;
        if (isSysKey) return true;
        return false;
    }

    bool isInCloseGrace(uint8_t vk) const {
        const uint64_t until = m_graceUntilTick.load(std::memory_order_acquire);
        if (until == 0) return false;
        if (m_graceVk.load(std::memory_order_relaxed) != vk) return false;
        return GetTickCount64() < until;
    }

    void attachSlotLocked(int idx, HWND hwnd) {
        HWND curHwnd = m_slots[idx].hwnd.load(std::memory_order_acquire);
        if (curHwnd == hwnd && IsWindow(hwnd)) return;
        if (curHwnd != nullptr && curHwnd != hwnd) {
            detachSlotLocked(idx);
        }
        if (!hwnd || !IsWindow(hwnd)) return;
        DWORD pid = 0;
        GetWindowThreadProcessId(hwnd, &pid);
        if (pid != GetCurrentProcessId()) return;

        const BOOL uni = IsWindowUnicode(hwnd);
        const LONG_PTR curProc = uni ? GetWindowLongPtrW(hwnd, GWLP_WNDPROC) : GetWindowLongPtrA(hwnd, GWLP_WNDPROC);
        if (curProc == 0 || curProc == (LONG_PTR)&wndProcThunk) return;

        // Publish slot BEFORE SetWindowLongPtr so GUI thread never sees an uninitialized slot.
        m_slots[idx].isUnicode.store(uni != FALSE, std::memory_order_relaxed);
        m_slots[idx].origProc.store((WNDPROC)curProc, std::memory_order_release);
        m_slots[idx].hwnd.store(hwnd, std::memory_order_release);

        const LONG_PTR prev = uni
            ? SetWindowLongPtrW(hwnd, GWLP_WNDPROC, (LONG_PTR)&wndProcThunk)
            : SetWindowLongPtrA(hwnd, GWLP_WNDPROC, (LONG_PTR)&wndProcThunk);
        if (prev == 0) {
            m_slots[idx].hwnd.store(nullptr, std::memory_order_release);
            m_slots[idx].origProc.store(nullptr, std::memory_order_release);
            return;
        }
        if (prev != curProc && prev != (LONG_PTR)&wndProcThunk) {
            m_slots[idx].origProc.store((WNDPROC)prev, std::memory_order_release);
        }
    }

    void detachSlotLocked(int idx) {
        HWND hwnd = m_slots[idx].hwnd.load(std::memory_order_acquire);
        WNDPROC orig = m_slots[idx].origProc.load(std::memory_order_acquire);
        const bool uni = m_slots[idx].isUnicode.load(std::memory_order_relaxed);
        if (!hwnd) return;
        if (!IsWindow(hwnd)) {
            m_slots[idx].hwnd.store(nullptr, std::memory_order_release);
            m_slots[idx].origProc.store(nullptr, std::memory_order_release);
            return;
        }
        if (orig) {
            const LONG_PTR curProc = uni ? GetWindowLongPtrW(hwnd, GWLP_WNDPROC) : GetWindowLongPtrA(hwnd, GWLP_WNDPROC);
            if (curProc == (LONG_PTR)&wndProcThunk) {
                if (uni) SetWindowLongPtrW(hwnd, GWLP_WNDPROC, (LONG_PTR)orig);
                else     SetWindowLongPtrA(hwnd, GWLP_WNDPROC, (LONG_PTR)orig);
                m_slots[idx].hwnd.store(nullptr, std::memory_order_release);
                m_slots[idx].origProc.store(nullptr, std::memory_order_release);
            }
            // If another overlay subclassed after us (curProc != wndProcThunk), keep the slot valid
            // in pass-through mode (m_blocking == false) until WM_NCDESTROY so we never break their chain.
        }
    }

    LRESULT handleMessage(int slotIdx, HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
        WNDPROC orig = m_slots[slotIdx].origProc.load(std::memory_order_acquire);
        const bool uni = m_slots[slotIdx].isUnicode.load(std::memory_order_relaxed);
        auto callOrig = [&]() -> LRESULT {
            if (!orig) return uni ? DefWindowProcW(hwnd, msg, wParam, lParam) : DefWindowProcA(hwnd, msg, wParam, lParam);
            return uni ? CallWindowProcW(orig, hwnd, msg, wParam, lParam) : CallWindowProcA(orig, hwnd, msg, wParam, lParam);
        };
        auto callDef = [&]() -> LRESULT {
            return uni ? DefWindowProcW(hwnd, msg, wParam, lParam) : DefWindowProcA(hwnd, msg, wParam, lParam);
        };

        if (msg == WM_NCDESTROY) {
            if (orig) {
                const LONG_PTR curProc = uni ? GetWindowLongPtrW(hwnd, GWLP_WNDPROC) : GetWindowLongPtrA(hwnd, GWLP_WNDPROC);
                if (curProc == (LONG_PTR)&wndProcThunk) {
                    if (uni) SetWindowLongPtrW(hwnd, GWLP_WNDPROC, (LONG_PTR)orig);
                    else     SetWindowLongPtrA(hwnd, GWLP_WNDPROC, (LONG_PTR)orig);
                }
            }
            m_slots[slotIdx].hwnd.store(nullptr, std::memory_order_release);
            m_slots[slotIdx].origProc.store(nullptr, std::memory_order_release);
            return callOrig();
        }

        const bool featureOn = m_featureEnabled.load(std::memory_order_acquire);
        if (!featureOn) return callOrig();

        const bool blocking = m_blocking.load(std::memory_order_acquire);
        const uint8_t menuVk = m_menuVk.load(std::memory_order_relaxed);

        // Always swallow the configured menu toggle key (default VK_HOME) so opening/closing NoExcuse never triggers an in-game binding.
        if (msg == WM_KEYDOWN || msg == WM_KEYUP || msg == WM_SYSKEYDOWN || msg == WM_SYSKEYUP) {
            const uint8_t vk = (uint8_t)(wParam & 0xFFu);
            if (vk == menuVk) return 0;
        }
        if (msg == WM_INPUT) {
            alignas(8) uint8_t buf[128];
            UINT sz = sizeof(buf);
            if (GetRawInputData((HRAWINPUT)lParam, RID_INPUT, buf, &sz, sizeof(RAWINPUTHEADER)) != (UINT)-1) {
                const RAWINPUT* raw = reinterpret_cast<const RAWINPUT*>(buf);
                if (raw->header.dwType == RIM_TYPEKEYBOARD &&
                    ((uint8_t)(raw->data.keyboard.VKey & 0xFFu) == menuVk)) {
                    return callDef();
                }
            }
        }

        // Fast pass-through path when menu is closed: only drain any orphan arrow key-ups.
        if (!blocking) {
            const bool hasPending = hasAnySwallowed();
            uint64_t graceUntil = m_graceUntilTick.load(std::memory_order_relaxed);
            bool hasGrace = false;
            if (graceUntil != 0) {
                if (GetTickCount64() >= graceUntil) {
                    m_graceUntilTick.store(0, std::memory_order_relaxed);
                } else {
                    hasGrace = true;
                }
            }
            if (!hasPending && !hasGrace) {
                return callOrig();
            }

            switch (msg) {
                case WM_KEYDOWN:
                case WM_SYSKEYDOWN: {
                    const uint8_t vk = (uint8_t)(wParam & 0xFFu);
                    if (isArrowVk(vk)) {
                        if (isInCloseGrace(vk)) {
                            setVkBit(m_swallowedVk, vk);
                            return 0;
                        }
                        clearVkBit(m_swallowedVk, vk);
                    }
                    return callOrig();
                }
                case WM_KEYUP:
                case WM_SYSKEYUP: {
                    const uint8_t vk = (uint8_t)(wParam & 0xFFu);
                    if (isArrowVk(vk) && testAndClearVkBit(m_swallowedVk, vk)) return 0;
                    return callOrig();
                }
                case WM_INPUT: {
                    alignas(8) uint8_t buf[128];
                    UINT sz = sizeof(buf);
                    if (GetRawInputData((HRAWINPUT)lParam, RID_INPUT, buf, &sz, sizeof(RAWINPUTHEADER)) != (UINT)-1) {
                        const RAWINPUT* raw = reinterpret_cast<const RAWINPUT*>(buf);
                        if (raw->header.dwType == RIM_TYPEKEYBOARD) {
                            const uint8_t vk = (uint8_t)(raw->data.keyboard.VKey & 0xFFu);
                            const bool isBreak = (raw->data.keyboard.Flags & RI_KEY_BREAK) != 0;
                            if (vk == menuVk) return callDef();
                            if (isArrowVk(vk)) {
                                if (!isBreak) {
                                    if (isInCloseGrace(vk)) {
                                        setVkBit(m_swallowedRawVk, vk);
                                        return callDef();
                                    }
                                    clearVkBit(m_swallowedRawVk, vk);
                                } else {
                                    if (testAndClearVkBit(m_swallowedRawVk, vk)) return callDef();
                                }
                            }
                        }
                    }
                    return callOrig();
                }
                default:
                    return callOrig();
            }
        }

        // Menu is OPEN: block ONLY arrow keys (Up/Down/Left/Right) in WndProc & WM_INPUT Raw Input;
        // every other keyboard key (WASD, Esc, Space, Enter, etc.) and ALL mouse input pass straight through.
        switch (msg) {
            case WM_KEYDOWN:
            case WM_SYSKEYDOWN: {
                const uint8_t vk = (uint8_t)(wParam & 0xFFu);
                if (!isArrowVk(vk) || isSystemPassthroughVk(vk, msg == WM_SYSKEYDOWN)) return callOrig();
                setVkBit(m_swallowedVk, vk);
                return 0;
            }
            case WM_KEYUP:
            case WM_SYSKEYUP: {
                const uint8_t vk = (uint8_t)(wParam & 0xFFu);
                if (!isArrowVk(vk) || isSystemPassthroughVk(vk, msg == WM_SYSKEYUP)) return callOrig();
                if (testAndClearVkBit(m_swallowedVk, vk)) return 0;
                // Arrow was held BEFORE menu opened: let KeyUp pass so game movement/steering doesn't stick.
                return callOrig();
            }
            case WM_INPUT: {
                alignas(8) uint8_t buf[128];
                UINT sz = sizeof(buf);
                if (GetRawInputData((HRAWINPUT)lParam, RID_INPUT, buf, &sz, sizeof(RAWINPUTHEADER)) != (UINT)-1) {
                    const RAWINPUT* raw = reinterpret_cast<const RAWINPUT*>(buf);
                    if (raw->header.dwType == RIM_TYPEKEYBOARD) {
                        const uint8_t vk = (uint8_t)(raw->data.keyboard.VKey & 0xFFu);
                        const bool isBreak = (raw->data.keyboard.Flags & RI_KEY_BREAK) != 0;
                        const bool altDown = (GetAsyncKeyState(VK_MENU) & 0x8000) != 0;
                        if (isSystemPassthroughVk(vk, altDown)) return callOrig();
                        if (vk == menuVk) return callDef();
                        if (isArrowVk(vk)) {
                            if (!isBreak) {
                                setVkBit(m_swallowedRawVk, vk);
                                return callDef();
                            }
                            if (testAndClearVkBit(m_swallowedRawVk, vk)) return callDef();
                        }
                    }
                }
                return callOrig();
            }
            default:
                return callOrig();
        }
    }

    static LRESULT CALLBACK wndProcThunk(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
        auto& self = instance();
        for (int i = 0; i < 2; ++i) {
            if (self.m_slots[i].hwnd.load(std::memory_order_acquire) == hwnd) {
                return self.handleMessage(i, hwnd, msg, wParam, lParam);
            }
        }
        return IsWindowUnicode(hwnd) ? DefWindowProcW(hwnd, msg, wParam, lParam) : DefWindowProcA(hwnd, msg, wParam, lParam);
    }
};

static constexpr UINT OVERLAY_MAX_W = 512;
static constexpr UINT OVERLAY_MAX_H = 368;
static constexpr UINT OVERLAY_POS_X = 24;
static constexpr UINT OVERLAY_POS_Y = 24;

// Mode constants: 0 = Dynamic MFG (DFG), 2..6 = Fixed 2X..6X
static constexpr int MODE_DFG = 0;

// VRR cap modes: 0 = Manual Hz, 1 = Auto (sync to monitor Hz), 2 = Off (uncapped max FPS)
static constexpr int VRR_MANUAL = 0;
static constexpr int VRR_AUTO   = 1;
static constexpr int VRR_OFF    = 2;

struct OverlaySettings {
    int  selectedMode = 2;             // 0=DFG, 2=2X, 3=3X, 4=4X, 5=5X, 6=6X
    int  vrrMode      = VRR_AUTO;      // 0=MANUAL, 1=AUTO, 2=OFF (uncapped)
    int  vrrManualHz  = 144;           // manual monitor Hz (30..600)
    bool dfgAuto      = true;          // true = fill VRR cap with 0.00ms jitter, false = manual target FPS
    int  dfgTargetFps = 180;           // manual DFG target output FPS (40..600)
    int  rdna2Int8    = 3;             // RDNA 2 profile: 0=NATIVE (FP16), 1=QUALITY (INT8 DYN), 2=BALANCED (INT8 HYB), 3=FAST (SCALED INT8, default)
    int  neuralScale  = 0;             // FAST neural scale: 0=Auto (75% <=1440p, 50% 4K), 75=75%, 50=50%
    int  overlayTheme = THEME_FLUENT;  // 0=CLASSIC (saved), 1=FLUENT, 2=TACTICAL, 3=MINIMAL, 4=COMPACT
};

struct OverlayCB {
    uint32_t panelW;
    uint32_t panelH;
    uint32_t selectedMode; // 0=DFG, 2=2X, 3=3X, 4=4X, 5=5X, 6=6X
    uint32_t compactMode;
    uint32_t transferMode;
    uint32_t numRows;
    uint32_t selectedRow;      // RDNA4: 0=MFG,1=VRR,2=DFG,3=THEME,4=LOG | RDNA3/2: 0=MFG,1=VRR,2=DFG,3=MODE,4=THEME,5=LOG
    uint32_t activeMult;       // 2..6
    uint32_t telemetryEnabled; // 1=enabled, 0=disabled
    uint32_t headerPillX0;     // right-aligned header badge left X (0=disabled)
    uint32_t headerPillFlags;  // bit2=canLiveScale, bits5..6=liveScaleOpt, bits8..11=themeId(0..5)
    uint32_t headerPillX1;     // right-aligned header badge right X
    uint32_t textPacked[260];  // 65 x uint4 = 1040 bytes (13 rows x 80 chars, total CB = 1088 B <= 1280 B)
};

static inline uint8_t parseHotkeyName(const char* raw, uint8_t defaultVk, char* outLabel, size_t labelSz, bool allowDisable = false) {
    auto setLbl = [&](const char* s) {
        if (outLabel && labelSz > 0) snprintf(outLabel, labelSz, "%s", s ? s : "");
    };
    auto labelFromVk = [&](uint8_t vk) {
        switch (vk) {
            case VK_HOME:     setLbl("HOME");  return;
            case VK_INSERT:   setLbl("INS");   return;
            case VK_END:      setLbl("END");   return;
            case VK_DELETE:   setLbl("DEL");   return;
            case VK_PRIOR:    setLbl("PGUP");  return;
            case VK_NEXT:     setLbl("PGDN");  return;
            case VK_SCROLL:   setLbl("SCRLK"); return;
            case VK_PAUSE:    setLbl("PAUSE"); return;
            case VK_OEM_3:    setLbl("TILDE"); return;
            case VK_TAB:      setLbl("TAB");   return;
            case VK_CAPITAL:  setLbl("CAPS");  return;
            case VK_MULTIPLY: setLbl("NUMMUL"); return;
            case VK_ADD:      setLbl("NUM+");  return;
            case VK_SUBTRACT: setLbl("NUM-");  return;
            case VK_DIVIDE:   setLbl("NUM/");  return;
            case VK_DECIMAL:  setLbl("NUM.");  return;
            case 0:           setLbl("OFF");   return;
            default: break;
        }
        if (vk >= VK_F1 && vk <= VK_F12) {
            char fb[8]; snprintf(fb, sizeof(fb), "F%u", (unsigned)(vk - VK_F1 + 1)); setLbl(fb); return;
        }
        if (vk >= VK_NUMPAD0 && vk <= VK_NUMPAD9) {
            char nb[8]; snprintf(nb, sizeof(nb), "NUM%u", (unsigned)(vk - VK_NUMPAD0)); setLbl(nb); return;
        }
        if ((vk >= 'A' && vk <= 'Z') || (vk >= '0' && vk <= '9')) {
            char cb[4] = { (char)vk, '\0' }; setLbl(cb); return;
        }
        char hb[8]; snprintf(hb, sizeof(hb), "0x%02X", (unsigned)vk); setLbl(hb);
    };

    if (!raw) { labelFromVk(defaultVk); return defaultVk; }
    while (*raw == ' ' || *raw == '\t') raw++;
    char buf[32] = {};
    size_t n = 0;
    while (raw[n] && raw[n] != ' ' && raw[n] != '\t' && raw[n] != '\r' && raw[n] != '\n' && raw[n] != ';' && n + 1 < sizeof(buf)) {
        char c = raw[n];
        if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
        buf[n++] = c;
    }
    buf[n] = '\0';
    if (n == 0) { labelFromVk(defaultVk); return defaultVk; }

    if (allowDisable && (strcmp(buf, "NONE") == 0 || strcmp(buf, "OFF") == 0 || strcmp(buf, "0") == 0)) {
        setLbl("OFF");
        return 0;
    }

    uint8_t vk = 0;
    if      (strcmp(buf, "HOME") == 0)                                     vk = VK_HOME;
    else if (strcmp(buf, "INSERT") == 0 || strcmp(buf, "INS") == 0)        vk = VK_INSERT;
    else if (strcmp(buf, "END") == 0)                                      vk = VK_END;
    else if (strcmp(buf, "DELETE") == 0 || strcmp(buf, "DEL") == 0)        vk = VK_DELETE;
    else if (strcmp(buf, "PAGEUP") == 0 || strcmp(buf, "PGUP") == 0 || strcmp(buf, "PRIOR") == 0) vk = VK_PRIOR;
    else if (strcmp(buf, "PAGEDOWN") == 0 || strcmp(buf, "PGDN") == 0 || strcmp(buf, "NEXT") == 0) vk = VK_NEXT;
    else if (strcmp(buf, "SCROLLLOCK") == 0 || strcmp(buf, "SCRLK") == 0 || strcmp(buf, "SCROLL") == 0) vk = VK_SCROLL;
    else if (strcmp(buf, "PAUSE") == 0 || strcmp(buf, "BREAK") == 0)       vk = VK_PAUSE;
    else if (strcmp(buf, "TILDE") == 0 || strcmp(buf, "GRAVE") == 0 || strcmp(buf, "OEM3") == 0 || strcmp(buf, "`") == 0 || strcmp(buf, "~") == 0) vk = VK_OEM_3;
    else if (strcmp(buf, "TAB") == 0)                                      vk = VK_TAB;
    else if (strcmp(buf, "CAPSLOCK") == 0 || strcmp(buf, "CAPS") == 0)     vk = VK_CAPITAL;
    else if (strcmp(buf, "MULTIPLY") == 0 || strcmp(buf, "NUM*") == 0 || strcmp(buf, "NUMMUL") == 0) vk = VK_MULTIPLY;
    else if (strcmp(buf, "ADD") == 0 || strcmp(buf, "NUM+") == 0 || strcmp(buf, "NUMADD") == 0)      vk = VK_ADD;
    else if (strcmp(buf, "SUBTRACT") == 0 || strcmp(buf, "NUM-") == 0 || strcmp(buf, "NUMSUB") == 0) vk = VK_SUBTRACT;
    else if (strcmp(buf, "DIVIDE") == 0 || strcmp(buf, "NUM/") == 0 || strcmp(buf, "NUMDIV") == 0)   vk = VK_DIVIDE;
    else if (strcmp(buf, "DECIMAL") == 0 || strcmp(buf, "NUM.") == 0)                                vk = VK_DECIMAL;
    else if (buf[0] == 'F' && buf[1] >= '1' && buf[1] <= '9') {
        int fn = atoi(buf + 1);
        if (fn >= 1 && fn <= 12) vk = (uint8_t)(VK_F1 + fn - 1);
    } else if ((strncmp(buf, "NUMPAD", 6) == 0 && buf[6] >= '0' && buf[6] <= '9' && buf[7] == '\0')) {
        vk = (uint8_t)(VK_NUMPAD0 + (buf[6] - '0'));
    } else if ((strncmp(buf, "NUM", 3) == 0 && buf[3] >= '0' && buf[3] <= '9' && buf[4] == '\0')) {
        vk = (uint8_t)(VK_NUMPAD0 + (buf[3] - '0'));
    } else if (n == 1 && ((buf[0] >= 'A' && buf[0] <= 'Z') || (buf[0] >= '0' && buf[0] <= '9'))) {
        vk = (uint8_t)buf[0];
    } else {
        char* endp = nullptr;
        unsigned long parsed = strtoul(buf, &endp, 0);
        if (endp && *endp == '\0' && parsed >= 1UL && parsed <= 254UL) {
            vk = (uint8_t)parsed;
        }
    }

    if (vk == 0) vk = defaultVk;
    labelFromVk(vk);
    return vk;
}

class OverlayRenderer {
public:
    bool m_menuOpen = false;
    bool m_compactBadge = false;
    int  m_selectedRow = 0; // 0 = MODE, 1 = VRR CAP, 2 = DFG TARGET
    uint64_t m_toastUntilTick = 0;

    // Numeric typing buffer for manual Hz / manual DFG Target FPS
    bool m_isTyping = false;
    int  m_typingVal = 0;
    int  m_typingDigits = 0;

    // Configurable hotkeys (MenuKey default: Home, FpsCounterKey default: PageUp)
    uint8_t m_menuVk = VK_HOME;
    char    m_menuKeyLabel[12] = "HOME";
    uint8_t m_fpsCounterVk = VK_PRIOR;
    char    m_fpsKeyLabel[12] = "PGUP";

    // Hotkey edge-trigger state
    bool m_prevHome = false, m_prevFpsKey = false, m_prevLeft = false, m_prevRight = false, m_prevUp = false, m_prevDown = false;
    bool m_prevEnter = false, m_prevBksp = false, m_prevLButton = false;
    bool m_prevF6 = false, m_prevF7 = false, m_prevF8 = false, m_prevF9 = false, m_prevF10 = false, m_prevF11 = false, m_prevF12 = false;
    bool m_prevDigit[10] = {};
    bool m_benchRecVisual = false;

    void setMenuHotkey(const char* keyName) {
        m_menuVk = parseHotkeyName(keyName, VK_HOME, m_menuKeyLabel, sizeof(m_menuKeyLabel), false);
        OverlayInputBlocker::instance().setMenuVk(m_menuVk);
    }

    void setFpsCounterHotkey(const char* keyName, bool startVisible = false) {
        m_fpsCounterVk = parseHotkeyName(keyName, VK_PRIOR, m_fpsKeyLabel, sizeof(m_fpsKeyLabel), true);
        if (startVisible) m_compactBadge = true;
    }

    uint8_t getMenuVk() const { return m_menuVk; }
    const char* getMenuKeyLabel() const { return m_menuKeyLabel; }
    uint8_t getFpsCounterVk() const { return m_fpsCounterVk; }
    const char* getFpsKeyLabel() const { return m_fpsKeyLabel; }

    void setInputBlockEnabled(bool en) {
        OverlayInputBlocker::instance().setEnabled(en);
    }

    void detachInputBlocker() {
        OverlayInputBlocker::instance().detachAll();
    }
    uint32_t m_lastSeenLogSeq = 0;
    uint64_t m_logFeedUntilTick = 0;
    int      m_logFeedResult = 0; // 1=saving, 2=saved, 3=failed
    char     m_logFeedFolder[32] = {};
    uint64_t m_benchFeedUntilTick = 0;
    int      m_benchFeedState = 0; // 1=started, 2=saved
    uint64_t m_archInfoUntilTick = 0;
    uint64_t m_restartToastUntilTick = 0;
    uint32_t m_lastHeaderPillX0 = 400u;
    uint32_t m_lastHeaderPillX1 = 506u;
    uint32_t m_lastDispW        = 2560u;

    void notifyLogResult(uint32_t seq, int state, const char* folder) {
        if ((state == 2 || state == 3) && seq != m_lastSeenLogSeq) {
            m_lastSeenLogSeq = seq;
            m_logFeedResult = state;
            m_logFeedUntilTick = GetTickCount64() + 3500ULL;
            m_toastUntilTick = std::max(m_toastUntilTick, m_logFeedUntilTick);
            if (folder && folder[0]) {
                snprintf(m_logFeedFolder, sizeof(m_logFeedFolder), "%s", folder);
            } else {
                m_logFeedFolder[0] = '\0';
            }
        }
    }

    void notifyBenchState(bool started) {
        m_benchFeedState = started ? 1 : 2;
        m_benchFeedUntilTick = GetTickCount64() + (started ? 2400ULL : 3500ULL);
        m_toastUntilTick = std::max(m_toastUntilTick, m_benchFeedUntilTick);
    }

    ~OverlayRenderer() { releaseGpu(); }

    void releaseGpu() {
        if (m_patchTex)  { m_patchTex->Release();  m_patchTex = nullptr; }
        if (m_uiTex)     { m_uiTex->Release();     m_uiTex = nullptr; }
        if (m_uiUpload)  {
            if (m_uiMapped) {
                D3D12_RANGE emptyRange = {0, 0};
                m_uiUpload->Unmap(0, &emptyRange);
                m_uiMapped = nullptr;
            }
            m_uiUpload->Release();
            m_uiUpload = nullptr;
        }
        if (m_cbUpload)  {
            if (m_cbMapped) {
                D3D12_RANGE emptyRange = {0, 0};
                m_cbUpload->Unmap(0, &emptyRange);
                m_cbMapped = nullptr;
            }
            m_cbUpload->Release();
            m_cbUpload = nullptr;
        }
        if (m_descHeap)  { m_descHeap->Release();  m_descHeap = nullptr; }
        if (m_pso)       { m_pso->Release();       m_pso = nullptr; }
        if (m_rootSig)   { m_rootSig->Release();   m_rootSig = nullptr; }
        m_dev = nullptr;
        m_patchFmt = DXGI_FORMAT_UNKNOWN;
        m_cbGpuVa = 0;
        m_cbSlotIdx = 0;
        m_uiRingIdx = 0;
        m_uiValid = false;
        m_lastUiHash = 0;
        m_lastUiCtrlHash = 0;
        m_lastUiUploadTick = 0;
    }

    // Poll hotkeys once per base frame (only when this game process owns the foreground window).
    // Returns true if any setting in `cfg` changed (caller should apply & save to INI).
    bool pollInput(
        HWND gameHwnd, OverlaySettings& cfg, int detectedMonHz,
        bool* outToggleBench = nullptr, bool telemetryEnabled = true, bool* outCollectLog = nullptr,
        int backendArchGen = 0, int activeRdna2Int8 = -1, int activeNeuralScalePct = 0)
    {
        if (outToggleBench) *outToggleBench = false;
        if (outCollectLog)  *outCollectLog = false;
        const uint64_t pollNow = GetTickCount64();
        if (!m_menuOpen && m_lastPollTick != 0 && (pollNow - m_lastPollTick) < 16ULL) {
            return false;
        }
        m_lastPollTick = pollNow;
        HWND fg = GetForegroundWindow();
        if (!fg) return false;
        {
            static const DWORD s_curPid = GetCurrentProcessId();
            DWORD fgPid = 0;
            GetWindowThreadProcessId(fg, &fgPid);
            if (fgPid != s_curPid) return false;
        }
        if (gameHwnd && IsWindow(gameHwnd)) {
            OverlayInputBlocker::instance().ensureAttached(gameHwnd);
        } else {
            OverlayInputBlocker::instance().ensureAttached(fg);
        }
        const bool isRdna2 = (backendArchGen == 2 || backendArchGen == 28 || backendArchGen == 29 || backendArchGen == 30);
        const bool isRdna3 = (backendArchGen == 3);
        const bool canLiveScale = isRdna2 || isRdna3;
        const int liveInt8 = (activeRdna2Int8 >= 0) ? activeRdna2Int8
                           : (backendArchGen == 30 ? 3 : (backendArchGen == 29 ? 2 : (backendArchGen == 28 ? 1 : 0)));
        const int autoFastPct  = (m_lastDispW >= 3200u) ? 50 : 75;
        const int liveScalePct = (activeNeuralScalePct == 50 || activeNeuralScalePct == 75) ? activeNeuralScalePct : autoFastPct;

        auto rising = [](int vk, bool& prev) -> bool {
            bool down = (GetAsyncKeyState(vk) & 0x8000) != 0;
            bool trig = down && !prev;
            prev = down;
            return trig;
        };

        auto commitTyping = [&](bool& changed) {
            if (!m_isTyping) return;
            if (m_typingDigits > 0) {
                if (m_selectedRow == 1 && cfg.vrrMode == VRR_MANUAL) {
                    int clamped = std::clamp(m_typingVal, 30, 600);
                    if (cfg.vrrManualHz != clamped) { cfg.vrrManualHz = clamped; changed = true; }
                } else if (m_selectedRow == 2 && !cfg.dfgAuto) {
                    int clamped = std::clamp(m_typingVal, 40, 600);
                    if (cfg.dfgTargetFps != clamped) { cfg.dfgTargetFps = clamped; changed = true; }
                }
            }
            m_isTyping = false;
            m_typingVal = 0;
            m_typingDigits = 0;
        };

        auto syncMenuKeys = [&]() {
            m_prevLeft  = (GetAsyncKeyState(VK_LEFT)   & 0x8000) != 0;
            m_prevRight = (GetAsyncKeyState(VK_RIGHT)  & 0x8000) != 0;
            m_prevUp    = (GetAsyncKeyState(VK_UP)     & 0x8000) != 0;
            m_prevDown  = (GetAsyncKeyState(VK_DOWN)   & 0x8000) != 0;
            m_prevEnter = (GetAsyncKeyState(VK_RETURN) & 0x8000) != 0;
            m_prevBksp  = (GetAsyncKeyState(VK_BACK)   & 0x8000) != 0;
            m_prevLButton = (GetAsyncKeyState(VK_LBUTTON) & 0x8000) != 0;
            for (int d = 0; d <= 9; d++) {
                m_prevDigit[d] = ((GetAsyncKeyState('0' + d) & 0x8000) != 0) ||
                                 ((GetAsyncKeyState(VK_NUMPAD0 + d) & 0x8000) != 0);
            }
        };

        bool changed = false;
        bool menuJustOpened = false;

        if (rising(m_menuVk, m_prevHome)) {
            if (m_menuOpen) {
                commitTyping(changed);
                m_menuOpen = false;
                OverlayInputBlocker::instance().setBlocking(false, m_menuVk);
            } else {
                m_menuOpen = true;
                syncMenuKeys();
                menuJustOpened = true;
                OverlayInputBlocker::instance().setBlocking(true);
            }
        }
        if (telemetryEnabled && m_menuVk != VK_F6 && m_fpsCounterVk != VK_F6 && rising(VK_F6, m_prevF6)) {
            if (outCollectLog) *outCollectLog = true;
            m_logFeedResult = 1;
            m_logFeedUntilTick = GetTickCount64() + 3500ULL;
            m_toastUntilTick = std::max(m_toastUntilTick, m_logFeedUntilTick);
        }
        if (m_menuVk != VK_F7 && m_fpsCounterVk != VK_F7 && rising(VK_F7, m_prevF7)) {
            if (outToggleBench) *outToggleBench = true;
            m_toastUntilTick = std::max(m_toastUntilTick, GetTickCount64() + 3500ULL);
        }
        const bool trigFpsKey = (m_fpsCounterVk != 0 && m_fpsCounterVk != m_menuVk) && rising(m_fpsCounterVk, m_prevFpsKey);
        const bool trigF8     = (m_menuVk != VK_F8 && m_fpsCounterVk != VK_F8) && rising(VK_F8, m_prevF8);
        if (trigFpsKey || trigF8) {
            m_compactBadge = !m_compactBadge;
        }

        // Global quick-switch hotkeys (work even with menu closed, showing 2.8s toast)
        // F12=DFG, F9=2X, F10=3X, F11=4X, Shift+F10=5X, Shift+F11=6X
        const bool trigF12 = (m_menuVk != VK_F12 && m_fpsCounterVk != VK_F12) && rising(VK_F12, m_prevF12);
        const bool trigF9  = (m_menuVk != VK_F9  && m_fpsCounterVk != VK_F9)  && rising(VK_F9,  m_prevF9);
        const bool trigF10 = (m_menuVk != VK_F10 && m_fpsCounterVk != VK_F10) && rising(VK_F10, m_prevF10);
        const bool trigF11 = (m_menuVk != VK_F11 && m_fpsCounterVk != VK_F11) && rising(VK_F11, m_prevF11);
        const bool needShift = trigF10 || trigF11 || (m_menuOpen && !menuJustOpened);
        const bool shiftHeld = needShift && ((GetAsyncKeyState(VK_SHIFT) & 0x8000) != 0);

        int quickMode = cfg.selectedMode;
        if (trigF12) quickMode = MODE_DFG;
        if (trigF9)  quickMode = 2;
        if (trigF10) quickMode = shiftHeld ? 5 : 3;
        if (trigF11) quickMode = shiftHeld ? 6 : 4;
        if (quickMode != cfg.selectedMode) {
            cfg.selectedMode = quickMode;
            changed = true;
            m_toastUntilTick = GetTickCount64() + 2800ULL;
        }

        if (m_menuOpen && !menuJustOpened) {
            const int themeRowIdx = canLiveScale ? 4 : 3;
            const int numRowsNav  = canLiveScale ? 5 : 4;
            if (m_selectedRow >= numRowsNav) m_selectedRow = 0;
            if (rising(VK_UP, m_prevUp)) {
                commitTyping(changed);
                m_selectedRow = (m_selectedRow + numRowsNav - 1) % numRowsNav;
            }
            if (rising(VK_DOWN, m_prevDown)) {
                commitTyping(changed);
                m_selectedRow = (m_selectedRow + 1) % numRowsNav;
            }

            bool trigLeft   = rising(VK_LEFT,    m_prevLeft);
            bool trigRight  = rising(VK_RIGHT,   m_prevRight);
            bool trigEnter  = rising(VK_RETURN,  m_prevEnter);
            bool trigBksp   = rising(VK_BACK,    m_prevBksp);
            bool trigLClick = rising(VK_LBUTTON, m_prevLButton);

            auto applyLiveScaleOpt = [&](int opt) {
                const uint64_t nowMs = GetTickCount64();
                if (isRdna2) {
                    if (opt == 0) {
                        cfg.rdna2Int8 = 2;    // 100% BALANCED (Hybrid INT8 at 100% neural res)
                        cfg.neuralScale = 0;
                    } else if (opt == 1) {
                        cfg.rdna2Int8 = 3;    // 75% FAST
                        cfg.neuralScale = 75;
                    } else {
                        cfg.rdna2Int8 = 3;    // 50% FAST
                        cfg.neuralScale = 50;
                    }
                } else if (isRdna3) {
                    cfg.neuralScale = (opt == 0) ? 100 : ((opt == 1) ? 75 : 50);
                }
                changed = true;
                m_restartToastUntilTick = nowMs + 2800ULL;
                m_toastUntilTick = std::max(m_toastUntilTick, m_restartToastUntilTick);
            };

            // Direct mouse-click support across BOTH Modern TrueType layouts (exact dynamic hitboxes) AND Classic layout!
            if (trigLClick && gameHwnd) {
                POINT pt{};
                if (GetCursorPos(&pt) && ScreenToClient(gameHwnd, &pt)) {
                    int lx = pt.x - (int)OVERLAY_POS_X;
                    int ly = pt.y - (int)OVERLAY_POS_Y;
                    const int curTh = std::clamp(cfg.overlayTheme, 0, OVERLAY_THEME_COUNT - 1);
                    if (curTh != THEME_CLASSIC && m_hasModernHitMap) {
                        static const int kMfgVals[6] = {MODE_DFG, 2, 3, 4, 5, 6};
                        bool handled = false;
                        for (int i = 0; i < 6; i++) {
                            if (m_hitMap.mfgPill[i].hit(lx, ly)) {
                                commitTyping(changed);
                                m_selectedRow = 0;
                                if (cfg.selectedMode != kMfgVals[i]) { cfg.selectedMode = kMfgVals[i]; changed = true; }
                                handled = true; break;
                            }
                        }
                        if (!handled && m_hitMap.vrrRow.hit(lx, ly)) {
                            commitTyping(changed);
                            m_selectedRow = 1;
                            if (cfg.vrrMode == VRR_AUTO)      cfg.vrrMode = VRR_OFF;
                            else if (cfg.vrrMode == VRR_OFF)  cfg.vrrMode = VRR_MANUAL;
                            else                              cfg.vrrMode = VRR_AUTO;
                            if (cfg.vrrMode == VRR_MANUAL && cfg.vrrManualHz < 30 && detectedMonHz >= 30) cfg.vrrManualHz = detectedMonHz;
                            changed = true; handled = true;
                        }
                        if (!handled && m_hitMap.dfgRow.hit(lx, ly)) {
                            commitTyping(changed);
                            m_selectedRow = 2;
                            cfg.dfgAuto = !cfg.dfgAuto;
                            changed = true; handled = true;
                        }
                        if (!handled && canLiveScale) {
                            for (int i = 0; i < 3; i++) {
                                if (m_hitMap.modePill[i].hit(lx, ly)) {
                                    commitTyping(changed);
                                    m_selectedRow = 3;
                                    applyLiveScaleOpt(i);
                                    handled = true; break;
                                }
                            }
                        }
                        if (!handled && m_hitMap.themePrev.hit(lx, ly)) {
                            commitTyping(changed);
                            m_selectedRow = themeRowIdx;
                            cfg.overlayTheme = (curTh + OVERLAY_THEME_COUNT - 1) % OVERLAY_THEME_COUNT;
                            changed = true; handled = true;
                        }
                        if (!handled && m_hitMap.themeNext.hit(lx, ly)) {
                            commitTyping(changed);
                            m_selectedRow = themeRowIdx;
                            cfg.overlayTheme = (curTh + 1) % OVERLAY_THEME_COUNT;
                            changed = true; handled = true;
                        }
                        if (!handled && canLiveScale && m_hitMap.hdrBadge.hit(lx, ly)) {
                            commitTyping(changed);
                            m_selectedRow = 3;
                        }
                    } else {
                        const int themeY0 = canLiveScale ? 140 : 114;
                        if (ly >= 34 && ly < 58) {
                            int mClick = -1;
                            if      (lx >=  82 && lx < 148) mClick = MODE_DFG;
                            else if (lx >= 154 && lx < 208) mClick = 2;
                            else if (lx >= 214 && lx < 268) mClick = 3;
                            else if (lx >= 274 && lx < 328) mClick = 4;
                            else if (lx >= 334 && lx < 388) mClick = 5;
                            else if (lx >= 394 && lx < 448) mClick = 6;
                            if (mClick >= 0) {
                                commitTyping(changed);
                                m_selectedRow = 0;
                                if (cfg.selectedMode != mClick) { cfg.selectedMode = mClick; changed = true; }
                            }
                        } else if (ly >= 62 && ly < 86) {
                            commitTyping(changed);
                            m_selectedRow = 1;
                            if (cfg.vrrMode == VRR_AUTO)      cfg.vrrMode = VRR_OFF;
                            else if (cfg.vrrMode == VRR_OFF)  cfg.vrrMode = VRR_MANUAL;
                            else                              cfg.vrrMode = VRR_AUTO;
                            if (cfg.vrrMode == VRR_MANUAL && cfg.vrrManualHz < 30 && detectedMonHz >= 30) cfg.vrrManualHz = detectedMonHz;
                            changed = true;
                        } else if (ly >= 88 && ly < 112) {
                            commitTyping(changed);
                            m_selectedRow = 2;
                            cfg.dfgAuto = !cfg.dfgAuto;
                            changed = true;
                        } else if (canLiveScale && ly >= 114 && ly < 138) {
                            int rClick = -1;
                            if      (lx >=  82 && lx < 160) rClick = 0;
                            else if (lx >= 166 && lx < 232) rClick = 1;
                            else if (lx >= 238 && lx < 304) rClick = 2;
                            if (rClick >= 0) {
                                commitTyping(changed);
                                m_selectedRow = 3;
                                applyLiveScaleOpt(rClick);
                            }
                        } else if (ly >= themeY0 && ly < themeY0 + 24) {
                            if (lx >= 94 && lx < 136) {
                                commitTyping(changed);
                                m_selectedRow = themeRowIdx;
                                cfg.overlayTheme = (curTh + OVERLAY_THEME_COUNT - 1) % OVERLAY_THEME_COUNT;
                                changed = true;
                            } else if (lx >= 140 && lx < 304) {
                                commitTyping(changed);
                                m_selectedRow = themeRowIdx;
                                cfg.overlayTheme = (curTh + 1) % OVERLAY_THEME_COUNT;
                                changed = true;
                            }
                        } else if (canLiveScale && lx >= (int)m_lastHeaderPillX0 && lx < (int)m_lastHeaderPillX1 && ly >= 4 && ly < 28) {
                            commitTyping(changed);
                            m_selectedRow = 3;
                        }
                    }
                }
            }

            // Detect digit presses (top row '0'-'9' OR Numpad 0-9)
            int pressedDigit = -1;
            for (int d = 0; d <= 9; d++) {
                bool down = ((GetAsyncKeyState('0' + d) & 0x8000) != 0) ||
                            ((GetAsyncKeyState(VK_NUMPAD0 + d) & 0x8000) != 0);
                if (down && !m_prevDigit[d]) pressedDigit = d;
                m_prevDigit[d] = down;
            }

            if (m_selectedRow == 0) {
                // Row 0: MODE [DFG] [2X] [3X] [4X] [5X] [6X]
                static const int kOrder[6] = { MODE_DFG, 2, 3, 4, 5, 6 };
                int curIdx = 1;
                for (int i = 0; i < 6; i++) if (kOrder[i] == cfg.selectedMode) curIdx = i;
                if (trigLeft) {
                    cfg.selectedMode = kOrder[(curIdx + 5) % 6];
                    changed = true;
                } else if (trigRight) {
                    cfg.selectedMode = kOrder[(curIdx + 1) % 6];
                    changed = true;
                }
                if (pressedDigit == 1)      { cfg.selectedMode = MODE_DFG; changed = true; }
                else if (pressedDigit == 2) { cfg.selectedMode = 2; changed = true; }
                else if (pressedDigit == 3) { cfg.selectedMode = 3; changed = true; }
                else if (pressedDigit == 4) { cfg.selectedMode = 4; changed = true; }
                else if (pressedDigit == 5) { cfg.selectedMode = 5; changed = true; }
                else if (pressedDigit == 6) { cfg.selectedMode = 6; changed = true; }
            } else if (m_selectedRow == 1) {
                // Row 1: VRR CAP ([X] AUTO -> [ ] OFF (UNCAPPED) -> [ ] MAN <Hz>)
                if (trigEnter && !m_isTyping) {
                    if (cfg.vrrMode == VRR_AUTO)        cfg.vrrMode = VRR_OFF;
                    else if (cfg.vrrMode == VRR_OFF)    cfg.vrrMode = VRR_MANUAL;
                    else                                cfg.vrrMode = VRR_AUTO;
                    if (cfg.vrrMode == VRR_MANUAL && cfg.vrrManualHz < 30 && detectedMonHz >= 30) {
                        cfg.vrrManualHz = detectedMonHz;
                    }
                    m_isTyping = false; m_typingVal = 0; m_typingDigits = 0;
                    changed = true;
                } else if (trigEnter && m_isTyping) {
                    commitTyping(changed);
                } else if (cfg.vrrMode == VRR_MANUAL) {
                    int step = shiftHeld ? 10 : 1;
                    if (trigLeft) {
                        m_isTyping = false; m_typingDigits = 0;
                        cfg.vrrManualHz = std::clamp(cfg.vrrManualHz - step, 30, 600);
                        changed = true;
                    } else if (trigRight) {
                        m_isTyping = false; m_typingDigits = 0;
                        cfg.vrrManualHz = std::clamp(cfg.vrrManualHz + step, 30, 600);
                        changed = true;
                    }
                    if (pressedDigit >= 0) {
                        if (!m_isTyping) { m_isTyping = true; m_typingVal = 0; m_typingDigits = 0; }
                        if (m_typingDigits < 3) {
                            m_typingVal = m_typingVal * 10 + pressedDigit;
                            m_typingDigits++;
                            if (m_typingVal >= 30 && m_typingVal <= 600) {
                                cfg.vrrManualHz = m_typingVal;
                                changed = true;
                            }
                        }
                    } else if (trigBksp && m_isTyping) {
                        m_typingVal /= 10;
                        if (m_typingDigits > 0) m_typingDigits--;
                        if (m_typingDigits == 0) m_isTyping = false;
                        else if (m_typingVal >= 30 && m_typingVal <= 600) {
                            cfg.vrrManualHz = m_typingVal;
                            changed = true;
                        }
                    }
                }
            } else if (m_selectedRow == 2) {
                // Row 2: DFG TARGET ([X] AUTO FILL VRR vs [ ] TGT <FPS>)
                if (trigEnter && !m_isTyping) {
                    cfg.dfgAuto = !cfg.dfgAuto;
                    m_isTyping = false; m_typingVal = 0; m_typingDigits = 0;
                    changed = true;
                } else if (trigEnter && m_isTyping) {
                    commitTyping(changed);
                } else if (!cfg.dfgAuto) {
                    int step = shiftHeld ? 1 : 5;
                    if (trigLeft) {
                        m_isTyping = false; m_typingDigits = 0;
                        cfg.dfgTargetFps = std::clamp(cfg.dfgTargetFps - step, 40, 600);
                        changed = true;
                    } else if (trigRight) {
                        m_isTyping = false; m_typingDigits = 0;
                        cfg.dfgTargetFps = std::clamp(cfg.dfgTargetFps + step, 40, 600);
                        changed = true;
                    }
                    if (pressedDigit >= 0) {
                        if (!m_isTyping) { m_isTyping = true; m_typingVal = 0; m_typingDigits = 0; }
                        if (m_typingDigits < 3) {
                            m_typingVal = m_typingVal * 10 + pressedDigit;
                            m_typingDigits++;
                            if (m_typingVal >= 40 && m_typingVal <= 600) {
                                cfg.dfgTargetFps = m_typingVal;
                                changed = true;
                            }
                        }
                    } else if (trigBksp && m_isTyping) {
                        m_typingVal /= 10;
                        if (m_typingDigits > 0) m_typingDigits--;
                        if (m_typingDigits == 0) m_isTyping = false;
                        else if (m_typingVal >= 40 && m_typingVal <= 600) {
                            cfg.dfgTargetFps = m_typingVal;
                            changed = true;
                        }
                    }
                }
            } else if (canLiveScale && m_selectedRow == 3) {
                // Row 3 (RDNA 3 & RDNA 2): Dedicated live Neural Resolution switcher: [100%] / [75%] / [50%]
                const int curEffPct = (cfg.neuralScale == 50 || cfg.neuralScale == 75) ? cfg.neuralScale : autoFastPct;
                const int curOpt = isRdna2
                    ? ((cfg.rdna2Int8 == 3) ? ((curEffPct == 50) ? 2 : 1) : ((cfg.rdna2Int8 == 2) ? 0 : -1))
                    : ((cfg.neuralScale == 50) ? 2 : ((cfg.neuralScale == 75) ? 1 : 0));
                if (trigLeft) {
                    applyLiveScaleOpt((curOpt < 0) ? 0 : (curOpt + 2) % 3);
                } else if (trigRight || trigEnter) {
                    applyLiveScaleOpt((curOpt < 0) ? 0 : (curOpt + 1) % 3);
                } else if (pressedDigit == 1) {
                    applyLiveScaleOpt(0);
                } else if (pressedDigit == 2) {
                    applyLiveScaleOpt(1);
                } else if (pressedDigit == 3) {
                    applyLiveScaleOpt(2);
                }
            } else if (m_selectedRow == themeRowIdx) {
                // Dedicated live Overlay Theme selector (all GPUs, 0.0ms instant apply + saved to INI)
                int curTh = std::clamp(cfg.overlayTheme, 0, OVERLAY_THEME_COUNT - 1);
                if (trigLeft) {
                    cfg.overlayTheme = (curTh + OVERLAY_THEME_COUNT - 1) % OVERLAY_THEME_COUNT;
                    changed = true;
                } else if (trigRight || trigEnter) {
                    cfg.overlayTheme = (curTh + 1) % OVERLAY_THEME_COUNT;
                    changed = true;
                } else if (pressedDigit >= 1 && pressedDigit <= OVERLAY_THEME_COUNT) {
                    int nextTh = pressedDigit - 1;
                    if (cfg.overlayTheme != nextTh) { cfg.overlayTheme = nextTh; changed = true; }
                }
            }
        }

        if (changed) {
            m_toastUntilTick = GetTickCount64() + 2800ULL;
        }
        return changed;
    }

    bool shouldDraw() const {
        if (m_menuOpen || m_compactBadge || m_benchRecVisual) return true;
        return GetTickCount64() < m_toastUntilTick;
    }

    // Draws the overlay onto `backBuffer` (which must start and end in D3D12_RESOURCE_STATE_PRESENT).
    void drawOntoBackBuffer(
        ID3D12Device* dev,
        ID3D12GraphicsCommandList* cl,
        ID3D12Resource* backBuffer,
        const OverlaySettings& cfg,
        int activeMult,
        int detectedMonHz,
        bool fgActive,
        float baseFps,
        float outFps,
        float baseMs,
        float outMs,
        float jitterMs,
        float mlfgGpuMs = 0.0f,
        float gpuUtilPct = 0.0f,
        bool benchRec = false,
        double benchSec = 0.0,
        int backendArchGen = 0,
        bool telemetryEnabled = true,
        int collectLogState = 0,
        int activeRdna2Int8 = -1,
        int activeNeuralScalePct = 0,
        int knownTransferFunc = -1,
        int hudStatus = 0)
    {
        m_benchRecVisual = benchRec;
        if (!dev || !cl || !backBuffer || !shouldDraw()) return;

        D3D12_RESOURCE_DESC bbDesc = backBuffer->GetDesc();
        m_lastDispW = (uint32_t)bbDesc.Width;
        if (bbDesc.Width < OVERLAY_POS_X + OVERLAY_MAX_W + 4 || bbDesc.Height < OVERLAY_POS_Y + OVERLAY_MAX_H + 4) return;

        DXGI_FORMAT uavFmt = stripSrgb(bbDesc.Format);
        if (!isSupportedUavFormat(uavFmt)) return;

        if (!ensureResources(dev, uavFmt)) return;

        const uint64_t nowTick = GetTickCount64();
        const bool isRdna2 = (backendArchGen == 2 || backendArchGen == 28 || backendArchGen == 29 || backendArchGen == 30);
        const bool isRdna3 = (backendArchGen == 3);
        const bool canLiveScale = isRdna2 || isRdna3;
        const int liveInt8 = (activeRdna2Int8 >= 0) ? activeRdna2Int8
                           : (backendArchGen == 30 ? 3 : (backendArchGen == 29 ? 2 : (backendArchGen == 28 ? 1 : 0)));
        const int selInt8  = std::clamp(cfg.rdna2Int8, 0, 3);
        const int autoFastPct  = (m_lastDispW >= 3200u) ? 50 : 75;
        const int effScalePct  = (cfg.neuralScale == 50 || cfg.neuralScale == 75) ? cfg.neuralScale : autoFastPct;
        const bool pendingRestart   = false; // Live zero-restart neural scale & profile hot-swap on RDNA 3 & RDNA 2!
        const bool showLogToast      = (nowTick < m_logFeedUntilTick) && (m_logFeedResult == 1 || m_logFeedResult == 2 || m_logFeedResult == 3);
        const bool showBenchToast    = !showLogToast && (nowTick < m_benchFeedUntilTick) && (m_benchFeedState == 1 || m_benchFeedState == 2);
        const bool showLiveProfToast = !showLogToast && !showBenchToast && canLiveScale && (nowTick < m_restartToastUntilTick);
        const bool compact = !m_menuOpen;
        const int  themeIdx = std::clamp(cfg.overlayTheme, 0, OVERLAY_THEME_COUNT - 1);
        const int  themeRowIdx = canLiveScale ? 4 : 3;
        UINT pw = compact
            ? ((showLogToast || showBenchToast || showLiveProfToast) ? 448u
              : (benchRec ? 416u
              : (fgActive ? ((cfg.selectedMode == MODE_DFG) ? 448u : 400u) : 368u)))
            : OVERLAY_MAX_W;
        UINT ph = compact ? 32u : (canLiveScale ? 332u : 306u);

        const uint32_t liveScaleOpt = isRdna2
            ? ((selInt8 == 2) ? 0u : ((selInt8 == 3) ? ((effScalePct == 50) ? 2u : 1u) : 3u))
            : (isRdna3
                ? ((cfg.neuralScale == 50) ? 2u : ((cfg.neuralScale == 75) ? 1u : 0u))
                : 3u);
        const char* profShort = isRdna2
            ? ((liveScaleOpt == 0u) ? "100% BAL"
             : ((liveScaleOpt == 1u) ? "75% FAST"
             : ((liveScaleOpt == 2u) ? "50% FAST"
             : ((selInt8 == 1) ? "INI:QLT" : "INI:NAT"))))
            : (isRdna3
                ? ((liveScaleOpt == 0u) ? "100% NAT"
                 : ((liveScaleOpt == 1u) ? "75% BAL" : "50% FAST"))
                : ((backendArchGen == 4) ? "RDNA4 FP8" : "NATIVE"));

        const int effHz = (cfg.vrrMode == VRR_AUTO) ? (detectedMonHz > 0 ? detectedMonHz : 144) : cfg.vrrManualHz;
        const int vrrOutInt = (cfg.vrrMode == VRR_OFF) ? 0 : (int)std::lround((double)effHz * 0.965);
        const int dispMonHz = detectedMonHz > 0 ? detectedMonHz : effHz;

        // Modern TrueType + Analytical-SDF path (Themes 1..4: Fluent, Tactical, Minimal, Compact)
        bool uploadUiTex = false;
        UINT uploadDirtyY0 = 0u, uploadDirtyY1 = 0u;
        UINT uploadHdrY0 = 0u, uploadHdrY1 = 0u;
        if (themeIdx != THEME_CLASSIC) {
            const char* modernModeTag = isRdna2
                ? ((liveScaleOpt == 0u) ? "Balanced"
                 : ((liveScaleOpt == 1u) ? "Fast 75%"
                 : ((liveScaleOpt == 2u) ? "Fast 50%"
                 : ((selInt8 == 1) ? "INI Quality" : "INI Native"))))
                : ((liveScaleOpt == 0u) ? "Native"
                 : ((liveScaleOpt == 1u) ? "Balanced 75%" : "Fast 50%"));
            char modernBadge[40] = {};
            if (isRdna2)      snprintf(modernBadge, sizeof(modernBadge), "RDNA2 \x03 %s", modernModeTag);
            else if (isRdna3) snprintf(modernBadge, sizeof(modernBadge), "RDNA3 \x03 %s", modernModeTag);
            else if (backendArchGen == 4) snprintf(modernBadge, sizeof(modernBadge), "RDNA4 \x03 FP8");
            else              snprintf(modernBadge, sizeof(modernBadge), "Native");

            ModernRenderParams mp{};
            mp.themeId = themeIdx;
            mp.compact = compact;
            mp.fgActive = fgActive;
            mp.canLiveScale = canLiveScale;
            mp.isRdna3 = isRdna3;
            mp.isRdna2 = isRdna2;
            mp.telemetryEnabled = telemetryEnabled;
            mp.benchRec = benchRec;
            mp.benchSec = benchSec;
            mp.selectedMode = cfg.selectedMode;
            mp.activeMult = activeMult;
            mp.selectedRow = m_selectedRow;
            mp.vrrMode = cfg.vrrMode;
            mp.vrrManualHz = cfg.vrrManualHz;
            mp.effHz = effHz;
            mp.dispMonHz = dispMonHz;
            mp.vrrOutInt = vrrOutInt;
            mp.dfgAuto = cfg.dfgAuto;
            mp.dfgTargetFps = cfg.dfgTargetFps;
            mp.isTyping = m_isTyping;
            mp.typingVal = m_typingVal;
            mp.liveScaleOpt = (int)liveScaleOpt;
            mp.selRdna2Int8 = selInt8;
            mp.baseFps = baseFps;
            mp.outFps = outFps;
            mp.baseMs = baseMs;
            mp.outMs = outMs;
            mp.jitterMs = jitterMs;
            mp.mlfgGpuMs = mlfgGpuMs;
            mp.gpuUtilPct = gpuUtilPct;
            mp.hudStatus = hudStatus;
            mp.collectLogState = collectLogState;
            mp.showLogToast = showLogToast;
            mp.logFeedResult = m_logFeedResult;
            mp.logFeedFolder = m_logFeedFolder;
            mp.showBenchToast = showBenchToast;
            mp.benchFeedState = m_benchFeedState;
            mp.showLiveProfToast = showLiveProfToast;
            mp.archBadge = modernBadge;
            mp.modeTag = modernModeTag;
            mp.menuKeyLabel = m_menuKeyLabel;
            mp.fpsKeyLabel = m_fpsKeyLabel;

            const uint64_t ctrlHash = computeModernCtrlHash(mp);
            const uint64_t fullHash = computeModernUiHash(mp, ctrlHash);
            const bool ctrlChanged = (!m_uiValid || ctrlHash != m_lastUiCtrlHash);
            const bool statDue     = (fullHash != m_lastUiHash) && ((nowTick - m_lastUiUploadTick) >= 250ULL);
            if (ctrlChanged || statDue) {
                m_modernCanvas.render(mp, m_cachedModernW, m_cachedModernH, m_hitMap,
                                      !ctrlChanged, uploadDirtyY0, uploadDirtyY1,
                                      &uploadHdrY0, &uploadHdrY1);
                m_hasModernHitMap = !compact;
                m_lastUiCtrlHash = ctrlHash;
                m_lastUiHash = fullHash;
                m_lastUiUploadTick = nowTick;
                m_uiValid = true;
                uploadUiTex = (uploadDirtyY1 > uploadDirtyY0) || (uploadHdrY1 > uploadHdrY0);
            }
            pw = std::min<UINT>(m_cachedModernW, OVERLAY_MAX_W);
            ph = std::min<UINT>(m_cachedModernH, OVERLAY_MAX_H);
        } else {
            m_hasModernHitMap = false;
        }

        OverlayCB cb = {};
        cb.panelW = pw;
        cb.panelH = ph;
        cb.selectedMode = (uint32_t)cfg.selectedMode;
        cb.compactMode = compact ? 1u : 0u;
        cb.transferMode = detectTransferMode(bbDesc.Format, knownTransferFunc);
        cb.numRows = compact ? 1u : (canLiveScale ? 13u : 12u);
        cb.selectedRow = (uint32_t)m_selectedRow;
        cb.activeMult = (uint32_t)activeMult;
        cb.telemetryEnabled = telemetryEnabled ? 1u : 0u;
        cb.headerPillFlags =
            (canLiveScale ? 4u : 0u) |
            ((liveScaleOpt & 3u) << 5u) |
            (((uint32_t)themeIdx & 15u) << 8u);
        memset(cb.textPacked, ' ', sizeof(cb.textPacked));

        char line[96];
        if (themeIdx != THEME_CLASSIC) {
            // Modern TrueType canvas already rendered & composited via g_uiTex SRV (no 5x7 text packing needed)
        } else if (compact) {
            char msBuf[16];
            if (mlfgGpuMs >= 10.0f)      snprintf(msBuf, sizeof(msBuf), "%.1fms", mlfgGpuMs);
            else if (mlfgGpuMs > 0.05f)  snprintf(msBuf, sizeof(msBuf), "%.2fms", mlfgGpuMs);
            else                         snprintf(msBuf, sizeof(msBuf), "--ms");

            if (showLogToast) {
                if (m_logFeedResult == 2) {
                    snprintf(line, sizeof(line), "LOG SAVED: %.24s", m_logFeedFolder[0] ? m_logFeedFolder : "GAME DIR");
                } else if (m_logFeedResult == 3) {
                    snprintf(line, sizeof(line), "LOG FAILED");
                } else {
                    snprintf(line, sizeof(line), "COLLECTING LOG...");
                }
            } else if (showBenchToast) {
                if (m_benchFeedState == 1) {
                    snprintf(line, sizeof(line), "BENCHMARK STARTED [F7 STOP]");
                } else {
                    snprintf(line, sizeof(line), "BENCHMARK SAVED (CSV+REPORT)");
                }
            } else if (showLiveProfToast) {
                snprintf(line, sizeof(line), "%s MODE: %s (LIVE)", isRdna3 ? "RDNA3" : "RDNA2", profShort);
            } else if (benchRec) {
                int sec = (int)benchSec;
                if (fgActive) {
                    snprintf(line, sizeof(line), "REC %02d:%02d | %dX %3.0f->%3.0f | %s", sec / 60, sec % 60, activeMult, baseFps, outFps, msBuf);
                } else {
                    snprintf(line, sizeof(line), "REC %02d:%02d | OFF %3.0f FPS", sec / 60, sec % 60, baseFps);
                }
            } else if (fgActive) {
                if (cfg.selectedMode == MODE_DFG) {
                    snprintf(line, sizeof(line), "DFG %dX | %3.0f->%3.0f FPS | MLFG %s", activeMult, baseFps, outFps, msBuf);
                } else {
                    snprintf(line, sizeof(line), "%dX | %3.0f->%3.0f FPS | MLFG %s", activeMult, baseFps, outFps, msBuf);
                }
            } else {
                snprintf(line, sizeof(line), "FG OFF | %3.0f FPS | MLFG --ms", baseFps);
            }
            writeRow(cb, 0, line);
        } else {
            // Row 0: Left title + right-aligned architecture/status badge
            char hdrBtn[32];
            if (isRdna2)      snprintf(hdrBtn, sizeof(hdrBtn), "RDNA2 %s", profShort);
            else if (isRdna3) snprintf(hdrBtn, sizeof(hdrBtn), "RDNA3 %s", profShort);
            else              snprintf(hdrBtn, sizeof(hdrBtn), "%s", profShort);
            char hdrLine[81];
            memset(hdrLine, ' ', 80);
            hdrLine[80] = '\0';
            const char* title = "NOEXCUSE";
            memcpy(hdrLine, title, strlen(title));
            const size_t blen = strlen(hdrBtn);
            const size_t bcol = (blen <= 23u) ? (40u - blen) : 17u;
            const size_t cpy  = std::min<size_t>(blen, 40u - bcol);
            memcpy(hdrLine + bcol, hdrBtn, cpy);
            writeRow(cb, 0, hdrLine);

            uint32_t pillX0 = 14u + (uint32_t)bcol * 12u - 7u;
            uint32_t pillX1 = 502u;
            cb.headerPillX0 = pillX0;
            cb.headerPillX1 = pillX1;
            cb.headerPillFlags =
                (canLiveScale ? 4u : 0u) |
                ((liveScaleOpt & 3u) << 5u) |
                (((uint32_t)themeIdx & 15u) << 8u);
            m_lastHeaderPillX0 = pillX0;
            m_lastHeaderPillX1 = pillX1;
            writeRow(cb, 1, "MFG : [DFG] [2X] [3X] [4X] [5X] [6X]");

            if (cfg.vrrMode == VRR_AUTO) {
                snprintf(line, sizeof(line), "VRR : [X] AUTO %3dHZ (%3d FPS)", effHz, vrrOutInt);
            } else if (cfg.vrrMode == VRR_OFF) {
                snprintf(line, sizeof(line), "VRR : [ ] OFF  (UNCAPPED MAX)");
            } else if (m_isTyping && m_selectedRow == 1) {
                snprintf(line, sizeof(line), "VRR : [ ] MAN  [%d_] HZ", m_typingVal);
            } else {
                snprintf(line, sizeof(line), "VRR : [ ] MAN <%3dHZ> (%3d FPS)", cfg.vrrManualHz, vrrOutInt);
            }
            writeRow(cb, 2, line);

            if (cfg.dfgAuto) {
                if (cfg.vrrMode == VRR_OFF) {
                    int autoOutInt = (int)(((detectedMonHz >= 30 ? (double)detectedMonHz : (double)effHz) * 0.965) + 0.5);
                    snprintf(line, sizeof(line), "DFG : [X] AUTO SCALE %3d FPS", autoOutInt);
                } else {
                    snprintf(line, sizeof(line), "DFG : [X] AUTO FILL %3d FPS", vrrOutInt);
                }
            } else if (m_isTyping && m_selectedRow == 2) {
                snprintf(line, sizeof(line), "DFG : [ ] TGT  [%d_] FPS", m_typingVal);
            } else {
                snprintf(line, sizeof(line), "DFG : [ ] TGT <%3d FPS>", cfg.dfgTargetFps);
            }
            writeRow(cb, 3, line);

            // Row 4 (RDNA 3 & RDNA 2): Always-visible glowing [100%] [75%] [50%] live profile switcher!
            uint32_t rOff = 0u;
            if (canLiveScale) {
                const char* rTag = isRdna2
                    ? ((liveScaleOpt == 0u) ? "BALANCED"
                     : ((liveScaleOpt == 1u) ? "FAST 75%"
                     : ((liveScaleOpt == 2u) ? "FAST 50%"
                     : ((selInt8 == 1) ? "INI:QLT" : "INI:NAT"))))
                    : ((liveScaleOpt == 0u) ? "NATIVE"
                     : ((liveScaleOpt == 1u) ? "BAL 75%" : "FAST 50%"));
                snprintf(line, sizeof(line), "MODE: [100%%] [75%%] [50%%]  %s", rTag);
                writeRow(cb, 4, line);
                rOff = 1u;
            }

            // Live Overlay Theme switcher (all GPUs — 0=CLASSIC saved, 1..4 modern TrueType layouts)
            snprintf(line, sizeof(line), "THEME: [<] %9s [>]  %d/%d %s",
                overlayThemeDisplay9(themeIdx), themeIdx + 1, OVERLAY_THEME_COUNT, overlayThemeTag(themeIdx));
            writeRow(cb, 4u + rOff, line);

            if (fgActive) {
                const float realMult = (baseFps > 1.0f && outFps > 1.0f) ? (outFps / baseFps) : 0.0f;
                const char* hudTag = (hudStatus == 1) ? "OK" : (hudStatus == 2 ? "FBCK" : (hudStatus == 4 ? "FIX" : (hudStatus == 3 ? "CHK" : "OFF")));
                snprintf(line, sizeof(line), "BASE: %5.1f FPS   |  %5.1f MS", baseFps, baseMs);
                writeRow(cb, 5u + rOff, line);
                snprintf(line, sizeof(line), "OUT : %5.1f FPS   |  %.2fX [%dX]  %4.1fMS", outFps, realMult, activeMult, outMs);
                writeRow(cb, 6u + rOff, line);
                snprintf(line, sizeof(line), "JIT : %5.2f MS    |  GPU : %3.0f%%", jitterMs, gpuUtilPct);
                writeRow(cb, 7u + rOff, line);
                if (mlfgGpuMs > 0.05f) {
                    snprintf(line, sizeof(line), "MLFG: %5.2f MS    |  HUD:%-4s  %3dHZ", mlfgGpuMs, hudTag, dispMonHz);
                } else {
                    snprintf(line, sizeof(line), "MLFG:   --  MS    |  HUD:%-4s  %3dHZ", hudTag, dispMonHz);
                }
                writeRow(cb, 8u + rOff, line);
            } else {
                snprintf(line, sizeof(line), "STAT: FG OFF      |  %5.1f FPS", baseFps);
                writeRow(cb, 5u + rOff, line);
                if (cfg.selectedMode == MODE_DFG) {
                    snprintf(line, sizeof(line), "NEXT: DFG AUTO    |  %3d FPS", cfg.dfgAuto ? vrrOutInt : cfg.dfgTargetFps);
                } else {
                    snprintf(line, sizeof(line), "NEXT: FIXED %dX    |  FRAME GEN", cfg.selectedMode);
                }
                writeRow(cb, 6u + rOff, line);
                snprintf(line, sizeof(line), "GPU : %3.0f%%        |  MON : %3d HZ", gpuUtilPct, dispMonHz);
                writeRow(cb, 7u + rOff, line);
                if (benchRec) {
                    int sec = (int)benchSec;
                    snprintf(line, sizeof(line), "REC : %02d:%02d LIVE  |  [F7] SAVE", sec / 60, sec % 60);
                } else {
                    snprintf(line, sizeof(line), "REC : [F7] BENCH  |  CSV EXPORT");
                }
                writeRow(cb, 8u + rOff, line);
            }

            if (canLiveScale && m_selectedRow == 3) {
                if (isRdna3) {
                    writeRow(cb, 9u + rOff, "[L/R/1-3] RDNA3 MODE: [100%] NATIVE  [75%] BALANCED  [50%] FAST");
                } else {
                    writeRow(cb, 9u + rOff, "[L/R/1-3] RDNA2 MODE: [100%] BALANCED  [75%] FAST 75%  [50%] FAST 50%");
                }
            } else if (m_selectedRow == themeRowIdx) {
                writeRow(cb, 9u + rOff, "[L/R/1-5] THEME: 1:CLASSIC 2:FLUENT 3:TACTICAL 4:MINIMAL 5:COMPACT");
            } else {
                writeRow(cb, 9u + rOff, "[UP/DN] ROW  [ENTER] SELECT/TOGGLE  [L/R] ADJUST");
            }
            snprintf(line, sizeof(line), "[1-6] MFG  [%s] FPS HUD  [F6] COLLECT LOG  [F7] BENCH  [SHIFT] STEP", m_fpsKeyLabel);
            writeRow(cb, 10u + rOff, line);
            {
                char bot[96];
                memset(bot, ' ', 80);
                bot[80] = '\0';
                char leftTxt[80];
                snprintf(leftTxt, sizeof(leftTxt), "[F12]DFG [F9-11]2-4X [SH+F10/11]5/6X [%s]HIDE", m_menuKeyLabel);
                size_t llen = std::min<size_t>(strlen(leftTxt), 50u);
                memcpy(bot, leftTxt, llen);
                if (showLogToast || showBenchToast || collectLogState == 1) {
                    char rightBuf[32];
                    if (showLogToast) {
                        if (m_logFeedResult == 2) {
                            snprintf(rightBuf, sizeof(rightBuf), "LOG SAVED: %.16s", m_logFeedFolder[0] ? m_logFeedFolder : "GAME DIR");
                        } else if (m_logFeedResult == 3) {
                            snprintf(rightBuf, sizeof(rightBuf), "LOG FAILED");
                        } else {
                            snprintf(rightBuf, sizeof(rightBuf), "SAVING LOG...");
                        }
                    } else if (showBenchToast) {
                        snprintf(rightBuf, sizeof(rightBuf), (m_benchFeedState == 1) ? "BENCH REC STARTED" : "BENCHMARK SAVED!");
                    } else {
                        snprintf(rightBuf, sizeof(rightBuf), "SAVING LOG...");
                    }
                    size_t rlen = strlen(rightBuf);
                    size_t rcol = (rlen < 80u && (80u - rlen) >= 52u) ? (80u - rlen) : 52u;
                    size_t cpy  = std::min<size_t>(rlen, 80u - rcol);
                    memcpy(bot + rcol, rightBuf, cpy);
                }
                writeRow(cb, 11u + rOff, bot);
            }
        }

        const UINT cbSlot = (m_cbSlotIdx++) % CB_SLOTS;
        const UINT cbOffset = cbSlot * CB_STRIDE;
        memcpy(m_cbMapped + cbOffset, &cb, sizeof(cb));

        // 0. If Modern TrueType canvas changed on CPU, upload ONLY the dirty band(s) into m_uiTex
        if (uploadUiTex && m_uiTex && m_uiUpload && m_uiMapped && m_modernCanvas.rgbaData()) {
            const UINT dy0 = std::min<UINT>(uploadDirtyY0, ph);
            const UINT dy1 = std::min<UINT>(uploadDirtyY1, ph);
            const UINT hy0 = std::min<UINT>(uploadHdrY0, ph);
            const UINT hy1 = std::min<UINT>(uploadHdrY1, ph);
            if (dy1 > dy0 || hy1 > hy0) {
                const UINT slot = (m_uiRingIdx++) % UI_RING_SLOTS;
                const UINT64 slotOff = (UINT64)slot * m_uiSlotStride;
                const uint8_t* srcRgba = m_modernCanvas.rgbaData();
                const UINT rowBytes = pw * 4u;
                uint8_t* dstPtr = m_uiMapped + slotOff;
                for (UINT y = dy0; y < dy1; y++) {
                    memcpy(dstPtr + (size_t)y * (size_t)m_uiFp.Footprint.RowPitch,
                           srcRgba + (size_t)y * (size_t)rowBytes, rowBytes);
                }
                for (UINT y = hy0; y < hy1; y++) {
                    memcpy(dstPtr + (size_t)y * (size_t)m_uiFp.Footprint.RowPitch,
                           srcRgba + (size_t)y * (size_t)rowBytes, rowBytes);
                }
                D3D12_RESOURCE_BARRIER ub0{};
                ub0.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                ub0.Transition = {m_uiTex, 0, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST};
                cl->ResourceBarrier(1, &ub0);

                D3D12_TEXTURE_COPY_LOCATION uiDst{}; uiDst.pResource = m_uiTex; uiDst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
                D3D12_TEXTURE_COPY_LOCATION uiSrc{}; uiSrc.pResource = m_uiUpload; uiSrc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
                uiSrc.PlacedFootprint = m_uiFp;
                uiSrc.PlacedFootprint.Offset = slotOff;
                if (dy1 > dy0) {
                    D3D12_BOX uiBox = {0, dy0, 0, pw, dy1, 1};
                    cl->CopyTextureRegion(&uiDst, 0, dy0, 0, &uiSrc, &uiBox);
                }
                if (hy1 > hy0) {
                    D3D12_BOX hdrBox = {0, hy0, 0, pw, hy1, 1};
                    cl->CopyTextureRegion(&uiDst, 0, hy0, 0, &uiSrc, &hdrBox);
                }

                D3D12_RESOURCE_BARRIER ub1{};
                ub1.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
                ub1.Transition = {m_uiTex, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE};
                cl->ResourceBarrier(1, &ub1);
            }
        }

        // 1. Copy region from backBuffer (PRESENT -> COPY_SOURCE) into m_patchTex
        D3D12_RESOURCE_BARRIER b1[2] = {};
        b1[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b1[0].Transition = {backBuffer, 0, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_SOURCE};
        b1[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b1[1].Transition = {m_patchTex, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST};
        cl->ResourceBarrier(2, b1);

        D3D12_TEXTURE_COPY_LOCATION dstLoc = {}; dstLoc.pResource = m_patchTex; dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_TEXTURE_COPY_LOCATION srcLoc = {}; srcLoc.pResource = backBuffer; srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        D3D12_BOX srcBox = {OVERLAY_POS_X, OVERLAY_POS_Y, 0, OVERLAY_POS_X + pw, OVERLAY_POS_Y + ph, 1};
        cl->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, &srcBox);

        // 2. Dispatch overlay compute shader onto m_patchTex
        D3D12_RESOURCE_BARRIER b2 = {};
        b2.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b2.Transition = {m_patchTex, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        cl->ResourceBarrier(1, &b2);

        ID3D12DescriptorHeap* heaps[] = {m_descHeap};
        cl->SetDescriptorHeaps(1, heaps);
        cl->SetComputeRootSignature(m_rootSig);
        cl->SetPipelineState(m_pso);
        cl->SetComputeRootConstantBufferView(0, m_cbGpuVa + cbOffset);
        cl->SetComputeRootDescriptorTable(1, m_descHeap->GetGPUDescriptorHandleForHeapStart());
        cl->Dispatch((pw + 7u) / 8u, (ph + 7u) / 8u, 1u);

        // 3. Copy rendered overlay patch back into backBuffer and restore states
        D3D12_RESOURCE_BARRIER b3[2] = {};
        b3[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b3[0].Transition = {m_patchTex, 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE};
        b3[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b3[1].Transition = {backBuffer, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST};
        cl->ResourceBarrier(2, b3);

        D3D12_BOX patchBox = {0, 0, 0, pw, ph, 1};
        cl->CopyTextureRegion(&srcLoc, OVERLAY_POS_X, OVERLAY_POS_Y, 0, &dstLoc, &patchBox);

        D3D12_RESOURCE_BARRIER b4[2] = {};
        b4[0].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b4[0].Transition = {m_patchTex, 0, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS};
        b4[1].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b4[1].Transition = {backBuffer, 0, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT};
        cl->ResourceBarrier(2, b4);
    }

private:
    static constexpr UINT CB_STRIDE = 1280u;
    static constexpr UINT CB_SLOTS  = 64u;
    static constexpr UINT UI_RING_SLOTS = 8u;
    static_assert(sizeof(OverlayCB) <= CB_STRIDE, "OverlayCB exceeds CB_STRIDE");

    ID3D12Device* m_dev = nullptr;
    DXGI_FORMAT m_patchFmt = DXGI_FORMAT_UNKNOWN;
    ID3D12RootSignature* m_rootSig = nullptr;
    ID3D12PipelineState* m_pso = nullptr;
    ID3D12DescriptorHeap* m_descHeap = nullptr;
    ID3D12Resource* m_patchTex = nullptr;
    ID3D12Resource* m_uiTex = nullptr;
    ID3D12Resource* m_uiUpload = nullptr;
    uint8_t*        m_uiMapped = nullptr;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT m_uiFp{};
    UINT64          m_uiSlotStride = 0;
    UINT            m_uiRingIdx = 0;
    bool            m_uiValid = false;
    uint64_t        m_lastUiHash = 0;
    uint64_t        m_lastUiCtrlHash = 0;
    uint64_t        m_lastUiUploadTick = 0;
    UINT            m_cachedModernW = OVERLAY_MAX_W;
    UINT            m_cachedModernH = 368u;
    ModernOverlayCanvas m_modernCanvas;
    UiHitMap        m_hitMap{};
    bool            m_hasModernHitMap = false;

    ID3D12Resource* m_cbUpload = nullptr;
    uint8_t*        m_cbMapped = nullptr;
    D3D12_GPU_VIRTUAL_ADDRESS m_cbGpuVa = 0;
    UINT            m_cbSlotIdx = 0;
    uint64_t        m_lastPollTick = 0;
    uint64_t        m_initFailTick = 0;

    static uint64_t computeModernCtrlHash(const ModernRenderParams& p) {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        auto mixStr = [&](const char* s) {
            if (!s) return;
            for (const unsigned char* q = (const unsigned char*)s; *q; ++q) mix(*q);
            mix(0xFFu);
        };
        mix((uint64_t)p.themeId);
        mix((uint64_t)(p.compact ? 1 : 0) | ((uint64_t)(p.fgActive ? 2 : 0)) | ((uint64_t)(p.canLiveScale ? 4 : 0)) |
            ((uint64_t)(p.isRdna3 ? 8 : 0)) | ((uint64_t)(p.isRdna2 ? 16 : 0)) | ((uint64_t)(p.telemetryEnabled ? 32 : 0)) |
            ((uint64_t)(p.benchRec ? 64 : 0)) | ((uint64_t)(p.dfgAuto ? 128 : 0)) | ((uint64_t)(p.isTyping ? 256 : 0)) |
            ((uint64_t)(p.showLogToast ? 512 : 0)) | ((uint64_t)(p.showLiveProfToast ? 1024 : 0)) |
            ((uint64_t)(p.showBenchToast ? 2048 : 0)));
        mix((uint64_t)p.benchFeedState);
        mix((uint64_t)p.selectedMode);
        mix((uint64_t)p.activeMult);
        mix((uint64_t)p.selectedRow);
        mix((uint64_t)p.vrrMode);
        mix((uint64_t)p.vrrManualHz);
        mix((uint64_t)p.effHz);
        mix((uint64_t)p.dispMonHz);
        mix((uint64_t)p.vrrOutInt);
        mix((uint64_t)p.dfgTargetFps);
        mix((uint64_t)p.typingVal);
        mix((uint64_t)p.liveScaleOpt);
        mix((uint64_t)p.selRdna2Int8);
        mix((uint64_t)p.collectLogState);
        mix((uint64_t)p.logFeedResult);
        mixStr(p.archBadge);
        mixStr(p.modeTag);
        mixStr(p.logFeedFolder);
        mixStr(p.menuKeyLabel);
        mixStr(p.fpsKeyLabel);
        return h;
    }

    static uint64_t computeModernUiHash(const ModernRenderParams& p, uint64_t ctrlHash) {
        uint64_t h = ctrlHash;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix((uint64_t)(int)p.benchSec);
        mix((uint64_t)(int)lroundf(p.baseFps * 10.0f));
        mix((uint64_t)(int)lroundf(p.outFps * 10.0f));
        mix((uint64_t)(int)lroundf(p.baseMs * 10.0f));
        mix((uint64_t)(int)lroundf(p.outMs * 10.0f));
        mix((uint64_t)(int)lroundf(p.jitterMs * 100.0f));
        mix((uint64_t)(int)lroundf(p.mlfgGpuMs * 100.0f));
        mix((uint64_t)(int)lroundf(p.gpuUtilPct));
        mix((uint64_t)p.hudStatus);
        return h;
    }

    static DXGI_FORMAT stripSrgb(DXGI_FORMAT f) {
        if (f == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || f == DXGI_FORMAT_R8G8B8A8_TYPELESS) return DXGI_FORMAT_R8G8B8A8_UNORM;
        if (f == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB || f == DXGI_FORMAT_B8G8R8A8_TYPELESS) return DXGI_FORMAT_B8G8R8A8_UNORM;
        if (f == DXGI_FORMAT_R10G10B10A2_TYPELESS) return DXGI_FORMAT_R10G10B10A2_UNORM;
        if (f == DXGI_FORMAT_R16G16B16A16_TYPELESS) return DXGI_FORMAT_R16G16B16A16_FLOAT;
        return f;
    }
    static bool isSupportedUavFormat(DXGI_FORMAT f) {
        return f == DXGI_FORMAT_R8G8B8A8_UNORM || f == DXGI_FORMAT_B8G8R8A8_UNORM ||
               f == DXGI_FORMAT_R10G10B10A2_UNORM || f == DXGI_FORMAT_R16G16B16A16_FLOAT;
    }
    static uint32_t detectTransferMode(DXGI_FORMAT f, int knownTransferFunc = -1) {
        if (f == DXGI_FORMAT_R16G16B16A16_FLOAT || f == DXGI_FORMAT_R16G16B16A16_TYPELESS) return 2u;
        if (knownTransferFunc == 0) return 0u; // Explicit SDR (including 10-bit SDR R10G10B10A2_UNORM!)
        if (knownTransferFunc == 1) return 1u; // Explicit HDR10 PQ
        if (knownTransferFunc == 2) return 2u; // Explicit scRGB
        if (f == DXGI_FORMAT_R10G10B10A2_UNORM || f == DXGI_FORMAT_R10G10B10A2_TYPELESS) return 1u;
        return 0u;
    }
    static void writeRow(OverlayCB& cb, uint32_t row, const char* s) {
        if (row >= 13u || !s) return;
        uint8_t* dst = (uint8_t*)cb.textPacked + row * 80u;
        for (uint32_t i = 0; i < 80u && s[i] != '\0'; i++) {
            char c = s[i];
            if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
            if ((uint8_t)c < 32u || (uint8_t)c >= 128u) c = ' ';
            dst[i] = (uint8_t)c;
        }
    }

    bool ensureResources(ID3D12Device* dev, DXGI_FORMAT uavFmt) {
        if (m_dev == dev && m_patchFmt == uavFmt && m_pso && m_patchTex && m_uiTex && m_uiUpload && m_uiMapped && m_cbUpload && m_cbMapped) return true;
        uint64_t now = GetTickCount64();
        if (m_initFailTick != 0 && now >= m_initFailTick && (now - m_initFailTick) < 2000ULL) return false;
        releaseGpu();
        m_dev = dev;

        D3D12_DESCRIPTOR_RANGE ranges[2] = {};
        ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
        ranges[0].NumDescriptors = 1;
        ranges[0].BaseShaderRegister = 0;
        ranges[0].RegisterSpace = 0;
        ranges[0].OffsetInDescriptorsFromTableStart = 0;
        ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
        ranges[1].NumDescriptors = 1;
        ranges[1].BaseShaderRegister = 0;
        ranges[1].RegisterSpace = 0;
        ranges[1].OffsetInDescriptorsFromTableStart = 1;

        D3D12_ROOT_PARAMETER params[2] = {};
        params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        params[0].Descriptor = {0, 0};
        params[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[1].DescriptorTable = {2, ranges};
        params[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;

        D3D12_ROOT_SIGNATURE_DESC rsd = {};
        rsd.NumParameters = 2;
        rsd.pParameters = params;
        ID3DBlob* sigBlob = nullptr;
        ID3DBlob* errBlob = nullptr;
        if (FAILED(zero_touch::dynD3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &sigBlob, &errBlob))) {
            if (errBlob) errBlob->Release();
            m_initFailTick = GetTickCount64();
            releaseGpu(); return false;
        }
        if (errBlob) errBlob->Release();
        HRESULT hr = dev->CreateRootSignature(0, sigBlob->GetBufferPointer(), sigBlob->GetBufferSize(), IID_PPV_ARGS(&m_rootSig));
        sigBlob->Release();
        if (FAILED(hr)) { releaseGpu(); return false; }

        D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
        pd.pRootSignature = m_rootSig;
        pd.CS = {k_mfg_overlay_cs, sizeof(k_mfg_overlay_cs)};
        if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&m_pso)))) {
            releaseGpu(); return false;
        }

        D3D12_DESCRIPTOR_HEAP_DESC hd = {};
        hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        hd.NumDescriptors = 2;
        hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
        if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&m_descHeap)))) {
            releaseGpu(); return false;
        }

        D3D12_HEAP_PROPERTIES hpDef = {}; hpDef.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC td = {};
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        td.Width = OVERLAY_MAX_W;
        td.Height = OVERLAY_MAX_H;
        td.DepthOrArraySize = 1;
        td.MipLevels = 1;
        td.Format = uavFmt;
        td.SampleDesc.Count = 1;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        if (FAILED(dev->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &td,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&m_patchTex)))) {
            releaseGpu(); return false;
        }

        // Modern TrueType RGBA8 UI texture (SRV at descriptor slot 1)
        D3D12_RESOURCE_DESC uiTd = {};
        uiTd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        uiTd.Width = OVERLAY_MAX_W;
        uiTd.Height = OVERLAY_MAX_H;
        uiTd.DepthOrArraySize = 1;
        uiTd.MipLevels = 1;
        uiTd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        uiTd.SampleDesc.Count = 1;
        if (FAILED(dev->CreateCommittedResource(&hpDef, D3D12_HEAP_FLAG_NONE, &uiTd,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, nullptr, IID_PPV_ARGS(&m_uiTex)))) {
            releaseGpu(); return false;
        }

        const UINT descInc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_CPU_DESCRIPTOR_HANDLE hCpu = m_descHeap->GetCPUDescriptorHandleForHeapStart();
        D3D12_UNORDERED_ACCESS_VIEW_DESC uavd = {};
        uavd.Format = uavFmt;
        uavd.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        dev->CreateUnorderedAccessView(m_patchTex, nullptr, &uavd, hCpu);

        D3D12_CPU_DESCRIPTOR_HANDLE hSrv = hCpu;
        hSrv.ptr += descInc;
        D3D12_SHADER_RESOURCE_VIEW_DESC srvd = {};
        srvd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        srvd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srvd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srvd.Texture2D.MipLevels = 1;
        dev->CreateShaderResourceView(m_uiTex, &srvd, hSrv);

        UINT64 uiTotalBytes = 0;
        dev->GetCopyableFootprints(&uiTd, 0, 1, 0, &m_uiFp, nullptr, nullptr, &uiTotalBytes);
        m_uiSlotStride = (uiTotalBytes + 511ULL) & ~511ULL;

        D3D12_HEAP_PROPERTIES hpUp = {}; hpUp.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC uiBd = {};
        uiBd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        uiBd.Width = m_uiSlotStride * (UINT64)UI_RING_SLOTS;
        uiBd.Height = 1; uiBd.DepthOrArraySize = 1; uiBd.MipLevels = 1;
        uiBd.SampleDesc.Count = 1; uiBd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(dev->CreateCommittedResource(&hpUp, D3D12_HEAP_FLAG_NONE, &uiBd,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&m_uiUpload)))) {
            releaseGpu(); return false;
        }
        void* uiMap = nullptr;
        D3D12_RANGE zeroRange = {0, 0};
        if (FAILED(m_uiUpload->Map(0, &zeroRange, &uiMap)) || !uiMap) {
            releaseGpu(); return false;
        }
        m_uiMapped = (uint8_t*)uiMap;
        m_uiRingIdx = 0;
        m_uiValid = false;

        D3D12_RESOURCE_DESC bd = {};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = (UINT64)CB_STRIDE * (UINT64)CB_SLOTS; // 64-slot x 1280 B CB ring (covers 48+ in-flight 6X sub-frames)
        bd.Height = 1; bd.DepthOrArraySize = 1; bd.MipLevels = 1;
        bd.SampleDesc.Count = 1; bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(dev->CreateCommittedResource(&hpUp, D3D12_HEAP_FLAG_NONE, &bd,
                D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&m_cbUpload)))) {
            releaseGpu(); return false;
        }

        void* mapped = nullptr;
        if (FAILED(m_cbUpload->Map(0, &zeroRange, &mapped)) || !mapped) {
            releaseGpu(); return false;
        }
        m_cbMapped = (uint8_t*)mapped;
        m_cbGpuVa = m_cbUpload->GetGPUVirtualAddress();
        m_cbSlotIdx = 0;

        m_patchFmt = uavFmt;
        return true;
    }
};

} // namespace mfg
