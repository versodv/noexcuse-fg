// Copyright (c) 2026 versodv. All Rights Reserved.
// Licensed under the Source-Available (All Rights Reserved) license in LICENSE.
#pragma once
// Modern TrueType + Analytical-SDF In-Game UI Renderer for NoExcuse (noexcuse-fg)
// - Zero external dependencies: uses ONLY Windows gdi32!GetGlyphOutlineW (GGO_GRAY8_BITMAP, 65-level AA).
// - Preserves dynamic multiplier accent colors (DFG purple, 2X sky, 3X emerald, 4X amber, 5X red-orange, 6X magenta).
// - Renders 4 distinct modern UI layouts (FLUENT Glass, TACTICAL Esports, MINIMAL OLED, COMPACT Hero Deck)
//   plus sleek floating 1-line FPS HUD pills, producing straight-alpha RGBA8 for exact SDR / HDR10 PQ / scRGB compositing.

#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>

namespace mfg {

// Modern layout themes (0 = saved CLASSIC pixel-shader HUD; 1..4 = TrueType modern UI layouts)
static constexpr int THEME_CLASSIC  = 0;
static constexpr int THEME_FLUENT   = 1;
static constexpr int THEME_TACTICAL = 2;
static constexpr int THEME_MINIMAL  = 3;
static constexpr int THEME_COMPACT  = 4;
static constexpr int OVERLAY_THEME_COUNT = 5;

static inline const char* overlayThemeIniName(int id) {
    switch (id) {
        case THEME_CLASSIC:  return "classic";
        case THEME_FLUENT:   return "fluent";
        case THEME_TACTICAL: return "tactical";
        case THEME_MINIMAL:  return "minimal";
        case THEME_COMPACT:  return "compact";
        default:             return "fluent";
    }
}

static inline const char* overlayThemeTitle(int id) {
    switch (id) {
        case THEME_CLASSIC:  return "Classic";
        case THEME_FLUENT:   return "Fluent Glass";
        case THEME_TACTICAL: return "Tactical HUD";
        case THEME_MINIMAL:  return "Minimal OLED";
        case THEME_COMPACT:  return "Compact Pro";
        default:             return "Fluent Glass";
    }
}

static inline const char* overlayThemeDisplay9(int id) {
    switch (id) {
        case THEME_CLASSIC:  return " CLASSIC ";
        case THEME_FLUENT:   return " FLUENT  ";
        case THEME_TACTICAL: return " TACTICAL";
        case THEME_MINIMAL:  return " MINIMAL ";
        case THEME_COMPACT:  return " COMPACT ";
        default:             return " FLUENT  ";
    }
}

static inline const char* overlayThemeTag(int id) {
    switch (id) {
        case THEME_CLASSIC:  return "SAVED";
        case THEME_FLUENT:   return "GLASS";
        case THEME_TACTICAL: return "HUD";
        case THEME_MINIMAL:  return "OLED";
        case THEME_COMPACT:  return "DECK";
        default:             return "GLASS";
    }
}

static inline int parseOverlayTheme(const char* raw, int defVal = THEME_FLUENT) {
    if (!raw || !raw[0]) return defVal;
    while (*raw == ' ' || *raw == '\t') raw++;
    char buf[32] = {};
    size_t n = 0;
    while (raw[n] && raw[n] != ' ' && raw[n] != '\t' && raw[n] != '\r' && raw[n] != '\n' && raw[n] != ';' && n + 1 < sizeof(buf)) {
        char c = raw[n];
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        buf[n++] = c;
    }
    buf[n] = '\0';
    if (n == 0) return defVal;
    if (strcmp(buf, "0") == 0 || strcmp(buf, "classic") == 0 || strcmp(buf, "original") == 0 || strcmp(buf, "retro") == 0) return THEME_CLASSIC;
    if (strcmp(buf, "1") == 0 || strcmp(buf, "fluent") == 0 || strcmp(buf, "glass") == 0 || strcmp(buf, "modern") == 0 || strcmp(buf, "obsidian") == 0) return THEME_FLUENT;
    if (strcmp(buf, "2") == 0 || strcmp(buf, "tactical") == 0 || strcmp(buf, "esports") == 0 || strcmp(buf, "hud") == 0 || strcmp(buf, "crimson") == 0) return THEME_TACTICAL;
    if (strcmp(buf, "3") == 0 || strcmp(buf, "minimal") == 0 || strcmp(buf, "oled") == 0 || strcmp(buf, "amoled") == 0 || strcmp(buf, "clean") == 0) return THEME_MINIMAL;
    if (strcmp(buf, "4") == 0 || strcmp(buf, "compact") == 0 || strcmp(buf, "deck") == 0 || strcmp(buf, "pro") == 0 || strcmp(buf, "hero") == 0) return THEME_COMPACT;
    return defVal;
}

struct UiRect {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    bool hit(int x, int y) const { return x1 > x0 && y1 > y0 && x >= x0 && x < x1 && y >= y0 && y < y1; }
};

struct UiHitMap {
    UiRect mfgPill[6];   // 0=DFG, 1=2X, 2=3X, 3=4X, 4=5X, 5=6X
    UiRect vrrRow;
    UiRect dfgRow;
    UiRect modePill[3];  // 0=100%, 1=75%, 2=50%
    UiRect themePrev;
    UiRect themeNext;
    UiRect logBtn;
    UiRect hdrBadge;
};

struct UiColor {
    float r, g, b;
    static UiColor rgb(uint8_t R, uint8_t G, uint8_t B) { return {R / 255.0f, G / 255.0f, B / 255.0f}; }
    static UiColor lerp(UiColor a, UiColor b, float t) {
        t = std::clamp(t, 0.0f, 1.0f);
        return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t};
    }
    UiColor mul(float s) const { return {std::clamp(r * s, 0.0f, 1.0f), std::clamp(g * s, 0.0f, 1.0f), std::clamp(b * s, 0.0f, 1.0f)}; }
};

struct ModernRenderParams {
    int   themeId = THEME_FLUENT;
    bool  compact = false;
    bool  fgActive = false;
    bool  canLiveScale = false;
    bool  isRdna3 = false;
    bool  isRdna2 = false;
    bool  telemetryEnabled = true;
    bool  benchRec = false;
    double benchSec = 0.0;
    int   selectedMode = 2;     // 0=DFG, 2..6
    int   activeMult = 2;
    int   selectedRow = 0;
    int   vrrMode = 1;          // 0=MAN, 1=AUTO, 2=OFF
    int   vrrManualHz = 144;
    int   effHz = 144;
    int   dispMonHz = 144;
    int   vrrOutInt = 139;
    bool  dfgAuto = true;
    int   dfgTargetFps = 180;
    bool  isTyping = false;
    int   typingVal = 0;
    int   liveScaleOpt = 0;     // 0=100%, 1=75%, 2=50%, 3=INI
    int   selRdna2Int8 = 3;
    float baseFps = 0.0f;
    float outFps = 0.0f;
    float baseMs = 0.0f;
    float outMs = 0.0f;
    float jitterMs = 0.0f;
    float mlfgGpuMs = 0.0f;
    float gpuUtilPct = 0.0f;
    int   hudStatus = 0;        // 0=OFF, 1=OK, 2=FALLBACK, 3=CHECK, 4=FIX (HUD-Fix)
    int   collectLogState = 0;
    bool  showLogToast = false;
    int   logFeedResult = 0; // 1=saving, 2=saved, 3=failed
    const char* logFeedFolder = "";
    bool  showBenchToast = false;
    int   benchFeedState = 0; // 1=started, 2=saved
    bool  showLiveProfToast = false;
    const char* archBadge = "";
    const char* modeTag = "";
    const char* menuKeyLabel = "HOME";
    const char* fpsKeyLabel = "PGUP";
};

class TrueTypeFont {
public:
    struct Glyph {
        int   w = 0, h = 0;
        int   offX = 0, offY = 0;
        int   advX = 0;
        std::vector<uint8_t> alpha; // 0..255 smooth AA coverage
    };

    bool init(const wchar_t* facePrimary, const wchar_t* faceFallback, int pxHeight, int weight) {
        release();
        HDC hdc = CreateCompatibleDC(nullptr);
        if (!hdc) return false;

        auto makeFont = [&](const wchar_t* face) -> HFONT {
            return CreateFontW(
                -pxHeight, 0, 0, 0, weight, FALSE, FALSE, FALSE,
                DEFAULT_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_DONTCARE, face);
        };

        HFONT hf = makeFont(facePrimary);
        HFONT old = hf ? (HFONT)SelectObject(hdc, hf) : nullptr;
        wchar_t actualFace[64] = {};
        if (hf) GetTextFaceW(hdc, 64, actualFace);
        if (!hf || (_wcsicmp(actualFace, facePrimary) != 0 && faceFallback && faceFallback[0])) {
            if (old) SelectObject(hdc, old);
            if (hf) DeleteObject(hf);
            hf = makeFont(faceFallback ? faceFallback : L"Segoe UI");
            old = hf ? (HFONT)SelectObject(hdc, hf) : nullptr;
        }
        if (!hf) { DeleteDC(hdc); return false; }

        TEXTMETRICW tm{};
        GetTextMetricsW(hdc, &tm);
        m_ascent = tm.tmAscent;
        m_lineH  = tm.tmHeight;

        MAT2 mat{};
        mat.eM11.value = 1;
        mat.eM22.value = 1;

        auto loadChar = [&](wchar_t ch, Glyph& dst) {
            GLYPHMETRICS gm{};
            DWORD bytes = GetGlyphOutlineW(hdc, (UINT)ch, GGO_GRAY8_BITMAP, &gm, 0, nullptr, &mat);
            if (bytes == GDI_ERROR) {
                dst.advX = pxHeight / 2;
                return;
            }
            dst.advX = gm.gmCellIncX;
            dst.offX = gm.gmptGlyphOrigin.x;
            dst.offY = m_ascent - gm.gmptGlyphOrigin.y;
            if (bytes == 0 || gm.gmBlackBoxX == 0 || gm.gmBlackBoxY == 0) {
                dst.w = 0; dst.h = 0;
                return;
            }
            std::vector<uint8_t> raw(bytes);
            if (GetGlyphOutlineW(hdc, (UINT)ch, GGO_GRAY8_BITMAP, &gm, bytes, raw.data(), &mat) == GDI_ERROR) {
                return;
            }
            dst.w = (int)gm.gmBlackBoxX;
            dst.h = (int)gm.gmBlackBoxY;
            const int stride = (dst.w + 3) & ~3;
            dst.alpha.resize((size_t)dst.w * (size_t)dst.h);
            for (int y = 0; y < dst.h; y++) {
                for (int x = 0; x < dst.w; x++) {
                    int v = raw[(size_t)y * (size_t)stride + (size_t)x]; // 0..64
                    if (v <= 0) {
                        dst.alpha[(size_t)y * (size_t)dst.w + (size_t)x] = 0;
                    } else if (v >= 64) {
                        dst.alpha[(size_t)y * (size_t)dst.w + (size_t)x] = 255;
                    } else {
                        // Subtle dark-mode stem lift (gamma 0.84) for crisp light-on-dark typography
                        float f = (float)v / 64.0f;
                        float lifted = powf(f, 0.84f);
                        dst.alpha[(size_t)y * (size_t)dst.w + (size_t)x] = (uint8_t)std::clamp((int)lroundf(lifted * 255.0f), 0, 255);
                    }
                }
            }
        };

        m_ascii.resize(96);
        for (int i = 0; i < 96; i++) loadChar((wchar_t)(32 + i), m_ascii[i]);
        loadChar(0x2192, m_symArrow);  // →
        loadChar(0x00D7, m_symTimes);  // ×
        loadChar(0x2022, m_symBullet); // •
        loadChar(0x2039, m_symPrev);   // ‹
        loadChar(0x203A, m_symNext);   // ›

        if (old) SelectObject(hdc, old);
        DeleteObject(hf);
        DeleteDC(hdc);
        m_ready = true;
        return true;
    }

    void release() {
        m_ascii.clear();
        m_ready = false;
    }

    bool ready() const { return m_ready; }
    int ascent() const { return m_ascent; }
    int lineHeight() const { return m_lineH; }

    // Supports tiny escape tokens in ASCII strings:
    //   \x01 = →, \x02 = ×, \x03 = •, \x04 = ‹, \x05 = ›
    const Glyph& getGlyph(unsigned char c) const {
        if (c == 1) return m_symArrow;
        if (c == 2) return m_symTimes;
        if (c == 3) return m_symBullet;
        if (c == 4) return m_symPrev;
        if (c == 5) return m_symNext;
        if (c >= 32 && c < 128 && !m_ascii.empty()) return m_ascii[c - 32];
        return m_ascii[0];
    }

    int measureWidth(const char* s) const {
        if (!m_ready || !s) return 0;
        int w = 0;
        for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
            w += getGlyph(*p).advX;
        }
        return w;
    }

private:
    bool m_ready = false;
    int  m_ascent = 12;
    int  m_lineH  = 16;
    std::vector<Glyph> m_ascii;
    Glyph m_symArrow, m_symTimes, m_symBullet, m_symPrev, m_symNext;
};

class ModernOverlayCanvas {
public:
    static constexpr int MAX_W = 512;
    static constexpr int MAX_H = 368;

    void ensureFonts() {
        if (m_fontsInit) return;
        m_fontsInit = true;
        // Fluent / Minimal / Compact typography: Segoe UI family
        m_segoeTitle.init(L"Segoe UI",          L"Arial",    20, FW_BOLD);
        m_segoeHero.init (L"Segoe UI",          L"Arial",    24, FW_BOLD);
        m_segoeBody.init (L"Segoe UI Semibold", L"Segoe UI", 14, FW_SEMIBOLD);
        m_segoeBold.init (L"Segoe UI",          L"Arial",    15, FW_BOLD);
        m_segoeSmall.init(L"Segoe UI Semibold", L"Segoe UI", 12, FW_SEMIBOLD);
        m_segoeMicro.init(L"Segoe UI",          L"Arial",    11, FW_SEMIBOLD);
        // Tactical esports typography: Bahnschrift family
        m_bahnTitle.init (L"Bahnschrift",       L"Segoe UI", 20, FW_BOLD);
        m_bahnBody.init  (L"Bahnschrift",       L"Segoe UI", 14, FW_SEMIBOLD);
        m_bahnBold.init  (L"Bahnschrift",       L"Segoe UI", 16, FW_BOLD);
        m_bahnSmall.init (L"Bahnschrift",       L"Segoe UI", 12, FW_NORMAL);
        // Monospace tabular numbers for telemetry alignment
        m_monoBold.init  (L"Cascadia Mono",     L"Consolas", 16, FW_BOLD);
        m_monoMed.init   (L"Cascadia Mono",     L"Consolas", 13, FW_BOLD);
    }

    static UiColor multiplierAccent(int selectedMode) {
        switch (selectedMode) {
            case 0:  return {0.76f, 0.42f, 0.99f}; // DFG: Electric Violet
            case 2:  return {0.20f, 0.74f, 0.99f}; // 2X:  Sky Cyan
            case 3:  return {0.18f, 0.89f, 0.58f}; // 3X:  Emerald
            case 4:  return {0.98f, 0.68f, 0.18f}; // 4X:  Amber Gold
            case 5:  return {0.98f, 0.36f, 0.24f}; // 5X:  Crimson Orange
            default: return {0.98f, 0.24f, 0.62f}; // 6X:  Hot Magenta
        }
    }

    static UiColor multiplierFill(int selectedMode) {
        switch (selectedMode) {
            case 0:  return {0.48f, 0.21f, 0.78f};
            case 2:  return {0.09f, 0.48f, 0.82f};
            case 3:  return {0.07f, 0.58f, 0.37f};
            case 4:  return {0.78f, 0.44f, 0.08f};
            case 5:  return {0.78f, 0.21f, 0.14f};
            default: return {0.76f, 0.14f, 0.44f};
        }
    }

    static const char* hudStatusShort(int st) {
        switch (st) {
            case 1:  return "HUD OK";
            case 2:  return "HUD FBCK";
            case 3:  return "HUD CHK";
            case 4:  return "HUD FIX";
            default: return "HUD OFF";
        }
    }

    static UiColor hudStatusColor(int st, UiColor txtDim) {
        switch (st) {
            case 1:  return UiColor::rgb(72, 232, 152);  // Mint green: verified healthy HUDLess
            case 2:  return UiColor::rgb(250, 180, 52);  // Amber: Guard fell back to presentColor
            case 4:  return UiColor::rgb(96, 206, 255);  // Sky: presentCallback GPU HUD-Fix
            case 3:  return UiColor::rgb(176, 192, 214); // Neutral: actively checking
            default: return txtDim;
        }
    }

    static UiColor scaleAccent(int scaleOpt) {
        if (scaleOpt == 0) return {0.22f, 0.74f, 0.99f};
        if (scaleOpt == 1) return {0.18f, 0.88f, 0.56f};
        if (scaleOpt == 2) return {0.98f, 0.66f, 0.18f};
        return {0.60f, 0.68f, 0.78f};
    }

    // Renders the requested modern theme into `m_rgba` (straight-alpha RGBA8, pw x ph) and populates `hitMap`.
    // When `statsOnly == true` and a matching static backdrop is cached, ONLY re-renders & returns the
    // dirty telemetry band `[outDirtyY0, outDirtyY1)` (< 0.05 ms CPU, zero Present-thread stutter!).
    void render(const ModernRenderParams& p, UINT& outW, UINT& outH, UiHitMap& hitMap,
                bool statsOnly, UINT& outDirtyY0, UINT& outDirtyY1,
                UINT* outHdrDirtyY0 = nullptr, UINT* outHdrDirtyY1 = nullptr) {
        if (outHdrDirtyY0) *outHdrDirtyY0 = 0;
        if (outHdrDirtyY1) *outHdrDirtyY1 = 0;
        ensureFonts();
        ensureUnpremulLut();

        const UiColor acc  = multiplierAccent(p.selectedMode);
        const UiColor accF = multiplierFill(p.selectedMode);

        if (p.compact) {
            hitMap = UiHitMap{};
            m_staticReady = false;
            renderCompact(p, acc, accF, outW, outH);
            outDirtyY0 = 0;
            outDirtyY1 = outH;
            return;
        }

        const bool isTact = (p.themeId == THEME_TACTICAL);
        const bool isMin  = (p.themeId == THEME_MINIMAL);
        const bool isCmp  = (p.themeId == THEME_COMPACT);

        const int pw = isCmp ? 496 : 512;
        int ph = 364;
        if (isMin)      ph = p.canLiveScale ? 336 : 306;
        else if (isCmp) ph = p.canLiveScale ? 334 : 304;
        else            ph = p.canLiveScale ? 364 : 334;
        outW = (UINT)pw;
        outH = (UINT)ph;

        const TrueTypeFont& fTitle = isTact ? m_bahnTitle : m_segoeTitle;
        const TrueTypeFont& fBody  = isTact ? m_bahnBody  : m_segoeBody;
        const TrueTypeFont& fBold  = isTact ? m_bahnBold  : m_segoeBold;
        const TrueTypeFont& fSmall = isTact ? m_bahnSmall : m_segoeSmall;
        const TrueTypeFont& fMicro = m_segoeMicro;
        const TrueTypeFont& fNum   = isTact ? m_bahnBold  : m_monoBold;

        // Palette by layout style (all keep multiplier `acc` as live reactive accent!)
        UiColor bgTop, bgBot, hdrTop, hdrBot, cardBg, cardRim, trackBg, pillBg, pillRim, txtMain, txtMuted, txtDim;
        float bgAlpha = 0.91f;
        float cardRad = 13.0f;

        if (isTact) {
            bgTop    = UiColor::rgb(12, 15, 20);
            bgBot    = UiColor::rgb(17, 21, 29);
            hdrTop   = UiColor::rgb(20, 26, 36);
            hdrBot   = UiColor::rgb(14, 18, 25);
            cardBg   = UiColor::rgb(18, 23, 32);
            cardRim  = UiColor::rgb(46, 58, 76);
            trackBg  = UiColor::rgb(10, 13, 18);
            pillBg   = UiColor::rgb(24, 30, 42);
            pillRim  = UiColor::rgb(52, 66, 86);
            txtMain  = UiColor::rgb(244, 248, 255);
            txtMuted = UiColor::rgb(154, 170, 192);
            txtDim   = UiColor::rgb(112, 128, 150);
            bgAlpha  = 0.93f;
            cardRad  = 10.0f;
        } else if (isMin) {
            bgTop    = UiColor::rgb(7, 8, 11);
            bgBot    = UiColor::rgb(10, 11, 15);
            hdrTop   = UiColor::rgb(7, 8, 11);
            hdrBot   = UiColor::rgb(9, 10, 14);
            cardBg   = UiColor::rgb(14, 16, 22);
            cardRim  = UiColor::rgb(36, 40, 50);
            trackBg  = UiColor::rgb(12, 14, 19);
            pillBg   = UiColor::rgb(20, 23, 31);
            pillRim  = UiColor::rgb(44, 49, 62);
            txtMain  = UiColor::rgb(248, 249, 252);
            txtMuted = UiColor::rgb(150, 158, 172);
            txtDim   = UiColor::rgb(108, 116, 130);
            bgAlpha  = 0.95f;
            cardRad  = 12.0f;
        } else if (isCmp) {
            bgTop    = UiColor::rgb(13, 16, 24);
            bgBot    = UiColor::rgb(19, 24, 36);
            hdrTop   = UiColor::rgb(22, 28, 42);
            hdrBot   = UiColor::rgb(15, 20, 30);
            cardBg   = UiColor::rgb(20, 26, 39);
            cardRim  = UiColor::rgb(50, 62, 84);
            trackBg  = UiColor::rgb(11, 14, 22);
            pillBg   = UiColor::rgb(25, 32, 47);
            pillRim  = UiColor::rgb(54, 68, 92);
            txtMain  = UiColor::rgb(245, 248, 255);
            txtMuted = UiColor::rgb(156, 172, 196);
            txtDim   = UiColor::rgb(116, 132, 156);
            bgAlpha  = 0.92f;
            cardRad  = 14.0f;
        } else {
            bgTop    = UiColor::rgb(14, 18, 26);
            bgBot    = UiColor::rgb(20, 26, 38);
            hdrTop   = UiColor::rgb(24, 32, 46);
            hdrBot   = UiColor::rgb(16, 22, 33);
            cardBg   = UiColor::rgb(22, 29, 43);
            cardRim  = UiColor::rgb(52, 66, 88);
            trackBg  = UiColor::rgb(11, 15, 22);
            pillBg   = UiColor::rgb(26, 34, 50);
            pillRim  = UiColor::rgb(56, 72, 96);
            txtMain  = UiColor::rgb(244, 248, 255);
            txtMuted = UiColor::rgb(158, 174, 198);
            txtDim   = UiColor::rgb(116, 132, 156);
            bgAlpha  = 0.91f;
            cardRad  = 14.0f;
        }

        const float pad = 4.0f;
        const float x0 = pad, y0 = pad, x1 = (float)pw - pad, y1 = (float)ph - pad;
        const int rowH = 29;
        const int rowGap = 3;
        const int lblX = (int)x0 + 18;
        const int ctrlX = (int)x0 + 82;
        const int ctrlRight = (int)x1 - 14;
        const int themeRowIdx = p.canLiveScale ? 4 : 3;

        // Fast path: if only live telemetry stats (and/or the 1Hz REC timer pill) changed AND we have a cached
        // static backdrop, restore ONLY the dirty rows from `m_staticPremul` and redraw ONLY the live numbers (~0.08 ms CPU!).
        const bool canUseFastStats = statsOnly && m_staticReady && m_w == pw && m_h == ph && m_teleY1 > m_teleY0;
        if (!canUseFastStats) {
            hitMap = UiHitMap{};
            beginCanvas(pw, ph);

            // 1. Floating drop shadow + main card surface
            if (isTact) {
                drawDropShadow(x0, y0, x1, y1, 8.0f, 4.0f, 0.46f);
                fillChamferedRect(x0, y0, x1, y1, 10.0f, bgTop, bgBot, bgAlpha);
                fillChamferedRect(x0, y0, x1, y0 + 38.0f, 10.0f, hdrTop, hdrBot, 0.94f, true, false);
                fillRoundedRect(x0 + 14.0f, y0 + 1.0f, x1 - 14.0f, y0 + 3.5f, 1.2f, acc, acc, 0.96f);
                strokeChamferedRect(x0, y0, x1, y1, 10.0f, 1.25f, UiColor::lerp(cardRim, acc, 0.55f), cardRim, 0.90f);
            } else {
                drawDropShadow(x0, y0, x1, y1, cardRad, 4.0f, isMin ? 0.50f : 0.44f);
                fillRoundedRect(x0, y0, x1, y1, cardRad, bgTop, bgBot, bgAlpha);
                if (!isMin) {
                    fillRoundedRectClippedTop(x0, y0, x1, y0 + 38.0f, cardRad, hdrTop, hdrBot, 0.93f);
                    drawAmbientGlow(x0 + 70.0f, y0 + 18.0f, 115.0f, 28.0f, acc, 0.14f);
                } else {
                    fillRoundedRect(x0 + 12.0f, y0 + 11.0f, x0 + 15.0f, y0 + 29.0f, 1.5f, acc, acc, 0.98f);
                }
                UiColor rimTop = isMin ? UiColor::lerp(cardRim, acc, 0.30f) : UiColor::lerp(cardRim, acc, 0.62f);
                UiColor rimBot = isMin ? cardRim : UiColor::lerp(cardRim, bgBot, 0.35f);
                strokeRoundedRect(x0, y0, x1, y1, cardRad, isMin ? 1.1f : 1.35f, rimTop, rimBot, 0.90f);
            }

            // 2. Header row: Bold "NoExcuse" + optional live REC pill (drawn dynamically after static snapshot!) + right arch badge
            const int titleX = isMin ? (int)x0 + 22 : (int)x0 + 16;
            drawText(fTitle, titleX, (int)y0 + 9, "NoExcuse", isMin ? txtMain : UiColor::lerp(txtMain, acc, 0.45f), 1.0f);
            const int afterTitleX = titleX + fTitle.measureWidth("NoExcuse") + 8;
            m_recX = afterTitleX;
            m_recY0 = std::max(0, (int)y0 + 10);
            m_recY1 = std::min(ph, (int)y0 + 29);
            m_lastRecSec = -1;
            if (!p.benchRec && !isCmp) {
                drawText(fMicro, afterTitleX, (int)y0 + 15, "MFG", txtDim, 0.95f);
            }

            if (p.archBadge && p.archBadge[0]) {
                const int bw = fSmall.measureWidth(p.archBadge) + 28;
                const int bx1 = (int)x1 - 12;
                const int bx0 = bx1 - bw;
                const int by0 = (int)y0 + 8;
                const int by1 = by0 + 22;
                hitMap.hdrBadge = {bx0, by0, bx1, by1};
                UiColor dotCol = p.canLiveScale ? scaleAccent(p.liveScaleOpt) : acc;
                fillRoundedRect((float)bx0, (float)by0, (float)bx1, (float)by1, 11.0f, pillBg.mul(1.08f), pillBg.mul(0.88f), 0.95f);
                strokeRoundedRect((float)bx0, (float)by0, (float)bx1, (float)by1, 11.0f, 1.1f, UiColor::lerp(pillRim, dotCol, 0.55f), pillRim, 0.90f);
                fillCircle((float)(bx0 + 10), (float)(by0 + 11), 3.2f, dotCol, 1.0f);
                drawText(fSmall, bx0 + 18, by0 + 4, p.archBadge, txtMain, 0.96f);
            }

            drawDivider(x0 + 12.0f, x1 - 12.0f, y0 + 39.0f, isMin ? cardRim : UiColor::lerp(cardRim, acc, 0.25f), isMin ? 0.55f : 0.65f);

            int curY = (int)y0 + 44;

            // 3. COMPACT PRO static Hero container (dynamic text drawn below!)
            if (isCmp) {
                const int hx0 = (int)x0 + 12, hx1 = (int)x1 - 12, hy0 = curY, hy1 = curY + 52;
                fillRoundedRect((float)hx0, (float)hy0, (float)hx1, (float)hy1, 10.0f,
                    UiColor::lerp(cardBg, accF, 0.16f), cardBg, 0.96f);
                strokeRoundedRect((float)hx0, (float)hy0, (float)hx1, (float)hy1, 10.0f, 1.1f,
                    UiColor::lerp(cardRim, acc, 0.45f), cardRim, 0.85f);
                m_teleY0 = hy0;
                m_teleY1 = hy1;
                curY = hy1 + 8;
            }

            auto drawRowFocus = [&](int rowIdx, int ry) {
                if (p.selectedRow != rowIdx) return;
                UiColor hlL = UiColor::lerp(cardBg, acc, isMin ? 0.10f : 0.16f);
                UiColor hlR = UiColor::lerp(bgBot, acc, 0.03f);
                fillRoundedRect(x0 + 8.0f, (float)ry, x1 - 8.0f, (float)(ry + rowH), 7.0f, hlL, hlR, 0.92f);
                strokeRoundedRect(x0 + 8.0f, (float)ry, x1 - 8.0f, (float)(ry + rowH), 7.0f, 1.0f, UiColor::lerp(cardRim, acc, 0.45f), cardRim, 0.55f);
                fillRoundedRect(x0 + 10.5f, (float)(ry + 5), x0 + 13.5f, (float)(ry + rowH - 5), 1.5f, acc, acc, 1.0f);
            };

            // 4. Row 0: MFG Segmented Control
            {
                const int ry = curY;
                drawRowFocus(0, ry);
                drawText(fSmall, lblX, ry + 7, "MFG", (p.selectedRow == 0) ? txtMain : txtMuted, 1.0f);

                const int trackW = ctrlRight - ctrlX;
                const int py0 = ry + 3, py1 = ry + rowH - 3;
                fillRoundedRect((float)ctrlX, (float)py0, (float)ctrlRight, (float)py1, 7.0f, trackBg, trackBg, 0.92f);
                strokeRoundedRect((float)ctrlX, (float)py0, (float)ctrlRight, (float)py1, 7.0f, 1.0f, cardRim, cardRim, 0.55f);

                static const char* kMfgLabels[6] = {"DFG", "2\x02", "3\x02", "4\x02", "5\x02", "6\x02"};
                static const int   kMfgVals[6]   = {0, 2, 3, 4, 5, 6};
                const int innerPad = 2;
                const float segW = (float)(trackW - innerPad * 2) / 6.0f;
                for (int i = 0; i < 6; i++) {
                    int sx0 = ctrlX + innerPad + (int)lroundf(i * segW) + 1;
                    int sx1 = ctrlX + innerPad + (int)lroundf((i + 1) * segW) - 1;
                    hitMap.mfgPill[i] = {sx0, py0, sx1, py1};
                    const bool active = (p.selectedMode == kMfgVals[i]);
                    if (active) {
                        UiColor fCol = multiplierFill(kMfgVals[i]);
                        UiColor aCol = multiplierAccent(kMfgVals[i]);
                        fillRoundedRect((float)sx0, (float)(py0 + 2), (float)sx1, (float)(py1 - 2), 5.5f, fCol.mul(1.22f), fCol.mul(0.84f), 0.99f);
                        strokeRoundedRect((float)sx0, (float)(py0 + 2), (float)sx1, (float)(py1 - 2), 5.5f, 1.0f, UiColor::lerp(aCol, UiColor::rgb(255,255,255), 0.45f), aCol, 0.85f);
                    }
                    int tw = fBody.measureWidth(kMfgLabels[i]);
                    drawText(fBody, (sx0 + sx1 - tw) / 2, py0 + 3, kMfgLabels[i], active ? UiColor::rgb(255, 255, 255) : txtMuted, 1.0f);
                }
                curY += rowH + rowGap;
            }

            // 5. Row 1: VRR Cap
            {
                const int ry = curY;
                drawRowFocus(1, ry);
                hitMap.vrrRow = {ctrlX, ry, ctrlRight, ry + rowH};
                drawText(fSmall, lblX, ry + 7, "VRR Cap", (p.selectedRow == 1) ? txtMain : txtMuted, 1.0f);

                const bool vrrOn = (p.vrrMode != 2);
                drawToggleSwitch(ctrlX + 2, ry + 7, vrrOn, (p.vrrMode == 1) ? acc : UiColor::rgb(100, 180, 255), trackBg, pillRim);

                char vTxt[64];
                if (p.vrrMode == 1) {
                    snprintf(vTxt, sizeof(vTxt), "Auto  %d Hz   \x03   %d FPS cap", p.effHz, p.vrrOutInt);
                } else if (p.vrrMode == 2) {
                    snprintf(vTxt, sizeof(vTxt), "Off   (Uncapped max FPS)");
                } else if (p.isTyping && p.selectedRow == 1) {
                    snprintf(vTxt, sizeof(vTxt), "Manual  %d_ Hz", p.typingVal);
                } else {
                    snprintf(vTxt, sizeof(vTxt), "Manual  \x04 %d Hz \x05   \x03   %d FPS", p.vrrManualHz, p.vrrOutInt);
                }
                drawText(fBody, ctrlX + 42, ry + 6, vTxt, vrrOn ? txtMain : txtMuted, 1.0f);
                curY += rowH + rowGap;
            }

            // 6. Row 2: DFG Target
            {
                const int ry = curY;
                drawRowFocus(2, ry);
                hitMap.dfgRow = {ctrlX, ry, ctrlRight, ry + rowH};
                drawText(fSmall, lblX, ry + 7, "DFG", (p.selectedRow == 2) ? txtMain : txtMuted, 1.0f);

                drawToggleSwitch(ctrlX + 2, ry + 7, p.dfgAuto, acc, trackBg, pillRim);

                char dTxt[64];
                if (p.dfgAuto) {
                    if (p.vrrMode == 2) {
                        int autoOutInt = (int)(((p.dispMonHz >= 30 ? (double)p.dispMonHz : (double)p.effHz) * 0.965) + 0.5);
                        snprintf(dTxt, sizeof(dTxt), "Auto Scale   \x03   %d FPS", autoOutInt);
                    } else {
                        snprintf(dTxt, sizeof(dTxt), "Auto Fill VRR   \x03   %d FPS", p.vrrOutInt);
                    }
                } else if (p.isTyping && p.selectedRow == 2) {
                    snprintf(dTxt, sizeof(dTxt), "Target  %d_ FPS", p.typingVal);
                } else {
                    snprintf(dTxt, sizeof(dTxt), "Target  \x04 %d FPS \x05", p.dfgTargetFps);
                }
                drawText(fBody, ctrlX + 42, ry + 6, dTxt, txtMain, 1.0f);
                curY += rowH + rowGap;
            }

            // 7. Row 3 (RDNA 3 & RDNA 2): MODE Segmented Control
            if (p.canLiveScale) {
                const int ry = curY;
                drawRowFocus(3, ry);
                drawText(fSmall, lblX, ry + 7, "Mode", (p.selectedRow == 3) ? txtMain : txtMuted, 1.0f);

                const int segTrackW = 216;
                const int py0 = ry + 3, py1 = ry + rowH - 3;
                fillRoundedRect((float)ctrlX, (float)py0, (float)(ctrlX + segTrackW), (float)py1, 7.0f, trackBg, trackBg, 0.92f);
                strokeRoundedRect((float)ctrlX, (float)py0, (float)(ctrlX + segTrackW), (float)py1, 7.0f, 1.0f, cardRim, cardRim, 0.55f);

                static const char* kScaleLbl[3] = {"100%", "75%", "50%"};
                const float sw = (float)(segTrackW - 4) / 3.0f;
                for (int i = 0; i < 3; i++) {
                    int sx0 = ctrlX + 2 + (int)lroundf(i * sw) + 1;
                    int sx1 = ctrlX + 2 + (int)lroundf((i + 1) * sw) - 1;
                    hitMap.modePill[i] = {sx0, py0, sx1, py1};
                    const bool active = (p.liveScaleOpt == i);
                    if (active) {
                        UiColor sCol = scaleAccent(i);
                        UiColor sFill = sCol.mul(0.70f);
                        fillRoundedRect((float)sx0, (float)(py0 + 2), (float)sx1, (float)(py1 - 2), 5.5f, sFill.mul(1.18f), sFill.mul(0.84f), 0.99f);
                        strokeRoundedRect((float)sx0, (float)(py0 + 2), (float)sx1, (float)(py1 - 2), 5.5f, 1.0f, UiColor::lerp(sCol, UiColor::rgb(255,255,255), 0.42f), sCol, 0.85f);
                    }
                    int tw = fBody.measureWidth(kScaleLbl[i]);
                    drawText(fBody, (sx0 + sx1 - tw) / 2, py0 + 3, kScaleLbl[i], active ? UiColor::rgb(255, 255, 255) : txtMuted, 1.0f);
                }

                if (p.modeTag && p.modeTag[0]) {
                    UiColor tCol = scaleAccent(p.liveScaleOpt);
                    drawText(fBody, ctrlX + segTrackW + 14, ry + 6, p.modeTag, tCol, 1.0f);
                }
                curY += rowH + rowGap;
            }

            // 8. Theme selector row
            {
                const int ry = curY;
                drawRowFocus(themeRowIdx, ry);
                drawText(fSmall, lblX, ry + 7, "Theme", (p.selectedRow == themeRowIdx) ? txtMain : txtMuted, 1.0f);

                const int py0 = ry + 3, py1 = ry + rowH - 3;
                const int prevX0 = ctrlX, prevX1 = ctrlX + 26;
                const int nameX0 = prevX1 + 4, nameX1 = nameX0 + 156;
                const int nextX0 = nameX1 + 4, nextX1 = nextX0 + 26;
                hitMap.themePrev = {prevX0, py0, prevX1, py1};
                hitMap.themeNext = {nameX0, py0, nextX1, py1};

                fillRoundedRect((float)prevX0, (float)py0, (float)prevX1, (float)py1, 6.0f, pillBg, pillBg.mul(0.88f), 0.94f);
                strokeRoundedRect((float)prevX0, (float)py0, (float)prevX1, (float)py1, 6.0f, 1.0f, pillRim, pillRim, 0.72f);
                int aw = fBody.measureWidth("\x04");
                drawText(fBody, (prevX0 + prevX1 - aw) / 2, py0 + 2, "\x04", txtMain, 1.0f);

                fillRoundedRect((float)nameX0, (float)py0, (float)nameX1, (float)py1, 6.0f,
                    UiColor::lerp(pillBg, acc, 0.14f), UiColor::lerp(pillBg, acc, 0.06f), 0.96f);
                strokeRoundedRect((float)nameX0, (float)py0, (float)nameX1, (float)py1, 6.0f, 1.0f,
                    UiColor::lerp(pillRim, acc, 0.55f), pillRim, 0.85f);
                const char* thName = overlayThemeTitle(p.themeId);
                int nw = fBody.measureWidth(thName);
                drawText(fBody, (nameX0 + nameX1 - nw) / 2, py0 + 3, thName, txtMain, 1.0f);

                fillRoundedRect((float)nextX0, (float)py0, (float)nextX1, (float)py1, 6.0f, pillBg, pillBg.mul(0.88f), 0.94f);
                strokeRoundedRect((float)nextX0, (float)py0, (float)nextX1, (float)py1, 6.0f, 1.0f, pillRim, pillRim, 0.72f);
                int rw = fBody.measureWidth("\x05");
                drawText(fBody, (nextX0 + nextX1 - rw) / 2, py0 + 2, "\x05", txtMain, 1.0f);

                char thMeta[24];
                snprintf(thMeta, sizeof(thMeta), "%d / %d", p.themeId + 1, OVERLAY_THEME_COUNT);
                drawText(fSmall, nextX1 + 14, ry + 7, thMeta, txtMuted, 0.95f);

                curY += rowH + 6;
            }

            // 9. Static telemetry containers (empty cards / dividers)
            if (!isCmp) {
                drawDivider(x0 + 12.0f, x1 - 12.0f, (float)curY, cardRim, 0.55f);
                curY += 8;
                m_teleY0 = curY;
                if (isMin) {
                    const int bx0 = (int)x0 + 14, bx1 = (int)x1 - 14;
                    const int colW = (bx1 - bx0) / 4;
                    for (int ci = 1; ci < 4; ci++) {
                        int cx = bx0 + ci * colW;
                        drawVertDivider((float)(cx - 4), (float)(curY + 4), (float)(curY + 46), cardRim, 0.45f);
                    }
                    m_teleY1 = curY + 54;
                    curY += 58;
                } else {
                    const int gx0 = (int)x0 + 12, gx1 = (int)x1 - 12;
                    const int gap = 8;
                    const int cw = (gx1 - gx0 - gap) / 2;
                    const int ch = 36;
                    const float cRad = isTact ? 5.0f : 8.0f;
                    for (int r = 0; r < 2; r++) {
                        for (int c = 0; c < 2; c++) {
                            int cx0 = gx0 + c * (cw + gap);
                            int cy0 = curY + r * (ch + 6);
                            fillRoundedRect((float)cx0, (float)cy0, (float)(cx0 + cw), (float)(cy0 + ch), cRad, cardBg.mul(1.04f), cardBg.mul(0.90f), 0.94f);
                            strokeRoundedRect((float)cx0, (float)cy0, (float)(cx0 + cw), (float)(cy0 + ch), cRad, 1.0f, cardRim, cardRim, 0.58f);
                        }
                    }
                    m_teleY1 = curY + ch * 2 + 8;
                    curY += ch * 2 + 14;
                }
            }

            // 10. Clean symmetric 2-line Footer
            drawDivider(x0 + 12.0f, x1 - 12.0f, (float)curY, cardRim, 0.48f);
            curY += 6;

            char hint1[112];
            UiColor hint1Col = txtDim;
            if (p.showLogToast) {
                if (p.logFeedResult == 2) {
                    snprintf(hint1, sizeof(hint1), "\x03 Log Saved: %.34s", (p.logFeedFolder && p.logFeedFolder[0]) ? p.logFeedFolder : "Game Dir");
                    hint1Col = UiColor::rgb(72, 232, 152);
                } else if (p.logFeedResult == 3) {
                    snprintf(hint1, sizeof(hint1), "\x03 Collect Log failed");
                    hint1Col = UiColor::rgb(252, 108, 92);
                } else {
                    snprintf(hint1, sizeof(hint1), "\x03 Collecting diagnostic log bundle...");
                    hint1Col = acc;
                }
            } else if (p.showBenchToast) {
                if (p.benchFeedState == 1) {
                    snprintf(hint1, sizeof(hint1), "\x03 Benchmark Recording STARTED  (press F7 again to stop & save)");
                    hint1Col = UiColor::rgb(255, 112, 102);
                } else {
                    snprintf(hint1, sizeof(hint1), "\x03 Benchmark SAVED  (CSV + summary report in game dir)");
                    hint1Col = UiColor::rgb(72, 232, 152);
                }
            } else if (p.collectLogState == 1) {
                snprintf(hint1, sizeof(hint1), "\x03 Collecting diagnostic log bundle...");
                hint1Col = acc;
            } else if (p.canLiveScale && p.selectedRow == 3) {
                snprintf(hint1, sizeof(hint1), "%s Mode: 100%% %s  \x03  75%% %s  \x03  50%% Fast",
                    p.isRdna3 ? "RDNA3" : "RDNA2", p.isRdna3 ? "Native" : "Balanced", p.isRdna3 ? "Balanced" : "Fast");
                hint1Col = acc;
            } else if (p.selectedRow == themeRowIdx) {
                snprintf(hint1, sizeof(hint1), "Theme (1-5 / \x04\x05): Classic  \x03  Fluent  \x03  Tactical  \x03  Minimal  \x03  Compact");
                hint1Col = acc;
            } else {
                snprintf(hint1, sizeof(hint1), "Arrows: Nav  \x03  Enter: Toggle  \x03  %s: FPS HUD  \x03  %s: Hide", p.fpsKeyLabel, p.menuKeyLabel);
            }
            drawText(fMicro, (int)x0 + 14, curY, hint1, hint1Col, 1.0f);

            char hint2[112];
            snprintf(hint2, sizeof(hint2), "F6: Collect Log  \x03  F7: Bench  \x03  F9-11: 2-4\x02  \x03  Sh+F10/11: 5-6\x02  \x03  F12: DFG");
            drawText(fMicro, (int)x0 + 14, curY + 15, hint2, txtDim, 0.94f);

            // Snapshot static backdrop BEFORE drawing dynamic live telemetry numbers!
            m_staticPremul = m_premul;
            m_staticReady = true;
        } else {
            // Ultra-fast stats-only path: restore ONLY the telemetry band rows from static cache!
            const size_t rowBytes = (size_t)pw * 4u;
            memcpy(m_premul.data() + (size_t)m_teleY0 * rowBytes,
                   m_staticPremul.data() + (size_t)m_teleY0 * rowBytes,
                   (size_t)(m_teleY1 - m_teleY0) * rowBytes);
        }

        // Dynamic live REC pill in header (repainted on 1Hz tick using only 19 rows from static cache!)
        const int curRecSec = p.benchRec ? (int)p.benchSec : -1;
        const bool recNeedsDraw = p.benchRec && (!canUseFastStats || curRecSec != m_lastRecSec);
        if (recNeedsDraw) {
            if (canUseFastStats && m_recY1 > m_recY0) {
                const size_t rowBytes = (size_t)pw * 4u;
                memcpy(m_premul.data() + (size_t)m_recY0 * rowBytes,
                       m_staticPremul.data() + (size_t)m_recY0 * rowBytes,
                       (size_t)(m_recY1 - m_recY0) * rowBytes);
            }
            char recLbl[20];
            snprintf(recLbl, sizeof(recLbl), "REC %02d:%02d", curRecSec / 60, curRecSec % 60);
            int rw = fMicro.measureWidth(recLbl) + 20;
            fillRoundedRect((float)m_recX, (float)(y0 + 11), (float)(m_recX + rw), (float)(y0 + 27), 8.0f, UiColor::rgb(176, 30, 38), UiColor::rgb(132, 20, 28), 0.96f);
            fillCircle((float)(m_recX + 8), (float)(y0 + 19), 2.8f, UiColor::rgb(255, 210, 210), 1.0f);
            drawText(fMicro, m_recX + 14, (int)y0 + 13, recLbl, UiColor::rgb(255, 255, 255), 1.0f);
            m_lastRecSec = curRecSec;
        }

        // Dynamic live telemetry overlay (drawn cleanly on top of the static telemetry containers!)
        const float realMult = (p.fgActive && p.baseFps > 1.0f && p.outFps > 1.0f) ? (p.outFps / p.baseFps) : 0.0f;
        const bool multDegraded = (p.fgActive && p.activeMult >= 2 && p.baseFps > 5.0f && realMult < ((float)p.activeMult * 0.80f));
        const UiColor multCol = multDegraded ? UiColor::rgb(252, 108, 92) : acc;
        const char* hudTxt = hudStatusShort(p.hudStatus);
        const UiColor hudCol = hudStatusColor(p.hudStatus, txtDim);

        if (isCmp) {
            const int hx0 = (int)x0 + 12, hx1 = (int)x1 - 12, hy0 = m_teleY0;
            char heroStr[64];
            if (p.fgActive) snprintf(heroStr, sizeof(heroStr), "%.0f \x01 %.0f FPS", p.baseFps, p.outFps);
            else            snprintf(heroStr, sizeof(heroStr), "FG OFF  \x03  %.0f FPS", p.baseFps);
            drawText(m_segoeHero, hx0 + 14, hy0 + 5, heroStr, txtMain, 1.0f);

            if (p.fgActive) {
                char multBadge[24];
                if (realMult > 0.05f) snprintf(multBadge, sizeof(multBadge), "%.2f\x02 / %d\x02", realMult, p.activeMult);
                else                  snprintf(multBadge, sizeof(multBadge), "%d\x02", p.activeMult);
                int mw = fBold.measureWidth(multBadge) + 18;
                UiColor bFill = multDegraded ? UiColor::rgb(196, 48, 48) : accF;
                fillRoundedRect((float)(hx1 - 12 - mw), (float)(hy0 + 9), (float)(hx1 - 12), (float)(hy0 + 31), 6.0f, bFill.mul(1.15f), bFill.mul(0.85f), 0.98f);
                drawText(fBold, hx1 - 12 - mw + 9, hy0 + 11, multBadge, UiColor::rgb(255, 255, 255), 1.0f);
            }

            char subStats[112];
            if (p.fgActive) {
                if (p.mlfgGpuMs > 0.05f)
                    snprintf(subStats, sizeof(subStats), "MLFG %.2f ms  \x03  Jit %.2f ms  \x03  GPU %.0f%%  \x03  %s", p.mlfgGpuMs, p.jitterMs, p.gpuUtilPct, hudTxt);
                else
                    snprintf(subStats, sizeof(subStats), "MLFG -- ms  \x03  Jit %.2f ms  \x03  GPU %.0f%%  \x03  %s", p.jitterMs, p.gpuUtilPct, hudTxt);
            } else {
                snprintf(subStats, sizeof(subStats), "GPU %.0f%%  \x03  %d Hz  \x03  %s  \x03  %s", p.gpuUtilPct, p.dispMonHz, hudTxt, p.benchRec ? "REC LIVE" : "F7 Bench");
            }
            drawText(fMicro, hx0 + 14, hy0 + 33, subStats, (p.fgActive && p.hudStatus == 2) ? hudCol : txtMuted, 0.96f);
        } else if (isMin) {
            const int bx0 = (int)x0 + 14, bx1 = (int)x1 - 14;
            const int colW = (bx1 - bx0) / 4;
            auto drawCol = [&](int ci, const char* k, const char* v, const char* sub, UiColor valCol, UiColor subCol) {
                int cx = bx0 + ci * colW;
                drawText(fMicro, cx + 4, m_teleY0 + 2, k, txtDim, 1.0f);
                drawText(fNum,   cx + 4, m_teleY0 + 17, v, valCol, 1.0f);
                drawText(fMicro, cx + 4, m_teleY0 + 37, sub, subCol, 0.95f);
            };
            char v0[24], s0[24], v1[24], s1[24], v2[24], s2[24], v3[24], s3[24];
            if (p.fgActive) {
                snprintf(v0, sizeof(v0), "%.1f", p.baseFps);
                snprintf(s0, sizeof(s0), "%.1f ms", p.baseMs);
                snprintf(v1, sizeof(v1), "%.1f", p.outFps);
                if (realMult > 0.05f) snprintf(s1, sizeof(s1), "%.2f\x02/%d\x02  %.1fms", realMult, p.activeMult, p.outMs);
                else                  snprintf(s1, sizeof(s1), "%d\x02  %.1f ms", p.activeMult, p.outMs);
                snprintf(v2, sizeof(v2), "%.2f", p.jitterMs);
                snprintf(s2, sizeof(s2), "GPU %.0f%%", p.gpuUtilPct);
                if (p.mlfgGpuMs > 0.05f) snprintf(v3, sizeof(v3), "%.2f ms", p.mlfgGpuMs);
                else snprintf(v3, sizeof(v3), "-- ms");
                snprintf(s3, sizeof(s3), "%s", hudTxt);
            } else {
                snprintf(v0, sizeof(v0), "%.1f", p.baseFps);
                snprintf(s0, sizeof(s0), "FG OFF");
                snprintf(v1, sizeof(v1), p.selectedMode == 0 ? "DFG" : "%d\x02", p.selectedMode == 0 ? 0 : p.selectedMode);
                snprintf(s1, sizeof(s1), "Standby");
                snprintf(v2, sizeof(v2), "%.0f%%", p.gpuUtilPct);
                snprintf(s2, sizeof(s2), "GPU Load");
                snprintf(v3, sizeof(v3), "%d Hz", p.dispMonHz);
                snprintf(s3, sizeof(s3), "%s", p.benchRec ? "REC LIVE" : hudTxt);
            }
            drawCol(0, "BASE FPS", v0, s0, txtMain, txtMuted);
            drawCol(1, "OUTPUT",   v1, s1, multCol, multDegraded ? multCol : txtMuted);
            drawCol(2, "JITTER",   v2, s2, txtMain, txtMuted);
            drawCol(3, "MLFG GPU", v3, s3, txtMain, p.fgActive ? hudCol : txtMuted);
        } else {
            const int gx0 = (int)x0 + 12, gx1 = (int)x1 - 12;
            const int gap = 8;
            const int cw = (gx1 - gx0 - gap) / 2;
            const int ch = 36;
            UiRect c00{gx0, m_teleY0, gx0 + cw, m_teleY0 + ch};
            UiRect c10{gx0 + cw + gap, m_teleY0, gx0 + cw * 2 + gap, m_teleY0 + ch};
            UiRect c01{gx0, m_teleY0 + ch + 6, gx0 + cw, m_teleY0 + ch * 2 + 6};
            UiRect c11{gx0 + cw + gap, m_teleY0 + ch + 6, gx0 + cw * 2 + gap, m_teleY0 + ch * 2 + 6};

            char b1[32], b2[32];
            if (p.fgActive) {
                drawText(fMicro, c00.x0 + 10, c00.y0 + 4, "BASE", txtDim, 1.0f);
                snprintf(b1, sizeof(b1), "%.1f FPS", p.baseFps);
                drawText(fNum,   c00.x0 + 10, c00.y0 + 16, b1, txtMain, 1.0f);
                snprintf(b2, sizeof(b2), "%.1f ms", p.baseMs);
                int w2 = fSmall.measureWidth(b2);
                drawText(fSmall, c00.x1 - 10 - w2, c00.y0 + 18, b2, txtMuted, 1.0f);

                drawText(fMicro, c10.x0 + 10, c10.y0 + 4, "OUTPUT", txtDim, 1.0f);
                snprintf(b1, sizeof(b1), "%.1f FPS", p.outFps);
                drawText(fNum,   c10.x0 + 10, c10.y0 + 16, b1, multCol, 1.0f);
                if (realMult > 0.05f) snprintf(b2, sizeof(b2), "%.2f\x02/%d\x02", realMult, p.activeMult);
                else                  snprintf(b2, sizeof(b2), "%d\x02", p.activeMult);
                int mw = fMicro.measureWidth(b2) + 12;
                UiColor bFill = multDegraded ? UiColor::rgb(196, 48, 48) : accF;
                fillRoundedRect((float)(c10.x1 - 8 - mw), (float)(c10.y0 + 4), (float)(c10.x1 - 8), (float)(c10.y0 + 18), 4.0f, bFill.mul(1.1f), bFill.mul(0.85f), 0.96f);
                drawText(fMicro, c10.x1 - 8 - mw + 6, c10.y0 + 5, b2, UiColor::rgb(255,255,255), 1.0f);
                snprintf(b2, sizeof(b2), "%.1f ms", p.outMs);
                w2 = fMicro.measureWidth(b2);
                drawText(fMicro, c10.x1 - 10 - w2, c10.y0 + 21, b2, txtMuted, 0.95f);

                drawText(fMicro, c01.x0 + 10, c01.y0 + 4, "JITTER / GPU", txtDim, 1.0f);
                snprintf(b1, sizeof(b1), "%.2f ms", p.jitterMs);
                drawText(fNum,   c01.x0 + 10, c01.y0 + 16, b1, txtMain, 1.0f);
                snprintf(b2, sizeof(b2), "%.0f%%", p.gpuUtilPct);
                w2 = fSmall.measureWidth(b2);
                drawText(fSmall, c01.x1 - 10 - w2, c01.y0 + 6, b2, txtMuted, 1.0f);
                float gpuFrac = std::clamp(p.gpuUtilPct / 100.0f, 0.0f, 1.0f);
                if (isTact) drawSegmentedBar((float)(c01.x1 - 86), (float)(c01.y0 + 22), (float)(c01.x1 - 10), (float)(c01.y0 + 29), 8, gpuFrac, acc, trackBg);
                else        drawProgressBar ((float)(c01.x1 - 86), (float)(c01.y0 + 23), (float)(c01.x1 - 10), (float)(c01.y0 + 29), gpuFrac, acc, trackBg);

                drawText(fMicro, c11.x0 + 10, c11.y0 + 4, "MLFG GPU", txtDim, 1.0f);
                if (p.mlfgGpuMs > 0.05f) snprintf(b1, sizeof(b1), "%.2f ms", p.mlfgGpuMs);
                else                     snprintf(b1, sizeof(b1), "-- ms");
                drawText(fNum,   c11.x0 + 10, c11.y0 + 16, b1, txtMain, 1.0f);
                snprintf(b2, sizeof(b2), "%d Hz", p.dispMonHz);
                w2 = fMicro.measureWidth(b2);
                drawText(fMicro, c11.x1 - 10 - w2, c11.y0 + 5, b2, txtDim, 0.95f);
                w2 = fMicro.measureWidth(hudTxt);
                drawText(fMicro, c11.x1 - 10 - w2, c11.y0 + 20, hudTxt, hudCol, 1.0f);
            } else {
                drawText(fMicro, c00.x0 + 10, c00.y0 + 4, "STATUS", txtDim, 1.0f);
                snprintf(b1, sizeof(b1), "FG OFF  \x03  %.0f FPS", p.baseFps);
                drawText(fBody,  c00.x0 + 10, c00.y0 + 17, b1, txtMain, 1.0f);

                drawText(fMicro, c10.x0 + 10, c10.y0 + 4, "NEXT MODE", txtDim, 1.0f);
                if (p.selectedMode == 0) snprintf(b1, sizeof(b1), "DFG Auto (%d FPS)", p.dfgAuto ? p.vrrOutInt : p.dfgTargetFps);
                else                     snprintf(b1, sizeof(b1), "Fixed %d\x02 Frame Gen", p.selectedMode);
                drawText(fBody,  c10.x0 + 10, c10.y0 + 17, b1, acc, 1.0f);

                drawText(fMicro, c01.x0 + 10, c01.y0 + 4, "GPU / DISPLAY", txtDim, 1.0f);
                snprintf(b1, sizeof(b1), "%.0f%%  \x03  %d Hz", p.gpuUtilPct, p.dispMonHz);
                drawText(fBody,  c01.x0 + 10, c01.y0 + 17, b1, txtMain, 1.0f);

                drawText(fMicro, c11.x0 + 10, c11.y0 + 4, "BENCHMARK", txtDim, 1.0f);
                if (p.benchRec) {
                    int sec = (int)p.benchSec;
                    snprintf(b1, sizeof(b1), "REC %02d:%02d  [F7 Save]", sec / 60, sec % 60);
                } else {
                    snprintf(b1, sizeof(b1), "F7 Record CSV");
                }
                drawText(fBody,  c11.x0 + 10, c11.y0 + 17, b1, p.benchRec ? acc : txtMuted, 1.0f);
            }
        }

        if (canUseFastStats) {
            outDirtyY0 = (UINT)std::clamp(m_teleY0, 0, ph);
            outDirtyY1 = (UINT)std::clamp(m_teleY1, (int)outDirtyY0, ph);
            finalizeStraightAlphaRows((int)outDirtyY0, (int)outDirtyY1);
            if (recNeedsDraw && m_recY1 > m_recY0) {
                const int ry0 = std::clamp(m_recY0, 0, ph);
                const int ry1 = std::clamp(m_recY1, ry0, ph);
                finalizeStraightAlphaRows(ry0, ry1);
                if (outHdrDirtyY0 && outHdrDirtyY1) {
                    *outHdrDirtyY0 = (UINT)ry0;
                    *outHdrDirtyY1 = (UINT)ry1;
                } else {
                    outDirtyY0 = std::min<UINT>(outDirtyY0, (UINT)ry0);
                    finalizeStraightAlphaRows((int)outDirtyY0, (int)outDirtyY1);
                }
            }
        } else {
            outDirtyY0 = 0;
            outDirtyY1 = (UINT)ph;
            finalizeStraightAlphaRows(0, ph);
        }
    }

    const uint8_t* rgbaData() const { return m_rgba.data(); }
    int width() const { return m_w; }
    int height() const { return m_h; }

private:
    bool m_fontsInit = false;
    bool m_lutInit   = false;
    uint16_t m_unpremulScale[256] = {}; // fixed-point (255<<8)/a for zero-division straight-alpha unpack
    TrueTypeFont m_segoeTitle, m_segoeHero, m_segoeBody, m_segoeBold, m_segoeSmall, m_segoeMicro;
    TrueTypeFont m_bahnTitle, m_bahnBody, m_bahnBold, m_bahnSmall;
    TrueTypeFont m_monoBold, m_monoMed;

    int m_w = 0, m_h = 0;
    int m_teleY0 = 0, m_teleY1 = 0;
    int m_recX = 0, m_recY0 = 0, m_recY1 = 0, m_lastRecSec = -1;
    bool m_staticReady = false;
    std::vector<uint8_t> m_premul;       // L2-resident 8-bit premultiplied RGBA (753 KB vs 3.0 MB float!)
    std::vector<uint8_t> m_staticPremul; // cached static backdrop for <0.05ms stats-only updates!
    std::vector<uint8_t> m_rgba;         // straight-alpha RGBA8 output (w * h * 4)

    void ensureUnpremulLut() {
        if (m_lutInit) return;
        m_lutInit = true;
        m_unpremulScale[0] = 0;
        for (int a = 1; a < 256; a++) {
            m_unpremulScale[a] = (uint16_t)((255u * 256u + (unsigned)(a / 2)) / (unsigned)a);
        }
    }

    void beginCanvas(int w, int h) {
        m_w = std::clamp(w, 1, MAX_W);
        m_h = std::clamp(h, 1, MAX_H);
        m_premul.assign((size_t)m_w * (size_t)m_h * 4u, 0u);
        m_rgba.resize((size_t)m_w * (size_t)m_h * 4u);
    }

    static inline uint8_t toU8(float f) {
        int v = (int)(f * 255.0f + 0.5f);
        return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
    }

    inline void blendPixelU8(int x, int y, uint8_t cr, uint8_t cg, uint8_t cb, uint8_t a8) {
        if ((unsigned)x >= (unsigned)m_w || (unsigned)y >= (unsigned)m_h || a8 == 0u) return;
        uint8_t* p = &m_premul[((size_t)y * (size_t)m_w + (size_t)x) * 4u];
        if (a8 == 255u) {
            p[0] = cr; p[1] = cg; p[2] = cb; p[3] = 255u;
            return;
        }
        const uint32_t a = a8;
        const uint32_t inv = 255u - a;
        p[0] = (uint8_t)((cr * a + p[0] * inv + 127u) / 255u);
        p[1] = (uint8_t)((cg * a + p[1] * inv + 127u) / 255u);
        p[2] = (uint8_t)((cb * a + p[2] * inv + 127u) / 255u);
        p[3] = (uint8_t)(a + ((p[3] * inv + 127u) / 255u));
    }

    inline void blendPixel(int x, int y, UiColor c, float a) {
        if (a <= 0.002f) return;
        uint8_t a8 = (a >= 0.998f) ? 255u : toU8(a);
        blendPixelU8(x, y, toU8(c.r), toU8(c.g), toU8(c.b), a8);
    }

    void finalizeStraightAlphaRows(int yStart, int yEnd) {
        yStart = std::clamp(yStart, 0, m_h);
        yEnd   = std::clamp(yEnd, yStart, m_h);
        const size_t iStart = (size_t)yStart * (size_t)m_w;
        const size_t iEnd   = (size_t)yEnd   * (size_t)m_w;
        const uint8_t* src = m_premul.data();
        uint8_t* dst = m_rgba.data();
        for (size_t i = iStart; i < iEnd; i++) {
            const size_t o = i * 4u;
            const uint8_t pa = src[o + 3u];
            if (pa == 255u) {
                dst[o + 0u] = src[o + 0u];
                dst[o + 1u] = src[o + 1u];
                dst[o + 2u] = src[o + 2u];
                dst[o + 3u] = 255u;
            } else if (pa > 0u) {
                const uint32_t sc = m_unpremulScale[pa];
                uint32_t r = ((uint32_t)src[o + 0u] * sc + 128u) >> 8u;
                uint32_t g = ((uint32_t)src[o + 1u] * sc + 128u) >> 8u;
                uint32_t b = ((uint32_t)src[o + 2u] * sc + 128u) >> 8u;
                dst[o + 0u] = (uint8_t)(r > 255u ? 255u : r);
                dst[o + 1u] = (uint8_t)(g > 255u ? 255u : g);
                dst[o + 2u] = (uint8_t)(b > 255u ? 255u : b);
                dst[o + 3u] = pa;
            } else {
                dst[o + 0u] = dst[o + 1u] = dst[o + 2u] = dst[o + 3u] = 0u;
            }
        }
    }

    static inline float sdRounded(float px, float py, float cx, float cy, float hx, float hy, float r) {
        float qx = fabsf(px - cx) - hx + r;
        float qy = fabsf(py - cy) - hy + r;
        float mx = std::max(qx, 0.0f), my = std::max(qy, 0.0f);
        return sqrtf(mx * mx + my * my) + std::min(std::max(qx, qy), 0.0f) - r;
    }

    static inline float sdChamfer(float px, float py, float cx, float cy, float hx, float hy, float cut, bool topCut = true, bool botCut = true) {
        float dx = fabsf(px - cx) - hx;
        float dy = fabsf(py - cy) - hy;
        float dBox = std::max(dx, dy);
        bool isTop = (py < cy);
        if ((isTop && topCut) || (!isTop && botCut)) {
            float dDiag = (fabsf(px - cx) + fabsf(py - cy) - (hx + hy - cut)) * 0.70710678f;
            return std::max(dBox, dDiag);
        }
        return dBox;
    }

    // Perimeter-only drop shadow (skips 96% interior pixels -> ~30x faster!)
    void drawDropShadow(float x0, float y0, float x1, float y1, float r, float spread, float maxAlpha) {
        float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f + 1.0f;
        float hx = (x1 - x0) * 0.5f, hy = (y1 - y0) * 0.5f;
        int ix0 = std::max(0, (int)floorf(x0 - spread - 1.0f));
        int iy0 = std::max(0, (int)floorf(y0 - spread - 1.0f));
        int ix1 = std::min(m_w, (int)ceilf(x1 + spread + 1.0f));
        int iy1 = std::min(m_h, (int)ceilf(y1 + spread + 2.0f));
        int inX0 = (int)ceilf(x0 + r + 1.0f), inX1 = (int)floorf(x1 - r - 1.0f);
        int inY0 = (int)ceilf(y0 + r + 2.0f), inY1 = (int)floorf(y1 - r - 1.0f);
        for (int y = iy0; y < iy1; y++) {
            float py = y + 0.5f;
            bool skipMid = (y >= inY0 && y < inY1 && inX1 > inX0);
            for (int x = ix0; x < ix1; x++) {
                if (skipMid && x == inX0) { x = inX1 - 1; continue; }
                float d = sdRounded(x + 0.5f, py, cx, cy, hx, hy, r);
                if (d > 0.0f && d < spread) {
                    float t = 1.0f - d / spread;
                    blendPixelU8(x, y, 0u, 0u, 0u, toU8(t * t * maxAlpha));
                }
            }
        }
    }

    // Fast 4-corner-only SDF fillRoundedRect (zero sqrtf on 98% interior pixels -> ~50x faster!)
    void fillRoundedRect(float x0, float y0, float x1, float y1, float r, UiColor cTop, UiColor cBot, float alpha) {
        float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f;
        float hx = (x1 - x0) * 0.5f, hy = (y1 - y0) * 0.5f;
        r = std::min(r, std::min(hx, hy));
        int ix0 = std::max(0, (int)floorf(x0 - 1.0f));
        int iy0 = std::max(0, (int)floorf(y0 - 1.0f));
        int ix1 = std::min(m_w, (int)ceilf(x1 + 1.0f));
        int iy1 = std::min(m_h, (int)ceilf(y1 + 1.0f));
        int flatX0 = std::clamp((int)ceilf(x0 + r + 0.5f), ix0, ix1);
        int flatX1 = std::clamp((int)floorf(x1 - r - 0.5f), flatX0, ix1);
        int flatY0 = (int)ceilf(y0 + r + 0.5f);
        int flatY1 = (int)floorf(y1 - r - 0.5f);
        int edgeX0 = std::clamp((int)ceilf(x0 + 0.5f), ix0, ix1);
        int edgeX1 = std::clamp((int)floorf(x1 - 0.5f), edgeX0, ix1);
        float invH = 1.0f / std::max(y1 - y0, 1.0f);
        uint8_t aFull = toU8(alpha);
        for (int y = iy0; y < iy1; y++) {
            float py = y + 0.5f;
            UiColor c = UiColor::lerp(cTop, cBot, (py - y0) * invH);
            uint8_t cr = toU8(c.r), cg = toU8(c.g), cb = toU8(c.b);
            if (y >= flatY0 && y < flatY1) {
                for (int x = ix0; x < edgeX0; x++) {
                    float cov = std::clamp(0.5f - (x0 - (x + 0.5f)), 0.0f, 1.0f);
                    if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
                }
                for (int x = edgeX0; x < edgeX1; x++) blendPixelU8(x, y, cr, cg, cb, aFull);
                for (int x = edgeX1; x < ix1; x++) {
                    float cov = std::clamp(0.5f - ((x + 0.5f) - x1), 0.0f, 1.0f);
                    if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
                }
            } else {
                float covY = std::clamp(0.5f - (fabsf(py - cy) - hy), 0.0f, 1.0f);
                uint8_t aSpan = toU8(covY * alpha);
                for (int x = ix0; x < flatX0; x++) {
                    float d = sdRounded(x + 0.5f, py, cx, cy, hx, hy, r);
                    float cov = std::clamp(0.5f - d, 0.0f, 1.0f);
                    if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
                }
                if (aSpan > 0u) {
                    for (int x = flatX0; x < flatX1; x++) blendPixelU8(x, y, cr, cg, cb, aSpan);
                }
                for (int x = flatX1; x < ix1; x++) {
                    float d = sdRounded(x + 0.5f, py, cx, cy, hx, hy, r);
                    float cov = std::clamp(0.5f - d, 0.0f, 1.0f);
                    if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
                }
            }
        }
    }

    void fillRoundedRectClippedTop(float x0, float y0, float x1, float yCut, float r, UiColor cTop, UiColor cBot, float alpha) {
        float cx = (x0 + x1) * 0.5f, cy = (y0 + yCut + r) * 0.5f;
        float hx = (x1 - x0) * 0.5f, hy = (yCut + r - y0) * 0.5f;
        int ix0 = std::max(0, (int)floorf(x0 - 1.0f));
        int iy0 = std::max(0, (int)floorf(y0 - 1.0f));
        int ix1 = std::min(m_w, (int)ceilf(x1 + 1.0f));
        int iy1 = std::min(m_h, (int)ceilf(yCut));
        int flatX0 = std::clamp((int)ceilf(x0 + r + 0.5f), ix0, ix1);
        int flatX1 = std::clamp((int)floorf(x1 - r - 0.5f), flatX0, ix1);
        int flatY0 = (int)ceilf(y0 + r + 0.5f);
        int edgeX0 = std::clamp((int)ceilf(x0 + 0.5f), ix0, ix1);
        int edgeX1 = std::clamp((int)floorf(x1 - 0.5f), edgeX0, ix1);
        float invH = 1.0f / std::max(yCut - y0, 1.0f);
        uint8_t aFull = toU8(alpha);
        for (int y = iy0; y < iy1; y++) {
            float py = y + 0.5f;
            UiColor c = UiColor::lerp(cTop, cBot, (py - y0) * invH);
            uint8_t cr = toU8(c.r), cg = toU8(c.g), cb = toU8(c.b);
            if (y >= flatY0) {
                for (int x = ix0; x < edgeX0; x++) {
                    float cov = std::clamp(0.5f - (x0 - (x + 0.5f)), 0.0f, 1.0f);
                    if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
                }
                for (int x = edgeX0; x < edgeX1; x++) blendPixelU8(x, y, cr, cg, cb, aFull);
                for (int x = edgeX1; x < ix1; x++) {
                    float cov = std::clamp(0.5f - ((x + 0.5f) - x1), 0.0f, 1.0f);
                    if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
                }
            } else {
                float covY = std::clamp(0.5f - (y0 - py), 0.0f, 1.0f);
                uint8_t aSpan = toU8(covY * alpha);
                for (int x = ix0; x < flatX0; x++) {
                    float d = sdRounded(x + 0.5f, py, cx, cy, hx, hy, r);
                    float cov = std::clamp(0.5f - d, 0.0f, 1.0f);
                    if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
                }
                if (aSpan > 0u) {
                    for (int x = flatX0; x < flatX1; x++) blendPixelU8(x, y, cr, cg, cb, aSpan);
                }
                for (int x = flatX1; x < ix1; x++) {
                    float d = sdRounded(x + 0.5f, py, cx, cy, hx, hy, r);
                    float cov = std::clamp(0.5f - d, 0.0f, 1.0f);
                    if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
                }
            }
        }
    }

    // Perimeter-only strokeRoundedRect (skips 98% interior pixels -> ~75x faster!)
    void strokeRoundedRect(float x0, float y0, float x1, float y1, float r, float thick, UiColor cTop, UiColor cBot, float alpha) {
        float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f;
        float hx = (x1 - x0) * 0.5f, hy = (y1 - y0) * 0.5f;
        r = std::min(r, std::min(hx, hy));
        int ix0 = std::max(0, (int)floorf(x0 - 2.0f));
        int iy0 = std::max(0, (int)floorf(y0 - 2.0f));
        int ix1 = std::min(m_w, (int)ceilf(x1 + 2.0f));
        int iy1 = std::min(m_h, (int)ceilf(y1 + 2.0f));
        float padIn = std::max(r, thick) + 2.0f;
        int inX0 = (int)ceilf(x0 + thick + 2.0f), inX1 = (int)floorf(x1 - thick - 2.0f);
        int inY0 = (int)ceilf(y0 + padIn),       inY1 = (int)floorf(y1 - padIn);
        float invH = 1.0f / std::max(y1 - y0, 1.0f);
        float halfT = thick * 0.5f;
        for (int y = iy0; y < iy1; y++) {
            float py = y + 0.5f;
            UiColor c = UiColor::lerp(cTop, cBot, (py - y0) * invH);
            uint8_t cr = toU8(c.r), cg = toU8(c.g), cb = toU8(c.b);
            bool skipMid = (y >= inY0 && y < inY1 && inX1 > inX0);
            for (int x = ix0; x < ix1; x++) {
                if (skipMid && x == inX0) { x = inX1 - 1; continue; }
                float d = sdRounded(x + 0.5f, py, cx, cy, hx, hy, r);
                float ring = halfT + 0.5f - fabsf(d + halfT);
                if (ring > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(std::min(ring, 1.0f) * alpha));
            }
        }
    }

    void fillChamferedRect(float x0, float y0, float x1, float y1, float cut, UiColor cTop, UiColor cBot, float alpha, bool topCut = true, bool botCut = true) {
        float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f;
        float hx = (x1 - x0) * 0.5f, hy = (y1 - y0) * 0.5f;
        int ix0 = std::max(0, (int)floorf(x0 - 1.0f));
        int iy0 = std::max(0, (int)floorf(y0 - 1.0f));
        int ix1 = std::min(m_w, (int)ceilf(x1 + 1.0f));
        int iy1 = std::min(m_h, (int)ceilf(y1 + 1.0f));
        int flatY0 = topCut ? (int)ceilf(y0 + cut + 1.0f) : (int)ceilf(y0 + 1.0f);
        int flatY1 = botCut ? (int)floorf(y1 - cut - 1.0f) : (int)floorf(y1 - 1.0f);
        int edgeX0 = std::clamp((int)ceilf(x0 + 0.5f), ix0, ix1);
        int edgeX1 = std::clamp((int)floorf(x1 - 0.5f), edgeX0, ix1);
        float invH = 1.0f / std::max(y1 - y0, 1.0f);
        uint8_t aFull = toU8(alpha);
        for (int y = iy0; y < iy1; y++) {
            float py = y + 0.5f;
            UiColor c = UiColor::lerp(cTop, cBot, (py - y0) * invH);
            uint8_t cr = toU8(c.r), cg = toU8(c.g), cb = toU8(c.b);
            if (y >= flatY0 && y < flatY1) {
                for (int x = ix0; x < edgeX0; x++) {
                    float cov = std::clamp(0.5f - (x0 - (x + 0.5f)), 0.0f, 1.0f);
                    if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
                }
                for (int x = edgeX0; x < edgeX1; x++) blendPixelU8(x, y, cr, cg, cb, aFull);
                for (int x = edgeX1; x < ix1; x++) {
                    float cov = std::clamp(0.5f - ((x + 0.5f) - x1), 0.0f, 1.0f);
                    if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
                }
            } else {
                for (int x = ix0; x < ix1; x++) {
                    float d = sdChamfer(x + 0.5f, py, cx, cy, hx, hy, cut, topCut, botCut);
                    float cov = std::clamp(0.5f - d, 0.0f, 1.0f);
                    if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
                }
            }
        }
    }

    void strokeChamferedRect(float x0, float y0, float x1, float y1, float cut, float thick, UiColor cTop, UiColor cBot, float alpha) {
        float cx = (x0 + x1) * 0.5f, cy = (y0 + y1) * 0.5f;
        float hx = (x1 - x0) * 0.5f, hy = (y1 - y0) * 0.5f;
        int ix0 = std::max(0, (int)floorf(x0 - 2.0f));
        int iy0 = std::max(0, (int)floorf(y0 - 2.0f));
        int ix1 = std::min(m_w, (int)ceilf(x1 + 2.0f));
        int iy1 = std::min(m_h, (int)ceilf(y1 + 2.0f));
        int inX0 = (int)ceilf(x0 + thick + 2.0f), inX1 = (int)floorf(x1 - thick - 2.0f);
        int inY0 = (int)ceilf(y0 + cut + 2.0f),   inY1 = (int)floorf(y1 - cut - 2.0f);
        float invH = 1.0f / std::max(y1 - y0, 1.0f);
        float halfT = thick * 0.5f;
        for (int y = iy0; y < iy1; y++) {
            float py = y + 0.5f;
            UiColor c = UiColor::lerp(cTop, cBot, (py - y0) * invH);
            uint8_t cr = toU8(c.r), cg = toU8(c.g), cb = toU8(c.b);
            bool skipMid = (y >= inY0 && y < inY1 && inX1 > inX0);
            for (int x = ix0; x < ix1; x++) {
                if (skipMid && x == inX0) { x = inX1 - 1; continue; }
                float d = sdChamfer(x + 0.5f, py, cx, cy, hx, hy, cut);
                float ring = halfT + 0.5f - fabsf(d + halfT);
                if (ring > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(std::min(ring, 1.0f) * alpha));
            }
        }
    }

    void fillCircle(float cx, float cy, float r, UiColor c, float alpha) {
        int ix0 = std::max(0, (int)floorf(cx - r - 1.0f));
        int iy0 = std::max(0, (int)floorf(cy - r - 1.0f));
        int ix1 = std::min(m_w, (int)ceilf(cx + r + 1.0f));
        int iy1 = std::min(m_h, (int)ceilf(cy + r + 1.0f));
        uint8_t cr = toU8(c.r), cg = toU8(c.g), cb = toU8(c.b);
        for (int y = iy0; y < iy1; y++) {
            float dy = (y + 0.5f) - cy;
            for (int x = ix0; x < ix1; x++) {
                float dx = (x + 0.5f) - cx;
                float d = sqrtf(dx * dx + dy * dy) - r;
                float cov = std::clamp(0.5f - d, 0.0f, 1.0f);
                if (cov > 0.002f) blendPixelU8(x, y, cr, cg, cb, toU8(cov * alpha));
            }
        }
    }

    // Fast polynomial radial glow (zero expf() calls!)
    void drawAmbientGlow(float cx, float cy, float rx, float ry, UiColor c, float strength) {
        float radX = rx * 1.4f, radY = ry * 1.4f;
        int ix0 = std::max(0, (int)floorf(cx - radX));
        int iy0 = std::max(0, (int)floorf(cy - radY));
        int ix1 = std::min(m_w, (int)ceilf(cx + radX));
        int iy1 = std::min(m_h, (int)ceilf(cy + radY));
        float invRx = 1.0f / radX, invRy = 1.0f / radY;
        float addR = c.r * strength, addG = c.g * strength, addB = c.b * strength;
        for (int y = iy0; y < iy1; y++) {
            float dy = ((y + 0.5f) - cy) * invRy;
            float dy2 = dy * dy;
            uint8_t* row = &m_premul[(size_t)y * (size_t)m_w * 4u];
            for (int x = ix0; x < ix1; x++) {
                float dx = ((x + 0.5f) - cx) * invRx;
                float u = 1.0f - (dx * dx + dy2);
                if (u > 0.0f) {
                    float g = u * u;
                    uint8_t* p = row + (size_t)x * 4u;
                    uint8_t pa = p[3];
                    if (pa > 24u) {
                        int nr = (int)p[0] + (int)(addR * g * (float)pa);
                        int ng = (int)p[1] + (int)(addG * g * (float)pa);
                        int nb = (int)p[2] + (int)(addB * g * (float)pa);
                        p[0] = (uint8_t)(nr > pa ? pa : nr);
                        p[1] = (uint8_t)(ng > pa ? pa : ng);
                        p[2] = (uint8_t)(nb > pa ? pa : nb);
                    }
                }
            }
        }
    }

    void drawDivider(float x0, float x1, float y, UiColor c, float alpha) {
        int iy = (int)lroundf(y);
        if (iy < 0 || iy >= m_h) return;
        int ix0 = std::max(0, (int)floorf(x0));
        int ix1 = std::min(m_w, (int)ceilf(x1));
        uint8_t cr = toU8(c.r), cg = toU8(c.g), cb = toU8(c.b);
        for (int x = ix0; x < ix1; x++) {
            float fL = std::clamp(((float)x - x0) / 32.0f, 0.0f, 1.0f);
            float fR = std::clamp((x1 - (float)x) / 32.0f, 0.0f, 1.0f);
            blendPixelU8(x, iy, cr, cg, cb, toU8(alpha * fL * fR));
        }
    }

    void drawVertDivider(float x, float y0, float y1, UiColor c, float alpha) {
        int ix = (int)lroundf(x);
        if (ix < 0 || ix >= m_w) return;
        int iy0 = std::max(0, (int)floorf(y0));
        int iy1 = std::min(m_h, (int)ceilf(y1));
        uint8_t cr = toU8(c.r), cg = toU8(c.g), cb = toU8(c.b);
        for (int y = iy0; y < iy1; y++) {
            float fT = std::clamp(((float)y - y0) / 8.0f, 0.0f, 1.0f);
            float fB = std::clamp((y1 - (float)y) / 8.0f, 0.0f, 1.0f);
            blendPixelU8(ix, y, cr, cg, cb, toU8(alpha * fT * fB));
        }
    }

    void drawToggleSwitch(int x, int y, bool on, UiColor acc, UiColor trackBg, UiColor rim) {
        const float w = 30.0f, h = 16.0f;
        UiColor trFill = on ? acc.mul(0.80f) : trackBg;
        UiColor trRim  = on ? acc : rim;
        fillRoundedRect((float)x, (float)y, (float)x + w, (float)y + h, h * 0.5f, trFill.mul(1.12f), trFill.mul(0.88f), 0.96f);
        strokeRoundedRect((float)x, (float)y, (float)x + w, (float)y + h, h * 0.5f, 1.0f, trRim, trRim, 0.85f);
        float kx = on ? ((float)x + w - 8.0f) : ((float)x + 8.0f);
        float ky = (float)y + h * 0.5f;
        fillCircle(kx, ky + 0.6f, 5.6f, UiColor{0,0,0}, 0.28f);
        fillCircle(kx, ky, 5.4f, on ? UiColor::rgb(255, 255, 255) : UiColor::rgb(176, 188, 206), 1.0f);
    }

    void drawProgressBar(float x0, float y0, float x1, float y1, float frac, UiColor acc, UiColor trackBg) {
        float r = (y1 - y0) * 0.5f;
        fillRoundedRect(x0, y0, x1, y1, r, trackBg, trackBg, 0.95f);
        float fw = (x1 - x0) * std::clamp(frac, 0.0f, 1.0f);
        if (fw > 2.0f) {
            fillRoundedRect(x0, y0, x0 + std::max(fw, r * 2.0f), y1, r, acc, acc.mul(0.75f), 0.98f);
        }
    }

    void drawSegmentedBar(float x0, float y0, float x1, float y1, int segs, float frac, UiColor acc, UiColor trackBg) {
        float gap = 2.0f;
        float sw = ((x1 - x0) - gap * (segs - 1)) / (float)segs;
        int lit = (int)lroundf(std::clamp(frac, 0.0f, 1.0f) * (float)segs);
        for (int i = 0; i < segs; i++) {
            float sx0 = x0 + i * (sw + gap);
            float sx1 = sx0 + sw;
            UiColor c = (i < lit) ? acc : trackBg;
            fillRoundedRect(sx0, y0, sx1, y1, 1.5f, c, c.mul(0.85f), (i < lit) ? 0.96f : 0.85f);
        }
    }

    void drawText(const TrueTypeFont& font, int x, int y, const char* s, UiColor c, float alpha) {
        if (!font.ready() || !s) return;
        const uint8_t cr = toU8(c.r), cg = toU8(c.g), cb = toU8(c.b);
        const uint32_t aScale = toU8(alpha);
        int cx = x;
        for (const unsigned char* p = (const unsigned char*)s; *p; ++p) {
            const auto& g = font.getGlyph(*p);
            if (g.w > 0 && g.h > 0 && !g.alpha.empty()) {
                int gx0 = cx + g.offX;
                int gy0 = y  + g.offY;
                for (int gy = 0; gy < g.h; gy++) {
                    int py = gy0 + gy;
                    if ((unsigned)py >= (unsigned)m_h) continue;
                    const uint8_t* gRow = &g.alpha[(size_t)gy * (size_t)g.w];
                    for (int gx = 0; gx < g.w; gx++) {
                        uint8_t a8 = gRow[gx];
                        if (a8 == 0u) continue;
                        uint8_t effA = (aScale == 255u) ? a8 : (uint8_t)((a8 * aScale + 127u) / 255u);
                        blendPixelU8(gx0 + gx, py, cr, cg, cb, effA);
                    }
                }
            }
            cx += g.advX;
        }
    }

    void renderCompact(const ModernRenderParams& p, UiColor acc, UiColor accF, UINT& outW, UINT& outH) {
        const bool isTact = (p.themeId == THEME_TACTICAL);
        const bool isMin  = (p.themeId == THEME_MINIMAL);
        const TrueTypeFont& fBody = isTact ? m_bahnBody : m_segoeBody;
        const TrueTypeFont& fBold = isTact ? m_bahnBold : m_segoeBold;

        char msBuf[16];
        if (p.mlfgGpuMs >= 10.0f)      snprintf(msBuf, sizeof(msBuf), "%.1f ms", p.mlfgGpuMs);
        else if (p.mlfgGpuMs > 0.05f)  snprintf(msBuf, sizeof(msBuf), "%.2f ms", p.mlfgGpuMs);
        else                           snprintf(msBuf, sizeof(msBuf), "-- ms");

        char badge[20] = {};
        char mainTxt[96] = {};
        UiColor badgeFill = accF;
        if (p.showLogToast) {
            snprintf(badge, sizeof(badge), "LOG");
            if (p.logFeedResult == 2) {
                snprintf(mainTxt, sizeof(mainTxt), "Log Saved: %.28s", (p.logFeedFolder && p.logFeedFolder[0]) ? p.logFeedFolder : "Game Dir");
                badgeFill = UiColor::rgb(20, 146, 86);
            } else if (p.logFeedResult == 3) {
                snprintf(mainTxt, sizeof(mainTxt), "Collect Log failed");
                badgeFill = UiColor::rgb(190, 44, 44);
            } else {
                snprintf(mainTxt, sizeof(mainTxt), "Collecting diagnostic log...");
            }
        } else if (p.showBenchToast) {
            snprintf(badge, sizeof(badge), "BENCH");
            if (p.benchFeedState == 1) {
                snprintf(mainTxt, sizeof(mainTxt), "Recording started  \x03  F7 to stop & save");
                badgeFill = UiColor::rgb(190, 36, 44);
            } else {
                snprintf(mainTxt, sizeof(mainTxt), "Benchmark saved  (CSV + report)");
                badgeFill = UiColor::rgb(20, 146, 86);
            }
        } else if (p.showLiveProfToast) {
            snprintf(badge, sizeof(badge), p.isRdna3 ? "RDNA3" : "RDNA2");
            snprintf(mainTxt, sizeof(mainTxt), "Mode: %s  (Live)", p.modeTag ? p.modeTag : "");
        } else if (p.benchRec) {
            int sec = (int)p.benchSec;
            snprintf(badge, sizeof(badge), "REC %02d:%02d", sec / 60, sec % 60);
            badgeFill = UiColor::rgb(186, 34, 42);
            if (p.fgActive) snprintf(mainTxt, sizeof(mainTxt), "%d\x02  \x03  %.0f \x01 %.0f FPS  \x03  %s", p.activeMult, p.baseFps, p.outFps, msBuf);
            else            snprintf(mainTxt, sizeof(mainTxt), "FG OFF  \x03  %.0f FPS", p.baseFps);
        } else if (p.fgActive) {
            const float rMult = (p.baseFps > 1.0f && p.outFps > 1.0f) ? (p.outFps / p.baseFps) : 0.0f;
            const bool mWarn = (p.activeMult >= 2 && p.baseFps > 5.0f && rMult < ((float)p.activeMult * 0.80f));
            if (mWarn) badgeFill = UiColor::rgb(196, 48, 48);
            if (p.selectedMode == 0) snprintf(badge, sizeof(badge), "DFG %d\x02", p.activeMult);
            else                     snprintf(badge, sizeof(badge), "%d\x02", p.activeMult);
            if (rMult > 0.05f)
                snprintf(mainTxt, sizeof(mainTxt), "%.0f \x01 %.0f (%.2f\x02)  \x03  %s  \x03  %s", p.baseFps, p.outFps, rMult, msBuf, hudStatusShort(p.hudStatus));
            else
                snprintf(mainTxt, sizeof(mainTxt), "%.0f \x01 %.0f FPS  \x03  %s  \x03  %s", p.baseFps, p.outFps, msBuf, hudStatusShort(p.hudStatus));
        } else {
            snprintf(badge, sizeof(badge), "FG OFF");
            snprintf(mainTxt, sizeof(mainTxt), "%.0f FPS  \x03  MLFG -- ms", p.baseFps);
        }

        const int bw = fBold.measureWidth(badge) + 18;
        const int mw = fBody.measureWidth(mainTxt);
        const int pw = std::clamp(bw + mw + 38, 220, MAX_W);
        const int ph = 36;
        outW = (UINT)pw;
        outH = (UINT)ph;
        beginCanvas(pw, ph);

        UiColor bgTop = isMin ? UiColor::rgb(7, 8, 11) : (isTact ? UiColor::rgb(12, 15, 20) : UiColor::rgb(15, 19, 28));
        UiColor bgBot = isMin ? UiColor::rgb(10, 11, 15) : (isTact ? UiColor::rgb(18, 22, 31) : UiColor::rgb(21, 27, 40));
        UiColor rim   = isMin ? UiColor::rgb(42, 46, 58) : UiColor::lerp(UiColor::rgb(52, 66, 88), acc, 0.55f);

        drawDropShadow(3.0f, 3.0f, (float)pw - 3.0f, (float)ph - 3.0f, 11.0f, 3.0f, 0.44f);
        if (isTact) {
            fillChamferedRect(3.0f, 3.0f, (float)pw - 3.0f, (float)ph - 3.0f, 7.0f, bgTop, bgBot, 0.92f);
            strokeChamferedRect(3.0f, 3.0f, (float)pw - 3.0f, (float)ph - 3.0f, 7.0f, 1.2f, rim, rim.mul(0.75f), 0.90f);
        } else {
            fillRoundedRect(3.0f, 3.0f, (float)pw - 3.0f, (float)ph - 3.0f, 11.0f, bgTop, bgBot, isMin ? 0.94f : 0.90f);
            strokeRoundedRect(3.0f, 3.0f, (float)pw - 3.0f, (float)ph - 3.0f, 11.0f, 1.2f, rim, rim.mul(0.70f), 0.88f);
        }

        // Colored status/multiplier pill badge on left
        fillRoundedRect(9.0f, 8.0f, (float)(9 + bw), 28.0f, 6.5f, badgeFill.mul(1.18f), badgeFill.mul(0.84f), 0.98f);
        drawText(fBold, 9 + 9, 9, badge, UiColor::rgb(255, 255, 255), 1.0f);
        drawText(fBody, 9 + bw + 11, 10, mainTxt, UiColor::rgb(244, 248, 255), 1.0f);

        finalizeStraightAlphaRows(0, ph);
    }
};

} // namespace mfg
