# NoExcuse

**NoExcuse (`noexcuse-fg`) — ML Frame Generation (2×–6×) for RDNA 4, 3, and 2**

[![Latest Release](https://img.shields.io/github/v/release/versodv/noexcuse-fg?label=Release&color=c266fa)](https://github.com/versodv/noexcuse-fg/releases/latest)
[![CI Build & Audit](https://github.com/versodv/noexcuse-fg/actions/workflows/ci.yml/badge.svg)](https://github.com/versodv/noexcuse-fg/actions/workflows/ci.yml)
[![License: Source-Available](https://img.shields.io/badge/License-Source--Available%20(All%20Rights%20Reserved)-orange.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20DX12-0078D6)](README.md)

**NoExcuse** (`noexcuse-fg`) is a source-available DirectX 12 wrapper and Multi-Frame Generation engine (`DFG`, `2×`–`6×`) for AMD FidelityFX FSR 4.0.2 MLFG, built without requiring OptiScaler. It targets single-player PC gamers using AMD RDNA 4, RDNA 3/3.5, and RDNA 2 GPUs on Windows 10 or Windows 11. To use it, you need the release archive (`amd_fidelityfx_framegeneration_dx12.dll`, `~2.6 MB`) and your own user-supplied official AMD FSR 4.0.2 DLL.

> [!NOTE]
> **`NoExcuse v1.5.5.6` Stable Released:** Introduces the **Split `pass190_multi` + `pass190_nohud_post` Architecture** with **`u7` per-wave `rw_ghostMask` fast-skip** — restoring full RDNA 3 wave occupancy (`~3,332` DXIL lines, `0.000 ms` post-pass cost on `HUDLess=YES` games and `+0.003 ms` delta on `HUDLess=NO` at 1440p `3×`), cutting *Cyberpunk 2077* `3×` `100% Native` MLFG GPU time from `2.77 ms` (`3.69 ms` peak) down to **`2.28 ms` avg (`1.93–2.93 ms` active, `GPU 90–92%`, `194.2 FPS`)** while upgrading `3×` swaying dialogue `gapDeghost` and floating inter-letter `bg3d` cleanup. Includes all `v1.5.5.5` features: native **`No-HUDLess` 1×1 px HUD/Crosshair/Swaying Dialogue/Wipe-In UI protection** (zero OptiScaler), **Pre-Staged RT Sub-Frame Blit Pacing**, **RDNA 3 (`54`-pass) & RDNA 2 (`Split-K`) speedups**, **zero-restart live `MODE: [100%] [75%] [50%]`**, **zero-stutter 5-theme TrueType DX12 overlay**, **Async Compute GPU timestamps**, and **Tear-Free Mailbox (`TearFree=1`)**. Zero shader rebuild required on RDNA 3/4 when upgrading from `v1.5.5.2+`. Download from [Releases](https://github.com/versodv/noexcuse-fg/releases).

> [!CAUTION]
> **Single-Player Only — Anti-Cheat Warning:** This project uses DLL proxying, DirectX 12 PSO/SwapChain hooking, and runtime in-memory patching. Do not use it in online or multiplayer games protected by anti-cheat software (Easy Anti-Cheat, BattlEye, Ricochet, Vanguard, VAC, etc.), as it may trigger detection and result in a permanent account ban.

> [!IMPORTANT]
> **Source-Only & Zero AMD Binaries:** Neither this repository nor its binary releases contain any AMD DLLs, neural weights, or derived DXIL shaders. On RDNA 3/3.5 and RDNA 2, local shader packs (`rdna3_island.bin`, `rdna2_shaders.bin`, `rdna2_int8_shaders.bin`, `rdna2_int8_static_shaders.bin`) are compiled on your PC by `setup_shaders.bat` from your own official AMD FSR 4.0.2 DLL.

---

## Highlights

| Feature | Summary |
| :--- | :--- |
| RDNA 4 Native Backend | Detects hardware FP8 WMMA GPUs and runs native AMD MLFG with our `DFG / 2×–6×` MFG layer using no shader packs (tested on RX 9070 XT — works, no logs yet). |
| RDNA 3 / 3.5 Backend | Converts FP8 island weights to FP16 on a shadow buffer and replaces hot passes with hardware FP16 WMMA kernels. |
| RDNA 2 Backend & Live Profiles | Compiles DXIL MLFG passes into 4 zero-restart hot-swappable profiles: `NATIVE` (FP16 SW-WMMA), `QUALITY` (Dynamic INT8), `BALANCED` (Hybrid INT8), and `FAST` (`75%` / `50%` Scaled Neural + 100% full-res `pass190`). |
| Multi-Frame Generation (`DFG / 2×–6×`) | Inserts interpolated sub-frames dynamically (`DFG`, with anti-oscillation probe backoff) or at fixed `2×` through `6×` multipliers with lazy VRAM ring allocation. |
| Uniform `1/N` Early-G0 Pacer | Patches all 5 FSR 4.0.2 SwapChain pacer copies with 12 DXGI backbuffers and Early-G0 deadline pacing to keep frame delivery even. |
| Auto / Off / Manual VRR Cap | Cycles live between monitor refresh auto-tracking (`AUTO`), uncapped output (`OFF`), and a manual `30–600 Hz` ceiling (`MAN`). |
| AMD Anti-Lag 2 Interop | Marks extra interpolated presents via AMD's SwapChain PrivateData interface so Anti-Lag 2 keeps 1:1 real-frame pacing balance. |
| In-Game DX12 Overlay (`Home`) | Interactive top-right profile button (live zero-restart `NATIVE / QUALITY / BALANCED / FAST [75% ↔ 50%]` on RDNA 2; `NATIVE` on RDNA 3/4), multiplier pills, frame timings, HDR transfer handling, GPU timestamps, and `COLLECT LOG [ENTER]`. |
| DX12 Game Hook & OS Support | Intercepts standard and monolithic FidelityFX DX12 layouts, unlocks Windows 10, verifies `_orig.dll`, and includes a `>4K` safety guard. |

### Live In-Game Showcase (RX 7800 XT @ 1440p — Crimson Desert)

<p align="center">
  <img src="docs/images/crimson_desert_mfg_preview.webp" alt="Crimson Desert live 2x to 6x Multi-Frame Generation preview on RX 7800 XT 1440p" width="800">
</p>

*Live `2× → 4× → 5× → 6×` Multi-Frame Generation switching in Crimson Desert (`2560×1440`, RX 7800 XT, `RDNA3 FP16 NATIVE`) with the interactive `[Home]` DX12 overlay.*

<p align="center">
  <img src="docs/images/crimson_desert_2x_4x_5x_6x_grid.jpg" alt="Crimson Desert 2x, 4x, 5x, and 6x live HUD comparison grid on RX 7800 XT 1440p" width="880">
</p>

*Side-by-side live `[Home]` overlay captures on RX 7800 XT (`2560×1440`, FSR Quality, Anti-Lag 2 active): **`2×` (`133.2 FPS`, `1.54 ms` MLFG)** · **`4×` (`223.5 FPS`, `1.97 ms` MLFG)** · **`5×` (`281.5 FPS`, `2.23 ms` MLFG)** · **`6×` (`287.4 FPS`, `2.63 ms` MLFG)**.*

> [!NOTE]
> The animated preview and screenshots above were recorded live via **AMD Radeon ReLive (`1440p @ 120 FPS AV1`)**; real in-game FPS and frame pacing without screen recording overhead are higher, and the embedded WebP preview is compressed to `20 FPS` for GitHub README size limits.

---

## Architecture Overview

```mermaid
flowchart TB
    Game["Game Engine (DX12)"]

    Game -- "FFX API" --> Wrap["src/wrapper.cpp\nFFX Proxy & GPU Detect (only 1 active):\nRDNA 4 Native · RDNA 3 FP16 WMMA · RDNA 2 FP16/INT8"]
    Wrap -- "Patch / hook PSOs" --> Orig["Official AMD FSR 4.0.2 (.dll.old / _orig.dll)\n+ Parametric pass190(t) (11 unique k/N for N=2..6)"]

    Game -- "DXGI Present()" --> MFG["src/mfg_swapchain.h\nDFG / 2x-6x · All 5 AMD Pacer Copies Patched · Anti-Lag 2"]
    Orig -- "MLFG + extra sub-frames" --> MFG

    MFG -- "Uniform 1/N Present()" --> DXGI["Real DXGI SwapChain4\n12 Backbuffers · VRR-Safe"]
    MFG --> Tele["src/mfg_telemetry.h\nGPU Timestamps · F7 Bench CSV · Logs"]
    MFG --> UI["src/mfg_overlay.h\nDX12 Compute [Home] UI"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for memory layouts, pass/kernel counts, DXIL-to-HLSL lowering, SwapChain hook paths, `bcrypt.dll` verification, and Anti-Lag 2 protocol details.  
See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for RX 7800 XT 1440p measurements comparing FSR 4.0.2 MLFG vs FSR 3.1.6 and the hardware input-latency template.

---

## Quick Installation (No Compiler Required)

1. Download the latest release archive (`noexcuse-fg-v1.5.5.4-release.zip`) from [Releases](https://github.com/versodv/noexcuse-fg/releases) and extract it to a folder such as `C:\NoExcuse\`.
2. Double-click `install_game.bat` (or drag your game folder onto it):
   - **Step 1 (Automatic once per PC):** Checks your GPU and `%LOCALAPPDATA%\RDNA3-MLFG\` cache. On **RDNA 4 (RX 9000)**, shader compilation is skipped automatically. On **RDNA 3/3.5 & RDNA 2**, existing `v1.5.5.2` shader packs are reused automatically (`v1.5.5.1` and earlier trigger an automatic one-time ~20 s pack refresh to `v1.5.5.2`); on a fresh PC, it scans Steam, Epic Games, GOG, XboxGames, and Downloads/Desktop (`.dll` & AMD SDK `.zip`) for your official AMD FSR 4.0.2 (`~28.3 MB`) DLL, or shows a guided prompt to select a local `.dll` / AMD SDK `.zip` or open AMD's official FidelityFX SDK page in your browser, then builds the local shader packs automatically. *(You can also run `setup_shaders.bat` manually at any time.)*
   - **Step 2:** Select your game folder. The installer backs up original DLLs to `.dll.old` and installs the proxy DLL plus `rdna3_mlfg.ini`. Run `install_game.ps1 -Uninstall` to restore.
3. Launch the game, enable FSR Frame Generation in settings, and press `Home` to choose `DFG`, `2×`–`6×`, cycle `VRR CAP` (`AUTO / OFF / MAN`), or press `↑` on RDNA 2 to switch **`NATIVE` / `QUALITY` / `BALANCED` / `FAST` (`75% ↔ 50%`) live with zero restart**!

> Türkçe kurulum rehberi için: [docs/INSTALL_TR.md](docs/INSTALL_TR.md)

### RDNA 2 Precision / Speed Profiles (`v1.5.5` — Zero-Restart Live Hot-Swap)

RDNA 4 *(tested on RX 9070 XT — works, no logs yet)* and RDNA 3/3.5 run in **`NATIVE`** hardware mode *(optional power-user `NeuralScale=75/50` `.ini` override is available for RDNA 3/3.5 APUs)*. On **RDNA 2 (RX 6000)**, you can switch across all four profiles — and sub-toggle `FAST` between **`75%`** and **`50%`** (`[Enter]` or dedicated `RES` row in the menu) — **live in-game without restarting** (or via `RDNA2Int8=0/1/2/3` + `NeuralScale=0/75/50` in `rdna3_mlfg.ini`):

| Profile (`RDNA2Int8`) | Backend | 4-Scene OutRGB PSNR vs. RDNA 3 (`v1.5.5.2`, 1440p) | RX 6800 1440p (`v1.5.4–v1.5.5` baseline) — `2×` MLFG | RX 6800 1440p (`v1.5.4–v1.5.5` baseline) — `4×` / `6×` / `DFG` |
| :--- | :--- | :---: | :---: | :---: |
| **`NATIVE`** (`0`) | FP16 SW-WMMA (`100%` res · stock AMD I/O) | `49.32 dB` SDR · `49.74 dB` Night · `48.77 dB` HDR | `7.14 ms` (`71.7 → 143.3 FPS`) | `4×`: `7.30 ms` · `6×`: `7.55 ms` · `DFG`: `211.2 FPS` (`107.9` 1% Low, `0.34 ms` jitter) |
| **`QUALITY`** (`1`) | Dynamic INT8 (`47/78` DP4A · `100%` res · stock AMD I/O) | `41.23 dB` SDR · `39.85 dB` Night · `39.60 dB` HDR · `19.80 dB` FastM | **`5.76 ms` (`-19.7%`, `1.24×`)** (`150.3 FPS`) | `DFG`: **`219.2 FPS`** (`137.6` 1% Low · `0.30 ms` jitter · `5.80 ms` MLFG) |
| **`BALANCED`** (`2`) | Hybrid INT8 (`100%` res · stock AMD I/O) | **`35.28 dB` SDR · `35.57 dB` Night · `36.12 dB` HDR** · `16.79 dB` FastM | **`4.36 ms` (`-38.9%`, `1.64×`)** (`84.5 → 169.1 FPS`) | `4×`: **`4.98 ms`** · `6×`: **`5.26 ms`** · `DFG`: `218.3 FPS` (`127.7` 1% Low) |
| **`FAST 75%`** (`3`, **Default** ≤1440p) | Hybrid INT8 (`75%` Neural + **100% full-res `pass190`**) | `26.05 dB` SDR · `27.32 dB` Night · `19.98 dB` HDR | **`3.30 ms` (`-53.8%`, `2.16×`)** (`103.7 → 207.4 FPS`, `0.22 ms` jitter) | `4×`: **`3.90 ms`** (`311.2 FPS`, `0.17 ms`) · `6×`: **`4.43 ms`** (`340.7 FPS`) · `DFG`: **`224.5 FPS`** (**`172.5` 1% Low `+59.9%`**, **`0.16 ms`** jitter) |
| **`FAST 50%`** (`3`, Default 4K / Live Toggle) | Hybrid INT8 (`50%` Neural + **100% full-res `pass190`**) | `26.96 dB` SDR · `24.83 dB` Night · `19.00 dB` HDR | **`2.81 ms` (`-60.6%`, `2.54×`)** (`122.4 → 244.7 FPS`, `0.20 ms` jitter) | `4×`: **`3.35 ms`** · `6×`: **`4.15 ms`** (**`398.1 FPS`**, `241.5` 1% Low, `188.8` 0.1% Low) |

**Which RDNA 2 profile should I pick?** Because switching is **live with zero restart** (`~5.3–7.0 ms` one-time warm PSO compile on first visit, `0.0 ms` thereafter; `0 MB` extra startup RAM), you can compare every tier right inside your game:
- **`FAST 75%`** — Best all-around 1440p/1080p sweet spot: `-53.8%` MLFG cost (`3.30 ms`), highest `DFG` `1% Low` (`172.5 FPS`) and lowest `0.16 ms` jitter, while `pass190` + game depth/motion vectors remain 100% full resolution.
- **`FAST 50%`** — Maximum GPU headroom (`2.81 ms`, `-60.6%`, `2.54×` faster than `NATIVE`) for 4K displays, `4×–6×` high-Hz monitors (`240–360 Hz`), or RX 6600–6700 XT cards.
- **`QUALITY` / `BALANCED`** — Full `100%` neural grid with bit-exact stock AMD I/O (`pass0/152/190`) for maximum HDR/SDR pixel fidelity (`35.3–41.2 dB`).
- **`NATIVE`** — Exact FP16 SW-WMMA reference (`49.3 dB` SDR / `48.8 dB` HDR vs RDNA 3 hardware).

> [!NOTE]
> Physical RX 6800 timing figures above are `v1.5.4–v1.5.5` baseline measurements captured in *Cyberpunk 2077* (`2560×1440 @ 240 Hz`, FSR 4 Balanced `59%`, `RT=OFF`, `Async=ON`, `Anti-Lag 2=0x0C`). In `v1.5.5.2`, `QUALITY` expands from `19` to `47` DP4A INT8 passes (`Res192/96/48` PreQ + `FN48-up` Dynamic PreQ) and `BALANCED` gains `+5.24 dB` SDR / `+2.37 dB` Night / `+2.28 dB` HDR via calibrated static scales and dynamic `pass50`/`pass88` (with `'R2S2'` shader pack refresh).
> **Live Zero-Restart Fixed-Scene Verification (`v1.5.5` on RX 6800, FSR 4 Quality `67%`, `2×`, `VRR=OFF`, `94–99% GPU`):** Switching live on the exact same stationary camera frame progressed **`NATIVE` `125.8 FPS` (`7.73 ms`) → `QUALITY` `133.5 FPS` (`6.00 ms`) → `BALANCED` `138.0 FPS` (`5.06–5.78 ms`) → `FAST 75%` `145.1 FPS` (`4.28 ms`) → `FAST 50%` `154.0 FPS` (`3.06–3.19 ms`, `+22.4%` net FPS, `-60.4%` MLFG GPU)** across **110+ live hot-swaps (`97,463` presents, `0` errors, `0 MB` VRAM drift)** with `3×` averaging `229.1 FPS` (`0.20 ms` jitter) and `4×` averaging `249.8 FPS` (`0.16 ms` jitter).

*Quality metrics above report PSNR on 4 synthetic `2560×1440` OOD scenes (`ood_psnr.exe`) and 3 ground-truth `2560×1440` scenes (`bench_scale_vs_fsr31.exe`) on RX 7800 XT. SSIM/FLIP, temporal stability, and per-tile PSNR are not yet measured.*

---

## Tested Hardware

Only configurations backed by evidence in this repository and its benchmark/verification logs are marked `Tested`.

| GPU Generation | Card | Game / Suite | Version | Status |
| :--- | :--- | :--- | :--- | :--- |
| RDNA 3 | AMD Radeon RX 7800 XT | Cyberpunk 2077 (1440p), Crimson Desert (1440p, `2×–6×` + `DFG`), Resident Evil Requiem (1440p HDR10 PQ, `2×–6×` + `DFG` & `ForceRDNA2=1`) & DX12 Verification Suite | v1.0.0–v1.5.5.3 | Tested |
| RDNA 3 / 3.5 | Other RX 7000 GPUs & 780M / 890M / 8060S APUs | — | — | Untested (`TODO` — reports welcome) |
| RDNA 2 | AMD Radeon RX 6800 | Cyberpunk 2077 (1440p, `NATIVE / QUALITY / BALANCED / FAST 75% / FAST 50%`, `2×–6×` & `DFG AUTO` @ 240 Hz) | v1.5.2–v1.5.5 | Tested (`FAST 75%` `3.30 ms` · `FAST 50%` `2.81 ms` verified on real hardware) |
| RDNA 2 | AMD Radeon RX 6700 XT | Cyberpunk 2077 | v1.5.3 | Tested |
| RDNA 4 | RX 9060 / 9070 / 9070 XT | Native FP8 + MFG-Only hook path | v1.4.8–v1.5.5.3 | Tested on RX 9070 XT (works, no logs yet — [submit RDNA 4 log](.github/ISSUE_TEMPLATE/rdna4_test_report.yml)) |

- **VRR-Capped Jitter (`RX 7800 XT`):** `0.03 ms` measured sub-frame jitter in `4×` (`57.9 Base → 231.6 Out FPS` @ 240 Hz).
- **Uncapped Throughput (`RX 7800 XT`, `VRR: OFF`):** `92.14` avg base FPS reaching `277–325 FPS` in `3×` and `335–412.6 FPS` in `4×` (up to `722.5 FPS` in menus).
- **DX12 Verification Harness (`tests/test_mfg_swapchain.cpp`):** Passes `ResizeBuffers` (`hr=0x00000000`, `devRem=0x00000000`), SwapChain presentation (`bufCount=3→12`) across `2×–6×`, and static `objdump -p` zero-MinGW-DLL audit.

### Compatible Games

| Game | API / FSR Layout | Tested GPU | Working Modes | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Cyberpunk 2077 | DX12 (`WRAP_DX12`) | RX 7800 XT, RX 6800, RX 6700 XT (`v1.5.3`) | DFG / 2×–6× | Primary test title at 1440p; `Home` overlay, Anti-Lag 2 (`0x0C`) and VRR cap verified |
| Crimson Desert | DX12 (`Modular FG`) | RX 7800 XT | DFG / 2×–6× | 1440p FSR Quality (`Async=OFF`, `HUDLess=YES`, `Anti-Lag 2`), `fifo=2` verified across `2×–6×` |
| Resident Evil Requiem | DX12 (`Modular FG`, auto-upgraded to FSR 4.0.2) | RX 7800 XT (RDNA 3 & `ForceRDNA2=1`) | DFG / 2×–6× | RE Engine, 1440p HDR10 PQ, FSR Quality `67%`, `HUDLess=YES`, `Async=OFF`; up to `381.2 FPS` @ `6×` (`0.10 ms` jitter) on RDNA 3 and `229.2 FPS` @ `4×` / `278.2 FPS` @ `5×` in RDNA 2 `FAST 75%` final boss fight |
| *Game Name (Template)* | DX12 (`Modular` / `Monolithic`) | `TODO` | `TODO` | Add via PR or [Bug Report](.github/ISSUE_TEMPLATE/bug_report.yml) |

### Known Issues

- **RDNA 4 Formal Telemetry Pending:** Confirmed working on RX 9070 XT, but formal `COLLECT LOG` / benchmark reports from physical RX 9000 hardware are still pending.
- **Resolutions Above 4K (`>3840×2160`):** RDNA 3/3.5 and RDNA 2 shadow islands cover up to 4K; when `AllowAbove4K=0` (default), higher resolutions fall back cleanly for safety.
- **Anti-Lag 2 Input Latency Numbers:** Hardware click-to-photon measurements (`Anti-Lag 2 ON vs. OFF`) are `TODO` in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#7-input-latency-hardware-measurement-template--anti-lag-2-on-vs-off).
- *Report Template:* Use **Home -> COLLECT LOG [ENTER]** in-game and attach the generated `mlfg_log_*.txt` via `.github/ISSUE_TEMPLATE/`.

---

## In-Game Controls

| Key | Action |
| :--- | :--- |
| `Home` *(configurable via `MenuKey`)* | Show or hide the overlay menu (`MenuKey=Home` in `rdna3_mlfg.ini` supports `Insert`, `End`, `F1`–`F12`, `Numpad0`–`9`, `Tilde`, or VK code) |
| `↑` / `↓` | Select menu row (`MODE`, `VRR CAP`, `DFG TARGET`, RDNA 2 `RES`, or bottom-right `COLLECT LOG`) |
| `←` / `→` | Switch mode (`DFG / 2×–6×`), switch RDNA 2 `RES` (`100% / 75% / 50%`) live, or adjust manual Hz / target FPS (`Shift` for coarse step) |
| `Enter` / Left-Click | Cycle `VRR CAP`, toggle `DFG TARGET`, cycle RDNA 2 `RES`, or run `COLLECT LOG [ENTER]` (disabled if `Telemetry=0`); `Space` stays unbound so it passes straight to the game |
| `1–6` / `0–9` / `Backspace` | Pick `DFG / 2×–6×` on `MODE`, or type exact manual Hz (`30–600`) / DFG target FPS (`40–600`) |
| `F12` / `F9–F11` / `Shift+F10–F11` | Global mode shortcuts (`F12`=DFG, `F9`=2×, `F10`=3×, `F11`=4×, `Shift+F10`=5×, `Shift+F11`=6×) |
| `PageUp` / `F8` | Toggle persistent compact 1-line FPS HUD (`Multiplier | Base->Out FPS | MLFG ms`; configurable via `FpsCounterKey` & `FpsCounter=1`) |
| `F7` | Start/stop benchmark capture (`FG=OFF`, `2×–6×`, `DFG`); writes `rdna_mlfg_bench_<YYYYMMDD_HHMMSS>.csv` & `_report.txt` next to the game `.exe` and in `%LOCALAPPDATA%\RDNA3-MLFG\` (plus `rdna_mlfg_benchmark_report.txt` on exit) |

> When reporting an issue, attach the file generated via **Home -> COLLECT LOG** (*Sorun bildirirken Home -> COLLECT LOG ile oluşan dosyayı ekleyin*).

### Overlay Mode Colors

| Mode | Accent Color | Hex |
| :--- | :--- | :--- |
| `DFG` | Purple / Violet | `#C266FA` |
| `2×` | Cyan / Sky Blue | `#33B8FA` |
| `3×` | Emerald Green | `#2EE694` |
| `4×` | Amber / Orange | `#FAAD2E` |
| `5×` | Coral Red | `#FA5C3D` |
| `6×` | Magenta / Pink | `#FA389E` |

> Color is only a visual helper hint; the active mode and profile (`NATIVE (RDNA4 FP8)` / `NATIVE (RDNA3 FP16)` / `NATIVE (SW-WMMA)` / `QUALITY (INT8 DYN)` / `BALANCED (INT8 HYB)` / `FAST 75%` / `FAST 50%`) are always shown in text *(Renk yardımcı ipucudur, asıl bilgi yazıdır)*.

---

## Building From Source (Developers)

Requires Windows 10/11 (x64), MinGW-w64 / w64devkit (`g++` C++17, `windres`), and `dxc.exe` from the Windows SDK or [DirectXShaderCompiler releases](https://github.com/microsoft/DirectXShaderCompiler/releases).

Build `amd_fidelityfx_framegeneration_dx12.dll` and `tools_bin\` without any AMD DLL:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1
```

To also run the 720p DX12 SwapChain verification suite (`DFG / 2×–6×` + `ResizeBuffers`):
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1 `
    -OrigDll "C:\path\to\official\amd_fidelityfx_framegeneration_dx12.dll" `
    -RunTests
```

Optional flags: `-DxcPath <path>`, `-MingwBin <dir>`, `-SkipShaders`, `-Jobs <N>` (default `8`).

---

## Repository Layout

```text
├── src/                      # Wrapper DLL, MFG SwapChain engine, overlay, and telemetry
│   ├── wrapper.cpp           # FFX API proxy, FP8->FP16 converter, D3D12 PSO/buffer hooks
│   ├── mfg_swapchain.h       # DFG / 2x-6x engine, 5/5 pacer hook, Anti-Lag 2 0x0C tagger
│   ├── mfg_overlay.h         # DX12 CS 6.6 overlay renderer & hotkey controller
│   ├── mfg_telemetry.h       # GPU timestamps, VRAM polling, CSV/report & COLLECT LOG writer
│   ├── exports.def           # Official FFX API exports
│   └── version.rc            # DLL version metadata (zero embedded shader packs)
├── tools/                    # Source shader transpilers, HLSL generators & packers
├── tests/                    # 720p DX12 SwapChain (2x-6x) & overlay verification harness
├── third_party/ffx_sdk/      # Official MIT-licensed AMD FidelityFX SDK API headers
├── config/                   # Documented sample rdna3_mlfg.ini
├── scripts/                  # build.ps1, setup_shaders.bat/.ps1, install_game.bat/.ps1
└── docs/                     # Architecture, RX 7800 XT benchmarks, TR install guide, images/
```

---

## Privacy, Telemetry & VirusTotal Verification

- **Local metrics collected:** FPS (`Base` / `Out`), frametime, jitter, D3DKMT GPU usage %, optional `ID3D12QueryHeap` MLFG GPU ms, VRAM usage/budget, GPU name and vendor/device ID, backend path, driver/OS/CPU/RAM info, display/render/HDR resolution, and read-only game config summaries.
- **Zero network calls:** Logs (`rdna_mlfg.log`), benchmark reports (`rdna_mlfg_benchmark_report.txt`), `[F7]` CSVs, and `COLLECT LOG` snapshots (`mlfg_log_*.txt` with `%USERPROFILE%` masked) stay strictly on local storage.
- **Opt-out in `rdna3_mlfg.ini`:** Set `Telemetry=0` to disable metric collection, reports, CSV export, and `COLLECT LOG`; set `GpuTimestamps=0` to disable `ID3D12QueryHeap` / `ResolveQueryData` calls; set `DisableLog=1` to disable `rdna_mlfg.log`.
- **Binary Checksums & VirusTotal:** Releases are compiled on GitHub Actions from public source, audited with `objdump -p`, and published with per-release `SHA256SUMS.txt` and automatic VirusTotal scan links in [Releases](https://github.com/versodv/noexcuse-fg/releases) ([`v1.5.5.3`](https://github.com/versodv/noexcuse-fg/releases/tag/v1.5.5.3) · [`v1.5.5.2`](https://github.com/versodv/noexcuse-fg/releases/tag/v1.5.5.2) · [`v1.5.5.1`](https://github.com/versodv/noexcuse-fg/releases/tag/v1.5.5.1) · [`v1.5.5` Stable](https://github.com/versodv/noexcuse-fg/releases/tag/v1.5.5)). Compare local hashes via `Get-FileHash -Algorithm SHA256 .\amd_fidelityfx_framegeneration_dx12.dll`.
  - *Note:* Unsigned Windows proxy DLLs and setup executables bundled in archives can trigger isolated generic heuristic flags; compiling from source via `scripts/build.ps1` produces a verifiable local binary.

---

## Disclaimer & License

This project is an independent **source-available** project governed by its **[All Rights Reserved License](LICENSE)** (view, audit, and personal local builds permitted; redistribution, derivative distribution, and commercial use prohibited without written permission from `versodv`) and has **no affiliation with or endorsement from AMD**. You must provide your own copy of the official AMD FSR DLLs, and using them remains subject to their applicable AMD EULAs.  
"AMD", "Radeon", "RDNA", and "FidelityFX" are trademarks of Advanced Micro Devices, Inc. `third_party/ffx_sdk/` redistributes official AMD FidelityFX SDK C headers under their original MIT License.
