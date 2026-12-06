# NoExcuse __TAG__ (`noexcuse-fg`) — Native No-HUDLess HUD/Dialogue Protection, RT Pacing, Modern TrueType Overlay & RDNA 3/2 Speedups

> [!NOTE]
> **Stable Release (`__TAG__`):** Consolidates all `v1.5.5.5-preview.1` through `preview.4` upgrades and introduces **engine-agnostic `No-HUDLess` HUD/Crosshair/Dialogue/Wipe-In UI protection** plus **Pre-Staged RT Sub-Frame Blit Pacing**:
> - **Native `No-HUDLess` Full-Res HUD, Crosshair & Swaying Dialogue Protection (Zero OptiScaler, Zero `HUDLess` Required):**
>   - **1×1 px Screen-Space HUD & Crosshair Lock (`detectNoHudlessPin`):** When a game provides no `HUDLess` texture or a broken all-black `HUDLess` signal (e.g., *Cyberpunk 2077*), locks static HUD bars, crosshairs, minimaps, and thin text via 3D G-buffer splat vs 2D screen-space motion contradiction while preserving moving 3D world geometry (poles, characters, vehicles).
>   - **Swaying Dialogue / Visor UI & `Wipe-In` Bar Protection (`applyNoHudlessUiFix`):** Handles `1–14 px/frame` visor-inertia dialogue widgets, `1–2 px` vertical dividers, translucent dark dialogue backdrops (suppressing fast 3D splat bleed into slow 2D UI layers), and horizontal highlight wipe-in animations without letter cross-aliasing or background ghosting.
>   - **Fast Splat-Aware `AUTO-HUDLESS-GUARD` + `2X` Coverage:** Detects broken all-black `HUDLess` textures in `~0.4 s` using 3D splat motion and applies full `No-HUDLess` protection across `2×` through `6×` / `DFG` (`0` extra cost when a game's `HUDLess` is healthy).
> - **Pre-Staged Sub-Frame Blit Pacing (`Blit → Sleep → Present`):** Submits interpolated sub-frame blits immediately after each `Present()` rotates the backbuffer — giving `G1..G4` a full `4–7 ms` GPU head start ahead of heavy Ray Tracing / `DispatchRays` workloads across all games.
> - **RDNA 3 & RDNA 2 MLFG GPU Speedups:**
>   - **RDNA 3 `54`-Pass HW-WMMA Pipeline (`46 → 54`):** Adds 8 bit-exact `Split-K=6` FP16 HW-WMMA `Res192` passes (`pass 26..47`, `0.010 → 0.008 ms/pass`) and replaces `AmdExtOp 0x29` loads with zero-AmdExt direct `Load4` across all 54 passes (`-155 KB` shader footprint).
>   - **Optimized `pass 190` & `pass 152` (RDNA 3 & RDNA 2):** Adds `[WaveSize(32)]`, uniform `WaveActiveAnyTrue` guards, pure-flow `4× Gather` skip (`0.193 → 0.178 ms`, `51.7 dB` visually lossless), and `3× Store4` writes in `pass 152`.
>   - **RDNA 2 Zero-Loop Split-K Kernels:** Upgrades `Res96` (`Split-K=6`), `Res128` (`Split-K=8`), `Res192` (`Split-K=12`), and `pass 59` (16-wave Split-K=4).
>   - **RX 7800 XT `2560×1440` Verified Timings:** RDNA 3 `100% NATIVE` `1.45 ms` (`~1.34 ms` idle), `75% BALANCED` **`0.985 ms`**, `50% FAST` **`0.750 ms`**; RDNA 2 (`ForceRDNA2=1`) `FAST 50%` **`1.128 ms`** (`1.091 ms` idle, `47.38 dB`).
> - **Live Zero-Restart `MODE: [100%] [75%] [50%]` on RDNA 3 & RDNA 2:**
>   - Unified `[Home]` menu layout: Row 1 **`MFG : [DFG] [2X] [3X] [4X] [5X] [6X]`**, Row 4 **`MODE: [100%] [75%] [50%]`** (`0.0 ms` instant zero-restart neural scaling on RDNA 3: `Native / Balanced 75% / Fast 50%`; and live hot-swap on RDNA 2: `Balanced / Fast 75% / Fast 50%`, auto-saved to `rdna3_mlfg.ini`).
> - **Modern TrueType Multi-Theme Overlay (`OverlayTheme=` in INI & Live in `[Home]` Menu):**
>   - **Zero-Stutter L2-Resident Dirty-Rect Renderer (Fixed in `preview.3`):** Uses an 8-bit integer premultiplied canvas (`753 KB`), 4-corner-only SDF, perimeter-only shadows/strokes, static backdrop caching, 250 ms telemetry refresh, and dirty-rect GPU uploads (`~0.055–0.091 ms` CPU per stats update — even while live **`F7` `REC 00:xx`** recording is active: `0.090 ms` steady / `0.112 ms` on 1Hz tick, **~19.5× faster** than full redraw, eliminating Present-thread overlay stutter completely!).
>   - **Async INI Settings Save:** Debounced `rdna3_mlfg.ini` writes run off the Present thread so live mode/scale switching has zero single-frame disk-I/O hitches.
>   - **5 Themes** (all preserving dynamic multiplier accent colors `DFG / 2×–6×`, zero external DLLs via `gdi32!GetGlyphOutlineW`, full SDR / HDR10 PQ / scRGB support): **`Fluent Glass`** *(default)*, **`Tactical HUD`**, **`Minimal OLED`**, **`Compact Pro`**, and **`Classic`** *(exact saved original 5×7 pixel-art HUD)*.
>   - **Clean Footer, Instant `F6` / `F7` Notifications & Per-Scale Benchmark Reports:** Moves `Collect Log` to global **`[F6]`** hotkey alongside **`[F7]`** Benchmark with instant live notifications and a live red `REC` header pill; `F7` CSV now exports `scale_pct` (`100/75/50`) and automatically splits the summary report by scale when multiple scales are benchmarked in one run.
> - **Async Compute Profiling, Hardened HUDLess Guard, Live Diagnostic Overlay & Tear-Free Mailbox:**
>   - **Async Compute (`D3D12_COMMAND_LIST_TYPE_COMPUTE`) Hardware GPU Timestamps:** Accurate live `MLFG GPU ms` in Async Compute FG games (e.g., Cyberpunk 2077 `Async=ON`: `1.68 / 1.33 / 1.07 ms` across `100% / 75% / 50%`), with `ResizeBuffers`-safe device-level timestamp lifetime (`0` errors).
>   - **Hardened `AUTO-HUDLESS-GUARD` + `2X` Mode Coverage:** Exact-zero (`rgb1Any > 0.0002`) protection so dark night scenes (`1/255` SDR & `1/1023` HDR10 PQ) never false-trigger, multi-frame hysteresis (`blackStreak` decay + confirmation), bounded cap (`seq <= 18000`), and `2X` passthrough guard coverage (`6/6 PASS` RX 7800 XT dark-scene regression suite).
>   - **Realized Multiplier (`OUT/BASE`) & Live `HUDLess` Guard Badge:** All 5 overlay themes and the compact FPS counter now show realized multiplier (`realMult / targetMult`, turning coral below `80%` to expose silent FG drops immediately) plus live `HUD OK` / `HUD FBCK` / `HUD FIX` / `HUD CHK` / `HUD OFF` status.
>   - **Tear-Free Mailbox & VSync Fix (`TearFree=0/1` + `HighPriorityPresentQueue=1`):** No longer forces `DXGI_PRESENT_ALLOW_TEARING` when in-game VSync (`syncInterval > 0`) or `TearFree=1` is enabled (uses zero-stall VBlank-synced Mailbox `Present(0, 0)` — verified locking `1:1` scanout `197 pres/s ≈ 201 ref/s` vs `390 ref/s` tearing in Cyberpunk 2077), and automatically upgrades `NORMAL`-priority AMD SwapChain queues to `PRIORITY_HIGH`.
> - **All `v1.5.5.5-preview.1` Cross-Engine Fixes Included:** Read-only `ffxConfigure` crash fix (`0xC0000005`), multi-context/menu-only `ffxDispatch` hardening, `pass190`/scaled scRGB matrix + `NaN`/alpha=1.0/camera-cut HUD fixes, Auto-HUDLess loading-screen guard, 10-bit SDR overlay fix, `ResizeBuffers1(0)` fallback, and telemetry `NaN`/DRS log-flood protection.
> - **Upgrading from `v1.5.5.2` / `v1.5.5.3` / `v1.5.5.4`:** **Zero shader rebuild required on RDNA 3/4** (just replace the DLL); on **RDNA 2**, run **`setup_shaders.bat`** (or `install_game.bat`) once (~20 s) to get the new faster `Res96/128/192` + `pass 59` shader packs!

> [!CAUTION]
> **Single-Player Only — Anti-Cheat Warning:** Do NOT use this project in online or multiplayer games protected by Anti-Cheat (EAC, BattlEye, Ricochet, Vanguard, VAC, etc.).

> [!IMPORTANT]
> **Zero Proprietary Binaries / Local Shader Generation:** No AMD DLLs, neural weights, or derived shaders are included in this repository or its release archives; the wrapper DLL is compiled from source on GitHub Actions and audited via `objdump -p` for zero MinGW/pthread runtime dependencies. On **RDNA 4** *(tested on RX 9070 XT — works, formal logs pending)*, no local shader packs are used. On **RDNA 3/3.5 & RDNA 2**, local shader packs (`rdna3_island.bin`, `rdna2_shaders.bin`, `rdna2_int8_shaders.bin`, `rdna2_int8_static_shaders.bin`) are compiled locally on your PC from your own official AMD FSR 4.0.2 (`4.0.2.4555`, `~28.3 MB`) DLL.

## What's New in __TAG__ (vs `v1.5.4` Stable)

### 1. Zero-Restart Live Profile & Scale Hot-Swapping on RDNA 2
- **Switch Profiles Live In-Game (`0` Restarts):** Press `Home` → `↑` to focus the top-right profile button on RDNA 2:
  - **`←` / `→`** switches live across **`NATIVE` · `QUALITY` · `BALANCED` · `FAST`** on the very next frame and saves immediately to `rdna3_mlfg.ini`.
  - **`Enter`** while on **`FAST`** live-toggles between **`FAST 75%`** and **`FAST 50%`** (`NeuralScale=75/50`).
  - **Left-Click** cycles all 5 states (`NATIVE → QUALITY → BALANCED → FAST 75% → FAST 50%`) live.
- **Lazy, Zero-Overhead Architecture:**
  - **Lazy Multi-Profile PSO Cache:** Only the active profile's PSOs are compiled at startup (`0 MB` extra startup RAM). First switch to another profile takes `~5.3–7.0 ms` from the driver shader cache; every subsequent switch is **`0.0 ms`**.
  - **Lazy Weight-Arena GPU Sync:** All RDNA 2 contexts reserve the `16.6 MB` weight arena up front (`0 MB` extra VRAM when starting in INT8; `+5.4 MB` if starting in `NATIVE`). Switching between FP16 and INT8 uploads only the `5.44 MB` INT8 tail via `CopyBufferRegion` (`<0.1 ms` with `NON_PIXEL_SHADER_RESOURCE ↔ COPY_DEST` barrier).
  - **Verified on BOTH Direct & Async Compute Queues (`allowAsyncWorkloads=true`):** 7-step live hot-swap sequence (`NATIVE → QUALITY → BALANCED → FAST 75 → FAST 50 → FAST 75 → NATIVE → FAST 50`) + `ResizeBuffers(1600×900)` passes with **`devRem=0x00000000`**.
  - **Context-Recreate Sync:** Changing in-game resolution/graphics settings preserves the live-selected profile across `ffxDestroyContext` / `ffxCreateContext`.

### 2. New 4-Profile RDNA 2 Ladder + `FAST` Scaled-Neural Engine (`75%` & `50%`)
- **4 Clean Profiles** (`RDNA2Int8=0/1/2/3`):
  - **`NATIVE` (`0`):** FP16 SW-WMMA (`100%` res, stock AMD `pass0/152/190`).
  - **`QUALITY` (`1`):** Dynamic INT8 DP4A (`100%` res, stock AMD `pass0/152/190`).
  - **`BALANCED` (`2`):** Hybrid Static + Dynamic INT8 (`100%` res, stock AMD `pass0/152/190`).
  - **`FAST` (`3`, Default on RDNA 2):** Hybrid INT8 on a **`75%`** (default ≤1440p) or **`50%`** (default 4K) internal neural grid (`pass0..pass189`) feeding **100% full-resolution `pass190` synthesis** with 100% full-resolution game depth & motion vectors (`splat0/splat1`), reusing the `'R2S2'` `rdna2_int8_static_shaders.bin` pack.
- **Sidecar Scaled I/O PSOs (`psoPass0Scaled` / `psoPass152Scaled` / `psoPass190Scaled`):**
  - Scaled I/O shaders are compiled as sidecar PSOs and swapped in **only** when `75%` or `50%` scale is active.
  - All `100%` profiles (`NATIVE`, `QUALITY`, `BALANCED`) execute **100% unmodified stock AMD `pass0`, `pass152`, and `pass190`**, restoring bit-exact `v1.5.4` SDR/Night/HDR PSNR (`49.32 dB` SDR / `49.74 dB` Night / `48.77 dB` HDR 1000-nit).
- **RDNA 3 / RDNA 4 UX Unchanged:** Keeps a single clean **`NATIVE`** button in `[Home]` (power users can still set `NeuralScale=75` or `50` in `rdna3_mlfg.ini` for RDNA 3/3.5 APUs).

## Physical RX 6800 1440p Benchmarks (`v1.5.4–v1.5.5` Baseline, *Cyberpunk 2077*, `2560×1440 @ 240 Hz`)

*Test setup: AMD Radeon RX 6800, FSR 4 Balanced (`59%`), `RT=OFF`, `Async=ON`, `Anti-Lag 2=0x0C`.*

| Profile | `2×` MLFG GPU (vs `NATIVE`) | `2×` Out FPS & Jitter | `4×` MLFG GPU / Out FPS | `6×` MLFG GPU / Out FPS | `DFG AUTO` @ 240 Hz |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`NATIVE`** (`0`) | `7.14 ms` (`1.00×`) | `143.3 FPS` (`71.7` base) | `7.30 ms` | `7.55 ms` | `211.2 FPS` (`107.9` 1% Low · `0.34 ms` jitter) |
| **`QUALITY`** (`1`) | **`5.76 ms`** (`-19.7%`, `1.24×`) | `150.3 FPS` | — | — | **`219.2 FPS`** (`137.6` 1% Low · `0.30 ms` jitter) |
| **`BALANCED`** (`2`) | **`4.36 ms`** (`-38.9%`, `1.64×`) | `169.1 FPS` (`84.5` base) | **`4.98 ms`** | **`5.26 ms`** | `218.3 FPS` (`127.7` 1% Low · `0.35 ms` jitter) |
| **`FAST 75%`** (`3`) | **`3.30 ms`** (**`-53.8%`**, `2.16×`) | **`207.4 FPS`** (`103.7` base · **`0.22 ms`**) | **`3.90 ms`** / **`311.2 FPS`** (`0.17 ms`) | **`4.43 ms`** / **`340.7 FPS`** | **`224.5 FPS`** (**`172.5` 1% Low `+59.9%`** · **`0.16 ms`**) |
| **`FAST 50%`** (`3`) | **`2.81 ms`** (**`-60.6%`**, `2.54×`) | **`244.7 FPS`** (`122.4` base · **`0.20 ms`**) | **`3.35 ms`** | **`4.15 ms`** / **`398.1 FPS`** (`241.5` 1% Low) | Visually verified live at `99% GPU` (`2.98–3.01 ms` MLFG) |

*Note: `MLFG_2X` on RX 6800 follows `≈ 2.28 ms (non-scalable dispatch/pass190 floor) + 2.08 ms × scale²` (`4.36 ms @ 100%`, `3.30 ms @ 75%`, `2.81 ms @ 50%`).*

### Live Fixed-Scene 5-Mode Hot-Swap Verification (`v1.5.5` on Physical RX 6800)
*Same stationary camera frame in Cyberpunk 2077 (`2560×1440`, FSR 4 Quality `67%`, `2×`, `VRR=OFF`, `Async=ON`, `HUDLess=YES`, `Anti-Lag 2=0x0C`, `94–99% GPU`):*

| Live Profile (Zero Restart) | Base FPS (`ms`) | Out FPS (`ms`) | `MLFG` GPU (`ms`) | Net Gain vs `NATIVE` |
| :--- | :---: | :---: | :---: | :---: |
| **`NATIVE (SW-WMMA)`** | `62.9` (`15.9 ms`) | `125.8` (`8.0 ms`) | `7.73 ms` | Baseline |
| **`QUALITY (INT8 DYN)`** | `66.7` (`15.0 ms`) | `133.5` (`7.5 ms`) | `6.00 ms` | **`-22.4%` MLFG** · `+6.1%` FPS |
| **`BALANCED (INT8 HYB)`** | `69.0–69.4` (`14.0–14.5 ms`) | `138.0–138.7` (`7.2 ms`) | `5.06–5.78 ms` | **`-25%`–`-35%` MLFG** · `+9.7%` FPS |
| **`FAST (75% INT8)`** | `72.6` (`13.8 ms`) | `145.1` (`6.8 ms`) | `4.28 ms` | **`-44.6%` MLFG** · **`+15.3%` FPS** |
| **`FAST (50% INT8)`** | **`77.0`** (`13.0 ms`) | **`154.0`** (`6.5 ms`) | **`3.06–3.19 ms`** | **`-60.4%` MLFG (`2.53×`)** · **`+22.4%` FPS** |

*Session stress test: **110+ live hot-swaps** (`5.7 / 6.3 ms` first warm PSO compile, `0.0 ms` all subsequent switches), `97,463` total presents, `18,314` MFG bursts, `21,838` Anti-Lag 2 tags, `0` errors, flat `5570–5572 MB` VRAM (`0 MB` drift), `3× = 229.1 FPS` (`0.20 ms` jitter), `4× = 249.8 FPS` (`0.16 ms` jitter).*

## Tested Games & Live *Resident Evil Requiem* Verification (`__TAG__`)

### Verified Compatible Games
| Game | Engine | API / FSR Layout | Tested GPU | Working Modes |
| :--- | :--- | :--- | :--- | :---: |
| **Cyberpunk 2077** | REDengine 4 | DX12 (`WRAP_DX12`) | RX 7800 XT, RX 6800, RX 6700 XT | `DFG / 2×–6×` |
| **Crimson Desert** | BlackSpace Engine | DX12 (`Modular FG`) | RX 7800 XT | `DFG / 2×–6×` |
| **Resident Evil Requiem** (`re9.exe`) | RE Engine | DX12 (`Modular FG`, auto-upgraded to FSR 4.0.2) | RX 7800 XT (RDNA 3 & `ForceRDNA2=1`) | `DFG / 2×–6×` |

### *Resident Evil Requiem* (`2560×1440 @ 240 Hz`, HDR10 PQ, FSR Quality `67%`, `HUDLess=YES`, `Async=OFF`)
- **RDNA 3 `NATIVE` (`82,888` real presents, `17,036` MFG bursts, `0` errors):**
  - `FG=OFF`: `120.8 Base / 121.8 Out` (`0.98 ms` jitter)
  - `2×`: **`143.1 FPS`** (`71.4` base, `92.9` 1% Low, `0.17 ms` jitter, `1.41 ms` MLFG GPU)
  - `3×` (`126.0 s`): **`215.5 FPS`** (`71.9` base, `170.1` 1% Low, `139.0` 0.1% Low, `0.14 ms` jitter, `1.61 ms` MLFG GPU)
  - `4×`: **`264.7 FPS`** (`66.1` base, `215.9` 1% Low, `0.10 ms` jitter, `1.89 ms` MLFG GPU)
  - `5×` (`67.7 s`): **`336.3 FPS`** (`67.3` base, `232.6` 1% Low, `209.3` 0.1% Low, `0.10 ms` jitter, `2.04 ms` MLFG GPU)
  - `6×` (`28.1 s`): **`381.2 FPS`** (`63.6` base, `293.8` 1% Low, `210.1` 0.1% Low, `0.10 ms` jitter, `2.29 ms` MLFG GPU)
  - `DFG AUTO` @ 240 Hz: **`217.7 FPS`** (`0.13 ms` jitter, `1.85 ms` MLFG GPU)
- **RDNA 2 Path (`ForceRDNA2=1`, Final Boss Fight, `v1.5.5.2` `'R2S2'` Packs & Default `FAST 75%`, `0` errors):**
  - `4×` (`184.0 s` continuous boss fight): **`229.2 FPS`** (`57.3` base, `186.8` 1% Low, `0.14 ms` jitter, `2.18 ms` avg MLFG GPU; `FAST 75%` bursts **`1.90–2.18 ms`**, `242–248 FPS`)
  - `5×`: **`278.2 FPS`** (`55.7` base, `210.4` 1% Low, `0.15 ms` jitter, `2.66 ms` MLFG GPU)
  - Live 4-profile hot-swap during `4×` boss fight (`0.0 ms` subsequent switches): **`NATIVE` `2.81–2.84 ms` → `QUALITY` (`47/78` DP4A) `2.57–2.66 ms` → `BALANCED` (`'R2S2'`) `2.48 ms` → `FAST 75%` `1.90–2.18 ms`**.

## PSNR & Sustained GPU Timing Verification (RX 7800 XT, `2560×1440`, `__TAG__`)

### A) 4-Scene OOD OutRGB PSNR vs RDNA 3 HW-WMMA Reference (`ood_psnr.exe`)
| Profile | Normal SDR | OOD Night | OOD HDR 1000-nit | OOD FastMotion |
| :--- | :---: | :---: | :---: | :---: |
| **`RDNA2 NATIVE`** (`100%`, stock AMD I/O) | **`49.32 dB`** (`52.51` SM) | **`49.74 dB`** (`49.68` SM) | **`48.77 dB`** (`44.05` SM) | `24.49 dB` |
| **`RDNA2 QUALITY`** (`100%`, `47/78` DP4A, stock AMD I/O) | **`41.23 dB`** | **`39.85 dB`** | **`39.60 dB`** | **`19.80 dB`** |
| **`RDNA2 BALANCED`** (`100%`, stock AMD I/O) | **`35.28 dB`** (`28.62` SM) | **`35.57 dB`** (`27.23` SM) | **`36.12 dB`** (`27.25` SM) | **`16.79 dB`** (`17.59` SM) |
| **`RDNA2 FAST 75%`** (`75%` sidecar + 100% `pass190`) | `26.05 dB` | `27.32 dB` | `19.98 dB` | `8.29 dB` |
| **`RDNA2 FAST 50%`** (`50%` sidecar + 100% `pass190`) | `26.96 dB` | `24.83 dB` | `19.00 dB` | `9.46 dB` |

### B) 3-Scene Ground-Truth PSNR + Sustained 1440p GPU Timing (`bench_scale_vs_fsr31.exe`, RX 7800 XT, `hooks=0` for `100%`)
| Profile | Sustained `FG_ONLY` (1440p) | Scene 0 (Pan+Fence) | Scene 1 (FastPan) | Scene 2 (Complex) |
| :--- | :---: | :---: | :---: | :---: |
| **`RDNA3 NATIVE`** (`100%`) | `1.36 ms` | `28.46 dB` | `9.97 dB` | `33.55 dB` |
| **`RDNA2 NATIVE`** (`100%`) | `2.24 ms` (`1.00×`) | `28.46 dB` | `9.97 dB` | `33.50 dB` |
| **`RDNA2 QUALITY`** (`100%`) | — | `28.30 dB` | `10.00 dB` | `33.46 dB` |
| **`RDNA2 BALANCED`** (`100%`) | `2.03–2.06 ms` | `28.58 dB` | `10.44 dB` | `33.72 dB` |
| **`RDNA2 FAST 75%`** (`75%`, `profile_rdna2`) | **`1.41 ms`** | — | — | — |
| **`RDNA2 FAST 50%`** (`50%`, `profile_rdna2`) | **`1.14 ms`** | — | — | — |

*Measured metrics: PSNR, MAE, and `ID3D12QueryHeap` GPU timestamps. `QUALITY` `ood_psnr` (`19/78 -> 47/78` DP4A) verified on RX 7800 XT (`profile_rdna2 = 2.1436 ms`); `BALANCED` `1.9290 ms`, `FAST 75%` `1.4092 ms`, `FAST 50%` `1.1388 ms`. SSIM/FLIP, temporal stability, and per-tile PSNR are not yet measured.*

## Quick Installation
1. Extract `__ZIPNAME__` to any folder (e.g. `C:\NoExcuse\`).
2. Double-click **`install_game.bat`** (or drag & drop your game folder onto it):
   - **Step 1 (Automatic once per PC):** Existing `v1.5.5.2` shader packs are reused automatically (`v1.5.5.1` and earlier trigger an automatic one-time ~20 s refresh). On fresh PCs, skips shader compilation on **RDNA 4**, and auto-scans Steam, Epic Games, GOG, XboxGames, and Downloads/Desktop (`.dll` & AMD SDK `.zip`) on **RDNA 3/3.5 & RDNA 2**.
   - **Step 2:** Select your game folder to install the proxy DLL and `rdna3_mlfg.ini`.
3. Launch the game, enable FSR Frame Generation, and press **`Home`** *(configurable via `MenuKey` in `rdna3_mlfg.ini`)* to configure `DFG / 2×–6×`, `VRR CAP`, or switch RDNA 2 resolution profiles live — and press **`PageUp`** anytime to toggle the persistent 1-line FPS + `MLFG MS` counter!

## Checksums (SHA-256) & VirusTotal
```text
__ZIPHASH__  __ZIPNAME__
__DLLHASH__  amd_fidelityfx_framegeneration_dx12.dll
```
- **VirusTotal (`__ZIPNAME__`)**: https://www.virustotal.com/gui/file/__ZIPHASH__
- **VirusTotal (`amd_fidelityfx_framegeneration_dx12.dll`)**: https://www.virustotal.com/gui/file/__DLLHASH__
*(Automatically populated and submitted during the GitHub Actions release build.)*
