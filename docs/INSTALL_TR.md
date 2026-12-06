# NoExcuse (`noexcuse-fg`) — RDNA 4, 3 ve 2 için ML Frame Generation, 2×–6×

**NoExcuse** (`noexcuse-fg`), **AMD RDNA 4** (`RX 9060 / 9070 / 9070 XT` — doğal FP8 WMMA, sadece MFG katmanı; *RX 9070 XT'de çalıştığı doğrulandı, resmi log bekleniyor*), **AMD RDNA 3 / 3.5** (`RX 7000`, ROG Ally `780M / 890M / 8060S` — donanımsal FP16 WMMA) ve **AMD RDNA 2** (`RX 6000` — saf SM 6.6 Software-WMMA & INT8 DP4A, `fifo=2` Hibrit Pacer + G0 Telafisi) kartlarında **FSR 4.0.2 MLFG + Multi-Frame Generation (`DFG / 2× / 3× / 4× / 5× / 6×`)** çalıştırır. *(Canlı oyun testleri `RX 7800 XT`, `RX 6800` ve `RX 6700 XT` üzerinde **Cyberpunk 2077**, **Crimson Desert** ve **Resident Evil Requiem** oyunlarında loglu olarak doğrulanmıştır.)*

**Sıfır tescilli binary ve sıfır türetilmiş shader dağıtımı** prensibiyle tasarlanmıştır: hazır yayınlanan `amd_fidelityfx_framegeneration_dx12.dll` (`~2.2 MB`) içinde **hiçbir AMD DLL'i, model ağırlığı veya türetilmiş shader yoktur**. RDNA 4'te hiçbir yerel shader paketine bile gerek yoktur; RDNA 3/3.5 ve RDNA 2 için gereken yerel shader paketleri (`rdna3_island.bin` ve `rdna2_shaders.bin`) tek tıkla çalışan `setup_shaders.bat` ile kullanıcının kendi bilgisayarında kendi yasal AMD FSR 4.0.2 DLL'inden üretilir.

> [!CAUTION]
> **Sadece Tek Oyunculu (Single-Player) Oyunlar İçindir — Anti-Cheat Uyarısı**: Bu proje DLL değişimi, DirectX 12 PSO/SwapChain hook'ları ve çalışma zamanı bellek yaması (runtime patch) kullanır. **EAC, BattlEye, Ricochet, Vanguard, VAC gibi Anti-Cheat koruyuculu çevrimiçi / çok oyunculu oyunlarda kesinlikle kullanmayın!** Hesabınız yasaklanabilir (ban).

---

## 1. Oyuncular İçin Hızlı Kurulum (Derleyici / `g++` Gerekmez!)

1. **`noexcuse-fg-v1.5.5.5-release.zip`** dosyasını bilgisayarınızda bir klasöre çıkarın (ör. `C:\NoExcuse\`).
2. Doğrudan **`install_game.bat`** dosyasına çift tıklayın (veya oyun klasörünü üzerine sürükleyip bırakın):
   - **Adım 1/2 (Bilgisayarda tek seferlik otomatik kurulum):** GPU neslinizi ve `%LOCALAPPDATA%\RDNA3-MLFG\` önbelleğini kontrol eder.
     - **RDNA 4 (`RX 9000`):** Yerel shader derlemesini otomatik atlar; yalnızca eski FSR `3.1.x / 4.0.1` oyunları için gerekiyorsa `fsr402_core.dll`'i önbelleğe alır.
     - **RDNA 3 / 3.5 & RDNA 2:** `v1.5.5.2` shader paketleri mevcutsa **yeniden derleme gerekmeden** otomatik kullanılır (`v1.5.5.1` ve daha eski kurulumlarda `install_game.bat` paketleri tek seferlik ~20 sn içinde otomatik yeniler)! İlk kurulumda Steam, Epic Games, GOG, XboxGames ve İndirilenler / Masaüstü (`.dll` + AMD SDK `.zip`) klasörlerinde resmi AMD FSR **4.0.2** (`~28.3 MB`) DLL'i otomatik arar. Bulamazsa net bir uyarı penceresi açarak bilgisayardan `.dll` / AMD SDK `.zip` seçmenizi veya tarayıcıda resmi **AMD FidelityFX SDK** sayfasını açmanızı sağlar; ardından yerel shader paketlerini otomatik derler. *(İsterseniz `setup_shaders.bat`'ı manuel de çalıştırabilirsiniz.)*
   - **Adım 2/2 (Oyun kurulumu):** Global önbellek hazır olduğunda oyun klasörünü seçtirir, orijinal DLL'i `.dll.old` olarak yedekler ve doğru isimle proxy DLL'imizi kurar:
     - **Modüler FSR FG (`amd_fidelityfx_framegeneration_dx12.dll`)** — Sürümü `4.0.2`, `4.0.1` veya `3.1.x` olsa bile otomatik olarak önbellekteki FSR `4.0.2` MLFG'ye yükseltir.
     - **Tek DLL'li (Monolithic) FSR (`amd_fidelityfx_dx12.dll`)** — Upscaler isteklerini oyunun orijinal `amd_fidelityfx_dx12.dll.old` dosyasına yönlendirirken Frame Generation + SwapChain isteklerini FSR `4.0.2` MLFG + MFG motorumuza geçirir.
     - **FFX Loader (`amd_fidelityfx_loader_dx12.dll`)** — Yanına doğru FG proxy DLL'ini kurar.
   - Kaldırmak için: `powershell -ExecutionPolicy Bypass -File .\install_game.ps1 -GameDir "<oyun_klasörü>" -Uninstall`
3. Oyunu açın, ayarlardan **FSR Frame Generation**'ı aktif edin ve oyun içinde **`Home`** tuşuna basarak `DFG / 2×–6×`, `VRR CAP` (`AUTO / OFF / MAN`) veya RDNA 2 kartlarda sağ üstteki **`NATIVE / QUALITY / BALANCED / FAST [75% ↔ 50%]`** profil butonunu **oyunu kapatmadan anında (canlı)** değiştirin!

### RDNA 2 Profil Seçenekleri (`v1.5.5` — Oyunu Kapatmadan Canlı Geçiş!)
RDNA 3 ve RDNA 4 kartlarda varsayılan **`NATIVE`** donanım modu kullanılır *(RDNA 3/3.5 APU kullanıcıları isterse `rdna3_mlfg.ini` içinden `NeuralScale=75/50` deneyebilir)*. **RDNA 2 (RX 6000)** kartlarda `[Home]` menüsünün sağ üstündeki butondan (`↑` ile çıkıp `←/→` ile profil seçin, `FAST` üzerindeyken `Enter/Space` ile `75% ↔ 50%` arasında anında geçin veya fare sol tık ile tümünü döndürün) ya da `rdna3_mlfg.ini` içindeki `RDNA2Int8=0/1/2/3` & `NeuralScale=0/75/50` ayarlarıyla **oyunu yeniden başlatmadan** 4 profil arasında geçebilirsiniz:
- **`NATIVE` (`RDNA2Int8=0`):** Deterministik FP16 SW-WMMA (`100%` çözünürlük, orijinal AMD `pass0/152/190` I/O; RDNA 3 referansına karşı `49.32 dB` SDR / `49.74 dB` Night / `48.77 dB` HDR). RX 6800 1440p (*Cyberpunk 2077*): **`7.14 ms`** (`2×`, `71.7 → 143.3 FPS`) · `DFG`: `211.2 FPS` (`107.9` 1% Low).
- **`QUALITY` (`RDNA2Int8=1`):** Dinamik INT8 DP4A (`47/78` DP4A geçişi, `100%` çözünürlük, orijinal AMD I/O; `41.23 dB` SDR / `39.85 dB` Night / `39.60 dB` HDR). RX 6800 1440p (`v1.5.4–v1.5.5` tabanı): **`5.76 ms`** (`2×`, **`-%19.7`**) · `DFG`: **`219.2 FPS`** (`137.6` 1% Low, `0.30 ms` jitter).
- **`BALANCED` (`RDNA2Int8=2`):** Hibrit Statik + Dinamik INT8 (`100%` çözünürlük, orijinal AMD I/O; **`35.28 dB` SDR (+5.24 dB) / `35.57 dB` Night (+2.37 dB) / `36.12 dB` HDR (+2.28 dB)**). RX 6800 1440p (`v1.5.4–v1.5.5` tabanı): **`4.36 ms`** (`2×`, **`-%38.9`**) · `4×`: `4.98 ms` · `6×`: `5.26 ms`.
- **`FAST` (`RDNA2Int8=3`, Varsayılan — Canlı `75% ↔ 50%` alt seçimi):** Ölçekli Neural + **%100 tam çözünürlüklü `pass190`** + tam çözünürlüklü oyun derinlik/hareket vektörleri (1440p ve altında varsayılan `75%`, 4K'da varsayılan `50%`; `[Enter/Space]` ile canlı geçiş; OOD: `75%` `26.05/27.32/19.98 dB`, `50%` `26.96/24.83/19.00 dB`):
  - **`FAST 75%`** *(1440p/1080p için en iyi denge, `v1.5.4–v1.5.5` tabanı)*: RX 6800 1440p **`3.30 ms`** (`2×`, **`-%53.8` / `2.16×` hız**, `103.7 → 207.4 FPS`, `0.22 ms` jitter) · **`3.90 ms`** (`4×`, `311.2 FPS`) · **`4.43 ms`** (`6×`, `340.7 FPS`) · **`DFG`: `224.5 FPS`** (**`172.5` 1% Low**, **`0.16 ms`** jitter)!
  - **`FAST 50%`** *(4K, 240–360 Hz `4×–6×` veya RX 6600–6700 XT için maksimum performans, `v1.5.4–v1.5.5` tabanı)*: RX 6800 1440p **`2.81 ms`** (`2×`, **`-%60.6` / `2.54×` hız**, `122.4 → 244.7 FPS`, `0.20 ms` jitter; `%99 GPU` yükünde `2.98–3.01 ms`) · **`3.35 ms`** (`4×`) · **`4.15 ms`** (`6×`, **`398.1 FPS`**, `241.5` 1% Low, `188.8` 0.1% Low)!

> [!NOTE]
> Canlı profil geçişi açılışta **sıfır ekstra RAM/VRAM** kullanır (lazy derleme): ilk geçişte driver önbelleğinden `~5.3–7.0 ms` içinde hazırlanır, sonraki geçişler **`0.0 ms`** anında gerçekleşir ve Direct ile Async Compute kuyruklarının ikisinde de sıfır `DeviceRemoved` ile doğrulanmıştır. `v1.5.5.2`'de `QUALITY` ve `BALANCED` paketleri güncellendiği için önceki sürümlerden yükseltmede `install_game.bat` shader paketlerini tek seferlik ~20 sn içinde otomatik yeniler.

### Manuel Kurulum (İsteğe Bağlı)
- **Ayrı FG DLL'li oyunlar:** Orijinal `amd_fidelityfx_framegeneration_dx12.dll` → `.dll.old` yapın; bizim `amd_fidelityfx_framegeneration_dx12.dll` ve `rdna3_mlfg.ini` dosyalarını yanına kopyalayın.
- **Tek DLL'li oyunlar (`amd_fidelityfx_dx12.dll`):** Orijinal `amd_fidelityfx_dx12.dll` → `amd_fidelityfx_dx12.dll.old` yapın; bizim `amd_fidelityfx_framegeneration_dx12.dll` dosyamızı **`amd_fidelityfx_dx12.dll`** adıyla ve `rdna3_mlfg.ini` ile birlikte oyun `.exe` klasörüne kopyalayın.

---

## 2. Oyun İçi Kısayollar

| Tuş | İşlev |
| :--- | :--- |
| **`Home`** *(INI'den `MenuKey` ile değişebilir)* | Dynamic MFG menüsünü aç / kapat (`DFG / 2X–6X`, VRR Cap, DFG Target, RDNA 2 `RES`) |
| **`↑` / `↓`** | Menü satırı seç (`MODE` / `VRR CAP` / `DFG TARGET` / RDNA 2 `RES` / sağ alt `COLLECT LOG`) |
| **`←` / `→`** | Mod değiştir (`DFG / 2X–6X`), RDNA 2 `RES` (`100% / 75% / 50%`) **canlı** değiştir veya manuel Hz / hedef FPS ayarla (`Shift` ile hızlı/ince adım) |
| **`Enter` / Sol Tık** | **`VRR CAP`** (`AUTO → OFF → MANUEL`), **`DFG TARGET`** (`AUTO ↔ MANUEL`), RDNA 2 `RES` veya **`COLLECT LOG [ENTER]`** seç (`Space` oyuna bırakılmıştır) |
| **`1–6` / `0–9` / `Backspace`** | `MODE` satırında `1–6` ile anında `DFG / 2×–6×` seç veya manuel Hz (`30–600`) / DFG hedef FPS (`40–600`) yaz |
| **`F12` / `F9–F11` / `Shift+F10–F11`** | Doğrudan hızlı geçiş: **`F12`**=`DFG`, **`F9`**=`2×`, **`F10`**=`3×`, **`F11`**=`4×`, **`Shift+F10`**=`5×`, **`Shift+F11`**=`6×` (`rdna3_mlfg.ini`'ye kaydedilir) |
| **`PageUp` / `F8`** | Ekranda sürekli kalan tek satırlık FPS + `MLFG MS` sayacını aç / kapat (`Çarpan | Base->Out FPS | MLFG ms`; `FpsCounterKey` / `FpsCounter=1`) |
| **`F7`** | Canlı çoklu-mod benchmark kaydını başlat / durdur (`rdna_mlfg_bench_<tarih>.csv` ve `_report.txt` dosyalarını hem oyun `.exe` klasörüne hem de `%LOCALAPPDATA%\RDNA3-MLFG\` altına kaydeder) |

### Overlay Mod Renkleri (`[Home]`)

| Mod | Renk | Hex Kodu |
| :--- | :--- | :--- |
| **`DFG`** | Mor / Eflatun | `#C266FA` |
| **`2×`** | Açık Mavi / Camgöbeği | `#33B8FA` |
| **`3×`** | Zümrüt Yeşili | `#2EE694` |
| **`4×`** | Turuncu / Amber | `#FAAD2E` |
| **`5×`** | Mercan Kırmızısı | `#FA5C3D` |
| **`6×`** | Fuşya / Pembe | `#FA389E` |

> Renk yardımcı ipucudur, asıl bilgi yazıdır (`NATIVE (RDNA4 FP8)` / `NATIVE (RDNA3 FP16)` / `NATIVE (SW-WMMA)` / `QUALITY (INT8 DYN)` / `BALANCED (INT8 HYB)` / `FAST 75%` / `FAST 50%`).

---

## 3. Gizlilik, Telemetri ve VirusTotal Doğrulama

- **Neler ölçülür:** Yalnızca yerel FPS, base/output frametime, jitter, GPU adı ve Vendor/Device ID, GPU kullanım %, VRAM kullanımı/bütçesi, DX12 `ID3D12QueryHeap` MLFG GPU süresi (ms), sürücü/Windows/CPU/RAM bilgisi ve çözünürlük/ekran/oyun grafik ayarı özeti.
- **Tamamen yerel:** Loglar (`rdna_mlfg.log`), otomatik özet raporlar (`rdna_mlfg_benchmark_report.txt`), `[F7]` CSV kayıtları ve `COLLECT LOG` dosyaları yalnızca yerel diskte kalır; hiçbir veri ağ üzerinden dışarı gönderilmez.
- **Kapatma seçenekleri (`rdna3_mlfg.ini`):** `Telemetry=0` ile tüm metrik toplama, oturum raporu, `[F7]` CSV kaydı ve `COLLECT LOG`; `GpuTimestamps=0` ile `ID3D12QueryHeap` / `ResolveQueryData` donanım zaman damgaları tamamen devre dışı bırakılabilir.
- **SHA-256 ve VirusTotal:** Release dosyalarını PowerShell'de `Get-FileHash -Algorithm SHA256 .\amd_fidelityfx_framegeneration_dx12.dll` komutuyla doğrulayabilir; her sürümün güncel SHA-256 özetlerine ve VirusTotal rapor linklerine [Releases sayfasından](https://github.com/versodv/noexcuse-fg/releases) ([`v1.5.5.3`](https://github.com/versodv/noexcuse-fg/releases/tag/v1.5.5.3) · [`v1.5.5.2`](https://github.com/versodv/noexcuse-fg/releases/tag/v1.5.5.2) · [`v1.5.5.1`](https://github.com/versodv/noexcuse-fg/releases/tag/v1.5.5.1) · [`v1.5.5` Kararlı](https://github.com/versodv/noexcuse-fg/releases/tag/v1.5.5)) ulaşabilirsiniz.
  - *Not:* İmzalanmamış Windows proxy DLL'leri ve kurulum araçları arşivlerde zaman zaman tekil sezgisel (heuristic) yanlış pozitif uyarısı verebilir; emin olmak için doğrudan `scripts/build.ps1` ile kaynak koddan derleyebilirsiniz.

---

## 4. Geliştiriciler İçin Kaynak Koddan Derleme

### Gereksinimler
- **Windows 10 / 11 (64-bit)**
- **MinGW-w64 / w64devkit** (`g++.exe` ve `windres.exe`)
- **DirectX Shader Compiler (`dxc.exe`)**

Dağıtılabilir ince DLL'i ve `tools_bin\` araçlarını derlemek için **hiçbir AMD dosyasına ihtiyaç yoktur**:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1
```

Canlı `720p` DX12 SwapChain (`DFG / 2×–6×`) testlerini de çalıştırmak için kendi resmi AMD FSR 4.0.2 DLL yolunuzu ekleyebilirsiniz:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build.ps1 `
    -OrigDll "C:\resmi_amd_dll_yolu\amd_fidelityfx_framegeneration_dx12.dll" `
    -RunTests
```
