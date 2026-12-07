<#
.SYNOPSIS
    Generates local RDNA 3 (rdna3_island.bin) and RDNA 2 (rdna2_shaders.bin) shader packs
    on the user's machine from their own official AMD FSR 4.0.2 DLL (~28.3 MB).

.DESCRIPTION
    Zero compiler (g++) required! Auto-locates your official AMD FSR 4.0.2 DLL (or opens a
    Windows File Picker when double-clicked), verifies it is NOT our own ~2 MB proxy DLL,
    and generates compressed shader packs into %LOCALAPPDATA%\RDNA3-MLFG\ (shared across all games).
    On RDNA 4 (RX 9000), skips shader transpilation completely (native FP8, MFG-only).
#>
param(
    [string]$OrigDll = "",
    [string]$DxcPath = "",
    [string]$ToolsDir = "",
    [string]$OutDir = "",
    [int]$Jobs = 8,
    [switch]$NoCacheCopy,
    [switch]$NoGui,
    [switch]$ForceBuildPacks
)

$ErrorActionPreference = "Stop"
$ScriptDir  = $PSScriptRoot
$LocalCache = Join-Path $env:LOCALAPPDATA "RDNA3-MLFG"

Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "  NoExcuse (noexcuse-fg) — Global Shader & Core Setup (RDNA 4/3/2)" -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan

function Test-IsOurProxyDll([string]$Path) {
    if (!(Test-Path $Path -PathType Leaf)) { return $false }
    $len = (Get-Item $Path).Length
    if ($len -lt 15MB) {
        $fvi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($Path)
        if ($fvi.ProductName -like "*NoExcuse*" -or $fvi.FileDescription -like "*NoExcuse*" -or $fvi.ProductName -like "*RDNA*" -or $fvi.FileDescription -like "*RDNA*" -or $fvi.LegalCopyright -like "*Zero Derived*" -or $fvi.LegalCopyright -like "*versodv*") {
            return $true
        }
    }
    return $false
}

function Test-OfficialFsr402Dll([string]$Path) {
    if (!(Test-Path $Path -PathType Leaf)) { return $false }
    $len = (Get-Item $Path).Length
    if ($len -lt 15MB) { return $false }
    if (Test-IsOurProxyDll $Path) { return $false }
    $fvi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($Path)
    return ($fvi.FileVersion -like "4.0.2.*")
}

function Find-OfficialFsr402InDir([string]$Dir, [int]$MaxDepth = 3) {
    if (!$Dir -or !(Test-Path $Dir -PathType Container)) { return "" }
    $names = @("amd_fidelityfx_framegeneration_dx12.dll.old", "amd_fidelityfx_framegeneration_dx12_orig.dll", "fsr402_core.dll", "amd_fidelityfx_framegeneration_dx12.dll")
    foreach ($n in $names) {
        $p = Join-Path $Dir $n
        if (Test-OfficialFsr402Dll $p) { return $p }
    }
    $hits = Get-ChildItem $Dir -Recurse -Depth $MaxDepth -File -ErrorAction SilentlyContinue |
        Where-Object { ($_.Length -gt 15MB) -and ($_.Name -match "(?i)^(amd_fidelityfx_framegeneration_dx12(\.dll\.old|_orig\.dll|\.dll)|fsr402_core\.dll)$") }
    foreach ($h in $hits) {
        if (Test-OfficialFsr402Dll $h.FullName) { return $h.FullName }
    }
    return ""
}

$AmdSdkUrl    = "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/releases/tag/v2.4.0"
$AmdSdkZipUrl = "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/archive/refs/tags/v2.4.0.zip"

function Download-FileRobust([string]$Url, [string]$OutFile, [long]$MinBytes = 5MB, [int]$TimeoutSec = 120) {
    if (Test-Path $OutFile) { Remove-Item $OutFile -Force -ErrorAction SilentlyContinue }
    try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor 0x3000 }
    catch { try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {} }

    $curlExe = Join-Path $env:SystemRoot "System32\curl.exe"
    if (Test-Path $curlExe) {
        Write-Host "  [1/4] Downloading via Windows curl.exe..." -ForegroundColor DarkCyan
        $progFlag = if ($NoGui -or ![Environment]::UserInteractive) { "-sS" } else { "-#" }
        & $curlExe -fL --retry 3 --retry-delay 2 --connect-timeout 20 $progFlag -o $OutFile $Url
        if ($LASTEXITCODE -eq 0 -and (Test-Path $OutFile) -and (Get-Item $OutFile).Length -ge $MinBytes) { return $true }
        Remove-Item $OutFile -Force -ErrorAction SilentlyContinue
    }
    try {
        Write-Host "  [2/4] Downloading via Invoke-WebRequest (TLS 1.2)..." -ForegroundColor DarkCyan
        Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing -TimeoutSec $TimeoutSec
        if ((Test-Path $OutFile) -and (Get-Item $OutFile).Length -ge $MinBytes) { return $true }
    } catch {
        Write-Host "  Invoke-WebRequest failed: $($_.Exception.Message)" -ForegroundColor DarkYellow
    }
    Remove-Item $OutFile -Force -ErrorAction SilentlyContinue
    try {
        Write-Host "  [3/4] Downloading via .NET WebClient..." -ForegroundColor DarkCyan
        $wc = New-Object System.Net.WebClient
        $wc.Headers.Add("User-Agent", "NoExcuse-FG/1.5")
        $wc.DownloadFile($Url, $OutFile)
        $wc.Dispose()
        if ((Test-Path $OutFile) -and (Get-Item $OutFile).Length -ge $MinBytes) { return $true }
    } catch {
        Write-Host "  WebClient failed: $($_.Exception.Message)" -ForegroundColor DarkYellow
    }
    Remove-Item $OutFile -Force -ErrorAction SilentlyContinue
    try {
        Write-Host "  [4/4] Downloading via Windows BITS..." -ForegroundColor DarkCyan
        Start-BitsTransfer -Source $Url -Destination $OutFile -ErrorAction Stop
        if ((Test-Path $OutFile) -and (Get-Item $OutFile).Length -ge $MinBytes) { return $true }
    } catch {
        Write-Host "  BITS failed: $($_.Exception.Message)" -ForegroundColor DarkYellow
    }
    Remove-Item $OutFile -Force -ErrorAction SilentlyContinue
    return $false
}

function Expand-OfficialFsr402FromZip([string]$ZipPath) {
    if (!$ZipPath -or !(Test-Path $ZipPath -PathType Leaf)) { return "" }
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem | Out-Null
        $zip = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
        try {
            $match = $zip.Entries | Where-Object {
                ($_.Length -gt 15MB) -and ($_.Name -match "(?i)^(amd_fidelityfx_framegeneration_dx12\.dll|fsr402_core\.dll)$")
            } | Select-Object -First 1
            if (!$match) { return "" }
            $extDir = Join-Path $env:TEMP "rdna_mlfg_sdk_extract"
            New-Item -ItemType Directory -Path $extDir -Force | Out-Null
            $outDll = Join-Path $extDir "amd_fidelityfx_framegeneration_dx12.dll"
            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($match, $outDll, $true)
            if (Test-OfficialFsr402Dll $outDll) { return $outDll }
            return ""
        } finally {
            $zip.Dispose()
        }
    } catch {
        return ""
    }
}

function Find-OfficialFsr402InUserDownloads() {
    foreach ($uDir in @((Join-Path $env:USERPROFILE "Downloads"), (Join-Path $env:USERPROFILE "Desktop"))) {
        if (!(Test-Path $uDir)) { continue }
        $found = Find-OfficialFsr402InDir $uDir 2
        if ($found) { return $found }
        $zips = Get-ChildItem $uDir -File -Filter "*.zip" -ErrorAction SilentlyContinue |
            Where-Object { ($_.Length -gt 15MB) -and ($_.Name -match "(?i)(fidelityfx|fsr|amd|ffx|mlfg)") } |
            Sort-Object LastWriteTime -Descending | Select-Object -First 8
        foreach ($z in $zips) {
            $ext = Expand-OfficialFsr402FromZip $z.FullName
            if ($ext) {
                Write-Host "[FOUND] Official AMD FSR 4.0.2 DLL extracted from archive: $($z.Name)" -ForegroundColor Cyan
                return $ext
            }
        }
    }
    return ""
}

function Find-OfficialFsr402Auto() {
    # 1) Fast local & cache checks
    $fastCands = @(
        (Join-Path $ScriptDir "amd_fidelityfx_framegeneration_dx12.dll.old"),
        (Join-Path $ScriptDir "amd_fidelityfx_framegeneration_dx12_orig.dll"),
        (Join-Path $ScriptDir "fsr402_core.dll"),
        (Join-Path (Get-Location).Path "amd_fidelityfx_framegeneration_dx12.dll.old"),
        (Join-Path (Get-Location).Path "amd_fidelityfx_framegeneration_dx12_orig.dll"),
        (Join-Path (Get-Location).Path "fsr402_core.dll"),
        (Join-Path $LocalCache "fsr402_core.dll")
    )
    foreach ($c in $fastCands) {
        if (Test-OfficialFsr402Dll $c) { return $c }
    }

    Write-Host "Auto-scanning for official AMD FSR 4.0.2 (~28.3 MB) DLL (Steam, Epic, GOG, Xbox, DODI/FitGirl, Downloads)..." -ForegroundColor Cyan
    $libPaths = [System.Collections.Generic.List[string]]::new()
    $addLib = {
        param([string]$p)
        if (!$p) { return }
        $np = $p.Trim().Trim('"').Replace('/', '\')
        if ($np.StartsWith('\\?\')) { $np = $np.Substring(4) }
        $np = $np.TrimEnd('\')
        $isExcl = [System.Text.RegularExpressions.Regex]::IsMatch($np, '\\(yedek|belgeler|windowsapps|windows)(\\|$)', [System.Text.RegularExpressions.RegexOptions]::IgnoreCase -bor [System.Text.RegularExpressions.RegexOptions]::CultureInvariant)
        if ($np -and ($np -notmatch '^[A-Za-z]:$') -and !$isExcl -and [System.IO.Directory]::Exists($np) -and !($libPaths -contains $np)) {
            $libPaths.Add($np)
        }
    }
    $fixedDrives = @()
    try { $fixedDrives = @([System.IO.DriveInfo]::GetDrives() | Where-Object { $_.DriveType -eq 'Fixed' -and $_.IsReady } | ForEach-Object { $_.Name }) }
    catch { $fixedDrives = @("C:\") }

    # 2) Steam libraries
    $steamRoots = [System.Collections.Generic.List[string]]::new()
    foreach ($sk in @(
        @{ Key = "HKCU:\Software\Valve\Steam"; Val = "SteamPath" },
        @{ Key = "HKLM:\SOFTWARE\WOW6432Node\Valve\Steam"; Val = "InstallPath" },
        @{ Key = "HKLM:\SOFTWARE\Valve\Steam"; Val = "InstallPath" }
    )) {
        try {
            $sv = (Get-ItemProperty $sk.Key -ErrorAction SilentlyContinue).($sk.Val)
            if ($sv) { $sv = $sv.Replace("/", "\").TrimEnd('\'); if ([System.IO.Directory]::Exists($sv) -and !($steamRoots -contains $sv)) { $steamRoots.Add($sv) } }
        } catch {}
    }
    foreach ($defSteam in @("C:\Program Files (x86)\Steam", "C:\Program Files\Steam")) {
        if ([System.IO.Directory]::Exists($defSteam) -and !($steamRoots -contains $defSteam)) { $steamRoots.Add($defSteam) }
    }
    foreach ($sr in $steamRoots) {
        & $addLib (Join-Path $sr "steamapps\common")
        $vdf = Join-Path $sr "steamapps\libraryfolders.vdf"
        if ([System.IO.File]::Exists($vdf)) {
            $txt = Get-Content -LiteralPath $vdf -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
            foreach ($m in [regex]::Matches($txt, '"path"\s+"([^"]+)"')) {
                & $addLib (Join-Path ($m.Groups[1].Value.Replace("\\", "\")) "steamapps\common")
            }
        }
    }
    # 3) Epic Games (EGL v2 installations.jsonl + EGL v1 Manifests + LauncherInstalled.dat + Heroic/Legendary + Fallback)
    $egl2Jsonl = Join-Path $env:LOCALAPPDATA "com.epicgames.eglv2\installations.jsonl"
    if ([System.IO.File]::Exists($egl2Jsonl)) {
        try {
            $act = @{}
            foreach ($ln in [System.IO.File]::ReadLines($egl2Jsonl, [System.Text.Encoding]::UTF8)) {
                if (!$ln -or !$ln.Trim().StartsWith('{')) { continue }
                try {
                    $ev = $ln | ConvertFrom-Json
                    if ($ev -and $ev.installationId) {
                        if ($ev.deleted -eq $true) { $act.Remove($ev.installationId) } elseif ($ev.dir) { $act[$ev.installationId] = $ev.dir }
                    }
                } catch {}
            }
            foreach ($d in $act.Values) { & $addLib $d }
        } catch {}
    }
    $epicManifestDir = Join-Path $env:ProgramData "Epic\EpicGamesLauncher\Data\Manifests"
    if ([System.IO.Directory]::Exists($epicManifestDir)) {
        foreach ($mf in (Get-ChildItem -LiteralPath $epicManifestDir -Filter "*.item" -File -ErrorAction SilentlyContinue)) {
            try {
                $obj = Get-Content -LiteralPath $mf.FullName -Raw -Encoding UTF8 -ErrorAction SilentlyContinue | ConvertFrom-Json
                if ($obj -and $obj.InstallLocation -and ($obj.bIsIncompleteInstall -ne $true)) { & $addLib ([string]$obj.InstallLocation) }
            } catch {}
        }
    }
    $epicDat = Join-Path $env:ProgramData "Epic\UnrealEngineLauncher\LauncherInstalled.dat"
    if ([System.IO.File]::Exists($epicDat)) {
        try {
            $edObj = Get-Content -LiteralPath $epicDat -Raw -Encoding UTF8 -ErrorAction SilentlyContinue | ConvertFrom-Json
            if ($edObj -and $edObj.InstallationList) { foreach ($it in $edObj.InstallationList) { if ($it.InstallLocation) { & $addLib ([string]$it.InstallLocation) } } }
        } catch {}
    }
    & $addLib (Join-Path $env:USERPROFILE "Epic Games")
    # 4) GOG Galaxy & offline GOG
    foreach ($gogKey in @("HKLM:\SOFTWARE\WOW6432Node\GOG.com\Games", "HKLM:\SOFTWARE\GOG.com\Games")) {
        if (Test-Path $gogKey) {
            foreach ($sub in (Get-ChildItem $gogKey -ErrorAction SilentlyContinue)) {
                try {
                    $pr = Get-ItemProperty $sub.PSPath -ErrorAction SilentlyContinue
                    $gp = if ($pr.path) { [string]$pr.path } elseif ($pr.workingDir) { [string]$pr.workingDir } else { "" }
                    if ($gp) { & $addLib $gp }
                } catch {}
            }
        }
    }
    # 5) Xbox (.GamingRoot + XboxGames) & Repacks / Custom across all fixed drives
    foreach ($drv in $fixedDrives) {
        $gr = Join-Path $drv ".GamingRoot"
        if ([System.IO.File]::Exists($gr)) {
            try {
                $b = [System.IO.File]::ReadAllBytes($gr)
                if ($b.Length -gt 8) {
                    $rel = [System.Text.Encoding]::Unicode.GetString($b, 8, $b.Length - 8).Trim([char]0, ' ', '\', '/')
                    if ($rel) { & $addLib (Join-Path $drv $rel) }
                }
            } catch {}
        }
        foreach ($sub in @("XboxGames", "Epic Games", "GOG Games", "Games", "Oyunlar", "Program Files (x86)\DODI-Repacks", "DODI-Repacks", "Program Files (x86)\FitGirl Repacks", "FitGirl Repacks")) {
            & $addLib (Join-Path $drv $sub)
        }
    }
    foreach ($commonDir in $libPaths) {
        $found = Find-OfficialFsr402InDir $commonDir 5
        if ($found) { return $found }
    }

    # 6) User Downloads / Desktop (.dll & SDK .zip)
    return Find-OfficialFsr402InUserDownloads
}

function Show-TopMessageBox([string]$Text, [string]$Title, [string]$Buttons = "OK", [string]$Icon = "Information") {
    if ($NoGui -or ![Environment]::UserInteractive) { return "Cancel" }
    try {
        Add-Type -AssemblyName System.Windows.Forms | Out-Null
        $top = New-Object System.Windows.Forms.Form
        $top.TopMost = $true
        $top.StartPosition = "Manual"
        $top.Location = New-Object System.Drawing.Point(-32000, -32000)
        $top.Size = New-Object System.Drawing.Size(1, 1)
        $top.ShowInTaskbar = $false
        $btnEnum  = [System.Windows.Forms.MessageBoxButtons]::$Buttons
        $iconEnum = [System.Windows.Forms.MessageBoxIcon]::$Icon
        $res = [System.Windows.Forms.MessageBox]::Show($top, $Text, $Title, $btnEnum, $iconEnum)
        $top.Dispose()
        return $res.ToString()
    } catch {
        return "Cancel"
    }
}

function Show-Fsr402FilePicker() {
    if ($NoGui -or ![Environment]::UserInteractive) { return "" }
    try {
        Add-Type -AssemblyName System.Windows.Forms | Out-Null
        $top = New-Object System.Windows.Forms.Form
        $top.TopMost = $true
        $top.StartPosition = "Manual"
        $top.Location = New-Object System.Drawing.Point(-32000, -32000)
        $top.Size = New-Object System.Drawing.Size(1, 1)
        $top.ShowInTaskbar = $false

        $dlg = New-Object System.Windows.Forms.OpenFileDialog
        $dlg.Title = "Select Official AMD FSR 4.0.2 DLL (~28.3 MB) or FidelityFX-SDK .ZIP"
        $dlg.Filter = "AMD FSR 4.0.2 DLL or SDK ZIP (*.dll;*.old;*.zip)|amd_fidelityfx_framegeneration_dx12.dll*;fsr402_core.dll;*.zip|All DLL/Backup Files (*.dll;*.old)|*.dll;*.old|All Files (*.*)|*.*"
        $dlDir = Join-Path $env:USERPROFILE "Downloads"
        if (Test-Path $dlDir) { $dlg.InitialDirectory = $dlDir }
        $dlg.CheckFileExists = $true
        $res = $dlg.ShowDialog($top)
        $picked = if ($res -eq [System.Windows.Forms.DialogResult]::OK) { $dlg.FileName } else { "" }
        $dlg.Dispose()
        $top.Dispose()
        return $picked
    } catch {
        return ""
    }
}

function Download-OfficialFsr402FromSdk() {
    $tmpZip = Join-Path $env:TEMP "FidelityFX-SDK-2.4.0.zip"
    Write-Host ""
    Write-Host "[DOWNLOADING] Official AMD FidelityFX SDK v2.4.0 (~242 MB, open-source GitHub)..." -ForegroundColor Cyan
    Write-Host "  Source: $AmdSdkZipUrl" -ForegroundColor Gray
    Write-Host "  (Only the official 28.3 MB FSR 4.0.2 DLL will be extracted; the temp ZIP is auto-removed.)" -ForegroundColor Gray
    if (Download-FileRobust $AmdSdkZipUrl $tmpZip 150MB 600) {
        $ext = Expand-OfficialFsr402FromZip $tmpZip
        Remove-Item $tmpZip -Force -ErrorAction SilentlyContinue
        if ($ext) {
            Write-Host "[OK] Official AMD FSR 4.0.2 DLL extracted successfully!" -ForegroundColor Green
            return $ext
        }
    }
    Remove-Item $tmpZip -Force -ErrorAction SilentlyContinue
    return ""
}

function Prompt-OfficialFsr402Dll() {
    if ($NoGui -or ![Environment]::UserInteractive) { return "" }
    while ($true) {
        $msg = "Official AMD FSR 4.0.2 (~28.3 MB) DLL was not found on this PC.`r`n`r`n" +
               "What would you like to do?`r`n" +
               "- YES [Recommended]: Automatically download & set up official AMD FidelityFX SDK v2.4.0 (~242 MB, zero browser needed!)`r`n" +
               "- NO: Browse and select an existing .dll or FidelityFX-SDK .zip on my PC`r`n" +
               "- CANCEL: Abort setup"
        $ans = Show-TopMessageBox $msg "Official AMD FSR 4.0.2 Needed" "YesNoCancel" "Question"

        if ($ans -eq "Cancel") { return "" }
        if ($ans -eq "Yes") {
            $autoSdk = Download-OfficialFsr402FromSdk
            if ($autoSdk) { return $autoSdk }
            $failMsg = "Automatic SDK download failed (offline or connection blocked).`r`n`r`n" +
                       "Would you like to download it in your browser instead?`r`n" +
                       "- YES: Open direct SDK download in browser`r`n" +
                       "- NO: Browse for a local .dll or .zip file`r`n" +
                       "- CANCEL: Abort"
            $fAns = Show-TopMessageBox $failMsg "Download Failed" "YesNoCancel" "Warning"
            if ($fAns -eq "Cancel") { return "" }
            if ($fAns -eq "Yes") {
                try { Start-Process $AmdSdkZipUrl | Out-Null } catch { try { Start-Process $AmdSdkUrl | Out-Null } catch {} }
                $wRes = Show-TopMessageBox "Download started in your browser. Click OK once the download finishes." "Waiting for Download" "OKCancel" "Information"
                if ($wRes -eq "Cancel") { return "" }
                $autoFound = Find-OfficialFsr402InUserDownloads
                if ($autoFound) { return $autoFound }
            }
        }

        $picked = Show-Fsr402FilePicker
        if (!$picked) { continue }
        $picked = $picked.Trim('"').Trim()
        if ($picked -match "(?i)\.zip$") {
            $ext = Expand-OfficialFsr402FromZip $picked
            if ($ext) { return $ext }
            $rZip = Show-TopMessageBox "Could not find official AMD FSR 4.0.2 (~28.3 MB) 'amd_fidelityfx_framegeneration_dx12.dll' inside:`r`n$picked`r`n`r`n(Make sure you did NOT download GitHub 'Source code' without binaries.)`r`nTry selecting another file?" "Invalid ZIP Archive" "RetryCancel" "Error"
            if ($rZip -eq "Cancel") { return "" }
            continue
        }
        if (Test-OfficialFsr402Dll $picked) { return $picked }
        $szMB = if (Test-Path $picked -PathType Leaf) { [math]::Round((Get-Item $picked).Length / 1MB, 2) } else { 0 }
        $verTxt = try { ([System.Diagnostics.FileVersionInfo]::GetVersionInfo($picked)).FileVersion } catch { "unknown" }
        $why = if (Test-IsOurProxyDll $picked) { "You selected this project's own ~$szMB MB proxy DLL!" } else { "Selected file version is '$verTxt' ($szMB MB) — NOT official AMD FSR 4.0.2 (~28.3 MB)!" }
        $rErr = Show-TopMessageBox "$why`r`n`r`nFile: $picked`r`nRequired: Official AMD FSR 4.0.2 (~28.3 MB) 'amd_fidelityfx_framegeneration_dx12.dll' or FidelityFX-SDK-2.4.0.zip`r`n`r`nTry again?" "Wrong DLL Selected" "RetryCancel" "Error"
        if ($rErr -eq "Cancel") { return "" }
    }
}

# 1. Locate user's official AMD FSR 4.0.2 DLL (~28.3 MB)
if ($OrigDll) {
    $OrigDll = $OrigDll.Trim('"').Trim()
    if ((Test-Path $OrigDll -PathType Leaf) -and ($OrigDll -match "(?i)\.zip$")) {
        $ext = Expand-OfficialFsr402FromZip $OrigDll
        if ($ext) {
            $OrigDll = $ext
        } else {
            Write-Host "[ERROR] Official AMD FSR 4.0.2 (~28.3 MB) DLL not found inside archive: $OrigDll" -ForegroundColor Red
            exit 1
        }
    } elseif (Test-Path $OrigDll -PathType Container) {
        $inDir = Find-OfficialFsr402InDir $OrigDll 3
        if ($inDir) {
            $OrigDll = $inDir
        } else {
            Write-Host "[ERROR] Official AMD FSR 4.0.2 (~28.3 MB) DLL not found in folder: $OrigDll" -ForegroundColor Red
            exit 1
        }
    }
}

if (!$OrigDll) {
    $OrigDll = Find-OfficialFsr402Auto
}

if ($OrigDll -and (Test-Path $OrigDll -PathType Leaf) -and ($OrigDll -match "(?i)\.zip$")) {
    $OrigDll = Expand-OfficialFsr402FromZip $OrigDll
}

if (!$OrigDll -or !(Test-Path $OrigDll -PathType Leaf)) {
    Write-Host ""
    Write-Host "[INFO] Official AMD FSR 4.0.2 (~28.3 MB) DLL was not found automatically." -ForegroundColor Yellow
    Write-Host "  Please select the official ~28.3 MB AMD FSR 4.0.2 'amd_fidelityfx_framegeneration_dx12.dll' or FidelityFX-SDK .zip" -ForegroundColor Cyan
    Write-Host "  (Official AMD FidelityFX SDK: $AmdSdkUrl)" -ForegroundColor Gray
    Write-Host ""
    $picked = Prompt-OfficialFsr402Dll
    if ($picked) {
        $OrigDll = $picked
    } elseif ($NoGui -and [Environment]::UserInteractive) {
        $typed = Read-Host "Paste path to official AMD FSR 4.0.2 (~28.3 MB) DLL, SDK .zip, or game folder"
        $typed = $typed.Trim('"').Trim()
        if ($typed -and (Test-Path $typed -PathType Leaf) -and ($typed -match "(?i)\.zip$")) {
            $OrigDll = Expand-OfficialFsr402FromZip $typed
        } elseif ($typed -and (Test-Path $typed -PathType Container)) {
            $OrigDll = Find-OfficialFsr402InDir $typed 3
        } else {
            $OrigDll = $typed
        }
    }
}

if ($OrigDll -and (Test-Path $OrigDll -PathType Leaf) -and ($OrigDll -match "(?i)\.zip$")) {
    $OrigDll = Expand-OfficialFsr402FromZip $OrigDll
}

if (!$OrigDll -or !(Test-Path $OrigDll -PathType Leaf)) {
    Write-Host "[ERROR] Official AMD FSR 4.0.2 DLL was not selected or found." -ForegroundColor Red
    exit 1
}

$OrigDllAbs = (Resolve-Path $OrigDll).Path
$OrigSize   = (Get-Item $OrigDllAbs).Length
$OrigSizeMB = [math]::Round($OrigSize / 1MB, 2)
$fvi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($OrigDllAbs)
$sha = (Get-FileHash $OrigDllAbs -Algorithm SHA256).Hash.ToLower()

Write-Host "Using DLL: $OrigDllAbs ($OrigSizeMB MB)" -ForegroundColor Green
Write-Host "  Detected FileVersion: $($fvi.FileVersion) | SHA-256: $sha" -ForegroundColor Gray

# Strict validation: reject our own ~2 MB proxy DLL with a crystal-clear message!
if ((Test-IsOurProxyDll $OrigDllAbs) -or ($OrigSize -lt 15MB)) {
    Write-Host ""
    Write-Host "=====================================================================" -ForegroundColor Red
    Write-Host "[ERROR] WRONG DLL SELECTED! (This is NoExcuse's own ~2.6 MB proxy)" -ForegroundColor Red
    Write-Host "=====================================================================" -ForegroundColor Red
    Write-Host "  Selected : $OrigDllAbs ($OrigSizeMB MB)" -ForegroundColor Yellow
    Write-Host "  Required : Official AMD FSR 4.0.2 (4.0.2.4555, ~28.3 MB / 29,679,376 B)" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "  Fix: Select the official ~28.3 MB 'amd_fidelityfx_framegeneration_dx12.dll' or FidelityFX-SDK-2.4.0.zip." -ForegroundColor Gray
    exit 1
}

if ($fvi.FileVersion -notlike "4.0.2.*") {
    Write-Host ""
    Write-Host "[ERROR] Wrong AMD FSR Frame Generation DLL version!" -ForegroundColor Red
    Write-Host "  Found    : $($fvi.FileVersion) ($OrigDllAbs)" -ForegroundColor Red
    Write-Host "  Required : Official AMD FSR 4.0.2 (4.0.2.4555, ~28.3 MB)" -ForegroundColor Yellow
    Write-Host "  Note: Many games ship FSR 3.1.x or 4.0.1 by default. Use FidelityFX-SDK-2.4.0.zip or an official 4.0.2 DLL." -ForegroundColor Gray
    exit 1
}

# Detect RDNA 4 (RX 9000): zero local shader packs needed! Just cache fsr402_core.dll and exit cleanly.
New-Item -ItemType Directory -Path $LocalCache -Force | Out-Null
$isRdna4 = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object {
    ($_.Name -match "RX 90\d\d") -or ($_.PNPDeviceID -match "VEN_1002&DEV_75[5-9][0-9A-Fa-f]")
}).Count -gt 0
$isCustomOutDir = $OutDir -and ([IO.Path]::GetFullPath($OutDir).TrimEnd('\') -ne [IO.Path]::GetFullPath($LocalCache).TrimEnd('\'))
if ($isRdna4 -and !$ForceBuildPacks -and !$isCustomOutDir) {
    $coreCache = Join-Path $LocalCache "fsr402_core.dll"
    if (!$NoCacheCopy -and ([IO.Path]::GetFullPath($OrigDllAbs) -ne [IO.Path]::GetFullPath($coreCache))) {
        Copy-Item $OrigDllAbs $coreCache -Force
    }
    Write-Host ""
    Write-Host "[OK] RDNA 4 (RX 9000) GPU detected!" -ForegroundColor Green
    Write-Host "  Hardware FP8 runs natively on RDNA 4, so no local .bin shader packs are needed." -ForegroundColor Green
    Write-Host "  Cached official core: $coreCache" -ForegroundColor Cyan
    Write-Host "  You can now install into games with install_game.bat!" -ForegroundColor Cyan
    exit 0
}

# Default output directory is ALWAYS %LOCALAPPDATA%\RDNA3-MLFG\ (always writable, shared by all games)
$TargetDir = if ($OutDir) { $OutDir } else { $LocalCache }
New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null

# 2. Locate tools_bin directory
if (!$ToolsDir) {
    foreach ($td in @((Join-Path $ScriptDir "tools_bin"), (Join-Path $ScriptDir "..\build\tools"))) {
        if (Test-Path (Join-Path $td "extract_4k_shaders.exe")) { $ToolsDir = (Resolve-Path $td).Path; break }
    }
}
if (!$ToolsDir -or !(Test-Path (Join-Path $ToolsDir "extract_4k_shaders.exe"))) {
    throw "Transpiler tools not found in 'tools_bin\'. Ensure you extracted the full release archive."
}

# 3. Locate Microsoft dxc.exe (local -> Downloads/Desktop -> PATH -> Windows SDK -> %LOCALAPPDATA%\RDNA3-MLFG\dxc -> auto-download)
function Find-DxcInDir([string]$Dir) {
    if (!$Dir -or !(Test-Path $Dir)) { return "" }
    foreach ($rel in @("bin\x64\dxc.exe", "x64\dxc.exe", "dxc.exe")) {
        $p = Join-Path $Dir $rel
        if (Test-Path $p) { return (Resolve-Path $p).Path }
    }
    $nested = Get-ChildItem -Path $Dir -Filter "dxc.exe" -Recurse -Depth 3 -ErrorAction SilentlyContinue |
        Where-Object { $_.FullName -match '\\x64\\dxc\.exe$' -or $_.DirectoryName -eq $Dir } |
        Select-Object -First 1
    if ($nested) { return $nested.FullName }
    return ""
}

function Expand-DxcZipToCache([string]$ZipPath, [string]$DestDir) {
    if (!(Test-Path $ZipPath)) { return "" }
    if ((Get-Item $ZipPath).Length -lt 1MB) { return "" }
    if (Test-Path $DestDir) { Remove-Item $DestDir -Recurse -Force -ErrorAction SilentlyContinue }
    New-Item -ItemType Directory -Path $DestDir -Force | Out-Null
    Expand-Archive -Path $ZipPath -DestinationPath $DestDir -Force
    return (Find-DxcInDir $DestDir)
}

function Find-Dxc([string]$Explicit) {
    if ($Explicit -and (Test-Path $Explicit)) { return (Resolve-Path $Explicit).Path }
    foreach ($dir in @((Join-Path $ScriptDir "dxc"), (Join-Path $LocalCache "dxc"))) {
        $found = Find-DxcInDir $dir
        if ($found) { return $found }
    }
    $cmd = Get-Command "dxc.exe" -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $sdk = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\dxc.exe" -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending | Select-Object -First 1
    if ($sdk) { return $sdk.FullName }

    # Check if user already downloaded DXC zip or extracted DXC into Downloads / Desktop / ScriptDir
    $dxcCacheDir = Join-Path $LocalCache "dxc"
    $userDirs = @($ScriptDir, (Join-Path $env:USERPROFILE "Downloads"), (Join-Path $env:USERPROFILE "Desktop")) |
        Where-Object { $_ -and (Test-Path $_) } | Select-Object -Unique
    foreach ($uDir in $userDirs) {
        $extracted = Get-ChildItem -Path $uDir -Directory -Filter "*dxc*" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending
        foreach ($ed in $extracted) {
            $found = Find-DxcInDir $ed.FullName
            if ($found) { return $found }
        }
        $zips = Get-ChildItem -Path $uDir -File -Filter "*dxc*.zip" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime -Descending
        foreach ($z in $zips) {
            try {
                Write-Host "Found local DXC archive: $($z.FullName) — extracting to $dxcCacheDir..." -ForegroundColor Cyan
                $found = Expand-DxcZipToCache $z.FullName $dxcCacheDir
                if ($found) { return $found }
            } catch {}
        }
    }
    return ""
}

$Dxc = Find-Dxc $DxcPath
if (!$Dxc) {
    Write-Host "Microsoft DirectX Shader Compiler (dxc.exe) not found locally." -ForegroundColor Yellow
    Write-Host "Downloading official Microsoft DXC release (open-source) to $LocalCache\dxc..." -ForegroundColor Cyan
    $dxcUrl = "https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.8.2502/dxc_2025_02_20.zip"
    $dxcZip = Join-Path $LocalCache "dxc.zip"
    $dxcDir = Join-Path $LocalCache "dxc"
    if (Download-FileRobust $dxcUrl $dxcZip) {
        $Dxc = Expand-DxcZipToCache $dxcZip $dxcDir
        Remove-Item $dxcZip -Force -ErrorAction SilentlyContinue
    }
    if (!$Dxc) {
        Write-Host ""
        Write-Host "[!] Automatic DXC download failed (offline or firewall/ISP blocked GitHub)." -ForegroundColor Red
        Write-Host "    Select a manually downloaded dxc_*.zip or dxc.exe, or download from:" -ForegroundColor Yellow
        Write-Host "    $dxcUrl" -ForegroundColor Cyan
        try {
            Add-Type -AssemblyName System.Windows.Forms
            $ofd = New-Object System.Windows.Forms.OpenFileDialog
            $ofd.Title = "Select Microsoft DXC archive (dxc_2025_02_20.zip) or dxc.exe"
            $ofd.Filter = "DXC Archive or Executable (*.zip;dxc.exe)|*.zip;dxc.exe|All Files (*.*)|*.*"
            $ofd.InitialDirectory = Join-Path $env:USERPROFILE "Downloads"
            if ($ofd.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
                $picked = $ofd.FileName
                if ($picked.EndsWith(".zip", [System.StringComparison]::OrdinalIgnoreCase)) {
                    $Dxc = Expand-DxcZipToCache $picked $dxcDir
                } elseif (Test-Path $picked) {
                    $Dxc = $picked
                }
            }
        } catch {}
    }
    if (!$Dxc -or !(Test-Path $Dxc)) {
        throw "Failed to locate or download dxc.exe. Download $dxcUrl and place it in Downloads or $LocalCache\dxc\bin\x64\dxc.exe."
    }
}
Write-Host "Using DXC: $Dxc" -ForegroundColor Green

# 4. Prepare temp working directory
$WorkDir = Join-Path $env:TEMP ("rdna_mlfg_setup_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
$All4kDir   = Join-Path $WorkDir "all_4k"
$All4kLlDir = Join-Path $WorkDir "all_4k_ll"
$IslandDir  = Join-Path $WorkDir "island"
$R2RawDir   = Join-Path $WorkDir "rdna2_raw"
$R2Dir      = Join-Path $WorkDir "rdna2"
$R2Int8Dir  = Join-Path $WorkDir "rdna2_int8"
$R2Int8SDir = Join-Path $WorkDir "rdna2_int8_static"
foreach ($d in @($All4kDir, $All4kLlDir, $IslandDir, $R2RawDir, $R2Dir, $R2Int8Dir, $R2Int8SDir)) {
    New-Item -ItemType Directory -Path $d -Force | Out-Null
}

function Invoke-Checked([string]$Exe, [string[]]$ArgsList) {
    & $Exe @ArgsList
    if ($LASTEXITCODE -ne 0) { throw "Tool failed (exit=$LASTEXITCODE): $Exe" }
}

function Invoke-DxcBatch([array]$Tasks, [int]$MaxJobs) {
    $running = [System.Collections.ArrayList]::new()
    $failed = 0
    $completeJob = {
        param($job)
        if ($job.Proc.ExitCode -ne 0) {
            $errText = $job.StderrTask.Result
            Write-Error "DXC failed ($($job.Label)): exit=$($job.Proc.ExitCode)`n$errText"
            return $false
        }
        if ($job.OutFile) { [System.IO.File]::WriteAllText($job.OutFile, $job.StdoutTask.Result) }
        return $true
    }
    foreach ($t in $Tasks) {
        while ($running.Count -ge $MaxJobs) {
            Start-Sleep -Milliseconds 25
            for ($i = $running.Count - 1; $i -ge 0; $i--) {
                if ($running[$i].Proc.HasExited) {
                    if (!(& $completeJob $running[$i])) { $failed++ }
                    $running.RemoveAt($i)
                }
            }
        }
        $psi = [System.Diagnostics.ProcessStartInfo]::new()
        $psi.FileName = $Dxc
        $psi.Arguments = $t.Args
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $proc = [System.Diagnostics.Process]::Start($psi)
        [void]$running.Add([pscustomobject]@{
            Proc = $proc; Label = $t.Label; OutFile = $t.OutFile;
            StdoutTask = $proc.StandardOutput.ReadToEndAsync();
            StderrTask = $proc.StandardError.ReadToEndAsync()
        })
    }
    foreach ($r in $running) {
        $r.Proc.WaitForExit()
        if (!(& $completeJob $r)) { $failed++ }
    }
    if ($failed -gt 0) { throw "DXC batch had $failed failure(s)." }
}

try {
    Write-Host "[1/4] Extracting mlfi_4k_* shaders & disassembling locally..." -ForegroundColor Cyan
    Invoke-Checked (Join-Path $ToolsDir "extract_4k_shaders.exe") @($OrigDllAbs, $All4kDir)

    $extractedCount = (Get-ChildItem $All4kDir -Filter "mlfi_4k_pass*.dxbc" -ErrorAction SilentlyContinue).Count
    if ($extractedCount -lt 180) {
        throw "Expected 191 official AMD FSR 4.0.2 MLFG shaders, but found only $extractedCount! Ensure you selected the official ~28.3 MB AMD FSR 4.0.2 (4.0.2.4555) DLL."
    }

    $wmmaPasses = @(
        2,4,6,8,10,12,14,16,20,22,24,26,29,32,35,38,41,44,47,50,52,57,59,61,
        63,65,67,69,71,73,75,77,79,81,86,88,90,92,94,96,98,100,102,104,106,108,
        110,115,117,119,121,124,127,130,133,136,139,142,145,147,154,156,158,160,
        162,164,166,168,170,172,174,176,178,180,182,184,186,188
    )
    $islandPasses = 156..186
    $needLl = ($wmmaPasses + $islandPasses) | Sort-Object -Unique

    $disTasks = foreach ($pn in $needLl) {
        [pscustomobject]@{
            Label   = "dumpbin pass$pn"
            Args    = "-dumpbin `"$(Join-Path $All4kDir "mlfi_4k_pass$pn.dxbc")`""
            OutFile = (Join-Path $All4kLlDir "mlfi_4k_pass$pn.ll")
        }
    }
    Invoke-DxcBatch $disTasks $Jobs

    Write-Host "[2/4] Building local RDNA 3 / 3.5 FP16 island pack (31 passes)..." -ForegroundColor Cyan
    Invoke-Checked (Join-Path $ToolsDir "transpile_fp8_island.exe") @($All4kLlDir, $IslandDir)
    Invoke-Checked (Join-Path $ToolsDir "gen_rdna3_fasternet.exe")  @($IslandDir, "1", "4")
    $islTasks = foreach ($pn in $islandPasses) {
        [pscustomobject]@{
            Label   = "island pass$pn"
            Args    = "-T cs_6_6 -E mlfi_4k_pass$pn -enable-16bit-types -O3 -Fo `"$(Join-Path $IslandDir "mlfi_4k_pass${pn}_fp16.dxbc")`" `"$(Join-Path $IslandDir "mlfi_4k_pass${pn}_fp16.hlsl")`""
            OutFile = $null
        }
    }
    Invoke-DxcBatch $islTasks $Jobs

    $r3Out = Join-Path $TargetDir "rdna3_island.bin"
    Invoke-Checked (Join-Path $ToolsDir "pack_island.exe") @($IslandDir, $r3Out)

    Write-Host "[3/4] Building local RDNA 2 Pure-SM6.6 shader pack (93 passes)..." -ForegroundColor Cyan
    Invoke-Checked (Join-Path $ToolsDir "transpile_rdna2_swm.exe")  @($All4kLlDir, $R2RawDir)
    Invoke-Checked (Join-Path $ToolsDir "patch_rdna2_fast_swm.exe") @($R2RawDir, $R2Dir)
    Invoke-Checked (Join-Path $ToolsDir "gen_rdna2_conv.exe")       @($R2Dir)
    Invoke-Checked (Join-Path $ToolsDir "gen_rdna2_fasternet.exe")  @($R2Dir)
    $r2Tasks = foreach ($pn in $wmmaPasses) {
        [pscustomobject]@{
            Label   = "rdna2 pass$pn"
            Args    = "-T cs_6_6 -E mlfi_4k_pass$pn -enable-16bit-types -O3 -Fo `"$(Join-Path $R2Dir "mlfi_4k_pass${pn}_rdna2.dxbc")`" `"$(Join-Path $R2Dir "mlfi_4k_pass${pn}_rdna2.hlsl")`""
            OutFile = $null
        }
    }
    Invoke-DxcBatch $r2Tasks $Jobs

    $r2Out = Join-Path $TargetDir "rdna2_shaders.bin"
    Invoke-Checked (Join-Path $ToolsDir "pack_rdna2.exe") @($R2Dir, $IslandDir, $r2Out)

    Write-Host "[3b/4] Building experimental RDNA 2 INT8 DP4A (lossy) shader pack (47 INT8 + 46 FP16 passes)..." -ForegroundColor Cyan
    Copy-Item (Join-Path $R2Dir "*.dxbc") $R2Int8Dir -Force
    Invoke-Checked (Join-Path $ToolsDir "gen_rdna2_conv.exe")       @($R2Int8Dir, "--int8")
    Invoke-Checked (Join-Path $ToolsDir "gen_rdna2_fasternet.exe")  @($R2Int8Dir, "--int8")
    $r2Int8Passes = @(
        4,6,12,14,22,24,26,29,32,35,38,41,44,47,50,57,59,61,63,65,67,69,71,73,75,77,79,
        86,88,90,92,94,96,98,100,102,104,106,108,115,117,119,
        121,124,127,130,133,136,139,142,145,154,156,158,160,162,164,
        166,168,170,172,174,176,178,180,182,184,186
    )
    $r2Int8Tasks = foreach ($pn in $r2Int8Passes) {
        [pscustomobject]@{
            Label   = "rdna2-int8 pass$pn"
            Args    = "-T cs_6_6 -E mlfi_4k_pass$pn -enable-16bit-types -O3 -Fo `"$(Join-Path $R2Int8Dir "mlfi_4k_pass${pn}_rdna2.dxbc")`" `"$(Join-Path $R2Int8Dir "mlfi_4k_pass${pn}_rdna2.hlsl")`""
            OutFile = $null
        }
    }
    Invoke-DxcBatch $r2Int8Tasks $Jobs

    $r2Int8Out = Join-Path $TargetDir "rdna2_int8_shaders.bin"
    Invoke-Checked (Join-Path $ToolsDir "pack_rdna2.exe") @($R2Int8Dir, $IslandDir, $r2Int8Out, "--int8")

    Write-Host "[3c/4] Building experimental RDNA 2 INT8-STATIC (aggressive PTQ) shader pack..." -ForegroundColor Cyan
    Copy-Item (Join-Path $R2Dir "*.dxbc") $R2Int8SDir -Force
    $R2Int8SOddDir = Join-Path $R2Int8SDir "odd"
    New-Item -ItemType Directory -Path $R2Int8SOddDir -Force | Out-Null
    Copy-Item (Join-Path $IslandDir "mlfi_4k_pass*_fp16.dxbc") $R2Int8SOddDir -Force
    Invoke-Checked (Join-Path $ToolsDir "gen_rdna2_conv.exe")       @($R2Int8SDir, "--int8-static")
    Invoke-Checked (Join-Path $ToolsDir "gen_rdna2_fasternet.exe")  @($R2Int8SDir, "--int8-static")
    $r2Int8STasks = @()
    foreach ($pn in $r2Int8Passes) {
        $r2Int8STasks += [pscustomobject]@{
            Label   = "rdna2-int8-static pass$pn"
            Args    = "-T cs_6_6 -E mlfi_4k_pass$pn -enable-16bit-types -O3 -Fo `"$(Join-Path $R2Int8SDir "mlfi_4k_pass${pn}_rdna2.dxbc")`" `"$(Join-Path $R2Int8SDir "mlfi_4k_pass${pn}_rdna2.hlsl")`""
            OutFile = $null
        }
    }
    foreach ($pn in @(179, 181, 183)) {
        $r2Int8STasks += [pscustomobject]@{
            Label   = "rdna2-int8-static odd-noop pass$pn"
            Args    = "-T cs_6_6 -E mlfi_4k_pass$pn -O3 -Fo `"$(Join-Path $R2Int8SOddDir "mlfi_4k_pass${pn}_fp16.dxbc")`" `"$(Join-Path $R2Int8SDir "mlfi_4k_pass${pn}_fp16.hlsl")`""
            OutFile = $null
        }
    }
    Invoke-DxcBatch $r2Int8STasks $Jobs

    $r2Int8SOut = Join-Path $TargetDir "rdna2_int8_static_shaders.bin"
    Invoke-Checked (Join-Path $ToolsDir "pack_rdna2.exe") @($R2Int8SDir, $R2Int8SOddDir, $r2Int8SOut, "--int8-static")

    Write-Host "[4/4] Caching shader packs & FSR 4.0.2 core DLL in $LocalCache (shared across ALL games)..." -ForegroundColor Cyan
    if (!$NoCacheCopy) {
        $r3Cache      = Join-Path $LocalCache "rdna3_island.bin"
        $r2Cache      = Join-Path $LocalCache "rdna2_shaders.bin"
        $r2Int8Cache  = Join-Path $LocalCache "rdna2_int8_shaders.bin"
        $r2Int8SCache = Join-Path $LocalCache "rdna2_int8_static_shaders.bin"
        $coreCache    = Join-Path $LocalCache "fsr402_core.dll"
        if ([IO.Path]::GetFullPath($r3Out) -ne [IO.Path]::GetFullPath($r3Cache))            { Copy-Item $r3Out $r3Cache -Force }
        if ([IO.Path]::GetFullPath($r2Out) -ne [IO.Path]::GetFullPath($r2Cache))            { Copy-Item $r2Out $r2Cache -Force }
        if ([IO.Path]::GetFullPath($r2Int8Out) -ne [IO.Path]::GetFullPath($r2Int8Cache))    { Copy-Item $r2Int8Out $r2Int8Cache -Force }
        if ([IO.Path]::GetFullPath($r2Int8SOut) -ne [IO.Path]::GetFullPath($r2Int8SCache))  { Copy-Item $r2Int8SOut $r2Int8SCache -Force }
        if ([IO.Path]::GetFullPath($OrigDllAbs) -ne [IO.Path]::GetFullPath($coreCache))     { Copy-Item $OrigDllAbs $coreCache -Force }
        Set-Content (Join-Path $LocalCache "shader_pack_ver.txt") "v1.5.5.2" -NoNewline
    }
    Write-Host "SUCCESS! Local shader packs & global FSR 4.0.2 core ready:" -ForegroundColor Green
    Write-Host "  - $r3Out" -ForegroundColor Green
    Write-Host "  - $r2Out" -ForegroundColor Green
    Write-Host "  - $r2Int8Out (Experimental Safe Dynamic INT8 DP4A: RDNA2Int8=1)" -ForegroundColor Green
    Write-Host "  - $r2Int8SOut (Experimental Aggressive Static INT8 DP4A: RDNA2Int8=2)" -ForegroundColor Green
    if (!$NoCacheCopy) {
        Write-Host "  - $(Join-Path $LocalCache 'fsr402_core.dll') (enables FSR 4.0.1/3.1.x & single-DLL games!)" -ForegroundColor Green
    }
} finally {
    if (Test-Path $WorkDir) { Remove-Item $WorkDir -Recurse -Force -ErrorAction SilentlyContinue }
}
