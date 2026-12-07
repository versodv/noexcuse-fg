<#
.SYNOPSIS
    Universal 1-Click Game Installer for RDNA 4 / 3 (3.5) / 2 FSR 4.0.2 MLFG + 2x/3x/4x/DFG MFG.

.DESCRIPTION
    Automatically detects your GPU architecture (RDNA 4 Native FP8 vs RDNA 3/3.5/2) and the game's FSR DLL layout:
      - On RDNA 4 (RX 9000): skips local shader transpilation completely — runs 100% Native AMD FP8 MLFG + our MFG layer!
      - On RDNA 3/3.5 & RDNA 2: uses the globally cached %LOCALAPPDATA%\RDNA3-MLFG\fsr402_core.dll + shader packs.
      1) Modular FG DLL (amd_fidelityfx_framegeneration_dx12.dll — any version: 4.0.2, 4.0.1, 3.1.x)
      2) Single Monolithic DLL (amd_fidelityfx_dx12.dll — no separate FG DLL! Routes Upscaler to .dll.old and FG/SwapChain to FSR 4.0.2 MLFG + MFG)
      3) FFX Loader only (amd_fidelityfx_loader_dx12.dll — places modular FG DLL alongside it)
#>
param(
    [string]$GameDir = "",
    [string]$Fsr402Dll = "",
    [switch]$Uninstall,
    [switch]$NoGui
)

$ErrorActionPreference = "Stop"
$ScriptDir  = $PSScriptRoot
$LocalCache = Join-Path $env:LOCALAPPDATA "RDNA3-MLFG"

Write-Host "=====================================================================" -ForegroundColor Cyan
Write-Host "  NoExcuse (noexcuse-fg) — RDNA 4 / 3 / 2 MLFG 2x-6x / DFG Installer" -ForegroundColor Cyan
Write-Host "=====================================================================" -ForegroundColor Cyan

# Check if user opened install_game.bat directly inside an unextracted Windows ZIP preview
if ($ScriptDir -match '(?i)\\Temp[0-9]*_' -or $ScriptDir -match '(?i)\\AppData\\Local\\Temp\\Temp') {
    Write-Host "[ERROR] ZIP archive has not been extracted! Extract all files to a folder first." -ForegroundColor Red
    if (!$NoGui -and [Environment]::UserInteractive) {
        try {
            Add-Type -AssemblyName System.Windows.Forms | Out-Null
            [System.Windows.Forms.MessageBox]::Show(
                "Please extract the downloaded ZIP archive to a folder first ('Extract All'), then run install_game.bat from the extracted folder.",
                "Extract ZIP First", "OK", "Error") | Out-Null
        } catch {}
    }
    exit 1
}

# Locate our built Universal Proxy DLL (only needed for install/update)
$ProxyDll = ""
if (!$Uninstall) {
    foreach ($c in @(
        (Join-Path $ScriptDir "amd_fidelityfx_framegeneration_dx12.dll"),
        (Join-Path $ScriptDir "..\dist\amd_fidelityfx_framegeneration_dx12.dll")
    )) {
        if (Test-Path $c) { $ProxyDll = (Resolve-Path $c).Path; break }
    }
    if (!$ProxyDll) {
        Write-Host "[ERROR] Built proxy DLL 'amd_fidelityfx_framegeneration_dx12.dll' not found next to install_game script!" -ForegroundColor Red
        if (!$NoGui -and [Environment]::UserInteractive) {
            try {
                Add-Type -AssemblyName System.Windows.Forms | Out-Null
                [System.Windows.Forms.MessageBox]::Show(
                    "amd_fidelityfx_framegeneration_dx12.dll was not found in this folder. Make sure you extracted the entire ZIP archive.",
                    "Missing Proxy DLL", "OK", "Error") | Out-Null
            } catch {}
        }
        exit 1
    }
}

function Show-GameExeOrFolderPicker() {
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
        $dlg.Title = "Select Game .EXE (or FSR DLL inside the game folder)"
        $dlg.Filter = "Game EXE or FSR DLL (*.exe;*.dll)|*.exe;amd_fidelityfx*.dll;ffx_fsr3_x64.dll|All Files (*.*)|*.*"
        $dlg.CheckFileExists = $true
        $dlg.DereferenceLinks = $true
        if (Test-Path "C:\Program Files (x86)") { $dlg.InitialDirectory = "C:\Program Files (x86)" }
        $res = $dlg.ShowDialog($top)
        $picked = if ($res -eq [System.Windows.Forms.DialogResult]::OK) { $dlg.FileName } else { "" }
        $dlg.Dispose()
        $top.Dispose()
        if ($picked -and (Test-Path $picked -PathType Leaf)) { return (Split-Path $picked -Parent) }
        return $picked
    } catch {
        return ""
    }
}

$AmdSdkUrl    = "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/releases/tag/v2.4.0"
$AmdSdkZipUrl = "https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/archive/refs/tags/v2.4.0.zip"

function Download-SdkFileRobust([string]$Url, [string]$OutFile, [long]$MinBytes = 150MB) {
    if (Test-Path $OutFile) { Remove-Item $OutFile -Force -ErrorAction SilentlyContinue }
    try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor 0x3000 }
    catch { try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {} }

    $curlExe = Join-Path $env:SystemRoot "System32\curl.exe"
    if (Test-Path $curlExe) {
        $progFlag = if ($NoGui -or ![Environment]::UserInteractive) { "-sS" } else { "-#" }
        & $curlExe -fL --retry 3 --retry-delay 2 --connect-timeout 20 $progFlag -o $OutFile $Url
        if ($LASTEXITCODE -eq 0 -and (Test-Path $OutFile) -and (Get-Item $OutFile).Length -ge $MinBytes) { return $true }
        Remove-Item $OutFile -Force -ErrorAction SilentlyContinue
    }
    try {
        Invoke-WebRequest -Uri $Url -OutFile $OutFile -UseBasicParsing -TimeoutSec 600
        if ((Test-Path $OutFile) -and (Get-Item $OutFile).Length -ge $MinBytes) { return $true }
    } catch {}
    Remove-Item $OutFile -Force -ErrorAction SilentlyContinue
    try {
        $wc = New-Object System.Net.WebClient
        $wc.Headers.Add("User-Agent", "NoExcuse-FG/1.5")
        $wc.DownloadFile($Url, $OutFile)
        $wc.Dispose()
        if ((Test-Path $OutFile) -and (Get-Item $OutFile).Length -ge $MinBytes) { return $true }
    } catch {}
    Remove-Item $OutFile -Force -ErrorAction SilentlyContinue
    return $false
}

function Download-OfficialFsr402FromSdk() {
    $tmpZip = Join-Path $env:TEMP "FidelityFX-SDK-2.4.0.zip"
    Write-Host ""
    Write-Host "[DOWNLOADING] Official AMD FidelityFX SDK v2.4.0 (~242 MB, open-source GitHub)..." -ForegroundColor Cyan
    Write-Host "  Source: $AmdSdkZipUrl" -ForegroundColor Gray
    Write-Host "  (Only the official 28.3 MB FSR 4.0.2 DLL will be extracted; the temp ZIP is auto-removed.)" -ForegroundColor Gray
    if (Download-SdkFileRobust $AmdSdkZipUrl $tmpZip 150MB) {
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

# Normalize $GameDir if already provided via CLI / drag-and-drop (do NOT open game picker yet!)
$PreGameDir = ""
$PreTargetDir = ""
if ($GameDir) {
    $PreGameDir = $GameDir.Trim('"').Trim()
    if ($PreGameDir -and (Test-Path -LiteralPath $PreGameDir -PathType Leaf)) {
        $PreGameDir = Split-Path $PreGameDir -Parent
    }
    if ($PreGameDir -and (Test-Path -LiteralPath $PreGameDir -PathType Container)) {
        $PreGameDir = (Resolve-Path -LiteralPath $PreGameDir).Path
    } else {
        $PreGameDir = ""
    }
}

# Helper: check if a DLL is our own wrapper (by ProductName/FileDescription or size < 15 MB)
function Test-IsOurWrapper([string]$DllPath) {
    if (!$DllPath -or ![System.IO.File]::Exists($DllPath)) { return $false }
    $len = ([System.IO.FileInfo]::new($DllPath)).Length
    if ($len -lt 15MB) {
        $fvi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($DllPath)
        if ($fvi.FileDescription -like "*NoExcuse*" -or $fvi.ProductName -like "*NoExcuse*" -or $fvi.FileDescription -like "*RDNA*" -or $fvi.ProductName -like "*RDNA*" -or $fvi.OriginalFilename -like "*mlfg*" -or $fvi.LegalCopyright -like "*Zero Derived*" -or $fvi.LegalCopyright -like "*versodv*") {
            return $true
        }
    }
    return $false
}

function Test-OfficialFsr402Dll([string]$DllPath) {
    if (!$DllPath -or ![System.IO.File]::Exists($DllPath)) { return $false }
    if (([System.IO.FileInfo]::new($DllPath)).Length -lt 15MB) { return $false }
    if (Test-IsOurWrapper $DllPath) { return $false }
    $fvi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($DllPath)
    return ($fvi.FileVersion -like "4.0.2.*")
}

function Get-UserDownloadsPath() {
    $dirs = [System.Collections.Generic.List[string]]::new()
    try {
        $sf = Get-ItemProperty "HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders" -ErrorAction SilentlyContinue
        $regDl = $sf.'{374DE290-123F-4565-9164-39C4925E467B}'
        if ($regDl) {
            $exp = [Environment]::ExpandEnvironmentVariables($regDl).TrimEnd('\')
            if ($exp -and [System.IO.Directory]::Exists($exp)) { $dirs.Add($exp) }
        }
    } catch {}
    $defDl = (Join-Path $env:USERPROFILE "Downloads").TrimEnd('\')
    if ([System.IO.Directory]::Exists($defDl) -and !($dirs -contains $defDl)) { $dirs.Add($defDl) }
    return $dirs
}

function Find-OfficialFsr402InUserDownloads() {
    $uDirs = [System.Collections.Generic.List[string]]::new()
    foreach ($dl in (Get-UserDownloadsPath)) { if (!($uDirs -contains $dl)) { $uDirs.Add($dl) } }
    $desk = (Join-Path $env:USERPROFILE "Desktop").TrimEnd('\')
    if ([System.IO.Directory]::Exists($desk) -and !($uDirs -contains $desk)) { $uDirs.Add($desk) }
    foreach ($uDir in $uDirs) {
        if (![System.IO.Directory]::Exists($uDir)) { continue }
        $hits = Find-FsrDllsSafe $uDir 4 '(?i)^(amd_fidelityfx_framegeneration_dx12(\.dll\.old|_orig\.dll|\.dll)|fsr402_core\.dll)$' $true
        foreach ($h in $hits) {
            if (Test-OfficialFsr402Dll $h) { return $h }
        }
        $zips = Get-ChildItem -LiteralPath $uDir -File -Filter "*.zip" -ErrorAction SilentlyContinue |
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

function Test-RxInv([string]$Text, [string]$Pattern) {
    if (!$Text) { return $false }
    return [System.Text.RegularExpressions.Regex]::IsMatch(
        $Text,
        $Pattern,
        [System.Text.RegularExpressions.RegexOptions]::IgnoreCase -bor [System.Text.RegularExpressions.RegexOptions]::CultureInvariant
    )
}

function Test-IsExcludedScanPath([string]$Path) {
    if (!$Path) { return $true }
    if (Test-RxInv $Path '\\(yedek|belgeler|\$recycle\.bin|system volume information|windows|appdata|programdata|common files|windowsapps)(\\|$)') { return $true }
    if (Test-RxInv $Path '\\(tools|redmod|_original[^\\]*|original[\s_-]*files|clean[\s_-]*files|nodvd|crack|cracks|backup|backups|redist|_commonredist|directx|vcredist|prereq|prereqs|installers|crashpad|crashreporter|support|sdk|fidelityfx-sdk[^\\]*|noexcuse-fg[^\\]*|rdna3-rdna2-fsr[^\\]*|rdna3-mlfg|\.egstore|\.git|node_modules)(\\|$)') { return $true }
    return $false
}

function Test-IsPrunedSubdirName([string]$LeafName, [bool]$AllowNoExcuseSkip = $true) {
    if (!$LeafName) { return $true }
    if (Test-RxInv $LeafName '^(yedek|belgeler|\$recycle\.bin|system volume information|windows|appdata|programdata|common files|tools|redmod|_original.*|original[\s_-]*files|clean[\s_-]*files|nodvd|crack|cracks|backup|backups|redist|_commonredist|directx|vcredist|prereq|prereqs|installers|crashpad|crashreporter|support|sdk|fidelityfx-sdk.*|\.egstore|\.git|node_modules|paks|movies|videos|audio|sound|sounds|localization|locales|saved|logs|shadercache|shader_cache|temp|tmp|cache|webcache|browsercache)$') {
        return $true
    }
    if ($AllowNoExcuseSkip -and (Test-RxInv $LeafName '^(noexcuse-fg|rdna3-rdna2-fsr|rdna3-mlfg)')) {
        return $true
    }
    return $false
}

function Find-FsrDllsSafe([string]$RootDir, [int]$MaxDepth = 6, [string]$NameRegex = '^amd_fidelityfx_(framegeneration_|loader_)?dx12\.dll$', [bool]$AllowToolsSkip = $true) {
    $results = [System.Collections.Generic.List[string]]::new()
    if (!$RootDir) { return $results }
    $normRoot = $RootDir.Replace('/', '\').TrimEnd('\')
    if ($normRoot -match '^[A-Za-z]:$') { return $results } # Never blindly scan a drive root!
    if (![System.IO.Directory]::Exists($normRoot)) { return $results }
    if (Test-IsExcludedScanPath $normRoot) { return $results }

    $q = [System.Collections.Generic.Queue[object]]::new()
    $q.Enqueue([pscustomobject]@{ Path = $normRoot; Depth = 0 })
    while ($q.Count -gt 0) {
        $cur = $q.Dequeue()
        $dPath = $cur.Path
        $depth = $cur.Depth
        try {
            foreach ($f in [System.IO.Directory]::EnumerateFiles($dPath, "*.*", [System.IO.SearchOption]::TopDirectoryOnly)) {
                $fn = [System.IO.Path]::GetFileName($f)
                if (Test-RxInv $fn $NameRegex) {
                    $results.Add($f)
                }
            }
        } catch {}
        if ($depth -lt $MaxDepth) {
            try {
                foreach ($sub in [System.IO.Directory]::EnumerateDirectories($dPath)) {
                    $leaf = [System.IO.Path]::GetFileName($sub)
                    if (Test-IsPrunedSubdirName $leaf $AllowToolsSkip) { continue }
                    # Avoid reparse points/junction loops
                    try {
                        $attr = [System.IO.File]::GetAttributes($sub)
                        if (($attr -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) { continue }
                    } catch {}
                    $q.Enqueue([pscustomobject]@{ Path = $sub; Depth = ($depth + 1) })
                }
            } catch {}
        }
    }
    return $results
}

function Normalize-GameDirPath([string]$Path) {
    if (!$Path) { return "" }
    $p = $Path.Trim().Trim('"').Replace('/', '\')
    if ($p.StartsWith('\\?\')) { $p = $p.Substring(4) }
    $p = $p.TrimEnd('\')
    if ($p -match '^[A-Za-z]:$') { return "" }
    return $p
}

$script:LibStopPattern = '^(steamapps|common|epic games|xboxgames|gog games|games|oyunlar|oyun|pc games|dodi|dodi-repacks|dodi games|fitgirl|fitgirl repacks|repacks|crack|cracked games|downloads|desktop|program files|program files \(x86\)|users|ea games|origin games|ubisoft game launcher|p2p|elamigos|portable games)$'

function Step-UpToGameRoot([string]$DirPath) {
    $d = Normalize-GameDirPath $DirPath
    if (!$d) { return "" }
    for ($u = 0; $u -lt 5; $u++) {
        $leaf = [System.IO.Path]::GetFileName($d)
        $par  = [System.IO.Path]::GetDirectoryName($d)
        if (!$par -or ($par -match '^[A-Za-z]:\\?$')) { break }
        $parLeaf = [System.IO.Path]::GetFileName($par)
        if (Test-RxInv $parLeaf $script:LibStopPattern) { break }
        if (Test-RxInv $leaf '^(bin|bin64|x64|x86_64|x64_dx12|dx12|win64|win_x64|win_x64_dx12|win64_shipping|binaries|engine|shipping|content|retail|plugins|marketplace|runtime|thirdparty|amd|fsr|fsr3|fsr4|fidelityfx|ffx|windowsnoeditor|game|pc|release|build|dist)$') {
            $wasBinaries = Test-RxInv $leaf '^binaries$'
            $d = $par
            # Unreal Engine layout: <GameRoot>\Engine + <GameRoot>\<SubProject>\Binaries\Win64
            if ($wasBinaries) {
                $ueParent = [System.IO.Path]::GetDirectoryName($d)
                if ($ueParent -and ($ueParent -notmatch '^[A-Za-z]:\\?$') -and ([System.IO.Directory]::Exists((Join-Path $ueParent "Engine")))) {
                    $ueParentLeaf = [System.IO.Path]::GetFileName($ueParent)
                    if (!(Test-RxInv $ueParentLeaf $script:LibStopPattern)) { $d = $ueParent }
                }
            }
        } else { break }
    }
    return $d
}

function Get-XboxGamingRootPath([string]$DriveRoot) {
    $gr = Join-Path $DriveRoot ".GamingRoot"
    if (![System.IO.File]::Exists($gr)) { return "" }
    try {
        $bytes = [System.IO.File]::ReadAllBytes($gr)
        if ($bytes.Length -le 8) { return "" }
        $rel = [System.Text.Encoding]::Unicode.GetString($bytes, 8, $bytes.Length - 8).Trim([char]0, ' ', '\', '/')
        if (!$rel) { return "" }
        $full = Normalize-GameDirPath (Join-Path $DriveRoot $rel)
        if ($full -and [System.IO.Directory]::Exists($full)) { return $full }
    } catch {}
    return ""
}

function Get-XboxDisplayNameFromContent([string]$DirPath) {
    $probe = $DirPath
    for ($i = 0; $i -lt 5 -and $probe; $i++) {
        $cfg = Join-Path $probe "MicrosoftGame.config"
        if ([System.IO.File]::Exists($cfg)) {
            try {
                [xml]$xml = Get-Content -LiteralPath $cfg -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
                $dn = $xml.Game.ShellVisuals.DefaultDisplayName
                if ($dn -and ($dn -notmatch '^(?i)ms-resource:')) { return $dn.Trim() }
            } catch {}
            $parentOfContent = [System.IO.Path]::GetDirectoryName($probe)
            if ($parentOfContent -and ([System.IO.Path]::GetFileName($probe) -match '(?i)^content$')) {
                return [System.IO.Path]::GetFileName($parentOfContent)
            }
        }
        $probe = [System.IO.Path]::GetDirectoryName($probe)
    }
    return ""
}

function Get-GameDiscoveryContext() {
    $entries = [System.Collections.Generic.List[object]]::new()
    $seenRoots = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    $metaByPath = @{} # normalized folder prefix -> @{ Name = "..."; Source = "..." }

    $addRoot = {
        param([string]$Path, [string]$Source, [int]$Depth = 6, [string]$DisplayName = "")
        $np = Normalize-GameDirPath $Path
        if (!$np -or ![System.IO.Directory]::Exists($np)) { return }
        if (Test-IsExcludedScanPath $np) { return }
        if ($DisplayName -and (!$metaByPath.ContainsKey($np) -or !$metaByPath[$np].Name)) {
            $metaByPath[$np] = [pscustomobject]@{ Name = $DisplayName.Trim(); Source = $Source }
        } elseif ($Source -and !$metaByPath.ContainsKey($np)) {
            $metaByPath[$np] = [pscustomobject]@{ Name = ""; Source = $Source }
        }
        if ($seenRoots.Add($np)) {
            $entries.Add([pscustomobject]@{ Path = $np; Source = $Source; Depth = $Depth })
        }
    }

    $fixedDrives = @()
    try {
        $fixedDrives = @([System.IO.DriveInfo]::GetDrives() | Where-Object { $_.DriveType -eq 'Fixed' -and $_.IsReady } | ForEach-Object { $_.Name })
    } catch {
        $fixedDrives = @("C:\")
    }

    # 1) STEAM (Registry + default dirs + libraryfolders.vdf + appmanifest_*.acf clean names)
    $steamRoots = [System.Collections.Generic.List[string]]::new()
    foreach ($sk in @(
        @{ Key = "HKCU:\Software\Valve\Steam"; Val = "SteamPath" },
        @{ Key = "HKLM:\SOFTWARE\WOW6432Node\Valve\Steam"; Val = "InstallPath" },
        @{ Key = "HKLM:\SOFTWARE\Valve\Steam"; Val = "InstallPath" }
    )) {
        try {
            $sv = (Get-ItemProperty $sk.Key -ErrorAction SilentlyContinue).($sk.Val)
            $nsv = Normalize-GameDirPath $sv
            if ($nsv -and [System.IO.Directory]::Exists($nsv) -and !($steamRoots -contains $nsv)) { $steamRoots.Add($nsv) }
        } catch {}
    }
    foreach ($defSteam in @("C:\Program Files (x86)\Steam", "C:\Program Files\Steam")) {
        if ([System.IO.Directory]::Exists($defSteam) -and !($steamRoots -contains $defSteam)) { $steamRoots.Add($defSteam) }
    }
    $steamLibs = [System.Collections.Generic.List[string]]::new()
    foreach ($sr in $steamRoots) {
        if (!($steamLibs -contains $sr)) { $steamLibs.Add($sr) }
        $vdf = Join-Path $sr "steamapps\libraryfolders.vdf"
        if ([System.IO.File]::Exists($vdf)) {
            $txt = Get-Content -LiteralPath $vdf -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
            foreach ($m in [regex]::Matches($txt, '"path"\s+"([^"]+)"')) {
                $lp = Normalize-GameDirPath ($m.Groups[1].Value.Replace("\\", "\"))
                if ($lp -and [System.IO.Directory]::Exists($lp) -and !($steamLibs -contains $lp)) { $steamLibs.Add($lp) }
            }
            foreach ($m in [regex]::Matches($txt, '"\d+"\s+"([A-Za-z]:\\\\[^"]+)"')) {
                $lp = Normalize-GameDirPath ($m.Groups[1].Value.Replace("\\", "\"))
                if ($lp -and [System.IO.Directory]::Exists($lp) -and !($steamLibs -contains $lp)) { $steamLibs.Add($lp) }
            }
        }
    }
    foreach ($sl in $steamLibs) {
        $sa = Join-Path $sl "steamapps"
        $common = Join-Path $sa "common"
        if ([System.IO.Directory]::Exists($sa)) {
            foreach ($acf in (Get-ChildItem -LiteralPath $sa -Filter "appmanifest_*.acf" -File -ErrorAction SilentlyContinue)) {
                try {
                    $at = Get-Content -LiteralPath $acf.FullName -Raw -Encoding UTF8 -ErrorAction SilentlyContinue
                    $nm = if ($at -match '"name"\s+"([^"]+)"') { $matches[1] } else { "" }
                    $id = if ($at -match '"installdir"\s+"([^"]+)"') { $matches[1] } else { "" }
                    if ($nm -and $id) {
                        $gd = Normalize-GameDirPath (Join-Path $common $id)
                        if ($gd -and [System.IO.Directory]::Exists($gd)) {
                            $metaByPath[$gd] = [pscustomobject]@{ Name = $nm; Source = "Steam" }
                        }
                    }
                } catch {}
            }
        }
        & $addRoot $common "Steam" 6 ""
    }

    # 2) EPIC GAMES (EGL v2 installations.jsonl + EGL v1 Manifests + Registry + LauncherInstalled.dat + Heroic/Legendary + Fallback)
    $egl2Dir = Join-Path $env:LOCALAPPDATA "com.epicgames.eglv2"
    $egl2Jsonl = Join-Path $egl2Dir "installations.jsonl"
    if ([System.IO.File]::Exists($egl2Jsonl)) {
        try {
            $activeEgl2 = @{}
            foreach ($line in [System.IO.File]::ReadLines($egl2Jsonl, [System.Text.Encoding]::UTF8)) {
                if (!$line -or !$line.Trim().StartsWith('{')) { continue }
                try {
                    $ev = $line | ConvertFrom-Json
                    if (!$ev -or !$ev.installationId) { continue }
                    if ($ev.deleted -eq $true) {
                        $activeEgl2.Remove($ev.installationId)
                    } elseif ($ev.dir) {
                        $activeEgl2[$ev.installationId] = $ev
                    }
                } catch {}
            }
            foreach ($ev in $activeEgl2.Values) {
                if ($ev.dir) { & $addRoot $ev.dir "Epic" 7 "" }
            }
        } catch {}
    }
    $egl2Set = Join-Path $egl2Dir "settings\app-settings.json"
    if ([System.IO.File]::Exists($egl2Set)) {
        try {
            $es = Get-Content -LiteralPath $egl2Set -Raw -Encoding UTF8 -ErrorAction SilentlyContinue | ConvertFrom-Json
            if ($es -and $es.defaultInstallDir) { & $addRoot $es.defaultInstallDir "Epic" 6 "" }
        } catch {}
    }
    $epicManifestDirs = [System.Collections.Generic.List[string]]::new()
    $pdEpic = Join-Path $env:ProgramData "Epic\EpicGamesLauncher\Data\Manifests"
    if ([System.IO.Directory]::Exists($pdEpic)) { $epicManifestDirs.Add($pdEpic) }
    foreach ($ek in @("HKLM:\SOFTWARE\WOW6432Node\Epic Games\EpicGamesLauncher", "HKLM:\SOFTWARE\Epic Games\EpicGamesLauncher")) {
        try {
            $adp = (Get-ItemProperty $ek -ErrorAction SilentlyContinue).AppDataPath
            if ($adp) {
                $md = Normalize-GameDirPath (Join-Path $adp "Manifests")
                if ($md -and [System.IO.Directory]::Exists($md) -and !($epicManifestDirs -contains $md)) { $epicManifestDirs.Add($md) }
            }
        } catch {}
    }
    foreach ($emd in $epicManifestDirs) {
        foreach ($mf in (Get-ChildItem -LiteralPath $emd -Filter "*.item" -File -ErrorAction SilentlyContinue)) {
            try {
                $obj = Get-Content -LiteralPath $mf.FullName -Raw -Encoding UTF8 -ErrorAction SilentlyContinue | ConvertFrom-Json
                if (!$obj -or !$obj.InstallLocation) { continue }
                if ($obj.bIsIncompleteInstall -eq $true) { continue }
                if ($obj.AppCategories -and ($obj.AppCategories -contains "engines") -and !($obj.AppCategories -contains "games")) { continue }
                $dn = if ($obj.DisplayName) { [string]$obj.DisplayName } else { "" }
                & $addRoot ([string]$obj.InstallLocation) "Epic" 7 $dn
            } catch {}
        }
    }
    $epicDat = Join-Path $env:ProgramData "Epic\UnrealEngineLauncher\LauncherInstalled.dat"
    if ([System.IO.File]::Exists($epicDat)) {
        try {
            $edObj = Get-Content -LiteralPath $epicDat -Raw -Encoding UTF8 -ErrorAction SilentlyContinue | ConvertFrom-Json
            if ($edObj -and $edObj.InstallationList) {
                foreach ($it in $edObj.InstallationList) {
                    if ($it.InstallLocation -and ($it.AppName -notmatch '^UE_')) {
                        & $addRoot ([string]$it.InstallLocation) "Epic" 7 ""
                    }
                }
            }
        } catch {}
    }
    foreach ($legJson in @(
        (Join-Path $env:APPDATA "heroic\legendaryConfig\legendary\installed.json"),
        (Join-Path $env:USERPROFILE ".config\legendary\installed.json")
    )) {
        if ([System.IO.File]::Exists($legJson)) {
            try {
                $lj = Get-Content -LiteralPath $legJson -Raw -Encoding UTF8 -ErrorAction SilentlyContinue | ConvertFrom-Json
                if ($lj) {
                    foreach ($prop in $lj.PSObject.Properties) {
                        $val = $prop.Value
                        if ($val -and $val.install_path) {
                            $t = if ($val.title) { [string]$val.title } else { "" }
                            & $addRoot ([string]$val.install_path) "Epic" 7 $t
                        }
                    }
                }
            } catch {}
        }
    }
    & $addRoot (Join-Path $env:USERPROFILE "Epic Games") "Epic" 6 ""
    foreach ($drv in $fixedDrives) {
        foreach ($sub in @("Epic Games", "Program Files\Epic Games", "Program Files (x86)\Epic Games")) {
            & $addRoot (Join-Path $drv $sub) "Epic" 6 ""
        }
    }

    # 3) XBOX / PC GAME PASS (All Fixed Drives .GamingRoot + XboxGames + GamingServices Registry)
    foreach ($drv in $fixedDrives) {
        $grPath = Get-XboxGamingRootPath $drv
        if ($grPath) { & $addRoot $grPath "Xbox" 7 "" }
        & $addRoot (Join-Path $drv "XboxGames") "Xbox" 7 ""
    }
    $xbReg = "HKLM:\SOFTWARE\Microsoft\GamingServices\PackageRepository\Root"
    if (Test-Path $xbReg) {
        try {
            foreach ($sub in (Get-ChildItem $xbReg -Recurse -ErrorAction SilentlyContinue)) {
                $rp = (Get-ItemProperty $sub.PSPath -ErrorAction SilentlyContinue).Root
                if ($rp) {
                    $nrp = Normalize-GameDirPath $rp
                    if ($nrp -and ($nrp -notmatch '(?i)\\WindowsApps(\\|$)') -and [System.IO.Directory]::Exists($nrp)) {
                        & $addRoot $nrp "Xbox" 7 ""
                    }
                }
            }
        } catch {}
    }

    # 4) GOG / GOG GALAXY / HEROIC GOG / OFFLINE GOG
    foreach ($gogKey in @("HKLM:\SOFTWARE\WOW6432Node\GOG.com\Games", "HKLM:\SOFTWARE\GOG.com\Games")) {
        if (Test-Path $gogKey) {
            foreach ($sub in (Get-ChildItem $gogKey -ErrorAction SilentlyContinue)) {
                try {
                    $pr = Get-ItemProperty $sub.PSPath -ErrorAction SilentlyContinue
                    $gp = if ($pr.path) { [string]$pr.path } elseif ($pr.workingDir) { [string]$pr.workingDir } elseif ($pr.exe) { [System.IO.Path]::GetDirectoryName([string]$pr.exe) } else { "" }
                    $gn = if ($pr.gameName) { [string]$pr.gameName } else { "" }
                    if ($gp) { & $addRoot $gp "GOG" 7 $gn }
                } catch {}
            }
        }
    }
    $gogCfg = Join-Path $env:ProgramData "GOG.com\Galaxy\config.json"
    if ([System.IO.File]::Exists($gogCfg)) {
        try {
            $gc = Get-Content -LiteralPath $gogCfg -Raw -Encoding UTF8 -ErrorAction SilentlyContinue | ConvertFrom-Json
            if ($gc -and $gc.libraryPath) { & $addRoot ([string]$gc.libraryPath) "GOG" 6 "" }
        } catch {}
    }
    $heroicGog = Join-Path $env:APPDATA "heroic\gog_store\installed.json"
    if ([System.IO.File]::Exists($heroicGog)) {
        try {
            $hg = Get-Content -LiteralPath $heroicGog -Raw -Encoding UTF8 -ErrorAction SilentlyContinue | ConvertFrom-Json
            if ($hg -and $hg.installed) {
                foreach ($it in $hg.installed) {
                    if ($it.install_path) { & $addRoot ([string]$it.install_path) "GOG" 7 "" }
                }
            }
        } catch {}
    }
    foreach ($drv in $fixedDrives) {
        foreach ($sub in @("GOG Games", "Program Files (x86)\GOG Galaxy\Games", "Program Files\GOG Galaxy\Games", "Games\GOG")) {
            & $addRoot (Join-Path $drv $sub) "GOG" 6 ""
        }
    }

    # 5) UBISOFT / EA / ROCKSTAR
    foreach ($ubKey in @("HKLM:\SOFTWARE\WOW6432Node\Ubisoft\Launcher\Installs", "HKLM:\SOFTWARE\Ubisoft\Launcher\Installs")) {
        if (Test-Path $ubKey) {
            foreach ($sub in (Get-ChildItem $ubKey -ErrorAction SilentlyContinue)) {
                $up = (Get-ItemProperty $sub.PSPath -ErrorAction SilentlyContinue).InstallDir
                if ($up) { & $addRoot ([string]$up) "Ubisoft" 6 "" }
            }
        }
    }
    foreach ($eaKey in @("HKLM:\SOFTWARE\EA Games", "HKLM:\SOFTWARE\WOW6432Node\EA Games")) {
        if (Test-Path $eaKey) {
            foreach ($sub in (Get-ChildItem $eaKey -ErrorAction SilentlyContinue)) {
                $ep = (Get-ItemProperty $sub.PSPath -ErrorAction SilentlyContinue).'Install Dir'
                if ($ep) { & $addRoot ([string]$ep) "EA" 6 "" }
            }
        }
    }
    foreach ($rkKey in @("HKLM:\SOFTWARE\WOW6432Node\Rockstar Games", "HKLM:\SOFTWARE\Rockstar Games")) {
        if (Test-Path $rkKey) {
            foreach ($sub in (Get-ChildItem $rkKey -ErrorAction SilentlyContinue)) {
                $rp = (Get-ItemProperty $sub.PSPath -ErrorAction SilentlyContinue).InstallFolder
                if ($rp) { & $addRoot ([string]$rp) "Rockstar" 6 "" }
            }
        }
    }

    # 6) DOWNLOADS + DODI + FITGIRL + CRACKED / CUSTOM GAME LIBRARIES (ALL FIXED DRIVES)
    foreach ($dlDir in (Get-UserDownloadsPath)) {
        & $addRoot $dlDir "Downloads" 5 ""
    }
    foreach ($drv in $fixedDrives) {
        foreach ($pair in @(
            @("Program Files (x86)\DODI-Repacks", "DODI"),
            @("Program Files\DODI-Repacks", "DODI"),
            @("DODI-Repacks", "DODI"),
            @("DODI Games", "DODI"),
            @("DODI", "DODI"),
            @("Program Files (x86)\FitGirl Repacks", "FitGirl"),
            @("Program Files\FitGirl Repacks", "FitGirl"),
            @("FitGirl Repacks", "FitGirl"),
            @("FitGirl", "FitGirl"),
            @("ElAmigos", "Repack"),
            @("Repacks", "Repack"),
            @("Games", "Custom"),
            @("Oyunlar", "Custom"),
            @("Oyun", "Custom"),
            @("PC Games", "Custom"),
            @("Crack", "Custom"),
            @("Cracked Games", "Custom"),
            @("Portable Games", "Custom"),
            @("P2P", "Custom"),
            @("Program Files\EA Games", "EA"),
            @("EA Games", "EA"),
            @("Origin Games", "EA"),
            @("Program Files (x86)\Ubisoft\Ubisoft Game Launcher\games", "Ubisoft")
        )) {
            & $addRoot (Join-Path $drv $pair[0]) $pair[1] 6 ""
        }
    }

    # 7) WINDOWS UNINSTALL REGISTRY (Catches FitGirl, DODI, ElAmigos, Codex/Rune, GOG offline in ANY folder!)
    $nonGameVendorRx = '\\(Windows|Microsoft|Common Files|Google|Adobe|NVIDIA|AMD|Intel|ASUS|MSI|Corsair|Logitech|Razer|SteelSeries|Realtek|Git|Python|Nodejs|Docker|JetBrains|VS Code|7-Zip|WinRAR|VLC|OBS|Discord|Spotify|Telegram|Mozilla|Brave|Opera|Steam|Epic Games|GOG Galaxy|Ubisoft|Electronic Arts|Riot Vanguard|Windows Media Player|WindowsInstallationAssistant)(\\|$)'
    foreach ($uKey in @(
        "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall",
        "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall",
        "HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"
    )) {
        if (!(Test-Path $uKey)) { continue }
        foreach ($sub in (Get-ChildItem $uKey -ErrorAction SilentlyContinue)) {
            try {
                $pr = Get-ItemProperty $sub.PSPath -ErrorAction SilentlyContinue
                $loc = Normalize-GameDirPath ([string]$pr.InstallLocation)
                if (!$loc -and $pr.DisplayIcon) {
                    $di = ([string]$pr.DisplayIcon).Split(',')[0].Trim().Trim('"')
                    if ((Test-RxInv $di '\.exe$') -and [System.IO.File]::Exists($di)) {
                        $loc = Normalize-GameDirPath ([System.IO.Path]::GetDirectoryName($di))
                    }
                }
                if (!$loc -or (Test-RxInv $loc $nonGameVendorRx) -or (Test-IsExcludedScanPath $loc)) { continue }
                # Require at least 2 path levels after drive (e.g. D:\MyGames\GameName, never C:\Program Files)
                $segs = ($loc.TrimEnd('\') -split '\\')
                if ($segs.Count -lt 3) { continue }
                if (![System.IO.Directory]::Exists($loc)) { continue }
                $dn = if ($pr.DisplayName) { ([string]$pr.DisplayName) -replace '(?i)\s*(version\s+[\d\.]+|\(build.*\))$', '' } else { "" }
                $src = if ((Test-RxInv $loc 'dodi') -or (Test-RxInv $dn 'dodi')) { "DODI" }
                       elseif ((Test-RxInv $loc 'fitgirl') -or (Test-RxInv $dn 'fitgirl')) { "FitGirl" }
                       elseif (Test-RxInv $loc 'gog') { "GOG" }
                       else { "Installed" }
                $rootLoc = Step-UpToGameRoot $loc
                & $addRoot $rootLoc $src 6 $dn
            } catch {}
        }
    }

    # 8) WINDOWS GAMECONFIGSTORE & DIRECTX GPU PREFS (Catches ANY launched DX12 game — cracked/portable/custom!)
    if (Test-Path "HKCU:\System\GameConfigStore\Children") {
        foreach ($sub in (Get-ChildItem "HKCU:\System\GameConfigStore\Children" -ErrorAction SilentlyContinue)) {
            try {
                $exe = (Get-ItemProperty $sub.PSPath -ErrorAction SilentlyContinue).MatchedExeFullPath
                if (!$exe -or !(Test-RxInv $exe '\.exe$') -or (Test-RxInv $exe $nonGameVendorRx) -or (Test-IsExcludedScanPath $exe)) { continue }
                if (![System.IO.File]::Exists($exe)) { continue }
                $gRoot = Step-UpToGameRoot ([System.IO.Path]::GetDirectoryName($exe))
                if ($gRoot -and !(Test-RxInv $gRoot $nonGameVendorRx)) {
                    $src = if (Test-RxInv $gRoot 'dodi') { "DODI" }
                           elseif (Test-RxInv $gRoot 'fitgirl') { "FitGirl" }
                           elseif (Test-RxInv $gRoot 'epic games') { "Epic" }
                           elseif (Test-RxInv $gRoot 'xboxgames') { "Xbox" }
                           elseif (Test-RxInv $gRoot 'gog') { "GOG" }
                           elseif (Test-RxInv $gRoot 'steamapps') { "Steam" }
                           elseif (Test-RxInv $gRoot 'downloads') { "Downloads" }
                           else { "Detected" }
                    & $addRoot $gRoot $src 6 ""
                }
            } catch {}
        }
    }
    if (Test-Path "HKCU:\Software\Microsoft\DirectX\UserGpuPreferences") {
        try {
            $gpProps = Get-ItemProperty "HKCU:\Software\Microsoft\DirectX\UserGpuPreferences" -ErrorAction SilentlyContinue
            foreach ($p in $gpProps.PSObject.Properties) {
                $exe = $p.Name
                if ((Test-RxInv $exe '^[A-Za-z]:\\.*\.exe$') -and !(Test-RxInv $exe $nonGameVendorRx) -and !(Test-IsExcludedScanPath $exe) -and [System.IO.File]::Exists($exe)) {
                    $gRoot = Step-UpToGameRoot ([System.IO.Path]::GetDirectoryName($exe))
                    if ($gRoot -and !(Test-RxInv $gRoot $nonGameVendorRx)) { & $addRoot $gRoot "Detected" 6 "" }
                }
            }
        } catch {}
    }

    # 9) DESKTOP & START MENU SHORTCUTS (.lnk — catches DODI, FitGirl, GOG, cracked installers!)
    try {
        $sh = New-Object -ComObject WScript.Shell
        $userDesk   = Normalize-GameDirPath ([Environment]::GetFolderPath("Desktop"))
        $commonDesk = Normalize-GameDirPath ([Environment]::GetFolderPath("CommonDesktopDirectory"))
        $lnkDirs = @(
            $userDesk,
            $commonDesk,
            [Environment]::GetFolderPath("Programs"),
            [Environment]::GetFolderPath("CommonPrograms")
        ) | Where-Object { $_ -and [System.IO.Directory]::Exists($_) } | Select-Object -Unique
        foreach ($ld in $lnkDirs) {
            foreach ($lnk in (Get-ChildItem -LiteralPath $ld -Recurse -Depth 2 -Filter "*.lnk" -File -ErrorAction SilentlyContinue)) {
                try {
                    if (Test-RxInv $lnk.Name '(unins|remove|kald|readme|website|url|help|manual|support)') { continue }
                    $tgt = $sh.CreateShortcut($lnk.FullName).TargetPath
                    if (!$tgt -or !(Test-RxInv $tgt '\.exe$') -or ![System.IO.File]::Exists($tgt)) { continue }
                    if ((Test-RxInv $tgt $nonGameVendorRx) -or (Test-IsExcludedScanPath $tgt)) { continue }
                    if (Test-RxInv ([System.IO.Path]::GetFileName($tgt)) '(unins|setup|redist|crash|updater)') { continue }
                    $gRoot = Step-UpToGameRoot ([System.IO.Path]::GetDirectoryName($tgt))
                    if (!$gRoot -or ($gRoot -eq $userDesk) -or ($gRoot -eq $commonDesk)) { continue }
                    if (!(Test-RxInv $gRoot $nonGameVendorRx)) {
                        $src = if (Test-RxInv $gRoot 'dodi') { "DODI" }
                               elseif (Test-RxInv $gRoot 'fitgirl') { "FitGirl" }
                               elseif (Test-RxInv $gRoot 'epic games') { "Epic" }
                               elseif (Test-RxInv $gRoot 'xboxgames') { "Xbox" }
                               elseif (Test-RxInv $gRoot 'gog') { "GOG" }
                               elseif (Test-RxInv $gRoot 'downloads') { "Downloads" }
                               else { "Shortcut" }
                        & $addRoot $gRoot $src 6 ""
                    }
                } catch {}
            }
        }
    } catch {}

    return [pscustomobject]@{ Roots = $entries; Meta = $metaByPath }
}

function Get-KnownGameLibraryRoots() {
    $ctx = Get-GameDiscoveryContext
    $roots = [System.Collections.Generic.List[string]]::new()
    foreach ($e in $ctx.Roots) { $roots.Add($e.Path) }
    return $roots
}

function Find-OfficialFsr402InSteamAndUserDirs() {
    $ctx = Get-GameDiscoveryContext
    foreach ($e in $ctx.Roots) {
        $hits = Find-FsrDllsSafe $e.Path $e.Depth '(?i)^(amd_fidelityfx_framegeneration_dx12(\.dll\.old|_orig\.dll|\.dll)|fsr402_core\.dll)$' $true
        foreach ($h in $hits) {
            if (Test-OfficialFsr402Dll $h) { return $h }
        }
    }
    return Find-OfficialFsr402InUserDownloads
}

function Test-HasRealGameExeInDir([string]$Dir) {
    if (!$Dir -or ![System.IO.Directory]::Exists($Dir)) { return $false }
    try {
        foreach ($f in [System.IO.Directory]::EnumerateFiles($Dir, "*.exe", [System.IO.SearchOption]::TopDirectoryOnly)) {
            $fn = [System.IO.Path]::GetFileName($f)
            if (!(Test-RxInv $fn '(unins|setup|prereq|redist|vcredist|dxsetup|crashreport|crashpad|updater|7z|rar|installer)')) {
                return $true
            }
        }
    } catch {}
    return $false
}

function Test-HasRealGameExeNear([string]$DllDir) {
    $probe = $DllDir
    for ($i = 0; $i -lt 4 -and $probe; $i++) {
        if ($probe -match '^[A-Za-z]:\\?$') { break }
        $leaf = [System.IO.Path]::GetFileName($probe)
        if ($i -gt 0 -and (Test-RxInv $leaf $script:LibStopPattern)) { break }
        if (Test-HasRealGameExeInDir $probe) { return $true }
        $probe = [System.IO.Path]::GetDirectoryName($probe)
    }
    return $false
}

function Get-InstalledFsrGames() {
    $rawFound = [System.Collections.Generic.List[object]]::new()
    $seenDirs = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    $ctx = Get-GameDiscoveryContext
    $normScriptDir = Normalize-GameDirPath $ScriptDir
    $normCacheDir  = Normalize-GameDirPath $LocalCache
    $userDesk      = Normalize-GameDirPath ([Environment]::GetFolderPath("Desktop"))
    $commonDesk    = Normalize-GameDirPath ([Environment]::GetFolderPath("CommonDesktopDirectory"))

    foreach ($r in $ctx.Roots) {
        $hits = Find-FsrDllsSafe $r.Path $r.Depth '^amd_fidelityfx_(framegeneration_|loader_)?dx12\.dll$' $true
        foreach ($h in $hits) {
            $dir = Normalize-GameDirPath ([System.IO.Path]::GetDirectoryName($h))
            if (!$dir -or !$seenDirs.Add($dir)) { continue }
            if (Test-IsExcludedScanPath $dir) { continue }
            if (($dir -eq $userDesk) -or ($dir -eq $commonDesk)) { continue }
            if ($normScriptDir -and ($dir -eq $normScriptDir -or $dir.StartsWith("$normScriptDir\", [System.StringComparison]::OrdinalIgnoreCase))) { continue }
            if ($normCacheDir -and ($dir -eq $normCacheDir -or $dir.StartsWith("$normCacheDir\", [System.StringComparison]::OrdinalIgnoreCase))) { continue }
            $hasLocalExe = Test-HasRealGameExeInDir $dir
            # Never list NoExcuse's own extracted release/repo folders (only skip if NO real game .exe sits alongside)!
            if (!$hasLocalExe -and (
                [System.IO.File]::Exists((Join-Path $dir "install_game.ps1")) -or
                [System.IO.File]::Exists((Join-Path $dir "setup_shaders.ps1")) -or
                [System.IO.File]::Exists((Join-Path $dir "setup_shaders.bat")) -or
                [System.IO.File]::Exists((Join-Path $dir "build.ps1")))) { continue }
            if (!$hasLocalExe -and !(Test-HasRealGameExeNear $dir)) { continue }

            # Resolve cleanest game display name & source tag
            $gameName = ""
            $gameSrc  = $r.Source
            $bestMatchLen = 0
            foreach ($mk in $ctx.Meta.Keys) {
                if (($dir -eq $mk) -or $dir.StartsWith("$mk\", [System.StringComparison]::OrdinalIgnoreCase)) {
                    $m = $ctx.Meta[$mk]
                    if ($mk.Length -gt $bestMatchLen) {
                        $bestMatchLen = $mk.Length
                        if ($m.Name) { $gameName = $m.Name }
                        if ($m.Source) { $gameSrc = $m.Source }
                    }
                }
            }
            if (!$gameName -and ($gameSrc -eq "Xbox" -or (Test-RxInv $dir '\\Content(\\|$)'))) {
                $xbName = Get-XboxDisplayNameFromContent $dir
                if ($xbName) { $gameName = $xbName; $gameSrc = "Xbox" }
            }
            if (!$gameName) {
                $cleanRoot = Step-UpToGameRoot $dir
                $gameName = [System.IO.Path]::GetFileName($cleanRoot)
                if (!$gameName) { $gameName = [System.IO.Path]::GetFileName($dir) }
            }
            # Refine source tag from path if still generic
            if ($gameSrc -in @("Detected", "Shortcut", "Installed", "Custom")) {
                if (Test-RxInv $dir 'dodi') { $gameSrc = "DODI" }
                elseif (Test-RxInv $dir 'fitgirl') { $gameSrc = "FitGirl" }
                elseif (Test-RxInv $dir 'epic games') { $gameSrc = "Epic" }
                elseif (Test-RxInv $dir 'xboxgames') { $gameSrc = "Xbox" }
                elseif (Test-RxInv $dir 'gog') { $gameSrc = "GOG" }
                elseif (Test-RxInv $dir 'steamapps') { $gameSrc = "Steam" }
                elseif (Test-RxInv $dir 'downloads') { $gameSrc = "Downloads" }
            }

            $isInstalled = (Test-IsOurWrapper (Join-Path $dir "amd_fidelityfx_framegeneration_dx12.dll")) -or
                           (Test-IsOurWrapper (Join-Path $dir "amd_fidelityfx_dx12.dll")) -or
                           (Test-IsOurWrapper (Join-Path $dir "version.dll")) -or
                           (Test-IsOurWrapper (Join-Path $dir "dxgi.dll")) -or
                           (Test-IsOurWrapper (Join-Path $dir "d3d12.dll"))
            $rawFound.Add([pscustomobject]@{ Name = $gameName; Source = $gameSrc; Dir = $dir; Installed = $isInstalled; HasLocalExe = $hasLocalExe })
        }
    }
    # Drop nested staging/plugin subfolders (e.g. bin64\OptiScaler) when parent folder already matched with a real game EXE
    $found = [System.Collections.Generic.List[object]]::new()
    foreach ($item in $rawFound) {
        if (!$item.HasLocalExe) {
            $par = Normalize-GameDirPath ([System.IO.Path]::GetDirectoryName($item.Dir))
            if ($par -and $seenDirs.Contains($par)) { continue }
        }
        $found.Add([pscustomobject]@{ Name = $item.Name; Source = $item.Source; Dir = $item.Dir; Installed = $item.Installed })
    }
    return @($found | Sort-Object -Property @{ Expression = { $_.Installed }; Descending = $true }, @{ Expression = { $_.Name }; Ascending = $true })
}

function Prompt-OfficialFsr402Dll() {
    Write-Host ""
    Write-Host "[INFO] Official AMD FSR 4.0.2 (~28.3 MB) DLL was not found during auto-scan." -ForegroundColor Yellow
    Write-Host "  (Installed games may only ship FSR 4.0.1 / 3.1.x; official 4.0.2 is required.)" -ForegroundColor Yellow
    Write-Host "  Source: $AmdSdkUrl" -ForegroundColor Cyan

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

        $resolved = $picked
        if ($picked -match "(?i)\.zip$") {
            $ext = Expand-OfficialFsr402FromZip $picked
            if ($ext) { return $ext }
            $errZip = "Could not find official AMD FSR 4.0.2 (~28.3 MB) 'amd_fidelityfx_framegeneration_dx12.dll' inside:`r`n$picked`r`n`r`n(Make sure you did NOT download GitHub 'Source code' without binaries.)`r`nTry selecting another file?"
            $rZip = Show-TopMessageBox $errZip "Invalid ZIP Archive" "RetryCancel" "Error"
            if ($rZip -eq "Cancel") { return "" }
            continue
        }
        if (Test-OfficialFsr402Dll $resolved) { return $resolved }

        $szMB = if (Test-Path $resolved -PathType Leaf) { [math]::Round((Get-Item $resolved).Length / 1MB, 2) } else { 0 }
        $verTxt = try { ([System.Diagnostics.FileVersionInfo]::GetVersionInfo($resolved)).FileVersion } catch { "unknown" }
        $why = if (Test-IsOurWrapper $resolved) {
            "You selected this project's own ~$szMB MB proxy DLL!"
        } else {
            "Selected file version is '$verTxt' ($szMB MB) — NOT official AMD FSR 4.0.2 (~28.3 MB, 4.0.2.x)!"
        }
        $errMsg = "$why`r`n`r`nFile: $resolved`r`nRequired: Official AMD FSR 4.0.2 (~28.3 MB) 'amd_fidelityfx_framegeneration_dx12.dll' or FidelityFX-SDK-2.4.0.zip`r`n`r`nTry again?"
        $rErr = Show-TopMessageBox $errMsg "Wrong DLL Selected" "RetryCancel" "Error"
        if ($rErr -eq "Cancel") { return "" }
    }
}

# Helper: locate actual FSR DLL directory (pruned search up to depth 7, skipping backup/tools/redmod, or 2 parent levels if a launcher EXE was picked)
function Find-TargetDir([string]$Root) {
    $patterns = @("amd_fidelityfx_framegeneration_dx12.dll", "amd_fidelityfx_dx12.dll", "amd_fidelityfx_loader_dx12.dll", "ffx_fsr3_x64.dll")
    foreach ($p in $patterns) {
        if ([System.IO.File]::Exists((Join-Path $Root $p))) { return $Root }
    }
    $rx = '^(amd_fidelityfx_(framegeneration_|loader_)?dx12\.dll|ffx_fsr3_x64\.dll)$'
    $hits = @(Find-FsrDllsSafe $Root 7 $rx $true)
    if ($hits.Count -gt 0) { return ([System.IO.Path]::GetDirectoryName([string]$hits[0])) }
    # If user picked an EXE inside e.g. Binaries\Win64 or bin\, walk up 1-2 levels to find sibling FSR DLLs
    $probe = $Root
    for ($up = 0; $up -lt 2; $up++) {
        $probe = [System.IO.Path]::GetDirectoryName($probe)
        if (!$probe -or $probe.Length -le 4) { break }
        $upHits = @(Find-FsrDllsSafe $probe 7 $rx $true)
        if ($upHits.Count -gt 0) { return ([System.IO.Path]::GetDirectoryName([string]$upHits[0])) }
    }
    return $Root
}

function Test-DirWritable([string]$Dir) {
    try {
        $p = Join-Path $Dir (".noexcuse_wtest_" + [guid]::NewGuid().ToString("N").Substring(0, 6))
        [System.IO.File]::WriteAllText($p, "ok")
        Remove-Item $p -Force -ErrorAction SilentlyContinue
        return $true
    } catch {
        return $false
    }
}

# =====================================================================
# ADIM 1/2: Global FSR 4.0.2 & Shader Onbellegi (Gerekiyorsa ilk asamada!)
# =====================================================================
$ShaderPackVer = "v1.5.5.2"
$CompatShaderPackVers = @("v1.5.5.2")
if (!$Uninstall) {
    if ($PreGameDir) { $PreTargetDir = Find-TargetDir $PreGameDir }

    # Detect RDNA 4 (RX 9000) GPU — RDNA 4 runs native FP8 MLFG (MFG-only, zero shader packs needed!)
    $isRdna4 = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | Where-Object {
        ($_.Name -match "RX 90\d\d") -or ($_.PNPDeviceID -match "VEN_1002&DEV_75[5-9][0-9A-Fa-f]")
    }).Count -gt 0

    $coreCache    = Join-Path $LocalCache "fsr402_core.dll"
    $r3Cache      = Join-Path $LocalCache "rdna3_island.bin"
    $r2Cache      = Join-Path $LocalCache "rdna2_shaders.bin"
    $r2Int8Cache  = Join-Path $LocalCache "rdna2_int8_shaders.bin"
    $r2Int8SCache = Join-Path $LocalCache "rdna2_int8_static_shaders.bin"
    $verCache     = Join-Path $LocalCache "shader_pack_ver.txt"

    $hasCore   = Test-OfficialFsr402Dll $coreCache
    $packFresh = $isRdna4 -or ((Test-Path $verCache) -and ($CompatShaderPackVers -contains (Get-Content $verCache -Raw -ErrorAction SilentlyContinue).Trim()))
    $hasPacks  = $isRdna4 -or ((Test-Path $r3Cache) -and (Test-Path $r2Cache) -and (Test-Path $r2Int8Cache) -and (Test-Path $r2Int8SCache) -and $packFresh)

    Write-Host "[1/2] Checking global FSR 4.0.2 core & shader cache..." -ForegroundColor Cyan
    if ($isRdna4) {
        Write-Host "[DETECTED] RDNA 4 (RX 9000) GPU -> Native FP8 MLFG + MFG-Only mode (no shader compilation needed!)" -ForegroundColor Green
    }

    if (!$hasCore -or !$hasPacks) {
        if (!$Fsr402Dll) {
            $searchCands = [System.Collections.Generic.List[string]]::new()
            $searchCands.Add($coreCache)
            if ($PreTargetDir) {
                $searchCands.Add((Join-Path $PreTargetDir "amd_fidelityfx_framegeneration_dx12.dll.old"))
                $searchCands.Add((Join-Path $PreTargetDir "amd_fidelityfx_framegeneration_dx12_orig.dll"))
                $searchCands.Add((Join-Path $PreTargetDir "amd_fidelityfx_framegeneration_dx12.dll"))
            }
            if ($PreGameDir) {
                $searchCands.Add((Join-Path $PreGameDir "amd_fidelityfx_framegeneration_dx12.dll.old"))
                $searchCands.Add((Join-Path $PreGameDir "amd_fidelityfx_framegeneration_dx12_orig.dll"))
            }
            $searchCands.Add((Join-Path $ScriptDir "amd_fidelityfx_framegeneration_dx12.dll.old"))
            $searchCands.Add((Join-Path $ScriptDir "fsr402_core.dll"))
            if (Test-Path $LocalCache) {
                $cachedOld = Get-ChildItem $LocalCache -Filter "amd_ffx_fg_402_*.dll" -ErrorAction SilentlyContinue | Select-Object -First 1
                if ($cachedOld) { $searchCands.Add($cachedOld.FullName) }
            }
            foreach ($cand in $searchCands) {
                if (Test-OfficialFsr402Dll $cand) { $Fsr402Dll = $cand; break }
            }
        }
        if (!$Fsr402Dll) {
            Write-Host "Scanning game libraries for official AMD FSR 4.0.2 (~28.3 MB) DLL (Steam, Epic, GOG, XboxGames, Downloads)..." -ForegroundColor Cyan
            $Fsr402Dll = Find-OfficialFsr402InSteamAndUserDirs
        }
        if (!$Fsr402Dll) {
            $Fsr402Dll = Prompt-OfficialFsr402Dll
            if (!$Fsr402Dll -and $NoGui -and [Environment]::UserInteractive) {
                $Fsr402Dll = Read-Host "Enter path to official AMD FSR 4.0.2 (~28.3 MB) DLL or FidelityFX-SDK .zip (leave empty to cancel)"
                $Fsr402Dll = $Fsr402Dll.Trim('"').Trim()
            }
        }
        if ($Fsr402Dll -and ($Fsr402Dll -match "(?i)\.zip$") -and (Test-Path $Fsr402Dll -PathType Leaf)) {
            $Fsr402Dll = Expand-OfficialFsr402FromZip $Fsr402Dll
        }
        if (!$Fsr402Dll -or !(Test-Path $Fsr402Dll -PathType Leaf)) {
            Write-Host "[CANCELLED] Official AMD FSR 4.0.2 (~28.3 MB) DLL was not selected or found." -ForegroundColor Red
            exit 1
        }
        if (!(Test-OfficialFsr402Dll $Fsr402Dll)) {
            $szMB = [math]::Round((Get-Item $Fsr402Dll).Length / 1MB, 2)
            Write-Host "[ERROR] Selected file is NOT official AMD FSR 4.0.2 (~28.3 MB)! ($Fsr402Dll — $szMB MB)" -ForegroundColor Red
            Write-Host "  Please select the official ~28.3 MB AMD FSR 4.0.2 (4.0.2.4555) DLL, NOT the ~2.6 MB proxy DLL." -ForegroundColor Yellow
            exit 1
        }
        if ($hasPacks -and !$hasCore) {
            New-Item -ItemType Directory -Path $LocalCache -Force | Out-Null
            Copy-Item $Fsr402Dll $coreCache -Force
            if ($isRdna4) {
                Write-Host "[RDNA 4] Skipped shader pack build; cached fsr402_core.dll!" -ForegroundColor Green
            } else {
                Write-Host "[UPDATED] Reused existing $ShaderPackVer shader packs; cached fsr402_core.dll!" -ForegroundColor Green
            }
        } else {
            $setupScript = Join-Path $ScriptDir "setup_shaders.ps1"
            if (!(Test-Path $setupScript)) { $setupScript = Join-Path $ScriptDir "..\scripts\setup_shaders.ps1" }
            if ($hasCore -and !$packFresh) {
                Write-Host "[UPDATE] Automatically refreshing RDNA 2/3 shader packs to $ShaderPackVer (~20 s)..." -ForegroundColor Cyan
            } else {
                Write-Host "Building global FSR 4.0.2 core & shader cache (setup_shaders.ps1)..." -ForegroundColor Cyan
            }
            & $setupScript -OrigDll $Fsr402Dll -OutDir $LocalCache -NoGui:$NoGui
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        }
    }
    Write-Host "[OK] Global FSR 4.0.2 core & shader cache ready: $LocalCache" -ForegroundColor Green
}

# =====================================================================
# STEP 2/2: Select Game & Install / Uninstall
# =====================================================================
if ($PreGameDir) {
    $GameDir = $PreGameDir
} else {
    Write-Host ""
    if ($Uninstall) {
        Write-Host "[UNINSTALL] Select a game to remove NoExcuse from:" -ForegroundColor Yellow
        $detectedGames = @(Get-InstalledFsrGames | Where-Object { $_.Installed })
    } else {
        Write-Host "[2/2] Select a game to install NoExcuse into:" -ForegroundColor Cyan
        $detectedGames = @(Get-InstalledFsrGames)
    }
    if ($detectedGames.Count -gt 0 -and [Environment]::UserInteractive -and !$NoGui) {
        Write-Host ""
        for ($gi = 0; $gi -lt $detectedGames.Count; $gi++) {
            $g = $detectedGames[$gi]
            $tag = if ($g.Installed) { if ($Uninstall) { "[INSTALLED]" } else { "[INSTALLED - UPDATE]" } } else { "[READY]" }
            $srcTag = if ($g.Source) { " [$($g.Source)]" } else { "" }
            Write-Host ("  [{0}] {1}{2}  {3}" -f ($gi + 1), $g.Name, $srcTag, $tag) -ForegroundColor White
            Write-Host ("      {0}" -f $g.Dir) -ForegroundColor DarkGray
        }
        Write-Host "  [E] Browse for another game (Select the game's .EXE file)" -ForegroundColor Cyan
        Write-Host "  [K] Paste a game folder path manually" -ForegroundColor Gray
        if (!$Uninstall) {
            Write-Host "  [U] Uninstall NoExcuse from a game" -ForegroundColor Yellow
        }
        $choice = (Read-Host "`nEnter choice (e.g. 1 or E)").Trim()
        if ($choice -match '^\d+$') {
            $idx = [int]$choice - 1
            if ($idx -ge 0 -and $idx -lt $detectedGames.Count) {
                $GameDir = $detectedGames[$idx].Dir
            }
        } elseif (!$Uninstall -and ($choice -match '^(?i)u$')) {
            $Uninstall = $true
            $instList = @($detectedGames | Where-Object { $_.Installed })
            if ($instList.Count -gt 0) {
                Write-Host ""
                for ($ui = 0; $ui -lt $instList.Count; $ui++) {
                    Write-Host ("  [{0}] {1} ({2})" -f ($ui + 1), $instList[$ui].Name, $instList[$ui].Dir) -ForegroundColor Yellow
                }
                Write-Host "  [E] Browse for another game (.EXE / folder)" -ForegroundColor Cyan
                $uChoice = (Read-Host "Enter number to uninstall (1-$($instList.Count)) or E").Trim()
                if ($uChoice -match '^\d+$') {
                    $uidx = [int]$uChoice - 1
                    if ($uidx -ge 0 -and $uidx -lt $instList.Count) { $GameDir = $instList[$uidx].Dir }
                } else {
                    $GameDir = Show-GameExeOrFolderPicker
                }
            } else {
                $GameDir = Show-GameExeOrFolderPicker
            }
        } elseif ($choice -match '^(?i)k$') {
            $GameDir = Read-Host "Paste the game folder path"
        } else {
            $GameDir = Show-GameExeOrFolderPicker
        }
    } else {
        $GameDir = Show-GameExeOrFolderPicker
        if (!$GameDir -and $NoGui -and [Environment]::UserInteractive) {
            $GameDir = Read-Host "Paste the game folder path (or drag & drop the folder onto install_game.bat)"
        }
    }
}
$GameDir = $GameDir.Trim('"').Trim()
if ($GameDir -and (Test-Path -LiteralPath $GameDir -PathType Leaf)) {
    $GameDir = Split-Path $GameDir -Parent
}
if (!$GameDir -or !(Test-Path -LiteralPath $GameDir -PathType Container)) {
    Write-Host "[CANCELLED] No valid game folder selected: $GameDir" -ForegroundColor Red
    exit 1
}
$GameDir = (Resolve-Path -LiteralPath $GameDir).Path

$TargetDir = Find-TargetDir $GameDir
if ($TargetDir -ne $GameDir) {
    Write-Host "[DETECTED] Found FSR DLL in subfolder: $TargetDir" -ForegroundColor Cyan
}

# Self-elevate via UAC automatically if target game folder (e.g. C:\Program Files (x86)\...) requires Admin rights!
if (!(Test-DirWritable $TargetDir)) {
    Write-Host "[PERMISSION] '$TargetDir' requires Administrator rights — requesting Windows UAC elevation..." -ForegroundColor Yellow
    $safeTarget = $TargetDir.TrimEnd('\')
    $elevArgs = @("-NoProfile", "-STA", "-ExecutionPolicy", "Bypass", "-File", "`"$PSCommandPath`"", "-GameDir", "`"$safeTarget`"")
    if ($Fsr402Dll) { $elevArgs += @("-Fsr402Dll", "`"$($Fsr402Dll.TrimEnd('\'))`"") }
    if ($Uninstall) { $elevArgs += "-Uninstall" }
    if ($NoGui) { $elevArgs += "-NoGui" }
    try {
        $p = Start-Process powershell -Verb RunAs -ArgumentList $elevArgs -Wait -PassThru
        exit $p.ExitCode
    } catch {
        Write-Host "[ERROR] Administrator permission denied or cancelled." -ForegroundColor Red
        exit 1
    }
}

function Move-FileSafe([string]$Src, [string]$Dst) {
    if ([System.IO.File]::Exists($Dst)) { [System.IO.File]::Delete($Dst) }
    [System.IO.File]::Move($Src, $Dst)
}

function Copy-FileSafe([string]$Src, [string]$Dst) {
    [System.IO.File]::Copy($Src, $Dst, $true)
}

function Remove-FileSafe([string]$Path) {
    if ([System.IO.File]::Exists($Path)) { [System.IO.File]::Delete($Path) }
}

function Get-PeImportedDllNames([string]$PePath) {
    $names = [System.Collections.Generic.HashSet[string]]::new([System.StringComparer]::OrdinalIgnoreCase)
    if (!$PePath -or ![System.IO.File]::Exists($PePath)) { return $names }
    try {
        $fs = [System.IO.File]::Open($PePath, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
        try {
            $br = New-Object System.IO.BinaryReader($fs)
            if ($fs.Length -lt 256) { return $names }
            if ($br.ReadUInt16() -ne 0x5A4D) { return $names } # MZ
            $fs.Position = 0x3C
            $peOff = $br.ReadInt32()
            if ($peOff -lt 0 -or $peOff + 264 -gt $fs.Length) { return $names }
            $fs.Position = $peOff
            if ($br.ReadUInt32() -ne 0x00004550) { return $names } # PE\0\0
            $null = $br.ReadUInt16() # Machine
            $numSec = $br.ReadUInt16()
            $fs.Position += 12
            $optSize = $br.ReadUInt16()
            $null = $br.ReadUInt16() # Characteristics
            $optStart = $fs.Position
            $magic = $br.ReadUInt16()
            if ($magic -ne 0x20B) { return $names } # PE32+ (x64)
            $fs.Position = $optStart + 112 + (1 * 8) # DataDirectory[1] = IMPORT
            $impRva = $br.ReadUInt32(); $impSz = $br.ReadUInt32()
            $fs.Position = $optStart + 112 + (13 * 8) # DataDirectory[13] = DELAY_IMPORT
            $dlyRva = $br.ReadUInt32(); $dlySz = $br.ReadUInt32()

            $secStart = $optStart + $optSize
            $secs = New-Object System.Collections.Generic.List[object]
            for ($i = 0; $i -lt $numSec; $i++) {
                $fs.Position = $secStart + ($i * 40) + 8
                $vSize = $br.ReadUInt32()
                $vAddr = $br.ReadUInt32()
                $rSize = $br.ReadUInt32()
                $rPtr  = $br.ReadUInt32()
                $secs.Add([pscustomobject]@{ VA = $vAddr; VS = [Math]::Max($vSize, $rSize); Raw = $rPtr; RS = $rSize })
            }
            $rvaToOff = {
                param([uint32]$rva)
                foreach ($s in $secs) {
                    if ($rva -ge $s.VA -and $rva -lt ($s.VA + $s.VS)) {
                        $off = [int64]$s.Raw + ([int64]$rva - [int64]$s.VA)
                        if ($off -ge 0 -and $off -lt $fs.Length) { return $off }
                    }
                }
                return -1
            }
            $readCString = {
                param([int64]$off)
                if ($off -lt 0 -or $off -ge $fs.Length) { return "" }
                $fs.Position = $off
                $sb = New-Object System.Text.StringBuilder
                for ($k = 0; $k -lt 260 -and $fs.Position -lt $fs.Length; $k++) {
                    $b = $br.ReadByte()
                    if ($b -eq 0) { break }
                    [void]$sb.Append([char]$b)
                }
                return $sb.ToString()
            }

            if ($impRva -gt 0 -and $impSz -ge 20) {
                $off = & $rvaToOff $impRva
                for ($idx = 0; $off -ge 0 -and $idx -lt 512; $idx++) {
                    $dOff = $off + ($idx * 20)
                    if ($dOff + 20 -gt $fs.Length) { break }
                    $fs.Position = $dOff + 12
                    $nameRva = $br.ReadUInt32()
                    if ($nameRva -eq 0) { break }
                    $dllName = & $readCString (& $rvaToOff $nameRva)
                    if ($dllName) { [void]$names.Add($dllName.ToLowerInvariant()) }
                }
            }
            if ($dlyRva -gt 0 -and $dlySz -ge 32) {
                $off = & $rvaToOff $dlyRva
                for ($idx = 0; $off -ge 0 -and $idx -lt 256; $idx++) {
                    $dOff = $off + ($idx * 32)
                    if ($dOff + 32 -gt $fs.Length) { break }
                    $fs.Position = $dOff
                    $attrs = $br.ReadUInt32()
                    $nameRva = $br.ReadUInt32()
                    if ($nameRva -eq 0) { break }
                    if (($attrs -band 1) -ne 0) {
                        $dllName = & $readCString (& $rvaToOff $nameRva)
                        if ($dllName) { [void]$names.Add($dllName.ToLowerInvariant()) }
                    }
                }
            }
        } finally {
            $fs.Dispose()
        }
    } catch {}
    return $names
}

function Find-GameMainExe([string]$Dir) {
    $exes = Get-ChildItem -LiteralPath $Dir -Filter "*.exe" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notmatch "(?i)(crashreport|unins|setup|prereq|redist|launcher|updater|eac|battleye|helper|cef)" } |
        Sort-Object Length -Descending
    if ($exes -and $exes.Count -gt 0) { return $exes[0].FullName }
    $anyExe = Get-ChildItem -LiteralPath $Dir -Filter "*.exe" -File -ErrorAction SilentlyContinue | Sort-Object Length -Descending | Select-Object -First 1
    if ($anyExe) { return $anyExe.FullName }
    return ""
}

if ($Uninstall) {
    Write-Host "Uninstalling from: $TargetDir" -ForegroundColor Yellow
    foreach ($name in @("version.dll", "dxgi.dll", "d3d12.dll", "amd_fidelityfx_framegeneration_dx12.dll", "amd_fidelityfx_dx12.dll")) {
        $cur = Join-Path $TargetDir $name
        $bak = "$cur.old"
        $orig = Join-Path $TargetDir ($name -replace '\.dll$', '_orig.dll')
        if ([System.IO.File]::Exists($cur) -and ((Test-IsOurWrapper $cur) -or [System.IO.File]::Exists($orig))) {
            if ([System.IO.File]::Exists($orig)) {
                Move-FileSafe $orig $cur
                Write-Host "  [RESTORED] $name <- $([IO.Path]::GetFileName($orig))" -ForegroundColor Green
            } elseif ([System.IO.File]::Exists($bak)) {
                Move-FileSafe $bak $cur
                Write-Host "  [RESTORED] $name <- $name.old" -ForegroundColor Green
            } else {
                Remove-FileSafe $cur
                Write-Host "  [REMOVED] $name (NoExcuse proxy)" -ForegroundColor Green
            }
        } elseif ($name -like "amd_fidelityfx*") {
            if ([System.IO.File]::Exists($bak)) {
                Move-FileSafe $bak $cur
                Write-Host "  [RESTORED] $name <- $name.old" -ForegroundColor Green
            } elseif ([System.IO.File]::Exists($orig)) {
                Move-FileSafe $orig $cur
                Write-Host "  [RESTORED] $name <- $([IO.Path]::GetFileName($orig))" -ForegroundColor Green
            }
        }
    }
    foreach ($oldBin in @("rdna2_shaders.bin", "rdna2_int8_shaders.bin", "rdna2_int8_static_shaders.bin", "rdna3_island.bin")) {
        $bp = Join-Path $TargetDir $oldBin
        if ([System.IO.File]::Exists($bp)) {
            Remove-FileSafe $bp
            Write-Host "  [REMOVED] $oldBin (stale local shader pack)" -ForegroundColor Gray
        }
    }
    Write-Host "Uninstall complete!" -ForegroundColor Green
    exit 0
}

# If an older install left local .bin packs inside the game folder, refresh them so the game uses $ShaderPackVer!
foreach ($oldBin in @("rdna2_shaders.bin", "rdna2_int8_shaders.bin", "rdna2_int8_static_shaders.bin", "rdna3_island.bin")) {
    $localBin = Join-Path $TargetDir $oldBin
    $cacheBin = Join-Path $LocalCache $oldBin
    if ([System.IO.File]::Exists($localBin) -and [System.IO.File]::Exists($cacheBin)) {
        Copy-FileSafe $cacheBin $localBin
        Write-Host "  [UPDATED] Upgraded in-folder $oldBin -> $ShaderPackVer" -ForegroundColor Green
    }
}

$fgDll     = Join-Path $TargetDir "amd_fidelityfx_framegeneration_dx12.dll"
$monoDll   = Join-Path $TargetDir "amd_fidelityfx_dx12.dll"
$loaderDll = Join-Path $TargetDir "amd_fidelityfx_loader_dx12.dll"
$legacyDll = Join-Path $TargetDir "ffx_fsr3_x64.dll"

$installedTarget = ""
if ([System.IO.File]::Exists($fgDll) -and !((Test-IsOurWrapper $fgDll) -and [System.IO.File]::Exists($monoDll) -and ![System.IO.File]::Exists("$fgDll.old"))) {
    $isUpgrade = Test-IsOurWrapper $fgDll
    $fvi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($fgDll)
    if ($isUpgrade) {
        Write-Host "[UPDATE: MODULAR FG DLL] Existing NoExcuse proxy found -> clean in-place update (.dll.old & .ini preserved!)" -ForegroundColor Cyan
    } else {
        Write-Host "[MODE 1: MODULAR FG DLL] Found: amd_fidelityfx_framegeneration_dx12.dll (Version: $($fvi.FileVersion))" -ForegroundColor Cyan
        $bak = "$fgDll.old"
        if (![System.IO.File]::Exists($bak)) {
            Move-FileSafe $fgDll $bak
            Write-Host "  Backed up: amd_fidelityfx_framegeneration_dx12.dll -> .dll.old" -ForegroundColor Gray
        }
    }
    Copy-FileSafe $ProxyDll $fgDll
    $installedTarget = $fgDll
    if (!$isUpgrade -and $fvi.FileVersion -notlike "4.0.2.*") {
        Write-Host "  Note: Game shipped FSR $($fvi.FileVersion) -> Automatically upgrading to global fsr402_core.dll!" -ForegroundColor Green
    }
} elseif ([System.IO.File]::Exists($monoDll)) {
    # Auto-migrate legacy monolithic installs back to untouched AMD-signed amd_fidelityfx_dx12.dll!
    if (Test-IsOurWrapper $monoDll) {
        $monoBak  = "$monoDll.old"
        $monoOrig = Join-Path $TargetDir "amd_fidelityfx_dx12_orig.dll"
        if ([System.IO.File]::Exists($monoBak)) {
            Move-FileSafe $monoBak $monoDll
            Write-Host "[MIGRATE] Restored genuine AMD-signed amd_fidelityfx_dx12.dll from .dll.old for Zero-Touch Adrenalin FSR 4 support!" -ForegroundColor Green
        } elseif ([System.IO.File]::Exists($monoOrig)) {
            Move-FileSafe $monoOrig $monoDll
            Write-Host "[MIGRATE] Restored genuine AMD-signed amd_fidelityfx_dx12.dll from _orig.dll for Zero-Touch Adrenalin FSR 4 support!" -ForegroundColor Green
        }
    }

    $fvi = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($monoDll)
    Write-Host "[MODE 2: ZERO-TOUCH MONOLITHIC] Found: amd_fidelityfx_dx12.dll (Version: $($fvi.FileVersion))" -ForegroundColor Cyan

    # Priority order: version.dll -> dxgi.dll -> d3d12.dll (leaves amd_fidelityfx_dx12.dll 100% UNTOUCHED!)
    $ztCandidates = @("version.dll", "dxgi.dll", "d3d12.dll")
    $existingZt = ""
    foreach ($c in $ztCandidates) {
        $cp = Join-Path $TargetDir $c
        if ([System.IO.File]::Exists($cp) -and (Test-IsOurWrapper $cp)) { $existingZt = $c; break }
    }

    $chosenZt = ""
    $needChain = $false
    if ($existingZt) {
        $chosenZt = $existingZt
        Write-Host "  [UPDATE] Existing Zero-Touch proxy ($chosenZt) found -> clean in-place update (.ini preserved!)" -ForegroundColor Cyan
    } elseif (!(Test-IsOurWrapper $monoDll)) {
        $mainExe = Find-GameMainExe $TargetDir
        $imports = Get-PeImportedDllNames $mainExe
        if ($mainExe) {
            Write-Host "  Scanned PE imports of $([IO.Path]::GetFileName($mainExe)) ($($imports.Count) DLLs)" -ForegroundColor Gray
        }
        # Pass 1: First imported candidate with NO conflicting third-party DLL in folder
        foreach ($c in $ztCandidates) {
            $cp = Join-Path $TargetDir $c
            if (($imports -contains $c) -and ![System.IO.File]::Exists($cp)) {
                $chosenZt = $c
                break
            }
        }
        # Pass 2: All imported candidates have third-party DLLs -> chain-load first imported one via *_orig.dll
        if (!$chosenZt) {
            foreach ($c in $ztCandidates) {
                if ($imports -contains $c) {
                    $chosenZt = $c
                    $needChain = $true
                    break
                }
            }
        }
    }

    if ($chosenZt) {
        $ztDst = Join-Path $TargetDir $chosenZt
        if ($needChain -and [System.IO.File]::Exists($ztDst) -and !(Test-IsOurWrapper $ztDst)) {
            $chainDst = Join-Path $TargetDir ($chosenZt -replace '\.dll$', '_orig.dll')
            if (![System.IO.File]::Exists($chainDst)) {
                Move-FileSafe $ztDst $chainDst
                Write-Host "  [CHAIN-LOAD] Preserved existing $chosenZt -> $([IO.Path]::GetFileName($chainDst))" -ForegroundColor Yellow
            }
        }
        Copy-FileSafe $ProxyDll $ztDst
        $installedTarget = $ztDst
        Write-Host "  Zero-Touch Proxy : $chosenZt (amd_fidelityfx_dx12.dll left 100% UNTOUCHED -> Adrenalin FSR 4 Upscaler preserved!)" -ForegroundColor Green
        Write-Host "  FG + 2x-6x/DFG   : Routed automatically to global fsr402_core.dll on FG games (0 MB overhead on Upscaler-only games!)" -ForegroundColor Green
    } else {
        Write-Host "  [FALLBACK] Game .EXE did not import version.dll / dxgi.dll / d3d12.dll -> using legacy monolithic amd_fidelityfx_dx12.dll mode." -ForegroundColor Yellow
        if (!(Test-IsOurWrapper $monoDll)) {
            $bak = "$monoDll.old"
            if (![System.IO.File]::Exists($bak)) {
                Move-FileSafe $monoDll $bak
                Write-Host "  Backed up: amd_fidelityfx_dx12.dll -> amd_fidelityfx_dx12.dll.old" -ForegroundColor Gray
            }
        }
        Copy-FileSafe $ProxyDll $monoDll
        $installedTarget = $monoDll
    }
} elseif ([System.IO.File]::Exists($loaderDll)) {
    Write-Host "[MODE 3: FFX LOADER] Found: amd_fidelityfx_loader_dx12.dll (no separate FG DLL)" -ForegroundColor Cyan
    Copy-FileSafe $ProxyDll $fgDll
    $installedTarget = $fgDll
    Write-Host "  Added: amd_fidelityfx_framegeneration_dx12.dll (auto-loaded by FFX Loader!)" -ForegroundColor Green
} elseif ([System.IO.File]::Exists($legacyDll)) {
    Write-Host ""
    Write-Host "[WARNING] This game uses legacy FFX SDK 1.0 (ffx_fsr3_x64.dll) without FFX API (ffxCreateContext)!" -ForegroundColor Yellow
    Write-Host "  Direct DLL replacement does not work on legacy SDK 1.0 titles. Use OptiScaler to bridge to FFX API," -ForegroundColor Yellow
    Write-Host "  then run install_game.bat on OptiScaler's amd_fidelityfx_framegeneration_dx12.dll." -ForegroundColor Yellow
    exit 2
} else {
    Write-Host "[WARNING] No known FidelityFX DX12 DLL found in: $TargetDir" -ForegroundColor Yellow
    Write-Host "  Make sure you selected the game's folder or .EXE (e.g. Binaries\Win64 or bin\x64)." -ForegroundColor Yellow
    exit 1
}

# Copy default rdna3_mlfg.ini if not already present
$iniSrc = Join-Path $ScriptDir "rdna3_mlfg.ini"
if (![System.IO.File]::Exists($iniSrc)) { $iniSrc = Join-Path $ScriptDir "..\config\rdna3_mlfg.ini" }
$iniDst = Join-Path $TargetDir "rdna3_mlfg.ini"
if ([System.IO.File]::Exists($iniSrc) -and ![System.IO.File]::Exists($iniDst)) {
    Copy-FileSafe $iniSrc $iniDst
    Write-Host "  Added: rdna3_mlfg.ini (press Home in-game for DFG / 2x-6x / VRR menu)" -ForegroundColor Gray
}

Write-Host ""
Write-Host "INSTALL SUCCEEDED!" -ForegroundColor Green
Write-Host "  Proxy Installed : $installedTarget" -ForegroundColor Green
Write-Host "  Global Core     : $coreCache" -ForegroundColor Green
Write-Host "  In-Game Menu    : HOME key (DFG / 2x-6x + VRR Cap)" -ForegroundColor Cyan
Write-Host "  To Uninstall    : install_game.bat -Uninstall `"$TargetDir`"" -ForegroundColor Gray
