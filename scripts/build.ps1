<#
.SYNOPSIS
    Zero-AMD-dependency build script for RDNA 3 / RDNA 2 FSR 4.0.2 MLFG + Multi-Frame Generation (2x/3x/4x).

.DESCRIPTION
    Builds the thin wrapper DLL (amd_fidelityfx_framegeneration_dx12.dll) containing ONLY original
    C++ and HLSL code (zero proprietary AMD binaries, zero derived DXIL shaders!) plus the standalone
    local shader setup tools (dist\tools_bin\ + setup_shaders.bat).
    Optionally runs setup_shaders.ps1 and the 720p DX12 SwapChain test suite when -OrigDll and -RunTests are provided.

.PARAMETER DxcPath
    Optional explicit path to dxc.exe. Auto-detected from PATH / Windows SDK if omitted.

.PARAMETER MingwBin
    Optional path to MinGW-w64 / w64devkit bin directory containing g++.exe and windres.exe.

.PARAMETER OrigDll
    Optional path to official AMD FSR 4.0.2 DLL — ONLY needed when -RunTests is specified.
    Building the distributable DLL and tools requires NO AMD files at all!

.PARAMETER SkipShaders
    Skip rebuilding original HLSL headers (rdna3_opt_shaders.h, mfg_pass190_shaders.h, mfg_overlay_shader.h)
    when build/generated/ already exists.

.PARAMETER RunTests
    Compile and execute the lightweight 720p DX12 SwapChain verification suite (2x, 3x, 4x + ResizeBuffers)
    using the exact player flow (amd_fidelityfx_framegeneration_dx12.dll.old + setup_shaders.ps1).

.PARAMETER Jobs
    Parallel worker count for DXC compilation (default: 8).
#>
param(
    [string]$OrigDll = "",
    [string]$DxcPath = "",
    [string]$MingwBin = "",
    [switch]$SkipShaders,
    [switch]$RunTests,
    [int]$Jobs = 8
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if ($MingwBin) { $env:PATH = "$MingwBin;" + $env:PATH }

function Resolve-Tool([string]$Name, [string]$Explicit) {
    if ($Explicit) {
        if (!(Test-Path $Explicit)) { throw "Specified $Name not found: $Explicit" }
        return (Resolve-Path $Explicit).Path
    }
    $cmd = Get-Command $Name -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    if ($Name -eq "dxc.exe") {
        $sdk = Get-ChildItem "C:\Program Files (x86)\Windows Kits\10\bin\*\x64\dxc.exe" -ErrorAction SilentlyContinue |
            Sort-Object FullName -Descending | Select-Object -First 1
        if ($sdk) { return $sdk.FullName }
    }
    throw "Required tool '$Name' not found. Add it to PATH or pass -DxcPath / -MingwBin."
}

$Gxx     = Resolve-Tool "g++.exe" ""
$Windres = Resolve-Tool "windres.exe" ""
$Dxc     = if (!$SkipShaders -or $RunTests) { Resolve-Tool "dxc.exe" $DxcPath } else { "" }

$BuildDir  = Join-Path $RepoRoot "build"
$ToolsDir  = Join-Path $BuildDir "tools"
$WorkDir   = Join-Path $BuildDir "work"
$GenDir    = Join-Path $BuildDir "generated"
$DistDir   = Join-Path $RepoRoot "dist"
$DistTools = Join-Path $DistDir "tools_bin"
$R3OptDir  = Join-Path $WorkDir "rdna3_opt"
$MfgWork   = Join-Path $WorkDir "mfg"

foreach ($d in @($BuildDir, $ToolsDir, $WorkDir, $GenDir, $DistDir, $DistTools, $R3OptDir, $MfgWork)) {
    New-Item -ItemType Directory -Path $d -Force | Out-Null
}

function Invoke-Checked([string]$Exe, [string[]]$ArgsList) {
    & $Exe @ArgsList
    if ($LASTEXITCODE -ne 0) { throw "Command failed (exit=$LASTEXITCODE): $Exe $($ArgsList -join ' ')" }
}

function Invoke-DxcBatch([array]$Tasks, [int]$MaxJobs) {
    $running = [System.Collections.ArrayList]::new()
    $failed = 0
    $completeJob = {
        param($job)
        if ($job.Proc.ExitCode -ne 0) {
            Write-Error "DXC failed ($($job.Label)): exit=$($job.Proc.ExitCode)`n$($job.StderrTask.Result)"
            return $false
        }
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
            Proc = $proc; Label = $t.Label;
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

# 1. Build all tools (100% original C++, zero AMD dependency)
Write-Host "[1/4] Building shader generation & local setup tools..." -ForegroundColor Cyan
$buildTimeTools = @("gen_rdna3_wmma", "pack_shader_headers", "gen_mfg_pass190", "gen_mfg_overlay")
$runtimeSetupTools = @(
    "extract_4k_shaders",
    "transpile_fp8_island",
    "gen_rdna3_fasternet",
    "pack_island",
    "transpile_rdna2_swm",
    "patch_rdna2_fast_swm",
    "gen_rdna2_conv",
    "gen_rdna2_fasternet",
    "pack_rdna2"
)
foreach ($name in ($buildTimeTools + $runtimeSetupTools)) {
    $src = Join-Path $RepoRoot "tools\$name.cpp"
    $exe = Join-Path $ToolsDir "$name.exe"
    Invoke-Checked $Gxx @("-O2", "-std=c++17", $src, "-static", "-static-libgcc", "-static-libstdc++", "-o", $exe)
}
foreach ($name in $runtimeSetupTools) {
    Copy-Item (Join-Path $ToolsDir "$name.exe") (Join-Path $DistTools "$name.exe") -Force
}

# 2. Compile ONLY our original HLSL shaders (zero AMD DLL required!)
if (!$SkipShaders) {
    Write-Host "[2/4] Compiling original RDNA 3 HW-WMMA (54 passes), parametric pass190 (11 passes: 2x-6x), & Home overlay..." -ForegroundColor Cyan
    Invoke-Checked (Join-Path $ToolsDir "gen_rdna3_wmma.exe") @($R3OptDir)
    $r3OptPasses = @(
        4,6,12,14,22,24,
        26,29,32,35,38,41,44,47,
        50,57,59,63,65,67,69,71,73,75,77,79,
        86,88,92,94,96,98,100,102,104,106,108,
        115,117,119,121,124,127,130,133,136,139,142,145,
        154,156,166,186,188
    )
    $r3Tasks = foreach ($pn in $r3OptPasses) {
        [pscustomobject]@{
            Label = "r3opt pass$pn"
            Args  = "-T cs_6_6 -E mlfi_4k_pass$pn -enable-16bit-types -O3 -Fo `"$(Join-Path $R3OptDir "mlfi_4k_pass${pn}_r3opt.dxbc")`" `"$(Join-Path $R3OptDir "mlfi_4k_pass${pn}_r3opt.hlsl")`""
        }
    }
    Invoke-DxcBatch $r3Tasks $Jobs
    Invoke-Checked (Join-Path $ToolsDir "pack_shader_headers.exe") @("r3opt", $R3OptDir, (Join-Path $GenDir "rdna3_opt_shaders.h"))
    Invoke-Checked (Join-Path $ToolsDir "gen_mfg_pass190.exe") @($Dxc, $MfgWork, (Join-Path $GenDir "mfg_pass190_shaders.h"))
    Invoke-Checked (Join-Path $ToolsDir "gen_mfg_overlay.exe") @($Dxc, $MfgWork, (Join-Path $GenDir "mfg_overlay_shader.h"))
}

# 3. Compile zero-derived-shader thin wrapper DLL
Write-Host "[3/4] Compiling amd_fidelityfx_framegeneration_dx12.dll (Zero Derived Shaders)..." -ForegroundColor Cyan
$ResObj = Join-Path $BuildDir "version_res.o"
$OutDll = Join-Path $DistDir "amd_fidelityfx_framegeneration_dx12.dll"

Invoke-Checked $Windres @((Join-Path $RepoRoot "src\version.rc"), "-O", "coff", "-o", $ResObj)
Invoke-Checked $Gxx @(
    "-O2", "-std=c++17", "-shared",
    "-I", (Join-Path $RepoRoot "src"),
    "-I", $GenDir,
    (Join-Path $RepoRoot "src\wrapper.cpp"),
    (Join-Path $RepoRoot "src\exports.def"),
    $ResObj,
    "-luser32", "-lgdi32", "-ladvapi32",
    "-static", "-static-libgcc", "-static-libstdc++",
    "-o", $OutDll
)

# Verify zero non-Windows runtime DLL dependencies (e.g. libwinpthread-1.dll / libstdc++-6.dll / libgcc_s_seh-1.dll)
$Objdump = Get-Command "objdump.exe" -ErrorAction SilentlyContinue
if ($Objdump) {
    $allowedDlls = @(
        "kernel32.dll", "user32.dll", "gdi32.dll", "advapi32.dll",
        "d3d12.dll", "dxgi.dll", "msvcrt.dll", "ucrtbase.dll", "ntdll.dll"
    )
    $allBins = @((Get-Item $OutDll)) + @(Get-ChildItem $DistTools -Filter "*.exe")
    foreach ($bin in $allBins) {
        $deps = (& $Objdump.Source -p $bin.FullName | Select-String "DLL Name:") -replace '^\s*DLL Name:\s*', '' | ForEach-Object { $_.Trim() }
        foreach ($d in $deps) {
            $dl = $d.ToLowerInvariant()
            if (($allowedDlls -notcontains $dl) -and ($dl -notlike "api-ms-win-crt-*")) {
                throw "Non-system runtime DLL dependency detected in $($bin.Name): $d (must be statically linked!)"
            }
            if ($bin.FullName -eq $OutDll -and ($dl -eq "version.dll" -or $dl -eq "dxgi.dll" -or $dl -eq "d3d12.dll")) {
                throw "Circular proxy dependency detected in $($bin.Name): $d (must be loaded dynamically from System32!)"
            }
        }
    }
    Write-Host "  [AUDIT PASS] All $($allBins.Count) binaries depend ONLY on standard Windows system DLLs." -ForegroundColor Green
}

Copy-Item (Join-Path $RepoRoot "config\rdna3_mlfg.ini")      (Join-Path $DistDir "rdna3_mlfg.ini")      -Force
Copy-Item (Join-Path $RepoRoot "scripts\setup_shaders.bat")  (Join-Path $DistDir "setup_shaders.bat")   -Force
Copy-Item (Join-Path $RepoRoot "scripts\setup_shaders.ps1")  (Join-Path $DistDir "setup_shaders.ps1")   -Force
Copy-Item (Join-Path $RepoRoot "scripts\install_game.bat")   (Join-Path $DistDir "install_game.bat")    -Force
Copy-Item (Join-Path $RepoRoot "scripts\install_game.ps1")   (Join-Path $DistDir "install_game.ps1")    -Force
Copy-Item (Join-Path $RepoRoot "scripts\uninstall_game.bat") (Join-Path $DistDir "uninstall_game.bat")  -Force
Copy-Item (Join-Path $RepoRoot "README.md")                  (Join-Path $DistDir "README.md")           -Force
Copy-Item (Join-Path $RepoRoot "docs\INSTALL_TR.md")         (Join-Path $DistDir "INSTALL_TR.md")       -Force
Copy-Item (Join-Path $RepoRoot "LICENSE")                    (Join-Path $DistDir "LICENSE")             -Force

$dllHash = (Get-FileHash $OutDll -Algorithm SHA256).Hash.ToLower()
Set-Content (Join-Path $DistDir "SHA256SUMS.txt") "$dllHash  amd_fidelityfx_framegeneration_dx12.dll"
Write-Host "[4/4] BUILD SUCCESS (Zero AMD Dependency!): $OutDll ($((Get-Item $OutDll).Length) B)" -ForegroundColor Green
Write-Host "SHA-256: $dllHash" -ForegroundColor Green

# 4. Optional end-to-end player-flow verification (dll.old + setup_shaders.ps1 + 2x/3x/4x live SwapChain)
if ($RunTests) {
    Write-Host "[TEST] Building & running lightweight 720p DX12 SwapChain verification suite..." -ForegroundColor Cyan
    $TestExe = Join-Path $BuildDir "test_mfg_swapchain.exe"
    Invoke-Checked $Gxx @(
        "-O2", "-std=c++17",
        "-I", (Join-Path $RepoRoot "src"),
        "-I", $GenDir,
        "-I", (Join-Path $RepoRoot "third_party\ffx_sdk"),
        (Join-Path $RepoRoot "tests\test_mfg_swapchain.cpp"),
        "-luser32", "-lgdi32", "-ladvapi32", "-ld3d12", "-ldxgi",
        "-static", "-static-libgcc", "-static-libstdc++",
        "-o", $TestExe
    )

    if (!$OrigDll -or !(Test-Path $OrigDll)) {
        Write-Warning "Skipping live test execution because -OrigDll was not provided."
    } else {
        $TestRunDir = Join-Path $BuildDir "test_run"
        if (Test-Path $TestRunDir) { Remove-Item $TestRunDir -Recurse -Force }
        New-Item -ItemType Directory -Path $TestRunDir -Force | Out-Null

        # Simulate exact player installation: rename official DLL to .dll.old, copy dist/, run setup_shaders.ps1!
        Copy-Item $OrigDll (Join-Path $TestRunDir "amd_fidelityfx_framegeneration_dx12.dll.old") -Force
        Copy-Item $OutDll  (Join-Path $TestRunDir "amd_fidelityfx_framegeneration_dx12.dll")     -Force
        Copy-Item (Join-Path $DistDir "setup_shaders.ps1") $TestRunDir -Force
        Copy-Item $DistTools (Join-Path $TestRunDir "tools_bin") -Recurse -Force

        Write-Host "[TEST] Running player-side setup_shaders.ps1 on amd_fidelityfx_framegeneration_dx12.dll.old..." -ForegroundColor Cyan
        & (Join-Path $TestRunDir "setup_shaders.ps1") -DxcPath $Dxc -Jobs $Jobs -NoCacheCopy
        if ($LASTEXITCODE -ne 0) { throw "setup_shaders.ps1 failed!" }

        Push-Location $TestRunDir
        try {
            foreach ($mult in @(2, 3, 4, 5, 6)) {
                Set-Content "rdna3_mlfg.ini" "[Settings]`r`nFrameGenMultiplier=$mult`r`nAutoVrrCap=1`r`n"
                & $TestExe
                if ($LASTEXITCODE -ne 0) { throw "test_mfg_swapchain.exe failed for ${mult}x (exit=$LASTEXITCODE)" }
                $summary = Select-String -Path "rdna_mlfg.log" -Pattern "Using external|Loaded RDNA3|SwapChain copies|Destroying SwapChain" | Select-Object -Last 4
                Write-Host "  [${mult}x PASS]" -ForegroundColor Green
                $summary | ForEach-Object { Write-Host "    $($_.Line)" }
            }
        } finally {
            Pop-Location
        }
    }
}
