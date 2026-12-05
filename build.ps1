# SPDX-License-Identifier: Apache-2.0
[CmdletBinding()]
param(
    [string]$VcVars = 'D:\VisualStudio\VC\Auxiliary\Build\vcvars64.bat',
    [string]$VcVer  = '14.44',
    [string]$Arch   = '75',
    [string]$Config = 'Release',
    [string]$Cmake  = 'D:\VisualStudio\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe',
    [string]$Ninja  = 'D:\VisualStudio\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe',
    [switch]$Clean
)

$ErrorActionPreference = 'Stop'

$root  = Split-Path -Parent $MyInvocation.MyCommand.Path
$build = Join-Path $root 'build'
$tmp   = Join-Path $root '.tmp'

# CUDA 13.0 rejects _MSC_VER >= 1950 (CUDA/include/crt/host_config.h:162).
# The default VS toolset here is 14.51 (_MSC_VER 1951) and FAILS; 14.44 (1944) works.
# TMP/TEMP are redirected into the repo so every intermediate stays on the D: drive.

if (-not (Test-Path $VcVars)) { throw "vcvars not found: $VcVars" }
if (-not (Test-Path $Cmake)) {
    $c = Get-Command cmake -ErrorAction SilentlyContinue
    if ($c) { $Cmake = $c.Source } else { throw "cmake not found: pass -Cmake <path>" }
}
if (-not (Test-Path $Ninja)) {
    $n = Get-Command ninja -ErrorAction SilentlyContinue
    if ($n) { $Ninja = $n.Source } else { throw "ninja not found: pass -Ninja <path>" }
}

if ($Clean -and (Test-Path $build)) { Remove-Item -Recurse -Force $build }
New-Item -ItemType Directory -Force -Path $build | Out-Null
New-Item -ItemType Directory -Force -Path $tmp   | Out-Null

$cfg = -join @(
    'call "', $VcVars, '" -vcvars_ver=', $VcVer, ' >nul && ',
    'set "TMP=', $tmp, '" && set "TEMP=', $tmp, '" && ',
    '"', $Cmake, '" -S "', $root, '" -B "', $build, '" -G Ninja ',
    '-DCMAKE_MAKE_PROGRAM="', $Ninja, '" ',
    '-DCMAKE_BUILD_TYPE=', $Config, ' -DKP_CUDA_ARCH=', $Arch
)
$bld = -join @(' && "', $Cmake, '" --build "', $build, '"')

Write-Host ('[kp] configure + build  arch=sm_' + $Arch + '  ' + $Config)
& cmd /c ($cfg + $bld)
if ($LASTEXITCODE -ne 0) { throw "build failed (exit $LASTEXITCODE)" }

Write-Host ''
Write-Host ('[kp] ok -> ' + (Join-Path $build 'kp.exe'))
