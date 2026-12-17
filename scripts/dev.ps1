# Configure, build and test with the MSVC toolchain on Windows.
# Usage: powershell -File scripts/dev.ps1 [-Preset dev] [-BuildDir <short path>]
# -BuildOnly skips ctest (e.g. where Smart App Control blocks unsigned test binaries).
# -BuildDir helps when the checkout path is long (MSVC has a 260-char path limit).
param([string]$Preset = "dev", [string]$BuildDir = "", [switch]$BuildOnly)
$ErrorActionPreference = "Stop"
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64" | Out-Null
if ($BuildDir) {
  cmake --preset $Preset -B $BuildDir
  if ($LASTEXITCODE) { exit $LASTEXITCODE }
  cmake --build $BuildDir
  if ($LASTEXITCODE -or $BuildOnly) { exit $LASTEXITCODE }
  ctest --test-dir $BuildDir --output-on-failure
} else {
  cmake --preset $Preset
  if ($LASTEXITCODE) { exit $LASTEXITCODE }
  cmake --build --preset $Preset
  if ($LASTEXITCODE -or $BuildOnly) { exit $LASTEXITCODE }
  ctest --preset $Preset
}
exit $LASTEXITCODE
