#requires -Version 5.1
# Pin Sanctuary Command Center to the Windows Start Menu
# Run as: powershell -ExecutionPolicy Bypass -File tools/pin_sanctuary_to_start.ps1

$ErrorActionPreference = 'Stop'

$repoRoot  = (Resolve-Path "$PSScriptRoot\..").Path
$pythonExe = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $pythonExe) {
    Write-Error "Python not found on PATH. Install Python 3.11+ and try again."
}

$targetScript = Join-Path $repoRoot "scripts\sanctuary_command_center.py"
$batLauncher  = Join-Path $repoRoot "tools\launch_sanctuary.bat"
$shortcutName = "Sanctuary Command Center.lnk"

# Start Menu Programs folder (per-user)
$startMenuPrograms = Join-Path ([Environment]::GetFolderPath("Programs")) $shortcutName

# Build the shortcut with WScript.Shell (win32com equivalent via COM)
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($startMenuPrograms)
$shortcut.TargetPath = $batLauncher
$shortcut.Arguments  = ""
$shortcut.WorkingDirectory = $repoRoot
$shortcut.Description  = "Sanctuary Command Center - ZIT Dataset Workstation"
$shortcut.IconLocation = "%SystemRoot%\System32\shell32.dll,13"  # cute little folder-ish icon
$shortcut.Save()

Write-Host "✨ Sanctuary Command Center pinned to Start Menu!" -ForegroundColor Magenta
Write-Host "   Shortcut: $startMenuPrograms" -ForegroundColor Gray
Write-Host "   Target:   $batLauncher" -ForegroundColor Gray
Write-Host ""
Write-Host "Open your Start Menu and look for 'Sanctuary Command Center'." -ForegroundColor Cyan