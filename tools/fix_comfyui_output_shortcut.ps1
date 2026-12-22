#requires -Version 5.1
# Fix broken ComfyUI output Start Menu shortcuts
# Removes hollow .lnk files and replaces them with working shortcuts
# Run as: powershell -ExecutionPolicy Bypass -File tools/fix_comfyui_output_shortcut.ps1

$ErrorActionPreference = 'Stop'

$outputFolder = 'D:\AI\Projects\ComfyUI\output'
if (-not (Test-Path $outputFolder)) {
    Write-Error "Output folder not found: $outputFolder"
}

$startMenuPrograms = [Environment]::GetFolderPath("Programs")

# Broken shortcut names to remove
$brokenNames = @(
    "output.lnk",
    "Antigravity outputs.lnk",
    "Sanctuary - ComfyUI Output.lnk"
)

# Remove the hollow shells
foreach ($name in $brokenNames) {
    $path = Join-Path $startMenuPrograms $name
    if (Test-Path $path) {
        Remove-Item $path -Force
        Write-Host "🗑️  Removed broken shortcut: $name" -ForegroundColor Gray
    }
}

# Create a proper working shortcut
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut((Join-Path $startMenuPrograms "ComfyUI Output.lnk"))
$shortcut.TargetPath = "explorer.exe"
$shortcut.Arguments  = "`"$outputFolder`""
$shortcut.WorkingDirectory = $outputFolder
$shortcut.Description  = "Open ComfyUI output folder"
$shortcut.IconLocation = "%SystemRoot%\System32\shell32.dll,4"  # folder icon
$shortcut.Save()

Write-Host "✨ ComfyUI Output shortcut fixed and pinned!" -ForegroundColor Magenta
Write-Host "   Target:   explorer.exe `"$outputFolder`"" -ForegroundColor Gray
Write-Host "   Location: $(Join-Path $startMenuPrograms 'ComfyUI Output.lnk')" -ForegroundColor Gray
Write-Host ""
Write-Host "Open your Start Menu and look for 'ComfyUI Output'." -ForegroundColor Cyan