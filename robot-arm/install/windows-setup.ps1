param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Install', 'Uninstall')]
    [string]$Action
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$clientEnv = Join-Path $PSScriptRoot '.client-env'
$python = Join-Path $clientEnv 'Scripts\python.exe'
$launcher = Join-Path $clientEnv 'Scripts\pythonw.exe'
$desktop = [Environment]::GetFolderPath('DesktopDirectory')
if (-not $desktop -or -not (Test-Path -LiteralPath $desktop -PathType Container)) {
    throw 'The Windows desktop folder could not be found.'
}
$shortcutPath = Join-Path $desktop 'Robotic Arm Control.lnk'
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcutExists = Test-Path -LiteralPath $shortcutPath
$ownsShortcut = $shortcutExists -and ($shortcut.TargetPath -eq $launcher)

if (Test-Path -LiteralPath $clientEnv) {
    $environment = Get-Item -LiteralPath $clientEnv -Force
    if ($environment.FullName -ne $clientEnv -or -not $environment.PSIsContainer -or
        ($environment.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Expected a local client environment directory at $clientEnv"
    }
}

if ($Action -eq 'Uninstall') {
    if (Get-Process pythonw -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $launcher }) {
        throw 'Close Robotic Arm Control before uninstalling.'
    }
    if (Test-Path -LiteralPath $clientEnv) {
        Remove-Item -LiteralPath $clientEnv -Recurse -Force
    }
    if ($ownsShortcut) {
        Remove-Item -LiteralPath $shortcutPath
    }
    Write-Host 'Windows client dependencies and any shortcut for this copy have been removed.'
    exit 0
}

if ($shortcutExists -and -not $ownsShortcut) {
    throw "The desktop shortcut already points elsewhere. Remove or rename it before installing this copy."
}

$env:ARM_CLIENT_ENV = $clientEnv
& (Join-Path $root 'config\init-client-windows.bat')
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $launcher -PathType Leaf)) {
    throw 'Client dependency installation failed. Check the messages above and retry.'
}

$thumbnail = Join-Path $root 'robot_lib\amazon_B01LVVEP8K.png'
$iconPath = Join-Path $clientEnv 'robotic-arm.ico'
$convertIcon = @'
import sys
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

image = QImage(sys.argv[1]).scaled(
    64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
)
if not image.save(sys.argv[2]):
    raise SystemExit('Could not create the Robotic Arm Control icon.')
'@
& $python -B -c $convertIcon $thumbnail $iconPath
if ($LASTEXITCODE -ne 0) {
    throw 'Dependencies are installed, but the desktop icon could not be created.'
}

$shortcut.TargetPath = $launcher
$shortcut.Arguments = '-B python\robotic_arm_client.py'
$shortcut.WorkingDirectory = $root
$shortcut.Description = 'Open Robotic Arm Control'
$shortcut.IconLocation = "$iconPath,0"
$shortcut.Save()
Write-Host 'Installation complete. Open Robotic Arm Control from your desktop.'
