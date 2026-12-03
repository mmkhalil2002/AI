@echo off
setlocal
rem Resolve the repository root for consistent behavior when launched by double-click.
cd /d "%~dp0.."

rem If the operator selected a custom environment, remove only that path.
if defined ARM_CLIENT_ENV (
    call :remove_environment "%ARM_CLIENT_ENV%"
    if errorlevel 1 exit /b 1
) else (
    rem Otherwise check the two standard per-user client environments.
    call :remove_environment "%LOCALAPPDATA%\robot-arm\client-env-py311"
    if errorlevel 1 exit /b 1
    call :remove_environment "%LOCALAPPDATA%\robot-arm\client-env-py312"
    if errorlevel 1 exit /b 1
)

rem Remove the desktop link only when it targets this app's client environment.
rem This PowerShell one-liner is a Windows shortcut helper; the uninstaller remains a .bat script.
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $desktop=[Environment]::GetFolderPath('DesktopDirectory'); $path=Join-Path $desktop 'Robotic Arm Control.lnk'; if (Test-Path -LiteralPath $path -PathType Leaf) { $shell=New-Object -ComObject WScript.Shell; $target=$shell.CreateShortcut($path).TargetPath; $roots=@(); if ($env:ARM_CLIENT_ENV) { $roots+= [IO.Path]::GetFullPath($env:ARM_CLIENT_ENV) } else { $roots+= [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA 'robot-arm\client-env-py311')); $roots+= [IO.Path]::GetFullPath((Join-Path $env:LOCALAPPDATA 'robot-arm\client-env-py312')) }; $owned=$false; foreach ($root in $roots) { $expected=Join-Path $root 'Scripts\pythonw.exe'; if ([string]::Equals($target,$expected,[StringComparison]::OrdinalIgnoreCase)) { $owned=$true } }; if ($owned) { Remove-Item -LiteralPath $path -Force; Write-Host 'Removed the application desktop shortcut.' } else { Write-Host 'The shortcut points elsewhere; it was left in place.' } }"
if errorlevel 1 exit /b 1

echo Windows application environment cleanup is complete.
echo System Python and other environments were left untouched.
exit /b 0

:remove_environment
rem Validate a target before deletion: it must exist as a normal venv with its marker file.
setlocal
set "TARGET_ENV=%~1"
if not exist "%TARGET_ENV%" (
    endlocal
    exit /b 0
)
if not exist "%TARGET_ENV%\pyvenv.cfg" (
    echo Refusing to remove a directory without a Python venv marker: "%TARGET_ENV%"
    endlocal
    exit /b 1
)

rem Refuse reparse points so a junction or symlink cannot redirect recursive removal.
fsutil reparsepoint query "%TARGET_ENV%" >nul 2>&1
if not errorlevel 1 (
    echo Refusing to remove a linked environment path: "%TARGET_ENV%"
    endlocal
    exit /b 1
)

rem Stop if this environment's GUI process is still running.
set "ARM_CLIENT_ENV=%TARGET_ENV%"
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$launcher=Join-Path $env:ARM_CLIENT_ENV 'Scripts\pythonw.exe'; if (Get-Process pythonw -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $launcher }) { exit 1 }"
if errorlevel 1 (
    echo Close Robotic Arm Control before uninstalling.
    endlocal
    exit /b 1
)

rem Remove only the validated client venv, never the system interpreter or other environments.
rmdir /s /q "%TARGET_ENV%"
if errorlevel 1 (
    echo Could not remove the application environment: "%TARGET_ENV%"
    endlocal
    exit /b 1
)
echo Removed application environment: "%TARGET_ENV%"
endlocal
exit /b 0
