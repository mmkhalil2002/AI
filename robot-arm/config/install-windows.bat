@echo off
setlocal
rem Move to the repository root so requirements and the application script use stable paths.
cd /d "%~dp0.."
set "ROBOT_ARM_ROOT=%CD%"

rem Choose a supported interpreter. The pinned Windows client uses Python 3.11 or 3.12.
if defined ARM_PYTHON goto validate_python

rem Prefer the Python launcher, checking the supported versions in order.
where py >nul 2>&1
if not errorlevel 1 (
    py -3.11 -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        for /f "delims=" %%I in ('py -3.11 -c "import sys; print(sys.executable)" 2^>nul') do set "ARM_PYTHON=%%I"
        set "ARM_PY_MINOR=11"
        goto python_selected
    )
    py -3.12 -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        for /f "delims=" %%I in ('py -3.12 -c "import sys; print(sys.executable)" 2^>nul') do set "ARM_PYTHON=%%I"
        set "ARM_PY_MINOR=12"
        goto python_selected
    )
)

rem Some valid Python installs are not registered with py.exe; check the standard per-user paths.
if exist "%LOCALAPPDATA%\Programs\Python\Python311\python.exe" (
    set "ARM_PYTHON=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
    set "ARM_PY_MINOR=11"
    goto python_selected
)
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" (
    set "ARM_PYTHON=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
    set "ARM_PY_MINOR=12"
    goto python_selected
)

echo Python 3.11 or 3.12 was not found. Install one or set ARM_PYTHON to its executable path.
exit /b 1

:validate_python
rem Check an explicitly selected interpreter before creating any environment.
"%ARM_PYTHON%" -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)" >nul 2>&1
if errorlevel 1 (
    echo Unsupported Python: "%ARM_PYTHON%"
    echo The Windows client requires Python 3.11 or 3.12.
    exit /b 1
)
for /f "delims=" %%I in ('"%ARM_PYTHON%" -c "import sys; print(sys.version_info.minor)"') do set "ARM_PY_MINOR=%%I"

:python_selected
rem Keep app modules in a dedicated per-user virtual environment; allow an operator override.
if not defined ARM_CLIENT_ENV set "ARM_CLIENT_ENV=%LOCALAPPDATA%\robot-arm\client-env-py3%ARM_PY_MINOR%"

rem Reuse the shared client setup routine, which creates the venv and installs runtime requirements.
call "%~dp0init-client-windows.bat"
if errorlevel 1 exit /b 1

rem Import checks catch missing packages and native DLL load failures before a shortcut is added.
"%ARM_CLIENT_ENV%\Scripts\python.exe" -c "import PySide6.QtCore, PySide6.QtGui, PySide6.QtSvg, PySide6.QtWidgets, numpy, cv2, pybullet, pybullet_utils.bullet_client, websockets.asyncio.client, dotenv.parser"
if errorlevel 1 (
    echo A required client module could not be imported. Review the error above; no shortcut was created.
    exit /b 1
)

rem Windows Script Host creates the standard desktop shortcut after installation succeeds.
rem PowerShell is used only as a built-in helper for the .lnk file; this installer itself is a batch script.
powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "$ErrorActionPreference='Stop'; $desktop=[Environment]::GetFolderPath('DesktopDirectory'); if (-not $desktop -or -not (Test-Path -LiteralPath $desktop -PathType Container)) { throw 'Desktop folder not found.' }; $path=Join-Path $desktop 'Robotic Arm Control.lnk'; $target=Join-Path $env:ARM_CLIENT_ENV 'Scripts\pythonw.exe'; $shell=New-Object -ComObject WScript.Shell; if (Test-Path -LiteralPath $path) { $old=$shell.CreateShortcut($path); if ($old.TargetPath -ne $target) { throw 'A different application already owns the shortcut.' } }; $link=$shell.CreateShortcut($path); $link.TargetPath=$target; $link.Arguments='-B python\robotic_arm_client.py'; $link.WorkingDirectory=$env:ROBOT_ARM_ROOT; $link.Description='Open Robotic Arm Control'; $link.Save()"
if errorlevel 1 exit /b 1

echo Windows client runtime installed in: "%ARM_CLIENT_ENV%"
echo Open Robotic Arm Control from the desktop shortcut.
exit /b 0
