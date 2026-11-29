@echo off
setlocal
cd /d "%~dp0.."

rem Prefer Python versions with wheels for the pinned NumPy and PyBullet packages.
if not "%~1"=="" set "ARM_PYTHON=%~1"
if not defined ARM_PYTHON call :find_python
if not defined ARM_PYTHON (
    echo Python 3.11 or 3.12 is required for the pinned Windows client dependencies.
    echo Install Python 3.11 or 3.12, or pass its executable path as the first argument.
    exit /b 1
)

"%ARM_PYTHON%" -c "import sys; sys.exit(0 if sys.version_info[:2] in ((3,11),(3,12)) else 1)" >nul 2>&1
if errorlevel 1 (
    echo Unsupported Python: "%ARM_PYTHON%"
    echo The pinned NumPy 1.26.4 and PyBullet 3.2.7 dependencies support Python 3.11 or 3.12 here.
    exit /b 1
)

"%ARM_PYTHON%" -c "import sys; sys.exit(0 if sys.version_info.minor == 11 else 1)" >nul 2>&1
if not errorlevel 1 (
    set "ARM_PY_MINOR=11"
) else (
    set "ARM_PY_MINOR=12"
)
if not defined ARM_CLIENT_ENV set "ARM_CLIENT_ENV=%LOCALAPPDATA%\robot-arm\client-env-py3%ARM_PY_MINOR%"

if exist "%ARM_CLIENT_ENV%\Scripts\python.exe" (
    "%ARM_CLIENT_ENV%\Scripts\python.exe" -c "import sys; sys.exit(0 if sys.version_info[:2] == (3,int(sys.argv[1])) else 1)" %ARM_PY_MINOR% >nul 2>&1
    if errorlevel 1 (
        echo Existing environment uses a different Python version: "%ARM_CLIENT_ENV%"
        echo Set ARM_CLIENT_ENV to a new path to create a compatible environment without deleting the old one.
        exit /b 1
    )
) else (
    "%ARM_PYTHON%" -m venv "%ARM_CLIENT_ENV%"
    if errorlevel 1 (
        echo Could not create the virtual environment at "%ARM_CLIENT_ENV%".
        exit /b 1
    )
)

"%ARM_CLIENT_ENV%\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
"%ARM_CLIENT_ENV%\Scripts\python.exe" -m pip install -r requirements-client.txt
if errorlevel 1 (
    echo Dependency installation failed. If PyBullet is being built from source, install Visual Studio C++ Build Tools and retry.
    exit /b 1
)
echo Client environment ready: "%ARM_CLIENT_ENV%"
exit /b 0

:find_python
where py >nul 2>&1
if not errorlevel 1 (
    py -3.11 -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        for /f "delims=" %%I in ('py -3.11 -c "import sys; print(sys.executable)"') do set "ARM_PYTHON=%%I"
        exit /b 0
    )
    py -3.12 -c "import sys" >nul 2>&1
    if not errorlevel 1 (
        for /f "delims=" %%I in ('py -3.12 -c "import sys; print(sys.executable)"') do set "ARM_PYTHON=%%I"
        exit /b 0
    )
)
where python >nul 2>&1
if not errorlevel 1 for /f "delims=" %%I in ('python -c "import sys; print(sys.executable)" 2^>nul') do set "ARM_PYTHON=%%I"
exit /b 0
