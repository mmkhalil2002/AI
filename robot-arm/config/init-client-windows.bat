@echo off
setlocal
cd /d "%~dp0.."
if not "%~1"=="" set "ARM_PYTHON=%~1"
if not defined ARM_CLIENT_ENV set "ARM_CLIENT_ENV=%LOCALAPPDATA%\robot-arm\client-env"
if not exist "%ARM_CLIENT_ENV%\Scripts\python.exe" (
    call :create_env
    if errorlevel 1 exit /b 1
)
"%ARM_CLIENT_ENV%\Scripts\python.exe" -m pip install -r requirements-client.txt
exit /b %errorlevel%

:create_env
if defined ARM_PYTHON (
    "%ARM_PYTHON%" -m venv "%ARM_CLIENT_ENV%"
    exit /b
)
py -3.11 --version >nul 2>&1
if not errorlevel 1 (
    py -3.11 -m venv "%ARM_CLIENT_ENV%"
    exit /b
)
py -3.12 -m venv "%ARM_CLIENT_ENV%"
exit /b %errorlevel%
