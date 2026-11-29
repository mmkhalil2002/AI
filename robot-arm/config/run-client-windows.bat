@echo off
setlocal
cd /d "%~dp0.."
if not defined ARM_CLIENT_ENV set "ARM_CLIENT_ENV=%LOCALAPPDATA%\robot-arm\client-env"
if not exist "%ARM_CLIENT_ENV%\Scripts\python.exe" (
    echo Run config\init-client-windows.bat first.
    exit /b 1
)
"%ARM_CLIENT_ENV%\Scripts\python.exe" -B python\robotic_arm_client.py
