@echo off
setlocal
cd /d "%~dp0.."
if not defined ARM_CLIENT_ENV (
    if exist "%LOCALAPPDATA%\robot-arm\client-env-py311\Scripts\python.exe" set "ARM_CLIENT_ENV=%LOCALAPPDATA%\robot-arm\client-env-py311"
    if not defined ARM_CLIENT_ENV if exist "%LOCALAPPDATA%\robot-arm\client-env-py312\Scripts\python.exe" set "ARM_CLIENT_ENV=%LOCALAPPDATA%\robot-arm\client-env-py312"
    if not defined ARM_CLIENT_ENV (
        call "%~dp0init-client-windows.bat"
        if errorlevel 1 exit /b 1
        if exist "%LOCALAPPDATA%\robot-arm\client-env-py311\Scripts\python.exe" set "ARM_CLIENT_ENV=%LOCALAPPDATA%\robot-arm\client-env-py311"
        if not defined ARM_CLIENT_ENV if exist "%LOCALAPPDATA%\robot-arm\client-env-py312\Scripts\python.exe" set "ARM_CLIENT_ENV=%LOCALAPPDATA%\robot-arm\client-env-py312"
    )
)
if not exist "%ARM_CLIENT_ENV%\Scripts\python.exe" (
    call "%~dp0init-client-windows.bat"
    if errorlevel 1 exit /b 1
    if not defined ARM_CLIENT_ENV (
        if exist "%LOCALAPPDATA%\robot-arm\client-env-py311\Scripts\python.exe" set "ARM_CLIENT_ENV=%LOCALAPPDATA%\robot-arm\client-env-py311"
        if not defined ARM_CLIENT_ENV if exist "%LOCALAPPDATA%\robot-arm\client-env-py312\Scripts\python.exe" set "ARM_CLIENT_ENV=%LOCALAPPDATA%\robot-arm\client-env-py312"
    )
)
if not exist "%ARM_CLIENT_ENV%\Scripts\python.exe" (
    echo Client Python environment not found: "%ARM_CLIENT_ENV%"
    exit /b 1
)
"%ARM_CLIENT_ENV%\Scripts\python.exe" -B python\robotic_arm_client.py
exit /b %errorlevel%
