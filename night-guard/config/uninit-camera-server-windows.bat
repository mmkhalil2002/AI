@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0uninit-camera-server-windows.ps1" %*
exit /b %errorlevel%
