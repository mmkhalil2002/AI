@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0init-client-windows.ps1" %*
exit /b %errorlevel%
