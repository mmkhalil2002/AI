@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0windows-setup.ps1" Install
set "result=%errorlevel%"
pause
exit /b %result%
