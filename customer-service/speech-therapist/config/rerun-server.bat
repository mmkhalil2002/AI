@echo off
setlocal
call "%~dp0unrun-server.bat" || exit /b 1
call "%~dp0run-server.bat"
exit /b %errorlevel%
