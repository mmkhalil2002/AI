@echo off
setlocal
call "%~dp0init.bat" --stop-server
exit /b %errorlevel%
