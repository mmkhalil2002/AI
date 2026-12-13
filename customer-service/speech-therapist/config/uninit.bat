@echo off
setlocal
call "%~dp0init.bat" --stop-all
exit /b %errorlevel%
