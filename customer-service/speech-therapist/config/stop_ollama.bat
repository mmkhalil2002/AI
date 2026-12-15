@echo off
setlocal
call "%~dp0init.bat" --stop-ollama
exit /b %errorlevel%
