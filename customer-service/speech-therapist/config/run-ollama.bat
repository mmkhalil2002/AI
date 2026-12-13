@echo off
call "%~dp0init.bat" --ollama-only
exit /b %errorlevel%
