@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if not exist "error\" mkdir "error" || exit /b 1
set "ERROR_LOG=error\server-error.log"
call "%~dp0init.bat" --run-server 2>>"%ERROR_LOG%"
exit /b %errorlevel%
