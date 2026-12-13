@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
set "PYTHONIOENCODING=utf-8"
set "INSTALLED_PYTHON=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if exist "%INSTALLED_PYTHON%" (
    set PYTHON_COMMAND="%INSTALLED_PYTHON%"
    goto launch
)
py -3 -c "import sys; sys.exit(sys.version_info < (3, 10) or sys.prefix != sys.base_prefix)" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_COMMAND=py -3"
    goto launch
)
python -c "import sys; sys.exit(sys.version_info < (3, 10) or sys.prefix != sys.base_prefix)" >nul 2>&1
if not errorlevel 1 (
    set "PYTHON_COMMAND=python"
    goto launch
)

if /i "%~1"=="--run-server" (
    echo Run config\init.bat to install Python before starting the server. >&2
    exit /b 1
)
if /i "%~1"=="--stop-server" exit /b 0
if /i "%~1"=="--stop-ollama" exit /b 0
if /i "%~1"=="--stop-all" exit /b 0
where winget >nul 2>&1 || (
    echo Install Python 3.10 or newer, or enable WinGet to install it automatically. >&2
    exit /b 1
)
winget install --id Python.Python.3.12 --exact --source winget --scope user --accept-source-agreements --accept-package-agreements || exit /b 1
set PYTHON_COMMAND="%INSTALLED_PYTHON%"

:launch
if "%~1"=="" (
    %PYTHON_COMMAND% -B config\init_app.py --prepare-server
    exit /b
)
%PYTHON_COMMAND% -u -B config\init_app.py %*
exit /b %errorlevel%
