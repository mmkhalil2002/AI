@echo off
setlocal
set "ROOT=%~dp0.."
set "PYTHON_CMD="

py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PYTHON_CMD=py -3"
if not defined PYTHON_CMD (
  python -c "import sys" >nul 2>&1
  if not errorlevel 1 set "PYTHON_CMD=python"
)
if not defined PYTHON_CMD (
  where winget >nul 2>&1
  if errorlevel 1 (
    echo Python 3.12+ was not found and winget is unavailable.
    echo Install Python 3.12+ from https://www.python.org/downloads/ and enable Add Python to PATH.
    exit /b 1
  )
  echo Installing Python 3.12 with winget...
  winget install --exact --id Python.Python.3.12 --accept-package-agreements --accept-source-agreements
  if errorlevel 1 exit /b %errorlevel%
  py -3 -c "import sys" >nul 2>&1
  if not errorlevel 1 set "PYTHON_CMD=py -3"
)
if not defined PYTHON_CMD (
  echo Python was installed, but this terminal cannot find it yet.
  echo Close this terminal, open a new Command Prompt, then run config\init_windows.bat again.
  exit /b 1
)

%PYTHON_CMD% -m pip install --upgrade pip
if errorlevel 1 exit /b %errorlevel%
%PYTHON_CMD% -m pip install -r "%ROOT%\requirements.txt"
if errorlevel 1 exit /b %errorlevel%
echo Setup complete. Start the viewer with config\run_viewer.bat.
exit /b 0
