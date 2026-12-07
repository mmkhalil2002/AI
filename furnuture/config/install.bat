@echo off
setlocal
set "ROOT=%~dp0.."
rem Parse KEY=VALUE settings as data; never execute the file as a batch script.
for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%ROOT%\config\.common-env") do (
  if "%%A"=="LANGUAGE" set "LANGUAGE=%%B"
  if "%%A"=="MODELS_DIR" set "MODELS_DIR=%%B"
)
set "PYTHON_CMD="
py -3 -c "import sys" >nul 2>&1
if not errorlevel 1 set "PYTHON_CMD=py -3"
if not defined PYTHON_CMD (
  python -c "import sys" >nul 2>&1
  if not errorlevel 1 set "PYTHON_CMD=python"
)
if not defined PYTHON_CMD (
  echo Python 3 was not found. Install Python 3.12+ and enable Add Python to PATH, then run this script again.
  exit /b 1
)
%PYTHON_CMD% -m pip install --upgrade pip
if errorlevel 1 exit /b %errorlevel%
%PYTHON_CMD% -m pip install -r "%ROOT%\requirements.txt"
exit /b %errorlevel%
