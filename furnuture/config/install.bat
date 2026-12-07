@echo off
setlocal
set "ROOT=%~dp0.."
set "VENV=%ROOT%\.venv"
rem Parse KEY=VALUE settings as data; never execute the file as a batch script.
for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%ROOT%\config\.common-env") do (
  if "%%A"=="LANGUAGE" set "LANGUAGE=%%B"
  if "%%A"=="MODELS_DIR" set "MODELS_DIR=%%B"
)
if not exist "%VENV%\Scripts\python.exe" (
  py -3 -m venv "%VENV%"
  if errorlevel 1 exit /b %errorlevel%
)
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b %errorlevel%
"%VENV%\Scripts\python.exe" -m pip install -r "%ROOT%\requirements.txt"
exit /b %errorlevel%
