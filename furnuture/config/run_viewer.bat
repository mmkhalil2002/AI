@echo off
setlocal
set "ROOT=%~dp0.."
rem Parse KEY=VALUE settings as data; never execute the file as a batch script.
for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%ROOT%\config\.common-env") do (
  if "%%A"=="LANGUAGE" set "LANGUAGE=%%B"
  if "%%A"=="MODELS_DIR" set "MODELS_DIR=%%B"
)
if not defined MODELS_DIR set "MODELS_DIR=models"
set "MODELS_PATH=%MODELS_DIR%"
if not "%MODELS_DIR:~1,1%"==":" set "MODELS_PATH=%ROOT%\%MODELS_DIR%"
if not exist "%ROOT%\.venv\Scripts\python.exe" (
  echo Virtual environment not found. Run config\install.bat first.
  exit /b 1
)
"%ROOT%\.venv\Scripts\python.exe" "%ROOT%\python\furnature-viewer.py" "%MODELS_PATH%"
exit /b %errorlevel%

