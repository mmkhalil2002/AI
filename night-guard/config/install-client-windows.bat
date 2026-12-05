@echo off
setlocal EnableExtensions

for %%I in ("%~dp0..") do set "SOURCE_ROOT=%%~fI"

echo Night Guard client installation
set /p "INSTALL_DRIVE=Enter the destination drive letter (for example C or D): "
set "INSTALL_DRIVE=%INSTALL_DRIVE::=%"
if not defined INSTALL_DRIVE (
    echo A drive letter is required. 1>&2
    exit /b 1
)
if not "%INSTALL_DRIVE:~1,1%"=="" (
    echo Enter one drive letter, such as C or D. 1>&2
    exit /b 1
)
if not exist "%INSTALL_DRIVE%:\" (
    echo Drive %INSTALL_DRIVE%: is unavailable. 1>&2
    exit /b 1
)

set "INSTALL_ROOT=%INSTALL_DRIVE%:\NightGuard"
if /I "%SOURCE_ROOT%"=="%INSTALL_ROOT%" (
    echo The selected destination is already the source folder.
    set "INSTALL_ROOT=%SOURCE_ROOT%"
) else (
    if not exist "%INSTALL_ROOT%" (
        mkdir "%INSTALL_ROOT%"
        if errorlevel 1 (
            echo Could not create %INSTALL_ROOT%. 1>&2
            exit /b 1
        )
    )

    robocopy "%SOURCE_ROOT%\config" "%INSTALL_ROOT%\config" /E /XF *.pyc
    if errorlevel 8 (
        echo Could not copy the config files. 1>&2
        exit /b 1
    )
    robocopy "%SOURCE_ROOT%\python" "%INSTALL_ROOT%\python" /E /XD __pycache__ /XF *.pyc server.env
    if errorlevel 8 (
        echo Could not copy the client files. 1>&2
        exit /b 1
    )
    if not exist "%INSTALL_ROOT%\python\client.env" if exist "%SOURCE_ROOT%\python\client.env" copy /Y "%SOURCE_ROOT%\python\client.env" "%INSTALL_ROOT%\python\client.env" >nul
)

echo Installing Night Guard client in "%INSTALL_ROOT%"...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%INSTALL_ROOT%\config\init-client-windows.ps1"
if errorlevel 1 (
    echo Client setup failed. Files were left in "%INSTALL_ROOT%" so setup can be rerun. 1>&2
    exit /b 1
)

echo Night Guard client installation complete.
echo Installed at: %INSTALL_ROOT%
echo Desktop shortcut: Night Guard Client
exit /b 0
