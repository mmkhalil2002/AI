@echo off
setlocal
rem Run updates from the repository root, regardless of the current directory.
cd /d "%~dp0.."

where git >nul 2>&1
if errorlevel 1 (
    echo Git is required to download software updates.
    exit /b 1
)

rem Do not overwrite tracked local work; commit or stash it before updating.
git diff --quiet
if errorlevel 1 goto local_changes
git diff --cached --quiet
if errorlevel 1 goto local_changes

rem Only accept a fast-forward update so this script never creates a merge commit.
git pull --ff-only
if errorlevel 1 (
    echo Update failed. Check the Git remote, network connection, or local changes.
    exit /b 1
)

rem Refresh the Windows runtime packages and desktop shortcut from the updated source.
call "%~dp0install-windows.bat"
if errorlevel 1 exit /b 1

echo Windows software update completed.
exit /b 0

:local_changes
echo Tracked local changes were found. Commit or stash them before updating.
exit /b 1
