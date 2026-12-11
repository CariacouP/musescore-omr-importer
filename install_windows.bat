@echo off
setlocal enabledelayedexpansion

cd /d "%~dp0"
echo === MuseScore 4 OMR Importer — Windows Installer ===

where uv >nul 2>nul
if %errorlevel% neq 0 (
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
)

where uv >nul 2>nul
if %errorlevel% neq 0 (
    echo [1/3] Installing uv ^(manages standalone Python 3.11 automatically^)...
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
)

echo [2/3] Creating local Python 3.11 environment ^(.venv^)...
uv venv .venv --python 3.11
if %errorlevel% neq 0 (
    echo ERROR: Failed to create .venv.
    pause
    exit /b 1
)

echo [3/3] Installing OMR engine ^(homr^) and PDF dependencies...
set UV_HTTP_TIMEOUT=300
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
if %errorlevel% neq 0 (
    echo ERROR: Failed to install dependencies. Check your internet connection and retry.
    pause
    exit /b 1
)

echo.
echo Installation complete!
echo Open MuseScore 4 -^> Plugins -^> Manage Plugins -^> Enable "OMR Importer (PDF / Image)".
pause
