@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
set "PYTHON_BIN=%SCRIPT_DIR%.venv\Scripts\python.exe"
set "JOB_FILE=%SCRIPT_DIR%musescore_omr_job.json"
set "STATUS_FILE=%SCRIPT_DIR%musescore_omr_status.json"

if not exist "%PYTHON_BIN%" (
    echo {"status":"error","stage":"missing_venv","message":"Local .venv not found. Double-click install_windows.bat first."} > "%STATUS_FILE%"
    exit /b 1
)

"%PYTHON_BIN%" "%SCRIPT_DIR%omr_worker.py" --job-file "%JOB_FILE%"


