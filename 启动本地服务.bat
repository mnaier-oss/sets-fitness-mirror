@echo off
rem AI Fitness Mirror - start the local service and open the page.
rem The service (FastAPI + YOLO pose model, CPU) runs in its own window so its logs stay visible.
rem Stop the service by closing that window or pressing Ctrl+C in it.
setlocal
chcp 65001 >nul
cd /d "%~dp0backend"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set HOST=127.0.0.1
set PORT=8765

echo ==========================================
echo   AI Fitness Mirror
echo   page:   http://%HOST%:%PORT%/
echo   stop:   close the server window (or Ctrl+C in it)
echo ==========================================
echo.

python -c "import urllib.request,sys;sys.exit(0 if urllib.request.urlopen('http://%HOST%:%PORT%/api/health',timeout=2).status==200 else 1)" >nul 2>&1
if not errorlevel 1 (
    echo The service is already running. Opening the page...
    start "" "http://%HOST%:%PORT%/"
    exit /b 0
)

where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH. Install Python 3 and try again.
    pause
    exit /b 1
)

start "AI Fitness Mirror - server (logs)" cmd /k "python main.py --host %HOST% --port %PORT%"
echo Waiting for the model to load and warm up (usually 5-15 seconds)...
python tools\wait_ready.py http://%HOST%:%PORT%/api/health 120
if errorlevel 1 (
    echo.
    echo [ERROR] The service did not become ready. Read the server window for the reason.
    pause
    exit /b 1
)
start "" "http://%HOST%:%PORT%/"
exit /b 0
