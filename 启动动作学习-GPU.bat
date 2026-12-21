@echo off
setlocal
set "MIRROR_TRACE=0"
cd /d "%~dp0backend"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
if not defined SETS_GPU_PYTHON set "SETS_GPU_PYTHON=python"
"%SETS_GPU_PYTHON%" --version >nul 2>&1
if errorlevel 1 goto missing
if not exist "models\yolo26x-pose.pt" goto missing
"%SETS_GPU_PYTHON%" -c "import socket,sys;s=socket.socket();sys.exit(s.connect_ex(('127.0.0.1',8773))==0)"
if errorlevel 1 (
  echo Port 8773 is already occupied. Close the previous session first.
  pause
  exit /b 1
)
start "SETS GPU - Ctrl+C to stop" cmd /k ""%SETS_GPU_PYTHON%" main.py --gpu --weights models\yolo26x-pose.pt --port 8773"
"%SETS_GPU_PYTHON%" tools\wait_ready.py http://127.0.0.1:8773/api/health 120
if errorlevel 1 (
  pause
  exit /b 1
)
start "" "http://127.0.0.1:8773/"
exit /b 0
:missing
echo GPU environment or local weights missing. See README.md.
pause
exit /b 1
