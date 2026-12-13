@echo off
rem Double-click to run the real-camera feature check.
rem The recording is saved to backend\recordings\check.jsonl (ignored by git)
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0backend"
echo ==========================================================
echo   AI Fitness Mirror - real-camera feature check
echo   keys:  q quit    m mirror    r reset    p print    space pause
echo ==========================================================
python tools\feature_debug.py --record recordings\check.jsonl %*
echo.
pause
