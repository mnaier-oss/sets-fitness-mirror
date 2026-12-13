@echo off
rem Double-click to replay backend\recordings\demo_synthetic.jsonl and show the curves,
rem or drag any recording (.jsonl) onto this file to replay that one instead.
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0backend"
if "%~1"=="" (
    set "RECORDING=recordings\demo_synthetic.jsonl"
    set "CURVES=recordings\demo_synthetic.png"
) else (
    set "RECORDING=%~1"
    set "CURVES=%~dpn1.png"
)
if not exist "%RECORDING%" (
    echo Recording not found: "%RECORDING%"
    echo Run the feature check first, or drag a .jsonl recording onto this file.
    goto :end
)
python tools\replay.py "%RECORDING%" --plot
if exist "%CURVES%" if not "%NO_OPEN%"=="1" start "" "%CURVES%"
:end
echo.
pause
