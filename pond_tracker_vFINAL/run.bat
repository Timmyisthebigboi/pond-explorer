@echo off
echo ========================================
echo   Starting Pond Species Tracker
echo ========================================
echo.
echo Make sure best.pt is in this folder!
echo.
cd /d %~dp0

echo Installing required packages...
python -m pip install -r requirements.txt -q --no-warn-script-location

echo.
echo Opening browser...
start http://127.0.0.1:8000

echo Starting website...
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload

pause
