@echo off
REM Double-click this file to start the landslide susceptibility dashboard.
REM Extra arguments are passed to streamlit, e.g.  start_demo.bat --server.port 8502
cd /d "%~dp0"

if not exist ".venv\Scripts\streamlit.exe" (
  echo.
  echo  Virtual environment not found in .venv
  echo  Create it first:
  echo    python -m venv .venv
  echo    .venv\Scripts\python.exe -m pip install -r requirements.txt
  echo.
  pause
  exit /b 1
)

echo.
echo  Starting the Landslide Susceptibility dashboard...
echo  The browser should open at http://localhost:8501
echo  (give it 10-20 seconds on the first load)
echo.
echo  Keep this window open while presenting. Press Ctrl+C to stop.
echo.

".venv\Scripts\streamlit.exe" run "app\dashboard.py" --browser.gatherUsageStats false %*

echo.
echo  Dashboard stopped.
pause
