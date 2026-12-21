@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Creating environment...
  python -m venv .venv
  if errorlevel 1 goto error
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto error
.venv\Scripts\python.exe app.py
if errorlevel 1 goto error
exit /b
:error
echo An error occurred. See details above.
pause
