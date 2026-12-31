@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Not installed yet. Run these two commands in this folder first:
  echo   py -3.14 -m venv .venv
  echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
  pause
  exit /b 1
)
.venv\Scripts\python.exe src\server.py --open
pause
