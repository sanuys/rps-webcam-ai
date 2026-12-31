@echo off
cd /d "%~dp0"
.venv\Scripts\python.exe src\server.py --open
pause
