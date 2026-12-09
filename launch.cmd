@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  python -m venv .venv
  if errorlevel 1 exit /b 1
)
if not exist ".venv\dependencies-ready" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 exit /b 1
  type nul > ".venv\dependencies-ready"
)
".venv\Scripts\python.exe" -m jevpaper.launch
