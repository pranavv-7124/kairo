@echo off
cd /d "%~dp0"
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% --version >nul 2>nul || (echo Kairo needs Python 3.10 or newer: https://www.python.org/downloads/ & pause & exit /b 1)
if not exist .venv\Scripts\python.exe (
  echo Setting up Kairo, this happens once...
  %PY% -m venv .venv || (pause & exit /b 1)
)
.venv\Scripts\python -c "import cv2, numpy, websockets" 2>nul || .venv\Scripts\python -m pip install -q -r requirements.txt || (pause & exit /b 1)
.venv\Scripts\python -m kairo %*
pause
