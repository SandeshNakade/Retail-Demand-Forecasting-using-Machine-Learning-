@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" (
  call ".venv\Scripts\activate.bat"
) else if exist ".venv-1\Scripts\activate.bat" (
  call ".venv-1\Scripts\activate.bat"
) else (
  echo No local virtual environment found.
  echo Create one or adjust the batch file to point to the correct venv.
  pause
  exit /b 1
)
python server.py
