@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
rem One-click environment: find Python 3.10+ and hand over to setup_env.py, which creates
rem .venv and installs every dependency. Progress and failure messages come from setup_env.py.
rem KEEP THIS FILE ASCII-ONLY: under chcp 65001 cmd mis-parses multi-byte text in .bat files.
set "PYCMD="
py -3.12 -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>nul && set "PYCMD=py -3.12"
if not defined PYCMD py -3.11 -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>nul && set "PYCMD=py -3.11"
if not defined PYCMD py -3.13 -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>nul && set "PYCMD=py -3.13"
if not defined PYCMD py -3 -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>nul && set "PYCMD=py -3"
if not defined PYCMD python -c "import sys; raise SystemExit(sys.version_info < (3, 10))" >nul 2>nul && set "PYCMD=python"
if not defined PYCMD (
  echo [ERROR] Python 3.10 or newer was not found.
  echo         Install it from https://www.python.org/downloads/
  echo         On Windows tick "Add python.exe to PATH", then reopen this window and retry.
  if not defined WALLSTREET_BOOTSTRAP pause
  exit /b 1
)
%PYCMD% setup_env.py
if errorlevel 1 (
  echo.
  echo [ERROR] Environment setup failed, see the messages above.
  if not defined WALLSTREET_BOOTSTRAP pause
  exit /b 1
)
if not defined WALLSTREET_BOOTSTRAP pause
endlocal
