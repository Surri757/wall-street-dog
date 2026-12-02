@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
rem Interpreter selection, falling through level by level; each level must pass envcheck.py:
rem   1) local override local_python.bat (optional, git-ignored): set "PY=C:\full\path\python.exe"
rem   2) project .venv -- only if deps are complete; a half-built one is skipped
rem   3) python on PATH -- only if deps are complete
rem   4) otherwise: first run bootstraps the environment
rem KEEP THIS FILE ASCII-ONLY. Under chcp 65001 cmd mis-parses multi-byte text in .bat
rem files depending on byte layout: a line can be cut mid-way and its tail executed as a
rem command (2026-12-01). Chinese messages come from envcheck.py / setup_env.py instead.
set "PY="
if exist "local_python.bat" call "local_python.bat"
if defined PY if not exist "%PY%" (
  echo [ERROR] interpreter from local_python.bat does not exist: %PY%
  pause
  exit /b 1
)
if not defined PY if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" envcheck.py >nul 2>nul && set "PY=.venv\Scripts\python.exe"
)
if not defined PY python envcheck.py >nul 2>nul && set "PY=python"
if not defined PY (
  set "WALLSTREET_BOOTSTRAP="
  call setup.bat
)
if not defined PY if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
  echo [ERROR] environment setup failed. Try: python setup_env.py
  pause
  exit /b 1
)
rem final gate: wherever the interpreter came from, deps must be complete
"%PY%" envcheck.py
if errorlevel 1 (
  pause
  exit /b 1
)
"%PY%" work.py
endlocal
