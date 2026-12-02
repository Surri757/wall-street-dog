@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not exist out mkdir out
rem log rotation: over 1MB -> move to .old (keep one previous copy)
if exist out\auto.log (
  for %%F in (out\auto.log) do if %%~zF gtr 1048576 move /y out\auto.log out\auto.log.old
)
rem Interpreter selection, same as work.bat: 1) local_python.bat  2) .venv (only if complete)
rem 3) python on PATH (only if complete)  4) bootstrap. A scheduled task has no conda
rem activation, so PATH's python may not be the one you see in a terminal.
rem KEEP THIS FILE ASCII-ONLY: cmd mis-parses multi-byte text in .bat files under chcp 65001.
set "PY="
if exist "local_python.bat" call "local_python.bat"
if not defined PY if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" envcheck.py >nul 2>nul && set "PY=.venv\Scripts\python.exe"
)
if not defined PY python envcheck.py >nul 2>nul && set "PY=python"
if not defined PY (
  set "WALLSTREET_BOOTSTRAP=1"
  call setup.bat >> "out\setup_env.log" 2>&1
)
if not defined PY if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
  echo [%date% %time%] [ERROR] environment not ready: dependency install failed, all steps skipped. See out\setup_env.log >> out\auto.log
  exit /b 1
)
rem final gate: deps must be complete, otherwise the four scripts each die at import
"%PY%" envcheck.py >> out\auto.log 2>&1
if errorlevel 1 (
  echo [%date% %time%] [ERROR] environment not ready: deps incomplete for %PY%, all steps skipped >> out\auto.log
  exit /b 1
)
set "RC=0"
rem daily after-close review + incremental calibration + research cache rolling
"%PY%" main.py >> out\auto.log 2>&1 || set "RC=1"
"%PY%" calibrate.py >> out\auto.log 2>&1 || set "RC=1"
"%PY%" research_scan.py --update >> out\auto.log 2>&1 || set "RC=1"
rem vane/premium daily shadow collection (own log + heartbeat; failures isolated);
rem see the README under out\research\vane\automation\
if not exist "out\research\vane\automation\logs" mkdir "out\research\vane\automation\logs"
"%PY%" vane_premium_daily.py >> out\research\vane\automation\logs\run_daily_hook.log 2>&1 || set "RC=1"
rem any failed step -> non-zero exit, so the Task Scheduler's last-result reflects reality
endlocal & exit /b %RC%
