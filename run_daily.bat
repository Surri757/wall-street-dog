@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
rem Output directory: WSD_OUT_DIR (scheduled task/service deployment) overrides default out.
if not defined WSD_OUT_DIR set "WSD_OUT_DIR=out"
if not exist "%WSD_OUT_DIR%" mkdir "%WSD_OUT_DIR%"
rem Interpreter selection: 1) local_python.bat  2) .venv (only if complete)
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
  call setup.bat >> "%WSD_OUT_DIR%\setup_env.log" 2>&1
)
if not defined PY if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY (
  echo [%date% %time%] [ERROR] environment not ready: dependency install failed, all steps skipped. See out\setup_env.log >> "%WSD_OUT_DIR%\auto.log"
  exit /b 1
)
rem final gate: deps must be complete, otherwise scripts die at import
"%PY%" envcheck.py >> "%WSD_OUT_DIR%\auto.log" 2>&1
if errorlevel 1 (
  echo [%date% %time%] [ERROR] environment not ready: deps incomplete for %PY%, all steps skipped >> "%WSD_OUT_DIR%\auto.log"
  exit /b 1
)
rem log rotation: over 1MB -> move to .old (keep one previous copy)
if exist "%WSD_OUT_DIR%\auto.log" (
  for %%F in ("%WSD_OUT_DIR%\auto.log") do if %%~zF gtr 1048576 move /y "%WSD_OUT_DIR%\auto.log" "%WSD_OUT_DIR%\auto.log.old"
)
set "RC=0"
rem daily after-close review + incremental calibration + research cache rolling
"%PY%" main.py >> "%WSD_OUT_DIR%\auto.log" 2>&1
if not "%ERRORLEVEL%"=="0" set "RC=1"
"%PY%" calibrate.py >> "%WSD_OUT_DIR%\auto.log" 2>&1
if not "%ERRORLEVEL%"=="0" set "RC=1"
"%PY%" research_scan.py --update >> "%WSD_OUT_DIR%\auto.log" 2>&1
if not "%ERRORLEVEL%"=="0" set "RC=1"
rem vane/premium daily shadow collection (own log + heartbeat; failures isolated)
if not exist "%WSD_OUT_DIR%\research\vane\automation\logs" mkdir "%WSD_OUT_DIR%\research\vane\automation\logs"
"%PY%" vane_premium_daily.py >> "%WSD_OUT_DIR%\research\vane\automation\logs\run_daily_hook.log" 2>&1
if not "%ERRORLEVEL%"=="0" set "RC=1"
rem any failed step -> non-zero exit, so Task Scheduler's last result reflects reality
endlocal & exit /b %RC%
