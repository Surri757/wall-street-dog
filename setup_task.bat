@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Register the weekday 15:10 scheduled task that runs run_daily.bat (review + calibration +
rem research cache + vane shadow collection). Snapshots are only accepted after the 15:05
rem close protection. A confirmation prompt or "Run as administrator" may be required.
rem KEEP THIS FILE ASCII-ONLY: under chcp 65001 cmd mis-parses multi-byte text in .bat files.
schtasks /create /tn "WallStreetDogDaily" /tr "\"%~dp0run_daily.bat\"" /sc weekly /d MON,TUE,WED,THU,FRI /st 15:10 /f
set "RC=%errorlevel%"
if "%RC%"=="0" (
  echo.
  echo [OK] Task registered: every trading day at 15:10. Log: out\auto.log
  echo Query : schtasks /query /tn "WallStreetDogDaily"
  echo Remove: schtasks /delete /tn "WallStreetDogDaily" /f
) else (
  echo.
  echo [ERROR] Registration failed. Right-click this script, "Run as administrator", then retry.
)
pause
