@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
rem 输出目录：WSD_OUT_DIR（定时任务/服务化部署）优先，缺省 out —— 与 main/
rem calibrate/research_scan 的 outdir 解析同口径；日志也落同一棵树（复审#10：
rem 此前日志硬编码 out\auto.log，设了 WSD_OUT_DIR 时缓存/研究与日志分家）。
if not defined WSD_OUT_DIR set "WSD_OUT_DIR=out"
if not exist "%WSD_OUT_DIR%" mkdir "%WSD_OUT_DIR%"
rem 解释器选择同 work.bat：.venv → 系统 python → 自动装环境（无人值守，不暂停）
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY python -c "import importlib.util as u; raise SystemExit(0 if all(u.find_spec(m) for m in 'pandas numpy requests akshare baostock xgboost sklearn'.split()) else 1)" >nul 2>nul && set "PY=python"
if not defined PY (
  set "WALLSTREET_BOOTSTRAP=1"
  call setup.bat
  set "PY=.venv\Scripts\python.exe"
)
rem 日志轮转：超过 1MB 转存 .old（保留上一份），防止无限增长
if exist "%WSD_OUT_DIR%\auto.log" (
  for %%F in ("%WSD_OUT_DIR%\auto.log") do if %%~zF gtr 1048576 move /y "%WSD_OUT_DIR%\auto.log" "%WSD_OUT_DIR%\auto.log.old"
)
rem 每日收盘自动复盘 + 增量校准 + 研究缓存滚动（计划任务一键注册见 setup_task.bat）
rem 退出码汇总（复审#7）：此前顺序执行三步、无 errorlevel 检查，只要最后一步
rem 成功整个计划任务就以 0 结束 —— main.py 报告写失败的非零退出被掩盖。现在
rem 任一步非零即把 RC 置 1，末尾 exit /b %RC%（三步仍都跑，失败不互相阻断）。
rem 判据用「不等于 0」而非 if errorlevel 1（复审#6）：后者语义是 >=1，
rem sys.exit(-1) / Windows 异常退出码等负非零值会被漏掉，末步成功就仍以 0 结束。
set "RC=0"
"%PY%" main.py >> "%WSD_OUT_DIR%\auto.log" 2>&1
if not "%ERRORLEVEL%"=="0" set "RC=1"
"%PY%" calibrate.py >> "%WSD_OUT_DIR%\auto.log" 2>&1
if not "%ERRORLEVEL%"=="0" set "RC=1"
"%PY%" research_scan.py --update >> "%WSD_OUT_DIR%\auto.log" 2>&1
if not "%ERRORLEVEL%"=="0" set "RC=1"
endlocal & exit /b %RC%
