@echo off
rem Offline SOVERIS launcher: UI opens with manual training; use --train-on-start to opt in.
setlocal
cd /d "%~dp0"
set SKYRUN_BACKEND=bullet
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m soveris %*
  goto finished
)
where python >nul 2>&1
if not errorlevel 1 (
  python -m soveris %*
  goto finished
)
where py >nul 2>&1
if not errorlevel 1 (
  py -3 -m soveris %*
  goto finished
)
echo No local Python found. Expected .venv\Scripts\python.exe or Python on PATH.
echo No packages are installed or downloaded automatically.
pause
exit /b 1
:finished
if errorlevel 1 pause
endlocal
