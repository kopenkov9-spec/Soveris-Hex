@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || python -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
".venv\Scripts\python.exe" -m soveris check || goto fail
echo SOVERIS Hex is ready. Run 00_SOVERIS.bat.
pause
exit /b 0
:fail
echo Installation failed. Check Python 3.12 and the package output above.
pause
exit /b 1
