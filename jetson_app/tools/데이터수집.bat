@echo off
rem DX1 data recorder. Works when copied to the Desktop (absolute paths).
rem The .venv pythonw.exe made by uv opens a console window that kills the app
rem when closed, so run the base interpreter's pythonw.exe (no console) with
rem the .venv packages on PYTHONPATH instead.
set "APP=C:\WORK\10. Jetson\jetson_app"
set "PYHOME="
if exist "%APP%\.venv\pyvenv.cfg" (
  for /f "usebackq tokens=1,* delims==" %%a in ("%APP%\.venv\pyvenv.cfg") do (
    if /i "%%a"=="home " for /f "tokens=*" %%c in ("%%b") do set "PYHOME=%%c"
  )
)
if not defined PYHOME goto missing
if not exist "%PYHOME%\pythonw.exe" goto missing
set "PYTHONPATH=%APP%\.venv\Lib\site-packages"
start "" "%PYHOME%\pythonw.exe" "%APP%\tools\data_recorder.py"
exit /b 0

:missing
echo Python for .venv not found. Run uv sync in "%APP%" first.
pause
exit /b 1
