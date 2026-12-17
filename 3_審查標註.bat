@echo off
chcp 65001 >nul
cd /d "%~dp0pipeline"
set "PY=C:\Python314\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" label_server.py %*
echo.
pause
