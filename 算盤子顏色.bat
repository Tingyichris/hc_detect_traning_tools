@echo off
chcp 65001 >nul
cd /d "%~dp0pipeline"
set PYTHONUTF8=1
python colors.py
if errorlevel 1 pause
