@echo off
cd /d "%~dp0pipeline"
if exist "C:\Python314\pythonw.exe" (start "" "C:\Python314\pythonw.exe" app.py) else (start "" pythonw app.py)
