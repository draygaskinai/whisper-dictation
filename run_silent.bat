@echo off
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
venv\Scripts\pythonw.exe -u dictate.py >> dictate.log 2>&1
