@echo off
rem Letstalk in English (ASL). Extra options are passed on, e.g.  run_en.bat --user me --learn
cd /d "%~dp0"
".venv\Scripts\python.exe" app.py --lang en %*
if errorlevel 1 pause
