@echo off
rem Letstalk in Bangla (BdSL). Extra options are passed on, e.g.  run_bn.bat --user me --learn
cd /d "%~dp0"
".venv\Scripts\python.exe" app.py --lang bn %*
if errorlevel 1 pause
