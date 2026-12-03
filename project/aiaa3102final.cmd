@echo off
setlocal
set "PYTHONUTF8=1"
python -B "%~dp0run_project.py" %*
exit /b %ERRORLEVEL%
