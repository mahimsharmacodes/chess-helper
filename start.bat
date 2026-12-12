@echo off
if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Run setup.bat first.
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\python.exe" "%~dp0chess_helper.py" %*
pause
