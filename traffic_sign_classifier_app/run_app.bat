@echo off
title Traffic Sign Classification System
echo ========================================================
echo   Traffic Sign Classification System - Launcher
echo ========================================================
echo.

REM Verify that Python 3.13 is available (required for TensorFlow compatibility)
py -3.13 --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python 3.13 was not found on this system.
    echo TensorFlow requires Python 3.13 for this application.
    echo Please install Python 3.13 or activate a Python 3.13 virtual environment,
    echo then run: py -3.13 -m streamlit run app.py
    echo.
    pause
    exit /b 1
)

echo [INFO] Launching Streamlit server using Python 3.13...
py -3.13 -m streamlit run app.py
pause