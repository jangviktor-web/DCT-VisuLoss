@echo off
title WuSun Compress
cd /d "%~dp0"

python --version >/dev/null 2>&1
if %errorlevel% neq 0 (
    python3 --version >/dev/null 2>&1
    if %errorlevel% neq 0 (
        echo.
        echo [ERROR] Python not found!
        echo Install Python 3.8+ and add to PATH.
        pause
        exit /b 1
    )
    set PY=python3
) else (
    set PY=python
)

echo Starting DCT Compressor...
%PY% "%~dp0dct_compressor.py"
if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Failed to start.
    pause
)
