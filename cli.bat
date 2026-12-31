@echo off
title DCT VisuLoss CLI
cd /d "%~dp0"

python --version >/dev/null 2>&1
if %errorlevel% neq 0 (
    python3 --version >/dev/null 2>&1
    if %errorlevel% neq 0 (
        echo Python not found!
        pause
        exit /b 1
    )
    set PY=python3
) else (
    set PY=python
)

echo.
echo DCT Compressor - CLI Mode
echo Usage: python dct_compressor.py --smart [image_path] [output]
echo        python dct_compressor.py [image_path] [quality] [output]
echo.
set /p INPUT="Image path: "
set /p QUALITY="Quality (1-100, default 75): "
if "%QUALITY%"=="" set QUALITY=75
%PY% "%~dp0dct_compressor.py" "%INPUT%" %QUALITY%
pause
