@echo off
cd /d "%~dp0"

set "TEMP=d:\temp\"
set "TMP=d:\temp\"
set "TMPDIR=d:\temp\"
if not exist "d:\temp" mkdir "d:\temp" || (
    echo Cannot create temp directory: d:\temp
    pause
    exit /b 1
)

if not exist venv\Scripts\activate.bat (
    echo venv not found. Run setup.cmd first.
    pause
    exit /b 1
)

call venv\Scripts\activate.bat
echo venv active: %VIRTUAL_ENV%
echo temp dir: %TEMP%
cmd /k
