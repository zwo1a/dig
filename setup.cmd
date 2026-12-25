cd /d "%~dp0"

if not exist venv\Scripts\python.exe (
    echo [1/2] creating venv ...
    python -m venv venv || goto :err
) else (
    echo [1/2] venv exists, skip
)

echo [2/2] installing requirements ...
venv\Scripts\python -m pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/ || goto :err

echo.
echo Done. Run shell.cmd to open a shell with the venv active.
pause
exit /b 0

:err
echo.
echo Failed. Check that Python 3.12+ is on PATH.
pause
exit /b 1
