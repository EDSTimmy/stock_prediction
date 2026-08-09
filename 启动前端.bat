@echo off
chcp 65001 >nul
title 股票预测验证平台 - 前端启动器
echo ============================================
echo   股票预测验证平台 - 前端启动器
echo ============================================
echo.

cd /d "%~dp0"

REM ---- 优先激活 conda 环境 stock_prediction ----
set "USING_CONDA=0"
where conda >nul 2>&1
if %errorlevel%==0 (
    call conda activate stock_prediction >nul 2>&1
    if %errorlevel%==0 set "USING_CONDA=1"
)

if "%USING_CONDA%"=="1" (
    echo [OK] 已激活 conda 环境: stock_prediction
    python scripts\gradio_app.py
    goto :done
)

REM ---- 回退：检测可用 Python（块外执行，避免变量展开问题）----
set "PY="
if exist "C:\Users\Administrator\AppData\Local\Microsoft\WindowsApps\python3.10.exe" set "PY=C:\Users\Administrator\AppData\Local\Microsoft\WindowsApps\python3.10.exe"
if not defined PY (
    where python >nul 2>&1 && set "PY=python"
)

if not defined PY (
    echo [ERROR] 未找到可用的 Python 解释器，请检查安装。
    pause
    exit /b 1
)

echo [OK] 使用 Python: %PY%
"%PY%" scripts\gradio_app.py

:done
echo.
echo [INFO] 前端已退出。
pause
