@echo off
chcp 65001 >nul
echo ==========================================================
echo  DUT SOTA EDGE AI - BUILD VA FLASH FIRMWARE KIT BTC
echo ==========================================================
echo.

cd /d "%~dp0"

echo [1/2] Kiem tra va bien dich firmware...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_build.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [LOI] Bien dich that bai!
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo [2/2] Dang nap firmware vao bo Kit ESP32-S3 cua BTC...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0flash_esp.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [LOI] Nap firmware that bai! Kiem tra day cap va cong COM.
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo ==========================================================
echo  [HOAN THANH] DA NAP THANH CONG TOAN BO FIRMWARE CHO BTC!
echo ==========================================================
pause
