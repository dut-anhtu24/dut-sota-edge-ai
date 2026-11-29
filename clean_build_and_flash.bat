@echo off
chcp 65001 >nul
echo ==========================================================
echo  DUT SOTA EDGE AI - ERASE, BUILD VA FLASH TOAN BO KIT BTC
echo ==========================================================
echo.

cd /d "%~dp0"

echo [1/3] Dang xoa sach du lieu cu tren kit (Erase Flash)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0erase_flash.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [LOI] Xoa flash that bai! Kiem tra day cap va cong COM.
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo [2/3] Dang bien dich lai toan bo firmware (Build)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_build.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [LOI] Bien dich that bai!
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo [3/3] Dang nap firmware vua build vao kit BTC...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0flash_esp.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [LOI] Nap firmware that bai!
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo ==========================================================
echo  [HOAN THANH] DA XOA, BUILD VA NAP MOI 100% THANH CONG!
echo ==========================================================
pause
