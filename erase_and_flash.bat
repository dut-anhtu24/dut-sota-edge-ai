@echo off
chcp 65001 >nul
echo ==========================================================
echo  [DUT SOTA EDGE AI] XÓA SẠCH FLASH VÀ NẠP FIRMWARE KIT BTC
echo ==========================================================
echo.

cd /d "%~dp0"

echo [1/2] Dang xoa sach du lieu cu cua doi truoc do (Erase Flash)...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0erase_flash.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [LOI] Xoa flash that bai! Kiem tra ket noi day cap.
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo [2/2] Dang nap toan bo firmware vao Kit ESP32-S3 cua BTC...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0flash_esp.ps1"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [LOI] Nap firmware that bai!
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo ==========================================================
echo  [HOAN THANH] DA XOA CU VA NAP MOI THANH CONG CHO BTC!
echo ==========================================================
pause
