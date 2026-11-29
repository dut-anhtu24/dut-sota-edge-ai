param(
    [string]$Port = "",
    [switch]$Erase = $false
)

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location "$scriptDir\build"

try {
    $py = "C:\Espressif\tools\python\v5.3.6\venv\Scripts\python.exe"
    if (-not (Test-Path $py)) {
        $py = "python"
    }

    if (-not $Port) {
        # Tự động quét cổng COM đang cắm vào máy (COM3 CH343 hoặc COM4 USB-JTAG)
        $ports = Get-PnpDevice -Class Ports -ErrorAction SilentlyContinue | Where-Object { $_.Status -eq "OK" }
        foreach ($p in $ports) {
            if ($p.FriendlyName -match '\((COM\d+)\)') {
                $Port = $Matches[1]
                break
            }
        }
    }

    if (-not $Port) {
        $Port = "COM4"
    }

    Write-Host "==========================================================" -ForegroundColor Cyan
    Write-Host " [DUT SOTA EDGE AI] NẠP FIRMWARE VÀO KIT THI ĐẤU CỦA BTC  " -ForegroundColor Yellow
    Write-Host " Cổng COM nhận diện: $Port" -ForegroundColor Green
    Write-Host "==========================================================" -ForegroundColor Cyan

    if ($Erase) {
        Write-Host ">>> ĐANG XÓA TOÀN BỘ DỮ LIỆU CŨ TRONG FLASH (ERASE FLASH)... <<<" -ForegroundColor Magenta
        & $py -m esptool --chip esp32s3 -p $Port erase_flash
        if ($LASTEXITCODE -ne 0) {
            Write-Host ">>> [LỖI] Xóa flash thất bại. Kiểm tra cổng kết nối. <<<" -ForegroundColor Red
            return
        }
        Write-Host ">>> [OK] Đã xóa sạch toàn bộ dữ liệu cũ! Tiếp tục nạp firmware... <<<" -ForegroundColor Green
    }

    & $py -m esptool --chip esp32s3 -p $Port -b 460800 --before default_reset --after hard_reset write_flash --flash_mode dio --flash_size detect --flash_freq 80m 0x0 bootloader/bootloader.bin 0x8000 partition_table/partition-table.bin 0x10000 esp32s3_infer.bin

    if ($LASTEXITCODE -eq 0) {
        Write-Host ""
        Write-Host ">>> [THÀNH CÔNG] ĐÃ NẠP XONG FIRMWARE VÀO KIT CỦA BTC! <<<" -ForegroundColor Green
        Write-Host ">>> ESP32-S3 đang khởi động lại. Bấm nút RST nếu cần.   <<<" -ForegroundColor Green
    } else {
        Write-Host ""
        Write-Host ">>> [LỖI] Nạp firmware thất bại. Kiểm tra lại dây cáp hoặc cổng COM. <<<" -ForegroundColor Red
    }
}
finally {
    Pop-Location
}
