param(
    [string]$Port = ""
)

$py = "C:\Espressif\tools\python\v5.3.6\venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    $py = "python"
}

if (-not $Port) {
    # Tự động quét cổng COM đang cắm vào máy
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
Write-Host " [DUT SOTA EDGE AI] XÓA SẠCH DỮ LIỆU KIT THI ĐẤU (ERASE) " -ForegroundColor Yellow
Write-Host " Cổng COM nhận diện: $Port" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Cyan

& $py -m esptool --chip esp32s3 -p $Port erase_flash

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host ">>> [THÀNH CÔNG] ĐÃ XÓA SẠCH 100% FLASH CỦA KIT THI ĐẤU! <<<" -ForegroundColor Green
    Write-Host ">>> Kit đã trở về trạng thái xuất xưởng như mới.        <<<" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host ">>> [LỖI] Xóa flash thất bại. Kiểm tra lại cổng COM.    <<<" -ForegroundColor Red
}
