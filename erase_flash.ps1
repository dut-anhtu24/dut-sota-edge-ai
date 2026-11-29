param(
    [string]$Port = ""
)

$py = "C:\Espressif\tools\python\v5.3.6\venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    $py = "python"
}

if (-not $Port) {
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
Write-Host " [DUT SOTA EDGE AI] XOA SACH DU LIEU KIT THI DAU (ERASE)   " -ForegroundColor Yellow
Write-Host " Cong COM nhan dien: $Port" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Cyan

& $py -m esptool --chip esp32s3 -p $Port erase_flash

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "==========================================================" -ForegroundColor Green
    Write-Host " [THANH CONG] DA XOA SACH 100% FLASH CUA KIT THI DAU!     " -ForegroundColor Green
    Write-Host " Kit da tro ve trang thai xuat xuong nhu moi.             " -ForegroundColor Green
    Write-Host "==========================================================" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "[LOI] Xoa flash that bai. Kiem tra lai cong COM." -ForegroundColor Red
}
