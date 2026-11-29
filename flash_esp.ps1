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
    Write-Host " [DUT SOTA EDGE AI] NAP FIRMWARE VAO KIT THI DAU CUA BTC   " -ForegroundColor Yellow
    Write-Host " Cong COM nhan dien: $Port" -ForegroundColor Green
    Write-Host "==========================================================" -ForegroundColor Cyan

    if ($Erase) {
        Write-Host "[1/2] DANG XOA TOAN BO DU LIEU FLASH (ERASE FLASH)..." -ForegroundColor Magenta
        & $py -m esptool --chip esp32s3 -p $Port erase_flash
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[LOI] Xoa flash that bai. Kiem tra cong ket noi." -ForegroundColor Red
            return
        }
        Write-Host "[OK] Da xoa sach du lieu cu! Tiep tuc nap firmware..." -ForegroundColor Green
    }

    Write-Host "[2/2] DANG NAP FIRMWARE VAO FLASH..." -ForegroundColor Cyan
    & $py -m esptool --chip esp32s3 -p $Port -b 460800 --before default_reset --after hard_reset write_flash --flash_mode dio --flash_size detect --flash_freq 80m 0x0 bootloader/bootloader.bin 0x8000 partition_table/partition-table.bin 0x10000 esp32s3_infer.bin

    if ($LASTEXITCODE -eq 0) {
        Write-Host ""
        Write-Host "==========================================================" -ForegroundColor Green
        Write-Host " [THANH CONG] DA NAP XONG FIRMWARE VAO KIT CUA BTC!       " -ForegroundColor Green
        Write-Host " ESP32-S3 dang khoi dong lai. Bam nut RST neu can.        " -ForegroundColor Green
        Write-Host "==========================================================" -ForegroundColor Green
    } else {
        Write-Host ""
        Write-Host "[LOI] Nap firmware that bai. Kiem tra lai day cap hoac cong COM." -ForegroundColor Red
    }
}
finally {
    Pop-Location
}
