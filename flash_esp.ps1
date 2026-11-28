param(
    [string]$Port = ""
)

Set-Location "D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline\build"
$py = "C:\Espressif\tools\python\v5.3.6\venv\Scripts\python.exe"

if (-not $Port) {
    # Auto-detect COM port (check COM4 native USB or COM3 CH343)
    $ports = Get-PnpDevice -Class Ports | Where-Object { $_.Status -eq "OK" }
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

Write-Host "Flashing newly compiled firmware to ESP32-S3 on $Port..."
& $py -m esptool --chip esp32s3 -p $Port -b 460800 --before default_reset --after hard_reset write_flash --flash_mode dio --flash_size 4MB --flash_freq 80m 0x0 bootloader/bootloader.bin 0x8000 partition_table/partition-table.bin 0x10000 esp32s3_infer.bin
