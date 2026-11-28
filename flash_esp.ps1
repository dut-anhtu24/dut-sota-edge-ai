Set-Location "D:\CODE\EDGE AI CHALLENGE\edge-ai-challenge-2026-baseline\build"
$py = "C:\Espressif\tools\python\v5.3.6\venv\Scripts\python.exe"

Write-Host "Flashing Model (5) to ESP32-S3 on COM3..."
& $py -m esptool --chip esp32s3 -p COM3 -b 460800 --before default_reset --after hard_reset write_flash --flash_mode dio --flash_size 4MB --flash_freq 80m 0x0 bootloader/bootloader.bin 0x8000 partition_table/partition-table.bin 0x10000 esp32s3_infer.bin
