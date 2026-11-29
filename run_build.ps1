$idf_tools = @(
    "C:\Espressif\tools\xtensa-esp-elf\esp-13.2.0_20250707\xtensa-esp-elf\bin",
    "C:\Espressif\tools\ninja\1.12.1",
    "C:\Espressif\tools\cmake\3.30.2\bin",
    "C:\Espressif\tools\python\v5.3.6\venv\Scripts",
    "C:\Espressif\tools\idf-exe\1.0.3",
    "C:\Espressif\tools\ccache\4.12.1\ccache-4.12.1-windows-x86_64"
)
$env:PATH = ($idf_tools -join ";") + ";" + $env:PATH
$env:IDF_PATH = "C:\esp\v5.3.6\esp-idf"
$env:IDF_TOOLS_PATH = "C:\Espressif\tools"
$env:IDF_PYTHON_ENV_PATH = "C:\Espressif\tools\python\v5.3.6\venv"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $scriptDir
try {
    Write-Host "Building firmware with idf.py..."
    & python "$env:IDF_PATH\tools\idf.py" build
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[SUCCESS] Firmware build completed!"
        Get-Item (Join-Path $scriptDir "build\esp32s3_infer.bin") -ErrorAction SilentlyContinue | Select-Object Name, Length, LastWriteTime
    } else {
        Write-Host "[ERROR] Build failed with exit code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}
