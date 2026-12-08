$ErrorActionPreference = 'Stop'
$labRoot = Split-Path -Parent $PSScriptRoot
$labLocal = Join-Path $labRoot '.local'
$labBin = Join-Path $labLocal 'llama-b12977'
$labArchive = Join-Path $labLocal 'llama-b12977-bin-win-cpu-x64.zip'
New-Item -ItemType Directory -Force -Path $labLocal | Out-Null
if (-not (Test-Path -LiteralPath (Join-Path $labBin 'llama-server.exe'))) {
    Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/ggml-org/llama.cpp/releases/download/b12977/llama-b12977-bin-win-cpu-x64.zip' -OutFile $labArchive
    $labHash = (Get-FileHash -LiteralPath $labArchive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($labHash -ne '1c61e1b217253870cd32b1f8b066c8d9873776b30a3f26720f33468361dd78f8') {
        throw 'llama.cpp archive SHA256 mismatch'
    }
    Expand-Archive -LiteralPath $labArchive -DestinationPath $labBin -Force
}
$env:LLAMA_BIN_DIR = $labBin
$env:LLAMA_THREADS = '4'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:Path = "$labBin;$env:Path"
& (Join-Path $labBin 'llama-server.exe') --version
if ($LASTEXITCODE -ne 0) { throw 'llama-server could not run' }
Write-Output 'Ready: CPU only, 4 threads. Environment applies to this PowerShell session.'
