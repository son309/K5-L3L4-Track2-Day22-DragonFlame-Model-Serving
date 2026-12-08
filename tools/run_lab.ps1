# Run in PowerShell from this repository. Downloads only when the BF16 model is missing.
$ErrorActionPreference = 'Stop'
$labRoot = Split-Path -Parent $PSScriptRoot
function Invoke-LabPython {
    param([string[]]$LabArguments)
    & python -u @LabArguments
    if ($LASTEXITCODE -ne 0) { throw "Lab step failed: $LabArguments" }
}
Push-Location -LiteralPath $labRoot
try {
    . "$PSScriptRoot\setup_windows.ps1"
    if (-not ((Test-Path -LiteralPath 'models/Qwen3-0.6B-BF16.gguf') -and
              (Test-Path -LiteralPath 'models/Qwen3-0.6B-Q4_K_M.gguf') -and
              (Test-Path -LiteralPath 'models/Qwen3-0.6B-Q8_0.gguf'))) {
        Invoke-LabPython @('tools/get_models.py', '--tier', 'smoke')
    }
    $labGate = Get-Content -LiteralPath 'submission/gate.json' -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($null -eq $labGate.max_mean_kld -or $null -eq $labGate.min_same_top_pct -or $null -eq $labGate.max_vi_drop_pts) {
        throw 'Write gate thresholds and prompt/SLO predictions BEFORE measuring. See submission/PLAN.md.'
    }
    Invoke-LabPython @('steps/1_kv.py', '--model', 'models/Qwen3-0.6B-Q4_K_M.gguf', '--config', 'data/configs/Qwen3-0.6B.json', '--cache-types', 'f16', 'q8_0')
    Invoke-LabPython @('steps/2_prompt_order.py', '--model', 'models/Qwen3-0.6B-Q4_K_M.gguf', '--turns', '20')
    Invoke-LabPython @('steps/3_quant.py', '--models', 'models/Qwen3-0.6B-Q4_K_M.gguf', 'models/Qwen3-0.6B-Q8_0.gguf', 'models/Qwen3-0.6B-BF16.gguf', '--base-model', 'models/Qwen3-0.6B-BF16.gguf', '--reference', 'models/Qwen3-0.6B-BF16.gguf', '--repeats', '3', '--chunks', '8')
    $labQuant = Get-Content -LiteralPath 'results/quant.json' -Raw -Encoding UTF8 | ConvertFrom-Json
    $labSelected = $labQuant.rows | Where-Object { $_.gate.pass } | Sort-Object size_gib | Select-Object -First 1
    if ($null -eq $labSelected) { throw 'No quant passed the fixed quality gate. Inspect results; do not loosen thresholds.' }
    Invoke-LabPython @('steps/4_sweep.py', '--model', "models/$($labSelected.model)", '--np', '1', '2', '4', '--rate-factors', '0.5', '1', '2', '4', '--n', '20', '--slo-ttft', '2', '--slo-itl', '0.1')
    Invoke-LabPython @('tools/write_report.py')
    Invoke-LabPython @('verify.py')
} finally {
    Pop-Location
}
