# Run Python against the isolated CUDA 11.1 source copy and environment.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$environmentRoot = Join-Path $projectRoot '.runtime/envs/aiparsing-cu111'
$sourceRoot = Join-Path $projectRoot '.runtime/source-cu111'
$toolkitRoot = Join-Path $projectRoot '.runtime/toolchains/cuda11.1'
$condaExecutable = Join-Path $env:USERPROFILE 'miniconda3/Scripts/conda.exe'
if (-not (Test-Path -LiteralPath (Join-Path $environmentRoot 'python.exe'))) {
    throw 'The isolated environment has not been created. See docs/cuda111-environment.md.'
}
if (-not (Test-Path -LiteralPath (Join-Path $sourceRoot 'maskrcnn_benchmark/_C.cp37-win_amd64.pyd'))) {
    throw 'The isolated native extensions have not been built.'
}
if ($args.Count -eq 0) {
    throw 'Pass Python arguments, for example: .\tools\run_cuda111.ps1 -c "import torch; print(torch.__version__)"'
}
$previousEnvironment = @{}
foreach ($variableName in @('CUDA_HOME', 'CUDA_PATH', 'PYTHONPATH', 'PYTHONDONTWRITEBYTECODE', 'PATH', 'AIPARSING_INCLUSIVE_ROOT')) {
    $previousEnvironment[$variableName] = [Environment]::GetEnvironmentVariable($variableName, 'Process')
}
Push-Location -LiteralPath $sourceRoot
try {
    $env:CUDA_HOME = $toolkitRoot
    $env:CUDA_PATH = $toolkitRoot
    $env:PYTHONPATH = $sourceRoot
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PATH = (Join-Path $toolkitRoot 'bin') + ';' + $env:PATH
    if (-not $env:AIPARSING_INCLUSIVE_ROOT) {
        $env:AIPARSING_INCLUSIVE_ROOT = Join-Path $projectRoot 'InclusiveHuman-10K-aiparsing'
    }
    & $condaExecutable run --no-capture-output --prefix $environmentRoot python @args
    if ($LASTEXITCODE -ne 0) {
        throw ('Isolated Python exited with code ' + $LASTEXITCODE)
    }
}
finally {
    Pop-Location
    foreach ($variableName in $previousEnvironment.Keys) {
        [Environment]::SetEnvironmentVariable($variableName, $previousEnvironment[$variableName], 'Process')
    }
}
