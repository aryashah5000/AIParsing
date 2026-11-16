# Refresh Python/C++ sources while retaining the isolated native binaries.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$sourceRoot = Join-Path $projectRoot '.runtime/source-cu111'
New-Item -ItemType Directory -Force -Path $sourceRoot | Out-Null
# Keep relative checkpoint paths identical in the main and isolated source trees.
$checkpointLink = Join-Path $sourceRoot 'checkpoints'
if (-not (Test-Path -LiteralPath $checkpointLink)) {
    New-Item -ItemType Junction -Path $checkpointLink -Target (Join-Path $projectRoot 'checkpoints') | Out-Null
}
foreach ($component in @('maskrcnn_benchmark', 'models', 'utils', 'tools', 'configs', 'tests')) {
    & robocopy.exe (Join-Path $projectRoot $component) (Join-Path $sourceRoot $component) /E /XD __pycache__ build /XF *.pyd *.pyc /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) {
        throw ('Source copy failed: ' + $component)
    }
}
Copy-Item -LiteralPath (Join-Path $projectRoot 'setup.py') -Destination (Join-Path $sourceRoot 'setup.py')
# The existing setup scripts target CUDA 13.5 with C++17. The isolated older
# PyTorch headers require C++14; leave the main working copy unchanged.
foreach ($setupFile in @('setup.py', 'models/ops/setup_rcnn.py')) {
    $setupPath = Join-Path $sourceRoot $setupFile
    $setupText = (Get-Content -LiteralPath $setupPath -Raw).Replace('/std:c++17', '/std:c++14').Replace('-std=c++17', '-std=c++14')
    [IO.File]::WriteAllText($setupPath, $setupText)
}
Write-Output 'Isolated sources refreshed. Native source changes require rebuilding the extensions.'
