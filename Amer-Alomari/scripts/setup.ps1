param([switch]$CpuOnly)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path '.venv/Scripts/python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create virtual environment' }
}
if ($CpuOnly) { $torchIndex = 'https://download.pytorch.org/whl/cpu' }
else { $torchIndex = 'https://download.pytorch.org/whl/cu128' }
& .venv/Scripts/python.exe -m pip install torch==2.7.1 --index-url $torchIndex --no-cache-dir
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed' }
& .venv/Scripts/python.exe -m pip install -r requirements.txt --no-cache-dir
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
$repositories = @(
    @{Name='AVH-Align'; Url='https://github.com/bit-ml/AVH-Align.git'; Commit='55401ded7d94a6ad59106c401696d89ce8d16faf'},
    @{Name='LAV-DF'; Url='https://github.com/ControlNet/LAV-DF.git'; Commit='f385299f52c988d064f70ce6969adf755c7719f2'},
    @{Name='av_hubert'; Url='https://github.com/facebookresearch/av_hubert.git'; Commit='258fb50e155134eec2c4b49c2ae8de267075fd18'}
)
foreach ($repository in $repositories) {
    $destination = Join-Path 'third_party' $repository.Name
    if (-not (Test-Path $destination)) {
        git clone $repository.Url $destination
        if ($LASTEXITCODE -ne 0) { throw ('Clone failed for ' + $repository.Name) }
        git -C $destination checkout $repository.Commit
        if ($LASTEXITCODE -ne 0) { throw ('Checkout failed for ' + $repository.Name) }
    }
    $actual = git -C $destination rev-parse HEAD
    if ($actual -ne $repository.Commit) { throw ('Unexpected upstream revision for ' + $repository.Name) }
}
& .venv/Scripts/python.exe -m avsync doctor
if ($LASTEXITCODE -ne 0) { throw 'Environment check failed' }

