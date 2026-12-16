$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path 'third_party/python310/tools/python.exe')) {
    @'
import io
import urllib.request
import zipfile
from pathlib import Path

root = Path('third_party/python310').resolve()
with urllib.request.urlopen('https://www.nuget.org/api/v2/package/python/3.10.11', timeout=90) as response:
    package = response.read()
with zipfile.ZipFile(io.BytesIO(package)) as archive:
    for item in archive.infolist():
        if not (root / item.filename).resolve().is_relative_to(root):
            raise ValueError('Invalid Python package path')
    archive.extractall(root)
'@ | python -
    if ($LASTEXITCODE -ne 0) { throw 'Could not download project-local Python 3.10' }
}
if (-not (Test-Path '.venv-extract/Scripts/python.exe')) {
    & 'third_party/python310/tools/python.exe' -m venv .venv-extract
    if ($LASTEXITCODE -ne 0) { throw 'Extraction virtual environment creation failed' }
}
& .venv-extract/Scripts/python.exe -m pip install pip==24.0 --no-cache-dir
if ($LASTEXITCODE -ne 0) { throw 'pip installation failed' }
& .venv-extract/Scripts/python.exe -m pip install torch==2.2.2 torchaudio==2.2.2 --index-url https://download.pytorch.org/whl/cpu --no-cache-dir
if ($LASTEXITCODE -ne 0) { throw 'Extraction PyTorch installation failed' }
& .venv-extract/Scripts/python.exe -m pip install -r requirements-extract.txt --no-cache-dir
if ($LASTEXITCODE -ne 0) { throw 'Extraction dependencies failed' }
git -C third_party/av_hubert submodule update --init --depth 1 fairseq
if ($LASTEXITCODE -ne 0) { throw 'Pinned fairseq download failed' }

