$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$python = Join-Path $root '.venv-mv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw 'Crie o ambiente .venv-mv antes de compilar.' }
& $python -m pip install pyinstaller
& $python -m PyInstaller --noconfirm --clean --onefile --name ImagemTo3D launcher.py
Copy-Item (Join-Path $root 'dist\ImagemTo3D.exe') (Join-Path $root 'ImagemTo3D.exe') -Force
Write-Host "Executavel criado em $root\ImagemTo3D.exe"
