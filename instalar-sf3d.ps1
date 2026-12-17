$ErrorActionPreference = 'Stop'
$appDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$basePython = Join-Path $appDir '.venv-mv\Scripts\python.exe'
$sfPython = Join-Path $appDir '.venv-mv\Scripts\python.exe'
$repo = Join-Path $appDir 'stable-fast-3d'
if (-not (Test-Path -LiteralPath $basePython)) { throw 'Ambiente principal não encontrado.' }
if (-not (Test-Path -LiteralPath (Join-Path $repo 'requirements.txt'))) { throw 'Repositório Stable Fast 3D não encontrado.' }
if (-not (Test-Path -LiteralPath $sfPython)) { throw 'Ambiente multivista não encontrado.' }
& $sfPython -m pip install -U setuptools wheel
$requirements = @(
    'einops==0.7.0', 'jaxtyping==0.2.31', 'omegaconf==2.3.0',
    'open_clip_torch==2.24.0', 'pynanoinstantmeshes==0.0.3',
    'gpytoolbox==0.2.0', 'ftfy', 'sentencepiece', 'timm'
)
& $sfPython -m pip install $requirements
if ($LASTEXITCODE -ne 0) { throw 'Falha ao instalar as dependências Python do Stable Fast 3D.' }
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
    throw 'Instale o Visual Studio 2022 com o componente Desenvolvimento para Desktop com C++ e execute este script a partir de um Developer PowerShell.'
}
& $sfPython -m pip install --no-build-isolation (Join-Path $repo 'texture_baker') (Join-Path $repo 'uv_unwrapper')
if ($LASTEXITCODE -ne 0) { throw 'Falha ao compilar os módulos de UV/textura do Stable Fast 3D.' }
Write-Host 'Dependências instaladas no ambiente multivista.'
Write-Host 'O checkpoint é protegido pelo Hugging Face. Solicite acesso e execute huggingface-cli login antes da primeira geração.'
