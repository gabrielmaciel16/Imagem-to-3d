# Stable Fast 3D (opcional) em um ambiente próprio, .venv-sf3d, para não mudar o .venv-mv.
# Requisitos: uv, Visual Studio 2022 Build Tools com C++ e acesso ao modelo no Hugging Face.
$ErrorActionPreference = 'Stop'
$appDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $appDir
$repo = Join-Path $appDir 'stable-fast-3d'
$python = Join-Path $appDir '.venv-sf3d\Scripts\python.exe'
if (-not (Test-Path -LiteralPath (Join-Path $repo 'requirements.txt'))) { throw 'Repositório Stable Fast 3D não encontrado.' }
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw 'Instale o uv: https://docs.astral.sh/uv/' }

$installer = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = if (Test-Path -LiteralPath $installer) { & $installer -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath }
$vcvars = if ($vs) { Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat' }
if (-not $vcvars -or -not (Test-Path -LiteralPath $vcvars)) {
    throw 'Instale o compilador C++: winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended --passive"'
}

if (-not (Test-Path -LiteralPath $python)) { uv venv --python 3.11 .venv-sf3d; if ($LASTEXITCODE) { throw 'Falha ao criar .venv-sf3d' } }
$requirements = Get-Content (Join-Path $repo 'requirements.txt') | Where-Object { $_ -and $_ -notmatch '^\./' }
uv pip install --python $python --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match `
    torch==2.14.1+cu126 torchvision setuptools wheel ninja onnxruntime-gpu $requirements
if ($LASTEXITCODE) { throw 'Falha ao instalar as dependências do Stable Fast 3D.' }

# Os módulos de UV e de textura são compilados aqui. Sem o CUDA Toolkit, o baker usa o processador.
cmd /c "call `"$vcvars`" >nul && set DISTUTILS_USE_SDK=1 && `"$python`" -m pip install --no-build-isolation `"$repo\texture_baker`" `"$repo\uv_unwrapper`""
if ($LASTEXITCODE) { throw 'Falha ao compilar os módulos de UV/textura do Stable Fast 3D.' }
& $python -c "import texture_baker, uv_unwrapper; print('Modulos compilados')"
if ($LASTEXITCODE) { throw 'Os módulos compilados não carregam.' }
Write-Host 'Stable Fast 3D instalado em .venv-sf3d.'
Write-Host 'O modelo é protegido: peça acesso em https://huggingface.co/stabilityai/stable-fast-3d e faça login com huggingface-cli login.'
