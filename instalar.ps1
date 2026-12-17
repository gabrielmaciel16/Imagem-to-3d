# Prepara o aplicativo em um computador novo: motores, ambientes Python e bundle.
# Requisitos: Windows 10/11, GPU NVIDIA, Git e internet (vários GB).
$ErrorActionPreference = 'Stop'
$appDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $appDir

function Invoke-Checked {
    param([string]$Program, [string[]]$Arguments)
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Falhou: $Program $($Arguments -join ' ')" }
}

if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw 'Instale o Git: https://git-scm.com/download/win' }
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw 'Instale o uv (gerenciador de Python): https://docs.astral.sh/uv/ e rode este script novamente.'
}

# Motores de terceiros, nas versões testadas.
$engines = @(
    @{ Path = 'multiview-engine'; Url = 'https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git'; Commit = 'f8db63096c8282cb27354314d896feba5ba6ff8a' },
    @{ Path = 'hunyuan21-lowvram'; Url = 'https://github.com/Alefk1708/modly-hunyuan3d-21-lowvram.git'; Commit = '7e321674056065fcee8d57495f1a6eb687b8deec' }
)
foreach ($engine in $engines) {
    if (-not (Test-Path -LiteralPath (Join-Path $engine.Path '.git'))) {
        if (Get-ChildItem -LiteralPath $engine.Path -ErrorAction SilentlyContinue) {
            Write-Host "$($engine.Path) já tem arquivos; mantendo."
            continue
        }
        Invoke-Checked git @('clone', $engine.Url, $engine.Path)
        Invoke-Checked git @('-C', $engine.Path, 'checkout', '--quiet', $engine.Commit)
    }
}

$environments = @(
    @{ Name = '.venv-mv'; Requirements = 'requirements-mv.txt' }
)
foreach ($environment in $environments) {
    $python = Join-Path $appDir "$($environment.Name)\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $python)) {
        Invoke-Checked uv @('venv', '--python', '3.11', $environment.Name)
    }
    Invoke-Checked uv @('pip', 'install', '--python', $python,
        '--extra-index-url', 'https://download.pytorch.org/whl/cu126',
        '--index-strategy', 'unsafe-best-match', '-r', $environment.Requirements)
}

# Forma principal: Hunyuan 2.1 em ambiente próprio (pesos de 7,4 GB baixados na primeira geração).
$mvPython = Join-Path $appDir '.venv-mv\Scripts\python.exe'
Invoke-Checked $mvPython @((Join-Path $appDir 'install_low_vram.py'), 'hunyuan21')

# Malha de quadriláteros: Instant Meshes, binário oficial do projeto, conferido pelo hash.
$instantMeshes = Join-Path $appDir 'tools\instant-meshes\Instant Meshes.exe'
if (-not (Test-Path -LiteralPath $instantMeshes)) {
    $zip = Join-Path $env:TEMP 'instant-meshes-windows.zip'
    Invoke-WebRequest -UseBasicParsing 'https://instant-meshes.s3.eu-central-1.amazonaws.com/Release/instant-meshes-windows.zip' -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne 'C9F6217E83EA90F98A8CD54CF82DAC88420DF20CF197E7A4EF2BEF81C5AE068D') {
        Remove-Item -LiteralPath $zip
        throw 'O arquivo do Instant Meshes não confere com o testado; nada foi instalado.'
    }
    Expand-Archive -LiteralPath $zip -DestinationPath (Split-Path $instantMeshes) -Force
    Remove-Item -LiteralPath $zip
}

Write-Host ''
Write-Host 'Pronto. Abra com .\iniciar.ps1 ou ImagemTo3D.exe'
Write-Host 'Os pesos são baixados na primeira geração: cerca de 7,4 GB do Hunyuan 2.1 e, se ele falhar, 5 GB do 2mv.'
Write-Host 'Esqueleto (rig): instale o Blender de https://www.blender.org/download/'
Write-Host 'Stable Fast 3D (opcional): veja instalar-sf3d.ps1. Licenças: LICENCAS.md'
