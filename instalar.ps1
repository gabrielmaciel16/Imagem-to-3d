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
    @{ Path = 'engine'; Url = 'https://github.com/VAST-AI-Research/TripoSR.git'; Commit = '107cefdc244c39106fa830359024f6a2f1c78871' },
    @{ Path = 'multiview-engine'; Url = 'https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git'; Commit = 'f8db63096c8282cb27354314d896feba5ba6ff8a' }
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
    @{ Name = '.venv'; Requirements = 'requirements-app.txt' },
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

Write-Host ''
Write-Host 'Pronto. Abra com .\iniciar.ps1'
Write-Host 'Os pesos dos modelos são baixados na primeira geração (cerca de 5 GB no turnaround).'
Write-Host 'Esqueleto (rig): instale o Blender de https://www.blender.org/download/'
Write-Host 'Stable Fast 3D (opcional): veja instalar-sf3d.ps1. Licenças: LICENCAS.md'
