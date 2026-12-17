$appDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $appDir
$python = Join-Path $appDir '.venv-mv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    Write-Error 'Ambiente Python não encontrado. Consulte README.md.'
    exit 1
}
$ready = $false
try {
    $client = [System.Net.Sockets.TcpClient]::new()
    $client.Connect('127.0.0.1', 7861)
    $ready = $true
    $client.Dispose()
} catch { }
if (-not $ready) {
    $process = Start-Process -FilePath $python -ArgumentList (Join-Path $appDir 'app.py') -WorkingDirectory $appDir -WindowStyle Hidden -PassThru
    for ($attempt = 0; $attempt -lt 40; $attempt++) {
        Start-Sleep -Milliseconds 250
        try {
            $client = [System.Net.Sockets.TcpClient]::new()
            $client.Connect('127.0.0.1', 7861)
            $client.Dispose()
            $ready = $true
            break
        } catch {
            if ($process.HasExited) { break }
        }
    }
}
if (-not $ready) {
    Write-Error 'O aplicativo não iniciou. Execute .venv-mv\Scripts\python.exe app.py para ver o erro.'
    exit 1
}
Start-Process 'http://127.0.0.1:7861'
