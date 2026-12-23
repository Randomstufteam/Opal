$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$mutex = [System.Threading.Mutex]::new($false, 'Local\OpalTrainingRecovery')
if (-not $mutex.WaitOne(0)) { exit }
try {
    Add-Type -Namespace Opal -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
    [void][Opal.Power]::SetThreadExecutionState(2147483649)
    New-Item -ItemType Directory -Force logs | Out-Null
    while ($true) {
        try {
            $progress = Get-Content checkpoints\progress.json -Raw | ConvertFrom-Json
            if ($progress.stages.'select-p3'.done) { break }
            $running = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'train_all\.py|train\.py|train_vq\.py' })
            if ($running.Count -eq 0) {
                $log = Join-Path $PSScriptRoot ('logs\training-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
                "$(Get-Date -Format o) Starting training" | Add-Content logs\recovery.log
                & "$PSScriptRoot\.venv\Scripts\python.exe" -u train_all.py *> $log
                "$(Get-Date -Format o) Trainer exited with code $LASTEXITCODE; retrying in 60 seconds" | Add-Content logs\recovery.log
            }
        } catch {
            "$(Get-Date -Format o) $_" | Add-Content logs\recovery.log
        }
        Start-Sleep -Seconds 60
    }
} finally {
    [void][Opal.Power]::SetThreadExecutionState(2147483648)
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
