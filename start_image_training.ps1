# Runs Opal Image training (logs\train_image.log), stepping aside while the app's Image page is open:
# train_image.py saves and exits with code 3 when checkpoints\PAUSE is fresh; this waits, then resumes it. Run hidden:
#   Start-Process -WindowStyle Hidden powershell -ArgumentList '-NoProfile','-File','start_image_training.ps1'
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
function Paused { (Test-Path checkpoints\PAUSE) -and ((Get-Date) - (Get-Item checkpoints\PAUSE).LastWriteTime).TotalSeconds -lt 90 }
do {
    while (Paused) { Start-Sleep 15 }
    cmd /c ".venv\Scripts\python.exe train_image.py >> logs\train_image.log 2>> logs\train_image.err"   # cmd: plain UTF-8, not PowerShell's UTF-16
    $code = $LASTEXITCODE
    if ($code -eq 4) {                                     # every 4,000 steps: draw what the app will draw, then resume
        cmd /c ".venv\Scripts\python.exe check_4step.py >> logs\train_image.log 2>> logs\train_image.err"
    }
} while ($code -eq 3 -or $code -eq 4)
