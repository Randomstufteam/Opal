# Runs Opal Video training (logs\train_video.log), stepping aside while chat or the app's Image page is open:
# train_video.py saves and exits with code 3 when checkpoints\PAUSE is fresh; this waits, then resumes it.
# Code 4 (every 2,000 steps): check_video_fast.py makes test clips (Wan + LongLive-Plug), then training resumes. Run hidden:
#   Start-Process -WindowStyle Hidden powershell -ArgumentList '-NoProfile','-File','start_video_training.ps1'
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
New-Item -ItemType Directory -Force logs | Out-Null
function Paused { (Test-Path checkpoints\PAUSE) -and ((Get-Date) - (Get-Item checkpoints\PAUSE).LastWriteTime).TotalSeconds -lt 90 }
if (-not (Test-Path checkpoints\opal_video\previews\000000_0.mp4)) {     # the "before training" test clips
    cmd /c ".venv\Scripts\python.exe check_video_fast.py >> logs\train_video.log 2>> logs\train_video.err"
}
do {
    while (Paused) { Start-Sleep 15 }
    cmd /c ".venv\Scripts\python.exe train_video.py >> logs\train_video.log 2>> logs\train_video.err"   # cmd: plain UTF-8
    $code = $LASTEXITCODE
    if ($code -eq 4) {
        cmd /c ".venv\Scripts\python.exe check_video_fast.py >> logs\train_video.log 2>> logs\train_video.err"
    }
} while ($code -eq 3 -or $code -eq 4)
