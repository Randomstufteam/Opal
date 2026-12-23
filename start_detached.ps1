# Starts Opal training (and the monitor, if it isn't already up) with no window, outside the Claude app, so
# closing the app, a terminal or a stray window can't stop them. Output goes to checkpoints\<name>.log.
# Watch training:  Get-Content checkpoints\train_all.log -Wait -Tail 20
# Usage: .\start_detached.ps1
$dir = $PSScriptRoot
$py = Join-Path $dir ".venv\Scripts\python.exe"
$running = (Get-CimInstance Win32_Process -Filter "Name='python.exe'").CommandLine
$hidden = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
foreach ($script in "train_all.py", "monitor.py") {
    if ($running -match [regex]::Escape($script)) { "$script is already running"; continue }
    $log = "checkpoints\" + [IO.Path]::GetFileNameWithoutExtension($script) + ".log"
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        # PYTHONUNBUFFERED: train.py runs as a child of train_all.py, and would otherwise hold its lines back
        CommandLine = "cmd.exe /c `"set PYTHONUNBUFFERED=1&& `"$py`" -u $script >> $log 2>&1`""; CurrentDirectory = $dir
        ProcessStartupInformation = $hidden }
    if ($r.ReturnValue -ne 0) { throw "could not start $script (error $($r.ReturnValue))" }
    "started $script (process $($r.ProcessId)), output in $log"
}
