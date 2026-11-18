# Register a Windows scheduled task that starts the AUGUR watchdog (scripts/autopilot.sh loop)
# in WSL every time you log on, so the queue resumes by itself after a restart (LOG-007).
# Run once in PowerShell *as administrator*:
#   (from WSL first: cp ~/augur/repo/scripts/windows_autostart.ps1 /mnt/c/Users/$USER_WIN/Downloads/)
#   powershell -ExecutionPolicy Bypass -File $HOME\Downloads\windows_autostart.ps1
# Remove later with:  Unregister-ScheduledTask -TaskName augur-autopilot -Confirm:$false
$name = "augur-autopilot"
$inner = "wsl.exe -e bash -lc 'bash ~/augur/repo/scripts/autopilot.sh loop'"
$action = New-ScheduledTaskAction -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -Command `"$inner`""
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 5)
Register-ScheduledTask -TaskName $name -Action $action -Trigger $trigger -Settings $settings `
    -Description "AUGUR: restart the experiment queue watchdog in WSL at logon" -Force | Out-Null
Write-Host "registered task '$name'. Test run (it should exit at once if the watchdog is already running):"
Start-ScheduledTask -TaskName $name
Start-Sleep -Seconds 15
Get-ScheduledTaskInfo -TaskName $name | Select-Object LastRunTime, LastTaskResult | Format-List
Write-Host "LastTaskResult 0 (or 267009 = still running) means OK."
