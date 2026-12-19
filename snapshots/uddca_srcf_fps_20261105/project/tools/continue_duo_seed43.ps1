param([int]$QueueProcessId = 19588)

$ErrorActionPreference = 'Stop'
$duoRoot = Split-Path -Parent $PSScriptRoot
$duoOutput = Join-Path $duoRoot 'runs/duo_ablation_seed43'
$duoPython = 'D:/MyEnvs/ducnet/python.exe'
$duoRunner = Join-Path $duoRoot 'tools/run_duo_ablation_seed123.py'
Set-Location $duoRoot

@{state='waiting'; watcher_pid=$PID; waiting_for_queue_pid=$QueueProcessId;
  next_roles=@('baseline','uddca_srcf'); seed=43} |
    ConvertTo-Json | Set-Content (Join-Path $duoOutput 'continuation_status.json') -Encoding UTF8
Write-Output "Waiting for seed43 queue PID $QueueProcessId"
if (Get-Process -Id $QueueProcessId -ErrorAction SilentlyContinue) {
    Wait-Process -Id $QueueProcessId
}
$duoCompleted = Get-Content (Join-Path $duoOutput 'status.json') -Raw | ConvertFrom-Json
if ($duoCompleted.Count -ne 2 -or
    @($duoCompleted | Where-Object { $_.state -ne 'completed' -or $_.exit_code -ne 0 }).Count -gt 0 -or
    @($duoCompleted | Where-Object { $_.role -notin @('uddca','uddca_srcf_fps') }).Count -gt 0) {
    throw 'First pair did not complete successfully. Remaining experiments were not started.'
}
Copy-Item (Join-Path $duoOutput 'plan.json') (Join-Path $duoOutput 'plan_uddca_and_fps_completed.json')
Copy-Item (Join-Path $duoOutput 'status.json') (Join-Path $duoOutput 'status_uddca_and_fps_completed.json')
& $duoPython -u $duoRunner --prepare --seed 43 --roles baseline uddca_srcf
if ($LASTEXITCODE -ne 0) { throw 'Preparing remaining seed43 experiments failed.' }
@{state='running_remaining'; watcher_pid=$PID; next_roles=@('baseline','uddca_srcf'); seed=43} |
    ConvertTo-Json | Set-Content (Join-Path $duoOutput 'continuation_status.json') -Encoding UTF8
& $duoPython -u $duoRunner --run --seed 43
if ($LASTEXITCODE -ne 0) { throw 'Remaining seed43 training failed. See individual logs.' }
@{state='completed'; watcher_pid=$PID; seed=43} |
    ConvertTo-Json | Set-Content (Join-Path $duoOutput 'continuation_status.json') -Encoding UTF8
