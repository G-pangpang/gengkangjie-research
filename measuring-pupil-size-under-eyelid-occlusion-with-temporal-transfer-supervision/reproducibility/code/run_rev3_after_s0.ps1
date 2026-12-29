# Third revision (2026-11-08, amendment 3): wait until synth_deep_s0 is complete, stop the training chain before seed 1, then run
# R3-A inference and the synth_deep evaluation inference. ASCII-only.
$r = Split-Path -Parent $PSScriptRoot
$d = Join-Path $r 'research\amodal_occlusion_20261104\revision3_20261108'
$py = Join-Path $r '.venv-deep\Scripts\python.exe'
$done = Join-Path $r 'research\amodal_occlusion_20261104\runs\synth_deep_s0\complete.json'
$log = Join-Path $d 'after_s0.log'
"WAIT_START $(Get-Date -Format s)" | Add-Content -LiteralPath $log -Encoding ascii
while (-not (Test-Path -LiteralPath $done)) { Start-Sleep -Seconds 20 }
Start-Sleep -Seconds 5
$train = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'amodal_train4' }
foreach ($p in $train) {
  Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match ('parent_pid=' + $p.ProcessId) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
  Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
"TRAIN_CHAIN_STOPPED $(Get-Date -Format s)" | Add-Content -LiteralPath $log -Encoding ascii
Set-Location (Join-Path $r 'experiments')
& $py -u (Join-Path $r 'experiments\rev3_newarm.py') infer *>> (Join-Path $d 'newarm_infer.log')
"NEWARM_INFER_DONE $(Get-Date -Format s)" | Add-Content -LiteralPath $log -Encoding ascii
& $py -u (Join-Path $r 'experiments\rev3_downstream.py') infer *>> (Join-Path $d 'downstream_infer.log')
"DOWNSTREAM_INFER_DONE $(Get-Date -Format s)" | Add-Content -LiteralPath $log -Encoding ascii
