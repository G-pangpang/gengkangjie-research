# Third revision (2026-11-08): R3-A downstream inference on the TEST recordings (plan revision3_plan.md, amendment 1). ASCII-only.
$r = Split-Path -Parent $PSScriptRoot
$d = Join-Path $r 'research\amodal_occlusion_20261104\revision3_20261108'
$py = Join-Path $r '.venv-deep\Scripts\python.exe'
$s = Join-Path $r 'experiments\rev3_downstream.py'
$log = Join-Path $d 'downstream_rev3.log'
"DS3_START $(Get-Date -Format s)" | Add-Content -LiteralPath $log -Encoding utf8
Set-Location (Join-Path $r 'experiments')
& $py -u $s infer *>> $log
"DS3_INFER_DONE $(Get-Date -Format s)" | Add-Content -LiteralPath $log -Encoding utf8
