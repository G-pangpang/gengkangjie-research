# Third revision (2026-11-08): synth_deep arm, seeds 0-2, sequential (plan revision3_plan.md, R3-C). ASCII-only.
$r = Split-Path -Parent $PSScriptRoot
$d = Join-Path $r 'research\amodal_occlusion_20261104\revision3_20261108'
$py = Join-Path $r '.venv-deep\Scripts\python.exe'
$t4 = Join-Path $r 'experiments\amodal_train4.py'
$log = Join-Path $d 'train_rev3.log'
"REV3_START $(Get-Date -Format s) r=$r" | Add-Content -LiteralPath $log -Encoding utf8
Set-Location (Join-Path $r 'experiments')
& $py -u $t4 --seeds 0 1 2 *>> $log
"REV3_DONE $(Get-Date -Format s)" | Add-Content -LiteralPath $log -Encoding utf8
