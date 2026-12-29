# After the wave-2b chain exits: VAL-only analysis (paired decisions incl. synth / tts_synth / EllSeg) and deep-occlusion VAL re-evaluation.
# ASCII-only (PowerShell 5.1 reads BOM-less .ps1 as codepage 936). Never touches TEST.
$r = Split-Path -Parent $PSScriptRoot
$d = Join-Path $r 'research\amodal_occlusion_20261104'
$py = Join-Path $r '.venv-deep\Scripts\python.exe'
$log = Join-Path $d 'post_wave2b.log'
$waitPid = [int](Get-Content -LiteralPath (Join-Path $d 'train_wave2b.pid'))
"POST_WAIT $(Get-Date -Format s) pid=$waitPid" | Add-Content -LiteralPath $log -Encoding utf8
Wait-Process -Id $waitPid -ErrorAction SilentlyContinue
Set-Location (Join-Path $r 'experiments')
$old = Join-Path $d 'deep_eval_val.json'
if (Test-Path -LiteralPath $old) { Copy-Item -LiteralPath $old (Join-Path $d 'deep_eval_val_wave1.json') -Force }
& $py -u (Join-Path $r 'experiments\amodal_analyze.py') *>> $log
& $py -u (Join-Path $r 'experiments\amodal_eval_deep.py') val *>> $log
"POST_DONE $(Get-Date -Format s)" | Add-Content -LiteralPath $log -Encoding utf8
