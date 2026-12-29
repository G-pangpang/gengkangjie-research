# Wave 2b chain: synthetic-occlusion arms (30k steps) then EllSeg arms (6k steps).
# ASCII-only on purpose: Windows PowerShell 5.1 reads BOM-less .ps1 as the ANSI codepage (936), which garbled the
# Chinese project path in the first version (2026-11-05 10:28 launch died silently before training). Paths now come from $PSScriptRoot.
$r = Split-Path -Parent $PSScriptRoot
$d = Join-Path $r 'research\amodal_occlusion_20261104'
$py = Join-Path $r '.venv-deep\Scripts\python.exe'
$log = Join-Path $d 'train_wave2b.log'
"WAVE2B_START $(Get-Date -Format s) r=$r" | Add-Content -LiteralPath $log -Encoding utf8
Set-Location (Join-Path $r 'experiments')
& $py -u (Join-Path $r 'experiments\amodal_train2.py') --arms synth tts_synth --seeds 0 1 2 *>> $log
& $py -u (Join-Path $r 'experiments\amodal_train2.py') --arms ellseg_clean ellseg_tts --seeds 0 1 2 --steps 6000 --eval-every 1500 *>> $log
"WAVE2B_DONE $(Get-Date -Format s)" | Add-Content -LiteralPath $log -Encoding utf8
