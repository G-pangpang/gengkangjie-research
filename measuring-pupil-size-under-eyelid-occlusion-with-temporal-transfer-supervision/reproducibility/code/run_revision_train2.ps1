# Revision training chain, second part (2026-11-08, reordered): paste seeds 1 and 2 first, then the EllSeg learning-rate check
# (seed 0, 6k steps). The GPU is shared with another user's job, so runs are sequential. ASCII-only.
$r = Split-Path -Parent $PSScriptRoot
$d = Join-Path $r 'research\amodal_occlusion_20261104\revision_20261107'
$py = Join-Path $r '.venv-deep\Scripts\python.exe'
$t3 = Join-Path $r 'experiments\amodal_train3.py'
$log = Join-Path $d 'train_revision2.log'
"REV2B_START $(Get-Date -Format s) r=$r" | Add-Content -LiteralPath $log -Encoding utf8
Set-Location (Join-Path $r 'experiments')
& $py -u $t3 --arms paste --seeds 1 2 *>> $log
"REV2B_PASTE_DONE $(Get-Date -Format s)" | Add-Content -LiteralPath $log -Encoding utf8
& $py -u $t3 --arms ellseg_clean ellseg_tts --seeds 0 --steps 6000 --eval-every 1500 --lr 3e-5 --tag _lr3e-5 *>> $log
& $py -u $t3 --arms ellseg_clean ellseg_tts --seeds 0 --steps 6000 --eval-every 1500 --lr 3e-4 --tag _lr3e-4 *>> $log
"REV2B_DONE $(Get-Date -Format s)" | Add-Content -LiteralPath $log -Encoding utf8
