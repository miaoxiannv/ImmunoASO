$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:COLAB_CLI_RETRIES = "0"
$ROOT = if ($env:IMMUNOASO_ROOT) { $env:IMMUNOASO_ROOT } else { (Resolve-Path (Join-Path $PSScriptRoot "..")).Path }
$EASYCOLAB = if ($env:EASYCOLAB_ROOT) { $env:EASYCOLAB_ROOT } else { (Join-Path (Split-Path $ROOT -Parent) "easycolab") }
$C = Join-Path $EASYCOLAB ".venv\Scripts\colab.exe"
$PY = Join-Path $EASYCOLAB ".venv\Scripts\python.exe"
$BRIDGE = Join-Path $EASYCOLAB "colab_bridge.py"

if (Test-Path "$ROOT\checkpoints\v2_production\immunoaso_v5_phastcons_s42.pt") {
    Write-Output ">>> V5_ALREADY_DONE"
    exit 0
}

$pickedGpu = $null; $sessName = $null
foreach ($g in @("A100", "G4", "L4")) {
    $sn = "gpu-" + $g.ToLower()
    & $C new --gpu $g -s $sn
    if ($LASTEXITCODE -eq 0) { $pickedGpu = $g; $sessName = $sn; break }
}
if (-not $pickedGpu) {
    Write-Output "NO_GPU"
    & $PY $BRIDGE auth_status
    exit 1
}
Write-Output ">>> ALLOCATED: $pickedGpu ($sessName)"

Start-Sleep -Seconds 8
$execOk = $false
for ($try = 1; $try -le 3; $try++) {
    & $C exec -s $sessName --timeout 60 -f "$ROOT\data\launch_v5_bg.py"
    if ($LASTEXITCODE -eq 0) { $execOk = $true; break }
    Start-Sleep -Seconds 8
}
if (-not $execOk) {
    Write-Output "EXEC_FAILED"
    if ($pickedGpu -in @("L4", "T4")) { & $C stop -s $sessName }
    exit 1
}

foreach ($rel in @(
    "immunoaso\__init__.py",
    "immunoaso\config.py",
    "immunoaso\accel.py",
    "immunoaso\models\__init__.py",
    "immunoaso\models\blocks.py",
    "immunoaso\models\rbp_encoder.py",
    "immunoaso\models\apa_predictor.py",
    "immunoaso\models\safety_chem.py",
    "immunoaso\models\v4_unet_transformer.py"
)) {
    $dst = "/content/immuno_apa_design/" + ($rel -replace "\\", "/")
    & $C upload -s $sessName "$ROOT\$rel" $dst
    if ($LASTEXITCODE -ne 0) { Write-Output "UPLOAD_FAILED_$rel"; exit 1 }
}
& $C upload -s $sessName "$ROOT\train\v2_production\train_v5_phastcons_ensemble.py" "/content/immuno_apa_design/train_v5_phastcons_ensemble.py"
if ($LASTEXITCODE -ne 0) { Write-Output "UPLOAD_FAILED_SCRIPT"; exit 1 }

& $C exec -s $sessName --timeout 60 -f "$ROOT\data\start_v5_bg.py"
if ($LASTEXITCODE -ne 0) { Write-Output "START_BG_FAILED"; exit 1 }

# Heartbeat keepalive and live log flush every 10 minutes
for ($tick = 1; $tick -le 20; $tick++) {
    Start-Sleep -Seconds 600
    Write-Output "=== [Heartbeat #$tick @ $(Get-Date -Format 'HH:mm:ss')] ==="
    $out = & $C exec -s $sessName --timeout 60 -f "$ROOT\data\check_v5_log.py" 2>&1 | Out-String
    Write-Output $out
    if ($out -match "ALIVE_PIDS:\s*NONE") {
        Write-Output ">>> TRAINING PROCESS FINISHED!"
        break
    }
}

& $C download -s $sessName "/content/immuno_apa_design/checkpoints/v2_production/immunoaso_v5_phastcons_s42.pt" "$ROOT\checkpoints\v2_production\immunoaso_v5_phastcons_s42.pt"
& $C download -s $sessName "/content/immuno_apa_design/runs/v5_phastcons_ensemble/v5_phastcons_ensemble_report.png" "$ROOT\runs\v2_production\v5_phastcons_ensemble_report.png"
& $C download -s $sessName "/content/immuno_apa_design/runs/v5_phastcons_ensemble/v5_metrics_summary.json" "$ROOT\runs\v2_production\v5_metrics_summary.json"
& $C download -s $sessName "/content/immuno_apa_design/runs/v5_phastcons_ensemble/hu_te_prof_v5_s42.npy" "$ROOT\runs\v2_production\hu_te_prof_v5_s42.npy"
& $C download -s $sessName "/content/immuno_apa_design/runs/v5_phastcons_ensemble/mm_te_prof_v5_s42.npy" "$ROOT\runs\v2_production\mm_te_prof_v5_s42.npy"
if ($pickedGpu -eq "A100") {
    & $C download -s $sessName "/content/immuno_apa_design/checkpoints/v2_production/immunoaso_v5_phastcons_s2026.pt" "$ROOT\checkpoints\v2_production\immunoaso_v5_phastcons_s2026.pt"
}

if ($pickedGpu -in @("L4", "T4")) { & $C stop -s $sessName }
& $PY $BRIDGE auth_status
exit 0
