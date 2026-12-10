<#
.SYNOPSIS
  Chạy toàn bộ pipeline V2 (6B + imgsz=960) tối ưu an toàn cho Laptop NVIDIA RTX 4050 6GB VRAM + 8GB RAM.

.DESCRIPTION
  Mỗi thí nghiệm chạy trong một tiến trình Python độc lập để Windows thu hồi hoàn toàn RAM (8GB) và VRAM (6GB)
  giữa các lần train. Hỗ trợ chạy từng giai đoạn và tiếp tục (-Resume) nếu máy ngủ hoặc tạm dừng giữa chừng.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_v2_laptop.ps1 -Stage all
  powershell -ExecutionPolicy Bypass -File scripts\run_v2_laptop.ps1 -Stage baseline
  powershell -ExecutionPolicy Bypass -File scripts\run_v2_laptop.ps1 -Stage r1
  powershell -ExecutionPolicy Bypass -File scripts\run_v2_laptop.ps1 -Stage r2
  powershell -ExecutionPolicy Bypass -File scripts\run_v2_laptop.ps1 -Stage post
  powershell -ExecutionPolicy Bypass -File scripts\run_v2_laptop.ps1 -Stage baseline -Resume
#>
param(
    [ValidateSet("all", "verify", "baseline", "r1", "r2", "post")]
    [string]$Stage = "all",
    [string]$Python = "",
    [int]$Batch = 4,
    [int]$Imgsz = 960,
    [int]$Chunk = 12,
    [switch]$Resume
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$Config = "configs/project_v2_6b.yaml"
$env:PROJECT_CONFIG = $Config
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

if (-not $Python) {
    $candidates = @(
        (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
        (Join-Path $RepoRoot "venv\Scripts\python.exe"),
        "X:\vinuni_gpu_env\venv\Scripts\python.exe",
        "python"
    )
    foreach ($c in $candidates) {
        if ($c -eq "python" -or (Test-Path $c)) {
            $Python = $c
            break
        }
    }
}

Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host " K5_L23_G053 — V2 6B Pipeline (RTX 4050 6GB / 8GB RAM Safe Mode)" -ForegroundColor Cyan
Write-Host " Repo   : $RepoRoot"
Write-Host " Python : $Python"
Write-Host " Config : $Config | imgsz=$Imgsz | batch=$Batch | chunk=$Chunk | workers=0"
Write-Host " Stage  : $Stage | Resume=$Resume"
Write-Host "=================================================================" -ForegroundColor Cyan

# Kiểm tra GPU + RAM trống trước khi chạy
& $Python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE', '| VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory/1e9, 2) if torch.cuda.is_available() else 0)"
if ($LASTEXITCODE -ne 0) { throw "Python/PyTorch check failed!" }

if (-not (Test-Path "data\work_v2\meta\images_base.csv")) {
    throw "Chưa tìm thấy data\work_v2! Hãy giải nén K5_L23_G053_work_v2_6B.zip vào thư mục gốc dự án trước."
}

function Invoke-Step([string]$Title, [string[]]$ArgsList) {
    Write-Host "`n>>> $Title" -ForegroundColor Yellow
    Write-Host "    CMD: $Python $($ArgsList -join ' ')" -ForegroundColor DarkGray
    & $Python @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Step FAILED ($LASTEXITCODE): $Title"
    }
}

if ($Stage -in @("all", "verify")) {
    Invoke-Step "Verify data/work_v2" @("-m", "pipeline.verify_data", "--config", $Config, "--sample", "100", "--grid", "12")
}

if ($Stage -in @("all", "baseline")) {
    $bBest = "runs_v2\baseline\train\weights\best.pt"
    if ($Resume -and (Test-Path "runs_v2\baseline\train\weights\last.pt")) {
        Invoke-Step "Resume Baseline M0" @("-m", "pipeline.train_baseline", "--config", $Config, "--resume")
    } elseif (-not (Test-Path $bBest)) {
        Invoke-Step "Train Baseline M0 (3.500 imgs, imgsz=$Imgsz, batch=$Batch)" @(
            "-m", "pipeline.train_baseline", "--config", $Config,
            "--batch", "$Batch", "--imgsz", "$Imgsz", "--workers", "0"
        )
    } else {
        Write-Host "[skip] Baseline best.pt đã tồn tại: $bBest" -ForegroundColor Green
    }
    if (-not (Test-Path "runs_v2\baseline\eval\metrics_rows.csv")) {
        Invoke-Step "Eval Baseline M0 on D_test (5.000 imgs)" @(
            "-m", "pipeline.evaluate", "--config", $Config,
            "--weights", $bBest, "--round", "0", "--exp", "baseline", "--chunk", "$Chunk"
        )
    } else {
        Write-Host "[skip] Baseline eval đã tồn tại." -ForegroundColor Green
    }
}

if ($Stage -in @("all", "r1")) {
    if (-not (Test-Path "runs_v2\round_1\mining\hard_scores.csv")) {
        Invoke-Step "Round 1 — Mine + Build + Review" @(
            "run_round.py", "--config", $Config, "--round", "1",
            "--steps", "mine,build,review", "--chunk", "$Chunk", "--workers", "0"
        )
    } else {
        Invoke-Step "Round 1 — Build (đảm bảo đủ train.txt)" @(
            "run_round.py", "--config", $Config, "--round", "1",
            "--steps", "build", "--chunk", "$Chunk", "--workers", "0"
        )
    }

    $r1Exps = @("E0_continue", "E1_random", "E2_hard100", "E3_mix90", "E5_uncertainty")
    foreach ($exp in $r1Exps) {
        $evalCsv = "runs_v2\round_1\$exp\eval\metrics_rows.csv"
        if (Test-Path $evalCsv) {
            Write-Host "[skip] Round 1 $exp đã train + eval xong." -ForegroundColor Green
            continue
        }
        $expBest = "runs_v2\round_1\$exp\train\weights\best.pt"
        $expLast = "runs_v2\round_1\$exp\train\weights\last.pt"
        if ($Resume -and (Test-Path $expLast) -and (-not (Test-Path $evalCsv))) {
            Invoke-Step "Round 1 — Resume Train $exp" @(
                "run_round.py", "--config", $Config, "--round", "1",
                "--steps", "train", "--exp", $exp, "--resume", "--workers", "0"
            )
        } elseif (-not (Test-Path $expBest)) {
            Invoke-Step "Round 1 — Train $exp (imgsz=$Imgsz, batch=$Batch)" @(
                "run_round.py", "--config", $Config, "--round", "1",
                "--steps", "train", "--exp", $exp, "--batch", "$Batch", "--workers", "0"
            )
        }
        Invoke-Step "Round 1 — Eval $exp" @(
            "run_round.py", "--config", $Config, "--round", "1",
            "--steps", "eval", "--exp", $exp, "--chunk", "$Chunk", "--workers", "0"
        )
    }

    Invoke-Step "Round 1 — Winner + Paired Bootstrap 95% CI" @(
        "run_round.py", "--config", $Config, "--round", "1",
        "--steps", "winner,significance", "--chunk", "$Chunk", "--workers", "0"
    )
}

if ($Stage -in @("all", "r2")) {
    if (-not (Test-Path "runs_v2\round_2\mining\hard_scores.csv")) {
        Invoke-Step "Round 2 — Mine + Build + Review (từ R1 Winner)" @(
            "run_round.py", "--config", $Config, "--round", "2",
            "--steps", "mine,build,review", "--chunk", "$Chunk", "--workers", "0"
        )
    } else {
        Invoke-Step "Round 2 — Build" @(
            "run_round.py", "--config", $Config, "--round", "2",
            "--steps", "build", "--chunk", "$Chunk", "--workers", "0"
        )
    }

    $r2Exps = @("E2_r2_mix90", "E3_r2_cumul")
    foreach ($exp in $r2Exps) {
        $evalCsv = "runs_v2\round_2\$exp\eval\metrics_rows.csv"
        if (Test-Path $evalCsv) {
            Write-Host "[skip] Round 2 $exp đã train + eval xong." -ForegroundColor Green
            continue
        }
        $expBest = "runs_v2\round_2\$exp\train\weights\best.pt"
        $expLast = "runs_v2\round_2\$exp\train\weights\last.pt"
        if ($Resume -and (Test-Path $expLast) -and (-not (Test-Path $evalCsv))) {
            Invoke-Step "Round 2 — Resume Train $exp" @(
                "run_round.py", "--config", $Config, "--round", "2",
                "--steps", "train", "--exp", $exp, "--resume", "--workers", "0"
            )
        } elseif (-not (Test-Path $expBest)) {
            Invoke-Step "Round 2 — Train $exp (lr0=0.0005, imgsz=$Imgsz, batch=$Batch)" @(
                "run_round.py", "--config", $Config, "--round", "2",
                "--steps", "train", "--exp", $exp, "--batch", "$Batch", "--workers", "0"
            )
        }
        Invoke-Step "Round 2 — Eval $exp" @(
            "run_round.py", "--config", $Config, "--round", "2",
            "--steps", "eval", "--exp", $exp, "--chunk", "$Chunk", "--workers", "0"
        )
    }

    Invoke-Step "Round 2 — Winner + Paired Bootstrap 95% CI" @(
        "run_round.py", "--config", $Config, "--round", "2",
        "--steps", "winner,significance", "--chunk", "$Chunk", "--workers", "0"
    )
}

if ($Stage -in @("all", "post")) {
    Invoke-Step "Deep Diagnostics (TIDE, 2D Slices, Rescued FN->TP, VRU)" @("-m", "pipeline.diagnostics", "--config", $Config)
    Invoke-Step "D_dev Validation Gate" @("scripts\val_dev_gate.py", "--config", $Config, "--batch", "$Batch", "--workers", "0")
    Invoke-Step "Standard Figures (01-06)" @("scripts\make_figures.py", "--config", $Config, "--out", "reports\figures_v2")
    Invoke-Step "Extended Figures (07-10)" @("scripts\make_extended_figures.py", "--config", $Config, "--out", "reports\figures_v2")
    Invoke-Step "Static QC Artifacts (11-12 + CVAT XML)" @("scripts\make_static_qc_artifacts.py", "--config", $Config, "--out", "reports\figures_v2")
    Invoke-Step "Export ONNX + Benchmark FPS" @("scripts\export_onnx_benchmark.py", "--config", $Config)
}

Write-Host "`n=================================================================" -ForegroundColor Green
Write-Host " HOÀN TẤT STAGE: $Stage" -ForegroundColor Green
Write-Host " Xem bảng điểm nhanh: runs_v2\results.csv" -ForegroundColor Green
Write-Host " Mở Streamlit Demo  : `$env:PROJECT_CONFIG='configs/project_v2_6b.yaml'; streamlit run demo/streamlit_app.py" -ForegroundColor Green
Write-Host "=================================================================" -ForegroundColor Green
