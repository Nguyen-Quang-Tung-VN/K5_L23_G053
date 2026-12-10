"""Export best YOLO26s model to native end-to-end NMS-free ONNX and benchmark latency / FPS.

Benchmarks (batch=1, imgsz=640, 10 warmup + 100 timed runs):
  1. PyTorch CUDA FP32
  2. PyTorch CUDA FP16
  3. ONNX Runtime CUDA (if CUDAExecutionProvider works cleanly)
  4. ONNX Runtime CPU

Outputs:
  <weights_dir>/best.onnx
  runs/onnx_benchmark.json

Usage:
  python scripts/export_onnx_benchmark.py [--weights runs/round_2/.../best.pt]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.common import Paths, collect_results, load_config  # noqa: E402


def pick_best_local_weights(paths: Paths) -> tuple[str, Path]:
    """Select the highest-mAP locally available best.pt from runs/results.csv."""
    df = collect_results(paths)
    if not df.empty:
        sub = df[df["slice"] == "all"].sort_values("mAP", ascending=False)
        for r in sub.itertuples():
            cand = (paths.baseline_weights() if int(r.round) == 0
                    else paths.round_dir(int(r.round)) / str(r.exp) / "train" / "weights" / "best.pt")
            if cand.exists():
                lbl = "baseline" if int(r.round) == 0 else f"R{int(r.round)}_{r.exp}"
                return lbl, cand
    return "baseline", paths.baseline_weights()


def bench_stats(times_ms: list[float]) -> dict:
    arr = np.asarray(times_ms, dtype=float)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 1),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--weights", help="path to .pt weights (default: highest-mAP local model)")
    ap.add_argument("--imgsz", type=int, default=None, help="override inference imgsz (default: cfg['eval']['imgsz'])")
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=15)
    a = ap.parse_args()

    cfg = load_config(a.config)
    if a.imgsz is None:
        a.imgsz = int(cfg["eval"]["imgsz"])
    paths = Paths(cfg)
    if a.weights:
        w_path = Path(a.weights).resolve()
        model_label = w_path.parents[2].name
    else:
        model_label, w_path = pick_best_local_weights(paths)
    print(f"[onnx] exporting {model_label}: {w_path}")

    from ultralytics import YOLO
    import onnxruntime as ort

    model = YOLO(str(w_path))
    onnx_path = w_path.with_suffix(".onnx")
    if not onnx_path.exists():
        exported = model.export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True, dynamic=False)
        onnx_path = Path(exported).resolve()
    print(f"[onnx] exported -> {onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB)")

    # Inspect ONNX output tensor shape (YOLO26s end-to-end NMS-free outputs [1, 300, 6])
    sess_cpu = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess_cpu.get_inputs()[0].name
    in_shape = sess_cpu.get_inputs()[0].shape
    out_shape = sess_cpu.get_outputs()[0].shape
    nms_free = (len(out_shape) == 3 and out_shape[-1] == 6)

    dummy_np = np.random.rand(1, 3, a.imgsz, a.imgsz).astype(np.float32)
    dummy_img = (np.random.rand(720, 1280, 3) * 255).astype(np.uint8)
    benchmarks: list[dict] = []

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    if torch.cuda.is_available():
        # 1. PyTorch CUDA FP32 (raw nn.Module forward pass for pure model latency parity)
        nn_m = model.model.to("cuda").eval()
        x32 = torch.from_numpy(dummy_np).to("cuda")
        with torch.no_grad():
            for _ in range(a.warmup):
                _ = nn_m(x32)
            torch.cuda.synchronize()
            ts = []
            for _ in range(a.runs):
                t0 = time.perf_counter()
                _ = nn_m(x32)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
        benchmarks.append({"backend": "PyTorch FP32 (CUDA)", "device": gpu_name, **bench_stats(ts)})

        # 2. PyTorch CUDA FP16
        nn_m16 = nn_m.half()
        x16 = x32.half()
        with torch.no_grad():
            for _ in range(a.warmup):
                _ = nn_m16(x16)
            torch.cuda.synchronize()
            ts = []
            for _ in range(a.runs):
                t0 = time.perf_counter()
                _ = nn_m16(x16)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
        benchmarks.append({"backend": "PyTorch FP16 (CUDA)", "device": gpu_name, **bench_stats(ts)})
        nn_m.float()

        # 2b. Full Ultralytics predict (end-to-end with pre/post on 1280x720 frame)
        for _ in range(5):
            _ = model.predict(dummy_img, imgsz=a.imgsz, conf=0.30, half=True, verbose=False)
        torch.cuda.synchronize()
        ts_e2e = []
        for _ in range(min(a.runs, 50)):
            t0 = time.perf_counter()
            _ = model.predict(dummy_img, imgsz=a.imgsz, conf=0.30, half=True, verbose=False)
            torch.cuda.synchronize()
            ts_e2e.append((time.perf_counter() - t0) * 1000.0)
        benchmarks.append({"backend": "Ultralytics E2E FP16 (1280x720)", "device": gpu_name, **bench_stats(ts_e2e)})

        # 3. ONNX Runtime CUDA
        try:
            sess_gpu = ort.InferenceSession(str(onnx_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            active = sess_gpu.get_providers()
            if "CUDAExecutionProvider" in active:
                for _ in range(a.warmup):
                    _ = sess_gpu.run(None, {in_name: dummy_np})
                ts = []
                for _ in range(a.runs):
                    t0 = time.perf_counter()
                    _ = sess_gpu.run(None, {in_name: dummy_np})
                    ts.append((time.perf_counter() - t0) * 1000.0)
                benchmarks.append({"backend": "ONNX Runtime FP32 (CUDA)", "device": gpu_name, **bench_stats(ts)})
        except Exception as exc:
            print(f"[onnx] CUDAExecutionProvider skipped ({exc})")

    # 4. ONNX Runtime CPU (fewer runs so it stays fast)
    cpu_runs = min(a.runs, 25)
    for _ in range(3):
        _ = sess_cpu.run(None, {in_name: dummy_np})
    ts_cpu = []
    for _ in range(cpu_runs):
        t0 = time.perf_counter()
        _ = sess_cpu.run(None, {in_name: dummy_np})
        ts_cpu.append((time.perf_counter() - t0) * 1000.0)
    benchmarks.append({"backend": "ONNX Runtime FP32 (CPU)", "device": "CPU", **bench_stats(ts_cpu)})

    report = {
        "model_label": model_label,
        "weights_pt": str(w_path),
        "onnx_path": str(onnx_path),
        "pt_size_mb": round(w_path.stat().st_size / 1e6, 2),
        "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "imgsz": a.imgsz,
        "input_shape": [str(x) for x in in_shape],
        "output_shape": [str(x) for x in out_shape],
        "nms_free_end2end": nms_free,
        "gpu_name": gpu_name,
        "benchmarks": benchmarks,
    }
    out_file = paths.runs / "onnx_benchmark.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[onnx] benchmark saved -> {out_file}")
    for b in benchmarks:
        print(f"  {b['backend']:34s} | mean={b['mean_ms']:6.2f} ms | p95={b['p95_ms']:6.2f} ms | {b['fps']:6.1f} FPS")


if __name__ == "__main__":
    main()
