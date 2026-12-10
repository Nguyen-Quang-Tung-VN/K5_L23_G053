"""Step 2 — Train the YOLO26 baseline on D_base (val = D_dev).

Output: runs/baseline/train/weights/best.pt
Usage:  python -m pipeline.train_baseline [--epochs N] [--batch B] [--resume]
        --batch 16 on a T4 (16 GB) or after CUDA out-of-memory; --resume keeps the batch of the interrupted run.
"""
from __future__ import annotations

import argparse

from pipeline.common import Paths, load_config, write_data_yaml


def run(cfg: dict, epochs: int | None = None, resume: bool = False, **overrides):
    from ultralytics import YOLO

    paths = Paths(cfg)
    b = cfg["baseline"]
    project = paths.runs / "baseline"
    # Always refresh base.yaml / test.yaml path to current machine (portable across laptops/Colab)
    write_data_yaml(paths.yolo / "base.yaml", cfg, "images/base", "images/dev")
    write_data_yaml(paths.yolo / "test.yaml", cfg, "images/base", "images/test")
    if resume:
        last = project / "train" / "weights" / "last.pt"
        return YOLO(str(last)).train(resume=True)
    args = dict(data=str(paths.yolo / "base.yaml"), epochs=epochs or b["epochs"], imgsz=b["imgsz"],
                batch=b["batch"], optimizer=b["optimizer"], patience=b["patience"], workers=b["workers"],
                cache=b["cache"], seed=cfg["seed"], project=str(project), name="train", exist_ok=True)
    for opt_k in ("cos_lr", "mosaic", "close_mosaic", "lr0", "lrf"):
        if b.get(opt_k) is not None:
            args[opt_k] = b[opt_k]
    args.update(overrides)
    model = YOLO(b["model"])
    model.train(**args)
    print(f"[baseline] best weights -> {paths.baseline_weights()}")
    return paths.baseline_weights()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int, help="override baseline.batch (RTX 4050 6GB -> 8; T4 -> 16)")
    ap.add_argument("--imgsz", type=int, help="override baseline.imgsz (e.g. 640 or 800)")
    ap.add_argument("--workers", type=int, help="override baseline.workers (Windows 8GB RAM -> 0)")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    ov = {}
    if a.batch is not None:
        ov["batch"] = a.batch
    if a.imgsz is not None:
        ov["imgsz"] = a.imgsz
    if a.workers is not None:
        ov["workers"] = a.workers
    run(load_config(a.config), a.epochs, a.resume, **ov)


if __name__ == "__main__":
    main()
