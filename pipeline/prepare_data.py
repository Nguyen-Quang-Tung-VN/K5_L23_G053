"""Step 1 — BDD100K JSON -> YOLO dataset, stratified split into base / pool / dev / test + metadata.

Outputs (under work_dir):
  yolo/images/{base,pool,dev,test}/*.jpg   (symlink / hardlink / copy)
  yolo/labels/{split}/*.txt                (YOLO: cls cx cy w h, normalised)
  yolo/base.yaml, yolo/test.yaml           (Ultralytics data files)
  meta/images_{split}.csv                  (1 row/image: timeofday, weather, scene, n_boxes, n_small, has_rare, n_<class>)
  meta/boxes_{split}.csv                   (1 row/box: name, cls, x1..y2, area, occluded, truncated)
  meta/split_summary.csv                   (distribution of every split -> proves stratification)

Usage:  python -m pipeline.prepare_data [--config configs/project.yaml] [--overwrite] [--no-check-images]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from pipeline.common import Paths, class_col, class_names, load_config, write_data_yaml

SPLITS = ("base", "pool", "dev", "test")


# ----------------------------------------------------------------------------- locating raw data
def find_labels(paths: Paths, split: str) -> Path:
    """Label source for 'train' / 'val'. Accepts the 3 BDD100K label layouts (see config)."""
    given = paths.labels_train if split == "train" else paths.labels_val
    if given and given != "auto":
        p = Path(given) if Path(given).is_absolute() else paths.bdd_root / given
        if not p.exists():
            raise SystemExit(f"label path not found: {p}")
        return p
    for pattern in (f"det_{split}.json", f"bdd100k_labels_images_{split}.json"):
        hits = sorted(paths.bdd_root.rglob(pattern))
        if hits:
            return hits[0]
    for d in sorted(paths.bdd_root.rglob(split)):
        if d.is_dir() and d.parent.name == "100k" and "labels" in d.parts and any(d.glob("*.json")):
            return d
    raise SystemExit(f"No BDD100K {split} labels found under {paths.bdd_root}. "
                     f"Expected det_{split}.json, bdd100k_labels_images_{split}.json or labels/100k/{split}/*.json")


def find_images(paths: Paths, split: str) -> Path:
    given = paths.images_train if split == "train" else paths.images_val
    if given.exists():
        return given
    for d in sorted(paths.bdd_root.rglob(split)):
        if d.is_dir() and d.parent.name == "100k" and "images" in d.parts:
            return d
    raise SystemExit(f"No BDD100K {split} images found under {paths.bdd_root} (expected images/100k/{split}/*.jpg)")


def load_frames(src: Path) -> list[dict]:
    """Normalise any BDD label layout to [{'name': 'x.jpg', 'attributes': {...}, 'labels': [...]}]."""
    if src.is_dir():
        raw = []
        for f in tqdm(sorted(src.glob("*.json")), desc=f"read {src.name} labels"):
            with open(f, encoding="utf-8") as fh:
                raw.append(json.load(fh))
    else:
        with open(src, encoding="utf-8") as fh:
            raw = json.load(fh)
    frames = []
    for fr in raw:
        labels = fr.get("labels")
        if labels is None and fr.get("frames"):           # per-image format: frames[0].objects
            labels = fr["frames"][0].get("objects") or []
        name = fr["name"] if str(fr["name"]).endswith(".jpg") else f"{fr['name']}.jpg"
        frames.append({"name": name, "attributes": fr.get("attributes") or {}, "labels": labels or []})
    return frames


# ----------------------------------------------------------------------------- parsing
def parse_bdd(src: Path, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    names = class_names(cfg)
    cls_index = {n: i for i, n in enumerate(names)}
    aliases = cfg.get("category_aliases") or {}
    W, H = cfg["image_size"]
    min_box = cfg["split"]["min_box_size"]
    frames = load_frames(src)
    print(f"[labels] {src} -> {len(frames)} frames")

    img_rows, box_rows = [], []
    for fr in frames:
        name = fr["name"]
        a = fr.get("attributes") or {}
        img_rows.append({"name": name, "timeofday": a.get("timeofday", "undefined"),
                         "weather": a.get("weather", "undefined"), "scene": a.get("scene", "undefined")})
        for lb in fr.get("labels") or []:
            c = aliases.get(lb.get("category"), lb.get("category"))
            b = lb.get("box2d")
            if c not in cls_index or not b:
                continue
            x1, y1 = max(0.0, float(b["x1"])), max(0.0, float(b["y1"]))
            x2, y2 = min(float(W), float(b["x2"])), min(float(H), float(b["y2"]))
            if x2 - x1 < min_box or y2 - y1 < min_box:
                continue
            la = lb.get("attributes") or {}
            box_rows.append({"name": name, "cls": cls_index[c], "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                             "area": (x2 - x1) * (y2 - y1),
                             "occluded": bool(la.get("occluded", False)),
                             "truncated": bool(la.get("truncated", False))})
    images = pd.DataFrame(img_rows).drop_duplicates("name")
    boxes = pd.DataFrame(box_rows, columns=["name", "cls", "x1", "y1", "x2", "y2", "area", "occluded", "truncated"])
    return add_image_stats(images, boxes, cfg), boxes


def add_image_stats(images: pd.DataFrame, boxes: pd.DataFrame, cfg) -> pd.DataFrame:
    names = class_names(cfg)
    rare = [names.index(c) for c in cfg["rare_classes"]]
    g = boxes.groupby("name")
    stats = pd.DataFrame({
        "n_boxes": g.size(),
        "n_small": g["area"].apply(lambda a: int((a < cfg["small_area"]).sum())),
        "n_occluded": g["occluded"].sum().astype(int),
    })
    counts = boxes.pivot_table(index="name", columns="cls", aggfunc="size", fill_value=0)
    for i, n in enumerate(names):
        stats[class_col(n)] = counts[i] if i in counts.columns else 0
    stats["has_rare"] = stats[[class_col(names[i]) for i in rare]].sum(axis=1) > 0
    out = images.merge(stats, left_on="name", right_index=True, how="left")
    num_cols = [c for c in stats.columns if c != "has_rare"]
    out[num_cols] = out[num_cols].fillna(0).astype(int)
    out["has_rare"] = out["has_rare"].fillna(False).astype(bool)
    return out


# ----------------------------------------------------------------------------- sampling
def stratified_take(df: pd.DataFrame, n: int, keys: list[str], rng: np.random.Generator) -> pd.DataFrame:
    """Sample exactly n rows, proportional per stratum (largest-remainder rounding)."""
    if n is None or n >= len(df):
        return df.copy()
    strata = df.groupby(keys).indices
    sizes = np.array([len(v) for v in strata.values()], dtype=float)
    quota = sizes * n / sizes.sum()
    take = np.floor(quota).astype(int)
    for i in np.argsort(-(quota - take))[: n - take.sum()]:
        take[i] += 1
    picked = []
    for (idx, k) in zip(strata.values(), take):
        if k > 0:
            picked.extend(rng.choice(idx, size=k, replace=False))
    return df.iloc[np.sort(picked)].copy()


# ----------------------------------------------------------------------------- writing
def place(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        return
    if mode == "symlink":
        try:
            os.symlink(src, dst)
            return
        except OSError:
            mode = "copy"
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def write_split(paths: Paths, cfg, split: str, images: pd.DataFrame, boxes: pd.DataFrame, src_dir: Path,
                check_images: bool) -> None:
    W, H = cfg["image_size"]
    img_dir, lbl_dir = paths.split_images_dir(split), paths.yolo / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    by_name = {k: v for k, v in boxes.groupby("name")}
    mode = cfg["split"]["link_mode"]
    for name in tqdm(images["name"], desc=f"write {split}"):
        if check_images:
            place(src_dir / name, img_dir / name, mode)
        lines = []
        b = by_name.get(name)
        if b is not None:
            cx = (b.x1 + b.x2) / 2 / W
            cy = (b.y1 + b.y2) / 2 / H
            bw = (b.x2 - b.x1) / W
            bh = (b.y2 - b.y1) / H
            lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in zip(b.cls, cx, cy, bw, bh)]
        (lbl_dir / (Path(name).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    paths.meta.mkdir(parents=True, exist_ok=True)
    images.to_csv(paths.images_csv(split), index=False)
    boxes[boxes["name"].isin(set(images["name"]))].to_csv(paths.boxes_csv(split), index=False)


def split_summary(splits: dict[str, pd.DataFrame], cfg) -> pd.DataFrame:
    rows = []
    for s, df in splits.items():
        rows.append({"split": s, "group": "n_images", "key": "", "value": len(df)})
        for col in ("timeofday", "weather", "scene"):
            for k, v in df[col].value_counts(normalize=True).items():
                rows.append({"split": s, "group": col, "key": k, "value": round(float(v), 4)})
        for n in class_names(cfg):
            rows.append({"split": s, "group": "boxes", "key": n, "value": int(df[class_col(n)].sum())})
        rows.append({"split": s, "group": "share", "key": "has_rare", "value": round(float(df["has_rare"].mean()), 4)})
        rows.append({"split": s, "group": "mean", "key": "n_small", "value": round(float(df["n_small"].mean()), 2)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def run(cfg: dict, overwrite: bool = False, check_images: bool = True) -> dict[str, pd.DataFrame]:
    paths = Paths(cfg)
    sc = cfg["split"]
    if paths.yolo.exists() and any(paths.yolo.iterdir()):
        if not overwrite:
            raise SystemExit(f"{paths.yolo} already exists. Use --overwrite to rebuild.")
        shutil.rmtree(paths.yolo)
        shutil.rmtree(paths.meta, ignore_errors=True)

    rng = np.random.default_rng(cfg["seed"])
    tr_img, tr_box = parse_bdd(find_labels(paths, "train"), cfg)
    va_img, va_box = parse_bdd(find_labels(paths, "val"), cfg)

    if check_images:
        paths.images_train, paths.images_val = find_images(paths, "train"), find_images(paths, "val")
        print(f"[images] train={paths.images_train} val={paths.images_val}")
        on_disk_tr = set(os.listdir(paths.images_train))
        on_disk_va = set(os.listdir(paths.images_val))
        tr_img = tr_img[tr_img["name"].isin(on_disk_tr)]
        va_img = va_img[va_img["name"].isin(on_disk_va)]
    if sc["drop_empty"]:
        tr_img = tr_img[tr_img["n_boxes"] > 0]
        va_img = va_img[va_img["n_boxes"] > 0]
    print(f"train frames usable: {len(tr_img)} | val frames usable: {len(va_img)}")

    keys = sc["stratify_by"]
    need = sc["n_base"] + sc["n_pool"] + sc["n_dev"]
    if need > len(tr_img):
        raise SystemExit(f"Requested {need} train images but only {len(tr_img)} available.")
    base = stratified_take(tr_img, sc["n_base"], keys, rng)
    rest = tr_img[~tr_img["name"].isin(base["name"])]
    pool = stratified_take(rest, sc["n_pool"], keys, rng)
    rest = rest[~rest["name"].isin(pool["name"])]
    dev = stratified_take(rest, sc["n_dev"], keys, rng)
    test = stratified_take(va_img, sc["n_test"], keys, rng)
    splits = {"base": base, "pool": pool, "dev": dev, "test": test}

    # disjointness check
    sets = {k: set(v["name"]) for k, v in splits.items() if k != "test"}
    overlap = sum(len(sets[a] & sets[b]) for a in sets for b in sets if a < b)
    assert overlap == 0, "train-derived splits overlap!"
    print("split sizes:", {k: len(v) for k, v in splits.items()}, "| overlap = 0")

    for s, df in splits.items():
        src = paths.images_val if s == "test" else paths.images_train
        write_split(paths, cfg, s, df, va_box if s == "test" else tr_box, src, check_images)

    write_data_yaml(paths.yolo / "base.yaml", cfg, "images/base", "images/dev")
    write_data_yaml(paths.yolo / "test.yaml", cfg, "images/base", "images/test")
    split_summary(splits, cfg).to_csv(paths.meta / "split_summary.csv", index=False)
    print(f"done -> {paths.work}")
    return splits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-check-images", action="store_true", help="skip image existence check/linking")
    ap.add_argument("--link-mode", choices=["symlink", "hardlink", "copy"], help="override split.link_mode")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.link_mode:
        cfg["split"]["link_mode"] = a.link_mode
    run(cfg, overwrite=a.overwrite, check_images=not a.no_check_images)


if __name__ == "__main__":
    main()
