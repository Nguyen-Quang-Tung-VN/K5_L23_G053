"""Build a new YOLO work directory (e.g. data/work_v2 for 6B) directly from an existing data/work/
without re-downloading raw BDD100K (~7 GB).

Preserves zero-leakage train/val separation:
  - D_base, D_pool, D_dev are drawn strictly from source {base, pool, dev} (BDD100K train).
  - D_test is drawn strictly from source {test} (BDD100K val).
  - Remaps classes via target config's `classes` + `category_aliases` (e.g. bicycle+motorcycle -> two_wheeler).
  - Applies target `min_box_size` UNIFORMLY across all 4 splits.
  - Supports `split.base_bias` for Phase-1 daytime-normal baseline sampling.

Usage:
  python scripts/resplit_from_work.py --config configs/project_v2_6b.yaml --src-work data/work --overwrite
"""
from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.common import ROOT, Paths, all_slices, class_col, class_names, load_config, write_data_yaml
from pipeline.prepare_data import add_image_stats, biased_base_take, split_summary, stratified_take

SPLITS = ("base", "pool", "dev", "test")


def _remap_and_filter(images: pd.DataFrame, boxes: pd.DataFrame, src_classes: list[str], dst_cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    dst_names = class_names(dst_cfg)
    dst_idx = {n: i for i, n in enumerate(dst_names)}
    aliases = dst_cfg.get("category_aliases") or {}
    W, H = dst_cfg["image_size"]
    min_box = float(dst_cfg["split"]["min_box_size"])

    old_to_new: dict[int, int] = {}
    for old_i, old_name in enumerate(src_classes):
        mapped = aliases.get(old_name, old_name)
        if mapped in dst_idx:
            old_to_new[old_i] = dst_idx[mapped]

    n_raw = len(boxes)
    b = boxes[boxes["cls"].isin(old_to_new)].copy()
    n_dropped_cls = n_raw - len(b)
    b["cls"] = b["cls"].map(old_to_new).astype(int)
    b["x1"] = b["x1"].clip(0.0, float(W))
    b["y1"] = b["y1"].clip(0.0, float(H))
    b["x2"] = b["x2"].clip(0.0, float(W))
    b["y2"] = b["y2"].clip(0.0, float(H))
    keep_sz = ((b["x2"] - b["x1"]) >= min_box) & ((b["y2"] - b["y1"]) >= min_box)
    n_dropped_small = int((~keep_sz).sum())
    b = b[keep_sz].copy()
    b["area"] = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
    b = b[["name", "cls", "x1", "y1", "x2", "y2", "area", "occluded", "truncated"]].reset_index(drop=True)

    base_meta = images[["name", "timeofday", "weather", "scene"]].drop_duplicates("name").reset_index(drop=True)
    im = add_image_stats(base_meta, b, dst_cfg)
    n_empty = int((im["n_boxes"] == 0).sum())
    if dst_cfg["split"].get("drop_empty", True):
        im = im[im["n_boxes"] > 0].reset_index(drop=True)
    b = b[b["name"].isin(set(im["name"]))].reset_index(drop=True)
    stats = {
        "n_raw_boxes": n_raw,
        "n_dropped_cls": n_dropped_cls,
        "n_dropped_small": n_dropped_small,
        "n_boxes_kept": len(b),
        "n_empty_imgs": n_empty,
        "n_imgs_kept": len(im),
    }
    return im, b, stats


def _write_split_fast(paths: Paths, cfg: dict, split: str, images: pd.DataFrame, boxes: pd.DataFrame,
                      src_map: dict[str, Path], max_workers: int = 8) -> None:
    W, H = cfg["image_size"]
    img_dir = paths.split_images_dir(split)
    lbl_dir = paths.yolo / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    names = images["name"].tolist()

    def _copy_one(nm: str):
        dst = img_dir / nm
        if not dst.exists():
            shutil.copy2(src_map[nm], dst)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(tqdm(ex.map(_copy_one, names), total=len(names), desc=f"copy {split} imgs"))

    by_name = {k: v for k, v in boxes.groupby("name")}
    for nm in tqdm(names, desc=f"write {split} labels"):
        b = by_name.get(nm)
        lines = []
        if b is not None:
            cx = (b["x1"] + b["x2"]) / 2.0 / W
            cy = (b["y1"] + b["y2"]) / 2.0 / H
            bw = (b["x2"] - b["x1"]) / W
            bh = (b["y2"] - b["y1"]) / H
            lines = [f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in zip(b["cls"], cx, cy, bw, bh)]
        (lbl_dir / (Path(nm).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    paths.meta.mkdir(parents=True, exist_ok=True)
    images.to_csv(paths.images_csv(split), index=False)
    boxes[boxes["name"].isin(set(names))].to_csv(paths.boxes_csv(split), index=False)


def _write_report(paths: Paths, cfg: dict, splits: dict[str, pd.DataFrame], tr_stats: dict, va_stats: dict) -> Path:
    names = class_names(cfg)
    sc = cfg["split"]
    lines = [
        f"# Báo cáo chia dữ liệu V2 ({cfg['project_name']})",
        "",
        f"Tạo tự động bởi `scripts/resplit_from_work.py` lúc {datetime.now():%Y-%m-%d %H:%M}. Seed = **{cfg['seed']}**.",
        "",
        f"- **Số class ({len(names)}):** " + ", ".join(f"`{i}: {n}`" for i, n in enumerate(names)),
        f"- **Class hiếm (`rare_classes`):** {', '.join(f'`{c}`' for c in cfg['rare_classes'])}",
        f"- **Lọc box đồng nhất cả 4 tập:** `min_box_size = {sc['min_box_size']} px` trên ảnh {cfg['image_size'][0]}×{cfg['image_size'][1]}",
        f"- **Chế độ `D_base`:** `{sc.get('base_bias', 'stratified')}`",
        f"- **Lọc từ nguồn train (32k):** giữ **{tr_stats['n_imgs_kept']:,}** ảnh, **{tr_stats['n_boxes_kept']:,}** box (bỏ {tr_stats['n_dropped_cls']:,} box ngoài 6 class + {tr_stats['n_dropped_small']:,} box < {sc['min_box_size']}px)",
        f"- **Lọc từ nguồn val (10k):** giữ **{va_stats['n_imgs_kept']:,}** ảnh, **{va_stats['n_boxes_kept']:,}** box (bỏ {va_stats['n_dropped_cls']:,} box ngoài 6 class + {va_stats['n_dropped_small']:,} box < {sc['min_box_size']}px)",
        "",
        "## Tổng hợp 4 tập (Tổng trùng = 0)",
        "",
        "| Tập | Số ảnh | % Daytime | % Night | % Rain/Snow | % Has Rare | Box/ảnh |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in SPLITS:
        d = splits[s]
        lines.append(
            f"| `{s}` | {len(d):,} | {100*d['timeofday'].eq('daytime').mean():.1f}% | "
            f"{100*d['timeofday'].eq('night').mean():.1f}% | "
            f"{100*d['weather'].isin(['rainy', 'snowy']).mean():.1f}% | "
            f"{100*d['has_rare'].mean():.1f}% | {d['n_boxes'].mean():.1f} |"
        )
    te_masks = all_slices(splits["test"], cfg)
    lines += [
        "",
        f"- **`Test_hard` (locked):** {int(te_masks['test_hard'].sum()):,} ảnh ({100*te_masks['test_hard'].mean():.1f}% `D_test`)",
        f"- **`Test_normal` (locked):** {int(te_masks['test_normal'].sum()):,} ảnh ({100*te_masks['test_normal'].mean():.1f}% `D_test`)",
        "",
        "## Số box theo class",
        "",
        "| Class | base | pool | dev | test |",
        "|---|---:|---:|---:|---:|",
    ]
    for n in names:
        col = class_col(n)
        lines.append(f"| `{n}` | " + " | ".join(f"{int(splits[s][col].sum()):,}" for s in SPLITS) + " |")
    out = paths.meta / "data_selection_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/project_v2_6b.yaml")
    ap.add_argument("--src-config", default="configs/project.yaml")
    ap.add_argument("--src-work", default="data/work")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    src_cfg = load_config(a.src_config)
    dst_cfg = load_config(a.config)
    src_work = (ROOT / a.src_work).resolve() if not Path(a.src_work).is_absolute() else Path(a.src_work).resolve()
    paths = Paths(dst_cfg)

    if paths.work == src_work:
        raise SystemExit("Refusing to overwrite src_work in place! Set a different paths.work_dir in target config.")
    if paths.yolo.exists() and any(paths.yolo.iterdir()):
        if not a.overwrite:
            raise SystemExit(f"{paths.yolo} already exists. Pass --overwrite to rebuild.")
        shutil.rmtree(paths.yolo)
        shutil.rmtree(paths.meta, ignore_errors=True)

    print(f"[resplit] source={src_work} -> target={paths.work}")
    tr_imgs_list, tr_boxes_list, tr_src_map = [], [], {}
    for sp in ("base", "pool", "dev"):
        im = pd.read_csv(src_work / "meta" / f"images_{sp}.csv")
        bx = pd.read_csv(src_work / "meta" / f"boxes_{sp}.csv")
        tr_imgs_list.append(im)
        tr_boxes_list.append(bx)
        img_dir = src_work / "yolo" / "images" / sp
        for nm in im["name"]:
            tr_src_map[nm] = img_dir / nm

    tr_img_raw = pd.concat(tr_imgs_list, ignore_index=True)
    tr_box_raw = pd.concat(tr_boxes_list, ignore_index=True)

    va_img_raw = pd.read_csv(src_work / "meta" / "images_test.csv")
    va_box_raw = pd.read_csv(src_work / "meta" / "boxes_test.csv")
    va_src_map = {nm: (src_work / "yolo" / "images" / "test" / nm) for nm in va_img_raw["name"]}

    src_classes = class_names(src_cfg)
    tr_img, tr_box, tr_stats = _remap_and_filter(tr_img_raw, tr_box_raw, src_classes, dst_cfg)
    va_img, va_box, va_stats = _remap_and_filter(va_img_raw, va_box_raw, src_classes, dst_cfg)
    print(f"[resplit] usable train={len(tr_img):,} ({len(tr_box):,} boxes) | val={len(va_img):,} ({len(va_box):,} boxes)")

    sc = dst_cfg["split"]
    keys = sc["stratify_by"]
    rng = np.random.default_rng(dst_cfg["seed"])

    if sc.get("base_bias"):
        base = biased_base_take(tr_img, sc["n_base"], sc["base_bias"], rng)
    else:
        base = stratified_take(tr_img, sc["n_base"], keys, rng)
    rest = tr_img[~tr_img["name"].isin(base["name"])]
    pool = stratified_take(rest, sc["n_pool"], keys, rng)
    rest = rest[~rest["name"].isin(pool["name"])]
    dev = stratified_take(rest, sc["n_dev"], keys, rng)
    test = stratified_take(va_img, sc["n_test"], keys, rng)

    splits = {"base": base, "pool": pool, "dev": dev, "test": test}
    all_sets = {k: set(v["name"]) for k, v in splits.items()}
    overlap = sum(len(all_sets[x] & all_sets[y]) for i, x in enumerate(SPLITS) for y in SPLITS[i + 1:])
    assert overlap == 0, f"Overlap detected: {overlap}"
    print("[resplit] split sizes:", {k: len(v) for k, v in splits.items()}, "| overlap = 0")

    for s in SPLITS:
        _write_split_fast(paths, dst_cfg, s, splits[s], va_box if s == "test" else tr_box,
                          va_src_map if s == "test" else tr_src_map)

    write_data_yaml(paths.yolo / "base.yaml", dst_cfg, "images/base", "images/dev")
    write_data_yaml(paths.yolo / "test.yaml", dst_cfg, "images/base", "images/test")
    summary = split_summary(splits, dst_cfg)
    summary.to_csv(paths.meta / "split_summary.csv", index=False)
    rep = _write_report(paths, dst_cfg, splits, tr_stats, va_stats)
    print(f"[resplit] report -> {rep}")
    print(f"[resplit] DONE -> {paths.work}")


if __name__ == "__main__":
    main()
