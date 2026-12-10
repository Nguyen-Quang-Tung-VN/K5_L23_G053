"""Deep post-hoc diagnostics aligned with Workshop 09 (Data Mining), Workshop 10 (Failure Analysis),
and MLOps Data Loop standards.

Computes from cached `preds_test.csv.gz`, `results.csv`, `bootstrap_ci.csv`, and `review_sheet.csv`
(zero data leakage, zero retraining) and writes structured artifacts into `runs/diagnostics/`:
  - timeofday_weather_matrix.csv        (Workshop 09 Slide 9: 2D n_images + mAP + recall)
  - condition_attribute_matrix.csv      (Workshop 09 Slide 5: 2D condition x box attribute + weak flag)
  - confusion_matrix_<tag>.csv          (Workshop 10 Slide 16: 10x10 row-% + Miss column)
  - error_breakdown_comparison.csv      (Workshop 09 Slide 10 / 10 Slide 14: 5 error types + FP/img)
  - tide_oracle_baseline.csv            (Workshop 10 Slide 15: exact Oracle Delta-mAP per error type)
  - recall_vs_train_share.csv           (Workshop 10 Slide 17: recall vs % in D_base train)
  - rescued_cases_<tag>.csv             (Object-level FN->TP rescued cases & VRU counts per D_test image)
  - rescued_summary.json                (Totals: rescued FN->TP, regressed TP->FN, net rescued, VRU)
  - vru_metrics.csv                     (VRU safety APs across all models)
  - label_noise_audit.json              (Workshop 10 Slide 21: 4-bucket breakdown of P1 top-200 audit)
  - highconf_fp_candidates.csv          (Workshop 10 Slide 23: FP conf>=0.80 missing-GT finder)
  - plasticity_stability_gate.csv       (Plasticity Test_hard vs Stability Test_normal + 3-Gate Release Gate)

Usage:
  python -m pipeline.diagnostics [--config configs/project.yaml]
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.common import Paths, all_slices, class_names, collect_results, load_config, load_preds, load_split
from pipeline.evaluate import build_coco_gt, coco_eval_slices, size_bucket
from pipeline.matching import analyze, iou_matrix

VRU_CLASSES = ["pedestrian", "rider", "motorcycle", "bicycle", "two_wheeler"]


def discover_evaluated_models(paths: Paths) -> dict[str, tuple[int, str, Path]]:
    """Return ordered map: label -> (round, exp, preds_test.csv.gz path)."""
    out: dict[str, tuple[int, str, Path]] = {}
    b = paths.runs / "baseline" / "eval" / "preds_test.csv.gz"
    if b.exists():
        out["baseline"] = (0, "baseline", b)
    for rdir in sorted(paths.runs.glob("round_*")):
        try:
            rnd = int(rdir.name.split("_")[1])
        except (IndexError, ValueError):
            continue
        for p in sorted(rdir.glob("*/eval/preds_test.csv.gz")):
            exp = p.parent.parent.name
            out[f"R{rnd}_{exp}"] = (rnd, exp, p)
    return out


def compute_confusion_matrix_with_miss(gt: pd.DataFrame, preds: pd.DataFrame, cfg: dict,
                                       conf_thr: float = 0.30, iou_thr: float = 0.50) -> pd.DataFrame:
    """Workshop 10 Slide 16: N x (N+1) detection confusion matrix (row-% + Miss column)."""
    names = class_names(cfg)
    n_cls = len(names)
    counts = np.zeros((n_cls, n_cls + 1), dtype=int)  # last col = Miss (FN)

    p_f = preds[preds["conf"] >= conf_thr].reset_index(drop=True)
    g_f = gt.reset_index(drop=True)
    g_idx = g_f.groupby("name").indices
    p_idx = p_f.groupby("name").indices
    cols = ["x1", "y1", "x2", "y2"]
    G, P = g_f[cols].to_numpy(float), p_f[cols].to_numpy(float)
    gc, pc, pf = g_f["cls"].to_numpy(int), p_f["cls"].to_numpy(int), p_f["conf"].to_numpy(float)

    for name, a in g_idx.items():
        b = p_idx.get(name)
        g_xy, g_c = G[a], gc[a]
        n_g = len(a)
        if b is None or len(b) == 0:
            for c in g_c:
                counts[c, n_cls] += 1
            continue
        p_xy, p_c, p_s = P[b], pc[b], pf[b]
        order = np.argsort(-p_s, kind="stable")
        p_xy, p_c = p_xy[order], p_c[order]
        ious = iou_matrix(p_xy, g_xy)  # (n_p, n_g)
        g_used = np.zeros(n_g, dtype=bool)
        p_used = np.zeros(len(order), dtype=bool)
        # Pass 1: exact same-class matches (TP)
        for i in range(len(order)):
            cand = np.where((g_c == p_c[i]) & ~g_used, ious[i], -1.0)
            j = int(np.argmax(cand))
            if cand[j] >= iou_thr:
                g_used[j] = True
                p_used[i] = True
                counts[g_c[j], p_c[i]] += 1
        # Pass 2: cross-class matches (classification error on remaining unmatched GTs)
        for i in range(len(order)):
            if p_used[i]:
                continue
            cand = np.where(~g_used, ious[i], -1.0)
            if len(cand) == 0:
                break
            j = int(np.argmax(cand))
            if cand[j] >= iou_thr:
                g_used[j] = True
                p_used[i] = True
                counts[g_c[j], p_c[i]] += 1
        # Remaining unmatched GTs -> Miss (FN)
        for j in range(n_g):
            if not g_used[j]:
                counts[g_c[j], n_cls] += 1

    col_names = names + ["Miss"]
    df_counts = pd.DataFrame(counts, index=names, columns=col_names)
    row_totals = df_counts.sum(axis=1).replace(0, 1)
    df_pct = df_counts.div(row_totals, axis=0) * 100.0
    df_pct.insert(0, "n_gt", df_counts.sum(axis=1))
    return df_pct.round(2)


def compute_tide_oracle_baseline(images: pd.DataFrame, boxes: pd.DataFrame, base_preds: pd.DataFrame,
                                 cfg: dict) -> pd.DataFrame:
    """Workshop 10 Slide 15: Exact Oracle Delta-mAP on D_test when fixing each error category."""
    mcfg, ecfg = cfg["mining"], cfg["eval"]
    n_cls = len(class_names(cfg))
    coco_gt, name2id = build_coco_gt(images, boxes, cfg)
    all_ids = {"all": [name2id[n] for n in images["name"]]}

    base_map = coco_eval_slices(coco_gt, name2id, base_preds, all_ids, n_cls, ecfg["max_det"])["all"]["mAP"]
    gt_out, pr_out = analyze(boxes, base_preds, mcfg["conf_thr"], mcfg["iou_match"], mcfg["iou_good"])

    # Build index of predictions at conf >= conf_thr to perform surgical oracle fixes
    lo_preds = base_preds[base_preds["conf"] < mcfg["conf_thr"]].copy()
    hi_preds = pr_out.copy()

    # 1. Fix Background FP: drop fp_bg predictions
    p_no_bg = pd.concat([hi_preds[hi_preds["status"] != "fp_bg"].drop(columns=["status"]), lo_preds], ignore_index=True)
    map_no_bg = coco_eval_slices(coco_gt, name2id, p_no_bg, all_ids, n_cls, ecfg["max_det"])["all"]["mAP"]

    # 2. Fix Duplicate FP: drop fp_dup predictions
    p_no_dup = pd.concat([hi_preds[hi_preds["status"] != "fp_dup"].drop(columns=["status"]), lo_preds], ignore_index=True)
    map_no_dup = coco_eval_slices(coco_gt, name2id, p_no_dup, all_ids, n_cls, ecfg["max_det"])["all"]["mAP"]

    # Build fast NumPy lookup per image for GT boxes
    g_arr_xy = boxes[["x1", "y1", "x2", "y2"]].to_numpy(float)
    g_arr_cls = boxes["cls"].to_numpy(int)
    g_groups = boxes.groupby("name").indices

    # 3. Fix Classification error: correct fp_cls class to overlapping GT class (NumPy fast path)
    p_fix_cls = hi_preds.copy()
    cls_mask = (p_fix_cls["status"] == "fp_cls").to_numpy()
    if cls_mask.any():
        p_cls_arr = p_fix_cls["cls"].to_numpy(int).copy()
        p_xy_arr = p_fix_cls[["x1", "y1", "x2", "y2"]].to_numpy(float)
        p_names_arr = p_fix_cls["name"].to_numpy()
        for idx in np.flatnonzero(cls_mask):
            g_idx = g_groups.get(p_names_arr[idx])
            if g_idx is not None and len(g_idx):
                ious = iou_matrix(p_xy_arr[idx:idx + 1], g_arr_xy[g_idx])[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= mcfg["iou_match"]:
                    p_cls_arr[idx] = g_arr_cls[g_idx[best_j]]
        p_fix_cls["cls"] = p_cls_arr
    p_fix_cls_all = pd.concat([p_fix_cls.drop(columns=["status"]), lo_preds], ignore_index=True)
    map_fix_cls = coco_eval_slices(coco_gt, name2id, p_fix_cls_all, all_ids, n_cls, ecfg["max_det"])["all"]["mAP"]

    # 4. Fix Localization (tp_loose): snap tp_loose box coordinates to matched GT coordinates (NumPy fast path)
    p_fix_loc = hi_preds.copy()
    loc_mask = (p_fix_loc["status"] == "tp_loose").to_numpy()
    if loc_mask.any():
        p_xy_arr = p_fix_loc[["x1", "y1", "x2", "y2"]].to_numpy(float).copy()
        p_cls_arr = p_fix_loc["cls"].to_numpy(int)
        p_names_arr = p_fix_loc["name"].to_numpy()
        for idx in np.flatnonzero(loc_mask):
            g_idx = g_groups.get(p_names_arr[idx])
            if g_idx is not None and len(g_idx):
                same = g_idx[g_arr_cls[g_idx] == p_cls_arr[idx]]
                if len(same):
                    ious = iou_matrix(p_xy_arr[idx:idx + 1], g_arr_xy[same])[0]
                    best_j = int(np.argmax(ious))
                    if ious[best_j] >= mcfg["iou_match"]:
                        p_xy_arr[idx] = g_arr_xy[same[best_j]]
        p_fix_loc[["x1", "y1", "x2", "y2"]] = p_xy_arr
    p_fix_loc_all = pd.concat([p_fix_loc.drop(columns=["status"]), lo_preds], ignore_index=True)
    map_fix_loc = coco_eval_slices(coco_gt, name2id, p_fix_loc_all, all_ids, n_cls, ecfg["max_det"])["all"]["mAP"]

    # 5. Fix Missed (FN): inject missed GT boxes as perfect detections
    fn_gt = gt_out[gt_out["status"] == "fn"][["name", "cls", "x1", "y1", "x2", "y2"]].copy()
    fn_gt["conf"] = 0.999
    p_fix_fn = pd.concat([base_preds, fn_gt[["name", "cls", "conf", "x1", "y1", "x2", "y2"]]], ignore_index=True)
    map_fix_fn = coco_eval_slices(coco_gt, name2id, p_fix_fn, all_ids, n_cls, ecfg["max_det"])["all"]["mAP"]

    rows = [
        {"error_type": "Missed (FN)", "code": "Miss", "count": int((gt_out["status"] == "fn").sum()),
         "base_mAP": base_map, "oracle_mAP": map_fix_fn, "delta_mAP_pts": (map_fix_fn - base_map) * 100},
        {"error_type": "Localization (IoU 0.5-0.75)", "code": "Loc", "count": int((gt_out["status"] == "tp_loose").sum()),
         "base_mAP": base_map, "oracle_mAP": map_fix_loc, "delta_mAP_pts": (map_fix_loc - base_map) * 100},
        {"error_type": "Background FP", "code": "Bkg", "count": int((hi_preds["status"] == "fp_bg").sum()),
         "base_mAP": base_map, "oracle_mAP": map_no_bg, "delta_mAP_pts": (map_no_bg - base_map) * 100},
        {"error_type": "Classification (Wrong Class)", "code": "Cls", "count": int((hi_preds["status"] == "fp_cls").sum()),
         "base_mAP": base_map, "oracle_mAP": map_fix_cls, "delta_mAP_pts": (map_fix_cls - base_map) * 100},
        {"error_type": "Duplicate FP", "code": "Dup", "count": int((hi_preds["status"] == "fp_dup").sum()),
         "base_mAP": base_map, "oracle_mAP": map_no_dup, "delta_mAP_pts": (map_no_dup - base_map) * 100},
    ]
    return pd.DataFrame(rows).sort_values("delta_mAP_pts", ascending=False).reset_index(drop=True)


def compute_2d_weak_matrices(images: pd.DataFrame, boxes: pd.DataFrame, model_preds: dict[str, pd.DataFrame],
                             model_gt_out: dict[str, pd.DataFrame], cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Workshop 09 Slides 5 & 9: Real BDD100K 2D matrices (Timeofday x Weather & Condition x Attribute)."""
    ecfg = cfg["eval"]
    n_cls = len(class_names(cfg))
    coco_gt, name2id = build_coco_gt(images, boxes, cfg)

    tods = ["daytime", "dawn/dusk", "night"]
    weathers = ["clear", "partly cloudy", "overcast", "rainy", "snowy"]
    cell_ids: dict[str, list[int]] = {}
    cell_meta: list[dict] = []
    for tod in tods:
        for w in weathers:
            sub = images[(images["timeofday"] == tod) & (images["weather"] == w)]
            key = f"{tod}__{w}"
            if len(sub) > 0:
                cell_ids[key] = [name2id[n] for n in sub["name"]]
            cell_meta.append({"timeofday": tod, "weather": w, "key": key, "n_images": int(len(sub))})

    # Compute exact COCO mAP per 2D cell for each selected model
    cell_maps: dict[str, dict[str, float]] = {}
    for mname, preds in model_preds.items():
        res = coco_eval_slices(coco_gt, name2id, preds, cell_ids, n_cls, ecfg["max_det"])
        cell_maps[mname] = {k: v["mAP"] * 100.0 for k, v in res.items()}

    # Also compute recall per cell (pre-merge once per model)
    tw_rows = []
    img_tw = images[["name", "timeofday", "weather"]].copy()
    gt_tw_by_m = {mname: model_gt_out[mname].merge(img_tw, on="name", how="left") for mname in model_preds}
    for meta in cell_meta:
        row = {"timeofday": meta["timeofday"], "weather": meta["weather"], "n_images": meta["n_images"]}
        key = meta["key"]
        for mname in model_preds:
            g = gt_tw_by_m[mname]
            sub_g = g[(g["timeofday"] == meta["timeofday"]) & (g["weather"] == meta["weather"])]
            row[f"mAP_{mname}"] = round(cell_maps[mname].get(key, float("nan")), 2) if meta["n_images"] >= 20 else np.nan
            row[f"recall_{mname}"] = round(float(sub_g["status"].isin(["tp", "tp_loose"]).mean()) * 100.0, 2) if len(sub_g) else np.nan
        tw_rows.append(row)
    tw_df = pd.DataFrame(tw_rows)

    # Matrix 2: Condition (daytime / dawn_dusk / night / rain_snow) x Attribute (large / medium / small / occluded / truncated / crowded)
    img_info = images[["name", "timeofday", "weather", "n_boxes"]].copy()
    cond_defs = {
        "daytime": lambda d: d["timeofday"] == "daytime",
        "dawn/dusk": lambda d: d["timeofday"] == "dawn/dusk",
        "night": lambda d: d["timeofday"] == "night",
        "rain_snow": lambda d: d["weather"].isin(["rainy", "snowy"]),
    }
    attr_defs = {
        "large": lambda d: d["size"] == "large",
        "medium": lambda d: d["size"] == "medium",
        "small": lambda d: d["size"] == "small",
        "occluded": lambda d: d["occluded"].astype(bool),
        "truncated": lambda d: d["truncated"].astype(bool),
        "crowded": lambda d: d["n_boxes"] >= 30,
    }
    ca_rows = []
    # Reference overall recall of baseline
    base_g = model_gt_out["baseline"]
    base_overall_rec = float(base_g["status"].isin(["tp", "tp_loose"]).mean()) * 100.0
    prepared = {}
    for mname, gout in model_gt_out.items():
        d = gout.merge(img_info, on="name", how="left")
        d["size"] = size_bucket(d["area"]).astype(str)
        d["found"] = d["status"].isin(["tp", "tp_loose"])
        prepared[mname] = d

    for cname, cfn in cond_defs.items():
        for aname, afn in attr_defs.items():
            sub0 = prepared["baseline"][cfn(prepared["baseline"]) & afn(prepared["baseline"])]
            row = {"condition": cname, "attribute": aname, "n_boxes": int(len(sub0))}
            for mname, d in prepared.items():
                sub = d[cfn(d) & afn(d)]
                row[f"recall_{mname}"] = round(float(sub["found"].mean()) * 100.0, 2) if len(sub) else np.nan
            row["is_weak_baseline"] = bool(row.get("recall_baseline", 100.0) < base_overall_rec)
            ca_rows.append(row)
    ca_df = pd.DataFrame(ca_rows)
    return tw_df, ca_df


def compute_rescued_cases(images: pd.DataFrame, base_gt: pd.DataFrame, target_gt: pd.DataFrame,
                          base_pr: pd.DataFrame, target_pr: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Object-level diff between baseline and target model on D_test (FN->TP rescued & VRU stats)."""
    names = class_names(cfg)
    vru_ids = {names.index(c) for c in VRU_CLASSES if c in names}

    assert len(base_gt) == len(target_gt), "GT alignment mismatch"
    b_found = base_gt["status"].isin(["tp", "tp_loose"]).to_numpy()
    t_found = target_gt["status"].isin(["tp", "tp_loose"]).to_numpy()
    is_vru = base_gt["cls"].isin(vru_ids).to_numpy()
    is_small = (base_gt["area"].to_numpy() < cfg.get("small_area", 1024))

    rescued = (~b_found) & t_found
    regressed = b_found & (~t_found)

    per_box = pd.DataFrame({
        "name": base_gt["name"].to_numpy(),
        "rescued": rescued.astype(int),
        "regressed": regressed.astype(int),
        "rescued_vru": (rescued & is_vru).astype(int),
        "regressed_vru": (regressed & is_vru).astype(int),
        "rescued_small": (rescued & is_small).astype(int),
    })
    agg = per_box.groupby("name").sum().reset_index()
    agg["net_rescued"] = agg["rescued"] - agg["regressed"]
    agg["net_rescued_vru"] = agg["rescued_vru"] - agg["regressed_vru"]

    b_fp = base_pr[base_pr["status"].isin(["fp_bg", "fp_cls", "fp_dup"])].groupby("name").size().rename("base_fp")
    t_fp = target_pr[target_pr["status"].isin(["fp_bg", "fp_cls", "fp_dup"])].groupby("name").size().rename("target_fp")
    agg = agg.merge(b_fp, on="name", how="left").merge(t_fp, on="name", how="left")
    agg["base_fp"] = agg["base_fp"].fillna(0).astype(int)
    agg["target_fp"] = agg["target_fp"].fillna(0).astype(int)
    agg["fp_reduced"] = agg["base_fp"] - agg["target_fp"]

    agg = agg.merge(images[["name", "timeofday", "weather", "scene", "n_boxes", "n_small", "has_rare"]],
                    on="name", how="left")
    agg = agg.sort_values(["net_rescued_vru", "net_rescued", "rescued", "fp_reduced"],
                          ascending=False).reset_index(drop=True)

    summary = {
        "total_gt_boxes": int(len(base_gt)),
        "rescued_fn_to_tp": int(rescued.sum()),
        "regressed_tp_to_fn": int(regressed.sum()),
        "net_rescued": int(rescued.sum() - regressed.sum()),
        "rescued_vru": int((rescued & is_vru).sum()),
        "regressed_vru": int((regressed & is_vru).sum()),
        "net_rescued_vru": int((rescued & is_vru).sum() - (regressed & is_vru).sum()),
        "rescued_small": int((rescued & is_small).sum()),
        "base_fp_total": int(agg["base_fp"].sum()),
        "target_fp_total": int(agg["target_fp"].sum()),
        "fp_delta": int(agg["target_fp"].sum() - agg["base_fp"].sum()),
    }
    return agg, summary


def summarize_label_noise_audit(review_csv: Path) -> dict:
    """Workshop 10 Slide 21: 4-bucket categorization of P1's 200-image manual BDD100K audit."""
    if not review_csv.exists():
        return {}
    df = pd.read_csv(review_csv)
    issue_y = df[df["label_issue"].astype(str).str.lower().str.strip() == "y"]
    issue_n = df[df["label_issue"].astype(str).str.lower().str.strip() == "n"]
    total = int(len(issue_y) + len(issue_n))
    if total == 0:
        return {"total_reviewed": 0, "label_issue_count": 0, "label_issue_pct": 0.0,
                "genuine_model_error_count": 0, "genuine_model_error_pct": 0.0,
                "buckets": [], "by_rank": {}}

    missing, box_err, wrong_cls = 0, 0, 0
    for note in issue_y["note"].fillna("").astype(str):
        head = note.split(":")[0].lower()
        low = note.lower()
        if "sai" in head or "sai" in low or any(k in low for k in ["wrong class", "nhầm class", "gán nhầm thành", "gán nhầm class"]):
            wrong_cls += 1
        elif any(k in head for k in ["lỗi", "lệch", "gộp", "trùng", "nhiễu"]) or any(k in low for k in ["trượt iou", "vẽ trùng", "vẽ quá rộng"]):
            box_err += 1
        else:
            missing += 1

    # Also verify exact top-50 / top-100 / top-200 noise rates
    def rate(n):
        sub = df.head(n)
        c = int((sub["label_issue"].astype(str).str.lower().str.strip() == "y").sum())
        return {"count": c, "n": len(sub), "pct": round(100.0 * c / max(len(sub), 1), 1)}

    return {
        "total_reviewed": total,
        "label_issue_count": int(len(issue_y)),
        "label_issue_pct": round(100.0 * len(issue_y) / max(total, 1), 1),
        "genuine_model_error_count": int(len(issue_n)),
        "genuine_model_error_pct": round(100.0 * len(issue_n) / max(total, 1), 1),
        "buckets": [
            {"label": "Thiếu nhãn GT (model đúng)", "group": "Vấn đề ở dữ liệu", "count": missing,
             "pct": round(100.0 * missing / max(total, 1), 1)},
            {"label": "Box GT bị lệch / gộp / trùng", "group": "Vấn đề ở dữ liệu", "count": box_err,
             "pct": round(100.0 * box_err / max(total, 1), 1)},
            {"label": "Sai class / mơ hồ guideline", "group": "Vấn đề ở dữ liệu", "count": wrong_cls,
             "pct": round(100.0 * wrong_cls / max(total, 1), 1)},
            {"label": "Lỗi thật của model", "group": "Lỗi model", "count": int(len(issue_n)),
             "pct": round(100.0 * len(issue_n) / max(total, 1), 1)},
        ],
        "by_rank": {"top_50": rate(50), "top_100": rate(100), "top_200": rate(200)},
    }


def export_cvat_xml(image_names: list[str], gt_boxes: pd.DataFrame | None, pred_boxes: pd.DataFrame | None,
                    cfg: dict, conf_thr: float = 0.30, task_name: str = "bdd100k_hard_audit") -> str:
    """Export valid CVAT 1.1 for Images XML containing manual GT boxes + auto candidate detections."""
    names = class_names(cfg)
    W, H = cfg["image_size"]
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(image_names))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "created").text = datetime.now().isoformat(timespec="seconds")
    labels_el = ET.SubElement(task, "labels")
    for n in names:
        lbl = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl, "name").text = n

    gt_grp = gt_boxes.groupby("name") if gt_boxes is not None and len(gt_boxes) else None
    pr_f = pred_boxes[pred_boxes["conf"] >= conf_thr] if pred_boxes is not None and len(pred_boxes) else None
    pr_grp = pr_f.groupby("name") if pr_f is not None and len(pr_f) else None

    for idx, img_name in enumerate(image_names):
        img_el = ET.SubElement(root, "image", id=str(idx), name=str(img_name), width=str(W), height=str(H))
        if gt_grp is not None and img_name in gt_grp.groups:
            for r in gt_grp.get_group(img_name).itertuples():
                box_el = ET.SubElement(
                    img_el, "box",
                    label=names[int(r.cls)],
                    source="manual",
                    occluded=str(int(bool(getattr(r, "occluded", 0)))),
                    xtl=f"{float(r.x1):.2f}", ytl=f"{float(r.y1):.2f}",
                    xbr=f"{float(r.x2):.2f}", ybr=f"{float(r.y2):.2f}",
                    z_order="0",
                )
                ET.SubElement(box_el, "attribute", name="origin").text = "bdd100k_gt"
        if pr_grp is not None and img_name in pr_grp.groups:
            for r in pr_grp.get_group(img_name).itertuples():
                box_el = ET.SubElement(
                    img_el, "box",
                    label=names[int(r.cls)],
                    source="auto",
                    occluded="0",
                    xtl=f"{float(r.x1):.2f}", ytl=f"{float(r.y1):.2f}",
                    xbr=f"{float(r.x2):.2f}", ybr=f"{float(r.y2):.2f}",
                    z_order="1",
                )
                ET.SubElement(box_el, "attribute", name="confidence").text = f"{float(r.conf):.3f}"
                if hasattr(r, "status"):
                    ET.SubElement(box_el, "attribute", name="error_status").text = str(r.status)

    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode")


def compute_plasticity_stability_gate(paths: Paths, cfg: dict) -> pd.DataFrame:
    """Build Plasticity (Test_hard) vs Stability (Test_normal) + MLOps 3-Gate Release Gate table."""
    df = collect_results(paths)
    if df.empty:
        return pd.DataFrame()
    vru_cols = [f"ap_{c.replace(' ', '_')}" for c in VRU_CLASSES if f"ap_{c.replace(' ', '_')}" in df.columns]

    # Collect bootstrap CIs from all rounds
    ci_frames = []
    for f in sorted(paths.runs.glob("round_*/significance/bootstrap_ci.csv")):
        ci_frames.append(pd.read_csv(f))
    ci_df = pd.concat(ci_frames, ignore_index=True) if ci_frames else pd.DataFrame()

    base_rows = df[df["exp"] == "baseline"].set_index("slice")
    if base_rows.empty:
        return pd.DataFrame()

    b_all = float(base_rows.loc["all", "mAP"])
    b_hard = float(base_rows.loc["test_hard", "mAP"])
    b_norm = float(base_rows.loc["test_normal", "mAP"]) if "test_normal" in base_rows.index else np.nan
    b_night = float(base_rows.loc["night", "mAP"]) if "night" in base_rows.index else np.nan
    b_vru = float(base_rows.loc["all", vru_cols].mean()) if vru_cols else np.nan

    # Identify previous-round champion reference for MLOps Release Gate (R1 -> baseline; R2 -> R1 winner)
    r1_champ = None
    r1_wf = paths.round_dir(1) / "winner.json"
    if r1_wf.exists():
        w1_exp = json.loads(r1_wf.read_text(encoding="utf-8"))["exp"]
        c_sub = df[(df["round"] == 1) & (df["exp"] == w1_exp)].set_index("slice")
        if not c_sub.empty:
            r1_champ = (f"R1_{w1_exp}", c_sub)

    controls = {e for e, v in (cfg.get("experiments") or {}).items() if v.get("control")}
    rows = []
    for (rnd, exp), sub in df.groupby(["round", "exp"], sort=True):
        s = sub.set_index("slice")
        m_all = float(s.loc["all", "mAP"])
        m_map50 = float(s.loc["all", "mAP50"])
        m_hard = float(s.loc["test_hard", "mAP"])
        m_norm = float(s.loc["test_normal", "mAP"]) if "test_normal" in s.index else np.nan
        m_night = float(s.loc["night", "mAP"]) if "night" in s.index else np.nan
        m_vru = float(s.loc["all", vru_cols].mean()) if vru_cols else np.nan

        d_all = (m_all - b_all) * 100
        d_hard = (m_hard - b_hard) * 100
        d_norm = (m_norm - b_norm) * 100 if not np.isnan(m_norm) and not np.isnan(b_norm) else np.nan
        d_night = (m_night - b_night) * 100 if not np.isnan(m_night) else np.nan
        d_vru = (m_vru - b_vru) * 100 if not np.isnan(m_vru) else np.nan

        # Release Gate compares candidate against current Production Champion (baseline for R1, R1 winner for R2)
        if rnd >= 2 and r1_champ is not None:
            ref_name, ref_s = r1_champ
        else:
            ref_name, ref_s = "baseline", base_rows
        ref_all = float(ref_s.loc["all", "mAP"])
        ref_hard = float(ref_s.loc["test_hard", "mAP"])
        ref_norm = float(ref_s.loc["test_normal", "mAP"]) if "test_normal" in ref_s.index else np.nan
        d_all_champ = (m_all - ref_all) * 100
        d_hard_champ = (m_hard - ref_hard) * 100
        d_norm_champ = (m_norm - ref_norm) * 100 if not np.isnan(m_norm) and not np.isnan(ref_norm) else np.nan

        ci_low, ci_high, sig_vs_champ = np.nan, np.nan, False
        if not ci_df.empty and rnd > 0:
            match = ci_df[(ci_df["round"] == rnd) & (ci_df["exp"] == exp)
                          & (ci_df["slice"] == "all") & (ci_df["reference"] == ref_name)]
            if len(match):
                ci_low = float(match.iloc[0]["ci_low"]) * 100
                ci_high = float(match.iloc[0]["ci_high"]) * 100
                sig_vs_champ = bool(match.iloc[0]["significant"]) and d_all_champ > 0

        gate1_overall = bool(d_all_champ > 0 and (sig_vs_champ if rnd > 0 else False) and exp not in controls)
        gate2_hard = bool(d_hard_champ > 0)
        gate3_normal = bool(np.isnan(d_norm_champ) or d_norm_champ >= -0.05)
        passed = bool(gate1_overall and gate2_hard and gate3_normal) if rnd > 0 else False

        rows.append({
            "round": int(rnd),
            "exp": exp,
            "label": "Baseline" if rnd == 0 else f"R{rnd} {exp}",
            "gate_ref": "—" if rnd == 0 else ref_name,
            "mAP_all": round(m_all * 100, 2),
            "mAP50_all": round(m_map50 * 100, 2),
            "mAP_test_hard": round(m_hard * 100, 2),
            "mAP_test_normal": round(m_norm * 100, 2) if not np.isnan(m_norm) else np.nan,
            "mAP_night": round(m_night * 100, 2) if not np.isnan(m_night) else np.nan,
            "AP_VRU": round(m_vru * 100, 2) if not np.isnan(m_vru) else np.nan,
            "delta_all": round(d_all, 2),
            "delta_test_hard": round(d_hard, 2),
            "delta_test_normal": round(d_norm, 2) if not np.isnan(d_norm) else np.nan,
            "delta_night": round(d_night, 2) if not np.isnan(d_night) else np.nan,
            "delta_VRU": round(d_vru, 2) if not np.isnan(d_vru) else np.nan,
            "delta_vs_champ": round(d_all_champ, 2) if rnd > 0 else 0.0,
            "ci_low_vs_champ": round(ci_low, 2) if not np.isnan(ci_low) else np.nan,
            "ci_high_vs_champ": round(ci_high, 2) if not np.isnan(ci_high) else np.nan,
            "gate1_overall_ci": gate1_overall,
            "gate2_test_hard": gate2_hard,
            "gate3_regression_normal": gate3_normal,
            "release_gate": "BASELINE" if rnd == 0 else ("PASS" if passed else "HOLD"),
        })
    return pd.DataFrame(rows)


def compute_recall_vs_train_share(paths: Paths, cfg: dict, key_models: list[tuple[str, int, str]]) -> pd.DataFrame:
    """Workshop 10 Slide 17: Compare D_test recall by slice against % share in D_base train."""
    base_imgs, base_boxes = load_split(paths, "base")
    names = class_names(cfg)
    base_boxes = base_boxes.merge(base_imgs[["name", "timeofday", "weather"]], on="name", how="left")
    base_boxes["size"] = size_bucket(base_boxes["area"]).astype(str)
    base_boxes["class"] = base_boxes["cls"].map(dict(enumerate(names)))
    n_tot_train = len(base_boxes)

    train_share = {}
    for dim in ["size", "occluded", "timeofday", "weather", "class"]:
        for k, sub in base_boxes.groupby(dim, observed=True):
            train_share[(dim, str(k))] = 100.0 * len(sub) / n_tot_train

    merged = None
    for label, rnd, exp in key_models:
        ev = (paths.runs / "baseline" / "eval") if rnd == 0 else (paths.round_dir(rnd) / exp / "eval")
        f = ev / "recall_breakdown.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)[["dim", "key", "n_boxes", "share", "recall"]].copy()
        d["key"] = d["key"].astype(str)
        d[f"recall_{label}"] = (d["recall"] * 100.0).round(2)
        d = d.drop(columns=["recall"])
        if merged is None:
            d["test_share_pct"] = (d["share"] * 100.0).round(2)
            d = d.drop(columns=["share"])
            merged = d
        else:
            merged = merged.merge(d[["dim", "key", f"recall_{label}"]], on=["dim", "key"], how="left")

    if merged is None:
        return pd.DataFrame()
    merged["train_share_pct"] = [round(train_share.get((r.dim, str(r.key)), 0.0), 2) for r in merged.itertuples()]

    # Diagnostic interpretation (Workshop 10 Slide 17)
    r_base_col = "recall_baseline"
    last_col = [c for c in merged.columns if c.startswith("recall_")][-1]
    merged["delta_recall_pts"] = (merged[last_col] - merged[r_base_col]).round(2)

    def diagnose(r):
        rec = r[r_base_col]
        ts = r["train_share_pct"]
        imgsz = cfg.get("eval", {}).get("imgsz", 640)
        if r["dim"] == "size" and r["key"] == "small":
            return f"Tỷ trọng vật nhỏ lớn nhưng recall thấp -> Giới hạn độ phân giải model (imgsz={imgsz}) + nhãn"
        if rec < 55 and ts < 5:
            return "Class/slice rất hiếm trong train -> Thiếu dữ liệu nặng (cần hard mining)"
        if rec < 60 and ts < 45:
            return "Điều kiện khó / bị che -> Thiếu mẫu khó đại diện (ưu tiên hard mining)"
        return "Hiệu năng ổn định"

    merged["diagnosis"] = [diagnose(r) for _, r in merged.iterrows()]
    return merged


def run(cfg: dict) -> Path:
    """Compute and persist all diagnostic artifacts under `runs/diagnostics/`."""
    paths = Paths(cfg)
    out = paths.runs / "diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    mcfg = cfg["mining"]
    fp_noise_conf = float(mcfg.get("fp_noise_conf", 0.80))

    images, boxes = load_split(paths, "test")
    all_models = discover_evaluated_models(paths)
    print(f"[diagnostics] discovered {len(all_models)} evaluated models: {list(all_models)}")

    # 1. Plasticity vs Stability + Release Gate + VRU metrics
    ps_gate = compute_plasticity_stability_gate(paths, cfg)
    ps_gate.to_csv(out / "plasticity_stability_gate.csv", index=False)

    res_df = collect_results(paths)
    vru_cols = [f"ap_{c.replace(' ', '_')}" for c in VRU_CLASSES if f"ap_{c.replace(' ', '_')}" in res_df.columns]
    vru = res_df[res_df["slice"] == "all"][["round", "exp", "mAP", "mAP50", *vru_cols]].copy()
    for c in ["mAP", "mAP50", *vru_cols]:
        vru[c] = (vru[c] * 100.0).round(2)
    vru["AP_VRU_mean"] = vru[vru_cols].mean(axis=1).round(2)
    vru.to_csv(out / "vru_metrics.csv", index=False)

    # Identify key milestone models for deep box-level analysis (baseline, R1 winner, R2 models)
    key_labels = ["baseline"]
    r1_w = paths.round_dir(1) / "winner.json"
    if r1_w.exists():
        w1 = json.loads(r1_w.read_text())
        lbl1 = f"R1_{w1['exp']}"
        if lbl1 in all_models:
            key_labels.append(lbl1)
    for lbl in all_models:
        if lbl.startswith("R2_") and lbl not in key_labels:
            key_labels.append(lbl)

    print(f"[diagnostics] running box-level matching on key models: {key_labels}")
    model_preds: dict[str, pd.DataFrame] = {}
    model_gt_out: dict[str, pd.DataFrame] = {}
    model_pr_out: dict[str, pd.DataFrame] = {}

    for lbl in key_labels:
        _, _, pfile = all_models[lbl]
        p = load_preds(pfile)
        g_o, p_o = analyze(boxes, p, mcfg["conf_thr"], mcfg["iou_match"], mcfg["iou_good"])
        model_preds[lbl] = p
        model_gt_out[lbl] = g_o
        model_pr_out[lbl] = p_o
        cm = compute_confusion_matrix_with_miss(boxes, p, cfg, mcfg["conf_thr"], mcfg["iou_match"])
        cm.to_csv(out / f"confusion_matrix_{lbl}.csv")
        print(f"  [ok] confusion_matrix_{lbl}.csv")

    # 2. Error breakdown comparison across ALL evaluated models (using saved error_breakdown.json + FP/img)
    eb_rows = []
    n_test = len(images)
    for lbl, (rnd, exp, pfile) in all_models.items():
        eb_file = pfile.parent / "error_breakdown.json"
        if not eb_file.exists():
            continue
        eb = json.loads(eb_file.read_text())
        gt_s, pr_s = eb.get("gt", {}), eb.get("pred", {})
        fp_tot = pr_s.get("fp_bg", 0) + pr_s.get("fp_cls", 0) + pr_s.get("fp_dup", 0)
        eb_rows.append({
            "label": lbl, "round": rnd, "exp": exp,
            "tp": gt_s.get("tp", 0), "tp_loose": gt_s.get("tp_loose", 0), "fn": gt_s.get("fn", 0),
            "fp_bg": pr_s.get("fp_bg", 0), "fp_cls": pr_s.get("fp_cls", 0), "fp_dup": pr_s.get("fp_dup", 0),
            "fp_total": fp_tot, "fp_per_image": round(fp_tot / max(n_test, 1), 3),
        })
    pd.DataFrame(eb_rows).to_csv(out / "error_breakdown_comparison.csv", index=False)

    # 3. Exact TIDE Oracle Delta-mAP on baseline (Workshop 10 Slide 15)
    print("[diagnostics] computing exact TIDE Oracle Delta-mAP on baseline...")
    tide = compute_tide_oracle_baseline(images, boxes, model_preds["baseline"], cfg)
    tide.to_csv(out / "tide_oracle_baseline.csv", index=False)
    print(tide[["code", "count", "delta_mAP_pts"]].to_string(index=False))

    # 4. 2D Weak Slice Matrices (Workshop 09 Slides 5 & 9)
    print("[diagnostics] computing 2D weak slice matrices...")
    tw_df, ca_df = compute_2d_weak_matrices(images, boxes, model_preds, model_gt_out, cfg)
    tw_df.to_csv(out / "timeofday_weather_matrix.csv", index=False)
    ca_df.to_csv(out / "condition_attribute_matrix.csv", index=False)

    # 5. Recall vs % in D_base train (Workshop 10 Slide 17)
    key_tuples = [(lbl, all_models[lbl][0], all_models[lbl][1]) for lbl in key_labels]
    rvs = compute_recall_vs_train_share(paths, cfg, key_tuples)
    rvs.to_csv(out / "recall_vs_train_share.csv", index=False)

    # 6. Rescued FN->TP cases & VRU safety counts
    rescued_summary = {}
    for lbl in key_labels:
        if lbl == "baseline":
            continue
        rc_df, rc_sum = compute_rescued_cases(
            images, model_gt_out["baseline"], model_gt_out[lbl],
            model_pr_out["baseline"], model_pr_out[lbl], cfg
        )
        rc_df.to_csv(out / f"rescued_cases_{lbl}.csv", index=False)
        rescued_summary[lbl] = rc_sum
        print(f"  [rescued] {lbl}: FN->TP={rc_sum['rescued_fn_to_tp']} | regressed={rc_sum['regressed_tp_to_fn']} | "
              f"net={rc_sum['net_rescued']:+d} | net_VRU={rc_sum['net_rescued_vru']:+d}")
    (out / "rescued_summary.json").write_text(json.dumps(rescued_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 7. Label Noise Audit (P1's 200 images) + High-Confidence FP Candidate Finder (Workshop 10 Slides 21 & 23)
    review_csv = paths.round_dir(1) / "mining" / "review" / "review_sheet.csv"
    audit = summarize_label_noise_audit(review_csv)
    (out / "label_noise_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    # High-conf FP candidates on D_pool (round 1 mining pred_errors) — safe for active label QA!
    pool_pr_file = paths.round_dir(1) / "mining" / "pred_errors.csv.gz"
    if pool_pr_file.exists():
        pool_pr = pd.read_csv(pool_pr_file)
        hc = pool_pr[(pool_pr["status"] == "fp_bg") & (pool_pr["conf"] >= fp_noise_conf)].copy()
        names_list = class_names(cfg)
        hc["class_name"] = hc["cls"].map(dict(enumerate(names_list)))
        hc = hc.sort_values("conf", ascending=False).reset_index(drop=True)
        hc.to_csv(out / "highconf_fp_candidates.csv", index=False)
        print(f"  [audit] D_pool high-conf fp_bg (conf>={fp_noise_conf}): {len(hc)} boxes across {hc['name'].nunique()} images")

    print(f"[diagnostics] ALL DONE -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    a = ap.parse_args()
    run(load_config(a.config))


if __name__ == "__main__":
    main()
