"""Step 4 — Build the fine-tune set of one experiment.

source: hard        top hard_score (needs GT of the pool — the method under study)
        uncertainty top unc_score  (label-free, what you can do on unlabelled data)
        random      uniform sample (control)
        none        no new images: only replay D_base (E0 control = "just train longer")

Outputs (runs/round_r/<exp>/):
  new_images.txt         names of NEW pool images used (= labelling cost)
  easy_images.txt        names of easy images mixed in
  train.txt              absolute image paths for Ultralytics
  data.yaml              train: train.txt, val: D_dev
  selection_summary.csv  composition of the selected set vs the whole pool (for the report)

Usage:  python -m pipeline.build_mix --round 1 --exp E3_mix70
"""
from __future__ import annotations

import argparse
import json
import zlib

import numpy as np
import pandas as pd

from pipeline.common import Paths, all_slices, class_col, class_names, load_config, load_split, read_list, write_data_yaml, write_list


def _select_ranked(scores: pd.DataFrame, score_col: str, n_new: int, cfg: dict,
                   quotas: dict[str, float] | None = None) -> list[str]:
    """Select top-n_new image names by score_col, optionally enforcing minimum slice quotas."""
    ranked = scores.sort_values(score_col, ascending=False).reset_index(drop=True)
    if not quotas:
        return ranked["name"].head(n_new).tolist()
    masks = all_slices(ranked, cfg)
    picked: list[str] = []
    picked_set: set[str] = set()
    for sl_name, share in quotas.items():
        if sl_name not in masks:
            raise KeyError(f"Unknown stratified_quotas slice: {sl_name}")
        target = min(int(round(n_new * float(share))), n_new - len(picked))
        if target <= 0:
            continue
        sub = ranked.loc[masks[sl_name], "name"]
        added = 0
        for nm in sub:
            if nm not in picked_set:
                picked.append(nm)
                picked_set.add(nm)
                added += 1
                if added >= target:
                    break
    for nm in ranked["name"]:
        if len(picked) >= n_new:
            break
        if nm not in picked_set:
            picked.append(nm)
            picked_set.add(nm)
    return picked[:n_new]


def composition(df: pd.DataFrame, cfg, label: str) -> list[dict]:
    rows = [{"set": label, "metric": "n_images", "value": len(df)}]
    if len(df) == 0:
        return rows
    for k, v in df["timeofday"].value_counts(normalize=True).items():
        rows.append({"set": label, "metric": f"timeofday={k}", "value": round(float(v), 4)})
    for k in ("rainy", "snowy"):
        rows.append({"set": label, "metric": f"weather={k}", "value": round(float((df["weather"] == k).mean()), 4)})
    rows.append({"set": label, "metric": "has_rare", "value": round(float(df["has_rare"].mean()), 4)})
    rows.append({"set": label, "metric": "mean_n_small", "value": round(float(df["n_small"].mean()), 2)})
    rows.append({"set": label, "metric": "mean_n_boxes", "value": round(float(df["n_boxes"].mean()), 2)})
    for n in class_names(cfg):
        rows.append({"set": label, "metric": f"boxes={n}", "value": int(df[class_col(n)].sum())})
    return rows


def build(cfg: dict, rnd: int, exp: str, scores: pd.DataFrame | None = None) -> dict:
    paths = Paths(cfg)
    ecfg = cfg["experiments"][exp]
    out = paths.round_dir(rnd) / exp
    out.mkdir(parents=True, exist_ok=True)
    if scores is None:
        scores = pd.read_csv(paths.round_dir(rnd) / "mining" / "hard_scores.csv")
    seed = cfg["seed"] + 1000 * rnd + zlib.crc32(exp.encode()) % 1000
    rng = np.random.default_rng(seed)

    pool_images, _ = load_split(paths, "pool")
    pool_images = pool_images[pool_images["name"].isin(set(scores["name"]))]  # already excludes used images
    n_new = min(int(ecfg["n_new"]), len(scores))
    quotas = ecfg.get("stratified_quotas")
    if ecfg["source"] == "hard":
        new = _select_ranked(scores, "hard_score", n_new, cfg, quotas=quotas)
    elif ecfg["source"] == "hard_clean":
        col = "hard_score_clean" if "hard_score_clean" in scores.columns else "hard_score"
        new = _select_ranked(scores, col, n_new, cfg, quotas=quotas)
    elif ecfg["source"] == "uncertainty":
        if "unc_score" not in scores.columns:
            raise SystemExit("hard_scores.csv has no unc_score — rerun the mine step with the current code.")
        new = _select_ranked(scores, "unc_score", n_new, cfg, quotas=quotas)
    elif ecfg["source"] == "random":
        new = rng.choice(scores["name"].to_numpy(), size=n_new, replace=False).tolist()
    elif ecfg["source"] == "none":
        new = []
    else:
        raise ValueError(f"unknown source {ecfg['source']}")

    n_easy = int(ecfg.get("n_easy", 0))
    easy, easy_split = [], "base"
    easy_source = "base" if ecfg["source"] == "none" else cfg["easy_source"]  # E0 must add no pool image
    if n_easy > 0:
        if easy_source == "base":
            base_images, _ = load_split(paths, "base")
            easy_rng = np.random.default_rng(cfg["seed"] + 1000 * rnd)  # same replay pool for every exp
            order = easy_rng.permutation(len(base_images))
            easy = base_images["name"].to_numpy()[order][:n_easy].tolist()
        elif easy_source == "pool_easy":
            easy_split = "pool"
            rest = scores[~scores["name"].isin(set(new))]
            easy = rest.sort_values("hard_score", ascending=True)["name"].head(n_easy).tolist()
        else:
            raise ValueError(f"unknown easy_source {easy_source}")

    prev_hard: list[str] = []
    rp = ecfg.get("replay_prev_rounds")
    if rp and rnd > 1:
        prev_all: list[str] = []
        for r_prev in range(1, rnd):
            wf = paths.round_dir(r_prev) / "winner.json"
            if wf.exists():
                w_exp = json.loads(wf.read_text(encoding="utf-8"))["exp"]
                prev_all.extend(read_list(paths.round_dir(r_prev) / w_exp / "new_images.txt"))
        prev_all = [x for x in dict.fromkeys(prev_all) if x not in set(new)]
        if isinstance(rp, bool):
            prev_hard = prev_all
        elif isinstance(rp, float) and 0.0 < rp <= 1.0:
            k_prev = min(len(prev_all), max(1, int(round(len(prev_all) * rp))))
            prev_hard = rng.choice(prev_all, size=k_prev, replace=False).tolist() if k_prev < len(prev_all) else prev_all
        else:
            k_prev = min(len(prev_all), int(rp))
            prev_hard = rng.choice(prev_all, size=k_prev, replace=False).tolist() if k_prev < len(prev_all) else prev_all

    train_paths = (
        [paths.image_path("pool", n) for n in new]
        + [paths.image_path("pool", n) for n in prev_hard]
        + [paths.image_path(easy_split, n) for n in easy]
    )
    write_list(out / "new_images.txt", new)
    write_list(out / "easy_images.txt", easy)
    if prev_hard:
        write_list(out / "prev_hard_images.txt", prev_hard)
    write_list(out / "train.txt", [p.as_posix() for p in train_paths])
    write_data_yaml(out / "data.yaml", cfg, (out / "train.txt").as_posix(), paths.split_images_dir("dev").as_posix())

    sel = pool_images[pool_images["name"].isin(set(new))]
    rows = composition(pool_images, cfg, "pool") + composition(sel, cfg, f"{exp}_new")
    pd.DataFrame(rows).assign(round=rnd, exp=exp).to_csv(out / "selection_summary.csv", index=False)
    info = {"exp": exp, "round": rnd, "n_new": len(new), "n_prev_hard": len(prev_hard), "n_easy": len(easy), "easy_source": easy_source}
    print(f"[build] {info}")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/project.yaml")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--exp", required=True)
    a = ap.parse_args()
    build(load_config(a.config), a.round, a.exp)


if __name__ == "__main__":
    main()
