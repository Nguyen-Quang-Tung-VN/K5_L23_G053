"""Interactive 5-Tab Streamlit Storytelling Dashboard — Hard Example Fine-Tuning on BDD100K (YOLO26s).

Branch: develop (independent end-to-end M1-M6 showcase; keeps group's demo/app.py Gradio untouched).
Integrates:
  - Workshop 09: 2D Weak Slice Matrices, Locked Test + Regression Suite (Test_hard / Test_normal)
  - Workshop 10: Failure Analysis, TIDE Oracle Delta-mAP, Confusion Matrix (+Miss), 55.5% Noise Audit,
                 High-Conf FP (>=0.80) Missing-GT Finder & CVAT 1.1 XML export
  - MLOps Level 1: 3-Gate Release Gate, Brightness Data Drift Check, Native NMS-Free ONNX Benchmark

Run:
  streamlit run demo/streamlit_app.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common import (  # noqa: E402
    Paths,
    all_slices,
    class_names,
    collect_results,
    load_config,
    load_split,
    mining_class_weights,
)
from pipeline.diagnostics import VRU_CLASSES, export_cvat_xml  # noqa: E402

# ----------------------------------------------------------------------------- page setup & styling
st.set_page_config(
    page_title="M35 · Hard Example Fine-Tuning (BDD100K · YOLO26s)",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-banner {
    background: linear-gradient(135deg, #0b1220 0%, #162238 55%, #1d2b45 100%);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 14px;
    padding: 20px 26px;
    margin-bottom: 18px;
    color: #f8fafc;
}
.hero-banner h1 {
    margin: 0 0 6px 0;
    font-size: 1.75rem;
    color: #38bdf8;
}
.hero-banner p {
    margin: 0;
    color: #cbd5e1;
    font-size: 0.96rem;
}
.badge-pass {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    background: #064e3b; color: #34d399; font-weight: 700; font-size: 0.8rem;
}
.badge-hold {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    background: #7f1d1d; color: #fca5a5; font-weight: 700; font-size: 0.8rem;
}
.info-card {
    background: #0f172a;
    border-left: 4px solid #38bdf8;
    border-radius: 8px;
    padding: 12px 16px;
    color: #e2e8f0;
    margin: 8px 0 14px 0;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

CLASS_COLORS = [
    (56, 189, 248),   # pedestrian - sky
    (251, 146, 60),   # rider - orange
    (52, 211, 153),   # car - emerald
    (167, 139, 250),  # truck - violet
    (244, 114, 182),  # bus - pink
    (148, 163, 184),  # train - slate
    (250, 204, 21),   # motorcycle - yellow
    (45, 212, 191),   # bicycle - teal
    (248, 113, 113),  # traffic light - red
    (129, 140, 248),  # traffic sign - indigo
]


# ----------------------------------------------------------------------------- cached loaders
@st.cache_resource
def get_cfg_and_paths():
    cfg_path = os.environ.get("PROJECT_CONFIG") or str(ROOT / "configs" / "project.yaml")
    cfg = load_config(cfg_path)
    return cfg, Paths(cfg)


@st.cache_data(ttl=60)
def load_results_df():
    _, paths = get_cfg_and_paths()
    if paths.results_csv.exists():
        return pd.read_csv(paths.results_csv)
    return collect_results(paths)


@st.cache_data(ttl=60)
def load_test_meta():
    _, paths = get_cfg_and_paths()
    if paths.images_csv("test").exists() and paths.boxes_csv("test").exists():
        return load_split(paths, "test")
    return pd.DataFrame(), pd.DataFrame()


@st.cache_data(ttl=60)
def load_base_class_weights():
    cfg, paths = get_cfg_and_paths()
    if paths.boxes_csv("base").exists():
        _, base_boxes = load_split(paths, "base")
        return mining_class_weights(base_boxes, cfg)
    return np.ones(len(class_names(cfg)))


@st.cache_data(ttl=60)
def load_base_brightness_ref() -> tuple[float, float]:
    """Compute reference mean/std grayscale brightness on a deterministic 200-image sample of D_base."""
    _, paths = get_cfg_and_paths()
    if not paths.images_csv("base").exists():
        return 85.0, 40.0
    imgs = pd.read_csv(paths.images_csv("base"))
    sample = imgs["name"].iloc[:: max(len(imgs) // 200, 1)].head(200)
    vals = []
    for n in sample:
        p = paths.image_path("base", n)
        if p.exists():
            im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if im is not None:
                vals.append(float(im.mean()))
    if not vals:
        return 85.0, 40.0
    return float(np.mean(vals)), float(np.std(vals))


@st.cache_data(ttl=60)
def load_diag_csv(filename: str) -> pd.DataFrame:
    _, paths = get_cfg_and_paths()
    f = paths.runs / "diagnostics" / filename
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


@st.cache_data(ttl=60)
def load_diag_json(filename: str) -> dict:
    _, paths = get_cfg_and_paths()
    f = paths.runs / "diagnostics" / filename
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


@st.cache_data(ttl=60)
def discover_local_weights() -> dict[str, str]:
    _, paths = get_cfg_and_paths()
    out: dict[str, str] = {}
    if paths.baseline_weights().exists():
        out["M0 · Baseline (10k D_base)"] = str(paths.baseline_weights())
    for w in sorted(paths.runs.glob("round_*/*/train/weights/best.pt")):
        rnd_name = w.parents[3].name.replace("round_", "R")
        exp_name = w.parents[2].name
        out[f"{rnd_name} · {exp_name}"] = str(w)
    return out


@st.cache_resource(max_entries=2)
def load_yolo_model(weights_path: str):
    """Keep at most 2 YOLO models loaded in memory/VRAM (safe for 8GB RTX 2060 SUPER)."""
    from ultralytics import YOLO
    return YOLO(weights_path)


def draw_detections_with_gt(rgb_img: np.ndarray, preds_r, gt_rows: pd.DataFrame | None,
                            names: list[str], show_gt: bool = False) -> np.ndarray:
    """Draw YOLO predictions (solid colored boxes) and optional Ground Truth (dashed bright green)."""
    img = rgb_img.copy()
    if show_gt and gt_rows is not None and len(gt_rows):
        for r in gt_rows.itertuples():
            x1, y1, x2, y2 = int(r.x1), int(r.y1), int(r.x2), int(r.y2)
            # Dashed cyan-green border for GT
            step = 10
            for x in range(x1, x2, step * 2):
                cv2.line(img, (x, y1), (min(x + step, x2), y1), (0, 255, 180), 2)
                cv2.line(img, (x, y2), (min(x + step, x2), y2), (0, 255, 180), 2)
            for y in range(y1, y2, step * 2):
                cv2.line(img, (x1, y), (x1, min(y + step, y2)), (0, 255, 180), 2)
                cv2.line(img, (x2, y), (x2, min(y + step, y2)), (0, 255, 180), 2)
            lbl = f"GT:{names[int(r.cls)]}"
            cv2.putText(img, lbl, (x1, max(14, y2 + 13)), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 180), 1, cv2.LINE_AA)

    boxes = preds_r.boxes
    if boxes is not None and len(boxes):
        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c, cf in zip(xyxy, cls_ids, confs):
            col = CLASS_COLORS[c % len(CLASS_COLORS)]
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(img, p1, p2, col, 2)
            txt = f"{names[c]} {cf:.2f}"
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(img, (p1[0], max(0, p1[1] - th - 6)), (p1[0] + tw + 4, p1[1]), col, -1)
            cv2.putText(img, txt, (p1[0] + 2, max(th + 2, p1[1] - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (15, 23, 42), 1, cv2.LINE_AA)
    return img


def get_champion_info(ps_df: pd.DataFrame) -> tuple[str, str]:
    """Return (diag_tag e.g. 'R1_E2_hard100', registry_key e.g. 'R1 · E2_hard100') of highest-mAP model."""
    if ps_df.empty:
        return "R1_E2_hard100", "R1 · E2_hard100"
    br = ps_df.sort_values("mAP_all", ascending=False).iloc[0]
    rnd = int(br["round"])
    exp = str(br["exp"])
    if rnd == 0:
        return "baseline", "M0 · Baseline (10k D_base)"
    return f"R{rnd}_{exp}", f"R{rnd} · {exp}"
def compute_single_image_unc_score(preds_r, w_c: np.ndarray, unc_conf_min: float = 0.10, conf_thr: float = 0.30) -> float:
    """Exact label-free E5 uncertainty score formula for any single external image."""
    b = preds_r.boxes
    if b is None or len(b) == 0:
        return 0.0
    confs = b.conf.cpu().numpy()
    clss = b.cls.cpu().numpy().astype(int)
    mask = confs >= unc_conf_min
    if not mask.any():
        return 0.0
    c = confs[mask]
    raw = float(np.sum(w_c[clss[mask]] * 4.0 * c * (1.0 - c)))
    n_conf = int(np.sum(confs >= conf_thr))
    return raw / float(np.sqrt(max(n_conf, 1)))


# ----------------------------------------------------------------------------- sidebar & header
cfg, paths = get_cfg_and_paths()
names = class_names(cfg)
test_imgs, _ = load_test_meta()
res_df = load_results_df()
ps_gate = load_diag_csv("plasticity_stability_gate.csv")
champ_tag, champ_reg_key = get_champion_info(ps_gate)
weights_map = discover_local_weights()
onnx_file = paths.runs / "onnx_benchmark.json"
onnx_bench = json.loads(onnx_file.read_text(encoding="utf-8")) if onnx_file.exists() else {}

with st.sidebar:
    st.markdown("### 🚗 K5_L23_G053 · Đề tài M35")
    st.caption("VinUni AI Thực Chiến · Build Phase (M1–M6)")
    st.divider()

    if not ps_gate.empty:
        best_row = ps_gate.sort_values("mAP_all", ascending=False).iloc[0]
        base_row = ps_gate[ps_gate["round"] == 0].iloc[0]
        st.metric("🏆 Model dẫn đầu", str(best_row["label"]))
        c1, c2 = st.columns(2)
        c1.metric("mAP@50:95", f"{best_row['mAP_all']:.2f}%", f"{best_row['delta_all']:+.2f}%")
        c2.metric("Test_hard", f"{best_row['mAP_test_hard']:.2f}%", f"{best_row['delta_test_hard']:+.2f}%")
        if not pd.isna(best_row.get("mAP_test_normal")):
            st.metric("Test_normal (Stability)", f"{best_row['mAP_test_normal']:.2f}%",
                      f"{best_row['delta_test_normal']:+.2f}%")
        st.caption(f"Release Gate: **{best_row['release_gate']}** · Baseline: {base_row['mAP_all']:.2f}%")
    st.divider()

    st.markdown("#### 📦 Model Registry (Local)")
    for k in weights_map:
        st.markdown(f"- `{k}`")
    if onnx_bench:
        st.markdown(f"- `ONNX`: **{onnx_bench.get('model_label')}** ({onnx_bench.get('onnx_size_mb')} MB)")
    st.divider()
    st.markdown("#### ⚙️ Giao thức cố định (MLOps L1)")
    _imgsz = cfg.get("eval", {}).get("imgsz", 640)
    _k = int(cfg.get("budget_k", 4000))
    _n_cls = len(class_names(cfg))
    _n_test_h = int(all_slices(test_imgs, cfg)["test_hard"].sum()) if not test_imgs.empty else 0
    _n_test_n = int(all_slices(test_imgs, cfg)["test_normal"].sum()) if not test_imgs.empty else 0
    _split_counts = {}
    for _sp in ("base", "pool", "dev", "test"):
        _p = paths.images_csv(_sp)
        _split_counts[_sp] = len(pd.read_csv(_p)) if _p.exists() else 0
    _tot_imgs = sum(_split_counts.values())
    st.caption(
        f"- Kiến trúc: **YOLO26s** (`imgsz={_imgsz}`, `{_n_cls}` class)\n"
        f"- Ngân sách: `budget_k = {_k:,}` ảnh/vòng\n"
        f"- Dữ liệu: `{_tot_imgs:,}` ảnh BDD100K (`0` trùng lặp)\n"
        f"- Test độc lập: `Test_hard ({_n_test_h:,})` + `Test_normal ({_n_test_n:,})`\n"
        f"- Seed cố định: `{cfg.get('seed', 42)}` · Paired Bootstrap 95% CI"
    )

st.markdown(
    """
    <div class="hero-banner">
      <h1>Hard Example Fine-Tuning trên BDD100K · YOLO26s</h1>
      <p>Vòng lặp Data-Centric AI khép kín (M1 → M6) — Chỉ chọn mẫu model làm sai để vá lỗi edge case mà không quên cảnh thông thường.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1️⃣ Tổng quan & Weak Slices",
    "2️⃣ Failure Analysis & Audit 55.5%",
    "3️⃣ Kết quả R1–R2 & Release Gate",
    "4️⃣ Phòng Lab So sánh Ảnh",
    "5️⃣ Video ADAS & ONNX FPS",
])


# ============================================================================= TAB 1
with tab1:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Tổng dữ liệu BDD100K", f"{_tot_imgs:,} ảnh", "0 ảnh trùng lặp")
    if not ps_gate.empty:
        base_r = ps_gate[ps_gate["round"] == 0].iloc[0]
        best_r = ps_gate.sort_values("mAP_all", ascending=False).iloc[0]
        k2.metric(f"Baseline M0 ({_split_counts.get('base', 0):,})", f"{base_r['mAP_all']:.2f}%", f"mAP50: {base_r['mAP50_all']:.2f}%")
        k3.metric("Model tốt nhất", f"{best_r['mAP_all']:.2f}%", f"{best_r['delta_all']:+.2f} pts vs M0")
        k4.metric("VRU Safety AP", f"{best_r['AP_VRU']:.2f}%", f"{best_r['delta_VRU']:+.2f} pts")
    audit_meta = load_diag_json("label_noise_audit.json")
    if audit_meta and audit_meta.get("total_reviewed", 0) > 0:
        k5.metric("Nhiễu nhãn Top-200", f"{audit_meta.get('label_issue_pct', 0):.1f}%",
                  f"{audit_meta.get('label_issue_count', 0)}/{audit_meta.get('total_reviewed', 200)} ảnh lỗi GT")
    else:
        k5.metric("Số class mục tiêu", f"{_n_cls} class", f"imgsz={_imgsz}")

    st.subheader("Kiến trúc vòng lặp Data Engine (MLOps Level 1)")
    col_a, col_b = st.columns(2)
    img_loop = ROOT / "demo" / "assets" / "loop_overview.jpg"
    img_steps = ROOT / "demo" / "assets" / "loop_steps.jpg"
    if img_loop.exists():
        col_a.image(str(img_loop), caption="Vòng lặp Hard Example Fine-Tuning khép kín (E0–E5 & Vòng 2 lọc nhiễu)", width="stretch")
    if img_steps.exists():
        col_b.image(str(img_steps), caption="Chức năng 6 bước từ M0 Baseline → Mine → Build → Review → Train → Eval → Winner", width="stretch")

    st.subheader("Kiểm toán chia dữ liệu Zero-Leakage (Grouped by Video Session)")
    _rows_sp = []
    for _sp, _lbl, _src, _role in [
        ("base", "D_base", "train", "Huấn luyện Baseline M0 & nguồn ảnh dễ replay"),
        ("pool", "D_pool", "train", f"Mỏ đào ảnh khó (ngân sách K={_k:,} ảnh/vòng)"),
        ("dev", "D_dev", "train", "Early stopping & Validation Gate chọn checkpoint"),
    ]:
        _p = paths.images_csv(_sp)
        if _p.exists():
            _d = pd.read_csv(_p)
            _rows_sp.append({
                "Tập dữ liệu": _lbl, "Số ảnh": f"{len(_d):,}", "Nguồn BDD100K": _src,
                "% Ban đêm": f"{100*_d['timeofday'].eq('night').mean():.1f}%",
                "% Class hiếm": f"{100*_d['has_rare'].mean():.1f}%", "Vai trò": _role,
            })
    if not test_imgs.empty:
        _tm = all_slices(test_imgs, cfg)
        for _sl, _lbl, _role in [
            ("test_hard", "D_test → Test_hard", "Đánh giá độc lập tình huống khó (night ∪ rain_snow ∪ has_rare) — CẤM mining"),
            ("test_normal", "D_test → Test_normal", "Regression Suite độc lập (~test_hard) kiểm chứng không quên cảnh thường"),
        ]:
            _d = test_imgs[_tm[_sl]]
            _rows_sp.append({
                "Tập dữ liệu": _lbl, "Số ảnh": f"{len(_d):,}", "Nguồn BDD100K": "val chính thức (LOCKED)",
                "% Ban đêm": f"{100*_d['timeofday'].eq('night').mean():.1f}%",
                "% Class hiếm": f"{100*_d['has_rare'].mean():.1f}%", "Vai trò": _role,
            })
    split_tbl = pd.DataFrame(_rows_sp)
    st.dataframe(split_tbl, width="stretch", hide_index=True)
    st.info(
        "**Chống rò rỉ dữ liệu theo video session:** Mỗi ảnh BDD100K trích đúng 1 frame/video độc lập; "
        "`D_base ∩ D_pool ∩ D_dev ∩ D_test = ∅` (tổng trùng = **0**)."
    )

    st.subheader("Ma trận điểm yếu 2D thực tế trên BDD100K D_test")
    tw_df = load_diag_csv("timeofday_weather_matrix.csv")
    ca_df = load_diag_csv("condition_attribute_matrix.csv")
    if not tw_df.empty and not ca_df.empty:
        avail_m = [c.replace("mAP_", "") for c in tw_df.columns if c.startswith("mAP_")]
        def_idx = avail_m.index(champ_tag) if champ_tag in avail_m else len(avail_m) - 1
        sel_m = st.selectbox("Chọn model hiển thị trên ma trận 2D:", avail_m, index=def_idx, key="tab1_mat_m")
        mc1, mc2 = st.columns(2)
        with mc1:
            tods = ["daytime", "dawn/dusk", "night"]
            weathers = ["clear", "partly cloudy", "overcast", "rainy", "snowy"]
            pm = tw_df.pivot(index="timeofday", columns="weather", values=f"mAP_{sel_m}").reindex(index=tods, columns=weathers)
            pn = tw_df.pivot(index="timeofday", columns="weather", values="n_images").reindex(index=tods, columns=weathers)
            txt = [[f"n={int(pn.iloc[i,j])}<br><b>{pm.iloc[i,j]:.1f}%</b>" if not pd.isna(pm.iloc[i,j]) else f"n={int(pn.iloc[i,j])}"
                    for j in range(len(weathers))] for i in range(len(tods))]
            _zvals = pm.to_numpy(dtype=float)
            _zmin = float(np.nanmin(_zvals)) if not np.all(np.isnan(_zvals)) else 12.0
            _zmax = float(np.nanmax(_zvals)) if not np.all(np.isnan(_zvals)) else 40.0
            fig_tw = go.Figure(data=go.Heatmap(
                z=_zvals, x=weathers, y=tods, text=txt, texttemplate="%{text}",
                colorscale="YlOrRd_r", zmin=max(0.0, _zmin - 2.0), zmax=_zmax + 2.0, colorbar_title="mAP (%)"
            ))
            fig_tw.update_layout(title=f"Timeofday × Weather — mAP ({sel_m})", height=360, margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_tw, width="stretch")
        with mc2:
            conds = ["daytime", "dawn/dusk", "night", "rain_snow"]
            attrs = ["large", "medium", "small", "occluded", "truncated", "crowded"]
            pr = ca_df.pivot(index="condition", columns="attribute", values=f"recall_{sel_m}").reindex(index=conds, columns=attrs)
            pw = ca_df.pivot(index="condition", columns="attribute", values="is_weak_baseline").reindex(index=conds, columns=attrs)
            txt2 = [[f"{'▼ ' if bool(pw.iloc[i,j]) else ''}{pr.iloc[i,j]:.1f}%" if not pd.isna(pr.iloc[i,j]) else "-"
                     for j in range(len(attrs))] for i in range(len(conds))]
            fig_ca = go.Figure(data=go.Heatmap(
                z=pr.to_numpy(), x=attrs, y=conds, text=txt2, texttemplate="%{text}",
                colorscale="YlGnBu", zmin=35, zmax=92, colorbar_title="Recall (%)"
            ))
            fig_ca.update_layout(title=f"Điều kiện × Thuộc tính — Recall@0.30 ({sel_m}, ▼ = weak)", height=360, margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_ca, width="stretch")

    st.subheader("Chẩn đoán nguyên nhân: Recall theo Slice vs. % trong tập train")
    rvs = load_diag_csv("recall_vs_train_share.csv")
    if not rvs.empty:
        dim_pick = st.multiselect("Lọc chiều phân tích:", sorted(rvs["dim"].unique()), default=["size", "occluded", "timeofday", "class"])
        st.dataframe(rvs[rvs["dim"].isin(dim_pick)], width="stretch", hide_index=True)


# ============================================================================= TAB 2
with tab2:
    st.subheader("Audit thủ công Top-200 ảnh khó nhất: Lỗi dữ liệu hay Lỗi model?")
    if audit_meta and audit_meta.get("buckets"):
        buckets = audit_meta["buckets"]
        bcols = ["#0d9488", "#6366f1", "#f97316", "#64748b"]
        fig_aud = go.Figure()
        for b, col in zip(buckets, bcols):
            fig_aud.add_trace(go.Bar(
                y=["Top-200 Hard"], x=[b["pct"]], orientation="h", name=f"{b['label']} ({b['count']} ảnh)",
                text=f"{b['pct']:.1f}% ({b['count']})", textposition="inside",
                marker_color=col, textfont=dict(color="white", size=13),
            ))
        fig_aud.update_layout(
            barmode="stack", height=165, xaxis=dict(range=[0, 100], title="% trong Top-200 ảnh có hard_score cao nhất"),
            yaxis=dict(showticklabels=False), margin=dict(t=20, b=35, l=10, r=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0),
        )
        st.plotly_chart(fig_aud, width="stretch")

        rk = audit_meta.get("by_rank", {})
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Nhiễu nhãn Top-50", f"{rk.get('top_50', {}).get('pct', 54.0)}%", f"{rk.get('top_50', {}).get('count', 27)}/50 ảnh")
        a2.metric("Nhiễu nhãn Top-100", f"{rk.get('top_100', {}).get('pct', 58.0)}%", f"{rk.get('top_100', {}).get('count', 58)}/100 ảnh")
        a3.metric("Nhiễu nhãn Top-200", f"{audit_meta.get('label_issue_pct', 55.5)}%", f"{audit_meta.get('label_issue_count', 111)}/200 ảnh")
        a4.metric("Ca khó thật do Model", f"{audit_meta.get('genuine_model_error_pct', 44.5)}%", f"{audit_meta.get('genuine_model_error_count', 89)}/200 ảnh")

    col_cm, col_tide = st.columns([1.25, 0.95])
    with col_cm:
        st.subheader("Confusion Matrix + cột Miss")
        cm_files = sorted((paths.runs / "diagnostics").glob("confusion_matrix_*.csv"))
        if cm_files:
            cm_labels = [f.stem.replace("confusion_matrix_", "") for f in cm_files]
            cm_def = cm_labels.index(champ_tag) if champ_tag in cm_labels else len(cm_labels) - 1
            cm_pick = st.selectbox("Model xem Confusion Matrix:", cm_labels, index=cm_def)
            cm_df = pd.read_csv(paths.runs / "diagnostics" / f"confusion_matrix_{cm_pick}.csv", index_col=0)
            keep_c = [c for c in cm_df.index if c != "train"]
            mat = cm_df.loc[keep_c, keep_c + ["Miss"]]
            fig_cm = go.Figure(data=go.Heatmap(
                z=mat.to_numpy(), x=list(mat.columns), y=list(mat.index),
                text=[[f"{v:.1f}%" if v >= 0.5 else "" for v in row] for row in mat.to_numpy()],
                texttemplate="%{text}", colorscale="Blues", zmin=0, zmax=85,
            ))
            fig_cm.update_layout(height=420, xaxis_title="Dự đoán (hoặc Miss/FN)", yaxis_title="Ground Truth",
                                 margin=dict(t=20, b=40, l=20, r=20))
            st.plotly_chart(fig_cm, width="stretch")
            if "train" in cm_df.index:
                st.caption("Ghi chú: Ẩn hàng `train` (quá ít box trên D_test) khỏi heatmap để dễ quan sát các class chính.")

    with col_tide:
        st.subheader("TIDE Oracle ΔmAP — Baseline")
        tide_df = load_diag_csv("tide_oracle_baseline.csv")
        if not tide_df.empty:
            fig_tide = px.bar(
                tide_df.iloc[::-1], x="delta_mAP_pts", y="error_type", orientation="h",
                text=tide_df.iloc[::-1].apply(lambda r: f"+{r['delta_mAP_pts']:.2f} pts ({int(r['count']):,})", axis=1),
                color="delta_mAP_pts", color_continuous_scale="OrRd",
            )
            fig_tide.update_layout(height=420, showlegend=False, coloraxis_showscale=False,
                                   xaxis_title="Δ mAP@0.5:0.95 tăng thêm nếu sửa hoàn toàn (điểm %)", yaxis_title="",
                                   margin=dict(t=20, b=40, l=10, r=25))
            fig_tide.update_traces(textposition="outside")
            st.plotly_chart(fig_tide, width="stretch")

    st.divider()
    st.subheader("Trình duyệt tương tác 200 ảnh đã chấm mắt (P1 · review_sheet.csv)")
    rev_csv = paths.round_dir(1) / "mining" / "review" / "review_sheet.csv"
    if rev_csv.exists():
        rev = pd.read_csv(rev_csv)
        f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.4, 1.2])
        issue_f = f1.selectbox("Lọc nhãn nhiễu (`label_issue`):", ["Tất cả", "y (Lỗi nhãn GT)", "n (Lỗi thật của model)"])
        tod_f = f2.multiselect("Thời điểm (`timeofday`):", sorted(rev["timeofday"].dropna().unique()), default=[])
        kw_f = f3.text_input("Tìm trong ghi chú (`note`):", placeholder="vd: sai class, thiếu nhãn, gộp...")
        rank_rng = f4.slider("Khoảng hạng (`rank`):", 1, int(rev["rank"].max()), (1, 30))

        sub_rev = rev[(rev["rank"] >= rank_rng[0]) & (rev["rank"] <= rank_rng[1])].copy()
        if issue_f.startswith("y"):
            sub_rev = sub_rev[sub_rev["label_issue"].astype(str).str.lower().str.strip() == "y"]
        elif issue_f.startswith("n"):
            sub_rev = sub_rev[sub_rev["label_issue"].astype(str).str.lower().str.strip() == "n"]
        if tod_f:
            sub_rev = sub_rev[sub_rev["timeofday"].isin(tod_f)]
        if kw_f.strip():
            sub_rev = sub_rev[sub_rev["note"].fillna("").str.contains(kw_f.strip(), case=False, regex=False)]

        st.caption(f"Khớp **{len(sub_rev)}** ảnh (hiển thị tối đa 12 ảnh đầu). Quy ước màu: **Xanh = TP · Vàng = FN (bỏ sót) · Đỏ = FP (báo nhầm/thiếu GT) · Cam = Nhầm class**.")
        grid_items = sub_rev.head(12).to_dict("records")
        rev_dir = paths.round_dir(1) / "mining" / "review"
        for i in range(0, len(grid_items), 3):
            cols = st.columns(3)
            for col, item in zip(cols, grid_items[i : i + 3]):
                img_f = rev_dir / f"{int(item['rank']):04d}_{item['name']}"
                if img_f.exists():
                    col.image(str(img_f), width="stretch")
                tag = "🔴 NHIỄU NHÃN (y)" if str(item["label_issue"]).strip().lower() == "y" else "🟢 LỖI MODEL (n)"
                col.markdown(
                    f"**#{int(item['rank'])}** · `{item['name']}` · {tag}  \n"
                    f"Score: `{item['hard_score']:.2f}` · FN=`{item['n_fn']}` FP=`{item['n_fp']}` · *{item['timeofday']}*  \n"
                    f"📝 {item.get('note', '')}"
                )
        with st.expander("Xem bảng chi tiết toàn bộ ảnh đã lọc"):
            st.dataframe(sub_rev[["rank", "name", "hard_score", "n_fn", "n_fp", "n_clsconf", "timeofday", "label_issue", "note"]],
                         width="stretch", hide_index=True)

    st.divider()
    st.subheader("Bộ lọc ứng viên thiếu nhãn chi phí thấp (FP conf ≥ 0.80) & Xuất CVAT 1.1 XML")
    noise_grid = ROOT / "reports" / "figures" / "12_suspected_noise_grid.jpg"
    if noise_grid.exists():
        st.image(str(noise_grid), caption="Lưới 6 ca nghi ngờ thiếu nhãn GT tự tin cao nhất (fp_bg conf ≥ 0.80, IoU < 0.10)", width="stretch")
    hc_df = load_diag_csv("highconf_fp_candidates.csv")
    if not hc_df.empty:
        c_sl, c_n, c_dl = st.columns([1.2, 1.0, 1.2])
        min_c = c_sl.slider("Ngưỡng tự tin `fp_bg`:", 0.55, 0.95, 0.70, 0.01)
        top_k_xml = c_n.slider("Số ảnh xuất sang CVAT XML:", 10, 100, 30, 10)
        hc_sub = hc_df[hc_df["conf"] >= min_c]
        top_imgs = hc_sub.groupby("name").size().sort_values(ascending=False).head(top_k_xml).index.tolist()
        st.caption(
            f"Tìm thấy **{len(hc_sub):,}** box `fp_bg` có `conf ≥ {min_c:.2f}` trên **{hc_sub['name'].nunique():,}** ảnh `D_pool` "
            "(ứng viên ưu tiên hàng đầu cho bước QA/Relabel nhãn thiếu)."
        )
        if c_dl.button("📦 Tạo file CVAT 1.1 XML cho Top ảnh nghi thiếu nhãn"):
            _, pool_boxes = load_split(paths, "pool")
            xml_str = export_cvat_xml(
                top_imgs,
                pool_boxes[pool_boxes["name"].isin(top_imgs)],
                hc_sub[hc_sub["name"].isin(top_imgs)],
                cfg,
                conf_thr=min_c,
                task_name=f"bdd100k_missing_gt_top{top_k_xml}",
            )
            st.download_button(
                "⬇️ Tải về cvat_missing_gt_candidates.xml",
                data=xml_str.encode("utf-8"),
                file_name=f"cvat_missing_gt_top{top_k_xml}.xml",
                mime="application/xml",
            )
        st.dataframe(hc_sub[["name", "class_name", "conf", "x1", "y1", "x2", "y2"]].head(30), width="stretch", hide_index=True)


# ============================================================================= TAB 3
with tab3:
    st.subheader("MLOps Release Gate 3 cửa & Tổng hợp kết quả Vòng 0 → Vòng 1 → Vòng 2")
    if not ps_gate.empty:
        st.success(
            "**Quyết định Release Gate (MLOps Level 1):** "
            "Promote **`R1 E2_hard100` (`mAP = 27.02%`, `+1.83%` vs Baseline, `+0.86%` vs `E1_random`, `p = 0.000`, thắng cả `Test_hard` & `Test_normal`)** "
            "làm bản phát hành ONNX chính thức. Cả 2 mô hình Vòng 2 bị **HOLD** do fine-tune nối tiếp không pha replay làm giảm nhẹ so với Champion Vòng 1 "
            "(riêng **Cách B `E2_r2_clean_strat` thắng Cách A `E2_hard100` R2 `+0.20%` tổng / `+0.40%` `Test_hard`, `p ≤ 0.01`** nhờ giảm phạt `fp_bg` nhiễu + quota lát cắt yếu)."
        )
        gate_cols = [
            "label", "gate_ref", "mAP_all", "delta_all", "delta_vs_champ",
            "mAP_test_hard", "delta_test_hard", "mAP_test_normal", "delta_test_normal",
            "mAP_night", "AP_VRU", "gate1_overall_ci", "gate2_test_hard", "gate3_regression_normal", "release_gate",
        ]
        gate_cols = [c for c in gate_cols if c in ps_gate.columns]
        disp = ps_gate[gate_cols].rename(columns={
            "label": "Thí nghiệm", "gate_ref": "Mốc Gate", "mAP_all": "mAP All (%)", "delta_all": "Δ vs M0",
            "delta_vs_champ": "Δ vs Gate", "mAP_test_hard": "Test_hard (%)", "delta_test_hard": "Δ Hard",
            "mAP_test_normal": "Test_normal (%)", "delta_test_normal": "Δ Normal",
            "mAP_night": "Night (%)", "AP_VRU": "VRU AP (%)",
            "gate1_overall_ci": "G1: CI>0", "gate2_test_hard": "G2: Hard↑",
            "gate3_regression_normal": "G3: Normal OK", "release_gate": "Release Gate",
        })
        st.dataframe(disp, width="stretch", hide_index=True)

        with st.expander("📋 Tóm tắt trả lời 4 Câu hỏi Nghiên cứu (RQ1–RQ4)", expanded=True):
            rq_df = pd.DataFrame([
                {"RQ": "RQ1", "Câu hỏi": "Cùng K=4.000 ảnh, chọn ảnh khó có hơn chọn ngẫu nhiên?", "Kết luận": "CÓ ✔", "Bằng chứng (95% Bootstrap CI)": "R1 E2_hard100 (27.02%) > E1_random (26.16%): Δ = +0.86% [+0.68, +1.09], p=0.000; Test_hard Δ = +0.92%"},
                {"RQ": "RQ2", "Câu hỏi": "100% ảnh khó hay trộn khó + dễ? Tỷ lệ nào tốt nhất?", "Kết luận": "100% Hard thắng ✔", "Bằng chứng (95% Bootstrap CI)": "E2_hard100 (27.02%) > E3_mix70 (26.88%) > E4_mix50 (26.54%); dẫn đầu cả 10/10 lát cắt gồm cả Test_normal (30.25%)"},
                {"RQ": "RQ3", "Câu hỏi": "Lặp Vòng 2 còn tăng không? (Cách A vs Cách B)", "Kết luận": "Diminishing Returns (HOLD) · Cách B > Cách A ✔", "Bằng chứng (95% Bootstrap CI)": "R2 E2_r2_clean_strat (26.34%) > R2 E2_hard100 (26.14%): Δ=+0.20% [+0.03,+0.37] (Test_hard +0.40%), nhưng cả 2 < R1 Champion (-0.69%/-0.88%) do không replay dữ liệu cũ → Release Gate giữ R1"},
                {"RQ": "RQ4", "Câu hỏi": "Không dùng nhãn (label-free E5) giữ được bao nhiêu cải thiện?", "Kết luận": "Giữ 80.3% mức tăng ✔", "Bằng chứng (95% Bootstrap CI)": "E5_uncertainty (26.66%, +1.47% vs M0) vượt E1_random +0.50% [+0.30,+0.70] (p=0.000), Spearman(unc, hard) = 0.7413"},
            ])
            st.dataframe(rq_df, width="stretch", hide_index=True)

        pcol1, pcol2 = st.columns(2)
        with pcol1:
            pts = ps_gate[ps_gate["round"] > 0].copy()
            fig_ps = px.scatter(
                pts, x="delta_test_normal", y="delta_test_hard", text="label",
                color="release_gate", symbol=pts["round"].astype(str),
                color_discrete_map={"PASS": "#10b981", "HOLD": "#ef4444"},
                labels={
                    "delta_test_normal": "Stability: Δ mAP trên Test_normal (điểm % vs M0)",
                    "delta_test_hard": "Plasticity: Δ mAP trên Test_hard (điểm % vs M0)",
                    "symbol": "Vòng",
                },
                title="Plasticity (Test_hard) vs. Stability (Test_normal)",
            )
            fig_ps.add_hline(y=0, line_dash="dash", line_color="#94a3b8")
            fig_ps.add_vline(x=0, line_dash="dash", line_color="#94a3b8")
            fig_ps.update_traces(textposition="top center", marker=dict(size=13))
            fig_ps.update_layout(height=420)
            st.plotly_chart(fig_ps, width="stretch")

        with pcol2:
            vru_df = load_diag_csv("vru_metrics.csv")
            if not vru_df.empty:
                vru_df["label"] = np.where(vru_df["round"] == 0, "Baseline", "R" + vru_df["round"].astype(str) + " " + vru_df["exp"])
                _vru_cols = [c for c in ["ap_pedestrian", "ap_two_wheeler", "ap_rider", "ap_motorcycle", "ap_bicycle"] if c in vru_df.columns]
                melted = vru_df.melt(
                    id_vars=["label", "round"],
                    value_vars=_vru_cols,
                    var_name="VRU Class", value_name="AP (%)",
                )
                melted["VRU Class"] = melted["VRU Class"].str.replace("ap_", "", regex=False)
                fig_vru = px.bar(melted, x="VRU Class", y="AP (%)", color="label", barmode="group",
                                 title="An toàn nhóm đối tượng dễ tổn thương (VRU AP@50:95)")
                fig_vru.update_layout(height=420)
                st.plotly_chart(fig_vru, width="stretch")

    dev_gate = load_diag_csv("dev_validation_gate.csv")
    if not dev_gate.empty:
        st.subheader("Validation Gate kiểm tra chéo trên D_dev (2.000 ảnh — chống rò rỉ D_test)")
        st.dataframe(
            dev_gate.rename(columns={
                "rank_dev": "Hạng D_dev", "label": "Model", "dev_mAP": "D_dev mAP (%)",
                "dev_mAP50": "D_dev mAP50 (%)", "test_mAP": "D_test mAP (%)",
                "test_mAP50": "D_test mAP50 (%)", "rank_test": "Hạng D_test", "top1_agree": "Khớp Top-1 ✔",
            })[["Hạng D_dev", "Model", "D_dev mAP (%)", "D_dev mAP50 (%)", "D_test mAP (%)", "Hạng D_test", "Khớp Top-1 ✔"]],
            width="stretch", hide_index=True,
        )

    st.subheader("Kiểm định thống kê Paired Bootstrap 95% CI")
    bc1, bc2 = st.columns(2)
    ci_r1 = paths.round_dir(1) / "significance" / "bootstrap_ci.csv"
    ci_r2 = paths.round_dir(2) / "significance" / "bootstrap_ci.csv"
    if ci_r1.exists():
        with bc1:
            st.markdown("**Vòng 1 (`round_1/significance/bootstrap_ci.csv`)**")
            d1 = pd.read_csv(ci_r1)
            ref1 = st.selectbox("Mốc so sánh R1:", sorted(d1["reference"].unique()), index=0, key="ci_ref1")
            show1 = d1[d1["reference"] == ref1][["slice", "exp", "mAP", "delta", "ci_low", "ci_high", "p_le_0", "significant"]].copy()
            for c in ["mAP", "delta", "ci_low", "ci_high"]:
                show1[c] = (show1[c] * 100).round(2)
            st.dataframe(show1, width="stretch", hide_index=True)
    if ci_r2.exists():
        with bc2:
            st.markdown("**Vòng 2 — Cách A vs Cách B (`round_2/significance/bootstrap_ci.csv`)**")
            d2 = pd.read_csv(ci_r2)
            ref2 = st.selectbox("Mốc so sánh R2:", sorted(d2["reference"].unique()), index=0, key="ci_ref2")
            show2 = d2[d2["reference"] == ref2][["slice", "exp", "mAP", "delta", "ci_low", "ci_high", "p_le_0", "significant"]].copy()
            for c in ["mAP", "delta", "ci_low", "ci_high"]:
                show2[c] = (show2[c] * 100).round(2)
            st.dataframe(show2, width="stretch", hide_index=True)

    st.subheader("Chi tiết kết quả theo 10 lát cắt & 5 loại lỗi")
    if not res_df.empty:
        sl_pick = st.selectbox("Chọn lát cắt đánh giá:", sorted(res_df["slice"].unique()),
                               index=list(sorted(res_df["slice"].unique())).index("all") if "all" in set(res_df["slice"]) else 0)
        sub_r = res_df[res_df["slice"] == sl_pick].copy()
        num_cols = ["mAP", "mAP50", "mAP75", "APs", "APm", "APl", "AR"] + [c for c in sub_r.columns if c.startswith("ap_")]
        for c in num_cols:
            if c in sub_r.columns:
                sub_r[c] = (sub_r[c] * 100).round(2)
        st.dataframe(sub_r[["round", "exp", "n_images"] + num_cols], width="stretch", hide_index=True)

    eb_df = load_diag_csv("error_breakdown_comparison.csv")
    if not eb_df.empty:
        with st.expander("Bảng so sánh 5 loại lỗi & FP / ảnh"):
            st.dataframe(eb_df, width="stretch", hide_index=True)

    st.subheader("Bộ biểu đồ & ảnh ghép báo cáo chuẩn Slide (01–12)")
    figs = sorted(list((ROOT / "reports" / "figures").glob("*.png")) + list((ROOT / "reports" / "figures").glob("*.jpg")))
    if figs:
        for i in range(0, len(figs), 2):
            fcols = st.columns(2)
            for fc, fp in zip(fcols, figs[i : i + 2]):
                fc.image(str(fp), caption=fp.name, width="stretch")


# ============================================================================= TAB 4
with tab4:
    st.subheader("Phòng Lab So sánh trực quan & Kiểm thử Ngoài miền (Hướng 1 · Active Learning)")
    if len(weights_map) < 1:
        st.warning("Chưa tìm thấy file trọng số `best.pt` nào trong thư mục `runs/`.")
    else:
        w_keys = list(weights_map.keys())
        def_b_idx = w_keys.index(champ_reg_key) if champ_reg_key in w_keys else len(w_keys) - 1
        c_m1, c_m2, c_cf, c_gt = st.columns([1.3, 1.3, 1.0, 0.8])
        model_a_k = c_m1.selectbox("Model A (Trái):", w_keys, index=0)
        model_b_k = c_m2.selectbox("Model B (Phải):", w_keys, index=def_b_idx)
        conf_thr = c_cf.slider("Ngưỡng Confidence:", 0.10, 0.85, 0.30, 0.05)
        show_gt = c_gt.checkbox("Hiện Ground Truth", value=True)

        mode = st.radio(
            "Nguồn ảnh kiểm thử:",
            ["🏆 Top ca cứu lỗi thật (FN → TP trên D_test)", "🌙 Chọn theo lát cắt khó (D_test)", "📤 Tải ảnh ngoài đời thực (Domain Shift / Hướng 1)"],
            horizontal=True,
        )

        test_imgs, test_boxes = load_test_meta()
        rgb_src = None
        selected_img_name = None
        gt_for_img = None

        if mode.startswith("🏆"):
            rc_files = sorted((paths.runs / "diagnostics").glob("rescued_cases_*.csv"))
            if rc_files:
                pref_rc = paths.runs / "diagnostics" / f"rescued_cases_{champ_tag}.csv"
                rc_path = pref_rc if pref_rc.exists() else rc_files[0]
                rc_df = pd.read_csv(rc_path)
                rc_f1, rc_f2 = st.columns([1.0, 2.2])
                only_night_rain = rc_f1.selectbox("Lọc bối cảnh:", ["Tất cả ca cứu tốt nhất", "Ban đêm (night)", "Mưa / Tuyết", "Có cứu VRU (người/xe 2 bánh)"])
                if only_night_rain == "Ban đêm (night)":
                    rc_view = rc_df[rc_df["timeofday"] == "night"]
                elif only_night_rain == "Mưa / Tuyết":
                    rc_view = rc_df[rc_df["weather"].isin(["rainy", "snowy"])]
                elif only_night_rain.startswith("Có cứu VRU"):
                    rc_view = rc_df[rc_df["net_rescued_vru"] > 0]
                else:
                    rc_view = rc_df
                top_rc = rc_view.head(40)
                opts = {
                    f"[{r.timeofday}/{r.weather}] {r.name} | Cứu +{int(r.rescued)} FN→TP (ròng {int(r.net_rescued):+d}, VRU {int(r.net_rescued_vru):+d})": r.name
                    for r in top_rc.itertuples()
                }
                if opts:
                    pick_lbl = rc_f2.selectbox("Chọn ca cứu lỗi từ D_test:", list(opts.keys()))
                    selected_img_name = opts[pick_lbl]
                    p_img = paths.image_path("test", selected_img_name)
                    if p_img.exists():
                        rgb_src = np.array(Image.open(p_img).convert("RGB"))
                        gt_for_img = test_boxes[test_boxes["name"] == selected_img_name]
            else:
                st.info("Chưa có bảng `rescued_cases_*.csv` — chạy `python -m pipeline.diagnostics` để tạo.")

        elif mode.startswith("🌙"):
            if not test_imgs.empty:
                masks = all_slices(test_imgs, cfg)
                s1, s2 = st.columns([1.0, 2.2])
                sl_pick = s1.selectbox("Lát cắt D_test:", ["night", "rain_snow", "has_rare", "many_small", "crowded", "test_normal"])
                sub_names = test_imgs.loc[masks[sl_pick], "name"].head(50).tolist()
                selected_img_name = s2.selectbox("Chọn ảnh trong lát cắt:", sub_names)
                p_img = paths.image_path("test", selected_img_name)
                if p_img.exists():
                    rgb_src = np.array(Image.open(p_img).convert("RGB"))
                    gt_for_img = test_boxes[test_boxes["name"] == selected_img_name]

        else:
            up = st.file_uploader("Tải ảnh đường phố / dashcam thực tế (.jpg, .png):", type=["jpg", "jpeg", "png"])
            if up is not None:
                rgb_src = np.array(Image.open(up).convert("RGB"))
                selected_img_name = up.name
                gt_for_img = None

        if rgb_src is not None:
            ma = load_yolo_model(weights_map[model_a_k])
            mb = load_yolo_model(weights_map[model_b_k])
            bgr_in = cv2.cvtColor(rgb_src, cv2.COLOR_RGB2BGR)

            t0 = time.perf_counter()
            ra = ma.predict(bgr_in, imgsz=cfg["eval"]["imgsz"], conf=conf_thr, verbose=False)[0]
            ta = (time.perf_counter() - t0) * 1000.0
            t1 = time.perf_counter()
            rb = mb.predict(bgr_in, imgsz=cfg["eval"]["imgsz"], conf=conf_thr, verbose=False)[0]
            tb = (time.perf_counter() - t1) * 1000.0

            vis_a = draw_detections_with_gt(rgb_src, ra, gt_for_img, names, show_gt=show_gt)
            vis_b = draw_detections_with_gt(rgb_src, rb, gt_for_img, names, show_gt=show_gt)

            vc1, vc2 = st.columns(2)
            vc1.image(vis_a, caption=f"{model_a_k} · {len(ra.boxes)} vật · {ta:.1f} ms", width="stretch")
            vc2.image(vis_b, caption=f"{model_b_k} · {len(rb.boxes)} vật · {tb:.1f} ms", width="stretch")

            # Comparison count table WITH Ground Truth column
            ca_s = pd.Series([names[int(c)] for c in ra.boxes.cls.cpu().numpy()]).value_counts() if len(ra.boxes) else pd.Series(dtype=int)
            cb_s = pd.Series([names[int(c)] for c in rb.boxes.cls.cpu().numpy()]).value_counts() if len(rb.boxes) else pd.Series(dtype=int)
            present_cls = sorted(set(ca_s.index) | set(cb_s.index) | (set(gt_for_img["cls"].map(dict(enumerate(names)))) if gt_for_img is not None and len(gt_for_img) else set()))
            rows_cmp = []
            gt_s = gt_for_img["cls"].map(dict(enumerate(names))).value_counts() if gt_for_img is not None and len(gt_for_img) else pd.Series(dtype=int)
            for cname in present_cls:
                va = int(ca_s.get(cname, 0))
                vb = int(cb_s.get(cname, 0))
                row = {"Class": cname}
                if gt_for_img is not None:
                    row["Ground Truth"] = int(gt_s.get(cname, 0))
                row[model_a_k] = va
                row[model_b_k] = vb
                row["Δ (B − A)"] = vb - va
                rows_cmp.append(row)
            st.markdown("#### Bảng đối chiếu số vật thể phát hiện theo Class")
            st.dataframe(pd.DataFrame(rows_cmp), width="stretch", hide_index=True)

            # Live Active Learning & Data Drift panel (MLOps Slide 9 + E5 unc_score + CVAT XML)
            gray_mean = float(cv2.cvtColor(rgb_src, cv2.COLOR_RGB2GRAY).mean())
            ref_mean, ref_std = load_base_brightness_ref()
            z_drift = (gray_mean - ref_mean) / max(ref_std, 1e-6)
            w_c = load_base_class_weights()
            rb_low = mb.predict(bgr_in, imgsz=cfg["eval"]["imgsz"], conf=0.10, verbose=False)[0]
            unc_val = compute_single_image_unc_score(rb_low, w_c)

            d1, d2, d3 = st.columns(3)
            d1.metric("Độ sáng ảnh (Brightness)", f"{gray_mean:.1f} / 255", f"z = {z_drift:+.2f} vs D_base ({ref_mean:.0f})")
            drift_lbl = "⚠️ Cảnh báo Drift (Rất tối / Chói)" if abs(z_drift) > 1.5 else "✅ Trong miền phân phối D_base"
            d2.metric("Trạng thái Data Drift (MLOps)", drift_lbl)
            d3.metric("Điểm bất định E5 (`unc_score`)", f"{unc_val:.2f}", "Càng cao → càng ưu tiên gán nhãn")

            # Export CVAT XML for current image predictions
            if len(rb.boxes):
                xy = rb.boxes.xyxy.cpu().numpy()
                pred_df_one = pd.DataFrame({
                    "name": selected_img_name,
                    "cls": rb.boxes.cls.cpu().numpy().astype(int),
                    "conf": rb.boxes.conf.cpu().numpy(),
                    "x1": xy[:, 0], "y1": xy[:, 1], "x2": xy[:, 2], "y2": xy[:, 3],
                })
                xml_one = export_cvat_xml([selected_img_name], gt_for_img, pred_df_one, cfg, conf_thr=conf_thr, task_name="live_demo_export")
                st.download_button(
                    "⬇️ Xuất nhãn dự đoán ảnh này sang CVAT 1.1 XML",
                    data=xml_one.encode("utf-8"),
                    file_name=f"{Path(selected_img_name).stem}_cvat.xml",
                    mime="application/xml",
                )


# ============================================================================= TAB 5
with tab5:
    st.subheader("Benchmark Triển khai Thực tế: Native End-to-End ONNX (NMS-Free)")
    if onnx_bench and onnx_bench.get("benchmarks"):
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Model đóng gói ONNX", str(onnx_bench.get("model_label")))
        b2.metric("Kích thước (.pt → .onnx)", f"{onnx_bench.get('onnx_size_mb')} MB", f"PyTorch: {onnx_bench.get('pt_size_mb')} MB")
        b3.metric("Output Tensor", str(onnx_bench.get("output_shape")), "NMS-Free ✔" if onnx_bench.get("nms_free_end2end") else "Standard")
        b4.metric("GPU đo thực tế", str(onnx_bench.get("gpu_name")).replace("NVIDIA GeForce ", ""))

        bdf = pd.DataFrame(onnx_bench["benchmarks"])
        fig_fps = px.bar(
            bdf, x="backend", y="fps", text=bdf.apply(lambda r: f"{r['fps']:.1f} FPS ({r['mean_ms']:.1f} ms)", axis=1),
            color="fps", color_continuous_scale="Tealgrn", title=f"Tốc độ suy luận (FPS, batch=1, imgsz={onnx_bench.get('imgsz', _imgsz)}) — Ngưỡng Real-time ADAS = 30 FPS",
        )
        fig_fps.add_hline(y=30.0, line_dash="dash", line_color="#f97316", annotation_text="Real-time ADAS (30 FPS)")
        fig_fps.update_traces(textposition="outside")
        fig_fps.update_layout(height=380, coloraxis_showscale=False, xaxis_title="", yaxis_title="FPS")
        st.plotly_chart(fig_fps, width="stretch")
        st.dataframe(bdf, width="stretch", hide_index=True)
    else:
        st.info("Chưa có `runs/onnx_benchmark.json` — chạy `python scripts/export_onnx_benchmark.py` để tạo benchmark thực tế.")

    st.divider()
    st.subheader("Phòng Lab So sánh Video Lái xe (`.mp4`) Side-by-Side")
    if len(weights_map) >= 1:
        w_keys = list(weights_map.keys())
        def_vb_idx = w_keys.index(champ_reg_key) if champ_reg_key in w_keys else len(w_keys) - 1
        vc_a, vc_b, vc_c, vc_f = st.columns([1.2, 1.2, 0.9, 0.9])
        va_k = vc_a.selectbox("Model Trái (Video):", w_keys, index=0, key="vid_ma")
        vb_k = vc_b.selectbox("Model Phải (Video):", w_keys, index=def_vb_idx, key="vid_mb")
        v_conf = vc_c.slider("Confidence:", 0.10, 0.80, 0.30, 0.05, key="vid_conf")
        max_frames = vc_f.slider("Số frame xử lý:", 15, 180, 45, 15)

        vid_mode = st.radio(
            "Chọn nguồn video:",
            ["🎬 Clip tổng hợp từ các ca cứu lỗi D_test (không cần chuẩn bị file)", "📤 Tải video lái xe .mp4 từ máy"],
            horizontal=True,
        )
        up_vid = st.file_uploader("Tải file `.mp4`:", type=["mp4", "mov", "avi"]) if vid_mode.startswith("📤") else None

        if st.button("▶️ Chạy so sánh Video Side-by-Side", type="primary"):
            ma = load_yolo_model(weights_map[va_k])
            mb = load_yolo_model(weights_map[vb_k])
            frames_bgr = []
            fps_out = 5.0

            if vid_mode.startswith("🎬"):
                rc_files = sorted((paths.runs / "diagnostics").glob("rescued_cases_*.csv"))
                if rc_files:
                    pref_rc = paths.runs / "diagnostics" / f"rescued_cases_{champ_tag}.csv"
                    rc_df = pd.read_csv(pref_rc if pref_rc.exists() else rc_files[0])
                    pick_names = rc_df.head(min(max_frames, 30))["name"].tolist()
                else:
                    test_imgs, _ = load_test_meta()
                    pick_names = test_imgs["name"].head(20).tolist()
                for n in pick_names:
                    p = paths.image_path("test", n)
                    if p.exists():
                        im = cv2.imread(str(p))
                        if im is not None:
                            frames_bgr.append(im)
                fps_out = 2.0
            elif up_vid is not None:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tf:
                    tf.write(up_vid.read())
                    tmp_in = tf.name
                cap = cv2.VideoCapture(tmp_in)
                fps_out = float(cap.get(cv2.CAP_PROP_FPS) or 20.0)
                while len(frames_bgr) < max_frames:
                    ok, frm = cap.read()
                    if not ok:
                        break
                    frames_bgr.append(frm)
                cap.release()
                Path(tmp_in).unlink(missing_ok=True)
            else:
                st.warning("Vui lòng tải lên một file video `.mp4` trước khi chạy.")

            if frames_bgr:
                prog = st.progress(0.0, text="Đang suy luận từng frame...")
                out_frames_rgb = []
                stats_rows = []
                out_w, out_h = 1280, 360
                tmp_mp4 = Path(tempfile.mkdtemp()) / "side_by_side_compare.mp4"
                writer = cv2.VideoWriter(str(tmp_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (out_w, out_h))

                for idx, frm in enumerate(frames_bgr):
                    ra = ma.predict(frm, imgsz=cfg["eval"]["imgsz"], conf=v_conf, verbose=False)[0]
                    rb = mb.predict(frm, imgsz=cfg["eval"]["imgsz"], conf=v_conf, verbose=False)[0]
                    rgb = cv2.cvtColor(frm, cv2.COLOR_BGR2RGB)
                    pa = cv2.resize(draw_detections_with_gt(rgb, ra, None, names, False), (640, 360))
                    pb = cv2.resize(draw_detections_with_gt(rgb, rb, None, names, False), (640, 360))
                    cv2.putText(pa, f"{va_k} ({len(ra.boxes)} obj)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                    cv2.putText(pb, f"{vb_k} ({len(rb.boxes)} obj)", (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (52, 211, 153), 2)
                    comb = np.hstack([pa, pb])
                    writer.write(cv2.cvtColor(comb, cv2.COLOR_RGB2BGR))
                    out_frames_rgb.append(comb)
                    stats_rows.append({"frame": idx + 1, va_k: len(ra.boxes), vb_k: len(rb.boxes)})
                    prog.progress((idx + 1) / len(frames_bgr), text=f"Frame {idx+1}/{len(frames_bgr)}")
                writer.release()
                prog.empty()

                st.session_state["video_frames"] = out_frames_rgb
                st.session_state["video_stats"] = pd.DataFrame(stats_rows)
                st.session_state["video_mp4_bytes"] = tmp_mp4.read_bytes()

        if "video_frames" in st.session_state and st.session_state["video_frames"]:
            vframes = st.session_state["video_frames"]
            vstats = st.session_state["video_stats"]
            f_idx = st.slider("Kéo xem từng khung hình so sánh:", 1, len(vframes), 1)
            st.image(vframes[f_idx - 1], caption=f"Frame {f_idx}/{len(vframes)}", width="stretch")
            st.download_button(
                "⬇️ Tải video so sánh Side-by-Side (.mp4)",
                data=st.session_state["video_mp4_bytes"],
                file_name="bdd100k_side_by_side_compare.mp4",
                mime="video/mp4",
            )
            fig_vs = px.line(vstats, x="frame", y=[c for c in vstats.columns if c != "frame"],
                             title="Số đối tượng phát hiện qua từng khung hình", markers=True)
            fig_vs.update_layout(height=300, xaxis_title="Frame", yaxis_title="Số object")
            st.plotly_chart(fig_vs, width="stretch")
