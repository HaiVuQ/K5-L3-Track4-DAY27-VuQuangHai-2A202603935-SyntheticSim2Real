"""ST2 · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm ngân sách.

Chấm điểm độ bất định của `det-v1` trên kho dữ liệu tổng hợp đã làm sạch (gen + sim đã DR),
chỉ giữ lại 50% mẫu gần biên quyết định nhất (`|p - 0.5|` nhỏ nhất).
So sánh đường cong trộn `α` giữa chọn ngẫu nhiên 50% (trung bình 10 seed) và hard-mining 50%
ở cùng ngân sách huấn luyện.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib.io import load_pack
from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
MAX_DAY_DROP = 0.04


def sweep_curve(X_tr, y_tr, X_va, y_va, sl_va, sX, sy) -> list[dict]:
    rows = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, sX, sy, a)
        mh = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, mh.predict_proba(X_va), sl_va)
        rows.append({
            "alpha": a,
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "macro_recall": sm["macro_recall"],
        })
    return rows


def main() -> None:
    pack = load_pack(LAB / "data" / "my_data")
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    # Kho dữ liệu tổng hợp đã làm sạch (gen + sim Targeted DR)
    tk, _ = label_trust.filter_label_trust(G)
    gk, _ = curation.dedup_and_decontaminate(G["emb"], tk, X_va)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)

    cur_X = np.vstack([G["emb"][gk], sim_dr])
    cur_y = np.concatenate([G["label"][gk], csy])
    n_total = len(cur_y)
    k_half = n_total // 2

    # 1. Hard-mining 50% gần biên quyết định nhất của det-v1 (|p - 0.5| nhỏ nhất)
    m_v1 = train_detector_head(X_tr, y_tr)
    v1_probs = m_v1.predict_proba(cur_X)
    dist = np.abs(v1_probs - 0.5)
    hard_idx = np.argsort(dist, kind="mergesort")[:k_half]
    hard_rows = sweep_curve(X_tr, y_tr, X_va, y_va, sl_va, cur_X[hard_idx], cur_y[hard_idx])
    hard_choice = mixing.select_mix_ratio(hard_rows, max_day_drop=MAX_DAY_DROP)

    # 2. Chọn ngẫu nhiên 50% (lấy trung bình trên 10 seed để so sánh công bằng)
    rand_nr = {a: [] for a in ALPHAS}
    rand_dc = {a: [] for a in ALPHAS}
    for s in range(10):
        rng = np.random.default_rng(100 + s)
        r_idx = rng.choice(n_total, size=k_half, replace=False)
        r_rows = sweep_curve(X_tr, y_tr, X_va, y_va, sl_va, cur_X[r_idx], cur_y[r_idx])
        for row in r_rows:
            rand_nr[row["alpha"]].append(row["night_rain_recall"])
            rand_dc[row["alpha"]].append(row["day_clear_f1"])

    rand_avg_rows = []
    for a in ALPHAS:
        rand_avg_rows.append({
            "alpha": a,
            "night_rain_recall": float(np.mean(rand_nr[a])),
            "day_clear_f1": float(np.mean(rand_dc[a])),
            "day_clear_recall": float(np.mean(rand_dc[a])),
        })
    rand_choice = mixing.select_mix_ratio(rand_avg_rows, max_day_drop=MAX_DAY_DROP)

    # 3. Toàn bộ 100% kho tổng hợp (để đối chiếu)
    full_rows = sweep_curve(X_tr, y_tr, X_va, y_va, sl_va, cur_X, cur_y)
    full_choice = mixing.select_mix_ratio(full_rows, max_day_drop=MAX_DAY_DROP)

    comparison = []
    for i, a in enumerate(ALPHAS):
        comparison.append({
            "alpha": a,
            "full_100pct_nr_recall": round(full_rows[i]["night_rain_recall"], 4),
            "random_50pct_nr_recall": round(rand_avg_rows[i]["night_rain_recall"], 4),
            "hard_50pct_nr_recall": round(hard_rows[i]["night_rain_recall"], 4),
            "random_50pct_dc_f1": round(rand_avg_rows[i]["day_clear_f1"], 4),
            "hard_50pct_dc_f1": round(hard_rows[i]["day_clear_f1"], 4),
        })

    summary = {
        "mshv": pack.meta.get("mshv"),
        "curated_pool_size": n_total,
        "selected_50pct_size": k_half,
        "hard_50pct_selected": {
            "alpha": hard_choice["selected_alpha"],
            "night_rain_recall": round(hard_choice["selected_night_rain_recall"], 4),
            "day_clear_f1": round(hard_choice["selected_day_clear_f1"], 4),
        },
        "random_50pct_avg_selected": {
            "alpha": rand_choice["selected_alpha"],
            "night_rain_recall": round(rand_choice["selected_night_rain_recall"], 4),
            "day_clear_f1": round(rand_choice["selected_day_clear_f1"], 4),
        },
        "full_100pct_selected": {
            "alpha": full_choice["selected_alpha"],
            "night_rain_recall": round(full_choice["selected_night_rain_recall"], 4),
            "day_clear_f1": round(full_choice["selected_day_clear_f1"], 4),
        },
        "curve_comparison": comparison,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
