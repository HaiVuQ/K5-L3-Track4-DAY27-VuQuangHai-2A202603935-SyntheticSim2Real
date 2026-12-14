"""ST1 · Tự động hiệu chỉnh ngưỡng (min_iou, min_score) của Label Trust từ tập kiểm tay 60 mẫu.

Quét lưới ngưỡng trên tập kiểm tay (`audit_mask`, `audit_is_clean`) sao cho
`clean_precision_kept >= 0.98` và giữ lại được nhiều mẫu nhất, sau đó so sánh
Recall `night_rain` và F1 `day_clear` ở CP5 so với ngưỡng cố định `(0.60, 0.55)`.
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


def evaluate_cp5_with_trust(pack, min_iou: float, min_score: float) -> dict:
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    keep_trust, rep = label_trust.filter_label_trust(G, min_iou=min_iou, min_score=min_score, max_ghosts=0)
    aq = label_trust.audit_filter_quality(keep_trust, G["audit_mask"], G["audit_is_clean"])
    keep_gen, dedup_st = curation.dedup_and_decontaminate(G["emb"], keep_trust, X_va)

    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)

    cur_X = np.vstack([G["emb"][keep_gen], sim_dr])
    cur_y = np.concatenate([G["label"][keep_gen], csy])

    sweep = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        mh = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, mh.predict_proba(X_va), sl_va)
        sweep.append({
            "alpha": a,
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
        })
    choice = mixing.select_mix_ratio(sweep, max_day_drop=MAX_DAY_DROP)
    return {
        "min_iou": min_iou,
        "min_score": min_score,
        "kept_after_trust": rep["kept"],
        "kept_after_dedup": dedup_st["kept_final"],
        "clean_precision_kept": aq["clean_precision_kept"],
        "dirty_rejection_recall": aq["dirty_rejection_recall"],
        "selected_alpha": choice["selected_alpha"],
        "night_rain_recall": choice["selected_night_rain_recall"],
        "day_clear_f1": choice["selected_day_clear_f1"],
    }


def main() -> None:
    pack = load_pack(LAB / "data" / "my_data")
    G = pack.gen

    iou_grid = [round(0.30 + 0.05 * i, 2) for i in range(13)]     # 0.30 .. 0.90
    score_grid = [round(0.30 + 0.05 * i, 2) for i in range(13)]   # 0.30 .. 0.90

    best = None
    best_key = (-1, -1.0, -1.0)
    feasible_count = 0
    for mi in iou_grid:
        for ms in score_grid:
            km, rep = label_trust.filter_label_trust(G, min_iou=mi, min_score=ms, max_ghosts=0)
            aq = label_trust.audit_filter_quality(km, G["audit_mask"], G["audit_is_clean"])
            if aq["kept_in_audit"] > 0 and aq["clean_precision_kept"] >= 0.98:
                feasible_count += 1
                # Tối đa hoá số mẫu giữ lại; khi hoà ưu tiên ngưỡng cao hơn (an toàn hơn)
                key = (rep["kept"], mi, ms)
                if key > best_key:
                    best_key = key
                    best = (mi, ms)

    fixed_res = evaluate_cp5_with_trust(pack, min_iou=0.60, min_score=0.55)
    tuned_res = evaluate_cp5_with_trust(pack, min_iou=best[0], min_score=best[1]) if best else fixed_res

    summary = {
        "mshv": pack.meta.get("mshv"),
        "grid_size": len(iou_grid) * len(score_grid),
        "feasible_pairs_prec_ge_098": feasible_count,
        "fixed_default": fixed_res,
        "tuned_optimal": tuned_res,
        "delta_night_rain_recall": round(tuned_res["night_rain_recall"] - fixed_res["night_rain_recall"], 6),
        "delta_kept_after_trust": tuned_res["kept_after_trust"] - fixed_res["kept_after_trust"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
