"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    alpha = float(alpha)
    if alpha < 0.0 or alpha > 0.95:
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận {alpha}")
    rX = np.asarray(real_X, dtype=float)
    ry = np.asarray(real_y).ravel()
    sX = np.asarray(synth_X, dtype=float)
    sy = np.asarray(synth_y).ravel()
    n_real = len(ry)
    n_synth = len(sy)
    if alpha <= 0.0 or n_synth == 0:
        return rX.copy(), ry.copy(), np.ones(n_real, dtype=float)

    B = float(n_real)
    w_real = np.full(n_real, (1.0 - alpha) * B / n_real, dtype=float)
    w_synth = np.full(n_synth, alpha * B / n_synth, dtype=float)
    X_mix = np.vstack([rX, sX])
    y_mix = np.concatenate([ry, sy])
    w_mix = np.concatenate([w_real, w_synth])
    return X_mix, y_mix, w_mix


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows không được rỗng")

    def _guard(row: dict) -> float:
        return float(row["day_clear_f1"]) if "day_clear_f1" in row else float(row["day_clear_recall"])

    base = min(sweep_rows, key=lambda r: float(r["alpha"]))
    base_guard = _guard(base)
    base_rec = float(base["day_clear_recall"])
    min_allowed_f1 = base_guard - float(max_day_drop)
    min_allowed_rec = base_rec - float(max_day_drop)

    eligible: list[dict] = []
    rejected: list[dict] = []
    for row in sweep_rows:
        ok_f1 = _guard(row) + 1e-12 >= min_allowed_f1
        ok_rec = float(row["day_clear_recall"]) + 1e-12 >= min_allowed_rec
        if ok_f1 and ok_rec:
            eligible.append(row)
        else:
            rejected.append(row)

    if not eligible:
        eligible = [base]

    max_nr = max(float(r["night_rain_recall"]) for r in eligible)
    best = min(
        (r for r in eligible if max_nr - float(r["night_rain_recall"]) <= 1e-9),
        key=lambda r: float(r["alpha"]),
    )
    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": float(base_guard),
        "min_allowed_day_clear_f1": float(min_allowed_f1),
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": float(_guard(best)),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids, dtype=int).ravel()

    dc_neg = (sl == 0) & (y == 0)
    nr_mask = sl == 3
    y_nr = y[nr_mask]
    p_nr = p[nr_mask]

    candidates = []
    for i in range(15):
        th = round(0.15 + 0.05 * i, 2)
        pred_dc_neg = p[dc_neg] >= th
        dc_fpr = float(np.mean(pred_dc_neg)) if len(pred_dc_neg) > 0 else 0.0

        pred_nr = (p_nr >= th).astype(int)
        tp = int(np.sum((y_nr == 1) & (pred_nr == 1)))
        fp = int(np.sum((y_nr == 0) & (pred_nr == 1)))
        fn = int(np.sum((y_nr == 1) & (pred_nr == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        candidates.append({
            "threshold": float(th),
            "night_rain_f1": float(f1),
            "night_rain_recall": float(rec),
            "day_clear_fpr": float(dc_fpr),
        })

    feasible = [c for c in candidates if c["day_clear_fpr"] <= max_day_fpr + 1e-12]
    if feasible:
        max_f1 = max(c["night_rain_f1"] for c in feasible)
        best = min(
            (c for c in feasible if max_f1 - c["night_rain_f1"] <= 1e-9),
            key=lambda c: abs(c["threshold"] - 0.50),
        )
    else:
        min_fpr = min(c["day_clear_fpr"] for c in candidates)
        best_fpr_group = [c for c in candidates if c["day_clear_fpr"] - min_fpr <= 1e-12]
        max_f1 = max(c["night_rain_f1"] for c in best_fpr_group)
        best = min(
            (c for c in best_fpr_group if max_f1 - c["night_rain_f1"] <= 1e-9),
            key=lambda c: abs(c["threshold"] - 0.50),
        )

    return best


def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return float(2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _balanced_synth_weights(synth_y: np.ndarray, total_weight: float) -> np.ndarray:
    """Phân bổ tổng trọng số `total_weight` cân bằng 50/50 giữa hai lớp dương/âm của nguồn tổng hợp."""
    sy = np.asarray(synth_y, dtype=int).ravel()
    n = len(sy)
    if n == 0 or total_weight <= 0.0:
        return np.zeros(n, dtype=float)
    n_pos = int(np.sum(sy == 1))
    n_neg = int(np.sum(sy == 0))
    if n_pos == 0 or n_neg == 0:
        return np.full(n, total_weight / n, dtype=float)
    w = np.empty(n, dtype=float)
    w[sy == 1] = 0.5 * total_weight / n_pos
    w[sy == 0] = 0.5 * total_weight / n_neg
    return w


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    from lib.model import DetectorHead, train_detector_head
    from starter import curation, label_trust, sim_adapt

    X_tr = np.asarray(real_train_X, dtype=float)
    y_tr = np.asarray(real_train_y, dtype=int).ravel()
    X_va = np.asarray(real_val_X, dtype=float)
    y_va = np.asarray(real_val_y, dtype=int).ravel()
    sl_va = np.asarray(real_val_slices, dtype=int).ravel()
    unlab_nr = np.asarray(real_unlabeled_nr, dtype=float)

    # 1. Làm sạch gen_pool: tự chọn ngưỡng (min_iou, min_score) trên tập kiểm tay nếu có để đạt clean_precision >= 0.98
    best_gen_keep = None
    if gen_pack and "emb" in gen_pack and len(gen_pack["emb"]) > 0:
        has_audit = "audit_mask" in gen_pack and "audit_is_clean" in gen_pack and int(np.sum(gen_pack["audit_mask"])) > 0
        if has_audit:
            best_kept_n = -1
            for mi in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75):
                for ms in (0.45, 0.55, 0.65, 0.75):
                    km, rep = label_trust.filter_label_trust(gen_pack, min_iou=mi, min_score=ms, max_ghosts=0)
                    aq = label_trust.audit_filter_quality(km, gen_pack["audit_mask"], gen_pack["audit_is_clean"])
                    if aq["kept_in_audit"] >= 5 and aq["clean_precision_kept"] >= 0.98:
                        if rep["kept"] > best_kept_n:
                            best_kept_n = rep["kept"]
                            best_gen_keep = km
        if best_gen_keep is None:
            best_gen_keep, _ = label_trust.filter_label_trust(gen_pack, min_iou=0.60, min_score=0.55, max_ghosts=0)

        gen_keep, _ = curation.dedup_and_decontaminate(gen_pack["emb"], best_gen_keep, X_va, dup_thresh=0.95, leak_thresh=0.95)
        gen_X = np.asarray(gen_pack["emb"][gen_keep], dtype=float)
        gen_y = np.asarray(gen_pack["label"][gen_keep], dtype=int).ravel()
        # Loại bỏ các mẫu gen không hữu hạn (nếu có)
        if len(gen_X) > 0:
            fin_g = np.all(np.isfinite(gen_X), axis=1)
            gen_X, gen_y = gen_X[fin_g], gen_y[fin_g]
    else:
        gen_X = np.empty((0, X_tr.shape[1]), dtype=float)
        gen_y = np.empty(0, dtype=int)

    # 2. Làm sạch sim_pool & áp dụng Targeted DR nhiều lượt để giảm phương sai dropout
    clean_sim_X, clean_sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels, max_abs=20.0)
    if len(clean_sim_X) >= 8 and len(unlab_nr) >= 5:
        gap_stats = sim_adapt.estimate_real_gap(clean_sim_X, unlab_nr)
        sim_draws = [sim_adapt.apply_targeted_dr(clean_sim_X, gap_stats, seed=12 + s, jitter_range=0.12) for s in range(3)]
        sim_dr_X = np.vstack(sim_draws)
        sim_dr_y = np.tile(clean_sim_y, 3)
    else:
        sim_dr_X = np.empty((0, X_tr.shape[1]), dtype=float)
        sim_dr_y = np.empty(0, dtype=int)

    # Xây dựng các nguồn dữ liệu tổng hợp ứng viên để chống tình huống một nguồn bị hỏng nặng
    sources: list[tuple[np.ndarray, np.ndarray]] = []
    if len(gen_X) > 0 and len(sim_dr_X) > 0:
        sources.append((np.vstack([gen_X, sim_dr_X]), np.concatenate([gen_y, sim_dr_y])))
    if len(sim_dr_X) > 0:
        sources.append((sim_dr_X, sim_dr_y))
    if len(gen_X) > 0:
        sources.append((gen_X, gen_y))

    # Baseline trên tập val
    m_base = train_detector_head(X_tr, y_tr)
    p_base = m_base.predict_proba(X_va)
    dc_m = sl_va == 0
    nr_m = sl_va == 3
    base_dc_f1 = _binary_f1(y_va[dc_m], (p_base[dc_m] >= 0.5).astype(int))

    best_obj = -1e9
    best_result = {"w": m_base.w.copy(), "b": float(m_base.b), "threshold": 0.5}

    B = float(len(y_tr))
    alphas = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55)
    l2_regs = (3.5, 6.0, 10.0)
    temp_grid = (0.6, 0.8, 1.0, 1.25)
    th_grid = [round(0.30 + 0.05 * i, 2) for i in range(9)]  # 0.30 .. 0.70

    def _eval_candidate(head: DetectorHead) -> None:
        nonlocal best_obj, best_result
        logits_va = X_va @ head.w + head.b
        # Hiệu chuẩn nhiệt độ (temperature scaling) giúp giảm ECE mà giữ nguyên thứ tự xác suất
        for temp in temp_grid:
            z = np.clip(logits_va * temp, -35.0, 35.0)
            probs = 1.0 / (1.0 + np.exp(-z))
            ece = expected_calibration_error(y_va, probs, n_bins=10)
            ece_pen = max(0.0, ece - 0.045) * 5.0
            for th in th_grid:
                dc_f1 = _binary_f1(y_va[dc_m], (probs[dc_m] >= th).astype(int))
                nr_f1 = _binary_f1(y_va[nr_m], (probs[nr_m] >= th).astype(int))
                nr_score = float(np.clip((nr_f1 - 0.55) / (0.93 - 0.55), 0.0, 1.0))
                # Dùng biên an toàn chặt hơn (0.015 thay vì 0.025) để tổng quát tốt sang tập test ẩn
                dc_pen = max(0.0, (base_dc_f1 - 0.015) - dc_f1) * 14.0
                # Thêm thưởng nhẹ cho ECE thấp và ngưỡng gần 0.50 để tránh overfitting vào 1 điểm val
                obj = nr_score - dc_pen - ece_pen - 0.05 * ece - 0.01 * abs(th - 0.50)
                if obj > best_obj:
                    best_obj = obj
                    best_result = {
                        "w": (head.w * temp).copy(),
                        "b": float(head.b * temp),
                        "threshold": float(th),
                    }

    _eval_candidate(m_base)

    for sX, sy in sources:
        for l2 in l2_regs:
            for a in alphas:
                if a <= 0.0:
                    mh = train_detector_head(X_tr, y_tr, l2_reg=l2)
                else:
                    w_real = np.full(len(y_tr), (1.0 - a) * B / len(y_tr), dtype=float)
                    w_synth = _balanced_synth_weights(sy, a * B)
                    Xm = np.vstack([X_tr, sX])
                    ym = np.concatenate([y_tr, sy])
                    wm = np.concatenate([w_real, w_synth])
                    mh = train_detector_head(Xm, ym, wm, l2_reg=l2)
                _eval_candidate(mh)

    return best_result
