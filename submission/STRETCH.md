# Kết quả phần mở rộng (Stretch · ST1 & ST2) · Lab Day 27

- **MSHV:** 2A202603935
- **Họ và tên:** Vũ Quang Hải

## ST1 · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay (`stretch/tune_trust.py`)

### Phương pháp
Thay vì đặt cứng `(min_iou=0.60, min_score=0.55)`, script `stretch/tune_trust.py` quét lưới 169 cặp ngưỡng (`min_iou ∈ [0.30, 0.90]`, `min_score ∈ [0.30, 0.90]`, bước `0.05`) trên tập con 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`) với ràng buộc `clean_precision_kept >= 0.98`, tối đa hoá số mẫu giữ lại (khi hoà ưu tiên ngưỡng cao hơn để an toàn hơn), sau đó chạy lại toàn bộ chuỗi CP3–CP5 để so sánh với ngưỡng mặc định.

### Kết quả đo trên gói dữ liệu MSHV `2A202603935`

| Cấu hình | `(min_iou, min_score)` | Mẫu sau Label Trust | Mẫu sau Dedup/Decontam | `clean_precision_kept` | `dirty_rejection_recall` | `α*` | Recall `night_rain` | F1 `day_clear` |
|---|---|---|---|---|---|---|---|---|
| Mặc định cố định | `(0.60, 0.55)` | 443 / 640 | 337 | 100.0 % | 100.0 % | 0.20 | 91.67 % | 94.12 % |
| Tự hiệu chỉnh (ST1) | `(0.65, 0.70)` | 443 / 640 | 337 | 100.0 % | 100.0 % | 0.20 | 91.67 % | 94.12 % |

### Nhận xét
- Trên dữ liệu của MSHV `2A202603935`, phân tách giữa mẫu sạch (verifier score `0.72–0.98`, IoU cao do jitter nhỏ) và mẫu lỗi nhãn (thiếu vật `score <= 0.35`, lệch hộp nặng hoặc vật ma) rất rõ rệt. Do đó, ngưỡng tối ưu tìm được `(0.65, 0.70)` chặt hơn ngưỡng mặc định nhưng vẫn giữ trọn 443 mẫu sạch (chênh lệch số mẫu = `0`, chênh lệch Recall `night_rain` = `0.00 điểm %`).
- Điểm giá trị của cơ chế tự hiệu chỉnh này nằm ở tính thích nghi khi phân phối nhiễu nhãn thay đổi (ví dụ trên gói Release Pack có tỷ lệ ảo giác cao hơn hoặc điểm verifier nhiễu hơn — cơ chế tương tự cũng được tích hợp vào `build_v2_recipe`).

---

## ST2 · Tuyển chọn mẫu khó (Hard-Example Curation · `stretch/hard_mining.py`)

### Phương pháp
Script `stretch/hard_mining.py` huấn luyện `det-v1` trên tập thật, chấm xác suất `p` trên toàn bộ kho tổng hợp đã làm sạch (744 mẫu = 337 mẫu `gen` đã lọc + 407 mẫu `sim` đã Targeted DR), sau đó chỉ giữ lại 50 % mẫu gần biên quyết định nhất (`372` mẫu có `|p - 0.5|` nhỏ nhất). So sánh đường cong trộn `α` ở cùng ngân sách huấn luyện với:
1. Chọn ngẫu nhiên 50 % (372 mẫu, lấy trung bình qua 10 seed).
2. Toàn bộ 100 % kho tổng hợp (744 mẫu).

### Kết quả đường cong trộn `α` (`max_day_drop = 0.04`, ngưỡng `day_clear_f1 >= 93.19 %`)

| `α` | Full 100 % NR Recall | Random 50 % NR Recall | Hard-mining 50 % NR Recall | Random 50 % `day_clear` F1 | Hard-mining 50 % `day_clear` F1 |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 56.67 % | 56.67 % | 56.67 % | 97.19 % | 97.19 % |
| 0.10 | 80.00 % | 80.33 % | 80.00 % | 95.29 % | **95.80 %** |
| 0.20 | 91.67 % | 92.00 % | 86.67 % | 93.84 % | **94.38 %** |
| 0.30 | 95.00 % (loại) | 95.17 % (loại) | **93.33 % (chọn)** | 91.86 % (vi phạm) | **93.82 % (đạt)** |
| 0.45 | 96.67 % (loại) | 96.67 % (loại) | 95.00 % (loại) | 90.27 % | **91.97 %** |
| 0.65 | 98.33 % (loại) | 97.33 % (loại) | 96.67 % (loại) | 87.26 % | **90.06 %** |
| 0.85 | 98.33 % (loại) | 98.33 % (loại) | 98.33 % (loại) | 81.39 % | **84.12 %** |

### Tóm tắt quyết định tại `α*` (dưới ràng buộc `max_day_drop = 4.0 %`)

| Chiến lược chọn mẫu | Số mẫu tổng hợp | `α*` được chọn | Recall `night_rain` | F1 `day_clear` |
|---|---:|---:|---:|---:|
| Full 100 % | 744 | 0.20 | 91.67 % | 94.12 % |
| Random 50 % (TB 10 seed) | 372 | 0.20 | 92.00 % | 93.84 % |
| **Hard-mining 50 %** | **372** | **0.30** | **93.33 %** | **93.82 %** |

### Nhận xét
- Ở mọi mức `α >= 0.10`, **hard-mining 50 % bảo vệ `day_clear_f1` tốt hơn rõ rệt** so với chọn ngẫu nhiên 50 % (chênh `+0.5` đến `+2.8 điểm %` F1 ban ngày). Nguyên nhân là các mẫu gần biên quyết định (`|p - 0.5|` nhỏ) tập trung chỉnh biên phân tách ở đúng vùng nhập nhằng của `night_rain` mà không kéo mạnh trọng số các kênh ban ngày.
- Nhờ giữ vững `day_clear_f1 = 93.82 %` (vượt ngưỡng bảo vệ `93.19 %`) ở `α = 0.30`, hard-mining 50 % đạt **Recall `night_rain` = 93.33 %**, cao hơn cả chọn ngẫu nhiên 50 % (`92.00 %`) lẫn dùng toàn bộ 100 % kho tổng hợp (`91.67 %`), trong khi chỉ cần một nửa số mẫu tổng hợp.
