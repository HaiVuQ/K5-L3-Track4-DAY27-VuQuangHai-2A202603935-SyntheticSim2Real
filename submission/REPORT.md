# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603935
- **Họ và tên:** Vũ Quang Hải
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall nhóm đêm mưa trên tập kiểm định sẽ tăng ảo rất mạnh (thổi phồng dương đáng kể), vì các khung hình liền kề cùng một cảnh video chia sẻ chung đặc trưng bối cảnh tĩnh và nhãn nên mô hình học vẹt bối cảnh của cảnh đã thấy ở tập train thay vì học đặc trưng vật thể dưới trời mưa. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Cả Recall đêm mưa lẫn chất lượng (F1/Precision) ban ngày đều sẽ bị ảnh hưởng xấu hoặc không cải thiện bền vững, vì các mẫu ảo giác (thiếu vật nhưng gán nhãn dương, lệch hộp giới hạn, hoặc vật ma không nhãn) đưa tín hiệu nhãn trái ngược vào mô hình làm méo biên quyết định. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không; việc lặp lại cùng một số ít khung hình chỉ tăng số lượt danh nghĩa chứ không tạo thêm sự đa dạng bối cảnh hay vật thể mới, khiến cỡ mẫu hiệu dụng Kish (ESS) giảm sâu so với số lượt danh nghĩa và mô hình dễ quá khớp vào vài cảnh đêm mưa gốc. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn (Targeted DR) sẽ cho kết quả tốt hơn nhiều, vì nhiễu quá rộng (rớt 78 %, nhiễu ±340 %) sẽ phá huỷ cấu trúc tín hiệu đặc trưng hữu ích của vật thể, trong khi Targeted DR thu hẹp đúng khoảng cách phân phối Sim-to-Real. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Chỉ số `day_clear_f1` (cùng với `day_clear_precision` và `day_clear_recall`) trên lát cắt `day_clear` của tập kiểm định thật sẽ tụt mạnh vượt quá ngưỡng bảo vệ `max_day_drop`, cảnh báo mô hình đang đánh đổi nhóm ban ngày để thiên lệch về ca đêm mưa. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **96,11 %** (`0.961111`), đêm mưa `night_rain` = **56,67 %** (`0.566667`), `macro_recall` = **86,67 %** (`0.866667`).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **90,91 %** (`0.909091`), độ thổi phồng `optimism_gap` = **+34,24 điểm %** (`+0.342424`).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`):
  1. **Điểm tổng (`overall`) che giấu ca hiếm:** Trong tập kiểm định `honest_split` (612 khung), nhóm `day_clear` chiếm tới 360 khung (58,8 %) và các nhóm quang đãng khác đạt Recall 96,1–97,2 %, kéo `overall recall` lên tới **88,56 %** (`0.885621`) dù ca hiếm `night_rain` (120 khung) thực chất chỉ đạt **56,67 %** (Precision 65,38 %, F1 60,71 %).
  2. **Chia sai theo khung (`leaky_split`) thổi phồng ảo ca hiếm:** Kiểm tra rò rỉ cho thấy bản chia theo khung có tới **216/216 cảnh bị trùng** giữa train và val (`leaked_val_frames = 432/432`, `leaked_val_ratio = 100 %`), trái ngược với `honest_split` và `group_scene_split` (`shared_scene_count = 0`, `has_leakage = False`). Vì 6 khung liên tiếp cùng một cảnh video chia sẻ đặc trưng bối cảnh tĩnh (kênh 22–31) và cùng nhãn, mô hình học vẹt bối cảnh của cảnh đã gặp trong tập train thay vì học tín hiệu người/xe dưới trời mưa, đẩy Recall `night_rain` ảo từ 56,67 % lên 90,91 % (`optimism_gap = +34,24 điểm %`), hoàn toàn che khuất lỗi của `det-v1`.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | **640** mẫu | Gồm dữ liệu AI sinh cảnh đêm mưa lẫn 3 loại lỗi nhãn ảo giác, mẫu rò rỉ tập kiểm định và mẫu gần trùng lặp. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại **197** mẫu (**65** thiếu vật + **65** lệch hộp IoU thấp + **67** vật ma), còn **443** mẫu (tỷ lệ giữ 69,22 %) | Precision mẫu sạch trên tập kiểm tay (38 mẫu giữ trong 60 mẫu kiểm tay) = **100,0 %** (`clean_precision_kept = 1.0`, `dirty_rejection_recall = 1.0`, `residual_noise_rate = 0.0`). |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại **106** mẫu (**21** mẫu rò rỉ sang `real_val` với cosine ≥ 0,95 + **85** mẫu gần trùng nội bộ), còn **337** mẫu sạch đa dạng (và **140** mẫu giàu thông tin nhất sau `select_informative_budget`) | Bước chống rò rỉ chạy trước khử trùng tham lam đảm bảo không còn mẫu sinh nào sao chép tập kiểm định thật (`max cosine < 0,95`) và loại bỏ dư thừa gần trùng lặp làm lệch trọng số. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | **215,27** (`215.274021`) | So với số lượt danh nghĩa = **852,0** (và `ESS` của 852 mẫu mới độc lập = **852,0**). Theo công thức Kish $\text{ESS} = (\sum w_i)^2 / \sum w_i^2$, việc nhân trọng số ×15 lên chỉ 12 khung đêm mưa thật làm mẫu số $\sum w_i^2$ phình to ($12 \times 15^2 = 2700$), kéo cỡ mẫu hiệu dụng xuống chỉ còn 25,3 % số lượt danh nghĩa — mô hình vẫn thiếu đa dạng thật và dễ quá khớp vào 2 cảnh đêm mưa gốc. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **20,36 %** (`0.203571`), khoảng cách chuẩn L2 `mean_l2_gap` = **10,47** (`10.469701`). Trước khi ước lượng, bước `sanitize_sim_pool` đã loại **13/420** khung lỗi render (**9** khung chứa `NaN/Inf` và **4** khung gai nhiễu `|x| > 20`), giữ lại **407** khung hợp lệ.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`):
  - **`real_only`:** Recall `night_rain` = **56,67 %**, Recall `day_clear` = **96,11 %**, F1 `day_clear` = **97,19 %**, `macro_recall` = **86,67 %**.
  - **`raw_sim` (trộn trực tiếp Sim gốc ở α = 0,30):** Thất bại nặng — Recall `night_rain` tụt xuống **53,33 %** (thấp hơn cả `real_only`) và F1 `day_clear` sập thảm hại từ 97,19 % xuống **48,70 %** (`day_clear` Recall còn 41,67 %, `macro_recall` = 67,36 %). Nguyên nhân là đặc trưng Sim bị phóng đại biên độ kênh đêm mưa, dịch tâm lớn (`mean_l2_gap = 10,47`) và hoàn toàn không có rớt tín hiệu cảm biến (`dropout_p = 0`), khiến mô hình học trọng số và độ lệch (bias) sai lệch hoàn toàn khi áp dụng lên phân phối thật.
  - **`wide_dr` (rớt tín hiệu 78 %, jitter ±340 %):** Recall `night_rain` chỉ nhích nhẹ lên **63,33 %** (`day_clear` F1 = **96,09 %**, `macro_recall` = 86,53 %). Nhiễu quá rộng đã phá huỷ phần lớn tín hiệu phân tách lớp ở các kênh mưa (kênh 16–21), khiến mô hình gần như bỏ qua dữ liệu mô phỏng và không học được đặc trưng đêm mưa.
  - **`targeted_dr` (khớp active mean/std theo kênh và `dropout_p = 20,36 %`, jitter ±15 %):** Recall `night_rain` nhảy vọt lên **95,00 %** (**+41,67 điểm %** so với `raw_sim` và **+38,33 điểm %** so với `real_only`), đồng thời nâng `macro_recall` lên **92,08 %** (`day_clear` Recall = 92,22 %, F1 = 91,97 %).

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,20**; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`, yêu cầu `day_clear_f1 >= 93,19 %`): **`[0.30, 0.45, 0.65, 0.85]`** (từ `α = 0,30` trở đi, `day_clear_f1` tụt xuống 91,97 % → 89,56 % → 86,98 % → 80,44 %, vi phạm ngưỡng bảo vệ).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,50** (FPR ban ngày `day_clear_fpr` = **5,00 %**, đạt ràng buộc `<= 0,05`; `night_rain_f1` = **94,02 %**), sai số hiệu chuẩn `ECE` = **0,0345** (`0.034493`).
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **56,67 %**, F1 ban ngày = **97,19 %**.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **50,00 %**, F1 ban ngày = **66,47 %** (tụt mạnh cả hai nhóm do nhãn ảo giác từ `gen_pool` và lệch miền từ `raw_sim`; ngoài ra đối chứng `real_oversample_15x` chỉ tăng đêm mưa lên **65,00 %** với F1 ban ngày 95,24 %).
  - `det-v2` đã lọc + Targeted DR tại `α* = 0,20`: đêm mưa = **91,67 %** (**+35,00 điểm %** so với `v1`), F1 ban ngày = **94,12 %** (Precision ban ngày = **94,92 %**, Recall = **93,33 %**, chỉ giảm 3,07 điểm % < ngưỡng 4,0 %; `macro_recall` = **91,53 %**).
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Tập test bị bẫy chứa 80 % mẫu tổng hợp (240 mẫu từ cùng phân phối huấn luyện tổng hợp + chỉ 60 mẫu thật), nên càng đẩy `α` lên cao (`0,45 → 0,65 → 0,85`), điểm `corrupted_synth_test_recall` càng tăng cao giả tạo (**93,71 % → 94,34 % → 93,08 %**) do mô hình tự khớp với chính phân phối tổng hợp của mình, trong khi trên dữ liệu thật `day_clear_f1` đã sập xuống **80,44 %** (giảm gần 17 điểm %) và `day_occluded_recall` tụt xuống 83,33 %. Nếu dùng thước đo này để phát hành, ta sẽ chọn nhầm `α = 0,65–0,85` và gây ra báo động giả tràn lan vào ban ngày ngoài thực địa.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  1. **`B1` (`starter/audit.py` · `optimism_gap`):** Trừ ngược dấu `honest_recall - leaky_recall` thay vì `leaky_recall - honest_recall`. Nếu không sửa, hiện tượng rò rỉ cảnh làm thổi phồng điểm sẽ hiện ra số âm (`-34,24 %`), gây hiểu lầm rằng bản chia sai đang đánh giá thấp mô hình.
  2. **`B2` (`starter/label_trust.py` · `box_area`):** Không chặn dưới chiều rộng/cao bằng `0.0` (`(x2 - x1) * (y2 - y1)`). Khi hộp không hợp lệ có đồng thời `x2 < x1` và `y2 < y1` (ví dụ hộp giao của hai hộp rời nhau), tích hai số âm lại cho ra diện tích dương, làm sai lệch `box_iou` và để lọt mẫu lỗi nhãn qua cổng `Label Trust`.
  3. **`B3` (`starter/sim_adapt.py` · `channel_mean_std`):** Tính trung bình và độ lệch chuẩn gộp trên toàn ma trận `X.mean()`, `X.std()` rồi điền giống hệt nhau cho mọi kênh thay vì tính riêng theo từng kênh (`axis=0`). Hậu quả là không khử được độ lệch thang đo và độ dịch tâm đặc thù của từng nhóm kênh (kênh ban ngày vs kênh đêm mưa), khiến `Targeted DR` mất tác dụng.
  4. **`B4` (`starter/mixing.py` · `expected_calibration_error`):** Lấy trung bình cộng đều qua các bin không rỗng (`np.mean(errs)`) thay vì trung bình có trọng số theo tỷ lệ mẫu `n_b / N`. Nếu có 1 bin rất thưa (chỉ vài mẫu) mang sai số lớn, ECE bị bóp méo nghiêm trọng (ví dụ tăng vọt từ 0,23 lên 0,55 trong ca kiểm thử), dẫn tới đánh giá sai mức độ hiệu chuẩn xác suất của mô hình.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  1. **Dự đoán 1 (Chia theo khung thổi phồng Recall đêm mưa): Đúng hoàn toàn.** Thực đo cho thấy `night_rain` Recall bị thổi phồng từ **56,67 %** (`honest`) lên **90,91 %** (`leaky`), tức `optimism_gap = +34,24 điểm %`, đúng với cơ chế rò rỉ 100 % cảnh video (`216/216` cảnh trùng).
  2. **Dự đoán 2 (Trộn thẳng dữ liệu AI sinh chưa lọc làm hại cả đêm mưa và ban ngày): Đúng hoàn toàn.** Đối chứng `unfiltered_raw_synth_alpha_0.30` khiến Recall đêm mưa tụt từ **56,67 %** xuống **50,00 %** và F1 ban ngày sập từ **97,19 %** xuống **66,47 %**, xác nhận 197 mẫu ảo giác trong `gen_pool` và lệch miền `raw_sim` đã làm méo nặng biên quyết định.
  3. **Dự đoán 3 (Oversample ×15 không tương đương mẫu mới độc lập): Đúng hoàn toàn.** Số lượt danh nghĩa là **852,0** nhưng cỡ mẫu hiệu dụng Kish `ESS` chỉ đạt **215,27** (25,3 %), và thực nghiệm cùng ngân sách `real_oversample_15x` chỉ kéo Recall đêm mưa lên **65,00 %** — kém xa mức **91,67 %** của dữ liệu tổng hợp đã lọc + Targeted DR.
  4. **Dự đoán 4 (Targeted DR tốt hơn hẳn Wide DR): Đúng hoàn toàn.** `targeted_dr` đạt Recall đêm mưa **95,00 %** (`macro_recall` **92,08 %**), vượt xa `wide_dr` (**63,33 %**) và `raw_sim` (**53,33 %**), chứng minh nhiễu quá rộng (±340 %, dropout 78 %) phá huỷ đặc trưng vật thể.
  5. **Dự đoán 5 (`day_clear_f1` cảnh báo catastrophic forgetting ở `α = 85 %`): Đúng hoàn toàn.** Tại `α = 0,85`, dù Recall đêm mưa đạt 98,33 %, `day_clear_f1` sập xuống **80,44 %** (tụt **16,75 điểm %** so với baseline 97,19 %) và `day_clear_recall` tụt xuống 81,11 %. Thực tế ngưỡng bảo vệ `max_day_drop = 4,0 %` đã chặn ngay từ `α = 0,30` (`day_clear_f1 = 91,97 % < 93,19 %`) để giữ lại phương án cân bằng tối ưu `α* = 0,20`.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  1. **Phát lại nhật ký thực địa (Log Replay) theo chuỗi thời gian:** Đưa `results/candidate_v2.json` (`α* = 0,20`, `threshold = 0,50`) chạy phát lại trên các tuyến đường thực tế chưa từng thấy (gồm cả chuyển tiếp ngày → chạng vạng → đêm mưa) để kiểm tra độ ổn định theo chuỗi khung hình (temporal consistency) và tỷ lệ báo động giả/km trên `day_clear`.
  2. **Kiểm thử vòng kín (Closed-loop Simulation) trên kịch bản biên an toàn:** Kiểm tra phản ứng phanh/né của robot khi gặp người đi bộ và xe đạp bất ngờ xuất hiện trong mưa lớn, đảm bảo cải thiện Recall `night_rain` (+35 điểm %) thực sự giảm tỷ lệ va chạm mà không gây phanh gấp ảo (phantom braking) vào ban ngày.
  3. **Cổng phát hành (Release Gate) & triển khai Canary:** Thiết lập cổng chặn tự động kiểm tra đồng thời `night_rain` Recall/F1, không suy giảm `day_clear` F1 quá ngưỡng, `day_clear_fpr <= 5 %`, `ECE <= 0,05` và chạy shadow/canary mode trước khi thay thế hoàn toàn `det-v1`.
