# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Antigravity AI coding assistant (Google DeepMind).
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Hỗ trợ rà soát hợp đồng giao diện các hàm trong `starter/*.py`, kiểm tra cú pháp vector hoá NumPy cho các phép tính IoU/cosine/Targeted DR, thiết kế chiến lược cân bằng lớp + temperature scaling cho thử thách mở `build_v2_recipe`, và đối chiếu số liệu từ các tệp JSON trong `results/` khi tổng hợp báo cáo.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện):
  1. **Kiểm chứng độc lập 4 lỗi cài sẵn (`B1`–`B4`) và bộ test toàn phần:** Đã tự kiểm tra từng ca biên của `box_area` với hộp ngược toạ độ (`[30, 50, 10, 20]` → diện tích `0.0` thay vì `+600`), kiểm tra `channel_mean_std` với cột hằng số (std chặn dưới `1e-6`), và kiểm tra công thức trọng số `n_b / N` của `expected_calibration_error` (cho ra đúng `0.2300` thay vì trung bình đều sai `0.5500`), xác nhận toàn bộ 25/25 unit tests trong `python run.py test` và 70.0/70.0 điểm trên `python evaluate.py` (gồm 100 % trên cả P1 và P2 cho thử thách mở `build_v2_recipe`).
  2. **Kiểm chứng độc lập phần mở rộng ST2 (`stretch/hard_mining.py`):** Ban đầu dự đoán hard-mining 50 % chỉ giúp tiết kiệm ngân sách với hiệu năng tương đương chọn ngẫu nhiên; tuy nhiên khi tự chạy thực nghiệm so sánh trung bình 10 seed chọn ngẫu nhiên 50 % với hard-mining 50 % trên dữ liệu MSHV `2A202603935`, kết quả đo cho thấy hard-mining bảo vệ `day_clear_f1` tốt hơn (+1,96 điểm % tại `α = 0,30`), nhờ đó vượt qua ràng buộc `max_day_drop = 4,0 %` để đạt Recall `night_rain` = 93,33 %, cao hơn cả chọn ngẫu nhiên 50 % (92,00 %) lẫn toàn bộ 100 % kho tổng hợp (91,67 %).
