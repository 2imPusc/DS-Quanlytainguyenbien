# Hệ thống Dự đoán Nuôi trồng Thủy sản

Ứng dụng Streamlit tích hợp hai mô hình dự đoán:
- **LSTM Forecaster**: Dự đoán dữ liệu tương lai
- **MLP Classifier**: Đánh giá khả năng nuôi trồng của mẫu nước

## Cài đặt

1. Cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt
```

2. Đảm bảo các file model có trong thư mục:
   - `lstm_forecaster.pt` - Mô hình LSTM dự đoán tương lai
   - `mlp_best_weights.pth` - Mô hình MLP đánh giá khả năng nuôi trồng

## Chạy ứng dụng

```bash
streamlit run app.py
```

Ứng dụng sẽ mở trong trình duyệt tại `http://localhost:8501`

## Tính năng

### 1. Dự đoán Tương lai (LSTM)
- Nhập dữ liệu lịch sử theo 3 cách:
  - Nhập thủ công
  - Upload file CSV
  - Sử dụng dữ liệu mẫu
- Dự đoán các giá trị trong tương lai
- Hiển thị biểu đồ và thống kê

### 2. Đánh giá Khả năng Nuôi trồng (MLP)
- Nhập các thông số mẫu nước:
  - Nhiệt độ, pH, Oxy hòa tan
  - Amoniac, Nitrite, Nitrate
  - Độ đục, Độ mặn, Độ kiềm, Độ cứng
  - TDS, Độ dẫn điện
- Đánh giá khả năng nuôi trồng
- Hiển thị biểu đồ radar và khuyến nghị

### 3. Tổng hợp & Phân tích
- Xem lịch sử các dự đoán
- Thống kê tổng hợp

## Lưu ý

- Các mô hình cần được train với cấu trúc phù hợp
- Nếu mô hình có cấu trúc khác, cần điều chỉnh class định nghĩa trong `app.py`
- Đảm bảo số lượng features đầu vào phù hợp với mô hình MLP

## Cấu trúc mô hình

### LSTM Forecaster
- Input: Dữ liệu chuỗi thời gian
- Output: Dự đoán các giá trị tương lai

### MLP Classifier
- Input: Các thông số mẫu nước (10-12 features)
- Output: Điểm số và xác suất khả năng nuôi trồng

