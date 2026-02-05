import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.preprocessing import StandardScaler
import warnings
import joblib
warnings.filterwarnings('ignore')

# Cấu hình trang
st.set_page_config(
    page_title="Hệ thống Dự đoán Nuôi trồng Thủy sản",
    page_icon="🐟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS tùy chỉnh
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 5px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Định nghĩa kiến trúc mô hình LSTM (phiên bản mới)
class LSTMForecaster(nn.Module):
    def __init__(self, input_size=21, hidden_size=128, num_layers=1, dropout=0.3, ahead=1, n_targets=19):
        super(LSTMForecaster, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.input_size = input_size
        self.ahead = ahead
        self.n_targets = n_targets
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size, ahead * n_targets)
    
    def forward(self, x):
        # x: (B, LAG, F)
        out, (h_n, c_n) = self.lstm(x)  # out: (B, LAG, H)
        last = out[:, -1, :]  # last: (B, H)
        yhat = self.fc(last)  # (B, ahead*n_targets)
        yhat = yhat.view(x.size(0), self.ahead, self.n_targets)  # (B, ahead, n_targets)
        return yhat

# Định nghĩa kiến trúc mô hình MLP với BatchNorm
# Cấu trúc thực tế: 19 -> 256 (BN) -> 128 (BN) -> 64 (BN) -> 3
# State dict có: net.0, net.1, net.4, net.5, net.8, net.11
# Cần tạo Sequential với đúng số layers (12 layers total)
class MLPClassifier(nn.Module):
    def __init__(self, input_size=19, hidden_sizes=[256, 128, 64], num_classes=3):
        super(MLPClassifier, self).__init__()
        # Tạo Sequential với 12 layers để match state_dict keys
        # net.0: Linear(19 -> 256)
        # net.1: BatchNorm(256)
        # net.2: ReLU (không có weights trong state_dict)
        # net.3: có thể là Dropout hoặc Identity
        # net.4: Linear(256 -> 128)
        # net.5: BatchNorm(128)
        # net.6: ReLU
        # net.7: có thể là Dropout hoặc Identity
        # net.8: Linear(128 -> 64)
        # net.9: ReLU
        # net.10: có thể là Dropout hoặc Identity
        # net.11: Linear(64 -> 3)
        
        layers = []
        # Layer 0: Linear
        layers.append(nn.Linear(input_size, hidden_sizes[0]))
        # Layer 1: BatchNorm
        layers.append(nn.BatchNorm1d(hidden_sizes[0]))
        # Layer 2: ReLU (không có weights)
        layers.append(nn.ReLU())
        # Layer 3: Identity/Dropout (không có weights)
        layers.append(nn.Identity())
        # Layer 4: Linear
        layers.append(nn.Linear(hidden_sizes[0], hidden_sizes[1]))
        # Layer 5: BatchNorm
        layers.append(nn.BatchNorm1d(hidden_sizes[1]))
        # Layer 6: ReLU
        layers.append(nn.ReLU())
        # Layer 7: Identity/Dropout
        layers.append(nn.Identity())
        # Layer 8: Linear
        layers.append(nn.Linear(hidden_sizes[1], hidden_sizes[2]))
        # Layer 9: ReLU
        layers.append(nn.ReLU())
        # Layer 10: Identity/Dropout
        layers.append(nn.Identity())
        # Layer 11: Linear output
        layers.append(nn.Linear(hidden_sizes[2], num_classes))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)

@st.cache_resource
def load_lstm_model(model_path='best_rnn_model.pth'):
    """Load mô hình LSTM"""
    try:
        # Thử load từ best_rnn_model.pth trước (state_dict trực tiếp)
        try:
            state_dict = torch.load(model_path, map_location='cpu')
            
            # Xác định kích thước từ state_dict
            if 'lstm.weight_ih_l0' in state_dict:
                input_size = state_dict['lstm.weight_ih_l0'].shape[1]
                hidden_size = state_dict['lstm.weight_ih_l0'].shape[0] // 4
            else:
                input_size = 21
                hidden_size = 128
            
            if 'fc.weight' in state_dict:
                fc_output = state_dict['fc.weight'].shape[0]
                # fc_output = ahead * n_targets, với ahead=1, n_targets=19
                n_targets = fc_output  # Vì ahead=1
            else:
                n_targets = 19
            
            # Tạo model với cấu hình đúng
            lstm_model = LSTMForecaster(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=1,
                dropout=0.3,
                ahead=1,
                n_targets=n_targets
            )
            
            # Load state dict
            lstm_model.load_state_dict(state_dict)
            lstm_model.eval()
            
            # Thử load thông tin bổ sung từ checkpoint nếu có
            try:
                checkpoint = torch.load('lstm_forecaster.pt', map_location='cpu')
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    lstm_model.scaler_mean = np.array(checkpoint.get('scaler_mean', []))
                    lstm_model.scaler_scale = np.array(checkpoint.get('scaler_scale', []))
                    lstm_model.config = checkpoint.get('config', {})
                    lstm_model.feature_cols = checkpoint.get('feature_cols', [])
                    lstm_model.target_cols = [c for c in lstm_model.feature_cols if c not in ['month_sin', 'month_cos']] if lstm_model.feature_cols else []
            except:
                # Nếu không có checkpoint, sử dụng giá trị mặc định
                lstm_model.scaler_mean = None
                lstm_model.scaler_scale = None
                lstm_model.config = {'LAG': 64, 'AHEAD': 1, 'HIDDEN_SIZE': hidden_size, 'NUM_LAYERS': 1, 'DROPOUT': 0.3}
                lstm_model.feature_cols = []
                lstm_model.target_cols = []
            
            return lstm_model
            
        except FileNotFoundError:
            # Fallback: thử load từ lstm_forecaster.pt
            checkpoint = torch.load('lstm_forecaster.pt', map_location='cpu')
            
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                config = checkpoint.get('config', {})
                state_dict = checkpoint['model_state_dict']
                
                input_size = state_dict['lstm.weight_ih_l0'].shape[1]
                hidden_size = config.get('HIDDEN_SIZE', 128)
                num_layers = config.get('NUM_LAYERS', 1)
                dropout = config.get('DROPOUT', 0.3)
                n_targets = state_dict['fc.weight'].shape[0]  # Vì ahead=1
                
                lstm_model = LSTMForecaster(
                    input_size=input_size,
                    hidden_size=hidden_size,
                    num_layers=num_layers,
                    dropout=dropout,
                    ahead=1,
                    n_targets=n_targets
                )
                
                lstm_model.load_state_dict(state_dict)
                lstm_model.eval()
                
                lstm_model.scaler_mean = np.array(checkpoint.get('scaler_mean', []))
                lstm_model.scaler_scale = np.array(checkpoint.get('scaler_scale', []))
                lstm_model.config = config
                lstm_model.feature_cols = checkpoint.get('feature_cols', [])
                lstm_model.target_cols = [c for c in lstm_model.feature_cols if c not in ['month_sin', 'month_cos']] if lstm_model.feature_cols else []
                
                return lstm_model
            else:
                raise ValueError("Không thể load model từ cả hai file")
                
    except Exception as e:
        st.error(f"Lỗi khi load mô hình LSTM: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None

@st.cache_resource
def load_mlp_model(model_path='mlp_best_weights.pth'):
    """Load mô hình MLP"""
    try:
        state_dict = torch.load(model_path, map_location='cpu')
        
        if isinstance(state_dict, dict):
            # Kiểm tra cấu trúc từ state_dict
            # net.0.weight shape [256, 19] -> input_size=19
            # net.11.weight shape [3, 64] -> output_size=3
            # Layers: 0 (19->256), 1 (BN), 4 (256->128), 5 (BN), 8 (128->64), 11 (64->3)
            
            # Xác định input_size từ state_dict
            if 'net.0.weight' in state_dict:
                input_size = state_dict['net.0.weight'].shape[1]
            else:
                input_size = 19  # Mặc định
            
            # Tạo model với cấu trúc đúng
            # Input: 19, Hidden: [256, 128, 64], Output: 3
            mlp_model = MLPClassifier(input_size=input_size, hidden_sizes=[256, 128, 64], num_classes=3)
            
            # Load state dict với strict=False để bỏ qua các layers không có weights
            mlp_model.load_state_dict(state_dict, strict=False)
            mlp_model.eval()
            
            return mlp_model
        else:
            # Nếu là model object trực tiếp
            state_dict.eval()
            return state_dict
    except Exception as e:
        st.error(f"Lỗi khi load mô hình MLP: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None

@st.cache_resource
def load_mlp_scaler(scaler_path='standard_scaler.pkl'):
    """Load StandardScaler cho MLP"""
    try:
        scaler = joblib.load(scaler_path)
        return scaler
    except Exception as e:
        st.error(f"Lỗi khi load scaler: {str(e)}")
        return None

def predict_future_lstm(model, historical_data, forecast_steps=30):
    """Dự đoán tương lai bằng LSTM"""
    if model is None:
        return None
    
    try:
        model.eval()
        with torch.no_grad():
            # Xử lý dữ liệu đầu vào
            if isinstance(historical_data, (list, np.ndarray)):
                data = np.array(historical_data, dtype=float)
            else:
                data = np.array(historical_data, dtype=float)
            
            # Đảm bảo data là numeric
            if data.dtype == object:
                # Nếu có string, cố gắng chuyển đổi
                data = pd.DataFrame(data).apply(pd.to_numeric, errors='coerce').fillna(0).values
            
            # Kiểm tra shape của data
            if data.ndim == 1:
                # Nếu là 1D, reshape thành 2D với 1 feature
                data = data.reshape(-1, 1)
            
            # Đảm bảo có đủ số features
            input_size = model.input_size if hasattr(model, 'input_size') else data.shape[1] if data.ndim > 1 else 1
            
            # Nếu data có ít features hơn yêu cầu, pad với 0 hoặc lặp lại
            if data.shape[1] < input_size:
                padding = np.zeros((data.shape[0], input_size - data.shape[1]))
                data = np.hstack([data, padding])
            elif data.shape[1] > input_size:
                data = data[:, :input_size]
            
            # Sử dụng scaler từ model nếu có
            # Lưu mean và scale để sử dụng cho denormalize sau này
            if hasattr(model, 'scaler_mean') and model.scaler_mean is not None:
                mean = model.scaler_mean.copy() if hasattr(model.scaler_mean, 'copy') else np.array(model.scaler_mean)
                scale = model.scaler_scale.copy() if (hasattr(model, 'scaler_scale') and model.scaler_scale is not None and hasattr(model.scaler_scale, 'copy')) else (np.array(model.scaler_scale) if hasattr(model, 'scaler_scale') and model.scaler_scale is not None else np.ones(input_size))
                # Đảm bảo mean và scale có đúng shape
                if mean.ndim == 0:
                    mean = np.full(input_size, mean)
                if scale.ndim == 0:
                    scale = np.full(input_size, scale)
                if len(mean) < input_size:
                    mean = np.pad(mean, (0, input_size - len(mean)), mode='edge')
                if len(scale) < input_size:
                    scale = np.pad(scale, (0, input_size - len(scale)), mode='edge')
                # Đảm bảo scale không có giá trị 0 hoặc quá nhỏ
                scale = np.maximum(scale, 1e-8)
                normalized_data = (data - mean[:input_size]) / scale[:input_size]
            else:
                # Chuẩn hóa từng feature
                mean = np.mean(data, axis=0)
                scale = np.std(data, axis=0) + 1e-8
                normalized_data = (data - mean) / scale
            
            # Lấy LAG từ config hoặc mặc định 64
            lag = model.config.get('LAG', 64) if hasattr(model, 'config') and model.config else 64
            lag = min(lag, len(normalized_data))
            
            # Chuyển đổi sang tensor [batch, seq_len, features]
            input_seq = torch.FloatTensor(normalized_data[-lag:].reshape(1, lag, input_size))
            
            # Lấy target_indices nếu có (các features được dự đoán, không bao gồm month_sin, month_cos)
            if hasattr(model, 'target_cols') and model.target_cols and hasattr(model, 'feature_cols') and model.feature_cols:
                target_indices = [model.feature_cols.index(c) for c in model.target_cols if c in model.feature_cols]
            else:
                # Mặc định: dự đoán 19 features đầu tiên (không bao gồm month_sin, month_cos ở cuối)
                target_indices = list(range(min(19, input_size)))
            
            predictions = []
            current_input = input_seq
            current_date = pd.Timestamp.now() if 'Dates_parsed' not in locals() else None
            
            for step in range(forecast_steps):
                pred = model(current_input)  # [batch, ahead, n_targets] = [1, 1, 19]
                pred_np = pred.cpu().numpy()[0, 0, :]  # [19] - đã normalized
                
                # Tạo mảng đầy đủ 21 features để denormalize (theo cách của notebook)
                # Trong notebook: tạo temp array (N, 21) với giá trị 0, sau đó đưa 19 giá trị vào target_indices
                # Bước 1: Tạo mảng temp với tất cả giá trị = 0 (giống notebook Cell 24)
                temp_pred = np.zeros(input_size, dtype=np.float32)
                
                # Bước 2: Đưa 19 giá trị dự đoán (đã normalized) vào đúng vị trí target_indices
                for i, target_idx in enumerate(target_indices):
                    if target_idx < input_size:
                        temp_pred[target_idx] = pred_np[i]
                
                # Bước 3: Denormalize toàn bộ mảng 21 features (giống notebook: scaler.inverse_transform)
                # StandardScaler.inverse_transform: x = scaled * scale + mean
                # Sử dụng mean và scale đã được tính ở bước normalization (ở trên)
                if hasattr(model, 'scaler_mean') and model.scaler_mean is not None and len(model.scaler_mean) == input_size:
                    # Đảm bảo scaler_scale có đúng shape và không có giá trị 0
                    if hasattr(model, 'scaler_scale') and model.scaler_scale is not None and len(model.scaler_scale) == input_size:
                        # Sử dụng scaler từ model
                        denorm_scale = np.maximum(np.array(model.scaler_scale), 1e-8)  # Đảm bảo không có giá trị 0
                        denorm_mean = np.array(model.scaler_mean)
                        pred_full_denorm = temp_pred * denorm_scale + denorm_mean
                    else:
                        # Nếu scaler_scale không khớp, sử dụng fallback từ normalization
                        pred_full_denorm = temp_pred * scale + mean
                else:
                    # Fallback: sử dụng mean và scale từ data hiện tại (đã tính ở normalization)
                    pred_full_denorm = temp_pred * scale + mean
                
                # Bước 4: Lấy lại 19 cột kết quả đã được chuyển về đơn vị gốc (giống notebook)
                pred_denorm = pred_full_denorm[target_indices] if len(target_indices) > 0 else pred_full_denorm[:min(19, input_size)]
                
                # Bước 5: Đảm bảo tất cả giá trị >= 0 (các chỉ số hóa học không thể âm)
                # Clip sau khi extract để đảm bảo kết quả cuối cùng không âm
                pred_denorm = np.maximum(pred_denorm, 0)
                
                predictions.append(pred_denorm)
                
                # Tạo input cho bước tiếp theo
                # Cập nhật month_sin và month_cos cho bước tiếp theo
                if input_size >= 21:
                    # Tính month cho bước tiếp theo
                    if current_date is None:
                        current_date = pd.Timestamp.now()
                    else:
                        current_date = current_date + pd.Timedelta(days=1)
                    
                    next_month_sin = np.sin(2 * np.pi * current_date.month / 12)
                    next_month_cos = np.cos(2 * np.pi * current_date.month / 12)
                    
                    # Normalize month encoding
                    if hasattr(model, 'scaler_mean') and model.scaler_mean is not None and len(model.scaler_mean) >= 21:
                        month_sin_idx = input_size - 2
                        month_cos_idx = input_size - 1
                        next_month_sin_norm = (next_month_sin - model.scaler_mean[month_sin_idx]) / (model.scaler_scale[month_sin_idx] + 1e-8)
                        next_month_cos_norm = (next_month_cos - model.scaler_mean[month_cos_idx]) / (model.scaler_scale[month_cos_idx] + 1e-8)
                    else:
                        next_month_sin_norm = next_month_sin
                        next_month_cos_norm = next_month_cos
                
                # Tạo features mới cho bước tiếp theo (đã normalized)
                last_features = current_input[:, -1:, :].clone()
                
                # Cập nhật các target features với prediction (pred_np đã là normalized từ model)
                for i, target_idx in enumerate(target_indices):
                    if target_idx < input_size:
                        # Chuyển đổi numpy value sang float để gán vào tensor
                        last_features[:, 0, target_idx] = float(pred_np[i])
                
                # Các features không được dự đoán (month_sin, month_cos) giữ nguyên từ input
                
                # Cập nhật month encoding
                if input_size >= 21:
                    # Chuyển đổi numpy values sang float để gán vào tensor
                    last_features[:, 0, input_size - 2] = float(next_month_sin_norm)
                    last_features[:, 0, input_size - 1] = float(next_month_cos_norm)
                
                new_input = torch.cat([current_input[:, 1:, :], last_features], dim=1)
                current_input = new_input
            
            # Trả về predictions dưới dạng array [forecast_steps, n_targets]
            return np.array(predictions)
    except Exception as e:
        st.error(f"Lỗi khi dự đoán LSTM: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None

def predict_aquaculture_capability(model, features, scaler=None):
    """Dự đoán khả năng nuôi trồng bằng MLP"""
    if model is None:
        return None, None

    try:
        model.eval()
        with torch.no_grad():
            # Chuyển đổi features sang numpy array
            if isinstance(features, list):
                features_array = np.array(features, dtype=np.float32)
            else:
                features_array = np.array(features, dtype=np.float32)

            # Đảm bảo đúng kích thước (model cần 19 features)
            input_size = 19
            if len(features_array) < input_size:
                features_array = np.pad(features_array, (0, input_size - len(features_array)), mode='constant', constant_values=0)
            elif len(features_array) > input_size:
                features_array = features_array[:input_size]

            # Chuẩn hóa dữ liệu bằng scaler (giống như khi training)
            if scaler is not None:
                features_scaled = scaler.transform(features_array.reshape(1, -1))
            else:
                features_scaled = features_array.reshape(1, -1)

            features_tensor = torch.FloatTensor(features_scaled)

            # Dự đoán
            prediction = model(features_tensor)

            # Model có 3 classes, sử dụng softmax
            probabilities = torch.softmax(prediction, dim=1)
            max_prob, predicted_class = probabilities.max(1)

            # Trả về class được dự đoán và xác suất
            return predicted_class.item(), max_prob.item()
    except Exception as e:
        st.error(f"Lỗi khi dự đoán MLP: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None, None

# Sidebar - Cấu hình
st.sidebar.title("⚙️ Cấu hình")
st.sidebar.markdown("---")

# Load models
lstm_model = load_lstm_model()
mlp_model = load_mlp_model()
mlp_scaler = load_mlp_scaler()

if lstm_model is not None:
    st.sidebar.success("✅ Đã load mô hình LSTM")
    if hasattr(lstm_model, 'config'):
        st.sidebar.info(f"📊 Hidden size: {lstm_model.config.get('HIDDEN_SIZE', 'N/A')}")
        st.sidebar.info(f"📊 Input size: {lstm_model.input_size}")
else:
    st.sidebar.error("❌ Không thể load mô hình LSTM")

if mlp_model is not None:
    st.sidebar.success("✅ Đã load mô hình MLP")
    st.sidebar.info(f"📊 Input: 19 features, Output: 3 classes")
else:
    st.sidebar.error("❌ Không thể load mô hình MLP")

# Main content
st.markdown('<h1 class="main-header">🐟 Hệ thống Dự đoán Nuôi trồng Thủy sản</h1>', unsafe_allow_html=True)
st.markdown("---")

# Tabs
tab1, tab2, tab3 = st.tabs(["📊 Dự đoán Tương lai (LSTM)", "🌊 Khả năng Nuôi trồng (MLP)", "📈 Tổng hợp & Phân tích"])

# Tab 1: Dự đoán tương lai với LSTM
with tab1:
    st.header("Dự đoán Dữ liệu Tương lai")
    st.markdown("Nhập dữ liệu lịch sử để dự đoán các giá trị trong tương lai")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Nhập dữ liệu lịch sử")
        input_method = st.radio(
            "Chọn phương thức nhập:",
            ["Nhập thủ công", "Upload file CSV", "Nhập nhanh (mẫu)"],
            horizontal=True
        )
        
        historical_data = None
        
        if input_method == "Nhập thủ công":
            data_input = st.text_area(
                "Nhập các giá trị (mỗi giá trị một dòng hoặc cách nhau bởi dấu phẩy):",
                height=150,
                value="10.5, 11.2, 10.8, 11.5, 12.0, 11.8, 12.5, 13.0, 12.8, 13.5"
            )
            if data_input:
                try:
                    # Xử lý input
                    data_list = []
                    for line in data_input.split('\n'):
                        for val in line.split(','):
                            val = val.strip()
                            if val:
                                data_list.append(float(val))
                    historical_data = np.array(data_list)
                    st.success(f"✅ Đã nhập {len(historical_data)} giá trị")
                except:
                    st.error("❌ Dữ liệu không hợp lệ. Vui lòng nhập số.")
        
        elif input_method == "Upload file CSV":
            uploaded_file = st.file_uploader("Chọn file CSV", type=['csv'])
            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                    st.dataframe(df.head())
                    
                    # Xử lý CSV theo cấu trúc mới: 19 features + month_sin + month_cos = 21 features
                    if lstm_model is not None:
                        # Danh sách 19 features cần thiết (theo notebook)
                        required_features = [
                            'Unionised Ammonia (mg/L)', 'Temperature (°C)', 'Suspended Solids (mg/L)',
                            'Secchi Disc Depth (M)', 'Salinity (psu)', 'pH',
                            'Orthophosphate Phosphorus (mg/L)', 'Faecal Coliforms (cfu/100mL)',
                            'Dissolved Oxygen (mg/L)', '5-day Biochemical Oxygen Demand (mg/L)',
                            'Zinc (mg/kg)', 'Total Cyanide (mg/kg)', 'Mercury (mg/kg)',
                            'Lead (mg/kg)', 'Copper (mg/kg)', 'Chromium (mg/kg)',
                            'Chemical Oxygen Demand (mg/kg)', 'Cadmium (mg/kg)', 'Arsenic (mg/kg)'
                        ]
                                                
                        # Tìm các cột tương ứng trong CSV
                        available_cols = []
                        for col_name in required_features:
                            if col_name in df.columns:
                                available_cols.append(col_name)
                            else:
                                # Tìm theo từ khóa
                                matching = [c for c in df.columns if col_name.lower() in c.lower() or c.lower() in col_name.lower()]
                                if matching:
                                    available_cols.append(matching[0])
                                else:
                                    available_cols.append(None)
                        
                        # Xử lý Dates để tạo month_sin và month_cos
                        date_col = None
                        if 'Dates' in df.columns:
                            date_col = 'Dates'
                        elif 'Date' in df.columns:
                            date_col = 'Date'
                        
                        if date_col:
                            try:
                                df['Dates_parsed'] = pd.to_datetime(df[date_col], errors='coerce')
                                df['month_sin'] = np.sin(2 * np.pi * df['Dates_parsed'].dt.month / 12)
                                df['month_cos'] = np.cos(2 * np.pi * df['Dates_parsed'].dt.month / 12)
                                df['month_sin'] = df['month_sin'].fillna(0)
                                df['month_cos'] = df['month_cos'].fillna(0)
                            except:
                                st.warning("⚠️ Không thể parse cột Dates, sử dụng giá trị mặc định cho month encoding")
                                df['month_sin'] = 0
                                df['month_cos'] = 0
                        else:
                            st.warning("⚠️ Không tìm thấy cột Dates, sử dụng giá trị mặc định cho month encoding")
                            df['month_sin'] = 0
                            df['month_cos'] = 0
                        
                        # Kiểm tra xem có đủ cột không
                        missing_cols = [required_features[i] for i, col in enumerate(available_cols) if col is None]
                        if len(missing_cols) == 0:
                            # Lấy dữ liệu từ các cột
                            data_list = []
                            for col in available_cols:
                                if col in df.columns:
                                    col_data = pd.to_numeric(df[col], errors='coerce').fillna(0).values
                                    data_list.append(col_data)
                            
                            # Thêm month_sin và month_cos
                            data_list.append(df['month_sin'].values)
                            data_list.append(df['month_cos'].values)
                            
                            if data_list:
                                # Chuyển thành array 2D: [samples, features] - 21 features
                                historical_data = np.array(data_list).T
                                st.success(f"✅ Đã load {len(historical_data)} mẫu với 21 features (19 biến + month encoding)")
                            else:
                                st.error("❌ Không thể trích xuất dữ liệu từ các cột")
                                historical_data = None
                        else:
                            st.warning(f"⚠️ Thiếu các cột: {missing_cols[:5]}... (tổng {len(missing_cols)} cột)")
                            st.info("💡 Đang thử load với các cột có sẵn...")
                            # Vẫn cố gắng load với các cột có sẵn
                            data_list = []
                            for col in available_cols:
                                if col is not None and col in df.columns:
                                    col_data = pd.to_numeric(df[col], errors='coerce').fillna(0).values
                                    data_list.append(col_data)
                                else:
                                    # Padding với 0 cho các cột thiếu
                                    data_list.append(np.zeros(len(df)))
                            
                            # Thêm month_sin và month_cos
                            data_list.append(df['month_sin'].values)
                            data_list.append(df['month_cos'].values)
                            
                            historical_data = np.array(data_list).T
                            st.warning(f"⚠️ Đã load với padding cho {len(missing_cols)} cột thiếu")
                    else:
                        # Fallback: cho phép chọn cột thủ công
                        column_select = st.selectbox("Chọn cột dữ liệu:", df.columns)
                        col_data = pd.to_numeric(df[column_select], errors='coerce').fillna(0).values
                        historical_data = col_data.reshape(-1, 1)  # Reshape thành 2D
                        st.success(f"✅ Đã load {len(historical_data)} giá trị từ cột '{column_select}'")
                        st.warning("⚠️ Chỉ có 1 feature. Model cần 10 features. Kết quả có thể không chính xác.")
                        
                except Exception as e:
                    st.error(f"❌ Lỗi khi đọc file: {str(e)}")
                    import traceback
                    st.error(traceback.format_exc())
        
        else:  # Nhập nhanh
            sample_size = st.slider("Số lượng điểm dữ liệu mẫu:", 20, 100, 50)
            np.random.seed(42)
            historical_data = np.random.randn(sample_size).cumsum() + 10
            st.success(f"✅ Đã tạo {len(historical_data)} giá trị mẫu")
            st.line_chart(pd.DataFrame(historical_data, columns=['Giá trị']))
    
    with col2:
        st.subheader("Tham số dự đoán")
        forecast_steps = st.number_input(
            "Số bước dự đoán:",
            min_value=1,
            max_value=100,
            value=30,
            step=1
        )
        
        # Khởi tạo session state
        if 'lstm_predictions' not in st.session_state:
            st.session_state.lstm_predictions = None
        if 'lstm_feature_names' not in st.session_state:
            st.session_state.lstm_feature_names = []
        if 'lstm_historical_data' not in st.session_state:
            st.session_state.lstm_historical_data = None
        if 'lstm_future_dates' not in st.session_state:
            st.session_state.lstm_future_dates = None
        
        if st.button("Dự đoán", type="primary", use_container_width=True):
            if historical_data is not None and len(historical_data) > 0:
                if lstm_model is not None:
                    with st.spinner("Đang dự đoán..."):
                        predictions = predict_future_lstm(lstm_model, historical_data, forecast_steps)
                        
                        if predictions is not None:
                            st.success("✅ Dự đoán thành công!")
                            
                            # predictions có shape [forecast_steps, n_targets] = [forecast_steps, 19]
                            if predictions.ndim == 1:
                                predictions = predictions.reshape(-1, 1)
                            
                            n_targets = predictions.shape[1] if predictions.ndim > 1 else 1
                            
                            # Tạo dataframe với tất cả các features
                            future_dates = pd.date_range(
                                start=pd.Timestamp.now(),
                                periods=forecast_steps,
                                freq='D'
                            )
                            
                            # Tên các features (lấy từ target_cols hoặc feature_cols)
                            if hasattr(lstm_model, 'target_cols') and lstm_model.target_cols:
                                feature_names = lstm_model.target_cols[:n_targets]
                            elif hasattr(lstm_model, 'feature_cols') and lstm_model.feature_cols:
                                # Lọc bỏ month_sin, month_cos
                                feature_names = [c for c in lstm_model.feature_cols if c not in ['month_sin', 'month_cos']][:n_targets]
                            else:
                                # Tên mặc định theo thứ tự trong notebook
                                default_names = [
                                    'Unionised Ammonia (mg/L)', 'Temperature (°C)', 'Suspended Solids (mg/L)',
                                    'Secchi Disc Depth (M)', 'Salinity (psu)', 'pH',
                                    'Orthophosphate Phosphorus (mg/L)', 'Faecal Coliforms (cfu/100mL)',
                                    'Dissolved Oxygen (mg/L)', '5-day Biochemical Oxygen Demand (mg/L)',
                                    'Zinc (mg/kg)', 'Total Cyanide (mg/kg)', 'Mercury (mg/kg)',
                                    'Lead (mg/kg)', 'Copper (mg/kg)', 'Chromium (mg/kg)',
                                    'Chemical Oxygen Demand (mg/kg)', 'Cadmium (mg/kg)', 'Arsenic (mg/kg)'
                                ]
                                feature_names = default_names[:n_targets]
                            
                            # Lưu vào session state
                            st.session_state.lstm_predictions = predictions
                            st.session_state.lstm_feature_names = feature_names
                            st.session_state.lstm_historical_data = historical_data
                            st.session_state.lstm_future_dates = future_dates
                            st.session_state.lstm_n_targets = n_targets
                            
                            # Tạo dataframe
                            df_predictions = pd.DataFrame(predictions, columns=feature_names)
                            df_predictions.insert(0, 'Ngày', future_dates)
                            
                            # Thêm cột đánh giá khả năng nuôi trồng cho mỗi dự đoán
                            if mlp_model is not None:
                                st.info("🔄 Đang đánh giá khả năng nuôi trồng cho từng dự đoán...")
                                
                                aquaculture_assessments = []
                                aquaculture_classes = []
                                aquaculture_probs = []
                                
                                # LSTM và MLP dùng cùng 19 features theo cùng thứ tự
                                # nên có thể truyền trực tiếp predictions sang MLP
                                num_predictions = predictions.shape[0] if predictions.ndim > 1 else len(predictions)
                                for pred_idx in range(num_predictions):
                                    # Lấy 19 giá trị dự đoán từ LSTM (đã đúng thứ tự cho MLP)
                                    mlp_features = np.maximum(predictions[pred_idx, :19], 0)

                                    # Dự đoán khả năng nuôi trồng
                                    predicted_class, probability = predict_aquaculture_capability(mlp_model, mlp_features, mlp_scaler)
                                    
                                    if predicted_class is not None:
                                        class_names = ["Kém", "Trung bình", "Tốt"]
                                        aquaculture_classes.append(class_names[predicted_class])
                                        aquaculture_probs.append(probability * 100)
                                        
                                        if predicted_class == 2:
                                            aquaculture_assessments.append("🟢 Tốt")
                                        elif predicted_class == 1:
                                            aquaculture_assessments.append("🟡 Trung bình")
                                        else:
                                            aquaculture_assessments.append("🔴 Kém")
                                    else:
                                        aquaculture_assessments.append("❓ Không xác định")
                                        aquaculture_classes.append("N/A")
                                        aquaculture_probs.append(0.0)
                                
                                # Thêm cột đánh giá vào dataframe
                                df_predictions['Khả năng Nuôi trồng'] = aquaculture_assessments
                                df_predictions['Mức độ'] = aquaculture_classes
                                # Độ tin cậy: Xác suất từ mô hình MLP về việc phân loại khả năng nuôi trồng
                                # Giá trị càng cao (gần 100%) nghĩa là mô hình càng chắc chắn về kết quả
                                df_predictions['Độ tin cậy (%)'] = aquaculture_probs
                            
                            # Lưu kết quả vào session state
                            st.session_state.lstm_df_predictions = df_predictions
                        else:
                            st.error("❌ Không thể thực hiện dự đoán")
                else:
                    st.error("❌ Mô hình LSTM chưa được load")
            else:
                st.warning("⚠️ Vui lòng nhập dữ liệu lịch sử")

    # === Hiển thị kết quả dự đoán (bên ngoài button để không bị mất khi chuyển chỉ số) ===
    if st.session_state.get('lstm_df_predictions') is not None:
        df_display = st.session_state.lstm_df_predictions
        predictions = st.session_state.lstm_predictions
        feature_names = st.session_state.lstm_feature_names
        future_dates = st.session_state.lstm_future_dates
        n_targets = st.session_state.lstm_n_targets
        hist_data = st.session_state.lstm_historical_data

        # Hiển thị bảng kết quả
        st.dataframe(df_display, use_container_width=True)

        # Thống kê về khả năng nuôi trồng
        if 'Khả năng Nuôi trồng' in df_display.columns:
            st.subheader("📊 Thống kê Khả năng Nuôi trồng")
            col_stat1, col_stat2, col_stat3 = st.columns(3)
            with col_stat1:
                good_count = (df_display['Mức độ'] == 'Tốt').sum()
                st.metric("🟢 Tốt", f"{good_count}/{len(df_display)}")
            with col_stat2:
                medium_count = (df_display['Mức độ'] == 'Trung bình').sum()
                st.metric("🟡 Trung bình", f"{medium_count}/{len(df_display)}")
            with col_stat3:
                poor_count = (df_display['Mức độ'] == 'Kém').sum()
                st.metric("🔴 Kém", f"{poor_count}/{len(df_display)}")

            # Biểu đồ khả năng nuôi trồng theo thời gian
            st.subheader("📈 Khả năng Nuôi trồng theo thời gian")

            # Chuyển mức độ sang giá trị số để vẽ biểu đồ
            level_map = {'Kém': 0, 'Trung bình': 1, 'Tốt': 2}
            level_values = df_display['Mức độ'].map(level_map).values
            confidence_values = df_display['Độ tin cậy (%)'].values

            fig_aqua = make_subplots(
                rows=2, cols=1,
                shared_xaxes=True,
                vertical_spacing=0.08,
                subplot_titles=('Mức độ nuôi trồng', 'Độ tin cậy (%)'),
                row_heights=[0.5, 0.5]
            )

            # Tô màu nền theo mức độ
            colors = []
            for level in df_display['Mức độ'].values:
                if level == 'Tốt':
                    colors.append('#2ca02c')
                elif level == 'Trung bình':
                    colors.append('#ff7f0e')
                else:
                    colors.append('#d62728')

            # Biểu đồ cột mức độ nuôi trồng
            fig_aqua.add_trace(
                go.Bar(
                    x=future_dates,
                    y=level_values,
                    marker_color=colors,
                    name='Mức độ',
                    hovertext=[f"{m} ({c:.1f}%)" for m, c in zip(df_display['Mức độ'].values, confidence_values)],
                    hoverinfo='text+x'
                ),
                row=1, col=1
            )

            # Biểu đồ đường độ tin cậy
            fig_aqua.add_trace(
                go.Scatter(
                    x=future_dates,
                    y=confidence_values,
                    mode='lines+markers',
                    name='Độ tin cậy',
                    line=dict(color='#1f77b4', width=2),
                    marker=dict(size=4)
                ),
                row=2, col=1
            )

            fig_aqua.update_yaxes(
                tickvals=[0, 1, 2],
                ticktext=['Kém', 'Trung bình', 'Tốt'],
                range=[-0.5, 2.5],
                row=1, col=1
            )
            fig_aqua.update_yaxes(
                title_text='%',
                range=[0, 105],
                row=2, col=1
            )

            fig_aqua.update_layout(
                height=500,
                showlegend=False
            )

            st.plotly_chart(fig_aqua, use_container_width=True)

        # Cho phép chọn chỉ số để vẽ biểu đồ
        if n_targets > 1:
            selected_feature = st.selectbox(
                "Chọn chỉ số để hiển thị biểu đồ:",
                feature_names,
                index=0,
                key="lstm_feature_select"
            )
            feature_idx = feature_names.index(selected_feature)
            pred_values = predictions[:, feature_idx]
        else:
            pred_values = predictions.flatten()
            feature_idx = 0
            selected_feature = feature_names[0] if feature_names else "Giá trị dự đoán"

        # Biểu đồ
        fig = make_subplots(
            rows=1, cols=1,
            subplot_titles=(f'Dự đoán Tương lai - {selected_feature}',)
        )

        # Dữ liệu lịch sử
        hist_dates = pd.date_range(
            end=pd.Timestamp.now(),
            periods=len(hist_data),
            freq='D'
        )

        if hist_data.ndim == 2 and hist_data.shape[1] > feature_idx:
            hist_values = hist_data[:, feature_idx]
        elif hist_data.ndim == 1:
            hist_values = hist_data
        else:
            hist_values = hist_data[:, 0] if hist_data.ndim == 2 else hist_data

        fig.add_trace(
            go.Scatter(
                x=hist_dates,
                y=hist_values,
                mode='lines',
                name='Dữ liệu lịch sử',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(
                x=future_dates,
                y=pred_values,
                mode='lines',
                name='Dự đoán',
                line=dict(color='red', width=2, dash='dash')
            ),
            row=1, col=1
        )

        fig.update_layout(
            height=500,
            title_text=f"Biểu đồ Dự đoán - {selected_feature}",
            showlegend=True
        )

        st.plotly_chart(fig, use_container_width=True)

        # Thống kê cho chỉ số được chọn
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            st.metric("Giá trị trung bình", f"{np.mean(pred_values):.2f}")
        with col_s2:
            st.metric("Giá trị tối đa", f"{np.max(pred_values):.2f}")
        with col_s3:
            st.metric("Giá trị tối thiểu", f"{np.min(pred_values):.2f}")

        # Thống kê tổng hợp tất cả features
        if n_targets > 1:
            st.subheader("📈 Thống kê tổng hợp tất cả chỉ số")
            summary_stats = pd.DataFrame({
                'Chỉ số': feature_names,
                'Trung bình': [np.mean(predictions[:, i]) for i in range(n_targets)],
                'Lớn nhất': [np.max(predictions[:, i]) for i in range(n_targets)],
                'Nhỏ nhất': [np.min(predictions[:, i]) for i in range(n_targets)]
            })
            st.dataframe(summary_stats, use_container_width=True)

# Tab 2: Khả năng nuôi trồng với MLP
# Thứ tự 19 features đúng theo dữ liệu training MLP:
# 0: Unionised Ammonia, 1: Temperature, 2: Suspended Solids, 3: Secchi Disc Depth,
# 4: Salinity, 5: pH, 6: Orthophosphate Phosphorus, 7: Faecal Coliforms,
# 8: Dissolved Oxygen, 9: BOD, 10: Zinc, 11: Total Cyanide,
# 12: Mercury, 13: Lead, 14: Copper, 15: Chromium,
# 16: Chemical Oxygen Demand, 17: Cadmium, 18: Arsenic
with tab2:
    st.header("Đánh giá Khả năng Nuôi trồng")
    st.markdown("Nhập 19 chỉ số chất lượng nước để đánh giá khả năng nuôi trồng thủy sản")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Chỉ số chất lượng nước")
        ammonia = st.number_input("Unionised Ammonia (mg/L):", min_value=0.0, max_value=1.0, value=0.004, step=0.001, format="%.4f", key="mlp_ammonia")
        temperature = st.number_input("Temperature (°C):", min_value=0.0, max_value=50.0, value=23.4, step=0.1, key="mlp_temp")
        suspended_solids = st.number_input("Suspended Solids (mg/L):", min_value=0.0, max_value=200.0, value=5.8, step=0.1, key="mlp_ss")
        secchi_depth = st.number_input("Secchi Disc Depth (M):", min_value=0.0, max_value=20.0, value=2.7, step=0.1, key="mlp_secchi")
        salinity = st.number_input("Salinity (psu):", min_value=0.0, max_value=50.0, value=31.0, step=0.1, key="mlp_salinity")
        ph = st.number_input("pH:", min_value=0.0, max_value=14.0, value=8.0, step=0.1, key="mlp_ph")
        orthophosphate = st.number_input("Orthophosphate Phosphorus (mg/L):", min_value=0.0, max_value=1.0, value=0.022, step=0.001, format="%.4f", key="mlp_phosphate")
        faecal_coliforms = st.number_input("Faecal Coliforms (cfu/100mL):", min_value=0.0, max_value=100000.0, value=100.0, step=10.0, key="mlp_coliform")
        dissolved_oxygen = st.number_input("Dissolved Oxygen (mg/L):", min_value=0.0, max_value=20.0, value=6.1, step=0.1, key="mlp_do")
        bod = st.number_input("5-day Biochemical Oxygen Demand (mg/L):", min_value=0.0, max_value=50.0, value=0.9, step=0.1, key="mlp_bod")

    with col2:
        st.subheader("Chỉ số trầm tích & kim loại")
        zinc = st.number_input("Zinc (mg/kg):", min_value=0.0, max_value=1000.0, value=128.0, step=1.0, key="mlp_zinc")
        total_cyanide = st.number_input("Total Cyanide (mg/kg):", min_value=0.0, max_value=1.0, value=0.09, step=0.01, key="mlp_cyanide")
        mercury = st.number_input("Mercury (mg/kg):", min_value=0.0, max_value=5.0, value=0.19, step=0.01, key="mlp_mercury")
        lead = st.number_input("Lead (mg/kg):", min_value=0.0, max_value=200.0, value=48.0, step=1.0, key="mlp_lead")
        copper = st.number_input("Copper (mg/kg):", min_value=0.0, max_value=500.0, value=60.0, step=1.0, key="mlp_copper")
        chromium = st.number_input("Chromium (mg/kg):", min_value=0.0, max_value=200.0, value=35.0, step=1.0, key="mlp_chromium")
        cod = st.number_input("Chemical Oxygen Demand (mg/kg):", min_value=0.0, max_value=100000.0, value=15760.0, step=100.0, key="mlp_cod")
        cadmium = st.number_input("Cadmium (mg/kg):", min_value=0.0, max_value=10.0, value=0.50, step=0.01, key="mlp_cadmium")
        arsenic = st.number_input("Arsenic (mg/kg):", min_value=0.0, max_value=50.0, value=8.2, step=0.1, key="mlp_arsenic")

    st.markdown("---")

    if st.button("Đánh giá Khả năng Nuôi trồng", type="primary", use_container_width=True):
        if mlp_model is not None:
            with st.spinner("Đang đánh giá..."):
                # Tạo feature vector đúng thứ tự training (19 features)
                features = [
                    ammonia, temperature, suspended_solids, secchi_depth,
                    salinity, ph, orthophosphate, faecal_coliforms,
                    dissolved_oxygen, bod, zinc, total_cyanide,
                    mercury, lead, copper, chromium,
                    cod, cadmium, arsenic
                ]

                # Dự đoán (truyền scaler để chuẩn hóa)
                predicted_class, probability = predict_aquaculture_capability(mlp_model, features, mlp_scaler)

                if predicted_class is not None:
                    # Lưu kết quả vào session state
                    st.session_state.mlp_result = {
                        'predicted_class': predicted_class,
                        'probability': probability,
                        'features': features
                    }
                else:
                    st.error("Không thể thực hiện đánh giá")
        else:
            st.error("Mô hình MLP chưa được load")

    # Hiển thị kết quả (bên ngoài button để không bị mất)
    if st.session_state.get('mlp_result') is not None:
        result = st.session_state.mlp_result
        predicted_class = result['predicted_class']
        probability = result['probability']
        features = result['features']

        class_names = ["Kém", "Trung bình", "Tốt"]
        class_icons = ["🔴", "🟡", "🟢"]
        class_descriptions = [
            "Mẫu nước không phù hợp, cần xử lý trước khi nuôi trồng",
            "Mẫu nước có thể nuôi trồng nhưng cần theo dõi",
            "Mẫu nước phù hợp cho nuôi trồng thủy sản"
        ]

        st.markdown(f"### {class_icons[predicted_class]} {class_names[predicted_class]}")
        st.markdown(f"**{class_descriptions[predicted_class]}**")

        col_score1, col_score2 = st.columns(2)
        with col_score1:
            st.metric("Mức độ", class_names[predicted_class])
        with col_score2:
            st.metric("Độ tin cậy", f"{probability*100:.2f}%",
                     help="Xác suất từ mô hình MLP về độ chắc chắn của kết quả phân loại.")

        st.progress(probability)

        # Biểu đồ radar cho các chỉ số chính
        fig = go.Figure()

        radar_labels = ['Nhiệt độ', 'pH', 'DO', 'Ammonia', 'Salinity',
                       'Secchi', 'BOD', 'SS', 'Phosphate', 'Coliform']
        # Chuẩn hóa về thang 0-100 dựa trên khoảng giá trị thực tế
        radar_values = [
            min(features[1] / 35, 1.0) * 100,      # Temperature
            min(features[5] / 14, 1.0) * 100,       # pH
            min(features[8] / 10, 1.0) * 100,       # DO
            max(0, (1 - features[0] / 0.05)) * 100,  # Ammonia (thấp = tốt)
            min(features[4] / 40, 1.0) * 100,       # Salinity
            min(features[3] / 5, 1.0) * 100,        # Secchi
            max(0, (1 - features[9] / 5)) * 100,     # BOD (thấp = tốt)
            max(0, (1 - features[2] / 30)) * 100,    # SS (thấp = tốt)
            max(0, (1 - features[6] / 0.1)) * 100,   # Phosphate (thấp = tốt)
            max(0, (1 - min(features[7], 5000) / 5000)) * 100  # Coliform (thấp = tốt)
        ]

        fig.add_trace(go.Scatterpolar(
            r=radar_values,
            theta=radar_labels,
            fill='toself',
            name='Chỉ số mẫu nước'
        ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=True,
            title="Biểu đồ Radar - Chỉ số Mẫu nước"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Khuyến nghị
        st.subheader("Khuyến nghị")
        if predicted_class == 0:
            st.warning("""
            - Kiểm tra và điều chỉnh các thông số nước
            - Xử lý nước trước khi sử dụng
            - Tham khảo ý kiến chuyên gia
            - Cải thiện chất lượng nước trước khi nuôi trồng
            """)
        elif predicted_class == 1:
            st.info("""
            - Theo dõi thường xuyên các chỉ số
            - Điều chỉnh nhẹ các thông số nếu cần
            - Duy trì chất lượng nước ổn định
            - Kiểm tra định kỳ để đảm bảo an toàn
            """)
        else:
            st.success("""
            - Mẫu nước phù hợp cho nuôi trồng
            - Duy trì các chỉ số hiện tại
            - Theo dõi định kỳ để đảm bảo chất lượng
            - Có thể bắt đầu nuôi trồng với mẫu nước này
            """)

# Tab 3: Tổng hợp
with tab3:
    st.header("Tổng hợp & Phân tích")
    st.markdown("Kết hợp dự đoán tương lai và đánh giá khả năng nuôi trồng")
    
    st.subheader("Lịch sử dự đoán")
    
    # Lưu trữ session state
    if 'predictions_history' not in st.session_state:
        st.session_state.predictions_history = []
    if 'capability_history' not in st.session_state:
        st.session_state.capability_history = []
    
    # Hiển thị lịch sử
    if st.session_state.predictions_history:
        st.write("**Lịch sử dự đoán tương lai:**")
        for i, pred in enumerate(st.session_state.predictions_history):
            with st.expander(f"Dự đoán #{i+1} - {pred['timestamp']}"):
                st.write(f"Số bước dự đoán: {pred['steps']}")
                st.write(f"Giá trị trung bình: {pred['mean']:.2f}")
    
    if st.session_state.capability_history:
        st.write("**Lịch sử đánh giá khả năng nuôi trồng:**")
        for i, cap in enumerate(st.session_state.capability_history):
            with st.expander(f"Đánh giá #{i+1} - {cap['timestamp']}"):
                st.write(f"Xác suất: {cap['probability']*100:.2f}%")
                st.write(f"Điểm số: {cap['score']:.4f}")
    
    # Nút xóa lịch sử
    if st.button("🗑️ Xóa lịch sử", type="secondary"):
        st.session_state.predictions_history = []
        st.session_state.capability_history = []
        st.success("Đã xóa lịch sử")
        st.rerun()
    
    st.markdown("---")
    st.subheader("📊 Thống kê tổng hợp")
    
    if st.session_state.capability_history:
        probabilities = [cap['probability'] for cap in st.session_state.capability_history]
        avg_prob = np.mean(probabilities)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Số lần đánh giá", len(st.session_state.capability_history))
        with col2:
            st.metric("Xác suất trung bình", f"{avg_prob*100:.2f}%")
        with col3:
            st.metric("Đánh giá tốt nhất", f"{max(probabilities)*100:.2f}%")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray; padding: 1rem;'>
        Hệ thống Dự đoán Nuôi trồng Thủy sản | Powered by Streamlit & PyTorch
    </div>
    """,
    unsafe_allow_html=True
)

