import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import yaml
import io

# ===================== 页面配置 =====================
st.set_page_config(
    page_title="智能电力异常诊断系统",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===================== 配置系统 =====================
class ConfigManager:
    """统一的配置管理系统，支持YAML配置文件和运行时修改"""
    _instance = None

    def __new__(cls, config_path="config.yaml"):
        if cls._instance is None:
            cls._instance = super(ConfigManager, cls).__new__(cls)
            cls._instance.default_config = {
                "sequence_length": 1000,
                "batch_size": 16,
                "epochs": 50,
                "learning_rate": 0.001,
                "num_features": 4,
                "hidden_size": 64,
                "num_layers": 2,
                "dropout": 0.3,
                "anomaly_threshold": 0.7,
                "interpolate": True,
                "window_size": 60,
                "max_rows": 100000,
                "real_time_interval": 0.1,
                "data_columns": [
                    "Global_active_power",
                    "Global_reactive_power",
                    "Voltage",
                    "Global_intensity"
                ]
            }
            cls._instance.config_path = Path(config_path)
            cls._instance.load_config()
        return cls._instance

    def load_config(self):
        try:
            if self.config_path.exists():
                with open(self.config_path, 'r') as f:
                    loaded_config = yaml.safe_load(f)
                    self.config = {**self.default_config, **loaded_config}
            else:
                self.config = self.default_config.copy()
        except Exception:
            self.config = self.default_config.copy()

    def save_config(self):
        try:
            with open(self.config_path, 'w') as f:
                yaml.dump(self.config, f)
        except Exception:
            pass

    def __getitem__(self, key):
        value = self.config.get(key, self.default_config.get(key))
        if key in ["sequence_length", "batch_size", "epochs", "max_rows", "num_layers", "hidden_size"]:
            return int(value)
        return value

    def __setitem__(self, key, value):
        self.config[key] = value
        self.save_config()


CFG = ConfigManager()


# ===================== 规则引擎 =====================
class RuleEngine:
    """可扩展的规则检测引擎"""

    def __init__(self):
        self.rules = {}
        self.register_default_rules()

    def register_default_rules(self):
        self.add_rule("active_power_outlier", self.detect_active_power_outlier)
        self.add_rule("reactive_power_low", self.detect_reactive_power_low)
        self.add_rule("voltage_drop", self.detect_voltage_drop)
        self.add_rule("current_high", self.detect_current_high)
        self.add_rule("opening", self.detect_opening_anomaly)

    def add_rule(self, name, rule_func):
        self.rules[name] = rule_func

    def remove_rule(self, name):
        if name in self.rules:
            del self.rules[name]

    def detect(self, df):
        results = pd.DataFrame(index=df.index)
        for name, rule_func in self.rules.items():
            results[name] = rule_func(df)
        df['Is_Normal'] = results.sum(axis=1) == 0
        df['Anomaly_Type'] = results.apply(
            lambda row: ';'.join([col for col in results.columns if row[col]]),
            axis=1
        )
        return df

    def detect_active_power_outlier(self, df):
        window = CFG["window_size"]
        rolling = df["Global_active_power"].rolling(window, center=True, min_periods=1)
        mean, std = rolling.mean(), rolling.std().fillna(0)
        return (df["Global_active_power"] > mean + 3 * std) | (df["Global_active_power"] < mean - 3 * std)

    def detect_reactive_power_low(self, df):
        window = CFG["window_size"]
        rolling = df["Global_reactive_power"].rolling(window, center=True, min_periods=1)
        mean, std = rolling.mean(), rolling.std().fillna(0)
        return df["Global_reactive_power"] < mean - 2.5 * std

    def detect_voltage_drop(self, df):
        window = CFG["window_size"]
        rolling = df["Voltage"].rolling(window, center=True, min_periods=1)
        mean, std = rolling.mean(), rolling.std().fillna(0)
        return df["Voltage"] < mean - 3 * std

    def detect_current_high(self, df):
        window = CFG["window_size"]
        rolling = df["Global_intensity"].rolling(window, center=True, min_periods=1)
        mean, std = rolling.mean(), rolling.std().fillna(0)
        return df["Global_intensity"] > mean + 3 * std

    def detect_opening_anomaly(self, df):
        return (
            (df["Global_active_power"] == 0)
            & (df["Global_reactive_power"] == 0)
            & (df["Voltage"] == 0)
            & (df["Global_intensity"] == 0)
        )


# ===================== 深度学习模型 =====================
class PowerAnomalyDetector(nn.Module):
    """电力异常检测模型 - CNN+Transformer架构"""

    def __init__(self, num_anomaly_types=5):
        super(PowerAnomalyDetector, self).__init__()
        self.num_features = len(CFG["data_columns"]) + 4  # 原始特征 + 4个时间特征

        self.conv1 = nn.Conv1d(self.num_features, 32, kernel_size=5, padding=2)
        nn.init.kaiming_normal_(self.conv1.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.conv1.bias, 0)

        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        nn.init.kaiming_normal_(self.conv2.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.conv2.bias, 0)

        self.pool = nn.MaxPool1d(kernel_size=2)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=8, dim_feedforward=256,
            dropout=CFG["dropout"], batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=CFG["num_layers"]
        )

        self.normal_classifier = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(CFG["dropout"]),
            nn.Linear(32, 1), nn.Sigmoid()
        )
        for layer in self.normal_classifier:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0.1)

        self.anomaly_type_classifier = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(CFG["dropout"]),
            nn.Linear(32, num_anomaly_types), nn.Sigmoid()
        )
        for layer in self.anomaly_type_classifier:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.constant_(layer.bias, 0.1)

    def forward(self, x):
        batch_size, seq_len, num_features = x.size()
        x = x.permute(0, 2, 1)
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = x.permute(0, 2, 1)
        x = self.transformer_encoder(x)
        last_output = x[:, -1, :]
        return self.normal_classifier(last_output), self.anomaly_type_classifier(last_output)


# ===================== 数据处理函数 =====================
def load_and_preprocess(file_bytes: bytes, max_rows: int):
    """加载并预处理CSV数据"""
    df = pd.read_csv(io.BytesIO(file_bytes), nrows=max_rows, encoding='utf-8-sig')
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.columns = df.columns.str.strip()

    required_columns = set(CFG["data_columns"] + ['Date', 'Time'])
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"CSV文件缺少必要列: {', '.join(sorted(missing))}")

    df.dropna(subset=CFG["data_columns"], inplace=True)
    df['datetime'] = pd.to_datetime(
        df['Date'] + ' ' + df['Time'],
        dayfirst=False, errors='coerce'
    )
    df = df.dropna(subset=['datetime']).copy()
    df.drop(['Date', 'Time'], axis=1, inplace=True, errors='ignore')
    df = df[['datetime'] + CFG["data_columns"]]

    df['hour'] = df['datetime'].dt.hour
    df['minute'] = df['datetime'].dt.minute
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
    df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)

    float_cols = CFG["data_columns"] + ['hour_sin', 'hour_cos', 'minute_sin', 'minute_cos']
    df = df.astype({col: 'float32' for col in float_cols})
    df = df.reset_index(drop=True)
    return df


def run_rule_engine(df: pd.DataFrame):
    """运行规则引擎"""
    rule_engine = RuleEngine()
    return rule_engine.detect(df.copy()), list(rule_engine.rules.keys())


@st.cache_resource(show_spinner=False)
def load_default_model():
    """
    启动时自动从同目录的 right.pt 加载内置模型（只加载一次，常驻内存）。
    返回 (model, anomaly_types, scaler, device, ckpt_threshold)
    失败时返回全 None 元组。
    """
    model_path = Path(__file__).parent / "right.pt"
    if not model_path.exists():
        return None, [], None, torch.device("cpu"), 0.7

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # 屏蔽 sklearn 版本不匹配警告
        checkpoint = torch.load(str(model_path), map_location=device, weights_only=False)

    anomaly_types = checkpoint.get('anomaly_types', [])
    ckpt_cfg      = checkpoint.get('config', {})
    ckpt_threshold = float(ckpt_cfg.get('anomaly_threshold', 0.7))

    mdl = PowerAnomalyDetector(num_anomaly_types=len(anomaly_types))
    mdl.load_state_dict(checkpoint['model_state_dict'])
    mdl.to(device)
    mdl.eval()

    scaler = checkpoint.get('scaler', None)
    return mdl, anomaly_types, scaler, device, ckpt_threshold


def load_model_checkpoint(model_bytes: bytes):
    """从字节流加载用户手动上传的模型（用于替换内置模型）"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        checkpoint = torch.load(io.BytesIO(model_bytes), map_location=device, weights_only=False)
    anomaly_types = checkpoint.get('anomaly_types', list(RuleEngine().rules.keys()))
    model = PowerAnomalyDetector(num_anomaly_types=len(anomaly_types))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    scaler = checkpoint.get('scaler', None)
    return model, anomaly_types, scaler, device


def run_model_inference(df: pd.DataFrame, model, anomaly_types, scaler, device, threshold: float):
    """批量模型推理（stride=1，batched）"""
    feature_cols = CFG["data_columns"] + ['hour_sin', 'hour_cos', 'minute_sin', 'minute_cos']
    features = df[feature_cols].values.astype(np.float32)

    if scaler is not None:
        features = scaler.transform(features)
    else:
        sc = StandardScaler()
        features = sc.fit_transform(features)

    seq_len = CFG["sequence_length"]
    n = len(features)
    df = df.copy()
    df['Anomaly_Probability'] = np.nan
    df['Predicted_Anomaly'] = False
    df['Predicted_Types'] = ''

    if n < seq_len:
        return df

    indices = list(range(n - seq_len + 1))
    batch_size = 32
    all_normal = []
    all_types = []

    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start: start + batch_size]
            seqs = np.stack([features[i: i + seq_len] for i in batch_idx])
            tensor = torch.tensor(seqs, dtype=torch.float32).to(device)
            normal_prob, type_prob = model(tensor)
            all_normal.append(normal_prob.cpu().numpy())
            all_types.append(type_prob.cpu().numpy())

    all_normal = np.concatenate(all_normal).flatten()
    all_types = np.concatenate(all_types)

    for i, idx in enumerate(indices):
        pos = idx + seq_len - 1
        np_val = float(all_normal[i])
        ap_vals = all_types[i]
        df.at[pos, 'Anomaly_Probability'] = np_val
        df.at[pos, 'Predicted_Anomaly'] = np_val < threshold
        types_hit = [anomaly_types[j] for j, p in enumerate(ap_vals) if p > 0.5]
        df.at[pos, 'Predicted_Types'] = ';'.join(types_hit)

    return df


# ===================== 启动时加载内置模型（缓存，只跑一次）=====================
_def_model, _def_atypes, _def_scaler, _def_device, _def_threshold = load_default_model()
_default_model_ok = _def_model is not None

# ===================== 页面标题 =====================
st.title("⚡ 智能电力异常诊断系统")
st.markdown("基于 **规则引擎 + CNN-Transformer** 双重检测的用电数据异常分析平台")

# ===================== 侧边栏 =====================
with st.sidebar:
    st.header("⚙️ 控制面板")

    # ── 内置模型状态 ──
    st.subheader("🤖 模型状态")
    if _default_model_ok:
        st.success(f"✅ 内置模型已就绪\n\n异常类型：{len(_def_atypes)} 种")
        with st.expander("查看异常类型"):
            for t in _def_atypes:
                st.markdown(f"- `{t}`")
    else:
        st.error("❌ 未找到 right.pt，仅规则引擎可用")

    st.markdown("---")

    # ── 阈值滑块（默认值来自模型 checkpoint）──
    st.subheader("🎚️ 异常诊断阈值")
    threshold = st.slider(
        "正常概率阈值（越低越严格）",
        min_value=0.50, max_value=0.99,
        value=_def_threshold if _default_model_ok else float(CFG["anomaly_threshold"]),
        step=0.01,
        help="模型输出的正常概率低于此值时判定为异常；来自模型训练时的最优值"
    )

    st.markdown("---")

    # ── 数据上传 ──
    st.subheader("📂 上传测试数据")
    uploaded_file = st.file_uploader(
        "上传 CSV 文件",
        type=["csv"],
        help="需含 Date, Time, Global_active_power, Global_reactive_power, Voltage, Global_intensity 列"
    )
    max_rows = st.number_input(
        "最大加载行数", min_value=100, max_value=100000, value=5000, step=500
    )

    st.markdown("---")

    # ── 可选：替换为自定义模型 ──
    st.subheader("🔄 替换模型（可选）")
    model_file = st.file_uploader(
        "上传自定义模型 (.pt)",
        type=["pt"],
        help="上传后将替换内置 right.pt；不上传则自动使用内置模型"
    )

    st.markdown("---")
    st.caption("💡 内置模型 right.pt 已自动加载，上传 CSV 后即可直接开始推理。")

# ===================== Session State 初始化 =====================
for _k, _v in {
    'df': None, 'rule_names': [], 'file_id': None,
    'model_used': False, 'model_anomaly_types': [], 'model_file_id': None
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

# ===================== 主逻辑：有文件才执行 =====================
if uploaded_file is None:
    # 重置状态，方便下次上传新文件时重新处理
    st.session_state.df = None
    st.session_state.file_id = None
    st.session_state.model_used = False
    st.session_state.model_file_id = None

    st.info("👈 请在左侧侧边栏上传 CSV 测试数据文件开始分析。")
    with st.expander("📋 查看数据格式要求"):
        st.markdown("""
        CSV 文件需包含以下列（列名区分大小写）：

        | 列名 | 说明 | 示例 |
        |------|------|------|
        | `Date` | 日期 | `2006-12-16` |
        | `Time` | 时间 | `17:24:00` |
        | `Global_active_power` | 全局有功功率 (kW) | `4.216` |
        | `Global_reactive_power` | 全局无功功率 (kVAR) | `0.418` |
        | `Voltage` | 电压 (V) | `234.840` |
        | `Global_intensity` | 全局电流强度 (A) | `18.400` |
        """)

else:
    # ── 数据加载（仅在新文件上传时处理，其余时刻从 session_state 读缓存）──
    current_file_id = f"{uploaded_file.name}_{uploaded_file.size}"

    if st.session_state.file_id != current_file_id:
        with st.spinner("📥 正在加载并预处理数据..."):
            try:
                file_bytes = uploaded_file.read()
                _df = load_and_preprocess(file_bytes, int(max_rows))
                _df, _rule_names = run_rule_engine(_df)
                st.session_state.df = _df
                st.session_state.rule_names = _rule_names
                st.session_state.file_id = current_file_id
                st.session_state.model_used = False
                st.session_state.model_anomaly_types = []
                st.session_state.model_file_id = None
            except Exception as e:
                st.error(f"❌ 数据加载失败：{e}")
                st.session_state.df = None

    df = st.session_state.df
    rule_names = st.session_state.rule_names or []

    if df is None:
        st.error("❌ 数据加载异常，请重新上传文件或检查文件格式。")

    else:
        st.success(
            f"✅ 数据加载成功！共 **{len(df):,}** 条记录 | "
            f"时间范围：`{df['datetime'].min().strftime('%Y-%m-%d %H:%M')}` → "
            f"`{df['datetime'].max().strftime('%Y-%m-%d %H:%M')}`"
        )

        # ── 模型推理 ──
        # 优先用用户上传的自定义模型，否则用内置 right.pt
        model_used = False
        model_anomaly_types = []

        # 决定本次用哪个模型
        if model_file is not None:
            # 用户上传了自定义模型
            custom_model_id = f"{model_file.name}_{model_file.size}"
            if st.session_state.get('model_file_id') != custom_model_id:
                with st.spinner("🔄 加载自定义模型并推理中..."):
                    try:
                        _model, _atypes, _scaler, _device = load_model_checkpoint(model_file.read())
                        df = run_model_inference(df, _model, _atypes, _scaler, _device, threshold)
                        st.session_state.df = df
                        st.session_state.model_used = True
                        st.session_state.model_anomaly_types = _atypes
                        st.session_state.model_file_id = custom_model_id
                        st.session_state.used_default_model = False
                    except Exception as e:
                        st.warning(f"⚠️ 自定义模型加载失败：{e}")
            model_used = bool(st.session_state.model_used)
            model_anomaly_types = st.session_state.model_anomaly_types or []

        elif _default_model_ok:
            # 使用内置 right.pt（数据变化或首次加载时重新推理）
            infer_key = f"default_{current_file_id}_{threshold}"
            if st.session_state.get('infer_key') != infer_key:
                with st.spinner("🤖 CNN-Transformer 推理中，请稍候..."):
                    try:
                        df = run_model_inference(
                            df, _def_model, _def_atypes, _def_scaler, _def_device, threshold
                        )
                        st.session_state.df = df
                        st.session_state.model_used = True
                        st.session_state.model_anomaly_types = _def_atypes
                        st.session_state.model_file_id = "default_right.pt"
                        st.session_state.used_default_model = True
                        st.session_state.infer_key = infer_key
                    except Exception as e:
                        st.warning(f"⚠️ 模型推理出错，已降级为规则引擎：{e}")

            model_used = bool(st.session_state.get('model_used', False))
            model_anomaly_types = st.session_state.model_anomaly_types or []
            if model_used and st.session_state.get('used_default_model'):
                device_name = "GPU (CUDA)" if torch.cuda.is_available() else "CPU"
                st.info(
                    f"🤖 内置模型 `right.pt` 推理完成 | 设备：`{device_name}` | "
                    f"识别类型：`{', '.join(_def_atypes)}`"
                )

        # ── 合并异常标记（规则引擎 OR 模型）──
        rule_anomaly_mask = ~df['Is_Normal']
        if model_used and 'Predicted_Anomaly' in df.columns:
            model_anomaly_mask = df['Predicted_Anomaly'].fillna(False).astype(bool)
            combined_anomaly_mask = rule_anomaly_mask | model_anomaly_mask
        else:
            combined_anomaly_mask = rule_anomaly_mask

        total = len(df)
        anomaly_count = int(combined_anomaly_mask.sum())
        normal_count = total - anomaly_count
        anomaly_pct = anomaly_count / total * 100 if total > 0 else 0

        # ── 诊断总览指标卡 ──
        st.subheader("📊 诊断总览")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("📈 总数据点", f"{total:,}")
        col2.metric("🔴 异常点", f"{anomaly_count:,}", delta=f"{anomaly_pct:.1f}%", delta_color="inverse")
        col3.metric("🟢 正常点", f"{normal_count:,}")
        col4.metric("📉 异常率", f"{anomaly_pct:.2f}%")

        if anomaly_pct > 20:
            st.error(f"🚨 **严重警告！** 异常率 **{anomaly_pct:.1f}%** 已超过 20% 阈值，请立即检查线路！")
        elif anomaly_count > 0:
            st.warning(f"⚠️ 检测到 **{anomaly_count}** 处异常，详情见下方报告。")
        else:
            st.success("✅ 未发现异常，电力系统运行平稳。")

        # ── 异常类型分布 ──
        type_counts = {t: int(df['Anomaly_Type'].str.contains(t, na=False).sum()) for t in rule_names}
        active_types = {k: v for k, v in type_counts.items() if v > 0}
        if active_types:
            st.subheader("📋 规则引擎异常类型分布")
            type_cols = st.columns(len(active_types))
            for i, (t_name, t_count) in enumerate(active_types.items()):
                type_cols[i].metric(
                    label=t_name,
                    value=f"{t_count:,} 次",
                    delta=f"{t_count / total * 100:.1f}%",
                    delta_color="inverse"
                )

        # ── 数据可视化 ──
        st.subheader("📈 数据可视化")
        tab1, tab2, tab3, tab4 = st.tabs([
            "⚡ 有功功率 & 异常标记",
            "📉 全特征趋势",
            "🔬 模型推理概率",
            "📄 异常点明细"
        ])

        with tab1:
            chart_df = df.set_index('datetime')[['Global_active_power']].copy()
            chart_df.rename(columns={'Global_active_power': '有功功率 (kW)'}, inplace=True)
            anomaly_vals = np.where(combined_anomaly_mask.values, df['Global_active_power'].values, np.nan)
            chart_df['异常点'] = anomaly_vals
            st.line_chart(chart_df, color=["#1565C0", "#E53935"])
            st.caption("🔵 蓝线：有功功率（kW）  |  🔴 红色标记：检测到的异常数据点")

        with tab2:
            all_feat_df = df.set_index('datetime')[CFG["data_columns"]].copy()
            all_feat_df.rename(columns={
                'Global_active_power': '有功功率(kW)',
                'Global_reactive_power': '无功功率(kVAR)',
                'Voltage': '电压(V)',
                'Global_intensity': '电流(A)'
            }, inplace=True)
            st.line_chart(all_feat_df)
            st.caption("四路电力信号完整趋势图")

        with tab3:
            if model_used and 'Anomaly_Probability' in df.columns:
                prob_df = df.set_index('datetime')[['Anomaly_Probability']].dropna().copy()
                prob_df['异常概率'] = (1 - prob_df['Anomaly_Probability']).clip(0, 1)
                threshold_line = pd.DataFrame({'阈值线': 1 - threshold}, index=prob_df.index)
                display_prob = pd.concat([prob_df[['异常概率']], threshold_line], axis=1)
                st.line_chart(display_prob, color=["#E53935", "#43A047"])
                st.caption(
                    f"🔴 红线：模型预测异常概率  |  🟢 绿线：当前阈值 {(1 - threshold):.2f}"
                    f"（超过绿线即被判定为异常）"
                )
                valid_preds = int(df['Predicted_Anomaly'].fillna(False).sum())
                st.info(f"深度学习模型共识别到 **{valid_preds}** 个异常点（阈值={threshold:.2f}）")
            else:
                st.info("💡 请在左侧上传预训练模型文件 (.pt) 以启用深度学习推理功能。")

        with tab4:
            anomaly_detail = df[combined_anomaly_mask][
                ['datetime'] + CFG["data_columns"] + ['Anomaly_Type']
            ].copy()
            if model_used and 'Predicted_Types' in df.columns:
                anomaly_detail['模型预测类型'] = df.loc[combined_anomaly_mask, 'Predicted_Types'].values
            anomaly_detail.rename(columns={
                'datetime': '时间', 'Anomaly_Type': '规则异常类型',
                'Global_active_power': '有功功率(kW)', 'Global_reactive_power': '无功功率(kVAR)',
                'Voltage': '电压(V)', 'Global_intensity': '电流(A)'
            }, inplace=True)
            if len(anomaly_detail) > 0:
                st.dataframe(anomaly_detail, width='stretch', height=420)
                st.caption(f"共 {len(anomaly_detail):,} 条异常记录")
            else:
                st.success("✅ 未检测到任何异常点！")

        # ── 导出诊断报告 ──
        st.subheader("💾 导出诊断报告")
        export_cols = ['datetime'] + CFG["data_columns"] + ['Is_Normal', 'Anomaly_Type']
        if model_used:
            export_cols += ['Anomaly_Probability', 'Predicted_Anomaly', 'Predicted_Types']
        export_df = df[export_cols].copy()
        export_df.insert(1, '诊断结果', np.where(combined_anomaly_mask, '异常', '正常'))
        csv_bytes = export_df.to_csv(index=False).encode('utf-8-sig')
        filename = f"电力异常诊断报告_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"

        dl_col, info_col = st.columns([1, 3])
        with dl_col:
            st.download_button(
                label="📥 下载完整诊断报告 (CSV)",
                data=csv_bytes,
                file_name=filename,
                mime="text/csv",
            )
        with info_col:
            st.caption(
                f"报告包含 {len(export_df):,} 条记录，其中异常 {anomaly_count:,} 条。"
                f"{'已包含模型推理结果列。' if model_used else '仅包含规则引擎结果。'}"
            )
