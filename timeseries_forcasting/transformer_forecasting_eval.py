import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras import layers, Model, Sequential
import os

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(page_title="Transformer Forecasting Evaluation (80/20 Split)", layout="wide")
st.title("🤖 Transformer Energy Consumption Forecasting")
st.markdown(
    "Evaluating an **Attention-based Transformer** model performance. "
    "Training on the first **80%** and testing on the remaining **20%**."
)

# ── Helpers ──────────────────────────────────────────────────────────────────
def safe_mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true != 0
    if not np.any(mask):
        return float('nan')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def add_features(df):
    df = df.copy()
    df['hour']           = df['ds'].dt.hour
    df['day_of_week']    = df['ds'].dt.dayofweek
    
    # Cyclical encoding for Hour (24h cycle)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    # Cyclical encoding for Day of Week (7d cycle)
    df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    df['is_business_hr'] = ((df['hour'] >= 8) & (df['hour'] <= 18)).astype(int)
    df['is_weekend']     = (df['day_of_week'] >= 5).astype(int)
    return df

def remove_outliers(df, col='y', factor=2.5):
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - factor * iqr, q3 + factor * iqr
    
    outliers_mask = (df[col] < lower) | (df[col] > upper)
    outliers_count = outliers_mask.sum()
    total_points = len(df)
    accuracy = ((total_points - outliers_count) / total_points) * 100 if total_points > 0 else 100
    
    cleaned_df = df[~outliers_mask].copy()
    return cleaned_df, iqr, outliers_count, accuracy

def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:(i + window_size), :])
        y.append(data[i + window_size, 0]) 
    return np.array(X), np.array(y)

@st.cache_data
def load_and_preprocess():
    file_path = 'HISTORICAL FLEXI DATA GRID (3).xlsx'
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    raw = pd.read_excel(file_path)
    raw['ds'] = pd.to_datetime(raw['Date'], format='%d-%b-%y %H:%M')
    raw['y'] = pd.to_numeric(raw['ENERGY CONSUMPTION'], errors='coerce')
    
    # Cleaning
    raw.loc[raw['y'].abs() > 4000, 'y'] = np.nan
    raw['y'] = raw['y'].interpolate().fillna(0)
    raw.loc[raw['y'] < 0, 'y'] = 0
    raw = raw[['ds', 'y']].sort_values('ds').reset_index(drop=True)

    # Reindex for continuous hourly frequency
    full_range = pd.date_range(start=raw['ds'].min(), end=raw['ds'].max(), freq='h')
    raw = (raw.set_index('ds').reindex(full_range).rename_axis('ds').reset_index())
    raw['y'] = pd.to_numeric(raw['y'], errors='coerce').fillna(0)

    # Outliers
    raw, iqr, outliers_count, accuracy = remove_outliers(raw, col='y', factor=2.5)
    raw = add_features(raw)
    raw = raw.dropna(subset=['y']).reset_index(drop=True)
    
    return raw, iqr, outliers_count, accuracy

# ── Transformer Components ────────────────────────────────────────────────────
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = Sequential([
            layers.Dense(ff_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.dropout1 = layers.Dropout(rate)
        self.dropout2 = layers.Dropout(rate)

    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

def build_transformer_model(input_shape, head_size=64, num_heads=4, ff_dim=128, num_transformer_blocks=4, mlp_units=[128], dropout=0.25, mlp_dropout=0.25):
    inputs = layers.Input(shape=input_shape)
    x = inputs
    
    # Transformer blocks
    for _ in range(num_transformer_blocks):
        x = TransformerBlock(input_shape[-1], num_heads, ff_dim, dropout)(x)

    x = layers.GlobalAveragePooling1D(data_format="channels_last")(x)
    for dim in mlp_units:
        x = layers.Dense(dim, activation="relu")(x)
        x = layers.Dropout(mlp_dropout)(x)
    
    outputs = layers.Dense(1)(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model

# ── Main Flow ────────────────────────────────────────────────────────────────
try:
    df, iqr, outliers_count, outlier_accuracy = load_and_preprocess()
    
    # Prepare data
    features = [
        'y', 
        'hour_sin', 'hour_cos', 
        'dow_sin', 'dow_cos', 
        'is_business_hr', 'is_weekend'
    ]
    data_scaled = df[features].values
    
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data_scaled)
    
    WINDOW_SIZE = 48
    X, y = create_sequences(data_scaled, WINDOW_SIZE)
    
    # 80/20 Split
    n = len(X)
    split_idx = int(n * 0.8)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    @st.cache_resource
    def train_transformer(_X_train, _y_train):
        model = build_transformer_model((WINDOW_SIZE, len(features)))
        history = model.fit(
            _X_train, _y_train, 
            epochs=150, 
            batch_size=32, 
            validation_split=0.1, 
            verbose=0
        )
        return model, history.history

    with st.spinner("Training Transformer Model (150 epochs)..."):
        model, history = train_transformer(X_train, y_train)

    # Predictions
    y_pred_scaled = model.predict(X_test)
    
    # Inverse Scaling
    dummy_pred = np.zeros((len(y_pred_scaled), len(features)))
    dummy_pred[:, 0] = y_pred_scaled.flatten()
    y_pred = scaler.inverse_transform(dummy_pred)[:, 0]
    
    dummy_test = np.zeros((len(y_test), len(features)))
    dummy_test[:, 0] = y_test
    y_actual = scaler.inverse_transform(dummy_test)[:, 0]
    
    y_pred = np.maximum(y_pred, 0)

    # Metrics
    metrics = {
        'MAE':  mean_absolute_error(y_actual, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_actual, y_pred)),
        'MAPE': safe_mape(y_actual, y_pred),
        'R2':   r2_score(y_actual, y_pred),
        'IQR':  iqr,
        'Outlier Accuracy': outlier_accuracy
    }

    # ── Chart ───────────────────────────────────────────────────────────────────
    st.subheader("📈 Comparative Analysis: Transformer (80/20 Split)")
    
    test_dates = df['ds'].iloc[WINDOW_SIZE + split_idx : ].reset_index(drop=True)
    train_dates = df['ds'].iloc[:WINDOW_SIZE + split_idx].reset_index(drop=True)
    train_actuals = df['y'].iloc[:WINDOW_SIZE + split_idx].reset_index(drop=True)

    fig = go.Figure()

    fig.add_trace(go.Scatter(x=train_dates, y=train_actuals, name="Training Data (80%)", line=dict(color='#636EFA', width=1.5)))
    fig.add_trace(go.Scatter(x=test_dates, y=y_actual, name="Actual Test Data (20%)", line=dict(color='#00CC96', width=2)))
    fig.add_trace(go.Scatter(x=test_dates, y=y_pred, name="Predicted (Transformer)", line=dict(color='#FFD700', width=2)))

    fig.update_layout(
        xaxis_title="Date and Time", yaxis_title="Energy Consumption (kWh)",
        hovermode='x unified', template='plotly_dark', height=600,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Metrics Display ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🎯 Transformer Performance Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE",  f"{metrics['MAE']:.4f} kWh")
    m2.metric("RMSE", f"{metrics['RMSE']:.4f} kWh")
    m3.metric("MAPE", f"{metrics['MAPE']:.4f} %")
    m4.metric("R²",   f"{metrics['R2']:.4f}")

    st.markdown("---")
    st.subheader("🧹 Outlier Detection Summary (IQR Method)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Interquartile Range (IQR)", f"{metrics['IQR']:.4f} kWh")
    c2.metric("Outliers Removed", f"{outliers_count}")
    c3.metric("Outlier Removal Accuracy", f"{metrics['Outlier Accuracy']:.2f}%")

    with st.expander("📉 View Training Loss History"):
        hist_fig = go.Figure()
        hist_fig.add_trace(go.Scatter(y=history['loss'], name='Training Loss'))
        hist_fig.add_trace(go.Scatter(y=history['val_loss'], name='Validation Loss'))
        hist_fig.update_layout(title="Transformer Loss over Epochs", template='plotly_dark')
        st.plotly_chart(hist_fig, use_container_width=True)

    # ── Comparison Table ────────────────────────────────────────────────────────
    st.markdown("---")
    results = pd.DataFrame({
        'Date': test_dates,
        'Actual (kWh)': y_actual,
        'Predicted (kWh)': y_pred,
        'Error (kWh)': y_pred - y_actual
    })
    st.dataframe(results.tail(100), use_container_width=True)

    # Final Summary for console
    print(f"\n--- Transformer Evaluation Metrics ---")
    print(f"IQR: {metrics['IQR']:.4f}, Outlier Accuracy: {metrics['Outlier Accuracy']:.2f}%")
    print(f"MAE: {metrics['MAE']:.4f}, RMSE: {metrics['RMSE']:.4f}, R2: {metrics['R2']:.4f}")

except Exception as e:
    st.error(f"Error: {e}")
