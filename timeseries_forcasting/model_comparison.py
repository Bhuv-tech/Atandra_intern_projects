import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow.keras import layers, Model, Sequential as KerasSequential
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from prophet import Prophet
import lightgbm as lgb
import xgboost as xgb_lib
import os
import time

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(page_title="⚡ Model Comparison Dashboard", layout="wide")
st.title("⚡ Energy Forecasting — 5-Model Comparison")
st.markdown(
    "Side-by-side comparison of **Prophet**, **LSTM**, **Transformer**, **LightGBM**, and **XGBoost** "
    "on the same 80/20 train-test split."
)

# ── Helpers ──────────────────────────────────────────────────────────────────
def safe_mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if not np.any(mask):
        return float('nan')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def add_features(df):
    df = df.copy()
    df['hour']           = df['ds'].dt.hour
    df['day_of_week']    = df['ds'].dt.dayofweek
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['dow_sin']  = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['dow_cos']  = np.cos(2 * np.pi * df['day_of_week'] / 7)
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

# ── Transformer Block ────────────────────────────────────────────────────────
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1):
        super(TransformerBlock, self).__init__()
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = KerasSequential([layers.Dense(ff_dim, activation="relu"), layers.Dense(embed_dim)])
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

# ── Data Loading ─────────────────────────────────────────────────────────────
@st.cache_data
def load_and_preprocess():
    file_path = 'HISTORICAL FLEXI DATA GRID (3).xlsx'
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    raw = pd.read_excel(file_path)
    raw['ds'] = pd.to_datetime(raw['Date'], format='%d-%b-%y %H:%M')
    raw['y'] = pd.to_numeric(raw['ENERGY CONSUMPTION'], errors='coerce')
    raw.loc[raw['y'].abs() > 4000, 'y'] = np.nan
    raw['y'] = raw['y'].interpolate().fillna(0)
    raw.loc[raw['y'] < 0, 'y'] = 0
    raw = raw[['ds', 'y']].sort_values('ds').reset_index(drop=True)
    full_range = pd.date_range(start=raw['ds'].min(), end=raw['ds'].max(), freq='h')
    raw = (raw.set_index('ds').reindex(full_range).rename_axis('ds').reset_index())
    raw['y'] = pd.to_numeric(raw['y'], errors='coerce').fillna(0)
    raw, iqr, outliers_count, accuracy = remove_outliers(raw, col='y', factor=2.5)
    raw = add_features(raw)
    raw = raw.dropna(subset=['y']).reset_index(drop=True)
    return raw, iqr, outliers_count, accuracy

# ── Model Training Functions ─────────────────────────────────────────────────
@st.cache_data
def run_prophet(df_orig):
    t0 = time.time()
    df = df_orig.copy()
    n = len(df)
    split_idx = int(n * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df  = df.iloc[split_idx:].copy()

    m = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=True,
                changepoint_prior_scale=0.15, seasonality_mode='additive')
    m.add_seasonality(name='hourly', period=1, fourier_order=8)
    m.add_regressor('hour'); m.add_regressor('day_of_week')
    m.add_regressor('is_business_hr'); m.add_regressor('is_weekend')
    m.add_country_holidays(country_name='IN')
    m.fit(train_df)
    forecast = m.predict(test_df)
    forecast['yhat'] = forecast['yhat'].clip(lower=0)

    y_true = test_df['y'].values
    y_pred = forecast['yhat'].values
    elapsed = time.time() - t0
    return y_true, y_pred, test_df['ds'].values, elapsed

@st.cache_resource
def run_lstm(df_orig):
    t0 = time.time()
    df = df_orig.copy()
    features = ['y', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'is_business_hr', 'is_weekend']
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df[features].values)
    WINDOW = 48
    X, y = create_sequences(data_scaled, WINDOW)
    n = len(X); split_idx = int(n * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    model = Sequential([LSTM(64, return_sequences=True, input_shape=(WINDOW, len(features))),
                         Dropout(0.2), LSTM(32, return_sequences=False), Dropout(0.2),
                         Dense(16, activation='relu'), Dense(1)])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=150, batch_size=32, validation_split=0.1, verbose=0)

    y_pred_scaled = model.predict(X_test)
    dummy_pred = np.zeros((len(y_pred_scaled), len(features)))
    dummy_pred[:, 0] = y_pred_scaled.flatten()
    y_pred = scaler.inverse_transform(dummy_pred)[:, 0]
    dummy_test = np.zeros((len(y_test), len(features)))
    dummy_test[:, 0] = y_test
    y_actual = scaler.inverse_transform(dummy_test)[:, 0]
    y_pred = np.maximum(y_pred, 0)

    test_dates = df['ds'].iloc[WINDOW + split_idx:].values
    elapsed = time.time() - t0
    return y_actual, y_pred, test_dates, elapsed

@st.cache_resource
def run_transformer(df_orig):
    t0 = time.time()
    df = df_orig.copy()
    features = ['y', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'is_business_hr', 'is_weekend']
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df[features].values)
    WINDOW = 48
    X, y = create_sequences(data_scaled, WINDOW)
    n = len(X); split_idx = int(n * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    inputs = layers.Input(shape=(WINDOW, len(features)))
    x = inputs
    for _ in range(4):
        x = TransformerBlock(len(features), 4, 128, 0.25)(x)
    x = layers.GlobalAveragePooling1D(data_format="channels_last")(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(1)(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=150, batch_size=32, validation_split=0.1, verbose=0)

    y_pred_scaled = model.predict(X_test)
    dummy_pred = np.zeros((len(y_pred_scaled), len(features)))
    dummy_pred[:, 0] = y_pred_scaled.flatten()
    y_pred = scaler.inverse_transform(dummy_pred)[:, 0]
    dummy_test = np.zeros((len(y_test), len(features)))
    dummy_test[:, 0] = y_test
    y_actual = scaler.inverse_transform(dummy_test)[:, 0]
    y_pred = np.maximum(y_pred, 0)

    test_dates = df['ds'].iloc[WINDOW + split_idx:].values
    elapsed = time.time() - t0
    return y_actual, y_pred, test_dates, elapsed

@st.cache_data
def run_lgbm(df_orig):
    t0 = time.time()
    df = df_orig.copy()
    features = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'is_business_hr', 'is_weekend']
    df['lag_1'] = df['y'].shift(1); df['lag_2'] = df['y'].shift(2)
    df['lag_24'] = df['y'].shift(24); df['rolling_mean_24'] = df['y'].shift(1).rolling(window=24).mean()
    df = df.dropna().reset_index(drop=True)
    model_features = features + ['lag_1', 'lag_2', 'lag_24', 'rolling_mean_24']
    X = df[model_features]; y = df['y']
    n = len(X); split_idx = int(n * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    params = {'objective': 'regression', 'metric': 'rmse', 'boosting_type': 'gbdt',
              'num_leaves': 31, 'learning_rate': 0.05, 'feature_fraction': 0.9,
              'bagging_fraction': 0.8, 'bagging_freq': 5, 'verbose': -1, 'random_state': 42}
    train_data = lgb.Dataset(X_train, label=y_train)
    model = lgb.train(params, train_data, num_boost_round=1000)
    y_pred = np.maximum(model.predict(X_test), 0)

    test_dates = df['ds'].iloc[split_idx:].values
    elapsed = time.time() - t0
    return y_test.values, y_pred, test_dates, elapsed

@st.cache_data
def run_xgboost(df_orig):
    t0 = time.time()
    df = df_orig.copy()
    features = ['hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'is_business_hr', 'is_weekend']
    df['lag_1'] = df['y'].shift(1); df['lag_2'] = df['y'].shift(2)
    df['lag_24'] = df['y'].shift(24); df['rolling_mean_24'] = df['y'].shift(1).rolling(window=24).mean()
    df = df.dropna().reset_index(drop=True)
    model_features = features + ['lag_1', 'lag_2', 'lag_24', 'rolling_mean_24']
    X = df[model_features]; y = df['y']
    n = len(X); split_idx = int(n * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = xgb_lib.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=6,
                                  subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                                  random_state=42, objective='reg:squarederror')
    model.fit(X_train, y_train)
    y_pred = np.maximum(model.predict(X_test), 0)

    test_dates = df['ds'].iloc[split_idx:].values
    elapsed = time.time() - t0
    return y_test.values, y_pred, test_dates, elapsed

# ── Main Flow ────────────────────────────────────────────────────────────────
try:
    df, iqr, outliers_count, outlier_accuracy = load_and_preprocess()

    # ── IQR Summary ──────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🧹 Outlier Detection Summary (IQR Method)")
    q1, q2, q3 = st.columns(3)
    q1.metric("Interquartile Range (IQR)", f"{iqr:.4f} kWh")
    q2.metric("Outliers Removed", f"{outliers_count}")
    q3.metric("Outlier Removal Accuracy", f"{outlier_accuracy:.2f}%")

    # ── Run all models ───────────────────────────────────────────────────────
    st.markdown("---")
    results = {}
    model_names = ['Prophet', 'LSTM', 'Transformer', 'LightGBM', 'XGBoost']
    model_colors = {
        'Prophet': '#EF553B', 'LSTM': '#FF6692', 'Transformer': '#FFD700',
        'LightGBM': '#FFA15A', 'XGBoost': '#AB63FA'
    }

    progress_bar = st.progress(0, text="Training models...")
    
    with st.spinner("Training Prophet..."):
        y_true_p, y_pred_p, dates_p, time_p = run_prophet(df)
        results['Prophet'] = {'y_true': y_true_p, 'y_pred': y_pred_p, 'dates': dates_p, 'time': time_p}
    progress_bar.progress(20, text="Prophet ✅ | Training LSTM...")

    with st.spinner("Training LSTM..."):
        y_true_l, y_pred_l, dates_l, time_l = run_lstm(df)
        results['LSTM'] = {'y_true': y_true_l, 'y_pred': y_pred_l, 'dates': dates_l, 'time': time_l}
    progress_bar.progress(40, text="LSTM ✅ | Training Transformer...")

    with st.spinner("Training Transformer..."):
        y_true_t, y_pred_t, dates_t, time_t = run_transformer(df)
        results['Transformer'] = {'y_true': y_true_t, 'y_pred': y_pred_t, 'dates': dates_t, 'time': time_t}
    progress_bar.progress(60, text="Transformer ✅ | Training LightGBM...")

    with st.spinner("Training LightGBM..."):
        y_true_lg, y_pred_lg, dates_lg, time_lg = run_lgbm(df)
        results['LightGBM'] = {'y_true': y_true_lg, 'y_pred': y_pred_lg, 'dates': dates_lg, 'time': time_lg}
    progress_bar.progress(80, text="LightGBM ✅ | Training XGBoost...")

    with st.spinner("Training XGBoost..."):
        y_true_xg, y_pred_xg, dates_xg, time_xg = run_xgboost(df)
        results['XGBoost'] = {'y_true': y_true_xg, 'y_pred': y_pred_xg, 'dates': dates_xg, 'time': time_xg}
    progress_bar.progress(100, text="All models trained ✅")

    # ── Compute Metrics ──────────────────────────────────────────────────────
    metrics_list = []
    for name, res in results.items():
        metrics_list.append({
            'Model': name,
            'MAE (kWh)':  round(mean_absolute_error(res['y_true'], res['y_pred']), 4),
            'RMSE (kWh)': round(np.sqrt(mean_squared_error(res['y_true'], res['y_pred'])), 4),
            'MAPE (%)':   round(safe_mape(res['y_true'], res['y_pred']), 4),
            'R²':         round(r2_score(res['y_true'], res['y_pred']), 4),
            'Training Time (s)': round(res['time'], 2)
        })
    
    metrics_df = pd.DataFrame(metrics_list).set_index('Model')
    
    # ── Metrics Comparison Table ─────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📊 Performance Metrics Comparison")
    
    # Highlight the best values
    def highlight_best(s):
        if s.name in ['MAE (kWh)', 'RMSE (kWh)', 'MAPE (%)', 'Training Time (s)']:
            is_best = s == s.min()
        elif s.name == 'R²':
            is_best = s == s.max()
        else:
            return ['' for _ in s]
        return ['background-color: #2ecc71; color: white; font-weight: bold' if v else '' for v in is_best]

    st.dataframe(
        metrics_df.style.apply(highlight_best).format({
            'MAE (kWh)': '{:.4f}', 'RMSE (kWh)': '{:.4f}',
            'MAPE (%)': '{:.4f}', 'R²': '{:.4f}', 'Training Time (s)': '{:.2f}'
        }),
        use_container_width=True
    )

    # ── Best Model Callout ───────────────────────────────────────────────────
    best_model = metrics_df['R²'].idxmax()
    best_r2 = metrics_df.loc[best_model, 'R²']
    st.success(f"🏆 **Best Model by R²:** {best_model} (R² = {best_r2:.4f})")

    # ── Bar Chart Comparison ─────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📈 Visual Metrics Comparison")

    tab1, tab2, tab3, tab4 = st.tabs(["R²", "MAE", "RMSE", "MAPE"])

    with tab1:
        fig_r2 = go.Figure(go.Bar(
            x=metrics_df.index, y=metrics_df['R²'],
            marker_color=[model_colors[m] for m in metrics_df.index],
            text=[f"{v:.4f}" for v in metrics_df['R²']], textposition='outside'
        ))
        fig_r2.update_layout(title="R² Score (Higher is Better)", template='plotly_dark',
                             yaxis_title="R²", height=450)
        st.plotly_chart(fig_r2, use_container_width=True)

    with tab2:
        fig_mae = go.Figure(go.Bar(
            x=metrics_df.index, y=metrics_df['MAE (kWh)'],
            marker_color=[model_colors[m] for m in metrics_df.index],
            text=[f"{v:.4f}" for v in metrics_df['MAE (kWh)']], textposition='outside'
        ))
        fig_mae.update_layout(title="MAE (Lower is Better)", template='plotly_dark',
                              yaxis_title="MAE (kWh)", height=450)
        st.plotly_chart(fig_mae, use_container_width=True)

    with tab3:
        fig_rmse = go.Figure(go.Bar(
            x=metrics_df.index, y=metrics_df['RMSE (kWh)'],
            marker_color=[model_colors[m] for m in metrics_df.index],
            text=[f"{v:.4f}" for v in metrics_df['RMSE (kWh)']], textposition='outside'
        ))
        fig_rmse.update_layout(title="RMSE (Lower is Better)", template='plotly_dark',
                               yaxis_title="RMSE (kWh)", height=450)
        st.plotly_chart(fig_rmse, use_container_width=True)

    with tab4:
        fig_mape = go.Figure(go.Bar(
            x=metrics_df.index, y=metrics_df['MAPE (%)'],
            marker_color=[model_colors[m] for m in metrics_df.index],
            text=[f"{v:.4f}" for v in metrics_df['MAPE (%)']], textposition='outside'
        ))
        fig_mape.update_layout(title="MAPE (Lower is Better)", template='plotly_dark',
                               yaxis_title="MAPE (%)", height=450)
        st.plotly_chart(fig_mape, use_container_width=True)

    # ── Overlay Predictions Chart ────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🔍 Prediction Overlay (Test Period)")

    fig_overlay = go.Figure()

    # Use the longest test set for actuals display (Prophet has most points)
    fig_overlay.add_trace(go.Scatter(
        x=results['Prophet']['dates'], y=results['Prophet']['y_true'],
        name="Actual", line=dict(color='#00CC96', width=2.5)
    ))

    for name in model_names:
        fig_overlay.add_trace(go.Scatter(
            x=results[name]['dates'], y=results[name]['y_pred'],
            name=f"{name}", line=dict(color=model_colors[name], width=1.5),
            opacity=0.8
        ))

    fig_overlay.update_layout(
        xaxis_title="Date and Time", yaxis_title="Energy Consumption (kWh)",
        hovermode='x unified', template='plotly_dark', height=600,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )
    st.plotly_chart(fig_overlay, use_container_width=True)

    # ── Training Time Comparison ─────────────────────────────────────────────
    st.markdown("---")
    st.subheader("⏱️ Training Time Comparison")
    fig_time = go.Figure(go.Bar(
        x=metrics_df.index, y=metrics_df['Training Time (s)'],
        marker_color=[model_colors[m] for m in metrics_df.index],
        text=[f"{v:.1f}s" for v in metrics_df['Training Time (s)']], textposition='outside'
    ))
    fig_time.update_layout(title="Training Time (Lower is Better)", template='plotly_dark',
                           yaxis_title="Seconds", height=400)
    st.plotly_chart(fig_time, use_container_width=True)

    # ── Console Summary ──────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("       ⚡ MODEL COMPARISON SUMMARY")
    print("="*60)
    print(f"IQR: {iqr:.4f} kWh | Outlier Accuracy: {outlier_accuracy:.2f}%")
    print("-"*60)
    print(metrics_df.to_string())
    print(f"\n🏆 Best Model (R²): {best_model} — R² = {best_r2:.4f}")
    print("="*60 + "\n")

except Exception as e:
    st.error(f"Error: {e}")
    st.info("Check data file or preprocessing logic.")
