import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import lightgbm as lgb
import os

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(page_title="LightGBM Forecasting Evaluation (80/20 Split)", layout="wide")
st.title("🌳 LightGBM Energy Consumption Forecasting")
st.markdown(
    "Evaluating a **LightGBM (Gradient Boosting)** model performance. "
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

# ── Main Flow ────────────────────────────────────────────────────────────────
try:
    df, iqr, outliers_count, outlier_accuracy = load_and_preprocess()
    
    # Feature Engineering for LightGBM
    features = [
        'hour_sin', 'hour_cos', 
        'dow_sin', 'dow_cos', 
        'is_business_hr', 'is_weekend'
    ]
    
    # Lag features
    df['lag_1'] = df['y'].shift(1)
    df['lag_2'] = df['y'].shift(2)
    df['lag_24'] = df['y'].shift(24)
    df['rolling_mean_24'] = df['y'].shift(1).rolling(window=24).mean()
    
    df = df.dropna().reset_index(drop=True)
    
    model_features = features + ['lag_1', 'lag_2', 'lag_24', 'rolling_mean_24']
    X = df[model_features]
    y = df['y']
    
    # 80/20 Split
    n = len(X)
    split_idx = int(n * 0.8)
    
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    test_dates = df['ds'].iloc[split_idx:].reset_index(drop=True)
    
    @st.cache_resource
    def train_lgbm(_X_train, _y_train):
        # Hyperparameters for time-series forecasting with LightGBM
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': 42
        }
        
        train_data = lgb.Dataset(_X_train, label=_y_train)
        model = lgb.train(params, train_data, num_boost_round=1000)
        return model

    with st.spinner("Training LightGBM Model (1000 rounds)..."):
        model = train_lgbm(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_pred = np.maximum(y_pred, 0) # Constraint: Consumption cannot be negative
    y_actual = y_test.values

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
    st.subheader("📈 Comparative Analysis: LightGBM (80/20 Split)")
    
    # Prepare data for plotting
    train_dates = df['ds'].iloc[:split_idx].reset_index(drop=True)
    train_actuals = df['y'].iloc[:split_idx].reset_index(drop=True)

    fig = go.Figure()

    fig.add_trace(go.Scatter(x=train_dates, y=train_actuals, name="Training Data (80%)", line=dict(color='#636EFA', width=1.5)))
    fig.add_trace(go.Scatter(x=test_dates, y=y_actual, name="Actual Test Data (20%)", line=dict(color='#00CC96', width=2)))
    fig.add_trace(go.Scatter(x=test_dates, y=y_pred, name="Predicted (LightGBM)", line=dict(color='#FFA15A', width=2)))

    fig.update_layout(
        xaxis_title="Date and Time", yaxis_title="Energy Consumption (kWh)",
        hovermode='x unified', template='plotly_dark', height=600,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Metrics Display ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🎯 LightGBM Performance Metrics")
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

    with st.expander("📊 Feature Importance (Gain)"):
        importance = model.feature_importance(importance_type='gain')
        feat_imp_df = pd.DataFrame({'Feature': model_features, 'Importance': importance}).sort_values('Importance', ascending=True)
        
        imp_fig = go.Figure(go.Bar(
            x=feat_imp_df['Importance'],
            y=feat_imp_df['Feature'],
            orientation='h',
            marker=dict(color='#FFA15A')
        ))
        imp_fig.update_layout(title="LightGBM Feature Importance", template='plotly_dark')
        st.plotly_chart(imp_fig, use_container_width=True)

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
    print(f"\n--- LightGBM Evaluation Metrics ---")
    print(f"IQR: {metrics['IQR']:.4f}, Outlier Accuracy: {metrics['Outlier Accuracy']:.2f}%")
    print(f"MAE: {metrics['MAE']:.4f}, RMSE: {metrics['RMSE']:.4f}, R2: {metrics['R2']:.4f}")

except Exception as e:
    st.error(f"Error: {e}")
    st.info("Check data file or preprocessing logic.")
