import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import os
import time

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(page_title="LSTM Forecasting Evaluation", layout="wide")
st.title("🚀 LSTM Energy Consumption Forecasting")
st.markdown(
    "Evaluating Deep Learning (LSTM) model performance using robust chronological evaluation."
)

# ── Sidebar: Cross-Validation Controls ───────────────────────────────────────
st.sidebar.header("🔧 Evaluation Settings")
enable_cv = st.sidebar.toggle("Enable Time Series Cross-Validation", value=False)

if enable_cv:
    n_splits = st.sidebar.slider(
        "Number of CV Folds", 
        min_value=2, max_value=10, value=3, step=1
    )
    st.sidebar.markdown(
        "Uses sequential splits to ensure models are always trained on past data "
        "and tested on future data without data leakage."
    )
else:
    n_splits = 0
    st.sidebar.markdown(
        "Using standard chronological split: **80%** training, **20%** testing."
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
        y.append(data[i + window_size, 0]) # Target is the first column (y)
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

def build_lstm_model(input_shape, lstm1_units=128, lstm2_units=128, 
                     dropout_rate=0.15, dense_units=32, learning_rate=0.01):
    """Build LSTM model with optimal hyperparameters found previously."""
    model = Sequential([
        LSTM(lstm1_units, return_sequences=True, input_shape=input_shape),
        Dropout(dropout_rate),
        LSTM(lstm2_units, return_sequences=False),
        Dropout(dropout_rate),
        Dense(dense_units, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse')
    return model

DEFAULT_PARAMS = {
    'lstm1_units':   128,
    'lstm2_units':   128,
    'dropout_rate':  0.15,
    'window_size':   24,
    'batch_size':    32,
    'learning_rate': 0.01,
    'epochs':        50,
    'dense_units':   32,
}

# ── Main Flow ────────────────────────────────────────────────────────────────
try:
    df, iqr, outliers_count, outlier_accuracy = load_and_preprocess()
    
    features = [
        'y', 
        'hour_sin', 'hour_cos', 
        'dow_sin', 'dow_cos', 
        'is_business_hr', 'is_weekend'
    ]
    
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(df[features].values)
    
    WINDOW_SIZE = DEFAULT_PARAMS['window_size']
    X, y = create_sequences(data_scaled, WINDOW_SIZE)
    
    # ── Cross-Validation Section ─────────────────────────────────────────────
    if enable_cv:
        st.markdown("---")
        st.subheader("🔄 Time Series Cross-Validation")
        st.info(f"Running **{n_splits}** cross-validation folds. "
                "This ensures the model is robust across different time periods.")
                
        cv_results = []
        progress_bar = st.progress(0, text="Starting cross-validation…")
        
        tscv = TimeSeriesSplit(n_splits=n_splits)
        fold = 1
        cv_start = time.time()
        
        for train_idx, test_idx in tscv.split(X):
            progress_bar.progress(
                (fold - 1) / n_splits,
                text=f"Training Fold {fold}/{n_splits} "
                     f"(Train size: {len(train_idx)}, Test size: {len(test_idx)})"
            )
            
            X_train_cv, X_test_cv = X[train_idx], X[test_idx]
            y_train_cv, y_test_cv = y[train_idx], y[test_idx]
            
            model_cv = build_lstm_model(
                input_shape=(WINDOW_SIZE, len(features)),
                lstm1_units=DEFAULT_PARAMS['lstm1_units'],
                lstm2_units=DEFAULT_PARAMS['lstm2_units'],
                dropout_rate=DEFAULT_PARAMS['dropout_rate'],
                dense_units=DEFAULT_PARAMS['dense_units'],
                learning_rate=DEFAULT_PARAMS['learning_rate']
            )
            
            model_cv.fit(
                X_train_cv, y_train_cv,
                epochs=DEFAULT_PARAMS['epochs'],
                batch_size=DEFAULT_PARAMS['batch_size'],
                verbose=0
            )
            
            y_pred_scaled_cv = model_cv.predict(X_test_cv, verbose=0)
            
            # Inverse scale predictions
            dummy_pred = np.zeros((len(y_pred_scaled_cv), len(features)))
            dummy_pred[:, 0] = y_pred_scaled_cv.flatten()
            y_pred_cv = scaler.inverse_transform(dummy_pred)[:, 0]
            
            # Inverse scale actuals
            dummy_test = np.zeros((len(y_test_cv), len(features)))
            dummy_test[:, 0] = y_test_cv
            y_actual_cv = scaler.inverse_transform(dummy_test)[:, 0]
            
            y_pred_cv = np.maximum(y_pred_cv, 0)
            
            mae_cv = mean_absolute_error(y_actual_cv, y_pred_cv)
            rmse_cv = np.sqrt(mean_squared_error(y_actual_cv, y_pred_cv))
            mape_cv = safe_mape(y_actual_cv, y_pred_cv)
            r2_cv = r2_score(y_actual_cv, y_pred_cv)
            
            cv_results.append({
                'Fold': fold,
                'Train Size': len(train_idx),
                'Test Size': len(test_idx),
                'MAE': mae_cv,
                'RMSE': rmse_cv,
                'MAPE': mape_cv,
                'R2': r2_cv
            })
            
            fold += 1
            
        progress_bar.progress(1.0, text="Cross-validation complete!")
        cv_time = time.time() - cv_start
        
        results_df = pd.DataFrame(cv_results)
        
        st.success(f"Cross-Validation completed in {cv_time:.1f}s")
        
        st.markdown("### 📊 Fold Metrics")
        st.dataframe(
            results_df.style.format({
                'MAE': '{:.4f}',
                'RMSE': '{:.4f}',
                'MAPE': '{:.4f}%',
                'R2': '{:.4f}'
            }).highlight_max(subset=['R2'], color='#2ECC71', axis=0)
              .highlight_min(subset=['MAE', 'RMSE', 'MAPE'], color='#2ECC71', axis=0),
            use_container_width=True
        )
        
        cv_avg_mae = results_df['MAE'].mean()
        cv_avg_rmse = results_df['RMSE'].mean()
        cv_avg_r2 = results_df['R2'].mean()
        
        st.markdown("### 📈 Average CV Performance")
        avg1, avg2, avg3 = st.columns(3)
        avg1.metric("Average MAE", f"{cv_avg_mae:.4f}")
        avg2.metric("Average RMSE", f"{cv_avg_rmse:.4f}")
        avg3.metric("Average R²", f"{cv_avg_r2:.4f}")
        
        with st.expander("📉 View Fold Progression"):
            fig_cv = go.Figure()
            fig_cv.add_trace(go.Scatter(x=results_df['Fold'], y=results_df['R2'], mode='lines+markers', name='R²'))
            fig_cv.update_layout(
                title="R² Score across Folds",
                xaxis_title="Fold",
                yaxis_title="R² Score",
                template='plotly_dark'
            )
            st.plotly_chart(fig_cv, use_container_width=True)
            
        st.markdown("---")
        st.subheader("🏅 Final Model Training (Full 80/20 Validation)")

    # ── Final Model Training & Evaluation (80/20) ────────────────────────────
    n = len(X)
    split_idx = int(n * 0.8)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    @st.cache_resource
    def train_final_model(_X_train, _y_train, _params_tuple):
        p = dict(_params_tuple)
        model = build_lstm_model(
            (p['window_size'], len(features)),
            lstm1_units=p['lstm1_units'],
            lstm2_units=p['lstm2_units'],
            dropout_rate=p['dropout_rate'],
            dense_units=p['dense_units'],
            learning_rate=p['learning_rate'],
        )
        history = model.fit(
            _X_train, _y_train, 
            epochs=p['epochs'], 
            batch_size=p['batch_size'], 
            validation_split=0.1, 
            verbose=0
        )
        return model, history.history

    params_tuple = tuple(sorted(DEFAULT_PARAMS.items()))
    
    with st.spinner(f"Training Final LSTM Model ({DEFAULT_PARAMS['epochs']} epochs)…"):
        model, history = train_final_model(X_train, y_train, params_tuple)

    # Predictions
    y_pred_scaled = model.predict(X_test, verbose=0)
    
    # Inverse Scaling
    dummy_pred = np.zeros((len(y_pred_scaled), len(features)))
    dummy_pred[:, 0] = y_pred_scaled.flatten()
    y_pred = scaler.inverse_transform(dummy_pred)[:, 0]
    
    dummy_test = np.zeros((len(y_test), len(features)))
    dummy_test[:, 0] = y_test
    y_actual = scaler.inverse_transform(dummy_test)[:, 0]
    
    # Constraints: Energy consumption cannot be negative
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

    # ── Comparison Chart ──────────────────────────────────────────────────────
    st.subheader("📈 Comparative Analysis: Train vs Test (LSTM)")
    
    test_dates = df['ds'].iloc[WINDOW_SIZE + split_idx : ].reset_index(drop=True)
    train_dates = df['ds'].iloc[:WINDOW_SIZE + split_idx].reset_index(drop=True)
    train_actuals = df['y'].iloc[:WINDOW_SIZE + split_idx].reset_index(drop=True)

    fig = go.Figure()

    # Train Data
    fig.add_trace(go.Scatter(
        x=train_dates, y=train_actuals,
        name="Training Data (80%)",
        line=dict(color='#636EFA', width=1.5),
        mode='lines'
    ))

    # Test Actual
    fig.add_trace(go.Scatter(
        x=test_dates, y=y_actual,
        name="Actual Test Data (20%)",
        line=dict(color='#00CC96', width=2),
        mode='lines'
    ))

    # Test Predicted
    fig.add_trace(go.Scatter(
        x=test_dates, y=y_pred,
        name="Predicted (on Test Data)",
        line=dict(color='#EF553B', width=2),
        mode='lines'
    ))

    fig.update_layout(
        xaxis_title="Date and Time",
        yaxis_title="Energy Consumption (kWh)",
        hovermode='x unified',
        template='plotly_dark',
        height=600,
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Metrics ─────────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🎯 Test Set Metrics (Last 20% of Data)")
    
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

    # ── Training History ───────────────────────────────────────────────────
    with st.expander("📉 View Training Loss History"):
        hist_fig = go.Figure()
        hist_fig.add_trace(go.Scatter(y=history['loss'], name='Training Loss'))
        hist_fig.add_trace(go.Scatter(y=history['val_loss'], name='Validation Loss'))
        hist_fig.update_layout(
            title="Model Loss over Epochs",
            xaxis_title="Epoch",
            yaxis_title="MSE Loss",
            template='plotly_dark'
        )
        st.plotly_chart(hist_fig, use_container_width=True)

    # ── Result Table ────────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🔍 Actual vs Predicted (Validation Period)")
    
    results = pd.DataFrame({
        'Date': test_dates,
        'Actual (kWh)': y_actual,
        'Predicted (kWh)': y_pred,
        'Error (kWh)': y_pred - y_actual,
        'Abs Error (kWh)': np.abs(y_pred - y_actual),
        'Error %': ((y_pred - y_actual) / np.where(y_actual == 0, np.nan, y_actual)) * 100
    })

    st.dataframe(
        results.style.format({
            'Actual (kWh)':    '{:.2f}',
            'Predicted (kWh)': '{:.2f}',
            'Error (kWh)':     '{:.2f}',
            'Abs Error (kWh)': '{:.2f}',
            'Error %':         '{:.2f}%',
        }),
        use_container_width=True,
        height=400
    )

    # Print summary to console
    print(f"\n--- LSTM Evaluation Metrics ---")
    print(f"IQR: {metrics['IQR']:.4f}, Outlier Accuracy: {metrics['Outlier Accuracy']:.2f}%")
    print(f"MAE: {metrics['MAE']:.4f}, RMSE: {metrics['RMSE']:.4f}, R2: {metrics['R2']:.4f}")
    if enable_cv:
        print(f"CV Avg MAE: {cv_avg_mae:.4f}, CV Avg R2: {cv_avg_r2:.4f}")
    print("---------------------------------------------\n")

except Exception as e:
    st.error(f"Error: {e}")
    st.info("Ensure training data 'HISTORICAL FLEXI DATA GRID (3).xlsx' is available.")
