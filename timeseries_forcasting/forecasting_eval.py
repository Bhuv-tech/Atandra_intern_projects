import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(page_title="Forecasting Evaluation (80/20 Split)", layout="wide")
st.title("⚡ AC Energy Consumption Forecasting")
st.markdown(
    "Evaluating model performance by training on the first **80%** of data "
    "and testing on the remaining **20%**."
)

# ── Helpers ──────────────────────────────────────────────────────────────────
def safe_mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true != 0
    if not np.any(mask):
        return float('nan')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def add_regressors(df):
    df = df.copy()
    df['hour']           = df['ds'].dt.hour
    df['day_of_week']    = df['ds'].dt.dayofweek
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

def build_model():
    m = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=True,
        changepoint_prior_scale=0.15,
        seasonality_mode='additive',
    )
    m.add_seasonality(name='hourly', period=1, fourier_order=8)
    m.add_regressor('hour')
    m.add_regressor('day_of_week')
    m.add_regressor('is_business_hr')
    m.add_regressor('is_weekend')
    m.add_country_holidays(country_name='IN')
    return m

@st.cache_data
def run_evaluation():
    # ── Load & Parse ──────────────────────────────────────────────────────────
    file_path = 'HISTORICAL FLEXI DATA GRID (3).xlsx'
    raw = pd.read_excel(file_path)
    raw['ds'] = pd.to_datetime(raw['Date'], format='%d-%b-%y %H:%M')
    raw['y'] = pd.to_numeric(raw['ENERGY CONSUMPTION'], errors='coerce')
    
    # Basic Cleaning
    raw.loc[raw['y'].abs() > 4000, 'y'] = np.nan
    raw['y'] = raw['y'].interpolate().fillna(0)
    raw.loc[raw['y'] < 0, 'y'] = 0
    raw = raw[['ds', 'y']].sort_values('ds').reset_index(drop=True)

    # Reindex for continuous hourly freq
    full_range = pd.date_range(start=raw['ds'].min(), end=raw['ds'].max(), freq='h')
    raw =(raw.set_index('ds').reindex(full_range).rename_axis('ds').reset_index())
    raw['y'] = pd.to_numeric(raw['y'], errors='coerce').fillna(0)

    # Outlier Removal & Regressors
    raw, iqr, outliers_count, outlier_accuracy = remove_outliers(raw, col='y', factor=2.5)
    raw = add_regressors(raw)
    raw = raw.dropna(subset=['y']).reset_index(drop=True)

    # ── 80/20 Chronological Split ──────────────────────────────────────────
    n = len(raw)
    split_idx = int(n * 0.8)
    
    train_df = raw.iloc[:split_idx].copy()
    test_df  = raw.iloc[split_idx:].copy()

    # ── Train & Predict ─────────────────────────────────────────────────────
    model = build_model()
    model.fit(train_df)
    
    # Predict on the test period
    forecast = model.predict(test_df)
    
    # Non-negative constraint
    for col in ['yhat', 'yhat_lower', 'yhat_upper']:
        forecast[col] = forecast[col].clip(lower=0)

    # Metrics
    y_true = test_df['y'].values
    y_pred = forecast['yhat'].values
    
    metrics = {
        'MAE':  mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAPE': safe_mape(y_true, y_pred),
        'R2':   r2_score(y_true, y_pred)
    }

    # ── Advanced Diagnostics (Cross-Validation) ──────────────────────────────
    try:
        df_cv = cross_validation(model, initial='14 days', period='3 days', horizon='7 days', parallel="threads")
        # Clip negative predictions in CV for consistency
        for col in ['yhat', 'yhat_lower', 'yhat_upper']:
            df_cv[col] = df_cv[col].clip(lower=0)
        df_p  = performance_metrics(df_cv)
        cv_metrics = {
            'MAE':  df_p['mae'].mean(),
            'RMSE': df_p['rmse'].mean(),
            'MAPE': df_p['mape'].mean() * 100, # convert to %
        }
    except Exception as cv_e:
        st.warning(f"Cross-validation skipped: {cv_e}")
        cv_metrics = None

    return raw, forecast, metrics, test_df, cv_metrics, iqr, outliers_count, outlier_accuracy

try:
    with st.spinner("Processing 80/20 Split Evaluation (including cross-validation)..."):
        historical_df, forecast, metrics, eval_table, cv_metrics, iqr, outliers_count, outlier_accuracy = run_evaluation()

    # Create dummy variable for chart consistency (reusing train part)
    train_df = historical_df.iloc[:int(len(historical_df) * 0.8)]
    test_df = eval_table # The test portion returned as eval_table

    # ── Comparison Chart ──────────────────────────────────────────────────────
    st.subheader("📈 Comparative Analysis: Train vs Test")
    fig = go.Figure()

    # Train Data
    fig.add_trace(go.Scatter(
        x=train_df['ds'], y=train_df['y'],
        name="Training Data (80%)",
        line=dict(color='#636EFA', width=1.5),
        mode='lines'
    ))

    # Test Actual
    fig.add_trace(go.Scatter(
        x=test_df['ds'], y=test_df['y'],
        name="Actual Test Data (20%)",
        line=dict(color='#00CC96', width=2),
        mode='lines'
    ))

    # Test Predicted
    fig.add_trace(go.Scatter(
        x=forecast['ds'], y=forecast['yhat'],
        name="Predicted (on Test Data)",
        line=dict(color='#EF553B', width=2),
        mode='lines'
    ))

    # Confidence Interval for Test Prediction
    fig.add_trace(go.Scatter(
        x=forecast['ds'].tolist() + forecast['ds'].tolist()[::-1],
        y=forecast['yhat_upper'].tolist() + forecast['yhat_lower'].tolist()[::-1],
        fill='toself',
        fillcolor='rgba(239, 85, 59, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo='skip',
        showlegend=False,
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
    c1.metric("Interquartile Range (IQR)", f"{iqr:.4f} kWh")
    c2.metric("Outliers Removed", f"{outliers_count}")
    c3.metric("Outlier Removal Accuracy", f"{outlier_accuracy:.2f}%")

    if cv_metrics:
        with st.expander("🔬 View Robust Cross-Validation Diagnostics"):
            st.write("Cross-validation evaluates the model across multiple windowed 'cutoffs' during the 80% training period.")
            c1, c2, c3 = st.columns(3)
            c1.metric("CV Avg MAE",  f"{cv_metrics['MAE']:.4f} kWh")
            c2.metric("CV Avg RMSE", f"{cv_metrics['RMSE']:.4f} kWh")
            c3.metric("CV Avg MAPE", f"{cv_metrics['MAPE']:.4f} %")
            st.caption("CV settings: 14 days initial, 3 day period, 7 days horizon.")

    st.info("💡 **Note on Metrics:** When actual consumption is near zero, even small absolute errors (kWh) "
            "can result in very high percentage errors (MAPE). In these cases, focus on **MAE** for a fairer "
            "assessment of model performance.")

    # ── Data Table ──────────────────────────────────────────────────────────
    st.markdown("---")
    cols = st.columns(2)
    with cols[0]:
        st.write("**Split Summary:**")
        st.write(f"- Total Rows: {len(train_df) + len(test_df)}")
        st.write(f"- Train Rows: {len(train_df)} ({train_df['ds'].min().date()} to {train_df['ds'].max().date()})")
        st.write(f"- Test Rows: {len(test_df)} ({test_df['ds'].min().date()} to {test_df['ds'].max().date()})")
    
    with cols[1]:
        st.write("**Data Range info:**")
        st.caption(f"Train: {train_df['ds'].min().date()} to {train_df['ds'].max().strftime('%b %d %H:%M')}")
        st.caption(f"Test:  {test_df['ds'].min().strftime('%b %d %H:%M')} to {test_df['ds'].max().strftime('%b %d %H:%M')}")

    # ── Test Result Table (Always Visible) ──────────────────────────────────
    st.markdown("### 🔍 Actual vs Predicted (Validation Period — Last 20%)")
    results = pd.DataFrame({
        'Date': test_df['ds'].values,
        'Actual (kWh)': test_df['y'].values,
        'Predicted (kWh)': forecast['yhat'].values,
        'Error (kWh)': forecast['yhat'].values - test_df['y'].values,
        'Abs Error (kWh)': np.abs(forecast['yhat'].values - test_df['y'].values),
        'Error %': ((forecast['yhat'].values - test_df['y'].values) / np.where(test_df['y'].values == 0, np.nan, test_df['y'].values)) * 100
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

    # Print to console as requested
    print(f"\n--- Prophet Evaluation Metrics (80/20 Split) ---")
    print(f"IQR: {iqr:.4f}, Outlier Accuracy: {outlier_accuracy:.2f}%")
    print(f"MAE: {metrics['MAE']:.4f}, RMSE: {metrics['RMSE']:.4f}, R2: {metrics['R2']:.4f}")
    print("----------------------------------------------------\n")

    # ── Comparison Chart (Test Details table) ────────────────────────────────
    if st.checkbox("📋 Show Test Data Comparison Table"):
        st.dataframe(
            results.rename(
                columns={'Date': 'Date', 'Actual (kWh)': 'Actual kWh',
                         'Predicted (kWh)': 'Predicted kWh'}
            ),
            use_container_width=True
        )

except Exception as e:
    st.error(f"Error: {e}")
    st.info("Check data file or preprocessing logic.")
