import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(page_title="Energy Consumption Forecasting", layout="wide")
st.title("⚡ AC Energy Consumption Forecasting")
st.markdown(
    "Predicting **Hourly Energy Consumption** for **October 2nd to November 1st** "
    "based on cleaned historical data (Sept 1st to Oct 1st)."
)

# ── Helper: Safe MAPE (avoids division-by-zero on zero actuals) ───────────────
def safe_mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    mask = y_true != 0
    if not np.any(mask):
        return float('nan')
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# ── Helper: Add time-based regressors ─────────────────────────────────────────
def add_regressors(df):
    df = df.copy()
    df['hour']           = df['ds'].dt.hour
    df['day_of_week']    = df['ds'].dt.dayofweek
    df['is_business_hr'] = ((df['hour'] >= 8) & (df['hour'] <= 18)).astype(int)
    df['is_weekend']     = (df['day_of_week'] >= 5).astype(int)
    return df

# ── Helper: Remove outliers using IQR ─────────────────────────────────────────
def remove_outliers(df, col='y', factor=2.5):
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - factor * iqr, q3 + factor * iqr
    return df[(df[col] >= lower) & (df[col] <= upper)].copy()

# ── Build + fit a Prophet model with all enhancements ─────────────────────────
def build_model():
    m = Prophet(
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=True,
        changepoint_prior_scale=0.15,  # Increased for better trend flexibility
        seasonality_mode='additive',
    )
    # Custom hourly seasonality (period=1 day, fourier_order=8)
    m.add_seasonality(name='hourly', period=1, fourier_order=8)
    # Time-based regressors
    m.add_regressor('hour')
    m.add_regressor('day_of_week')
    m.add_regressor('is_business_hr')
    m.add_regressor('is_weekend')
    # Add India holidays for better spike handling
    m.add_country_holidays(country_name='IN')
    return m

@st.cache_data
def load_and_forecast():
    # ── Load & Parse ──────────────────────────────────────────────────────────
    file_path = 'HISTORICAL FLEXI DATA GRID (3).xlsx'
    raw = pd.read_excel(file_path)

    # Ensure correct ds (datetime) format
    raw['ds'] = pd.to_datetime(raw['Date'], format='%d-%b-%y %H:%M')
    
    # ── Data Cleaning & Prep ────────────────────────────────────────────────
    # We detected massive anomalies in 'ENERGY CONSUMPTION' on Sep 24th 
    # due to a sensor reset (-4027.46 and 4027.48). 
    # We clip these to a reasonable max (e.g. 50 kWh) to avoid skewing Prophet.
    raw['y'] = raw['ENERGY CONSUMPTION'].astype(float)
    
    # Identify and clip anomalies
    # Typically energy consumption doesn't jump by 4000+ in an hour here
    raw.loc[raw['y'].abs() > 4000, 'y'] = np.nan
    raw['y'] = raw['y'].interpolate().fillna(0)
    
    # Clip any accidental negative values to 0
    raw.loc[raw['y'] < 0, 'y'] = 0

    # Keep target columns
    raw = raw[['ds', 'y']].sort_values('ds').reset_index(drop=True)

    # Set proper hourly frequency — reindex to fill any missing hours
    full_range = pd.date_range(start=raw['ds'].min(), end=raw['ds'].max(), freq='h')
    raw = (raw.set_index('ds')
               .reindex(full_range)
               .rename_axis('ds')
               .reset_index())
    raw['y'] = pd.to_numeric(raw['y'], errors='coerce').fillna(0)

    # Remove outliers (using a slightly tighter factor now that we have deltas)
    raw = remove_outliers(raw, col='y', factor=3.0)

    # Add time regressors
    raw = add_regressors(raw)

    # Drop any remaining NaNs
    raw = raw.dropna(subset=['y']).reset_index(drop=True)

    # ── Train / Test Split for Accuracy Metrics (last 7 days = test) ─────────
    split_point = len(raw) - 168
    train_df = raw.iloc[:split_point].copy()
    test_df  = raw.iloc[split_point:].copy()

    eval_model = build_model()
    eval_model.fit(train_df)
    eval_forecast = eval_model.predict(test_df)
    
    # Clip negative predictions to 0 for evaluation
    for col in ['yhat', 'yhat_lower', 'yhat_upper']:
        eval_forecast[col] = eval_forecast[col].clip(lower=0)

    y_true = test_df['y'].values
    y_pred = eval_forecast['yhat'].values

    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = safe_mape(y_true, y_pred)           # ← safe version
    r2   = r2_score(y_true, y_pred)

    metrics = {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}

    eval_table = pd.DataFrame({
        'Date':            test_df['ds'].values,
        'Actual (kWh)':    y_true,
        'Predicted (kWh)': y_pred,
        'Error (kWh)':     y_pred - y_true,
        'Abs Error (kWh)': np.abs(y_pred - y_true),
        'Error %':         ((y_pred - y_true) / np.where(y_true == 0, np.nan, y_true)) * 100,
    })

    # ── Full Model on all data → future forecast ──────────────────────────────
    full_model = build_model()
    full_model.fit(raw)

    # Future dataframe with proper hourly freq + regressors
    last_ds  = raw['ds'].max()
    future_ds = pd.date_range(start=last_ds + pd.Timedelta(hours=1),
                              end='2025-11-01 23:00:00', freq='h')
    future = pd.DataFrame({'ds': future_ds})
    future = add_regressors(future)

    # Include historical rows too (for in-sample fit on the graph)
    hist_future = raw[['ds', 'hour', 'day_of_week', 'is_business_hr', 'is_weekend']].copy()
    combined_future = pd.concat([hist_future, future], ignore_index=True)

    forecast = full_model.predict(combined_future)
    
    # Clip negative predictions to 0 for final forecast
    for col in ['yhat', 'yhat_lower', 'yhat_upper']:
        forecast[col] = forecast[col].clip(lower=0)

    # ── Advanced Diagnostics (Cross-Validation) ──────────────────────────────
    # Using 14 days initial, 7 days horizon for a ~30 day dataset
    try:
        df_cv = cross_validation(full_model, initial='14 days', period='3 days', horizon='7 days', parallel="threads")
        df_p  = performance_metrics(df_cv)
        cv_metrics = {
            'MAE':  df_p['mae'].mean(),
            'RMSE': df_p['rmse'].mean(),
            'MAPE': df_p['mape'].mean() * 100, # convert to %
        }
    except Exception as cv_e:
        st.warning(f"Cross-validation skipped: {cv_e}")
        cv_metrics = None

    return raw, forecast, metrics, eval_table, cv_metrics
    

# ── Main App ─────────────────────────────────────────────────────────────────
try:
    with st.spinner("Training model and generating forecast (including cross-validation)..."):
        historical_df, forecast, metrics, eval_table, cv_metrics = load_and_forecast()

    # Restore original column name for display
    historical_df_display = historical_df.rename(columns={'ds': 'Date', 'y': 'Hourly Consumption (kWh)'})

    # Filter forecast → Oct 2 to Nov 1
    mask_pred = (forecast['ds'] >= '2025-10-02') & (forecast['ds'] <= '2025-11-01 23:59:59')
    prediction_df = forecast.loc[mask_pred].copy()

    # ── Chart ─────────────────────────────────────────────────────────────────
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=historical_df_display['Date'],
        y=historical_df_display['Hourly Consumption (kWh)'],
        name="Historical (Cleaned)",
        line=dict(color='#00CC96', width=2),
        mode='lines'
    ))

    fig.add_trace(go.Scatter(
        x=prediction_df['ds'],
        y=prediction_df['yhat'],
        name="Predicted (Oct 2 – Nov 1)",
        line=dict(color='#EF553B', width=2),
        mode='lines'
    ))

    fig.add_trace(go.Scatter(
        x=prediction_df['ds'].tolist() + prediction_df['ds'].tolist()[::-1],
        y=prediction_df['yhat_upper'].tolist() + prediction_df['yhat_lower'].tolist()[::-1],
        fill='toself',
        fillcolor='rgba(239, 85, 59, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo='skip',
        showlegend=False,
    ))

    fig.update_layout(
        title="AC Energy Consumption: Historical vs Predicted",
        xaxis_title="Date and Time",
        yaxis_title="Energy Consumption (kWh)",
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
        hovermode='x unified',
        template='plotly_dark',
        height=600,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Forecast Summary ──────────────────────────────────────────────────────
    st.subheader("📊 Forecast Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Avg Hist. Hourly Cons.", f"{historical_df_display['Hourly Consumption (kWh)'].mean():.2f} kWh")
    c2.metric("Avg Pred. Hourly Cons.",  f"{prediction_df['yhat'].mean():.2f} kWh")
    c3.metric("Max Pred. Hourly Cons.",  f"{prediction_df['yhat'].max():.2f} kWh")

    # ── Model Accuracy Metrics ────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("🎯 Model Accuracy Metrics")
    st.caption("Standard split (last 7 days) and Cross-Validation (multiple windows)")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE",  f"{metrics['MAE']:.4f} kWh")
    m2.metric("RMSE", f"{metrics['RMSE']:.4f} kWh")
    m3.metric("MAPE", f"{metrics['MAPE']:.4f} %")
    m4.metric("R²",   f"{metrics['R2']:.4f}")

    if cv_metrics:
        with st.expander("🔬 View Robust Cross-Validation Diagnostics"):
            st.write("Cross-validation evaluates the model across multiple windowed 'cutoffs' for more stable metrics.")
            c1, c2, c3 = st.columns(3)
            c1.metric("CV Avg MAE",  f"{cv_metrics['MAE']:.4f} kWh")
            c2.metric("CV Avg RMSE", f"{cv_metrics['RMSE']:.4f} kWh")
            c3.metric("CV Avg MAPE", f"{cv_metrics['MAPE']:.4f} %")
            st.caption("CV settings: 14 days initial, 3 day period, 7 days horizon.")

    st.info("💡 **Note on Metrics:** When actual consumption is near zero, even small absolute errors (kWh) "
            "can result in very high percentage errors (MAPE). In these cases, focus on **MAE** for a fairer "
            "assessment of model performance.")

    # ── Evaluation Table (Always Visible) ───────────────────────────────────
    st.markdown("### 🔍 Actual vs Predicted (Test Period — Last 7 Days of Sept)")
    st.dataframe(
        eval_table.style.format({
            'Actual (kWh)':    '{:.2f}',
            'Predicted (kWh)': '{:.2f}',
            'Error (kWh)':     '{:.2f}',
            'Abs Error (kWh)': '{:.2f}',
            'Error %':         '{:.2f}%',
        }),
        use_container_width=True
    )
    
    # Print to console as requested
    print("\n--- Evaluation Table (Last 7 Days) ---")
    print(eval_table.tail(10).to_string(index=False))
    print("\nNote: Negative 'Error (kWh)' means model underpredicted (Predicted < Actual).")
    print("--------------------------------------\n")

    # ── Forecast Details (Optional) ──────────────────────────────────────────
    if st.checkbox("📋 Show Predicted Data Table (Oct 2 – Nov 1)"):
        st.dataframe(
            prediction_df[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].rename(
                columns={'ds': 'Date', 'yhat': 'Predicted kWh',
                         'yhat_lower': 'Lower Bound', 'yhat_upper': 'Upper Bound'}
            ),
            use_container_width=True
        )

except Exception as e:
    st.error(f"An error occurred: {e}")
    st.info("Ensure the Excel file 'HISTORICAL FLEXI DATA GRID (3).xlsx' is in the current directory.")
