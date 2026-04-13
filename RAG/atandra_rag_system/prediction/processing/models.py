import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, List, Optional, Tuple
from ..schemas.prediction import PredictionParams, PredictionResult
try:
    from sklearn.linear_model import LinearRegression
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
except ImportError:
    # Error will be raised by parser if dependencies are not installed
    pass

logger = logging.getLogger(__name__)

def run_prediction_pipeline(
    params: PredictionParams, 
    df: pd.DataFrame
) -> PredictionResult:
    """
    Orchestrates the prediction based on the task type and data sufficiency.
    """
    # 1. Check Sufficiency
    sufficiency, confidence = check_data_sufficiency(df, params)
    
    if sufficiency == "sparse":
        return PredictionResult(
            status="error",
            message="Not enough data to make a reliable prediction.",
            task_type=params.task_type,
            interpreted_query=params.interpreted_query,
            predictions=[],
            historical_data=df.to_dict(orient="records") if not df.empty else [],
            confidence_level="low",
            explanation="The dataset for this specific request is too sparse even for fallback estimates (fewer than 5 historical records found).",
            chart_config={"type": params.chart_type}
        )
    
    # 2. Model Routing
    if params.task_type == "forecast":
        return run_forecast(params, df, confidence)
    elif params.task_type == "classification":
        return run_classification(params, df, confidence)
    else: # Default: regression
        return run_regression(params, df, confidence)

def check_data_sufficiency(df: pd.DataFrame, params: PredictionParams) -> Tuple[str, str]:
    """
    Determines if data is sufficient, weak, or sparse.
    Returns (sufficiency_level, confidence_level).
    """
    org_id = params.filters.get("org_id", "Unknown")
    if df.empty or len(df) < 5:
        logger.warning(f"Sparse data found: {len(df)} records for Org {org_id}")
        return "sparse", "low"
    
    if len(df) < 20: 
        return "weak", "fallback"
        
    return "sufficient", "high"

def run_forecast(params: PredictionParams, df: pd.DataFrame, confidence: str) -> PredictionResult:
    """
    Time-series forecasting using Exponential Smoothing or Linear Regression trend.
    """
    # Prepare data (e.g., aggregate by month/day)
    df['date'] = pd.to_datetime(df['date'])
    ts_data = df.groupby('date')['value'].sum().reset_index()
    ts_data = ts_data.sort_values('date')
    
    # Deterministic Forecast (Simple implementation for demo)
    # Using Linear Trend if data is weak, else Holt-Winters
    if confidence == "fallback" or len(ts_data) < 10:
        # Simple Linear Trend
        X = np.arange(len(ts_data)).reshape(-1, 1)
        y = ts_data['value'].values
        model = LinearRegression().fit(X, y)
        
        horizon = int(params.horizon)
        future_X = np.arange(len(ts_data), len(ts_data) + horizon).reshape(-1, 1)
        forecast_vals = model.predict(future_X)
        
        last_date = ts_data['date'].max()
        dates = [last_date + pd.Timedelta(days=i+1) for i in range(horizon)]
        
        predictions = [{"date": d.isoformat(), "value": float(v)} for d, v in zip(dates, forecast_vals)]
        explanation = "Forecasted using a linear trend based on limited historical data."
    else:
        # Holt-Winters Exponential Smoothing
        try:
            model = ExponentialSmoothing(
                ts_data['value'], 
                trend='add', 
                seasonal=None
            ).fit()
            forecast_vals = model.forecast(int(params.horizon))
            
            last_date = ts_data['date'].max()
            dates = [last_date + pd.Timedelta(days=i+1) for i in range(int(params.horizon))]
            
            predictions = [{"date": d.isoformat(), "value": float(v)} for d, v in zip(dates, forecast_vals)]
            explanation = "Forecasted using Triple Exponential Smoothing (Holt-Winters) based on robust historical trends."
        except:
            # Fallback to linear
            return run_forecast(params, df, "fallback")

    # Handle grouping (Top Entity detection)
    top_entity_note = ""
    if 'group' in df.columns:
        top_group = df.groupby('group')['value'].sum().idxmax()
        top_entity_note = f" The leading contributor is {top_group}."

    return PredictionResult(
        task_type="forecast",
        interpreted_query=params.interpreted_query,
        predictions=predictions,
        historical_data=ts_data.to_dict(orient="records"),
        confidence_level=confidence,
        explanation=explanation + top_entity_note,
        chart_config={"type": "line", "x": "date", "y": "value"},
        metadata={
            "model_name": "Triple Exponential Smoothing (Holt-Winters)" if confidence != "fallback" else "Linear Regression Trend",
            "sufficiency_score": len(ts_data),
            "top_entity": top_group if 'group' in df.columns else None
        }
    )

def run_classification(params: PredictionParams, df: pd.DataFrame, confidence: str) -> PredictionResult:
    """
    Predicting likelihood (e.g., Lead Conversion).
    """
    # Simple probability-based classification (deterministic)
    # Group by the status or some category to find mean conversion
    mean_val = df['value'].mean()
    
    predictions = [{"label": "Probable Likelihood", "value": float(mean_val) * 100}]
    explanation = f"Estimated conversion likelihood based on {len(df)} historical records."
    
    if confidence == "fallback":
        explanation += " (Lower confidence estimate due to small sample size)"
        
    return PredictionResult(
        task_type="classification",
        interpreted_query=params.interpreted_query,
        predictions=predictions,
        historical_data=[], # Don't need full hist for this
        confidence_level=confidence,
        explanation=explanation,
        chart_config={"type": "gauge"},
        metadata={
            "model_name": "Probability-based Classifier",
            "sufficiency_score": len(df),
            "top_group": df.groupby('group')['value'].mean().idxmax() if 'group' in df.columns else None
        }
    )

def run_regression(params: PredictionParams, df: pd.DataFrame, confidence: str) -> PredictionResult:
    """
    Predicting numerical value (e.g., Expected Order Value).
    """
    # Handle grouping for 'who/which/wise' questions
    if 'group' in df.columns:
        group_data = df.groupby('group')['value'].sum().sort_values(ascending=False)
        top_group = group_data.idxmax()
        
        # Return a breakdown of all entities for the "wise" request
        predictions = [
            {"label": str(name), "value": float(val)} 
            for name, val in group_data.items()
        ]
        
        explanation = f"Based on historical performance, {top_group} leads the category with a total of {group_data.max():,.2f}. This breakdown shows the predicted performance across all identified groups."
    else:
        avg_val = df['value'].mean()
        predictions = [{"label": "Estimated Prediction", "value": float(avg_val)}]
        explanation = f"Average value derived from historical data."
    
    return PredictionResult(
        task_type="regression",
        interpreted_query=params.interpreted_query,
        predictions=predictions,
        historical_data=[],
        confidence_level=confidence,
        explanation=explanation,
        chart_config={"type": "metric"},
        metadata={
            "model_name": "Mean-Trend Regression",
            "sufficiency_score": len(df),
            "group_by": params.group_by
        }
    )
