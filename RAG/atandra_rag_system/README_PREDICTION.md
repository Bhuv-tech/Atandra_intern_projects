# Prediction Module - AI CRM

This module provides a deterministic prediction engine integrated into the CRM RAG application.

## Features
- **Natural Language Parsing**: Convert NL requests into structured prediction parameters using Gemini.
- **Tiered Fallback Hierarchy**: Automatic fallback from Branch -> Region -> Global based on data sufficiency.
- **Trust & Transparency**: 
  - **Visible Interpreted Query**: Explicitly shows "I understood this as..." to verify user intent.
  - **Analytical Explanations**: Provides reasoning for predictions (e.g., trend-based or fallback-based).
- **Data Leakage Prevention**: Automatically filters out today's and future data to ensure model integrity.
- **Multimodal Tasks**: Support for Forecasting, Classification, and Regression.
- **Premium UI**: Integrated floating action button and side-drawer panel with React and Tailwind CSS.
- **Interactive Charts**: Responsive data visualizations using Recharts.

## Setup Instructions

### 1. Install Backend Dependencies
Ensure you have the required statistical and ML libraries:
```bash
pip install scikit-learn statsmodels
```

### 2. Environment Variables
Ensure the following variables are set in your `.env` file (already integrated with the RAG core):
- `PGHOST`, `PGPORT`, `PGDATABASE`, `PGUSER`, `PGPASSWORD`
- `GEMINI_API_KEY`

### 3. Running the Prediction Engine
The prediction routes are automatically included in the main FastAPI application (`main_app.py`). Simply start the server:
```bash
uvicorn main_app:app --reload
```

## Supported Tasks
- **Sales Forecast**: "Predict next 30 days billing for North Region"
- **Lead Performance**: "Forecast lead conversion probability for Bangalore branch"
- **Order Metrics**: "Estimate expected order value for next month"

## Tiered Fallback Logic
The system automatically evaluates data sufficiency:
- **Sufficient (>20 records)**: Standard ML model (Exponential Smoothing / Regression).
- **Weak (5-20 records)**: Fallback to parent category/region cluster logic.
- **Sparse (<5 records)**: Returns a "not enough data" result with a friendly explanation.

## Folder Structure
- `prediction/api/`: FastAPI routes
- `prediction/services/`: Orchestrator logic
- `prediction/llm/`: NL parsing via Gemini
- `prediction/db/`: PostgreSQL query builder
- `prediction/schemas/`: Pydantic data models
- `prediction/processing/`: Core ML models and fallback logic
