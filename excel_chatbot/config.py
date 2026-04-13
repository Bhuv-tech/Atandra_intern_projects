"""
Configuration file for Excel Analytics Chatbot
Customize behavior, UI, and features here
"""

# ============================================================================
# UI CONFIGURATION
# ============================================================================

UI_CONFIG = {
    "title": "📊 Excel Analytics Chatbot",
    "description": "Ask questions about your data in natural language",
    "page_icon": "📊",
    "layout": "wide",
    
    # Color scheme (gradient)
    "primary_color": "#667eea",
    "secondary_color": "#764ba2",
    
    # Chart defaults
    "chart_height": 400,
    "default_chart_type": "bar",
    
    # Dataframe display
    "max_rows_display": 20,
    "default_columns_preview": 8,
}

# ============================================================================
# ANALYTICS CONFIGURATION
# ============================================================================

ANALYTICS_CONFIG = {
    # Default values for ranking
    "default_top_n": 10,
    "ranking_agg_func": "sum",  # sum, mean, max, min
    
    # Filtering
    "filter_operators": ['>', '<', '>=', '<=', '==', '!='],
    
    # Trending
    "min_trend_points": 2,
    "date_column_keywords": ['date', 'month', 'year', 'time'],
    
    # Aggregation
    "agg_functions": {
        "sum": "sum",
        "average": "mean",
        "avg": "mean",
        "max": "max",
        "min": "min",
        "count": "count",
    },
}

# ============================================================================
# QUERY DETECTION CONFIGURATION
# ============================================================================

QUERY_KEYWORDS = {
    "overview": [
        "overview", "summary", "statistics", "describe", 
        "what is", "how much", "tell me about", "info", "show me",
        "details of", "describe", "provide analytics for"
    ],
    "ranking": [
        "rank", "ranking", "top", "highest", "lowest", "best", "worst",
        "leader", "sort", "by amount", "order by", "top 10"
    ],
    "trending": [
        "trend", "trending", "over time", "month", "year", "growth",
        "change", "progression", "time series", "evolution", "history"
    ],
    "filtering": [
        "filter", "filtering", "where", "which", "more than",
        "less than", "greater", "equal to", "between"
    ],
    "comparison": [
        "compare", "comparison", "vs", "versus", "different from",
        "compared to", "against", "between", "like"
    ],
    "distribution": [
        "distribution", "breakdown", "segment", "pie", "split",
        "proportion", "percentage", "share"
    ],
    "specific_sum": [
        "sum", "total of", "sum of", "how much for", "add up"
    ]
}

# ============================================================================
# CHART CONFIGURATION
# ============================================================================

CHART_CONFIG = {
    "bar": {
        "name": "Bar Chart",
        "icon": "📊",
        "description": "Best for comparing values",
        "use_cases": ["ranking", "comparison", "distribution"]
    },
    "line": {
        "name": "Line Chart",
        "icon": "📈",
        "description": "Best for trends over time",
        "use_cases": ["trending"]
    },
    "pie": {
        "name": "Pie Chart",
        "icon": "🥧",
        "description": "Best for distributions",
        "use_cases": ["distribution"]
    },
    "scatter": {
        "name": "Scatter Plot",
        "icon": "📍",
        "description": "Best for correlations",
        "use_cases": ["comparison"]
    },
}

# ============================================================================
# DATA CLEANING CONFIGURATION
# ============================================================================

DATA_CLEANING = {
    "remove_empty_rows": True,
    "strip_whitespace": True,
    "infer_dtypes": True,
    "numeric_threshold": 0.5,  # % of non-null numeric values to convert column
}

# ============================================================================
# EXPORT CONFIGURATION
# ============================================================================

EXPORT_CONFIG = {
    "formats": ["CSV", "Excel", "PNG"],
    "default_format": "CSV",
    "max_export_rows": 100000,
    "excel_sheet_name": "Results",
}

# ============================================================================
# FEATURE FLAGS
# ============================================================================

FEATURES = {
    "show_chat_history": True,
    "show_quick_actions": True,
    "show_suggestions": True,
    "enable_export": True,
    "enable_charts": True,
    "enable_filtering": True,
    "enable_trend_analysis": True,
    "multi_sheet_support": True,
    "auto_type_detection": True,
    "anomaly_detection": False,  # Experimental
    "llm_explanations": True,   # Requires Ollama
}

# ============================================================================
# QUICK SUGGESTIONS
# ============================================================================

QUICK_ACTIONS = [
    ("📊 Overview", "Show overview"),
    ("📈 Ranking", "Rank by top values"),
    ("📉 Trending", "Show trend over time"),
    ("🔍 Filtering", "Filter data"),
    ("⚖️ Comparison", "Compare options"),
    ("🍰 Distribution", "Show distribution"),
]

# ============================================================================
# ERROR MESSAGES
# ============================================================================

ERROR_MESSAGES = {
    "no_file": "👈 Please upload a file to get started",
    "invalid_file": "❌ Unable to load file. Ensure it's a valid Excel or CSV file.",
    "no_columns": "❌ No numeric columns found for this operation",
    "invalid_filter": "❌ Could not parse filter criteria",
    "query_error": "❌ Error processing query",
    "export_error": "❌ Error exporting data",
}

# ============================================================================
# SUCCESS MESSAGES
# ============================================================================

SUCCESS_MESSAGES = {
    "file_loaded": "✅ File loaded successfully!",
    "query_processed": "✅ Query processed",
    "export_ready": "✅ Ready to download",
}

# ============================================================================
# COLUMN DETECTION PATTERNS
# ============================================================================

COLUMN_PATTERNS = {
    "date": r"(date|time|month|year|timestamp|period)",
    "amount": r"(amount|total|revenue|sales|price|cost|value)",
    "quantity": r"(qty|quantity|count|units|pieces)",
    "category": r"(branch|region|category|type|segment|group|department)",
    "discount": r"(discount|reduction|rebate|deduction)",
}

# ============================================================================
# DEFAULTS
# ============================================================================

DEFAULTS = {
    "language": "en",
    "timezone": "UTC",
    "decimal_places": 2,
    "thousands_separator": ",",
    "date_format": "%Y-%m-%d",
    "session_timeout": 3600,  # seconds
}

# ============================================================================
# LOGGING
# ============================================================================

LOGGING = {
    "level": "INFO",  # DEBUG, INFO, WARNING, ERROR
    "log_queries": True,
    "log_errors": True,
    "log_file": "chatbot.log",
}

# ============================================================================
# PERFORMANCE
# ============================================================================

PERFORMANCE = {
    "cache_uploaded_files": True,
    "cache_duration": 3600,  # seconds
    "max_dataframe_size": 1000000,  # rows
    "sample_size_for_large_files": 10000,  # rows
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_config(section: str, key: str, default=None):
    """Get configuration value by section and key"""
    sections = {
        "ui": UI_CONFIG,
        "analytics": ANALYTICS_CONFIG,
        "query": QUERY_KEYWORDS,
        "chart": CHART_CONFIG,
        "export": EXPORT_CONFIG,
        "features": FEATURES,
        "errors": ERROR_MESSAGES,
        "success": SUCCESS_MESSAGES,
        "defaults": DEFAULTS,
        "logging": LOGGING,
        "performance": PERFORMANCE,
    }
    
    section_config = sections.get(section.lower(), {})
    return section_config.get(key, default)


def is_feature_enabled(feature_name: str) -> bool:
    """Check if a feature is enabled"""
    return FEATURES.get(feature_name, False)


def get_all_keywords(query_type: str) -> list:
    """Get all keywords for a query type"""
    return QUERY_KEYWORDS.get(query_type.lower(), [])
