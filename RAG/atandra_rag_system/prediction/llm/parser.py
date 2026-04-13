import time
import json
import logging
import os
import re
from typing import Dict, Any, Optional
from google import genai
from google.api_core import exceptions
from ..schemas.prediction import PredictionParams, PredictionResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------
# Phase 0: Model Configuration
# ---------------------------------------------------------

PRIMARY_MODEL = os.getenv("GEMINI_SQL_MODEL", "gemini-2.5-flash")
FALLBACK_MODELS = [PRIMARY_MODEL, "gemini-flash-latest", "gemini-2.5-flash-lite", "gemini-2.0-flash"]

# ---------------------------------------------------------
# Schema Aware Configuration
# ---------------------------------------------------------

# ---------------------------------------------------------
# Schema & Domain Context Loaders
# ---------------------------------------------------------

def load_schema_context() -> str:
    """Loads a condensed version of the schema for the LLM."""
    try:
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        schema_path = os.path.join(root_dir, "schema_dump.json")
        if os.path.exists(schema_path):
            with open(schema_path, "r") as f:
                schema = json.load(f)
                return json.dumps(schema, indent=2)
    except Exception as e:
        logger.error(f"Failed to load schema for prediction: {e}")
    return "Schema unavailable. Use generic mapping."


def load_domain_context() -> dict:
    """Loads the domain entity lookup tables (branches, business lines, categories, users)."""
    try:
        # domain_context.json lives in prediction/ (one level up from prediction/llm/)
        pred_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ctx_path = os.path.join(pred_dir, "domain_context.json")
        if os.path.exists(ctx_path):
            with open(ctx_path, "r") as f:
                return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load domain context: {e}")
    return {}


PREDICTION_SYSTEM_PROMPT = """
You are a Natural Language Parser for a CRM Prediction Engine.
Your job is to convert a user's natural-language prediction request into a structured JSON.

TASK TYPES:
- forecast   : time-based trends and future values (use for "predict next month", "forecast next 6 months")
- regression : entity-level totals or averages (use for "who has highest", "top branch for sales")
- classification : probability / likelihood outcomes

FILTER MAPPING RULES (CRITICAL — read carefully):

The following four entity types can appear in user queries.
You MUST classify each mentioned entity into the correct filter key.

  1. BRANCHES — these are geographic or operational branch names:
     {branches_list}
     → If a user mentions any of these, set filter key as "branch" with the exact name as value.
     → Example: "Hyderabad sales" → {{"branch": "Hyderabad"}}

  2. BUSINESS LINES — these are product lines of the company:
     {business_lines_list}
     → If a user mentions any of these, set filter key as "business_line" with the exact name.
     → Example: "UPS orders" → {{"business_line": "UPS"}}

  3. PRODUCT CATEGORIES — these are product types sold:
     {categories_list}
     → If a user mentions any of these, set filter key as "product_category" with the exact name.
     → Example: "VRT product sales" → {{"product_category": "VRT"}}

  4. USERS / SALES REPS — these are CRM usernames:
     {users_list}
     → If a user mentions a specific salesperson/username, set filter key as "sales_user" with the exact name.
     → Example: "Rajesh sales performance" → {{"sales_user": "Rajesh"}}

ADDITIONAL RULES:
1. ONLY return the structured JSON. No markdown, no explanation.
2. Horizon: default=30 days. "next month"=30, "two months"=60, "six months"=180, "one year"=365.
3. Time Column: use the most appropriate date column from the schema (e.g., oan_date, invoice_date, created).
4. Target Column: MUST be numeric column or 'id' for counts.
5. Grouping: If "wise" / "who" / "which" / "top" → set group_by to the dimension column.
6. Table: choose the best table from the SCHEMA CONTEXT below.

SCHEMA CONTEXT:
{schema_context}

JSON CONTRACT:
{{
  "task_type": "forecast | classification | regression",
  "domain": "string",
  "table_name": "masterdb.table_name",
  "target_column": "actual_column_name",
  "target_column_display_name": "Friendly Name",
  "time_column": "actual_date_column",
  "filters": {{"branch": "...", "business_line": "...", "product_category": "...", "sales_user": "..."}},
  "group_by": "column_name or null",
  "horizon": 30,
  "aggregation": "day | week | month | count",
  "chart_type": "line | bar | area | table | gauge | metric",
  "interpreted_query": "Plain English summary of what we are predicting"
}}
"""


# ---------------------------------------------------------
# Phase 1: Robust Client Initialization
# ---------------------------------------------------------

def get_genai_client():
    """Returns a GenAI client, ensuring GEMINI_API_KEY is fresh."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    return genai.Client(api_key=key)

# ---------------------------------------------------------
# Phase 2: Hybrid Prediction Parser (AI First -> Deterministic Fallback)
# ---------------------------------------------------------

def parse_prediction_request(user_query: str) -> PredictionParams:
    """
    Hybrid parser: First tries AI for 'understanding', then falls back to
    Deterministic Keywords if AI hits quota (429) or invalid key (400).
    """
    client = get_genai_client()
    schema_context = load_schema_context()
    domain_ctx = load_domain_context()

    # Build entity lists for the prompt
    branches_list       = ", ".join(domain_ctx.get("branches", []))
    business_lines_list = ", ".join(domain_ctx.get("business_lines", []))
    categories_list     = ", ".join(domain_ctx.get("product_categories", []))
    users_list          = ", ".join(domain_ctx.get("users", []))

    system_prompt = PREDICTION_SYSTEM_PROMPT.format(
        schema_context=schema_context,
        branches_list=branches_list,
        business_lines_list=business_lines_list,
        categories_list=categories_list,
        users_list=users_list,
    )

    if client:
        for model_name in FALLBACK_MODELS:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_query,
                    config={
                        "system_instruction": system_prompt,
                        "temperature": 0,
                        "response_mime_type": "application/json",
                    },
                )
                data = json.loads(response.text)
                # Sanitize stray quotes in filter keys and drop empty placeholders
                if isinstance(data.get("filters"), dict):
                    data["filters"] = {
                        k.strip('"\' '): v
                        for k, v in data["filters"].items()
                        if v and str(v).strip() not in ("", "...", "null", "None")
                    }
                logger.info(f"AI Hybrid Parser success (Model: {model_name}): {data}")
                return PredictionParams(**data)
            except (exceptions.ResourceExhausted, exceptions.InvalidArgument):
                logger.warning(f"AI Hybrid Parser failed (Model: {model_name}). Trying next or fallback.")
                continue
            except Exception as e:
                logger.error(f"AI Hybrid Parser unexpected error: {e}")
                break


    # --- DETERMINISTIC FALLBACK (Regex) ---
    logger.info("Hybrid Engine: Using deterministic regex 'understanding'...")
    q_low = user_query.lower()
    
    domain = "orders"
    table_name = "masterdb.oans"
    target_column = "oan_bill_amount"
    time_column = "oan_date"
    
    if any(k in q_low for k in ["lead"]): 
        domain = "leads"
        table_name = "masterdb.lead_entries"
        target_column = "id"
        time_column = "created_by"
    elif any(k in q_low for k in ["bill", "payment", "invoice"]): 
        domain = "billing"
        table_name = "masterdb.oan_payments"
        target_column = "invoice_value"
        time_column = "invoice_date"
    elif any(k in q_low for k in ["oppo", "quote"]): 
        domain = "opportunities"
        table_name = "masterdb.sales_quotes"
        target_column = "quote_value"
        time_column = "created_at"

    task_type = "forecast"
    if any(k in q_low for k in ["likelihood", "chance", "probability", "status"]): task_type = "classification"
    elif any(k in q_low for k in ["expect", "average", "value"]): task_type = "regression"
        
    horizon = 30
    match = re.search(r"(\d+)\s*(day|month|year)", q_low)
    if match:
        val = int(match.group(1))
        unit = match.group(2)
        if "month" in unit: horizon = val * 30
        elif "year" in unit: horizon = val * 365
        else: horizon = val
    elif "next month" in q_low: horizon = 30
        
    filters = {}

    # Domain entity detection using lookup tables
    domain_ctx = load_domain_context()

    # Detect branch names
    for b in domain_ctx.get("branches", []):
        if b.lower() in q_low:
            filters["branch"] = b
            break

    # Detect business lines
    for bl in domain_ctx.get("business_lines", []):
        if bl.lower() in q_low:
            filters["business_line"] = bl
            break

    # Detect product categories
    for cat in sorted(domain_ctx.get("product_categories", []), key=len, reverse=True):
        if cat.lower() in q_low:
            filters["product_category"] = cat
            break

    # Detect 'pending' -> 'Under Entry' mapping
    if any(k in q_low for k in ["pending", "incomplete"]):
        filters["status"] = "Under Entry"

        
    return PredictionParams(
        task_type=task_type,
        domain=domain,
        table_name=table_name,
        target_column=target_column,
        target_column_display_name=domain.capitalize(),
        time_column=time_column,
        filters=filters,
        horizon=horizon,
        aggregation="day",
        chart_type="line" if task_type == "forecast" else "bar",
        interpreted_query=f"Analysis of {domain.capitalize()} (Fallback Mode) for {user_query.strip()}"
    )

# ---------------------------------------------------------
# Phase 3: AI Suggestion & Narrative
# ---------------------------------------------------------

def generate_ai_prediction_insight(result: PredictionResult, params: PredictionParams) -> str:
    """
    Generates a high-level business suggestion/insight based on the prediction results.
    """
    if result.status != "success":
        return result.explanation

    client = get_genai_client()
    if not client:
        return "Prediction analyzed. Monitor current performance against forecast targets."

    # Prepare summary for AI
    hist_avg = 0
    if result.historical_data:
        try:
            hist_avg = sum(d['value'] for d in result.historical_data) / len(result.historical_data)
        except: pass
        
    pred_avg = 0
    if result.predictions:
        try:
            pred_avg = sum(p['value'] for p in result.predictions) / len(result.predictions)
        except: pass

    trend = "improving" if pred_avg > hist_avg else "declining"
    
    prompt = f"""
    Engine analyzed {params.domain} based on "{params.interpreted_query}".
    Hist Avg: {hist_avg:.2f}, Forecast Avg: {pred_avg:.2f}, Trend: {trend}
    Give 1 short professional business suggestion. Max 1 sentence. No formatting.
    """
    
    for model_name in FALLBACK_MODELS:
        try:
            res = client.models.generate_content(model=model_name, contents=prompt)
            return res.text.strip()
        except:
            continue
            
    return f"The forecast indicates a {trend} trend in {params.domain}. Please monitor performance benchmarks."
