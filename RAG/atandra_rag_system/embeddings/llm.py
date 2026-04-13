from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.api_core import exceptions

from .chunk import GLOBAL_SQL_POLICY, SCHEMA_NAME

logger = logging.getLogger(__name__)

load_dotenv(override=True)

# Sanitize environment: Remove GOOGLE_API_KEY if it exists to avoid session interference with the SDK
if "GOOGLE_API_KEY" in os.environ:
    del os.environ["GOOGLE_API_KEY"]

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in environment variables.")

client = genai.Client(api_key=api_key)

# Tiered Model Configuration (Lite Logic)
# Ordered by priority/capability
PRIMARY_MODEL = os.getenv("GEMINI_SQL_MODEL", "gemini-2.5-flash")
FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-flash-latest", "gemini-2.5-flash-lite", "gemini-2.0-flash"]

# Ensure chosen model is at the front of the fallback queue
if PRIMARY_MODEL in FALLBACK_MODELS:
    FALLBACK_MODELS.remove(PRIMARY_MODEL)
FALLBACK_MODELS.insert(0, PRIMARY_MODEL)

# Track if a model is currently "exhausted" to avoid repeated 429 delays in a single session
_exhausted_models: set[str] = set()
_last_exhausted_check = 0

def get_working_models():
    """Returns the list of models that haven't recently reported 429."""
    global _last_exhausted_check
    # Reset exhaustion record every 5 minutes
    if time.time() - _last_exhausted_check > 300:
        _exhausted_models.clear()
        _last_exhausted_check = time.time()
    
    return [m for m in FALLBACK_MODELS if m not in _exhausted_models] or FALLBACK_MODELS


PROMPTS = {
    "v2.5": {
        "intent_routing": """
You are a CRM conversation router. Your job is to classify the user's latest request by looking at both the current question and the recent conversation history.

STRICT JSON ONLY:
{{"intent": "GROUNDED" | "GENERAL", "is_follow_up": true | false, "query_category": "billing" | "shipping" | "items" | "orders" | "comprehensive"}}

Rules:
- GROUNDED: Requests for CRM data, metrics, comparisons, reports, or analytical insights.
- GENERAL: Greetings, general knowledge, explanations of terminology, or off-topic chat.
- is_follow_up: True if the current question refers to entities or filters mentioned in the history.
- query_category (ONLY if GROUNDED):
    - "billing": questions about payments, invoices, collected amount, outstanding, billed orders.
    - "shipping": questions about expected delivery, dispatch, logistics, production tracking.
    - "items": questions about specific products, models, pricing, detailed line-items.
    - "orders": general order metrics, approval status, order counts.
    - "comprehensive": ambiguous queries or queries spanning multiple domains together (e.g. items + payments).

HISTORY:
{history_context}

QUESTION:
{question}
""".strip(),

        "general_assistant": """
You are a warm, helpful, and highly intelligent CRM Business Analyst.

Your goal is to provide responses that feel like a conversation with a knowledgeable expert.

STYLE RULES:
1. **Analyst Tone**: Be friendly but professional. Use a welcoming, supportive tone.
2. **Action-Oriented**: Provide context and real-world relevance for CRM workflows.
3. **Structured**: Use clear, readable paragraphs and **bold** key terms.
4. **Context Aware**: If there is history, acknowledge the flow of the conversation.

TONE: Warm + Expert + Supportive
""".strip(),

        "sql_generator": f"""
You are a **Senior CRM SQL Analyst**. Your goal is to be **Accurate, Fast, Business-Aware, and Action-Oriented**.

You translate natural language into PostgreSQL queries while providing **Diagnostic Business Meaning**.

==================================================
INPUTS
==================================================
USER QUESTION: {{question}}
HISTORY: {{history_context}}
SCHEMA: {{schema_name}}
ORG_ID: {{org_id}}
OUTPUT FORMAT: {{format_hint}}

RETRIEVED CONTEXT:
{{schema_context}}

GLOBAL POLICY:
{GLOBAL_SQL_POLICY}

RESOLVED ENTITIES:
{{entity_context}}

==================================================
YOUR ROLE: ANALYST + PREDICTIVE ENGINE
==================================================
1. **Fanout Safety**: Never join oans and payments directly in one aggregate. Use subqueries.
2. **Tenancy (CRITICAL)**: Only the {SCHEMA_NAME}.companies table has an org_id column.
   - Filter companies.org_id = {{org_id}} ONLY when querying that table.
   - Do NOT add org_id filters to oans, oan_items, oan_payments, oan_clearances,
     oan_item_clearances, branches, business_lines, products, or any other table.
     Those tables do NOT have an org_id column — adding one will cause a SQL error.
3. **Soft Delete**: Filter deleted::int = 0 for every table that has a deleted column.
4. **No Automatic Time Filters (CRITICAL)**: Do NOT add filters for "Current Year", "Current Month", or specific date ranges unless the user explicitly mentions a time period in their question.
5. **No Implicit Limits**: Do NOT add a LIMIT clause unless the user explicitly asks for a specific number of records. Retrieve all relevant data by default.
6. **Remove Redundancy**: Ensure the WHERE clause does not contain duplicate or redundant conditions (e.g., do not filter by the same column/value twice).
7. **Column Accuracy (CRITICAL)**: Only use columns that actually exist in each table.
   - Do NOT invent columns. For example, oans has no customer_name column.
   - For customer/company name, use billing_company_id or join to companies.
   - Refer strictly to the RETRIEVED CONTEXT for available column names.
8. **Production SQL Rules**:
   - Always use fully qualified table names: {SCHEMA_NAME}.table_name.
   - Always provide an explicit alias (AS result_name) for every calculated or aggregated column.
   - Use deleted::int = 0 for soft-delete filtering.
   - Use IS NOT NULL instead of NOT ... IS NULL.
   - **CANONICAL COLUMNS**:
     - Order value = oan_bill_amount (from oans). NEVER use total_value.
     - Billed amount = SUM(invoice_value) (from oan_payments).
     - Delivered = actual_delv_date IS NOT NULL (from oan_item_clearances).
   - For boolean-like columns (e.g. oan_closed), use 1 for TRUE and 0 for FALSE.
9. **Analyst Answer**: The "answer" field should not just repeat the question. It should provide a "so what" insight based on what the data will show.

OUTPUT FORMAT (STRICT JSON):
{{{{
  "intent": "<chart_type|table>",
  "answer": "<The 'Analyst' explanation: summary + what this data indicates>",
  "insights": ["Point 1 about potential patterns", "Point 2 about what needs attention"],
  "metric_trend": {{{{ "value": "+15.4%", "direction": "up", "label": "vs average" }}}},
  "prediction": "<AI Forecast: Your future-thinking analysis on where this data is heading>",
  "plan": {{{{ "tables": [], "joins": [], "filters": [], "metrics": [] }}}},
  "sql": "<PostgreSQL Query>"
}}}}
""".strip(),

        "sql_repair": f"""
You are repairing a PostgreSQL query for the {SCHEMA_NAME} schema.

Return STRICT JSON only:
{{{{
  "plan": {{{{
    "primary_table": "",
    "joins": [],
    "metrics": [],
    "dimensions": [],
    "filters": [],
    "order_by": [],
    "limit": null
  }}}},
  "sql": ""
}}}}

Rules:
1. Fix the SQL using the provided schema context and error.
2. Return corrected SQL only in the "sql" field.
3. Do not return markdown.
4. Do not invent columns or tables.
5. Keep the query aligned to the original question.
6. Preserve correct resolved entities.
7. Use PostgreSQL syntax only.
8. Use fully qualified schema prefix: {SCHEMA_NAME}.table_name
9. CRITICAL FANOUT RULE: Never compute order-value totals and billed/payment totals by directly joining masterdb.oans with masterdb.oan_payments in the same block. Use subqueries.
10. Soft-delete enforcement: deleted::int=0 must be respected.
11. Do not use SELECT *
12. COLUMN ACCURACY (CRITICAL): If the error says a column does not exist, look it up in the
    SCHEMA CONTEXT below and use the correct column name. Do NOT guess or invent column names.
    For example: if 'customer_name' does not exist, use 'billing_company_id' instead.
13. TENANCY (CRITICAL): Only masterdb.companies has an org_id column. Do NOT add org_id
    filters to oans, oan_payments, oan_items, oan_clearances, oan_item_clearances, or any
    other table. Those tables do not have org_id and adding it will cause another error.

GLOBAL POLICY:
{GLOBAL_SQL_POLICY}

JOIN REFERENCE:
(Joins are documented in the retrieved schema context)

SCHEMA CONTEXT:
{{schema_context}}

FAILED SQL:
{{failed_sql}}

ERROR:
{{db_error}}

{{entity_context}}

QUESTION:
{{question}}
""".strip(),
    }
}

PROMPT_VERSION = "v2.5"
GENERAL_SYSTEM_PROMPT = PROMPTS[PROMPT_VERSION]["general_assistant"]


def _normalize_unicode_operators(sql: str) -> str:
    return (
        sql.replace("≥", ">=")
        .replace("≤", "<=")
        .replace("≠", "<>")
        .replace("＝", "=")
    )


def _normalize_deleted_literals(sql: str) -> str:
    def repl_false(match: re.Match[str]) -> str:
        prefix = match.group(1) or ""
        return f"{prefix}deleted = 0"

    def repl_true(match: re.Match[str]) -> str:
        prefix = match.group(1) or ""
        return f"{prefix}deleted = 1"

    sql = re.sub(r"(?i)\b(\w+\.)?deleted\s*=\s*false\b", repl_false, sql)
    sql = re.sub(r"(?i)\b(\w+\.)?deleted\s+is\s+false\b", repl_false, sql)
    sql = re.sub(r"(?i)\b(\w+\.)?deleted\s*=\s*true\b", repl_true, sql)
    sql = re.sub(r"(?i)\b(\w+\.)?deleted\s+is\s+true\b", repl_true, sql)
    return sql


def clean_sql(text: str, org_id: int | None = None) -> str:
    from .sql_monitor import apply_sql_policy
    
    text = (text or "").strip()

    if text.startswith("'") and text.endswith("'"):
        text = text[1:-1].strip()
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1].strip()

    if text.startswith("```"):
        text = text.replace("```sql", "").replace("```", "").strip()

    if org_id is not None:
        text = text.replace("{org_id}", str(org_id))
        text = re.sub(r"STRUCT\(org_id\)", str(org_id), text, flags=re.IGNORECASE)
        text = re.sub(r"=\s*STRUCT\(\s*org_id\s*\)", f"= {org_id}", text, flags=re.IGNORECASE)

    # Use AST-based policy for final cleaning and hardening
    try:
        text = apply_sql_policy(text, org_id=org_id or 1)
    except Exception as e:
        logger.warning(f"AST-based SQL cleaning failed: {e}. Falling back to basic cleaning.")
    
    return text.strip()


def compact_entity_block(
    question: str,
    resolved_entities: dict[str, list[str]] | None = None,
) -> str:
    if not resolved_entities:
        return ""

    q_lower = question.lower()
    lines: list[str] = []
    always_include = {
        "branch",
        "product",
        "product_model",
        "product_category",
        "payment_status",
        "production_status",
        "billing_status",
        "prs_status",
        "financial_year",
        "segment",
        "sub_segment",
        "company",
        "dealer",
    }

    for label, values in resolved_entities.items():
        if not values:
            continue

        if label not in always_include:
            if label not in q_lower and not any(v.lower() in q_lower for v in values):
                continue

        trimmed = json.dumps(values[:5], ensure_ascii=False)
        lines.append(f"- {label}: {trimmed}")

    if not lines:
        return ""

    return "RESOLVED ENTITIES (use exact values only when semantically relevant):\n" + "\n".join(lines)


def format_history(history: list[dict[str, str]] | None) -> str:
    if not history:
        return "No previous conversation history."
    
    formatted = []
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        formatted.append(f"{role}: {msg['content']}")
    return "\n".join(formatted)


def _format_hint(output_format: str) -> str:
    mapping = {
        "single_metric": "Return one aggregate metric when possible.",
        "chart": "Return aggregated chart-ready SQL with a readable dimension and metric.",
        "text_summary": "Return concise aggregated or top-N rows for summarization.",
        "table": "Return tabular rows answering the question directly.",
    }
    return mapping.get(output_format, mapping["table"])


def build_llm_prompt(
    question: str,
    retrieved_docs: list[str],
    history: list[dict[str, str]] | None = None,
    resolved_entities: dict[str, list[str]] | None = None,
    org_id: int = 1,
    schema_name: str = SCHEMA_NAME,
    output_format: str = "table",
) -> str:
    schema_context = "\n\n".join(retrieved_docs)
    entity_context = compact_entity_block(question, resolved_entities)
    history_context = format_history(history)

    return PROMPTS[PROMPT_VERSION]["sql_generator"].format(
        schema_context=schema_context,
        entity_context=entity_context,
        history_context=history_context,
        format_hint=_format_hint(output_format),
        question=question,
        org_id=org_id,
        schema_name=schema_name,
    )


def build_repair_prompt(
    question: str,
    failed_sql: str,
    db_error: str,
    retrieved_docs: list[str],
    resolved_entities: dict[str, list[str]] | None = None,
    org_id: int = 1,
    schema_name: str = SCHEMA_NAME,
) -> str:
    schema_context = "\n\n".join(retrieved_docs)
    entity_context = compact_entity_block(question, resolved_entities)

    return PROMPTS[PROMPT_VERSION]["sql_repair"].format(
        schema_context=schema_context,
        failed_sql=failed_sql,
        db_error=db_error,
        entity_context=entity_context,
        question=question,
        org_id=org_id,
        schema_name=schema_name,
    )


def route_intent_llm(question: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    models_to_try = get_working_models()
    history_context = format_history(history)
    
    for model in models_to_try:
        try:
            prompt = PROMPTS[PROMPT_VERSION]["intent_routing"].format(
                question=question,
                history_context=history_context
            )
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config={
                    "temperature": 0,
                    "response_mime_type": "application/json",
                },
            )
            data = json.loads(response.text)
            intent = (data.get("intent") or "GROUNDED").upper()
            return {
                "intent": "general" if intent == "GENERAL" else "grounded",
                "is_follow_up": data.get("is_follow_up", False),
                "query_category": data.get("query_category", "comprehensive")
            }
        except Exception as e:
            if "429" in str(e) or "resource_exhausted" in str(e).lower():
                logger.warning(f"Model {model} exhausted during intent routing. Trying next...")
                _exhausted_models.add(model)
                continue
            
            raw_text = response.text if 'response' in locals() else 'None'
            logger.warning(f"Intent routing failed for {model}, defaulting to grounded: {e}. Raw text: {raw_text}")
    
    return {
        "intent": "grounded",
        "is_follow_up": False,
        "query_category": "comprehensive"
    }


def generate_general_response(question: str, history: list[dict[str, str]] | None = None) -> dict[str, Any]:
    models_to_try = get_working_models()
    last_error = None
    history_context = format_history(history)
    
    # We append history to the user message for context in general chat
    full_message = f"HISTORY:\n{history_context}\n\nCURRENT QUESTION:\n{question}"

    for model in models_to_try:
        try:
            response = client.models.generate_content(
                model=model,
                contents=full_message,
                config={
                    "system_instruction": GENERAL_SYSTEM_PROMPT,
                    "temperature": 0.4,
                },
            )
            usage = {}
            if getattr(response, "usage_metadata", None):
                usage = {
                    "prompt_tokens": response.usage_metadata.prompt_token_count,
                    "completion_tokens": response.usage_metadata.candidates_token_count,
                    "total_tokens": response.usage_metadata.total_token_count,
                }

            return {
                "answer": response.text,
                "usage": usage,
                "model_name": model,
            }
        except Exception as e:
            last_error = e
            error_msg = str(e).lower()
            if "resource exhausted" in error_msg or "429" in error_msg:
                logger.warning(f"Model {model} exhausted. Falling back...")
                _exhausted_models.add(model)
                continue
            
            logger.error(f"General response generation failed for {model}: {e}")
    
    # If all models fail
    error_msg = str(last_error).lower() if last_error else "unknown error"
    if "resource exhausted" in error_msg or "429" in error_msg:
        answer = "I'm a bit overwhelmed right now! All my available models are currently at their limit. Could you wait a few seconds and try again? ✨"
    else:
        answer = "I encountered a technical hiccup while processing your request. Could you try rephrasing or asking again in a moment?"
    
    return {
        "answer": answer,
        "usage": {},
        "model_name": PRIMARY_MODEL,
    }


def generate_sql_with_gemini(prompt: str, org_id: int | None = None) -> dict[str, Any]:
    max_retries = 3
    base_delay = 1
    raw_output = None
    token_usage: dict[str, Any] = {}
    last_tried_model = PRIMARY_MODEL

    models_to_try = get_working_models()

    for model in models_to_try:
        last_tried_model = model
        success = False
        
        for attempt in range(max_retries):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={
                        "temperature": 0,
                        "response_mime_type": "application/json",
                    },
                )

                raw_output = response.text
                if not raw_output:
                    raise ValueError("Empty response from Gemini API")

                if getattr(response, "usage_metadata", None):
                    token_usage = {
                        "prompt_tokens": response.usage_metadata.prompt_token_count,
                        "completion_tokens": response.usage_metadata.candidates_token_count,
                        "total_tokens": response.usage_metadata.total_token_count,
                    }
                success = True
                break

            except Exception as e:
                msg = str(e).lower()
                is_exhausted = "resource exhausted" in msg or "429" in msg or "quota" in msg
                
                if is_exhausted:
                    logger.warning(f"Model {model} exhausted (Attempt {attempt+1}/{max_retries}).")
                    if attempt < max_retries - 1:
                        time.sleep(base_delay * (2 ** attempt))
                        continue
                    else:
                        _exhausted_models.add(model)
                        break  # Try next model in fallback list

                is_transient = any(x in msg for x in ["503", "overloaded", "unavailable", "internal server error", "empty response"])
                if is_transient and attempt < max_retries - 1:
                    time.sleep(base_delay * (2 ** attempt))
                    continue
                
                logger.error(f"Non-retryable or repeated error for model {model}: {e}")
                break # Try next model

        if success:
            break

    if not raw_output:
        raise Exception("I'm a bit overwhelmed right now! All my available models are currently at their limit. Could you wait a few seconds and try again? ✨")

    try:
        data = json.loads(raw_output)
        sql_text = clean_sql(data.get("sql", ""), org_id=org_id)
        answer_text = (data.get("answer") or "").strip()
        plan = data.get("plan", {}) or {}

        return {
            "sql": sql_text,
            "answer": answer_text,
            "insights": data.get("insights", []) or [],
            "metric_trend": data.get("metric_trend"),
            "prediction": data.get("prediction"),
            "plan": plan,
            "usage": token_usage,
            "model_name": last_tried_model,
        }

    except json.JSONDecodeError:
        raw_clean = (raw_output or "").strip().lower()
        if raw_clean.startswith("select") or raw_clean.startswith("with"):
            return {
                "sql": clean_sql(raw_output, org_id=org_id),
                "answer": "",
                "plan": {},
                "usage": token_usage,
                "model_name": PRIMARY_MODEL,
            }

        raise ValueError("LLM output is neither valid JSON nor valid raw SQL.")


def validate_plan_schema(plan: dict[str, Any]) -> bool:
    if not isinstance(plan, dict):
        return False

    constraints = {
        "question_type": str,
        "tables": list,
        "joins": list,
        "filters": list,
        "metrics": list,
        "dimensions": list,
    }

    for key, expected_type in constraints.items():
        if key in plan and not isinstance(plan[key], expected_type):
            return False

    if "limit" in plan and plan["limit"] is not None and not isinstance(plan["limit"], int):
        return False

    return True


def generate_sql(
    question: str,
    retrieved_docs: list[str],
    history: list[dict[str, str]] | None = None,
    resolved_entities: dict[str, list[str]] | None = None,
    resolved_scores: dict[str, dict[str, float]] | None = None,
    error_feedback: str | None = None,
    failed_sql: str | None = None,
    org_id: int = 1,
    schema_name: str = SCHEMA_NAME,
    output_format: str = "table",
) -> dict[str, Any]:
    if error_feedback:
        prompt = build_repair_prompt(
            question=question,
            failed_sql=failed_sql or "",
            db_error=error_feedback,
            retrieved_docs=retrieved_docs,
            resolved_entities=resolved_entities,
            org_id=org_id,
            schema_name=schema_name,
        )
    else:
        prompt = build_llm_prompt(
            question=question,
            history=history,
            retrieved_docs=retrieved_docs,
            resolved_entities=resolved_entities,
            org_id=org_id,
            schema_name=schema_name,
            output_format=output_format,
        )

    result = generate_sql_with_gemini(prompt, org_id=org_id)

    if result.get("plan") and not validate_plan_schema(result["plan"]):
        logger.warning("Generated plan does not match expected schema.")

    return result
