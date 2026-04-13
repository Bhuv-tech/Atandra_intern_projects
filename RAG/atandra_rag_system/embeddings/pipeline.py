import json
import logging
import re
import time
import uuid
from typing import Any

from cachetools import TTLCache

from .chunk import GLOBAL_SQL_POLICY, OAN_DOMAIN_RULES
from .entity_resolver import expand_question
from .executor import execute_and_render
from .llm import (
    generate_general_response,
    generate_sql as rag_generate_sql,
    route_intent_llm,
)
from .retrieval import retrieve_chunks
from .sql_monitor import (
    apply_complexity_guard,
    apply_sql_policy,
    force_limit_enforcement,
    auto_fix_null_logic,
    enforce_semantic_rules,
    validate_column_references,
    validate_physical_schema,
    validate_sql_structure,
)
from .telemetry import telemetry

logger = logging.getLogger(__name__)

_query_cache = TTLCache(maxsize=128, ttl=3600)

ENTITY_TRIGGER_WORDS = {
    "branch": ["branch", "city", "office", "location", "region", "ims", "ems", "from", "in", "at", "near"],
    "product": ["product", "products", "equipment", "machine", "ups", "transformer"],
    "product_model": ["model", "models", "kva"],
    "product_category": ["category", "product category"],
    "payment_status": ["payment status", "pending payment", "cleared", "received"],
    "production_status": ["production", "dispatch", "dispatched", "in production"],
    "billing_status": ["billing", "billed", "unbilled", "invoice", "billing pending"],
    "prs_status": ["prs"],
    "financial_year": ["fy", "financial year"],
    "segment": ["segment", "vertical"],
    "sub_segment": ["sub segment", "subsegment"],
    "company": ["company", "customer", "client", "billing company"],
    "dealer": ["dealer"],
}

CATEGORY_TO_DOMAINS = {
    "billing": ["oan_order_header", "oan_payment_collection", "billing_payment", "oan_clearance"],
    "shipping": ["oan_order_header", "oan_item_execution", "shipping_execution", "oan_clearance"],
    "items": ["oan_order_header", "oan_item_detail", "oan_clearance"],
    "orders": ["oan_order_header", "oan_clearance"],
    "comprehensive": []
}


def _schema_is_safe(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name))


def apply_schema_override(sql: str, schema_override: str) -> str:
    if not schema_override:
        return sql
    if not _schema_is_safe(schema_override):
        logger.warning("Rejected invalid schema override: %s", schema_override)
        return sql
    # Negative lookbehind to avoid replacing schema inside string literals
    return re.sub(r'(?i)(?<![\'\"])\bmasterdb\.', f"{schema_override}.", sql)


def choose_k(question: str) -> int:
    # Dynamic token budget proxy instead of brittle string heuristics
    word_count = len(question.split())
    if word_count > 20: 
        return 8
    elif word_count > 8: 
        return 6
    return 5


def select_output(question: str) -> str:
    q = question.lower()

    # Table/Listing signals should override single-metric since they imply multiple rows
    table_signals = [
        "list", "show me all", "details", "wise", "vs", "versus", "by branch", "by month", "by status",
        "each", "show orders", "all orders", "along with", "where", "with their", "with product"
    ]
    if any(s in q for s in table_signals) or " by " in q:
        return "table"

    chart_signals = [
        "chart", "graph", "plot", "trend", "distribution", "breakdown", "compare",
        "comparison", "over time", "pie", "bar", "line",
    ]
    if any(s in q for s in chart_signals):
        return "chart"

    metric_signals = [
        "how many", "count", "total", "sum", "avg", "average", "maximum", "minimum", "max ", "min ",
    ]
    if any(s in q for s in metric_signals):
        return "metric"

    summary_signals = [
        "summarize", "summary", "explain", "describe", "overview", "what happened",
    ]
    if any(s in q for s in summary_signals):
        return "text_summary"

    return "table"


def select_chart_subtype(question: str) -> str:
    q = question.lower()

    if any(x in q for x in ["trend", "over time", "monthly", "weekly", "daily", "time series"]):
        return "line_chart"
    if any(x in q for x in ["distribution", "share", "percentage", "proportion", "pie", "donut"]):
        return "pie_chart"
    if "scatter" in q:
        return "scatter_plot"
    return "bar_chart"


def _build_trigger_hints(question: str) -> set[str]:
    q = question.lower()
    hints: set[str] = set()

    for label, keywords in ENTITY_TRIGGER_WORDS.items():
        if any(k in q for k in keywords):
            hints.add(label)

    return hints


def _clean_sql_markdown(sql_query: str) -> str:
    sql_query = re.sub(r"^```sql\s*", "", sql_query, flags=re.IGNORECASE | re.MULTILINE)
    sql_query = re.sub(r"^```\s*", "", sql_query, flags=re.MULTILINE)
    sql_query = re.sub(r"\s*```$", "", sql_query, flags=re.MULTILINE)
    return sql_query.strip().rstrip(";").strip()


def _run_sql_guardrail_flow(
    sql_query: str,
    question: str,
    effective_org_id: int,
    schema_override: str,
) -> dict[str, str]:
    # 🔥 Fix 2: Auto-fix logic inversion before validation
    sql_query = auto_fix_null_logic(sql_query, question)
    
    stages = {"original": sql_query}
    enforce_semantic_rules(stages["original"], question)
    stages["policy"] = apply_sql_policy(stages["original"], org_id=effective_org_id, schema_name=schema_override)
    stages["limit"] = force_limit_enforcement(stages["policy"], question=question)
    validate_sql_structure(stages["limit"])
    validate_physical_schema(stages["limit"])
    validate_column_references(stages["limit"])  # Block hallucinated columns like o.customer_name
    apply_complexity_guard(stages["limit"])
    stages["final"] = apply_schema_override(stages["limit"], schema_override)
    return stages


def run_rag_pipeline(
    question: str,
    business_conn_params: dict[str, Any],
    history: list[dict[str, str]] | None = None,
    schema_override: str = "masterdb",
    org_id: int | None = None,
    prefer_table: bool = False,
    use_cache: bool = True,
    execute_sql: bool = True,
) -> dict[str, Any]:
    pipeline_start = time.time()
    effective_org_id = org_id or 1
    
    trace_id = str(uuid.uuid4())[:8]
    trace_steps: dict[str, Any] = {}
    logger.info("[%s] Pipeline started: %s", trace_id, question)

    # -----------------------------------------------------------------------
    # 1. Intent routing
    # -----------------------------------------------------------------------
    router_response = route_intent_llm(question, history=history)
    router_intent = router_response["intent"]
    query_category = router_response["query_category"]
    
    # COMPOUND ROUTING: Detect complex conditions to broaden retrieval
    compound_signals = ["and", "but", "without", "no ", "not ", "yet", "still", "except", "along with", "unless", "never"]
    if any(s in question.lower() for s in compound_signals) or " " in question.strip():
        # If it's a multi-word grounded query with conjunctions, force comprehensive
        if router_intent == "grounded" and query_category != "comprehensive":
             logger.info("[%s] Compound query detected, upgrading category to comprehensive.", trace_id)
             query_category = "comprehensive"
    
    trace_steps["intent_routing"] = {
        "intent": router_intent,
        "query_category": query_category
    }

    if router_intent == "general":
        gen = generate_general_response(question, history=history)
        trace_steps["general_response"] = {"status": "success"}
        telemetry.log_pipeline_trace(trace_id, question, trace_steps)

        return {
            "type": "text",
            "value": gen.get("answer"),
            "debug": {"trace_id": trace_id, "router_intent": router_intent},
            "usage": gen.get("usage", {}),
            "model_name": gen.get("model_name"),
        }

    # -----------------------------------------------------------------------
    # 2. Output format
    # -----------------------------------------------------------------------
    output_format = "table" if prefer_table else select_output(question)
    chart_subtype = select_chart_subtype(question) if output_format == "chart" else None

    # -----------------------------------------------------------------------
    # 3. Entity resolution
    # -----------------------------------------------------------------------
    trigger_hints = _build_trigger_hints(question)
    expanded_question, resolved, resolved_scores = expand_question(
        question=question,
        conn_params=business_conn_params,
        history=history,
        schema_name=schema_override,
        trigger_hints=trigger_hints if trigger_hints else None,
    )
    trace_steps["entity_resolution"] = {
        "status": "success",
        "resolved_labels": list(resolved.keys()),
    }

    # -----------------------------------------------------------------------
    # 4. Retrieval
    # -----------------------------------------------------------------------
    try:
        k_val = choose_k(question)
        
        # Build strict intent-aware search filter
        filter_kwargs = {"schema": schema_override}
        targeted_domains = CATEGORY_TO_DOMAINS.get(query_category, [])
        if targeted_domains:
            filter_kwargs["domain"] = targeted_domains
            
        retrieved = retrieve_chunks(
            question=expanded_question,
            k=k_val,
            context_filter=filter_kwargs,
            debug=False,
        )
        retrieved_docs = retrieved.get("documents") or []
        retrieved_ids = retrieved.get("ids") or []

        if not retrieved_docs:
            logger.warning("[%s] Retrieval empty, falling back to global policy context.", trace_id)
            retrieved_docs = [OAN_DOMAIN_RULES, GLOBAL_SQL_POLICY]
            trace_steps["retrieval"] = {"status": "fallback", "count": len(retrieved_docs)}
        else:
            trace_steps["retrieval"] = {
                "status": "success",
                "count": len(retrieved_docs),
                "chunk_ids": retrieved_ids,
            }

    except Exception as e:
        logger.exception("[%s] Retrieval failed: %s", trace_id, e)
        error_msg = str(e).lower()
        if "resource exhausted" in error_msg or "429" in error_msg:
             friendly_val = "I'm a bit overwhelmed right now! I've reached my query limit for the moment. Could you wait a few seconds and try again? ✨"
        else:
             friendly_val = "I encountered a little hiccup while fetching context for your question. Could you try rephrasing or asking again?"
        
        trace_steps["retrieval"] = {"status": "error", "error": str(e)}
        telemetry.log_pipeline_trace(trace_id, question, trace_steps)
        return {
            "type": "error",
            "value": friendly_val,
            "debug": {"trace_id": trace_id, "router_intent": router_intent},
        }

    # Cache lookup with rich deterministic state
    cache_key = (
        question.strip().lower(),
        schema_override,
        effective_org_id,
        output_format,
        json.dumps(resolved, sort_keys=True) if resolved else "",
        tuple(retrieved_ids)
    )

    if use_cache and cache_key in _query_cache:
        logger.info("[%s] Cache hit post-retrieval.", trace_id)
        cached = dict(_query_cache[cache_key])
        cached["debug"]["latency"] = {"total_ms": int((time.time() - pipeline_start) * 1000), "cached": True}
        return cached

    debug_data = {
        "trace_id": trace_id,
        "router_intent": router_intent,
        "output_format": output_format,
        "chart_subtype": chart_subtype,
        "resolved_entities": resolved,
        "retrieved_chunks_count": len(retrieved_docs),
        "retrieved_chunk_ids": retrieved_ids,
    }

    # -----------------------------------------------------------------------
    # 5. SQL generation
    # -----------------------------------------------------------------------
    plan = {}
    gen_result = {}
    gen_duration = 0.0

    try:
        gen_start = time.time()
        gen_result = rag_generate_sql(
            question=expanded_question,
            history=history,
            retrieved_docs=retrieved_docs,
            resolved_entities=resolved,
            resolved_scores=resolved_scores,
            org_id=effective_org_id,
            schema_name=schema_override,
            output_format=output_format,
        )
        gen_duration = time.time() - gen_start

        answer = (gen_result.get("answer") or "").strip()
        sql_query = _clean_sql_markdown((gen_result.get("sql") or "").strip())
        plan = gen_result.get("plan", {}) or {}

        if not sql_query:
            # If AI provided an explanation (answer), use it. Otherwise, use a friendly fallback.
            friendly_message = answer if answer else "I'd love to help with that, but I'm having trouble translating your request into a database query. Could you try rephrasing your question or being more specific?"
            
            trace_steps["sql_generation"] = {"status": "empty_with_reason" if answer else "empty_fallback"}
            telemetry.log_pipeline_trace(trace_id, question, trace_steps)
            return {
                "type": "text",
                "value": friendly_message,
                "debug": debug_data,
                "usage": gen_result.get("usage", {}),
                "model_name": gen_result.get("model_name"),
            }

        debug_data["generated_sql"] = sql_query

    except Exception as e:
        logger.exception("[%s] SQL generation failed: %s", trace_id, e)
        error_msg = str(e).lower()
        if "resource exhausted" in error_msg or "429" in error_msg:
             friendly_val = "I'm a bit overwhelmed right now! I've reached my query limit for the moment. Could you wait a few seconds and try again? ✨"
        else:
             friendly_val = "I encountered an error while translating your question into a database query. Could you try rephrasing?"
             
        trace_steps["sql_generation"] = {"status": "error", "error": str(e)}
        telemetry.log_pipeline_trace(trace_id, question, trace_steps)
        return {
            "type": "error",
            "value": friendly_val,
            "debug": debug_data,
        }

    # -----------------------------------------------------------------------
    # 6. Guardrails + execution
    # -----------------------------------------------------------------------
    stages = {"original": sql_query}
    exec_duration = 0.0

    try:
        stages = _run_sql_guardrail_flow(
            sql_query=sql_query,
            question=question,
            effective_org_id=effective_org_id,
            schema_override=schema_override,
        )

        telemetry.log_sql_stages(
            trace_id,
            question,
            original_sql=stages.get("original"),
            policy_sql=stages.get("policy"),
            limit_sql=stages.get("limit"),
            final_sql=stages.get("final"),
        )

        exec_start = time.time()
        if execute_sql:
            result = execute_and_render(
                sql=stages["final"],
                output_format=output_format,
                conn_params=business_conn_params,
                chart_subtype=chart_subtype,
            )
        else:
            result = {
                "type": "data",
                "value": [{"message": "SQL generation complete. Execution skipped."}],
                "columns": ["message"],
                "sql": stages["final"]
            }
        exec_duration = time.time() - exec_start
        sql_query = stages["final"]

    except Exception as e:
        logger.warning("[%s] Guardrail/Execution failure: %s", trace_id, e)
        telemetry.log_sql_stages(
            trace_id,
            question,
            original_sql=stages.get("original"),
            policy_sql=stages.get("policy"),
            limit_sql=stages.get("limit"),
            final_sql=stages.get("final"),
            error=str(e),
        )
        trace_steps["repair"] = {"status": "failed_no_fallback"}
        telemetry.log_pipeline_trace(trace_id, question, trace_steps)
        return {
            "type": "error",
            "value": "I encountered a complexity or safety violation that prevents me from answering this specific question accurately. Please rephrase or narrow the scope.",
            "debug": debug_data,
            "sql": sql_query
        }

    debug_data["generated_sql"] = sql_query

    # -----------------------------------------------------------------------
    # 7. Repair loop
    # -----------------------------------------------------------------------
    if result.get("type") == "error":
        # Prefer the raw DB error (contains exact column/table name) for LLM repair.
        # Fall back to the user-friendly message only when raw_error is absent.
        raw_db_error = result.get("raw_error", "")
        error_msg = raw_db_error if raw_db_error else str(result.get("value", ""))

        # Determine repairability via structured categories rather than fragile DB string hooks
        non_repairable = ["took too long", "permission denied", "resource exhausted"]
        should_repair = not any(x in error_msg.lower() for x in non_repairable)

        if should_repair:
            logger.info("[%s] Self-correction attempt triggered.", trace_id)

            try:
                repair_res = rag_generate_sql(
                    question=expanded_question,
                    history=history,
                    retrieved_docs=retrieved_docs,
                    resolved_entities=resolved,
                    resolved_scores=resolved_scores,
                    error_feedback=error_msg,
                    failed_sql=sql_query,
                    org_id=effective_org_id,
                    schema_name=schema_override,
                    output_format=output_format,
                )

                repaired_sql_raw = _clean_sql_markdown((repair_res.get("sql") or "").strip())
                repaired_plan = repair_res.get("plan", {}) or {}

                if repaired_sql_raw:
                    rep_stages = _run_sql_guardrail_flow(
                        sql_query=repaired_sql_raw,
                        question=question,
                        effective_org_id=effective_org_id,
                        schema_override=schema_override,
                    )

                    telemetry.log_sql_stages(
                        trace_id,
                        question,
                        original_sql=stages.get("original"),
                        policy_sql=rep_stages.get("policy"),
                        limit_sql=rep_stages.get("limit"),
                        final_sql=rep_stages.get("final"),
                        repaired_sql=repaired_sql_raw,
                    )

                    rep_exec_start = time.time()
                    repaired_result = execute_and_render(
                        sql=rep_stages["final"],
                        output_format=output_format,
                        conn_params=business_conn_params,
                        chart_subtype=chart_subtype,
                    )
                    exec_duration += (time.time() - rep_exec_start)

                    if repaired_result.get("type") != "error":
                        result = repaired_result
                        sql_query = rep_stages["final"]
                        plan = repaired_plan
                        debug_data["generated_sql"] = sql_query
                        logger.info("[%s] Self-correction successful.", trace_id)

            except Exception as repair_err:
                logger.exception("[%s] Self-correction failed: %s", trace_id, repair_err)
        
        # Kill fake success fallback - return a structured error instead
        if result.get("type") == "error":
            logger.warning("[%s] All attempts failed. No fallback query emitted.", trace_id)
            return {
                "type": "error",
                "value": "I encountered a complexity or safety violation that prevents me from answering this specific question accurately. Please rephrase or narrow the scope.",
                "debug": debug_data,
                "sql": sql_query
            }

    # -----------------------------------------------------------------------
    # 8. Final packaging
    # -----------------------------------------------------------------------
    # REFINEMENT: SQL-Driven Result Classification
    if result.get("type") == "data" and sql_query:
        sql_upper = sql_query.upper()
        # If it's a single row and single column and it's an aggregate, it's a metric
        if "COUNT(" in sql_upper or "SUM(" in sql_upper or "AVG(" in sql_upper:
            if "GROUP BY" not in sql_upper:
                result["type"] = "metric"
            else:
                result["type"] = "table" # Multi-row aggregate is a table (or chart if requested)
    
    debug_data["latency"] = {
        "total_ms": int((time.time() - pipeline_start) * 1000),
        "generation_ms": int(gen_duration * 1000),
        "execution_ms": int(exec_duration * 1000),
    }

    result["resolved"] = resolved
    result["resolved_scores"] = resolved_scores
    result["plan"] = plan
    result["sql"] = sql_query
    result["insights"] = gen_result.get("insights")
    result["metric_trend"] = gen_result.get("metric_trend")
    result["prediction"] = gen_result.get("prediction")
    result["debug"] = debug_data
    result["usage"] = gen_result.get("usage")
    result["model_name"] = gen_result.get("model_name")

    if use_cache and result.get("type") != "error":
        _query_cache[cache_key] = result

    trace_steps["sql_generation"] = {"status": "success" if result.get("sql") else "none"}
    trace_steps["execution"] = {"status": result.get("type")}
    if result.get("type") == "error":
        trace_steps["execution"]["error"] = str(result.get("value", ""))

    telemetry.log_pipeline_trace(trace_id, question, trace_steps)
    return result