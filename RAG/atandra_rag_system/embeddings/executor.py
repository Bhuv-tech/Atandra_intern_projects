import json
import logging
import re
import time
from typing import Any, Dict, Optional

import pandas as pd
import psycopg2

logger = logging.getLogger(__name__)

ALLOWED_SQL_STARTERS = ("select", "with")
DEFAULT_TIMEOUT_MS = 30000
MAX_PREVIEW_ROWS = 5000


def _is_safe_readonly_sql(sql: str) -> bool:
    try:
        import sqlglot
        from sqlglot import exp
        
        parsed = sqlglot.parse(sql)
        for statement in parsed:
            if not statement:
                continue
            if not isinstance(statement, exp.Select):
                return False
            for forbidden_node in [exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Alter, exp.Command, exp.Commit]:
                if list(statement.find_all(forbidden_node)):
                    return False
        return True
    except Exception:
        pass  # Fallback to string-based checks if sqlglot isn't installed or parse fails

    sql_clean = sql.strip().lower()
    if not sql_clean.startswith(ALLOWED_SQL_STARTERS):
        return False

    forbidden = [
        " insert ", " update ", " delete ", " drop ", " alter ", " truncate ",
        " create ", " grant ", " revoke ", " comment ", " merge ",
        " copy ", " call ", " execute ", " exec ",
    ]
    padded = f" {sql_clean} "
    return not any(token in padded for token in forbidden)


def _deduplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    if len(df.columns) == len(set(df.columns)):
        return df

    counts: Dict[str, int] = {}
    new_cols = []
    for col in df.columns:
        if col in counts:
            counts[col] += 1
            new_cols.append(f"{col}_{counts[col]}")
        else:
            counts[col] = 0
            new_cols.append(col)

    df.columns = new_cols
    logger.warning("Duplicate columns renamed: %s", new_cols)
    return df


def _normalize_datetime_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        if df[col].dtype == object:
            try:
                converted = pd.to_datetime(df[col], errors="coerce")
                if converted.notna().sum() > 0:
                    df[col] = converted
            except Exception:
                logger.debug("Datetime normalization skipped for column: %s", col)
    return df


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = _deduplicate_columns(df)
    df = _normalize_datetime_columns(df)
    
    # Safe text truncation to prevent massive payloads crashing the frontend
    for col in df.select_dtypes(include=['object', 'string']).columns:
        if df[col].dtype == object and not pd.api.types.is_datetime64_any_dtype(df[col]):
            try:
                # Truncate at 500 chars limit
                df[col] = df[col].astype(str).str[:500]
            except Exception:
                pass

    return df


def _df_to_json_safe(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records", date_format="iso", default_handler=str))


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=["number"]).columns.tolist()


def _datetime_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()


def _categorical_columns(df: pd.DataFrame) -> list[str]:
    numeric_cols = set(_numeric_columns(df))
    dt_cols = set(_datetime_columns(df))
    return [c for c in df.columns if c not in numeric_cols and c not in dt_cols]


def _suggest_no_result_hint(sql: str) -> str:
    sql_low = sql.lower()
    if "date" in sql_low or "month" in sql_low or "year" in sql_low or "current_date" in sql_low:
        return "No rows matched this time window. Try expanding the date range."
    if "branch" in sql_low:
        return "No rows matched this branch filter. Check whether the branch was resolved correctly."
    if "invoice" in sql_low or "billing" in sql_low:
        return "No billing rows matched. Try checking invoice presence, date filters, or branch/company filters."
    return "No rows matched. Try broadening the filters."


def _detect_chart_type(df: pd.DataFrame, chart_subtype: Optional[str]) -> str:
    if chart_subtype in {"bar_chart", "line_chart", "pie_chart", "scatter_plot"}:
        return chart_subtype

    dt_cols = _datetime_columns(df)
    numeric_cols = _numeric_columns(df)

    if len(numeric_cols) >= 2:
        return "scatter_plot"
    if dt_cols and numeric_cols:
        return "line_chart"
    if len(df.columns) == 2 and len(numeric_cols) == 1:
        return "bar_chart"
    return "bar_chart"


def _choose_chart_axes(df: pd.DataFrame, chart_type: str) -> dict[str, Any]:
    cols = df.columns.tolist()
    numeric_cols = _numeric_columns(df)
    dt_cols = _datetime_columns(df)
    categorical_cols = _categorical_columns(df)

    def _smart_x(candidates):
        cands = [c for c in cols if any(k in c.lower() for k in ("date", "month", "time", "year", "day", "week", "name", "category", "status", "branch"))]
        for c in cands:
            if c in candidates: return c
        return candidates[0] if candidates else (cols[0] if cols else "")

    def _smart_y(candidates):
        cands = [c for c in cols if any(k in c.lower() for k in ("count", "amount", "value", "sum", "total", "qty", "quantity", "balance", "price"))]
        for c in cands:
            if c in candidates: return c
        return candidates[0] if candidates else (cols[1] if len(cols) > 1 else cols[0])

    if chart_type == "line_chart":
        x = _smart_x(dt_cols) if dt_cols else _smart_x(cols)
        y = _smart_y(numeric_cols) if numeric_cols else _smart_y(cols)
        return {"x": x, "y": y}

    if chart_type == "pie_chart":
        names = _smart_x(categorical_cols) if categorical_cols else _smart_x(cols)
        values = _smart_y(numeric_cols) if numeric_cols else _smart_y(cols)
        return {"names": names, "values": values}

    if chart_type == "scatter_plot":
        if len(numeric_cols) >= 2:
            return {"x": numeric_cols[0], "y": numeric_cols[1]}
        return {"x": cols[0], "y": cols[1] if len(cols) > 1 else cols[0]}

    # default bar
    x = _smart_x(categorical_cols or dt_cols or cols)
    y = _smart_y(numeric_cols or cols)
    return {"x": x, "y": y}


def _get_dynamic_title(df: pd.DataFrame, chart_type: str) -> str:
    cols = [c.replace("_", " ").title() for c in df.columns.tolist()]
    if len(cols) >= 2:
        if chart_type == "line_chart":
            return f"{cols[1]} Trend Over Time"
        if chart_type == "pie_chart":
            return f"{cols[0]} Distribution"
        if chart_type == "scatter_plot":
            return f"{cols[1]} vs {cols[0]}"
        return f"{cols[1]} By {cols[0]}"
    return chart_type.replace("_", " ").title()


def _render_chart_payload(df: pd.DataFrame, sql: str, chart_subtype: Optional[str]) -> Dict[str, Any]:
    if df.empty:
        return {
            "type": "text",
            "value": "Query ran successfully but returned no rows for chart rendering.",
            "sql": sql,
        }

    if len(df.columns) < 2:
        return {
            "type": "data",
            "value": _df_to_json_safe(df),
            "sql": sql,
            "warning": "Not enough columns to build a chart. Returned table instead.",
        }

    chart_type = _detect_chart_type(df, chart_subtype)
    axes = _choose_chart_axes(df, chart_type)

    return {
        "type": "figure",
        "chart_type": chart_type,
        "title": _get_dynamic_title(df, chart_type),
        "axes": axes,
        "value": _df_to_json_safe(df),
        "sql": sql,
    }


def execute_sql(
    sql: str,
    conn_params: dict[str, Any],
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> pd.DataFrame:
    if not _is_safe_readonly_sql(sql):
        raise ValueError("Security Violation: Only SELECT and WITH queries are allowed.")

    # Wrap the SQL to enforce hard DB-level row limits
    wrapped_sql = f"SELECT * FROM ({sql.strip().rstrip(';')}) AS __safe_limit_wrapper LIMIT {MAX_PREVIEW_ROWS}"

    with psycopg2.connect(**conn_params) as conn:
        with conn.cursor() as cur:
            cur.execute("SET statement_timeout = %s", (timeout_ms,))
            cur.execute("SET idle_in_transaction_session_timeout = %s", (timeout_ms,))
            cur.execute(wrapped_sql)
            rows = cur.fetchall()
            col_names = [desc[0] for desc in cur.description] if cur.description else []

    df = pd.DataFrame(rows, columns=col_names)
    return df


def execute_and_render(
    sql: str,
    output_format: str,
    conn_params: dict[str, Any],
    chart_subtype: str | None = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> Dict[str, Any]:
    sql = sql.strip()
    start_time = time.time()

    try:
        # 1. Result-Type Enforcement
        sql_upper = sql.upper()
        if "GROUP BY" not in sql_upper and not any(agg in sql_upper for agg in ["SUM(", "COUNT(", "AVG(", "MAX(", "MIN("]):
            if output_format == "metric":
                logger.info("Force-overriding metric to data (no aggregation detected).")
                output_format = "data"
                
        df = execute_sql(sql, conn_params, timeout_ms=timeout_ms)
        duration = time.time() - start_time
        row_count = len(df)
        logger.info(f"SQL Execution Success | Rows: {row_count} | Time: {duration:.3f}s | SQL: {sql}")
        
        # 2. Column Validation Layer
        try:
            import sqlglot
            from sqlglot import exp
            parsed = sqlglot.parse_one(sql)
            if isinstance(parsed, exp.Select) and parsed.expressions:
                selected_len = len([e for e in parsed.expressions if e.alias_or_name])
                if selected_len > 0:
                    assert len(df.columns) == selected_len, f"Column count mismatch: SQL selected {selected_len}, executing returned {len(df.columns)}"
        except AssertionError as e:
            raise e
        except Exception:
            pass
        
        df = _normalize_dataframe(df)

        if df.empty:
            return {
                "type": "text",
                "value": f"✅ Query ran successfully but returned no results.\n\n**Suggestion**: {_suggest_no_result_hint(sql)}",
                "sql": sql,
            }

        if output_format == "chart":
            return _render_chart_payload(df, sql, chart_subtype)

        if output_format == "metric":
            value = df.iloc[0, 0]
            if hasattr(value, "item"):
                value = value.item()

            label = df.columns[0].replace("_", " ").title()
            return {
                "type": "metric",
                "value": value,
                "label": label,
                "columns": df.columns.tolist(),
                "sql": sql,
            }

        if output_format == "text_summary":
            return {
                "type": "data",
                "value": _df_to_json_safe(df),
                "columns": df.columns.tolist(),
                "sql": sql,
                "summary_hint": "Use the returned rows to generate a concise grounded summary.",
            }

        # 3. Strict Output Mapping
        return {
            "type": "data",
            "value": _df_to_json_safe(df),
            "columns": df.columns.tolist(),
            "sql": sql,
        }

    except Exception as e:
        duration = time.time() - start_time
        raw_error = str(e)
        logger.error("SQL Execution Error | Time: %s | Error: %s | SQL: %s", f"{duration:.3f}s", raw_error, sql)

        error_str = raw_error.lower()
        if "timeout" in error_str:
            safe_error = "Execution Error: The query took too long to run."
        elif "permission" in error_str or "denied" in error_str:
            safe_error = "Execution Error: Permission denied to access one or more tables."
        elif "syntax" in error_str:
            safe_error = "Execution Error: The generated query contains a syntax error."
        elif "does not exist" in error_str:
            safe_error = f"Execution Error: The query refers to a column or table that does not exist."
        else:
            safe_error = "Execution Error: An unexpected database error occurred."

        return {
            "type": "error",
            "value": safe_error,
            # raw_error carries the exact psycopg2 message (e.g. 'column "customer_name" does not exist')
            # so the repair loop can pass it verbatim to the LLM for accurate self-correction.
            "raw_error": raw_error,
            "sql": sql,
        }