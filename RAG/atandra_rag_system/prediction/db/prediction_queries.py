import os
import json
import pandas as pd
import logging
from typing import Dict, Any, Optional, Tuple
from ..schemas.prediction import PredictionParams

logger = logging.getLogger(__name__)

def _get_engine():
    """
    Returns a SQLAlchemy engine using a psycopg2 creator function.
    This avoids URL-string parsing issues (e.g. @ in passwords) by
    passing connection params as keyword args directly — just like main_app.py.
    """
    try:
        import psycopg2
        from sqlalchemy import create_engine

        def _creator():
            return psycopg2.connect(
                host=os.getenv("PGHOST"),
                port=int(os.getenv("PGPORT", 5432)),
                dbname=os.getenv("PGDATABASE"),
                user=os.getenv("PGUSER"),
                password=os.getenv("PGPASSWORD"),
                connect_timeout=60,
            )

        return create_engine("postgresql+psycopg2://", creator=_creator)
    except Exception as e:
        logger.error(f"SQLAlchemy engine creation failed: {e}")
        return None

def _get_table_columns(table_full_name: str) -> list:
    """Helper to get column names for a table from schema_dump.json."""
    try:
        root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        schema_path = os.path.join(root_dir, "schema_dump.json")
        if os.path.exists(schema_path):
            with open(schema_path, "r") as f:
                schema = json.load(f)
                table_key = table_full_name.split(".")[-1]
                return schema.get(table_key, [])
    except Exception as e:
        logger.error(f"Error loading schema columns: {e}")
    return []


def fetch_historical_data(params: PredictionParams) -> pd.DataFrame:
    """
    Dynamically builds and executes a PostgreSQL query for historical data based on
    schema-mapped parameters from the LLM. Uses SQLAlchemy for pandas compatibility.
    """
    table_name = params.table_name
    target_col = params.target_column
    time_col   = params.time_column or "created"

    # Qualify table name
    if "." not in table_name:
        table_name = f"masterdb.{table_name}"

    available_cols = _get_table_columns(table_name)
    is_count = params.aggregation == "count" or target_col.lower() == "id"

    joins         = []
    joined_tables = set()
    where_clauses = []

    # ---- Helper: safe join builder ----------------------------------------
    def add_join(local_col: str, remote_table: str, remote_col: str = "id"):
        if remote_table not in joined_tables:
            joins.append(
                f"JOIN {remote_table} ON {table_name}.{local_col} = {remote_table}.{remote_col}"
            )
            joined_tables.add(remote_table)

    # ---- 1. Time boundary (leakage prevention) ----------------------------
    where_clauses.append(f"{table_name}.{time_col} < CURRENT_DATE")

    # ---- 2. User-requested filters ----------------------------------------
    for field, value in params.filters.items():
        field = str(field).strip("\"' ")  # extra safety strip

        # -- Business line (e.g. UPS) --
        if field == "business_line":
            if "business_line_id" in available_cols:
                clean_val = str(value).replace("'", "''")
                where_clauses.append(
                    f"{table_name}.business_line_id IN "
                    f"(SELECT id FROM masterdb.business_lines WHERE name ILIKE '%{clean_val}%')"
                )
            continue

        # -- Branch name (e.g. Hyderabad) --
        if field == "branch":
            if "branch_id" in available_cols:
                add_join("branch_id", "masterdb.branches")
                clean_val = str(value).replace("'", "''")
                where_clauses.append(f"masterdb.branches.name ILIKE '%{clean_val}%'")
            continue

        # -- Branch ID --
        if field == "branch_id":
            if "branch_id" in available_cols:
                try:
                    where_clauses.append(f"{table_name}.branch_id = {int(value)}")
                except (ValueError, TypeError):
                    pass
            continue

        # -- Product category (e.g. VRT, Battery, UPS) --
        if field in ("category", "product_category"):
            cat_cols = [c for c in available_cols if "category" in c.lower()]
            if cat_cols:
                clean_val = str(value).replace("'", "''")
                where_clauses.append(
                    f"{table_name}.{cat_cols[0]} IN "
                    f"(SELECT id FROM masterdb.product_categories WHERE name ILIKE '%{clean_val}%')"
                )
            continue

        # -- Tenancy: only apply if the table actually has the column AND value is meaningful --
        if field in ("rc_id", "org_id"):
            col = "rc_id" if "rc_id" in available_cols else ("org_id" if "org_id" in available_cols else None)
            if col:
                try:
                    where_clauses.append(f"{table_name}.{col} = {int(value)}")
                except (ValueError, TypeError):
                    pass
            continue

        # -- Status --
        if field == "status":
            status_cols = [c for c in available_cols if "status" in c.lower()]
            if status_cols:
                clean_val = str(value).replace("'", "''")
                where_clauses.append(f"{table_name}.{status_cols[0]} = '{clean_val}'")
            continue

        # -- Sales user / username (e.g. Rajesh, Deepak) --
        if field == "sales_user":
            user_col_candidates = [c for c in available_cols if c in ("created_by", "user_id", "sales_person_id", "assigned_to")]
            if user_col_candidates:
                clean_val = str(value).replace("'", "''")
                where_clauses.append(
                    f"{table_name}.{user_col_candidates[0]} IN "
                    f"(SELECT id FROM masterdb.users WHERE username ILIKE '%{clean_val}%')"
                )
            continue

        # -- Generic: only apply if column exists --
        if field in available_cols:
            clean_val = str(value).replace("'", "''")
            if isinstance(value, (int, float)):
                where_clauses.append(f"{table_name}.{field} = {value}")
            else:
                where_clauses.append(f"{table_name}.{field} = '{clean_val}'")

    # ---- 3. Soft-delete filter (only when column confirmed present) --------
    if "deleted" in available_cols:
        where_clauses.append(f"{table_name}.deleted::int = 0")

    where_sql = " AND ".join(where_clauses) if where_clauses else "TRUE"

    # ---- 4. GROUP BY / Join resolution ------------------------------------
    group_col = params.group_by
    if group_col and group_col not in available_cols:
        if "branch" in group_col.lower() and "branch_id" in available_cols:
            add_join("branch_id", "masterdb.branches")
            group_col = "masterdb.branches.name"
        elif "user" in group_col.lower() and ("user_id" in available_cols or "created_by" in available_cols):
            join_col = "user_id" if "user_id" in available_cols else "created_by"
            add_join(join_col, "masterdb.users")
            group_col = "masterdb.users.username"
        elif "category" in group_col.lower():
            cat_cols = [c for c in available_cols if "category" in c.lower()]
            if cat_cols:
                group_col = f"{table_name}.{cat_cols[0]}"

    join_sql = " ".join(joins)

    # ---- 5. Build final SELECT --------------------------------------------
    if group_col:
        agg_func  = "COUNT(*)" if is_count else f"SUM({table_name}.{target_col})"
        query = (
            f"SELECT {agg_func} AS value, "
            f"DATE_TRUNC('day', {table_name}.{time_col}) AS date, "
            f"{group_col} AS \"group\" "
            f"FROM {table_name} {join_sql} "
            f"WHERE {where_sql} "
            f"GROUP BY DATE_TRUNC('day', {table_name}.{time_col}), {group_col} "
            f"ORDER BY date ASC"
        )
    else:
        query = (
            f"SELECT {table_name}.{target_col} AS value, "
            f"{table_name}.{time_col} AS date "
            f"FROM {table_name} {join_sql} "
            f"WHERE {where_sql} "
            f"ORDER BY {table_name}.{time_col} ASC"
        )

    logger.info(f"Prediction SQL: {query}")

    engine = _get_engine()
    if engine is None:
        logger.error("No SQLAlchemy engine available; returning empty DataFrame")
        return pd.DataFrame()

    with engine.connect() as conn:
        df = pd.read_sql(query, conn)

    if not df.empty:
        df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0)

    logger.info(f"Fetched {len(df)} rows for prediction")
    return df


def get_region_hierarchy(entity_id: int, entity_type: str = "branch") -> Optional[Dict[str, Any]]:
    """Fetches the region hierarchy for a given branch or entity."""
    if entity_type != "branch":
        return None

    query = f"SELECT id, name, region_id FROM masterdb.branches WHERE id = {entity_id}"
    engine = _get_engine()
    if engine is None:
        return None

    with engine.connect() as conn:
        df = pd.read_sql(query, conn)

    if not df.empty:
        return df.iloc[0].to_dict()
    return None
