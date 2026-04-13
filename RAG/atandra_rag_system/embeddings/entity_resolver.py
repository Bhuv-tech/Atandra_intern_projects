import logging
import re
from typing import Any, Dict, List, Tuple

from cachetools import TTLCache
from rapidfuzz import fuzz, process

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# CACHE
# ---------------------------------------------------------------------------

_dynamic_cache = TTLCache(maxsize=128, ttl=300)
_master_cache = TTLCache(maxsize=128, ttl=3600)

MASTER_TABLES = {
    "branches",
    "products",
    "product_models",
    "product_categories",
    "payment_statuses",
    "production_statuses",
    "billing_statuses",
    "prs_statuses",
    "financial_years",
    "category_segments",
    "sub_segments",
    "companies",
    "dealers",
    "business_lines",
    "users",
}

# ---------------------------------------------------------------------------
# CITY → BRANCH CODE MAP
# ---------------------------------------------------------------------------

CITY_CODE_MAP: Dict[str, str] = {
    "ahmedabad": "Ahm",
    "ahm": "Ahm",
    "bangalore": "Blr",
    "bengaluru": "Blr",
    "blr": "Blr",
    "chennai": "Chn",
    "chn": "Chn",
    "coimbatore": "Cbe",
    "cbe": "Cbe",
    "delhi": "Del",
    "del": "Del",
    "hyderabad": "Hyd",
    "hyd": "Hyd",
    "kolkata": "Kol",
    "kol": "Kol",
    "mumbai": "Mum",
    "mum": "Mum",
    "mumby": "Mum",
    "pune": "Pun",
    "pun": "Pun",
}

# ---------------------------------------------------------------------------
# DB CONNECTION
# ---------------------------------------------------------------------------

def _make_connection(conn_params: dict[str, Any]):
    try:
        import psycopg2
        return psycopg2.connect(**conn_params)
    except ModuleNotFoundError:
        import psycopg
        return psycopg.connect(**conn_params)


def _fetch_column_values(
    conn_params: dict[str, Any],
    table: str,
    col: str,
    schema_name: str = "masterdb",
    limit: int = 1000,
) -> list[str]:
    cache_key = f"{schema_name}.{table}.{col}.{limit}"
    cache = _master_cache if table in MASTER_TABLES else _dynamic_cache

    if cache_key in cache:
        return cache[cache_key]

    values: list[str] = []
    try:
        conn = _make_connection(conn_params)
        cur = conn.cursor()

        cur.execute(
            """
            SELECT 1
            FROM information_schema.columns
            WHERE table_schema = %s AND table_name = %s AND column_name = 'deleted'
            """,
            (schema_name, table),
        )
        has_deleted = cur.fetchone() is not None

        deleted_clause = "WHERE deleted::int = 0" if has_deleted else ""
        query = f"""
            SELECT DISTINCT {col}
            FROM {schema_name}.{table}
            {deleted_clause}
            ORDER BY {col}
            LIMIT {limit}
        """
        cur.execute(query)
        rows = cur.fetchall()
        values = [str(r[0]).strip() for r in rows if r and r[0] is not None]

        cur.close()
        conn.close()
    except Exception as e:
        logger.warning("Entity fetch failed for %s.%s.%s: %s", schema_name, table, col, e)

    cache[cache_key] = values
    return values


# ---------------------------------------------------------------------------
# CLEANING / TOKENIZATION
# ---------------------------------------------------------------------------

BUSINESS_SUFFIXES = r"(\b(pvt|ltd|limited|private|corp|corporation|llp|inc|incorporated|services|solutions|india|industries|p\.\s*ltd|pvt\.\s*ltd)\b)"


def _clean_text(value: str) -> str:
    s = value.lower()
    s = re.sub(BUSINESS_SUFFIXES, "", s)
    s = re.sub(r"[^\w\s\-]", " ", s)
    return " ".join(s.split())


def _tokenize(text: str, max_n: int = 4) -> list[str]:
    words = re.findall(r"[\w\-]+", text.lower())
    tokens = list(words)
    for n in range(2, min(max_n + 1, len(words) + 1)):
        tokens.extend(" ".join(words[i:i+n]) for i in range(len(words) - n + 1))
    return tokens


def fuzzy_resolve(
    user_term: str,
    candidates: list[str],
    cutoff: float = 85.0,
    limit: int = 5,
) -> list[tuple[str, float]]:
    if not user_term.strip() or not candidates:
        return []

    matches = process.extract(
        _clean_text(user_term),
        candidates,
        scorer=fuzz.WRatio,
        processor=_clean_text,
        score_cutoff=cutoff,
        limit=limit,
    )
    return [(candidate, score / 100.0) for candidate, score, _ in matches]


# ---------------------------------------------------------------------------
# SPECIALIZED RESOLVERS
# ---------------------------------------------------------------------------

def resolve_branch_from_question(
    question: str,
    branch_name_candidates: list[str] | None = None,
) -> list[tuple[str, float]]:
    q = question.lower()
    prefix = None
    if "ims" in q:
        prefix = "IMS"
    elif "ems" in q:
        prefix = "EMS"

    matches: list[tuple[str, float]] = []

    for city, code in CITY_CODE_MAP.items():
        if city in q:
            if prefix:
                guess = f"{prefix}-{code}"
                if branch_name_candidates:
                    for candidate in branch_name_candidates:
                        if candidate.lower() == guess.lower():
                            matches.append((candidate, 0.98))
                else:
                    matches.append((guess, 0.98))
            elif branch_name_candidates:
                for candidate in branch_name_candidates:
                    if f"-{code}".lower() in candidate.lower():
                        matches.append((candidate, 0.92))

    if not matches and prefix and branch_name_candidates:
        for candidate in branch_name_candidates:
            if candidate.lower().startswith(prefix.lower()):
                matches.append((candidate, 0.80))

    best: dict[str, float] = {}
    for value, score in matches:
        best[value] = max(best.get(value, 0.0), score)

    return sorted(best.items(), key=lambda x: x[1], reverse=True)


ENTITY_LOOKUPS = [
    ("branch", "branches", "name", ["branch", "city", "office", "location", "region", "ims", "ems"]),
    ("product", "products", "name", ["product", "products", "equipment", "machine", "ups", "transformer"]),
    ("product_model", "product_models", "model_name", ["model", "models", "kva"]),
    ("product_category", "product_categories", "name", ["category", "product category"]),
    ("payment_status", "payment_statuses", "name", ["payment status", "pending payment", "cleared", "received"]),
    ("production_status", "production_statuses", "name", ["production", "dispatch", "dispatched", "in production"]),
    ("billing_status", "billing_statuses", "name", ["billing status", "billed", "billing pending"]),
    ("prs_status", "prs_statuses", "name", ["prs", "prs status"]),
    ("financial_year", "financial_years", "year_label", ["fy", "financial year"]),
    ("segment", "category_segments", "name", ["segment", "vertical"]),
    ("sub_segment", "sub_segments", "name", ["sub segment", "subsegment"]),
    ("company", "companies", "company_name", ["company", "customer", "client", "billing company"]),
    ("dealer", "dealers", "dealer_name", ["dealer"]),
    ("business_line", "business_lines", "name", ["business group", "business line", "pce", "ems", "ups"]),
    ("user", "users", "username", ["user", "employee", "staff", "collected by", "created by"]),
]

MINIMUM_MATCH_CONFIDENCE = 0.85
MAX_VALUES_PER_LABEL = 3
MAX_LOOKUPS = 4


def expand_question(
    question: str,
    conn_params: dict[str, Any],
    history: list[dict[str, str]] | None = None,
    schema_name: str = "masterdb",
    trigger_hints: set[str] | None = None,
) -> tuple[str, dict[str, list[str]], dict[str, dict[str, float]]]:
    resolved: dict[str, list[str]] = {}
    resolved_scores: dict[str, dict[str, float]] = {}
    
    # Context Stitching: If history exists, use the last few user questions to enrich tokens
    context_tokens: list[str] = []
    if history:
        # Take the last 2 user questions to pick up implied entities
        user_history = [m["content"] for m in history if m["role"] == "user"]
        for old_q in user_history[-2:]:
            context_tokens.extend(_tokenize(old_q))

    q_low = question.lower()
    tokens = _tokenize(question)
    
    # If the current question is short or looks like a follow-up, prioritize history tokens
    is_short_followup = len(tokens) < 5 or any(x in q_low for x in ["also", "now", "only", "instead", "them", "those"])
    search_tokens = tokens + (context_tokens if is_short_followup else [])
    
    lookups_done = 0

    # Branch special handling
    branch_triggered = any(x in q_low for x in ["branch", "city", "office", "location", "region", "ims", "ems"])
    if trigger_hints is not None:
        branch_triggered = branch_triggered and "branch" in trigger_hints

    if branch_triggered and lookups_done < MAX_LOOKUPS:
        branch_candidates = _fetch_column_values(
            conn_params=conn_params,
            table="branches",
            col="name",
            schema_name=schema_name,
        )
        branch_matches = resolve_branch_from_question(question, branch_candidates)
        if branch_matches:
            selected = branch_matches[:MAX_VALUES_PER_LABEL]
            resolved["branch"] = [v for v, _ in selected]
            resolved_scores["branch"] = {v: s for v, s in selected}
            lookups_done += 1

    # Generic fuzzy resolution
    for label, table, col, triggers in ENTITY_LOOKUPS:
        if lookups_done >= MAX_LOOKUPS:
            break

        if label == "branch" and "branch" in resolved:
            continue

        if not any(t in q_low for t in triggers):
            continue

        if trigger_hints is not None and label not in trigger_hints:
            continue

        candidates = _fetch_column_values(
            conn_params=conn_params,
            table=table,
            col=col,
            schema_name=schema_name,
        )
        if not candidates:
            continue

        hits: dict[str, float] = {}

        for token in search_tokens:
            if len(token.strip()) < 3:
                continue

            for value, score in fuzzy_resolve(token, candidates, cutoff=MINIMUM_MATCH_CONFIDENCE * 100):
                if score >= MINIMUM_MATCH_CONFIDENCE:
                    hits[value] = max(hits.get(value, 0.0), score)

        if hits:
            ordered = sorted(hits.items(), key=lambda x: x[1], reverse=True)[:MAX_VALUES_PER_LABEL]
            resolved[label] = [v for v, _ in ordered]
            resolved_scores[label] = {v: s for v, s in ordered}
            lookups_done += 1

    return question, resolved, resolved_scores


def clear_cache() -> None:
    _dynamic_cache.clear()
    _master_cache.clear()