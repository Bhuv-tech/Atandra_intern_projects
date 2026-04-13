import logging
from typing import Any, Dict, List

from .chroma_store import ChromaStoreManager
from .chunk import RAG_CONFIG, SCHEMA_NAME, CHUNKS

logger = logging.getLogger(__name__)

# Global ChromaDB-backed store
vector_store = ChromaStoreManager()


def _chunk_index() -> Dict[str, Dict[str, Any]]:
    return {chunk["chunk_id"]: chunk for chunk in CHUNKS}


def _build_chunk_metadata(chunk_def: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": chunk_def.get("type"),
        "schema": SCHEMA_NAME,
        "always_inject": str(chunk_def.get("always_inject", False)),
        "domain": chunk_def.get("domain", "global"),
    }


def _detect_query_signals(question: str) -> Dict[str, bool]:
    q = question.lower()

    return {
        "billing": any(term in q for term in [
            "billed", "unbilled", "billing", "invoice", "invoice no",
            "invoice_no", "partially billed", "partial billing"
        ]),
        "chart": any(term in q for term in [
            "chart", "graph", "trend", "distribution", "compare",
            "comparison", "bar", "line", "pie", "donut", "ranking", "top"
        ]),
        "branch": any(term in q for term in [
            "branch", "city", "office", "region", "chennai", "pune", "bangalore"
        ]),
        "product": any(term in q for term in [
            "product", "model", "equipment", "machine", "ups", "transformer"
        ]),
        "status": any(term in q for term in [
            "status", "pending", "cleared", "dispatched", "production", "billed"
        ]),
        "fanout_risk": any(term in q for term in [
            "collected", "collection", "outstanding", "item", "freight",
            "financial summary", "value vs collected", "invoice per item"
        ]),
        "financial_year": any(term in q for term in [
            "fy", "financial year", "2024-25", "2025-26", "segment", "sub segment"
        ]),
        "company": any(term in q for term in [
            "company", "dealer", "customer", "client"
        ]),
    }


def _score_boost(chunk_id: str, meta: Dict[str, Any], signals: Dict[str, bool], question: str) -> float:
    boost = 0.0
    chunk_type = str(meta.get("type", "")).lower()
    q = question.lower()

    # Global policy is always valuable
    if chunk_id == "global_sql_policy":
        boost += 0.25

    # Domain routing
    if signals["billing"] and (chunk_id == "oan_domain_min" or chunk_type == "domain"):
        boost += 0.20

    # Chart routing
    if signals["chart"] and chunk_type == "chart":
        boost += 0.18

    # Entity + dim routing
    if signals["branch"] and ("branch" in chunk_id):
        boost += 0.16

    if signals["product"] and ("product" in chunk_id or "model" in chunk_id):
        boost += 0.16

    if signals["status"] and ("status" in chunk_id):
        boost += 0.16

    if signals["financial_year"] and ("financial_year" in chunk_id or "segment" in chunk_id):
        boost += 0.14

    if signals["company"] and ("company" in chunk_id or "dealer" in chunk_id):
        boost += 0.14

    if signals["fanout_risk"] and chunk_type == "fanout":
        boost += 0.17

    # Mild type priors
    if chunk_type == "policy":
        boost += 0.06
    elif chunk_type == "entity":
        boost += 0.05
    elif chunk_type == "dim":
        boost += 0.04

    # Question lexical overlap against chunk id
    chunk_id_tokens = chunk_id.lower().replace(".", " ").replace("_", " ").split()
    overlap = sum(1 for token in chunk_id_tokens if token in q)
    boost += 0.01 * overlap

    return boost


# SQL pattern injection removed as new chunks are self-contained


def retrieve_chunks(
    question: str,
    k: int = 5,
    context_filter: dict | None = None,
    debug: bool = False,
) -> dict[str, Any]:
    """
    Finalized ChromaDB retrieval aligned to chunk.py:
    - schema filtering
    - hybrid retrieval (vector + lexical)
    - intent-aware reranking
    - mandatory always_include chunks
    - always_pair_with dependency injection
    - SQL pattern enrichment
    """
    global vector_store

    try:
        default_filter = RAG_CONFIG.get("filter_metadata", {"schema": SCHEMA_NAME})
        merged_filter = {**default_filter, **(context_filter or {})}

        # Pull broader candidate pool, rerank locally
        raw_results = vector_store.hybrid_search(
            question=question,
            top_k=max(k * 4, 12),
            metadata_filter=merged_filter if merged_filter else None,
        )

        if not raw_results:
            return {"ids": [], "documents": [], "metadatas": [], "distances": []}

        chunk_map = _chunk_index()
        signals = _detect_query_signals(question)
        always_include = set(RAG_CONFIG.get("always_include", []))

        scored_items: List[Dict[str, Any]] = []

        for item in raw_results:
            chunk_id = item["id"]
            meta = item.get("metadata") or {}
            distance = float(item.get("distance", 1.0))
            hybrid_score = float(item.get("hybrid_score", 0.0))
            boost = _score_boost(chunk_id, meta, signals, question)

            final_score = hybrid_score + boost

            scored_items.append(
                {
                    "id": chunk_id,
                    "doc": item["content"],
                    "meta": meta,
                    "dist": distance,
                    "score": final_score,
                }
            )

        scored_items.sort(key=lambda x: x["score"], reverse=True)

        final_selection: List[Dict[str, Any]] = []
        seen_ids = set()

        # 1. Mandatory chunks first
        for mandatory_id in always_include:
            if mandatory_id in seen_ids:
                continue

            existing = next((x for x in scored_items if x["id"] == mandatory_id), None)
            if existing:
                final_selection.append(existing)
            elif mandatory_id in chunk_map:
                chunk_def = chunk_map[mandatory_id]
                final_selection.append(
                    {
                        "id": mandatory_id,
                        "doc": chunk_def.get("content", ""),
                        "meta": _build_chunk_metadata(chunk_def),
                        "dist": 0.0,
                        "score": 999.0,
                    }
                )
            seen_ids.add(mandatory_id)

        # 2. Best reranked chunks
        for item in scored_items:
            if item["id"] not in seen_ids and len(final_selection) < k:
                final_selection.append(item)
                seen_ids.add(item["id"])

        # 3. Dependency injection from always_pair_with
        pair_candidates: List[str] = []
        for selected in final_selection:
            chunk_def = chunk_map.get(selected["id"], {})
            for pair_id in chunk_def.get("always_pair_with", []):
                if pair_id not in seen_ids and pair_id in chunk_map:
                    pair_candidates.append(pair_id)

        for pair_id in pair_candidates:
            if len(final_selection) >= k:
                break
            pair_chunk = chunk_map[pair_id]
            final_selection.append(
                {
                    "id": pair_id,
                    "doc": pair_chunk.get("content", ""),
                    "meta": _build_chunk_metadata(pair_chunk),
                    "dist": 0.0,
                    "score": 0.0,
                }
            )
            seen_ids.add(pair_id)

        # 4. Final preparation
        enriched_documents: List[str] = [item["doc"] for item in final_selection]

        if debug:
            logger.info(
                "retrieve_chunks | q=%s | selected=%s",
                question,
                [(x["id"], round(x["score"], 4)) for x in final_selection],
            )

        return {
            "ids": [item["id"] for item in final_selection],
            "documents": enriched_documents,
            "metadatas": [item["meta"] for item in final_selection],
            "distances": [item["dist"] for item in final_selection],
        }

    except Exception as e:
        logger.exception("retrieve_chunks logic error: %s", e)
        return {"ids": [], "documents": [], "metadatas": [], "distances": []}