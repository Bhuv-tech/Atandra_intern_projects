import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

DEFAULT_TELEMETRY_PATH = os.getenv("TELEMETRY_PATH", "telemetry.jsonl")
logger = logging.getLogger(__name__)


class TelemetryManager:
    """
    Structured telemetry manager for the RAG pipeline.
    Writes JSONL events for traceability and debugging.
    """

    def __init__(self, log_path: str = DEFAULT_TELEMETRY_PATH):
        self.log_path = log_path

    def _build_event(self, event_type: str, data: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            **data,
        }

    def log_event(self, event_type: str, data: Dict[str, Any]) -> None:
        event = self._build_event(event_type, data)
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, default=str, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error("Telemetry logging failed: %s", e)

    def log_pipeline_trace(self, trace_id: str, question: str, steps: Dict[str, Any]) -> None:
        self.log_event(
            "pipeline_trace",
            {
                "trace_id": trace_id,
                "question": question,
                "steps": steps,
            },
        )

    def log_sql_stages(
        self,
        trace_id: str,
        question: str,
        *,
        original_sql: Optional[str] = None,
        cleaned_sql: Optional[str] = None,
        policy_sql: Optional[str] = None,
        limit_sql: Optional[str] = None,
        final_sql: Optional[str] = None,
        repaired_sql: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        stages: Dict[str, Any] = {}

        if original_sql is not None:
            stages["original_sql"] = original_sql
        if cleaned_sql is not None:
            stages["cleaned_sql"] = cleaned_sql
        if policy_sql is not None:
            stages["policy_sql"] = policy_sql
        if limit_sql is not None:
            stages["limit_sql"] = limit_sql
        if final_sql is not None:
            stages["final_sql"] = final_sql
        if repaired_sql is not None:
            stages["repaired_sql"] = repaired_sql
        if error is not None:
            stages["error"] = error

        self.log_event(
            "sql_stages",
            {
                "trace_id": trace_id,
                "question": question,
                "stages": stages,
            },
        )

    def log_retrieval(
        self,
        trace_id: str,
        question: str,
        *,
        retrieved_ids: list[str],
        retrieved_count: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.log_event(
            "retrieval",
            {
                "trace_id": trace_id,
                "question": question,
                "retrieved_ids": retrieved_ids,
                "retrieved_count": retrieved_count,
                "metadata": metadata or {},
            },
        )

    def log_llm_usage(
        self,
        trace_id: str,
        *,
        model_name: str,
        usage: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.log_event(
            "llm_usage",
            {
                "trace_id": trace_id,
                "model_name": model_name,
                "usage": usage or {},
            },
        )


telemetry = TelemetryManager()