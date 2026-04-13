import os
import logging
from typing import Any, Optional, List, Dict

import chromadb
from sentence_transformers import SentenceTransformer

from .chunk import get_chunks

logger = logging.getLogger(__name__)


class ChromaStoreManager:
    """
    ChromaDB store manager aligned to chunk.py.

    Features:
    - persistent ChromaDB collection
    - embedding-based vector indexing
    - metadata-safe chunk sync
    - vector search
    - lightweight lexical search for hybrid retrieval
    """

    def __init__(self, path: str = None, collection_name: str = "rag_schema_chunks"):
        self.db_path = path or os.getenv("CHROMA_DB_PATH", "./chroma_db")
        self.collection_name = collection_name
        self.model_name = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

        logger.info("Initializing ChromaDB at %s", self.db_path)
        self.client = chromadb.PersistentClient(path=self.db_path)

        logger.info("Loading embedding model: %s", self.model_name)
        self.model = SentenceTransformer(self.model_name)

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def embed_text(self, text: str) -> List[float]:
        return self.model.encode(text).tolist()

    def _normalize_metadata(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        """
        Chroma metadata must contain only primitive values.
        """
        normalized: Dict[str, Any] = {}
        for k, v in meta.items():
            if isinstance(v, (str, int, float, bool)) or v is None:
                normalized[k] = v
            else:
                normalized[k] = str(v)
        return normalized

    def _build_where_filter(self, metadata_filter: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not metadata_filter:
            return None

        items = []
        for k, v in metadata_filter.items():
            if isinstance(v, list):
                if not v:
                    continue  # Ignore empty list constraints
                items.append({k: {"$in": v}})
            else:
                items.append({k: v})

        if not items:
            return None
        if len(items) == 1:
            return items[0]
        return {"$and": items}

    def sync_chunks(self, reset: bool = False) -> Dict[str, Any]:
        """
        Upserts all chunks from chunk.py into ChromaDB.
        Use reset=True after chunk changes.
        """
        if reset:
            logger.info("Resetting ChromaDB collection: %s", self.collection_name)
            try:
                self.client.delete_collection(self.collection_name)
            except Exception:
                logger.warning("Collection delete skipped or already absent: %s", self.collection_name)

            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        chunks = get_chunks()
        if not chunks:
            logger.warning("No chunks found to sync.")
            return {"status": "no_chunks", "chunks_total": 0, "collection": self.collection_name}

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        embeddings: List[List[float]] = []

        for chunk in chunks:
            chunk_id = chunk["chunk_id"]
            content = chunk["content"]
            
            ids.append(chunk_id)
            documents.append(content)
            
            # Extract metadata from flat structure
            meta = {
                "type": chunk.get("type", "general"),
                "domain": chunk.get("domain", "global"),
                "always_inject": str(chunk.get("always_inject", False))
            }
            metadatas.append(self._normalize_metadata(meta))
            embeddings.append(self.embed_text(content))

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        logger.info("Synced %s chunks to ChromaDB.", len(ids))
        return {
            "status": "success",
            "chunks_total": len(ids),
            "collection": self.collection_name,
        }

    def similarity_search(
        self,
        question: str,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Pure vector similarity search.
        Lower distance is better.
        """
        query_embedding = self.embed_text(question)
        where = self._build_where_filter(metadata_filter)

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        formatted: List[Dict[str, Any]] = []
        ids = results.get("ids", [[]])
        docs = results.get("documents", [[]])
        metas = results.get("metadatas", [[]])
        dists = results.get("distances", [[]])

        if ids and ids[0]:
            for i in range(len(ids[0])):
                formatted.append(
                    {
                        "id": ids[0][i],
                        "content": docs[0][i],
                        "metadata": metas[0][i],
                        "distance": float(dists[0][i]),
                    }
                )

        return formatted

    def lexical_search(
        self,
        question: str,
        top_k: int = 5,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Lightweight keyword search over chunk content.
        This is not full BM25, but a practical lexical layer for hybrid retrieval.
        """
        q_tokens = [t.strip().lower() for t in question.replace("-", " ").split() if t.strip()]
        where_filter = metadata_filter or {}

        hits: List[Dict[str, Any]] = []
        for chunk in get_chunks():
            # Apply simple metadata filtering on the flat structure
            matched = True
            for k, v in where_filter.items():
                if isinstance(v, list):
                    if not v:
                        continue # Ignore empty
                    if chunk.get(k) not in v:
                        matched = False
                        break
                else:
                    if chunk.get(k) != v:
                        matched = False
                        break
            if not matched:
                continue

            text = chunk["content"].lower()
            token_hits = sum(1 for token in q_tokens if token in text)

            if token_hits > 0:
                hits.append(
                    {
                        "id": chunk["chunk_id"],
                        "content": chunk["content"],
                        "metadata": {
                            "type": chunk.get("type"),
                            "domain": chunk.get("domain"),
                        },
                        "lexical_score": float(token_hits),
                    }
                )

        hits.sort(key=lambda x: x["lexical_score"], reverse=True)
        return hits[:top_k]

    def hybrid_search(
        self,
        question: str,
        top_k: int = 8,
        metadata_filter: Optional[Dict[str, Any]] = None,
        vector_k: Optional[int] = None,
        lexical_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid retrieval = vector + lexical.
        Returns merged candidates with:
        - distance (if from vector)
        - lexical_score (if from lexical)
        - hybrid_score (higher is better)
        """
        vector_k = vector_k or max(top_k * 3, 12)
        lexical_k = lexical_k or max(top_k * 3, 12)

        vector_hits = self.similarity_search(
            question=question,
            top_k=vector_k,
            metadata_filter=metadata_filter,
        )
        lexical_hits = self.lexical_search(
            question=question,
            top_k=lexical_k,
            metadata_filter=metadata_filter,
        )

        merged: Dict[str, Dict[str, Any]] = {}

        for item in vector_hits:
            merged[item["id"]] = {
                "id": item["id"],
                "content": item["content"],
                "metadata": item.get("metadata", {}),
                "distance": float(item.get("distance", 1.0)),
                "lexical_score": 0.0,
            }

        for item in lexical_hits:
            if item["id"] in merged:
                merged[item["id"]]["lexical_score"] = float(item["lexical_score"])
            else:
                merged[item["id"]] = {
                    "id": item["id"],
                    "content": item["content"],
                    "metadata": item.get("metadata", {}),
                    "distance": 1.0,
                    "lexical_score": float(item["lexical_score"]),
                }

        merged_results: List[Dict[str, Any]] = []
        for item in merged.values():
            vector_score = max(0.0, 1.0 - float(item["distance"]))  # higher is better
            lexical_score = float(item["lexical_score"])
            hybrid_score = (0.75 * vector_score) + (0.25 * lexical_score)

            item["hybrid_score"] = hybrid_score
            merged_results.append(item)

        merged_results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return merged_results[:top_k]


