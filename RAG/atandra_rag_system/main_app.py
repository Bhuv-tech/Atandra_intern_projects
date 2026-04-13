from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from dotenv import load_dotenv
load_dotenv()

from embeddings.retrieval import retrieve_chunks
from embeddings.llm import build_llm_prompt, generate_sql_with_gemini
from embeddings.pipeline import run_rag_pipeline


from prediction.api.prediction_router import router as prediction_router

app = FastAPI(title="RAG SQL Generator")

# Include the Prediction Router
app.include_router(prediction_router)

@app.on_event("startup")
def startup_event():
    import logging
    from embeddings.chroma_store import ChromaStoreManager
    logger = logging.getLogger("main_app")
    store = ChromaStoreManager()
    try:
        count = store.collection.count()
        if count == 0:
            logger.info("ChromaDB collection is empty. Syncing chunks...")
            store.sync_chunks()
        else:
            logger.info(f"ChromaDB ready with {count} chunks.")
    except Exception as e:
        logger.error(f"Failed to initialize ChromaDB: {e}")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    history: list[dict[str, str]] | None = None


def clean_sql(text: str) -> str:
    """
    Remove markdown formatting if Gemini returns ```sql blocks
    """
    text = text.strip()

    if text.startswith("```"):
        text = text.replace("```sql", "").replace("```", "").strip()

    return text


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/generate-sql")
def generate_sql(request: QueryRequest, http_request: Request):
    try:
        import os


        business_conn_params = {
            "host": os.getenv("PGHOST"),
            "port": int(os.getenv("PGPORT", 5432)),
            "dbname": os.getenv("PGDATABASE"),
            "user": os.getenv("PGUSER"),
            "password": os.getenv("PGPASSWORD"),
            "connect_timeout": 10
        }

        # Use full RAG pipeline
        result = run_rag_pipeline(
            question=request.question,
            history=request.history,
            business_conn_params=business_conn_params,
            schema_override="masterdb"
        )

        # We now return 200 for logical/schema errors so the frontend can display them to the user

        # Step 4 — Return response
        accept = (http_request.headers.get("accept") or "").lower()
        sql_query = result.get("sql", "")
        
        # Log SQL to terminal as requested by user
        print("\n" + "="*50)
        print(f"GENERATED SQL FOR: {request.question}")
        print("-" * 50)
        print(f"{sql_query}")
        print("="*50 + "\n")

        if "text/plain" in accept:
            return PlainTextResponse(sql_query)

        return {
            "sql_query": sql_query,
            "type": result.get("type"),
            "data": result.get("value") if result.get("type") in ["data", "figure"] else result.get("value"),
            "insights": result.get("insights"),
            "prediction": result.get("prediction"),
            "metric_trend": result.get("metric_trend"),
            "chart_type": result.get("chart_type"),
            "title": result.get("title"),
            "label": result.get("label"),
            "resolved": result.get("resolved"),
            "usage": result.get("usage"),
            "model_name": result.get("model_name"),
            "debug": result.get("debug")
        }

    except HTTPException:
        raise

    except Exception as e:
        msg = str(e)

        if "RESOURCE_EXHAUSTED" in msg or "quota" in msg.lower() or "429" in msg:
            raise HTTPException(
                status_code=429,
                detail="I'm a bit overwhelmed right now! I've reached my query limit for the moment. Could you wait a few seconds and try again? ✨"
            )

        if "GEMINI_API_KEY" in msg:
            raise HTTPException(
                status_code=500,
                detail="GEMINI_API_KEY is not set for the server process."
            )

        raise HTTPException(status_code=500, detail=msg)