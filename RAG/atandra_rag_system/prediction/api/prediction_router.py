from fastapi import APIRouter, HTTPException
from ..schemas.prediction import PredictionRequest, PredictionResult
from ..services.prediction_service import process_prediction_request

router = APIRouter(prefix="/api/prediction", tags=["prediction"])

@router.post("/query", response_model=PredictionResult)
async def query_prediction(request: PredictionRequest):
    """
    Main endpoint for processing natural language prediction requests.
    """
    # The process_prediction_request expects the PredictionRequest object
    result = await process_prediction_request(request)
    if result.status == "error" and "internal error" in result.message.lower():
        raise HTTPException(status_code=500, detail=result.message)
    return result

@router.get("/health")
def prediction_health():
    """
    Health check for the prediction module.
    """
    return {"status": "ok", "module": "prediction_engine"}

@router.get("/metadata")
def prediction_metadata():
    """
    Returns information about supported prediction domains and logic.
    """
    return {
        "supported_domains": ["leads", "billing", "orders", "branch_performance", "opportunities"],
        "task_types": ["forecast", "classification", "regression"],
        "tiered_fallback": True,
        "hierarchy_source": "postgresql.region_id"
    }
