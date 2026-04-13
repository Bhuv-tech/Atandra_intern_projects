import logging
from typing import Dict, Any, Optional
from ..llm.parser import parse_prediction_request, generate_ai_prediction_insight
from ..db.prediction_queries import fetch_historical_data
from ..processing.models import run_prediction_pipeline
from ..schemas.prediction import PredictionRequest, PredictionResult

logger = logging.getLogger(__name__)

async def process_prediction_request(request: PredictionRequest) -> PredictionResult:
    """
    The main prediction orchestrator service.
    1. Parse NL request -> Deterministic PredictionParams (No AI)
    2. Validate parameters
    3. Fetch historical data from PostgreSQL
    4. Run prediction models
    5. Generate AI Narrative/Suggestion (Optional AI)
    6. Return result
    """
    
    # 1. Parse LLM
    params = parse_prediction_request(request.query)
    if not params:
        return PredictionResult(
            status="error",
            message="I couldn't map that request to a supported prediction workflow.",
            task_type="unknown",
            interpreted_query=request.query,
            predictions=[],
            historical_data=[],
            confidence_level="low",
            explanation="Failed to understand prediction parameters from input.",
            chart_config={}
        )
    
    try:
        # 2. Fetch Data (Inject context)
        if request.org_id:
            params.filters["rc_id"] = request.org_id
        if request.branch_id:
            params.filters["branch_id"] = request.branch_id
            
        df = fetch_historical_data(params)
        
        # 3. Process Models
        result = run_prediction_pipeline(params, df)
        
        # 4. Generate AI Suggestion (Optional, falls back gracefully)
        try:
            ai_explanation = generate_ai_prediction_insight(result, params)
            result.explanation = ai_explanation
        except Exception as ai_e:
            logger.warning(f"Failed to generate AI suggestion: {ai_e}")
            # Keep the model-generated explanation as fallback
            
        # 5. Final adjustments
        result.interpreted_query = params.interpreted_query
        
        # Merge model-level metadata with service metadata
        current_metadata = getattr(result, "metadata", {})
        result.metadata = {
            **current_metadata,
            "parsed_params": params.dict(),
            "data_count": len(df),
            "org_id": request.org_id,
            "branch_id": request.branch_id
        }
        
        return result
        
    except Exception as e:
        logger.error(f"Error in prediction service pipeline: {e}")
        return PredictionResult(
            status="error",
            message=f"I understood the request but encountered a technical error: {str(e)}",
            task_type=params.task_type,
            interpreted_query=params.interpreted_query,
            predictions=[],
            historical_data=[],
            confidence_level="low",
            explanation="Encountered an internal error during execution.",
            chart_config={}
        )
