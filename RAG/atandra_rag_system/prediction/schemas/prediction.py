from pydantic import BaseModel, Field
from typing import Optional, Dict, List, Any, Union

class PredictionRequest(BaseModel):
    query: str = Field(..., description="The natural language prediction request.")
    org_id: Optional[int] = Field(None, description="The organization ID context.")
    branch_id: Optional[int] = Field(None, description="The branch ID context.")

class PredictionParams(BaseModel):
    task_type: str = Field(..., description="forecast | classification | regression")
    domain: str = Field(..., description="The high-level category of the request (e.g., sales, billing)")
    table_name: str = Field(..., description="The actual database table name (e.g., masterdb.oans)")
    target_column: str = Field(..., description="The column to predict (e.g., oan_bill_amount)")
    target_column_display_name: Optional[str] = Field(None, description="Human friendly label for the target column")
    time_column: Optional[str] = Field(None, description="The column representing time for forecasting")
    filters: Dict[str, Any] = Field(default_factory=dict, description="Active filters for the data")
    group_by: Optional[str] = Field(None, description="Dimension to group by")
    horizon: Union[str, int] = Field(30, description="Prediction horizon (e.g., number of days)")
    aggregation: Optional[str] = Field("day", description="day | week | month | none")
    chart_type: str = Field("line", description="line | bar | area | table")
    interpreted_query: str = Field(..., description="Simplified interpretation of the request (e.g. 'Forecast billing for Chennai branch for 30 days')")

class PredictionResult(BaseModel):
    status: str = Field("success", description="success | error")
    message: Optional[str] = Field(None, description="User-facing status message")
    task_type: str
    interpreted_query: str = Field(..., description="Simplified interpretation of the request")
    predictions: List[Dict[str, Any]]
    historical_data: List[Dict[str, Any]]
    confidence_level: str = Field("high", description="high | medium | low | fallback")
    explanation: str
    chart_config: Dict[str, Any]
    metadata: Dict[str, Any] = Field(default_factory=dict)
