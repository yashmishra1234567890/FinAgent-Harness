from typing import Dict, Any, List, Optional
from pydantic import BaseModel, Field, field_validator

class Citation(BaseModel):
    page_number: int = Field(..., ge=1)
    exact_quote: str = Field(..., min_length=3)

class FinancialMetric(BaseModel):
    name: str
    value: float
    currency: str = "USD"
    citation: Citation

class FinancialReportExtraction(BaseModel):
    entity_name: str
    metrics: List[FinancialMetric]
    reported_total: float

    @field_validator("metrics")
    @classmethod
    def must_have_metrics(cls, v: List[FinancialMetric]) -> List[FinancialMetric]:
        if not v:
            raise ValueError("Kam se kam ek financial metric extract hona chahiye.")
        return v

class ToolCall(BaseModel):
    tool_name: str
    arguments: Dict[str, Any]
    idempotency_key: Optional[str] = None  # Duplicate payouts/actions rokne ke liye