from typing import Any, Dict, List, Literal, Optional, Type
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Citation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    page_number: int = Field(..., ge=1)
    exact_quote: str = Field(..., min_length=3)


class FinancialMetric(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    name: str = Field(..., min_length=1)
    value: float
    currency: str = Field(default="USD", min_length=3, max_length=3)
    citation: Citation


class FinancialReportExtraction(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    entity_name: str = Field(..., min_length=1)
    metrics: List[FinancialMetric]
    reported_total: float

    @field_validator("metrics")
    @classmethod
    def must_have_metrics(cls, v: List[FinancialMetric]) -> List[FinancialMetric]:
        if not v:
            raise ValueError("Kam se kam ek financial metric extract hona chahiye.")
        return v


# --- Per-Tool Strict Argument Schemas ---

class PayoutArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    vendor: str = Field(..., min_length=1)
    amount: float = Field(..., gt=0)
    currency: Literal["USD", "EUR", "GBP", "INR", "CAD"] = "USD"


class FetchDocumentArgs(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    document_id: str = Field(..., min_length=1)
    page_number: Optional[int] = Field(default=None, ge=1)


TOOL_ARG_SCHEMAS: Dict[str, Type[BaseModel]] = {
    "trigger_payout": PayoutArgs,
    "initiate_payout": PayoutArgs,
    "execute_payout": PayoutArgs,
    "send_payout": PayoutArgs,
    "fetch_document": FetchDocumentArgs,
}


class ToolCall(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    tool_name: str = Field(..., min_length=1)
    arguments: Dict[str, Any]
    idempotency_key: Optional[str] = Field(default=None, min_length=1)