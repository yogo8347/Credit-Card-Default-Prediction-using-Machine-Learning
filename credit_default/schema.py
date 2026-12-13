"""Input contract for scoring one customer. Anything outside these ranges is rejected with HTTP 422
instead of being silently scored: the ranges are the ones seen in the training data."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

Status = Field(..., ge=-2, le=9, description="Repayment status: -2 no consumption, -1 paid in full, 0 revolving, 1..9 months late")
Money = Field(..., ge=0, le=5_000_000)


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    marriage: int = Field(..., ge=0, le=3)
    sex: int = Field(..., ge=0, le=1)
    education: int = Field(..., ge=0, le=6)
    LIMIT_BAL: float = Field(..., gt=0, le=5_000_000, description="Credit limit")
    age: Optional[float] = Field(None, ge=18, le=100, description="Years; may be omitted")
    pay_0: int = Status
    pay_2: int = Status
    pay_3: int = Status
    pay_4: int = Status
    pay_5: int = Status
    pay_6: int = Status
    Bill_amt1: float = Money
    Bill_amt2: float = Money
    Bill_amt3: float = Money
    Bill_amt4: float = Money
    Bill_amt5: float = Money
    Bill_amt6: float = Money
    pay_amt1: float = Money
    pay_amt2: float = Money
    pay_amt3: float = Money
    pay_amt4: float = Money
    pay_amt5: float = Money
    pay_amt6: float = Money


class Prediction(BaseModel):
    default_probability: float = Field(..., description="Calibrated probability of default next month")
    flagged: bool = Field(..., description="True when the probability is at or above the decision threshold")
    threshold: float
    model_version: str


class BatchRequest(BaseModel):
    customers: list[Customer] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: list[Prediction]
