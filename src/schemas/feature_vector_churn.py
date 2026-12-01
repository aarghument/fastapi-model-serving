from typing import Literal, Any

from pydantic import BaseModel, Field, ConfigDict


class FeatureVectorChurn(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    monthly_fee: float
    usage_hours: float
    support_requests: int
    account_age_months: int
    failed_payments: int
    region: str
    device_type: str
    payment_method: str
    autopay_enabled: int = Field(ge=0, le=1)


class DatasetRowChurn(FeatureVectorChurn):
    model_config = ConfigDict(
        extra="forbid",
        strict=False,
    )

    churn: int


class PredictionResponseChurn(BaseModel):
    churn_class: int
    probabilities: dict[str, float]


class TrainingConfigChurn(BaseModel):
    model_type: Literal["logreg", "random_forest"] = "logreg"
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
