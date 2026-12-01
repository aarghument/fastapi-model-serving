from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Body, HTTPException, status, Request

from src.core.exceptions import ModelPredictionError
from src.core.logger import logger
from src.models.preprocessing import prepare_user_features
from src.schemas.feature_vector_churn import FeatureVectorChurn, PredictionResponseChurn

prediction_router = APIRouter()


@prediction_router.post(
    "/predict",
    response_model=PredictionResponseChurn | list[PredictionResponseChurn],
    responses={
        200: {
            "description": "Prediction completed successfully",
            "content": {
                "prediction_routerlication/json": {
                    "example": {
                        "churn_class": 1,
                        "probabilities": {"0": 0.37, "1": 0.63},
                    }
                }
            },
        },
        503: {
            "description": "Model is not loaded",
            "content": {
                "prediction_routerlication/json": {
                    "example": {"detail": "Model is not loaded"}
                }
            },
        },
    },
)
def predict(
    request: Request,
    row: Annotated[
        FeatureVectorChurn | list[FeatureVectorChurn],
        Body(
            examples=[
                {
                    "monthly_fee": 79.99,
                    "usage_hours": 12.5,
                    "support_requests": 5,
                    "account_age_months": 8,
                    "failed_payments": 3,
                    "region": "Europe",
                    "device_type": "mobile",
                    "payment_method": "credit_card",
                    "autopay_enabled": 0,
                }
            ]
        ),
    ],
):
    start = perf_counter()

    model = request.app.state.model

    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not trained yet",
        )

    df = prepare_user_features(model, row)

    try:
        predictions = model.predict(df)
        probabilities = model.predict_proba(df)

        logger.info(
            "Prediction completed: batch_size=%d, duration=%.3fs",
            perf_counter() - start,
        )

        results = [
            PredictionResponseChurn(
                churn_class=int(prediction),
                probabilities={
                    "0": round(float(probability[0]), 2),
                    "1": round(float(probability[1]), 2),
                },
            )
            for prediction, probability in zip(predictions, probabilities)
        ]

        return results[0] if isinstance(row, FeatureVectorChurn) else results

    except Exception as e:
        raise ModelPredictionError(
            "Prediction failed",
        ) from e
