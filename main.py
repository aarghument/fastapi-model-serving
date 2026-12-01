import logging
from pathlib import Path
from time import perf_counter
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Body
from contextlib import asynccontextmanager

from fastapi.exceptions import RequestValidationError
from starlette import status
from starlette.responses import JSONResponse

from exceptions import DataPreparationError, ModelPredictionError
from logger import logger
from schemas.error import ErrorResponse
from schemas.feature_vector_churn import FeatureVectorChurn, PredictionResponseChurn
from ready_model import load_model

from routers.dataset import router
from routers.model import model_router, model_state
from schemas.healtcheck import HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    try:
        model = load_model()
        if model is not None:
            app.state.model = model
        model_state.update(model.metadata)

    except Exception:
        app.state.model = None

    yield

app = FastAPI(lifespan=lifespan)
app.include_router(router)
app.include_router(model_router)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.log(
        logging.ERROR if exc.status_code >= 500 else logging.WARNING,
        "HTTP error: method=%s, path=%s, status=%d, detail=%s",
        request.method,
        request.url.path,
        exc.status_code,
        exc.detail,
    )

    error = ErrorResponse(
        code="HTTP_ERROR",
        message=str(exc.detail),
        details=None,
    )

    return JSONResponse(
        status_code=exc.status_code,
        content=error.model_dump(mode="json"),
        headers=exc.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    errors = exc.errors()

    if isinstance(exc.body, dict):
        errors = [
            item for item in errors
            if item["loc"][:2] != (
                "body", "list[FeatureVectorChurn]"
            )
        ]

    elif isinstance(exc.body, list):
        errors = [
            item for item in errors
            if item["loc"][:2] != (
                "body", "FeatureVectorChurn"
            )
        ]

    details = [
        {
            "field": ".".join(map(str, item["loc"])),
            "message": item["msg"],
            "type": item["type"],
        }
        for item in errors
    ]

    logger.warning(
        "Validation error: method=%s, path=%s, details=%s",
        request.method,
        request.url.path,
        details=details,
    )

    error = ErrorResponse(
        code="VALIDATION_ERROR",
        message="Missing features in feature vector",
        details=details,
    )

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content=error.model_dump(mode="json"),
    )


@app.exception_handler(DataPreparationError)
async def data_preparation_error(request: Request, exc: DataPreparationError):
    logger.warning(
        "Data preparation error: path=%s, error=%s, details=%s",
        request.url.path,
        str(exc),
        exc.details,
    )

    error = ErrorResponse(
        code="DATA_PREPARATION_ERROR",
        message="Failed to prepare input data",
        details=str(exc),
    )

    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content=error.model_dump(mode="json")
    )


@app.exception_handler(ModelPredictionError)
async def model_prediction_error(request: Request, exc: ModelPredictionError):
    error = ErrorResponse(
        code="MODEL_PREDICTION_ERROR",
        message="Failed to predict input data",
        details=str(exc),
    )

    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=error.model_dump(mode="json")
    )


@app.get("/")
async def root():
    return {"message": "ml churn service is running"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health(request: Request):
    model_loaded = getattr(request.app.state, "model", None) is not None

    data_path = Path("data/churn_dataset.csv")

    return HealthResponse(
        status="healthy" if model_loaded and data_path.exists() else "degraded",
        model_loaded=model_loaded,
        dataset_available=data_path.exists(),
    )


def prepare_features(model, row: FeatureVectorChurn | list[FeatureVectorChurn]):
    if isinstance(row, FeatureVectorChurn):
        data = [row]
    else:
        data = row

    df = pd.DataFrame([row.model_dump() for row in data])

    expected_features = list(model.feature_names_in_)
    actual_features = list(df.columns)

    missing = set(expected_features) - set(actual_features)
    extra = set(actual_features) - set(expected_features)

    if missing or extra:
        raise DataPreparationError(
            message="Feature mismatch",
            details={
                "expected_count": len(expected_features),
                "actual_count": len(actual_features),
                "missing": sorted(missing),
                "extra": sorted(extra),
            },
        )

    return df[expected_features]

@app.post(
    "/predict",
    response_model=PredictionResponseChurn | list[PredictionResponseChurn],
    responses={
        200: {
            "description": "Prediction completed successfully",
            "content": {
                "application/json": {
                    "example": {
                        "churn_class": 1,
                        "probabilities": {
                            "0": 0.37,
                            "1": 0.63
                        }
                    }
                }
            }
        },
        503: {
            "description": "Model is not loaded",
            "content": {
                "application/json": {
                    "example": {
                        "detail": "Model is not loaded"
                    }
                }
            },
        },
    }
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
        )
    ]
):
    start = perf_counter()

    model = request.app.state.model

    if model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model is not trained yet",
        )

    df = prepare_features(model, row)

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