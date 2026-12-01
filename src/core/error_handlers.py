import logging

from fastapi import HTTPException, Request, status, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.core.exceptions import DataPreparationError, ModelPredictionError
from src.core.logger import logger
from src.schemas.error import ErrorResponse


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


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
):
    errors = exc.errors()

    if isinstance(exc.body, dict):
        errors = [
            item
            for item in errors
            if item["loc"][:2] != ("body", "list[FeatureVectorChurn]")
        ]

    elif isinstance(exc.body, list):
        errors = [
            item for item in errors if item["loc"][:2] != ("body", "FeatureVectorChurn")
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


async def data_preparation_handler(request: Request, exc: DataPreparationError):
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
        content=error.model_dump(mode="json"),
    )


async def model_prediction_handler(request: Request, exc: ModelPredictionError):
    error = ErrorResponse(
        code="MODEL_PREDICTION_ERROR",
        message="Failed to predict input data",
        details=str(exc),
    )

    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=error.model_dump(mode="json"),
    )


def register_error_handlers(app: FastAPI):
    app.add_exception_handler(
        HTTPException,
        http_exception_handler,
    )

    app.add_exception_handler(
        RequestValidationError,
        validation_exception_handler,
    )

    app.add_exception_handler(
        DataPreparationError,
        data_preparation_handler,
    )

    app.add_exception_handler(
        ModelPredictionError,
        model_prediction_handler,
    )
