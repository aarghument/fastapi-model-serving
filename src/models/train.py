from time import perf_counter

import pandas as pd
from fastapi import HTTPException, status
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.core.logger import logger

NUMERICAL_FEATURES = [
    "monthly_fee",
    "usage_hours",
    "support_requests",
    "account_age_months",
    "failed_payments",
    "autopay_enabled",
]

CATEGORICAL_FEATURES = [
    "region",
    "device_type",
    "payment_method",
]


AVAILABLE_MODELS = {
    "logreg": LogisticRegression,
    "random_forest": RandomForestClassifier,
}


def create_model(model_type: str, hyperparameters: dict) -> BaseEstimator:
    if model_type not in AVAILABLE_MODELS:
        raise ValueError(f"Invalid model type: {model_type}")

    return AVAILABLE_MODELS[model_type](**hyperparameters)


def prepare_features():
    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="constant", fill_value="missing"),
            ),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        [
            ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def train_model(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str,
    hyperparameters: dict,
):
    start = perf_counter()

    logger.info(
        "Model training started: type=%s, samples=%d, hyperparameters=%s",
        model_type,
        len(x_train),
        hyperparameters,
    )
    try:
        model = create_model(model_type, hyperparameters)
        pipeline = Pipeline(
            steps=[("preprocessor", prepare_features()), ("classifier", model)]
        )
        pipeline.fit(x_train, y_train)

    except (TypeError, ValueError) as exc:
        logger.error("Model training crashed")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc

    logger.info(
        "Model training completed: type=%s, duration=%.3fs",
        model_type,
        perf_counter() - start,
    )

    return pipeline
