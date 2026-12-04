import json

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException, Body, Query, status
import pandas as pd
from pandas.errors import EmptyDataError
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from fastapi import Request

from src.core.logger import logger
from src.core.utils import save_model, save_history, model_state
from src.schemas.feature_vector_churn import TrainingConfigChurn, FeatureVectorChurn
from src.models.dataset import prepare_dataset, split_dataset
from src.models.train import train_model

model_router = APIRouter(prefix="/model", tags=["model"])


@model_router.post("/train")
def train_churn_model(
    request: Request,
    config: Annotated[
        TrainingConfigChurn,
        Body(
            examples=[
                {
                    "model_type": "logreg",
                    "hyperparameters": {
                        "C": 1,
                        "max_iter": 2000,
                        "solver": "lbfgs",
                        "class_weight": "balanced",
                    },
                }
            ]
        ),
    ],
):
    try:
        df = pd.read_csv("data/churn_dataset.csv")

        logger.info(
            "Dataset loaded: rows=%d, columns=%d",
            df.shape[0],
            df.shape[1],
        )

        X, y = prepare_dataset(df)
        X_train, X_test, y_train, y_test = split_dataset(
            X, y, test_size=0.2, random_state=42
        )

        res = train_model(X_train, y_train, config.model_type, config.hyperparameters)
        y_pred = res.predict(X_test)

        metrics = {
            "accuracy": f"{accuracy_score(y_test, y_pred):.2f}",
            "f1": f"{f1_score(y_test, y_pred):.2f}",
        }

        logger.info(
            "Model evaluated: type=%s, metrics=%s",
            config.model_type,
            metrics,
        )

        save_model(res, metrics=metrics)

        request.app.state.model = res

        metrics.update({"roc_auc": f"{roc_auc_score(y_test, y_pred):.2f}"})

        save_history(config.model_type, config.hyperparameters, metrics=metrics)

        return metrics

    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )
    except EmptyDataError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Dataset is empty",
        )


@model_router.get("/status")
def model_status():
    return model_state


@model_router.get("/schema")
def model_schema():
    schema = FeatureVectorChurn.model_json_schema()
    return {
        "features": [
            {
                "name": name,
                "type": properties.get("type"),
                "required": name in schema.get("required", []),
            }
            for name, properties in schema["properties"].items()
        ]
    }


@model_router.get("/metrics")
def model_metrics(
    n: int = Query(default=5, ge=1, le=20),
    model_type: str | None = Query(default=None)
):
    checkpoint_dir = Path(__file__).resolve().parents[2] / "checkpoints"
    path = checkpoint_dir / "training_history.json"
    if not path.exists():
        return []

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []

    training_history = json.loads(content)

    if model_type is not None:
        training_history = [
            record for record in training_history if record["model_type"] == model_type
        ]

    sorted_history = sorted(
        training_history,
        key=lambda record: record["timestamp"],
        reverse=True,
    )

    return sorted_history[:n]
