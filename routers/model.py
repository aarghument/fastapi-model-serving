import glob
import json
import os
import pickle
import uuid
from datetime import datetime

from pathlib import Path
from typing import Annotated

from fastapi import HTTPException, Body, Query
import pandas as pd
from fastapi import APIRouter
from pandas.errors import EmptyDataError
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from starlette import status

from logger import logger
from schemas.feature_vector_churn import TrainingConfigChurn, FeatureVectorChurn
from read_dataset import prepare_dataset, split_dataset
from train.train_egression import train_model


model_router = APIRouter()


model_state = {
    "trained": False,
    "trained_at": None,
    "model_id": None,
    "model_type": None,
    "hyperparameters": None,
    "metrics": None,
}


def generate_model_uid():
    return str(uuid.uuid4())


def save_model(pipeline: Pipeline, metrics: dict) -> None:
    checkpoint_dir = Path(__file__).resolve().parent.parent / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    model_uid = generate_model_uid()
    path = checkpoint_dir / f"model_{model_uid}.pickle"

    classifier = pipeline.named_steps["classifier"]

    pipeline.metadata = {
        "trained": True,
        "model_id": model_uid,
        "trained_at": datetime.now(),
        "model_type": type(classifier).__name__,
        "hyperparameters": classifier.get_params(),
        "metrics": metrics,
    }

    with path.open("wb") as f:
        pickle.dump(pipeline, f, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info("Model checkpoint saved: %s", path)

    model_state.update(pipeline.metadata)


def load_model():
    list_of_files = glob.glob('../checkpoints/*')
    latest_file = max(list_of_files, key=os.path.getctime)

    with open(latest_file, 'rb') as f:
        model = pickle.load(f)
    return model


def save_history(model_type, hyperparameters, metrics):
    checkpoint_dir = Path(__file__).resolve().parent.parent / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    path = checkpoint_dir / "training_history.json"

    training_history = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_type": model_type,
        "hyperparameters": hyperparameters,
        "metrics": metrics,
    }

    history = []

    if path.exists():
        content = path.read_text(encoding="utf-8").strip()

        if content:
            history = json.loads(content)

    history.append(training_history)

    with path.open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)


@model_router.post("/model/train")
def train_churn_model(
        config: Annotated[
            TrainingConfigChurn,
            Body(
                examples = [
                    {
                    "model_type": "logreg",
                        "hyperparameters": {
                            "C": 1,
                            "max_iter": 2000,
                            "solver": "lbfgs",
                            "class_weight": "balanced"
                        }
                    }
                ]
            )
        ]
):
    try:
        df = pd.read_csv("data/churn_dataset.csv")

        logger.info(
            "Dataset loaded: rows=%d, columns=%d",
            df.shape[0],
            df.shape[1],
        )

        X, y = prepare_dataset(df)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)

        res = train_model(X_train, y_train, config.model_type, config.hyperparameters)
        y_pred = res.predict(X_test)

        metrics = {
            "accuracy": f"{accuracy_score(y_test, y_pred):.2f}",
            "f1": f"{f1_score(y_test, y_pred):.2f}"
        }

        logger.info(
            "Model evaluated: type=%s, metrics=%s",
            config.model_type,
            metrics,
        )

        save_model(res, metrics=metrics)

        metrics.update({"roc_auc": f"{roc_auc_score(y_test, y_pred):.2f}"})

        save_history(config.model_type, config.hyperparameters, metrics=metrics)

        return metrics

    except FileNotFoundError:
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )
    except EmptyDataError:
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Dataset is empty",
        )

@model_router.get("/model/status")
def model_status():
    return model_state


@model_router.get("/model/schema")
def model_schema():
    schema = FeatureVectorChurn.model_json_schema()
    return  {
        "features": [
            {
                "name": name,
                "type": properties.get("type"),
                "required": name in schema.get("required", []),
            }
            for name, properties in schema["properties"].items()
        ]
    }

@model_router.post("/model/metrics")
def model_metrics(
        n: int = Query(default=5, ge=1, le=20),
        model_type: str | None = Query(default=None)
):
    checkpoint_dir = Path(__file__).resolve().parent.parent / "checkpoints"
    path = checkpoint_dir / "training_history.json"
    if not path.exists():
        return []

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []

    training_history = json.loads(content)

    if model_type is not None:
        training_history = [
            record
            for record in training_history
            if record["model_type"] == model_type
        ]

    sorted_history = sorted(
        training_history,
        key=lambda record: record["timestamp"],
        reverse=True,
    )

    return sorted_history[:n]