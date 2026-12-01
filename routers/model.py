import glob
import os
import pickle
import uuid
from datetime import datetime

from pathlib import Path
from typing import Annotated

from fastapi import HTTPException, Body
import pandas as pd
from fastapi import APIRouter
from pandas.errors import EmptyDataError
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from starlette import status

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

    model_state.update(pipeline.metadata)


def load_model():
    list_of_files = glob.glob('../checkpoints/*')
    latest_file = max(list_of_files, key=os.path.getctime)

    with open(latest_file, 'rb') as f:
        model = pickle.load(f)
    return model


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
        X, y = prepare_dataset(df)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)

        res = train_model(X_train, y_train, config.model_type, config.hyperparameters)
        y_pred = res.predict(X_test)

        metrics = {
            "accuracy": f"{accuracy_score(y_test, y_pred):.2f}",
            "f1": f"{f1_score(y_test, y_pred):.2f}"
        }

        save_model(res, metrics=metrics)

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