import glob
import os
import pickle
import uuid
from datetime import datetime

from pathlib import Path
from fastapi import HTTPException
import pandas as pd
from fastapi import APIRouter
from pandas.errors import EmptyDataError
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from starlette import status

from read_dataset import prepare_dataset, split_dataset
from train.train_egression import train_regression


model_router = APIRouter()


model_state = {
    "trained": False,
    "model_id": None,
    "trained_at": None,
    "metrics": None,
}


def generate_model_uid():
    return str(uuid.uuid4())


def save_model(pipeline: Pipeline, metrics: dict):

    checkpoint_dir = Path(__file__).resolve().parent.parent / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model_uid = generate_model_uid()
    path = checkpoint_dir / f"model_{model_uid}.pickle"

    pipeline.metadata = {
        "trained": True,
        "model_id": model_uid,
        "trained_at": datetime.now(),
        "metrics": metrics,
    }

    with path.open("wb") as f:
        pickle.dump(pipeline, f, protocol=pickle.HIGHEST_PROTOCOL)

    return model_uid


def load_model():
    list_of_files = glob.glob('../checkpoints/*')
    latest_file = max(list_of_files, key=os.path.getctime)

    with open(latest_file, 'rb') as f:
        model = pickle.load(f)
    return model

@model_router.post("/model/train")
def train_churn_model():
    try:
        df = pd.read_csv("data/churn_dataset.csv")
        X, y = prepare_dataset(df)
        X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
        res = train_regression(X_train, y_train)
        y_pred = res.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        uid = save_model(res, metrics={"accuracy": f"{accuracy:.2f}", "f1": f"{f1:.2f}"})

        model_state["trained"] = True
        model_state["trained_at"] = datetime.now()
        model_state["model_id"] = uid
        model_state["metrics"] = {"accuracy": f"{accuracy:.2f}", "f1": f"{f1:.2f}"}


        return {"accuracy": f"{accuracy:.2f}", "f1": f"{f1:.2f}"}

    except FileNotFoundError:
        return HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )
    except EmptyDataError:
        return HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Dataset is empty",
        )

@model_router.get("/model/status")
def model_status():
    return model_state
