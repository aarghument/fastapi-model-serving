from fastapi import HTTPException
import pandas as pd
from fastapi import APIRouter
from pandas.errors import EmptyDataError
from sklearn.metrics import accuracy_score, f1_score
from starlette import status

from read_dataset import prepare_dataset, split_dataset
from train.train_egression import train_regression

model_router = APIRouter()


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