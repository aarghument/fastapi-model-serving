from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, status

from src.core.logger import logger
from src.schemas.feature_vector_churn import DatasetRowChurn
from src.models.dataset import (
    read_csv,
    count_churn,
    prepare_dataset,
    split_dataset,
    data_stats,
)

dataset_router = APIRouter(prefix="/dataset", tags=["dataset"])


@dataset_router.get("/preview", response_model=list[DatasetRowChurn])
def dataset_preview(n: int = Query(default=10, ge=1, le=20)):
    try:
        rows = read_csv("data/churn_dataset.csv", n)
        result = [row.model_dump() for row in rows]
        return result
    except FileNotFoundError:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found",
        )


@dataset_router.get("/info", response_model=dict)
def dataset_info():
    try:
        data_dir = Path(__file__).resolve().parent.parent.parent / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        data_path = data_dir / "churn_dataset.csv"
        logger.info(f"Reading dataset from {data_path}")
        rows = read_csv(data_path.as_posix())
        columns = list(DatasetRowChurn.model_fields)

        return {
            "rows": len(rows),
            "columns": len(columns),
            "column_names": columns,
            "churn_distribution": count_churn(rows),
        }

    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )


@dataset_router.get("/split-info", response_model=dict)
def dataset_split_info(
    test_size: float = Query(default=0.2, gt=0, lt=1),
    random_state: int = Query(default=42),
):
    try:
        df = pd.read_csv("data/churn_dataset.csv")

        x, y = prepare_dataset(df)

        x_train, y_train, x_test, y_test = split_dataset(
            x, y, test_size=test_size, random_state=random_state
        )
        stats = data_stats(x_train, x_test, y_train, y_test)
        return stats

    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Dataset not found",
        )
