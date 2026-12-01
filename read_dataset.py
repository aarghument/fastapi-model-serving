from itertools import islice

from pandas.errors import EmptyDataError
from sklearn.model_selection import train_test_split

from schemas.feature_vector_churn import DatasetRowChurn
import csv
import pandas as pd


def read_csv(filename: str, rows: int | None = None):
    with open(filename, newline='') as csvfile:
        reader = csv.DictReader(csvfile)
        return [
            DatasetRowChurn.model_validate(row)
            for row in islice(reader, rows)
        ]


def count_churn(rows: list[DatasetRowChurn]) -> dict[int, int]:
    distribution = {}

    for row in rows:
        distribution[row.churn] = distribution.get(row.churn, 0) + 1

    return distribution


def df_from_rows(rows: list[DatasetRowChurn]):
    return pd.DataFrame([s.__dict__ for s in rows])


def read_csv_pd(filename: str):
    df = pd.read_csv(filename)
    rows = df[df.columns[0]].count()
    columns = len(df.columns)
    column_names = df.columns.values.tolist()
    churn_distribution = df['churn'].value_counts().to_dict()
    return rows, columns, column_names, churn_distribution


def prepare_dataset(dataset: pd.DataFrame):
    if dataset.empty:
        raise EmptyDataError("Dataset is empty")

    X = dataset.drop('churn', axis=1)
    y = dataset['churn'].astype('int')

    # заполняем пропуски
    dataset.apply(lambda x: x.fillna(0) if x.dtype.kind in 'biufc' else x.fillna('.'))

    return X, y

def split_dataset(x: pd.DataFrame, y: pd.Series, test_size: float, random_state: int):
    return train_test_split(x, y, test_size=test_size, random_state=random_state)

def data_stats(x_train, y_train, x_test, y_test):
    return {
        "train": {
            "rows": len(x_train),
            "churn_distribution": y_train.value_counts().to_dict(),
        },
        "test": {
            "rows": len(x_test),
            "churn_distribution": y_test.value_counts().to_dict(),
        },
    }
