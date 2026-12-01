import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from read_dataset import prepare_dataset, split_dataset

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


def prepare_features():
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def train_regression(
        x_train: pd.DataFrame,
        y_train: pd.Series
):
    pipeline = Pipeline(steps=[
        ("preprocessor", prepare_features()),
        ("classifier", LogisticRegression(
            max_iter=5000, solver="liblinear", random_state=42
        ))
    ])

    pipeline.fit(x_train, y_train)
    return pipeline

if __name__ == "__main__":
    df = pd.read_csv("../data/churn_dataset.csv")
    X, y = prepare_dataset(df)
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
    res = train_regression(X_train, y_train)
    y_pred = res.predict(X_test)