from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fastapi.testclient import TestClient

from src.main import app
from src.models.dataset import prepare_dataset, split_dataset


@pytest.fixture
def churn_dataset():
    rng = np.random.default_rng(42)
    n = 100

    return pd.DataFrame(
        {
            "monthly_fee": rng.uniform(20, 100, n),
            "usage_hours": rng.uniform(1, 100, n),
            "support_requests": rng.integers(0, 10, n),
            "account_age_months": rng.integers(1, 60, n),
            "failed_payments": rng.integers(0, 5, n),
            "region": rng.choice(["Europe", "Asia", "America"], n),
            "device_type": rng.choice(["mobile", "desktop", "tablet"], n),
            "payment_method": rng.choice(["credit_card", "paypal", "bank_transfer"], n),
            "autopay_enabled": rng.integers(0, 2, n),
            "churn": np.tile([0, 1], n // 2),
        }
    )


@pytest.fixture
def prepared_dataset(churn_dataset):
    return prepare_dataset(churn_dataset)


@pytest.fixture
def split_churn_dataset(prepared_dataset):
    X, y = prepared_dataset
    return split_dataset(X, y, test_size=0.2, random_state=42)


@pytest.fixture
def feature_vector():
    return {
        "monthly_fee": 49.99,
        "usage_hours": 30.5,
        "support_requests": 2,
        "account_age_months": 12,
        "failed_payments": 1,
        "region": "Europe",
        "device_type": "mobile",
        "payment_method": "credit_card",
        "autopay_enabled": 1,
    }


@pytest.fixture
def client(monkeypatch):
    project_root = Path(__file__).resolve().parent.parent

    monkeypatch.chdir(project_root)

    with TestClient(app) as client:
        yield client
