import pytest
import pandas as pd
from pandas.errors import EmptyDataError

from src.models.dataset import prepare_dataset
from src.models.train import NUMERICAL_FEATURES, CATEGORICAL_FEATURES


class TestPrepareDataset:

    def test_features_count(self, prepared_dataset):
        X, y = prepared_dataset

        assert X.shape[1] == len(NUMERICAL_FEATURES + CATEGORICAL_FEATURES)

    def test_target_excluded(self, prepared_dataset):
        X, y = prepared_dataset

        assert "churn" not in X.columns

    def test_target_values(self, prepared_dataset):
        X, y = prepared_dataset

        assert set(y.unique()) == {0, 1}

    def test_empty_dataset(self):
        with pytest.raises(EmptyDataError):
            prepare_dataset(pd.DataFrame())


class TestSplitDataset:

    def test_split_size(self, split_churn_dataset):
        X_train, X_test, y_train, y_test = split_churn_dataset

        assert len(X_train) == 80
        assert len(X_test) == 20
        assert len(y_train) == 80
        assert len(y_test) == 20

    def test_no_data_overlap(self, split_churn_dataset):
        X_train, X_test, _, _ = split_churn_dataset

        assert set(X_train.index).isdisjoint(X_test.index)
