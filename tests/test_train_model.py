import pickle

import numpy as np
import pytest

from sklearn.pipeline import Pipeline

from train.train_egression import train_model


@pytest.fixture(params=["logreg", "random_forest"])
def trained_pipeline(request, split_churn_dataset):
    X_train, _, y_train, _ = split_churn_dataset

    return train_model(
        x_train=X_train,
        y_train=y_train,
        model_type=request.param,
        hyperparameters={"random_state": 42},
    )


class TestTrainModel:

    def test_pipeline_type(self, trained_pipeline):
        assert isinstance(trained_pipeline, Pipeline)

    def test_pipeline_steps(self, trained_pipeline):
        assert "preprocessor" in trained_pipeline.named_steps
        assert "classifier" in trained_pipeline.named_steps

    def test_prediction(
        self,
        trained_pipeline,
        split_churn_dataset,
    ):
        _, X_test, _, _ = split_churn_dataset

        predictions = trained_pipeline.predict(X_test)

        assert len(predictions) == len(X_test)
        assert set(predictions).issubset({0, 1})

    def test_probabilities(
        self,
        trained_pipeline,
        split_churn_dataset,
    ):
        _, X_test, _, _ = split_churn_dataset

        probabilities = trained_pipeline.predict_proba(X_test)

        assert probabilities.shape == (len(X_test), 2)
        assert np.all(probabilities >= 0)
        assert np.all(probabilities <= 1)

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            1.0,
        )

    def test_serialization(
        self,
        trained_pipeline,
        split_churn_dataset,
        tmp_path,
    ):
        _, X_test, _, _ = split_churn_dataset

        path = tmp_path / "model.pickle"

        with path.open("wb") as f:
            pickle.dump(trained_pipeline, f)

        with path.open("rb") as f:
            loaded_pipeline = pickle.load(f)

        np.testing.assert_array_equal(
            trained_pipeline.predict(X_test),
            loaded_pipeline.predict(X_test),
        )

        np.testing.assert_allclose(
            trained_pipeline.predict_proba(X_test),
            loaded_pipeline.predict_proba(X_test),
        )