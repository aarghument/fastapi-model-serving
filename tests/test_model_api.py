import pytest


class TestModelAPI:
    @pytest.mark.parametrize(
        "model_type, hyperparameters",
        [
            (
                "logreg",
                {"max_iter": 1000, "random_state": 42},
            ),
            (
                "random_forest",
                {"n_estimators": 10, "random_state": 42},
            ),
        ],
    )
    def test_full_pipeline(
        self,
        client,
        feature_vector,
        model_type,
        hyperparameters,
    ):
        response = client.get("/dataset/info")

        assert response.status_code == 200

        response = client.post(
            "/model/train",
            json={
                "model_type": model_type,
                "hyperparameters": hyperparameters,
            },
        )

        assert response.status_code == 200

        response = client.get("/model/status")

        assert response.status_code == 200

        status = response.json()

        assert status["trained"] is True
        assert status["trained_at"] is not None
        assert "metrics" in status

        response = client.post(
            "/predict",
            json=feature_vector,
        )

        assert response.status_code == 200

        prediction = response.json()

        assert prediction["churn_class"] in (0, 1)
        assert set(prediction["probabilities"]) == {"0", "1"}

        assert sum(
            prediction["probabilities"].values()
        ) == pytest.approx(1.0)