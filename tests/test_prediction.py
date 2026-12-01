import pytest


@pytest.fixture
def trained_client(client):
    response = client.post(
        "/model/train",
        json={
            "model_type": "logreg",
            "hyperparameters": {
                "max_iter": 1000,
                "random_state": 42,
            },
        },
    )

    assert response.status_code == 200

    return client


class TestPredictionAPI:

    def test_single_prediction(
        self,
        trained_client,
        feature_vector,
    ):
        response = trained_client.post(
            "/predict",
            json=feature_vector,
        )

        assert response.status_code == 200
        assert len(response.json()) == 2

    def test_batch_prediction(
        self,
        trained_client,
        feature_vector,
    ):
        response = trained_client.post(
            "/predict",
            json=[feature_vector] * 5,
        )

        assert response.status_code == 200
        assert len(response.json()) == 5

    def test_prediction_without_model(
        self,
        client,
        feature_vector,
    ):
        client.app.state.model = None

        response = client.post(
            "/predict",
            json=feature_vector,
        )

        assert response.status_code == 503
        assert response.json()["code"] == "HTTP_ERROR"

    @pytest.mark.parametrize(
        "field",
        [
            "monthly_fee",
            "region",
        ],
    )
    def test_missing_feature(
        self,
        trained_client,
        feature_vector,
        field,
    ):
        feature_vector.pop(field)

        response = trained_client.post(
            "/predict",
            json=feature_vector,
        )

        assert response.status_code == 422
        assert response.json()["code"] == "VALIDATION_ERROR"

    @pytest.mark.parametrize(
        "field, value",
        [
            ("monthly_fee", "invalid"),
            ("usage_hours", []),
            ("support_requests", 1.5),
            ("region", 123),
            ("autopay_enabled", 2),
        ],
    )
    def test_invalid_feature_type(
        self,
        trained_client,
        feature_vector,
        field,
        value,
    ):
        feature_vector[field] = value

        response = trained_client.post(
            "/predict",
            json=feature_vector,
        )

        assert response.status_code == 422

    def test_extra_feature(
        self,
        trained_client,
        feature_vector,
    ):
        feature_vector["unknown_feature"] = 100

        response = trained_client.post(
            "/predict",
            json=feature_vector,
        )

        assert response.status_code == 422

    def test_empty_batch(self, trained_client):
        response = trained_client.post(
            "/predict",
            json=[],
        )

        assert response.status_code == 422

    def test_error_response_format(self, client, feature_vector):
        client.app.state.model = None

        response = client.post(
            "/predict",
            json=feature_vector,
        )

        assert response.status_code == 503
        assert set(response.json()) == {
            "code",
            "message",
            "details",
        }
