class TestDatasetAPI:

    def test_dataset_preview(self, client):
        response = client.get(
            "/dataset/preview",
            params={"n": 5},
        )

        assert response.status_code == 200
        assert len(response.json()) == 5

    def test_dataset_info(self, client):
        response = client.get("/dataset/info")

        assert response.status_code == 200

        data = response.json()

        assert data["rows"] == 2000
        assert data["columns"] == 10
        assert "churn" in data["column_names"]

    def test_split_info(self, client):
        response = client.get("/dataset/split-info")

        assert response.status_code == 200

    def test_invalid_preview_limit(self, client):
        response = client.get(
            "/dataset/preview",
            params={"n": 100},
        )

        assert response.status_code == 422
