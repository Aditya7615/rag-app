from unittest.mock import MagicMock, patch

import pytest

# Use sync client for simplicity
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)


def test_root_endpoint(client: TestClient):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "name" in data
    assert "docs" in data


def test_health_endpoint(client: TestClient):
    with patch("app.api.routes.get_pipeline") as mock_get_pipeline:
        mock_pipeline = MagicMock()
        mock_pipeline.get_stats.return_value = {
            "namespaces": {"default": {"vector_count": "100"}}
        }
        mock_get_pipeline.return_value = mock_pipeline

        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
