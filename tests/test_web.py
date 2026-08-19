"""Unit tests for the Human Annotation & Active Learning Web Studio API."""

import json
from fastapi.testclient import TestClient
import pytest

from ecommerce_ner.web.app import app, state


@pytest.fixture
def client():
    return TestClient(app)


def test_serve_index(client):
    """Test that GET / returns the HTML single page application."""
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")


def test_get_stats(client):
    """Test GET /api/stats endpoint."""
    response = client.get("/api/stats")
    assert response.status_code == 200
    data = response.json()
    assert "total_dataset_records" in data
    assert "human_annotations_count" in data
    assert "taxonomy" in data
    assert "BRAND" in data["taxonomy"]


def test_get_sample_next(client):
    """Test GET /api/sample/next endpoint with suggested model spans."""
    response = client.get("/api/sample/next")
    assert response.status_code == 200
    data = response.json()
    assert "title" in data
    assert "suggested_spans" in data
    assert "available_labels" in data
    assert isinstance(data["suggested_spans"], list)


def test_submit_annotation(client):
    """Test POST /api/annotate endpoint for saving human corrections."""
    payload = {
        "parent_asin": "TEST_ASIN_123",
        "text": "Anker 737 Power Bank 24000mAh Portable Charger",
        "brand_hint": "Anker",
        "category": "Cell Phones & Accessories",
        "spans": [
            {"start": 0, "end": 5, "label": "BRAND", "text": "Anker", "score": 1.0},
            {"start": 10, "end": 20, "label": "PRODUCT_TYPE", "text": "Power Bank", "score": 1.0},
        ],
        "action": "approved",
    }
    response = client.post("/api/annotate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "saved"
    assert data["asin"] == "TEST_ASIN_123"

    # Verify in annotations list
    get_res = client.get("/api/annotations")
    assert get_res.status_code == 200
    annos = get_res.json()
    assert any(a.get("parent_asin") == "TEST_ASIN_123" for a in annos)


def test_predict_live(client):
    """Test POST /api/predict live inference."""
    payload = {
        "text": "Spigen Rugged Armor Case for iPhone 14 Pro Max Black",
        "beam_width": 4,
    }
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "entities" in data
    assert len(data["entities"]) > 0


def test_active_learning_candidates(client):
    """Test GET /api/candidates endpoint."""
    response = client.get("/api/candidates?limit=5")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
