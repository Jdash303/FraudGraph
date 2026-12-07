
from fastapi.testclient import TestClient
from main import app, FEATURES, THRESHOLD

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["project"] == "FraudGraph"
    assert response.json()["threshold"] == THRESHOLD


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_predict_with_valid_features():
    features = {name: 0.0 for name in FEATURES}

    response = client.post(
        "/predict",
        json={"features": features}
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in ["FRAUDE", "LEGITIMA"]
    assert 0 <= result["fraud_probability"] <= 1
    assert result["threshold"] == THRESHOLD


def test_predict_with_missing_features():
    response = client.post(
        "/predict",
        json={"features": {"Amount": 100.0}}
    )

    assert response.status_code == 422
    assert "detail" in response.json()


def test_predict_with_extra_feature():
    features = {name: 0.0 for name in FEATURES}
    features["Unknown"] = 10.0

    response = client.post(
        "/predict",
        json={"features": features}
    )

    assert response.status_code == 422
