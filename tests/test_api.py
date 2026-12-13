import pytest
from fastapi.testclient import TestClient

from credit_default.api import create_app


@pytest.fixture()
def client(trained_dir):
    with TestClient(create_app(str(trained_dir))) as c:
        yield c


def test_health_and_model_info(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_version"]
    assert client.get("/model").json()["features"]


def test_predict_single_and_batch_agree(client, customer):
    one = client.post("/predict", json=customer)
    assert one.status_code == 200
    body = one.json()
    assert 0 <= body["default_probability"] <= 1 and body["flagged"] == (body["default_probability"] >= body["threshold"])
    batch = client.post("/predict/batch", json={"customers": [customer, customer]})
    assert batch.status_code == 200
    assert [p["default_probability"] for p in batch.json()["predictions"]] == [body["default_probability"]] * 2


def test_invalid_payloads_get_422_not_a_score(client, customer):
    assert client.post("/predict", json={**customer, "sex": 7}).status_code == 422
    assert client.post("/predict", json={**customer, "extra": 1}).status_code == 422
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422
    assert client.post("/predict/batch", json={"customers": [customer] * 1001}).status_code == 422


def test_service_stays_up_and_reports_when_the_model_is_missing(tmp_path, customer):
    with TestClient(create_app(str(tmp_path / "nope"))) as c:
        assert c.get("/health").json()["status"] == "degraded"
        assert c.post("/predict", json=customer).status_code == 503
