"""End-to-end tests for the prediction API."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app

MODEL_PATH = Path(__file__).resolve().parent.parent / "model.pkl"


@pytest.fixture(scope="module")
def client():
    if not MODEL_PATH.exists():
        pytest.skip("model.pkl missing — run `python train.py` first")
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_predict_returns_valid_shape(client):
    payload = {
        "pclass": 3,
        "sex": "male",
        "age": 22,
        "sibsp": 1,
        "parch": 0,
        "fare": 7.25,
        "embarked": "S",
    }
    r = client.post("/predict", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["survived"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0


def test_predict_rejects_bad_input(client):
    r = client.post("/predict", json={"pclass": 9, "sex": "male"})
    assert r.status_code == 422
