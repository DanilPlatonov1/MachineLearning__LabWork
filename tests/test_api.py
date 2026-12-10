"""Тесты сервиса (этап 5). Запуск: uv run pytest -m api

Проверяем: healthcheck, успешный прогноз, 422 на лишнее поле и на отрицательную сумму.
"""

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.api

# Валидный вектор признаков из нашего датасета (одна транзакция)
EXAMPLE = {
    "V1": 1.2487, "V2": -2.6408, "V3": -0.9931, "V4": -0.6074,
    "V5": -1.6725, "V6": -0.1232, "V7": -0.6744, "V8": 0.0673,
    "V9": 0.2096, "V10": 0.7269, "V11": 0.1584, "V12": -1.0297,
    "V13": -1.9334, "V14": 0.2223, "V15": -0.1269, "V16": 1.7885,
    "V17": -0.1721, "V18": -0.4166, "V19": 0.9180, "V20": 0.7895,
    "V21": 0.2770, "V22": -0.3639, "V23": -0.0843, "V24": -0.5511,
    "V25": -0.7015, "V26": -0.4758, "V27": -0.0889, "V28": 0.0215,
    "Amount": 472.92,
}


@pytest.fixture
def client(model_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    from mlproject.api import app

    with TestClient(app) as c:  # with — чтобы отработал lifespan и загрузилась модель
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_probability(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0
    assert "model_version" in body


def test_predict_extra_field_returns_422(client):
    """Лишнее поле запрещено (extra='forbid')."""
    bad = EXAMPLE.copy()
    bad["unexpected_field"] = 123
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_negative_amount_returns_422(client):
    """Amount не может быть отрицательным (ge=0)."""
    bad = EXAMPLE.copy()
    bad["Amount"] = -10.0
    r = client.post("/predict", json=bad)
    assert r.status_code == 422