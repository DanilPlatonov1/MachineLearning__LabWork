"""Этап 5: сервис предсказаний на FastAPI (вопрос 34).

    uv run uvicorn mlproject.api:app --reload --port 8000
    открыть http://127.0.0.1:8000/docs

Контракт, который проверяет грейдер:
    GET  /health  → 200 {"status": "ok", "model_loaded": true, "model_version": "..."}
    POST /predict → 200 {"prediction": ..., "probability": ..., "model_version": "..."}
                    422 на неверный вход (это делает Pydantic)

Поля запроса описаны в классе Features — перепишите его под свой датасет.
"""

from __future__ import annotations

import json
import logging
import os
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger("mlproject.api")


class Features(BaseModel):
    """Одна транзакция. Ограничения полей = контракт данных из configs/schema.yaml."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{
            "V1": 1.2487, "V2": -2.6408, "V3": -0.9931, "V4": -0.6074,
            "V5": -1.6725, "V6": -0.1232, "V7": -0.6744, "V8": 0.0673,
            "V9": 0.2096, "V10": 0.7269, "V11": 0.1584, "V12": -1.0297,
            "V13": -1.9334, "V14": 0.2223, "V15": -0.1269, "V16": 1.7885,
            "V17": -0.1721, "V18": -0.4166, "V19": 0.9180, "V20": 0.7895,
            "V21": 0.2770, "V22": -0.3639, "V23": -0.0843, "V24": -0.5511,
            "V25": -0.7015, "V26": -0.4758, "V27": -0.0889, "V28": 0.0215,
            "Amount": 472.92,
        }]},
    )

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(ge=0.0, description="Сумма транзакции")


class Prediction(BaseModel):
    prediction: int | float | str
    probability: float | None = Field(default=None, description="Вероятность положительного класса")
    model_version: str


def _model_path() -> Path:
    return Path(os.environ.get("MODEL_PATH", "models/model.joblib"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = _model_path()
    app.state.model, app.state.meta = None, {}
    if path.exists():
        app.state.model = joblib.load(path)
        meta_path = path.with_name("model_meta.json")
        if meta_path.exists():
            app.state.meta = json.loads(meta_path.read_text("utf-8"))
        log.info("модель загружена: %s", path)
    else:
        log.error("нет файла модели %s — сначала обучите: python -m mlproject.train", path)
    yield


app = FastAPI(title="ML-сервис учебного проекта", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def timing(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000:.2f}"
    return response


@app.get("/health")
def health() -> dict:
    loaded = app.state.model is not None
    if not loaded:
        raise HTTPException(status_code=503, detail="модель не загружена")
    return {"status": "ok", "model_loaded": loaded,
            "model_version": app.state.meta.get("model_version", "unknown")}


@app.post("/predict", response_model=Prediction)
def predict(item: Features) -> Prediction:
    model = app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="модель не загружена")
    start = time.perf_counter()
    row = pd.DataFrame([item.model_dump()])
    # пустое необязательное поле (None) превращаем в NaN — его заполнит импьютер из пайплайна
    row = row.astype({c: float for c in row.columns if row[c].isna().all()})
    meta = app.state.meta
    probability = None
    if hasattr(model, "predict_proba") and meta.get("task", "binary") == "binary":
        proba = model.predict_proba(row)[0]
        probability = float(proba[1])
        threshold = meta.get("decision_threshold") or 0.5
        label = model.classes_[1] if probability >= threshold else model.classes_[0]
    else:
        label = model.predict(row)[0]
    label = label.item() if hasattr(label, "item") else label
    result = Prediction(prediction=label, probability=probability,
                        model_version=meta.get("model_version", "unknown"))
    _log_prediction(item, result, (time.perf_counter() - start) * 1000)
    return result


def _log_prediction(item: Features, result: Prediction, latency_ms: float) -> None:
    """Журнал для мониторинга (этап 6): признаки без персональных данных, ответ, задержка."""
    path = os.environ.get("PREDICTION_LOG")
    if not path:
        return
    record = {"ts": datetime.now(UTC).isoformat(timespec="seconds"), **item.model_dump(),
              "prediction": result.prediction, "probability": result.probability,
              "latency_ms": round(latency_ms, 2)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
