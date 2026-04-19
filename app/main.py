"""FastAPI service for Titanic survival predictions."""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "model.pkl"
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"model.pkl not found at {MODEL_PATH}. Run `python train.py` first."
        )
    state["model"] = joblib.load(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(
    title="Titanic Survival API",
    version="0.1.0",
    lifespan=lifespan,
)


class Passenger(BaseModel):
    pclass: Literal[1, 2, 3]
    sex: Literal["male", "female"]
    age: float = Field(ge=0, le=120)
    sibsp: int = Field(ge=0)
    parch: int = Field(ge=0)
    fare: float = Field(ge=0)
    embarked: Literal["S", "C", "Q"]


class Prediction(BaseModel):
    survived: int
    probability: float


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(passenger: Passenger) -> Prediction:
    model = state.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    row = pd.DataFrame([passenger.model_dump()], columns=FEATURES)
    survived = int(model.predict(row)[0])
    probability = float(model.predict_proba(row)[0, 1])
    return Prediction(survived=survived, probability=probability)
