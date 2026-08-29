"""API REST de prediccion de falla cardiaca.

El artefacto ``model.joblib`` es un ``Pipeline`` completo
(imputacion + escalado + one-hot + clasificador), por lo que la API recibe los
datos **crudos** del paciente: no hay que replicar aqui ningun preprocesamiento.

Levantar en local:

    uvicorn app.api:app --reload --port 8000
"""

from pathlib import Path
from typing import List, Union

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"

NUMERIC_FEATURES = [
    "Age",
    "RestingBP",
    "Cholesterol",
    "FastingBS",
    "MaxHR",
    "Oldpeak",
]
CATEGORICAL_FEATURES = [
    "Sex",
    "ChestPainType",
    "RestingECG",
    "ExerciseAngina",
    "ST_Slope",
]
FEATURE_NAMES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

THRESHOLD = 0.5

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Heart Disease API",
    description="Prediccion de riesgo de falla cardiaca (HeartDisease 0/1).",
    version="1.0.0",
)


class Input(BaseModel):
    """Lista de caracteristicas en el orden de ``FEATURE_NAMES``."""

    features: List[Union[float, str]] = Field(
        ...,
        examples=[[40, 140, 289, 0, 172, 0.0, "M", "ATA", "Normal", "N", "Up"]],
    )


class Patient(BaseModel):
    """Mismas caracteristicas, pero con nombres explicitos."""

    Age: float = Field(..., examples=[40])
    RestingBP: float = Field(..., examples=[140])
    Cholesterol: float = Field(..., examples=[289])
    FastingBS: int = Field(..., examples=[0])
    MaxHR: float = Field(..., examples=[172])
    Oldpeak: float = Field(..., examples=[0.0])
    Sex: str = Field(..., examples=["M"])
    ChestPainType: str = Field(..., examples=["ATA"])
    RestingECG: str = Field(..., examples=["Normal"])
    ExerciseAngina: str = Field(..., examples=["N"])
    ST_Slope: str = Field(..., examples=["Up"])


def _predict_frame(frame: pd.DataFrame) -> dict:
    proba = float(model.predict_proba(frame)[0][1])
    return {
        "heart_disease_probability": proba,
        "prediction": int(proba > THRESHOLD),
    }


@app.get("/")
def root():
    """Informacion basica del servicio."""
    return {
        "service": "heart-disease-api",
        "model": type(model.named_steps["clf"]).__name__,
        "features": FEATURE_NAMES,
        "docs": "/docs",
    }


@app.get("/health")
def health():
    """Sonda de vida/preparacion usada por Kubernetes."""
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(data: Input):
    """Prediccion a partir de una lista ordenada de caracteristicas."""
    if len(data.features) != len(FEATURE_NAMES):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Se esperaban {len(FEATURE_NAMES)} caracteristicas en el "
                f"orden {FEATURE_NAMES}, se recibieron {len(data.features)}."
            ),
        )
    frame = pd.DataFrame([data.features], columns=FEATURE_NAMES)
    frame[NUMERIC_FEATURES] = frame[NUMERIC_FEATURES].astype(float)
    return _predict_frame(frame)


@app.post("/predict/patient")
def predict_patient(patient: Patient):
    """Prediccion a partir de un objeto con campos nombrados."""
    frame = pd.DataFrame([patient.model_dump()])[FEATURE_NAMES]
    return _predict_frame(frame)
