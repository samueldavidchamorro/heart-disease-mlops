"""Carga del dataset y definicion del esquema de variables.

Dataset: Heart Failure Prediction (Kaggle / UCI), 918 registros y 11
variables predictoras. La variable objetivo es ``HeartDisease``:

* 1 -> el paciente presenta enfermedad / riesgo cardiaco
* 0 -> el paciente no presenta enfermedad
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "HeartDisease"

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

RANDOM_STATE = 42
TEST_SIZE = 0.2

# raiz del proyecto (…/heart-disease-mlops)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "heart.csv"
MODEL_PATH = PROJECT_ROOT / "app" / "model.joblib"


def load_raw(path=None):
    """Devuelve el CSV crudo, sin ninguna transformacion."""
    return pd.read_csv(path or DATA_PATH)


def load_data(path=None):
    """Devuelve ``(X, y)`` con las columnas en el orden de ``FEATURE_NAMES``.

    Los ceros imposibles de ``Cholesterol`` y ``RestingBP`` se marcan como
    nulos (``NaN``) para que sean imputados **dentro** del Pipeline, es decir,
    aprendiendo la mediana solo con los datos de entrenamiento de cada fold.
    """
    df = load_raw(path)
    df = df.replace({"Cholesterol": {0: np.nan}, "RestingBP": {0: np.nan}})
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype("float64")
    X = df[FEATURE_NAMES].copy()
    y = df[TARGET].copy()
    return X, y


def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Particion estratificada train/test. Siempre ANTES de transformar."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
