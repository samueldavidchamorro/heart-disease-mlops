"""Pruebas del pipeline de entrenamiento (ausencia de fuga de datos)."""

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import FEATURE_NAMES, MODEL_PATH, load_data, split_data
from src.pipelines import build_pipeline, evaluate, train_pipeline


def test_dataset_cargado():
    X, y = load_data()
    assert list(X.columns) == FEATURE_NAMES
    assert set(y.unique()) == {0, 1}
    assert len(X) == len(y) > 0


def test_split_es_estratificado_y_disjunto():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    assert len(X_train) + len(X_test) == len(X)
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert abs(y_train.mean() - y_test.mean()) < 0.05


def test_el_preprocesamiento_vive_dentro_del_pipeline():
    """El escalado NO puede estar fuera: debe ser un paso del Pipeline."""
    pipe = build_pipeline(LogisticRegression())
    assert isinstance(pipe, Pipeline)
    assert list(pipe.named_steps) == ["prep", "clf"]


def test_pipeline_maneja_nulos_sin_imputar_de_antemano():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    assert X_train.isna().sum().sum() > 0  # hay nulos reales en Cholesterol
    grid = train_pipeline(
        X_train, y_train, LogisticRegression(max_iter=1000),
        {"clf__C": [1]}, cv=3,
    )
    metrics = evaluate(grid.best_estimator_, X_test, y_test)
    assert metrics["auc"] > 0.8


def test_modelo_exportado_es_un_pipeline_utilizable():
    model = joblib.load(MODEL_PATH)
    assert isinstance(model, Pipeline)
    X, _ = load_data()
    proba = model.predict_proba(X.head(5))
    assert proba.shape == (5, 2)
    assert np.all((proba >= 0) & (proba <= 1))
