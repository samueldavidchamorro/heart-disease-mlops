"""Pipelines, busqueda en red y evaluacion.

Toda la logica de entrenamiento/evaluacion vive aqui para poder reutilizarla
desde los notebooks, desde ``src/train.py`` y desde los tests.

Idea central del modulo: **el preprocesamiento es parte del modelo**. Al
meterlo dentro de un ``Pipeline``, ``GridSearchCV`` reajusta el imputador, el
escalador y el codificador dentro de cada fold de validacion cruzada, de modo
que el fold de validacion nunca influye en las estadisticas aprendidas.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.svm import SVC

from .data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE

CV = 5


def build_preprocessor(numeric=None, categorical=None):
    """ColumnTransformer: imputar + escalar numericas, one-hot categoricas."""
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])


def build_pipeline(model, numeric=None, categorical=None):
    """``preprocesamiento -> modelo`` como un unico estimador de sklearn."""
    return Pipeline([
        ("prep", build_preprocessor(numeric, categorical)),
        ("clf", model),
    ])


def train_pipeline(X_train, y_train, model, param_grid, cv=CV,
                   scoring="roc_auc", numeric=None, categorical=None):
    """Ajusta ``GridSearchCV`` sobre el Pipeline completo y lo devuelve."""
    pipe = build_pipeline(model, numeric, categorical)
    grid = GridSearchCV(
        pipe,
        param_grid,
        cv=StratifiedKFold(n_splits=cv, shuffle=True,
                           random_state=RANDOM_STATE),
        scoring=scoring,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    return grid


def evaluate(estimator, X_test, y_test, threshold=0.5):
    """Metricas del conjunto de prueba para un estimador ya entrenado."""
    proba = estimator.predict_proba(X_test)[:, 1]
    pred = (proba > threshold).astype(int)
    return {
        "auc": roc_auc_score(y_test, proba),
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "confusion_matrix": confusion_matrix(y_test, pred),
        "roc_curve": roc_curve(y_test, proba),
        "report": classification_report(y_test, pred, digits=3),
        "proba": proba,
        "pred": pred,
    }


def model_zoo(random_state=RANDOM_STATE):
    """Modelos + rejillas de hiperparametros usados en la comparacion.

    Las claves del ``param_grid`` usan el prefijo ``clf__`` porque el modelo
    es el paso ``clf`` del Pipeline.
    """
    return {
        "SVC": (
            SVC(probability=True, random_state=random_state),
            {
                "clf__C": [0.1, 1, 10],
                "clf__gamma": [0.01, 0.1, "scale"],
                "clf__kernel": ["rbf"],
            },
        ),
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, random_state=random_state),
            {
                "clf__C": [0.01, 0.1, 1, 10],
                "clf__penalty": ["l2"],
                "clf__solver": ["lbfgs"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=random_state),
            {
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [None, 5, 10],
                "clf__min_samples_leaf": [1, 3],
            },
        ),
        "KNN": (
            KNeighborsClassifier(),
            {
                "clf__n_neighbors": [3, 5, 11, 21],
                "clf__weights": ["uniform", "distance"],
                "clf__p": [1, 2],
            },
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=random_state),
            {
                "clf__n_estimators": [100, 300],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [2, 3],
            },
        ),
    }


def compare_models(X_train, y_train, X_test, y_test, zoo=None, cv=CV,
                   verbose=True):
    """Entrena cada modelo con GridSearchCV y devuelve ``(ranking, fitted)``.

    ``ranking`` es un DataFrame ordenado por AUC de prueba; ``fitted`` es un
    diccionario ``nombre -> GridSearchCV`` para inspeccionar cada busqueda.
    """
    zoo = model_zoo() if zoo is None else zoo
    rows, fitted = [], {}

    for name, (model, grid_params) in zoo.items():
        if verbose:
            print(f"Entrenando {name} ...", flush=True)
        grid = train_pipeline(X_train, y_train, model, grid_params, cv=cv)
        metrics = evaluate(grid.best_estimator_, X_test, y_test)
        fitted[name] = grid
        rows.append({
            "modelo": name,
            "auc_cv_train": grid.best_score_,
            "auc_test": metrics["auc"],
            "accuracy_test": metrics["accuracy"],
            "precision_test": metrics["precision"],
            "recall_test": metrics["recall"],
            "f1_test": metrics["f1"],
            "mejores_parametros": grid.best_params_,
        })

    ranking = (
        pd.DataFrame(rows)
        .sort_values("auc_test", ascending=False)
        .reset_index(drop=True)
    )
    ranking.index = np.arange(1, len(ranking) + 1)
    ranking.index.name = "puesto"
    return ranking, fitted
