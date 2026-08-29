"""Demostracion de data leakage (fuga de datos).

Se comparan tres flujos sobre el mismo dataset y el mismo modelo (SVC):

1. ``fuga_total``     : variable artificial derivada de ``y`` + preprocesamiento
                        ajustado sobre TODO el dataset antes del split.
2. ``fuga_preproceso``: sin variable artificial, pero el imputador/escalador/
                        codificador se ajustan sobre TODO ``X`` antes del split.
3. ``sin_fuga``       : split primero, preprocesamiento dentro del Pipeline.

El AUC del flujo con fuga es optimista: mide algo que no existira en
produccion.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

from .data import RANDOM_STATE, TEST_SIZE
from .pipelines import train_pipeline

SVC_GRID = {
    "clf__C": [0.1, 1, 10],
    "clf__gamma": [0.01, 0.1, "scale"],
}

# la version "ingenua" trabaja sobre una matriz ya numerica: no hay
# ColumnTransformer, por eso los nombres del grid no llevan prefijo de paso
SVC_GRID_PLANO = {"C": [0.1, 1, 10], "gamma": [0.01, 0.1, "scale"]}


def add_leaky_feature(X, y, noise=0.01, seed=0):
    """Anade ``leaky_feature = y + ruido``: informacion del futuro."""
    rng = np.random.default_rng(seed)
    X = X.copy()
    X["leaky_feature"] = y.to_numpy() + rng.normal(0, noise, size=len(y))
    return X


def preprocesar_todo(X):
    """Preprocesamiento INCORRECTO: ajustado sobre el dataset completo.

    One-hot + imputacion por mediana + MinMax sobre ``X`` entero. El escalador
    ve los minimos y maximos del conjunto de prueba, y el imputador aprende la
    mediana con datos de prueba incluidos.
    """
    X_num = pd.get_dummies(X, drop_first=False)
    X_num = pd.DataFrame(
        SimpleImputer(strategy="median").fit_transform(X_num),
        columns=X_num.columns,
        index=X_num.index,
    )
    return MinMaxScaler().fit_transform(X_num)


def flujo_con_fuga(X, y, leaky=True, test_size=TEST_SIZE,
                   random_state=RANDOM_STATE, cv=5):
    """Escala/imputa antes de dividir. Devuelve ``(auc, grid)``."""
    from sklearn.model_selection import GridSearchCV, StratifiedKFold

    X_ = add_leaky_feature(X, y) if leaky else X
    X_scaled = preprocesar_todo(X_)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=test_size,
        random_state=random_state, stratify=y,
    )

    grid = GridSearchCV(
        SVC(probability=True, random_state=random_state),
        param_grid=SVC_GRID_PLANO,
        cv=StratifiedKFold(n_splits=cv, shuffle=True,
                           random_state=random_state),
        scoring="roc_auc",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    auc = roc_auc_score(y_test, grid.predict_proba(X_test)[:, 1])
    return auc, grid


def flujo_sin_fuga(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, cv=5):
    """Divide primero y mete el preprocesamiento dentro del Pipeline."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size,
        random_state=random_state, stratify=y,
    )
    grid = train_pipeline(
        X_train, y_train,
        SVC(probability=True, random_state=random_state),
        SVC_GRID, cv=cv,
    )
    auc = roc_auc_score(y_test, grid.predict_proba(X_test)[:, 1])
    return auc, grid
