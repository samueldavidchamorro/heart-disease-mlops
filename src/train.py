"""Entrena todos los modelos, imprime el ranking y exporta el mejor.

Uso:

    python -m src.train

Genera:

* ``app/model.joblib``          -> mejor ``Pipeline`` completo (preproceso+modelo)
* ``reports/model_ranking.csv`` -> tabla comparativa de los cinco modelos
"""

import joblib

from .data import MODEL_PATH, PROJECT_ROOT, load_data, split_data
from .pipelines import compare_models, evaluate


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"train={X_train.shape}  test={X_test.shape}")

    ranking, fitted = compare_models(X_train, y_train, X_test, y_test)

    print("\n=== Ranking por AUC en prueba ===")
    cols = ["modelo", "auc_cv_train", "auc_test", "accuracy_test", "f1_test"]
    print(ranking[cols].to_string(float_format=lambda v: f"{v:.4f}"))

    reports = PROJECT_ROOT / "reports"
    reports.mkdir(exist_ok=True)
    ranking.to_csv(reports / "model_ranking.csv")

    # El modelo que se despliega se elige por el AUC de validacion cruzada
    # (auc_cv_train), NO por el AUC de prueba: elegir por la prueba convertiria
    # al conjunto de test en parte del entrenamiento y sesgaria la estimacion.
    best_name = (
        ranking.sort_values("auc_cv_train", ascending=False)
        .iloc[0]["modelo"]
    )
    best = fitted[best_name].best_estimator_
    print(f"\nMejor modelo: {best_name}")
    print(f"Hiperparametros: {fitted[best_name].best_params_}")

    metrics = evaluate(best, X_test, y_test)
    print("\nMatriz de confusion:\n", metrics["confusion_matrix"])
    print("\n", metrics["report"])

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    print(f"Modelo guardado en {MODEL_PATH}")
    return ranking, fitted


if __name__ == "__main__":
    main()
