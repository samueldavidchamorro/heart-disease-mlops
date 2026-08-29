"""Monitoreo de deriva de datos (data drift) con Evidently.

Compara la distribucion de los datos de referencia (``X_train``, lo que el
modelo vio al entrenarse) con la de los datos actuales (``X_test``, que hacen
de trafico de produccion).

Uso:

    python -m monitoring.drift_report                    # train vs test
    python -m monitoring.drift_report --simular-deriva   # inyecta deriva
    python -m monitoring.drift_report --fallar-si-deriva # puerta de calidad

Con ``--fallar-si-deriva`` el script devuelve codigo de salida 1 cuando la
proporcion de columnas derivadas supera ``--umbral``: asi el monitoreo deja de
ser un HTML que nadie mira y se convierte en una senal accionable dentro de CI.

Genera ``reports/drift_report.html`` (y una copia en la raiz del proyecto,
``drift_report.html``, como pide el enunciado).
"""

import argparse
import shutil
import sys

import numpy as np

from src.data import PROJECT_ROOT, load_data, split_data

# Evidently >= 0.7 movio los presets; se admiten ambas rutas de importacion.
try:
    from evidently import Report
    from evidently.presets import DataDriftPreset
    API_NUEVA = True
except ImportError:  # pragma: no cover - solo para evidently < 0.7
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report
    API_NUEVA = False


def simular_deriva(df, seed=0):
    """Envejece la cohorte y sube el colesterol: deriva sintetica evidente."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["Age"] = df["Age"] + rng.normal(12, 3, size=len(df))
    df["Cholesterol"] = df["Cholesterol"] * 1.25
    df["MaxHR"] = df["MaxHR"] - rng.normal(15, 5, size=len(df))
    df["ChestPainType"] = rng.choice(
        ["ASY", "NAP"], size=len(df), p=[0.85, 0.15]
    )
    return df


def build_report(reference, current, salida=None, copiar_a_raiz=True):
    """Ejecuta el ``DataDriftPreset`` y guarda el HTML."""
    salida = salida or PROJECT_ROOT / "reports" / "drift_report.html"
    salida.parent.mkdir(exist_ok=True)

    report = Report(metrics=[DataDriftPreset()])
    resultado = report.run(reference_data=reference, current_data=current)

    # en evidently >= 0.7 ``run`` devuelve un Snapshot; antes mutaba el Report
    objeto = resultado if resultado is not None else report
    objeto.save_html(str(salida))

    # copia en la raiz, tal como aparece en la estructura del enunciado
    if copiar_a_raiz:
        shutil.copyfile(salida, PROJECT_ROOT / "drift_report.html")
    return objeto, salida


def resumen(objeto):
    """Imprime la tabla de deriva y devuelve ``(columnas_derivadas, share)``."""
    try:
        datos = objeto.dict()
    except Exception:  # pragma: no cover - formatos antiguos de evidently
        return [], 0.0

    derivadas, share = [], 0.0
    for metrica in datos.get("metrics", []):
        nombre = str(metrica.get("metric_name", ""))
        valor = metrica.get("value")
        if nombre.startswith("DriftedColumnsCount") and isinstance(valor, dict):
            share = float(valor.get("share", 0.0))
            print(
                f"  columnas con deriva: {valor.get('count'):.0f} "
                f"({share:.1%} del total)"
            )
        elif nombre.startswith("ValueDrift"):
            columna = metrica["config"]["column"]
            umbral = metrica["config"].get("threshold", 0.05)
            metodo = metrica["config"].get("method", "")
            hay_deriva = isinstance(valor, float) and valor < umbral
            estado = "DERIVA" if hay_deriva else "estable"
            print(f"  {columna:<16} {metodo:<16} p={valor:.4f}  {estado}")
            if hay_deriva:
                derivadas.append(columna)
    return derivadas, share


def main():
    parser = argparse.ArgumentParser(description="Reporte de data drift")
    parser.add_argument(
        "--simular-deriva",
        action="store_true",
        help="aplica una deriva sintetica a los datos actuales",
    )
    parser.add_argument(
        "--fallar-si-deriva",
        action="store_true",
        help=("devuelve codigo de salida 1 si la proporcion de columnas con "
              "deriva supera --umbral (util como puerta de calidad en CI)"),
    )
    parser.add_argument(
        "--umbral",
        type=float,
        default=0.3,
        help="proporcion maxima tolerada de columnas con deriva (por defecto 0.3)",
    )
    args = parser.parse_args()

    X, y = load_data()
    X_train, X_test, _, _ = split_data(X, y)

    if args.simular_deriva:
        current = simular_deriva(X_test)
        etiqueta = "CON deriva simulada"
        salida = PROJECT_ROOT / "reports" / "drift_report_simulado.html"
    else:
        current = X_test
        etiqueta = "train vs test"
        salida = PROJECT_ROOT / "reports" / "drift_report.html"

    objeto, salida = build_report(
        X_train, current, salida=salida, copiar_a_raiz=not args.simular_deriva
    )
    print(f"Reporte ({etiqueta}) guardado en {salida}")
    print(f"referencia={X_train.shape}  actual={current.shape}")
    _, share = resumen(objeto)

    if args.fallar_si_deriva and share > args.umbral:
        print(f"\nDERIVA por encima del umbral: {share:.1%} > {args.umbral:.1%}")
        print("Senal de reentrenamiento: los datos actuales ya no se parecen "
              "a los de entrenamiento.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
