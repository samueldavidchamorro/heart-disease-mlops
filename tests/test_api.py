"""Pruebas de la API de prediccion."""

from fastapi.testclient import TestClient

from app.api import FEATURE_NAMES, app

client = TestClient(app)

PACIENTE_SANO = [40, 140, 289, 0, 172, 0.0, "M", "ATA", "Normal", "N", "Up"]
PACIENTE_RIESGO = [62, 140, 268, 0, 160, 3.6, "F", "ASY", "LVH", "N", "Down"]


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["model_loaded"] is True


def test_root_expone_el_esquema():
    body = client.get("/").json()
    assert body["features"] == FEATURE_NAMES
    assert len(body["features"]) == 11


def test_predict_devuelve_probabilidad_y_clase():
    body = client.post("/predict", json={"features": PACIENTE_SANO}).json()
    proba = body["heart_disease_probability"]
    assert 0.0 <= proba <= 1.0
    assert body["prediction"] in (0, 1)
    assert body["prediction"] == int(proba > 0.5)


def test_predict_paciente_de_riesgo_tiene_mayor_probabilidad():
    sano = client.post("/predict", json={"features": PACIENTE_SANO}).json()
    riesgo = client.post("/predict", json={"features": PACIENTE_RIESGO}).json()
    assert (
        riesgo["heart_disease_probability"]
        > sano["heart_disease_probability"]
    )


def test_predict_rechaza_numero_incorrecto_de_features():
    resp = client.post("/predict", json={"features": [40, 140, 289]})
    assert resp.status_code == 422


def test_predict_patient_coincide_con_predict():
    por_lista = client.post("/predict", json={"features": PACIENTE_SANO}).json()
    por_campos = client.post(
        "/predict/patient",
        json=dict(zip(FEATURE_NAMES, PACIENTE_SANO)),
    ).json()
    assert por_campos == por_lista
