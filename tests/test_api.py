"""Pruebas del backend. Requiere haber ejecutado antes: python -m src.train"""
import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.backend import monitoring
from app.backend.main import app
from app.backend.schemas import COL2API
from src.common import ARTIFACTS

client = TestClient(app)
test_df = pd.read_csv(ARTIFACTS / "test_raw.csv")


def payload(i=0):
    row = test_df.iloc[i]
    return {api: row[col].item() for col, api in COL2API.items()}


@pytest.fixture(autouse=True)
def clean():
    monitoring.reset(); yield


def test_health():
    assert client.get("/health").json() == {"estado": "ok"}


def test_predict_valido_incluye_explicacion():
    r = client.post("/predict", json=payload(0))
    assert r.status_code == 200
    d = r.json()
    assert d["clase"] in ["Abandono", "Matriculado", "Graduado"]
    assert abs(sum(d["probabilidades"].values()) - 1) < 1e-3
    assert len(d["explicacion"]) == 8


def test_predict_sin_explicacion():
    assert client.post("/predict?explain=false", json=payload(1)).json()["explicacion"] is None


def test_rechaza_nota_fuera_de_rango():
    p = payload(0); p["cu2_grade"] = 25
    assert client.post("/predict", json=p).status_code == 422


def test_rechaza_aprobadas_mayor_que_inscritas():
    p = payload(0); p["cu1_enrolled"] = 2; p["cu1_approved"] = 5
    assert client.post("/predict", json=p).status_code == 422


def test_rechaza_campo_faltante():
    p = payload(0); del p["age_at_enrollment"]
    assert client.post("/predict", json=p).status_code == 422


def test_lote_y_filas_invalidas():
    d = test_df.drop(columns="y").head(40).copy()
    d.loc[3, "Curricular units 2nd sem (grade)"] = 99
    buf = io.StringIO(); d.to_csv(buf, index=False)
    r = client.post("/predict/batch", files={"file": ("lote.csv", buf.getvalue(), "text/csv")})
    assert r.status_code == 200
    j = r.json()
    assert j["filas_procesadas"] == 39 and j["filas_rechazadas"] == [3]


def test_lote_columnas_faltantes():
    r = client.post("/predict/batch", files={"file": ("x.csv", "a,b\n1,2\n", "text/csv")})
    assert r.status_code == 422


def test_monitoreo_registra_sin_datos_personales():
    for i in range(3):
        client.post("/predict?explain=false", json=payload(i))
    s = client.get("/monitor/summary").json()
    assert s["total_predicciones"] == 3
    log = client.get("/monitor/log").json()
    assert set(log[0]) == {"fecha_utc", "origen", "clase", "p_abandono", "p_matriculado", "p_graduado", "hash_entrada", "latencia_ms"}


def test_deriva_detecta_cambio_de_distribucion():
    d = test_df.drop(columns="y").head(60).copy()
    d["Age at enrollment"] = 60
    buf = io.StringIO(); d.to_csv(buf, index=False)
    client.post("/predict/batch", files={"file": ("lote.csv", buf.getvalue(), "text/csv")})
    estados = {x["variable"]: x["estado"] for x in client.get("/monitor/summary").json()["deriva"]}
    assert estados["Age at enrollment"] == "Alerta"


def test_clave_api(monkeypatch):
    import app.backend.main as m
    monkeypatch.setattr(m, "API_KEY", "secreta")
    assert client.post("/predict", json=payload(0)).status_code == 401
    assert client.post("/predict", json=payload(0), headers={"X-API-Key": "secreta"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_regla_de_decision_prioriza_abandono():
    from app.backend.model_service import ModelService
    s = ModelService()
    assert s.decide([0.30, 0.30, 0.40]).item() == 2      # 0,30 x 1,3 = 0,39 < 0,40 -> aun graduado
    assert s.decide([0.32, 0.30, 0.38]).item() == 0      # 0,32 x 1,3 = 0,416 > 0,38 -> abandono
    assert s.decide([0.10, 0.30, 0.60]).item() == 2
