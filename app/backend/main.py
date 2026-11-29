"""API REST (FastAPI) del sistema de apoyo a la decisión para predecir deserción universitaria."""
import io
import os
import time

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile

from app.backend import monitoring
from app.backend.model_service import ModelService
from app.backend.schemas import COL2API, RANGES, Prediction, Student
from src.common import CLASSES

API_KEY = os.environ.get("APP_API_KEY")            # si se define, todas las rutas (salvo /health) lo exigen
MAX_BATCH_ROWS, MAX_BYTES = 2000, 5_000_000

app = FastAPI(title="Predicción de deserción universitaria", version="1.0.0",
              description="Sistema de apoyo a la decisión. No reemplaza el juicio del equipo de tutoría.")
_service = None


def service() -> ModelService:
    global _service
    if _service is None:
        try:
            _service = ModelService()
        except FileNotFoundError:
            raise HTTPException(503, "Modelo no encontrado. Ejecute primero: python -m src.train")
    return _service


def check_key(x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, "Clave de API inválida o ausente (encabezado X-API-Key).")


def _result(probs, row, svc, explain, t0):
    p = np.asarray(probs, float)
    return Prediction(clase=CLASSES[int(svc.decide(p))], probabilidades={c: round(float(v), 4) for c, v in zip(CLASSES, p)},
                      riesgo_abandono=round(float(p[0]), 4), nivel_atencion=svc.attention_level(p[0]),
                      explicacion=svc.explain(pd.DataFrame([row])) if explain else None,
                      latencia_ms=round((time.perf_counter() - t0) * 1000, 1))


@app.get("/health")
def health():
    return {"estado": "ok"}


@app.get("/model/info", dependencies=[Depends(check_key)])
def model_info():
    s = service()
    return {"metricas": s.metrics, "valores_por_defecto": s.stats["defaults"], "categorias": s.stats["categories"]}


@app.post("/predict", response_model=Prediction, dependencies=[Depends(check_key)])
def predict(student: Student, explain: bool = Query(True, description="Incluir explicación SHAP")):
    t0 = time.perf_counter(); svc = service(); row = student.to_row()
    probs = svc.predict_proba(pd.DataFrame([row]))[0]
    out = _result(probs, row, svc, explain, t0)
    monitoring.log_prediction("individual", out.clase, [float(x) for x in probs], svc.hash_row(row), out.latencia_ms, row, svc.stats)
    return out


@app.post("/predict/batch", dependencies=[Depends(check_key)])
async def predict_batch(file: UploadFile = File(...)):
    raw = await file.read()
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "El archivo supera el máximo de 5 MB.")
    try:
        df = pd.read_csv(io.BytesIO(raw), encoding="utf-8-sig", sep=None, engine="python")
    except Exception:
        raise HTTPException(400, "No se pudo leer el CSV.")
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in COL2API if c not in df.columns]
    if missing:
        raise HTTPException(422, {"error": "Faltan columnas", "columnas": missing})
    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(413, f"Máximo {MAX_BATCH_ROWS} filas por lote.")
    df = df[list(COL2API)].apply(pd.to_numeric, errors="coerce")
    bad = df.isna().any(axis=1)
    for c, (lo, hi) in RANGES.items():
        bad |= (df[c] < lo) | (df[c] > hi)
    bad |= (df["Curricular units 1st sem (approved)"] > df["Curricular units 1st sem (enrolled)"]) | \
           (df["Curricular units 2nd sem (approved)"] > df["Curricular units 2nd sem (enrolled)"])
    if bad.all():
        raise HTTPException(422, "Ninguna fila es válida (valores faltantes, fuera de rango o incoherentes).")
    svc = service(); t0 = time.perf_counter(); good = df[~bad]
    probs = svc.predict_proba(good)
    per_row_ms = (time.perf_counter() - t0) * 1000 / max(len(good), 1)
    results = []
    for (i, r), p in zip(good.iterrows(), probs):
        row = r.to_dict()
        monitoring.log_prediction("lote", CLASSES[int(svc.decide(p))], [float(x) for x in p], svc.hash_row(row), per_row_ms, row, svc.stats)
        results.append({"fila": int(i), "clase": CLASSES[int(svc.decide(p))], "riesgo_abandono": round(float(p[0]), 4),
                        "nivel_atencion": svc.attention_level(p[0]),
                        **{f"p_{c.lower()}": round(float(v), 4) for c, v in zip(CLASSES, p)}})
    return {"filas_recibidas": int(len(df)), "filas_procesadas": int(len(good)),
            "filas_rechazadas": [int(i) for i in df.index[bad]], "resultados": results}


@app.get("/monitor/summary", dependencies=[Depends(check_key)])
def monitor_summary():
    return monitoring.summary(service().stats)


@app.get("/monitor/log", dependencies=[Depends(check_key)])
def monitor_log(limit: int = Query(50, ge=1, le=500)):
    return monitoring.recent(limit)
