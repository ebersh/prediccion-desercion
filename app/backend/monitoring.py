"""Monitoreo: registro de predicciones sin datos personales y detección de deriva (PSI).

Se guarda solo la clase, las probabilidades, un hash corto de la entrada y conteos por intervalo
de variables numéricas. No se almacenan los datos crudos de los estudiantes.
"""
import json
import sqlite3
import threading
from datetime import datetime, timezone

import numpy as np

from src.common import ARTIFACTS

DB_PATH = ARTIFACTS / "monitor.db"
_lock = threading.Lock()
PSI_WARN, PSI_ALERT, MIN_N = 0.10, 0.25, 30


def _conn():
    c = sqlite3.connect(DB_PATH, timeout=10)
    c.execute("CREATE TABLE IF NOT EXISTS predictions(ts TEXT, source TEXT, clase TEXT, p_ab REAL, p_en REAL, p_gr REAL, input_hash TEXT, latency_ms REAL)")
    c.execute("CREATE TABLE IF NOT EXISTS drift_counts(variable TEXT, bin INTEGER, n INTEGER, PRIMARY KEY(variable, bin))")
    return c


def log_prediction(source, clase, probs, input_hash, latency_ms, row: dict, stats: dict):
    with _lock, _conn() as c:
        c.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?)",
                  (datetime.now(timezone.utc).isoformat(timespec="seconds"), source, clase, *probs, input_hash, latency_ms))
        for var, info in stats["bins"].items():
            if var in row and row[var] is not None:
                b = int(np.digitize(float(row[var]), info["edges"]))
                c.execute("INSERT INTO drift_counts VALUES (?,?,1) ON CONFLICT(variable,bin) DO UPDATE SET n=n+1", (var, b))


def reset():
    with _lock, _conn() as c:
        c.execute("DELETE FROM predictions"); c.execute("DELETE FROM drift_counts")


def psi(expected, observed, eps=1e-4):
    e = np.clip(np.asarray(expected, float), eps, None); o = np.clip(np.asarray(observed, float), eps, None)
    return float(np.sum((o - e) * np.log(o / e)))


def summary(stats: dict) -> dict:
    with _conn() as c:
        total = c.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        por_clase = dict(c.execute("SELECT clase, COUNT(*) FROM predictions GROUP BY clase").fetchall())
        lat = [r[0] for r in c.execute("SELECT latency_ms FROM predictions").fetchall()]
        drift = []
        for var, info in stats["bins"].items():
            rows = dict(c.execute("SELECT bin, n FROM drift_counts WHERE variable=?", (var,)).fetchall())
            nb = len(info["train_prop"]); counts = np.array([rows.get(i, 0) for i in range(nb)], float); n = counts.sum()
            if n < MIN_N:
                drift.append({"variable": var, "psi": None, "n": int(n), "estado": "Datos insuficientes"})
            else:
                v = psi(info["train_prop"], counts / n)
                drift.append({"variable": var, "psi": round(v, 3), "n": int(n),
                              "estado": "Alerta" if v >= PSI_ALERT else ("Vigilar" if v >= PSI_WARN else "Estable")})
    return {"total_predicciones": total, "por_clase": por_clase,
            "latencia_ms": {"media": float(np.mean(lat)) if lat else None, "p95": float(np.percentile(lat, 95)) if lat else None},
            "deriva": drift, "umbrales_psi": {"vigilar": PSI_WARN, "alerta": PSI_ALERT, "min_n": MIN_N}}


def recent(limit=50):
    with _conn() as c:
        cur = c.execute("SELECT ts, source, clase, p_ab, p_en, p_gr, input_hash, latency_ms FROM predictions ORDER BY rowid DESC LIMIT ?", (limit,))
        cols = ["fecha_utc", "origen", "clase", "p_abandono", "p_matriculado", "p_graduado", "hash_entrada", "latencia_ms"]
        return [dict(zip(cols, r)) for r in cur.fetchall()]
