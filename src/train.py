"""Entrena el modelo final (Random Forest ajustado) con entrenamiento+validacion y guarda los artefactos.

El conjunto de prueba (15 %) no se usa para entrenar ni para decidir; solo para informar.

Uso (desde la raíz del repositorio):  python -m src.train
Genera en artifacts/: bundle.joblib, metrics.json, train_stats.json y partición cruda en CSV.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)

from src.common import (ARTIFACTS, CLASSES, NOMINAL, PESOS_DECISION, RF_PARAMS, SEED, load_data, make_preprocessor,
                        split_data)

DRIFT_VARS = ["Age at enrollment", "Curricular units 1st sem (enrolled)", "Curricular units 1st sem (approved)",
              "Curricular units 1st sem (grade)", "Curricular units 2nd sem (enrolled)",
              "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
              "Unemployment rate", "Inflation rate", "GDP"]


def evaluate(model, P, y, w=None):
    pr = model.predict_proba(P)
    p = (pr * (np.ones(3) if w is None else np.asarray(w))).argmax(1)
    rep = classification_report(y, p, target_names=CLASSES, output_dict=True)
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro"),
            "recall_abandono": recall_score(y, p, labels=[0], average=None)[0],
            "auc_macro": roc_auc_score(y, pr, multi_class="ovr", average="macro"),
            "confusion_matrix": confusion_matrix(y, p).tolist(), "report": rep}


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    df = load_data()
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)
    X_tr, y_tr = pd.concat([X_tr, X_va]), np.concatenate([y_tr, y_va])      # conjunto de trabajo (3.760)
    ct = make_preprocessor(X_tr.columns)
    P_tr, P_te = ct.fit_transform(X_tr), ct.transform(X_te)
    t = time.time()
    rf = RandomForestClassifier(n_jobs=2, random_state=SEED, **RF_PARAMS).fit(P_tr, y_tr)
    train_s = time.time() - t
    metrics = {"modelo": "Random Forest ajustado (500 árboles, pesos de clase) con regla de decisión", "entrenamiento_s": train_s,
               "n_train": len(y_tr), "n_test": len(y_te), "pesos_decision": PESOS_DECISION,
               "prueba": evaluate(rf, P_te, y_te, PESOS_DECISION), "prueba_sin_regla": evaluate(rf, P_te, y_te)}
    json.dump(metrics, open(ARTIFACTS / "metrics.json", "w"), indent=1, default=float)
    # estadísticas de entrenamiento para monitoreo de deriva (PSI) y valores por defecto del formulario
    stats = {"bins": {}, "defaults": {}, "class_prior": np.bincount(y_tr, minlength=3).tolist()}
    for c in DRIFT_VARS:
        edges = np.unique(np.quantile(X_tr[c], np.linspace(0, 1, 11)))
        inner = edges[1:-1].tolist()
        props = np.bincount(np.digitize(X_tr[c], inner), minlength=len(inner) + 1) / len(X_tr)
        stats["bins"][c] = {"edges": inner, "train_prop": props.tolist()}
    for c in X_tr.columns:
        stats["defaults"][c] = float(X_tr[c].mode().iloc[0]) if c in NOMINAL or X_tr[c].nunique() <= 2 else float(X_tr[c].median())
    stats["categories"] = {c: sorted(int(v) for v in X_tr[c].unique()) for c in NOMINAL}
    json.dump(stats, open(ARTIFACTS / "train_stats.json", "w"), indent=1)
    joblib.dump({"ct": ct, "model": rf, "columns": list(X_tr.columns), "pesos": PESOS_DECISION}, ARTIFACTS / "bundle.joblib", compress=3)
    # partición cruda (para análisis de explicabilidad y equidad y para demostraciones)
    X_tr.assign(y=y_tr).to_csv(ARTIFACTS / "train_raw.csv", index=False)
    X_te.assign(y=y_te).to_csv(ARTIFACTS / "test_raw.csv", index=False)
    for k in ("prueba_sin_regla", "prueba"):
        m = metrics[k]
        print(f"{k:16s} macro-F1 = {m['macro_f1']:.3f} | recall abandono = {m['recall_abandono']:.3f} | AUC = {m['auc_macro']:.3f}")
    print(f"Modelo entrenado en {train_s:.1f} s")


if __name__ == "__main__":
    main()
