"""Carga del modelo, predicción y explicaciones SHAP agrupadas por variable original."""
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
import shap

from src.common import ARTIFACTS, CLASSES
from src.labels import VARES


class ModelService:
    def __init__(self):
        b = joblib.load(ARTIFACTS / "bundle.joblib")
        self.ct, self.model, self.columns = b["ct"], b["model"], b["columns"]
        self.pesos = np.asarray(b.get("pesos", [1.0, 1.0, 1.0]))
        self.stats = json.load(open(ARTIFACTS / "train_stats.json"))
        self.metrics = json.load(open(ARTIFACTS / "metrics.json"))
        names = self.ct.get_feature_names_out()
        self.group = np.array([n.split("__", 1)[1].rsplit("_", 1)[0] if n.startswith("c__") else n.split("__", 1)[1] for n in names])
        self.group_names = list(dict.fromkeys(self.group))
        self.explainer = shap.TreeExplainer(self.model)

    def _prep(self, df: pd.DataFrame):
        return self.ct.transform(df[self.columns]).astype("float32")

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._prep(df))

    def decide(self, probs) -> np.ndarray:
        """Clase elegida: argmax de las probabilidades multiplicadas por los pesos de decisión (prioriza detectar abandonos)."""
        return (np.asarray(probs) * self.pesos).argmax(axis=-1)

    def explain(self, df_row: pd.DataFrame, top=8):
        """Contribución de cada variable (valores SHAP sumados sobre sus columnas one-hot) a P(abandono)."""
        sv = self.explainer.shap_values(self._prep(df_row))
        sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)
        contrib = sv[0, :, 0]
        g = np.array([contrib[self.group == n].sum() for n in self.group_names])
        order = np.argsort(-np.abs(g))[:top]
        return [{"variable": VARES.get(self.group_names[i], self.group_names[i]),
                 "valor": float(df_row.iloc[0][self.group_names[i]]), "contribucion_abandono": float(g[i])} for i in order]

    @staticmethod
    def hash_row(row: dict) -> str:
        return hashlib.sha256(json.dumps(row, sort_keys=True, default=float).encode()).hexdigest()[:16]

    @staticmethod
    def attention_level(p_ab: float) -> str:
        return "Alta" if p_ab >= 0.60 else ("Media" if p_ab >= 0.35 else "Baja")
