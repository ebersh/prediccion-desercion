"""Utilidades comunes: carga de datos, partición estratificada y preprocesamiento."""
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "dataset.csv"
ARTIFACTS = ROOT / "artifacts"
CLASSES = ["Abandono", "Matriculado", "Graduado"]          # códigos 0, 1, 2
LABEL_MAP = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
NOMINAL = ["Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
           "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]
SEED = 42
# Hiperparametros del Random Forest elegidos por busqueda aleatoria con validacion cruzada (fase 3)
RF_PARAMS = dict(n_estimators=500, max_features="sqrt", min_samples_leaf=1, max_depth=None, class_weight="balanced")
# Regla de decision orientada a detectar abandonos: se multiplica P(abandono) por 1,3 antes de elegir la clase
PESOS_DECISION = [1.3, 1.0, 1.0]


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python")
    df.columns = [c.strip() for c in df.columns]
    return df


def split_data(df: pd.DataFrame):
    """Partición estratificada 70/15/15 con semilla fija (la misma de los informes)."""
    y = df["Target"].map(LABEL_MAP).values
    X = df.drop(columns="Target")
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.15, stratify=y, random_state=SEED)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.15 / 0.85, stratify=y_tv, random_state=SEED)
    return X_tr, X_va, X_te, y_tr, y_va, y_te


def make_preprocessor(columns) -> ColumnTransformer:
    numeric = [c for c in columns if c not in NOMINAL]
    return ColumnTransformer([
        ("n", StandardScaler(), numeric),
        ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), NOMINAL),
    ])
