"""Fase 3: validacion y optimizacion de modelos (validacion cruzada repetida, balanceo, hiperparametros,
regla de decision, calibracion, curva de aprendizaje y alerta temprana).

Uso (desde la raiz del repositorio):   python experiments/validacion_optimizacion.py <etapa>
Etapas: cv | balanceo | busqueda | decision | curva | temprana | final
Todo se calibra con entrenamiento+validacion (3.760 estudiantes). El conjunto de prueba solo se usa en la etapa 'final'.
"""
import sys, os, json, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, RandomizedSearchCV, train_test_split, cross_val_predict
from sklearn.metrics import f1_score, recall_score, roc_auc_score, accuracy_score
from imblearn.pipeline import Pipeline as IPipe
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from src.common import load_data, split_data, make_preprocessor, SEED
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments", "salida") + os.sep
os.makedirs(OUT, exist_ok=True)

df = load_data()
X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)
X = pd.concat([X_tr, X_va]); y = np.concatenate([y_tr, y_va])          # conjunto de trabajo (3.760)
COLS = list(X.columns)
RSKF = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)   # 10 particiones


def mk(model, cols=None, sampler=None):
    ct = make_preprocessor(cols or COLS)
    if sampler is None: return Pipeline([("ct", ct), ("m", model)])
    return IPipe([("ct", ct), ("s", sampler), ("m", model)])


def scores(yt, P):
    p = P.argmax(1)
    return dict(f1m=f1_score(yt, p, average="macro"), rec_d=recall_score(yt, p, labels=[0], average=None)[0],
                auc=roc_auc_score(yt, P, multi_class="ovr", average="macro"), acc=accuracy_score(yt, p))


def cv_eval(make_model, cols=None, Xs=None):
    Xs = X if Xs is None else Xs; rows = []
    for k, (a, b) in enumerate(RSKF.split(Xs, y)):
        t = time.time(); m = make_model(); m.fit(Xs.iloc[a], y[a]); P = m.predict_proba(Xs.iloc[b])
        r = scores(y[b], P); r.update(fold=k, seg=time.time() - t); rows.append(r)
    return pd.DataFrame(rows)


def default_models():
    return {
        "Regresion logistica": lambda: mk(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "SVM (RBF)": lambda: mk(SVC(probability=True, class_weight="balanced", random_state=SEED)),
        "Random Forest": lambda: mk(RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=2, random_state=SEED)),
        "Gradient boosting": lambda: mk(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)),
    }


# ---------------- MLP en PyTorch con validacion interna para la parada temprana
def mlp_fold(Xa, ya, Xb, hidden, seed, p=0.2, lr=1e-3, wd=1e-4, bs=64, maxep=100, pat=15):
    import torch, torch.nn as nn, copy
    torch.set_num_threads(2); torch.manual_seed(seed)
    Xi, Xv, yi, yv = train_test_split(Xa, ya, test_size=0.15, stratify=ya, random_state=seed)
    ct = make_preprocessor(COLS); Pi = ct.fit_transform(Xi).astype("float32"); Pv = ct.transform(Xv).astype("float32"); Pb = ct.transform(Xb).astype("float32")
    D = Pi.shape[1]; L = []; i = D
    for u in hidden: L += [nn.Linear(i, u), nn.ReLU(), nn.Dropout(p)]; i = u
    m = nn.Sequential(*L, nn.Linear(i, 3)); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    w = torch.tensor(len(yi) / (3 * np.bincount(yi)), dtype=torch.float32); lf = nn.CrossEntropyLoss(weight=w)
    Xt, yt, Tv = torch.tensor(Pi), torch.tensor(yi, dtype=torch.long), torch.tensor(Pv); best = (-1, None, 0)
    for ep in range(maxep):
        m.train(); perm = torch.randperm(len(Xt))
        for j in range(0, len(Xt), bs):
            idx = perm[j:j + bs]; opt.zero_grad(); lf(m(Xt[idx]), yt[idx]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): f = f1_score(yv, m(Tv).argmax(1).numpy(), average="macro")
        if f > best[0]: best = (f, copy.deepcopy(m.state_dict()), ep)
        elif ep - best[2] >= pat: break
    m.load_state_dict(best[1]); m.eval()
    with torch.no_grad(): return torch.softmax(m(torch.tensor(Pb)), 1).numpy()


def cv_mlp(name, hidden):
    rows = []
    for k, (a, b) in enumerate(RSKF.split(X, y)):
        t = time.time(); P = mlp_fold(X.iloc[a], y[a], X.iloc[b], hidden, seed=k); r = scores(y[b], P); r.update(fold=k, seg=time.time() - t); rows.append(r)
    return pd.DataFrame(rows)


def corrected_t(d, n_test_over_train):
    """Prueba t remuestreada corregida (Nadeau y Bengio, 2003) para diferencias pareadas por particion."""
    d = np.asarray(d); k = len(d); v = d.var(ddof=1)
    if v == 0: return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test_over_train) * v); return t, 2 * stats.t.sf(abs(t), k - 1)


def stage_cv():
    res = {}
    for n, f in default_models().items():
        print(n, flush=True); res[n] = cv_eval(f)
    for n, h in {"MLP-A (64)": [64], "MLP-B (128-64)": [128, 64], "MLP-C (256-128-64)": [256, 128, 64]}.items():
        print(n, flush=True); res[n] = cv_mlp(n, h)
    long = pd.concat([d.assign(modelo=n) for n, d in res.items()]); long.to_csv(OUT + "fase3_cv_modelos.csv", index=False)
    ref = res["Random Forest"]["f1m"].values; out = []
    for n, d in res.items():
        t, p = corrected_t(d["f1m"].values - ref, 0.25) if n != "Random Forest" else (np.nan, np.nan)
        out.append(dict(modelo=n, **{f"{c}_m": d[c].mean() for c in ["f1m", "rec_d", "auc", "acc"]}, f1m_sd=d["f1m"].std(), rec_sd=d["rec_d"].std(),
                        seg=d["seg"].mean(), dif_vs_RF=(d["f1m"].values - ref).mean(), t=t, p=p))
    o = pd.DataFrame(out); m = o["p"].notna(); order = o.loc[m, "p"].sort_values().index; k = m.sum()
    o["p_holm"] = np.nan; prev = 0
    for i, ix in enumerate(order): prev = max(prev, min(1, (k - i) * o.loc[ix, "p"])); o.loc[ix, "p_holm"] = prev
    o.to_csv(OUT + "fase3_cv_resumen.csv", index=False); print(o.round(3).to_string())


def stage_balanceo():
    rows = []
    samplers = {"Sin balanceo": (None, None), "Pesos de clase": (None, "balanced"), "SMOTE": (lambda: SMOTE(random_state=SEED), None), "Submuestreo": (lambda: RandomUnderSampler(random_state=SEED), None)}
    for mname, mkm in {"Random Forest": lambda cw: RandomForestClassifier(n_estimators=300, class_weight=cw, n_jobs=2, random_state=SEED),
                       "Regresion logistica": lambda cw: LogisticRegression(max_iter=2000, class_weight=cw)}.items():
        for b, (s, cw) in samplers.items():
            d = cv_eval(lambda: mk(mkm(cw), sampler=s() if s else None)); d["modelo"] = mname; d["balanceo"] = b; rows.append(d); print(mname, b, d["f1m"].mean().round(3), flush=True)
    pd.concat(rows).to_csv(OUT + "fase3_cv_balanceo.csv", index=False)


def space(name):
    if name == "RF": return RandomForestClassifier(class_weight="balanced", n_jobs=2, random_state=SEED), {
        "m__n_estimators": [200, 300, 500], "m__max_depth": [None, 8, 12, 16, 24], "m__min_samples_leaf": [1, 2, 3, 5, 8],
        "m__max_features": ["sqrt", "log2", 0.1, 0.2], "m__class_weight": ["balanced", "balanced_subsample"]}
    if name == "HGB": return HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED), {
        "m__learning_rate": [0.02, 0.05, 0.1, 0.2], "m__max_depth": [None, 3, 5, 8], "m__max_leaf_nodes": [8, 15, 31],
        "m__l2_regularization": [0, 0.1, 1, 10], "m__min_samples_leaf": [10, 20, 40, 80], "m__max_iter": [100, 200, 400]}
    return LogisticRegression(max_iter=3000, class_weight="balanced"), {"m__C": list(np.logspace(-3, 1.5, 15)), "m__class_weight": ["balanced", None]}


def stage_busqueda():
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED + 1); best = {}; hist = []
    for name in ["LR", "RF", "HGB"]:
        mdl, grid = space(name); t = time.time(); n_iter = 15 if name == "LR" else 24
        rs = RandomizedSearchCV(mk(mdl), grid, n_iter=n_iter, scoring="f1_macro", cv=skf, random_state=SEED, n_jobs=1, refit=False)
        rs.fit(X, y); r = pd.DataFrame(rs.cv_results_); r["modelo"] = name; hist.append(r)
        bi = int(rs.best_index_); best[name] = dict(params={k.replace("m__", ""): (None if v is None else (v.item() if hasattr(v, "item") else v)) for k, v in rs.best_params_.items()}, cv_f1=float(rs.best_score_), seg=time.time() - t)
        print(name, best[name], flush=True)
    pd.concat(hist).to_csv(OUT + "fase3_busqueda.csv", index=False); json.dump(best, open(OUT + "fase3_mejores_params.json", "w"), indent=1)


def tuned(name):
    best = json.load(open(OUT + "fase3_mejores_params.json"))[name]["params"]
    if name == "RF": return RandomForestClassifier(n_jobs=2, random_state=SEED, **best)
    if name == "HGB": return HistGradientBoostingClassifier(random_state=SEED, **best)
    return LogisticRegression(max_iter=3000, **best)


def stage_decision():
    """Regla de decision y calibracion calculadas con predicciones fuera de muestra (5 particiones) del RF ajustado."""
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED + 2)
    P = cross_val_predict(mk(tuned("RF")), X, y, cv=skf, method="predict_proba"); np.save(OUT + "fase3_oof_rf.npy", P)
    base = scores(y, P); rows = []
    for w0 in np.arange(0.8, 2.01, 0.1):
        for w1 in np.arange(0.6, 1.61, 0.1):
            p = (P * np.array([w0, w1, 1.0])).argmax(1)
            rows.append(dict(w0=round(w0, 2), w1=round(w1, 2), f1m=f1_score(y, p, average="macro"), rec_d=recall_score(y, p, labels=[0], average=None)[0],
                             fpr=((p == 0) & (y != 0)).sum() / (y != 0).sum()))
    g = pd.DataFrame(rows); g.to_csv(OUT + "fase3_pesos_decision.csv", index=False)
    print("base OOF", {k: round(v, 3) for k, v in base.items()}); print(g.sort_values("f1m", ascending=False).head(5).round(3).to_string())
    print(g[g.rec_d >= 0.80].sort_values("f1m", ascending=False).head(5).round(3).to_string())


def stage_curva():
    rows = []; skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
        for k, (a, b) in enumerate(skf.split(X, y)):
            rng = np.random.default_rng(k); sub = a if frac == 1 else rng.choice(a, int(len(a) * frac), replace=False)
            m = mk(RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=2, random_state=SEED)); m.fit(X.iloc[sub], y[sub])
            rows.append(dict(frac=frac, n=len(sub), fold=k, entren=f1_score(y[sub], m.predict(X.iloc[sub]), average="macro"), valid=f1_score(y[b], m.predict(X.iloc[b]), average="macro")))
        print(frac, flush=True)
    pd.DataFrame(rows).to_csv(OUT + "fase3_curva_aprendizaje.csv", index=False)


def stage_temprana():
    sets = {"Matricula y contexto (sin rendimiento)": [c for c in COLS if not c.startswith("Curricular")],
            "Hasta el 1.er semestre": [c for c in COLS if "2nd sem" not in c],
            "Hasta el 2.o semestre (modelo actual)": COLS}; rows = []
    for n, cols in sets.items():
        Xs = X[cols]
        for k, (a, b) in enumerate(RSKF.split(Xs, y)):
            m = mk(RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=2, random_state=SEED), cols=cols); m.fit(Xs.iloc[a], y[a])
            r = scores(y[b], m.predict_proba(Xs.iloc[b])); r.update(conjunto=n, fold=k); rows.append(r)
        print(n, np.mean([r["f1m"] for r in rows if r["conjunto"] == n]).round(3), flush=True)
    pd.DataFrame(rows).to_csv(OUT + "fase3_alerta_temprana.csv", index=False)


def ece_bin(yb, pb, bins=10):
    idx = np.minimum((pb * bins).astype(int), bins - 1); e = 0
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(yb[m].mean() - pb[m].mean())
    return e


def brier(P, yt): return float(np.mean(np.sum((P - np.eye(3)[yt]) ** 2, axis=1)))


def stage_calibracion():
    from sklearn.calibration import CalibratedClassifierCV
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED + 2); P = np.load(OUT + "fase3_oof_rf.npy"); res = {}
    res["RF sin calibrar"] = dict(brier=brier(P, y), ece_abandono=ece_bin((y == 0).astype(int), P[:, 0]))
    for meth in ["sigmoid", "isotonic"]:
        Pc = cross_val_predict(mk(CalibratedClassifierCV(tuned("RF"), method=meth, cv=3)), X, y, cv=skf, method="predict_proba")
        res[f"RF calibrado ({meth})"] = dict(brier=brier(Pc, y), ece_abandono=ece_bin((y == 0).astype(int), Pc[:, 0]), **scores(y, Pc))
        np.save(OUT + f"fase3_oof_rf_{meth}.npy", Pc)
    json.dump(res, open(OUT + "fase3_calibracion.json", "w"), indent=1); print(json.dumps(res, indent=1))


def stage_final():
    """Unica lectura del conjunto de prueba: candidatos definidos de antemano con los resultados de validacion cruzada."""
    W = json.load(open(OUT + "fase3_decision.json")); w = np.array(W["pesos"]); out = {}
    def ev(name, model, wts=None, train=(X, y)):
        t = time.time(); m = mk(model); m.fit(*train); P = m.predict_proba(X_te); seg = time.time() - t
        p = (P * (wts if wts is not None else 1)).argmax(1); r = scores(y_te, P); 
        r["f1m"] = f1_score(y_te, p, average="macro"); r["rec_d"] = recall_score(y_te, p, labels=[0], average=None)[0]; r["acc"] = accuracy_score(y_te, p)
        r["fpr"] = float(((p == 0) & (y_te != 0)).sum() / (y_te != 0).sum()); r["prec_d"] = float(((p == 0) & (y_te == 0)).sum() / max((p == 0).sum(), 1)); r["seg"] = seg
        r["cm"] = pd.crosstab(pd.Series(y_te, name="real"), pd.Series(p, name="pred")).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0).values.tolist()
        out[name] = r; print(name, {k: round(v, 3) for k, v in r.items() if k != "cm"}, flush=True); return m
    ev("RF entrenado solo con entrenamiento (fase 2)", RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=2, random_state=SEED), train=(X_tr, y_tr))
    ev("RF base reentrenado con entrenamiento+validacion", RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=2, random_state=SEED))
    ev("RF ajustado", tuned("RF")); ev("RF ajustado + regla de decision", tuned("RF"), wts=w)
    ev("Regresion logistica ajustada", tuned("LR")); ev("Gradient boosting ajustado", tuned("HGB"))
    json.dump(out, open(OUT + "fase3_prueba.json", "w"), indent=1)


if __name__ == "__main__":
    globals()["stage_" + {"cv": "cv", "balanceo": "balanceo", "busqueda": "busqueda", "decision": "decision", "curva": "curva", "temprana": "temprana", "calibracion": "calibracion", "final": "final"}[sys.argv[1]]]()
