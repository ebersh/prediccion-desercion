import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""Prueba de carga simple: latencia de /predict con N clientes concurrentes."""
import concurrent.futures as cf, json, statistics, sys, time
import pandas as pd, requests
sys.path.insert(0, ".")
from app.backend.schemas import COL2API
URL = "http://127.0.0.1:8000"
df = pd.read_csv("artifacts/test_raw.csv")
P = [{api: r[col].item() for col, api in COL2API.items()} for _, r in df.head(200).iterrows()]

def call(i, explain):
    t = time.perf_counter(); r = requests.post(f"{URL}/predict?explain={explain}", json=P[i % len(P)], timeout=60)
    return r.status_code, (time.perf_counter() - t) * 1000

out = {}
for explain in ["false", "true"]:
    for workers in [1, 4, 8]:
        n = 120; t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(lambda i: call(i, explain), range(n)))
        el = time.perf_counter() - t0; lat = sorted(x[1] for x in res)
        out[f"explain={explain},clientes={workers}"] = dict(ok=sum(s == 200 for s, _ in res), n=n, rps=round(n / el, 1),
            p50=round(lat[len(lat)//2], 1), p95=round(lat[int(len(lat)*.95)], 1))
        print(f"explain={explain} clientes={workers}", out[f"explain={explain},clientes={workers}"], flush=True)
# lote de 1000 filas
buf = df.drop(columns="y").sample(1000, replace=True, random_state=1).to_csv(index=False)
t = time.perf_counter(); r = requests.post(f"{URL}/predict/batch", files={"file": ("l.csv", buf)}); out["lote_1000_s"] = round(time.perf_counter() - t, 2)
print("lote 1000 filas:", r.status_code, out["lote_1000_s"], "s")
json.dump(out, open("docs/load_test.json", "w"), indent=1)
