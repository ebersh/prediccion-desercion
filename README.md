# Predicción de deserción universitaria

Sistema de apoyo a la decisión que estima, al finalizar el segundo semestre, la probabilidad de que un estudiante
**abandone**, siga **matriculado** o se **gradúe**, con explicación por variable (SHAP) y monitoreo de deriva.
Proyecto de la asignatura Aprendizaje de Máquinas (ACIF104), Unab Online. Esta versión corresponde al **reporte técnico y de proceso final (Sumativa 3)** e incluye la validación y optimización de la fase 3: validación cruzada repetida, balanceo, búsqueda de hiperparámetros, regla de decisión y calibración.

**Datos:** Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic
Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89 (4 424 estudiantes, 34 variables).

## Estructura
```
data/dataset.csv          datos originales (separador ;)
src/                      common.py (carga, partición, preprocesamiento), train.py (entrenamiento), labels.py
app/backend/              API FastAPI: schemas, model_service (SHAP), monitoring (SQLite + PSI), main
app/frontend/             interfaz Streamlit
tests/test_api.py         pruebas automáticas del backend
experiments/              exploración, comparación de modelos, validacion_optimizacion.py (fase 3), SHAP/equidad y prueba de carga
experiments/salida/       resultados (CSV/JSON/figuras) de cada experimento, incluidos los de la fase 3 (fase3_*)
docs/                     resultados de la prueba de carga
artifacts/                modelo y estadísticas generadas por train.py
```

## Instalación (Python 3.10 o superior)
```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Ejecución
```bash
python -m src.train                                   # 1) entrena y genera artifacts/ (≈1 s)
uvicorn app.backend.main:app --port 8000              # 2) API (documentación en http://127.0.0.1:8000/docs)
streamlit run app/frontend/streamlit_app.py           # 3) interfaz en otra terminal (http://localhost:8501)
pytest -q tests                                       # pruebas (requieren el paso 1)
```
Variables de entorno opcionales: `APP_API_KEY` (si se define, la API exige el encabezado `X-API-Key`; defínala también
antes de iniciar Streamlit) y `API_URL` (por defecto `http://127.0.0.1:8000`).

### Fase 3: validación y optimización (reproducible, semilla 42)
```bash
pip install torch imbalanced-learn
python experiments/validacion_optimizacion.py cv          # 7 modelos, CV estratificada 5x2 + prueba t corregida (Nadeau-Bengio, Holm)
python experiments/validacion_optimizacion.py balanceo    # sin balanceo / pesos de clase / SMOTE / submuestreo, dentro de cada pliegue
python experiments/validacion_optimizacion.py busqueda    # búsqueda aleatoria de hiperparámetros (RF, gradient boosting, regresión logística)
python experiments/validacion_optimizacion.py decision    # peso w0 de la regla de decisión (sobre predicciones fuera de muestra)
python experiments/validacion_optimizacion.py curva       # curva de aprendizaje
python experiments/validacion_optimizacion.py temprana    # alerta temprana: información hasta el 1.er semestre
python experiments/validacion_optimizacion.py calibracion # calibración sigmoide/isotónica (ECE, Brier)
python experiments/validacion_optimizacion.py final       # lectura única del conjunto de prueba (664)
```
Entrenamiento y validación se unen (3 760); la prueba no se usa hasta la etapa `final`. La regla de decisión multiplica
P(abandono) por 1,3 antes del argmax (`PESOS_DECISION` en `src/common.py`) y la aplican el entrenamiento, la API y SHAP/equidad.

Los experimentos (`experiments/`) se ejecutan desde la raíz del repositorio: `python experiments/eda.py`, 
`python experiments/models.py`, `python experiments/dl_torch.py` (requiere `pip install torch imbalanced-learn`),
`python experiments/shap_equity.py` y, con la API activa, `python experiments/load_test.py`.

## Endpoints
| Método y ruta | Función |
|---|---|
| GET /health | estado del servicio |
| GET /model/info | métricas, valores por defecto y categorías |
| POST /predict?explain=true | predicción individual con explicación SHAP |
| POST /predict/batch | CSV (≤ 2 000 filas, ≤ 5 MB) con las columnas originales |
| GET /monitor/summary, /monitor/log | resumen, latencia y deriva (PSI); últimas predicciones |

## Privacidad y uso responsable
- No se piden ni se guardan nombres ni identificadores. El monitoreo registra solo clase, probabilidades, un hash de la entrada y conteos por intervalo.
- Las explicaciones muestran asociaciones, no causas. La herramienta orienta apoyo (tutoría, ayudas) con revisión humana; no debe usarse para sanciones ni para negar oportunidades.

## Limitaciones
Datos de una sola institución; la predicción requiere dos semestres; F1 macro ≈ 0,72 en prueba sin regla y 0,70 con la regla (recall de abandono 0,74 → 0,80, con 11 % de falsos positivos);
los modelos son estadísticamente equivalentes en validación cruzada y el ajuste de hiperparámetros no mejoró la prueba; prueba de usabilidad con usuarios no realizada; 180 registros con 0 unidades inscritas en ambos semestres se mantuvieron.
El modelo desplegado es un Random Forest ajustado (500 árboles, pesos de clase) más la regla de decisión; las redes MLP se compararon en `experiments/` y no superaron al bosque de forma consistente.
