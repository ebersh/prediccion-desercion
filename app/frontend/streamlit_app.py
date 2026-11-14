"""Interfaz web (Streamlit) del sistema de apoyo a la decisión. Se comunica con la API FastAPI."""
import io
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
HEADERS = {"X-API-Key": os.environ["APP_API_KEY"]} if os.environ.get("APP_API_KEY") else {}
COLOR = {"Alta": "#C0392B", "Media": "#D68910", "Baja": "#1E8449"}

st.set_page_config(page_title="Riesgo de deserción", page_icon="🎓", layout="wide")


def api(method, path, **kw):
    try:
        r = requests.request(method, API_URL + path, headers=HEADERS, timeout=60, **kw)
    except requests.RequestException:
        st.error("No se pudo conectar con la API. Inicie el backend: uvicorn app.backend.main:app --port 8000")
        st.stop()
    if r.status_code >= 400:
        st.error(f"Error {r.status_code}: {r.json().get('detail', r.text)}")
        return None
    return r.json()


@st.cache_data(show_spinner=False)
def model_info():
    return api("GET", "/model/info")


st.sidebar.title("🎓 Riesgo de deserción")
page = st.sidebar.radio("Sección", ["Predicción individual", "Análisis por lote (CSV)", "Monitoreo", "Acerca del modelo"])
st.sidebar.info("Herramienta de apoyo a la decisión. La predicción **no reemplaza** el criterio del equipo de tutoría "
                "y no debe usarse para sanciones ni para negar oportunidades.")

info = model_info()
D = info["valores_por_defecto"]


def sel(label, col, key, options, fmt=None, help=None):
    default = int(D[col]); idx = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=idx, format_func=fmt or str, key=key, help=help)


def yn(label, col, key):
    return int(st.radio(label, [0, 1], index=int(D[col]), format_func=lambda v: "Sí" if v else "No", horizontal=True, key=key))


if page == "Predicción individual":
    st.header("Predicción individual")
    st.caption("Complete los datos del estudiante tras finalizar el **segundo semestre**. No ingrese nombres ni identificadores.")
    with st.form("f"):
        t1, t2, t3 = st.tabs(["Perfil y contexto", "Situación económica", "Rendimiento académico"])
        with t1:
            c = st.columns(3)
            with c[0]:
                marital = sel("Estado civil", "Marital status", "ms", [1, 2, 3, 4, 5, 6],
                              lambda v: {1: "Soltero/a", 2: "Casado/a", 3: "Viudo/a", 4: "Divorciado/a", 5: "Unión de hecho", 6: "Separado/a legal"}[v])
                age = st.number_input("Edad al ingreso", 16, 100, int(D["Age at enrollment"]))
                gender = int(st.radio("Género (según registro)", [0, 1], format_func=lambda v: "Mujer" if v == 0 else "Hombre", horizontal=True))
                intl = yn("Estudiante internacional", "International", "intl")
            with c[1]:
                course = sel("Carrera (código 1–17 del conjunto de datos)", "Course", "co", list(range(1, 18)))
                evening = int(st.radio("Régimen", [1, 0], format_func=lambda v: "Diurno" if v else "Nocturno", horizontal=True))
                appmode = sel("Modo de postulación (código)", "Application mode", "am", info["categorias"]["Application mode"])
                apporder = st.number_input("Orden de preferencia (0 = primera opción)", 0, 9, int(D["Application order"]))
            with c[2]:
                prevq = sel("Calificación previa (código)", "Previous qualification", "pq", info["categorias"]["Previous qualification"])
                nat = sel("Nacionalidad (código)", "Nacionality", "na", info["categorias"]["Nacionality"])
                mq = sel("Estudios de la madre (código)", "Mother's qualification", "mq", info["categorias"]["Mother's qualification"])
                fq = sel("Estudios del padre (código)", "Father's qualification", "fq", info["categorias"]["Father's qualification"])
                mo = sel("Ocupación de la madre (código)", "Mother's occupation", "mo", info["categorias"]["Mother's occupation"])
                fo = sel("Ocupación del padre (código)", "Father's occupation", "fo", info["categorias"]["Father's occupation"])
        with t2:
            c = st.columns(3)
            with c[0]:
                debtor = yn("Deudor", "Debtor", "de"); tuition = yn("Cuotas al día", "Tuition fees up to date", "tu")
            with c[1]:
                scholar = yn("Becado", "Scholarship holder", "sc"); displaced = yn("Desplazado", "Displaced", "di")
            with c[2]:
                special = yn("Necesidades educativas especiales", "Educational special needs", "sn")
                unemp = st.number_input("Tasa de desempleo (%)", 0.0, 30.0, float(D["Unemployment rate"]))
                infl = st.number_input("Tasa de inflación (%)", -5.0, 15.0, float(D["Inflation rate"]))
                gdp = st.number_input("PIB (variación)", -15.0, 15.0, float(D["GDP"]))
        with t3:
            c = st.columns(2)
            vals = {}
            for col, sem, tag in [(c[0], "1.er semestre", "1"), (c[1], "2.º semestre", "2")]:
                with col:
                    st.subheader(sem)
                    p = f"Curricular units {'1st' if tag == '1' else '2nd'} sem"
                    vals[f"cu{tag}_credited"] = st.number_input("Unidades convalidadas", 0, 40, int(D[f"{p} (credited)"]), key=f"cr{tag}")
                    vals[f"cu{tag}_enrolled"] = st.number_input("Unidades inscritas", 0, 40, int(D[f"{p} (enrolled)"]), key=f"en{tag}")
                    vals[f"cu{tag}_evaluations"] = st.number_input("Evaluaciones rendidas", 0, 80, int(D[f"{p} (evaluations)"]), key=f"ev{tag}")
                    vals[f"cu{tag}_approved"] = st.number_input("Unidades aprobadas", 0, 40, int(D[f"{p} (approved)"]), key=f"ap{tag}")
                    vals[f"cu{tag}_grade"] = st.number_input("Nota promedio (0–20)", 0.0, 20.0, float(round(D[f"{p} (grade)"], 2)), key=f"gr{tag}")
                    vals[f"cu{tag}_without_eval"] = st.number_input("Unidades sin evaluaciones", 0, 40, int(D[f"{p} (without evaluations)"]), key=f"we{tag}")
        go = st.form_submit_button("Calcular riesgo", type="primary")
    if go:
        body = dict(marital_status=marital, application_mode=appmode, application_order=apporder, course=course,
                    daytime_evening=evening, previous_qualification=prevq, nationality=nat, mothers_qualification=mq,
                    fathers_qualification=fq, mothers_occupation=mo, fathers_occupation=fo, displaced=displaced,
                    special_needs=special, debtor=debtor, tuition_up_to_date=tuition, gender=gender, scholarship=scholar,
                    age_at_enrollment=age, international=intl, unemployment_rate=unemp, inflation_rate=infl, gdp=gdp, **vals)
        res = api("POST", "/predict", json=body, params={"explain": "true"})
        if res:
            lvl = res["nivel_atencion"]
            st.markdown(f"### Nivel de atención: <span style='color:{COLOR[lvl]}'>{lvl}</span>", unsafe_allow_html=True)
            a, b = st.columns([1, 2])
            a.metric("Riesgo de abandono", f"{res['riesgo_abandono']:.0%}")
            a.write(f"Clase más probable: **{res['clase']}**")
            a.caption(f"Latencia: {res['latencia_ms']} ms")
            b.bar_chart(pd.Series(res["probabilidades"]), color="#2E5C8A")
            st.subheader("¿Por qué? Variables que más influyen en esta predicción")
            ex = pd.DataFrame(res["explicacion"])
            ex["Efecto"] = ex["contribucion_abandono"].apply(lambda v: "↑ aumenta el riesgo" if v > 0 else "↓ reduce el riesgo")
            st.bar_chart(ex.set_index("variable")["contribucion_abandono"], horizontal=True, color="#C0392B")
            st.dataframe(ex.rename(columns={"variable": "Variable", "valor": "Valor", "contribucion_abandono": "Contribución (SHAP)"}),
                         hide_index=True, use_container_width=True)
            st.caption("Las contribuciones describen asociaciones aprendidas por el modelo, no causas. "
                       "Use la información para orientar una conversación de apoyo, no para decidir sanciones.")

elif page == "Análisis por lote (CSV)":
    st.header("Análisis por lote")
    st.write("Suba un CSV con las columnas del conjunto de datos original (34 variables, sin la columna *Target*). Máximo 2000 filas y 5 MB.")
    f = st.file_uploader("Archivo CSV", type="csv")
    if f and st.button("Procesar", type="primary"):
        res = api("POST", "/predict/batch", files={"file": (f.name, f.getvalue(), "text/csv")})
        if res:
            st.success(f"Procesadas {res['filas_procesadas']} de {res['filas_recibidas']} filas.")
            if res["filas_rechazadas"]:
                st.warning(f"Filas rechazadas por datos faltantes, fuera de rango o incoherentes: {res['filas_rechazadas']}")
            df = pd.DataFrame(res["resultados"])
            st.dataframe(df.sort_values("riesgo_abandono", ascending=False), hide_index=True, use_container_width=True)
            st.download_button("Descargar resultados (CSV)", df.to_csv(index=False).encode(), "resultados.csv", "text/csv")

elif page == "Monitoreo":
    st.header("Monitoreo del servicio y del modelo")
    s = api("GET", "/monitor/summary")
    if s:
        a, b, c = st.columns(3)
        a.metric("Predicciones registradas", s["total_predicciones"])
        lat = s["latencia_ms"]
        b.metric("Latencia media (ms)", "—" if lat["media"] is None else f"{lat['media']:.1f}")
        c.metric("Latencia p95 (ms)", "—" if lat["p95"] is None else f"{lat['p95']:.1f}")
        if s["por_clase"]:
            st.subheader("Clases predichas"); st.bar_chart(pd.Series(s["por_clase"]))
        st.subheader("Deriva de datos (PSI frente al conjunto de entrenamiento)")
        st.caption(f"PSI ≥ {s['umbrales_psi']['vigilar']} vigilar; ≥ {s['umbrales_psi']['alerta']} alerta. "
                   f"Se evalúa con al menos {s['umbrales_psi']['min_n']} registros. El sistema guarda solo conteos por intervalo, no datos personales.")
        d = pd.DataFrame(s["deriva"]); st.dataframe(d, hide_index=True, use_container_width=True)
        if (d["estado"] == "Alerta").any():
            st.error("Hay variables con deriva significativa: revise si la población cambió y considere reentrenar el modelo.")
        with st.expander("Últimas predicciones (sin datos personales)"):
            st.dataframe(pd.DataFrame(api("GET", "/monitor/log", params={"limit": 50})), hide_index=True, use_container_width=True)

else:
    st.header("Acerca del modelo")
    m = info["metricas"]["prueba"]
    a, b, c, d = st.columns(4)
    a.metric("F1 macro (prueba)", f"{m['macro_f1']:.3f}"); b.metric("Recall de Abandono", f"{m['recall_abandono']:.3f}")
    c.metric("AUC macro", f"{m['auc_macro']:.3f}"); d.metric("Exactitud", f"{m['accuracy']:.3f}")
    st.markdown("""
**Modelo:** Random Forest (300 árboles, pesos de clase balanceados) entrenado con 3 096 estudiantes.  
**Datos:** Realinho et al. (2022), 4 424 estudiantes de un instituto politécnico de Portugal.  
**Limitaciones:** una sola institución y época; la predicción requiere dos semestres de datos; el desempeño es moderado
(≈ 0,72 F1 macro), por lo que hay errores en ambos sentidos; las explicaciones muestran asociaciones, no causas.  
**Uso responsable:** orientar apoyo (tutoría, ayudas), con revisión humana. Nunca para sanciones ni exclusión.
""")
    st.write("Matriz de confusión (prueba; filas = real, columnas = predicho; Abandono, Matriculado, Graduado)")
    st.dataframe(pd.DataFrame(m["confusion_matrix"], index=["Abandono", "Matriculado", "Graduado"],
                              columns=["Abandono", "Matriculado", "Graduado"]), use_container_width=True)
