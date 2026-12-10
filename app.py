"""VíaSegura IA — Analítica predictiva y asistente inteligente para la seguridad vial en Bogotá.

Ejecutar:  streamlit run app.py
"""
from __future__ import annotations

import json
import os

import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st

from src import config
from src.agente import responder
from src.datos import cargar_datos
from src.herramientas import predecir_gravedad

st.set_page_config(page_title="VíaSegura IA · Bogotá", page_icon="🚦", layout="wide")


# ----------------------------------------------------------------------------- Recursos
@st.cache_resource(show_spinner="Preparando modelos (solo la primera vez)...")
def asegurar_artefactos() -> dict:
    """Si el repositorio no trae modelos entrenados, los entrena al arrancar."""
    from src.modelos import cargar_modelo, entrenar
    try:
        cargar_modelo()  # falla si no existe o si cambió la versión de scikit-learn
        json.loads(config.ARCHIVO_METRICAS.read_text(encoding="utf-8"))
    except Exception:
        df, sint = cargar_datos()
        entrenar(df, sint)
    from src.rag import construir_indice
    construir_indice()
    return json.loads(config.ARCHIVO_METRICAS.read_text(encoding="utf-8"))


@st.cache_data
def datos() -> tuple[pd.DataFrame, bool]:
    return cargar_datos()


def secreto(nombre: str) -> str | None:
    try:
        return st.secrets.get(nombre)
    except Exception:
        return os.getenv(nombre)


metricas = asegurar_artefactos()
df, es_sintetico = datos()

# ----------------------------------------------------------------------------- Barra lateral
with st.sidebar:
    st.title("🚦 VíaSegura IA")
    st.caption("Proyecto Integrador · Inteligencia Artificial 1")
    clave = secreto("GROQ_API_KEY") or st.text_input(
        "Groq API key (opcional)", type="password",
        help="Gratis en console.groq.com. Sin clave, el agente funciona en modo local.")
    modelo_llm = st.selectbox("Modelo LLM", ["llama-3.3-70b-versatile", "openai/gpt-oss-120b",
                                             "llama-3.1-8b-instant"],
                              help="Si un modelo deja de estar disponible en Groq, el agente pasa a modo local.")
    st.divider()
    st.markdown("**Fuente de datos:** Anuario de Siniestralidad Vial de Bogotá – Secretaría Distrital "
                "de Movilidad ([Datos Abiertos Bogotá](https://datosabiertos.bogota.gov.co/dataset/anuario-siniestralidad), CC BY-SA 4.0)")
    st.caption("⚠️ Es una herramienta de apoyo; no reemplaza a las autoridades. En emergencias llama al **123**.")

if es_sintetico:
    st.info("**Prototipo con datos simulados:** los 12.000 siniestros de esta versión son simulados con la misma estructura "
            "(columnas y categorías) del Anuario de Siniestralidad Vial de Bogotá. Las cifras de contexto (565 fallecidos en 2024) "
            "son oficiales. El pipeline ya está listo para los datos reales: `scripts/descargar_datos.py` + `scripts/entrenar.py`.",
            icon="ℹ️")

tab_inicio, tab_datos, tab_pred, tab_agente, tab_modelos = st.tabs(
    ["🏠 Inicio", "📊 Explorar datos", "🔮 Predictor de gravedad", "🤖 Asistente (Agente + RAG)", "🧠 Modelos, sesgo y ética"])

# ----------------------------------------------------------------------------- Inicio
with tab_inicio:
    st.header("Menos muertes en las vías de Bogotá, con datos")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("""
En 2024 murieron **565 personas** en siniestros viales en Bogotá. Cerca del **47 %** eran motociclistas
y el **37 %** peatones (Anuario de Siniestralidad Vial 2024, SDM). El **Plan Nacional de Seguridad Vial
2022-2031** se propone reducir a la mitad las muertes en las vías.

**VíaSegura IA** convierte los datos abiertos del Anuario en decisiones:

1. **Predice** la probabilidad de que un siniestro deje víctimas según su contexto (ML supervisado + red neuronal).
2. **Descubre** zonas críticas y tipologías de siniestro (ML no supervisado: K-Means).
3. **Responde** preguntas de ciudadanos y funcionarios con un **agente autónomo** que llama al modelo,
   consulta estadísticas y busca en las normas colombianas (**RAG**).
""")
    with c2:
        st.metric("Siniestros analizados", f"{len(df):,}")
        st.metric("% con heridos o muertos", f"{df['grave'].mean():.1%}")
        st.metric("Siniestros con muertos", f"{int(df['fatal'].sum()):,}")
        st.metric("Modelo seleccionado", metricas["modelo_seleccionado"],
                  f"ROC-AUC {metricas['comparacion_modelos'][metricas['modelo_seleccionado']]['roc_auc']}")
    st.info("**Usuarios objetivo:** Secretaría de Movilidad y alcaldías locales (priorizar intervenciones), "
            "conductores y motociclistas (conocer riesgo y normas) y la academia (analítica reproducible).")

# ----------------------------------------------------------------------------- Explorar datos
with tab_datos:
    f1, f2, f3 = st.columns(3)
    locs = f1.multiselect("Localidad", sorted(df["localidad"].unique()))
    clases = f2.multiselect("Clase de siniestro", sorted(df["clase"].unique()))
    solo_graves = f3.toggle("Solo siniestros con víctimas", value=False)
    d = df.copy()
    if locs:
        d = d[d["localidad"].isin(locs)]
    if clases:
        d = d[d["clase"].isin(clases)]
    if solo_graves:
        d = d[d["grave"] == 1]
    st.caption(f"{len(d):,} siniestros con los filtros actuales")

    g1, g2 = st.columns(2)
    por_hora = d.groupby(["hora", "gravedad"]).size().reset_index(name="siniestros")
    g1.plotly_chart(px.bar(por_hora, x="hora", y="siniestros", color="gravedad", title="Siniestros por hora del día",
                           color_discrete_map={"SOLO DAÑOS": "#9aa5b1", "CON HERIDOS": "#f0a202", "CON MUERTOS": "#c0392b"}),
                    width="stretch")
    por_loc = (d.groupby("localidad").agg(siniestros=("grave", "size"), pct_victimas=("grave", "mean"))
               .reset_index().sort_values("siniestros"))
    g2.plotly_chart(px.bar(por_loc, x="siniestros", y="localidad", orientation="h", color="pct_victimas",
                           color_continuous_scale="Reds", title="Siniestros por localidad (color = % con víctimas)"),
                    width="stretch")

    g3, g4 = st.columns(2)
    actores = pd.DataFrame({
        "actor": ["Moto", "Peatón", "Bicicleta", "Persona mayor", "Embriaguez", "Velocidad"],
        "pct_con_victimas": [d.loc[d[c], "grave"].mean() if d[c].any() else 0 for c in
                             ["con_moto", "con_peaton", "con_bicicleta", "con_persona_mayor", "con_embriaguez", "con_velocidad"]]})
    g3.plotly_chart(px.bar(actores, x="actor", y="pct_con_victimas", title="% de siniestros con víctimas según condición",
                           text_auto=".0%").update_yaxes(tickformat=".0%"), width="stretch")
    calor = d.pivot_table(index="dia_semana", columns="hora", values="grave", aggfunc="size", fill_value=0).reindex(config.DIAS)
    g4.plotly_chart(px.imshow(calor, aspect="auto", color_continuous_scale="OrRd", title="Mapa de calor día × hora"),
                    width="stretch")

    st.subheader("Mapa de siniestros y zonas críticas (K-Means)")
    geo = d.dropna(subset=["latitud", "longitud"])
    geo = geo.sample(min(len(geo), 15000), random_state=1)
    hs = pd.read_csv(config.MODELOS / "puntos_criticos.csv")
    capas = [
        pdk.Layer("HeatmapLayer", geo, get_position="[longitud, latitud]", get_weight="grave + 3*fatal",
                  radius_pixels=35, opacity=0.6),
        pdk.Layer("ScatterplotLayer", hs, get_position="[lon, lat]", get_radius="siniestros_con_victimas * 1.2",
                  get_fill_color=[192, 57, 43, 160], pickable=True),
    ]
    st.pydeck_chart(pdk.Deck(layers=capas, map_style=None,
                             initial_view_state=pdk.ViewState(latitude=4.65, longitude=-74.1, zoom=10.3, pitch=0),
                             tooltip={"text": "Zona crítica: {localidad_principal}\n{siniestros_con_victimas} siniestros con víctimas\n{fatales} fatales"}))
    st.dataframe(hs.rename(columns={"localidad_principal": "localidad"}).round(3), width="stretch", hide_index=True)

# ----------------------------------------------------------------------------- Predictor
with tab_pred:
    st.subheader("¿Qué tan grave sería un siniestro en este contexto?")
    with st.form("pred"):
        a, b, c = st.columns(3)
        loc = a.selectbox("Localidad", config.LOCALIDADES, index=config.LOCALIDADES.index("KENNEDY"))
        hora = b.slider("Hora", 0, 23, 22)
        dia = c.selectbox("Día", config.DIAS, index=5)
        clase = a.selectbox("Clase de siniestro", config.CLASES)
        cb = st.columns(6)
        flags = {k: cb[i].checkbox(lbl) for i, (k, lbl) in enumerate([
            ("con_moto", "🏍️ Moto"), ("con_peaton", "🚶 Peatón"), ("con_bicicleta", "🚲 Bicicleta"),
            ("con_embriaguez", "🍺 Embriaguez"), ("con_velocidad", "💨 Exceso velocidad"), ("con_persona_mayor", "👵 Persona mayor")])}
        enviar = st.form_submit_button("Calcular riesgo", type="primary")
    if enviar:
        r = predecir_gravedad(localidad=loc, hora=hora, dia_semana=dia, clase=clase, **flags)
        m1, m2 = st.columns([1, 2])
        m1.metric("Probabilidad de víctimas", f"{r['probabilidad_con_victimas']:.0%}", r["nivel_riesgo"])
        m1.caption(f"Modelo: {r['modelo']} · umbral de decisión {r['umbral_decision']:.2f}")
        if r["factores"]:
            fx = pd.DataFrame(r["factores"])
            m2.plotly_chart(px.bar(fx, x="aporte_puntos_porcentuales", y="factor", orientation="h",
                                   title="¿Cuánto bajaría el riesgo sin cada factor? (puntos porcentuales)"),
                            width="stretch")
        else:
            m2.info("Marca condiciones (moto, peatón, embriaguez...) para ver cuánto aporta cada una.")
        st.caption(r["advertencia"])

# ----------------------------------------------------------------------------- Agente
with tab_agente:
    st.subheader("Pregúntale a VíaSegura")
    st.caption("El agente decide qué herramienta usar: 🔮 modelo predictivo · 📊 estadísticas · 📍 zonas críticas · 📚 normas (RAG). "
               "Estás hablando con una IA y puede equivocarse.")
    ejemplos = ["¿Qué tan riesgoso es un choque en moto en Kennedy a las 11 pm un sábado con exceso de velocidad?",
                "¿Cuál es la velocidad máxima en zonas escolares y por qué?",
                "¿Qué sanción tiene manejar con grado cero de alcoholemia?",
                "¿Cuáles son los puntos críticos en Suba?",
                "¿Cuántos siniestros con peatón hay en Ciudad Bolívar?"]
    if "chat" not in st.session_state:
        st.session_state.chat = []
    cols = st.columns(len(ejemplos))
    elegido = None
    for col, ej in zip(cols, ejemplos):
        if col.button(ej[:38] + "…", help=ej, width="stretch"):
            elegido = ej
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    pregunta = st.chat_input("Escribe tu pregunta sobre seguridad vial en Bogotá") or elegido
    if pregunta:
        with st.chat_message("user"):
            st.markdown(pregunta)
        with st.chat_message("assistant"):
            with st.spinner("Pensando y llamando herramientas..."):
                hist = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
                r = responder(pregunta, hist, api_key=clave or None, modelo=modelo_llm)
            st.markdown(r["respuesta"])
            with st.expander(f"🔍 Razonamiento del agente · modo {r['modo']} · {len(r['traza'])} llamada(s) a herramientas"):
                for i, paso in enumerate(r["traza"], 1):
                    st.markdown(f"**{i}. `{paso['herramienta']}`** con argumentos `{json.dumps(paso['argumentos'], ensure_ascii=False)}`")
                    st.json(paso["resultado"], expanded=False)
        st.session_state.chat += [{"role": "user", "content": pregunta}, {"role": "assistant", "content": r["respuesta"]}]
    if st.session_state.chat and st.button("🗑️ Limpiar conversación"):
        st.session_state.chat = []
        st.rerun()

# ----------------------------------------------------------------------------- Modelos y sesgo
with tab_modelos:
    st.subheader("1. Aprendizaje supervisado: ¿el siniestro deja víctimas?")
    st.caption(f"{metricas['n_train']:,} registros de entrenamiento / {metricas['n_test']:,} de prueba (estratificado 80/20). "
               f"Prevalencia de la clase positiva: {metricas['prevalencia_grave']:.1%}.")
    comp = pd.DataFrame(metricas["comparacion_modelos"]).T
    st.dataframe(comp.style.highlight_max(axis=0, color="#d4edda"), width="stretch")
    mu = metricas["metricas_umbral_optimo"]
    st.markdown(f"Se selecciona **{metricas['modelo_seleccionado']}** por ROC-AUC. Con el umbral optimizado para F1 "
                f"(**{metricas['umbral_optimo_f1']}**): precisión {mu['precision']:.2f} · recall {mu['recall']:.2f} · "
                f"F1 {mu['f1']:.2f} · exactitud {mu['accuracy']:.2f}.")
    imp = pd.DataFrame(metricas["importancia_variables"])
    st.plotly_chart(px.bar(imp.sort_values("caida_auc"), x="caida_auc", y="variable", orientation="h",
                           title="Importancia por permutación (caída del ROC-AUC)"), width="stretch")

    st.subheader("2. Aprendizaje no supervisado")
    u1, u2 = st.columns(2)
    sil = pd.DataFrame(list(metricas["clustering_geografico"]["silhouette"].items()), columns=["k", "silhouette"])
    u1.plotly_chart(px.line(sil, x="k", y="silhouette", markers=True,
                            title=f"Selección de k (zonas críticas) → k = {metricas['clustering_geografico']['k_optimo']}"),
                    width="stretch")
    u2.markdown("**Tipologías de siniestro (K-Means sobre condiciones)**")
    u2.dataframe(pd.read_csv(config.MODELOS / "perfiles.csv"), hide_index=True, width="stretch")

    st.subheader("3. Análisis de sesgo y equidad")
    st.markdown("Se mide la **sensibilidad (TPR)** por subgrupo: si el modelo detecta peor los siniestros graves de un "
                "grupo, ese grupo quedaría subatendido en la priorización. Se reporta la brecha entre el máximo y el mínimo.")
    dim = st.selectbox("Dimensión", list(metricas["sesgo"]))
    s = metricas["sesgo"][dim]
    st.metric("Brecha de TPR (máx − mín)", s["brecha_TPR"], help="Ideal cercano a 0. Regla práctica: ratio mín/máx ≥ 0,8")
    st.dataframe(pd.DataFrame(s["tabla"]), hide_index=True, width="stretch")

    st.subheader("4. Marco ético y legal")
    st.markdown("""
- **Colombia (dic. 2026):** no hay ley de IA vigente. El **PL 025 de 2026 Cámara** (regulación de la IA con enfoque de riesgo)
  tiene ponencia positiva para primer debate. Aplican el **CONPES 4144 de 2025** (Política Nacional de IA), la
  **Guía Ética de IA para entidades públicas (DNP, 2025)** y la **Ley 1581 de 2012** de protección de datos.
- **Referencia internacional:** con el **Reglamento (UE) 2024/1689**, este sistema sería de **riesgo limitado**: apoya
  decisiones, no decide sobre personas. Su obligación principal es la transparencia (el chat informa que es una IA).
- **Datos:** abiertos, por siniestro y sin identificadores personales.
- **Mitigaciones:** pesos de clase balanceados, umbral explícito, métricas por subgrupo, supervisión humana y citas de fuentes.
- **Limitaciones:** subregistro de siniestros leves, cambios de esquema entre años y la localidad como posible proxy socioeconómico.
""")
