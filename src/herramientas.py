"""Herramientas que el agente puede ejecutar (function calling).

Cada herramienta es una función Python pura que devuelve un dict serializable a JSON. El
esquema JSON de cada una (formato OpenAI/Groq) está en ESQUEMAS.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import config, rag
from .datos import cargar_datos, normalizar_localidad
from .modelos import cargar_modelo, predecir

ACTORES = {"moto": "con_moto", "peaton": "con_peaton", "bicicleta": "con_bicicleta",
           "persona_mayor": "con_persona_mayor", "embriaguez": "con_embriaguez", "velocidad": "con_velocidad"}


@lru_cache(maxsize=1)
def _datos() -> tuple[pd.DataFrame, bool]:
    return cargar_datos()


@lru_cache(maxsize=1)
def _modelo() -> dict:
    return cargar_modelo()


def _nivel(p: float, umbral: float) -> str:
    if p >= max(umbral + 0.2, 0.75):
        return "MUY ALTO"
    if p >= umbral:
        return "ALTO"
    if p >= umbral - 0.15:
        return "MEDIO"
    return "BAJO"


# ---------------------------------------------------------------------------------------------
def predecir_gravedad(localidad: str = "KENNEDY", hora: int = 18, dia_semana: str = "VIERNES",
                      clase: str = "CHOQUE", con_moto: bool = False, con_peaton: bool = False,
                      con_bicicleta: bool = False, con_embriaguez: bool = False,
                      con_velocidad: bool = False, con_persona_mayor: bool = False) -> dict:
    """Probabilidad de que un siniestro con este contexto deje heridos o muertos."""
    paquete = _modelo()
    esc = dict(localidad=normalizar_localidad(localidad), hora=int(hora) % 24,
               dia_semana=str(dia_semana).upper().replace("É", "E").replace("Á", "A"), clase=str(clase).upper(),
               con_moto=con_moto, con_peaton=con_peaton, con_bicicleta=con_bicicleta,
               con_embriaguez=con_embriaguez, con_velocidad=con_velocidad, con_persona_mayor=con_persona_mayor)
    if esc["localidad"] == "SIN DATO":
        esc["localidad"] = "KENNEDY"
    p = predecir(paquete, esc)
    # Explicación contrafactual: cuánto baja el riesgo si se elimina cada factor presente
    factores = []
    for flag in ("con_moto", "con_peaton", "con_bicicleta", "con_embriaguez", "con_velocidad", "con_persona_mayor"):
        if esc[flag]:
            p_sin = predecir(paquete, {**esc, flag: False})
            factores.append({"factor": flag, "aporte_puntos_porcentuales": round((p - p_sin) * 100, 1)})
    p_dia = predecir(paquete, {**esc, "hora": 12})
    if esc["hora"] >= 19 or esc["hora"] <= 5:
        factores.append({"factor": "horario nocturno (vs. mediodía)", "aporte_puntos_porcentuales": round((p - p_dia) * 100, 1)})
    return {"probabilidad_con_victimas": round(p, 3), "nivel_riesgo": _nivel(p, paquete["umbral"]),
            "umbral_decision": paquete["umbral"], "modelo": paquete["nombre"], "escenario": esc,
            "factores": sorted(factores, key=lambda f: -f["aporte_puntos_porcentuales"]),
            "advertencia": "Estimación estadística sobre siniestros reportados; no es una predicción individual."}


def consultar_estadisticas(localidad: str | None = None, actor: str | None = None,
                           franja: str | None = None) -> dict:
    """Estadísticas descriptivas del dataset, filtrables por localidad, actor vial y franja horaria."""
    df, sint = _datos()
    filtro = pd.Series(True, index=df.index)
    aplicados = {}
    if localidad:
        loc = normalizar_localidad(localidad)
        filtro &= df["localidad"] == loc
        aplicados["localidad"] = loc
    if actor and actor.lower() in ACTORES:
        filtro &= df[ACTORES[actor.lower()]].astype(bool)
        aplicados["actor"] = actor.lower()
    if franja:
        filtro &= df["franja"] == franja.upper()
        aplicados["franja"] = franja.upper()
    sub = df[filtro]
    if sub.empty:
        return {"error": "No hay registros con esos filtros.", "filtros": aplicados}
    return {
        "filtros": aplicados, "datos_sinteticos": sint,
        "total_siniestros": int(len(sub)),
        "pct_con_victimas": round(float(sub["grave"].mean()) * 100, 1),
        "pct_con_victimas_ciudad": round(float(df["grave"].mean()) * 100, 1),
        "siniestros_con_muertos": int(sub["fatal"].sum()),
        "horas_mas_frecuentes": sub["hora"].value_counts().head(3).index.tolist(),
        "dias_mas_frecuentes": sub["dia_semana"].value_counts().head(3).index.tolist(),
        "clase_mas_frecuente": sub["clase"].value_counts().head(3).to_dict(),
        "pct_con_moto": round(float(sub["con_moto"].mean()) * 100, 1),
        "pct_con_peaton": round(float(sub["con_peaton"].mean()) * 100, 1),
        "localidades_con_mas_fatales": (sub.groupby("localidad")["fatal"].sum().sort_values(ascending=False)
                                        .head(3).to_dict() if not localidad else None),
    }


def puntos_criticos(localidad: str | None = None, top: int = 5) -> dict:
    """Zonas críticas halladas con K-Means sobre siniestros con víctimas."""
    hs = pd.read_csv(config.MODELOS / "puntos_criticos.csv")
    if localidad:
        hs = hs[hs["localidad_principal"] == normalizar_localidad(localidad)]
    hs = hs.head(int(top))
    return {"zonas": [{"lat": round(r.lat, 5), "lon": round(r.lon, 5), "localidad": r.localidad_principal,
                       "siniestros_con_victimas": int(r.siniestros_con_victimas), "fatales": int(r.fatales),
                       "pct_moto": round(r.pct_moto * 100), "pct_peaton": round(r.pct_peaton * 100),
                       "pct_noche": round(r.pct_noche * 100)} for r in hs.itertuples()]}


def buscar_normativa(consulta: str) -> dict:
    """Recupera fragmentos de normas y guías (RAG)."""
    res = rag.buscar(consulta, k=4)
    return {"fragmentos": res} if res else {"fragmentos": [], "nota": "No se encontró información relevante."}


FUNCIONES = {f.__name__: f for f in (predecir_gravedad, consultar_estadisticas, puntos_criticos, buscar_normativa)}

_LOC_ENUM = config.LOCALIDADES
ESQUEMAS = [
    {"type": "function", "function": {
        "name": "predecir_gravedad",
        "description": "Usa el modelo de Machine Learning para estimar la probabilidad de que un siniestro vial "
                       "en Bogotá con cierto contexto deje heridos o muertos. Úsala para preguntas de riesgo de un escenario.",
        "parameters": {"type": "object", "properties": {
            "localidad": {"type": "string", "enum": _LOC_ENUM},
            "hora": {"type": "integer", "minimum": 0, "maximum": 23, "description": "Hora del día 0-23"},
            "dia_semana": {"type": "string", "enum": config.DIAS},
            "clase": {"type": "string", "enum": config.CLASES},
            "con_moto": {"type": "boolean"}, "con_peaton": {"type": "boolean"},
            "con_bicicleta": {"type": "boolean"}, "con_embriaguez": {"type": "boolean"},
            "con_velocidad": {"type": "boolean", "description": "Exceso de velocidad involucrado"},
            "con_persona_mayor": {"type": "boolean"}}, "required": ["localidad", "hora"]}}},
    {"type": "function", "function": {
        "name": "consultar_estadisticas",
        "description": "Estadísticas reales del Anuario de Siniestralidad de Bogotá: totales, % con víctimas, horas y días críticos. "
                       "Filtros opcionales por localidad, actor vial y franja horaria.",
        "parameters": {"type": "object", "properties": {
            "localidad": {"type": "string", "enum": _LOC_ENUM},
            "actor": {"type": "string", "enum": list(ACTORES)},
            "franja": {"type": "string", "enum": ["MADRUGADA", "MAÑANA", "TARDE", "NOCHE"]}}}}},
    {"type": "function", "function": {
        "name": "puntos_criticos",
        "description": "Devuelve las zonas críticas (clusters K-Means de siniestros con víctimas) con coordenadas.",
        "parameters": {"type": "object", "properties": {
            "localidad": {"type": "string", "enum": _LOC_ENUM},
            "top": {"type": "integer", "minimum": 1, "maximum": 15}}}}},
    {"type": "function", "function": {
        "name": "buscar_normativa",
        "description": "Busca en la base documental (RAG): Ley 2251/2022 (velocidad), Ley 1696/2013 (alcohol), "
                       "Plan Nacional de Seguridad Vial, contexto de Bogotá, recomendaciones por actor vial y marco ético/legal de IA.",
        "parameters": {"type": "object", "properties": {"consulta": {"type": "string"}}, "required": ["consulta"]}}},
]
