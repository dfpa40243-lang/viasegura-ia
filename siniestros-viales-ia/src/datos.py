"""Carga, normalización y limpieza de la base del Anuario de Siniestralidad de Bogotá.

La Secretaría Distrital de Movilidad ha cambiado los nombres de las columnas entre años
(p. ej. 2019 usa ``GravedadNombre`` y 2024 ``Gravedad_Indicador_Tradicional``).
Este módulo unifica todos los esquemas en uno solo.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

from . import config

# --- Sinónimos de columnas en los distintos años del Anuario --------------------------------
SINONIMOS = {
    "codigo": ["codigo_accidente", "codigo", "idformulario", "id", "formulario"],
    "fecha": ["fecha_acc", "fecha", "fechaocurrencia"],
    "hora": ["hora_acc", "horaocurrencia", "hora_procesada", "hora"],
    "dia_semana": ["dia_semana_acc", "dia", "dia_semana"],
    "localidad": ["localidad"],
    "clase": ["clase_acc", "clasenombre", "clase"],
    "gravedad": ["gravedad_indicador_tradicional", "gravedadnombre", "gravedad"],
    "latitud": ["latitud"],
    "longitud": ["longitud"],
    "con_bicicleta": ["con_bicicleta"],
    "con_carga": ["con_carga"],
    "con_embriaguez": ["con_embriaguez"],
    "con_huecos": ["con_huecos"],
    "con_menores": ["con_menores"],
    "con_moto": ["con_moto"],
    "con_peaton": ["con_peaton"],
    "con_persona_mayor": ["con_persona_mayor"],
    "con_velocidad": ["con_velocidad"],
    "con_transporte_publico": ["con_sitp", "con_tpp", "con_troncal", "con_rutas", "con_tpi"],
}

VERDADEROS = {"1", "S", "SI", "TRUE", "X", "Y", "YES", "1.0"}


def _sin_tildes(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in texto if not unicodedata.combining(c))


def _clave(col: str) -> str:
    return re.sub(r"[^a-z0-9_]", "", _sin_tildes(col).strip().lower().replace(" ", "_"))


def _a_bool(serie: pd.Series) -> pd.Series:
    return serie.astype(str).str.strip().str.upper().map(lambda v: _sin_tildes(v) in VERDADEROS)


def normalizar_gravedad(valor) -> str | float:
    v = _sin_tildes(str(valor)).upper()
    if any(k in v for k in ("MUERT", "FALLEC", "MORTAL")) or v.strip() == "1":
        return "CON MUERTOS"
    if any(k in v for k in ("HERID", "LESION")) or v.strip() == "2":
        return "CON HERIDOS"
    if "DAN" in v or v.strip() == "3":
        return "SOLO DAÑOS"
    return np.nan


def normalizar_clase(valor) -> str:
    v = _sin_tildes(str(valor)).upper()
    for clase in ("CHOQUE", "ATROPELLO", "VOLCAMIENTO", "AUTOLESION", "INCENDIO"):
        if clase in v:
            return clase if clase != "INCENDIO" else "OTRO"
    if "CAIDA" in v:
        return "CAIDA DE OCUPANTE"
    return "OTRO"


def normalizar_localidad(valor) -> str:
    v = re.sub(r"^\d+\s*[-.]?\s*", "", _sin_tildes(str(valor)).upper().strip())
    for loc in config.LOCALIDADES:
        if _sin_tildes(loc) == v or _sin_tildes(loc) in v:
            return loc
    return "SIN DATO"


def _hora_a_entero(valor) -> float:
    if pd.isna(valor):
        return np.nan
    s = str(valor).strip()
    m = re.match(r"^(\d{1,2})(?::\d{2})?", s)
    if m:
        h = int(m.group(1))
        if "PM" in s.upper() and h < 12:
            h += 12
        if "AM" in s.upper() and h == 12:
            h = 0
        return h if 0 <= h <= 23 else np.nan
    try:  # Fracción de día (formato Excel)
        f = float(s)
        return int(f * 24) % 24 if f < 1 else (int(f) if f < 24 else np.nan)
    except ValueError:
        return np.nan


def unificar_esquema(df: pd.DataFrame) -> pd.DataFrame:
    """Lleva cualquier año del Anuario al esquema estándar del proyecto."""
    claves = {_clave(c): c for c in df.columns}
    salida = pd.DataFrame(index=df.index)
    for destino, opciones in SINONIMOS.items():
        presentes = [claves[o] for o in opciones if o in claves]
        if not presentes:
            continue
        if destino.startswith("con_"):
            salida[destino] = np.logical_or.reduce([_a_bool(df[c]) for c in presentes])
        else:
            salida[destino] = df[presentes[0]]
    return salida


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza valores, deriva variables y descarta registros inválidos."""
    df = unificar_esquema(df) if "gravedad" not in df.columns else df.copy()

    df["gravedad"] = df["gravedad"].map(normalizar_gravedad)
    df = df.dropna(subset=["gravedad"])

    df["clase"] = df.get("clase", "OTRO")
    df["clase"] = df["clase"].map(normalizar_clase)
    df["localidad"] = df.get("localidad", "SIN DATO")
    df["localidad"] = df["localidad"].map(normalizar_localidad)

    fecha = pd.to_datetime(df.get("fecha"), errors="coerce", dayfirst=True)
    df["mes"] = fecha.dt.month
    df["anio"] = fecha.dt.year
    if "dia_semana" in df.columns:
        df["dia_semana"] = df["dia_semana"].map(lambda v: _sin_tildes(str(v)).upper().strip())
        df.loc[~df["dia_semana"].isin(config.DIAS), "dia_semana"] = np.nan
    else:
        df["dia_semana"] = np.nan
    dias_desde_fecha = fecha.dt.dayofweek.map(lambda i: config.DIAS[int(i)] if pd.notna(i) else np.nan)
    df["dia_semana"] = df["dia_semana"].fillna(dias_desde_fecha)

    df["hora"] = df.get("hora", np.nan)
    df["hora"] = df["hora"].map(_hora_a_entero)

    for c in ("latitud", "longitud"):
        df[c] = pd.to_numeric(df.get(c).astype(str).str.replace(",", "."), errors="coerce") if c in df else np.nan
    # Caja aproximada de Bogotá urbana + Sumapaz; fuera de ella se considera geocodificación errónea
    fuera = ~df["latitud"].between(3.7, 4.85) | ~df["longitud"].between(-74.5, -73.95)
    df.loc[fuera, ["latitud", "longitud"]] = np.nan

    for b in config.BANDERAS:
        df[b] = df[b].astype(bool) if b in df.columns else False

    df = df.dropna(subset=["hora", "dia_semana"])
    df["hora"] = df["hora"].astype(int)
    df["fin_de_semana"] = df["dia_semana"].isin(["SABADO", "DOMINGO"])
    df["noche"] = (df["hora"] >= 19) | (df["hora"] <= 5)
    df["franja"] = pd.cut(df["hora"], bins=[-1, 5, 11, 18, 23],
                          labels=["MADRUGADA", "MAÑANA", "TARDE", "NOCHE"]).astype(str)
    df["grave"] = df["gravedad"].isin(["CON HERIDOS", "CON MUERTOS"]).astype(int)
    df["fatal"] = (df["gravedad"] == "CON MUERTOS").astype(int)

    columnas = ["codigo", "anio", "mes", "dia_semana", "hora", "franja", "fin_de_semana", "noche",
                "localidad", "clase", "latitud", "longitud", *config.BANDERAS,
                "gravedad", "grave", "fatal"]
    for c in columnas:
        if c not in df.columns:
            df[c] = np.nan
    return df[columnas].drop_duplicates().reset_index(drop=True)


def cargar_datos() -> tuple[pd.DataFrame, bool]:
    """Devuelve (datos, es_sintetico). Prioriza los datos reales depurados."""
    if config.ARCHIVO_LIMPIO.exists():
        return pd.read_csv(config.ARCHIVO_LIMPIO), False
    if config.ARCHIVO_MUESTRA_SINTETICA.exists():
        return pd.read_csv(config.ARCHIVO_MUESTRA_SINTETICA), True
    raise FileNotFoundError(
        "No hay datos. Ejecuta `python scripts/descargar_datos.py` (datos reales) o "
        "`python scripts/generar_muestra_sintetica.py` (solo para pruebas)."
    )
