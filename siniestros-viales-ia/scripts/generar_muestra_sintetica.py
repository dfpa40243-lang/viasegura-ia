"""Genera el dataset SIMULADO del prototipo, con el mismo esquema del Anuario 2024.

Las relaciones entre variables (moto, peatón, velocidad, alcohol, noche -> mayor gravedad) siguen
la evidencia de seguridad vial, pero las cifras NO son las oficiales de Bogotá. La app lo indica
con un aviso. Para usar datos reales: scripts/descargar_datos.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.datos import limpiar  # noqa: E402

# Centroides aproximados de las localidades (lat, lon)
CENTROIDES = {
    "USAQUEN": (4.72, -74.03), "CHAPINERO": (4.65, -74.06), "SANTA FE": (4.60, -74.07),
    "SAN CRISTOBAL": (4.56, -74.08), "USME": (4.48, -74.12), "TUNJUELITO": (4.57, -74.13),
    "BOSA": (4.62, -74.19), "KENNEDY": (4.63, -74.15), "FONTIBON": (4.67, -74.14),
    "ENGATIVA": (4.70, -74.11), "SUBA": (4.74, -74.08), "BARRIOS UNIDOS": (4.67, -74.07),
    "TEUSAQUILLO": (4.64, -74.08), "LOS MARTIRES": (4.60, -74.09), "ANTONIO NARIÑO": (4.59, -74.10),
    "PUENTE ARANDA": (4.62, -74.11), "LA CANDELARIA": (4.597, -74.072), "RAFAEL URIBE URIBE": (4.57, -74.11),
    "CIUDAD BOLIVAR": (4.53, -74.15), "SUMAPAZ": (4.10, -74.30),
}
PESOS_LOC = np.array([7, 5, 3, 3, 3, 3, 6, 11, 6, 9, 10, 4, 4, 3, 2, 5, 1, 4, 5, 0.2])


def generar(n: int = 12_000, semilla: int = config.SEMILLA) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    loc = rng.choice(list(CENTROIDES), size=n, p=PESOS_LOC / PESOS_LOC.sum())
    fechas = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 366, n), unit="D")
    w_hora = np.array([1.5] * 5 + [3, 5, 6, 5, 4, 4, 4.5, 4.5, 4.5, 4.5, 5, 6, 6.5, 5.5, 4, 3, 2.5, 2, 1.8])
    horas = rng.choice(24, size=n, p=w_hora / w_hora.sum())
    clase = rng.choice(config.CLASES, size=n, p=[0.72, 0.13, 0.03, 0.06, 0.04, 0.02])
    noche = (horas >= 19) | (horas <= 5)
    finde = fechas.dayofweek >= 5

    moto = rng.random(n) < 0.42
    peaton = (clase == "ATROPELLO") | (rng.random(n) < 0.02)
    bici = rng.random(n) < 0.06
    embriaguez = rng.random(n) < (0.015 + 0.05 * noche + 0.03 * finde)
    velocidad = rng.random(n) < (0.03 + 0.04 * noche)
    mayor = peaton & (rng.random(n) < 0.25)

    # Modelo latente de severidad (supuestos plausibles, NO calibrados con datos reales)
    z = (-0.9 + 1.1 * moto + 1.8 * peaton + 0.9 * bici + 1.0 * embriaguez + 1.2 * velocidad
         + 0.4 * noche + 0.6 * mayor + 0.8 * (clase == "VOLCAMIENTO") + 0.9 * (clase == "CAIDA DE OCUPANTE")
         + rng.normal(0, 1, n))
    p_grave = 1 / (1 + np.exp(-z))
    grave = rng.random(n) < p_grave
    p_fatal = 1 / (1 + np.exp(-(z - 4.2)))
    fatal = grave & (rng.random(n) < p_fatal * 0.6)
    gravedad = np.where(fatal, "CON MUERTOS", np.where(grave, "CON HERIDOS", "SOLO DAÑOS"))

    lat = np.array([CENTROIDES[l][0] for l in loc]) + rng.normal(0, 0.012, n)
    lon = np.array([CENTROIDES[l][1] for l in loc]) + rng.normal(0, 0.012, n)
    dias = np.array(config.DIAS)[fechas.dayofweek]
    sn = lambda a: np.where(a, "S", "N")  # noqa: E731

    crudo = pd.DataFrame({
        "Codigo_Accidente": [f"SINT-{i:06d}" for i in range(n)],
        "Fecha_Acc": fechas.strftime("%d/%m/%Y"),
        "Dia_Semana_Acc": dias,
        "Hora_Acc": [f"{h:02d}:{m:02d}" for h, m in zip(horas, rng.integers(0, 60, n))],
        "Localidad": loc, "Clase_Acc": clase, "Gravedad_Indicador_Tradicional": gravedad,
        "Latitud": lat.round(6), "Longitud": lon.round(6),
        "Con_Bicicleta": sn(bici), "Con_Carga": sn(rng.random(n) < 0.08), "Con_Embriaguez": sn(embriaguez),
        "Con_Huecos": sn(rng.random(n) < 0.02), "Con_Menores": sn(rng.random(n) < 0.03),
        "Con_Moto": sn(moto), "Con_Peaton": sn(peaton), "Con_Persona_Mayor": sn(mayor),
        "Con_Velocidad": sn(velocidad), "Con_Sitp": sn(rng.random(n) < 0.07),
    })
    return crudo


if __name__ == "__main__":
    datos = limpiar(generar())
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    datos.to_csv(config.ARCHIVO_MUESTRA_SINTETICA, index=False)
    print(f"Muestra SINTÉTICA ({len(datos):,} filas) -> {config.ARCHIVO_MUESTRA_SINTETICA}")
    print(datos["gravedad"].value_counts().to_string())
