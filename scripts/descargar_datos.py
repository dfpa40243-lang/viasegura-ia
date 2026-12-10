"""Descarga y depura la base oficial del Anuario de Siniestralidad Vial de Bogotá.

Uso:
    # Opción A: descarga automática por la API CKAN del portal de Datos Abiertos Bogotá
    python scripts/descargar_datos.py --anios 2024 2023

    # Opción B: si la API falla, descarga el .xlsx manualmente desde
    # https://datosabiertos.bogota.gov.co/dataset/anuario-siniestralidad
    # y pásalo aquí (se lee la hoja de siniestros):
    python scripts/descargar_datos.py --xlsx data/raw/base_anuario_2024.xlsx
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402
from src.datos import limpiar  # noqa: E402

PAGINA = 10_000


def descargar_ckan(resource_id: str) -> pd.DataFrame:
    filas, offset, total = [], 0, None
    while total is None or offset < total:
        r = requests.get(config.CKAN_BASE,
                         params={"resource_id": resource_id, "limit": PAGINA, "offset": offset},
                         timeout=120)
        r.raise_for_status()
        res = r.json()["result"]
        total = res["total"]
        filas.extend(res["records"])
        offset += PAGINA
        print(f"  {min(offset, total):>7}/{total} registros")
        time.sleep(0.3)
    return pd.DataFrame(filas).drop(columns=["_id"], errors="ignore")


def leer_xlsx(ruta: Path) -> pd.DataFrame:
    hojas = pd.read_excel(ruta, sheet_name=None, dtype=str)
    # La hoja de siniestros es la que trae la columna de gravedad y no es de vehículos/actores
    for nombre, df in hojas.items():
        cols = " ".join(df.columns).lower()
        if "gravedad" in cols and "vehic" not in nombre.lower() and "actor" not in nombre.lower():
            print(f"  Usando hoja '{nombre}' ({len(df)} filas)")
            return df
    nombre = next(iter(hojas))
    print(f"  No se identificó la hoja de siniestros; usando '{nombre}'")
    return hojas[nombre]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--anios", nargs="+", type=int, default=[2024])
    p.add_argument("--xlsx", nargs="+", type=Path, help="Archivos .xlsx descargados manualmente")
    args = p.parse_args()

    marcos = []
    if args.xlsx:
        for ruta in args.xlsx:
            print(f"Leyendo {ruta}")
            marcos.append(limpiar(leer_xlsx(ruta)))
    else:
        for anio in args.anios:
            rid = config.RECURSOS_CKAN.get(anio)
            if not rid:
                print(f"Año {anio} sin resource_id configurado en src/config.py; se omite.")
                continue
            print(f"Descargando Anuario {anio} (resource {rid})")
            crudo = descargar_ckan(rid)
            config.DATA_RAW.mkdir(parents=True, exist_ok=True)
            crudo.to_csv(config.DATA_RAW / f"anuario_{anio}_crudo.csv", index=False)
            marcos.append(limpiar(crudo))

    if not marcos:
        sys.exit("No se obtuvo ningún dato.")
    datos = pd.concat(marcos, ignore_index=True)
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    datos.to_csv(config.ARCHIVO_LIMPIO, index=False)
    print(f"\nOK: {len(datos):,} siniestros depurados -> {config.ARCHIVO_LIMPIO}")
    print(datos["gravedad"].value_counts().to_string())


if __name__ == "__main__":
    main()
