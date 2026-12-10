"""Configuración central del proyecto VíaSegura IA."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DATA_RAW = RAIZ / "data" / "raw"
DATA_PROCESSED = RAIZ / "data" / "processed"
DOCS_RAG = RAIZ / "data" / "docs"
MODELOS = RAIZ / "models"

ARCHIVO_LIMPIO = DATA_PROCESSED / "siniestros_limpios.csv"
ARCHIVO_MUESTRA_SINTETICA = DATA_PROCESSED / "muestra_sintetica.csv"
ARCHIVO_METRICAS = MODELOS / "metricas.json"

# Fuente oficial: Anuario de Siniestralidad Vial de Bogotá (Secretaría Distrital de Movilidad)
# Portal: https://datosabiertos.bogota.gov.co/dataset/anuario-siniestralidad
# Licencia: Creative Commons Attribution Share-Alike 4.0
CKAN_BASE = "https://datosabiertos.bogota.gov.co/api/3/action/datastore_search"
RECURSOS_CKAN = {
    2024: "35168f38-f3b3-4411-a0c5-545f3ec8869e",
    2023: "8199aa00-8c54-4b54-9a91-18993bc3ee55",
    2022: "cc8f4247-0841-4c7e-91f1-1a3ee4eff58d",
}

LOCALIDADES = [
    "USAQUEN", "CHAPINERO", "SANTA FE", "SAN CRISTOBAL", "USME", "TUNJUELITO",
    "BOSA", "KENNEDY", "FONTIBON", "ENGATIVA", "SUBA", "BARRIOS UNIDOS",
    "TEUSAQUILLO", "LOS MARTIRES", "ANTONIO NARIÑO", "PUENTE ARANDA",
    "LA CANDELARIA", "RAFAEL URIBE URIBE", "CIUDAD BOLIVAR", "SUMAPAZ",
]

CLASES = ["CHOQUE", "ATROPELLO", "VOLCAMIENTO", "CAIDA DE OCUPANTE", "AUTOLESION", "OTRO"]

DIAS = ["LUNES", "MARTES", "MIERCOLES", "JUEVES", "VIERNES", "SABADO", "DOMINGO"]

# Banderas de condición presentes en la base del Anuario
BANDERAS = [
    "con_bicicleta", "con_carga", "con_embriaguez", "con_huecos", "con_menores",
    "con_moto", "con_peaton", "con_persona_mayor", "con_velocidad", "con_transporte_publico",
]

# Variable objetivo
CLASES_GRAVEDAD = ["SOLO DAÑOS", "CON HERIDOS", "CON MUERTOS"]

SEMILLA = 42
