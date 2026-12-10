"""Entrena todos los modelos y guarda artefactos en models/.

Uso:  python scripts/entrenar.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.datos import cargar_datos  # noqa: E402
from src.modelos import entrenar  # noqa: E402
from src.rag import construir_indice  # noqa: E402

if __name__ == "__main__":
    df, sintetico = cargar_datos()
    if sintetico:
        print("⚠️  Entrenando con MUESTRA SINTÉTICA (solo pruebas). Descarga los datos reales primero.")
    m = entrenar(df, sintetico)
    print(json.dumps({k: m[k] for k in ("modelo_seleccionado", "comparacion_modelos", "umbral_optimo_f1")},
                     ensure_ascii=False, indent=2))
    n = construir_indice()
    print(f"Índice RAG construido con {n} fragmentos.")
