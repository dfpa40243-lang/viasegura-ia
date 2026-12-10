"""Imprime las métricas de models/metricas.json como tablas Markdown para pegar en el README.

Uso:  python scripts/reporte_metricas.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

m = json.loads(config.ARCHIVO_METRICAS.read_text(encoding="utf-8"))
if m["datos_sinteticos"]:
    print("> ℹ️ Métricas obtenidas sobre el dataset simulado del prototipo (misma estructura del Anuario oficial).\n")
print(f"Registros: {m['n_registros']:,} · prevalencia de siniestros con víctimas: {m['prevalencia_grave']:.1%}\n")
print("| Modelo | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |\n|---|---|---|---|---|---|---|")
for nombre, r in m["comparacion_modelos"].items():
    marca = " ✅" if nombre == m["modelo_seleccionado"] else ""
    print(f"| {nombre}{marca} | {r['roc_auc']} | {r['pr_auc']} | {r['accuracy']} | {r['precision']} | {r['recall']} | {r['f1']} |")
mu = m["metricas_umbral_optimo"]
print(f"\nUmbral óptimo (F1): **{m['umbral_optimo_f1']}** → precision {mu['precision']}, recall {mu['recall']}, F1 {mu['f1']}\n")
print("**Top variables (importancia por permutación):** " +
      ", ".join(f"{v['variable']} ({v['caida_auc']})" for v in m["importancia_variables"][:6]) + "\n")
print(f"**K-Means geográfico:** k óptimo = {m['clustering_geografico']['k_optimo']} (silhouette)\n")
print("| Dimensión de sesgo | Brecha TPR | Ratio TPR mín/máx |\n|---|---|---|")
for dim, s in m["sesgo"].items():
    print(f"| {dim} | {s['brecha_TPR']} | {s['ratio_TPR_min_max']} |")
