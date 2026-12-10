"""Modelos de ML/DL del proyecto.

* Supervisado: predice si un siniestro deja víctimas (heridos o muertos) a partir de su contexto.
  Compara Regresión Logística, Gradient Boosting y una Red Neuronal (MLP).
* No supervisado: K-Means geográfico (puntos críticos) y K-Means de perfiles de siniestro.
* Sesgo: métricas por subgrupo (localidad, franja, actor vulnerable).
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config

CATEGORICAS = ["dia_semana", "localidad", "clase", "franja"]
BINARIAS = [*config.BANDERAS, "noche", "fin_de_semana"]
OBJETIVO = "grave"


def _ciclicas(X: pd.DataFrame) -> np.ndarray:
    h = X["hora"].astype(float).to_numpy()
    m = X["mes"].fillna(6).astype(float).to_numpy()
    return np.c_[np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                 np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)]


def _a_float(X):
    return np.asarray(X, dtype=float)


def preprocesador(escalar: bool) -> ColumnTransformer:
    binarias = Pipeline([("bool", FunctionTransformer(_a_float))])
    if escalar:
        binarias.steps.append(("std", StandardScaler()))
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAS),
        ("bin", binarias, BINARIAS),
        ("cic", FunctionTransformer(_ciclicas), ["hora", "mes"]),
    ], sparse_threshold=0)


def candidatos() -> dict[str, Pipeline]:
    return {
        "Regresión Logística": Pipeline([
            ("prep", preprocesador(escalar=True)),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))]),
        "Gradient Boosting": Pipeline([
            ("prep", preprocesador(escalar=False)),
            ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
                                                   class_weight="balanced", random_state=config.SEMILLA))]),
        "Red Neuronal (MLP)": Pipeline([
            ("prep", preprocesador(escalar=True)),
            ("clf", MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3,
                                  early_stopping=True, validation_fraction=0.15, max_iter=200,
                                  random_state=config.SEMILLA))]),
    }


def _metricas(y, p, umbral=0.5) -> dict:
    yhat = (p >= umbral).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4) if len(set(y)) > 1 else None,
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "accuracy": round(float(accuracy_score(y, yhat)), 4),
        "precision": round(float(precision_score(y, yhat, zero_division=0)), 4),
        "recall": round(float(recall_score(y, yhat, zero_division=0)), 4),
        "f1": round(float(f1_score(y, yhat, zero_division=0)), 4),
    }


def _mejor_umbral(y, p) -> float:
    umbrales = np.linspace(0.2, 0.8, 61)
    return float(umbrales[np.argmax([f1_score(y, (p >= u).astype(int), zero_division=0) for u in umbrales])])


def analisis_sesgo(df_test: pd.DataFrame, p: np.ndarray, umbral: float) -> dict:
    """Métricas por subgrupo. Se reporta la tasa de verdaderos positivos (sensibilidad):
    si el modelo detecta peor los siniestros graves de un grupo, ese grupo queda sub-atendido."""
    df = df_test.assign(p=p, yhat=(p >= umbral).astype(int))
    grupos = {
        "localidad": df["localidad"],
        "franja": df["franja"],
        "con_moto": df["con_moto"].map({True: "Con moto", False: "Sin moto"}),
        "con_peaton": df["con_peaton"].map({True: "Con peatón", False: "Sin peatón"}),
        "con_persona_mayor": df["con_persona_mayor"].map({True: "Con persona mayor", False: "Sin persona mayor"}),
    }
    salida = {}
    for nombre, g in grupos.items():
        filas = []
        for valor, sub in df.groupby(g):
            if len(sub) < 30:
                continue
            pos = sub[sub[OBJETIVO] == 1]
            neg = sub[sub[OBJETIVO] == 0]
            filas.append({
                "grupo": str(valor), "n": int(len(sub)),
                "tasa_real_grave": round(float(sub[OBJETIVO].mean()), 3),
                "tasa_predicha_grave": round(float(sub["yhat"].mean()), 3),
                "sensibilidad_TPR": round(float(pos["yhat"].mean()), 3) if len(pos) else None,
                "falsos_positivos_FPR": round(float(neg["yhat"].mean()), 3) if len(neg) else None,
            })
        tprs = [f["sensibilidad_TPR"] for f in filas if f["sensibilidad_TPR"] is not None]
        salida[nombre] = {
            "tabla": filas,
            "brecha_TPR": round(max(tprs) - min(tprs), 3) if tprs else None,
            "ratio_TPR_min_max": round(min(tprs) / max(tprs), 3) if tprs and max(tprs) > 0 else None,
        }
    return salida


def puntos_criticos(df: pd.DataFrame, k_rango=range(8, 21, 2)) -> tuple[KMeans, pd.DataFrame, dict]:
    """K-Means sobre coordenadas de siniestros con víctimas -> zonas críticas."""
    geo = df[(df[OBJETIVO] == 1)].dropna(subset=["latitud", "longitud"])
    X = geo[["latitud", "longitud"]].to_numpy()
    muestra = X[np.random.default_rng(config.SEMILLA).choice(len(X), size=min(5000, len(X)), replace=False)]
    sil = {}
    for k in k_rango:
        km = KMeans(n_clusters=k, n_init=5, random_state=config.SEMILLA).fit(muestra)
        sil[k] = float(silhouette_score(muestra, km.labels_))
    k_opt = max(sil, key=sil.get)
    km = KMeans(n_clusters=k_opt, n_init=10, random_state=config.SEMILLA).fit(X)
    geo = geo.assign(cluster=km.labels_)
    resumen = (geo.groupby("cluster")
               .agg(lat=("latitud", "mean"), lon=("longitud", "mean"), siniestros_con_victimas=(OBJETIVO, "size"),
                    fatales=("fatal", "sum"), localidad_principal=("localidad", lambda s: s.mode().iat[0]),
                    pct_moto=("con_moto", "mean"), pct_peaton=("con_peaton", "mean"), pct_noche=("noche", "mean"))
               .sort_values("siniestros_con_victimas", ascending=False).reset_index())
    return km, resumen, {"k_optimo": k_opt, "silhouette": {str(k): round(v, 4) for k, v in sil.items()}}


def perfiles(df: pd.DataFrame, k: int = 5) -> tuple[pd.DataFrame, dict]:
    """K-Means sobre variables de contexto -> tipologías de siniestro."""
    cols = [*config.BANDERAS, "noche", "fin_de_semana"]
    X = pd.concat([df[cols].astype(float),
                   pd.get_dummies(df["clase"], prefix="clase").astype(float)], axis=1)
    km = KMeans(n_clusters=k, n_init=10, random_state=config.SEMILLA).fit(X)
    d = df.assign(perfil=km.labels_)
    centro = pd.DataFrame(km.cluster_centers_, columns=X.columns)
    tabla = []
    for c in range(k):
        rasgos = (centro.loc[c] - X.mean()).sort_values(ascending=False).head(3)
        sub = d[d["perfil"] == c]
        tabla.append({"perfil": c, "n": int(len(sub)), "pct_grave": round(float(sub[OBJETIVO].mean()), 3),
                      "pct_fatal": round(float(sub["fatal"].mean()), 4),
                      "rasgos": ", ".join(f"{i} (+{v:.0%})" for i, v in rasgos.items() if v > 0.01)})
    return pd.DataFrame(tabla).sort_values("pct_grave", ascending=False), {"k": k}


def entrenar(df: pd.DataFrame, es_sintetico: bool) -> dict:
    df = df.dropna(subset=[OBJETIVO]).reset_index(drop=True)
    train, test = train_test_split(df, test_size=0.2, stratify=df[OBJETIVO], random_state=config.SEMILLA)
    X_cols = [*CATEGORICAS, *BINARIAS, "hora", "mes"]

    resultados, ajustados = {}, {}
    for nombre, pipe in candidatos().items():
        print(f"Entrenando {nombre}...")
        pipe.fit(train[X_cols], train[OBJETIVO])
        p = pipe.predict_proba(test[X_cols])[:, 1]
        resultados[nombre] = _metricas(test[OBJETIVO], p)
        ajustados[nombre] = (pipe, p)
    mejor = max(resultados, key=lambda n: resultados[n]["roc_auc"] or 0)
    modelo, p_mejor = ajustados[mejor]
    umbral = _mejor_umbral(test[OBJETIVO], p_mejor)

    # Importancia de variables por permutación (simple, sobre una muestra del test)
    from sklearn.inspection import permutation_importance
    mt = test.sample(min(3000, len(test)), random_state=config.SEMILLA)
    imp = permutation_importance(modelo, mt[X_cols], mt[OBJETIVO], scoring="roc_auc",
                                 n_repeats=5, random_state=config.SEMILLA)
    importancias = sorted(zip(X_cols, imp.importances_mean), key=lambda t: -t[1])[:12]

    km, hotspots, meta_geo = puntos_criticos(df)
    tabla_perfiles, meta_perf = perfiles(df)

    config.MODELOS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"modelo": modelo, "columnas": X_cols, "umbral": umbral, "nombre": mejor},
                config.MODELOS / "modelo_gravedad.joblib", compress=3)
    hotspots.to_csv(config.MODELOS / "puntos_criticos.csv", index=False)
    tabla_perfiles.to_csv(config.MODELOS / "perfiles.csv", index=False)

    metricas = {
        "datos_sinteticos": es_sintetico,
        "n_registros": int(len(df)), "n_train": int(len(train)), "n_test": int(len(test)),
        "prevalencia_grave": round(float(df[OBJETIVO].mean()), 4),
        "comparacion_modelos": resultados,
        "modelo_seleccionado": mejor,
        "umbral_optimo_f1": round(umbral, 3),
        "metricas_umbral_optimo": _metricas(test[OBJETIVO], p_mejor, umbral),
        "importancia_variables": [{"variable": v, "caida_auc": round(float(s), 4)} for v, s in importancias],
        "clustering_geografico": meta_geo,
        "clustering_perfiles": meta_perf,
        "sesgo": analisis_sesgo(test, p_mejor, umbral),
    }
    config.ARCHIVO_METRICAS.write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    return metricas


def cargar_modelo() -> dict:
    return joblib.load(config.MODELOS / "modelo_gravedad.joblib")


def predecir(paquete: dict, escenario: dict) -> float:
    """Probabilidad de que un siniestro con este contexto deje víctimas."""
    fila = {c: escenario.get(c) for c in paquete["columnas"]}
    for b in BINARIAS:
        fila[b] = bool(fila.get(b) or False)
    hora = int(fila.get("hora") or 12)
    fila["hora"] = hora
    fila["mes"] = fila.get("mes") or 6
    fila["noche"] = (hora >= 19) or (hora <= 5)
    fila["fin_de_semana"] = fila.get("dia_semana") in ("SABADO", "DOMINGO")
    fila["franja"] = "MADRUGADA" if hora <= 5 else "MAÑANA" if hora <= 11 else "TARDE" if hora <= 18 else "NOCHE"
    fila["localidad"] = fila.get("localidad") or "KENNEDY"
    fila["clase"] = fila.get("clase") or "CHOQUE"
    fila["dia_semana"] = fila.get("dia_semana") or "VIERNES"
    return float(paquete["modelo"].predict_proba(pd.DataFrame([fila]))[0, 1])
