"""Pruebas de humo: pipeline, herramientas, agente (modo local) y app Streamlit."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agente import responder  # noqa: E402
from src.datos import limpiar, normalizar_gravedad  # noqa: E402
from src.herramientas import consultar_estadisticas, predecir_gravedad  # noqa: E402
from src.rag import buscar  # noqa: E402


def test_normalizar_gravedad():
    assert normalizar_gravedad("Con Muertos") == "CON MUERTOS"
    assert normalizar_gravedad("CON HERIDOS") == "CON HERIDOS"
    assert normalizar_gravedad("Solo Daños") == "SOLO DAÑOS"


def test_limpiar_esquema_2024():
    import pandas as pd
    crudo = pd.DataFrame({"Gravedad_Indicador_Tradicional": ["Con Heridos"], "Hora_Acc": ["23:15"],
                          "Fecha_Acc": ["06/04/2024"], "Localidad": ["08 - KENNEDY"], "Clase_Acc": ["Choque"],
                          "Con_Moto": ["S"], "Latitud": ["4,63"], "Longitud": ["-74,15"]})
    d = limpiar(crudo)
    assert d.loc[0, "localidad"] == "KENNEDY" and d.loc[0, "hora"] == 23 and bool(d.loc[0, "con_moto"])
    assert d.loc[0, "dia_semana"] == "SABADO" and d.loc[0, "grave"] == 1


def test_prediccion_monotona_en_riesgo():
    base = predecir_gravedad(localidad="KENNEDY", hora=14)
    riesgo = predecir_gravedad(localidad="KENNEDY", hora=23, con_moto=True, con_velocidad=True)
    assert 0 <= base["probabilidad_con_victimas"] <= 1
    assert riesgo["probabilidad_con_victimas"] > base["probabilidad_con_victimas"]


def test_estadisticas_y_rag():
    assert consultar_estadisticas(localidad="Suba")["total_siniestros"] > 0
    assert "1696" in buscar("multa por conducir borracho")[0]["documento"]


def test_agente_local():
    r = responder("¿Qué tan riesgoso es un choque en moto en Bosa a las 10 pm?", api_key="")
    assert r["traza"][0]["herramienta"] == "predecir_gravedad"


def test_app_streamlit():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=120).run()
    assert not at.exception, at.exception
    at.button[0].click().run()  # primer botón de ejemplo del chat
    assert not at.exception, at.exception
