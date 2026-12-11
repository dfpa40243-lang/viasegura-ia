"""Agente autónomo con ejecución de herramientas (patrón ReAct / function calling).

Bucle: el LLM recibe la pregunta y la lista de herramientas -> decide qué herramienta llamar
-> se ejecuta en Python -> el resultado vuelve al LLM -> repite hasta responder (máx. N pasos).

Si no hay GROQ_API_KEY (o falla la API), se usa un *modo local* determinista: un enrutador
por intención que llama las mismas herramientas y redacta la respuesta con plantillas. Así la
demo nunca se cae.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata

from . import config
from .herramientas import ESQUEMAS, FUNCIONES

MODELO_POR_DEFECTO = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_PASOS = 5

PROMPT_SISTEMA = """Eres VíaSegura, un asistente de IA para la seguridad vial en Bogotá, Colombia.
Ayudas a ciudadanos, estudiantes y funcionarios de movilidad a entender el riesgo de siniestros viales.

Reglas:
1. Usa SIEMPRE las herramientas para datos, predicciones o normas; no inventes cifras ni artículos de ley.
2. Para preguntas sobre normas, multas o recomendaciones, llama `buscar_normativa` y cita el documento entre corchetes, p. ej. [Ley 1696 de 2013].
3. Para riesgo de un escenario usa `predecir_gravedad`, explica la probabilidad y los factores que más aportan. DESPUÉS llama
   `buscar_normativa` con los factores presentes (p. ej. "límite de velocidad casco motociclistas") antes de dar recomendaciones.
4. NUNCA escribas límites de velocidad, grados de alcoholemia, multas, sanciones ni cifras oficiales que no aparezcan
   literalmente en el resultado de una herramienta. Si no las tienes, no las menciones.
   Dato verificado: el límite en vías urbanas de Colombia es 50 km/h y 30 km/h en zonas escolares y residenciales (Ley 2251 de 2022).
5. Responde en español de Colombia, claro y breve (máx. ~180 palabras), con viñetas cuando ayuden.
6. Recuerda que las predicciones son estadísticas sobre siniestros reportados y no reemplazan el criterio de las autoridades.
7. Si hay una emergencia, indica llamar a la Línea 123.
"""


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def ejecutar_herramienta(nombre: str, argumentos: dict) -> dict:
    try:
        return FUNCIONES[nombre](**argumentos)
    except Exception as e:  # el error vuelve al LLM para que se corrija
        return {"error": f"{type(e).__name__}: {e}"}


# --------------------------------------------------------------------------- Modo LLM (Groq)
def _responder_llm(pregunta: str, historial: list[dict], api_key: str, modelo: str) -> tuple[str, list]:
    from groq import Groq

    cliente = Groq(api_key=api_key)
    mensajes = [{"role": "system", "content": PROMPT_SISTEMA}, *historial[-6:], {"role": "user", "content": pregunta}]
    traza = []
    for _ in range(MAX_PASOS):
        r = cliente.chat.completions.create(model=modelo, messages=mensajes, tools=ESQUEMAS,
                                            tool_choice="auto", temperature=0.2, max_tokens=900)
        msg = r.choices[0].message
        if not msg.tool_calls:
            return msg.content or "", traza
        mensajes.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": tc.id, "type": "function",
                                         "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                                        for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            res = ejecutar_herramienta(tc.function.name, args)
            traza.append({"herramienta": tc.function.name, "argumentos": args, "resultado": res})
            mensajes.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(res, ensure_ascii=False, default=str)[:6000]})
    return "No pude completar la respuesta en el número máximo de pasos.", traza


# --------------------------------------------------------------------------- Modo local
def _extraer_escenario(texto: str) -> dict:
    t = _norm(texto)
    esc = {}
    for loc in config.LOCALIDADES:
        if _norm(loc) in t:
            esc["localidad"] = loc
    m = re.search(r"(\d{1,2})\s*(?::\d{2})?\s*(am|pm|a\.m|p\.m|de la noche|de la tarde|de la manana|de la madrugada)?", t)
    if m and ("hora" in t or m.group(2) or re.search(r"\ba las\b", t)):
        h = int(m.group(1)) % 24
        suf = m.group(2) or ""
        if any(s in suf for s in ("pm", "p.m", "noche", "tarde")) and h < 12:
            h += 12
        esc["hora"] = h
    elif "noche" in t:
        esc["hora"] = 21
    elif "madrugada" in t:
        esc["hora"] = 3
    for d in config.DIAS:
        if _norm(d) in t:
            esc["dia_semana"] = d
    for c in config.CLASES:
        if _norm(c.split()[0]) in t:
            esc["clase"] = c
    claves = {"con_moto": ("moto",), "con_peaton": ("peaton", "atropell"), "con_bicicleta": ("bici", "ciclista"),
              "con_embriaguez": ("borrach", "ebri", "embriag", "alcohol", "trago"),
              "con_velocidad": ("velocidad", "rapido", "exceso"), "con_persona_mayor": ("adulto mayor", "persona mayor", "anciano")}
    for k, palabras in claves.items():
        if any(p in t for p in palabras):
            esc[k] = True
    if esc.get("con_peaton") and "clase" not in esc:
        esc["clase"] = "ATROPELLO"
    return esc


def _intencion(t: str) -> str:
    normativa = any(p in t for p in ("ley", "norma", "multa", "sancion", "puedo", "debo", "limite", "permitid", "que hago"))
    if any(p in t for p in ("riesgo", "probabilidad", "que tan grave", "que tan peligroso", "predic", "estim")):
        return "prediccion"
    if not normativa and any(p in t for p in ("punto critico", "puntos criticos", "zonas criticas", "zona critica",
                                              "hotspot", "mapa", "donde ocurren", "donde hay mas")):
        return "hotspots"
    if any(p in t for p in ("cuantos", "cuantas", "estadistic", "cifra", "datos de", "porcentaje", "hora mas", "dia mas")):
        return "estadisticas"
    return "normativa"


def _responder_local(pregunta: str) -> tuple[str, list]:
    t = _norm(pregunta)
    intencion = _intencion(t)
    esc = _extraer_escenario(pregunta)
    traza = []

    def llamar(nombre, args):
        res = ejecutar_herramienta(nombre, args)
        traza.append({"herramienta": nombre, "argumentos": args, "resultado": res})
        return res

    if intencion == "prediccion":
        args = {"localidad": esc.get("localidad", "KENNEDY"), "hora": esc.get("hora", 18),
                **{k: v for k, v in esc.items() if k not in ("localidad", "hora")}}
        r = llamar("predecir_gravedad", args)
        if "error" in r:
            return f"No pude calcular la predicción: {r['error']}", traza
        e = r["escenario"]
        lineas = [f"**Riesgo {r['nivel_riesgo']}**: probabilidad estimada de que un siniestro con este contexto deje "
                  f"víctimas: **{r['probabilidad_con_victimas']:.0%}** (modelo: {r['modelo']}).",
                  f"\nEscenario: {e['localidad'].title()}, {e['dia_semana'].lower()} a las {e['hora']}:00, clase {e['clase'].lower()}."]
        if r["factores"]:
            lineas.append("\nFactores que más aportan:")
            lineas += [f"- {f['factor'].replace('con_', '')}: +{f['aporte_puntos_porcentuales']} p.p." for f in r["factores"]]
        norma = llamar("buscar_normativa", {"consulta": " ".join(k.replace("con_", "") for k, v in esc.items() if v is True) or "velocidad"})
        if norma["fragmentos"]:
            lineas.append(f"\nNorma relacionada: [{norma['fragmentos'][0]['documento']}].")
        lineas.append(f"\n_{r['advertencia']}_")
        return "\n".join(lineas), traza

    if intencion == "hotspots":
        r = llamar("puntos_criticos", {"localidad": esc.get("localidad"), "top": 5})
        if not r["zonas"]:
            return "No hay zonas críticas registradas para ese filtro.", traza
        lineas = ["**Zonas críticas** (clusters K-Means de siniestros con víctimas):"]
        lineas += [f"- {z['localidad'].title()} ({z['lat']}, {z['lon']}): {z['siniestros_con_victimas']} siniestros con víctimas, "
                   f"{z['fatales']} fatales; {z['pct_moto']}% con moto, {z['pct_peaton']}% con peatón."
                   for z in r["zonas"]]
        return "\n".join(lineas) + "\n\nPuedes verlas en el mapa de la pestaña **Explorar datos**.", traza

    if intencion == "estadisticas":
        actor = next((a for a in ("moto", "peaton", "bicicleta", "persona_mayor", "embriaguez", "velocidad")
                      if esc.get(f"con_{a}")), None)
        r = llamar("consultar_estadisticas", {"localidad": esc.get("localidad"), "actor": actor})
        if "error" in r:
            return r["error"], traza
        txt = (f"**{r['total_siniestros']:,} siniestros** con los filtros {r['filtros'] or '(toda la ciudad)'}.\n"
               f"- {r['pct_con_victimas']}% dejaron heridos o muertos (ciudad: {r['pct_con_victimas_ciudad']}%).\n"
               f"- Siniestros con muertos: {r['siniestros_con_muertos']}.\n"
               f"- Horas más frecuentes: {', '.join(f'{h}:00' for h in r['horas_mas_frecuentes'])}.\n"
               f"- Días más frecuentes: {', '.join(d.lower() for d in r['dias_mas_frecuentes'])}.")
        if r["datos_sinteticos"]:
            txt += "\n\n⚠️ _Cifras de la muestra sintética de prueba, no de Bogotá real._"
        return txt, traza

    r = llamar("buscar_normativa", {"consulta": pregunta})
    if not r["fragmentos"]:
        return "No encontré información sobre eso en la base documental. Prueba con velocidad, alcohol, casco o el Plan Nacional de Seguridad Vial.", traza
    partes = []
    for f in r["fragmentos"][:2]:
        cuerpo = re.sub(r"^#+ .*$", "", f["texto"].split("\n", 1)[-1], flags=re.M).strip()
        partes.append(f"**[{f['documento']}] — {f['seccion']}**\n\n{cuerpo}")
    otras = "".join(f"\n- [{x['documento']}] — {x['seccion']}" for x in r["fragmentos"][2:4])
    texto = "Esto dice la base documental:\n\n" + "\n\n---\n\n".join(partes)
    if otras:
        texto += f"\n\nOtras fuentes relacionadas:{otras}"
    return texto + "\n\n_Modo local: respuesta extractiva. Con una API key de Groq el agente redacta una síntesis._", traza


# --------------------------------------------------------------------------- API pública
def responder(pregunta: str, historial: list[dict] | None = None, api_key: str | None = None,
              modelo: str | None = None) -> dict:
    api_key = api_key or os.getenv("GROQ_API_KEY")
    if api_key:
        try:
            texto, traza = _responder_llm(pregunta, historial or [], api_key, modelo or MODELO_POR_DEFECTO)
            return {"respuesta": texto, "traza": traza, "modo": f"LLM ({modelo or MODELO_POR_DEFECTO})"}
        except Exception as e:  # caída de red, cuota, modelo retirado...
            texto, traza = _responder_local(pregunta)
            return {"respuesta": texto, "traza": traza, "modo": f"local (fallback: {type(e).__name__})"}
    texto, traza = _responder_local(pregunta)
    return {"respuesta": texto, "traza": traza, "modo": "local (sin API key)"}
