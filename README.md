# 🚦 VíaSegura IA: analítica predictiva y asistente inteligente para la seguridad vial en Bogotá

> Proyecto Integrador de Aula · **Inteligencia Artificial 1**
> Autor: **Daniel Felipe Peralta Avellaneda** · Docente: **Amaury Giovanni Mendez Aguirre** · Universitaria de Colombia · Diciembre 2026

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://viasegura-bogota.streamlit.app)
**App web:** https://viasegura-bogota.streamlit.app · **Video de sustentación:** [_(pendiente)](https://www.loom.com/share/712bd7ba092a42b283b30340995d4f0c)_

VíaSegura IA es una aplicación web que combina **aprendizaje supervisado**, **redes neuronales**,
**aprendizaje no supervisado**, un pipeline **RAG** y un **agente autónomo con herramientas**. Su objetivo es
entender y prevenir los siniestros viales graves en Bogotá a partir de los datos abiertos oficiales del
**Anuario de Siniestralidad Vial** de la Secretaría Distrital de Movilidad.

---

## 1. Problema e impacto

- En **2024 murieron 565 personas** en siniestros viales en Bogotá y más de 22.000 resultaron lesionadas.
  Cerca del **47 %** de los fallecidos eran motociclistas y el **37 %** peatones (Anuario de Siniestralidad Vial 2024, SDM).
- El **Plan Nacional de Seguridad Vial 2022-2031** (Decreto 1430 de 2022) busca **reducir en 50 %** las muertes y
  lesiones en las vías a 2031, con el enfoque de **Sistema Seguro**.
- La información existe (datos abiertos), pero está dispersa en hojas de cálculo de más de 100 MB y en normas
  difíciles de consultar. Los funcionarios locales y la ciudadanía no tienen una herramienta que responda
  *¿dónde, cuándo y en qué condiciones un siniestro se vuelve grave?* ni *¿qué dice la norma al respecto?*

**Solución:** una app que (1) **predice** la probabilidad de que un siniestro deje víctimas según su contexto,
(2) **descubre** zonas críticas y tipologías de siniestro, y (3) **responde en lenguaje natural** con un agente
que combina el modelo, las estadísticas y las normas colombianas, citando las fuentes.

**Usuarios:** Secretaría de Movilidad y alcaldías locales (priorizar operativos, cámaras e infraestructura),
motociclistas, conductores y peatones (conocer riesgos y normas) y la academia (analítica reproducible).

**Alineación con los ODS:** meta 3.6 (reducir muertes por tránsito) y ODS 11 (ciudades sostenibles).

## 2. Arquitectura

```mermaid
flowchart LR
    subgraph Datos
      A[Datos Abiertos Bogotá<br/>API CKAN / XLSX] -->|descargar_datos.py| B[Limpieza y unificación<br/>src/datos.py]
      B --> C[(siniestros_limpios.csv)]
      D[Normas y guías<br/>data/docs/*.md] --> E[Fragmentación + TF-IDF<br/>src/rag.py]
    end
    subgraph Modelos["Modelos (src/modelos.py)"]
      C --> F[Supervisado:<br/>Reg. Logística · Gradient Boosting · Red Neuronal MLP]
      C --> G[No supervisado:<br/>K-Means geográfico · K-Means de perfiles]
      F --> H[Análisis de sesgo por subgrupo]
    end
    subgraph Agente["Agente autónomo (src/agente.py)"]
      I[LLM GPT-OSS 120B en Groq<br/>function calling] --> T1[predecir_gravedad]
      I --> T2[consultar_estadisticas]
      I --> T3[puntos_criticos]
      I --> T4[buscar_normativa · RAG]
    end
    F --> T1
    C --> T2
    G --> T3
    E --> T4
    subgraph UI["App Streamlit (app.py)"]
      U1[Explorar datos y mapa] --- U2[Predictor] --- U3[Chat con el agente] --- U4[Modelos, sesgo y ética]
    end
    Agente --> U3
    Modelos --> U1
    Modelos --> U2
    Modelos --> U4
```

**Flujo del agente (ReAct / function calling):** pregunta → el LLM elige una herramienta → Python la ejecuta →
el resultado vuelve al LLM → repite (máx. 5 pasos) → respuesta con fuentes. La app muestra la **traza** de
herramientas llamadas. Si no hay `GROQ_API_KEY` o la API falla, un **modo local determinista** enruta la pregunta
por intención a las mismas herramientas. Así la demo nunca se cae.

## 3. Dataset

| | |
|---|---|
| **Fuente** | [Anuario de Siniestralidad Vial – Datos Abiertos Bogotá](https://datosabiertos.bogota.gov.co/dataset/anuario-siniestralidad) (Secretaría Distrital de Movilidad) |
| **Licencia** | Creative Commons Attribution Share-Alike 4.0 |
| **Unidad** | Un registro por siniestro (fecha, hora, localidad, coordenadas, clase, gravedad y banderas de condición) |
| **Años** | 2024 por defecto; el script admite 2022-2024 (`--anios`) |
| **Objetivo (y)** | `grave` = 1 si el siniestro dejó heridos o muertos; 0 si solo hubo daños |

**Depuración (`src/datos.py`):**
1. **Unificación de esquemas:** los nombres de columnas cambian entre años (`GravedadNombre` → `Gravedad_Indicador_Tradicional`).
   Un diccionario de sinónimos los lleva a un esquema único.
2. **Normalización** de textos (tildes, mayúsculas, códigos como "08 - KENNEDY"), de horas (HH:MM, AM/PM, fracción de Excel)
   y de banderas S/N, 1/0 o SI/NO a booleanos.
3. **Variables derivadas:** franja horaria, noche, fin de semana, `grave` y `fatal`.
4. **Calidad:** se eliminan duplicados y registros sin gravedad u hora, y las coordenadas fuera de Bogotá se ponen en nulo.

**Diccionario del dataset limpio:** `hora` (0-23), `dia_semana`, `mes`, `franja`, `localidad` (20), `clase` (choque,
atropello, volcamiento, caída de ocupante, autolesión, otro), `latitud`/`longitud`, `con_moto`, `con_peaton`,
`con_bicicleta`, `con_embriaguez`, `con_velocidad`, `con_persona_mayor`, `con_menores`, `con_carga`, `con_huecos`,
`con_transporte_publico`, `gravedad` (SOLO DAÑOS / CON HERIDOS / CON MUERTOS), `grave`, `fatal`.

> **Datos de esta versión del prototipo:** `data/processed/muestra_sintetica.csv` contiene **12.000 siniestros simulados**
> con la misma estructura (columnas y categorías) del Anuario 2024. Las relaciones entre variables siguen la evidencia
> de seguridad vial (moto, peatón, exceso de velocidad, alcohol y noche aumentan la gravedad), pero **las cifras no son
> las oficiales de Bogotá**. La app lo indica con un aviso. El pipeline de descarga y limpieza de los datos oficiales
> (`scripts/descargar_datos.py`) está implementado y probado. Al ejecutarlo, la app usa automáticamente los datos reales.

## 4. Metodología

### 4.1 Aprendizaje supervisado y red neuronal
- **Variables:** one-hot de localidad, día, clase y franja; banderas de condición; codificación **cíclica** (seno/coseno) de hora y mes.
- **Modelos comparados** (pipelines de scikit-learn):
  - Regresión Logística (línea base interpretable, `class_weight="balanced"`).
  - HistGradientBoosting (árboles por gradiente).
  - **Red Neuronal MLP** (64→32 neuronas, ReLU, regularización L2, *early stopping*).
- **Validación:** partición estratificada 80/20. Métricas: ROC-AUC (criterio de selección), PR-AUC, precisión,
  recall y F1. El **umbral de decisión** se optimiza para F1 en lugar de usar 0,5 por defecto.
- **Explicabilidad:** importancia por permutación y explicación **contrafactual** en cada predicción
  (cuánto bajaría el riesgo sin la moto, sin exceso de velocidad, etc.).

### 4.2 Aprendizaje no supervisado
- **Zonas críticas:** K-Means sobre coordenadas de los siniestros con víctimas. *k* se elige con el **coeficiente de silueta**.
- **Tipologías:** K-Means (k=5) sobre las condiciones del siniestro. Cada perfil se describe con sus rasgos dominantes y su tasa de gravedad.

### 4.3 RAG (Generación Aumentada por Recuperación)
- **Corpus (`data/docs/`):** Ley 2251 de 2022 (velocidad), Ley 1696 de 2013 (alcohol), PNSV 2022-2031, contexto de Bogotá 2024-2025,
  recomendaciones por actor vial y marco ético-legal de IA. Cada documento declara su fuente oficial.
- **Indexación:** fragmentación por secciones (≤900 caracteres) e índice **TF-IDF híbrido** (palabras 1-2 + n-gramas de caracteres 3-5,
  robusto a tildes y errores de escritura). Es liviano y corre en el plan gratuito de Streamlit sin GPU.
- **Recuperación:** similitud coseno, top-k=4 con umbral. El LLM debe citar el documento entre corchetes.
- Para ampliar el corpus basta con copiar `.md`, `.txt` o `.pdf` en `data/docs/` (para PDF, instalar `pypdf`).

### 4.4 Agente autónomo
LLM **GPT-OSS 120B** (modelo de pesos abiertos de OpenAI) servido por **Groq** (gratuito) con *function calling* y 4 herramientas:

| Herramienta | Qué hace |
|---|---|
| `predecir_gravedad` | Ejecuta el modelo de ML con el escenario descrito y devuelve probabilidad, nivel y factores |
| `consultar_estadisticas` | Agrega el dataset por localidad, actor vial o franja horaria |
| `puntos_criticos` | Devuelve las zonas K-Means con coordenadas y composición |
| `buscar_normativa` | Recupera fragmentos de normas y guías (RAG) |

## 5. Resultados

> Resultados sobre el dataset simulado del prototipo (12.000 siniestros, partición 80/20). Se regeneran con
> `python scripts/entrenar.py` y `python scripts/reporte_metricas.py`.

Prevalencia de siniestros con víctimas: **53,2 %**.

| Modelo | ROC-AUC | PR-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Regresión Logística ✅ | 0.6999 | 0.7313 | 0.6517 | 0.6883 | 0.6312 | 0.6585 |
| Gradient Boosting | 0.6875 | 0.7140 | 0.6421 | 0.6935 | 0.5865 | 0.6356 |
| Red Neuronal (MLP) | 0.6994 | 0.7293 | 0.6525 | 0.6863 | 0.6390 | 0.6618 |

- **Umbral óptimo (F1): 0,39** → precisión 0,65 · recall 0,77 · F1 0,70. Bajar el umbral de 0,5 a 0,39 sube el recall
  de 0,63 a 0,77: se detectan más siniestros graves a costa de algunas falsas alarmas. En seguridad vial es preferible
  sobreestimar el riesgo a pasarlo por alto.
- **Importancia de variables (caída del ROC-AUC):** con_moto (0,079), con_peaton (0,075), clase (0,019), con_bicicleta (0,012),
  con_velocidad (0,011), con_embriaguez (0,007).
- **K-Means geográfico:** k óptimo = **14** zonas críticas (silueta 0,469).
- **Tipologías (K-Means, k=5):** el perfil *atropello + peatón + persona mayor* tiene la mayor gravedad (79 % con víctimas y
  6,3 % fatales). Le sigue el de *choque con moto* (61 % con víctimas).

| Dimensión de sesgo | Brecha TPR | Ratio TPR mín/máx |
|---|---|---|
| localidad | 0.347 | 0.613 |
| franja | 0.113 | 0.867 |
| con_moto | 0.474 | 0.526 |
| con_peaton | 0.297 | 0.703 |
| con_persona_mayor | 0.250 | 0.750 |

**Hallazgos principales:**
1. Los factores del **actor vial** (moto, peatón, bicicleta) pesan más que la hora o la localidad. Esto coincide con las cifras
   oficiales: motociclistas y peatones son el 84 % de los fallecidos en Bogotá.
2. En el predictor, un choque en Kennedy un sábado a las 11 p. m. pasa de **36 % (riesgo MEDIO)** a **79 % (MUY ALTO)** si
   involucra moto y exceso de velocidad. La velocidad aporta 20 puntos porcentuales y la moto 19.
3. **El modelo es más sensible con los grupos de mayor riesgo:** detecta el 100 % de los siniestros graves con moto, pero solo el
   53 % de los graves sin moto (ratio 0,53 < 0,8). Los siniestros graves entre carros, por ejemplo, quedarían subestimados.
   Entre localidades la sensibilidad va de 0,55 (Antonio Nariño) a 0,90 (Los Mártires).
4. Las franjas horarias tienen un desempeño equilibrado (ratio 0,87 ≥ 0,8).

## 6. Análisis de sesgo y marco ético-legal

**Sesgos identificados:**
1. **Subregistro:** solo están los siniestros reportados por la autoridad, y los leves en la periferia pueden faltar.
2. **Sesgo geográfico:** priorizar donde hay más registros puede reforzar la vigilancia en zonas ya vigiladas.
3. **Desempeño desigual por actor vial:** la app calcula la sensibilidad (TPR) por subgrupo (localidad, franja,
   moto, peatón, persona mayor) y la brecha máx−mín. Si un grupo tiene TPR bajo, sus siniestros graves pasarían
   inadvertidos.
4. **Proxy socioeconómico:** la localidad puede correlacionarse con el estrato.

**Mitigaciones:** pesos balanceados, umbral explícito y ajustable, métricas por subgrupo publicadas en la app,
explicaciones contrafactuales, supervisión humana (la herramienta recomienda y no sanciona) y transparencia
(el chat avisa que es una IA y cita fuentes).

**Marco legal (a diciembre de 2026):**
- Colombia **no tiene aún una ley de IA vigente**. El **Proyecto de Ley 025 de 2026 Cámara** propone regular la IA con un
  enfoque basado en riesgo y tiene ponencia positiva para primer debate (septiembre de 2026).
- **CONPES 4144 de 2025** (Política Nacional de IA) y **Guía Ética de IA para entidades públicas** (DNP, diciembre de 2025).
- **Ley 1581 de 2012** (protección de datos): el proyecto usa datos abiertos por siniestro, sin datos personales.
- Referencia: el **Reglamento (UE) 2024/1689** clasificaría este sistema como de **riesgo limitado**, con obligación de transparencia.

## 7. Estructura del repositorio

```
├── app.py                      # App Streamlit (5 pestañas)
├── src/
│   ├── config.py               # Rutas, IDs de recursos CKAN, catálogos
│   ├── datos.py                # Unificación de esquemas y limpieza
│   ├── modelos.py              # Supervisado, MLP, K-Means, sesgo
│   ├── rag.py                  # Fragmentación + índice TF-IDF + búsqueda
│   ├── herramientas.py         # Tools del agente + esquemas JSON
│   └── agente.py               # Bucle de function calling (Groq) + modo local
├── scripts/
│   ├── descargar_datos.py      # Descarga oficial (API CKAN o XLSX manual)
│   ├── entrenar.py             # Entrena modelos y construye índice RAG
│   ├── reporte_metricas.py     # Tablas Markdown para este README
│   └── generar_muestra_sintetica.py  # Solo para pruebas
├── data/
│   ├── docs/                   # Corpus RAG (normas y guías)
│   ├── processed/              # Datos depurados
│   └── raw/                    # Crudos (ignorados por git)
├── models/                     # Artefactos entrenados y metricas.json
├── docs/                       # Despliegue, guion del pitch, capturas
├── tests/test_app.py           # Pruebas (pytest + streamlit AppTest)
└── requirements.txt
```

## 8. Instalación y uso local

```bash
git clone https://github.com/dfpa40243-lang/viasegura-ia.git
cd viasegura-ia
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Datos oficiales (API). Si la API falla, descarga el .xlsx del portal y usa --xlsx
python scripts/descargar_datos.py --anios 2024
#   python scripts/descargar_datos.py --xlsx data/raw/Base_Anuario_2024.xlsx

# 2) Entrenar modelos + índice RAG
python scripts/entrenar.py

# 3) (Opcional) clave gratuita de https://console.groq.com
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # y pega tu clave

# 4) Ejecutar
streamlit run app.py

# Pruebas
pytest -q
```

## 9. Despliegue

Streamlit Community Cloud (gratis). Paso a paso en [`docs/DESPLIEGUE.md`](docs/DESPLIEGUE.md).

## 10. Capturas

| Inicio | Exploración y mapa |
|---|---|
| ![](docs/img/inicio.png) | ![](docs/img/datos.png) |
| **Agente con herramientas** | **Modelos y sesgo** |
| ![](docs/img/agente.png) | ![](docs/img/modelos.png) |

> Capturas del prototipo con el dataset simulado.

## 11. Limitaciones y trabajo futuro
- **Esta versión usa datos simulados.** El siguiente paso es ejecutar el pipeline con el Anuario oficial 2022-2024 y validar los resultados.
- Ampliar a otras ciudades con los datos de la ANSV / Observatorio Nacional de Seguridad Vial.
- Integrar variables exógenas: clima, aforos vehiculares y tipo de vía.
- Embeddings densos multilingües para el RAG y evaluación formal de la recuperación (precision@k).
- Modelo de conteo espacio-temporal (siniestros por celda y hora) para pronóstico operativo.

## 12. Referencias
- Secretaría Distrital de Movilidad. *Anuario de Siniestralidad Vial de Bogotá 2024*. Datos Abiertos Bogotá.
- Ley 769 de 2002 (Código Nacional de Tránsito); Ley 1696 de 2013; Ley 2251 de 2022; Decreto 1430 de 2022 (PNSV 2022-2031).
- DNP. *CONPES 4144 de 2025 – Política Nacional de Inteligencia Artificial*.
- DNP. *Guía Ética para la Implementación, Desarrollo y Uso de Sistemas de IA en Entidades Públicas* (2025).
- Cámara de Representantes. *Proyecto de Ley 025 de 2026*, Gaceta del Congreso 1445 de 2026.
- Reglamento (UE) 2024/1689 (AI Act).
- Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12.
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
- Yao et al. (2023). *ReAct: Synergizing Reasoning and Acting in Language Models*. ICLR.
