# Guion de sustentación: VíaSegura IA (máximo 7 minutos)

**Formato:** cámara abierta y pantalla compartida. Ten abiertas, en este orden, tres pestañas: (1) la app
desplegada, (2) el repositorio de GitHub y (3) la diapositiva o el diagrama de arquitectura del README.
**Antes de grabar:** despierta la app, limpia el chat y verifica que la traza diga "modo LLM".

> Las cifras de este guion corresponden al prototipo con el dataset simulado (ver README, sección 5).

---

## 0:00 – 0:50 · Gancho y problema (Planteamiento, 20 %)
**Pantalla:** cámara o pestaña Inicio de la app.

> "En 2024 murieron 565 personas en las vías de Bogotá, más de diez por semana. Casi la mitad iban en moto y más de un
> tercio eran peatones. Colombia se comprometió en su Plan Nacional de Seguridad Vial a reducir esas muertes a la mitad
> para 2031. Los datos para lograrlo existen: la Secretaría de Movilidad publica cada siniestro en datos abiertos.
> Pero son hojas de más de 100 megas y normas dispersas. Un funcionario local o un motociclista no puede preguntarles
> nada. Por eso construí **VíaSegura IA**."

## 0:50 – 1:40 · Solución y arquitectura (Desarrollo técnico, 30 %)
**Pantalla:** diagrama Mermaid del README.

> "La solución tiene tres capas. Primero, datos: descargo el Anuario oficial por la API CKAN, unifico los esquemas que
> cambian entre años. Para este prototipo entreno con 12.000 siniestros simulados que tienen exactamente la estructura
> del Anuario, y el pipeline queda listo para cargar los datos oficiales. Segundo, modelos: un clasificador supervisado y una **red neuronal MLP**
> que predicen si un siniestro deja víctimas, y **K-Means** para encontrar zonas críticas y tipologías. Tercero, un
> **agente autónomo** sobre Llama 3.3 en Groq con cuatro herramientas: el modelo, las estadísticas, las zonas críticas y
> un **RAG** sobre las leyes de tránsito colombianas."

## 1:40 – 4:40 · Demo en vivo (Demo funcional, 30 %)
**Pantalla:** app desplegada (que se vea la URL pública).

1. **Explorar datos (30 s):** filtra la localidad Kennedy y activa "Solo siniestros con víctimas".
   > "Aquí se ve que los siniestros graves se concentran entre las 4 y las 6 de la tarde, y el mapa de calor. Los círculos rojos son las zonas críticas que encontró K-Means."
2. **Predictor (40 s):** Kennedy, sábado, 23:00, choque. Calcula. Luego marca 🏍️ Moto y 💨 Exceso de velocidad y vuelve a calcular.
   > "Sin factores el riesgo es de 36 %, nivel medio. Con moto y exceso de velocidad sube a 79 %, muy alto. La gráfica es una explicación contrafactual:
   > cuánto bajaría el riesgo si quitamos cada factor. Esto es inferencia en tiempo real."
3. **Agente (1 min 50 s):** usa tres preguntas.
   - *"¿Qué tan riesgoso es un choque en moto en Kennedy a las 11 pm un sábado con exceso de velocidad?"* → abre **Razonamiento del agente**:
     > "El LLM decidió llamar a `predecir_gravedad` con estos argumentos y luego buscó la norma. No inventa cifras: usa mi modelo."
   - *"¿Qué sanción tiene manejar con grado cero de alcoholemia?"*
     > "Aquí actúa el RAG: recupera la Ley 1696 de 2013 y cita la fuente."
   - *"¿Cuáles son los puntos críticos en Suba y qué recomiendas a los peatones?"*
     > "Encadena dos herramientas: clustering y normativa."

## 4:40 – 5:30 · Resultados y GitHub (Desarrollo técnico, 30 %)
**Pantalla:** pestaña "Modelos, sesgo y ética" y luego el repositorio.

> "Comparé tres modelos. Ganó la Regresión Logística con un ROC-AUC de 0,70. La red neuronal quedó prácticamente empatada, con 0,699. Ajusté el
> umbral a 0,39 para maximizar F1 y el recall subió de 0,63 a 0,77. Las variables que más pesan son moto y peatón. El repositorio tiene el código modular en `src/`,
> los scripts reproducibles, los datos depurados, pruebas automáticas y este README con la arquitectura."

## 5:30 – 6:40 · Sesgo y ley de IA (Sustentación, 20 %)
**Pantalla:** sección 3 de la pestaña de modelos (dimensión `con_moto`).

> "Un modelo así puede ser injusto. Medí la sensibilidad por subgrupo: según la presencia de moto, la brecha es de 0,47.
> El modelo detecta el 100 % de los siniestros graves con moto, pero solo el 53 % de los graves sin moto. Los
> siniestros graves entre carros quedarían subestimados. Entre localidades la sensibilidad va de 0,55 a 0,90. Hay además un sesgo de origen: solo están los siniestros
> reportados, y la localidad puede funcionar como proxy de estrato. Para mitigarlo usé pesos balanceados, un umbral
> explícito, métricas por grupo visibles para cualquiera y supervisión humana: la herramienta recomienda, no sanciona.
>
> En lo legal, Colombia aún no tiene una ley de IA vigente. El Proyecto de Ley 025 de 2026 propone un enfoque por niveles
> de riesgo, como el Reglamento Europeo. Con ese marco, VíaSegura sería de **riesgo limitado**, y por eso el chat avisa
> que es una IA y cita sus fuentes. Seguí el CONPES 4144 y la Guía Ética del DNP. Los datos son abiertos y no tienen
> información personal, lo que cumple la Ley 1581."

## 6:40 – 7:00 · Cierre
> "VíaSegura IA convierte datos abiertos en prevención: dónde intervenir, qué factores atacar y qué dice la ley, en
> lenguaje natural. El siguiente paso es extenderlo a todo el país con los datos de la ANSV. Gracias."

---

### Consejos
- Ensaya con cronómetro. Si vas largo, recorta la exploración de datos, nunca la demo del agente ni la parte de sesgo.
- Si te preguntan por los datos, di con claridad que son simulados con la estructura del Anuario oficial y que el pipeline de descarga de los datos reales ya está implementado. Muestra `scripts/descargar_datos.py`.
- Si el LLM tarda o falla en vivo, di: *"tengo un modo local de respaldo para que el servicio no se caiga"*. Eso suma puntos.
- Ten un video de respaldo de la demo por si falla internet en la modalidad síncrona.
- Habla de "siniestros viales", no de "accidentes". Es el término del enfoque Sistema Seguro (casi todos son prevenibles).
