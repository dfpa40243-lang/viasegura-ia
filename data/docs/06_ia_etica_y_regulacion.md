---
titulo: Marco ético y regulatorio de la IA aplicable al proyecto (Colombia, diciembre 2026)
fuente: CONPES 4144 de 2025 (DNP); Guía Ética para Sistemas de IA en Entidades Públicas (DNP, dic. 2025); Proyecto de Ley 025 de 2026 Cámara; Ley 1581 de 2012; Reglamento (UE) 2024/1689
tipo: marco ético-legal
---

# IA responsable: marco aplicable

## Situación legal en Colombia
A diciembre de 2026 Colombia **no tiene una ley específica de inteligencia artificial vigente**. Hay proyectos de ley en trámite. El **Proyecto de Ley 025 de 2026 Cámara**, "por medio de la cual se regula la inteligencia artificial en Colombia para garantizar su desarrollo ético y responsable", se radicó en julio de 2026 y en septiembre de 2026 tuvo ponencia positiva para primer debate en la Comisión Sexta. Le antecedió el Proyecto de Ley 043 de 2025 Senado / 324 de 2025 Cámara, presentado por el Gobierno. Estas iniciativas proponen clasificar los sistemas de IA según su nivel de riesgo, al estilo del reglamento europeo.

## Política pública
- **CONPES 4144 de 2025 – Política Nacional de Inteligencia Artificial** (14 de febrero de 2025): busca crear capacidades para la investigación, el desarrollo, la adopción y el uso ético y sostenible de la IA. Se organiza en ejes estratégicos que incluyen ética y gobernanza, datos e infraestructura, I+D+i, talento y mitigación de riesgos.
- **Guía Ética para la Implementación, Desarrollo y Uso de Sistemas de IA en Entidades Públicas** (DNP, diciembre de 2025): da principios como transparencia, explicabilidad, no discriminación, privacidad, supervisión humana y rendición de cuentas.

## Protección de datos
La **Ley 1581 de 2012 (Habeas Data)** regula el tratamiento de datos personales. Este proyecto usa datos abiertos agregados por siniestro, sin nombres ni documentos de identidad. Las coordenadas son del lugar del siniestro, no de personas.

## Referencia internacional
El **Reglamento Europeo de IA (Reglamento (UE) 2024/1689)** clasifica los sistemas por riesgo: inaceptable, alto, limitado y mínimo. Un sistema de apoyo a la priorización de intervenciones viales que no toma decisiones automáticas sobre personas sería, en principio, de riesgo limitado. Le aplican obligaciones de transparencia, como informar que el usuario interactúa con una IA.

## Riesgos de sesgo identificados en este proyecto
1. **Sesgo de subregistro:** solo entran a la base los siniestros reportados por la autoridad de tránsito. Los siniestros leves en zonas periféricas o informales pueden estar subrepresentados.
2. **Sesgo geográfico:** si un modelo prioriza zonas con más registros, puede reforzar la inversión en zonas ya vigiladas y desatender otras.
3. **Sesgo por actor vial:** motociclistas y peatones tienen tasas de gravedad muy distintas. Si el modelo detecta peor los casos graves de un grupo, ese grupo queda subatendido.
4. **Variables proxy:** la localidad puede funcionar como proxy de nivel socioeconómico.

## Mitigaciones aplicadas
- Métricas de desempeño por subgrupo (localidad, franja horaria, moto, peatón, persona mayor), con brecha de sensibilidad (TPR).
- Pesos balanceados de clase y umbral explícito y ajustable.
- Supervisión humana: la herramienta recomienda y no sanciona ni decide sobre personas.
- Transparencia: el asistente cita las fuentes normativas y avisa que es una IA y que puede equivocarse.
