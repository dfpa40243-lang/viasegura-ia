# Guía de despliegue: de cero a URL pública

Tiempo estimado: 30-45 minutos. Todo es gratis.

## 0. Requisitos
- Cuenta de **GitHub** y **Git** instalado.
- **Python 3.11 o 3.12**.
- (Opcional, recomendado) Clave gratuita de **Groq** en https://console.groq.com → *API Keys* → *Create API Key*.

## 1. Preparar los datos reales y los modelos (en tu computador)
```bash
pip install -r requirements.txt
python scripts/descargar_datos.py --anios 2024
python scripts/entrenar.py
python scripts/reporte_metricas.py    # copia la salida en la sección 5 del README
streamlit run app.py                   # revisa que NO aparezca el aviso de "muestra sintética"
```
**Si la API del portal falla** (timeout o error 5xx):
1. Entra a https://datosabiertos.bogota.gov.co/dataset/anuario-siniestralidad.
2. Descarga *Base Anuario de Siniestralidad 2024.xlsx* (unos 127 MB).
3. Guárdalo en `data/raw/` y ejecuta `python scripts/descargar_datos.py --xlsx data/raw/<archivo>.xlsx`.

Esto genera `data/processed/siniestros_limpios.csv` y la carpeta `models/`. **Ambos se suben a GitHub.** El crudo
`data/raw/` queda ignorado por su tamaño.

> GitHub rechaza archivos de más de 100 MB. Si `siniestros_limpios.csv` llegara a pesar más de 50 MB (por ejemplo
> con varios años), comprímelo con `df.to_csv("...csv.gz")` y ajusta `ARCHIVO_LIMPIO` en `src/config.py`.

## 2. Subir a GitHub
```bash
git init
git add .
git commit -m "VíaSegura IA: proyecto integrador IA 1"
git branch -M main
git remote add origin https://github.com/TU-USUARIO/viasegura-ia.git
git push -u origin main
```
El repositorio debe ser **público**. Verifica que `.streamlit/secrets.toml` **no** se haya subido; está en `.gitignore`.

## 3. Desplegar en Streamlit Community Cloud
1. Entra a https://share.streamlit.io e inicia sesión con GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Repository: `TU-USUARIO/viasegura-ia` · Branch: `main` · Main file path: `app.py`.
4. **App URL:** elige algo corto, p. ej. `viasegura-bogota`.
5. **Advanced settings:** Python **3.12**. En *Secrets* pega:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
6. **Deploy**. El primer arranque instala dependencias (2-4 min). Si la versión de scikit-learn del servidor no
   coincide con la tuya, la app **reentrena sola** al iniciar (unos segundos extra, solo la primera vez).

## 4. Verificación antes de entregar
- [ ] La app abre sin el aviso amarillo de muestra sintética.
- [ ] El predictor responde y la gráfica de factores aparece.
- [ ] En el chat, la traza muestra **modo LLM (llama-3.3-70b-versatile)**. Si dice "modo local", revisa el secret.
- [ ] El mapa carga con las zonas críticas.
- [ ] El README tiene la URL de la app, la tabla de resultados y las capturas actualizadas.

## 5. Problemas frecuentes
| Síntoma | Solución |
|---|---|
| `ModuleNotFoundError` en el despliegue | Revisa que el paquete esté en `requirements.txt` y haz *Reboot app* |
| El chat dice "fallback: NotFoundError" | Groq retiró el modelo: elige otro en la barra lateral o cambia `GROQ_MODEL` |
| El chat dice "fallback: RateLimitError" | Superaste la cuota gratuita por minuto: espera unos segundos |
| La app se "duerme" | En el plan gratuito, las apps se suspenden tras días sin uso. Ábrela antes de la sustentación y pulsa *Wake up* |
| El mapa sale sin fondo | Es normal si el navegador bloquea las teselas; los puntos y el calor se siguen viendo |

## Alternativa: Hugging Face Spaces
Crea un Space con SDK **Streamlit**, sube los mismos archivos y agrega `GROQ_API_KEY` en *Settings → Variables and secrets*.
