# Vigía: revisión de videos de seguridad con un agente de IA

Proyecto final individual de Tópicos y Programación Avanzada (UAGRM). Un
agente de IA usa el clasificador de video del primer parcial como herramienta,
decide qué hacer con cada solicitud y, si hay un tramo sospechoso, prepara una
alerta de Telegram con una captura, que se envía **cuando una persona la
aprueba**. La excepción es opcional y viene apagada: los videos de cámara con
puntuación muy alta pueden enviarse solos. Se usa de dos formas: escribiéndole
en la web o dejando videos en la carpeta de una cámara, que el agente analiza
solo.

- **Versión base:** [`ary10220/Security`](https://github.com/ary10220/Security),
  rama `main`, commit `0bd7507` (etiqueta `base-primer-parcial` en este
  repositorio). Ese trabajo fue grupal; su autoría se conserva en el historial.
- **Informe oficial del proyecto final:**
  [`docs/Informe_Agente_Grageda.docx`](docs/Informe_Agente_Grageda.docx)
  (caso de uso, patrones, diagrama, pruebas, limitaciones y uso de IA).
- **Informe del primer parcial (solo el clasificador):**
  [`docs/informe.md`](docs/informe.md).

## Instalación

Requisitos: Python, Node.js, [Ollama](https://ollama.com) y, para descargar los
pesos desde la terminal, [GitHub CLI](https://cli.github.com).

La instalación se probó desde un clon nuevo en Windows con Python 3.14 y
Node 24. Con Python 3.10 a 3.12 no se probó para este proyecto final.

```bash
git clone https://github.com/NyxM4x/ProyectoParcial2Topicos.git
cd ProyectoParcial2Topicos

python -m venv .venv
.venv\Scripts\activate                    # Linux/macOS: source .venv/bin/activate

# Ejecutar solo UNA de las dos líneas, según la versión de Python
pip install -r requirements-py314.txt     # Python 3.14
# pip install -r requirements.txt         # Python 3.10 a 3.12

# Pesos del clasificador (no están en git)
gh release download modelos-2026-11-02 --repo NyxM4x/ProyectoParcial2Topicos --dir artifacts --pattern "model_mobilenet_lstm.pt" --pattern "model_interior.pt" --pattern "model_exterior.pt"

# Modelo de lenguaje local, gratuito (1,9 GB)
ollama pull qwen2.5:3b

cd frontend
npm ci
cd ..
```

Sin GitHub CLI, los `.pt` se bajan a mano desde
[la página del release](https://github.com/NyxM4x/ProyectoParcial2Topicos/releases/tag/modelos-2026-11-02)
y se copian en `artifacts/`. Son una copia de los que publicó el grupo en
[`ary10220/Security`](https://github.com/ary10220/Security/releases/tag/modelos-2026-11-02).
Los modos `interior` y `exterior` se entrenaron con datos de licencia
**no comercial** (CC BY-NC 4.0).

## Configuración

Copiar `.env.example` como `.env`. Sin cambios, el agente usa Ollama local.
`.env` está en `.gitignore`: **las claves nunca se suben**.

### Alertas por Telegram

1. En Telegram, abrir `@BotFather`, enviar `/newbot` y seguir los pasos.
2. Pegar el token en `TELEGRAM_BOT_TOKEN` dentro de `.env`.
3. Escribirle cualquier mensaje al bot recién creado.
4. Ejecutar `python scripts/telegram_chat_id.py` y copiar la línea que muestra
   en `.env`.
5. Reiniciar la API.

La alerta lleva el texto (cámara, nombre del archivo, tramos y puntuaciones) y
una captura: el frame central del tramo con mayor puntuación. La captura se ve
en la web antes de decidir y sale al aprobar (o en el envío automático de
cámaras); el video nunca se envía.
Como puede mostrar personas, usar un chat privado y tener permiso para
compartir esas imágenes.

### Carpeta de cámaras

Con `WATCH_DIR=entrada` en `.env` (viene así en `.env.example`), la API revisa
esa carpeta. El modo se define una sola vez, por el lugar donde cada cámara
deja sus videos:

```
entrada/
├── peleas/<cámara>/video.mp4
├── interior/<cámara>/video.mp4
├── exterior/<cámara>/video.mp4
├── recibidos/      # aquí se mueven los videos que ya tomó
└── bandeja.json    # estado de cada video; sobrevive a un reinicio
```

La subcarpeta de la cámara es opcional. Cada video pasa por el mismo agente que
el chat y, si es sospechoso, queda en la **bandeja de cámaras** de la pestaña
Agente, donde se mira y se aprueba, corrige o rechaza. Si el modelo o el
servicio de predicción están caídos, el video queda en cola y se reintenta.
`entrada/` no se sube a git. Usar una sola API a la vez sobre la carpeta; los
videos de `recibidos/` no se borran solos.

#### Envío automático (opcional)

Con `WATCH_AUTO_SEND_THRESHOLD=0.90` en `.env`, la alerta de un video de cámara
sospechoso con esa puntuación o más se envía sola, marcada «aviso automático,
sin revisión». Las demás sospechosas siguen esperando en la bandeja. Vacío (por
defecto), nada sale sin aprobación, y el chat siempre la pide.

Admite valores de 0.5 a 1 y se lee al arrancar la API. Si el envío falla, la
alerta queda pendiente y no se reintenta sola. Una falsa alarma llegará al
teléfono sin que nadie la haya mirado: usar un chat privado de quien revisa.

## Ejecución

```bash
# Terminal 1: API (puerto 8000)
uvicorn api.main:app --port 8000

# Terminal 2: web
cd frontend
npm run dev
```

Abrir http://localhost:5173/#agente. La primera respuesta tarda más porque
Ollama carga el modelo.

Si la API usa otro puerto, ajustar `PREDICT_API_URL` en `.env`. Para ver cómo
responde el agente cuando falla la predicción, poner
`PREDICT_API_URL=http://127.0.0.1:9` y reiniciar la API.

## Pruebas

```bash
pytest                                  # no necesita red ni pesos
cd frontend && npm test && cd ..

# Casos de la matriz, con el LLM y el clasificador reales
python scripts/run_agent_cases.py --sospechoso ruta/V_50.mp4 --falsa-alarma ruta/NV_20.mp4
```

El script de la matriz levanta su propia API (puertos 8010 y 8011), requiere
Ollama y los pesos, y escribe en `docs/evidencias/` o en la carpeta que indique
`--salida`. Sin `--falsa-alarma` omite el caso 6. `V_50.mp4` (carpeta
`Violence`) y `NV_20.mp4` (carpeta `NonViolence`) son del dataset
[Real Life Violence Situations](https://www.kaggle.com/datasets/mohamedmustafa/real-life-violence-situations-dataset).
No se incluyen en el repositorio; la licencia y la cita están en
[`data/README.md`](data/README.md).

## Estructura

```
.
├── agent/             # Agente: bucle, herramientas, límites, registro, cámaras, Telegram
├── api/               # Servicio FastAPI (/predict y /agent)
├── frontend/          # Cliente Vue (pestaña Agente)
├── src/
│   ├── preprocessing/ # Extracción y normalización de frames
│   └── models/        # Definición del modelo y entrenamiento
├── scripts/           # Casos de prueba, chat_id de Telegram y utilidades
├── tests/             # pytest
├── notebooks/         # Exploración y prototipos
├── artifacts/         # Métricas; los pesos .pt se descargan aparte
├── data/              # Datasets (ignorados por git, ver data/README.md)
└── docs/              # Informes y evidencias
```

El registro de ejecución del agente se escribe en `logs/agent.jsonl`.

## API

Documentación interactiva en http://localhost:8000/docs.

| Método | Ruta | Qué hace |
|---|---|---|
| GET | `/health` | Estado de la API, si hay modelo entrenado (`model_loaded`) y `device` |
| GET | `/modes` | Modos disponibles: peleas, interior y exterior |
| GET | `/metrics` | Métricas de test de `artifacts/metrics_<modelo>.json` |
| POST | `/predict` | Video en el campo `file` (+ `threshold` y `mode` opcionales): veredicto y tramos de 2 s |
| POST | `/predict/batch` | Hasta 20 videos |
| POST | `/predict/clip` | Igual que `/predict`, solo entre `start_sec` y `end_sec` |
| GET | `/preprocessing_demo?video_id=...` | Los 16 frames extraídos de un video ya analizado |
| GET | `/agent/status` | Modelo de lenguaje en uso y si Telegram está configurado |
| POST | `/agent/chat` | `message` (+ `file` y `session_id` opcionales): el agente decide qué hacer |
| POST | `/agent/alerts/{id}` | Aprobar (con o sin correcciones) o rechazar una alerta |
| GET | `/agent/inbox` | Videos llegados por la carpeta de cámaras y su estado |
| POST | `/agent/inbox/{id}` | Aprobar o rechazar la alerta de un video de cámara |
| GET | `/agent/inbox/{id}/video` | El video, para mirarlo antes de decidir |

- Sin un checkpoint válido, `/predict` responde 503: no se predice con pesos
  aleatorios.
- `/predict` rechaza con 400 un video vacío, que no sea `.mp4`/`.avi`/`.mov` o
  un umbral fuera de [0, 1]; con 413 uno de más de 100 MB o 2 minutos; con 415
  un cuerpo que no sea multipart.

## Notebooks

| Notebook | Contenido |
|---|---|
| `01_explore_dataset.ipynb` | Metadatos de un video y muestreo de 16 frames. |
| `02_eda_datasets.ipynb` | EDA de los datasets: clases, integridad, duración, fps, resolución. Necesita los videos en `data/raw/`. |
| `03_comparar_frames.ipynb` | Comparación de 8, 16 y 32 frames (cobertura y costo). Se ejecuta después del 02. |

## Autoría

El clasificador, la API de predicción y la web original son del grupo del
primer parcial (Ariany Claure, Lorgio, Diego y Grageda). El agente es el
proyecto final individual de Grageda. El detalle está en
[`CONTRIBUCIONES.md`](CONTRIBUCIONES.md).

## Convenciones

- Reglas de código, Git y commits en [`CLAUDE.md`](CLAUDE.md).
- Commits en formato Conventional Commits (en español, título ≤60 chars).
- Nunca pushear directo a `main`: siempre PR desde una rama `feat/*` o `fix/*`.
