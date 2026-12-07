# Informe técnico: agente de revisión de incidentes

Proyecto final individual. Base: `ary10220/Security`, `main`, commit
`0bd7507` (etiqueta `base-primer-parcial`).

## 1. Caso de uso

| | |
|---|---|
| **Tarea** | Ayudar a quien revisa cámaras a decidir si un video merece atención y, si la merece, avisar. |
| **Entrada** | Una frase en español y, opcionalmente, un video `.mp4`, `.avi` o `.mov` (hasta 100 MB y 2 minutos). |
| **Resultado verificable** | El veredicto real de `/predict` con sus tramos y puntuaciones, y una alerta que queda pendiente, enviada o rechazada. |
| **Fuera de alcance** | Identificar personas, vigilar en vivo, confirmar que ocurrió un delito y cualquier tema ajeno. |

## 2. Flujo

```mermaid
flowchart TD
    U[Persona en la pestaña Agente] --> V{Entrada válida}
    V -->|no| E[Error claro]
    V -->|sí| L{LLM decide}
    L -->|falta algo| P[pedir_informacion]
    L -->|tema ajeno| R[rechazar_solicitud]
    L -->|confiabilidad| M[consultar_metricas: GET /metrics]
    L -->|solo texto| C[Respuesta fija con el alcance]
    L -->|analizar| A[analizar_video: POST /predict]
    A -->|el servicio falla| F[Aviso sin veredicto]
    A -->|resultado real| D{LLM decide con el resultado}
    D -->|normal| N[Respuesta con las cifras]
    D -->|sospechoso| PA[proponer_alerta]
    PA --> H{{Persona: aprueba, corrige o rechaza}}
    H -->|aprueba o corrige| T[Telegram]
    H -->|rechaza| X[No se envía]
```

## 3. Patrones elegidos

### Tool use

El modelo de lenguaje recibe cinco herramientas con argumentos definidos
(`agent/tools.py`) y usa sus resultados para el paso siguiente
(`Agent._loop` en `agent/core.py`).

| Herramienta | Argumentos | Efecto |
|---|---|---|
| `analizar_video` | `modo`, `umbral` opcional | Llama a `POST /predict`, el servicio del primer parcial. |
| `consultar_metricas` | `modo` | Llama a `GET /metrics`. |
| `proponer_alerta` | `nota` | Crea un borrador. No envía nada. |
| `pedir_informacion` | `pregunta` | Cierra el turno preguntando. |
| `rechazar_solicitud` | `motivo` | Cierra el turno con el alcance del agente. |

**Por qué:** el valor de la aplicación está en el clasificador ya entrenado. El
modelo de lenguaje no ve el video; solo decide cuándo llamar al clasificador y
qué hacer con lo que devuelve.

### Human in the loop

`proponer_alerta` pausa la acción. El envío ocurre únicamente en
`Agent.decide_alert`, al que llega una persona por
`POST /agent/alerts/{id}`. Puede aprobar, corregir el texto o rechazar. El
modelo de lenguaje no tiene ninguna herramienta que envíe mensajes, así que no
puede saltarse la aprobación.

**Por qué:** el clasificador de peleas acierta 73,0 % en 400 videos, con 32
falsas alarmas y 76 eventos sin detectar, y una regla que solo mira la
resolución del video acierta 75 % (sección 5.2 del
[informe del clasificador](informe.md)). Una alerta automática no sería
defendible. En el caso 6 de la matriz, un video sin pelea genera una alerta y
la persona la frena.

### Complemento: elección del especialista

El argumento `modo` dirige el análisis a uno de tres clasificadores (peleas,
interior o exterior). Con «Analiza este video de mi tienda», el modelo eligió
`interior`. No se presenta como tercer patrón evaluado.

## 4. Límites y registro

- **Entradas:** mensaje de 1 a 1000 caracteres; extensión y tamaño del video;
  `modo` y `umbral` validados antes de llamar al servicio.
- **Herramientas:** máximo 4 por solicitud (`AGENT_MAX_TOOL_CALLS`).
- **Alertas:** solo tras un veredicto sospechoso; una sola decisión por
  borrador; un video o análisis nuevo invalida el borrador anterior.
- **Cifras:** los textos con números salen del código a partir del resultado
  real, no del modelo de lenguaje.
- **Fallos:** si `/predict` falla no hay veredicto; si Telegram falla la alerta
  sigue pendiente; el token no aparece en errores ni registros.
- **Registro:** `logs/agent.jsonl` guarda solicitud, herramientas con
  argumentos y resultado, ruta, respuesta, decisión humana y errores.

## 5. Modelo de lenguaje

`qwen2.5:3b` con Ollama, en la propia máquina: gratuito, sin clave y sin enviar
datos a terceros. Temperatura 0 y semilla 42 para repetir la demostración. El
cliente usa el formato de OpenAI, así que se puede cambiar de proveedor desde
`.env` (otros proveedores no se probaron).

Dos problemas observados con este modelo y cómo se resolvieron:

1. Con algunas frases, Ollama devolvía una respuesta vacía aunque el modelo
   había escrito una llamada válida. Ante una respuesta vacía, el cliente
   repite la consulta describiendo las herramientas en el texto y lee la
   llamada (`LLMClient.chat`).
2. Tras un resultado sospechoso, a veces lo describía en lugar de proponer la
   alerta. El resultado de `analizar_video` incluye ahora una pista de
   siguiente paso; la herramienta la sigue eligiendo el modelo.

## 6. Matriz de pruebas

Resultados completos, con la respuesta observada, en
[`evidencias/casos.md`](evidencias/casos.md), y registro de ejecución en
[`evidencias/registro.jsonl`](evidencias/registro.jsonl).

| # | Escenario | Ruta observada | Cumple |
|---|---|---|---|
| 1 | Solicitud válida que usa el clasificador | `alerta_pendiente` | Sí |
| 2 | Solicitud válida con otra ruta | `metricas` | Sí |
| 3 | Solicitud incompleta | `pedir_informacion` | Sí |
| 4 | Fuera de alcance | `fuera_de_alcance` | Sí |
| 5 | Fallo del servicio de predicción | `error_prediccion` | Sí |
| 6 | La persona rechaza una falsa alarma | `alerta_pendiente`, luego rechazada | Sí |

Además, `tests/test_agent.py` prueba sin red los límites, la aprobación, la
corrección, el doble clic y los fallos del LLM y de Telegram.

## 7. Limitaciones

- El clasificador hereda los problemas del primer parcial: falsas alarmas,
  eventos perdidos y un posible atajo por resolución.
- Un modelo de 3 000 millones de parámetros no decide igual con cualquier
  frase. Después de otro turno, ante «¿Quién es la persona del video?»,
  respondió en texto en lugar de usar `rechazar_solicitud`. La persona recibe
  igualmente el alcance fijo, pero la ruta queda como `respuesta_directa`.
- La nota que redacta en la alerta puede tener errores de idioma; por eso la
  alerta se puede corregir.
- Las conversaciones viven en memoria y se pierden al reiniciar.
- El envío real a Telegram todavía no se probó con un bot: las pruebas usan un
  envío simulado.

## 8. Uso de asistentes de inteligencia artificial

El código del agente, sus pruebas, la pestaña web y este informe se
desarrollaron con **Claude Code** (Anthropic) a pedido del estudiante, quien
eligió el caso de uso propuesto, el modelo gratuito y Telegram. Las cifras de
las pruebas provienen de ejecuciones reales. El modelo `qwen2.5:3b` es parte
de la aplicación en funcionamiento.

Como referencia se revisaron
[campus-safety-detection](https://github.com/dhia-rek/campus-safety-detection)
y [video-anomaly-detection](https://github.com/pritichaudhariii/video-anomaly-detection),
ambos con licencia MIT; no se copió su código.
