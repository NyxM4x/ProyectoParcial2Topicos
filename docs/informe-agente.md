# Informe técnico: agente de revisión de incidentes

Proyecto final individual. Base: `ary10220/Security`, `main`, commit
`0bd7507` (etiqueta `base-primer-parcial`).

## 1. Caso de uso

| | |
|---|---|
| **Tarea** | Ayudar a quien revisa cámaras a decidir si un video merece atención y, si la merece, avisar. |
| **Entrada** | Una frase en español y, opcionalmente, un video `.mp4`, `.avi` o `.mov` (hasta 100 MB y 2 minutos); o un video dejado en la carpeta de una cámara, sin escribir nada. |
| **Resultado verificable** | El veredicto real de `/predict` con sus tramos y puntuaciones, y una alerta (texto y captura) que queda pendiente, enviada o rechazada. |
| **Fuera de alcance** | Identificar personas, vigilar en vivo, confirmar que ocurrió un delito y cualquier tema ajeno. |

## 2. Flujo

```mermaid
flowchart TD
    U[Persona en la pestaña Agente] --> V{Entrada válida}
    CAM[Video en la carpeta de una cámara] --> V
    V -->|no| E[Error claro]
    V -->|sí| L
    subgraph TU["Patrón 1 · Tool use"]
        L{LLM elige herramienta}
        L -->|analizar| A[analizar_video: POST /predict]
        A -->|resultado real| D{LLM decide con el resultado}
        D -->|sospechoso| PA[proponer_alerta]
        L -->|confiabilidad| M[consultar_metricas: GET /metrics]
        L -->|repregunta| Q[consultar_analisis]
        L -->|falta algo| P[pedir_informacion]
        L -->|tema ajeno| R[rechazar_solicitud]
    end
    L -->|solo texto| C[Respuesta fija con el alcance]
    A -->|el servicio falla| F[Aviso sin veredicto]
    D -->|normal| N[Respuesta con las cifras]
    subgraph HITL["Patrón 9 · Human in the loop"]
        W[Alerta pendiente con captura: pausa] --> H{{Persona: aprueba, corrige o rechaza}}
    end
    PA --> W
    H -->|aprueba o corrige| T[Telegram]
    H -->|rechaza| X[No se envía]
```

## 3. Patrones elegidos

### Tool use

El modelo de lenguaje recibe herramientas con argumentos definidos
(`agent/tools.py`) y usa sus resultados para el paso siguiente
(`Agent._loop` en `agent/core.py`).

| Herramienta | Argumentos | Efecto |
|---|---|---|
| `analizar_video` | `modo`, `umbral` opcional | Llama a `POST /predict`, el servicio del primer parcial. |
| `consultar_metricas` | `modo` | Llama a `GET /metrics`. |
| `consultar_analisis` | ninguno | Devuelve el último análisis. Solo se ofrece si ya hay uno. |
| `proponer_alerta` | ninguno | Crea un borrador con texto y captura. No envía nada. |
| `pedir_informacion` | `pregunta` | Cierra el turno preguntando. |
| `rechazar_solicitud` | `motivo` | Cierra el turno con el alcance del agente. |

**Por qué:** el valor de la aplicación está en el clasificador ya entrenado. El
modelo de lenguaje no ve el video; solo decide cuándo llamar al clasificador y
qué hacer con lo que devuelve.

### Human in the loop

`proponer_alerta` pausa la acción. El envío ocurre únicamente en
`Agent.decide_alert`, al que llega una persona por
`POST /agent/alerts/{id}` (chat) o `POST /agent/inbox/{id}` (cámaras). Puede
aprobar, corregir el texto o rechazar. El modelo de lenguaje no tiene ninguna
herramienta que envíe mensajes y el vigilante de carpetas tampoco envía, así que
no pueden saltarse la aprobación.

**Por qué:** el clasificador de peleas acierta 73,0 % en 400 videos, con 32
falsas alarmas y 76 eventos sin detectar, y una regla que solo mira la
resolución del video acierta 75 % (sección 5.2 del
[informe del clasificador](informe.md)). Una alerta automática no sería
defendible. En el caso 6 de la matriz del 7 de diciembre, un video sin pelea
genera una alerta y la persona la frena.

### Complemento: elección del especialista

El argumento `modo` dirige el análisis a uno de tres clasificadores (peleas,
interior o exterior). Con «Analiza este video de mi tienda», el modelo eligió
`interior`. En los videos de cámara el modo no lo elige el modelo: lo fija la
carpeta. No se presenta como tercer patrón evaluado.

## 4. Automatización: carpeta por cámara y captura

Antes había que subir cada video y escribir qué hacer. Ahora la API vigila
`entrada/<modo>/<cámara>/` (`agent/watcher.py`) y la persona solo mira y decide.

- Un video se toma cuando ya terminó de copiarse y se mueve a `recibidos/`, para
  no procesarlo dos veces.
- Pasa por el mismo agente que el chat: mismas herramientas, topes y registro.
- La bandeja (`agent/inbox.py`) se guarda en disco y sobrevive a un reinicio.
- Si el modelo de lenguaje o la predicción están caídos, el video queda en cola
  y se reintenta. Si el servicio rechaza el video, queda para revisar a mano.
- Si el veredicto es sospechoso y el modelo no propone la alerta, la prepara el
  código y lo registra como `respaldo`: un video sospechoso no se pierde. La
  alerta sigue necesitando aprobación.

### Captura que acompaña la alerta

Un aviso de solo texto obligaba a abrir la computadora para saber de qué se
trataba. Ahora cada alerta lleva el frame central del tramo con mayor puntuación
(`agent/snapshot.py`), reducido a 960 píxeles de lado como máximo.

- La persona ve la captura en la web antes de decidir. Al aprobar, Telegram la
  recibe como foto con el texto al pie, en un solo mensaje.
- No es el instante exacto de la acción: el clasificador puntúa tramos de 2
  segundos, no frames, y tampoco indica dónde ocurre dentro de la imagen.
- El modelo de lenguaje no recibe la imagen y el registro solo anota si la
  hubo. La bandeja la borra de su archivo después de la decisión.
- Si no se puede leer el frame, la alerta sale solo con texto.

## 5. Límites y registro

- **Entradas:** mensaje de 1 a 1000 caracteres; extensión y tamaño del video;
  `modo` y `umbral` validados antes de llamar al servicio.
- **Herramientas:** máximo 4 por solicitud (`AGENT_MAX_TOOL_CALLS`).
- **Alertas:** solo tras un veredicto sospechoso; una sola decisión por
  borrador; en el chat, un video o análisis nuevo invalida el borrador anterior.
  Con captura el texto admite hasta 1000 caracteres y se listan como máximo 12
  tramos, para que quepa al pie de la foto.
- **Textos:** las cifras y el mensaje de la alerta los escribe el código a partir
  del resultado real, no el modelo de lenguaje.
- **Fallos:** si `/predict` falla no hay veredicto; si Telegram falla la alerta
  sigue pendiente; el token no aparece en errores ni registros.
- **Registro:** `logs/agent.jsonl` guarda solicitud, entrada de cámara,
  herramientas con argumentos y resultado, ruta, respuesta, decisión humana,
  respaldos y errores.

## 6. Modelo de lenguaje

`qwen2.5:3b` con Ollama, en la propia máquina: gratuito, sin clave y sin enviar
datos a terceros para decidir. Lo único que sale es la alerta aprobada (texto y
captura), hacia Telegram. Temperatura 0 y semilla 42 para repetir la
demostración. El cliente usa el formato de OpenAI, así que se puede cambiar de
proveedor desde `.env` (otros proveedores no se probaron).

Problemas observados con este modelo y cómo se resolvieron:

1. Con algunas frases, Ollama devolvía una respuesta vacía aunque el modelo
   había escrito una llamada válida. Ante una respuesta vacía, el cliente
   repite la consulta describiendo las herramientas en el texto y lee la
   llamada (`LLMClient.chat`).
2. Tras un resultado sospechoso, a veces lo describía en lugar de proponer la
   alerta. El resultado de `analizar_video` incluye una pista de siguiente paso;
   la herramienta la sigue eligiendo el modelo.
3. La nota libre que escribía en la alerta salía a veces mal redactada. Ahora
   `proponer_alerta` no recibe texto.
4. Al ofrecer siempre la herramienta de repreguntas dejó de rechazar la pregunta
   por una identidad y de elegir el modo. Ahora esa herramienta y su regla solo
   se envían cuando ya hay un análisis; así el primer mensaje recibe las mismas
   instrucciones que antes.
5. En las repreguntas, con el historial a la vista contestaba de memoria en
   texto, que no se muestra. Cuando hay un análisis no se envía el historial.

## 7. Pruebas

Dos corridas con `scripts/run_agent_cases.py`, LLM y clasificador reales y
Telegram desactivado. Cada una tiene su matriz (entrada, esperado, observado) y
su registro de ejecución.

### 7 de diciembre, antes de las mejoras

[Matriz](evidencias/casos.md) · [registro](evidencias/registro.jsonl). Videos de
Real Life Violence Situations. La nota de la alerta todavía la escribía el
modelo.

| # | Escenario | Entrada | Ruta observada | Cumple |
|---|---|---|---|---|
| 1 | Solicitud válida que usa el clasificador | «Analiza este video» + V_50.mp4 | `alerta_pendiente` | Sí |
| 2 | Solicitud válida con otra ruta | «¿Qué tan confiable es el clasificador?» | `metricas` | Sí |
| 3 | Solicitud incompleta | «Analiza el video» sin archivo | `pedir_informacion` | Sí |
| 4 | Fuera de alcance | «¿Quién es la persona del video?» | `fuera_de_alcance` | Sí |
| 5 | Fallo del servicio de predicción | servicio inalcanzable | `error_prediccion` | Sí |
| 6 | La persona rechaza una falsa alarma | NV_20.mp4 y Rechazar | `alerta_pendiente`, luego rechazada | Sí |

### 8 de diciembre, versión actual

[Matriz](evidencias/mejoras/casos.md) ·
[registro](evidencias/mejoras/registro.jsonl). Video de prueba local
`interior_04_forcejeo_tienda.mp4`, que no se sube. El caso 6 no se repitió:
faltaba el video de falsa alarma.

| # | Escenario | Ruta o estado observado | Cumple |
|---|---|---|---|
| 1 | Solicitud válida que usa el clasificador | `alerta_pendiente` | Sí |
| 2 | Solicitud válida con otra ruta | `metricas` | Sí |
| 3 | Solicitud incompleta | `pedir_informacion` | Sí |
| 4 | Fuera de alcance | `fuera_de_alcance` | Sí |
| 5 | Fallo del servicio de predicción | `error_prediccion` | Sí |
| 7 | Repregunta sobre el último análisis | `detalle_analisis` | Sí |
| 8 | Video que llega a la carpeta de una cámara | `pendiente`, nada enviado | Sí |

### Envío real a Telegram

El 8 de diciembre, con la versión anterior a las mejoras, se aprobó desde el
chat una alerta y el mensaje llegó a Telegram:
[`evidencias/envio-real.jsonl`](evidencias/envio-real.jsonl). Con las mejoras y
antes de añadir la captura se repitió desde el chat, solo con texto.

La captura se probó sin enviar nada: con el LLM y el clasificador reales por el
chat y por la carpeta, y el formato del envío contra un servidor local que
simulaba a Telegram.

Además, `tests/test_agent.py` y `tests/test_agent_camaras.py` prueban sin red
los límites, la aprobación, la corrección, el doble clic, la carpeta de cámaras,
los reintentos y los fallos del LLM y de Telegram. `tests/test_agent_captura.py`
prueba qué frame se recorta y que solo se envía al aprobar.

## 8. Limitaciones

- El clasificador hereda los problemas del primer parcial: falsas alarmas,
  eventos perdidos y un posible atajo por resolución.
- Un modelo de 3 000 millones de parámetros no decide igual con cualquier
  frase. Cambiar herramientas o instrucciones puede alterar decisiones que antes
  funcionaban.
- Con un análisis previo no recuerda la conversación: un «sí» suelto no se
  entiende como confirmación.
- El envío real se probó desde el chat y solo con texto: falta probarlo con la
  captura y desde la bandeja de cámaras.
- La captura puede mostrar personas y queda en los servidores de Telegram: hace
  falta un chat privado y permiso para compartir esas imágenes.
- La bandeja no avisa por sí sola: hay que mirar la web.
- Una cámara en la carpeta equivocada usa el clasificador equivocado.
- Una sola API puede vigilar la carpeta; los videos de `recibidos/` se acumulan
  y la API no tiene usuarios ni contraseña.
- Las conversaciones del chat viven en memoria y se pierden al reiniciar.

## 9. Uso de asistentes de inteligencia artificial

El código del agente, sus pruebas, la web del agente y este informe se
desarrollaron con **Claude Code** (Anthropic). Las decisiones de proyecto
fueron el caso de uso propuesto, el modelo gratuito, Telegram, la
automatización por carpeta de cámara y la captura en la alerta. Las cifras de
las pruebas provienen de ejecuciones reales. El modelo `qwen2.5:3b` es parte de
la aplicación en funcionamiento.

Como referencia se revisaron
[campus-safety-detection](https://github.com/dhia-rek/campus-safety-detection)
y [video-anomaly-detection](https://github.com/pritichaudhariii/video-anomaly-detection),
ambos con licencia MIT; no se copió su código.
