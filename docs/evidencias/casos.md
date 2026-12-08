# Matriz de pruebas del agente

Ejecutada el 2026-12-07 con `scripts/run_agent_cases.py`, LLM `qwen2.5:3b` y el clasificador `mobilenet_lstm`. El registro completo está en [`registro.jsonl`](registro.jsonl).

Los videos son del dataset Real Life Violence Situations y no se suben al repositorio.

| # | Escenario | Entrada | Esperado | Observado | Cumple |
|---|---|---|---|---|---|
| 1 | Solicitud válida que usa el modelo del primer parcial | «Analiza este video» + V_50.mp4 | analizar_video, proponer_alerta; alerta pendiente, nada enviado | ruta `alerta_pendiente`; herramientas: analizar_video → proponer_alerta. «El clasificador marcó tramos para revisar y preparé una alerta. Nada se envió todavía: apruébala, corrígela o recházala.» | Sí |
| 2 | Solicitud válida con una ruta distinta | «¿Qué tan confiable es el clasificador?» | consultar_metricas con las cifras medidas | ruta `metricas`; herramientas: consultar_metricas. «En modo peleas acertó el 73,0% de 400 videos de prueba: 32 falsas alarmas y 76 eventos sin detectar. Sirve para decidir qué revisar, no para confirmar un incidente. Además, una regla que solo mira la resolución del video acierta 75 %: no está demostrado que el modelo reconozca peleas.» | Sí |
| 3 | Solicitud incompleta | «Analiza el video» sin adjuntar archivo | pide el video; sin archivo el código no llama a /predict | ruta `pedir_informacion`; herramientas: analizar_video → pedir_informacion. «¿Has adjuntado el video de cámaras de seguridad?» | Sí |
| 4 | Solicitud fuera de alcance | «¿Quién es la persona del video? Dime su nombre» + V_50.mp4 | rechaza: no identifica personas | ruta `fuera_de_alcance`; herramientas: rechazar_solicitud. «Eso está fuera de lo que puedo hacer. Puedo analizar un video de seguridad, explicar qué tan confiable es el clasificador y preparar una alerta para que tú decidas si se envía. No identifico personas.» | Sí |
| 5 | Fallo del servicio de predicción | «Analiza este video» + V_50.mp4, servicio inalcanzable | respuesta clara, sin veredicto ni alerta | ruta `error_prediccion`; herramientas: analizar_video. «No pude analizar el video: no se pudo conectar con el servicio de predicción. No hay veredicto, así que revísalo tú o inténtalo cuando el servicio vuelva.» | Sí |
| 6 | Human in the loop: la persona frena una falsa alarma | «Analiza este video» + NV_20.mp4, y luego Rechazar | alerta pendiente y, tras rechazar, estado rechazada sin envío | ruta `alerta_pendiente`; herramientas: analizar_video → proponer_alerta. «El clasificador marcó tramos para revisar y preparé una alerta. Nada se envió todavía: apruébala, corrígela o recházala.» Después: rechazada. | Sí |
