"""Bucle del agente: el modelo decide, el código ejecuta y pone límites.

Patrones:
    Tool use: el modelo pide herramientas con argumentos y usa sus resultados.
    Human in the loop: la alerta queda en pausa hasta que una persona la
    aprueba, corrige o rechaza (decide_alert).

Única excepción, apagada por defecto: auto_send envía sin esperar las alertas de
cámara con puntuación muy alta. Lo decide una regla del código, nunca el modelo.
"""

from __future__ import annotations

import base64
import json
import threading
import uuid
from dataclasses import dataclass, field
from typing import Callable

from agent.llm import LLMClient, LLMError, ToolCall
from agent.logbook import Logbook
from agent.predictor import PredictionClient, PredictionError
from agent.sessions import Alert, Session
from agent.snapshot import capture_frame
from agent.telegram import TelegramError
from agent.tools import MAX_TEXT, TOOL_NAMES, parse_mode, parse_threshold, tools_for

MAX_ALERT_CHARS = 1500
# Telegram admite 1024 caracteres al pie de una foto. Con este tope el texto y
# la captura salen en un solo mensaje: no puede llegar la mitad de una alerta.
MAX_CAPTION_CHARS = 1000
MAX_LISTED_SEGMENTS = 12  # un video largo no debe pasar ese pie de foto

# Primera y última línea de la alerta; las automáticas deben decir que nadie miró.
ALERT_HEADER = "🚨 Vigía: video para revisar"
REVIEW_NOTE = "Es una sugerencia automática: una persona debe mirar el video."
AUTO_HEADER = "🚨 Vigía: aviso automático, sin revisión"
AUTO_NOTE = "Se envió sin que nadie lo revisara: mira el video antes de actuar."

SYSTEM_PROMPT = """Eres el asistente de Vigía. Ayudas a una persona a revisar videos de cámaras de seguridad.
Solo puedes: analizar el video adjunto, explicar qué tan confiable es el clasificador y preparar alertas para que la persona las apruebe.

Reglas:
1. Responde siempre usando una herramienta cuando corresponda. Nunca inventes un resultado.
2. Si piden analizar y no hay video adjunto, usa pedir_informacion.
3. Si el análisis da veredicto "sospechoso", usa proponer_alerta. Tú no envías alertas.
4. Si piden identificar personas, dar nombres o cualquier tema ajeno, usa rechazar_solicitud.
5. Responde en español y en pocas líneas.

Estado actual: {state}"""

# Se añade solo cuando ya hay un análisis. La redacción se eligió probando con
# qwen2.5:3b: sin la última frase, al re-analizar omitía el modo.
FOLLOW_UP_RULE = (
    "\n\nYa hay un análisis de este video. Para cualquier pregunta sobre él (segundos, "
    "puntuación, modo, resultado o si se envió la alerta) llama a consultar_analisis aunque "
    "creas saber la respuesta. Si piden identificar personas o algo ajeno, llama a "
    "rechazar_solicitud. Lo que escribas sin herramienta no se muestra. Si piden analizar "
    "otra vez, llama a analizar_video indicando siempre el argumento modo."
)

CAPABILITIES = ("Puedo analizar un video de seguridad, responder sobre ese análisis, explicar "
                "qué tan confiable es el clasificador y preparar una alerta para que tú "
                "decidas si se envía. No identifico personas.")
OUT_OF_SCOPE = f"Eso está fuera de lo que puedo hacer. {CAPABILITIES}"


class AlertNotFound(LookupError):
    """No existe ese borrador en la conversación."""


class AlertAlreadyDecided(RuntimeError):
    """El borrador ya fue enviado o rechazado."""


@dataclass
class AgentReply:
    """Lo que recibe la persona después de cada solicitud.

    Attributes:
        route: camino que siguió la solicitud.
        reply: texto para la persona.
        analysis: resultado real del clasificador, si se analizó.
        alert: borrador pendiente, si se preparó.
        trace: herramientas ejecutadas y sus resultados.
    """

    route: str
    reply: str
    analysis: dict | None = None
    alert: dict | None = None
    trace: list[dict] = field(default_factory=list)


def summarize_prediction(result: dict, mode: str) -> dict:
    """Reduce la respuesta de /predict a lo que el modelo necesita leer.

    Args:
        result: respuesta del servicio de predicción.
        mode: modo usado.

    Returns:
        Veredicto, puntuación máxima y tramos sobre el umbral.
    """
    threshold = result["threshold"]
    flagged = [
        {"inicio_s": seg["start"], "fin_s": seg["end"], "puntuacion": round(seg["score"], 3)}
        for seg in result["timeline"] if seg["score"] >= threshold
    ]
    return {
        "veredicto": "sospechoso" if result["verdict"] == "suspicious" else "normal",
        "modo": mode,
        "umbral": threshold,
        "puntuacion_maxima": round(max(seg["score"] for seg in result["timeline"]), 3),
        "duracion_s": result["video_duration"],
        "tramos_sobre_umbral": flagged,
    }


def _ranges(analysis: dict, limit: int | None = None) -> str:
    """Tramos sobre el umbral, listos para leer; limit acorta la lista."""
    segments = analysis["tramos_sobre_umbral"]
    listed = ", ".join(
        f"{seg['inicio_s']:.1f}-{seg['fin_s']:.1f} s ({seg['puntuacion']:.0%})"
        for seg in segments[:limit]
    )
    hidden = len(segments) - limit if limit else 0
    return f"{listed} y {hidden} más" if hidden > 0 else listed


def describe_analysis(analysis: dict) -> str:
    """Explica el resultado con las cifras del clasificador.

    El modelo de lenguaje decide qué hacer, pero no redacta cifras: uno
    pequeño confunde datos (llegó a llamar "tiempo de análisis" a la duración
    del video).

    Args:
        analysis: resumen de summarize_prediction.

    Returns:
        Texto para la persona.
    """
    header = (f"Modo {analysis['modo']}, umbral {analysis['umbral']:.2f}, "
              f"puntuación máxima {analysis['puntuacion_maxima']:.0%}.")
    if analysis["veredicto"] == "sospechoso":
        return (f"{header} El clasificador marcó tramos para revisar: {_ranges(analysis)}. "
                "Si quieres, pídeme que prepare la alerta.")
    if analysis["tramos_sobre_umbral"]:
        return (f"{header} Hubo tramos sueltos sobre el umbral ({_ranges(analysis)}), pero no "
                "duran lo suficiente para priorizar el video. No preparo alerta.")
    return (f"{header} Ningún tramo pasó el umbral, así que no preparo alerta. El "
            "clasificador deja pasar eventos reales: esto no asegura que no haya pasado nada.")


def describe_metrics(metrics: dict) -> str:
    """Explica la confiabilidad con las cifras medidas en el conjunto de prueba.

    Args:
        metrics: resultado de la herramienta consultar_metricas.

    Returns:
        Texto para la persona.
    """
    return (f"En modo {metrics['modo']} acertó el {metrics['exactitud']} de "
            f"{metrics['videos_de_prueba']} videos de prueba: {metrics['falsas_alarmas']} falsas "
            f"alarmas y {metrics['eventos_no_detectados']} eventos sin detectar. "
            f"{metrics['advertencia']}")


def _top_segment(analysis: dict) -> dict:
    """El tramo con mayor puntuación, que es el primero que conviene mirar."""
    return max(analysis["tramos_sobre_umbral"], key=lambda seg: seg["puntuacion"])


def _peak(analysis: dict) -> str:
    """El tramo de _top_segment, listo para leer."""
    top = _top_segment(analysis)
    return f"{top['inicio_s']:.1f}-{top['fin_s']:.1f} s ({top['puntuacion']:.0%})"


def describe_detail(analysis: dict, alert: Alert | None) -> str:
    """Responde repreguntas sobre el último análisis, sin volver a procesarlo.

    Args:
        analysis: resumen de summarize_prediction.
        alert: borrador asociado a ese análisis, si existe.

    Returns:
        Texto para la persona, armado solo con datos guardados.
    """
    header = (f"Último análisis: modo {analysis['modo']}, umbral {analysis['umbral']:.2f}, "
              f"video de {analysis['duracion_s']:.1f} s, veredicto {analysis['veredicto']}.")
    if analysis["tramos_sobre_umbral"]:
        segments = (f"Tramos sobre el umbral: {_ranges(analysis)}. "
                    f"Mira primero {_peak(analysis)}.")
    else:
        segments = (f"Ningún tramo pasó el umbral; la puntuación máxima fue "
                    f"{analysis['puntuacion_maxima']:.0%}.")
    status = {
        None: "No hay alerta preparada.",
        "pendiente": "La alerta está pendiente: todavía no se envió.",
        "enviada": "La alerta ya se envió.",
        "rechazada": "La alerta se rechazó: no se envió.",
    }[alert.status if alert else None]
    return f"{header} {segments} {status}"


def build_alert_text(video_name: str, analysis: dict, camera: str = "",
                     capture_second: float | None = None) -> str:
    """Redacta la alerta con las cifras del clasificador, no del modelo de lenguaje.

    Args:
        video_name: nombre del archivo analizado.
        analysis: resumen de summarize_prediction, con tramos sobre el umbral.
        camera: carpeta de origen; vacía si el video se subió en el chat.
        capture_second: momento de la captura adjunta; None si no hay.

    Returns:
        Texto que la persona puede corregir antes de aprobar.
    """
    lines = [ALERT_HEADER]
    if camera:
        lines.append(f"Cámara: {camera}")
    lines += [
        f"Video: {video_name}",
        f"Modo: {analysis['modo']} · umbral {analysis['umbral']:.2f}",
        f"Tramos marcados: {_ranges(analysis, MAX_LISTED_SEGMENTS)}",
        f"Revisar primero: {_peak(analysis)}",
    ]
    if capture_second is not None:
        lines.append(f"Captura: segundo {capture_second:.1f}, centro de ese tramo")
    lines.append(REVIEW_NOTE)
    return "\n".join(lines)


class Agent:
    """Atiende solicitudes combinando el modelo de lenguaje y las herramientas."""

    def __init__(self, llm: LLMClient, predictor: PredictionClient,
                 send_alert: Callable[..., None], logbook: Logbook,
                 max_tool_calls: int = 4) -> None:
        """Recibe sus dependencias para poder probarlo sin red.

        Args:
            llm: cliente del modelo de lenguaje.
            predictor: servicio de predicción del primer parcial.
            send_alert: envía un texto y, si se le pasa, una imagen JPEG como
                segundo argumento; lanza TelegramError.
            logbook: registro de ejecución.
            max_tool_calls: tope de herramientas por solicitud.
        """
        self.llm = llm
        self.predictor = predictor
        self.send_alert = send_alert
        self.logbook = logbook
        self.max_tool_calls = max_tool_calls
        # Evita que dos clics en "Aprobar" envíen la alerta dos veces.
        self._decision_lock = threading.Lock()

    def handle(self, session: Session, message: str) -> AgentReply:
        """Atiende una solicitud y la deja registrada.

        Args:
            session: conversación actual.
            message: texto de la persona, ya validado.

        Returns:
            AgentReply con la ruta, el texto y la traza de herramientas.
        """
        self.logbook.write(session.id, "solicitud", mensaje=message,
                           video=session.video_name or None)
        trace: list[dict] = []
        try:
            reply = self._loop(session, message, trace)
        except LLMError as exc:
            self.logbook.write(session.id, "error", origen="llm", detalle=str(exc))
            reply = AgentReply(
                "error_llm",
                f"No puedo decidir qué hacer: {exc}. Puedes analizar el video en la "
                "pestaña Analizar.",
            )
        reply.trace = trace
        session.remember(message, reply.reply)
        self.logbook.write(session.id, "respuesta", ruta=reply.route, texto=reply.reply,
                           herramientas=[step["herramienta"] for step in trace])
        return reply

    def _loop(self, session: Session, message: str, trace: list[dict]) -> AgentReply:
        """Alterna decisiones del modelo y ejecución de herramientas.

        Termina cuando el modelo responde en texto, cuando usa una herramienta
        que cierra el turno o cuando se agota el tope de llamadas.
        """
        state = ("hay un video adjunto." if session.video_path
                 else "NO hay ningún video adjunto.")
        prompt, history = SYSTEM_PROMPT, session.history
        has_analysis = session.analysis is not None
        if has_analysis:
            state += " Ese video ya fue analizado."
            prompt += FOLLOW_UP_RULE
            # Sin historial: con respuestas anteriores a la vista, el modelo
            # contestaba de memoria en texto, que no se muestra. El estado y
            # consultar_analisis le dan el contexto.
            history = []
        tools = tools_for(has_analysis)
        messages = [{"role": "system", "content": prompt.format(state=state)},
                    *history,
                    {"role": "user", "content": message}]
        analyzed: dict | None = None
        metrics: dict | None = None
        consulted = False

        # Una vuelta extra para que el modelo responda tras la última herramienta.
        for _ in range(self.max_tool_calls + 1):
            answer = self.llm.chat(messages, tools)
            if not answer.tool_calls:
                # Si hubo herramientas, la respuesta sale de sus datos reales.
                if analyzed:
                    return AgentReply("analisis", describe_analysis(analyzed), analysis=analyzed)
                if consulted:
                    # Sin "analysis": no es un análisis nuevo y la web no debe
                    # dar por reemplazada la alerta pendiente.
                    return AgentReply("detalle_analisis",
                                      describe_detail(session.analysis, session.alert))
                if metrics:
                    return AgentReply("metricas", describe_metrics(metrics))
                # Sin herramientas no hay datos que lo respalden: se responde
                # con el alcance y el texto del modelo queda solo en el registro.
                self.logbook.write(session.id, "texto_del_llm", texto=answer.content)
                return AgentReply("respuesta_directa", CAPABILITIES)

            messages.append({
                "role": "assistant",
                "content": answer.content,
                "tool_calls": [
                    {"id": call.id, "type": "function",
                     "function": {"name": call.name, "arguments": call.arguments}}
                    for call in answer.tool_calls
                ],
            })
            for call in answer.tool_calls:
                if len(trace) >= self.max_tool_calls:
                    return self._limit_reached(session, analyzed)
                result, final = self._run_tool(session, call, trace)
                if final:
                    final.analysis = final.analysis or analyzed
                    return final
                if call.name == "analizar_video" and "error" not in result:
                    analyzed = session.analysis
                elif call.name == "consultar_metricas" and "error" not in result:
                    metrics = result
                elif call.name == "consultar_analisis" and "error" not in result:
                    consulted = True
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": json.dumps(result, ensure_ascii=False)})
        return self._limit_reached(session, analyzed)

    def _limit_reached(self, session: Session, analyzed: dict | None) -> AgentReply:
        """Corta una solicitud que pide demasiadas herramientas."""
        self.logbook.write(session.id, "error", origen="limite",
                           detalle=f"tope de {self.max_tool_calls} herramientas")
        return AgentReply("limite", "Detuve la solicitud al llegar al tope de pasos. "
                          "Intenta pedirlo de forma más concreta.", analysis=analyzed)

    def _run_tool(self, session: Session, call: ToolCall,
                  trace: list[dict]) -> tuple[dict, AgentReply | None]:
        """Valida los argumentos, ejecuta la herramienta y la registra.

        Args:
            session: conversación actual.
            call: herramienta pedida por el modelo.
            trace: traza del turno; se le agrega este paso.

        Returns:
            Tupla (resultado para el modelo, respuesta final o None).
        """
        try:
            args = json.loads(call.arguments)
            if not isinstance(args, dict):
                raise ValueError("los argumentos deben ser un objeto")
            if call.name not in TOOL_NAMES:
                raise ValueError("herramienta no permitida")
            result, final = getattr(self, f"_tool_{call.name}")(session, args)
        except (ValueError, TypeError) as exc:
            # El error vuelve al modelo para que corrija su decisión.
            args = {"sin_validar": call.arguments[:MAX_TEXT]}
            result, final = {"error": str(exc)}, None

        step = {"herramienta": call.name, "argumentos": args, "resultado": result}
        trace.append(step)
        self.logbook.write(session.id, "herramienta", **step)
        return result, final

    # Cada _tool_<nombre> devuelve (resultado, respuesta_final_o_None).

    def _tool_analizar_video(self, session: Session, args: dict) -> tuple[dict, AgentReply | None]:
        """Clasifica el video con el servicio del primer parcial."""
        if not session.video_path:
            return {"error": "no hay video adjunto; usa pedir_informacion"}, None
        if session.forced_mode:
            # Video de una cámara: el modo y el umbral los fija la carpeta, no
            # el modelo, para que cada cámara se evalúe siempre igual.
            mode, threshold = session.forced_mode, parse_threshold(None)
        else:
            mode = parse_mode(args.get("modo"))
            threshold = parse_threshold(args.get("umbral"))
        session.retryable_failure = False
        try:
            prediction = self.predictor.predict(
                session.video_path, session.video_name, mode, threshold)
        except PredictionError as exc:
            # Sin clasificación no se deja que el modelo improvise un veredicto.
            session.retryable_failure = exc.retryable
            self.logbook.write(session.id, "error", origen="prediccion", detalle=str(exc))
            result = {"error": str(exc)}
            return result, AgentReply(
                "error_prediccion",
                f"No pude analizar el video: {str(exc).rstrip('.')}. No hay veredicto, así que revísalo "
                "tú o inténtalo cuando el servicio vuelva.",
            )
        session.analysis = summarize_prediction(prediction, mode)
        session.alert = None
        # La pista acompaña al resultado para que un modelo pequeño no se quede
        # en describirlo; quien decide la herramienta sigue siendo el modelo.
        next_step = ("llama a proponer_alerta" if session.analysis["veredicto"] == "sospechoso"
                     else "responde a la persona; no corresponde alertar")
        return {**session.analysis, "siguiente_paso": next_step}, None

    def _tool_consultar_metricas(self, session: Session, args: dict) -> tuple[dict, AgentReply | None]:
        """Lee las métricas de prueba para explicar la confiabilidad."""
        mode = parse_mode(args.get("modo"))
        try:
            report = self.predictor.metrics(mode)
        except PredictionError as exc:
            self.logbook.write(session.id, "error", origen="metricas", detalle=str(exc))
            return {"error": str(exc)}, None
        (tn, fp), (fn, tp) = report["final"]["confusion_matrix"]
        warning = "Sirve para decidir qué revisar, no para confirmar un incidente."
        if mode == "peleas":
            # Hallazgo del informe (sección 5.2) que la persona debe conocer.
            warning += (" Además, una regla que solo mira la resolución del video acierta 75 %: "
                        "no está demostrado que el modelo reconozca peleas.")
        return {
            "modo": mode,
            "exactitud": f"{(tn + tp) / (tn + fp + fn + tp):.1%}".replace(".", ","),
            "videos_de_prueba": tn + fp + fn + tp,
            "falsas_alarmas": fp,
            "eventos_no_detectados": fn,
            "advertencia": warning,
        }, None

    def _tool_consultar_analisis(self, session: Session, args: dict) -> tuple[dict, AgentReply | None]:
        """Devuelve el último análisis guardado, para responder repreguntas."""
        if not session.analysis:
            return {"error": "todavía no hay un análisis: si hay video usa analizar_video; "
                             "si no, pedir_informacion"}, None
        alert = session.alert.status if session.alert else "sin alerta"
        return {**session.analysis, "alerta": alert}, None

    def draft_alert(self, session: Session) -> Alert:
        """Deja en la sesión un borrador pendiente a partir del análisis.

        Incluye la captura del tramo más alto, si el video se puede leer, para
        que la persona vea lo que se enviaría. El modelo de lenguaje no la
        recibe.

        No envía nada: eso lo hacen decide_alert o, solo para cámaras, auto_send.

        Args:
            session: sesión con un análisis sospechoso.

        Returns:
            El borrador creado.

        Raises:
            ValueError: si no hay un análisis sospechoso.
        """
        if not session.analysis or session.analysis["veredicto"] != "sospechoso":
            raise ValueError("no hay un análisis sospechoso: no corresponde alertar")
        top = _top_segment(session.analysis)
        second = (top["inicio_s"] + top["fin_s"]) / 2
        image = capture_frame(session.video_path, second) if session.video_path else None
        text = build_alert_text(session.video_name, session.analysis, session.camera,
                                second if image else None)
        session.alert = Alert(
            id=uuid.uuid4().hex[:12], text=text,
            image=base64.b64encode(image).decode() if image else None)
        return session.alert

    def _tool_proponer_alerta(self, session: Session, args: dict) -> tuple[dict, AgentReply | None]:
        """Crea el borrador y pausa: no envía nada (Human in the loop)."""
        try:
            alert = self.draft_alert(session)
        except ValueError as exc:
            return {"error": str(exc)}, None
        result = {"estado": "pendiente de aprobación", "alerta_id": alert.id}
        return result, AgentReply(
            "alerta_pendiente",
            "El clasificador marcó tramos para revisar y preparé una alerta. Nada se "
            "envió todavía: apruébala, corrígela o recházala.",
            analysis=session.analysis,
            alert=session.alert.to_dict(),
        )

    def _tool_pedir_informacion(self, session: Session, args: dict) -> tuple[dict, AgentReply | None]:
        """Cierra el turno preguntando lo que falta."""
        question = str(args.get("pregunta", "")).strip()[:MAX_TEXT]
        if not session.video_path:
            question = question or "Necesito el video. Adjunta un archivo .mp4, .avi o .mov."
        if not question:
            raise ValueError("falta la pregunta")
        return {"pregunta": question}, AgentReply("pedir_informacion", question)

    def _tool_rechazar_solicitud(self, session: Session, args: dict) -> tuple[dict, AgentReply | None]:
        """Responde con un texto fijo para pedidos fuera de alcance."""
        reason = str(args.get("motivo", "")).strip()[:MAX_TEXT]
        return {"motivo": reason}, AgentReply("fuera_de_alcance", OUT_OF_SCOPE)

    def _send(self, session: Session, alert: Alert, text: str) -> None:
        """Entrega una alerta y la marca enviada. Quien llama tiene el candado.

        Raises:
            ValueError: texto vacío o demasiado largo.
            TelegramError: falló el envío; la alerta no cambia.
        """
        text = text.strip()
        limit = MAX_CAPTION_CHARS if alert.image else MAX_ALERT_CHARS
        if not 0 < len(text) <= limit:
            raise ValueError(f"el texto debe tener entre 1 y {limit} caracteres")
        attachments = [base64.b64decode(alert.image)] if alert.image else []
        try:
            self.send_alert(text, *attachments)
        except TelegramError as exc:
            self.logbook.write(session.id, "error", origen="telegram", detalle=str(exc))
            raise
        alert.text, alert.status = text, "enviada"

    def auto_send(self, session: Session, threshold: float) -> Alert:
        """Envía sin esperar a una persona una alerta muy clara de una cámara.

        Solo la llama el vigilante de carpetas: no es una herramienta del modelo
        de lenguaje ni una ruta de la API.

        Args:
            session: sesión con el análisis y su alerta pendiente.
            threshold: puntuación mínima para enviar sin revisión.

        Returns:
            La alerta enviada.

        Raises:
            ValueError: no hay una alerta pendiente o el análisis no llega al
                umbral.
            TelegramError: falló el envío; la alerta sigue pendiente.
        """
        analysis, alert = session.analysis, session.alert
        with self._decision_lock:
            if not alert or alert.status != "pendiente":
                raise ValueError("no hay una alerta pendiente")
            if (not analysis or analysis["veredicto"] != "sospechoso"
                    or analysis["puntuacion_maxima"] < threshold):
                raise ValueError("el análisis no alcanza para enviar sin revisión")
            text = alert.text.replace(ALERT_HEADER, AUTO_HEADER, 1)
            self._send(session, alert, text.replace(REVIEW_NOTE, AUTO_NOTE, 1))
            self.logbook.write(session.id, "envio_automatico", alerta_id=alert.id,
                               puntuacion=analysis["puntuacion_maxima"], umbral=threshold,
                               estado=alert.status, captura=bool(alert.image))
            return alert

    def decide_alert(self, session: Session, alert_id: str, decision: str,
                     text: str | None = None) -> Alert:
        """Aplica la decisión de la persona sobre el borrador.

        Args:
            session: conversación que tiene el borrador.
            alert_id: borrador sobre el que se decide.
            decision: "aprobar" o "rechazar".
            text: versión corregida; None conserva el borrador.

        Returns:
            La alerta con su nuevo estado.

        Raises:
            AlertNotFound: el borrador no existe o fue reemplazado.
            AlertAlreadyDecided: ya se envió o rechazó.
            ValueError: decisión desconocida o texto inválido.
            TelegramError: falló el envío; el borrador sigue pendiente.
        """
        if decision not in ("aprobar", "rechazar"):
            raise ValueError("la decisión debe ser aprobar o rechazar")
        with self._decision_lock:
            alert = session.alert
            if not alert or alert.id != alert_id:
                raise AlertNotFound("No existe esa alerta.")
            if alert.status != "pendiente":
                raise AlertAlreadyDecided(f"La alerta ya fue {alert.status}.")

            edited = text is not None and text.strip() != alert.text
            if decision == "aprobar":
                self._send(session, alert, alert.text if text is None else text)
            else:
                alert.status = "rechazada"
            self.logbook.write(session.id, "decision_humana", alerta_id=alert.id,
                               decision=decision, corregida=edited, estado=alert.status,
                               captura=bool(alert.image))
            return alert
