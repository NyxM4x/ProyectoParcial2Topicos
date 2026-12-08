"""Vigilancia de la carpeta de cámaras: analiza sin que nadie escriba nada.

Estructura: <carpeta>/<modo>/[<cámara>/]video.mp4, con modo = peleas, interior o
exterior. La carpeta fija el modo: se configura una vez por cámara.

Cada video pasa por el mismo agente que el chat (mismas herramientas, topes y
registro) y deja como mucho un borrador pendiente. Solo si se configuró un umbral
de envío automático, y el video lo alcanza, la alerta se envía sin esperar.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable, Iterator

from agent.core import Agent
from agent.inbox import Inbox
from agent.sessions import Session
from agent.tools import MODE_NAMES

AUTO_REQUEST = "Analiza este video"  # la misma frase que se probó en el chat
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")
MAX_VIDEO_BYTES = 100 * 1024 * 1024  # el mismo tope que /predict
MAX_ATTEMPTS = 3  # veces que se tolera que el modelo no llame al clasificador
RETRY_SECONDS = 30.0

logger = logging.getLogger(__name__)


class CameraWatcher:
    """Revisa la carpeta cada cierto tiempo y procesa lo que llega."""

    def __init__(self, inbox: Inbox, agent: Agent, interval: float = 5.0,
                 retry_seconds: float = RETRY_SECONDS,
                 clock: Callable[[], float] = time.monotonic,
                 auto_send_threshold: float | None = None) -> None:
        """Crea las carpetas de los tres modos.

        Args:
            inbox: bandeja de la carpeta vigilada.
            agent: agente que analiza cada video.
            interval: segundos entre revisiones.
            retry_seconds: espera antes de reintentar un fallo pasajero.
            clock: reloj; los tests lo reemplazan.
            auto_send_threshold: puntuación desde la que se envía sin revisión;
                None deja todas las alertas esperando a una persona.
        """
        self.auto_send_threshold = auto_send_threshold
        self.inbox = inbox
        self.agent = agent
        self.interval = interval
        self.retry_seconds = retry_seconds
        self.clock = clock
        self._seen: dict[Path, tuple[int, int]] = {}
        self._next_try: dict[str, float] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        for mode in MODE_NAMES:
            (inbox.root / mode).mkdir(parents=True, exist_ok=True)

    def _new_videos(self) -> Iterator[tuple[Path, str, str]]:
        """Videos que esperan en las carpetas, con su modo y su cámara."""
        for mode in MODE_NAMES:
            folder = self.inbox.root / mode
            for path in sorted([*folder.glob("*"), *folder.glob("*/*")]):
                if path.suffix.lower() in VIDEO_EXTENSIONS and path.is_file():
                    camera = path.parent.name if path.parent != folder else ""
                    yield path, mode, camera

    def ingest(self) -> list[dict]:
        """Pone en cola los videos que ya terminaron de copiarse.

        Un video se recibe cuando su tamaño y fecha no cambiaron desde la
        revisión anterior; así no se lee uno a medio copiar.

        Returns:
            Los elementos creados.
        """
        received, waiting = [], {}
        for path, mode, camera in self._new_videos():
            try:
                stat = path.stat()
                signature = (stat.st_size, stat.st_mtime_ns)
                if stat.st_size and self._seen.get(path) == signature:
                    received.append(self.inbox.receive(path, mode, camera))
                else:
                    waiting[path] = signature
            except OSError:
                # Otro programa lo tiene abierto o lo movió: se verá la próxima.
                continue
        self._seen = waiting
        return received

    def process_next(self) -> dict | None:
        """Analiza el video en cola más antiguo que ya se pueda intentar.

        Returns:
            El elemento actualizado, o None si no había nada que hacer.
        """
        now = self.clock()
        for item in reversed(self.inbox.items()):
            if item["estado"] == "en_cola" and self._next_try.get(item["id"], 0.0) <= now:
                try:
                    return self._process(item)
                except Exception:
                    self.inbox.update(item["id"], estado="error",
                                      detalle="Fallo inesperado: revisar la consola de la API.")
                    raise
        return None

    def _retry(self, item: dict, reason: str, **changes: object) -> dict:
        """Devuelve el video a la cola y programa el siguiente intento."""
        self._next_try[item["id"]] = self.clock() + self.retry_seconds
        return self.inbox.update(item["id"], estado="en_cola",
                                 detalle=f"{reason} Se reintentará.", **changes)

    def _process(self, item: dict) -> dict:
        """Pasa un video por el agente y anota en qué terminó."""
        item_id = item["id"]
        path = self.inbox.video_path(item_id)
        if path is None:
            return self.inbox.update(item_id, estado="error",
                                     detalle="El archivo ya no está en recibidos/.")
        if path.stat().st_size > MAX_VIDEO_BYTES:
            return self.inbox.update(item_id, estado="error",
                                     detalle="Supera 100 MB: revísalo a mano.")

        self.inbox.update(item_id, estado="analizando", detalle="")
        session = Session(id=item_id, folder=self.inbox.root, video_path=path,
                          video_name=item["video"], camera=item["camara"],
                          forced_mode=item["modo"])
        self.agent.logbook.write(item_id, "entrada_camara", camara=item["camara"],
                                 modo=item["modo"], video=item["video"])
        reply = self.agent.handle(session, AUTO_REQUEST)
        tools = [step["herramienta"] for step in reply.trace]

        if reply.route == "error_llm":
            return self._retry(item, "El modelo de lenguaje no respondió.", herramientas=tools)
        if reply.route == "error_prediccion":
            reason = reply.trace[-1]["resultado"]["error"].rstrip(".")
            if session.retryable_failure:
                return self._retry(item, f"No se pudo analizar: {reason}.", herramientas=tools)
            return self.inbox.update(
                item_id, estado="error", herramientas=tools,
                detalle=f"El clasificador no aceptó el video: {reason}. Revísalo a mano.")
        if session.analysis is None:
            attempts = item["intentos"] + 1
            if attempts < MAX_ATTEMPTS:
                return self._retry(item, "El modelo no llamó al clasificador.",
                                   intentos=attempts, herramientas=tools)
            return self.inbox.update(
                item_id, estado="error", intentos=attempts, herramientas=tools,
                detalle="El modelo no llamó al clasificador: revisa el video a mano.")

        if session.analysis["veredicto"] != "sospechoso":
            return self.inbox.update(item_id, estado="normal", analisis=session.analysis,
                                     herramientas=tools, detalle="")

        detail = ""
        if session.alert is None:
            # El modelo describió el resultado en vez de proponer la alerta. Un
            # video sospechoso no puede perderse: el código prepara el borrador,
            # que sigue las mismas reglas de envío que los demás.
            self.agent.draft_alert(session)
            detail = "Alerta preparada por el código: el modelo no la propuso."
            self.agent.logbook.write(item_id, "respaldo", detalle=detail)
        pending = self.inbox.update(item_id, estado="pendiente", analisis=session.analysis,
                                    alerta=session.alert.to_dict(), herramientas=tools,
                                    detalle=detail)
        threshold = self.auto_send_threshold
        if threshold is None or session.analysis["puntuacion_maxima"] < threshold:
            return pending
        return self.inbox.auto_send(item_id, threshold, self.agent)

    def tick(self) -> None:
        """Una revisión: recibe lo nuevo y procesa un video."""
        self.ingest()
        self.process_next()

    def _run(self) -> None:
        """Bucle del hilo. Espera antes de la primera vuelta: la API aún arranca."""
        while not self._stop.wait(self.interval):
            try:
                self.tick()
            except Exception:
                # Un video problemático no debe apagar la vigilancia.
                logger.exception("Falló la revisión de la carpeta de cámaras")

    def start(self) -> None:
        """Empieza a vigilar en un hilo aparte."""
        self._thread = threading.Thread(target=self._run, name="vigia-camaras", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Pide al hilo que termine."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
