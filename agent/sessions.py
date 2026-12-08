"""Memoria de cada conversación: historial, video, análisis y alerta pendiente.

Vive en RAM y en una carpeta temporal: es una demostración local, no un
almacenamiento. Al reiniciar la API se pierde.
"""

from __future__ import annotations

import shutil
import tempfile
import uuid
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import BinaryIO

MAX_SESSIONS = 10  # cada sesión puede guardar un video de hasta 100 MB
MAX_HISTORY = 8  # mensajes que recuerda el modelo (4 turnos)
CHUNK = 1024 * 1024


class VideoTooLarge(ValueError):
    """El video supera el tamaño permitido."""


@dataclass
class Alert:
    """Borrador que espera la decisión de una persona.

    Attributes:
        id: identificador del borrador.
        text: mensaje que se enviaría.
        status: pendiente, enviada o rechazada.
        image: captura JPEG en base64 que se enviaría con el texto; None si
            no hay.
    """

    id: str
    text: str
    status: str = "pendiente"
    image: str | None = None

    def to_dict(self) -> dict:
        """Versión serializable para la web."""
        return asdict(self)


@dataclass
class Session:
    """Estado de una conversación.

    Los videos que llegan por carpeta usan una sesión propia, con camera y
    forced_mode definidos por la carpeta.
    """

    id: str
    folder: Path
    history: list[dict] = field(default_factory=list)
    video_path: Path | None = None
    video_name: str = ""
    analysis: dict | None = None
    alert: Alert | None = None
    camera: str = ""
    forced_mode: str | None = None  # si está, manda sobre lo que pida el modelo
    retryable_failure: bool = False  # el último fallo de predicción puede pasar solo

    def attach_video(self, source: BinaryIO, filename: str, max_bytes: int) -> None:
        """Guarda un video nuevo y descarta lo calculado sobre el anterior.

        Args:
            source: archivo subido.
            filename: nombre original; solo se conserva sin carpetas.
            max_bytes: tamaño máximo permitido.

        Raises:
            VideoTooLarge: si supera max_bytes.
            ValueError: si está vacío.
        """
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{uuid.uuid4().hex}{Path(filename).suffix.lower()}"
        size = 0
        with path.open("wb") as out:
            while chunk := source.read(CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    break
                out.write(chunk)
        if size > max_bytes or size == 0:
            path.unlink(missing_ok=True)
            if size:
                raise VideoTooLarge("Video demasiado grande: el máximo es 100 MB.")
            raise ValueError("El video está vacío.")

        if self.video_path:
            self.video_path.unlink(missing_ok=True)
        self.video_path = path
        self.video_name = Path(filename).name[:80]
        # Un análisis o alerta del video anterior no vale para este.
        self.analysis = None
        self.alert = None

    def remember(self, user_message: str, reply: str) -> None:
        """Agrega el turno al historial y recorta lo más viejo."""
        self.history += [{"role": "user", "content": user_message},
                         {"role": "assistant", "content": reply}]
        del self.history[:-MAX_HISTORY]


class SessionStore:
    """Guarda las últimas conversaciones y borra los videos de las que salen."""

    def __init__(self, max_sessions: int = MAX_SESSIONS) -> None:
        """Crea la carpeta temporal, que se borra al cerrar el proceso."""
        self.max_sessions = max_sessions
        self._root = tempfile.TemporaryDirectory(prefix="vigia-agente-")
        self._sessions: OrderedDict[str, Session] = OrderedDict()

    def get(self, session_id: str | None) -> Session | None:
        """Devuelve una conversación existente o None."""
        return self._sessions.get(session_id or "")

    def get_or_create(self, session_id: str | None) -> Session:
        """Recupera la conversación o abre una nueva.

        El id lo genera siempre el servidor: así no llega texto arbitrario del
        cliente a rutas de archivos ni al registro.
        """
        session = self.get(session_id)
        if session:
            self._sessions.move_to_end(session.id)
            return session
        new_id = uuid.uuid4().hex
        session = Session(id=new_id, folder=Path(self._root.name) / new_id)
        self._sessions[new_id] = session
        while len(self._sessions) > self.max_sessions:
            _, old = self._sessions.popitem(last=False)
            shutil.rmtree(old.folder, ignore_errors=True)
        return session
