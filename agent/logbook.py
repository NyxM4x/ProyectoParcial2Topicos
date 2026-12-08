"""Registro de ejecución en JSONL: una línea por evento.

Con la ruta elegida, las herramientas, sus resultados y los errores se puede
reconstruir cada demostración sin depender de la memoria de nadie.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path


class Logbook:
    """Agrega eventos al archivo de registro."""

    def __init__(self, path: Path) -> None:
        """Prepara la carpeta del registro.

        Args:
            path: archivo .jsonl.
        """
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Dos solicitudes a la vez no deben mezclar sus líneas.
        self._lock = threading.Lock()

    def write(self, session_id: str, event: str, **data: object) -> None:
        """Escribe un evento. Nunca recibe claves ni tokens.

        Args:
            session_id: conversación a la que pertenece.
            event: solicitud, herramienta, respuesta, decision_humana o error.
            **data: detalles serializables.
        """
        entry = {
            "hora": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sesion": session_id,
            "evento": event,
            **data,
        }
        line = json.dumps(entry, ensure_ascii=False, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
