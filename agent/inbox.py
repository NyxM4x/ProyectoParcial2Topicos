"""Bandeja de los videos que llegan por carpeta, guardada en disco.

A diferencia de las conversaciones del chat, no puede vivir solo en memoria: un
video en cola o una alerta pendiente no deben perderse al reiniciar la API.

Estados de cada video: en_cola → analizando → pendiente | normal | error, y de
pendiente a enviada o rechazada cuando una persona decide. Con el envío
automático activado, una pendiente muy clara pasa a enviada sin esa decisión.
"""

from __future__ import annotations

import copy
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from agent.core import Agent, AlertNotFound
from agent.sessions import Alert, Session
from agent.telegram import TelegramError


class Inbox:
    """Cola de videos de cámara y sus alertas."""

    def __init__(self, root: Path) -> None:
        """Abre la bandeja de una carpeta y recupera lo que había.

        Args:
            root: carpeta vigilada; los videos recibidos van a root/recibidos.
        """
        self.root = root.resolve()
        self.received = self.root / "recibidos"
        self.path = self.root / "bandeja.json"
        self.received.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # Aparte del anterior: un envío lento no debe frenar el listado de la web.
        self._decision_lock = threading.Lock()
        self._items = self._load()

    def _load(self) -> list[dict]:
        """Lee bandeja.json; lo que quedó a medias vuelve a la cola."""
        if not self.path.is_file():
            return []
        try:
            items = json.loads(self.path.read_text(encoding="utf-8"))
        except ValueError:
            # Se aparta en vez de pisarlo, para poder revisarlo a mano.
            os.replace(self.path, self.path.with_suffix(".corrupto"))
            return []
        for item in items:
            if item["estado"] == "analizando":
                item["estado"] = "en_cola"
        return items

    def _save(self) -> None:
        """Escribe a un temporal y reemplaza: un corte no deja el JSON a medias."""
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._items, ensure_ascii=False, indent=1),
                             encoding="utf-8")
        os.replace(temporary, self.path)

    def receive(self, source: Path, mode: str, camera: str) -> dict:
        """Saca un video de la carpeta de su cámara y lo pone en cola.

        Moverlo evita procesarlo dos veces.

        Args:
            source: video nuevo.
            mode: modo que fija su carpeta.
            camera: nombre de la subcarpeta; vacío si no hay.

        Returns:
            El elemento creado.

        Raises:
            OSError: si no se puede mover, por ejemplo porque aún se está copiando.
        """
        item_id = uuid.uuid4().hex[:12]
        stored = self.received / f"{item_id}{source.suffix.lower()}"
        os.replace(source, stored)
        item = {
            "id": item_id,
            "camara": camera[:60],
            "modo": mode,
            "video": source.name[:80],
            "archivo": stored.name,
            "recibido": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "estado": "en_cola",
            "detalle": "",
            "intentos": 0,
            "analisis": None,
            "alerta": None,
            "herramientas": [],
        }
        with self._lock:
            self._items.append(item)
            self._save()
        return copy.deepcopy(item)

    def items(self) -> list[dict]:
        """Copia de todos los elementos, el más nuevo primero."""
        with self._lock:
            return copy.deepcopy(self._items[::-1])

    def get(self, item_id: str) -> dict | None:
        """Copia de un elemento, o None si no existe."""
        return next((item for item in self.items() if item["id"] == item_id), None)

    def update(self, item_id: str, **changes: object) -> dict:
        """Cambia campos de un elemento y guarda.

        Args:
            item_id: elemento existente.
            **changes: campos nuevos.

        Returns:
            Copia del elemento actualizado.

        Raises:
            KeyError: si no existe.
        """
        with self._lock:
            for item in self._items:
                if item["id"] == item_id:
                    item.update(changes)
                    self._save()
                    return copy.deepcopy(item)
        raise KeyError(item_id)

    def video_path(self, item_id: str) -> Path | None:
        """Archivo de un elemento, solo si está dentro de recibidos/."""
        item = self.get(item_id)
        if item is None:
            return None
        # .name descarta cualquier carpeta que alguien escriba en el JSON.
        path = self.received / Path(item["archivo"]).name
        return path if path.is_file() else None

    def decide(self, item_id: str, decision: str, text: str | None, agent: Agent) -> dict:
        """Aplica la decisión de la persona sobre la alerta de un video.

        El envío pasa por Agent.decide_alert, el mismo camino del chat.

        Args:
            item_id: video con alerta.
            decision: "aprobar" o "rechazar".
            text: texto corregido; None conserva el borrador.
            agent: agente que sabe enviar y registrar.

        Returns:
            El elemento con su nuevo estado.

        Raises:
            AlertNotFound: no hay una alerta para ese video.
            AlertAlreadyDecided: ya se envió o rechazó.
            ValueError: decisión o texto inválidos.
            TelegramError: falló el envío; la alerta sigue pendiente.
        """
        # El candado cubre leer, enviar y guardar: dos clics no envían dos veces.
        with self._decision_lock:
            item = self.get(item_id)
            if item is None or item["alerta"] is None:
                raise AlertNotFound("No existe esa alerta.")
            alert = Alert(**item["alerta"])
            session = Session(id=item_id, folder=self.root, alert=alert)
            agent.decide_alert(session, alert.id, decision, text)
            return self._close(item_id, alert)

    def auto_send(self, item_id: str, threshold: float, agent: Agent) -> dict:
        """Envía sin revisión la alerta pendiente de un video muy claro.

        El video ya está guardado como pendiente antes de llegar aquí: si la API
        se corta a mitad del envío, no vuelve a la cola ni se envía dos veces
        sin que nadie lo pida.

        Args:
            item_id: video con alerta pendiente y puntuación sobre el umbral.
            threshold: umbral de envío automático.
            agent: agente que sabe enviar y registrar.

        Returns:
            El elemento: enviado, o todavía pendiente si Telegram falló.
        """
        with self._decision_lock:
            item = self.get(item_id)
            alert = Alert(**item["alerta"])
            if alert.status != "pendiente":
                return item  # alguien decidió desde la web mientras tanto
            session = Session(id=item_id, folder=self.root, alert=alert,
                              analysis=item["analisis"])
            try:
                agent.auto_send(session, threshold)
            except TelegramError as exc:
                return self.update(
                    item_id, detalle=f"No se pudo enviar automáticamente ({exc}). Decide tú.")
            score = item["analisis"]["puntuacion_maxima"]
            return self._close(item_id, alert, detalle=(
                f"Enviada automáticamente, sin revisión: puntuación {score:.0%} "
                f"(desde {threshold:.0%})."))

    def _close(self, item_id: str, alert: Alert, **changes: object) -> dict:
        """Guarda una alerta ya resuelta, sin su captura.

        La imagen ya no hace falta: no se acumulan en bandeja.json ni viajan en
        cada refresco de la web.
        """
        stored = {**alert.to_dict(), "image": None}
        return self.update(item_id, alerta=stored, estado=alert.status, **changes)
