"""Endpoints del agente: conversación y decisión sobre las alertas.

Las rutas son `def` y no `async def` a propósito: el agente llama por HTTP a
/predict de este mismo servidor, y una ruta async bloquearía el event loop
esperando una respuesta que él mismo tiene que producir.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent import telegram
from agent.config import Settings, load_settings
from agent.core import MAX_ALERT_CHARS, Agent, AlertAlreadyDecided, AlertNotFound
from agent.inbox import Inbox
from agent.llm import LLMClient
from agent.logbook import Logbook
from agent.predictor import PredictionClient
from agent.sessions import SessionStore, VideoTooLarge
from agent.watcher import CameraWatcher

MAX_MESSAGE_CHARS = 1000
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # el mismo tope que /predict
ALLOWED_EXTENSIONS = (".mp4", ".avi", ".mov")
MEDIA_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/x-msvideo"}

router = APIRouter(prefix="/agent", tags=["agente"])


@dataclass
class Runtime:
    """Objetos que viven mientras la API está encendida."""

    settings: Settings
    agent: Agent
    store: SessionStore
    inbox: Inbox | None = None  # solo si hay carpeta de cámaras
    auto_send_threshold: float | None = None  # None: todo espera aprobación


@lru_cache(maxsize=1)
def get_runtime() -> Runtime:
    """Arma el agente una sola vez; los tests reemplazan esta dependencia."""
    settings = load_settings()
    agent = Agent(
        llm=LLMClient(settings.llm_base_url, settings.llm_model,
                      settings.llm_api_key, settings.llm_seed),
        predictor=PredictionClient(settings.predict_api_url),
        send_alert=partial(telegram.send_message, settings.telegram_token,
                           settings.telegram_chat_id),
        logbook=Logbook(settings.log_path),
        max_tool_calls=settings.max_tool_calls,
    )
    inbox = Inbox(settings.watch_dir) if settings.watch_dir else None
    return Runtime(settings, agent, SessionStore(), inbox, settings.watch_auto_send_threshold)


def start_watcher() -> CameraWatcher | None:
    """Arranca la vigilancia de la carpeta de cámaras, si está configurada.

    Returns:
        El vigilante en marcha, o None si WATCH_DIR está vacío.
    """
    if load_settings().watch_dir is None:
        return None
    runtime = get_runtime()
    watcher = CameraWatcher(runtime.inbox, runtime.agent, runtime.settings.watch_seconds,
                            auto_send_threshold=runtime.auto_send_threshold)
    watcher.start()
    return watcher


class AlertDecision(BaseModel):
    """Decisión de la persona sobre un borrador."""

    session_id: str
    decision: Literal["aprobar", "rechazar"]
    # Texto corregido; si no se envía, se usa el borrador.
    text: str | None = Field(None, max_length=MAX_ALERT_CHARS)


@router.get("/status")
def status(runtime: Runtime = Depends(get_runtime)) -> dict:
    """Informa qué modelo usa y si Telegram está configurado, sin mostrar claves."""
    return {
        "llm_model": runtime.settings.llm_model,
        "telegram_configurado": runtime.settings.telegram_ready,
        "max_herramientas": runtime.settings.max_tool_calls,
    }


@router.post("/chat")
def chat(
    message: str = Form("", description="Qué quiere la persona."),
    session_id: str | None = Form(None, description="El que devolvió la respuesta anterior."),
    file: UploadFile | None = File(None, description="Video .mp4, .avi o .mov (opcional)."),
    runtime: Runtime = Depends(get_runtime),
) -> dict:
    """Valida la entrada y deja que el agente decida qué hacer.

    Errores: 400 si el mensaje está vacío o es muy largo, o el archivo no es un
    video admitido; 413 si el video pasa de 100 MB.
    """
    message = message.strip()
    if not message:
        raise HTTPException(400, "Escribe qué quieres que haga.")
    if len(message) > MAX_MESSAGE_CHARS:
        raise HTTPException(400, f"El mensaje no puede pasar de {MAX_MESSAGE_CHARS} caracteres.")
    has_file = file is not None and bool(file.filename)
    if has_file and Path(file.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Formato no soportado: usar .mp4, .avi o .mov.")

    session = runtime.store.get_or_create(session_id)
    if has_file:
        try:
            session.attach_video(file.file, file.filename, MAX_UPLOAD_BYTES)
        except VideoTooLarge as exc:
            raise HTTPException(413, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    reply = runtime.agent.handle(session, message)
    return {"session_id": session.id, **asdict(reply)}


@router.post("/alerts/{alert_id}")
def decide(alert_id: str, body: AlertDecision,
           runtime: Runtime = Depends(get_runtime)) -> dict:
    """Aprueba (con o sin correcciones) o rechaza una alerta pendiente.

    Errores: 404 si no existe, 409 si ya se decidió, 502 si Telegram falla.
    """
    session = runtime.store.get(body.session_id)
    if session is None:
        raise HTTPException(404, "La conversación ya no existe.")
    try:
        alert = runtime.agent.decide_alert(session, alert_id, body.decision, body.text)
    except AlertNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except AlertAlreadyDecided as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except telegram.TelegramError as exc:
        raise HTTPException(502, f"No se envió: {exc}. La alerta sigue pendiente.") from exc
    return alert.to_dict()


class InboxDecision(BaseModel):
    """Decisión sobre la alerta de un video de cámara."""

    decision: Literal["aprobar", "rechazar"]
    text: str | None = Field(None, max_length=MAX_ALERT_CHARS)


@router.get("/inbox")
def inbox(runtime: Runtime = Depends(get_runtime)) -> dict:
    """Videos llegados por la carpeta de cámaras, el más nuevo primero."""
    if runtime.inbox is None:
        return {"activa": False, "carpeta": None, "items": []}
    # Solo el nombre de la carpeta: la ruta completa no le sirve a la web.
    return {"activa": True, "carpeta": runtime.inbox.root.name,
            "envio_automatico_desde": runtime.auto_send_threshold,
            "items": runtime.inbox.items()}


@router.post("/inbox/{item_id}")
def decide_inbox(item_id: str, body: InboxDecision,
                 runtime: Runtime = Depends(get_runtime)) -> dict:
    """Aprueba o rechaza la alerta de un video de cámara.

    Errores: 404 si no existe, 409 si ya se decidió, 502 si Telegram falla.
    """
    if runtime.inbox is None:
        raise HTTPException(404, "La vigilancia de cámaras está desactivada.")
    try:
        return runtime.inbox.decide(item_id, body.decision, body.text, runtime.agent)
    except AlertNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except AlertAlreadyDecided as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except telegram.TelegramError as exc:
        raise HTTPException(502, f"No se envió: {exc}. La alerta sigue pendiente.") from exc


@router.get("/inbox/{item_id}/video")
def inbox_video(item_id: str, runtime: Runtime = Depends(get_runtime)) -> FileResponse:
    """El video de un elemento, para mirarlo antes de decidir."""
    path = runtime.inbox.video_path(item_id) if runtime.inbox else None
    if path is None:
        raise HTTPException(404, "No hay video para ese elemento.")
    return FileResponse(path, media_type=MEDIA_TYPES.get(path.suffix, "application/octet-stream"))
