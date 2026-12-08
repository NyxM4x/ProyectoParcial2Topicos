"""Envío de alertas con la API de bots de Telegram.

Sale de la máquina el texto de la alerta y, si la hay, una captura del video.
Nunca el video. Solo se llama cuando una persona aprueba o, si se activó, con
las alertas de cámara que pasan el umbral de envío automático.
"""

from __future__ import annotations

import logging

import httpx

# httpx registra en INFO la URL completa, y la URL de Telegram lleva el token.
logging.getLogger("httpx").setLevel(logging.WARNING)

API_URL = "https://api.telegram.org"


class TelegramError(RuntimeError):
    """No se pudo entregar la alerta."""


def send_message(token: str, chat_id: str, text: str, image: bytes | None = None) -> None:
    """Envía la alerta al chat configurado, en un solo mensaje.

    Los errores se describen sin incluir la excepción original, porque su
    mensaje puede contener la URL con el token.

    Args:
        token: token del bot.
        chat_id: destinatario.
        text: mensaje ya aprobado por una persona.
        image: captura JPEG; con ella el texto va al pie de la foto.

    Raises:
        TelegramError: si falta configuración, no hay red o Telegram rechaza.
    """
    if not token or not chat_id:
        raise TelegramError("Telegram no está configurado: completar .env")
    if image is None:
        method, body = "sendMessage", {"json": {"chat_id": chat_id, "text": text}}
    else:
        method, body = "sendPhoto", {
            "data": {"chat_id": chat_id, "caption": text},
            "files": {"photo": ("captura.jpg", image, "image/jpeg")},
        }
    try:
        response = httpx.post(f"{API_URL}/bot{token}/{method}", timeout=20.0, **body)
    except httpx.HTTPError:
        raise TelegramError("no se pudo conectar con Telegram") from None
    if response.status_code != 200:
        raise TelegramError(f"Telegram respondió {response.status_code}: "
                            "revisar el token y el chat_id")
