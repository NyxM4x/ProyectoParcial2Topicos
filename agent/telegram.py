"""Envío de alertas con la API de bots de Telegram.

Solo texto: no se mandan imágenes ni videos de personas fuera de la máquina.
"""

from __future__ import annotations

import logging

import httpx

# httpx registra en INFO la URL completa, y la URL de Telegram lleva el token.
logging.getLogger("httpx").setLevel(logging.WARNING)

API_URL = "https://api.telegram.org"


class TelegramError(RuntimeError):
    """No se pudo entregar la alerta."""


def send_message(token: str, chat_id: str, text: str) -> None:
    """Envía un mensaje de texto al chat configurado.

    Los errores se describen sin incluir la excepción original, porque su
    mensaje puede contener la URL con el token.

    Args:
        token: token del bot.
        chat_id: destinatario.
        text: mensaje ya aprobado por una persona.

    Raises:
        TelegramError: si falta configuración, no hay red o Telegram rechaza.
    """
    if not token or not chat_id:
        raise TelegramError("Telegram no está configurado: completar .env")
    try:
        response = httpx.post(f"{API_URL}/bot{token}/sendMessage",
                              json={"chat_id": chat_id, "text": text}, timeout=20.0)
    except httpx.HTTPError:
        raise TelegramError("no se pudo conectar con Telegram") from None
    if response.status_code != 200:
        raise TelegramError(f"Telegram respondió {response.status_code}: "
                            "revisar el token y el chat_id")
