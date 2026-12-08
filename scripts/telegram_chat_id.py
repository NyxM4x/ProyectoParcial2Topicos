"""Muestra el chat_id al que el bot puede enviar alertas.

Uso:
    1. Poner TELEGRAM_BOT_TOKEN en .env.
    2. Escribirle cualquier mensaje al bot desde Telegram.
    3. python scripts/telegram_chat_id.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import telegram  # noqa: E402  (además silencia el log con el token)
from agent.config import load_settings  # noqa: E402


def main() -> int:
    """Consulta los mensajes recibidos por el bot y lista sus chats.

    Returns:
        0 si encontró algún chat, 1 en caso contrario. Nunca imprime el token.
    """
    token = load_settings().telegram_token
    if not token:
        print("Falta TELEGRAM_BOT_TOKEN en .env.")
        return 1
    try:
        body = httpx.get(f"{telegram.API_URL}/bot{token}/getUpdates", timeout=20.0).json()
    except (httpx.HTTPError, ValueError):
        print("No se pudo consultar Telegram. Revisa tu conexión.")
        return 1
    if not body.get("ok"):
        print("Telegram rechazó el token.")
        return 1

    chats = {}
    for update in body.get("result", []):
        chat = update.get("message", {}).get("chat")
        if chat:
            chats[chat["id"]] = chat.get("title") or chat.get("first_name", "")
    if not chats:
        print("El bot no tiene mensajes. Escríbele algo y vuelve a ejecutar esto.")
        return 1
    for chat_id, name in chats.items():
        print(f"TELEGRAM_CHAT_ID={chat_id}   ({name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
