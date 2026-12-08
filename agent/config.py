"""Configuración del agente, leída de variables de entorno y del archivo .env.

Las claves (token de Telegram, clave del LLM) nunca van en el código: se leen
de .env, que está en .gitignore. La plantilla es .env.example.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    """Valores que cambian según la máquina y no según el código.

    Attributes:
        llm_base_url: URL de una API compatible con OpenAI (por defecto, Ollama local).
        llm_model: nombre del modelo de lenguaje.
        llm_api_key: clave del proveedor; Ollama no la necesita.
        llm_seed: semilla para repetir respuestas; None si el proveedor no la acepta.
        predict_api_url: dónde está el servicio de predicción del primer parcial.
        telegram_token: token del bot que entrega @BotFather.
        telegram_chat_id: chat que recibe las alertas.
        max_tool_calls: tope de herramientas por solicitud.
        log_path: archivo JSONL con el registro de ejecución.
        watch_dir: carpeta de cámaras que se vigila; None la desactiva.
        watch_seconds: cada cuántos segundos se revisa.
        watch_auto_send_threshold: puntuación desde la que la alerta de un video
            de cámara se envía sin esperar a una persona; None lo desactiva.
    """

    llm_base_url: str
    llm_model: str
    llm_api_key: str
    llm_seed: int | None
    predict_api_url: str
    telegram_token: str
    telegram_chat_id: str
    max_tool_calls: int
    log_path: Path
    watch_dir: Path | None = None
    watch_seconds: float = 5.0
    watch_auto_send_threshold: float | None = None

    @property
    def telegram_ready(self) -> bool:
        """True si hay token y chat: sin ambos no se puede enviar."""
        return bool(self.telegram_token and self.telegram_chat_id)


def _auto_send_threshold(raw: str) -> float | None:
    """Lee el umbral de envío automático; vacío lo deja apagado.

    Raises:
        ValueError: fuera de 0.5 a 1. Por debajo de 0.5, el umbral del
            clasificador, se enviaría todo video sospechoso sin mirarlo.
    """
    if not raw.strip():
        return None
    value = float(raw)
    if not 0.5 <= value <= 1.0:
        raise ValueError("WATCH_AUTO_SEND_THRESHOLD debe estar entre 0.5 y 1, o vacío")
    return value


def load_settings() -> Settings:
    """Lee la configuración; las variables ya definidas ganan sobre .env.

    Returns:
        Settings con valores por defecto que funcionan con Ollama local.
    """
    load_dotenv(ROOT / ".env")
    seed = os.environ.get("LLM_SEED", "42").strip()
    watch = os.environ.get("WATCH_DIR", "").strip()
    return Settings(
        # Una ruta relativa parte de la raíz del proyecto; una absoluta se respeta.
        watch_dir=ROOT / watch if watch else None,
        watch_seconds=max(1.0, float(os.environ.get("WATCH_SECONDS", "5"))),
        watch_auto_send_threshold=_auto_send_threshold(
            os.environ.get("WATCH_AUTO_SEND_THRESHOLD", "")),
        llm_base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/"),
        llm_model=os.environ.get("LLM_MODEL", "qwen2.5:3b"),
        llm_api_key=os.environ.get("LLM_API_KEY", ""),
        llm_seed=int(seed) if seed else None,
        predict_api_url=os.environ.get("PREDICT_API_URL", "http://127.0.0.1:8000").rstrip("/"),
        telegram_token=os.environ.get("TELEGRAM_BOT_TOKEN", ""),
        telegram_chat_id=os.environ.get("TELEGRAM_CHAT_ID", ""),
        max_tool_calls=int(os.environ.get("AGENT_MAX_TOOL_CALLS", "4")),
        log_path=Path(os.environ.get("AGENT_LOG_PATH", ROOT / "logs" / "agent.jsonl")),
    )
