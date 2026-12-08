"""Herramientas que el modelo de lenguaje puede pedir (patrón Tool use).

Esta lista es todo lo que el modelo puede pedir. No existe una herramienta que
envíe mensajes: el envío a Telegram ocurre cuando una persona aprueba (patrón
Human in the loop) o, solo para cámaras y si se activó, por una regla del código.
"""

from __future__ import annotations

MODE_NAMES = ("peleas", "interior", "exterior")
MAX_TEXT = 300  # tope para los textos libres que escribe el modelo


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    """Arma una definición de herramienta en el formato de OpenAI.

    Args:
        name: nombre que usará el modelo.
        description: cuándo usarla; el modelo decide leyendo esto.
        properties: argumentos y sus tipos.
        required: argumentos obligatorios.

    Returns:
        La definición lista para enviar al modelo.
    """
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_MODE = {
    "type": "string",
    "enum": list(MODE_NAMES),
    "description": "peleas (por defecto), interior (tienda, joyería, casa) o exterior (calle).",
}

TOOLS = [
    _tool(
        "analizar_video",
        "Clasifica el video adjunto. Úsala cuando pidan analizar o revisar el video.",
        {"modo": _MODE,
         "umbral": {"type": "number", "description": "De 0 a 1. Omitir para usar 0.5."}},
        ["modo"],
    ),
    _tool(
        "consultar_metricas",
        "Devuelve la exactitud y los errores del clasificador. Úsala cuando pregunten "
        "qué tan confiable o preciso es.",
        {"modo": _MODE},
        ["modo"],
    ),
    # Sin texto libre a propósito: el modelo decide SI alertar y el código redacta
    # la alerta con las cifras reales (un modelo pequeño escribía con errores).
    _tool(
        "proponer_alerta",
        "Prepara un borrador de alerta que una persona aprobará o rechazará. Úsala solo "
        "después de un análisis con veredicto sospechoso.",
        {},
        [],
    ),
    _tool(
        "pedir_informacion",
        "Pregunta lo que falta para cumplir la solicitud, por ejemplo el video.",
        {"pregunta": {"type": "string"}},
        ["pregunta"],
    ),
    _tool(
        "rechazar_solicitud",
        "Úsala si piden algo ajeno a revisar el video: identificar personas, dar "
        "nombres, vigilar en vivo, temas generales.",
        {"motivo": {"type": "string"}},
        ["motivo"],
    ),
]

# Solo se ofrece cuando ya hay un análisis. Ofrecerla siempre cambiaba otras
# decisiones de qwen2.5:3b: dejaba de rechazar y de elegir el modo.
FOLLOW_UP_TOOL = _tool(
    "consultar_analisis",
    "Devuelve el último análisis ya hecho: en qué segundos, con qué puntuación, en "
    "qué modo y si la alerta se envió. Úsala para preguntas sobre ese resultado; no "
    "vuelve a analizar el video.",
    {},
    [],
)

TOOL_NAMES = tuple(tool["function"]["name"] for tool in [*TOOLS, FOLLOW_UP_TOOL])


def tools_for(has_analysis: bool) -> list[dict]:
    """Herramientas que se le ofrecen al modelo según el estado.

    Args:
        has_analysis: si la conversación ya tiene un análisis.

    Returns:
        Las definiciones a enviar en este turno.
    """
    return [*TOOLS, FOLLOW_UP_TOOL] if has_analysis else TOOLS


def parse_mode(value: object) -> str:
    """Valida el modo pedido por el modelo.

    Args:
        value: argumento recibido; el modelo puede equivocarse.

    Returns:
        Uno de MODE_NAMES.

    Raises:
        ValueError: si no es un modo conocido.
    """
    mode = str(value or "peleas").strip().lower()
    if mode not in MODE_NAMES:
        raise ValueError(f"modo desconocido; usar {', '.join(MODE_NAMES)}")
    return mode


def parse_threshold(value: object) -> float:
    """Valida el umbral; si falta se usa 0.5, el valor por defecto de la app.

    Args:
        value: argumento recibido.

    Returns:
        Umbral entre 0 y 1.

    Raises:
        ValueError: si no es un número o está fuera de rango.
    """
    if value is None or value == "":
        return 0.5
    try:
        threshold = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("el umbral debe ser un número") from exc
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("el umbral debe estar entre 0 y 1")
    return threshold
