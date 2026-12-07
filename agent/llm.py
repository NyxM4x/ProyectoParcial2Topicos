"""Cliente mínimo del modelo de lenguaje con llamada a herramientas.

Usa el formato de API de OpenAI porque lo entienden Ollama (local y gratis),
Groq y Gemini: cambiar de proveedor es cambiar tres variables en .env, no el
código.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

# Formato en que los modelos pequeños escriben una llamada dentro del texto.
TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


class LLMError(RuntimeError):
    """El modelo de lenguaje no respondió o respondió algo que no se entiende."""


@dataclass(frozen=True)
class ToolCall:
    """Herramienta que el modelo pide ejecutar.

    Attributes:
        id: identificador para devolverle el resultado.
        name: nombre de la herramienta.
        arguments: argumentos como texto JSON, tal como llegan del modelo.
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class LLMReply:
    """Respuesta del modelo: texto, herramientas pedidas o ambos."""

    content: str
    tool_calls: list[ToolCall]


def describe_tools(messages: list[dict], tools: list[dict]) -> list[dict]:
    """Mete las herramientas en el mensaje de sistema, como texto.

    Args:
        messages: conversación cuyo primer mensaje es el de sistema.
        tools: definiciones de las herramientas.

    Returns:
        Copia de la conversación con las instrucciones añadidas.
    """
    listing = "\n".join(json.dumps(tool, ensure_ascii=False) for tool in tools)
    instructions = (
        "\n\n# Tools\n\nYou are provided with function signatures within <tools></tools> "
        f"XML tags:\n<tools>\n{listing}\n</tools>\n\nFor each function call, return a json "
        "object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    )
    system = {**messages[0], "content": messages[0]["content"] + instructions}
    return [system, *messages[1:]]


def calls_in_text(content: str) -> list[ToolCall]:
    """Lee llamadas a herramientas escritas como texto.

    Args:
        content: respuesta del modelo.

    Returns:
        Las llamadas encontradas; las que no son JSON válido se ignoran.
    """
    calls = []
    for i, raw in enumerate(TOOL_CALL_RE.findall(content)):
        try:
            data = json.loads(raw)
            arguments = json.dumps(data.get("arguments") or {}, ensure_ascii=False)
            calls.append(ToolCall(f"text_{i}", str(data["name"]), arguments))
        except (ValueError, KeyError, AttributeError):
            continue
    return calls


class LLMClient:
    """Envía la conversación y las herramientas disponibles al modelo."""

    def __init__(self, base_url: str, model: str, api_key: str = "",
                 seed: int | None = None, timeout: float = 120.0) -> None:
        """Guarda a qué modelo hablar.

        Args:
            base_url: raíz de la API compatible con OpenAI.
            model: nombre del modelo.
            api_key: clave del proveedor; vacía para Ollama.
            seed: semilla para repetir respuestas en la demostración.
            timeout: segundos de espera; la primera carga local tarda.
        """
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.seed = seed
        self.timeout = timeout

    def chat(self, messages: list[dict], tools: list[dict]) -> LLMReply:
        """Pide al modelo su siguiente decisión.

        Ollama a veces descarta una llamada válida y devuelve una respuesta
        vacía (se observó con qwen2.5:3b). En ese caso se repite describiendo
        las herramientas en el texto y se lee la llamada aquí.

        Args:
            messages: conversación en formato OpenAI; la primera es de sistema.
            tools: definiciones de las herramientas permitidas.

        Returns:
            LLMReply con el texto y las herramientas pedidas.

        Raises:
            LLMError: si no hay conexión, el proveedor rechaza la solicitud o
                la respuesta no tiene la forma esperada.
        """
        reply = self._complete(messages, tools)
        if reply.content or reply.tool_calls:
            return reply
        return self._complete(describe_tools(messages, tools), None)

    def _complete(self, messages: list[dict], tools: list[dict] | None) -> LLMReply:
        """Hace una llamada al proveedor y normaliza la respuesta."""
        payload = {
            "model": self.model,
            "messages": messages,
            # Temperatura 0: ante la misma solicitud queremos la misma decisión.
            "temperature": 0,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if self.seed is not None:
            payload["seed"] = self.seed
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

        try:
            response = httpx.post(f"{self.base_url}/chat/completions",
                                  json=payload, headers=headers, timeout=self.timeout)
        except httpx.HTTPError as exc:
            raise LLMError("no se pudo conectar con el modelo de lenguaje") from exc
        if response.status_code == 429:
            raise LLMError("se alcanzó el límite de uso del proveedor")
        if response.status_code >= 400:
            raise LLMError(f"el proveedor respondió {response.status_code}")

        try:
            message = response.json()["choices"][0]["message"]
            calls = [
                ToolCall(
                    id=call.get("id") or f"call_{i}",
                    name=call["function"]["name"],
                    arguments=call["function"].get("arguments") or "{}",
                )
                for i, call in enumerate(message.get("tool_calls") or [])
            ]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMError("el proveedor devolvió una respuesta inesperada") from exc
        content = (message.get("content") or "").strip()
        if not calls and (calls := calls_in_text(content)):
            content = ""
        return LLMReply(content=content, tool_calls=calls)
